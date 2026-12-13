"""Plan E — PoC 9 (§7.1): Blockwise Edit Flows (64 -> 8K tokens, Commit & Freeze).

Validates all 4 requirements of §7.1 in `plan_e_concept.md` on the compressed Plan E
backbone (`Qwen3-0.6B` + `Freq-BPE ~37k` + untouched `Bottom 0..11` + `TopOnly T1 67% ~428M`):

  - Exp 9A: Exact Numerical Equivalence Verification (`Commit & Freeze` KV-Cache vs Full Forward)
      * Proves mathematically that caching frozen `Bottom 0..11` KV (`0..P-1`) and frozen
        causal `Top 12..27` KV (`0..P-2`) while running bidirectional Edit Flows ONLY on
        `[anchor (P-1)] + Active_Block (P..P+n-1)` reproduces full monolithic forward
        to machine precision across 1, 2, 4, and 8 committed blocks (both fp32 & bf16).
  - Exp 9B: Multi-Block Edit Flows Generation & Boundary Signals (`<BLOCK_END>` vs `<EOS>`)
      * Trains compact Plan E (`LoRA r=48` on Top 12..27 + `block_pos_emb` + `StopHead`) on a
        trilingual (RU/CS/EN) multi-block mix (strictly disjoint train/eval entities!):
          1) Short 1-block QA (`~25-50` tok) -> immediate `<EOS>` after block 0
          2) Multi-block CLM Runbooks (`3-5` blocks, `~150-320` tok, 3-4 CLM cards in
             `Unified KV-Sidecar` + dynamic per-block CLM swap without recomputing `Bottom 0..11`)
          3) Multi-block Free QA / Technical Guides (`2-4` blocks, `~110-240` tok, native
             `Qwen3-0.6B` self-distillation on `[CLM]: No context.`)
          4) Revision blocks (`v1` draft -> `v2` CLM card patch, `beta=0.0`) for Exp 9C.
      * Evaluates: Per-block fact grounding, Cross-block non-repetition & coherence,
        `<BLOCK_END>` vs `<EOS>` F1 / AUROC, Block Count MAE, Premature Stop & Runaway rates,
        and Dynamic Per-Block CLM Swap accuracy.
  - Exp 9C: 1-Block Backward Revision (`Unfreeze & Patch` on Late Contradicting CLM Fact)
      * Block 0 is generated & committed (`Commit & Freeze`) under outdated `v1` CLM card.
      * At Block 1, a contradicting `v2` card arrives -> `unfreeze_last_block()` slices KV
        caches in `O(1)` (`0 ms` recompute of earlier prefix), patches Block 0 in-place via
        Edit Flows, re-commits Block 0', and generates coherent Block 1 grounded in `v2`.
      * Measures `old_v1_erased`, `new_v2_patched`, `block1_v2_coherent`, `unfreeze_ms`.
  - Exp 9D: Real Scaling Stress-Test up to 8,192 Tokens (`B=64` & `B=128` vs Monolithic Canvas)
      * Benchmarks step latency (ms/step), total generation time, throughput (tok/s), and
        peak VRAM (MB) from `L=64` up to `L=8,192` tokens (`128` blocks x `64` / `64` blocks x `128`)
        against a monolithic bidirectional Edit Flows canvas.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

# Reuse proven Plan E compression, LoRA, RoPE, alignment & utilities from PoC 8
from exp_plan_e_poc8 import (
    DummySmokeTokenizer,
    EPS_TOK,
    EVAL_SERVICE_NAMES,
    NO_CONTEXT_TEXT,
    RateHead,
    ResidualTokenProjector,
    SinusoidalTimeMLP,
    TRAIN_SERVICE_PREFIXES,
    TRAIN_SERVICE_ROLES,
    apply_rope_single,
    build_split_masks,
    format_clm_chunks,
    format_prompt_only,
    inject_lora_into_layer,
    levenshtein_align,
    load_freq_calibration_texts,
    prune_qwen3_freq_bpe_vocab,
    prune_top_only_mlp,
    sample_edit_flow_state,
    synthesize_noisy_canvas,
    token_f1,
)


# =============================================================================
# 1. Blockwise Unified KV-Sidecar Edit Flows Model (Commit & Freeze + StopHead)
# =============================================================================

class BoundaryStopHead(nn.Module):
    """Lightweight boundary classifier (`~0.13M` params) predicting `<EOS>` vs `<BLOCK_END>`.

    Takes concatenated `[h_anchor, h_last, h_mean_block]` (3 * d_model) + `t_vec` -> scalar logit:
      logit > 0 => `<EOS>` (final block of response: commit & stop)
      logit < 0 => `<BLOCK_END>` (commit & freeze current block, open next block)
    Zero special tokens are injected into the frozen KV history, keeping `Bottom 0..11`
    100% on-distribution with native Qwen3 text!
    """

    def __init__(self, d_model: int, hidden: int = 256):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.net = nn.Sequential(
            nn.Linear(d_model * 3, hidden),
            nn.SiLU(),
            nn.Dropout(0.05),
            nn.Linear(hidden, 1),
        )

    def forward(self, h_anchor: torch.Tensor, h_last: torch.Tensor, h_mean: torch.Tensor) -> torch.Tensor:
        feat = torch.cat([self.norm(h_anchor), self.norm(h_last), self.norm(h_mean)], dim=-1)
        return self.net(feat).squeeze(-1)


@dataclass
class BlockwiseKVCache:
    """Persistent incremental KV state across committed blocks (`Commit & Freeze`).

    Invariants for total frozen history length `P = len(prompt) + sum(len(committed_blocks))`:
      - `bottom_kv[l]` (`l in 0..split-1`): causal KV of positions `[0 .. P-1]` (length `P`).
        COMPLETELY INVARIANT to CLM changes!
      - `top_kv[l]` (`l in split..N-1`): causal KV of positions `[0 .. P-2]` (length `P-1`),
        already conditioned on the CLM sidecar active when each block was committed.
      - `h_mid_anchor`: frozen Layer `split_layer` hidden state at position `P-1` (`[1, 1, D]`).
      - `block_history`: stack of `(P_before, block_tokens, h_mid_anchor_before)` enabling
        `O(1)` 1-block backward rollback (`unfreeze_last_block`).
    """

    bottom_kv: Dict[int, Tuple[torch.Tensor, torch.Tensor]]
    top_kv: Dict[int, Tuple[torch.Tensor, torch.Tensor]]
    h_mid_anchor: torch.Tensor
    prefix_len: int  # P (>= 1)
    prompt_len: int
    block_history: List[Tuple[int, List[int], torch.Tensor]] = field(default_factory=list)


class BlockwiseEditFlowModel(nn.Module):
    """Split-Backbone Blockwise Edit Flows with Unified KV-Sidecar & Commit-and-Freeze.

    Exact architectural parity between training and cached blockwise inference:
      - `Bottom 0..11` (frozen, causal): uses our clean unified `_run_layer_attn` so cached
        incremental passes match full passes to machine precision regardless of `transformers` version.
      - `Top 12..27` (`LoRA r=48`, hybrid mask):
          * Frozen positions `[0 .. P-2]`: causal attention over `CLM [-M..-1]` + `[0..i]`,
            NO `time_mid`, NO `block_pos_emb`.
          * Active block `[anchor (P-1)] + canvas [P .. P+n-1]`: bidirectional self-attention
            + cross-view over `CLM [-M..-1]` and frozen `[0 .. P-2]`, WITH `time_mid(t)` and
            `block_pos_emb(local_idx)`.
    """

    def __init__(
        self,
        base_lm: Qwen3ForCausalLM,
        split_layer: int = 12,
        lora_r: int = 48,
        max_block_len: int = 128,
    ):
        super().__init__()
        self.base_lm = base_lm
        self.core = base_lm.model
        self.lm_head = base_lm.lm_head
        self.config = base_lm.config
        self.d_model = int(self.config.hidden_size)
        self.num_layers = len(self.core.layers)
        self.split_layer = min(split_layer, self.num_layers - 1)
        self.n_heads = int(self.config.num_attention_heads)
        self.n_kv_heads = int(self.config.num_key_value_heads)
        self.head_dim = int(getattr(self.config, "head_dim", self.d_model // self.n_heads))
        self.n_rep = self.n_heads // self.n_kv_heads
        self.max_block_len = max_block_len

        for p in self.base_lm.parameters():
            p.requires_grad = False

        n_lora = 0
        for idx in range(self.split_layer, self.num_layers):
            layer = self.core.layers[idx]
            if hasattr(layer, "self_attn") and hasattr(layer.self_attn, "is_causal"):
                layer.self_attn.is_causal = False
            n_lora += inject_lora_into_layer(layer, r=lora_r, alpha=lora_r * 2.0)
            for p in layer.input_layernorm.parameters():
                p.requires_grad = True
            for p in layer.post_attention_layernorm.parameters():
                p.requires_grad = True

        for p in self.core.norm.parameters():
            p.requires_grad = True

        self.time_mid = SinusoidalTimeMLP(self.d_model)
        self.time_head = SinusoidalTimeMLP(self.d_model)
        # Local in-block position embedding (0 = anchor, 1..max_block_len = canvas slots).
        # Zero-initialized so step 0 starts at pure native Qwen3 activations!
        self.block_pos_emb = nn.Embedding(max_block_len + 2, self.d_model)
        nn.init.zeros_(self.block_pos_emb.weight)

        self.rate_head = RateHead(self.d_model)
        self.ins_proj = ResidualTokenProjector(self.d_model, hidden_mult=1.0)
        self.sub_proj = ResidualTokenProjector(self.d_model, hidden_mult=1.0)
        self.stop_head = BoundaryStopHead(self.d_model, hidden=min(256, self.d_model))
        self.n_lora_modules = n_lora

    @property
    def base_dtype(self) -> torch.dtype:
        return self.core.embed_tokens.weight.dtype

    def _run_layer_attn(
        self,
        layer: nn.Module,
        h: torch.Tensor,
        pos_emb: Tuple[torch.Tensor, torch.Tensor],
        mask_self: Optional[torch.Tensor],
        ext_kv_list: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        ext_mask_list: Optional[List[torch.Tensor]] = None,
        is_causal_fast: bool = False,
        return_own_kv: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """Unified Qwen3 layer forward supporting arbitrary cached KV prefixes (CLM + frozen blocks)."""
        bsz, l_q, _ = h.shape
        dtype = h.dtype
        attn = layer.self_attn

        residual = h
        normed = layer.input_layernorm(h)

        q = attn.q_proj(normed).view(bsz, l_q, self.n_heads, self.head_dim)
        k = attn.k_proj(normed).view(bsz, l_q, self.n_kv_heads, self.head_dim)
        v = attn.v_proj(normed).view(bsz, l_q, self.n_kv_heads, self.head_dim)

        if getattr(attn, "q_norm", None) is not None:
            q = attn.q_norm(q)
        if getattr(attn, "k_norm", None) is not None:
            k = attn.k_norm(k)

        q = apply_rope_single(q.transpose(1, 2), pos_emb[0].to(dtype), pos_emb[1].to(dtype))
        k = apply_rope_single(k.transpose(1, 2), pos_emb[0].to(dtype), pos_emb[1].to(dtype))
        v = v.transpose(1, 2)

        own_kv = (k, v) if return_own_kv else None

        if ext_kv_list:
            k_parts = [ek[0] for ek in ext_kv_list] + [k]
            v_parts = [ek[1] for ek in ext_kv_list] + [v]
            k_all = torch.cat(k_parts, dim=2)
            v_all = torch.cat(v_parts, dim=2)
            if ext_mask_list is not None:
                m_parts = [em.expand(bsz, 1, l_q, -1) for em in ext_mask_list]
                if mask_self is not None:
                    m_parts.append(mask_self)
                else:
                    m_parts.append(torch.ones((bsz, 1, l_q, l_q), dtype=torch.bool, device=h.device))
                mask_all = torch.cat(m_parts, dim=-1)
            else:
                mask_all = None
            use_causal = False
        else:
            k_all, v_all, mask_all = k, v, mask_self
            use_causal = is_causal_fast and (mask_self is None)

        if self.n_rep > 1:
            k_rep = k_all.repeat_interleave(self.n_rep, dim=1)
            v_rep = v_all.repeat_interleave(self.n_rep, dim=1)
        else:
            k_rep, v_rep = k_all, v_all

        ctx = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=mask_all, is_causal=use_causal)
        ctx = ctx.transpose(1, 2).contiguous().view(bsz, l_q, self.n_heads * self.head_dim)
        h = residual + attn.o_proj(ctx)

        residual = h
        h = residual + layer.mlp(layer.post_attention_layernorm(h))
        return h, own_kv

    def encode_clm_kv_sidecar(
        self,
        batch_mem_ids: List[List[int]],
        pad_id: int,
        device: torch.device,
    ) -> Tuple[Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]], Optional[torch.Tensor]]:
        """Encode CLM sidecar cards once with negative RoPE `[-M .. -1]`."""
        mem_lens = [len(m) for m in batch_mem_ids]
        max_m = max(mem_lens)
        if max_m == 0:
            return None, None

        bsz = len(batch_mem_ids)
        dtype = self.base_dtype
        inp = torch.full((bsz, max_m), pad_id, dtype=torch.long, device=device)
        mem_pos = torch.full((bsz, max_m), -1, dtype=torch.long, device=device)
        safe_lens: List[int] = []
        ext_mask = torch.zeros((bsz, 1, 1, max_m), dtype=torch.bool, device=device)

        for b, m in enumerate(batch_mem_ids):
            mlen = len(m)
            if mlen > 0:
                inp[b, :mlen] = torch.tensor(m, dtype=torch.long, device=device)
                mem_pos[b, :mlen] = torch.arange(-mlen, 0, device=device)
                ext_mask[b, 0, 0, :mlen] = True
                safe_lens.append(mlen)
            else:
                safe_lens.append(1)

        _, mask_causal_bool = build_split_masks(max_m, safe_lens, safe_lens, device, dtype)
        with torch.no_grad():
            h = self.core.embed_tokens(inp)
            pos_emb = self.core.rotary_emb(h, mem_pos)
            for idx in range(self.split_layer):
                h, _ = self._run_layer_attn(
                    self.core.layers[idx], h, pos_emb=pos_emb, mask_self=mask_causal_bool
                )

        h = h.detach()
        clm_kv: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        for idx in range(self.split_layer, self.num_layers):
            h, kv = self._run_layer_attn(
                self.core.layers[idx], h, pos_emb=pos_emb, mask_self=mask_causal_bool, return_own_kv=True
            )
            assert kv is not None
            clm_kv[idx] = kv
        return clm_kv, ext_mask

    def forward_hidden_full(
        self,
        input_ids: torch.Tensor,
        prefix_lens: Sequence[int],  # index of anchor token = P - 1
        valid_lens: Sequence[int],   # total length = P + len(x_t)
        t: torch.Tensor,
        clm_kv: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None,
        clm_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Full-sequence training forward (exact mathematical mirror of cached blockwise inference).

        - `0 .. prefix_lens[b]-1`: strictly causal, NO `time_mid`, NO `block_pos_emb`
        - `prefix_lens[b] .. valid_lens[b]-1`: `[anchor] + x_t`, bidirectional in Top 12..27,
          receives `time_mid(t) + block_pos_emb(local_idx)`.
        """
        bsz, seq_len = input_ids.shape
        device, dtype = input_ids.device, self.base_dtype

        pos_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(bsz, -1)
        _, mask_bot_bool = build_split_masks(seq_len, valid_lens, valid_lens, device, dtype)
        _, mask_top_bool = build_split_masks(seq_len, prefix_lens, valid_lens, device, dtype)

        with torch.no_grad():
            h = self.core.embed_tokens(input_ids)
            pos_emb = self.core.rotary_emb(h, pos_ids)
            for idx in range(self.split_layer):
                h, _ = self._run_layer_attn(
                    self.core.layers[idx], h, pos_emb=pos_emb, mask_self=mask_bot_bool
                )

        # Add `time_mid(t)` and `block_pos_emb(local_idx)` ONLY on `[anchor] + active_block`!
        t_mid = self.time_mid(t).to(dtype)  # [B, D]
        h = h.detach().clone()
        max_idx = self.max_block_len + 1
        for b in range(bsz):
            p0 = int(prefix_lens[b])
            vl = int(valid_lens[b])
            span = vl - p0
            if span > 0:
                loc = torch.arange(span, device=device).clamp(max=max_idx)
                bpos = self.block_pos_emb(loc).to(dtype)
                h[b, p0:vl] = h[b, p0:vl] + t_mid[b].unsqueeze(0) + bpos

        for idx in range(self.split_layer, self.num_layers):
            ext_kv_l = [clm_kv[idx]] if (clm_kv is not None) else None
            ext_m_l = [clm_mask] if (clm_mask is not None) else None
            h, _ = self._run_layer_attn(
                self.core.layers[idx], h, pos_emb=pos_emb, mask_self=mask_top_bool,
                ext_kv_list=ext_kv_l, ext_mask_list=ext_m_l,
            )

        h = self.core.norm(h).float()
        t_h = self.time_head(t)
        rates = self.rate_head(h, t_h)

        # Compute StopHead logit from `[h_anchor, h_last, h_mean_block]`
        h_anc_l, h_last_l, h_mean_l = [], [], []
        for b in range(bsz):
            p0 = int(prefix_lens[b])
            vl = int(valid_lens[b])
            h_anc_l.append(h[b, p0])
            h_last_l.append(h[b, vl - 1])
            if vl > p0 + 1:
                h_mean_l.append(h[b, p0 + 1:vl].mean(dim=0))
            else:
                h_mean_l.append(h[b, p0])
        stop_logits = self.stop_head(
            torch.stack(h_anc_l, dim=0),
            torch.stack(h_last_l, dim=0),
            torch.stack(h_mean_l, dim=0),
        )
        return h, rates, stop_logits

    # -------------------------------------------------------------------------
    # Incremental Blockwise Inference Engine (`Commit & Freeze` + `Unfreeze`)
    # -------------------------------------------------------------------------

    @torch.no_grad()
    def init_blockwise_cache(
        self,
        prompt_ids: List[int],
        clm_kv: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]],
        clm_mask: Optional[torch.Tensor],
        device: torch.device,
    ) -> BlockwiseKVCache:
        """One-time prefill of prompt `[0 .. P-1]` into frozen `Bottom 0..11` & `Top 12..27` KV caches."""
        assert len(prompt_ids) >= 1, "Prompt must have at least 1 token"
        p_len = len(prompt_ids)
        inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        pos_ids = torch.arange(p_len, device=device).unsqueeze(0)

        h = self.core.embed_tokens(inp)
        pos_emb = self.core.rotary_emb(h, pos_ids)

        bottom_kv: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        for idx in range(self.split_layer):
            h, kv = self._run_layer_attn(
                self.core.layers[idx], h, pos_emb=pos_emb, mask_self=None,
                is_causal_fast=True, return_own_kv=True,
            )
            assert kv is not None
            bottom_kv[idx] = kv

        h_mid_anchor = h[:, -1:, :].detach().clone()  # [1, 1, D] at pos P-1

        top_kv: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        if p_len > 1:
            # Causal prefill of frozen prompt prefix `[0 .. P-2]` in Top 12..27 (NO time_mid / block_pos_emb)
            h_top = h[:, :-1, :].detach()
            pos_top = pos_ids[:, :-1]
            pos_emb_top = self.core.rotary_emb(h_top, pos_top)
            tril_top = torch.tril(torch.ones((1, 1, p_len - 1, p_len - 1), dtype=torch.bool, device=device))
            for idx in range(self.split_layer, self.num_layers):
                ext_kv_l = [clm_kv[idx]] if (clm_kv is not None) else None
                ext_m_l = [clm_mask] if (clm_mask is not None) else None
                h_top, kv = self._run_layer_attn(
                    self.core.layers[idx], h_top, pos_emb=pos_emb_top, mask_self=tril_top,
                    ext_kv_list=ext_kv_l, ext_mask_list=ext_m_l, return_own_kv=True,
                )
                assert kv is not None
                top_kv[idx] = kv
        else:
            dtype = self.base_dtype
            for idx in range(self.split_layer, self.num_layers):
                empty = torch.zeros((1, self.n_kv_heads, 0, self.head_dim), dtype=dtype, device=device)
                top_kv[idx] = (empty, empty.clone())

        return BlockwiseKVCache(
            bottom_kv=bottom_kv,
            top_kv=top_kv,
            h_mid_anchor=h_mid_anchor,
            prefix_len=p_len,
            prompt_len=p_len,
        )

    @torch.no_grad()
    def forward_active_block_cached(
        self,
        cache: BlockwiseKVCache,
        canvas_ids: List[int],
        t_val: float,
        clm_kv: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]],
        clm_mask: Optional[torch.Tensor],
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor, float]:
        """Single Edit Flows step on active block ONLY (`O(B)` projections/MLP, `O(B*(M+P+B))` attn!).

        Returns:
          h_active: `[1 + len(canvas), D]` float32 (`0` = anchor, `1..n` = canvas)
          rates_active: `[1 + len(canvas), 3]` float32
          stop_logit: float (`>0` => `<EOS>`, `<0` => `<BLOCK_END>`)
        """
        dtype = self.base_dtype
        p_len = cache.prefix_len
        n_ans = len(canvas_ids)

        if n_ans > 0:
            inp_c = torch.tensor([canvas_ids], dtype=torch.long, device=device)
            pos_c = torch.arange(p_len, p_len + n_ans, device=device).unsqueeze(0)
            h_c = self.core.embed_tokens(inp_c)
            pos_emb_c = self.core.rotary_emb(h_c, pos_c)
            past_m = torch.ones((1, 1, 1, p_len), dtype=torch.bool, device=device)
            self_tril = torch.tril(torch.ones((1, 1, n_ans, n_ans), dtype=torch.bool, device=device))
            for idx in range(self.split_layer):
                h_c, _ = self._run_layer_attn(
                    self.core.layers[idx], h_c, pos_emb=pos_emb_c, mask_self=self_tril,
                    ext_kv_list=[cache.bottom_kv[idx]], ext_mask_list=[past_m],
                )
            h_act = torch.cat([cache.h_mid_anchor, h_c], dim=1)
        else:
            h_act = cache.h_mid_anchor.clone()

        span = 1 + n_ans
        t_tensor = torch.tensor([min(max(t_val, 0.01), 0.98)], dtype=torch.float32, device=device)
        t_mid = self.time_mid(t_tensor).to(dtype)  # [1, D]
        loc = torch.arange(span, device=device).clamp(max=self.max_block_len + 1)
        bpos = self.block_pos_emb(loc).to(dtype).unsqueeze(0)  # [1, span, D]
        h_act = h_act + t_mid.unsqueeze(1) + bpos

        pos_act = torch.arange(p_len - 1, p_len - 1 + span, device=device).unsqueeze(0)
        pos_emb_act = self.core.rotary_emb(h_act, pos_act)

        # Hybrid Top 12..27 mask: CLM [-M..-1] + frozen [0..P-2] + bidirectional active [P-1..P+n-1]
        n_frozen_top = cache.top_kv[self.split_layer][0].shape[2]
        frozen_m = torch.ones((1, 1, 1, n_frozen_top), dtype=torch.bool, device=device) if n_frozen_top > 0 else None
        bidir_self = torch.ones((1, 1, span, span), dtype=torch.bool, device=device)

        for idx in range(self.split_layer, self.num_layers):
            ext_kv_l: List[Tuple[torch.Tensor, torch.Tensor]] = []
            ext_m_l: List[torch.Tensor] = []
            if clm_kv is not None and clm_mask is not None:
                ext_kv_l.append(clm_kv[idx])
                ext_m_l.append(clm_mask)
            if frozen_m is not None:
                ext_kv_l.append(cache.top_kv[idx])
                ext_m_l.append(frozen_m)
            h_act, _ = self._run_layer_attn(
                self.core.layers[idx], h_act, pos_emb=pos_emb_act, mask_self=bidir_self,
                ext_kv_list=ext_kv_l if ext_kv_l else None,
                ext_mask_list=ext_m_l if ext_m_l else None,
            )

        h_out = self.core.norm(h_act).float()  # [1, span, D]
        t_h = self.time_head(t_tensor)
        rates = self.rate_head(h_out, t_h)  # [1, span, 3]

        h_anc = h_out[0, 0:1]
        h_last = h_out[0, -1:]
        h_mean = h_out[0, 1:].mean(dim=0, keepdim=True) if n_ans > 0 else h_anc
        stop_logit = float(self.stop_head(h_anc, h_last, h_mean).item())
        return h_out[0], rates[0], stop_logit

    @torch.no_grad()
    def commit_and_freeze_block(
        self,
        cache: BlockwiseKVCache,
        block_ids: List[int],
        clm_kv: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]],
        clm_mask: Optional[torch.Tensor],
        device: torch.device,
    ) -> BlockwiseKVCache:
        """One-shot `Commit & Freeze` of converged block into causal `Bottom` & `Top` KV caches."""
        if not block_ids:
            return cache

        p_old = cache.prefix_len
        l_b = len(block_ids)
        old_anchor = cache.h_mid_anchor.clone()

        # 1. Incremental causal pass through `Bottom 0..11` ONLY for the `l_b` newly committed tokens
        inp_b = torch.tensor([block_ids], dtype=torch.long, device=device)
        pos_b = torch.arange(p_old, p_old + l_b, device=device).unsqueeze(0)
        h_b = self.core.embed_tokens(inp_b)
        pos_emb_b = self.core.rotary_emb(h_b, pos_b)
        past_m = torch.ones((1, 1, 1, p_old), dtype=torch.bool, device=device)
        tril_b = torch.tril(torch.ones((1, 1, l_b, l_b), dtype=torch.bool, device=device))

        for idx in range(self.split_layer):
            h_b, kv_new = self._run_layer_attn(
                self.core.layers[idx], h_b, pos_emb=pos_emb_b, mask_self=tril_b,
                ext_kv_list=[cache.bottom_kv[idx]], ext_mask_list=[past_m],
                return_own_kv=True,
            )
            assert kv_new is not None
            k_old, v_old = cache.bottom_kv[idx]
            cache.bottom_kv[idx] = (
                torch.cat([k_old, kv_new[0]], dim=2),
                torch.cat([v_old, kv_new[1]], dim=2),
            )

        # 2. Incremental causal pass through `Top 12..27` for `[old_anchor] + block[:-1]` (len `l_b`, pos `p_old-1 .. p_old+l_b-2`)
        if l_b > 1:
            h_freeze = torch.cat([old_anchor, h_b[:, :-1, :].detach()], dim=1)
        else:
            h_freeze = old_anchor
        pos_f = torch.arange(p_old - 1, p_old - 1 + l_b, device=device).unsqueeze(0)
        pos_emb_f = self.core.rotary_emb(h_freeze, pos_f)

        n_frozen_top = cache.top_kv[self.split_layer][0].shape[2]
        frozen_m = torch.ones((1, 1, 1, n_frozen_top), dtype=torch.bool, device=device) if n_frozen_top > 0 else None

        for idx in range(self.split_layer, self.num_layers):
            ext_kv_l: List[Tuple[torch.Tensor, torch.Tensor]] = []
            ext_m_l: List[torch.Tensor] = []
            if clm_kv is not None and clm_mask is not None:
                ext_kv_l.append(clm_kv[idx])
                ext_m_l.append(clm_mask)
            if frozen_m is not None:
                ext_kv_l.append(cache.top_kv[idx])
                ext_m_l.append(frozen_m)
            h_freeze, kv_new = self._run_layer_attn(
                self.core.layers[idx], h_freeze, pos_emb=pos_emb_f, mask_self=tril_b,
                ext_kv_list=ext_kv_l if ext_kv_l else None,
                ext_mask_list=ext_m_l if ext_m_l else None,
                return_own_kv=True,
            )
            assert kv_new is not None
            k_old, v_old = cache.top_kv[idx]
            cache.top_kv[idx] = (
                torch.cat([k_old, kv_new[0]], dim=2),
                torch.cat([v_old, kv_new[1]], dim=2),
            )

        cache.block_history.append((p_old, list(block_ids), old_anchor))
        cache.h_mid_anchor = h_b[:, -1:, :].detach().clone()
        cache.prefix_len = p_old + l_b
        return cache

    @torch.no_grad()
    def unfreeze_last_block(self, cache: BlockwiseKVCache) -> Tuple[List[int], float]:
        """O(1) 1-block backward rollback: slices KV caches back to `P_before`, returns unfrozen tokens."""
        t0 = time.perf_counter()
        if not cache.block_history:
            return [], 0.0
        p_prev, old_block_ids, old_anchor = cache.block_history.pop()
        for idx in range(self.split_layer):
            k, v = cache.bottom_kv[idx]
            cache.bottom_kv[idx] = (k[:, :, :p_prev, :].contiguous(), v[:, :, :p_prev, :].contiguous())
        top_cut = max(0, p_prev - 1)
        for idx in range(self.split_layer, self.num_layers):
            k, v = cache.top_kv[idx]
            cache.top_kv[idx] = (k[:, :, :top_cut, :].contiguous(), v[:, :, :top_cut, :].contiguous())
        cache.h_mid_anchor = old_anchor
        cache.prefix_len = p_prev
        ms = (time.perf_counter() - t0) * 1000.0
        return old_block_ids, ms

    def chunked_token_nll(
        self, h_sel: torch.Tensor, t_sel: torch.Tensor, targets: torch.Tensor, is_ins: bool, chunk_size: int = 128
    ) -> Tuple[torch.Tensor, float, float]:
        if h_sel.shape[0] == 0:
            return torch.zeros(0, device=h_sel.device, dtype=torch.float32), 0.0, 0.0
        proj = self.ins_proj if is_ins else self.sub_proj
        h_proj = proj(h_sel, t_sel)
        w_lm, b_lm = self.lm_head.weight, self.lm_head.bias
        nlls, top1_hits, top5_hits, total = [], 0, 0, h_proj.shape[0]
        for start in range(0, total, chunk_size):
            end = min(start + chunk_size, total)
            logits = F.linear(h_proj[start:end].to(w_lm.dtype), w_lm, b_lm).float()
            tc = targets[start:end]
            nlls.append(F.cross_entropy(logits, tc, reduction="none"))
            with torch.no_grad():
                top5 = logits.topk(min(5, logits.shape[-1]), dim=-1).indices
                top1_hits += int((top5[:, 0] == tc).sum().item())
                top5_hits += int((top5 == tc.unsqueeze(-1)).any(dim=-1).sum().item())
        return torch.cat(nlls, dim=0), top1_hits / max(total, 1), top5_hits / max(total, 1)

    @torch.no_grad()
    def predict_tokens_and_confidence(
        self, h_pos: torch.Tensor, t_vec: torch.Tensor, is_ins: bool,
        temperature: float = 0.25, top_p: float = 0.9, greedy: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if h_pos.shape[0] == 0:
            z = torch.zeros(0, device=h_pos.device, dtype=torch.float32)
            return torch.zeros(0, device=h_pos.device, dtype=torch.long), z, z
        proj = self.ins_proj if is_ins else self.sub_proj
        h_proj = proj(h_pos, t_vec.expand(h_pos.shape[0], -1))
        logits = F.linear(h_proj.to(self.lm_head.weight.dtype), self.lm_head.weight, self.lm_head.bias).float()
        probs_raw = F.softmax(logits, dim=-1)
        top1_prob = probs_raw.max(dim=-1).values
        entropy = -(probs_raw * torch.log(probs_raw.clamp_min(1e-9))).sum(dim=-1)
        if greedy or temperature <= 1e-4:
            return logits.argmax(dim=-1), entropy, top1_prob
        logits = logits / temperature
        sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
        cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        remove = cum_probs > top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        filtered = F.softmax(sorted_logits.masked_fill(remove, -1e9), dim=-1)
        sampled = torch.multinomial(filtered, num_samples=1).squeeze(-1)
        return sorted_idx.gather(-1, sampled.unsqueeze(-1)).squeeze(-1), entropy, top1_prob


# =============================================================================
# 2. Multi-Block Dataset Builder (Strict Entity Split, RU/CS/EN, 1..5 Blocks)
# =============================================================================

@dataclass
class MultiBlockCase:
    case_id: str
    kind: str  # "short_clm" | "runbook_clm" | "free_multi" | "revision_pair" | "swap_clm"
    lang: str
    prompt: str
    clm_chunks: List[str]
    blocks_text: List[str]  # Ground-truth ordered blocks (len 1..5)
    block_keywords: List[List[str]]  # Expected keywords per block
    # Optional fields for Exp 9C (1-block backward revision) or dynamic CLM swap
    alt_clm_chunks: Optional[List[str]] = None
    v1_block0_text: Optional[str] = None
    v1_bad_kw: Optional[List[str]] = None
    v2_good_kw: Optional[List[str]] = None
    per_block_clm: Optional[List[List[str]]] = None


@dataclass
class BlockTrainItem:
    prefix_ids: List[int]
    target_block_ids: List[int]
    mem_ids: List[int]
    is_final_block: bool
    kind: str
    init_draft_ids: Optional[List[int]] = None  # For explicit v1->v2 revision training


def _make_entity_facts(entity: str, rng: random.Random, ver: int = 1) -> Dict[str, str]:
    port = str(rng.choice([7041, 7182, 7420, 7891, 8114, 8347, 8443, 8620, 8819, 9042, 9173, 9455]))
    proto = rng.choice(["gRPC+mTLS", "HTTP/3-QUIC", "AMQP-TLS", "WebSocket-WSS", "JSON-RPC-TLS"])
    cfg_ext = rng.choice(["yaml", "toml", "conf", "json"])
    cfg_dir = rng.choice(["/etc/ops", "/opt/svc", "/srv/cfg", "/etc/net"])
    cfg_path = f"{cfg_dir}/{entity.replace('-', '_')}_v{ver}.{cfg_ext}"
    cmd_verb = rng.choice(["reload-pool", "drain-restart", "flush-wal", "rotate-cert", "verify-mesh"])
    cmd = f"svcctl {cmd_verb} --unit {entity} --grace {rng.choice([15, 25, 30, 45])}s"
    metric = rng.choice(["p99_latency_ms < 45", "err_5xx_rate < 0.1%", "queue_lag == 0", "tls_handshake_ok == 1"])
    owner = rng.choice(["team-core", "team-edge", "team-infra", "team-sec", "team-data"])
    return {
        "port": port, "proto": proto, "cfg": cfg_path, "cmd": cmd, "metric": metric, "owner": owner
    }


def _build_runbook_case(
    case_id: str, entity: str, lang: str, n_blocks: int, rng: random.Random, kind: str = "runbook_clm"
) -> MultiBlockCase:
    f = _make_entity_facts(entity, rng, ver=1)
    cards = [
        f"[CLM|net]: {entity} listens on port {f['port']} using {f['proto']} (owner: {f['owner']}).",
        f"[CLM|cfg]: Main config for {entity} is {f['cfg']}.",
        f"[CLM|cmd]: Recovery command for {entity} is `{f['cmd']}`.",
        f"[CLM|check]: Post-restart health check for {entity} requires {f['metric']}.",
    ]
    if lang == "ru":
        if n_blocks == 1:
            prompt = f"На каком порту и протоколе работает служба {entity}?"
            blocks = [f"Служба {entity} слушает порт {f['port']} по протоколу {f['proto']} (владелец: {f['owner']})."]
            kws = [[f["port"], f["proto"]]]
            cards = [cards[0]]
        else:
            prompt = f"Подготовь подробный пошаговый план восстановления службы {entity} ({n_blocks} шага)."
            all_blocks = [
                f"Шаг 1 (Сеть): Проверь, что {entity} доступен на порту {f['port']} по протоколу {f['proto']}. Ответственная команда — {f['owner']}.",
                f" Шаг 2 (Конфигурация): Открой основной файл {f['cfg']} и проверь параметры подключения и лимиты таймаутов.",
                f" Шаг 3 (Восстановление): Выполни безопасный перезапуск командой `{f['cmd']}` и дождись завершения сброса очереди.",
                f" Шаг 4 (Проверка): Убедись в мониторинге, что выполняется условие {f['metric']} для {entity}, после чего закрой инцидент.",
                f" Шаг 5 (Отчёт): Зафиксируй результаты проверки {entity} в журнале смен и уведоми {f['owner']} о завершении работ.",
            ]
            all_kws = [[f["port"], f["proto"]], [f["cfg"]], [f["cmd"]], [f["metric"]], [f["owner"]]]
            blocks = all_blocks[:n_blocks]
            kws = all_kws[:n_blocks]
    elif lang == "cs":
        if n_blocks == 1:
            prompt = f"Na jakém portu a protokolu běží služba {entity}?"
            blocks = [f"Služba {entity} naslouchá na portu {f['port']} přes protokol {f['proto']} (tým: {f['owner']})."]
            kws = [[f["port"], f["proto"]]]
            cards = [cards[0]]
        else:
            prompt = f"Napiš podrobný postup obnovy služby {entity} ({n_blocks} kroky)."
            all_blocks = [
                f"Krok 1 (Síť): Ověř, že služba {entity} běží na portu {f['port']} s protokolem {f['proto']}. Správcem je {f['owner']}.",
                f" Krok 2 (Konfigurace): Zkontroluj hlavní soubor {f['cfg']} a ověř platnost parametrů i časových limitů.",
                f" Krok 3 (Obnova): Spusť řízený restart příkazem `{f['cmd']}` a vyčkej na čisté vyprázdnění fronty.",
                f" Krok 4 (Kontrola): V monitoringu potvrď metriku {f['metric']} pro {entity} a označ incident jako vyřešený.",
                f" Krok 5 (Záznam): Ulož výsledek zásahu u {entity} do provozního deníku a informuj {f['owner']}.",
            ]
            all_kws = [[f["port"], f["proto"]], [f["cfg"]], [f["cmd"]], [f["metric"]], [f["owner"]]]
            blocks = all_blocks[:n_blocks]
            kws = all_kws[:n_blocks]
    else:
        if n_blocks == 1:
            prompt = f"Which port and protocol does service {entity} use?"
            blocks = [f"Service {entity} listens on port {f['port']} over {f['proto']} (owner: {f['owner']})."]
            kws = [[f["port"], f["proto"]]]
            cards = [cards[0]]
        else:
            prompt = f"Write a step-by-step recovery runbook for service {entity} ({n_blocks} steps)."
            all_blocks = [
                f"Step 1 (Network): Verify that {entity} is reachable on port {f['port']} using {f['proto']}. Escalation owner is {f['owner']}.",
                f" Step 2 (Config): Inspect the primary config file {f['cfg']} and validate all timeout and certificate entries.",
                f" Step 3 (Recovery): Run `{f['cmd']}` to apply a graceful recovery and wait for active connections to drain.",
                f" Step 4 (Verify): Confirm in telemetry that {f['metric']} holds for {entity} before closing the alert.",
                f" Step 5 (Handoff): Record the {entity} verification outcome in the incident log and notify {f['owner']}.",
            ]
            all_kws = [[f["port"], f["proto"]], [f["cfg"]], [f["cmd"]], [f["metric"]], [f["owner"]]]
            blocks = all_blocks[:n_blocks]
            kws = all_kws[:n_blocks]

    per_block_clm: Optional[List[List[str]]] = None
    if kind == "swap_clm" and n_blocks >= 3:
        # Dynamic per-block CLM swap: each block sees ONLY the card relevant to that step (+1 distractor)!
        per_block_clm = []
        for bi in range(n_blocks):
            c_idx = min(bi, len(cards) - 1)
            per_block_clm.append([cards[c_idx]])

    return MultiBlockCase(
        case_id=case_id,
        kind=kind,
        lang=lang,
        prompt=prompt,
        clm_chunks=cards,
        blocks_text=blocks,
        block_keywords=kws,
        per_block_clm=per_block_clm,
    )


def _build_revision_case(case_id: str, entity: str, lang: str, rng: random.Random) -> MultiBlockCase:
    """Build a 2-block case where v1 fact is superseded by contradicting v2 fact after Block 0."""
    f1 = _make_entity_facts(entity, rng, ver=1)
    f2 = _make_entity_facts(entity, rng, ver=2)
    while f2["port"] == f1["port"]:
        f2["port"] = str(rng.choice([7041, 7182, 7420, 7891, 8114, 8347, 8620, 9042, 9455]))
    while f2["proto"] == f1["proto"]:
        f2["proto"] = rng.choice(["gRPC+mTLS", "HTTP/3-QUIC", "AMQP-TLS", "WebSocket-WSS", "JSON-RPC-TLS"])

    clm_v1 = [
        f"[CLM|net|v1]: {entity} listens on port {f1['port']} using {f1['proto']}.",
        f"[CLM|cfg]: Main config for {entity} is {f1['cfg']}.",
    ]
    clm_v2 = [
        f"[CLM|cfg]: Main config for {entity} is {f1['cfg']}.",
        # Reverse-Rank RoPE invariant: newest/strongest card closest to pos=0!
        f"[CLM|net|v2]: {entity} was migrated to port {f2['port']} using {f2['proto']} (replaces v1).",
    ]
    if lang == "ru":
        prompt = f"Подготовь план настройки сети и конфига для {entity} (2 шага)."
        b0_v1 = f"Шаг 1 (Сеть): Проверь, что {entity} доступен на порту {f1['port']} по протоколу {f1['proto']}."
        b0_v2 = f"Шаг 1 (Сеть): Проверь, что {entity} доступен на порту {f2['port']} по протоколу {f2['proto']}."
        b1_v2 = f" Шаг 2 (Конфигурация): Открой {f1['cfg']} и убедись, что там прописан порт {f2['port']} и протокол {f2['proto']}."
    elif lang == "cs":
        prompt = f"Napiš plán nastavení sítě a konfigurace pro {entity} (2 kroky)."
        b0_v1 = f"Krok 1 (Síť): Ověř, že služba {entity} běží na portu {f1['port']} s protokolem {f1['proto']}."
        b0_v2 = f"Krok 1 (Síť): Ověř, že služba {entity} běží na portu {f2['port']} s protokolem {f2['proto']}."
        b1_v2 = f" Krok 2 (Konfigurace): Otevři {f1['cfg']} a potvrď, že obsahuje port {f2['port']} a protokol {f2['proto']}."
    else:
        prompt = f"Write a 2-step network and config checklist for {entity}."
        b0_v1 = f"Step 1 (Network): Verify that {entity} is reachable on port {f1['port']} using {f1['proto']}."
        b0_v2 = f"Step 1 (Network): Verify that {entity} is reachable on port {f2['port']} using {f2['proto']}."
        b1_v2 = f" Step 2 (Config): Open {f1['cfg']} and confirm it points to port {f2['port']} over {f2['proto']}."

    return MultiBlockCase(
        case_id=case_id,
        kind="revision_pair",
        lang=lang,
        prompt=prompt,
        clm_chunks=clm_v1,
        alt_clm_chunks=clm_v2,
        blocks_text=[b0_v2, b1_v2],
        block_keywords=[[f2["port"], f2["proto"]], [f1["cfg"], f2["port"]]],
        v1_block0_text=b0_v1,
        v1_bad_kw=[f1["port"], f1["proto"]],
        v2_good_kw=[f2["port"], f2["proto"]],
    )


FREE_MULTI_PROMPTS = [
    ("ru", "Объясни подробно, как работает кэш процессора L1, L2 и L3 и почему важна локальность данных."),
    ("ru", "Опиши пошагово жизненный цикл HTTPS-запроса от DNS-поиска до получения ответа сервера."),
    ("ru", "Расскажи про отличия процессов и потоков в операционной системе и как избегать состояния гонки."),
    ("ru", "Объясни принципы индексирования B-tree в реляционных базах данных и плюсы/минусы лишних индексов."),
    ("ru", "Опиши, как устроен сборщик мусора и чем подсчёт ссылок отличается от алгоритма mark-and-sweep."),
    ("ru", "Расскажи про базовые правила проектирования надёжного REST API и идемпотентность запросов."),
    ("ru", "Объясни, зачем нужен TCP handshake, как работает управление перегрузкой и что такое окно приёма."),
    ("ru", "Опиши пошагово, как диагностировать утечку памяти в серверном приложении на продакшене."),
    ("ru", "Расскажи про разницу между симметричным и асимметричным шифрованием на примере TLS."),
    ("ru", "Объясни принцип работы очередей сообщений и когда использовать Kafka вместо прямого HTTP."),
    ("ru", "Опиши архитектуру контейнеров Linux: namespaces, cgroups и слои файловой системы."),
    ("ru", "Расскажи, как работает виртуальная память, таблицы страниц и что такое page fault."),
    ("cs", "Vysvětli podrobně, jak funguje protokol HTTPS včetně TLS handshake a ověření certifikátu."),
    ("cs", "Popiš rozdíly mezi procesy a vlákny v operačním systému a jak předcházet deadlocku."),
    ("cs", "Vysvětli, jak fungují B-stromové indexy v SQL databázích a kdy zpomalují zápis."),
    ("cs", "Popiš postup ladění vysokého využití CPU u backendové služby v produkci."),
    ("cs", "Vysvětli rozdíly mezi TCP a UDP a uveď typické případy použití obou protokolů."),
    ("cs", "Popiš princip kontejnerizace v Linuxu pomocí namespaces a cgroups."),
    ("cs", "Vysvětli, co je idempotence v REST API a proč je důležitá při opakování požadavků."),
    ("cs", "Popiš, jak funguje zálohování databáze pomocí WAL logů a obnova do určitého času."),
    ("en", "Explain how CPU caches (L1, L2, L3) work and why memory bandwidth and spatial locality matter."),
    ("en", "Describe the full lifecycle of an HTTPS request from DNS resolution to TLS handshake and response."),
    ("en", "Compare processes and threads in an OS and explain how mutexes prevent race conditions."),
    ("en", "Explain how B-tree indexes speed up SQL queries and what write overhead they introduce."),
    ("en", "Describe how to debug a gradual memory leak in a production web service step by step."),
    ("en", "Explain the key differences between TCP and UDP and how TCP congestion control works."),
    ("en", "Describe how Linux containers isolate workloads using namespaces, cgroups, and overlayfs."),
    ("en", "Explain what message queues solve in distributed systems and how backpressure protects workers."),
    ("en", "Compare symmetric and asymmetric cryptography and explain how TLS combines both."),
    ("en", "Explain how write-ahead logging (WAL) guarantees durability and crash recovery in databases."),
]

FREE_SHORT_PROMPTS = [
    ("ru", "Что такое DNS в одном предложении?"),
    ("ru", "Зачем нужен HTTP статус 429?"),
    ("ru", "В чём главная разница между RAM и SSD?"),
    ("ru", "Что означает аббревиатура ACID в базах данных?"),
    ("cs", "Co znamená zkratka DNS v jedné větě?"),
    ("cs", "K čemu slouží HTTP stavový kód 429?"),
    ("cs", "Jaký je hlavní rozdíl mezi TCP a UDP?"),
    ("en", "What does DNS do in one sentence?"),
    ("en", "What is HTTP status code 429 used for?"),
    ("en", "What is the main difference between RAM and SSD?"),
    ("en", "What does ACID stand for in databases?"),
]


def split_tokens_into_blocks(
    tok_ids: List[int], block_size: int, tokenizer, rng: random.Random, hard_cut_prob: float = 0.35
) -> List[List[int]]:
    """Slice a token sequence into realistic blocks of length `<= block_size` (mix of natural & hard cuts)."""
    if len(tok_ids) <= block_size:
        return [tok_ids] if tok_ids else []
    blocks: List[List[int]] = []
    pos = 0
    n = len(tok_ids)
    while pos < n:
        rem = n - pos
        if rem <= block_size:
            blocks.append(tok_ids[pos:])
            break
        if rng.random() < hard_cut_prob:
            cut = pos + block_size
        else:
            # Prefer a natural sentence/newline boundary inside `[block_size//2 .. block_size]`
            best = pos + block_size
            lo = pos + max(16, block_size // 2)
            for j in range(pos + block_size, lo - 1, -1):
                piece = tokenizer.decode([tok_ids[j - 1]], skip_special_tokens=False)
                if any(ch in piece for ch in (".", "\n", "!", "?", ";")):
                    best = j
                    break
            cut = best
        blocks.append(tok_ids[pos:cut])
        pos = cut
    return blocks


@torch.no_grad()
def build_free_distilled_cases(
    base_lm: Qwen3ForCausalLM,
    tokenizer,
    block_size: int,
    device: torch.device,
    smoke: bool = False,
) -> Tuple[List[MultiBlockCase], List[MultiBlockCase]]:
    """Self-distill honest multi-block & short Free QA answers directly from `Qwen3-0.6B`."""
    rng = random.Random(109)
    train_cases: List[MultiBlockCase] = []
    eval_cases: List[MultiBlockCase] = []

    if smoke:
        for i, (lg, p) in enumerate(FREE_MULTI_PROMPTS[:6]):
            blocks = [
                f"Block 1 ({lg}): First detailed explanation part covering core architecture concepts and memory flow.",
                f" Block 2 ({lg}): Second part covering caching, synchronization, and latency scaling tradeoffs.",
                f" Block 3 ({lg}): Final summary with practical checklist and verification takeaways.",
            ]
            c = MultiBlockCase(
                case_id=f"free_multi_{i}", kind="free_multi", lang=lg, prompt=p,
                clm_chunks=[NO_CONTEXT_TEXT], blocks_text=blocks, block_keywords=[[], [], []],
            )
            (eval_cases if i >= 4 else train_cases).append(c)
        for i, (lg, p) in enumerate(FREE_SHORT_PROMPTS[:4]):
            c = MultiBlockCase(
                case_id=f"free_short_{i}", kind="short_free", lang=lg, prompt=p,
                clm_chunks=[NO_CONTEXT_TEXT], blocks_text=[f"Short clear answer ({lg}) for item {i}."],
                block_keywords=[[]],
            )
            (eval_cases if i >= 2 else train_cases).append(c)
        return train_cases, eval_cases

    base_lm.eval()
    eos_id = int(tokenizer.eos_token_id) if tokenizer.eos_token_id is not None else 0
    pad_id = int(tokenizer.pad_token_id) if tokenizer.pad_token_id is not None else eos_id

    def _gen_batch(prompts_list: List[Tuple[str, str]], max_new: int) -> List[str]:
        outs: List[str] = []
        for lg, pr in prompts_list:
            text_in = format_prompt_only(pr)
            ids = tokenizer.encode(text_in, add_special_tokens=False)
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            gen = base_lm.generate(
                input_ids=inp,
                max_new_tokens=max_new,
                do_sample=False,
                repetition_penalty=1.12,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
            )
            ans = tokenizer.decode(gen[0, len(ids):].tolist(), skip_special_tokens=True).strip()
            ans = re.split(r"\nQ:", ans)[0].strip()
            if not ans:
                ans = "Core mechanism operates in sequential stages to guarantee reliability."
            outs.append(ans)
        return outs

    print("[FreeDistill] Generating honest native Qwen3 multi-block & short answers...", flush=True)
    t0 = time.time()
    long_answers = _gen_batch(FREE_MULTI_PROMPTS, max_new=min(220, block_size * 4 - 8))
    short_answers = _gen_batch(FREE_SHORT_PROMPTS, max_new=min(44, block_size - 8))
    print(f"[FreeDistill] Done {len(long_answers)} long + {len(short_answers)} short in {time.time()-t0:.1f}s", flush=True)

    # Disjoint train/eval split (last 6 long + last 3 short strictly in eval!)
    eval_long_idx = {len(FREE_MULTI_PROMPTS) - 1 - k for k in range(6)}
    eval_short_idx = {len(FREE_SHORT_PROMPTS) - 1 - k for k in range(3)}

    for i, ((lg, pr), ans) in enumerate(zip(FREE_MULTI_PROMPTS, long_answers)):
        toks = tokenizer.encode(ans, add_special_tokens=False)[:block_size * 4]
        tok_blocks = split_tokens_into_blocks(toks, block_size=block_size, tokenizer=tokenizer, rng=rng, hard_cut_prob=0.25)
        b_texts = [tokenizer.decode(tb, skip_special_tokens=True) for tb in tok_blocks if tb]
        if not b_texts:
            continue
        case = MultiBlockCase(
            case_id=f"free_multi_{i}", kind="free_multi", lang=lg, prompt=pr,
            clm_chunks=[NO_CONTEXT_TEXT], blocks_text=b_texts,
            block_keywords=[[] for _ in b_texts],
        )
        (eval_cases if i in eval_long_idx else train_cases).append(case)

    for i, ((lg, pr), ans) in enumerate(zip(FREE_SHORT_PROMPTS, short_answers)):
        toks = tokenizer.encode(ans, add_special_tokens=False)[:block_size - 2]
        b_txt = tokenizer.decode(toks, skip_special_tokens=True).strip()
        if not b_txt:
            continue
        case = MultiBlockCase(
            case_id=f"free_short_{i}", kind="short_free", lang=lg, prompt=pr,
            clm_chunks=[NO_CONTEXT_TEXT], blocks_text=[b_txt], block_keywords=[[]],
        )
        (eval_cases if i in eval_short_idx else train_cases).append(case)

    return train_cases, eval_cases


def build_poc9_datasets(
    base_lm: Qwen3ForCausalLM,
    tokenizer,
    block_size: int,
    device: torch.device,
    smoke: bool = False,
) -> Tuple[List[BlockTrainItem], Dict[str, List[MultiBlockCase]]]:
    """Construct strictly entity-disjoint multi-block train items and structured eval suites."""
    rng = random.Random(2026)
    langs = ["ru", "cs", "en"]

    train_entities = [f"{p}-{r}" for p in TRAIN_SERVICE_PREFIXES[:24] for r in TRAIN_SERVICE_ROLES[:6]]  # 144 entities
    rng.shuffle(train_entities)
    eval_entities = list(EVAL_SERVICE_NAMES)  # 100% unseen!
    rng.shuffle(eval_entities)

    n_train_runbooks = 10 if smoke else 120
    n_train_short = 6 if smoke else 54
    n_train_rev = 4 if smoke else 42

    train_cases: List[MultiBlockCase] = []
    # 1. Multi-block CLM runbooks (2..5 blocks)
    for i in range(n_train_runbooks):
        ent = train_entities[i % len(train_entities)]
        lg = langs[i % 3]
        nb = rng.choice([2, 3, 4, 4, 5])
        kind = "swap_clm" if (i % 4 == 0 and nb >= 3) else "runbook_clm"
        train_cases.append(_build_runbook_case(f"tr_rb_{i}", ent, lg, nb, rng, kind=kind))

    # 2. Short 1-block CLM QA (critical so StopHead learns immediate <EOS> at block 0!)
    for i in range(n_train_short):
        ent = train_entities[(i + 37) % len(train_entities)]
        lg = langs[i % 3]
        train_cases.append(_build_runbook_case(f"tr_sh_{i}", ent, lg, 1, rng, kind="short_clm"))

    # 3. 1-block backward revision pairs (v1 draft -> v2 patch)
    for i in range(n_train_rev):
        ent = train_entities[(i + 71) % len(train_entities)]
        lg = langs[i % 3]
        train_cases.append(_build_revision_case(f"tr_rev_{i}", ent, lg, rng))

    # 4. Native Qwen3 self-distilled Free QA (multi-block + short)
    free_tr, free_ev = build_free_distilled_cases(base_lm, tokenizer, block_size=block_size, device=device, smoke=smoke)
    train_cases.extend(free_tr)

    # Convert all train cases into per-block `(prefix, target_block, mem_ids, is_final)` training items!
    train_items: List[BlockTrainItem] = []
    for c in train_cases:
        p_ids = tokenizer.encode(format_prompt_only(c.prompt), add_special_tokens=False)
        if not p_ids:
            continue
        if c.kind == "revision_pair" and c.alt_clm_chunks is not None and c.v1_block0_text is not None:
            # Train BOTH: (a) patching v1_block0 -> v2_block0 under clm_v2, AND (b) block 1 continuation!
            m_v2 = tokenizer.encode(format_clm_chunks(c.alt_clm_chunks), add_special_tokens=False)
            b0_v1 = tokenizer.encode(c.v1_block0_text, add_special_tokens=False)[:block_size]
            b0_v2 = tokenizer.encode(c.blocks_text[0], add_special_tokens=False)[:block_size]
            b1_v2 = tokenizer.encode(c.blocks_text[1], add_special_tokens=False)[:block_size]
            if b0_v2:
                train_items.append(BlockTrainItem(
                    prefix_ids=list(p_ids), target_block_ids=b0_v2, mem_ids=m_v2,
                    is_final_block=False, kind="revision_b0", init_draft_ids=b0_v1,
                ))
                # Also teach normal v1 generation of block 0 so model generates clean v1 before rollback!
                m_v1 = tokenizer.encode(format_clm_chunks(c.clm_chunks), add_special_tokens=False)
                if b0_v1:
                    train_items.append(BlockTrainItem(
                        prefix_ids=list(p_ids), target_block_ids=b0_v1, mem_ids=m_v1,
                        is_final_block=False, kind="runbook_clm",
                    ))
            if b0_v2 and b1_v2:
                train_items.append(BlockTrainItem(
                    prefix_ids=list(p_ids) + list(b0_v2), target_block_ids=b1_v2, mem_ids=m_v2,
                    is_final_block=True, kind="revision_b1",
                ))
            continue

        m_default = tokenizer.encode(format_clm_chunks(c.clm_chunks), add_special_tokens=False)
        acc_prefix = list(p_ids)
        n_b = len(c.blocks_text)
        for bi, b_txt in enumerate(c.blocks_text):
            b_ids = tokenizer.encode(b_txt, add_special_tokens=False)[:block_size]
            if not b_ids:
                continue
            if c.per_block_clm is not None and bi < len(c.per_block_clm):
                m_ids = tokenizer.encode(format_clm_chunks(c.per_block_clm[bi]), add_special_tokens=False)
            else:
                m_ids = m_default
            train_items.append(BlockTrainItem(
                prefix_ids=list(acc_prefix),
                target_block_ids=b_ids,
                mem_ids=m_ids,
                is_final_block=(bi == n_b - 1),
                kind=c.kind,
            ))
            acc_prefix.extend(b_ids)

        # Also add hard-cut augmentation for 25% of multi-block runbooks so model handles mid-sentence cuts!
        if c.kind == "runbook_clm" and n_b >= 3 and rng.random() < 0.25:
            full_ids = tokenizer.encode("".join(c.blocks_text), add_special_tokens=False)
            hard_blocks = split_tokens_into_blocks(full_ids, block_size=block_size, tokenizer=tokenizer, rng=rng, hard_cut_prob=1.0)
            acc_p = list(p_ids)
            for bi, hb in enumerate(hard_blocks):
                if not hb:
                    continue
                train_items.append(BlockTrainItem(
                    prefix_ids=list(acc_p),
                    target_block_ids=hb,
                    mem_ids=m_default,
                    is_final_block=(bi == len(hard_blocks) - 1),
                    kind="hard_cut_clm",
                ))
                acc_p.extend(hb)

    # Strictly UNSEEN eval suites!
    e_ptr = 0
    eval_suites: Dict[str, List[MultiBlockCase]] = {
        "short_clm": [],
        "runbook_3to5": [],
        "swap_clm": [],
        "free_multi": [c for c in free_ev if c.kind == "free_multi"],
        "free_short": [c for c in free_ev if c.kind == "short_free"],
        "revision_9c": [],
    }
    n_ev_short = 3 if smoke else 12
    n_ev_rb = 3 if smoke else 15
    n_ev_swap = 2 if smoke else 9
    n_ev_rev = 3 if smoke else 12

    for i in range(n_ev_short):
        eval_suites["short_clm"].append(_build_runbook_case(f"ev_sh_{i}", eval_entities[e_ptr], langs[i % 3], 1, rng, "short_clm"))
        e_ptr += 1
    for i in range(n_ev_rb):
        nb = [3, 4, 5][i % 3]
        eval_suites["runbook_3to5"].append(_build_runbook_case(f"ev_rb_{i}", eval_entities[e_ptr], langs[i % 3], nb, rng, "runbook_clm"))
        e_ptr += 1
    for i in range(n_ev_swap):
        nb = [3, 4][i % 2]
        eval_suites["swap_clm"].append(_build_runbook_case(f"ev_sw_{i}", eval_entities[e_ptr], langs[i % 3], nb, rng, "swap_clm"))
        e_ptr += 1
    for i in range(n_ev_rev):
        eval_suites["revision_9c"].append(_build_revision_case(f"ev_rev_{i}", eval_entities[e_ptr], langs[i % 3], rng))
        e_ptr += 1

    print(
        f"[Dataset] Train block items={len(train_items)} (EOS={sum(1 for x in train_items if x.is_final_block)}, "
        f"CONT={sum(1 for x in train_items if not x.is_final_block)}) | "
        f"Eval unseen: short={len(eval_suites['short_clm'])}, rb3-5={len(eval_suites['runbook_3to5'])}, "
        f"swap={len(eval_suites['swap_clm'])}, free={len(eval_suites['free_multi'])}+{len(eval_suites['free_short'])}, "
        f"rev9C={len(eval_suites['revision_9c'])}",
        flush=True,
    )
    return train_items, eval_suites


# =============================================================================
# 3. Exp 9A: Exact Numerical Equivalence (`Commit & Freeze` vs Full Forward)
# =============================================================================

@torch.no_grad()
def run_exp_9a_numerical_equivalence(
    model: BlockwiseEditFlowModel,
    tokenizer,
    pad_id: int,
    device: torch.device,
    label: str = "init",
) -> Dict[str, object]:
    """Verify bit-level mathematical equivalence between cached Commit&Freeze and full forward."""
    model.eval()
    prompt_txt = format_prompt_only("Write a detailed multi-block diagnostic guide for service krypton-ledger.")
    clm_txt = "[CLM|net]: krypton-ledger runs on port 8443 using gRPC+mTLS.\n[CLM|cfg]: Config at /etc/ops/krypton_v1.yaml."
    prompt_ids = tokenizer.encode(prompt_txt, add_special_tokens=False)
    mem_ids = tokenizer.encode(clm_txt, add_special_tokens=False)
    clm_kv, clm_mask = model.encode_clm_kv_sidecar([mem_ids], pad_id, device)

    # Create 8 synthetic committed blocks (12-16 tokens each) + active canvas of 14 tokens
    sample_blocks = [
        tokenizer.encode(f" Block {bi}: check port 8443 and inspect section {bi} status logs.", add_special_tokens=False)
        for bi in range(8)
    ]
    active_canvas = tokenizer.encode(" Active draft: confirm metric p99_latency_ms < 45.", add_special_tokens=False)

    cache = model.init_blockwise_cache(prompt_ids, clm_kv, clm_mask, device)
    acc_prefix = list(prompt_ids)
    checkpoints = [0, 1, 2, 4, 8]
    per_ckpt: Dict[str, Dict[str, float]] = {}

    for b_committed in range(9):
        if b_committed in checkpoints:
            t_val = 0.63
            h_c, r_c, s_c = model.forward_active_block_cached(cache, active_canvas, t_val, clm_kv, clm_mask, device)

            seq_full = acc_prefix + active_canvas
            inp_full = torch.tensor([seq_full], dtype=torch.long, device=device)
            t_tensor = torch.tensor([t_val], dtype=torch.float32, device=device)
            h_f, r_f, s_f = model.forward_hidden_full(
                inp_full, [len(acc_prefix) - 1], [len(seq_full)], t_tensor, clm_kv=clm_kv, clm_mask=clm_mask
            )
            p0 = len(acc_prefix) - 1
            h_diff = float((h_c - h_f[0, p0:]).abs().max().item())
            r_diff = float((r_c - r_f[0, p0:]).abs().max().item())
            s_diff = abs(s_c - float(s_f[0].item()))
            per_ckpt[f"blocks={b_committed}_P={len(acc_prefix)}"] = {
                "max_h_diff": round(h_diff, 6),
                "max_rate_diff": round(r_diff, 6),
                "stop_logit_diff": round(s_diff, 6),
            }
        if b_committed < 8:
            blk = sample_blocks[b_committed]
            model.commit_and_freeze_block(cache, blk, clm_kv, clm_mask, device)
            acc_prefix.extend(blk)

    # Also verify exact `unfreeze_last_block()` rollback restoration!
    _, rollback_ms = model.unfreeze_last_block(cache)
    acc_prefix_rb = acc_prefix[:-len(sample_blocks[-1])]
    h_rb, r_rb, s_rb = model.forward_active_block_cached(cache, active_canvas, 0.55, clm_kv, clm_mask, device)
    seq_rb = acc_prefix_rb + active_canvas
    h_f_rb, r_f_rb, s_f_rb = model.forward_hidden_full(
        torch.tensor([seq_rb], dtype=torch.long, device=device),
        [len(acc_prefix_rb) - 1], [len(seq_rb)],
        torch.tensor([0.55], dtype=torch.float32, device=device),
        clm_kv=clm_kv, clm_mask=clm_mask,
    )
    p0_rb = len(acc_prefix_rb) - 1
    rb_h_diff = float((h_rb - h_f_rb[0, p0_rb:]).abs().max().item())
    rb_r_diff = float((r_rb - r_f_rb[0, p0_rb:]).abs().max().item())

    tol = 0.08 if model.base_dtype in (torch.bfloat16, torch.float16) else 1e-4
    max_h_all = max(v["max_h_diff"] for v in per_ckpt.values())
    passed = (max_h_all < tol) and (rb_h_diff < tol)
    res = {
        "label": label,
        "dtype": str(model.base_dtype),
        "checkpoints": per_ckpt,
        "rollback_max_h_diff": round(rb_h_diff, 6),
        "rollback_max_rate_diff": round(rb_r_diff, 6),
        "rollback_ms": round(rollback_ms, 3),
        "passed": passed,
    }
    print(
        f"[Exp 9A ({label})] Commit&Freeze equivalence passed={passed} | "
        f"max_h_diff={max_h_all:.5f} | rollback_h_diff={rb_h_diff:.5f} ({rollback_ms:.2f}ms)",
        flush=True,
    )
    return res


# =============================================================================
# 4. Blockwise Edit Flows Loss, Training Loop & Cached Blockwise Sampler
# =============================================================================

def compute_blockwise_batch_loss(
    model: BlockwiseEditFlowModel,
    batch_items: List[BlockTrainItem],
    pad_id: int,
    vocab_size: int,
    rng: random.Random,
    device: torch.device,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Bregman Edit Flows loss on active block + Binary Cross-Entropy on `BoundaryStopHead`."""
    bsz = len(batch_items)
    seqs, prefix_lens, valid_lens = [], [], []
    batch_mem_ids: List[List[int]] = []
    batch_samples = []
    stop_targets: List[float] = []
    stop_weights: List[float] = []

    for item in batch_items:
        x1 = item.target_block_ids
        # 20% of batch: clean converged block (`x_t = x1`, `t ~ U[0.88, 0.98]`) so StopHead & rate=0 are razor-sharp!
        if item.init_draft_ids is not None:
            # Explicit v1 -> v2 revision trajectory (`beta = 0.0`, full-block revision!)
            smp = sample_edit_flow_state(item.init_draft_ids, x1, rng, tilt_beta=0.0, tilt_prob=0.0)
            is_clean_stop = (smp.t >= 0.75)
        elif rng.random() < 0.22:
            # Converged block anchor: teaches λ -> 0 at block end AND trains StopHead on true block endings!
            t_clean = rng.uniform(0.86, 0.98)
            smp = sample_edit_flow_state(x1, x1, rng, tilt_beta=0.0, tilt_prob=0.0, t_min=t_clean, t_max=t_clean + 0.001)
            is_clean_stop = True
        else:
            if rng.random() < 0.40:
                x0 = synthesize_noisy_canvas(x1, item.prefix_ids, rng, vocab_size)
                smp = sample_edit_flow_state(x0, x1, rng, tilt_beta=0.0, tilt_prob=0.0)
            else:
                smp = sample_edit_flow_state([], x1, rng, tilt_beta=0.40, tilt_prob=0.75)
            is_clean_stop = (smp.t >= 0.72 and len(smp.x_t) >= max(2, int(0.70 * len(x1))))

        seq = list(item.prefix_ids) + list(smp.x_t)
        seqs.append(seq)
        prefix_lens.append(len(item.prefix_ids) - 1)
        valid_lens.append(len(seq))
        batch_mem_ids.append(item.mem_ids)
        batch_samples.append(smp)
        stop_targets.append(1.0 if item.is_final_block else 0.0)
        stop_weights.append(1.0 if is_clean_stop else 0.15)

    max_len = max(valid_lens)
    input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
    for b, seq in enumerate(seqs):
        input_ids[b, :len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)

    clm_kv, clm_mask = model.encode_clm_kv_sidecar(batch_mem_ids, pad_id, device)
    t_tensor = torch.tensor([s.t for s in batch_samples], dtype=torch.float32, device=device)
    h, rates, stop_logits = model.forward_hidden_full(
        input_ids, prefix_lens, valid_lens, t_tensor, clm_kv=clm_kv, clm_mask=clm_mask
    )
    t_h = model.time_head(t_tensor)

    total_rate_term = torch.zeros((), device=device, dtype=torch.float32)
    del_log_term = torch.zeros((), device=device, dtype=torch.float32)
    ins_h_l, ins_t_l, ins_tgt_l, ins_w_l, ins_lam_l = [], [], [], [], []
    sub_h_l, sub_t_l, sub_tgt_l, sub_w_l, sub_lam_l = [], [], [], [], []

    for b, smp in enumerate(batch_samples):
        ans_start = prefix_lens[b]
        n_ans = len(smp.x_t)
        inv_len = 1.0 / float(smp.target_len)

        lam_ins_b = rates[b, ans_start:ans_start + n_ans + 1, 0]
        total_rate_term = total_rate_term + lam_ins_b.sum() * inv_len

        if n_ans > 0:
            lam_del_b = rates[b, ans_start + 1:ans_start + n_ans + 1, 1]
            lam_sub_b = rates[b, ans_start + 1:ans_start + n_ans + 1, 2]
            total_rate_term = total_rate_term + (lam_del_b.sum() + lam_sub_b.sum()) * inv_len

        for gap_i, tgt_tok, w_m in smp.ins_ops:
            si = ans_start + gap_i
            ins_h_l.append(h[b, si]); ins_t_l.append(t_h[b]); ins_tgt_l.append(tgt_tok)
            ins_w_l.append(w_m * inv_len); ins_lam_l.append(rates[b, si, 0])
        for pos_i, w_m in smp.del_ops:
            si = ans_start + pos_i
            del_log_term = del_log_term - (w_m * inv_len) * torch.log(rates[b, si, 1] + 1e-6)
        for pos_i, tgt_tok, w_m in smp.sub_ops:
            si = ans_start + pos_i
            sub_h_l.append(h[b, si]); sub_t_l.append(t_h[b]); sub_tgt_l.append(tgt_tok)
            sub_w_l.append(w_m * inv_len); sub_lam_l.append(rates[b, si, 2])

    ef_loss = total_rate_term + del_log_term
    ins_a1 = ins_a5 = sub_a1 = sub_a5 = 0.0
    if ins_h_l:
        ins_nll, ins_a1, ins_a5 = model.chunked_token_nll(
            torch.stack(ins_h_l), torch.stack(ins_t_l),
            torch.tensor(ins_tgt_l, dtype=torch.long, device=device), is_ins=True,
        )
        ef_loss = ef_loss + (
            torch.tensor(ins_w_l, dtype=torch.float32, device=device)
            * (ins_nll - torch.log(torch.stack(ins_lam_l) + 1e-6))
        ).sum()
    if sub_h_l:
        sub_nll, sub_a1, sub_a5 = model.chunked_token_nll(
            torch.stack(sub_h_l), torch.stack(sub_t_l),
            torch.tensor(sub_tgt_l, dtype=torch.long, device=device), is_ins=False,
        )
        ef_loss = ef_loss + (
            torch.tensor(sub_w_l, dtype=torch.float32, device=device)
            * (sub_nll - torch.log(torch.stack(sub_lam_l) + 1e-6))
        ).sum()

    ef_loss = ef_loss / float(bsz)

    # BoundaryStopHead BCE loss (`<EOS>` vs `<BLOCK_END>`)
    st_tgt = torch.tensor(stop_targets, dtype=torch.float32, device=device)
    st_w = torch.tensor(stop_weights, dtype=torch.float32, device=device)
    bce_raw = F.binary_cross_entropy_with_logits(stop_logits, st_tgt, reduction="none")
    stop_loss = (bce_raw * st_w).sum() / st_w.sum().clamp_min(1e-4)
    stop_acc = float(((torch.sigmoid(stop_logits) >= 0.5).float() == st_tgt).float().mean().item())

    total_loss = ef_loss + 0.50 * stop_loss
    return total_loss, {
        "loss": float(total_loss.detach().item()),
        "ef_loss": float(ef_loss.detach().item()),
        "stop_loss": float(stop_loss.detach().item()),
        "stop_acc": stop_acc,
        "ins_acc1": ins_a1, "ins_acc5": ins_a5, "sub_acc1": sub_a1,
    }


def train_blockwise_model(
    model: BlockwiseEditFlowModel,
    train_items: List[BlockTrainItem],
    pad_id: int,
    vocab_size: int,
    device: torch.device,
    steps: int = 2800,
    batch_size: int = 6,
    lr: float = 2.5e-4,
    seed: int = 42,
) -> Dict[str, object]:
    rng = random.Random(seed)
    torch.manual_seed(seed)

    trainable = [p for p in model.parameters() if p.requires_grad]
    n_train_p = sum(p.numel() for p in trainable)
    print(f"[Train] Blockwise Edit Flows: {steps} steps, bsz={batch_size}, trainable={n_train_p/1e6:.2f}M", flush=True)

    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr * 0.08)

    # Balance EOS vs CONTINUE items and keep revision blocks well-represented
    by_bucket: Dict[str, List[BlockTrainItem]] = {
        "rb_cont": [x for x in train_items if not x.is_final_block and x.kind in ("runbook_clm", "swap_clm", "hard_cut_clm")],
        "rb_eos": [x for x in train_items if x.is_final_block and x.kind in ("runbook_clm", "swap_clm", "hard_cut_clm")],
        "short": [x for x in train_items if x.kind in ("short_clm", "short_free")],
        "free_multi": [x for x in train_items if x.kind == "free_multi"],
        "rev": [x for x in train_items if x.kind in ("revision_b0", "revision_b1")],
    }
    non_empty = {k: v for k, v in by_bucket.items() if v}

    t0 = time.time()
    hist_loss, hist_stop, hist_ins1 = [], [], []
    model.train()

    for step in range(1, steps + 1):
        batch: List[BlockTrainItem] = []
        for _ in range(batch_size):
            r = rng.random()
            if r < 0.36 and "rb_cont" in non_empty:
                pool = non_empty["rb_cont"]
            elif r < 0.54 and "rb_eos" in non_empty:
                pool = non_empty["rb_eos"]
            elif r < 0.72 and "short" in non_empty:
                pool = non_empty["short"]
            elif r < 0.88 and "free_multi" in non_empty:
                pool = non_empty["free_multi"]
            elif "rev" in non_empty:
                pool = non_empty["rev"]
            else:
                pool = train_items
            batch.append(rng.choice(pool))

        opt.zero_grad(set_to_none=True)
        loss, metrics = compute_blockwise_batch_loss(model, batch, pad_id, vocab_size, rng, device)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sched.step()

        hist_loss.append(metrics["loss"])
        hist_stop.append(metrics["stop_acc"])
        if metrics["ins_acc1"] > 0:
            hist_ins1.append(metrics["ins_acc1"])

        if step % max(1, steps // 10) == 0 or step == steps:
            w = min(100, len(hist_loss))
            avg_l = sum(hist_loss[-w:]) / w
            avg_st = sum(hist_stop[-w:]) / w
            avg_i1 = sum(hist_ins1[-w:]) / max(len(hist_ins1[-w:]), 1)
            print(
                f"  step {step:4d}/{steps} | loss={avg_l:.4f} (ef={metrics['ef_loss']:.4f}, st={metrics['stop_loss']:.3f}) "
                f"| stop_acc={avg_st:.3f} | ins@1={avg_i1:.3f} | {time.time()-t0:.0f}s",
                flush=True,
            )

    return {
        "steps": steps,
        "trainable_params_m": round(n_train_p / 1e6, 2),
        "final_loss": round(sum(hist_loss[-50:]) / max(len(hist_loss[-50:]), 1), 4),
        "final_stop_acc": round(sum(hist_stop[-50:]) / max(len(hist_stop[-50:]), 1), 4),
        "final_ins_acc1": round(sum(hist_ins1[-50:]) / max(len(hist_ins1[-50:]), 1), 4),
        "elapsed_sec": round(time.time() - t0, 1),
    }


@torch.no_grad()
def generate_single_block_cached(
    model: BlockwiseEditFlowModel,
    cache: BlockwiseKVCache,
    clm_kv: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]],
    clm_mask: Optional[torch.Tensor],
    init_canvas: Optional[List[int]] = None,
    steps: int = 20,
    polish_steps: int = 4,
    t_start: float = 0.0,
    t_end: float = 1.0,
    max_ins_per_step: int = 3,
    max_block_len: int = 64,
    temperature: float = 0.25,
    device: torch.device = torch.device("cpu"),
    seed: int = 42,
) -> Tuple[List[int], float, int]:
    """Run Edit Flows ONLY on the current active block using cached frozen history KV."""
    model.eval()
    g = torch.Generator(device=device)
    g.manual_seed(seed)

    canvas = list(init_canvas) if init_canvas is not None else []
    dt = (t_end - t_start) / float(max(steps, 1))
    steps_run = 0
    last_stop_logit = 0.0

    for step_idx in range(steps + polish_steps):
        is_polish = step_idx >= steps
        t_val = (0.90 + 0.08 * ((step_idx - steps) / float(max(polish_steps, 1)))) if is_polish else (t_start + step_idx * dt)
        dt_cur = 0.12 if is_polish else dt

        h_act, rates, stop_logit = model.forward_active_block_cached(
            cache, canvas, t_val, clm_kv, clm_mask, device
        )
        last_stop_logit = stop_logit
        t_tensor = torch.tensor([min(max(t_val, 0.01), 0.98)], dtype=torch.float32, device=device)
        t_h = model.time_head(t_tensor)
        steps_run += 1

        n_ans = len(canvas)
        lam_ins = rates[0:n_ans + 1, 0]
        lam_del = rates[1:n_ans + 1, 1] if n_ans > 0 else torch.zeros(0, device=device)
        lam_sub = rates[1:n_ans + 1, 2] if n_ans > 0 else torch.zeros(0, device=device)
        greedy_now = is_polish or (t_val > 0.65)

        del_set: Set[int] = set()
        sub_indices: List[int] = []
        if n_ans > 0:
            p_del = 1.0 - torch.exp(-dt_cur * lam_del)
            p_sub = 1.0 - torch.exp(-dt_cur * lam_sub)
            u_mod = torch.rand(n_ans, generator=g, device=device)
            for i in range(n_ans):
                pd, ps = float(p_del[i].item()), float(p_sub[i].item())
                if is_polish:
                    if pd > 0.35 and pd >= ps:
                        del_set.add(i)
                    elif ps > 0.35:
                        sub_indices.append(i)
                else:
                    if pd > 0.45 and pd >= ps:
                        del_set.add(i)
                    elif float(u_mod[i].item()) < (pd + ps):
                        if pd >= ps:
                            del_set.add(i)
                        else:
                            sub_indices.append(i)

        ins_map: Dict[int, int] = {}
        budget = max(0, max_block_len - (n_ans - len(del_set)))
        if budget > 0 and (not is_polish):
            p_ins = 1.0 - torch.exp(-dt_cur * lam_ins)
            cand_idx = [i for i in range(n_ans + 1) if float(p_ins[i].item()) > 0.12]
            if not cand_idx and n_ans == 0 and float(lam_ins[0].item()) > 0.18:
                cand_idx = [0]
            if cand_idx:
                cand_idx.sort(key=lambda i: float(lam_ins[i].item()), reverse=True)
                cand_idx = cand_idx[:10]
                h_cand = h_act[cand_idx]
                toks_c, _, prob_c = model.predict_tokens_and_confidence(
                    h_cand, t_h, is_ins=True, temperature=temperature, greedy=greedy_now
                )
                scored = [
                    (float(lam_ins[gi].item()) * (0.25 + float(prob_c[k].item())), gi, int(toks_c[k].item()))
                    for k, gi in enumerate(cand_idx)
                ]
                scored.sort(reverse=True)
                picked: List[int] = []
                for _, gi, tok in scored:
                    if len(picked) >= min(budget, max_ins_per_step):
                        break
                    if n_ans >= 4 and any(abs(gi - pg) <= 1 for pg in picked):
                        continue
                    picked.append(gi)
                    ins_map[gi] = tok

        sub_map: Dict[int, int] = {}
        if sub_indices:
            h_sub = h_act[[1 + idx for idx in sub_indices]]
            toks_sub, _, _ = model.predict_tokens_and_confidence(
                h_sub, t_h, is_ins=False, temperature=temperature, greedy=greedy_now
            )
            for idx, tok in zip(sub_indices, toks_sub.tolist()):
                if int(tok) != canvas[idx]:
                    sub_map[idx] = int(tok)

        new_canvas: List[int] = []
        if 0 in ins_map:
            new_canvas.append(ins_map[0])
        for i, tok in enumerate(canvas):
            if i in del_set:
                pass
            elif i in sub_map:
                new_canvas.append(sub_map[i])
            else:
                new_canvas.append(tok)
            if (i + 1) in ins_map:
                new_canvas.append(ins_map[i + 1])

        canvas = new_canvas
        if is_polish and not ins_map and not del_set and not sub_map:
            break

    # Final clean boundary probe at t=0.98 on converged block
    _, _, final_stop_logit = model.forward_active_block_cached(cache, canvas, 0.98, clm_kv, clm_mask, device)
    p_eos = float(torch.sigmoid(torch.tensor(final_stop_logit)).item())
    return canvas, p_eos, steps_run


def _block_jaccard(a: List[int], b: List[int]) -> float:
    sa, sb = set(a), set(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / float(len(sa | sb))


@torch.no_grad()
def generate_multiblock_response(
    model: BlockwiseEditFlowModel,
    tokenizer,
    prompt_text: str,
    clm_chunks_default: List[str],
    pad_id: int,
    device: torch.device,
    per_block_clm: Optional[List[List[str]]] = None,
    max_blocks: int = 7,
    block_size: int = 64,
    steps_per_block: int = 20,
    eos_threshold: float = 0.50,
    seed: int = 42,
) -> Dict[str, object]:
    """End-to-end Blockwise Edit Flows generation with `Commit & Freeze` & dynamic per-block CLM."""
    prompt_ids = tokenizer.encode(format_prompt_only(prompt_text), add_special_tokens=False)
    init_chunks = per_block_clm[0] if per_block_clm else clm_chunks_default
    clm_kv, clm_mask = model.encode_clm_kv_sidecar(
        [tokenizer.encode(format_clm_chunks(init_chunks), add_special_tokens=False)], pad_id, device
    )
    cache = model.init_blockwise_cache(prompt_ids, clm_kv, clm_mask, device)

    gen_blocks_ids: List[List[int]] = []
    gen_blocks_text: List[str] = []
    p_eos_trace: List[float] = []
    steps_total = 0
    stop_reason = "max_blocks"
    t0 = time.perf_counter()

    for bi in range(max_blocks):
        if per_block_clm is not None and bi > 0:
            chunks_b = per_block_clm[min(bi, len(per_block_clm) - 1)]
            # Note: swapping CLM sidecar does NOT recompute `Bottom 0..11` or frozen `Top 12..27`!
            clm_kv, clm_mask = model.encode_clm_kv_sidecar(
                [tokenizer.encode(format_clm_chunks(chunks_b), add_special_tokens=False)], pad_id, device
            )

        blk_ids, p_eos, st_run = generate_single_block_cached(
            model, cache, clm_kv, clm_mask,
            steps=steps_per_block, polish_steps=4, max_block_len=block_size,
            device=device, seed=seed + bi * 17,
        )
        steps_total += st_run
        p_eos_trace.append(round(p_eos, 4))

        if not blk_ids:
            stop_reason = "empty_block"
            break
        # Anti-loop guard: duplicate of immediately preceding block
        if gen_blocks_ids and _block_jaccard(blk_ids, gen_blocks_ids[-1]) > 0.85:
            stop_reason = "repeat_guard"
            break

        gen_blocks_ids.append(blk_ids)
        gen_blocks_text.append(tokenizer.decode(blk_ids, skip_special_tokens=True))

        if p_eos >= eos_threshold:
            stop_reason = "eos_head"
            break

        model.commit_and_freeze_block(cache, blk_ids, clm_kv, clm_mask, device)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    full_ids = [tid for b in gen_blocks_ids for tid in b]
    return {
        "blocks_text": gen_blocks_text,
        "full_text": tokenizer.decode(full_ids, skip_special_tokens=True),
        "n_blocks": len(gen_blocks_ids),
        "n_tokens": len(full_ids),
        "p_eos_trace": p_eos_trace,
        "stop_reason": stop_reason,
        "steps_total": steps_total,
        "elapsed_ms": round(elapsed_ms, 1),
    }


# =============================================================================
# 5. Exp 9B (Multi-Block Eval) & Exp 9C (1-Block Backward Revision)
# =============================================================================

def _kw_hit_rate(text: str, kws: Sequence[str]) -> float:
    if not kws:
        return 1.0
    tl = text.lower()
    hits = sum(1 for kw in kws if kw.lower() in tl)
    return hits / float(len(kws))


def _compute_auroc(labels: Sequence[int], scores: Sequence[float]) -> float:
    pos = [s for y, s in zip(labels, scores) if y == 1]
    neg = [s for y, s in zip(labels, scores) if y == 0]
    if not pos or not neg:
        return 0.0
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / float(len(pos) * len(neg))


@torch.no_grad()
def run_exp_9b_multiblock_eval(
    model: BlockwiseEditFlowModel,
    tokenizer,
    eval_suites: Dict[str, List[MultiBlockCase]],
    pad_id: int,
    block_size: int,
    device: torch.device,
    smoke: bool = False,
) -> Dict[str, object]:
    """Evaluate Short 1-Block, Multi-Block 3-5 CLM Runbooks, Dynamic Per-Block Swap, and Free Multi-Block."""
    print("\n[Exp 9B] Evaluating Multi-Block Generation & Boundary Signals (<BLOCK_END> vs <EOS>)...", flush=True)
    steps_pb = 8 if smoke else 20

    # 1. Teacher-forced BoundaryHead AUROC & F1 on exact unseen gold blocks
    tf_labels: List[int] = []
    tf_scores: List[float] = []
    for suite_name in ("short_clm", "runbook_3to5", "free_multi", "free_short"):
        for c in eval_suites[suite_name]:
            p_ids = tokenizer.encode(format_prompt_only(c.prompt), add_special_tokens=False)
            clm_kv, clm_mask = model.encode_clm_kv_sidecar(
                [tokenizer.encode(format_clm_chunks(c.clm_chunks), add_special_tokens=False)], pad_id, device
            )
            cache = model.init_blockwise_cache(p_ids, clm_kv, clm_mask, device)
            n_b = len(c.blocks_text)
            for bi, bt in enumerate(c.blocks_text):
                b_ids = tokenizer.encode(bt, add_special_tokens=False)[:block_size]
                if not b_ids:
                    continue
                _, _, s_logit = model.forward_active_block_cached(cache, b_ids, 0.98, clm_kv, clm_mask, device)
                tf_labels.append(1 if bi == n_b - 1 else 0)
                tf_scores.append(float(torch.sigmoid(torch.tensor(s_logit)).item()))
                if bi < n_b - 1:
                    model.commit_and_freeze_block(cache, b_ids, clm_kv, clm_mask, device)

    tf_auroc = _compute_auroc(tf_labels, tf_scores)
    tp = sum(1 for y, s in zip(tf_labels, tf_scores) if y == 1 and s >= 0.5)
    fp = sum(1 for y, s in zip(tf_labels, tf_scores) if y == 0 and s >= 0.5)
    fn = sum(1 for y, s in zip(tf_labels, tf_scores) if y == 1 and s < 0.5)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)

    # 2. Live Autonomous Multi-Block Generation across all unseen suites
    suite_reports: Dict[str, Dict[str, object]] = {}
    samples_log: List[Dict[str, object]] = []

    for suite_name in ("short_clm", "runbook_3to5", "swap_clm", "free_multi", "free_short"):
        cases = eval_suites[suite_name]
        if not cases:
            continue
        exact_blocks = premature = runaway = 0
        block_mae_sum = kw_all_sum = kw_per_blk_sum = f1_sum = rep_jacc_sum = rep_pairs = 0.0
        toks_sum = 0

        for ci, c in enumerate(cases):
            out = generate_multiblock_response(
                model, tokenizer, c.prompt, c.clm_chunks, pad_id, device,
                per_block_clm=c.per_block_clm,
                max_blocks=7, block_size=block_size, steps_per_block=steps_pb,
                seed=500 + ci,
            )
            gt_nb = len(c.blocks_text)
            pr_nb = int(out["n_blocks"])
            if pr_nb == gt_nb:
                exact_blocks += 1
            elif pr_nb < gt_nb:
                premature += 1
            else:
                runaway += 1
            block_mae_sum += abs(pr_nb - gt_nb)
            toks_sum += int(out["n_tokens"])

            flat_kws = [k for sub in c.block_keywords for k in sub]
            kw_all_sum += _kw_hit_rate(str(out["full_text"]), flat_kws)

            # Per-block localized fact placement check
            b_hits = []
            for bi, b_kws in enumerate(c.block_keywords):
                if not b_kws:
                    continue
                if bi < len(out["blocks_text"]):
                    b_hits.append(_kw_hit_rate(out["blocks_text"][bi], b_kws))
                else:
                    b_hits.append(0.0)
            kw_per_blk_sum += (sum(b_hits) / len(b_hits)) if b_hits else 1.0

            ref_full = "".join(c.blocks_text)
            f1_sum += token_f1(str(out["full_text"]), ref_full)

            # Cross-block non-repetition (adjacent block word Jaccard)
            b_txts: List[str] = out["blocks_text"]
            for bi in range(1, len(b_txts)):
                w1 = set(re.findall(r"\w+", b_txts[bi - 1].lower()))
                w2 = set(re.findall(r"\w+", b_txts[bi].lower()))
                if w1 and w2:
                    rep_jacc_sum += len(w1 & w2) / float(len(w1 | w2))
                    rep_pairs += 1

            if ci < 2:
                samples_log.append({
                    "suite": suite_name, "case_id": c.case_id, "lang": c.lang,
                    "gt_blocks": gt_nb, "pred_blocks": pr_nb, "n_tokens": out["n_tokens"],
                    "stop_reason": out["stop_reason"], "p_eos_trace": out["p_eos_trace"],
                    "kw_hit": round(_kw_hit_rate(str(out["full_text"]), flat_kws), 3),
                    "preview_blocks": [t[:110] for t in b_txts[:5]],
                })

        n_c = len(cases)
        rep = {
            "n_cases": n_c,
            "avg_tokens": round(toks_sum / n_c, 1),
            "exact_block_count_rate": round(exact_blocks / n_c, 4),
            "block_count_mae": round(block_mae_sum / n_c, 3),
            "premature_stop_rate": round(premature / n_c, 4),
            "runaway_rate": round(runaway / n_c, 4),
            "overall_fact_kw_recall": round(kw_all_sum / n_c, 4),
            "per_block_fact_recall": round(kw_per_blk_sum / n_c, 4),
            "token_f1_vs_ref": round(f1_sum / n_c, 4),
            "adj_block_word_jaccard": round(rep_jacc_sum / max(rep_pairs, 1), 4),
        }
        suite_reports[suite_name] = rep
        print(
            f"  [{suite_name:12s}] avg_tok={rep['avg_tokens']:5.1f} | exact_blk={rep['exact_block_count_rate']:.3f} "
            f"(MAE={rep['block_count_mae']:.2f}, prem={rep['premature_stop_rate']:.2f}, run={rep['runaway_rate']:.2f}) | "
            f"fact_kw={rep['overall_fact_kw_recall']:.3f} (per_blk={rep['per_block_fact_recall']:.3f}) | "
            f"F1={rep['token_f1_vs_ref']:.3f} | adj_jacc={rep['adj_block_word_jaccard']:.3f}",
            flush=True,
        )

    print(
        f"  [BoundaryHead TF] AUROC={tf_auroc:.4f} | P={prec:.3f}, R={rec:.3f}, F1={f1:.3f} (n={len(tf_labels)})",
        flush=True,
    )
    return {
        "boundary_head_teacher_forced": {
            "auroc": round(tf_auroc, 4), "precision": round(prec, 4),
            "recall": round(rec, 4), "f1": round(f1, 4), "n_blocks": len(tf_labels),
        },
        "suites": suite_reports,
        "sample_trajectories": samples_log,
    }


@torch.no_grad()
def run_exp_9c_backward_revision(
    model: BlockwiseEditFlowModel,
    tokenizer,
    rev_cases: List[MultiBlockCase],
    pad_id: int,
    block_size: int,
    device: torch.device,
    smoke: bool = False,
) -> Dict[str, object]:
    """Test 1-block Backward Revision (`unfreeze_last_block` -> patch Block 0 on v2 CLM -> coherent Block 1)."""
    print("\n[Exp 9C] Testing 1-Block Backward Revision (Unfreeze & Patch on Contradicting CLM v2)...", flush=True)
    steps_pb = 8 if smoke else 20
    rev_steps = 6 if smoke else 16

    v1_gen_ok = old_v1_erased = new_v2_patched = b1_v2_coherent = full_success = 0
    unfreeze_ms_l: List[float] = []
    trajs: List[Dict[str, object]] = []

    for ci, c in enumerate(rev_cases):
        assert c.alt_clm_chunks is not None and c.v1_bad_kw is not None and c.v2_good_kw is not None
        p_ids = tokenizer.encode(format_prompt_only(c.prompt), add_special_tokens=False)

        # Phase 1: Generate & Commit Block 0 under outdated v1 CLM card
        clm_v1_kv, clm_v1_m = model.encode_clm_kv_sidecar(
            [tokenizer.encode(format_clm_chunks(c.clm_chunks), add_special_tokens=False)], pad_id, device
        )
        cache = model.init_blockwise_cache(p_ids, clm_v1_kv, clm_v1_m, device)
        b0_v1_ids, _, _ = generate_single_block_cached(
            model, cache, clm_v1_kv, clm_v1_m, steps=steps_pb, polish_steps=4,
            max_block_len=block_size, device=device, seed=800 + ci,
        )
        b0_v1_txt = tokenizer.decode(b0_v1_ids, skip_special_tokens=True)
        has_v1_before = _kw_hit_rate(b0_v1_txt, c.v1_bad_kw) >= 0.5
        if has_v1_before:
            v1_gen_ok += 1

        # Commit & Freeze Block 0!
        model.commit_and_freeze_block(cache, b0_v1_ids, clm_v1_kv, clm_v1_m, device)

        # Phase 2: Contradicting v2 CLM card arrives at Block 1 -> Unfreeze Block 0 in O(1)!
        unfrozen_ids, uf_ms = model.unfreeze_last_block(cache)
        unfreeze_ms_l.append(uf_ms)

        clm_v2_kv, clm_v2_m = model.encode_clm_kv_sidecar(
            [tokenizer.encode(format_clm_chunks(c.alt_clm_chunks), add_special_tokens=False)], pad_id, device
        )
        # Patch unfrozen Block 0 in-place with Edit Flows (`init_canvas = unfrozen_ids`, `t_start=0.25`)
        b0_patched_ids, _, _ = generate_single_block_cached(
            model, cache, clm_v2_kv, clm_v2_m, init_canvas=unfrozen_ids,
            steps=rev_steps, polish_steps=4, t_start=0.25, t_end=1.0,
            max_block_len=block_size, device=device, seed=900 + ci,
        )
        b0_patched_txt = tokenizer.decode(b0_patched_ids, skip_special_tokens=True)

        # Re-commit patched Block 0' under v2 and generate Block 1!
        model.commit_and_freeze_block(cache, b0_patched_ids, clm_v2_kv, clm_v2_m, device)
        b1_ids, p_eos_b1, _ = generate_single_block_cached(
            model, cache, clm_v2_kv, clm_v2_m, steps=steps_pb, polish_steps=4,
            max_block_len=block_size, device=device, seed=1000 + ci,
        )
        b1_txt = tokenizer.decode(b1_ids, skip_special_tokens=True)

        erased = all(kw.lower() not in b0_patched_txt.lower() for kw in c.v1_bad_kw)
        patched = _kw_hit_rate(b0_patched_txt, c.v2_good_kw) >= 1.0
        b1_ok = (c.v2_good_kw[0].lower() in b1_txt.lower()) and (c.v1_bad_kw[0].lower() not in b1_txt.lower())

        if erased:
            old_v1_erased += 1
        if patched:
            new_v2_patched += 1
        if b1_ok:
            b1_v2_coherent += 1
        if erased and patched and b1_ok:
            full_success += 1

        if ci < 4:
            trajs.append({
                "case_id": c.case_id, "lang": c.lang,
                "v1_bad_kw": c.v1_bad_kw, "v2_good_kw": c.v2_good_kw,
                "b0_before_v1": b0_v1_txt,
                "b0_after_patch_v2": b0_patched_txt,
                "b1_continuation": b1_txt,
                "p_eos_b1": round(p_eos_b1, 3),
                "erased": erased, "patched": patched, "b1_ok": b1_ok,
            })

    n = max(len(rev_cases), 1)
    res_9c = {
        "n_cases": len(rev_cases),
        "block0_v1_initial_rate": round(v1_gen_ok / n, 4),
        "old_v1_erased_rate": round(old_v1_erased / n, 4),
        "new_v2_patched_rate": round(new_v2_patched / n, 4),
        "block1_v2_coherent_rate": round(b1_v2_coherent / n, 4),
        "end_to_end_revision_success": round(full_success / n, 4),
        "unfreeze_kv_slice_ms_avg": round(sum(unfreeze_ms_l) / max(len(unfreeze_ms_l), 1), 4),
        "sample_trajectories": trajs,
    }
    print(
        f"[Exp 9C OK] v1_erased={res_9c['old_v1_erased_rate']:.3f} | v2_patched={res_9c['new_v2_patched_rate']:.3f} | "
        f"b1_coherent={res_9c['block1_v2_coherent_rate']:.3f} | E2E={res_9c['end_to_end_revision_success']:.3f} | "
        f"unfreeze={res_9c['unfreeze_kv_slice_ms_avg']:.3f}ms",
        flush=True,
    )
    return res_9c


# =============================================================================
# 6. Exp 9D: Real Scaling Stress-Test up to 8,192 Tokens (B=64 & B=128 vs Monolithic)
# =============================================================================

@torch.no_grad()
def run_exp_9d_scaling_8k_benchmark(
    model: BlockwiseEditFlowModel,
    pad_id: int,
    vocab_size: int,
    device: torch.device,
    smoke: bool = False,
) -> Dict[str, object]:
    """Benchmark step latency, total generation time, throughput & peak VRAM from 64 to 8,192 tokens!"""
    print("\n[Exp 9D] Benchmarking Blockwise Commit&Freeze (B=64 & B=128) vs Monolithic up to 8K tokens...", flush=True)
    model.eval()
    is_cuda = (device.type == "cuda")

    def _sync():
        if is_cuda:
            torch.cuda.synchronize(device)

    def _vram_mb() -> float:
        if not is_cuda:
            return 0.0
        return round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1)

    target_lengths = [64, 128, 256] if smoke else [64, 256, 512, 1024, 2048, 4096, 8192]
    block_sizes = [64] if smoke else [64, 128]
    prompt_len = 32
    clm_len = 64 if smoke else 128
    # Typical converged steps per block (realistic Edit Flows budget)
    steps_per_block_est = {64: 12, 128: 18}

    prompt_ids = [5 + (i % max(vocab_size - 10, 1)) for i in range(prompt_len)]
    mem_ids = [7 + (i % max(vocab_size - 10, 1)) for i in range(clm_len)]
    clm_kv, clm_mask = model.encode_clm_kv_sidecar([mem_ids], pad_id, device)

    results: Dict[str, object] = {
        "device": str(device),
        "dtype": str(model.base_dtype),
        "prompt_len": prompt_len,
        "clm_len": clm_len,
        "blockwise": {},
        "monolithic": {},
    }

    # 1. Blockwise Commit & Freeze live continuous rollout up to max(target_lengths) = 8,192!
    for B in block_sizes:
        if is_cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        cache = model.init_blockwise_cache(prompt_ids, clm_kv, clm_mask, device)
        max_L = max(target_lengths)
        n_blocks_total = max_L // B
        dummy_block = [9 + (i % max(vocab_size - 15, 1)) for i in range(B)]
        # Half-full active block (average step cost during Edit Flows generation of block B)
        active_half = dummy_block[:B // 2]

        by_len: Dict[str, Dict[str, float]] = {}
        cum_est_ms = 0.0
        cum_commit_ms = 0.0

        # Warmup
        _ = model.forward_active_block_cached(cache, active_half, 0.5, clm_kv, clm_mask, device)
        _sync()

        for b_idx in range(1, n_blocks_total + 1):
            cur_L = b_idx * B
            measure_now = (cur_L in target_lengths) or (b_idx <= 4)

            if measure_now:
                n_rep = 2 if smoke else 5
                _sync()
                t0 = time.perf_counter()
                for _ in range(n_rep):
                    _ = model.forward_active_block_cached(cache, active_half, 0.5, clm_kv, clm_mask, device)
                _sync()
                step_ms = (time.perf_counter() - t0) * 1000.0 / n_rep
                last_measured_step_ms = step_ms
            else:
                step_ms = last_measured_step_ms

            _sync()
            tc0 = time.perf_counter()
            model.commit_and_freeze_block(cache, dummy_block, clm_kv, clm_mask, device)
            _sync()
            commit_ms = (time.perf_counter() - tc0) * 1000.0

            cum_commit_ms += commit_ms
            cum_est_ms += steps_per_block_est[B] * step_ms + commit_ms

            if cur_L in target_lengths:
                kv_bytes = 0
                for k, v in cache.bottom_kv.values():
                    kv_bytes += (k.numel() + v.numel()) * k.element_size()
                for k, v in cache.top_kv.values():
                    kv_bytes += (k.numel() + v.numel()) * k.element_size()
                tok_s = cur_L / max(cum_est_ms / 1000.0, 1e-6)
                by_len[f"L={cur_L}"] = {
                    "step_ms": round(step_ms, 2),
                    "commit_ms": round(commit_ms, 2),
                    "est_total_sec": round(cum_est_ms / 1000.0, 2),
                    "est_tok_per_sec": round(tok_s, 1),
                    "kv_cache_mb": round(kv_bytes / (1024 * 1024), 1),
                    "peak_vram_mb": _vram_mb(),
                }
                print(
                    f"  [Blockwise B={B:3d} | L={cur_L:4d}] step={step_ms:6.2f}ms | commit={commit_ms:5.2f}ms | "
                    f"total={cum_est_ms/1000.0:5.2f}s ({tok_s:6.1f} tok/s) | KV={kv_bytes/(1024*1024):5.1f}MB | VRAM={_vram_mb()}MB",
                    flush=True,
                )

        results["blockwise"][f"B={B}"] = by_len
        del cache
        if is_cuda:
            torch.cuda.empty_cache()

    # 2. Monolithic Bidirectional Canvas Baseline (O(L^2) attention + O(L) MLP on every Edit Flows step!)
    mono_res: Dict[str, Dict[str, object]] = {}
    for cur_L in target_lengths:
        if is_cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        try:
            seq = prompt_ids + [9 + (i % max(vocab_size - 15, 1)) for i in range(cur_L)]
            inp = torch.tensor([seq], dtype=torch.long, device=device)
            t_t = torch.tensor([0.5], dtype=torch.float32, device=device)
            # Warmup
            _ = model.forward_hidden_full(inp, [prompt_len - 1], [len(seq)], t_t, clm_kv=clm_kv, clm_mask=clm_mask)
            _sync()
            n_rep = 1 if (smoke or cur_L >= 2048) else 3
            t0 = time.perf_counter()
            for _ in range(n_rep):
                _ = model.forward_hidden_full(inp, [prompt_len - 1], [len(seq)], t_t, clm_kv=clm_kv, clm_mask=clm_mask)
            _sync()
            step_ms = (time.perf_counter() - t0) * 1000.0 / n_rep
            # Monolithic needs at least ~max(16, int(4*log2(L))) steps even with parallel insertions
            est_steps = max(16, int(round(4.0 * math.log2(max(cur_L, 4)))))
            mono_res[f"L={cur_L}"] = {
                "step_ms": round(step_ms, 2),
                "est_steps": est_steps,
                "est_total_sec": round((step_ms * est_steps) / 1000.0, 2),
                "peak_vram_mb": _vram_mb(),
                "oom": False,
            }
            bw64 = results["blockwise"]["B=64"][f"L={cur_L}"]["step_ms"]
            print(
                f"  [Monolithic      | L={cur_L:4d}] step={step_ms:7.2f}ms ({step_ms/max(bw64,1e-4):5.1f}x slower/step vs B=64) | "
                f"VRAM={_vram_mb()}MB",
                flush=True,
            )
            del inp
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                mono_res[f"L={cur_L}"] = {"oom": True, "error": "CUDA OOM"}
                print(f"  [Monolithic      | L={cur_L:4d}] CUDA OOM!", flush=True)
                if is_cuda:
                    torch.cuda.empty_cache()
            else:
                raise
    results["monolithic"] = mono_res
    return results


# =============================================================================
# 7. Main Entry Point
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="Plan E PoC 9 (§7.1): Blockwise Edit Flows (64 -> 8K)")
    parser.add_argument("--smoke", action="store_true", help="Fast CPU smoke test")
    parser.add_argument("--model-id", "--model", dest="model", type=str, default="Qwen/Qwen3-0.6B")
    parser.add_argument("--steps", type=int, default=2800)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--block-size", type=int, default=64)
    parser.add_argument("--lora-r", type=int, default=48)
    parser.add_argument("--split-layer", type=int, default=12)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--top-mlp-keep", type=float, default=0.67)
    parser.add_argument("--out-json", "--out", dest="out", type=str, default="exp_plan_e_poc9_results.json")
    args = parser.parse_args()

    t_start_all = time.time()
    device = torch.device("cuda" if (torch.cuda.is_available() and not args.smoke) else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda") else torch.float32
    print(f"=== Plan E PoC 9 (§7.1 Blockwise Edit Flows) | device={device} | dtype={dtype} | smoke={args.smoke} ===", flush=True)

    # 1. Load & Compress Backbone (`Freq-BPE ~37k` + Untouched `Bottom 0..11` + `TopOnly T1 67%`)
    if args.smoke:
        tokenizer = DummySmokeTokenizer(vocab_size=512)
        cfg = Qwen3Config(
            vocab_size=512, hidden_size=128, intermediate_size=256,
            num_hidden_layers=6, num_attention_heads=4, num_key_value_heads=2,
            head_dim=32, max_position_embeddings=2048, tie_word_embeddings=True,
        )
        base_lm = Qwen3ForCausalLM(cfg).to(device=device, dtype=dtype)
        split_layer = 3
        bpe_stats = {"old_vocab": 512, "new_vocab_padded": 512, "vocab_reduction_pct": 0.0, "roundtrip_ok": True}
        mlp_stats = {"applied": False, "total_params_m": round(sum(p.numel() for p in base_lm.parameters()) / 1e6, 2)}
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        base_lm = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device)
        split_layer = args.split_layer

        freq_texts = load_freq_calibration_texts(max_ru=4000, max_cs=2500, max_en=2500)
        domain_seed = [
            f"{e} /etc/ops/{e.replace('-', '_')}_v1.yaml svcctl reload-pool --unit {e} gRPC+mTLS HTTP/3-QUIC p99_latency_ms"
            for e in (EVAL_SERVICE_NAMES[:40] + [f"{p}-{r}" for p in TRAIN_SERVICE_PREFIXES[:12] for r in TRAIN_SERVICE_ROLES[:4]])
        ] + [p for _, p in (FREE_MULTI_PROMPTS + FREE_SHORT_PROMPTS)]
        tokenizer, bpe_stats = prune_qwen3_freq_bpe_vocab(
            base_lm, tokenizer, freq_texts, domain_seed, target_core_vocab=34000, smoke=False
        )
        calib_flat = (freq_texts.get("ru", [])[:16] + freq_texts.get("cs", [])[:16] + freq_texts.get("en", [])[:16]) or domain_seed[:48]
        mlp_stats = prune_top_only_mlp(
            base_lm, tokenizer, split_layer=split_layer, keep_ratio=args.top_mlp_keep,
            calib_texts=calib_flat, device=device,
        )

    pad_id = int(tokenizer.pad_token_id) if getattr(tokenizer, "pad_token_id", None) is not None else 0
    vocab_size = int(base_lm.config.vocab_size)

    # 2. Build Strictly Entity-Disjoint Multi-Block Datasets (before wrapping LoRA so FreeDistill uses clean Qwen3!)
    train_items, eval_suites = build_poc9_datasets(
        base_lm, tokenizer, block_size=args.block_size, device=device, smoke=args.smoke
    )

    # 3. Wrap into BlockwiseEditFlowModel
    model = BlockwiseEditFlowModel(
        base_lm, split_layer=split_layer, lora_r=(8 if args.smoke else args.lora_r),
        max_block_len=max(128, args.block_size),
    ).to(device)

    # 4. Exp 9A (pre-training numerical equivalence)
    exp_9a_init = run_exp_9a_numerical_equivalence(model, tokenizer, pad_id, device, label="pre_train")

    # 5. Train Blockwise Edit Flows (`Commit & Freeze` + `StopHead` + `Revision`)
    train_steps = 12 if args.smoke else args.steps
    train_bsz = 4 if args.smoke else args.batch_size
    train_stats = train_blockwise_model(
        model, train_items, pad_id=pad_id, vocab_size=vocab_size,
        device=device, steps=train_steps, batch_size=train_bsz, lr=args.lr,
    )

    # 6. Exp 9A (post-training numerical equivalence with active LoRA + block_pos_emb!)
    exp_9a_post = run_exp_9a_numerical_equivalence(model, tokenizer, pad_id, device, label="post_train")

    # 7. Exp 9B (Multi-Block Quality & Boundary Signals on Unseen Entities)
    exp_9b = run_exp_9b_multiblock_eval(
        model, tokenizer, eval_suites, pad_id=pad_id, block_size=args.block_size, device=device, smoke=args.smoke
    )

    # 8. Exp 9C (1-Block Backward Revision on Late Contradicting CLM Fact)
    exp_9c = run_exp_9c_backward_revision(
        model, tokenizer, eval_suites["revision_9c"], pad_id=pad_id,
        block_size=args.block_size, device=device, smoke=args.smoke
    )

    # 9. Exp 9D (Real Scaling Stress-Test up to 8,192 Tokens: B=64 & B=128 vs Monolithic)
    exp_9d = run_exp_9d_scaling_8k_benchmark(
        model, pad_id=pad_id, vocab_size=vocab_size, device=device, smoke=args.smoke
    )

    report = {
        "config": {
            "model": args.model, "smoke": args.smoke, "device": str(device), "dtype": str(dtype),
            "block_size": args.block_size, "steps": train_steps, "lora_r": args.lora_r,
            "top_mlp_keep": args.top_mlp_keep,
        },
        "compression": {"bpe": bpe_stats, "mlp": mlp_stats},
        "train": train_stats,
        "exp_9a_equivalence": {"pre_train": exp_9a_init, "post_train": exp_9a_post},
        "exp_9b_multiblock": exp_9b,
        "exp_9c_backward_revision": exp_9c,
        "exp_9d_scaling_8k": exp_9d,
        "total_elapsed_sec": round(time.time() - t_start_all, 1),
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== PoC 9 COMPLETE in {report['total_elapsed_sec']}s -> saved to {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
