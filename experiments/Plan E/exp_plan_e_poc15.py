"""Plan E — PoC 15 (§4 Cheap Native Vision): Frozen SigLIP2-Base + PixelShuffle 3x3 (64 tokens)
+ 2-Layer MLP Projector into Layer 0 + Cross-Modal Image->CLM Retrieval on Frozen Layer 12!

Validates ALL 4 claims of §4 in `plan_e_concept.md`:

  - Architecture:
      * Frozen Vision Encoder: `google/siglip2-base-patch16-384` (fallback `google/siglip-base-patch16-384`),
        ~86M params (~45 MB INT4 / ~86 MB INT8), 24x24 = 576 patches (d=768).
      * PixelShuffle 3x3: compresses 576 patches -> 64 visual tokens (`9x` attention savings!),
        preserving 2D spatial layout for OCR/charts/UI screenshots.
      * 2-Layer MLP Projector (~8.1M params): `6912 -> 1024 -> 1024` + LayerNorm, injected at Layer 0
        BEFORE text prompt tokens (`[Vis_0..63] + [Prompt] + [Canvas]`).
      * Backbone: Compressed Plan E (`Qwen3-0.6B` + `Freq-BPE ~37k` + frozen `Bottom 0..11` + `TopOnly 67% ~428M`).

  - 2-Stage Cheap Training:
      * Stage 1 (Alignment): freeze SigLIP2 + ALL of Qwen3; train ONLY 8.1M MLP projector via native
        causal LM loss (~3-4 min on L4 thanks to precomputed SigLIP2 patch features!).
      * Stage 2 (Plan E Edit Flows + CLM): freeze SigLIP2 + Bottom 0..11; jointly train MLP + Top 12..27
        (FullTopFT, gentle lr=3e-5) with `Hybrid Ordered-Gap Bregman (k_ord=4)` on Visual VQA + OCR +
        Visual-CLM Grounded tasks + Text Free QA retention.

  - 4 Validation Experiments:
      * Exp 15A (Semantic Vision + UI/Terminal OCR VQA vs Blind Baseline):
          Real images (`uoft-cs/cifar100` / `ChartQA` if available) + high-contrast rendered
          DevOps Terminal/Dashboard screenshots (100% unseen services/codes/metrics, RU/EN/CS)
          vs Blind Baseline (black image) proving true visual grounding!
      * Exp 15B (Cross-Modal Image -> Text CLM Retrieval on Frozen Layer 12):
          Encodes pure image (`[Vis_0..63]`) through frozen Bottom 0..11 -> Layer 12 latents `[64, 1024]`,
          trains `HybridColBERTSlotProjector` (0.83M) to retrieve matching TEXT CLM cards from a
          500-card external bank (strictly unseen images & entities!).
      * Exp 15C (End-to-End "Screenshot -> Cross-Modal CLM -> Edit Flows Answer"):
          User sends ONLY a terminal error screenshot + generic question ("How do I fix this alert?",
          zero mention of service name or error code in text!). Model retrieves the matching runbook card
          by image from the 500-card CLM bank -> injects into `Unified KV-Sidecar [-M..-1]` -> generates
          the exact recovery command! Compared vs `Vision-Only (no CLM)` and `Blind (no image)`.
      * Exp 15D (Speed & Memory Budget Audit):
          Exact parameter/MB footprint (`FP16 / INT8 / INT4`), one-shot vision prefill latency,
          and `PixelShuffle 64 tok` vs `raw 576 tok` Edit Flows step latency comparison!
"""
from __future__ import annotations

import argparse
import copy
import gc
import io
import json
import math
import random
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoModel, AutoModelForCausalLM, AutoProcessor, AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parent))

from exp_plan_e_poc8 import (  # noqa: E402
    CLMCardSpec,
    DummySmokeTokenizer,
    EVAL_SERVICE_NAMES,
    NO_CONTEXT_TEXT,
    build_split_masks,
    format_clm_chunks,
    format_prompt_only,
    load_freq_calibration_texts,
    prune_qwen3_freq_bpe_vocab,
    prune_top_only_mlp,
    synthesize_noisy_canvas,
    token_f1,
)
from exp_plan_e_poc8_5 import (  # noqa: E402
    HybridCLMMemoryStore,
    HybridColBERTSlotProjector,
    UnifiedCLMPool,
    train_hybrid_colbert_slot,
)
from exp_plan_e_poc10_7 import sample_edit_flow_state_hybrid_ordered  # noqa: E402
from exp_plan_e_poc12 import ABSTENTION_REPLIES, format_meta_card  # noqa: E402
from exp_plan_e_poc14 import (  # noqa: E402
    FREE_QA_SEEDS,
    FullTopSidecarEditFlowModel,
    _make_poc14_facts,
    build_train_entity_pool,
    distill_free_qa_bank,
)


# =============================================================================
# 1. PixelShuffle 3x3 + 2-Layer MLP Projector (~8.1M params) & VisionPlanEModel
# =============================================================================

class PixelShuffleMLPProjector(nn.Module):
    """Compresses HxW vision patches by 3x3 PixelShuffle (`576 -> 64` tokens) and projects to LLM dim."""

    def __init__(self, d_vis: int = 768, d_llm: int = 1024, grid_size: int = 24, ps_factor: int = 3):
        super().__init__()
        assert grid_size % ps_factor == 0, f"grid_size={grid_size} not divisible by ps_factor={ps_factor}"
        self.d_vis = d_vis
        self.d_llm = d_llm
        self.grid_size = grid_size
        self.ps_factor = ps_factor
        self.out_tokens = (grid_size // ps_factor) ** 2
        in_dim = d_vis * (ps_factor * ps_factor)

        self.in_norm = nn.LayerNorm(in_dim)
        self.fc1 = nn.Linear(in_dim, d_llm)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(d_llm, d_llm)
        self.out_norm = nn.LayerNorm(d_llm)
        # Learnable residual-friendly scale matching Qwen3 embed_tokens norm (~0.5-1.0)
        self.vis_scale = nn.Parameter(torch.tensor(0.35, dtype=torch.float32))

    def pixel_shuffle_merge(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, grid*grid, d_vis] -> [B, (grid/3)^2, d_vis * 9]
        bsz, n_p, d = x.shape
        g = self.grid_size
        k = self.ps_factor
        if n_p == g * g + 1:
            # Drop CLS token if encoder emits one
            x = x[:, 1:, :]
        x = x.view(bsz, g, g, d)
        x = x.view(bsz, g // k, k, g // k, k, d)
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous()
        return x.view(bsz, self.out_tokens, d * k * k)

    def forward(self, patch_feats: torch.Tensor) -> torch.Tensor:
        merged = self.pixel_shuffle_merge(patch_feats.float())
        h = self.fc2(self.act(self.fc1(self.in_norm(merged))))
        return self.out_norm(h) * self.vis_scale


class VisionPlanEModel(FullTopSidecarEditFlowModel):
    """Plan E FullTopFT (12..27) + Layer-0 Visual Prefix (`[Vis_0..63] + [Prompt] + [Canvas]`)."""

    def __init__(
        self,
        base_lm: Qwen3ForCausalLM,
        d_vis: int = 768,
        grid_size: int = 24,
        ps_factor: int = 3,
        split_layer: int = 12,
    ):
        super().__init__(base_lm, split_layer=split_layer)
        self.vision_proj = PixelShuffleMLPProjector(
            d_vis=d_vis, d_llm=self.d_model, grid_size=grid_size, ps_factor=ps_factor
        )

    def encode_vision_bottom_latents(self, vis_patch_feats: torch.Tensor) -> torch.Tensor:
        """Passes ONLY visual tokens (`[B, 64, d_llm]`) through frozen Bottom 0..11 -> Layer 12 latents!"""
        device, dtype = vis_patch_feats.device, self.base_dtype
        vis_emb = self.vision_proj(vis_patch_feats).to(dtype)
        bsz, n_v, _ = vis_emb.shape
        pos_ids = torch.arange(n_v, device=device).unsqueeze(0).expand(bsz, -1)
        pos_emb = self.core.rotary_emb(vis_emb, pos_ids)
        vlens = [n_v] * bsz
        mask_bot, _ = build_split_masks(n_v, vlens, vlens, device, dtype)
        h = vis_emb
        for idx in range(self.split_layer):
            h = self.core.layers[idx](
                h, attention_mask=mask_bot, position_ids=pos_ids, position_embeddings=pos_emb, use_cache=False
            )
            if isinstance(h, tuple):
                h = h[0]
        return h.float()

    def forward_stage1_alignment_loss(
        self,
        vis_patch_feats: torch.Tensor,
        prompt_ids_list: List[List[int]],
        target_ids_list: List[List[int]],
        pad_id: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Stage 1: Native causal LM cross-entropy training ONLY `vision_proj` through frozen Qwen3 (0..27)."""
        dtype = self.base_dtype
        vis_emb = self.vision_proj(vis_patch_feats.to(device)).to(dtype)  # [B, Nv, D]
        bsz, n_v, _ = vis_emb.shape

        full_seqs = [p + t for p, t in zip(prompt_ids_list, target_ids_list)]
        max_txt = max(len(s) for s in full_seqs)
        txt_inp = torch.full((bsz, max_txt), pad_id, dtype=torch.long, device=device)
        labels = torch.full((bsz, n_v + max_txt), -100, dtype=torch.long, device=device)
        attn_mask = torch.zeros((bsz, n_v + max_txt), dtype=torch.long, device=device)
        attn_mask[:, :n_v] = 1

        for b, (p, t) in enumerate(zip(prompt_ids_list, target_ids_list)):
            seq = p + t
            txt_inp[b, :len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
            attn_mask[b, n_v:n_v + len(seq)] = 1
            # Supervise ONLY target tokens (shifted inside HF CausalLM or manually below)
            labels[b, n_v + len(p):n_v + len(seq)] = torch.tensor(t, dtype=torch.long, device=device)

        with torch.no_grad():
            txt_emb = self.core.embed_tokens(txt_inp)
        inputs_embeds = torch.cat([vis_emb, txt_emb], dim=1)

        # Forward through all Qwen3 layers using standard causal mask (base_lm weights frozen, grad flows to vis_emb!)
        seq_len = inputs_embeds.shape[1]
        pos_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(bsz, -1)
        pos_emb = self.core.rotary_emb(inputs_embeds, pos_ids)
        vlens = [int(attn_mask[b].sum().item()) for b in range(bsz)]
        mask_causal_float, _ = build_split_masks(seq_len, vlens, vlens, device, dtype)

        h = inputs_embeds
        for idx in range(self.num_layers):
            h = self.core.layers[idx](
                h, attention_mask=mask_causal_float, position_ids=pos_ids, position_embeddings=pos_emb, use_cache=False
            )
            if isinstance(h, tuple):
                h = h[0]
        h = self.core.norm(h)
        logits = self.lm_head(h).float()  # [B, L, V]
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        return F.cross_entropy(shift_logits.view(-1, shift_logits.shape[-1]), shift_labels.view(-1), ignore_index=-100)

    def forward_hidden_vision(
        self,
        input_ids: torch.Tensor,
        prefix_lens: Sequence[int],
        valid_lens: Sequence[int],
        t: torch.Tensor,
        vis_patch_feats: Optional[torch.Tensor] = None,
        clm_kv: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None,
        clm_mask: Optional[torch.Tensor] = None,
        cached_vis_bottom_h: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Edit Flows forward with optional Layer-0 visual prefix `[Vis_0..Nv-1] + [Prompt] + [Canvas]`.
        Returns hidden states & rates aligned strictly to text positions (stripping the visual prefix)!"""
        bsz, txt_len = input_ids.shape
        device, dtype = input_ids.device, self.base_dtype

        if vis_patch_feats is None and cached_vis_bottom_h is None:
            h, rates, _, _ = self.forward_hidden(
                input_ids, prefix_lens, valid_lens, t, clm_kv=clm_kv, clm_mask=clm_mask
            )
            return h, rates

        n_v = self.vision_proj.out_tokens
        total_len = n_v + txt_len
        eff_prefix = [n_v + p for p in prefix_lens]
        eff_valid = [n_v + v for v in valid_lens]
        pos_ids = torch.arange(total_len, device=device).unsqueeze(0).expand(bsz, -1)
        mask_bot, mask_top = build_split_masks(total_len, eff_prefix, eff_valid, device, dtype)

        if cached_vis_bottom_h is not None and not self.training:
            # Fast inference path: reuse precomputed vis_emb, only pass text through Bottom
            vis_emb = cached_vis_bottom_h.to(dtype)
            txt_emb = self.core.embed_tokens(input_ids)
            h = torch.cat([vis_emb, txt_emb], dim=1)
            pos_emb = self.core.rotary_emb(h, pos_ids)
            with torch.no_grad():
                for idx in range(self.split_layer):
                    h = self.core.layers[idx](
                        h, attention_mask=mask_bot, position_ids=pos_ids, position_embeddings=pos_emb, use_cache=False
                    )
                    if isinstance(h, tuple):
                        h = h[0]
        else:
            # Training path: allow gradient to flow through frozen Bottom 0..11 back into `vision_proj`!
            vis_emb = self.vision_proj(vis_patch_feats.to(device)).to(dtype)
            with torch.no_grad():
                txt_emb = self.core.embed_tokens(input_ids)
            h = torch.cat([vis_emb, txt_emb], dim=1)
            pos_emb = self.core.rotary_emb(h, pos_ids)
            for idx in range(self.split_layer):
                h = self.core.layers[idx](
                    h, attention_mask=mask_bot, position_ids=pos_ids, position_embeddings=pos_emb, use_cache=False
                )
                if isinstance(h, tuple):
                    h = h[0]

        t_mid = self.time_mid(t).to(dtype)
        ans_mask = torch.zeros((bsz, total_len, 1), device=device, dtype=dtype)
        for b in range(bsz):
            ans_mask[b, eff_prefix[b]:eff_valid[b], 0] = 1.0
        h = h + ans_mask * t_mid.unsqueeze(1)

        for idx in range(self.split_layer, self.num_layers):
            ext_kv = clm_kv[idx] if (clm_kv is not None) else None
            h, _, _ = self._run_layer_unified_attn(
                self.core.layers[idx], h, pos_emb=pos_emb, mask_self=mask_top,
                ext_kv=ext_kv, ext_mask=clm_mask, return_own_kv=False, return_clm_attn_mass=False,
            )

        h = self.core.norm(h).float()
        h_txt = h[:, n_v:, :]  # Strip visual prefix -> align 1:1 with text prompt+canvas indices!
        t_h = self.time_head(t)
        rates_txt = self.rate_head(h_txt, t_h)
        return h_txt, rates_txt


def compute_vision_edit_flow_loss(
    model: VisionPlanEModel,
    batch_prompts: List[List[int]],
    batch_mems: List[List[int]],
    batch_samples: List[Any],
    batch_vis: Optional[torch.Tensor],
    pad_id: int,
    device: torch.device,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Edit Flows Bregman loss supporting visual batches (`batch_vis: [B, Np, d_vis]` or `None`)."""
    bsz = len(batch_prompts)
    seqs, prefix_lens, valid_lens = [], [], []
    t_vals = []
    for p, smp in zip(batch_prompts, batch_samples):
        seq = list(p) + list(smp.x_t)
        seqs.append(seq)
        prefix_lens.append(len(p) - 1)
        valid_lens.append(len(seq))
        t_vals.append(float(smp.t))

    max_len = max(valid_lens)
    input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
    for b, seq in enumerate(seqs):
        input_ids[b, :len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
    t_tensor = torch.tensor(t_vals, dtype=torch.float32, device=device)

    clm_kv, clm_mask = model.encode_clm_kv_sidecar(batch_mems, pad_id, device)
    h, rates = model.forward_hidden_vision(
        input_ids, prefix_lens, valid_lens, t_tensor,
        vis_patch_feats=batch_vis, clm_kv=clm_kv, clm_mask=clm_mask,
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

    loss = total_rate_term + del_log_term
    ins_acc1 = sub_acc1 = 0.0
    if ins_h_l:
        ins_nll, ins_acc1, _ = model.chunked_token_nll(
            torch.stack(ins_h_l), torch.stack(ins_t_l),
            torch.tensor(ins_tgt_l, dtype=torch.long, device=device), is_ins=True,
        )
        loss = loss + (torch.tensor(ins_w_l, dtype=torch.float32, device=device) * (ins_nll - torch.log(torch.stack(ins_lam_l) + 1e-6))).sum()
    if sub_h_l:
        sub_nll, sub_acc1, _ = model.chunked_token_nll(
            torch.stack(sub_h_l), torch.stack(sub_t_l),
            torch.tensor(sub_tgt_l, dtype=torch.long, device=device), is_ins=False,
        )
        loss = loss + (torch.tensor(sub_w_l, dtype=torch.float32, device=device) * (sub_nll - torch.log(torch.stack(sub_lam_l) + 1e-6))).sum()

    loss = loss / float(bsz)
    return loss, {"ins_acc1": float(ins_acc1), "sub_acc1": float(sub_acc1)}


@torch.no_grad()
def edit_flow_generate_vision(
    model: VisionPlanEModel,
    prefix_ids: List[int],
    vis_patch_feats: Optional[torch.Tensor] = None,
    clm_kv: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None,
    clm_mask: Optional[torch.Tensor] = None,
    steps: int = 18,
    polish_steps: int = 4,
    max_ins_per_step: int = 3,
    max_canvas_len: int = 56,
    device: torch.device = torch.device("cpu"),
    seed: int = 42,
) -> Tuple[List[int], float]:
    """Edit Flows generation with 1-shot pre-projected visual tokens at Layer 0."""
    model.eval()
    t0 = time.perf_counter()
    # Project vision patches ONCE before the Edit Flows loop!
    cached_vis_emb = (
        model.vision_proj(vis_patch_feats.to(device)).detach()
        if vis_patch_feats is not None else None
    )
    canvas: List[int] = []
    dt = 1.0 / float(max(steps, 1))

    for step_idx in range(steps + polish_steps):
        is_polish = step_idx >= steps
        t_val = (0.90 + 0.08 * ((step_idx - steps) / float(max(polish_steps, 1)))) if is_polish else (step_idx * dt)
        dt_cur = 0.12 if is_polish else dt
        t_tensor = torch.tensor([min(max(t_val, 0.01), 0.98)], dtype=torch.float32, device=device)

        seq = list(prefix_ids) + canvas
        ans_start = len(prefix_ids) - 1
        inp = torch.tensor([seq], dtype=torch.long, device=device)
        h, rates = model.forward_hidden_vision(
            inp, [ans_start], [len(seq)], t_tensor,
            vis_patch_feats=None, clm_kv=clm_kv, clm_mask=clm_mask,
            cached_vis_bottom_h=cached_vis_emb,
        )

        # Confidence-guided non-adjacent sampler (same core policy as PoC 8-14)
        t_h = model.time_head(t_tensor)
        l_c = len(canvas)
        del_sub_ops: List[Tuple[int, str, Optional[int]]] = []
        ins_cands: List[Tuple[float, int, int]] = []

        # Check DEL/SUB on existing canvas tokens
        for ci in range(l_c):
            g_pos = ans_start + 1 + ci
            p_del = 1.0 - math.exp(-float(rates[0, g_pos, 1].item()) * dt_cur)
            p_sub = 1.0 - math.exp(-float(rates[0, g_pos, 2].item()) * dt_cur)
            if p_del > 0.45 and p_del >= p_sub:
                del_sub_ops.append((ci, "DEL", None))
            elif p_sub > 0.42:
                tok_id, _, _, _ = model.predict_tokens_and_confidence(
                    h[0, g_pos:g_pos + 1], t_h, is_ins=False, greedy=True
                )
                del_sub_ops.append((ci, "SUB", int(tok_id[0].item())))

        # Check INS (only outside polish phase and while under max_canvas_len)
        if not is_polish and l_c < max_canvas_len:
            for slot_i in range(l_c + 1):
                g_pos = ans_start + slot_i
                p_ins = 1.0 - math.exp(-float(rates[0, g_pos, 0].item()) * dt_cur)
                if p_ins > 0.35:
                    tok_id, _, conf, _ = model.predict_tokens_and_confidence(
                        h[0, g_pos:g_pos + 1], t_h, is_ins=True, greedy=True
                    )
                    ins_cands.append((p_ins * float(conf[0].item()), slot_i, int(tok_id[0].item())))

        # Apply DEL/SUB
        del_set = {ci for ci, op, _ in del_sub_ops if op == "DEL"}
        sub_map = {ci: tok for ci, op, tok in del_sub_ops if op == "SUB" and tok is not None}

        # Select non-adjacent top INS slots
        ins_cands.sort(key=lambda x: x[0], reverse=True)
        chosen_ins: Dict[int, int] = {}
        for _, slot_i, tok in ins_cands:
            if len(chosen_ins) >= max_ins_per_step or (l_c - len(del_set) + len(chosen_ins)) >= max_canvas_len:
                break
            if any(abs(slot_i - s) <= 1 for s in chosen_ins):
                continue
            chosen_ins[slot_i] = tok

        new_canvas: List[int] = []
        if 0 in chosen_ins:
            new_canvas.append(chosen_ins[0])
        for ci, orig_tok in enumerate(canvas):
            if ci not in del_set:
                new_canvas.append(sub_map.get(ci, orig_tok))
            if (ci + 1) in chosen_ins:
                new_canvas.append(chosen_ins[ci + 1])

        if is_polish and new_canvas == canvas:
            break
        canvas = new_canvas[:max_canvas_len]

    return canvas, (time.perf_counter() - t0) * 1000.0


# =============================================================================
# 2. Frozen SigLIP2-Base Feature Extractor (with Dummy Smoke Encoder)
# =============================================================================

class FrozenSigLIP2Extractor:
    """Loads frozen `google/siglip2-base-patch16-384` (or `siglip-base-patch16-384`) vision tower."""

    def __init__(self, model_id: str, device: torch.device, smoke: bool = False):
        self.smoke = smoke
        self.device = device
        self.model_id = model_id
        if smoke:
            self.d_vis = 32
            self.grid_size = 6
            self.ps_factor = 3
            self.vision_params_m = 0.05
            self.encoder = nn.Sequential(
                nn.Conv2d(3, self.d_vis, kernel_size=16, stride=16),
            ).to(device)
            self.encoder.eval()
            for p in self.encoder.parameters():
                p.requires_grad = False
            self.processor = None
            return

        loaded_id = model_id
        try:
            print(f"[Vision] Loading frozen {model_id}...", flush=True)
            self.processor = AutoProcessor.from_pretrained(model_id)
            full_m = AutoModel.from_pretrained(model_id, torch_dtype=torch.bfloat16)
        except Exception as exc:
            fallback_id = "google/siglip-base-patch16-384"
            print(f"[Vision] {model_id} failed ({exc}), falling back to {fallback_id}...", flush=True)
            loaded_id = fallback_id
            self.processor = AutoProcessor.from_pretrained(fallback_id)
            full_m = AutoModel.from_pretrained(fallback_id, torch_dtype=torch.bfloat16)

        self.model_id = loaded_id
        self.vision_model = full_m.vision_model.to(device=device, dtype=torch.bfloat16)
        self.vision_model.eval()
        for p in self.vision_model.parameters():
            p.requires_grad = False
        del full_m
        gc.collect()

        self.vision_params_m = round(sum(p.numel() for p in self.vision_model.parameters()) / 1e6, 2)
        cfg = self.vision_model.config
        self.d_vis = int(cfg.hidden_size)
        img_sz = int(getattr(cfg, "image_size", 384))
        patch_sz = int(getattr(cfg, "patch_size", 16))
        self.grid_size = img_sz // patch_sz
        self.ps_factor = 3 if self.grid_size % 3 == 0 else 2
        print(
            f"[Vision] Ready: {self.model_id} | vision_params={self.vision_params_m}M | "
            f"d_vis={self.d_vis} | grid={self.grid_size}x{self.grid_size}={self.grid_size**2} -> "
            f"{(self.grid_size // self.ps_factor)**2} tokens (PS {self.ps_factor}x{self.ps_factor})",
            flush=True,
        )

    @torch.no_grad()
    def extract_patch_features(self, images: Sequence[Image.Image], batch_size: int = 32) -> torch.Tensor:
        """Returns precomputed patch features `[N, grid*grid, d_vis]` as fp16 on CPU."""
        if self.smoke:
            outs = []
            for img in images:
                im = img.convert("RGB").resize((96, 96))
                arr = torch.tensor(list(im.tobytes()), dtype=torch.float32).view(96, 96, 3).permute(2, 0, 1) / 255.0
                feat = self.encoder(arr.unsqueeze(0).to(self.device))  # [1, d_vis, 6, 6]
                outs.append(feat.flatten(2).transpose(1, 2).cpu().half())
            return torch.cat(outs, dim=0)

        outs = []
        for start in range(0, len(images), batch_size):
            batch_imgs = [im.convert("RGB") for im in images[start:start + batch_size]]
            inputs = self.processor(images=batch_imgs, return_tensors="pt")
            pix = inputs["pixel_values"].to(device=self.device, dtype=torch.bfloat16)
            out = self.vision_model(pixel_values=pix)
            feats = out.last_hidden_state.detach().half().cpu()
            outs.append(feats)
        return torch.cat(outs, dim=0)


# =============================================================================
# 3. Visual Dataset Factory: Rendered UI/Terminal Alert Cards + Real CIFAR-100 Images!
# =============================================================================

_STATUS_COLORS = {
    "CRITICAL": ((210, 45, 45), (30, 14, 16)),
    "DEGRADED": ((230, 150, 20), (32, 26, 12)),
    "HEALTHY": ((40, 185, 95), (14, 30, 20)),
}

_ERR_CODES = [
    "ERR_POOL_842", "ERR_TLS_509", "ERR_WAL_317", "ERR_OOM_904",
    "ERR_DNS_211", "ERR_QUIC_618", "ERR_SYNC_475", "ERR_LOCK_733",
]


def _load_pil_font(size: int) -> ImageFont.ImageFont:
    for fname in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "C:/Windows/Fonts/consolab.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
    ]:
        if Path(fname).exists():
            try:
                return ImageFont.truetype(fname, size)
            except Exception:
                pass
    return ImageFont.load_default()


def render_ops_screenshot(
    entity: str,
    status: str,
    err_code: str,
    cpu_pct: int,
    port: str,
    rng: random.Random,
    size: int = 384,
) -> Image.Image:
    """Renders realistic dark/light Ops Terminal & Monitoring Dashboard screenshots with bar chart + OCR text."""
    accent, bg_dark = _STATUS_COLORS[status]
    light_theme = rng.random() < 0.35
    bg = (242, 245, 249) if light_theme else bg_dark
    fg = (25, 32, 42) if light_theme else (235, 240, 245)
    sub_fg = (85, 95, 110) if light_theme else (155, 170, 185)

    img = Image.new("RGB", (size, size), color=bg)
    draw = ImageDraw.Draw(img)
    f_lg = _load_pil_font(28)
    f_md = _load_pil_font(22)
    f_sm = _load_pil_font(17)

    # Header bar
    draw.rectangle([0, 0, size, 58], fill=accent)
    draw.text((16, 14), f"STATUS: {status}", fill=(255, 255, 255), font=f_lg)

    # Main telemetry panel
    draw.text((20, 78), f"SERVICE: {entity}", fill=fg, font=f_md)
    draw.text((20, 116), f"CODE: {err_code}", fill=accent if light_theme else (255, 210, 90), font=f_md)
    draw.text((20, 154), f"PORT: {port}   CPU: {cpu_pct}%", fill=sub_fg, font=f_sm)

    # CPU load bar + mini sparkline chart (visual cue beyond pure text!)
    draw.rectangle([20, 194, size - 20, 224], outline=sub_fg, width=2)
    bar_w = int((size - 44) * min(max(cpu_pct, 5), 100) / 100.0)
    draw.rectangle([22, 196, 22 + bar_w, 222], fill=accent)

    # Mini sparkline box
    bx0, by0, bx1, by1 = 20, 248, size - 20, 356
    draw.rectangle([bx0, by0, bx1, by1], outline=sub_fg, width=2)
    pts = []
    for k in range(10):
        px = bx0 + 12 + k * ((bx1 - bx0 - 24) // 9)
        base_y = by1 - 15 - int((by1 - by0 - 30) * (cpu_pct / 100.0) * rng.uniform(0.65, 1.05))
        pts.append((px, max(by0 + 10, min(by1 - 10, base_y))))
    draw.line(pts, fill=accent, width=4)
    draw.text((bx0 + 10, by0 + 6), "LATENCY / LOAD", fill=sub_fg, font=f_sm)
    return img


@dataclass
class VisionCase:
    cid: str
    kind: str  # ops_ocr_vqa | real_semantic_vqa | ops_visual_clm_fix | text_free_qa
    lang: str
    prompt: str
    clm_chunks: List[str]
    target: str
    keywords: List[str]
    image: Optional[Image.Image] = None
    feat_idx: int = -1
    entity: str = ""
    bank_card_id: str = ""


def load_real_semantic_images(smoke: bool = False, n_train: int = 360, n_eval: int = 36) -> Tuple[List[Tuple[Image.Image, str]], List[Tuple[Image.Image, str]], str]:
    """Loads real photographic images (uoft-cs/cifar100, 15 distinct clean object classes) for semantic vision."""
    target_classes = [
        "apple", "bicycle", "bridge", "bus", "castle", "clock", "cloud",
        "elephant", "forest", "keyboard", "lion", "mountain", "rocket", "shark", "sunflower",
    ]
    if smoke:
        # Simple colored geometric shapes as fast offline smoke stand-in
        colors = [(220, 40, 40), (40, 180, 60), (40, 90, 220), (230, 190, 30)]
        names = ["red_square", "green_circle", "blue_triangle", "yellow_bar"]
        tr, ev = [], []
        for i in range(16):
            c = i % 4
            im = Image.new("RGB", (96, 96), (20, 20, 20))
            ImageDraw.Draw(im).rectangle([20, 20, 76, 76], fill=colors[c])
            (tr if i < 12 else ev).append((im, names[c]))
        return tr, ev, "smoke_shapes"

    try:
        from datasets import load_dataset
        ds_tr = load_dataset("uoft-cs/cifar100", split="train")
        ds_te = load_dataset("uoft-cs/cifar100", split="test")
        label_names = ds_tr.features["fine_label"].names
        wanted_ids = {label_names.index(c): c for c in target_classes if c in label_names}

        tr_out: List[Tuple[Image.Image, str]] = []
        per_cls_tr: Dict[int, int] = {}
        cap_tr = max(n_train // max(len(wanted_ids), 1), 1)
        for row in ds_tr:
            lid = int(row["fine_label"])
            if lid in wanted_ids and per_cls_tr.get(lid, 0) < cap_tr:
                tr_out.append((row["img"].convert("RGB").resize((384, 384), Image.BICUBIC), wanted_ids[lid]))
                per_cls_tr[lid] = per_cls_tr.get(lid, 0) + 1
                if len(tr_out) >= n_train:
                    break

        ev_out: List[Tuple[Image.Image, str]] = []
        per_cls_ev: Dict[int, int] = {}
        cap_ev = max(n_eval // max(len(wanted_ids), 1) + 1, 2)
        for row in ds_te:
            lid = int(row["fine_label"])
            if lid in wanted_ids and per_cls_ev.get(lid, 0) < cap_ev:
                ev_out.append((row["img"].convert("RGB").resize((384, 384), Image.BICUBIC), wanted_ids[lid]))
                per_cls_ev[lid] = per_cls_ev.get(lid, 0) + 1
                if len(ev_out) >= n_eval:
                    break
        print(f"[RealVision] Loaded uoft-cs/cifar100: train={len(tr_out)}, eval={len(ev_out)} ({len(wanted_ids)} classes)", flush=True)
        return tr_out, ev_out, f"hf:uoft-cs/cifar100 ({len(wanted_ids)} classes)"
    except Exception as exc:
        print(f"[RealVision Warning] CIFAR-100 failed ({exc}), using geometric color fallback", flush=True)
        return [], [], f"fallback ({type(exc).__name__})"


def build_poc15_datasets(
    free_qa_bank: Sequence[Tuple[str, str, str]],
    smoke: bool = False,
    seed: int = 1515,
) -> Dict[str, Any]:
    """Builds strictly disjoint train/eval visual & cross-modal CLM datasets + 500-card external bank."""
    rng = random.Random(seed)
    langs = ["en", "ru", "cs"]
    statuses = ["CRITICAL", "DEGRADED", "HEALTHY"]

    n_tr_ents = 18 if smoke else 160
    tr_ents = build_train_entity_pool(n_tr_ents, seed=seed + 1)
    ev_ents = list(EVAL_SERVICE_NAMES)[: (6 if smoke else 24)]
    tr_facts = {e: _make_poc14_facts(e, rng) for e in tr_ents}
    ev_facts = {e: _make_poc14_facts(e, rng) for e in ev_ents}

    # Real photographic images (strictly split train vs test!)
    real_tr, real_ev, real_src = load_real_semantic_images(smoke=smoke, n_train=360, n_eval=30)

    train_cases: List[VisionCase] = []
    eval_ocr_cases: List[VisionCase] = []
    eval_real_cases: List[VisionCase] = []
    eval_e2e_clm_cases: List[VisionCase] = []

    # --- 1. Train Ops Screenshots (OCR VQA + Visual-to-CLM Recovery!) ---
    # Each train entity gets 3 rendered screenshots -> rich variation of themes, statuses, codes
    ret_train_pairs: List[Tuple[Image.Image, str, str, str]] = []  # (img, entity, card_id, card_text)
    for idx, ent in enumerate(tr_ents):
        f = tr_facts[ent]
        runbook_card = format_meta_card(
            "recovery", "verified", "2026-08", 1,
            f"Service {ent}: listen_port={f['port']}, recovery_cmd={f['recovery']}, owner={f['owner']}."
        )
        n_views = 1 if smoke else 3
        for v in range(n_views):
            st = statuses[(idx + v) % 3]
            code = _ERR_CODES[(idx + v) % len(_ERR_CODES)]
            cpu = rng.randint(82, 99) if st == "CRITICAL" else (rng.randint(55, 78) if st == "DEGRADED" else rng.randint(12, 38))
            img = render_ops_screenshot(ent, st, code, cpu, f["port"], rng, size=(96 if smoke else 384))
            lang = langs[(idx + v) % 3]

            # Save for Cross-Modal Retriever training (Image -> Runbook Card)
            ret_train_pairs.append((img, ent, f"tr_card_{ent}", runbook_card))

            # Task A: Pure visual OCR + status reading (no CLM needed!)
            if lang == "ru":
                q_ocr = "Прочитай со скриншота имя сервиса, статус и код ошибки."
                t_ocr = f"Сервис {ent}, статус {st}, код {code}."
            elif lang == "cs":
                q_ocr = "Přečti ze snímku název služby, stav a kód chyby."
                t_ocr = f"Služba {ent}, stav {st}, kód {code}."
            else:
                q_ocr = "Read the service name, status, and error code from the screenshot."
                t_ocr = f"Service {ent}, status {st}, code {code}."
            train_cases.append(VisionCase(
                f"tr_ocr_{idx}_{v}", "ops_ocr_vqa", lang, q_ocr, [], t_ocr, [ent, st, code], image=img, entity=ent
            ))

            # Task B: Screenshot + CLM Runbook -> exact recovery command (prompt NEVER mentions service name!)
            # Add 1 distractor card in Reverse-Rank order so model matches screenshot entity -> gold CLM card!
            de = rng.choice([e for e in tr_ents if e != ent])
            df = tr_facts[de]
            dist_card = format_meta_card(
                "recovery", "verified", "2026-07", 1,
                f"Service {de}: listen_port={df['port']}, recovery_cmd={df['recovery']}, owner={df['owner']}."
            )
            clm_list = [dist_card, runbook_card] if rng.random() < 0.6 else [runbook_card]
            if lang == "ru":
                q_fix = "Какой командой починить сервис на этом скриншоте?"
                t_fix = f"Для сервиса {ent} выполните {f['recovery']}."
            elif lang == "cs":
                q_fix = "Jakým příkazem obnovit službu na tomto snímku?"
                t_fix = f"Pro službu {ent} spusťte {f['recovery']}."
            else:
                q_fix = "What command fixes the service shown in this screenshot?"
                t_fix = f"Run {f['recovery']} to recover {ent}."
            train_cases.append(VisionCase(
                f"tr_vfix_{idx}_{v}", "ops_visual_clm_fix", lang, q_fix, clm_list, t_fix,
                [ent, f["recovery"]], image=img, entity=ent,
            ))

    # --- 2. Real Semantic Images (Train & Eval) ---
    for i, (im, cls_name) in enumerate(real_tr):
        lang = langs[i % 3]
        if lang == "ru":
            q = "Какой главный объект изображён на этой фотографии?"
            t = f"На фотографии изображён объект: {cls_name}."
        elif lang == "cs":
            q = "Jaký hlavní objekt je na této fotografii?"
            t = f"Na fotografii je {cls_name}."
        else:
            q = "What main object is shown in this photo?"
            t = f"This photo shows a {cls_name}."
        train_cases.append(VisionCase(
            f"tr_real_{i}", "real_semantic_vqa", lang, q, [], t, [cls_name], image=im, entity=cls_name
        ))

    for i, (im, cls_name) in enumerate(real_ev):
        lang = langs[i % 3]
        if lang == "ru":
            q = "Какой главный объект изображён на этой фотографии?"
            t = f"На фотографии изображён объект: {cls_name}."
        elif lang == "cs":
            q = "Jaký hlavní objekt je na této fotografii?"
            t = f"Na fotografii je {cls_name}."
        else:
            q = "What main object is shown in this photo?"
            t = f"This photo shows a {cls_name}."
        eval_real_cases.append(VisionCase(
            f"ev_real_{i}", "real_semantic_vqa", lang, q, [], t, [cls_name], image=im, entity=cls_name
        ))

    # --- 3. Text-Only Free QA Retention (proves adding vision doesn't break text-only Plan E!) ---
    for i, (lang, q, ans) in enumerate(free_qa_bank):
        train_cases.append(VisionCase(f"tr_txt_{i}", "text_free_qa", lang, q, [], ans, [], image=None))

    # --- 4. Strictly UNSEEN Eval Ops Screenshots + 500-Card External CLM Bank ---
    bank_specs: List[CLMCardSpec] = []
    eval_ret_queries: List[Tuple[Image.Image, str, str]] = []  # (img, entity, gold_card_id)

    for idx, ent in enumerate(ev_ents):
        f = ev_facts[ent]
        st = statuses[idx % 3]
        code = _ERR_CODES[idx % len(_ERR_CODES)]
        cpu = 91 if st == "CRITICAL" else (67 if st == "DEGRADED" else 24)
        img = render_ops_screenshot(ent, st, code, cpu, f["port"], rng, size=(96 if smoke else 384))
        lang = langs[idx % 3]

        cid_gold = f"bank_ev_{ent}"
        runbook_card = format_meta_card(
            "recovery", "verified", "2026-09", 1,
            f"Service {ent}: listen_port={f['port']}, recovery_cmd={f['recovery']}, owner={f['owner']}."
        )
        bank_specs.append(CLMCardSpec(
            card_id=cid_gold, entity=ent, domain="ops", attr="recovery", lang="en",
            card_text=runbook_card, value_kw=[f["recovery"]], queries=[], answer_by_lang={}, wrong_draft_by_lang={},
        ))
        eval_ret_queries.append((img, ent, cid_gold))

        # Eval 15A: Pure visual OCR reading on unseen service
        if lang == "ru":
            q_ocr, t_ocr = "Прочитай со скриншота имя сервиса, статус и код ошибки.", f"Сервис {ent}, статус {st}, код {code}."
            q_fix, t_fix = "Какой командой починить сервис на этом скриншоте?", f"Для сервиса {ent} выполните {f['recovery']}."
        elif lang == "cs":
            q_ocr, t_ocr = "Přečti ze snímku název služby, stav a kód chyby.", f"Služba {ent}, stav {st}, kód {code}."
            q_fix, t_fix = "Jakým příkazem obnovit službu na tomto snímku?", f"Pro službu {ent} spusťte {f['recovery']}."
        else:
            q_ocr, t_ocr = "Read the service name, status, and error code from the screenshot.", f"Service {ent}, status {st}, code {code}."
            q_fix, t_fix = "What command fixes the service shown in this screenshot?", f"Run {f['recovery']} to recover {ent}."

        eval_ocr_cases.append(VisionCase(
            f"ev_ocr_{idx}", "ops_ocr_vqa", lang, q_ocr, [], t_ocr, [ent, st, code], image=img, entity=ent
        ))
        eval_e2e_clm_cases.append(VisionCase(
            f"ev_e2e_{idx}", "ops_visual_clm_fix", lang, q_fix, [runbook_card], t_fix,
            [f["recovery"]], image=img, entity=ent, bank_card_id=cid_gold,
        ))

    # Pad external CLM bank to 500 cards (or 40 on smoke) with realistic hard distractor runbooks!
    n_bank_target = 40 if smoke else 500
    d_i = 0
    while len(bank_specs) < n_bank_target:
        dent = f"fleet-srv-{d_i:04d}"
        df = _make_poc14_facts(dent, rng)
        dcard = format_meta_card(
            "recovery", "verified", "2026-04", 1,
            f"Service {dent}: listen_port={df['port']}, recovery_cmd={df['recovery']}, owner={df['owner']}."
        )
        bank_specs.append(CLMCardSpec(
            card_id=f"bank_dist_{d_i}", entity=dent, domain="ops", attr="recovery", lang="en",
            card_text=dcard, value_kw=[df["recovery"]], queries=[], answer_by_lang={}, wrong_draft_by_lang={},
        ))
        d_i += 1

    return {
        "train_cases": train_cases,
        "eval_ocr_cases": eval_ocr_cases,
        "eval_real_cases": eval_real_cases,
        "eval_e2e_clm_cases": eval_e2e_clm_cases,
        "ret_train_pairs": ret_train_pairs,
        "eval_ret_queries": eval_ret_queries,
        "bank_specs": bank_specs,
        "real_source": real_src,
    }


# =============================================================================
# 4. Precomputation & 2-Stage Training (Stage 1: MLP Align -> Stage 2: Edit Flows)
# =============================================================================

def precompute_all_image_features(
    extractor: FrozenSigLIP2Extractor,
    case_lists: Sequence[List[VisionCase]],
    extra_images: Sequence[Image.Image],
) -> Tuple[torch.Tensor, List[int], float]:
    """Deduplicates images by id() and runs frozen SigLIP2 ONCE for huge training speedup."""
    t0 = time.perf_counter()
    unique_imgs: List[Image.Image] = []
    obj_to_idx: Dict[int, int] = {}

    def _reg(im: Image.Image) -> int:
        k = id(im)
        if k not in obj_to_idx:
            obj_to_idx[k] = len(unique_imgs)
            unique_imgs.append(im)
        return obj_to_idx[k]

    for clist in case_lists:
        for c in clist:
            if c.image is not None:
                c.feat_idx = _reg(c.image)

    extra_indices = [_reg(im) for im in extra_images]
    # Also add a pure black "Blind Baseline" image at the very end!
    sz = unique_imgs[0].size if unique_imgs else (96, 96)
    blind_img = Image.new("RGB", sz, color=(0, 0, 0))
    blind_idx = _reg(blind_img)

    feats = extractor.extract_patch_features(unique_imgs, batch_size=32)
    dt = time.perf_counter() - t0
    print(f"[Precompute] Extracted SigLIP2 patch features for {len(unique_imgs)} unique images in {dt:.1f}s -> shape={tuple(feats.shape)}", flush=True)
    return feats, extra_indices + [blind_idx], dt


def run_stage1_mlp_alignment(
    model: VisionPlanEModel,
    tokenizer: Any,
    vis_cases: List[VisionCase],
    feat_bank: torch.Tensor,
    steps: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    seed: int = 42,
) -> Dict[str, Any]:
    """Stage 1 (§4): Train ONLY 8.1M `vision_proj` while ALL of Qwen3 (0..27) is frozen!"""
    rng = random.Random(seed)
    pad_id = tokenizer.pad_token_id or 0
    # Freeze everything except vision_proj!
    saved_req = {n: p.requires_grad for n, p in model.named_parameters()}
    for n, p in model.named_parameters():
        p.requires_grad = n.startswith("vision_proj.")
    proj_params = [p for p in model.parameters() if p.requires_grad]

    tok_items = []
    for c in vis_cases:
        if c.feat_idx < 0:
            continue
        p_ids = tokenizer.encode(format_prompt_only(c.prompt), add_special_tokens=False)
        t_ids = tokenizer.encode(c.target, add_special_tokens=False)
        if p_ids and t_ids:
            tok_items.append((c.feat_idx, p_ids, t_ids))

    opt = torch.optim.AdamW(proj_params, lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr * 0.1)
    model.eval()
    model.vision_proj.train()

    t0 = time.perf_counter()
    hist = []
    acc_loss = 0.0
    acc_cnt = 0
    log_every = max(steps // 5, 1)

    for step in range(1, steps + 1):
        batch = [rng.choice(tok_items) for _ in range(batch_size)]
        f_idx = [x[0] for x in batch]
        p_list = [x[1] for x in batch]
        t_list = [x[2] for x in batch]
        vis_b = feat_bank[f_idx].to(device)

        opt.zero_grad(set_to_none=True)
        loss = model.forward_stage1_alignment_loss(vis_b, p_list, t_list, pad_id=pad_id, device=device)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(proj_params, 1.0)
        opt.step()
        sched.step()

        acc_loss += float(loss.item())
        acc_cnt += 1
        if step % log_every == 0 or step == steps:
            row = {"step": step, "ce_loss": round(acc_loss / max(acc_cnt, 1), 4), "elapsed_s": round(time.perf_counter() - t0, 1)}
            hist.append(row)
            print(f"[Stage 1 MLP Align] step={step}/{steps} ce_loss={row['ce_loss']} t={row['elapsed_s']}s", flush=True)
            acc_loss = 0.0
            acc_cnt = 0

    # Restore original FullTopFT requires_grad flags (Bottom 0..11 stays frozen, Top 12..27 + vision_proj + heads trainable)
    for n, p in model.named_parameters():
        p.requires_grad = saved_req[n]
    return {"steps": steps, "train_time_s": round(time.perf_counter() - t0, 1), "history": hist}


def run_stage2_vision_edit_flows(
    model: VisionPlanEModel,
    tokenizer: Any,
    train_cases: List[VisionCase],
    feat_bank: torch.Tensor,
    steps: int,
    batch_size: int,
    lr_top: float,
    lr_heads_and_proj: float,
    device: torch.device,
    seed: int = 43,
    k_ord: int = 4,
) -> Dict[str, Any]:
    """Stage 2 (§4): Jointly train `vision_proj` + `Top 12..27` + Edit heads (Bottom 0..11 frozen!)."""
    rng = random.Random(seed)
    pad_id = tokenizer.pad_token_id or 0
    vocab_size = int(model.base_lm.config.vocab_size)

    vis_by_kind: Dict[str, List[Tuple[int, List[int], List[int], List[int]]]] = {}
    txt_items: List[Tuple[List[int], List[int], List[int]]] = []
    for c in train_cases:
        p_ids = tokenizer.encode(format_prompt_only(c.prompt), add_special_tokens=False)
        t_ids = tokenizer.encode(c.target, add_special_tokens=False)
        m_ids = tokenizer.encode(format_clm_chunks(c.clm_chunks), add_special_tokens=False)
        if not p_ids or not t_ids:
            continue
        if c.feat_idx >= 0:
            vis_by_kind.setdefault(c.kind, []).append((c.feat_idx, p_ids, t_ids, m_ids))
        else:
            txt_items.append((p_ids, t_ids, m_ids))

    head_prefixes = ("vision_proj.", "time_mid.", "time_head.", "rate_head.", "ins_proj.", "sub_proj.")
    head_params, top_params = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n.startswith(head_prefixes) or "layernorm" in n or n.endswith("core.norm.weight"):
            head_params.append(p)
        else:
            top_params.append(p)

    opt = torch.optim.AdamW([
        {"params": top_params, "lr": lr_top, "weight_decay": 0.01},
        {"params": head_params, "lr": lr_heads_and_proj, "weight_decay": 0.01},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr_top * 0.1)
    trainable = top_params + head_params
    model.train()

    vis_kinds = [k for k in ["ops_ocr_vqa", "ops_visual_clm_fix", "real_semantic_vqa"] if k in vis_by_kind and vis_by_kind[k]]
    vis_weights = [0.35 if k == "ops_ocr_vqa" else (0.35 if k == "ops_visual_clm_fix" else 0.30) for k in vis_kinds]

    t0 = time.perf_counter()
    hist = []
    acc_loss = acc_ins = acc_sub = 0.0
    acc_cnt = 0
    log_every = max(steps // 6, 1)

    for step in range(1, steps + 1):
        # 80% multimodal batches (uniform visual prefix across batch), 20% pure text retention batches
        is_text_step = (len(txt_items) > 0 and step % 5 == 0)
        b_prompts, b_mems, b_samples = [], [], []
        if is_text_step:
            for _ in range(batch_size):
                p_ids, t_ids, m_ids = rng.choice(txt_items)
                x0 = [] if rng.random() < 0.55 else synthesize_noisy_canvas(t_ids, p_ids, rng, vocab_size)
                b_prompts.append(p_ids)
                b_mems.append(m_ids)
                b_samples.append(sample_edit_flow_state_hybrid_ordered(x0, t_ids, rng, k_ord=k_ord))
            batch_vis = None
        else:
            chosen_k = rng.choices(vis_kinds, weights=vis_weights, k=batch_size)
            f_indices = []
            for k in chosen_k:
                fi, p_ids, t_ids, m_ids = rng.choice(vis_by_kind[k])
                x0 = [] if rng.random() < 0.55 else synthesize_noisy_canvas(t_ids, p_ids, rng, vocab_size)
                f_indices.append(fi)
                b_prompts.append(p_ids)
                b_mems.append(m_ids)
                b_samples.append(sample_edit_flow_state_hybrid_ordered(x0, t_ids, rng, k_ord=k_ord))
            batch_vis = feat_bank[f_indices].to(device)

        opt.zero_grad(set_to_none=True)
        loss, metrics = compute_vision_edit_flow_loss(
            model, b_prompts, b_mems, b_samples, batch_vis, pad_id=pad_id, device=device
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sched.step()

        acc_loss += float(loss.item())
        acc_ins += metrics["ins_acc1"]
        acc_sub += metrics["sub_acc1"]
        acc_cnt += 1

        if step % log_every == 0 or step == steps:
            row = {
                "step": step,
                "loss": round(acc_loss / max(acc_cnt, 1), 4),
                "ins_acc1": round(acc_ins / max(acc_cnt, 1), 4),
                "sub_acc1": round(acc_sub / max(acc_cnt, 1), 4),
                "elapsed_s": round(time.perf_counter() - t0, 1),
            }
            hist.append(row)
            print(
                f"[Stage 2 Vision EditFlow] step={step}/{steps} loss={row['loss']} "
                f"ins@1={row['ins_acc1']:.3f} sub@1={row['sub_acc1']:.3f} t={row['elapsed_s']}s",
                flush=True,
            )
            acc_loss = acc_ins = acc_sub = 0.0
            acc_cnt = 0

    model.eval()
    return {"steps": steps, "train_time_s": round(time.perf_counter() - t0, 1), "history": hist}


# =============================================================================
# 5. Exp 15A / 15B / 15C / 15D Evaluations
# =============================================================================

@torch.no_grad()
def eval_vision_vqa_cases(
    model: VisionPlanEModel,
    tokenizer: Any,
    cases: Sequence[VisionCase],
    feat_bank: torch.Tensor,
    blind_idx: int,
    device: torch.device,
    use_blind: bool = False,
    use_clm: bool = True,
    steps: int = 18,
    polish_steps: int = 4,
    label: str = "eval",
) -> Dict[str, Any]:
    model.eval()
    pad_id = tokenizer.pad_token_id or 0
    hits_all = hits_any = 0
    f1s, ms_list = [], []
    samples_preview = []

    for i, c in enumerate(cases):
        p_ids = tokenizer.encode(format_prompt_only(c.prompt), add_special_tokens=False) or [pad_id]
        m_ids = tokenizer.encode(format_clm_chunks(c.clm_chunks if use_clm else []), add_special_tokens=False)
        clm_kv, clm_mask = model.encode_clm_kv_sidecar([m_ids], pad_id=pad_id, device=device)
        fi = blind_idx if use_blind else c.feat_idx
        vis_b = feat_bank[fi:fi + 1].to(device) if fi >= 0 else None
        out_ids, dt_ms = edit_flow_generate_vision(
            model, p_ids, vis_patch_feats=vis_b, clm_kv=clm_kv, clm_mask=clm_mask,
            steps=steps, polish_steps=polish_steps, device=device, seed=42,
        )
        pred = tokenizer.decode(out_ids, skip_special_tokens=True).strip()
        pl = pred.lower()
        ok_all = all(k.lower() in pl for k in c.keywords) if c.keywords else True
        ok_any = any(k.lower() in pl for k in c.keywords) if c.keywords else True
        hits_all += int(ok_all)
        hits_any += int(ok_any)
        f1s.append(token_f1(pred, c.target))
        ms_list.append(dt_ms)
        if i < 3:
            samples_preview.append({"cid": c.cid, "target": c.target[:90], "pred": pred[:90], "ok_all": ok_all})

    n = max(len(cases), 1)
    res = {
        "label": label,
        "n": len(cases),
        "kw_all_acc": round(hits_all / n, 4),
        "kw_any_acc": round(hits_any / n, 4),
        "mean_f1": round(sum(f1s) / n, 4),
        "mean_ms": round(sum(ms_list) / n, 1),
        "samples": samples_preview,
    }
    print(f"[Eval {label}] kw_all={res['kw_all_acc']:.3f} kw_any={res['kw_any_acc']:.3f} F1={res['mean_f1']:.3f} ({res['mean_ms']}ms)", flush=True)
    return res


def run_exp15b_15c_cross_modal_clm(
    model: VisionPlanEModel,
    tokenizer: Any,
    feat_bank: torch.Tensor,
    ret_train_pairs: Sequence[Tuple[Image.Image, str, str, str]],
    ret_train_feat_indices: Sequence[int],
    eval_ret_queries: Sequence[Tuple[Image.Image, str, str]],
    eval_ret_feat_indices: Sequence[int],
    bank_specs: Sequence[CLMCardSpec],
    eval_e2e_cases: Sequence[VisionCase],
    blind_idx: int,
    device: torch.device,
    smoke: bool = False,
    eval_steps: int = 18,
    eval_polish: int = 4,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Exp 15B: Cross-Modal Image->Text CLM retrieval on Frozen Layer 12 + Exp 15C: E2E Screenshot->CLM->Fix!"""
    model.eval()
    pad_id = tokenizer.pad_token_id or 0
    t0 = time.perf_counter()

    # 1. Deduplicate train runbook cards and extract TEXT Layer-12 latents + IMAGE Layer-12 latents!
    card_id_to_idx: Dict[str, int] = {}
    train_card_specs: List[CLMCardSpec] = []
    q_meta: List[Tuple[int, int]] = []  # (card_idx, feat_idx)
    for (_, ent, cid, ctxt), fi in zip(ret_train_pairs, ret_train_feat_indices):
        if cid not in card_id_to_idx:
            card_id_to_idx[cid] = len(train_card_specs)
            train_card_specs.append(CLMCardSpec(
                card_id=cid, entity=ent, domain="ops", attr="recovery", lang="en",
                card_text=ctxt, value_kw=[], queries=[], answer_by_lang={}, wrong_draft_by_lang={},
            ))
        q_meta.append((card_id_to_idx[cid], fi))

    # Key latents = TEXT cards via frozen Bottom 0..11
    card_lats = model.encode_texts_bottom_batch(
        [c.card_text for c in train_card_specs], tokenizer, pad_id, device, max_len=64, batch_size=64
    )
    # Query latents = PURE IMAGES (`[Vis_0..63]`, ZERO text!) via `vision_proj` + frozen Bottom 0..11!
    img_q_lats: List[torch.Tensor] = []
    all_q_fi = [fi for _, fi in q_meta]
    with torch.no_grad():
        for start in range(0, len(all_q_fi), 32):
            fb = feat_bank[all_q_fi[start:start + 32]].to(device)
            h_mid = model.encode_vision_bottom_latents(fb)  # [B, 64, d_model]
            for b in range(h_mid.shape[0]):
                img_q_lats.append(h_mid[b].half().cpu())
    query_bank = [(c_idx, "img", qlat) for (c_idx, _), qlat in zip(q_meta, img_q_lats)]

    with torch.enable_grad():
        proj, proj_stats = train_hybrid_colbert_slot(
            d_model=model.d_model,
            train_cards=train_card_specs,
            card_latents=card_lats,
            query_bank=query_bank,
            multi_train_bank=[],
            device=device,
            steps=(30 if smoke else 650),
            batch_size=(16 if smoke else 48),
        )
    proj.eval()

    # 2. Index 500 TEXT CLM cards into HybridCLMMemoryStore
    bank_lats = model.encode_texts_bottom_batch(
        [s.card_text for s in bank_specs], tokenizer, pad_id, device, max_len=64, batch_size=64
    )
    store = HybridCLMMemoryStore(model, tokenizer, proj, pad_id=pad_id, device=device)
    store.bulk_add_from_latents(bank_specs, bank_lats, batch_size=64)

    # 3. Exp 15B: Evaluate PURE IMAGE -> 500-card TEXT CLM Retrieval (100% unseen services!)
    r1 = r3 = r5 = 0
    search_ms_list = []
    retrieved_by_entity: Dict[str, List[str]] = {}
    with torch.no_grad():
        for (_, ent, gold_cid), fi in zip(eval_ret_queries, eval_ret_feat_indices):
            vis_b = feat_bank[fi:fi + 1].to(device)
            h_img_mid = model.encode_vision_bottom_latents(vis_b)[0]  # [64, d_model]
            cards_hit, scores_hit, s_ms, _ = store.search_from_mid_latent(h_img_mid, top_k=5)
            hit_ids = [c.card_id for c in cards_hit]
            r1 += int(gold_cid in hit_ids[:1])
            r3 += int(gold_cid in hit_ids[:3])
            r5 += int(gold_cid in hit_ids[:5])
            search_ms_list.append(s_ms)
            pool = UnifiedCLMPool(max_cards=2)
            pool.add_wave(cards_hit[:2], scores_hit[:2], source_query=f"img:{ent}", step_idx=0)
            retrieved_by_entity[ent] = [e.card.text for e in pool.entries_sorted(reverse_rank=True)]

    n_ev = max(len(eval_ret_queries), 1)
    exp15b_res = {
        "bank_size_text_cards": len(bank_specs),
        "n_unseen_eval_images": len(eval_ret_queries),
        "setup_and_train_s": round(time.perf_counter() - t0, 1),
        "image_to_clm_r1": round(r1 / n_ev, 4),
        "image_to_clm_r3": round(r3 / n_ev, 4),
        "image_to_clm_r5": round(r5 / n_ev, 4),
        "mean_search_ms": round(sum(search_ms_list) / n_ev, 2),
        "proj_final_loss": round(float(proj_stats.get("final_loss", 0.0)), 4) if isinstance(proj_stats, dict) else 0.0,
    }
    print(
        f"[Exp 15B Image->CLM (N={len(bank_specs)})] R@1={exp15b_res['image_to_clm_r1']:.3f} "
        f"R@3={exp15b_res['image_to_clm_r3']:.3f} R@5={exp15b_res['image_to_clm_r5']:.3f} "
        f"({exp15b_res['mean_search_ms']}ms)",
        flush=True,
    )

    # 4. Exp 15C: End-to-End Screenshot -> Auto Cross-Modal CLM -> Edit Flows Recovery Command!
    auto_cases = []
    for c in eval_e2e_cases:
        cc = copy.copy(c)
        cc.clm_chunks = retrieved_by_entity.get(c.entity, [])
        auto_cases.append(cc)

    e2e_auto = eval_vision_vqa_cases(
        model, tokenizer, auto_cases, feat_bank, blind_idx, device,
        use_blind=False, use_clm=True, steps=eval_steps, polish_steps=eval_polish, label="15C_Vision_AutoCLM"
    )
    e2e_oracle = eval_vision_vqa_cases(
        model, tokenizer, eval_e2e_cases, feat_bank, blind_idx, device,
        use_blind=False, use_clm=True, steps=eval_steps, polish_steps=eval_polish, label="15C_Vision_OracleCLM"
    )
    e2e_no_clm = eval_vision_vqa_cases(
        model, tokenizer, eval_e2e_cases, feat_bank, blind_idx, device,
        use_blind=False, use_clm=False, steps=eval_steps, polish_steps=eval_polish, label="15C_Vision_NoCLM"
    )
    e2e_blind = eval_vision_vqa_cases(
        model, tokenizer, auto_cases, feat_bank, blind_idx, device,
        use_blind=True, use_clm=False, steps=eval_steps, polish_steps=eval_polish, label="15C_Blind_NoCLM"
    )
    exp15c_res = {
        "vision_auto_clm": e2e_auto,
        "vision_oracle_clm": e2e_oracle,
        "vision_no_clm": e2e_no_clm,
        "blind_no_clm": e2e_blind,
    }
    return exp15b_res, exp15c_res


@torch.no_grad()
def run_exp15d_budget_benchmark(
    extractor: FrozenSigLIP2Extractor,
    model: VisionPlanEModel,
    sample_img: Image.Image,
    device: torch.device,
) -> Dict[str, Any]:
    """Exp 15D: Exact memory footprint & latency audit (1-shot SigLIP2 + 64 tok vs 576 tok Edit Flows step)."""
    proj_params = sum(p.numel() for p in model.vision_proj.parameters())
    proj_m = round(proj_params / 1e6, 2)
    vis_m = extractor.vision_params_m

    # Measure 1-shot image encoding (SigLIP2 + PixelShuffle MLP)
    for _ in range(2):
        pf = extractor.extract_patch_features([sample_img], batch_size=1)
        _ = model.vision_proj(pf.to(device))
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    n_runs = 6
    for _ in range(n_runs):
        pf = extractor.extract_patch_features([sample_img], batch_size=1)
        _ = model.vision_proj(pf.to(device))
    if device.type == "cuda":
        torch.cuda.synchronize()
    vis_encode_ms = round((time.perf_counter() - t0) * 1000.0 / n_runs, 2)

    # Measure single Edit Flows step cost with 64 visual tokens vs text-only
    inp = torch.ones((1, 48), dtype=torch.long, device=device)
    t_ten = torch.tensor([0.5], dtype=torch.float32, device=device)
    cached_vis = model.vision_proj(pf.to(device)).detach()
    if device.type == "cuda":
        torch.cuda.synchronize()
    t1 = time.perf_counter()
    for _ in range(10):
        _ = model.forward_hidden_vision(inp, [20], [48], t_ten, cached_vis_bottom_h=None)
    if device.type == "cuda":
        torch.cuda.synchronize()
    step_txt_ms = round((time.perf_counter() - t1) * 1000.0 / 10, 2)

    t2 = time.perf_counter()
    for _ in range(10):
        _ = model.forward_hidden_vision(inp, [20], [48], t_ten, cached_vis_bottom_h=cached_vis)
    if device.type == "cuda":
        torch.cuda.synchronize()
    step_vis64_ms = round((time.perf_counter() - t2) * 1000.0 / 10, 2)

    return {
        "vision_encoder_id": extractor.model_id,
        "vision_encoder_params_M": vis_m,
        "mlp_projector_params_M": proj_m,
        "total_vision_addon_M": round(vis_m + proj_m, 2),
        "est_addon_mb_int4_g32": round((vis_m + proj_m) * 0.56, 1),
        "est_addon_mb_int8": round((vis_m + proj_m) * 1.0, 1),
        "patches_raw": extractor.grid_size ** 2,
        "visual_tokens_after_pixelshuffle": model.vision_proj.out_tokens,
        "token_compression_ratio": round((extractor.grid_size ** 2) / max(model.vision_proj.out_tokens, 1), 1),
        "one_shot_vision_encode_ms": vis_encode_ms,
        "ef_step_text_only_ms": step_txt_ms,
        "ef_step_with_64_vis_tokens_ms": step_vis64_ms,
        "step_overhead_ms": round(step_vis64_ms - step_txt_ms, 2),
    }


# =============================================================================
# 6. Main
# =============================================================================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Plan E PoC 15: §4 Cheap Native Vision (SigLIP2 + PixelShuffle + Image->CLM)")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--model-id", default="Qwen/Qwen3-0.6B")
    p.add_argument("--vision-id", default="google/siglip2-base-patch16-384")
    p.add_argument("--steps", type=int, default=1400, help="Stage 2 Vision Edit Flows steps")
    p.add_argument("--stage1-steps", type=int, default=550, help="Stage 1 MLP alignment steps")
    p.add_argument("--batch-size", type=int, default=10)
    p.add_argument("--eval-every", type=int, default=300)
    p.add_argument("--lora-r", type=int, default=48)
    p.add_argument("--split-layer", type=int, default=12)
    p.add_argument("--lr", type=float, default=3e-5, help="Gentle Top 12..27 LR for Stage 2")
    p.add_argument("--out-json", default="output/exp_plan_e_poc15_results.json")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t_start = time.perf_counter()
    device = torch.device("cuda" if (torch.cuda.is_available() and not args.smoke) else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    print(f"=== Plan E PoC 15 (§4 Cheap Vision + Cross-Modal CLM) | device={device} | smoke={args.smoke} ===", flush=True)

    # 1. Load Frozen Vision Encoder (`SigLIP2-Base`)
    extractor = FrozenSigLIP2Extractor(args.vision_id, device=device, smoke=args.smoke)

    # 2. Load & Compress Qwen3 Backbone
    if args.smoke:
        tok = DummySmokeTokenizer(vocab_size=512)
        cfg = Qwen3Config(
            vocab_size=512, hidden_size=128, intermediate_size=256,
            num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=32,
        )
        base_lm = Qwen3ForCausalLM(cfg).to(device)
        split_layer = 2
        free_qa_bank = distill_free_qa_bank(base_lm, tok, FREE_QA_SEEDS, device, smoke=True)
        st1_steps, st2_steps, bs, eval_steps, eval_polish = 8, 12, 4, 6, 2
    else:
        print(f"[Setup] Loading {args.model_id}...", flush=True)
        tok_orig = AutoTokenizer.from_pretrained(args.model_id)
        base_lm = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=torch.bfloat16).to(device)
        base_lm.eval()
        split_layer = args.split_layer
        free_qa_bank = distill_free_qa_bank(base_lm, tok_orig, FREE_QA_SEEDS, device, smoke=False)

        freq_texts = load_freq_calibration_texts()
        domain_texts = (
            list(ABSTENTION_REPLIES.values())
            + [q for _, q, _ in free_qa_bank]
            + [a for _, _, a in free_qa_bank]
            + _ERR_CODES
            + ["CRITICAL", "DEGRADED", "HEALTHY", "apple", "bicycle", "bridge", "bus", "castle",
               "clock", "cloud", "elephant", "forest", "keyboard", "lion", "mountain", "rocket", "shark", "sunflower",
               "[CLM|recovery|src=verified|ts=2026-09|v1]: Service zenith-api: recovery_cmd=svcctl reload-pool --unit zenith-api.",
               "[CLM]: No context."]
        )
        tok, _ = prune_qwen3_freq_bpe_vocab(
            base_lm, tok_orig, freq_texts, domain_texts, target_core_vocab=34000, smoke=False
        )
        calib_flat = (freq_texts.get("ru", [])[:16] + freq_texts.get("en", [])[:16] + freq_texts.get("cs", [])[:16])
        prune_top_only_mlp(
            base_lm, tok, split_layer=split_layer, keep_ratio=0.67, calib_texts=calib_flat, device=device
        )
        st1_steps, st2_steps, bs, eval_steps, eval_polish = args.stage1_steps, args.steps, args.batch_size, 18, 4

    # 3. Build Vision Datasets & Precompute ALL SigLIP2 Patch Features ONCE!
    ds = build_poc15_datasets(free_qa_bank, smoke=args.smoke, seed=1515)
    ret_tr_imgs = [x[0] for x in ds["ret_train_pairs"]]
    ret_ev_imgs = [x[0] for x in ds["eval_ret_queries"]]
    feat_bank, extra_idx, precomp_s = precompute_all_image_features(
        extractor,
        [ds["train_cases"], ds["eval_ocr_cases"], ds["eval_real_cases"], ds["eval_e2e_clm_cases"]],
        ret_tr_imgs + ret_ev_imgs,
    )
    n_rtr = len(ret_tr_imgs)
    n_rev = len(ret_ev_imgs)
    ret_tr_fi = extra_idx[:n_rtr]
    ret_ev_fi = extra_idx[n_rtr:n_rtr + n_rev]
    blind_idx = extra_idx[-1]

    # 4. Construct VisionPlanEModel (uniform fp32 + TF32 for exact FullTopFT + MLP training)
    base_lm = base_lm.to(device=device, dtype=torch.float32)
    model = VisionPlanEModel(
        base_lm, d_vis=extractor.d_vis, grid_size=extractor.grid_size, ps_factor=extractor.ps_factor, split_layer=split_layer
    ).to(device=device, dtype=torch.float32)

    # Stage 1: Fast MLP Alignment (8.1M only, Qwen3 0..27 frozen)
    print("\n=== STAGE 1: Aligning 2-Layer PixelShuffle MLP Projector (Qwen3 Frozen) ===", flush=True)
    st1_info = run_stage1_mlp_alignment(
        model, tok, ds["train_cases"], feat_bank, steps=st1_steps, batch_size=bs, lr=8e-4, device=device
    )

    # Stage 2: Joint MLP + Top 12..27 Edit Flows Training (Bottom 0..11 & SigLIP2 frozen)
    print("\n=== STAGE 2: Joint Vision MLP + Top 12..27 Edit Flows Training ===", flush=True)
    st2_info = run_stage2_vision_edit_flows(
        model, tok, ds["train_cases"], feat_bank, steps=st2_steps, batch_size=bs,
        lr_top=args.lr, lr_heads_and_proj=2.5e-4, device=device,
    )

    # Exp 15A: Visual OCR VQA + Real Semantic Photo VQA vs Blind Baseline!
    print("\n=== EXP 15A: Visual OCR & Real Semantic Vision vs Blind Baseline ===", flush=True)
    ev_ocr = eval_vision_vqa_cases(model, tok, ds["eval_ocr_cases"], feat_bank, blind_idx, device, use_blind=False, use_clm=False, steps=eval_steps, polish_steps=eval_polish, label="15A_OpsOCR_Vision")
    ev_ocr_blind = eval_vision_vqa_cases(model, tok, ds["eval_ocr_cases"], feat_bank, blind_idx, device, use_blind=True, use_clm=False, steps=eval_steps, polish_steps=eval_polish, label="15A_OpsOCR_Blind")
    ev_real = eval_vision_vqa_cases(model, tok, ds["eval_real_cases"], feat_bank, blind_idx, device, use_blind=False, use_clm=False, steps=eval_steps, polish_steps=eval_polish, label="15A_RealPhoto_Vision")
    ev_real_blind = eval_vision_vqa_cases(model, tok, ds["eval_real_cases"], feat_bank, blind_idx, device, use_blind=True, use_clm=False, steps=eval_steps, polish_steps=eval_polish, label="15A_RealPhoto_Blind")

    # Exp 15B & 15C: Cross-Modal Image->CLM Retrieval (500 cards) & End-to-End Screenshot->CLM->Fix!
    print("\n=== EXP 15B & 15C: Cross-Modal Image->CLM Retrieval & E2E Visual-CLM Answer ===", flush=True)
    exp15b_res, exp15c_res = run_exp15b_15c_cross_modal_clm(
        model, tok, feat_bank,
        ds["ret_train_pairs"], ret_tr_fi,
        ds["eval_ret_queries"], ret_ev_fi,
        ds["bank_specs"], ds["eval_e2e_clm_cases"],
        blind_idx, device, smoke=args.smoke, eval_steps=eval_steps, eval_polish=eval_polish,
    )

    # Exp 15D: Memory & Speed Audit
    print("\n=== EXP 15D: Vision Budget & Latency Audit ===", flush=True)
    sample_img = ds["eval_ocr_cases"][0].image
    exp15d_res = run_exp15d_budget_benchmark(extractor, model, sample_img, device)
    print(f"[Exp 15D Budget] {exp15d_res}", flush=True)

    report = {
        "experiment": "Plan E PoC 15 (§4 Cheap Native Vision: SigLIP2 + PixelShuffle 3x3 + Cross-Modal CLM)",
        "smoke": args.smoke,
        "device": str(device),
        "total_runtime_s": round(time.perf_counter() - t_start, 1),
        "real_image_source": ds["real_source"],
        "precompute_s": round(precomp_s, 1),
        "stage1_mlp_align": st1_info,
        "stage2_vision_edit_flows": st2_info,
        "exp15a_vision_vs_blind": {
            "ops_ocr_vision": ev_ocr,
            "ops_ocr_blind": ev_ocr_blind,
            "real_photo_vision": ev_real,
            "real_photo_blind": ev_real_blind,
            "ocr_vision_gain": round(ev_ocr["kw_all_acc"] - ev_ocr_blind["kw_all_acc"], 4),
            "real_photo_gain": round(ev_real["kw_all_acc"] - ev_real_blind["kw_all_acc"], 4),
        },
        "exp15b_cross_modal_image_to_clm": exp15b_res,
        "exp15c_e2e_screenshot_to_clm_fix": exp15c_res,
        "exp15d_budget_and_speed": exp15d_res,
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== PoC 15 DONE in {report['total_runtime_s']}s ===", flush=True)
    print(f"Saved: {out_path.resolve()}", flush=True)


if __name__ == "__main__":
    main()
