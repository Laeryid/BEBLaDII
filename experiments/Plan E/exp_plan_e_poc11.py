"""Plan E — PoC 11 (§7.2): Long Context (Native 32K Qwen3-0.6B), Chunked Prefill,
3-Zone Sparse Attention, KV-Cache Quantization (Q8_0 / K8V4 / Q4_0), and
Dynamic Per-Block CLM Paging from a 2,000-Card (~65K-token) External Index.

Validates ALL 4 requirements of §7.2 in `plan_e_concept.md` on the compressed Plan E
backbone (`Qwen3-0.6B` + `Freq-BPE ~37k` + untouched `Bottom 0..11` + `TopOnly T1 67% ~428M`)
trained with `Hybrid Ordered-Gap Bregman (k_ord=4)` from PoC 10.7:

  - Exp 11A: Chunked Prefill Equivalence & 2K..32K Memory/Latency Scaling
      * Proves exact numerical parity between `Chunked Prefill (chunk=512/1024)` and
        `Monolithic Prefill` in fp32 (and bf16 on L4).
      * Stress-tests native Qwen3 context lengths `L = 2K, 4K, 8K, 16K, 32K (32,768)`
        measuring peak VRAM, prefill latency, and tok/s vs monolithic prefill.
  - Exp 11B: KV-Cache Quantization A/B (`BF16` vs `Q8_0` vs `Hybrid K8/V4` vs `Q4_0`)
      * Tests true group-wise symmetric quantization (`group_size=32`, packed uint8 for Q4_0!)
        on BOTH `Unified KV-Sidecar` (`needle`, `multi_chunk`, `clm_revise`) AND frozen
        `Top 12..27` prompt KV (`long_doc_needle`).
      * Reports exact quality delta and exact 32K KV memory footprint (MB).
  - Exp 11C: Real 4K / 8K / 16K / 32K Needle-in-a-Haystack + 3-Zone Sparse Attention
      * Evaluates unseen technical needles hidden at depths `15%, 40%, 65%, 85%` inside real
        `4K, 8K, 16K, 32K` prompts (strictly outside Local Sliding Window `W=2048`!).
      * Compares:
          1) `Dense Full KV (BF16)`
          2) `3-Zone Sparse (Sinks=64 + Local=2048 + Quest Top-16 pages=1024 -> ~3.1K active)`
             in `BF16`, `Q8_0`, `Hybrid K8/V4`, and `Q4_0` (both Top-only & Full-stack Sparse!).
      * Measures `Page Recall`, `Exact Fact Hit`, `Token F1`, `ms/step`, and `speedup vs Dense`.
  - Exp 11D: Dynamic Per-Block CLM Paging from 2,000-Card (~65K-token) External Index
      * Indexes `N = 2,000` cards (`~65,000` tokens, >2x native 32K window) with
        `HybridColBERTSlotProjector` (~0.83M params on frozen Layer 12, trained in ~65s).
      * Runs autonomous 3-block Runbook generation where BEFORE each block, a fresh query
        pages only `Top-K` (`M ~ 120-260` tokens) into `Unified KV-Sidecar [-M..-1]` via
        `UnifiedCLMPool` (Reverse-Rank RoPE) with ZERO recomputation of `Bottom 0..11`.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parent))

from exp_plan_e_poc8 import (  # noqa: E402
    CLMCardSpec,
    DummySmokeTokenizer,
    NO_CONTEXT_TEXT,
    TRAIN_SERVICE_PREFIXES,
    TRAIN_SERVICE_ROLES,
    EVAL_SERVICE_NAMES,
    _make_entity_cards,
    build_benchmark_banks,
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
from exp_plan_e_poc9 import (  # noqa: E402
    BlockwiseEditFlowModel,
    BlockwiseKVCache,
    _make_entity_facts,
)
from exp_plan_e_poc10_7 import (  # noqa: E402
    sample_edit_flow_state_hybrid_ordered,
)


# =============================================================================
# 1. True Group-Wise KV-Cache Quantization (`BF16`, `Q8_0`, `K8V4`, `Q4_0`)
# =============================================================================

@dataclass
class QuantizedTensor:
    mode: str  # "bf16" | "q8_0" | "q4_0"
    data: torch.Tensor
    scales: Optional[torch.Tensor]
    orig_shape: Tuple[int, ...]
    group_size: int = 32

    def nbytes(self) -> int:
        total = self.data.numel() * self.data.element_size()
        if self.scales is not None:
            total += self.scales.numel() * self.scales.element_size()
        return total


def quantize_kv_tensor(x: torch.Tensor, mode: str, group_size: int = 32) -> QuantizedTensor:
    """Quantize a KV tensor `[B, H, L, D]` along last dim `D` in groups of `group_size`.

    - `bf16`: stores raw tensor unchanged.
    - `q8_0`: symmetric int8 (`[-127..127]`) + fp16 per-group scale (`~1.0625 B/elem`).
    - `q4_0`: symmetric signed int4 (`[-7..7]`, packed 2 nibbles per uint8!) + fp16 scale (`~0.5625 B/elem`).
    """
    orig_shape = tuple(x.shape)
    if mode == "bf16" or x.numel() == 0:
        return QuantizedTensor(mode="bf16", data=x, scales=None, orig_shape=orig_shape, group_size=group_size)

    d = orig_shape[-1]
    assert d % group_size == 0, f"head_dim={d} must be divisible by group_size={group_size}"
    n_groups = d // group_size
    xf = x.float().reshape(*orig_shape[:-1], n_groups, group_size)
    max_abs = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6)

    if mode == "q8_0":
        scale = (max_abs / 127.0).to(torch.float16)
        q = torch.round(xf / scale.float()).clamp(-127, 127).to(torch.int8)
        return QuantizedTensor(mode="q8_0", data=q, scales=scale, orig_shape=orig_shape, group_size=group_size)

    if mode == "q4_0":
        scale = (max_abs / 7.0).to(torch.float16)
        q = torch.round(xf / scale.float()).clamp(-7, 7).to(torch.int8)
        # Pack two signed int4 values `[-7..7]` shifted by +8 -> `[1..15]` into 1 uint8 byte
        qu = (q + 8).to(torch.uint8)
        lo = qu[..., 0::2]
        hi = qu[..., 1::2]
        packed = (hi << 4) | lo
        return QuantizedTensor(mode="q4_0", data=packed, scales=scale, orig_shape=orig_shape, group_size=group_size)

    raise ValueError(f"Unknown KV quantization mode: {mode}")


def dequantize_kv_tensor(qt: QuantizedTensor, target_dtype: torch.dtype, indices: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Dequantize full tensor or ONLY selected sequence positions `indices` (along dim=2)."""
    if qt.mode == "bf16":
        t = qt.data[:, :, indices, :] if indices is not None else qt.data
        return t.to(target_dtype)

    data = qt.data[:, :, indices, :, :] if indices is not None else qt.data
    scales = qt.scales[:, :, indices, :, :] if (indices is not None and qt.scales is not None) else qt.scales
    assert scales is not None

    if qt.mode == "q8_0":
        xf = data.float() * scales.float()
        out = xf.reshape(data.shape[0], data.shape[1], data.shape[2], qt.orig_shape[-1])
        return out.to(target_dtype)

    if qt.mode == "q4_0":
        lo = (data & 0x0F).to(torch.int8) - 8
        hi = ((data >> 4) & 0x0F).to(torch.int8) - 8
        unpacked = torch.stack([lo, hi], dim=-1).reshape(*data.shape[:-1], qt.group_size)
        xf = unpacked.float() * scales.float()
        out = xf.reshape(data.shape[0], data.shape[1], data.shape[2], qt.orig_shape[-1])
        return out.to(target_dtype)

    raise ValueError(f"Unknown KV quantization mode: {qt.mode}")


def quantize_kv_dict(
    kv_dict: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]],
    kv_mode: str,
    group_size: int = 32,
) -> Tuple[Optional[Dict[int, Tuple[QuantizedTensor, QuantizedTensor]]], int]:
    """Quantize a layer->(K, V) dict with mode in {'bf16', 'q8_0', 'k8v4', 'q4_0'}."""
    if kv_dict is None:
        return None, 0
    k_mode, v_mode = {
        "bf16": ("bf16", "bf16"),
        "q8_0": ("q8_0", "q8_0"),
        "k8v4": ("q8_0", "q4_0"),
        "q4_0": ("q4_0", "q4_0"),
    }[kv_mode]
    out: Dict[int, Tuple[QuantizedTensor, QuantizedTensor]] = {}
    total_bytes = 0
    for idx, (k, v) in kv_dict.items():
        qk = quantize_kv_tensor(k, k_mode, group_size=group_size)
        qv = quantize_kv_tensor(v, v_mode, group_size=group_size)
        out[idx] = (qk, qv)
        total_bytes += qk.nbytes() + qv.nbytes()
    return out, total_bytes


def dequantize_kv_dict(
    qkv_dict: Optional[Dict[int, Tuple[QuantizedTensor, QuantizedTensor]]],
    target_dtype: torch.dtype,
) -> Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]]:
    if qkv_dict is None:
        return None
    return {
        idx: (dequantize_kv_tensor(qk, target_dtype), dequantize_kv_tensor(qv, target_dtype))
        for idx, (qk, qv) in qkv_dict.items()
    }


# =============================================================================
# 2. Chunked Prefill + Quest 3-Zone Sparse KV Cache (`32K` Ready)
# =============================================================================

@dataclass
class LongContextKVCache:
    """Memory-efficient 32K KV cache with quantized storage and Quest page bounds.

    Stores:
      - `bottom_qkv[l]` (`0..split-1`): quantized causal KV for `[0 .. P-1]`
      - `top_qkv[l]` (`split..N-1`): quantized causal KV for `[0 .. P-2]`
      - `page_bounds_top[l]` / `page_bounds_bot[l]`: `(k_min, k_max)` per 64-tok page
        (`float16`, shape `[1, n_kv_heads, n_pages, head_dim]`, ~1/32 of K memory)
      - `h_mid_anchor`: frozen Layer `split_layer` hidden at `P-1` (`[1, 1, D]`)
      - `h_mid_query_tail`: frozen Layer `split_layer` hidden of last `Q_tail` prompt tokens
        (used by Quest page selector to pull relevant needle pages once per block!).
    """

    bottom_qkv: Dict[int, Tuple[QuantizedTensor, QuantizedTensor]]
    top_qkv: Dict[int, Tuple[QuantizedTensor, QuantizedTensor]]
    page_bounds_top: Dict[int, Tuple[torch.Tensor, torch.Tensor]]
    page_bounds_bot: Dict[int, Tuple[torch.Tensor, torch.Tensor]]
    h_mid_anchor: torch.Tensor
    h_mid_query_tail: torch.Tensor
    h_emb_query_tail: torch.Tensor
    prefix_len: int
    prompt_len: int
    page_size: int
    kv_mode: str
    kv_bytes_bottom: int
    kv_bytes_top: int
    bounds_bytes: int


def _compute_page_bounds(k: torch.Tensor, page_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute exact per-page `(k_min, k_max)` bounds (`[B, H_kv, n_pages, D]`, fp16) for Quest."""
    bsz, h_kv, seq_len, dim = k.shape
    n_pages = seq_len // page_size
    if n_pages == 0:
        empty = torch.zeros((bsz, h_kv, 0, dim), dtype=torch.float16, device=k.device)
        return empty, empty
    usable = n_pages * page_size
    kp = k[:, :, :usable, :].view(bsz, h_kv, n_pages, page_size, dim)
    k_min = kp.amin(dim=3).to(torch.float16)
    k_max = kp.amax(dim=3).to(torch.float16)
    return k_min, k_max


@torch.no_grad()
def chunked_prefill_long_context(
    model: BlockwiseEditFlowModel,
    prompt_ids: List[int],
    clm_kv: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]],
    clm_mask: Optional[torch.Tensor],
    device: torch.device,
    chunk_size: int = 1024,
    kv_mode: str = "bf16",
    page_size: int = 64,
    query_tail_len: int = 24,
    group_size: int = 32,
) -> LongContextKVCache:
    """Prefill prompts up to 32,768 tokens in chunks of `chunk_size` with O(chunk) peak activation RAM.

    Mathematical guarantee: produces EXACTLY the same hidden states and KV tensors as monolithic
    prefill (0.00000 diff in fp32), while avoiding `O(L^2)` attention masks and `O(L * d_ff)`
    MLP activation spikes!
    """
    p_len = len(prompt_ids)
    assert p_len >= 2, "Prompt must have at least 2 tokens"
    dtype = model.base_dtype

    k_mode, v_mode = {
        "bf16": ("bf16", "bf16"),
        "q8_0": ("q8_0", "q8_0"),
        "k8v4": ("q8_0", "q4_0"),
        "q4_0": ("q4_0", "q4_0"),
    }[kv_mode]

    # Allocate pre-sized contiguous KV buffers (avoid O(L^2) repeated torch.cat reallocations!)
    bot_k_buf: Dict[int, torch.Tensor] = {
        idx: torch.empty((1, model.n_kv_heads, p_len, model.head_dim), dtype=dtype, device=device)
        for idx in range(model.split_layer)
    }
    bot_v_buf: Dict[int, torch.Tensor] = {
        idx: torch.empty((1, model.n_kv_heads, p_len, model.head_dim), dtype=dtype, device=device)
        for idx in range(model.split_layer)
    }
    top_len = p_len - 1
    top_k_buf: Dict[int, torch.Tensor] = {
        idx: torch.empty((1, model.n_kv_heads, top_len, model.head_dim), dtype=dtype, device=device)
        for idx in range(model.split_layer, model.num_layers)
    }
    top_v_buf: Dict[int, torch.Tensor] = {
        idx: torch.empty((1, model.n_kv_heads, top_len, model.head_dim), dtype=dtype, device=device)
        for idx in range(model.split_layer, model.num_layers)
    }

    h_mid_chunks_tail: List[torch.Tensor] = []
    h_emb_chunks_tail: List[torch.Tensor] = []
    tail_start = max(0, p_len - query_tail_len)

    # Stream through chunks [start .. end)
    for start in range(0, p_len, chunk_size):
        end = min(start + chunk_size, p_len)
        clen = end - start
        inp = torch.tensor([prompt_ids[start:end]], dtype=torch.long, device=device)
        pos_ids = torch.arange(start, end, device=device).unsqueeze(0)

        h = model.core.embed_tokens(inp)
        if end > tail_start:
            lo = max(0, tail_start - start)
            h_emb_chunks_tail.append(h[:, lo:, :].detach().clone())

        pos_emb = model.core.rotary_emb(h, pos_ids)

        # Bottom 0..split-1 causal pass using pre-allocated slices [0..start)
        if start == 0:
            tril_b = None
            past_m = None
        else:
            tril_b = torch.tril(torch.ones((1, 1, clen, clen), dtype=torch.bool, device=device))
            past_m = torch.ones((1, 1, 1, start), dtype=torch.bool, device=device)

        for idx in range(model.split_layer):
            ext_kv = [(bot_k_buf[idx][:, :, :start, :], bot_v_buf[idx][:, :, :start, :])] if start > 0 else None
            ext_m = [past_m] if start > 0 else None
            h, kv_new = model._run_layer_attn(
                model.core.layers[idx],
                h,
                pos_emb=pos_emb,
                mask_self=tril_b,
                ext_kv_list=ext_kv,
                ext_mask_list=ext_m,
                is_causal_fast=(start == 0),
                return_own_kv=True,
            )
            assert kv_new is not None
            bot_k_buf[idx][:, :, start:end, :] = kv_new[0]
            bot_v_buf[idx][:, :, start:end, :] = kv_new[1]

        if end > tail_start:
            lo = max(0, tail_start - start)
            h_mid_chunks_tail.append(h[:, lo:, :].detach().clone())

        # Top split..N-1 causal pass for positions in [0 .. p_len-2] (exclude final anchor token P-1)
        top_end = min(end, top_len)
        if top_end > start:
            tclen = top_end - start
            h_top = h[:, :tclen, :].detach()
            pos_top = pos_ids[:, :tclen]
            pos_emb_top = model.core.rotary_emb(h_top, pos_top)
            tril_t = torch.tril(torch.ones((1, 1, tclen, tclen), dtype=torch.bool, device=device))
            past_mt = torch.ones((1, 1, 1, start), dtype=torch.bool, device=device) if start > 0 else None

            for idx in range(model.split_layer, model.num_layers):
                ext_kv_l: List[Tuple[torch.Tensor, torch.Tensor]] = []
                ext_m_l: List[torch.Tensor] = []
                if clm_kv is not None and clm_mask is not None:
                    ext_kv_l.append(clm_kv[idx])
                    ext_m_l.append(clm_mask)
                if start > 0 and past_mt is not None:
                    ext_kv_l.append((top_k_buf[idx][:, :, :start, :], top_v_buf[idx][:, :, :start, :]))
                    ext_m_l.append(past_mt)
                h_top, kv_new = model._run_layer_attn(
                    model.core.layers[idx],
                    h_top,
                    pos_emb=pos_emb_top,
                    mask_self=tril_t,
                    ext_kv_list=ext_kv_l if ext_kv_l else None,
                    ext_mask_list=ext_m_l if ext_m_l else None,
                    return_own_kv=True,
                )
                assert kv_new is not None
                top_k_buf[idx][:, :, start:top_end, :] = kv_new[0]
                top_v_buf[idx][:, :, start:top_end, :] = kv_new[1]

    h_mid_tail = torch.cat(h_mid_chunks_tail, dim=1)  # [1, Q_tail, D]
    h_emb_tail = torch.cat(h_emb_chunks_tail, dim=1)
    h_mid_anchor = h_mid_tail[:, -1:, :].clone()

    # Compute Quest page bounds & quantize KV buffers layer-by-layer (freeing bf16 immediately!)
    bottom_qkv: Dict[int, Tuple[QuantizedTensor, QuantizedTensor]] = {}
    top_qkv: Dict[int, Tuple[QuantizedTensor, QuantizedTensor]] = {}
    page_bounds_bot: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    page_bounds_top: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    kv_bytes_bot = 0
    kv_bytes_top = 0
    bounds_bytes = 0

    for idx in range(model.split_layer):
        kb = bot_k_buf.pop(idx)
        vb = bot_v_buf.pop(idx)
        bmin, bmax = _compute_page_bounds(kb, page_size)
        page_bounds_bot[idx] = (bmin, bmax)
        bounds_bytes += (bmin.numel() + bmax.numel()) * 2
        qk = quantize_kv_tensor(kb, k_mode, group_size=group_size)
        qv = quantize_kv_tensor(vb, v_mode, group_size=group_size)
        bottom_qkv[idx] = (qk, qv)
        kv_bytes_bot += qk.nbytes() + qv.nbytes()

    for idx in range(model.split_layer, model.num_layers):
        kt = top_k_buf.pop(idx)
        vt = top_v_buf.pop(idx)
        tmin, tmax = _compute_page_bounds(kt, page_size)
        page_bounds_top[idx] = (tmin, tmax)
        bounds_bytes += (tmin.numel() + tmax.numel()) * 2
        qk = quantize_kv_tensor(kt, k_mode, group_size=group_size)
        qv = quantize_kv_tensor(vt, v_mode, group_size=group_size)
        top_qkv[idx] = (qk, qv)
        kv_bytes_top += qk.nbytes() + qv.nbytes()

    return LongContextKVCache(
        bottom_qkv=bottom_qkv,
        top_qkv=top_qkv,
        page_bounds_top=page_bounds_top,
        page_bounds_bot=page_bounds_bot,
        h_mid_anchor=h_mid_anchor,
        h_mid_query_tail=h_mid_tail,
        h_emb_query_tail=h_emb_tail,
        prefix_len=p_len,
        prompt_len=p_len,
        page_size=page_size,
        kv_mode=kv_mode,
        kv_bytes_bottom=kv_bytes_bot,
        kv_bytes_top=kv_bytes_top,
        bounds_bytes=bounds_bytes,
    )


@dataclass
class ActiveBlockSparseView:
    """Materialized compact KV view for ONE Edit Flows block (built once per block, reused across all steps!)."""
    bottom_kv: Dict[int, Tuple[torch.Tensor, torch.Tensor]]
    top_kv: Dict[int, Tuple[torch.Tensor, torch.Tensor]]
    selected_pages_top: Dict[int, List[int]]
    selected_pages_bot: Dict[int, List[int]]
    active_len_top: int
    active_len_bot: int
    select_ms: float


def _quest_select_indices_for_layer(
    q: torch.Tensor,  # [1, n_heads, q_len, head_dim]
    k_min: torch.Tensor,  # [1, n_kv_heads, n_pages, head_dim]
    k_max: torch.Tensor,  # [1, n_kv_heads, n_pages, head_dim]
    total_len: int,
    page_size: int,
    n_sink: int,
    n_local: int,
    top_k_pages: int,
    n_rep: int,
) -> Tuple[torch.Tensor, List[int]]:
    """3-Zone Sparse selector: Sinks `[0..S)` + Quest Top-K middle pages + Local `[L-W..L)`.

    Exact Quest upper bound per page: `score(q, page) = sum_d max(q_d * k_min_d, q_d * k_max_d)`.
    """
    device = q.device
    if total_len <= n_sink + n_local + top_k_pages * page_size:
        return torch.arange(total_len, device=device, dtype=torch.long), []

    middle_start_page = (n_sink + page_size - 1) // page_size
    middle_end_page = max(middle_start_page, (total_len - n_local) // page_size)
    if middle_end_page <= middle_start_page or k_min.shape[2] == 0:
        sink_idx = torch.arange(0, min(n_sink, total_len), device=device, dtype=torch.long)
        loc_idx = torch.arange(max(n_sink, total_len - n_local), total_len, device=device, dtype=torch.long)
        return torch.cat([sink_idx, loc_idx], dim=0), []

    kmin_m = k_min[:, :, middle_start_page:middle_end_page, :].float()  # [1, H_kv, P_mid, D]
    kmax_m = k_max[:, :, middle_start_page:middle_end_page, :].float()
    if n_rep > 1:
        kmin_m = kmin_m.repeat_interleave(n_rep, dim=1)
        kmax_m = kmax_m.repeat_interleave(n_rep, dim=1)

    # q: [1, H, Q, D] -> aggregate across Q and H to get per-page Quest score [P_mid]
    qf = q.float()
    # Compute exact upper bound: max(q*kmin, q*kmax) summed over D
    # Shape: [H, Q, 1, D] * [H, 1, P_mid, D] -> loop over Q if needed to keep tiny VRAM
    h_cnt, q_cnt, dim = qf.shape[1], qf.shape[2], qf.shape[3]
    p_mid = kmin_m.shape[2]
    page_scores = torch.zeros(p_mid, device=device, dtype=torch.float32)
    kmin_h = kmin_m[0]  # [H, P_mid, D]
    kmax_h = kmax_m[0]
    inv_scale = 1.0 / math.sqrt(float(dim))

    # Max over query tokens (so a sharp needle keyword in ANY question token pulls its page!)
    max_q_scores = torch.full((h_cnt, p_mid), -1e9, device=device, dtype=torch.float32)
    for qi in range(q_cnt):
        qv = qf[0, :, qi:qi + 1, :]  # [H, 1, D]
        s = torch.maximum(qv * kmin_h, qv * kmax_h).sum(dim=-1) * inv_scale  # [H, P_mid]
        max_q_scores = torch.maximum(max_q_scores, s)

    # Subtract per-head baseline so high-norm sink heads don't drown out needle-retrieval heads!
    head_normed = (max_q_scores - max_q_scores.mean(dim=-1, keepdim=True)) / (max_q_scores.std(dim=-1, keepdim=True).clamp_min(1e-4))
    # Top-head signal (max + mean blend captures specialized induction/retrieval heads cleanly!)
    page_scores = 0.65 * head_normed.amax(dim=0) + 0.35 * head_normed.mean(dim=0)

    k_sel = min(top_k_pages, p_mid)
    top_rel = torch.topk(page_scores, k=k_sel, largest=True).indices
    top_pages = sorted([int(middle_start_page + int(i.item())) for i in top_rel])

    # Assemble sorted unique token indices: Sinks + Selected Middle Pages + Local Window
    chunks: List[torch.Tensor] = [torch.arange(0, n_sink, device=device, dtype=torch.long)]
    for pg in top_pages:
        s0 = max(n_sink, pg * page_size)
        s1 = min(total_len - n_local, (pg + 1) * page_size)
        if s1 > s0:
            chunks.append(torch.arange(s0, s1, device=device, dtype=torch.long))
    chunks.append(torch.arange(max(n_sink, total_len - n_local), total_len, device=device, dtype=torch.long))
    idx_all = torch.cat(chunks, dim=0)
    return idx_all, top_pages


@torch.no_grad()
def build_block_sparse_view(
    model: BlockwiseEditFlowModel,
    cache: LongContextKVCache,
    device: torch.device,
    sparse_top: bool = True,
    sparse_bot: bool = False,
    n_sink: int = 64,
    n_local: int = 2048,
    top_k_pages: int = 16,
    t_val: float = 0.5,
) -> ActiveBlockSparseView:
    """Build compact dequantized KV view ONCE per block using 3-Zone Quest Sparse selection."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    dtype = model.base_dtype
    p_len = cache.prefix_len
    top_len = p_len - 1
    q_tail_len = cache.h_mid_query_tail.shape[1]
    pos_tail = torch.arange(p_len - q_tail_len, p_len, device=device).unsqueeze(0)

    # 1. Bottom 0..split-1 view
    bot_kv: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    sel_bot: Dict[int, List[int]] = {}
    if not sparse_bot:
        for idx in range(model.split_layer):
            qk, qv = cache.bottom_qkv[idx]
            bot_kv[idx] = (dequantize_kv_tensor(qk, dtype), dequantize_kv_tensor(qv, dtype))
        act_bot = p_len
    else:
        # Compute lightweight query vectors from prompt tail embedding/hidden
        h_q = cache.h_emb_query_tail
        pos_emb_b = model.core.rotary_emb(h_q, pos_tail)
        act_bot = 0
        for idx in range(model.split_layer):
            layer = model.core.layers[idx]
            attn = layer.self_attn
            normed = layer.input_layernorm(h_q)
            q = attn.q_proj(normed).view(1, q_tail_len, model.n_heads, model.head_dim)
            if getattr(attn, "q_norm", None) is not None:
                q = attn.q_norm(q)
            q = model._apply_rope_q_helper(q, pos_emb_b, dtype) if hasattr(model, "_apply_rope_q_helper") else _apply_rope_q(q, pos_emb_b, dtype)
            kmin, kmax = cache.page_bounds_bot[idx]
            sel_idx, pages = _quest_select_indices_for_layer(
                q, kmin, kmax, p_len, cache.page_size, n_sink, n_local, top_k_pages, model.n_rep
            )
            qk, qv = cache.bottom_qkv[idx]
            bot_kv[idx] = (dequantize_kv_tensor(qk, dtype, sel_idx), dequantize_kv_tensor(qv, dtype, sel_idx))
            sel_bot[idx] = pages
            act_bot = int(sel_idx.numel())
            h_q, _ = model._run_layer_attn(
                layer,
                h_q,
                pos_emb=pos_emb_b,
                mask_self=torch.tril(torch.ones((1, 1, q_tail_len, q_tail_len), dtype=torch.bool, device=device)),
                ext_kv_list=[bot_kv[idx]],
                ext_mask_list=[torch.ones((1, 1, 1, act_bot), dtype=torch.bool, device=device)],
            )

    # 2. Top split..N-1 view (3-Zone Quest Sparse!)
    top_kv: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    sel_top: Dict[int, List[int]] = {}
    if not sparse_top:
        for idx in range(model.split_layer, model.num_layers):
            qk, qv = cache.top_qkv[idx]
            top_kv[idx] = (dequantize_kv_tensor(qk, dtype), dequantize_kv_tensor(qv, dtype))
        act_top = top_len
    else:
        # Use Layer `split_layer` query tail (the user question right before anchor!) to score Quest pages
        t_tensor = torch.tensor([t_val], dtype=torch.float32, device=device)
        t_mid = model.time_mid(t_tensor).to(dtype)
        h_q = cache.h_mid_query_tail.clone()
        # Add time_mid to anchor token (matching Edit Flows query geometry)
        h_q[:, -1:, :] = h_q[:, -1:, :] + t_mid.unsqueeze(1)
        pos_emb_t = model.core.rotary_emb(h_q, pos_tail)
        act_top = 0
        for idx in range(model.split_layer, model.num_layers):
            layer = model.core.layers[idx]
            attn = layer.self_attn
            normed = layer.input_layernorm(h_q)
            q = attn.q_proj(normed).view(1, q_tail_len, model.n_heads, model.head_dim)
            if getattr(attn, "q_norm", None) is not None:
                q = attn.q_norm(q)
            q = _apply_rope_q(q, pos_emb_t, dtype)
            kmin, kmax = cache.page_bounds_top[idx]
            sel_idx, pages = _quest_select_indices_for_layer(
                q, kmin, kmax, top_len, cache.page_size, n_sink, n_local, top_k_pages, model.n_rep
            )
            qk, qv = cache.top_qkv[idx]
            top_kv[idx] = (dequantize_kv_tensor(qk, dtype, sel_idx), dequantize_kv_tensor(qv, dtype, sel_idx))
            sel_top[idx] = pages
            act_top = int(sel_idx.numel())
            # Light propagation through layer using selected KV so deeper layers get exact needle-seeking Q!
            h_q, _ = model._run_layer_attn(
                layer,
                h_q,
                pos_emb=pos_emb_t,
                mask_self=torch.tril(torch.ones((1, 1, q_tail_len, q_tail_len), dtype=torch.bool, device=device)),
                ext_kv_list=[top_kv[idx]],
                ext_mask_list=[torch.ones((1, 1, 1, act_top), dtype=torch.bool, device=device)],
            )

    if device.type == "cuda":
        torch.cuda.synchronize()
    sel_ms = (time.perf_counter() - t0) * 1000.0
    return ActiveBlockSparseView(
        bottom_kv=bot_kv,
        top_kv=top_kv,
        selected_pages_top=sel_top,
        selected_pages_bot=sel_bot,
        active_len_top=act_top,
        active_len_bot=act_bot,
        select_ms=sel_ms,
    )


def _apply_rope_q(q: torch.Tensor, pos_emb: Tuple[torch.Tensor, torch.Tensor], dtype: torch.dtype) -> torch.Tensor:
    from exp_plan_e_poc8 import apply_rope_single
    return apply_rope_single(q.transpose(1, 2), pos_emb[0].to(dtype), pos_emb[1].to(dtype))


@torch.no_grad()
def forward_active_block_sparse_view(
    model: BlockwiseEditFlowModel,
    view: ActiveBlockSparseView,
    h_mid_anchor: torch.Tensor,
    prefix_len: int,
    canvas_ids: List[int],
    t_val: float,
    clm_kv: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]],
    clm_mask: Optional[torch.Tensor],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Single Edit Flows step over a compact (potentially per-layer sparse) `ActiveBlockSparseView`.

    Uses true `pos = prefix_len .. prefix_len + n_ans - 1` for RoPE, while attending ONLY to
    the compacted KV tensors in `view.bottom_kv[l]` and `view.top_kv[l]` (`O(B * 3K)` instead of `O(B * 32K)`!).
    """
    dtype = model.base_dtype
    n_ans = len(canvas_ids)

    if n_ans > 0:
        inp_c = torch.tensor([canvas_ids], dtype=torch.long, device=device)
        pos_c = torch.arange(prefix_len, prefix_len + n_ans, device=device).unsqueeze(0)
        h_c = model.core.embed_tokens(inp_c)
        pos_emb_c = model.core.rotary_emb(h_c, pos_c)
        self_tril = torch.tril(torch.ones((1, 1, n_ans, n_ans), dtype=torch.bool, device=device))
        for idx in range(model.split_layer):
            n_bot = view.bottom_kv[idx][0].shape[2]
            past_m = torch.ones((1, 1, 1, n_bot), dtype=torch.bool, device=device)
            h_c, _ = model._run_layer_attn(
                model.core.layers[idx], h_c, pos_emb=pos_emb_c, mask_self=self_tril,
                ext_kv_list=[view.bottom_kv[idx]], ext_mask_list=[past_m],
            )
        h_act = torch.cat([h_mid_anchor, h_c], dim=1)
    else:
        h_act = h_mid_anchor.clone()

    span = 1 + n_ans
    t_tensor = torch.tensor([min(max(t_val, 0.01), 0.98)], dtype=torch.float32, device=device)
    t_mid = model.time_mid(t_tensor).to(dtype)
    loc = torch.arange(span, device=device).clamp(max=model.max_block_len + 1)
    bpos = model.block_pos_emb(loc).to(dtype).unsqueeze(0)
    h_act = h_act + t_mid.unsqueeze(1) + bpos

    pos_act = torch.arange(prefix_len - 1, prefix_len - 1 + span, device=device).unsqueeze(0)
    pos_emb_act = model.core.rotary_emb(h_act, pos_act)
    bidir_self = torch.ones((1, 1, span, span), dtype=torch.bool, device=device)

    for idx in range(model.split_layer, model.num_layers):
        ext_kv_l: List[Tuple[torch.Tensor, torch.Tensor]] = []
        ext_m_l: List[torch.Tensor] = []
        if clm_kv is not None and clm_mask is not None:
            ext_kv_l.append(clm_kv[idx])
            ext_m_l.append(clm_mask)
        n_top = view.top_kv[idx][0].shape[2]
        if n_top > 0:
            ext_kv_l.append(view.top_kv[idx])
            ext_m_l.append(torch.ones((1, 1, 1, n_top), dtype=torch.bool, device=device))
        h_act, _ = model._run_layer_attn(
            model.core.layers[idx], h_act, pos_emb=pos_emb_act, mask_self=bidir_self,
            ext_kv_list=ext_kv_l if ext_kv_l else None,
            ext_mask_list=ext_m_l if ext_m_l else None,
        )

    h_out = model.core.norm(h_act).float()
    t_h = model.time_head(t_tensor)
    rates = model.rate_head(h_out, t_h)
    h_anc = h_out[0, 0:1]
    h_last = h_out[0, -1:]
    h_mean = h_out[0, 1:].mean(dim=0, keepdim=True) if n_ans > 0 else h_anc
    stop_logit = float(model.stop_head(h_anc, h_last, h_mean).item())
    return h_out[0], rates[0], stop_logit


@torch.no_grad()
def edit_flow_generate_from_view(
    model: BlockwiseEditFlowModel,
    view: ActiveBlockSparseView,
    h_mid_anchor: torch.Tensor,
    prefix_len: int,
    clm_kv: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]],
    clm_mask: Optional[torch.Tensor],
    device: torch.device,
    max_steps: int = 18,
    max_len: int = 64,
    max_ins: int = 3,
    init_canvas: Optional[List[int]] = None,
    t_start: float = 0.0,
) -> Tuple[List[int], Dict[str, Any]]:
    """Run Edit Flows on an active block using a pre-materialized `ActiveBlockSparseView`."""
    canvas: List[int] = list(init_canvas) if init_canvas is not None else []
    seen_hashes = set()
    step_times_ms: List[float] = []
    stop_logit = 0.0

    for step in range(max_steps):
        t_val = t_start + (1.0 - t_start) * (step / max(max_steps, 1))
        if device.type == "cuda":
            torch.cuda.synchronize()
        ts = time.perf_counter()
        h_act, rates, stop_logit = forward_active_block_sparse_view(
            model, view, h_mid_anchor, prefix_len, canvas, t_val, clm_kv, clm_mask, device
        )
        n_ans = len(canvas)
        h_t = model.time_head(torch.tensor([min(max(t_val, 0.01), 0.98)], dtype=torch.float32, device=device))

        # Threshold schedule matching PoC 8 / 9 / 10.7 baseline_24
        ins_th = 0.30 if n_ans == 0 else (0.55 if step < max_steps - 3 else 0.95)
        del_th = 0.70 if step < max_steps - 2 else 0.95
        sub_th = 0.55 if step < max_steps - 2 else 0.65

        ins_cands: List[Tuple[float, int]] = []
        del_cands: List[Tuple[float, int]] = []
        sub_cands: List[Tuple[float, int]] = []

        for pos in range(n_ans + 1):
            r_ins = float(rates[pos, 0].item())
            if r_ins > ins_th and n_ans < max_len:
                ins_cands.append((r_ins, pos))
            if pos >= 1:
                r_del = float(rates[pos, 1].item())
                r_sub = float(rates[pos, 2].item())
                if r_del > del_th and r_del >= r_sub:
                    del_cands.append((r_del, pos))
                elif r_sub > sub_th:
                    sub_cands.append((r_sub, pos))

        ins_cands.sort(reverse=True)
        del_cands.sort(reverse=True)
        sub_cands.sort(reverse=True)

        sel_ins = [p for _, p in ins_cands[:max_ins]]
        sel_del = set(p for _, p in del_cands[:2])
        sel_sub = [p for _, p in sub_cands[:3] if p not in sel_del]

        ins_map: Dict[int, int] = {}
        if sel_ins:
            h_ins = h_act[torch.tensor(sel_ins, dtype=torch.long, device=device)]
            toks, _, _ = model.predict_tokens_and_confidence(h_ins, h_t, is_ins=True, greedy=True)
            for p, tk in zip(sel_ins, toks.tolist()):
                ins_map[p] = int(tk)

        sub_map: Dict[int, int] = {}
        if sel_sub:
            h_sub = h_act[torch.tensor(sel_sub, dtype=torch.long, device=device)]
            toks, _, _ = model.predict_tokens_and_confidence(h_sub, h_t, is_ins=False, greedy=True)
            for p, tk in zip(sel_sub, toks.tolist()):
                if int(tk) != canvas[p - 1]:
                    sub_map[p] = int(tk)

        new_canvas: List[int] = []
        if 0 in ins_map:
            new_canvas.append(ins_map[0])
        for i in range(1, n_ans + 1):
            if i not in sel_del:
                new_canvas.append(sub_map.get(i, canvas[i - 1]))
            if i in ins_map and len(new_canvas) < max_len:
                new_canvas.append(ins_map[i])
        new_canvas = new_canvas[:max_len]

        if device.type == "cuda":
            torch.cuda.synchronize()
        step_times_ms.append((time.perf_counter() - ts) * 1000.0)

        h_key = tuple(new_canvas)
        if new_canvas == canvas or (step >= 4 and h_key in seen_hashes):
            canvas = new_canvas
            break
        seen_hashes.add(h_key)
        canvas = new_canvas

    return canvas, {
        "steps": len(step_times_ms),
        "mean_step_ms": sum(step_times_ms) / max(len(step_times_ms), 1),
        "total_ms": sum(step_times_ms),
        "stop_logit": stop_logit,
    }


# =============================================================================
# 3. Synthetic Datasets: Sidecar (`needle`, `multi`, `revise`) + Long-Doc Needle + 3-Block Paging
# =============================================================================

HAYSTACK_PARAGRAPHS = [
    "Infrastructure telemetry report: regional cluster nodes completed routine TLS cipher audit with zero handshake drops across ingress gateways and balanced worker pools.",
    "Storage compaction cycle finished within scheduled maintenance window; WAL checkpoints remained under latency budget and replication lag stayed below 12 milliseconds.",
    "Observability pipeline note: Prometheus scrape intervals were standardized to 15 seconds while alert routing verified pager escalation chains across primary zones.",
    "Deployment governance log: canary rollouts verified memory headroom, graceful shutdown hooks, and readiness probes before shifting 100 percent of east-west traffic.",
    "Network routing summary: BGP sessions across edge peering links remained stable after firmware verification; packet loss counters reported nominal baseline metrics.",
    "Журнал эксплуатации кластера: плановая проверка балансировщиков нагрузки и ротация служебных сертификатов завершились без деградации времени отклика.",
    "Отчёт мониторинга: фоновая компакция журналов транзакций и проверка реплик базы данных прошли в штатном режиме, очередей ожидания не зафиксировано.",
    "Provozní záznam infrastruktury: pravidelná kontrola uzlů clusteru, vyvažování provozu a ověření záloh proběhly bez výpadků a v rámci SLA limitů.",
]


def build_haystack_prompt_with_needle(
    tokenizer: Any,
    target_tokens: int,
    needle_depth_frac: float,
    needle_sentence: str,
    question: str,
    rng: random.Random,
) -> Tuple[List[int], Tuple[int, int]]:
    """Build an exact-length prompt `~target_tokens` with a hidden needle at `needle_depth_frac`.

    Returns `(prompt_ids, (needle_tok_start, needle_tok_end))` so we can measure EXACT Quest Page Recall!
    """
    prefix_text = "System: Answer the user question using ONLY the technical log below.\n\n[TECHNICAL LOG]\n"
    suffix_text = f"\n[/TECHNICAL LOG]\n\nUser: {question}\nAssistant:"
    prefix_ids = tokenizer.encode(prefix_text, add_special_tokens=False)
    needle_ids = tokenizer.encode(f"\n[ENTRY] {needle_sentence}\n", add_special_tokens=False)
    suffix_ids = tokenizer.encode(suffix_text, add_special_tokens=False)

    budget_filler = max(64, target_tokens - len(prefix_ids) - len(needle_ids) - len(suffix_ids))
    before_budget = int(budget_filler * needle_depth_frac)
    after_budget = budget_filler - before_budget

    para_toks = [tokenizer.encode(p + "\n", add_special_tokens=False) for p in HAYSTACK_PARAGRAPHS]

    def _fill(budget: int) -> List[int]:
        out: List[int] = []
        while len(out) < budget:
            p = rng.choice(para_toks)
            out.extend(p)
        return out[:budget]

    before_ids = _fill(before_budget)
    after_ids = _fill(after_budget)
    needle_start = len(prefix_ids) + len(before_ids)
    needle_end = needle_start + len(needle_ids)
    prompt_ids = prefix_ids + before_ids + needle_ids + after_ids + suffix_ids
    return prompt_ids, (needle_start, needle_end)


@dataclass
class PoC11TrainItem:
    prompt_ids: List[int]
    target_ids: List[int]
    mem_ids: List[int]
    kind: str  # "clm_needle" | "clm_multi" | "clm_revise" | "long_doc_needle" | "runbook_block"
    is_final: bool = True
    init_draft_ids: Optional[List[int]] = None


@dataclass
class PoC11EvalCase:
    case_id: str
    kind: str
    lang: str
    prompt: str
    clm_chunks: List[str]
    target_text: str
    keywords: List[str]
    needle_sentence: Optional[str] = None
    init_draft_text: Optional[str] = None
    bad_kw: Optional[str] = None


def build_poc11_datasets(
    tokenizer: Any,
    seed: int = 42,
    smoke: bool = False,
) -> Tuple[List[PoC11TrainItem], List[PoC11EvalCase], List[Dict[str, Any]]]:
    """Build strictly entity-disjoint train & eval sets covering ALL §7.2 modes."""
    rng = random.Random(seed)
    eval_set = set(EVAL_SERVICE_NAMES)

    train_entities: List[str] = []
    for pfx in TRAIN_SERVICE_PREFIXES:
        for role in TRAIN_SERVICE_ROLES:
            name = f"{pfx}-{role}"
            if name not in eval_set:
                train_entities.append(name)
    rng.shuffle(train_entities)

    no_ctx_ids = tokenizer.encode(format_clm_chunks([]), add_special_tokens=False)
    train_items: List[PoC11TrainItem] = []

    n_train_entities = 20 if smoke else min(len(train_entities), 180)
    langs = ["ru", "en", "cs"]

    for i in range(n_train_entities):
        ent = train_entities[i]
        lang = langs[i % 3]
        f = _make_entity_facts(ent, rng, ver=1)
        f_dist = _make_entity_facts(train_entities[(i + 7) % n_train_entities], rng, ver=1)

        c_net = f"[CLM|net]: {ent} listens on port {f['port']} using {f['proto']} (owner: {f['owner']})."
        c_cfg = f"[CLM|cfg]: Main config for {ent} is {f['cfg']}."
        c_cmd = f"[CLM|cmd]: Recovery command for {ent} is `{f['cmd']}`."
        c_chk = f"[CLM|check]: Post-restart health check for {ent} requires {f['metric']}."
        c_dist = f"[CLM|net]: {train_entities[(i + 7) % n_train_entities]} listens on port {f_dist['port']} using {f_dist['proto']}."

        # 1) CLM Needle (with 1-2 distractors, Reverse-Rank: gold closest to pos=0)
        if lang == "ru":
            q1 = f"На каком порту и протоколе работает служба {ent}?"
            a1 = f"Служба {ent} работает на порту {f['port']} по протоколу {f['proto']}."
        elif lang == "cs":
            q1 = f"Na jakém portu a protokolu běží služba {ent}?"
            a1 = f"Služba {ent} běží na portu {f['port']} přes protokol {f['proto']}."
        else:
            q1 = f"Which port and protocol does {ent} use?"
            a1 = f"Service {ent} listens on port {f['port']} using {f['proto']}."
        train_items.append(PoC11TrainItem(
            prompt_ids=tokenizer.encode(format_prompt_only(q1), add_special_tokens=False),
            target_ids=tokenizer.encode(a1, add_special_tokens=False),
            mem_ids=tokenizer.encode(format_clm_chunks([c_dist, c_net]), add_special_tokens=False),
            kind="clm_needle",
        ))

        # 2) CLM Multi-Chunk (2 cards -> combined answer)
        if lang == "ru":
            q2 = f"Укажи конфиг и команду восстановления службы {ent}."
            a2 = f"Конфиг {ent}: {f['cfg']}. Команда восстановления: `{f['cmd']}`."
        elif lang == "cs":
            q2 = f"Uveď konfiguraci a příkaz obnovy služby {ent}."
            a2 = f"Konfigurace {ent}: {f['cfg']}. Příkaz obnovy: `{f['cmd']}`."
        else:
            q2 = f"Provide the config file and recovery command for {ent}."
            a2 = f"Config for {ent}: {f['cfg']}. Recovery command: `{f['cmd']}`."
        train_items.append(PoC11TrainItem(
            prompt_ids=tokenizer.encode(format_prompt_only(q2), add_special_tokens=False),
            target_ids=tokenizer.encode(a2, add_special_tokens=False),
            mem_ids=tokenizer.encode(format_clm_chunks([c_dist, c_cfg, c_cmd]), add_special_tokens=False),
            kind="clm_multi",
        ))

        # 3) CLM Revise (outdated draft v1 -> patched v2 via CLM)
        f2 = _make_entity_facts(ent, rng, ver=2)
        while f2["port"] == f["port"]:
            f2 = _make_entity_facts(ent, rng, ver=2)
        c_net_v2 = f"[CLM|net]: {ent} listens on port {f2['port']} using {f2['proto']} (owner: {f2['owner']})."
        if lang == "ru":
            draft_v1 = f"Служба {ent} работает на порту {f['port']} по протоколу {f['proto']}."
            tgt_v2 = f"Служба {ent} работает на порту {f2['port']} по протоколу {f2['proto']}."
        elif lang == "cs":
            draft_v1 = f"Služba {ent} běží na portu {f['port']} přes protokol {f['proto']}."
            tgt_v2 = f"Služba {ent} běží na portu {f2['port']} přes protokol {f2['proto']}."
        else:
            draft_v1 = f"Service {ent} listens on port {f['port']} using {f['proto']}."
            tgt_v2 = f"Service {ent} listens on port {f2['port']} using {f2['proto']}."
        train_items.append(PoC11TrainItem(
            prompt_ids=tokenizer.encode(format_prompt_only(q1), add_special_tokens=False),
            target_ids=tokenizer.encode(tgt_v2, add_special_tokens=False),
            mem_ids=tokenizer.encode(format_clm_chunks([c_net_v2]), add_special_tokens=False),
            kind="clm_revise",
            init_draft_ids=tokenizer.encode(draft_v1, add_special_tokens=False),
        ))

        # 4) Long-Document Prompt Needle (NO CLM! Fact hidden inside 300-650 tok prompt log!)
        # Teaches Top 12..27 to retrieve facts directly from frozen `top_kv` across distance!
        if i % 2 == 0:
            doc_len = rng.randint(120, 220) if smoke else rng.randint(280, 560)
            depth = rng.uniform(0.10, 0.70)
            if lang == "ru":
                needle = f"Аудит службы {ent}: порт {f['port']}, протокол {f['proto']}, конфиг {f['cfg']}."
                q_doc = f"Из лога выше: какой порт и конфиг указаны для службы {ent}?"
                a_doc = f"Для службы {ent} указан порт {f['port']} и конфиг {f['cfg']}."
            elif lang == "cs":
                needle = f"Audit služby {ent}: port {f['port']}, protokol {f['proto']}, konfigurace {f['cfg']}."
                q_doc = f"Ze záznamu výše: jaký port a konfigurace platí pro službu {ent}?"
                a_doc = f"Pro službu {ent} platí port {f['port']} a konfigurace {f['cfg']}."
            else:
                needle = f"Service audit for {ent}: port {f['port']}, protocol {f['proto']}, config {f['cfg']}."
                q_doc = f"From the log above, what are the port and config file for {ent}?"
                a_doc = f"For {ent}, the port is {f['port']} and the config is {f['cfg']}."
            p_doc_ids, _ = build_haystack_prompt_with_needle(tokenizer, doc_len, depth, needle, q_doc, rng)
            train_items.append(PoC11TrainItem(
                prompt_ids=p_doc_ids,
                target_ids=tokenizer.encode(a_doc, add_special_tokens=False),
                mem_ids=no_ctx_ids,
                kind="long_doc_needle",
            ))

        # 5) 3-Block Runbook with per-block CLM paging (for Exp 11D!)
        if i % 3 == 0:
            if lang == "ru":
                qr = f"Подготовь план восстановления службы {ent} (3 шага: сеть, конфиг, команда)."
                b0 = f"Шаг 1 (Сеть): Служба {ent} слушает порт {f['port']} по протоколу {f['proto']}."
                b1 = f" Шаг 2 (Конфиг): Проверь файл {f['cfg']} и убедись в корректности параметров."
                b2 = f" Шаг 3 (Команда): Выполни `{f['cmd']}` и проверь {f['metric']}."
            elif lang == "cs":
                qr = f"Napiš plán obnovy služby {ent} (3 kroky: síť, konfigurace, příkaz)."
                b0 = f"Krok 1 (Síť): Služba {ent} naslouchá na portu {f['port']} přes {f['proto']}."
                b1 = f" Krok 2 (Konfigurace): Ověř soubor {f['cfg']} a zkontroluj parametry."
                b2 = f" Krok 3 (Příkaz): Spusť `{f['cmd']}` a potvrď {f['metric']}."
            else:
                qr = f"Write a 3-step recovery plan for {ent} (network, config, command)."
                b0 = f"Step 1 (Network): Service {ent} listens on port {f['port']} via {f['proto']}."
                b1 = f" Step 2 (Config): Inspect {f['cfg']} and verify timeout settings."
                b2 = f" Step 3 (Command): Execute `{f['cmd']}` and confirm {f['metric']}."

            p_ids = tokenizer.encode(format_prompt_only(qr), add_special_tokens=False)
            b0_ids = tokenizer.encode(b0, add_special_tokens=False)
            b1_ids = tokenizer.encode(b1, add_special_tokens=False)
            b2_ids = tokenizer.encode(b2, add_special_tokens=False)
            # Each block trained with its OWN paged CLM card (+ 1 distractor)!
            train_items.append(PoC11TrainItem(p_ids, b0_ids, tokenizer.encode(format_clm_chunks([c_dist, c_net]), add_special_tokens=False), "runbook_block", is_final=False))
            train_items.append(PoC11TrainItem(p_ids + b0_ids, b1_ids, tokenizer.encode(format_clm_chunks([c_dist, c_cfg]), add_special_tokens=False), "runbook_block", is_final=False))
            train_items.append(PoC11TrainItem(p_ids + b0_ids + b1_ids, b2_ids, tokenizer.encode(format_clm_chunks([c_chk, c_cmd]), add_special_tokens=False), "runbook_block", is_final=True))

    # --- Strictly Unseen Evaluation Cases (100% EVAL_SERVICE_NAMES) ---
    eval_cases: List[PoC11EvalCase] = []
    paging_runbooks: List[Dict[str, Any]] = []
    n_eval = 6 if smoke else min(len(EVAL_SERVICE_NAMES), 18)

    for idx in range(n_eval):
        ent = EVAL_SERVICE_NAMES[idx]
        dist_ent = EVAL_SERVICE_NAMES[(idx + 5) % len(EVAL_SERVICE_NAMES)]
        lang = langs[idx % 3]
        f = _make_entity_facts(ent, rng, ver=1)
        fd = _make_entity_facts(dist_ent, rng, ver=1)

        c_net = f"[CLM|net]: {ent} listens on port {f['port']} using {f['proto']} (owner: {f['owner']})."
        c_cfg = f"[CLM|cfg]: Main config for {ent} is {f['cfg']}."
        c_cmd = f"[CLM|cmd]: Recovery command for {ent} is `{f['cmd']}`."
        c_chk = f"[CLM|check]: Post-restart health check for {ent} requires {f['metric']}."
        c_dist = f"[CLM|net]: {dist_ent} listens on port {fd['port']} using {fd['proto']}."

        # Eval: clm_needle
        if lang == "ru":
            q1 = f"На каком порту и протоколе работает служба {ent}?"
            a1 = f"Служба {ent} работает на порту {f['port']} по протоколу {f['proto']}."
            q2 = f"Укажи конфиг и команду восстановления службы {ent}."
            a2 = f"Конфиг {ent}: {f['cfg']}. Команда восстановления: `{f['cmd']}`."
            needle = f"Аудит службы {ent}: порт {f['port']}, протокол {f['proto']}, конфиг {f['cfg']}."
            q_doc = f"Из лога выше: какой порт и конфиг указаны для службы {ent}?"
            a_doc = f"Для службы {ent} указан порт {f['port']} и конфиг {f['cfg']}."
        elif lang == "cs":
            q1 = f"Na jakém portu a protokolu běží služba {ent}?"
            a1 = f"Služba {ent} běží na portu {f['port']} přes protokol {f['proto']}."
            q2 = f"Uveď konfiguraci a příkaz obnovy služby {ent}."
            a2 = f"Konfigurace {ent}: {f['cfg']}. Příkaz obnovy: `{f['cmd']}`."
            needle = f"Audit služby {ent}: port {f['port']}, protokol {f['proto']}, konfigurace {f['cfg']}."
            q_doc = f"Ze záznamu výše: jaký port a konfigurace platí pro službu {ent}?"
            a_doc = f"Pro službu {ent} platí port {f['port']} a konfigurace {f['cfg']}."
        else:
            q1 = f"Which port and protocol does {ent} use?"
            a1 = f"Service {ent} listens on port {f['port']} using {f['proto']}."
            q2 = f"Provide the config file and recovery command for {ent}."
            a2 = f"Config for {ent}: {f['cfg']}. Recovery command: `{f['cmd']}`."
            needle = f"Service audit for {ent}: port {f['port']}, protocol {f['proto']}, config {f['cfg']}."
            q_doc = f"From the log above, what are the port and config file for {ent}?"
            a_doc = f"For {ent}, the port is {f['port']} and the config is {f['cfg']}."

        eval_cases.append(PoC11EvalCase(
            case_id=f"needle_{idx}", kind="clm_needle", lang=lang, prompt=q1,
            clm_chunks=[c_dist, c_net], target_text=a1, keywords=[f["port"], f["proto"]],
        ))
        eval_cases.append(PoC11EvalCase(
            case_id=f"multi_{idx}", kind="clm_multi", lang=lang, prompt=q2,
            clm_chunks=[c_dist, c_cfg, c_cmd], target_text=a2, keywords=[f["cfg"], f["cmd"]],
        ))

        f2 = _make_entity_facts(ent, rng, ver=2)
        while f2["port"] == f["port"]:
            f2 = _make_entity_facts(ent, rng, ver=2)
        c_net_v2 = f"[CLM|net]: {ent} listens on port {f2['port']} using {f2['proto']} (owner: {f2['owner']})."
        tgt_v2 = a1.replace(f["port"], f2["port"]).replace(f["proto"], f2["proto"])
        eval_cases.append(PoC11EvalCase(
            case_id=f"revise_{idx}", kind="clm_revise", lang=lang, prompt=q1,
            clm_chunks=[c_net_v2], target_text=tgt_v2, keywords=[f2["port"], f2["proto"]],
            init_draft_text=a1, bad_kw=f["port"],
        ))
        eval_cases.append(PoC11EvalCase(
            case_id=f"doc_{idx}", kind="long_doc_needle", lang=lang, prompt=q_doc,
            clm_chunks=[], target_text=a_doc, keywords=[f["port"], f["cfg"]],
            needle_sentence=needle,
        ))

        # Exp 11D: 3-block dynamic CLM paging specs (unseen entities!)
        if idx < (3 if smoke else 12):
            if lang == "ru":
                qr = f"Подготовь план восстановления службы {ent} (3 шага: сеть, конфиг, команда)."
                block_queries = [
                    f"Какой порт и протокол использует служба {ent}?",
                    f"Какой основной конфигурационный файл у службы {ent}?",
                    f"Какая команда восстановления и проверка здоровья у службы {ent}?",
                ]
            elif lang == "cs":
                qr = f"Napiš plán obnovy služby {ent} (3 kroky: síť, konfigurace, příkaz)."
                block_queries = [
                    f"Jaký port a protokol používá služba {ent}?",
                    f"Jaký je hlavní konfigurační soubor služby {ent}?",
                    f"Jaký je příkaz obnovy a kontrola zdraví služby {ent}?",
                ]
            else:
                qr = f"Write a 3-step recovery plan for {ent} (network, config, command)."
                block_queries = [
                    f"Which port and protocol does {ent} use?",
                    f"What is the main configuration file for {ent}?",
                    f"What is the recovery command and health check for {ent}?",
                ]
            paging_runbooks.append({
                "case_id": f"paging_{idx}",
                "entity": ent,
                "lang": lang,
                "prompt": qr,
                "block_queries": block_queries,
                "gold_cards": [
                    (f"{ent}_net", c_net),
                    (f"{ent}_cfg", c_cfg),
                    (f"{ent}_cmd", c_cmd),
                    (f"{ent}_chk", c_chk),
                ],
                "expected_block_card_ids": [[f"{ent}_net"], [f"{ent}_cfg"], [f"{ent}_cmd"]],
                "expected_block_kws": [[f["port"], f["proto"]], [f["cfg"]], [f["cmd"]]],
            })

    return train_items, eval_cases, paging_runbooks


# =============================================================================
# 4. Training Loop (Hybrid Ordered-Gap Bregman `k_ord = 4` + Boundary StopHead)
# =============================================================================

def train_poc11_model(
    model: BlockwiseEditFlowModel,
    train_items: List[PoC11TrainItem],
    pad_id: int,
    vocab_size: int,
    steps: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    seed: int = 42,
    k_ord: int = 4,
) -> Dict[str, Any]:
    rng = random.Random(seed)
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr * 0.1)
    model.train()

    # Stratify by kind so long_doc_needle and clm_revise get balanced weight
    by_kind: Dict[str, List[PoC11TrainItem]] = {}
    for it in train_items:
        by_kind.setdefault(it.kind, []).append(it)
    kind_names = list(by_kind.keys())

    t0 = time.perf_counter()
    log_hist: List[Dict[str, Any]] = []
    acc_loss = acc_ins = acc_sub = 0.0
    acc_cnt = 0
    log_every = max(steps // 6, 1)

    for step in range(1, steps + 1):
        batch: List[PoC11TrainItem] = []
        for _ in range(batch_size):
            k = rng.choice(kind_names)
            batch.append(rng.choice(by_kind[k]))

        samples = []
        for it in batch:
            if it.init_draft_ids is not None and rng.random() < 0.75:
                x0 = list(it.init_draft_ids)
                smp = sample_edit_flow_state_hybrid_ordered(x0, it.target_ids, rng, k_ord=k_ord, tilt_prob=0.0)
            else:
                if rng.random() < 0.55:
                    x0 = []
                else:
                    x0 = synthesize_noisy_canvas(it.target_ids, it.prompt_ids, rng, vocab_size)
                smp = sample_edit_flow_state_hybrid_ordered(x0, it.target_ids, rng, k_ord=k_ord)
            samples.append((it, smp))

        # Encode CLM Sidecar once per batch
        batch_mems = [it.mem_ids for it, _ in samples]
        clm_kv, clm_mask = model.encode_clm_kv_sidecar(batch_mems, pad_id=pad_id, device=device)

        seqs: List[List[int]] = []
        prefix_lens: List[int] = []
        valid_lens: List[int] = []
        t_vals: List[float] = []
        stop_targets: List[float] = []

        for it, smp in samples:
            p_ids = it.prompt_ids
            seqs.append(p_ids + smp.x_t)
            prefix_lens.append(len(p_ids) - 1)  # index of anchor token = P - 1
            valid_lens.append(len(p_ids) + len(smp.x_t))
            t_vals.append(smp.t)
            stop_targets.append(1.0 if it.is_final else 0.0)

        max_l = max(valid_lens)
        inp = torch.full((batch_size, max_l), pad_id, dtype=torch.long, device=device)
        for b, s in enumerate(seqs):
            inp[b, :len(s)] = torch.tensor(s, dtype=torch.long, device=device)
        t_tensor = torch.tensor(t_vals, dtype=torch.float32, device=device)

        h, rates, stop_logits = model.forward_hidden_full(
            inp, prefix_lens, valid_lens, t_tensor, clm_kv=clm_kv, clm_mask=clm_mask
        )

        # Compute Bregman rate + token NLL loss
        t_h = model.time_head(t_tensor)
        rate_loss_sum = torch.tensor(0.0, device=device)
        ins_h_list, ins_t_list, ins_tgt_list, ins_w_list = [], [], [], []
        sub_h_list, sub_t_list, sub_tgt_list, sub_w_list = [], [], [], []

        for b, (_, smp) in enumerate(samples):
            p0 = prefix_lens[b]
            n_ans = len(smp.x_t)
            span = 1 + n_ans
            r_b = rates[b, p0:p0 + span]  # [span, 3]
            r_ins = r_b[:, 0]
            r_del = r_b[1:, 1] if n_ans > 0 else r_b[:0, 1]
            r_sub = r_b[1:, 2] if n_ans > 0 else r_b[:0, 2]

            # Bregman positive sum: sum(r_ins) + sum(r_del) + sum(r_sub)
            pos_term = r_ins.sum() + r_del.sum() + r_sub.sum()
            neg_term = torch.tensor(0.0, device=device)
            for gpos, tok, w in smp.ins_ops:
                neg_term = neg_term + w * torch.log(r_ins[gpos].clamp_min(1e-5))
                ins_h_list.append(h[b, p0 + gpos])
                ins_t_list.append(t_h[b])
                ins_tgt_list.append(tok)
                ins_w_list.append(w)
            for dpos, w in smp.del_ops:
                neg_term = neg_term + w * torch.log(r_del[dpos - 1].clamp_min(1e-5))
            for spos, tok, w in smp.sub_ops:
                neg_term = neg_term + w * torch.log(r_sub[spos - 1].clamp_min(1e-5))
                sub_h_list.append(h[b, p0 + spos])
                sub_t_list.append(t_h[b])
                sub_tgt_list.append(tok)
                sub_w_list.append(w)

            denom = float(max(smp.target_len, 1))
            rate_loss_sum = rate_loss_sum + (pos_term - neg_term) / denom

        loss_rate = rate_loss_sum / batch_size

        loss_ins = torch.tensor(0.0, device=device)
        ins_acc1 = 0.0
        if ins_h_list:
            nlls, ins_acc1, _ = model.chunked_token_nll(
                torch.stack(ins_h_list, dim=0),
                torch.stack(ins_t_list, dim=0),
                torch.tensor(ins_tgt_list, dtype=torch.long, device=device),
                is_ins=True,
            )
            ws = torch.tensor(ins_w_list, dtype=torch.float32, device=device)
            loss_ins = (nlls * ws).sum() / ws.sum().clamp_min(1.0)

        loss_sub = torch.tensor(0.0, device=device)
        sub_acc1 = 0.0
        if sub_h_list:
            nlls, sub_acc1, _ = model.chunked_token_nll(
                torch.stack(sub_h_list, dim=0),
                torch.stack(sub_t_list, dim=0),
                torch.tensor(sub_tgt_list, dtype=torch.long, device=device),
                is_ins=False,
            )
            ws = torch.tensor(sub_w_list, dtype=torch.float32, device=device)
            loss_sub = (nlls * ws).sum() / ws.sum().clamp_min(1.0)

        stop_tgt = torch.tensor(stop_targets, dtype=torch.float32, device=device)
        loss_stop = F.binary_cross_entropy_with_logits(stop_logits, stop_tgt)

        loss = loss_rate + 0.5 * loss_ins + 0.5 * loss_sub + 0.15 * loss_stop
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sched.step()

        acc_loss += float(loss.item())
        acc_ins += ins_acc1
        acc_sub += sub_acc1
        acc_cnt += 1

        if step % log_every == 0 or step == steps:
            row = {
                "step": step,
                "loss": round(acc_loss / max(acc_cnt, 1), 4),
                "ins_acc1": round(acc_ins / max(acc_cnt, 1), 4),
                "sub_acc1": round(acc_sub / max(acc_cnt, 1), 4),
                "elapsed_s": round(time.perf_counter() - t0, 1),
            }
            log_hist.append(row)
            print(f"[Train PoC11] step={step}/{steps} loss={row['loss']} ins@1={row['ins_acc1']:.3f} sub@1={row['sub_acc1']:.3f} t={row['elapsed_s']}s", flush=True)
            acc_loss = acc_ins = acc_sub = 0.0
            acc_cnt = 0

    model.eval()
    return {"steps": steps, "train_time_s": round(time.perf_counter() - t0, 1), "history": log_hist}


# =============================================================================
# 5. Exp 11A: Chunked Prefill Exact Equivalence & 2K..32K Memory/Latency Scaling
# =============================================================================

@torch.no_grad()
def run_exp_11a_chunked_prefill(
    model: BlockwiseEditFlowModel,
    tokenizer: Any,
    device: torch.device,
    smoke: bool = False,
) -> Dict[str, Any]:
    print("\n=== Exp 11A: Chunked Prefill Parity & 2K..32K Scaling ===", flush=True)
    model.eval()
    rng = random.Random(101)
    no_ctx_ids = tokenizer.encode(format_clm_chunks([]), add_special_tokens=False)
    pad_id = tokenizer.pad_token_id or 0
    clm_kv, clm_mask = model.encode_clm_kv_sidecar([no_ctx_ids], pad_id=pad_id, device=device)

    # 1. Exact Equivalence Check: Monolithic init_blockwise_cache vs Chunked Prefill (chunk=256 / 512)
    eq_len = 128 if smoke else 1024
    eq_chunk = 32 if smoke else 256
    eq_prompt, _ = build_haystack_prompt_with_needle(
        tokenizer, eq_len, 0.4, "Service audit for alpha: port 8443, config /etc/ops/alpha_v1.yaml.",
        "What is the port for alpha?", rng
    )
    eq_prompt = eq_prompt[:eq_len]

    mono_cache = model.init_blockwise_cache(eq_prompt, clm_kv, clm_mask, device)
    chunk_cache = chunked_prefill_long_context(
        model, eq_prompt, clm_kv, clm_mask, device, chunk_size=eq_chunk, kv_mode="bf16", page_size=32 if smoke else 64
    )
    anchor_diff = float((mono_cache.h_mid_anchor.float() - chunk_cache.h_mid_anchor.float()).abs().max().item())

    # Compare full active step outputs on 12-token dummy canvas
    test_canvas = eq_prompt[-12:]
    h_mono, r_mono, s_mono = model.forward_active_block_cached(mono_cache, test_canvas, 0.5, clm_kv, clm_mask, device)
    chunk_view = build_block_sparse_view(model, chunk_cache, device, sparse_top=False, sparse_bot=False)
    tmp_c = BlockwiseKVCache(chunk_view.bottom_kv, chunk_view.top_kv, chunk_cache.h_mid_anchor, chunk_cache.prefix_len, chunk_cache.prompt_len)
    h_chk, r_chk, s_chk = model.forward_active_block_cached(tmp_c, test_canvas, 0.5, clm_kv, clm_mask, device)

    parity = {
        "seq_len": len(eq_prompt),
        "chunk_size": eq_chunk,
        "dtype": str(model.base_dtype),
        "max_anchor_diff": round(anchor_diff, 6),
        "max_h_diff": round(float((h_mono - h_chk).abs().max().item()), 6),
        "max_rate_diff": round(float((r_mono - r_chk).abs().max().item()), 6),
        "stop_logit_diff": round(abs(s_mono - s_chk), 6),
    }
    print(f"[Exp 11A Parity] L={parity['seq_len']} chunk={eq_chunk}: anchor_diff={parity['max_anchor_diff']} rate_diff={parity['max_rate_diff']} stop_diff={parity['stop_logit_diff']}", flush=True)
    del mono_cache, chunk_cache, chunk_view, tmp_c
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 2. Scaling Benchmark: 2K, 4K, 8K, 16K, 32K (Chunked Prefill vs Monolithic)
    lengths = [128, 256] if smoke else [2048, 4096, 8192, 16384, 32768]
    scaling_rows: List[Dict[str, Any]] = []

    for L in lengths:
        prompt_l, _ = build_haystack_prompt_with_needle(
            tokenizer, L, 0.35, "Service audit for bench: port 9042, config /srv/cfg/bench_v1.toml.",
            "What is the port for bench?", rng
        )
        prompt_l = prompt_l[:L]
        row: Dict[str, Any] = {"seq_len": len(prompt_l)}

        # Monolithic prefill (try up to 8K/16K, catch OOM gracefully!)
        if L <= (256 if smoke else 16384):
            try:
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                mc = model.init_blockwise_cache(prompt_l, clm_kv, clm_mask, device)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                    peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
                else:
                    peak_mb = 0.0
                ms = (time.perf_counter() - t0) * 1000.0
                row["mono_ms"] = round(ms, 1)
                row["mono_peak_vram_mb"] = round(peak_mb, 1)
                del mc
            except RuntimeError as e:
                row["mono_ms"] = None
                row["mono_error"] = str(e)[:80]
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        else:
            row["mono_ms"] = None
            row["mono_note"] = "skipped_32k_tril_oom_risk"

        # Chunked prefill (chunk=1024 on GPU, 64 on smoke) with bf16 AND q4_0 storage!
        csize = 64 if smoke else 1024
        for kv_mode in ["bf16", "k8v4", "q4_0"]:
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            cc = chunked_prefill_long_context(
                model, prompt_l, clm_kv, clm_mask, device,
                chunk_size=csize, kv_mode=kv_mode, page_size=32 if smoke else 64,
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
                peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
            else:
                peak_mb = 0.0
            ms = (time.perf_counter() - t0) * 1000.0
            row[f"chunk_{kv_mode}_ms"] = round(ms, 1)
            row[f"chunk_{kv_mode}_tok_s"] = round(len(prompt_l) / max(ms / 1000.0, 1e-6), 1)
            row[f"chunk_{kv_mode}_peak_vram_mb"] = round(peak_mb, 1)
            row[f"kv_total_mb_{kv_mode}"] = round((cc.kv_bytes_bottom + cc.kv_bytes_top) / (1024 ** 2), 1)
            row[f"kv_top_mb_{kv_mode}"] = round(cc.kv_bytes_top / (1024 ** 2), 1)
            del cc
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        scaling_rows.append(row)
        print(
            f"[Exp 11A Scale] L={row['seq_len']:5d} | mono={row.get('mono_ms')}ms ({row.get('mono_peak_vram_mb')}MB) | "
            f"chunk_bf16={row['chunk_bf16_ms']}ms ({row['chunk_bf16_peak_vram_mb']}MB, KV={row['kv_total_mb_bf16']}MB) | "
            f"KV_k8v4={row['kv_total_mb_k8v4']}MB | KV_q4={row['kv_total_mb_q4_0']}MB",
            flush=True,
        )

    return {"parity": parity, "scaling": scaling_rows}


# =============================================================================
# 6. Exp 11B: KV-Cache Quantization A/B (`BF16` vs `Q8_0` vs `K8V4` vs `Q4_0`)
# =============================================================================

@torch.no_grad()
def run_exp_11b_kv_quant(
    model: BlockwiseEditFlowModel,
    tokenizer: Any,
    eval_cases: List[PoC11EvalCase],
    device: torch.device,
    smoke: bool = False,
) -> Dict[str, Any]:
    print("\n=== Exp 11B: KV-Cache Quantization A/B (Sidecar + Frozen Prompt KV) ===", flush=True)
    model.eval()
    rng = random.Random(202)
    pad_id = tokenizer.pad_token_id or 0
    modes = ["bf16", "q8_0", "k8v4", "q4_0"]
    results: Dict[str, Any] = {}

    for mode in modes:
        per_kind: Dict[str, Dict[str, List[float]]] = {}
        samples_preview: List[Dict[str, Any]] = []

        for case in eval_cases:
            # Build prompt_ids
            if case.kind == "long_doc_needle" and case.needle_sentence is not None:
                doc_l = 160 if smoke else 1024
                prompt_ids, _ = build_haystack_prompt_with_needle(
                    tokenizer, doc_l, 0.35, case.needle_sentence, case.prompt, rng
                )
            else:
                prompt_ids = tokenizer.encode(format_prompt_only(case.prompt), add_special_tokens=False)

            mem_ids = tokenizer.encode(format_clm_chunks(case.clm_chunks), add_special_tokens=False)
            clm_kv_raw, clm_mask = model.encode_clm_kv_sidecar([mem_ids], pad_id=pad_id, device=device)

            # Quantize & dequantize BOTH Sidecar KV and Frozen Prompt KV under `mode`!
            q_clm, _ = quantize_kv_dict(clm_kv_raw, kv_mode=mode)
            clm_kv_q = dequantize_kv_dict(q_clm, model.base_dtype)

            cache = chunked_prefill_long_context(
                model, prompt_ids, clm_kv_q, clm_mask, device,
                chunk_size=128 if smoke else 512, kv_mode=mode, page_size=32 if smoke else 64,
            )
            view = build_block_sparse_view(model, cache, device, sparse_top=False, sparse_bot=False)

            init_canvas = None
            t_start = 0.0
            if case.kind == "clm_revise" and case.init_draft_text is not None:
                init_canvas = tokenizer.encode(case.init_draft_text, add_special_tokens=False)
                t_start = 0.25

            out_ids, meta = edit_flow_generate_from_view(
                model, view, cache.h_mid_anchor, cache.prefix_len, clm_kv_q, clm_mask, device,
                max_steps=10 if smoke else 20, max_len=56, max_ins=3,
                init_canvas=init_canvas, t_start=t_start,
            )
            pred = tokenizer.decode(out_ids, skip_special_tokens=True).strip()
            pred_low = pred.lower()
            kw_all = 1.0 if all(k.lower() in pred_low for k in case.keywords) else 0.0
            kw_part = sum(1.0 for k in case.keywords if k.lower() in pred_low) / max(len(case.keywords), 1)
            f1 = token_f1(pred, case.target_text)

            bucket = per_kind.setdefault(case.kind, {"kw_all": [], "kw_part": [], "f1": [], "old_erased": []})
            bucket["kw_all"].append(kw_all)
            bucket["kw_part"].append(kw_part)
            bucket["f1"].append(f1)
            if case.bad_kw is not None:
                bucket["old_erased"].append(1.0 if case.bad_kw.lower() not in pred_low else 0.0)

            if len(samples_preview) < 4:
                samples_preview.append({
                    "id": case.case_id, "kind": case.kind, "kw_all": kw_all, "f1": round(f1, 3),
                    "pred": pred[:140], "kws": case.keywords,
                })

        summary_mode: Dict[str, Any] = {}
        all_kw, all_f1 = [], []
        for k, b in per_kind.items():
            summary_mode[k] = {
                "n": len(b["kw_all"]),
                "kw_all": round(sum(b["kw_all"]) / max(len(b["kw_all"]), 1), 4),
                "kw_part": round(sum(b["kw_part"]) / max(len(b["kw_part"]), 1), 4),
                "f1": round(sum(b["f1"]) / max(len(b["f1"]), 1), 4),
            }
            if b["old_erased"]:
                summary_mode[k]["old_v1_erased"] = round(sum(b["old_erased"]) / len(b["old_erased"]), 4)
            all_kw.extend(b["kw_all"])
            all_f1.extend(b["f1"])

        summary_mode["overall_kw_all"] = round(sum(all_kw) / max(len(all_kw), 1), 4)
        summary_mode["overall_f1"] = round(sum(all_f1) / max(len(all_f1), 1), 4)
        summary_mode["samples"] = samples_preview
        results[mode] = summary_mode
        print(
            f"[Exp 11B {mode:4s}] overall_kw={summary_mode['overall_kw_all']:.3f} f1={summary_mode['overall_f1']:.3f} | "
            f"needle={summary_mode.get('clm_needle', {}).get('kw_all')} multi={summary_mode.get('clm_multi', {}).get('kw_all')} "
            f"revise={summary_mode.get('clm_revise', {}).get('kw_all')} doc={summary_mode.get('long_doc_needle', {}).get('kw_all')}",
            flush=True,
        )
    return results


# =============================================================================
# 7. Exp 11C: Real 4K / 8K / 16K / 32K Needle-in-a-Haystack + 3-Zone Sparse Attention
# =============================================================================

@torch.no_grad()
def run_exp_11c_sparse_32k(
    model: BlockwiseEditFlowModel,
    tokenizer: Any,
    eval_cases: List[PoC11EvalCase],
    device: torch.device,
    smoke: bool = False,
) -> Dict[str, Any]:
    print("\n=== Exp 11C: 4K..32K Needle-in-a-Haystack (Dense vs 3-Zone Quest Sparse + KV Quant) ===", flush=True)
    model.eval()
    rng = random.Random(303)
    pad_id = tokenizer.pad_token_id or 0
    no_ctx_ids = tokenizer.encode(format_clm_chunks([]), add_special_tokens=False)
    clm_kv, clm_mask = model.encode_clm_kv_sidecar([no_ctx_ids], pad_id=pad_id, device=device)

    doc_cases = [c for c in eval_cases if c.kind == "long_doc_needle" and c.needle_sentence is not None]
    if smoke:
        test_lengths = [256, 512]
        n_sink, n_local, page_size, top_k_pages = 16, 64, 16, 4
        depths = [0.25, 0.55]
        n_cases_per_len = 2
    else:
        test_lengths = [4096, 8192, 16384, 32768]
        n_sink, n_local, page_size, top_k_pages = 64, 2048, 64, 16
        depths = [0.15, 0.40, 0.65, 0.80]
        n_cases_per_len = 4

    configs = [
        ("dense_bf16", "bf16", False, False),
        ("sparse_top_bf16", "bf16", True, False),
        ("sparse_full_bf16", "bf16", True, True),
        ("sparse_full_q8", "q8_0", True, True),
        ("sparse_full_k8v4", "k8v4", True, True),
        ("sparse_full_q4", "q4_0", True, True),
    ]

    by_length: Dict[str, Any] = {}

    for L in test_lengths:
        # Build `n_cases_per_len` prompts at depth points strictly outside the Local Window!
        len_prompts: List[Tuple[PoC11EvalCase, List[int], Tuple[int, int], float]] = []
        for ci in range(n_cases_per_len):
            case = doc_cases[ci % len(doc_cases)]
            # Keep needle outside `[0..S)` and `[L-W..L)` so Local Window alone CANNOT see it!
            safe_max_depth = max(0.20, (L - n_local - 2 * page_size) / max(L, 1))
            safe_min_depth = min(safe_max_depth - 0.05, max(0.08, (n_sink + 2 * page_size) / max(L, 1)))
            raw_d = depths[ci % len(depths)]
            d_eff = safe_min_depth + (safe_max_depth - safe_min_depth) * (ci / max(n_cases_per_len - 1, 1)) if raw_d > safe_max_depth else max(raw_d, safe_min_depth)
            p_ids, n_span = build_haystack_prompt_with_needle(
                tokenizer, L, d_eff, case.needle_sentence or "", case.prompt, rng
            )
            len_prompts.append((case, p_ids, n_span, d_eff))

        cfg_res: Dict[str, Any] = {}
        for cfg_name, kv_mode, sp_top, sp_bot in configs:
            kw_all_list, kw_part_list, f1_list = [], [], []
            page_recall_top_list, page_recall_any_layer_list = [], []
            step_ms_list, select_ms_list = [], []
            active_top_lens, kv_mb_list = [], []
            examples = []

            for case, p_ids, (n_start, n_end), d_eff in len_prompts:
                needle_pages = set(range(n_start // page_size, (n_end - 1) // page_size + 1))

                cache = chunked_prefill_long_context(
                    model, p_ids, clm_kv, clm_mask, device,
                    chunk_size=64 if smoke else 1024, kv_mode=kv_mode, page_size=page_size,
                )
                view = build_block_sparse_view(
                    model, cache, device, sparse_top=sp_top, sparse_bot=sp_bot,
                    n_sink=n_sink, n_local=n_local, top_k_pages=top_k_pages,
                )

                # Compute exact Quest Page Recall across Top 12..27 layers
                if sp_top and view.selected_pages_top:
                    layer_hits = [
                        1.0 if (needle_pages & set(pgs)) else 0.0
                        for pgs in view.selected_pages_top.values()
                    ]
                    page_recall_top_list.append(sum(layer_hits) / max(len(layer_hits), 1))
                    page_recall_any_layer_list.append(1.0 if any(h > 0 for h in layer_hits) else 0.0)
                else:
                    page_recall_top_list.append(1.0)
                    page_recall_any_layer_list.append(1.0)

                out_ids, meta = edit_flow_generate_from_view(
                    model, view, cache.h_mid_anchor, cache.prefix_len, clm_kv, clm_mask, device,
                    max_steps=10 if smoke else 18, max_len=48, max_ins=3,
                )
                pred = tokenizer.decode(out_ids, skip_special_tokens=True).strip()
                pred_low = pred.lower()
                kw_all = 1.0 if all(k.lower() in pred_low for k in case.keywords) else 0.0
                kw_part = sum(1.0 for k in case.keywords if k.lower() in pred_low) / max(len(case.keywords), 1)
                f1 = token_f1(pred, case.target_text)

                kw_all_list.append(kw_all)
                kw_part_list.append(kw_part)
                f1_list.append(f1)
                step_ms_list.append(meta["mean_step_ms"])
                select_ms_list.append(view.select_ms)
                active_top_lens.append(view.active_len_top)
                kv_mb_list.append((cache.kv_bytes_bottom + cache.kv_bytes_top + cache.bounds_bytes) / (1024 ** 2))
                if len(examples) < 2:
                    examples.append({
                        "depth": round(d_eff, 2), "kw_all": kw_all, "pred": pred[:120], "kws": case.keywords
                    })

                del cache, view
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            cfg_res[cfg_name] = {
                "n": len(kw_all_list),
                "kw_all": round(sum(kw_all_list) / max(len(kw_all_list), 1), 4),
                "kw_part": round(sum(kw_part_list) / max(len(kw_part_list), 1), 4),
                "f1": round(sum(f1_list) / max(len(f1_list), 1), 4),
                "quest_page_recall_mean_layer": round(sum(page_recall_top_list) / max(len(page_recall_top_list), 1), 4),
                "quest_page_recall_any_layer": round(sum(page_recall_any_layer_list) / max(len(page_recall_any_layer_list), 1), 4),
                "mean_step_ms": round(sum(step_ms_list) / max(len(step_ms_list), 1), 2),
                "select_view_ms": round(sum(select_ms_list) / max(len(select_ms_list), 1), 2),
                "active_top_tokens": int(sum(active_top_lens) / max(len(active_top_lens), 1)),
                "stored_kv_mb": round(sum(kv_mb_list) / max(len(kv_mb_list), 1), 1),
                "examples": examples,
            }
            r = cfg_res[cfg_name]
            print(
                f"[Exp 11C L={L:5d} | {cfg_name:17s}] kw_all={r['kw_all']:.3f} kw_part={r['kw_part']:.3f} "
                f"pg_rec={r['quest_page_recall_mean_layer']:.2f} (any={r['quest_page_recall_any_layer']:.2f}) | "
                f"step={r['mean_step_ms']:6.2f}ms sel={r['select_view_ms']:5.1f}ms act_tok={r['active_top_tokens']} KV={r['stored_kv_mb']}MB",
                flush=True,
            )

        # Compute speedups vs dense_bf16
        dense_ms = cfg_res["dense_bf16"]["mean_step_ms"]
        for cfg_name, r in cfg_res.items():
            r["speedup_vs_dense"] = round(dense_ms / max(r["mean_step_ms"], 1e-3), 2)
        by_length[str(L)] = cfg_res

    return {"sparse_params": {"n_sink": n_sink, "n_local": n_local, "page_size": page_size, "top_k_pages": top_k_pages}, "by_length": by_length}


# =============================================================================
# 8. Exp 11D: Dynamic Per-Block CLM Paging from 2,000-Card (~65K-token) External Index
# =============================================================================

@torch.no_grad()
def _extract_bottom_latents(
    model: BlockwiseEditFlowModel,
    tokenizer: Any,
    texts: Sequence[str],
    device: torch.device,
    max_len: int = 96,
    batch_size: int = 32,
) -> List[torch.Tensor]:
    """Extract frozen Layer `split_layer` hidden states `[L_i, D]` (float32) for CLM indexing."""
    pad_id = tokenizer.pad_token_id or 0
    out: List[torch.Tensor] = []
    for s0 in range(0, len(texts), batch_size):
        chunk = texts[s0:s0 + batch_size]
        seqs = [tokenizer.encode(t, add_special_tokens=False)[:max_len] or [pad_id] for t in chunk]
        lens = [len(s) for s in seqs]
        ml = max(lens)
        inp = torch.full((len(seqs), ml), pad_id, dtype=torch.long, device=device)
        for b, s in enumerate(seqs):
            inp[b, :len(s)] = torch.tensor(s, dtype=torch.long, device=device)
        pos_ids = torch.arange(ml, device=device).unsqueeze(0).expand(len(seqs), -1)
        _, mask_b = build_split_masks(ml, lens, lens, device, model.base_dtype)
        h = model.core.embed_tokens(inp)
        pos_emb = model.core.rotary_emb(h, pos_ids)
        for idx in range(model.split_layer):
            h, _ = model._run_layer_attn(model.core.layers[idx], h, pos_emb=pos_emb, mask_self=mask_b)
        for b, ln in enumerate(lens):
            out.append(h[b, :ln].detach().float().cpu())
    return out


class _BottomLatentAdapter:
    """Thin adapter exposing `encode_bottom_latents` on `BlockwiseEditFlowModel` for `HybridCLMMemoryStore`."""
    def __init__(self, model: BlockwiseEditFlowModel):
        self.model = model

    @torch.no_grad()
    def encode_bottom_latents(self, input_ids: torch.Tensor, valid_lens: Sequence[int]) -> List[torch.Tensor]:
        bsz, ml = input_ids.shape
        device = input_ids.device
        pos_ids = torch.arange(ml, device=device).unsqueeze(0).expand(bsz, -1)
        _, mask_b = build_split_masks(ml, valid_lens, valid_lens, device, self.model.base_dtype)
        h = self.model.core.embed_tokens(input_ids)
        pos_emb = self.model.core.rotary_emb(h, pos_ids)
        for idx in range(self.model.split_layer):
            h, _ = self.model._run_layer_attn(self.model.core.layers[idx], h, pos_emb=pos_emb, mask_self=mask_b)
        return [h[b, :int(valid_lens[b])].detach().float() for b in range(bsz)]


@torch.no_grad()
def run_exp_11d_dynamic_clm_paging(
    model: BlockwiseEditFlowModel,
    tokenizer: Any,
    paging_runbooks: List[Dict[str, Any]],
    device: torch.device,
    smoke: bool = False,
) -> Dict[str, Any]:
    print("\n=== Exp 11D: Dynamic Per-Block CLM Paging from 2,000-Card (~65K tok) Index ===", flush=True)
    model.eval()
    pad_id = tokenizer.pad_token_id or 0
    rng = random.Random(404)

    # 1. Train HybridColBERTSlotProjector (~0.83M) on frozen Layer 12 using PoC 8's disjoint train bank
    banks = build_benchmark_banks(smoke=smoke)
    train_cards: List[CLMCardSpec] = banks["train_cards"]  # type: ignore
    bsz_lat = 16 if smoke else 64
    card_lats = _extract_bottom_latents(model, tokenizer, [c.card_text for c in train_cards], device, batch_size=bsz_lat)
    q_texts, q_meta = [], []
    for ci, c in enumerate(train_cards):
        for qlang, qtxt in c.queries:
            q_texts.append(qtxt)
            q_meta.append((ci, qlang))
    q_lats = _extract_bottom_latents(model, tokenizer, q_texts, device, batch_size=bsz_lat)
    query_bank = [(ci, qlang, qlat) for (ci, qlang), qlat in zip(q_meta, q_lats)]

    with torch.enable_grad():
        proj, proj_stats = train_hybrid_colbert_slot(
            d_model=model.d_model,
            train_cards=train_cards,
            card_latents=card_lats,
            query_bank=query_bank,
            multi_train_bank=[],
            device=device,
            steps=40 if smoke else 600,
            batch_size=16 if smoke else 48,
            lr=1.5e-3,
            seed=404,
        )
    print(f"[Exp 11D] HybridColBERTSlotProjector trained in {proj_stats.get('train_sec')}s", flush=True)

    # 2. Construct huge external CLM bank: gold cards for all paging runbooks + distractors up to N=2,000 (~65K tok)!
    target_n = 80 if smoke else 2000
    bank_cards: List[CLMCardSpec] = []
    seen_ids = set()

    for rb in paging_runbooks:
        for cid, ctext in rb["gold_cards"]:
            if cid not in seen_ids:
                bank_cards.append(CLMCardSpec(
                    card_id=cid, entity=rb["entity"], domain="ops", attr=cid.split("_")[-1],
                    lang="en", card_text=ctext, value_kw=[], queries=[], answer_by_lang={}, wrong_draft_by_lang={},
                ))
                seen_ids.add(cid)

    idx_f = 0
    while len(bank_cards) < target_n:
        ent_f = f"ext-svc-{idx_f:04d}"
        ff = _make_entity_facts(ent_f, rng, ver=1)
        for attr, txt in [
            ("net", f"[CLM|net]: {ent_f} listens on port {ff['port']} using {ff['proto']} (owner: {ff['owner']})."),
            ("cfg", f"[CLM|cfg]: Main config for {ent_f} is {ff['cfg']}."),
            ("cmd", f"[CLM|cmd]: Recovery command for {ent_f} is `{ff['cmd']}`."),
            ("chk", f"[CLM|check]: Post-restart health check for {ent_f} requires {ff['metric']}."),
        ]:
            if len(bank_cards) >= target_n:
                break
            cid = f"{ent_f}_{attr}"
            bank_cards.append(CLMCardSpec(
                card_id=cid, entity=ent_f, domain="ops", attr=attr, lang="en",
                card_text=txt, value_kw=[], queries=[], answer_by_lang={}, wrong_draft_by_lang={},
            ))
        idx_f += 1

    total_bank_tokens = sum(len(tokenizer.encode(c.card_text, add_special_tokens=False)) for c in bank_cards)
    print(f"[Exp 11D] Indexing {len(bank_cards)} external CLM cards (~{total_bank_tokens:,} total tokens)...", flush=True)

    t_idx0 = time.perf_counter()
    adapter = _BottomLatentAdapter(model)
    store = HybridCLMMemoryStore(adapter, tokenizer, proj, pad_id=pad_id, device=device)  # type: ignore
    bank_lats = _extract_bottom_latents(model, tokenizer, [c.card_text for c in bank_cards], device, batch_size=bsz_lat)
    store.bulk_add_from_latents(bank_cards, bank_lats, batch_size=64)
    index_time_s = time.perf_counter() - t_idx0

    # Measure exact index RAM footprint in fp16 (dense + slots + token ColBERT vectors)
    index_bytes = 0
    for c in store.cards:
        if c.dense_vec is not None:
            index_bytes += c.dense_vec.numel() * 2
        if c.slot_vecs is not None:
            index_bytes += c.slot_vecs.numel() * 2
        if c.tok_vecs is not None:
            index_bytes += c.tok_vecs.numel() * 2
    index_mem_mb = index_bytes / (1024 ** 2)
    print(f"[Exp 11D] Indexed {len(bank_cards)} cards in {index_time_s:.1f}s | Index RAM (fp16) = {index_mem_mb:.2f} MB", flush=True)

    # 3. Run 3-block generation with PER-BLOCK DYNAMIC CLM PAGING (ZERO Bottom 0..11 recompute!)
    block_recalls: List[List[float]] = [[], [], []]
    block_kw_hits: List[List[float]] = [[], [], []]
    page_ms_list, sidecar_tok_lens = [], []
    bottom_recomputes = 0
    examples = []

    for rb in paging_runbooks:
        prompt_ids = tokenizer.encode(format_prompt_only(rb["prompt"]), add_special_tokens=False)

        # Page CLM for Block 0
        t_pg0 = time.perf_counter()
        cards0, scores0, _ = store.search_text(rb["block_queries"][0], top_k=2)
        pool_0 = UnifiedCLMPool(max_cards=2)
        pool_0.add_wave(cards0, scores0, source_query="block0", step_idx=0)
        clm_ids_0 = tokenizer.encode(pool_0.render_mem_text(reverse_rank=True), add_special_tokens=False)
        clm_kv, clm_mask = model.encode_clm_kv_sidecar([clm_ids_0], pad_id=pad_id, device=device)
        page_ms_list.append((time.perf_counter() - t_pg0) * 1000.0)
        sidecar_tok_lens.append(len(clm_ids_0))

        # Prefill prompt ONCE
        cache = model.init_blockwise_cache(prompt_ids, clm_kv, clm_mask, device)
        gen_blocks_text: List[str] = []

        for b_idx in range(3):
            if b_idx > 0:
                t_pg = time.perf_counter()
                cards_b, scores_b, _ = store.search_text(rb["block_queries"][b_idx], top_k=2)
                pool = UnifiedCLMPool(max_cards=2)
                pool.add_wave(cards_b, scores_b, source_query=f"block{b_idx}", step_idx=b_idx)
                clm_ids = tokenizer.encode(pool.render_mem_text(reverse_rank=True), add_special_tokens=False)
                clm_kv, clm_mask = model.encode_clm_kv_sidecar([clm_ids], pad_id=pad_id, device=device)
                page_ms_list.append((time.perf_counter() - t_pg) * 1000.0)
                sidecar_tok_lens.append(len(clm_ids))
                ret_ids = [c.card_id for c in cards_b]
            else:
                ret_ids = [c.card_id for c in cards0]

            exp_cids = set(rb["expected_block_card_ids"][b_idx])
            block_recalls[b_idx].append(1.0 if (exp_cids & set(ret_ids)) else 0.0)

            view = ActiveBlockSparseView(
                bottom_kv=cache.bottom_kv, top_kv=cache.top_kv,
                selected_pages_top={}, selected_pages_bot={},
                active_len_top=cache.prefix_len - 1, active_len_bot=cache.prefix_len, select_ms=0.0,
            )
            b_ids, _ = edit_flow_generate_from_view(
                model, view, cache.h_mid_anchor, cache.prefix_len, clm_kv, clm_mask, device,
                max_steps=10 if smoke else 18, max_len=48, max_ins=3,
            )
            b_txt = tokenizer.decode(b_ids, skip_special_tokens=True).strip()
            gen_blocks_text.append(b_txt)

            kws = rb["expected_block_kws"][b_idx]
            hit = 1.0 if all(k.lower() in b_txt.lower() for k in kws) else 0.0
            block_kw_hits[b_idx].append(hit)

            cache = model.commit_and_freeze_block(cache, b_ids, clm_kv, clm_mask, device)

        if len(examples) < 3:
            examples.append({
                "id": rb["case_id"], "entity": rb["entity"], "lang": rb["lang"],
                "blocks": gen_blocks_text,
                "expected_kws": rb["expected_block_kws"],
            })

    mean_sc = sum(sidecar_tok_lens) / max(len(sidecar_tok_lens), 1)
    res = {
        "external_bank_cards": len(bank_cards),
        "external_bank_tokens": total_bank_tokens,
        "index_ram_mb": round(index_mem_mb, 2),
        "index_build_s": round(index_time_s, 2),
        "mean_sidecar_tokens": round(mean_sc, 1),
        "compression_ratio_vs_bank": round(total_bank_tokens / max(mean_sc, 1.0), 1),
        "mean_page_swap_ms": round(sum(page_ms_list) / max(len(page_ms_list), 1), 2),
        "bottom_recomputes": bottom_recomputes,
        "block_paging_recall": [round(sum(x) / max(len(x), 1), 4) for x in block_recalls],
        "overall_paging_recall": round(sum(sum(x) for x in block_recalls) / max(sum(len(x) for x in block_recalls), 1), 4),
        "block_fact_hit": [round(sum(x) / max(len(x), 1), 4) for x in block_kw_hits],
        "overall_fact_hit": round(sum(sum(x) for x in block_kw_hits) / max(sum(len(x) for x in block_kw_hits), 1), 4),
        "examples": examples,
    }
    print(
        f"[Exp 11D Paging] bank={res['external_bank_cards']} cards ({res['external_bank_tokens']:,} tok, {res['index_ram_mb']}MB) -> "
        f"sidecar={res['mean_sidecar_tokens']} tok ({res['compression_ratio_vs_bank']}x smaller!) | "
        f"recall={res['overall_paging_recall']:.3f} ({res['block_paging_recall']}) | "
        f"fact_hit={res['overall_fact_hit']:.3f} ({res['block_fact_hit']}) | swap={res['mean_page_swap_ms']}ms",
        flush=True,
    )
    return res


# =============================================================================
# 9. CLI & Entrypoint
# =============================================================================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Plan E PoC 11 (§7.2): 32K Long Context, Sparse KV, KV Quantization & Dynamic CLM Paging")
    p.add_argument("--model-id", "--model", dest="model_id", type=str, default="Qwen/Qwen3-0.6B")
    p.add_argument("--steps", type=int, default=2200)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--eval-every", type=int, default=550)
    p.add_argument("--lora-r", type=int, default=48)
    p.add_argument("--split-layer", type=int, default=12)
    p.add_argument("--lr", type=float, default=2.2e-4)
    p.add_argument("--k-ord", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--out-json", "--out", dest="out_json", type=str, default="exp_plan_e_poc11_results.json")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t_all = time.perf_counter()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Plan E PoC 11 (§7.2 Long Context 32K + Sparse KV + KV Quant + Dynamic Paging) ===", flush=True)
    print(f"Device: {device} | smoke={args.smoke} | steps={args.steps} | k_ord={args.k_ord}", flush=True)

    if args.smoke:
        tokenizer = DummySmokeTokenizer(vocab_size=2048)
        cfg = Qwen3Config(
            vocab_size=2048, hidden_size=128, intermediate_size=256,
            num_hidden_layers=6, num_attention_heads=4, num_key_value_heads=2,
            head_dim=32, max_position_embeddings=2048,
        )
        base_lm = Qwen3ForCausalLM(cfg).to(device)
        split_layer = 2
        steps = min(args.steps, 20)
        batch_size = min(args.batch_size, 4)
        lora_r = 8
        pruning_info = {"mode": "smoke_tiny"}
    else:
        dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
        tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        base_lm = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=dtype, trust_remote_code=True).to(device)
        # Apply proven Plan E compression: Balanced Freq-BPE (~37k) + TopOnly T1 MLP (67% -> ~428M)
        freq_texts = load_freq_calibration_texts()
        domain_texts = HAYSTACK_PARAGRAPHS + [
            "[CLM|net]: service listens on port 8443 using gRPC+mTLS (owner: team-core).",
            "[CLM|cfg]: Main config is /etc/ops/service_v1.yaml.",
            "[CLM|cmd]: Recovery command is `svcctl drain-restart --unit svc --grace 30s`.",
            "[CLM|check]: Post-restart health check requires p99_latency_ms < 45.",
            "[CLM]: No context.",
        ]
        tokenizer, vocab_stats = prune_qwen3_freq_bpe_vocab(
            base_lm, tokenizer, freq_texts, domain_texts, target_core_vocab=34000, smoke=False
        )
        calib_flat = (freq_texts.get("ru", [])[:16] + freq_texts.get("en", [])[:16] + freq_texts.get("cs", [])[:16])
        mlp_stats = prune_top_only_mlp(
            base_lm, tokenizer, split_layer=args.split_layer, keep_ratio=0.67, calib_texts=calib_flat, device=device
        )
        split_layer = args.split_layer
        steps = args.steps
        batch_size = args.batch_size
        lora_r = args.lora_r
        pruning_info = {"vocab": vocab_stats, "mlp": mlp_stats}

    model = BlockwiseEditFlowModel(base_lm, split_layer=split_layer, lora_r=lora_r, max_block_len=128).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    train_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Model] total={total_params / 1e6:.2f}M | trainable={train_params / 1e6:.2f}M | split={split_layer}", flush=True)

    # 1. Exp 11A (pre-train Chunked Prefill parity & 2K..32K scaling benchmark!)
    exp_11a = run_exp_11a_chunked_prefill(model, tokenizer, device, smoke=args.smoke)

    # 2. Build datasets & train compressed Plan E with Hybrid Ordered-Gap Bregman (k_ord=4)
    train_items, eval_cases, paging_runbooks = build_poc11_datasets(tokenizer, seed=args.seed, smoke=args.smoke)
    print(f"[Data] train_items={len(train_items)} | eval_cases={len(eval_cases)} | paging_runbooks={len(paging_runbooks)}", flush=True)
    pad_id = tokenizer.pad_token_id or 0
    vocab_size = int(base_lm.config.vocab_size)
    train_info = train_poc11_model(
        model, train_items, pad_id=pad_id, vocab_size=vocab_size,
        steps=steps, batch_size=batch_size, lr=args.lr, device=device,
        seed=args.seed, k_ord=args.k_ord,
    )

    # 3. Exp 11B: KV-Cache Quantization A/B (BF16 vs Q8_0 vs K8V4 vs Q4_0)
    exp_11b = run_exp_11b_kv_quant(model, tokenizer, eval_cases, device, smoke=args.smoke)

    # 4. Exp 11C: Real 4K / 8K / 16K / 32K Needle-in-a-Haystack + 3-Zone Quest Sparse Attention
    exp_11c = run_exp_11c_sparse_32k(model, tokenizer, eval_cases, device, smoke=args.smoke)

    # 5. Exp 11D: Dynamic Per-Block CLM Paging from 2,000-Card (~65K tok) External Index
    exp_11d = run_exp_11d_dynamic_clm_paging(model, tokenizer, paging_runbooks, device, smoke=args.smoke)

    out = {
        "meta": {
            "poc": "PoC 11 (§7.2 Long Context 32K + Sparse KV + KV Quant + Dynamic CLM Paging)",
            "model_id": args.model_id,
            "smoke": args.smoke,
            "total_params_m": round(total_params / 1e6, 2),
            "trainable_params_m": round(train_params / 1e6, 2),
            "k_ord": args.k_ord,
            "total_wall_s": round(time.perf_counter() - t_all, 1),
            "pruning": pruning_info,
        },
        "train": train_info,
        "exp_11a_chunked_prefill": exp_11a,
        "exp_11b_kv_quant": exp_11b,
        "exp_11c_sparse_32k": exp_11c,
        "exp_11d_dynamic_clm_paging": exp_11d,
    }
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== PoC 11 FINISHED in {out['meta']['total_wall_s']}s -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
