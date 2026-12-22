"""PoC-D6: Controlled A/B validation of Plan D v3 fixes from smoke05b_v3 audit.

Tests 4 concrete architectural/training bugs found in smoke05b_v3:
  - ARCH-1 (B2_core_to_ar): Leak-free Core -> AR connection via causal prefix split
    `[prompt | answer]`, verified by `ablation_delta = loss(zero_cond) - loss(true_cond)`.
  - ARCH-2 (B1_prefix_diff): Conditional `[clean prefix | masked suffix]` diffusion
    replacing unconditional `mask=1.00`.
  - ARCH-3 (B3_error_assessor): On-policy error target for CanvasAssessor
    (`stage1_top1 != gold_stage1`) instead of trivial `mask_in` detector.
  - ARCH-4 (B4_head_fixed): L2-normalized W_head/C_weight/W_tail in forward +
    consistent bias outside `scale` in both Stage 1 and Stage 2.
  - Plus B5_full_fix (B1+B2+B3+B4) and B6_full_fix_tied (B5 + tied head emb).

Runs fast on Colab T4/L4 using real EN/RU/CS token streams encoded with the
project's Tekken 131K tokenizer.json.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer


# ============================================================================
# 1. Data preparation (real EN/RU/CS stream cached locally on Colab VM)
# ============================================================================

def _collect_stream_tokens(
    tok: Tokenizer,
    dataset_candidates: List[Tuple[str, Optional[str], str, str]],
    target_tokens: int,
    label: str,
) -> np.ndarray:
    from datasets import load_dataset

    chunks: List[np.ndarray] = []
    total = 0
    eos_id = 2

    for repo, cfg, split, text_col in dataset_candidates:
        try:
            print(f"[data:{label}] trying {repo} ({cfg}) split={split} ...", flush=True)
            ds = load_dataset(repo, cfg, split=split, streaming=True)
            for row in ds:
                text = row.get(text_col, "")
                if not isinstance(text, str) or len(text) < 40:
                    continue
                ids = tok.encode(text).ids
                if not ids:
                    continue
                ids.append(eos_id)
                arr = np.asarray(ids, dtype=np.uint32)
                chunks.append(arr)
                total += arr.size
                if total >= target_tokens:
                    break
            print(f"[data:{label}] collected {total:,} tokens from {repo}", flush=True)
            if total >= target_tokens:
                break
        except Exception as e:
            print(f"[data:{label}] failed {repo}: {e}", flush=True)

    if total < target_tokens // 4:
        raise RuntimeError(f"Could not collect enough tokens for {label} (got {total:,})")
    return np.concatenate(chunks, axis=0)[: min(total, target_tokens)]


def prepare_cached_data(
    tokenizer_path: Path,
    cache_dir: Path,
    tokens_en: int = 2_500_000,
    tokens_ru: int = 1_500_000,
    tokens_cs: int = 1_500_000,
    val_tokens: int = 100_000,
) -> Dict[str, Any]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_path = cache_dir / "meta.json"
    if meta_path.exists():
        print(f"[data] using cached data in {cache_dir}", flush=True)
        return json.loads(meta_path.read_text(encoding="utf-8"))

    tok = Tokenizer.from_file(str(tokenizer_path))
    vocab_size = tok.get_vocab_size()
    print(f"[data] loaded tokenizer vocab_size={vocab_size}", flush=True)

    specs = {
        "en": (
            tokens_en + val_tokens,
            [
                ("wikimedia/wikipedia", "20231101.en", "train", "text"),
                ("Salesforce/wikitext", "wikitext-103-raw-v1", "train", "text"),
            ],
        ),
        "ru": (
            tokens_ru + val_tokens,
            [
                ("wikimedia/wikipedia", "20231101.ru", "train", "text"),
            ],
        ),
        "cs": (
            tokens_cs + val_tokens,
            [
                ("flytech/python-codes-25k", None, "train", "output"),
                ("iamtarun/python_code_instructions_18k_alpaca", None, "train", "output"),
                ("codeparrot/codeparrot-clean-valid", None, "train", "content"),
            ],
        ),
    }

    freq = np.zeros(vocab_size, dtype=np.int64)
    meta: Dict[str, Any] = {"vocab_size": vocab_size, "langs": {}}
    for lang, (n_tok, cands) in specs.items():
        arr = _collect_stream_tokens(tok, cands, n_tok, lang)
        tr = arr[:-val_tokens]
        va = arr[-val_tokens:]
        tr_p = cache_dir / f"train_{lang}.bin"
        va_p = cache_dir / f"val_{lang}.bin"
        tr.astype("<u4").tofile(tr_p)
        va.astype("<u4").tofile(va_p)
        np.add.at(freq, tr, 1)
        meta["langs"][lang] = {
            "train_path": str(tr_p),
            "val_path": str(va_p),
            "train_tokens": int(tr.size),
            "val_tokens": int(va.size),
        }

    freq_p = cache_dir / "token_freq.npy"
    np.save(freq_p, freq)
    meta["freq_path"] = str(freq_p)
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


# ============================================================================
# 2. Compact OutlierC2FLMHead with A/B mode: legacy vs fixed
# ============================================================================

def spherical_kmeans_fast(X: np.ndarray, k: int, niter: int = 8, seed: int = 42) -> np.ndarray:
    N = X.shape[0]
    k = max(1, min(int(k), N))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Xt = F.normalize(torch.from_numpy(X.astype(np.float32)).to(device), dim=-1)
    g = torch.Generator(device=device).manual_seed(seed)
    C = Xt[torch.randperm(N, generator=g, device=device)[:k]].clone()
    labels = torch.zeros(N, dtype=torch.long, device=device)
    chunk = 8192
    for _ in range(niter):
        for s in range(0, N, chunk):
            e = min(N, s + chunk)
            labels[s:e] = (Xt[s:e] @ C.T).argmax(dim=-1)
        C_new = torch.zeros_like(C)
        C_new.index_add_(0, labels, Xt)
        norms = C_new.norm(dim=-1, keepdim=True)
        empty = norms.squeeze(-1) < 1e-6
        if empty.any():
            repl = torch.randint(0, N, (int(empty.sum().item()),), generator=g, device=device)
            C_new[empty] = Xt[repl]
            norms = C_new.norm(dim=-1, keepdim=True)
        C = C_new / norms.clamp_min(1e-6)
    return labels.cpu().numpy().astype(np.int32)


def build_compact_partition(
    W_init: np.ndarray,
    token_freq: np.ndarray,
    n_head_req: int = 3000,
    k_init: int = 3000,
    m_max: int = 24,
    seed: int = 42,
) -> Dict[str, Any]:
    V = W_init.shape[0]
    order = np.argsort(-token_freq, kind="stable")
    head_set = np.zeros(V, dtype=np.bool_)
    head_set[order[:n_head_req]] = True
    tail_orig_ids = np.where(~head_set)[0]
    tail_lbl = spherical_kmeans_fast(W_init[tail_orig_ids], k=k_init, niter=8, seed=seed)

    # Promote singletons
    counts = np.bincount(tail_lbl, minlength=k_init)
    singletons = counts == 1
    if singletons.any():
        promote = singletons[tail_lbl]
        head_set[tail_orig_ids[promote]] = True
        tail_orig_ids = np.where(~head_set)[0]
        tail_lbl = spherical_kmeans_fast(W_init[tail_orig_ids], k=k_init, niter=6, seed=seed + 1)

    head_ids = np.where(head_set)[0].astype(np.int64)
    uniq, inv = np.unique(tail_lbl, return_inverse=True)
    n_clusters = len(uniq)
    # Sort tail tokens by cluster id for CSR
    sort_idx = np.argsort(inv, kind="stable")
    tail_ids_csr = tail_orig_ids[sort_idx].astype(np.int64)
    tail_cid_csr = inv[sort_idx].astype(np.int32)
    c_sizes = np.bincount(tail_cid_csr, minlength=n_clusters).astype(np.int32)
    c_offsets = np.zeros(n_clusters + 1, dtype=np.int64)
    np.cumsum(c_sizes, out=c_offsets[1:])

    vocab_to_stage1 = np.full(V, -1, dtype=np.int64)
    vocab_to_stage1[head_ids] = np.arange(len(head_ids), dtype=np.int64)
    vocab_to_stage1[tail_ids_csr] = len(head_ids) + tail_cid_csr.astype(np.int64)

    vocab_to_cluster = np.full(V, -1, dtype=np.int64)
    vocab_to_cluster[tail_ids_csr] = tail_cid_csr.astype(np.int64)

    vocab_to_tail_pos = np.full(V, -1, dtype=np.int64)
    c_pos = np.arange(len(tail_ids_csr), dtype=np.int64) - c_offsets[tail_cid_csr]
    vocab_to_tail_pos[tail_ids_csr] = c_pos

    # Cap max cluster size for padded GPU table
    max_sz = int(c_sizes.max()) if n_clusters > 0 else 0
    # Re-chunk oversized clusters (> m_max) simply so table stays tiny & fast
    if max_sz > m_max:
        new_cids: List[int] = []
        new_sizes: List[int] = []
        nid = 0
        for c in range(n_clusters):
            s, e = int(c_offsets[c]), int(c_offsets[c + 1])
            for cs in range(s, e, m_max):
                ce = min(e, cs + m_max)
                new_cids.extend([nid] * (ce - cs))
                new_sizes.append(ce - cs)
                nid += 1
        tail_cid_csr = np.asarray(new_cids, dtype=np.int32)
        c_sizes = np.asarray(new_sizes, dtype=np.int32)
        n_clusters = nid
        c_offsets = np.zeros(n_clusters + 1, dtype=np.int64)
        np.cumsum(c_sizes, out=c_offsets[1:])
        vocab_to_stage1[tail_ids_csr] = len(head_ids) + tail_cid_csr.astype(np.int64)
        vocab_to_cluster[tail_ids_csr] = tail_cid_csr.astype(np.int64)
        vocab_to_tail_pos[tail_ids_csr] = np.arange(len(tail_ids_csr), dtype=np.int64) - c_offsets[tail_cid_csr]
        max_sz = int(c_sizes.max())

    print(
        f"[partition] V={V:,} H={len(head_ids):,} K={n_clusters:,} "
        f"stage1={len(head_ids) + n_clusters:,} max_sz={max_sz} mean_sz={c_sizes.mean():.2f}",
        flush=True,
    )
    return {
        "head_ids": head_ids,
        "tail_ids_csr": tail_ids_csr,
        "tail_cid_csr": tail_cid_csr,
        "c_offsets": c_offsets,
        "c_sizes": c_sizes,
        "vocab_to_stage1": vocab_to_stage1,
        "vocab_to_cluster": vocab_to_cluster,
        "vocab_to_tail_pos": vocab_to_tail_pos,
        "max_sz": max_sz,
    }


class PoCC2FHead(nn.Module):
    def __init__(
        self,
        W_init: torch.Tensor,
        partition: Dict[str, Any],
        scale: float = 16.0,
        mode: str = "legacy",  # "legacy" | "fixed"
        label_smoothing: float = 0.05,
        tied_tok_emb: Optional[nn.Embedding] = None,
    ):
        super().__init__()
        self.scale = float(scale)
        self.mode = mode
        self.label_smoothing = float(label_smoothing)
        self.tied_tok_emb = tied_tok_emb

        head_ids = partition["head_ids"]
        tail_ids_csr = partition["tail_ids_csr"]
        tail_cid_csr = partition["tail_cid_csr"]
        c_offsets = partition["c_offsets"]
        c_sizes = partition["c_sizes"]
        max_sz = int(partition["max_sz"])

        self.n_head = len(head_ids)
        self.n_clusters = len(c_sizes)
        self.stage1_size = self.n_head + self.n_clusters
        D = W_init.shape[1]

        W_n = F.normalize(W_init.float(), dim=-1)
        if tied_tok_emb is None:
            self.W_head = nn.Parameter(W_n[head_ids].clone())
        else:
            self.W_head = None
        self.b_head = nn.Parameter(torch.zeros(self.n_head))
        self.W_tail_csr = nn.Parameter(W_n[tail_ids_csr].clone())
        self.b_tail_csr = nn.Parameter(torch.zeros(len(tail_ids_csr)))

        C_t = torch.zeros(self.n_clusters, D)
        for c in range(self.n_clusters):
            s, e = int(c_offsets[c]), int(c_offsets[c + 1])
            if e > s:
                C_t[c] = F.normalize(W_n[tail_ids_csr[s:e]].mean(dim=0, keepdim=True), dim=-1)[0]
        self.C_weight = nn.Parameter(C_t)
        self.b_cluster = nn.Parameter(torch.zeros(self.n_clusters))

        self.register_buffer("head_ids", torch.from_numpy(head_ids))
        self.register_buffer("tail_ids_csr", torch.from_numpy(tail_ids_csr))
        self.register_buffer("tail_cid_csr", torch.from_numpy(tail_cid_csr))
        self.register_buffer("vocab_to_stage1", torch.from_numpy(partition["vocab_to_stage1"]))
        self.register_buffer("vocab_to_cluster", torch.from_numpy(partition["vocab_to_cluster"]))
        self.register_buffer("vocab_to_tail_pos", torch.from_numpy(partition["vocab_to_tail_pos"]))

        pad_idx = np.zeros((self.n_clusters, max_sz), dtype=np.int64)
        pad_mask = np.zeros((self.n_clusters, max_sz), dtype=np.bool_)
        for c in range(self.n_clusters):
            s, e = int(c_offsets[c]), int(c_offsets[c + 1])
            sz = e - s
            if sz > 0:
                pad_idx[c, :sz] = np.arange(s, e, dtype=np.int64)
                pad_mask[c, :sz] = True
        self.register_buffer("cluster_pad_csr_idx", torch.from_numpy(pad_idx))
        self.register_buffer("cluster_pad_mask", torch.from_numpy(pad_mask))

    def _get_head_w(self) -> torch.Tensor:
        if self.tied_tok_emb is not None:
            return self.tied_tok_emb.weight[self.head_ids]
        return self.W_head

    @torch.no_grad()
    def sync_ema(self, decay: float = 0.90) -> float:
        W_n = F.normalize(self.W_tail_csr.float(), dim=-1)
        cid = self.tail_cid_csr.long()
        sums = torch.zeros_like(self.C_weight, dtype=torch.float32)
        sums.index_add_(0, cid, W_n)
        tC = F.normalize(sums, dim=-1)
        oC = F.normalize(self.C_weight.float(), dim=-1)
        nC = F.normalize(decay * oC + (1.0 - decay) * tC, dim=-1)
        self.C_weight.data.copy_(nC.to(self.C_weight.dtype))
        return float((W_n * nC[cid]).sum(dim=-1).mean().item())

    def forward_loss(
        self,
        hidden: torch.Tensor,
        targets: torch.Tensor,
        return_s1_errors: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        D = hidden.shape[-1]
        orig_shape = targets.shape
        h_flat = hidden.reshape(-1, D)
        t_flat = targets.reshape(-1)
        valid = t_flat != -100
        if not valid.any():
            z = h_flat.sum() * 0.0
            out = {"loss_s1": z.detach(), "loss_s2": z.detach(), "s1_acc": z.detach()}
            if return_s1_errors:
                out["is_wrong"] = torch.zeros(orig_shape, dtype=torch.bool, device=hidden.device)
            return z, out

        h_v = h_flat[valid]
        t_v = t_flat[valid].long()
        Wh = self._get_head_w()

        if self.mode == "fixed":
            Wh_n = F.normalize(Wh.float(), dim=-1).to(h_v.dtype)
            C_n = F.normalize(self.C_weight.float(), dim=-1).to(h_v.dtype)
            logits_h = self.scale * F.linear(h_v, Wh_n) + self.b_head
            logits_c = self.scale * F.linear(h_v, C_n) + self.b_cluster
        else:
            # Exact legacy behavior from outlier_c2f_lm_head.py
            logits_h = self.scale * F.linear(h_v, Wh, self.b_head)
            logits_c = self.scale * F.linear(h_v, self.C_weight, self.b_cluster)

        logits_s1 = torch.cat([logits_h, logits_c], dim=-1)
        t_s1 = self.vocab_to_stage1[t_v]
        loss_s1 = F.cross_entropy(logits_s1, t_s1, label_smoothing=self.label_smoothing, reduction="mean")

        s1_pred = logits_s1.detach().argmax(dim=-1)
        s1_correct = s1_pred == t_s1

        t_cid = self.vocab_to_cluster[t_v]
        is_tail = t_cid >= 0
        if not is_tail.any():
            z = loss_s1.detach() * 0.0
            out = {"loss_s1": loss_s1.detach(), "loss_s2": z, "s1_acc": s1_correct.float().mean()}
        else:
            h_tail = h_v[is_tail]
            cid_tail = t_cid[is_tail]
            pos_tail = self.vocab_to_tail_pos[t_v[is_tail]]
            csr_idx = self.cluster_pad_csr_idx[cid_tail]
            pad_mask = self.cluster_pad_mask[cid_tail]
            W_cand = self.W_tail_csr[csr_idx]
            if self.mode == "fixed":
                W_cand = F.normalize(W_cand.float(), dim=-1).to(h_tail.dtype)
            b_cand = self.b_tail_csr[csr_idx]
            logits_t = self.scale * torch.einsum("nd,nmd->nm", h_tail, W_cand) + b_cand
            logits_t = logits_t.masked_fill(~pad_mask, -1e4 if logits_t.dtype == torch.float16 else -1e9)
            loss_s2_sum = F.cross_entropy(logits_t, pos_tail, reduction="sum")
            loss_s2 = loss_s2_sum / float(t_v.shape[0])
            loss_s1 = loss_s1 + loss_s2
            out = {
                "loss_s1": (loss_s1 - loss_s2).detach(),
                "loss_s2": (loss_s2_sum / is_tail.sum().clamp_min(1).float()).detach(),
                "s1_acc": s1_correct.float().mean().detach(),
            }

        if return_s1_errors:
            err_flat = torch.zeros_like(t_flat, dtype=torch.bool)
            err_flat[valid] = ~s1_correct
            out["is_wrong"] = err_flat.reshape(orig_shape)
        return loss_s1, out


# ============================================================================
# 3. Compact Variant B Model with configurable A/B flags
# ============================================================================

@dataclass
class PoC6Config:
    name: str
    mask_policy: str = "baseline"       # "baseline" | "prefix_suffix"
    core_to_ar: str = "none"            # "none" | "prefix_split"
    assess_target: str = "mask_in"      # "mask_in" | "core_error"
    head_mode: str = "legacy"           # "legacy" | "fixed"
    tied_emb: bool = False
    seq_len: int = 128
    d_core: int = 256
    n_core_layers: int = 6
    n_core_heads: int = 8
    d_ar: int = 256
    n_ar_layers: int = 4
    n_ar_heads: int = 8
    d_assess: int = 128
    n_assess_layers: int = 2
    n_assess_heads: int = 4
    logit_scale: float = 16.0
    w_diff: float = 1.0
    w_ar: float = 1.0
    w_assess: float = 0.25


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x.float() * x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()).to(x.dtype) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, dim: int, mult: float = 2.67):
        super().__init__()
        hidden = int(math.ceil((dim * mult) / 64.0) * 64)
        self.w12 = nn.Linear(dim, 2 * hidden, bias=False)
        self.w3 = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(a) * b)


def build_rope(seq_len: int, head_dim: int) -> Tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    inv = 1.0 / (10000.0 ** (torch.arange(0, half, dtype=torch.float32) / float(half)))
    t = torch.arange(seq_len, dtype=torch.float32)
    freqs = torch.outer(t, inv)
    return freqs.cos()[None, None, :, :], freqs.sin()[None, None, :, :]


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    T = x.shape[2]
    xf = x.float()
    c, s = cos[:, :, :T, :].to(xf.device), sin[:, :, :T, :].to(xf.device)
    x1, x2 = xf[..., ::2], xf[..., 1::2]
    return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).flatten(-2).to(x.dtype)


class TBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.norm1 = RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.norm2 = RMSNorm(dim)
        self.ff = SwiGLU(dim)

    def forward(self, x: torch.Tensor, is_causal: bool, rope: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        B, T, D = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(B, T, 3, self.n_heads, self.head_dim).unbind(2)
        q, k, v = apply_rope(q.transpose(1, 2), *rope), apply_rope(k.transpose(1, 2), *rope), v.transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
        x = x + self.o_proj(y.transpose(1, 2).contiguous().view(B, T, D))
        return x + self.ff(self.norm2(x))


class PoC6Model(nn.Module):
    def __init__(self, cfg: PoC6Config, vocab_size: int, partition: Dict[str, Any]):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(vocab_size, cfg.d_ar)
        nn.init.normal_(self.tok_emb.weight, 0.0, 0.02)
        self.emb_to_core = nn.Linear(cfg.d_ar, cfg.d_core, bias=False)
        self.mask_vec = nn.Parameter(torch.randn(1, 1, cfg.d_core) * 0.02)
        self.sc_proj = nn.Linear(cfg.d_core, cfg.d_core, bias=False)

        c_cos, c_sin = build_rope(cfg.seq_len, cfg.d_core // cfg.n_core_heads)
        a_cos, a_sin = build_rope(cfg.seq_len, cfg.d_assess // cfg.n_assess_heads)
        r_cos, r_sin = build_rope(cfg.seq_len, cfg.d_ar // cfg.n_ar_heads)
        self.register_buffer("c_cos", c_cos, persistent=False)
        self.register_buffer("c_sin", c_sin, persistent=False)
        self.register_buffer("a_cos", a_cos, persistent=False)
        self.register_buffer("a_sin", a_sin, persistent=False)
        self.register_buffer("r_cos", r_cos, persistent=False)
        self.register_buffer("r_sin", r_sin, persistent=False)

        self.core_blocks = nn.ModuleList([TBlock(cfg.d_core, cfg.n_core_heads) for _ in range(cfg.n_core_layers)])
        self.core_norm = RMSNorm(cfg.d_core)
        self.core_to_lm = nn.Linear(cfg.d_core, cfg.d_ar, bias=False)

        self.assess_in = nn.Linear(cfg.d_core, cfg.d_assess, bias=False)
        self.assess_blocks = nn.ModuleList([TBlock(cfg.d_assess, cfg.n_assess_heads) for _ in range(cfg.n_assess_layers)])
        self.assess_norm = RMSNorm(cfg.d_assess)
        self.assess_head = nn.Linear(cfg.d_assess, 1)

        # Leak-free Core -> AR bridge (summary vector + broadcast gate)
        self.ar_cond_proj = nn.Linear(cfg.d_core, cfg.d_ar, bias=False)
        self.ar_cond_gate = nn.Parameter(torch.tensor(0.5))
        self.ar_blocks = nn.ModuleList([TBlock(cfg.d_ar, cfg.n_ar_heads) for _ in range(cfg.n_ar_layers)])
        self.ar_norm = RMSNorm(cfg.d_ar)

        self.lm_head = PoCC2FHead(
            W_init=self.tok_emb.weight.detach().clone(),
            partition=partition,
            scale=cfg.logit_scale,
            mode=cfg.head_mode,
            tied_tok_emb=self.tok_emb if cfg.tied_emb else None,
        )

    def run_core(self, x_in: torch.Tensor, prev_draft: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = x_in if prev_draft is None else (x_in + self.sc_proj(prev_draft))
        rope = (self.c_cos, self.c_sin)
        for blk in self.core_blocks:
            h = blk(h, is_causal=False, rope=rope)
        return self.core_norm(h)

    def run_assess(self, core_out: torch.Tensor) -> torch.Tensor:
        a = self.assess_in(core_out)
        rope = (self.a_cos, self.a_sin)
        for blk in self.assess_blocks:
            a = blk(a, is_causal=False, rope=rope)
        return self.assess_head(self.assess_norm(a)).squeeze(-1)

    def run_ar(self, x_ids: torch.Tensor, cond_suffix: Optional[torch.Tensor] = None, split: int = 0) -> torch.Tensor:
        h = self.tok_emb(x_ids)
        if cond_suffix is not None and split > 0:
            # Broadcast causal prefix summary ONLY to positions >= split (ZERO future leak!)
            c_vec = self.ar_cond_gate * self.ar_cond_proj(cond_suffix).unsqueeze(1)
            mask = torch.zeros(1, x_ids.shape[1], 1, device=h.device, dtype=h.dtype)
            mask[:, split:, :] = 1.0
            h = h + mask * c_vec
        rope = (self.r_cos, self.r_sin)
        for blk in self.ar_blocks:
            h = blk(h, is_causal=True, rope=rope)
        return F.normalize(self.ar_norm(h).float(), dim=-1).to(h.dtype)

    def forward_step(self, batch: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        B, Tp1 = batch.shape
        T = Tp1 - 1
        x_ids, y_ids = batch[:, :T], batch[:, 1:]
        device = batch.device
        x_clean = self.emb_to_core(self.tok_emb(x_ids))

        # --- ARCH-2: mask policy ---
        if self.cfg.mask_policy == "prefix_suffix":
            u = float(torch.rand(1).item())
            if u < 0.40:
                # Conditional generation: clean prefix | masked suffix
                p_len = int(torch.randint(T // 4, (3 * T) // 5, (1,)).item())
                mask_in = torch.zeros(B, T, dtype=torch.bool, device=device)
                mask_in[:, p_len:] = True
            else:
                r = float(torch.empty(1).uniform_(0.15, 0.70).item())
                mask_in = torch.rand(B, T, device=device) < r
                if not mask_in.any(dim=1).all():
                    mask_in[~mask_in.any(dim=1), 0] = True
        else:
            u = float(torch.rand(1).item())
            if u < 0.10:
                mask_in = torch.ones(B, T, dtype=torch.bool, device=device)
            elif u < 0.30:
                r = float(torch.empty(1).uniform_(0.50, 0.85).item())
                mask_in = torch.rand(B, T, device=device) < r
            else:
                r = float(torch.empty(1).uniform_(0.15, 0.50).item())
                mask_in = torch.rand(B, T, device=device) < r
            if not mask_in.any(dim=1).all():
                mask_in[~mask_in.any(dim=1), 0] = True

        x_masked = torch.where(mask_in.unsqueeze(-1), self.mask_vec.to(x_clean.dtype), x_clean)
        use_sc = float(torch.rand(1).item()) < 0.50
        if use_sc:
            with torch.no_grad():
                mu_prev = self.run_core(x_masked, prev_draft=None)
        else:
            mu_prev = None
        core_out = self.run_core(x_masked, prev_draft=mu_prev)

        diff_t = torch.where(mask_in, x_ids, torch.full_like(x_ids, -100))
        diff_h = F.normalize(self.core_to_lm(core_out).float(), dim=-1).to(core_out.dtype)
        loss_diff, diff_st = self.lm_head.forward_loss(
            diff_h, diff_t, return_s1_errors=(self.cfg.assess_target == "core_error")
        )

        # --- ARCH-3: CanvasAssessor target ---
        assess_logits = self.run_assess(core_out.detach())
        if self.cfg.assess_target == "core_error":
            # Score ONLY masked slots: predict whether Core's draft stage1 top-1 is WRONG
            err_target = diff_st["is_wrong"].float()
            loss_assess_raw = F.binary_cross_entropy_with_logits(assess_logits, err_target, reduction="none")
            denom = mask_in.float().sum().clamp_min(1.0)
            loss_assess = (loss_assess_raw * mask_in.float()).sum() / denom
        else:
            loss_assess = F.binary_cross_entropy_with_logits(assess_logits, mask_in.float())

        # --- ARCH-1: Core -> AR bridge (strictly leak-free!) ---
        if self.cfg.core_to_ar == "prefix_split":
            split = int(torch.randint(T // 4, (3 * T) // 4, (1,)).item())
            # Core sees ONLY x_ids[:, :split] -> zero future leakage to positions >= split!
            prefix_core = self.run_core(x_clean[:, :split], prev_draft=None)
            # Attention-free mean pool over the clean prefix representation
            cond_vec = prefix_core.mean(dim=1)
            ar_h = self.run_ar(x_ids, cond_suffix=cond_vec, split=split)
        else:
            ar_h = self.run_ar(x_ids, cond_suffix=None, split=0)

        loss_ar, ar_st = self.lm_head.forward_loss(ar_h, y_ids)
        total = self.cfg.w_diff * loss_diff + self.cfg.w_ar * loss_ar + self.cfg.w_assess * loss_assess
        return total, {
            "loss_diff": loss_diff.detach(),
            "loss_ar": loss_ar.detach(),
            "loss_assess": loss_assess.detach(),
            "ar_s1_acc": ar_st["s1_acc"].detach(),
            "diff_s1_acc": diff_st["s1_acc"].detach(),
        }


# ============================================================================
# 4. Evaluation (metrics mapped 1:1 to acceptance criteria in plan_d_concept.md)
# ============================================================================

def _auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_true == 1
    neg = y_true == 0
    n_pos, n_neg = int(pos.sum()), int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1, dtype=np.float64)
    sum_pos = float(ranks[pos].sum())
    return (sum_pos - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)


@torch.no_grad()
def evaluate_model(
    model: PoC6Model,
    val_arrays: Dict[str, np.ndarray],
    device: torch.device,
    seq_len: int,
    n_batches_per_lang: int = 4,
    batch_size: int = 16,
) -> Dict[str, Any]:
    model.eval()
    T = seq_len
    res: Dict[str, Any] = {"langs": {}}
    err_y_all: List[np.ndarray] = []
    err_s_all: List[np.ndarray] = []
    remask_hits: List[float] = []
    abl_deltas: List[float] = []
    sc_gains: List[float] = []
    prefix_losses: List[float] = []
    prefix_accs: List[float] = []
    full_losses: List[float] = []
    m30_losses: List[float] = []
    m30_accs: List[float] = []
    ar_losses: List[float] = []
    ar_accs: List[float] = []

    for lang, arr in val_arrays.items():
        l_ar_list, l_ar_acc, l_m30, l_m30_acc, l_pref, l_pref_acc, l_full = [], [], [], [], [], [], []
        l_abl, l_sc = [], []
        for bi in range(n_batches_per_lang):
            start = bi * batch_size * (T + 1)
            seqs = np.stack([arr[start + i * (T + 1) : start + (i + 1) * (T + 1)].astype(np.int64) for i in range(batch_size)])
            bt = torch.from_numpy(seqs).to(device)
            x_ids, y_ids = bt[:, :T], bt[:, 1:]
            x_clean = model.emb_to_core(model.tok_emb(x_ids))

            # 1. Leak-free AR (with vs without Core prefix cond on suffix >= split)
            split = T // 2
            y_suf = torch.full_like(y_ids, -100)
            y_suf[:, split:] = y_ids[:, split:]
            ar_zero = model.run_ar(x_ids, cond_suffix=None, split=0)
            l_zero_all, st_zero_all = model.lm_head.forward_loss(ar_zero, y_ids)
            l_zero_suf, _ = model.lm_head.forward_loss(ar_zero, y_suf)

            if model.cfg.core_to_ar == "prefix_split":
                p_core = model.run_core(x_clean[:, :split], prev_draft=None)
                c_vec = p_core.mean(dim=1)
                ar_true = model.run_ar(x_ids, cond_suffix=c_vec, split=split)
                l_true_suf, st_true_suf = model.lm_head.forward_loss(ar_true, y_suf)
                l_true_all, st_true_all = model.lm_head.forward_loss(ar_true, y_ids)
                l_abl.append(float((l_zero_suf - l_true_suf).item()))
                l_ar_list.append(float(l_true_all.item()))
                l_ar_acc.append(float(st_true_all["s1_acc"].item()))
            else:
                l_abl.append(0.0)
                l_ar_list.append(float(l_zero_all.item()))
                l_ar_acc.append(float(st_zero_all["s1_acc"].item()))

            # 2. Random 30% mask diffusion + self-conditioning gain + error assessor AUROC
            g = torch.Generator(device=device).manual_seed(1000 + bi)
            m30 = torch.rand((batch_size, T), generator=g, device=device) < 0.30
            m30[:, 0] = m30[:, 0] | (~m30.any(dim=1))
            xm30 = torch.where(m30.unsqueeze(-1), model.mask_vec.to(x_clean.dtype), x_clean)
            c0 = model.run_core(xm30, prev_draft=None)
            c1 = model.run_core(xm30, prev_draft=c0)
            t30 = torch.where(m30, x_ids, torch.full_like(x_ids, -100))
            q0 = F.normalize(model.core_to_lm(c0).float(), dim=-1)
            q1 = F.normalize(model.core_to_lm(c1).float(), dim=-1)
            l0, _ = model.lm_head.forward_loss(q0, t30)
            l1, st1 = model.lm_head.forward_loss(q1, t30, return_s1_errors=True)
            l_m30.append(float(l1.item()))
            l_m30_acc.append(float(st1["s1_acc"].item()))
            l_sc.append(float((l0 - l1).item()))

            # Assessor AUROC predicting ACTUAL stage1 errors on masked positions
            a_logits = model.run_assess(c1)
            m_np = m30.cpu().numpy()
            y_err = st1["is_wrong"].cpu().numpy()[m_np].astype(np.int32)
            s_err = a_logits.float().cpu().numpy()[m_np]
            err_y_all.append(y_err)
            err_s_all.append(s_err)
            # Top-20% highest risk masked slots -> precision of picking actual errors
            for b in range(batch_size):
                mb = m_np[b]
                if mb.sum() >= 5:
                    ye = st1["is_wrong"][b].cpu().numpy()[mb].astype(np.int32)
                    se = a_logits[b].float().cpu().numpy()[mb]
                    k_top = max(1, int(0.20 * len(se)))
                    idx = np.argsort(-se)[:k_top]
                    remask_hits.append(float(ye[idx].mean()))

            # 3. Conditional `[clean prefix | masked suffix]` (50/50 split)
            mp = torch.zeros((batch_size, T), dtype=torch.bool, device=device)
            mp[:, split:] = True
            xmp = torch.where(mp.unsqueeze(-1), model.mask_vec.to(x_clean.dtype), x_clean)
            cp0 = model.run_core(xmp, prev_draft=None)
            cp1 = model.run_core(xmp, prev_draft=cp0)
            tp = torch.where(mp, x_ids, torch.full_like(x_ids, -100))
            qp1 = F.normalize(model.core_to_lm(cp1).float(), dim=-1)
            lp1, stp = model.lm_head.forward_loss(qp1, tp)
            l_pref.append(float(lp1.item()))
            l_pref_acc.append(float(stp["s1_acc"].item()))

            # 4. Unconditional full mask 1.00 (control)
            mf = torch.ones((batch_size, T), dtype=torch.bool, device=device)
            xmf = model.mask_vec.expand(batch_size, T, -1).to(x_clean.dtype)
            cf0 = model.run_core(xmf, prev_draft=None)
            qcf = F.normalize(model.core_to_lm(cf0).float(), dim=-1)
            lf, _ = model.lm_head.forward_loss(qcf, x_ids)
            l_full.append(float(lf.item()))

        res["langs"][lang] = {
            "ar_nll": round(float(np.mean(l_ar_list)), 4),
            "ar_ppl": round(float(np.exp(min(20, np.mean(l_ar_list)))), 1),
            "ar_s1_acc": round(float(np.mean(l_ar_acc)), 4),
            "diff_m30_nll": round(float(np.mean(l_m30)), 4),
            "diff_m30_s1_acc": round(float(np.mean(l_m30_acc)), 4),
            "diff_prefix_nll": round(float(np.mean(l_pref)), 4),
            "diff_prefix_s1_acc": round(float(np.mean(l_pref_acc)), 4),
            "diff_full_nll": round(float(np.mean(l_full)), 4),
            "ar_ablation_delta": round(float(np.mean(l_abl)), 4),
            "sc_gain_m30": round(float(np.mean(l_sc)), 4),
        }
        ar_losses.append(float(np.mean(l_ar_list)))
        ar_accs.append(float(np.mean(l_ar_acc)))
        m30_losses.append(float(np.mean(l_m30)))
        m30_accs.append(float(np.mean(l_m30_acc)))
        prefix_losses.append(float(np.mean(l_pref)))
        prefix_accs.append(float(np.mean(l_pref_acc)))
        full_losses.append(float(np.mean(l_full)))
        abl_deltas.append(float(np.mean(l_abl)))
        sc_gains.append(float(np.mean(l_sc)))

    # Head & embedding geometry health
    head = model.lm_head
    Wh_n = F.normalize(head._get_head_w().float(), dim=-1)
    E_n = F.normalize(model.tok_emb.weight[head.head_ids].float(), dim=-1)
    ew_cos = float((Wh_n * E_n).sum(dim=-1).mean().item())
    wh_norm = float(head._get_head_w().float().norm(dim=-1).mean().item())
    wt_norm = float(head.W_tail_csr.float().norm(dim=-1).mean().item())

    y_all = np.concatenate(err_y_all)
    s_all = np.concatenate(err_s_all)
    res["summary"] = {
        "ar_nll": round(float(np.mean(ar_losses)), 4),
        "ar_s1_acc": round(float(np.mean(ar_accs)), 4),
        "diff_m30_nll": round(float(np.mean(m30_losses)), 4),
        "diff_m30_s1_acc": round(float(np.mean(m30_accs)), 4),
        "diff_prefix_nll": round(float(np.mean(prefix_losses)), 4),
        "diff_prefix_s1_acc": round(float(np.mean(prefix_accs)), 4),
        "diff_full_nll": round(float(np.mean(full_losses)), 4),
        "ar_ablation_delta": round(float(np.mean(abl_deltas)), 4),
        "sc_gain_m30": round(float(np.mean(sc_gains)), 4),
        "assess_error_auroc": round(_auroc(y_all, s_all), 4),
        "assess_error_rate": round(float(y_all.mean()), 4),
        "remask_top20_precision": round(float(np.mean(remask_hits)), 4) if remask_hits else 0.0,
        "tok_emb_whead_cos": round(ew_cos, 4),
        "w_head_norm_mean": round(wh_norm, 4),
        "w_tail_norm_mean": round(wt_norm, 4),
    }
    return res


def train_and_eval_variant(
    cfg: PoC6Config,
    meta: Dict[str, Any],
    partition: Dict[str, Any],
    steps: int,
    batch_size: int,
    lr: float,
    seed: int,
    device: torch.device,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    vocab_size = int(meta["vocab_size"])
    model = PoC6Model(cfg, vocab_size=vocab_size, partition=partition).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)

    train_arrays = {
        lang: np.memmap(info["train_path"], dtype="<u4", mode="r")
        for lang, info in meta["langs"].items()
    }
    val_arrays = {
        lang: np.memmap(info["val_path"], dtype="<u4", mode="r")
        for lang, info in meta["langs"].items()
    }
    langs = list(train_arrays.keys())
    T = cfg.seq_len
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))
    rng = np.random.default_rng(seed)

    t0 = time.perf_counter()
    model.train()
    last_losses: Dict[str, float] = {}
    warmup = max(20, steps // 10)

    for step in range(1, steps + 1):
        if step <= warmup:
            lrm = step / float(warmup)
        else:
            prog = (step - warmup) / float(max(1, steps - warmup))
            lrm = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr * lrm

        # Sample balanced EN/RU/CS batch (same deterministic rng per variant)
        seqs = []
        for i in range(batch_size):
            lang = langs[i % len(langs)]
            arr = train_arrays[lang]
            pos = int(rng.integers(0, len(arr) - T - 1))
            seqs.append(arr[pos : pos + T + 1].astype(np.int64))
        bt = torch.from_numpy(np.stack(seqs, axis=0)).to(device)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
            loss, st = model.forward_step(bt)
        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        if step % 100 == 0:
            model.lm_head.sync_ema(decay=0.90)

        if step % max(1, steps // 4) == 0 or step == steps:
            last_losses = {k: round(float(v.item()), 4) for k, v in st.items()}
            print(
                f"  [{cfg.name}] step={step:4d}/{steps} lr={lr*lrm:.2e} "
                f"ar={last_losses['loss_ar']:.3f} diff={last_losses['loss_diff']:.3f} "
                f"assess={last_losses['loss_assess']:.4f} ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )

    eval_res = evaluate_model(model, val_arrays, device=device, seq_len=T)
    elapsed = round(time.perf_counter() - t0, 1)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  => [{cfg.name}] DONE in {elapsed}s | params={n_params:,} | summary={eval_res['summary']}", flush=True)
    return {
        "config": asdict(cfg),
        "params": int(n_params),
        "elapsed_s": elapsed,
        "last_train": last_losses,
        "eval": eval_res,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tokenizer", type=str, default="/content/tokenizer.json")
    p.add_argument("--cache-dir", type=str, default="/content/poc6_cache")
    p.add_argument("--out-json", type=str, default="/content/exp_plan_d_poc6_results.json")
    p.add_argument("--steps", type=int, default=800)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--variants", type=str, default="", help="Comma-separated subset of variant names")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[PoC-D6] device={device} steps={args.steps} batch={args.batch_size}", flush=True)

    meta = prepare_cached_data(Path(args.tokenizer), Path(args.cache_dir))
    freq = np.load(meta["freq_path"])
    rng = np.random.default_rng(args.seed)
    W_init = rng.normal(0.0, 0.02, size=(meta["vocab_size"], 256)).astype(np.float32)
    partition = build_compact_partition(W_init, freq, n_head_req=3000, k_init=3000, m_max=24, seed=args.seed)

    variants = [
        PoC6Config(name="B0_baseline"),
        PoC6Config(name="B1_prefix_diff", mask_policy="prefix_suffix"),
        PoC6Config(name="B2_core_to_ar", core_to_ar="prefix_split"),
        PoC6Config(name="B3_error_assessor", assess_target="core_error"),
        PoC6Config(name="B4_head_fixed", head_mode="fixed"),
        PoC6Config(
            name="B5_full_fix",
            mask_policy="prefix_suffix",
            core_to_ar="prefix_split",
            assess_target="core_error",
            head_mode="fixed",
        ),
        PoC6Config(
            name="B6_full_fix_tied",
            mask_policy="prefix_suffix",
            core_to_ar="prefix_split",
            assess_target="core_error",
            head_mode="fixed",
            tied_emb=True,
        ),
    ]
    if args.variants.strip():
        allow = {s.strip() for s in args.variants.split(",") if s.strip()}
        variants = [v for v in variants if v.name in allow]

    results: Dict[str, Any] = {
        "meta": {"device": str(device), "steps": args.steps, "batch_size": args.batch_size, "lr": args.lr, "seed": args.seed},
        "variants": {},
    }
    for v in variants:
        print(f"\n=== Running {v.name} ===", flush=True)
        results["variants"][v.name] = train_and_eval_variant(
            v, meta=meta, partition=partition, steps=args.steps,
            batch_size=args.batch_size, lr=args.lr, seed=args.seed, device=device,
        )
        Path(args.out_json).write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Compact comparison table
    print("\n================ PoC-D6 SUMMARY ================", flush=True)
    header = (
        f"{'Variant':<18} {'ar_nll':>7} {'m30':>7} {'pref':>7} {'full':>7} "
        f"{'ablΔ':>7} {'scΔ':>7} {'errAUC':>7} {'rem@20':>7} {'cosEW':>6} {'|Wh|':>6} {'|Wt|':>6}"
    )
    print(header, flush=True)
    for name, r in results["variants"].items():
        s = r["eval"]["summary"]
        print(
            f"{name:<18} {s['ar_nll']:7.3f} {s['diff_m30_nll']:7.3f} {s['diff_prefix_nll']:7.3f} "
            f"{s['diff_full_nll']:7.3f} {s['ar_ablation_delta']:+7.3f} {s['sc_gain_m30']:+7.3f} "
            f"{s['assess_error_auroc']:7.3f} {s['remask_top20_precision']:7.3f} "
            f"{s['tok_emb_whead_cos']:6.3f} {s['w_head_norm_mean']:6.3f} {s['w_tail_norm_mean']:6.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
