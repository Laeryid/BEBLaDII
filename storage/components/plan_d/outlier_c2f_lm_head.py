"""Canonical Plan D Adaptive + C2F lm_head (PoC-D5c / D5d).

Design invariants:
- Cluster-First + Head-Extract (H_req most frequent tokens stay in stage 1).
- Outlier-Reclustered Spherical K-Means (K_init, M_max, tau_cos, rounds).
- Singletons remaining after Head-Extract are promoted into Head.
- Cluster centroids use l2mean_rem (L2-normalized mean of tail tokens in cluster).
- Training loss: differentiable Adaptive Softmax CE (exact sum of
  log P(stage1_target) + log P(token | cluster) for tail targets).
- Inference: cluster-only top-M + direct raw_logit (h @ W_t) vs logits_h
  (also supports prob_exact for A/B audits).
- Supports saving/loading partition metadata independently of weights so Stage 0
  can freeze the partition once for TPU / 2xT4 / Colab T4 runs.
"""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def spherical_kmeans_np(X: np.ndarray, k: int, niter: int = 10, seed: int = 42) -> np.ndarray:
    """Fast pure-PyTorch spherical k-means returning contiguous int32 labels in [0, k-1]."""
    N, _ = X.shape
    if N == 0:
        return np.zeros((0,), dtype=np.int32)
    k = max(1, min(int(k), N))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Xt = torch.from_numpy(X.astype(np.float32, copy=False)).to(device)
    Xt = F.normalize(Xt, dim=-1)
    g = torch.Generator(device=device).manual_seed(int(seed))
    perm = torch.randperm(N, generator=g, device=device)[:k]
    C = Xt[perm].clone()
    labels = torch.zeros(N, dtype=torch.long, device=device)

    chunk = 8192 if N > 8192 else N
    for _ in range(int(niter)):
        for s in range(0, N, chunk):
            e = min(N, s + chunk)
            sims = Xt[s:e] @ C.T
            labels[s:e] = sims.argmax(dim=-1)
        C_new = torch.zeros_like(C)
        C_new.index_add_(0, labels, Xt)
        norms = C_new.norm(dim=-1, keepdim=True)
        empty = norms.squeeze(-1) < 1e-6
        if empty.any():
            n_empty = int(empty.sum().item())
            repl = torch.randint(0, N, (n_empty,), generator=g, device=device)
            C_new[empty] = Xt[repl]
            norms = C_new.norm(dim=-1, keepdim=True)
        C = C_new / norms.clamp_min(1e-6)
    return labels.cpu().numpy().astype(np.int32)


def outlier_recluster_np(
    X: np.ndarray,
    k_init: int,
    m_max: int = 24,
    tau_cos: float = 0.45,
    rounds: int = 2,
    seed: int = 42,
) -> np.ndarray:
    """PoC-D5c winning algorithm: Outlier-Reclustered Spherical K-Means."""
    X_n = X.astype(np.float32, copy=True)
    X_n /= np.maximum(np.linalg.norm(X_n, axis=-1, keepdims=True), 1e-8)
    labels = spherical_kmeans_np(X_n, k=k_init, niter=10, seed=seed)
    if labels.size == 0:
        return labels
    next_cid = int(labels.max()) + 1

    for r in range(int(rounds)):
        uniq = np.unique(labels)
        outlier_idx_list: List[np.ndarray] = []
        for cid in uniq:
            idx = np.where(labels == cid)[0]
            if len(idx) <= 1:
                continue
            pts = X_n[idx]
            cent = pts.mean(axis=0)
            cent /= max(float(np.linalg.norm(cent)), 1e-8)
            cos = pts @ cent
            bad = np.where(cos < tau_cos)[0]
            good = np.where(cos >= tau_cos)[0]
            if len(good) > m_max:
                order_g = good[np.argsort(cos[good])]
                eject_g = order_g[: len(good) - m_max]
                bad = np.concatenate([bad, eject_g]) if len(bad) else eject_g
            if len(bad) > 0:
                outlier_idx_list.append(idx[bad])

        if not outlier_idx_list:
            break
        out_idx = np.concatenate(outlier_idx_list)
        if len(out_idx) < 2:
            break
        k_out = max(1, int(math.ceil(len(out_idx) / max(2, m_max // 2))))
        sub_lbl = spherical_kmeans_np(
            X_n[out_idx], k=k_out, niter=8, seed=seed + 100 * (r + 1)
        )
        labels[out_idx] = sub_lbl + next_cid
        next_cid = int(labels.max()) + 1

    _, inv = np.unique(labels, return_inverse=True)
    return inv.astype(np.int32)


def build_outlier_c2f_partition(
    W_vocab: Union[torch.Tensor, np.ndarray],
    token_freq: np.ndarray,
    n_head_req: int,
    k_init: int,
    m_max: int = 24,
    tau_cos: float = 0.45,
    rounds: int = 2,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute a reusable Cluster-First + Outlier-Reclustered K-Means partition.

    Returns a pure-NumPy dictionary suitable for saving with ``np.savez`` / ``torch.save``.
    """
    if isinstance(W_vocab, torch.Tensor):
        W_np = W_vocab.detach().float().cpu().numpy()
    else:
        W_np = np.asarray(W_vocab, dtype=np.float32)

    V, D = W_np.shape
    freq = np.asarray(token_freq, dtype=np.float64)
    if freq.shape[0] != V:
        raise ValueError(f"token_freq length {freq.shape[0]} != vocab_size {V}")

    t0 = time.perf_counter()
    raw_lbl = outlier_recluster_np(
        W_np, k_init=k_init, m_max=m_max, tau_cos=tau_cos, rounds=rounds, seed=seed
    )
    build_sec = float(time.perf_counter() - t0)

    # Cluster-First, Head-Extract
    order = np.argsort(-freq, kind="stable")
    head_set = np.zeros(V, dtype=np.bool_)
    head_set[order[: min(int(n_head_req), V)]] = True

    n_orig = int(raw_lbl.max()) + 1 if raw_lbl.size else 0
    rem_mask = ~head_set
    rem_counts = np.bincount(raw_lbl[rem_mask], minlength=n_orig) if n_orig else np.zeros(0, dtype=np.int64)

    # Promote singletons into head (exact PoC-D5b/c rule)
    singleton_c = rem_counts == 1
    promoted = 0
    if singleton_c.any():
        promote = rem_mask & singleton_c[raw_lbl]
        promoted = int(promote.sum())
        head_set[promote] = True
        rem_mask = ~head_set
        rem_counts = np.bincount(raw_lbl[rem_mask], minlength=n_orig)

    keep_c = np.where(rem_counts >= 2)[0]
    old_to_new = np.full(n_orig, -1, dtype=np.int32)
    old_to_new[keep_c] = np.arange(len(keep_c), dtype=np.int32)

    head_ids = np.where(head_set)[0].astype(np.int64)
    tail_ids = np.where(rem_mask)[0].astype(np.int64)
    tail_cid = old_to_new[raw_lbl[tail_ids]]

    H = int(len(head_ids))
    K = int(len(keep_c))

    sort_idx = np.argsort(tail_cid, kind="stable")
    tail_ids_csr = tail_ids[sort_idx].astype(np.int64)
    tail_cid_csr = tail_cid[sort_idx].astype(np.int32)
    c_sizes = np.bincount(tail_cid_csr, minlength=K).astype(np.int32) if K > 0 else np.zeros((0,), dtype=np.int32)
    c_offsets = np.zeros(K + 1, dtype=np.int64)
    if K > 0:
        c_offsets[1:] = np.cumsum(c_sizes)

    # Compute l2mean_rem centroids and intra-cluster cosine diagnostics
    W_norm = W_np / np.maximum(np.linalg.norm(W_np, axis=-1, keepdims=True), 1e-8)
    C_init = np.zeros((K, D), dtype=np.float32)
    cos_all: List[np.ndarray] = []
    for c in range(K):
        s, e = int(c_offsets[c]), int(c_offsets[c + 1])
        pts = W_norm[tail_ids_csr[s:e]]
        cent = pts.mean(axis=0)
        cent /= max(float(np.linalg.norm(cent)), 1e-8)
        C_init[c] = cent
        cos_all.append(pts @ cent)

    if cos_all:
        cat_cos = np.concatenate(cos_all)
        min_cos_val = float(cat_cos.min())
        p10_cos_val = float(np.percentile(cat_cos, 10))
        p50_cos_val = float(np.percentile(cat_cos, 50))
    else:
        min_cos_val = p10_cos_val = p50_cos_val = 1.0

    # Lookup tables for O(1) training target routing
    vocab_to_stage1 = np.full(V, -1, dtype=np.int64)
    vocab_to_cluster = np.full(V, -1, dtype=np.int64)
    vocab_to_tail_pos = np.full(V, -1, dtype=np.int64)
    vocab_to_stage1[head_ids] = np.arange(H, dtype=np.int64)
    if K > 0:
        vocab_to_stage1[tail_ids_csr] = H + tail_cid_csr.astype(np.int64)
        vocab_to_cluster[tail_ids_csr] = tail_cid_csr.astype(np.int64)
        # Position within cluster [0, c_size - 1]
        in_cluster_pos = np.arange(len(tail_ids_csr), dtype=np.int64) - c_offsets[tail_cid_csr]
        vocab_to_tail_pos[tail_ids_csr] = in_cluster_pos

    geom = {
        "V": int(V),
        "D": int(D),
        "H_req": int(n_head_req),
        "H_eff": H,
        "K_init": int(k_init),
        "K_eff": K,
        "M_max": int(m_max),
        "tau_cos": float(tau_cos),
        "rounds": int(rounds),
        "stage1_size": H + K,
        "promoted_singletons": promoted,
        "mean_sz": round(float(c_sizes.mean()), 2) if K > 0 else 0.0,
        "p95_sz": round(float(np.percentile(c_sizes, 95)), 1) if K > 0 else 0.0,
        "max_sz": int(c_sizes.max()) if K > 0 else 0,
        "min_cos": round(min_cos_val, 3),
        "p10_cos": round(p10_cos_val, 3),
        "p50_cos": round(p50_cos_val, 3),
        "build_sec": round(build_sec, 2),
    }

    return {
        "head_ids": head_ids,
        "tail_ids_csr": tail_ids_csr,
        "tail_cid_csr": tail_cid_csr,
        "c_offsets": c_offsets,
        "c_sizes": c_sizes,
        "C_init": C_init,
        "vocab_to_stage1": vocab_to_stage1,
        "vocab_to_cluster": vocab_to_cluster,
        "vocab_to_tail_pos": vocab_to_tail_pos,
        "geom": geom,
    }


def save_partition(partition: Dict[str, Any], path: Union[str, Path]) -> Path:
    """Save partition artifact via torch.save (CPU numpy + geom dict)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(partition, str(p))
    return p


def load_partition(path: Union[str, Path]) -> Dict[str, Any]:
    """Load partition artifact saved by ``save_partition``."""
    return torch.load(str(path), map_location="cpu", weights_only=False)


class OutlierC2FLMHead(nn.Module):
    """Canonical Plan D Adaptive + C2F lm_head.

    Supports both:
    - Frozen-buffer evaluation mode (compatible with PoC-D5c/d & e2e v1-v3).
    - Trainable Adaptive Softmax mode (`trainable=True`) with exact
      `forward_loss(hidden, targets)` for Variant B pretraining (TPU / DDP / T4).
    """

    def __init__(
        self,
        W_vocab: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        scale: float = 1.0,
        token_freq: Optional[np.ndarray] = None,
        n_head_req: int = 10000,
        k_init: int = 18000,
        m_max: int = 24,
        tau_cos: float = 0.45,
        rounds: int = 2,
        seed: int = 42,
        partition: Optional[Dict[str, Any]] = None,
        trainable: bool = False,
        label_smoothing: float = 0.0,
    ):
        super().__init__()
        V, D = W_vocab.shape
        self.vocab_size = int(V)
        self.d_model = int(D)
        self.scale = float(scale)
        self.trainable = bool(trainable)
        self.label_smoothing = float(label_smoothing)

        if partition is None:
            if token_freq is None:
                token_freq = np.ones(V, dtype=np.float64)
            partition = build_outlier_c2f_partition(
                W_vocab=W_vocab,
                token_freq=token_freq,
                n_head_req=n_head_req,
                k_init=k_init,
                m_max=m_max,
                tau_cos=tau_cos,
                rounds=rounds,
                seed=seed,
            )

        head_ids = partition["head_ids"]
        tail_ids_csr = partition["tail_ids_csr"]
        tail_cid_csr = partition["tail_cid_csr"]
        c_offsets = partition["c_offsets"]
        c_sizes = partition["c_sizes"]
        C_init = partition["C_init"]
        vocab_to_stage1 = partition["vocab_to_stage1"]
        vocab_to_cluster = partition["vocab_to_cluster"]
        vocab_to_tail_pos = partition["vocab_to_tail_pos"]

        self.n_head = int(len(head_ids))
        self.n_clusters = int(len(c_sizes))
        self.stage1_size = self.n_head + self.n_clusters
        self.promoted_singletons = int(partition["geom"].get("promoted_singletons", 0))
        self.build_sec = float(partition["geom"].get("build_sec", 0.0))
        self.max_cluster_size = int(c_sizes.max()) if self.n_clusters > 0 else 0
        self.geom = dict(partition["geom"])

        W_np = W_vocab.detach().float().cpu().numpy()
        b_np = (
            bias.detach().float().cpu().numpy()
            if bias is not None
            else np.zeros(V, dtype=np.float32)
        )

        W_head_t = torch.from_numpy(W_np[head_ids].astype(np.float32))
        b_head_t = torch.from_numpy(b_np[head_ids].astype(np.float32))
        W_tail_t = torch.from_numpy(W_np[tail_ids_csr].astype(np.float32))
        b_tail_t = torch.from_numpy(b_np[tail_ids_csr].astype(np.float32))

        if C_init.shape[1] == D:
            C_t = torch.from_numpy(C_init.astype(np.float32))
        else:
            # Partition was clustered in an external embedding space; recompute
            # l2mean_rem centroids in the model's actual hidden dim D.
            W_norm = W_np / np.maximum(np.linalg.norm(W_np, axis=-1, keepdims=True), 1e-8)
            C_recomp = np.zeros((self.n_clusters, D), dtype=np.float32)
            for c in range(self.n_clusters):
                s, e = int(c_offsets[c]), int(c_offsets[c + 1])
                if e > s:
                    cent = W_norm[tail_ids_csr[s:e]].mean(axis=0)
                    cent /= max(float(np.linalg.norm(cent)), 1e-8)
                    C_recomp[c] = cent
            C_t = torch.from_numpy(C_recomp)
        c_bias_np = np.zeros(self.n_clusters, dtype=np.float32)
        for c in range(self.n_clusters):
            s, e = int(c_offsets[c]), int(c_offsets[c + 1])
            if e > s:
                c_bias_np[c] = float(b_np[tail_ids_csr[s:e]].mean())
        b_cluster_t = torch.from_numpy(c_bias_np)

        if self.trainable:
            self.W_head = nn.Parameter(W_head_t)
            self.b_head = nn.Parameter(b_head_t)
            self.W_tail_csr = nn.Parameter(W_tail_t)
            self.b_tail_csr = nn.Parameter(b_tail_t)
            self.C_weight = nn.Parameter(C_t)
            self.b_cluster = nn.Parameter(b_cluster_t)
        else:
            self.register_buffer("W_head", W_head_t)
            self.register_buffer("b_head", b_head_t)
            self.register_buffer("W_tail_csr", W_tail_t)
            self.register_buffer("b_tail_csr", b_tail_t)
            self.register_buffer("C_weight", C_t)
            self.register_buffer("b_cluster", b_cluster_t)

        # Static routing buffers (always non-trainable)
        self.register_buffer("head_ids", torch.from_numpy(head_ids.astype(np.int64)))
        self.register_buffer("tail_ids_csr", torch.from_numpy(tail_ids_csr.astype(np.int64)))
        self.register_buffer("tail_cid_csr", torch.from_numpy(tail_cid_csr.astype(np.int32)))
        self.register_buffer("vocab_to_stage1", torch.from_numpy(vocab_to_stage1.astype(np.int64)))
        self.register_buffer("vocab_to_cluster", torch.from_numpy(vocab_to_cluster.astype(np.int64)))
        self.register_buffer("vocab_to_tail_pos", torch.from_numpy(vocab_to_tail_pos.astype(np.int64)))

        # Padded cluster lookup tables for vectorized XLA/CUDA stage-2 training loss
        if self.n_clusters > 0 and self.max_cluster_size > 0:
            tail_len = len(tail_ids_csr)
            pad_idx = np.full((self.n_clusters, self.max_cluster_size), 0, dtype=np.int64)
            pad_mask = np.zeros((self.n_clusters, self.max_cluster_size), dtype=np.bool_)
            for c in range(self.n_clusters):
                s, e = int(c_offsets[c]), int(c_offsets[c + 1])
                sz = e - s
                if sz > 0:
                    pad_idx[c, :sz] = np.arange(s, e, dtype=np.int64)
                    pad_mask[c, :sz] = True
            self.register_buffer("cluster_pad_csr_idx", torch.from_numpy(pad_idx))
            self.register_buffer("cluster_pad_mask", torch.from_numpy(pad_mask))
            self._tail_len = tail_len
        else:
            self.register_buffer("cluster_pad_csr_idx", torch.zeros((0, 0), dtype=torch.long))
            self.register_buffer("cluster_pad_mask", torch.zeros((0, 0), dtype=torch.bool))
            self._tail_len = 0

        self.c_offsets = c_offsets
        self.c_sizes = c_sizes
        self.head_ids_np = head_ids
        self.tail_ids_csr_np = tail_ids_csr

    @torch.no_grad()
    def sync_cluster_centroids_ema(self, decay: float = 0.90, return_tensor: bool = False):
        """Pull `C_weight` toward the current L2-normalized mean of `W_tail_csr`
        so cluster routing never drifts away from learned tail embeddings.

        Returns mean intra-cluster cosine after update (float or scalar tensor).
        """
        if self.n_clusters == 0 or self._tail_len == 0:
            return torch.tensor(1.0, device=self.W_head.device) if return_tensor else 1.0
        W_n = F.normalize(self.W_tail_csr.float(), dim=-1)
        cid = self.tail_cid_csr.long()
        sums = torch.zeros_like(self.C_weight, dtype=torch.float32)
        sums.index_add_(0, cid, W_n)
        target_C = F.normalize(sums, dim=-1)
        old_C = F.normalize(self.C_weight.float(), dim=-1)
        new_C = F.normalize(decay * old_C + (1.0 - decay) * target_C, dim=-1)
        self.C_weight.data.copy_(new_C.to(self.C_weight.dtype))
        cos_t = (W_n * new_C[cid]).sum(dim=-1).mean()
        return cos_t.detach() if return_tensor else float(cos_t.item())

    def forward_loss(
        self,
        hidden: torch.Tensor,      # (..., D)
        targets: torch.Tensor,     # (...) token IDs in [0, V-1] or ignore_index
        ignore_index: int = -100,
        return_s1_errors: bool = False,
        static_shapes: bool = False,
        s1_chunk_size: int = 0,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Differentiable Adaptive Softmax CE loss (XLA-friendly, vectorized).

        When `static_shapes=True`, avoids all data-dependent boolean indexing
        (`h[valid]`, `h[is_tail]`, `.any()`) so PyTorch/XLA compiles strictly
        ONE constant HLO graph regardless of valid/tail token counts.

        Returns:
            loss: scalar mean loss over valid tokens
            stats: dict with `loss_stage1`, `loss_stage2`, `tail_frac` (detached),
                and optional `s1_is_wrong` boolean tensor matching `targets.shape`
                when `return_s1_errors=True` (PoC-D6 `B3_error_assessor`).
        """
        D = hidden.shape[-1]
        orig_shape = targets.shape
        h_flat = hidden.reshape(-1, D)
        t_flat = targets.reshape(-1)
        valid = t_flat != ignore_index

        if static_shapes:
            valid_f = valid.float()
            n_valid = valid_f.sum().clamp_min(1.0)
            t_safe = torch.where(valid, t_flat, torch.zeros_like(t_flat)).long()
            t_s1 = self.vocab_to_stage1[t_safe]

            if s1_chunk_size > 0 and h_flat.shape[0] > s1_chunk_size:
                loss_s1_parts = []
                err_parts = []
                N_tot = h_flat.shape[0]
                for s in range(0, N_tot, s1_chunk_size):
                    e = min(N_tot, s + s1_chunk_size)
                    hc = h_flat[s:e]
                    tc = t_s1[s:e]
                    lh = self.scale * F.linear(hc, self.W_head.to(hc.dtype), self.b_head.to(hc.dtype))
                    if self.n_clusters > 0:
                        lc = self.scale * F.linear(hc, self.C_weight.to(hc.dtype), self.b_cluster.to(hc.dtype))
                        l1 = torch.cat([lh, lc], dim=-1)
                    else:
                        l1 = lh
                    ce_c = F.cross_entropy(
                        l1.float(), tc, label_smoothing=self.label_smoothing, reduction="none"
                    )
                    loss_s1_parts.append(ce_c)
                    if return_s1_errors:
                        err_parts.append(l1.detach().argmax(dim=-1) != tc)
                loss_s1_tok = torch.cat(loss_s1_parts, dim=0)
                s1_wrong_all = torch.cat(err_parts, dim=0) if return_s1_errors else None
            else:
                lh = self.scale * F.linear(h_flat, self.W_head.to(h_flat.dtype), self.b_head.to(h_flat.dtype))
                if self.n_clusters > 0:
                    lc = self.scale * F.linear(h_flat, self.C_weight.to(h_flat.dtype), self.b_cluster.to(h_flat.dtype))
                    logits_s1 = torch.cat([lh, lc], dim=-1)
                else:
                    logits_s1 = lh
                loss_s1_tok = F.cross_entropy(
                    logits_s1.float(), t_s1, label_smoothing=self.label_smoothing, reduction="none"
                )
                s1_wrong_all = (logits_s1.detach().argmax(dim=-1) != t_s1) if return_s1_errors else None

            loss_s1 = (loss_s1_tok * valid_f).sum() / n_valid
            s1_is_wrong_out: Optional[torch.Tensor] = None
            if return_s1_errors and s1_wrong_all is not None:
                s1_is_wrong_out = (s1_wrong_all & valid).reshape(orig_shape)

            if self.n_clusters == 0:
                zero = loss_s1.detach() * 0.0
                out = {"loss_stage1": loss_s1.detach(), "loss_stage2": zero, "tail_frac": zero}
                if s1_is_wrong_out is not None:
                    out["s1_is_wrong"] = s1_is_wrong_out
                return loss_s1, out

            t_cid = self.vocab_to_cluster[t_safe]
            is_tail = valid & (t_cid >= 0)
            is_tail_f = is_tail.float()
            n_tail = is_tail_f.sum().clamp_min(1.0)
            tail_frac = is_tail_f.sum() / n_valid

            cid_safe = torch.where(is_tail, t_cid, torch.zeros_like(t_cid))
            pos_raw = self.vocab_to_tail_pos[t_safe]
            pos_safe = torch.where(is_tail, pos_raw, torch.zeros_like(pos_raw))

            csr_idx = self.cluster_pad_csr_idx[cid_safe]
            pad_mask = self.cluster_pad_mask[cid_safe]
            W_cand = self.W_tail_csr[csr_idx].to(h_flat.dtype)
            b_cand = self.b_tail_csr[csr_idx].float()
            logits_t = self.scale * torch.einsum("nd,nmd->nm", h_flat, W_cand).float() + b_cand
            logits_t = logits_t.masked_fill(~pad_mask, -1e9)
            loss_s2_tok = F.cross_entropy(logits_t, pos_safe, reduction="none")
            loss_s2_sum = (loss_s2_tok * is_tail_f).sum()
            loss_s2 = loss_s2_sum / n_valid
            total = loss_s1 + loss_s2

            out = {
                "loss_stage1": loss_s1.detach(),
                "loss_stage2": (loss_s2_sum / n_tail).detach(),
                "tail_frac": tail_frac.detach(),
            }
            if s1_is_wrong_out is not None:
                out["s1_is_wrong"] = s1_is_wrong_out
            return total, out

        if not valid.any():
            zero = h_flat.sum() * 0.0
            out: Dict[str, torch.Tensor] = {
                "loss_stage1": zero.detach(),
                "loss_stage2": zero.detach(),
                "tail_frac": zero.detach(),
            }
            if return_s1_errors:
                out["s1_is_wrong"] = torch.zeros(
                    orig_shape, dtype=torch.bool, device=hidden.device
                )
            return zero, out

        h_v = h_flat[valid]
        t_v = t_flat[valid].long()

        # Stage 1: head tokens + cluster centroids
        logits_h = self.scale * F.linear(h_v, self.W_head, self.b_head)
        if self.n_clusters > 0:
            logits_c = self.scale * F.linear(h_v, self.C_weight, self.b_cluster)
            logits_s1 = torch.cat([logits_h, logits_c], dim=-1)
        else:
            logits_s1 = logits_h

        t_s1 = self.vocab_to_stage1[t_v]
        loss_s1 = F.cross_entropy(
            logits_s1, t_s1, label_smoothing=self.label_smoothing, reduction="mean"
        )

        s1_is_wrong_out: Optional[torch.Tensor] = None
        if return_s1_errors:
            s1_wrong_v = logits_s1.detach().argmax(dim=-1) != t_s1
            err_flat = torch.zeros_like(t_flat, dtype=torch.bool)
            err_flat[valid] = s1_wrong_v
            s1_is_wrong_out = err_flat.reshape(orig_shape)

        if self.n_clusters == 0:
            zero = loss_s1.detach() * 0.0
            out = {
                "loss_stage1": loss_s1.detach(),
                "loss_stage2": zero,
                "tail_frac": zero,
            }
            if s1_is_wrong_out is not None:
                out["s1_is_wrong"] = s1_is_wrong_out
            return loss_s1, out

        # Stage 2: exact intra-cluster CE only on tail tokens (vectorized padded gather)
        t_cid = self.vocab_to_cluster[t_v]
        is_tail = t_cid >= 0
        tail_frac = is_tail.float().mean()
        if not is_tail.any():
            zero = loss_s1.detach() * 0.0
            out = {
                "loss_stage1": loss_s1.detach(),
                "loss_stage2": zero,
                "tail_frac": tail_frac.detach(),
            }
            if s1_is_wrong_out is not None:
                out["s1_is_wrong"] = s1_is_wrong_out
            return loss_s1, out

        h_tail = h_v[is_tail]                        # (Nt, D)
        cid_tail = t_cid[is_tail]                    # (Nt,)
        pos_tail = self.vocab_to_tail_pos[t_v[is_tail]]  # (Nt,) in [0, M_max-1]

        csr_idx = self.cluster_pad_csr_idx[cid_tail] # (Nt, M_max)
        pad_mask = self.cluster_pad_mask[cid_tail]   # (Nt, M_max) bool
        W_cand = self.W_tail_csr[csr_idx]            # (Nt, M_max, D)
        b_cand = self.b_tail_csr[csr_idx]            # (Nt, M_max)
        logits_t = self.scale * torch.einsum("nd,nmd->nm", h_tail, W_cand) + b_cand
        logits_t = logits_t.masked_fill(~pad_mask, -1e4 if logits_t.dtype == torch.float16 else -1e9)

        loss_s2_sum = F.cross_entropy(logits_t, pos_tail, reduction="sum")
        n_valid = float(t_v.shape[0])
        loss_s2 = loss_s2_sum / n_valid
        total = loss_s1 + loss_s2

        out = {
            "loss_stage1": loss_s1.detach(),
            "loss_stage2": (loss_s2_sum / is_tail.sum().clamp_min(1).float()).detach(),
            "tail_frac": tail_frac.detach(),
        }
        if s1_is_wrong_out is not None:
            out["s1_is_wrong"] = s1_is_wrong_out
        return total, out

    @torch.no_grad()
    def topk_tokens(
        self,
        p: torch.Tensor,
        top_m: int = 50,
        mode: str = "raw_logit",
        k_out: int = 5,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (top_scores, top_vocab_ids) of shape (N, k_out)."""
        N = p.shape[0]
        p_f = p.float()
        logits_h = self.scale * F.linear(p_f, self.W_head.float(), self.b_head.float())
        if self.n_clusters == 0:
            vals, idx = torch.topk(logits_h, k=min(k_out, self.n_head), dim=-1)
            return vals, self.head_ids[idx]

        logits_c = self.scale * F.linear(p_f, self.C_weight.float(), self.b_cluster.float())
        M = min(top_m, self.n_clusters)
        top_c_vals, top_c_idx = torch.topk(logits_c, k=M, dim=-1)

        if mode == "prob_exact":
            lse_all = torch.logsumexp(torch.cat([logits_h, logits_c], dim=-1), dim=-1)
            h_scores_all = logits_h - lse_all.unsqueeze(-1)
        else:
            h_scores_all = logits_h

        kh = min(k_out, self.n_head)
        best_h_val, best_h_pos = torch.topk(h_scores_all, k=kh, dim=-1)
        best_h_tok = self.head_ids[best_h_pos]

        top_c_np = top_c_idx.cpu().numpy()
        out_scores = torch.empty((N, k_out), dtype=torch.float32, device=p.device)
        out_toks = torch.empty((N, k_out), dtype=torch.long, device=p.device)

        W_tail_f = self.W_tail_csr.float()
        b_tail_f = self.b_tail_csr.float()
        for i in range(N):
            cids = top_c_np[i]
            idx_chunks = [
                np.arange(self.c_offsets[c], self.c_offsets[c + 1], dtype=np.int64)
                for c in cids
            ]
            csr_pos = torch.from_numpy(np.concatenate(idx_chunks)).to(p.device)
            t_logits = (
                self.scale * (p_f[i : i + 1] @ W_tail_f[csr_pos].T).squeeze(0)
                + b_tail_f[csr_pos]
            )
            if mode == "prob_exact":
                log_pc = top_c_vals[i] - lse_all[i]
                cur = 0
                t_scores = torch.empty_like(t_logits)
                for j, c in enumerate(cids):
                    sz = int(self.c_sizes[c])
                    seg = t_logits[cur : cur + sz]
                    t_scores[cur : cur + sz] = log_pc[j] + seg - torch.logsumexp(seg, dim=0)
                    cur += sz
            else:
                t_scores = t_logits

            t_toks = self.tail_ids_csr[csr_pos]
            comb_s = torch.cat([best_h_val[i], t_scores], dim=0)
            comb_t = torch.cat([best_h_tok[i], t_toks], dim=0)
            k_eff = min(k_out, comb_s.shape[0])
            vs, pos = torch.topk(comb_s, k=k_eff, dim=0)
            out_scores[i, :k_eff] = vs
            out_toks[i, :k_eff] = comb_t[pos]

        return out_scores, out_toks
