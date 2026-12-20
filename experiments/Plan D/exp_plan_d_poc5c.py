"""Plan D Laboratory PoC-5c: Adaptive Tail Clustering for lm_head (Phase 1 + Phase 2).

Addresses the exact bottleneck identified in PoC-D5b / plan_d_concept.md §9.2:
  - Fixed spherical k-means (K=20K) creates giant "dump" clusters (up to ~2,195 tokens),
    diluting L2-mean centroids and limiting rare-tail cHit@3 to 16.9%.

Phase 1 (no training, geometry only on Qwen3-0.6B embeddings, Cluster-First H=10K + script):
  Sweeps:
    * baseline: spherical k-means (K=20K)
    * Adaptive Bisecting K-Means (M_max x tau, p10_cos / min_cos)
    * Leader / Greedy Radius Cover (M_max x tau, freq/norm order)
    * Outlier-Reclustered K-Means (K_init x tau x M_max)
    * Size-Capped Balanced Spherical K-Means (K x M_max)
  Reports H_eff, K_eff, stage1_size (H_eff + K_eff), promoted_singletons,
  mean/p95/p99/max cluster size, min/p05/p10/p50/mean cos(e, c_rem).

Phase 2 (single shared PoC-D5b cache: 1.2M train / 40K val, strictly disjoint, kb36 val-only):
  Automatically selects:
    * baseline kmeans_K20000_script (l2mean_rem, l2mean_orig, normw_rem, l2mean_rem_disp)
    * best adaptive configs (up to 2 per family) meeting stage1_size <= max_stage1_size
  Evaluates dNLL, top-1/top-5 (r1/r3/r5), cHit@1/@3/@5, rare10k/rare24k Rec@5,
  tail_hit r1/r3/r5, stage1 INT8 MB, and T4 FP16 lm_head latency (ms/token).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import exp_plan_d_poc5 as base  # noqa: E402


# ---------------------------------------------------------------------------
# Extended partition dataclass with full geometry diagnostics
# ---------------------------------------------------------------------------
@dataclass
class AdaptivePartition:
    name: str
    family: str
    params: Dict[str, Any]
    use_script: bool
    head_ids: np.ndarray
    tail_ids: np.ndarray
    tail_cluster: np.ndarray
    token_to_stage1: np.ndarray
    token_to_tail_pos: np.ndarray
    cluster_offsets: np.ndarray
    tail_order_by_cluster: np.ndarray
    cluster_sizes: np.ndarray
    c_init_rem: np.ndarray
    c_init_orig: np.ndarray
    c_init_normw_rem: np.ndarray
    cluster_mean_cos: np.ndarray
    n_head: int
    n_clusters: int
    promoted_singletons: int
    build_sec: float
    geom: Dict[str, float]


def finalize_cluster_first_partition(
    name: str,
    family: str,
    params: Dict[str, Any],
    raw_all_lbl: np.ndarray,
    lm_weight_np: np.ndarray,
    emb_norm: np.ndarray,
    emb_norms: np.ndarray,
    train_freq: np.ndarray,
    n_head_req: int,
    use_script: bool,
    build_sec: float,
) -> AdaptivePartition:
    """Apply Cluster-First, Head-Extract and compute complete cluster geometry stats."""
    V, d = emb_norm.shape
    order = np.argsort(-train_freq, kind="stable")
    head_set = np.zeros(V, dtype=np.bool_)
    head_set[order[:n_head_req]] = True

    uniq_all, inv_all = np.unique(raw_all_lbl, return_inverse=True)
    n_orig_c = len(uniq_all)
    rem_mask = ~head_set
    rem_counts = np.bincount(inv_all[rem_mask], minlength=n_orig_c)

    # Collapse singleton remaining tokens into head (exact same rule as PoC-D5b)
    singleton_c = rem_counts == 1
    promoted = 0
    if singleton_c.any():
        promote = rem_mask & singleton_c[inv_all]
        promoted = int(promote.sum())
        head_set[promote] = True
        rem_mask = ~head_set
        rem_counts = np.bincount(inv_all[rem_mask], minlength=n_orig_c)

    keep_c_mask = rem_counts >= 2
    old_to_new = np.full(n_orig_c, -1, dtype=np.int32)
    keep_old_ids = np.where(keep_c_mask)[0]
    old_to_new[keep_old_ids] = np.arange(len(keep_old_ids), dtype=np.int32)

    K = len(keep_old_ids)
    head_ids = np.where(head_set)[0].astype(np.int64)
    tail_ids = np.where(rem_mask)[0].astype(np.int64)
    tail_cluster = old_to_new[inv_all[tail_ids]]
    H = len(head_ids)
    T = len(tail_ids)

    # 1) c_init_orig (includes extracted head anchors)
    orig_counts = np.bincount(inv_all, minlength=n_orig_c)
    sums_orig = np.zeros((n_orig_c, d), dtype=np.float32)
    np.add.at(sums_orig, inv_all, emb_norm)
    c_init_orig = sums_orig[keep_old_ids] / np.maximum(orig_counts[keep_old_ids, None], 1.0)
    c_init_orig /= np.maximum(np.linalg.norm(c_init_orig, axis=1, keepdims=True), 1e-8)

    # 2) c_init_rem (remaining tail members only)
    c_init_rem = np.zeros((K, d), dtype=np.float32)
    np.add.at(c_init_rem, tail_cluster, emb_norm[tail_ids])
    c_sizes = np.bincount(tail_cluster, minlength=K).astype(np.int32)
    c_init_rem /= np.maximum(np.linalg.norm(c_init_rem, axis=1, keepdims=True), 1e-8)

    # 3) c_init_normw_rem (weighted by raw embedding L2 norm ||W_i||)
    c_init_normw_rem = np.zeros((K, d), dtype=np.float32)
    np.add.at(c_init_normw_rem, tail_cluster, lm_weight_np[tail_ids])
    c_init_normw_rem /= np.maximum(np.linalg.norm(c_init_normw_rem, axis=1, keepdims=True), 1e-8)

    # Compute exact cosine(e_i, c_rem[cluster_i]) for all tail tokens
    tail_cos = np.sum(emb_norm[tail_ids] * c_init_rem[tail_cluster], axis=1)
    c_mean_cos = np.zeros(K, dtype=np.float32)
    np.add.at(c_mean_cos, tail_cluster, tail_cos)
    c_mean_cos /= np.maximum(c_sizes.astype(np.float32), 1.0)

    # CSR grouping
    sort_ord = np.argsort(tail_cluster, kind="stable")
    sorted_c = tail_cluster[sort_ord]
    offsets = np.zeros(K + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(np.bincount(sorted_c, minlength=K))

    token_to_stage1 = np.empty(V, dtype=np.int32)
    token_to_stage1[head_ids] = np.arange(H, dtype=np.int32)
    token_to_stage1[tail_ids] = H + tail_cluster

    token_to_tail_pos = np.full(V, -1, dtype=np.int32)
    token_to_tail_pos[tail_ids] = np.arange(T, dtype=np.int32)

    geom = {
        "n_head_eff": float(H),
        "n_clusters": float(K),
        "stage1_size": float(H + K),
        "tail_tokens": float(T),
        "promoted_singletons": float(promoted),
        "mean_sz": float(c_sizes.mean()) if K else 0.0,
        "p50_sz": float(np.percentile(c_sizes, 50)) if K else 0.0,
        "p95_sz": float(np.percentile(c_sizes, 95)) if K else 0.0,
        "p99_sz": float(np.percentile(c_sizes, 99)) if K else 0.0,
        "max_sz": float(c_sizes.max()) if K else 0.0,
        "min_cos": float(tail_cos.min()) if T else 0.0,
        "p05_cos": float(np.percentile(tail_cos, 5)) if T else 0.0,
        "p10_cos": float(np.percentile(tail_cos, 10)) if T else 0.0,
        "p50_cos": float(np.percentile(tail_cos, 50)) if T else 0.0,
        "mean_cos": float(tail_cos.mean()) if T else 0.0,
        "giant_gt64": float((c_sizes > 64).sum()) if K else 0.0,
        "giant_gt256": float((c_sizes > 256).sum()) if K else 0.0,
        "stage1_mb_int8": float((H + K) * d + K * 4) / (1024 ** 2),
    }
    print(
        f"  [Geom] {name:42s} | H={H:6,d} K={K:6,d} S1={H+K:6,d} (sing={promoted:5,d}) | "
        f"sz mean/p99/max={geom['mean_sz']:4.1f}/{geom['p99_sz']:4.0f}/{geom['max_sz']:4.0f} | "
        f"cos min/p10/p50={geom['min_cos']:+.2f}/{geom['p10_cos']:+.2f}/{geom['p50_cos']:+.2f} | "
        f"{build_sec:.1f}s",
        flush=True,
    )
    return AdaptivePartition(
        name=name,
        family=family,
        params=params,
        use_script=use_script,
        head_ids=head_ids,
        tail_ids=tail_ids,
        tail_cluster=tail_cluster,
        token_to_stage1=token_to_stage1,
        token_to_tail_pos=token_to_tail_pos,
        cluster_offsets=offsets,
        tail_order_by_cluster=sort_ord.astype(np.int32),
        cluster_sizes=c_sizes,
        c_init_rem=c_init_rem,
        c_init_orig=c_init_orig,
        c_init_normw_rem=c_init_normw_rem,
        cluster_mean_cos=c_mean_cos,
        n_head=H,
        n_clusters=K,
        promoted_singletons=promoted,
        build_sec=build_sec,
        geom=geom,
    )


# ---------------------------------------------------------------------------
# Algorithm 1: Adaptive Bisecting Spherical K-Means
# ---------------------------------------------------------------------------
def _two_means_split(X_sub: np.ndarray, niter: int = 6) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic furthest-pair spherical 2-means split on [m, d] unit vectors."""
    m = X_sub.shape[0]
    if m <= 2:
        return np.array([0], dtype=np.int64), np.array([1], dtype=np.int64)
    c0 = X_sub.mean(axis=0)
    n0 = float(np.linalg.norm(c0))
    if n0 < 1e-8:
        c0 = X_sub[0]
    else:
        c0 = c0 / n0
    s0 = X_sub @ c0
    i1 = int(np.argmin(s0))
    a = X_sub[i1]
    i2 = int(np.argmin(X_sub @ a))
    b = X_sub[i2]
    if i1 == i2:
        half = m // 2
        return np.arange(half, dtype=np.int64), np.arange(half, m, dtype=np.int64)

    mask = np.zeros(m, dtype=np.bool_)
    for _ in range(niter):
        sa = X_sub @ a
        sb = X_sub @ b
        new_mask = sa >= sb
        if new_mask.all() or (~new_mask).all():
            half = m // 2
            order = np.argsort(sa - sb)
            return order[:half], order[half:]
        if np.array_equal(new_mask, mask):
            break
        mask = new_mask
        va = X_sub[mask].mean(axis=0)
        vb = X_sub[~mask].mean(axis=0)
        a = va / max(float(np.linalg.norm(va)), 1e-8)
        b = vb / max(float(np.linalg.norm(vb)), 1e-8)

    left = np.where(mask)[0]
    right = np.where(~mask)[0]
    if len(left) == 0 or len(right) == 0:
        half = m // 2
        return np.arange(half, dtype=np.int64), np.arange(half, m, dtype=np.int64)
    return left, right


def _bisect_group(
    X: np.ndarray,
    indices: np.ndarray,
    max_size: int,
    tau: float,
    cos_mode: str = "p10",  # "p10" | "min"
    max_clusters: int = 60000,
    min_split_n: int = 2,
) -> np.ndarray:
    """Recursively bisect clusters violating |C| > max_size or cos_stat < tau.

    Uses a priority-like queue (largest clusters split first when approaching max_clusters).
    """
    n = len(indices)
    if n == 0:
        return np.empty(0, dtype=np.int32)
    labels = np.zeros(n, dtype=np.int32)
    q: deque[np.ndarray] = deque([np.arange(n, dtype=np.int32)])
    final_clusters: List[np.ndarray] = []

    while q:
        if len(final_clusters) + len(q) >= max_clusters:
            final_clusters.extend(q)
            break
        loc = q.popleft()
        m = len(loc)
        if m <= 1 or m < min_split_n:
            final_clusters.append(loc)
            continue

        Xs = X[indices[loc]]
        c = Xs.mean(axis=0)
        cn = float(np.linalg.norm(c))
        if cn < 1e-8:
            should_split = True
        else:
            c /= cn
            sims = Xs @ c
            if m > max_size:
                should_split = True
            elif cos_mode == "min":
                should_split = float(sims.min()) < tau
            else:
                # p10 checks the 10th percentile so a single outlier doesn't shred the whole cluster
                should_split = float(np.percentile(sims, 10)) < tau if m >= 4 else float(sims.min()) < tau

        if not should_split:
            final_clusters.append(loc)
            continue

        left_i, right_i = _two_means_split(Xs, niter=6)
        q.append(loc[left_i])
        q.append(loc[right_i])

    for cid, loc in enumerate(final_clusters):
        labels[loc] = cid
    return labels


# ---------------------------------------------------------------------------
# Algorithm 2: Leader / Greedy Radius Cover (GPU-accelerated batched pass)
# ---------------------------------------------------------------------------
def _leader_group_gpu(
    X_sub: np.ndarray,
    priority_order: np.ndarray,
    max_size: int,
    tau: float,
    batch_size: int = 128,
    max_k: int = 50000,
) -> np.ndarray:
    """Fast batched Leader clustering with hard cosine threshold tau and size cap max_size."""
    n, d = X_sub.shape
    if n == 0:
        return np.empty(0, dtype=np.int32)
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    dtype = torch.float16 if use_cuda else torch.float32

    ord_idx = priority_order.astype(np.int64)
    X_ord = torch.from_numpy(np.ascontiguousarray(X_sub[ord_idx], dtype=np.float32)).to(device=device, dtype=dtype)
    labels_ord = np.empty(n, dtype=np.int32)

    cap_k = min(max_k, n)
    C_buf = torch.empty((cap_k, d), device=device, dtype=dtype)
    S_buf = torch.zeros((cap_k, d), device=device, dtype=torch.float32)
    sizes_np = np.zeros(cap_k, dtype=np.int32)
    full_mask = torch.zeros(cap_k, device=device, dtype=torch.bool)
    k = 0

    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        xb = X_ord[s:e]  # [B, d]
        B = e - s
        if k > 0:
            sims_old = xb @ C_buf[:k].T  # [B, k]
            if full_mask[:k].any():
                sims_old[:, full_mask[:k]] = -2.0
            best_sim_old, best_cid_old = sims_old.max(dim=1)
            best_sim_old_np = best_sim_old.float().cpu().numpy()
            best_cid_old_np = best_cid_old.cpu().numpy()
        else:
            best_sim_old_np = np.full(B, -2.0, dtype=np.float32)
            best_cid_old_np = np.zeros(B, dtype=np.int64)

        k_start = k
        xb_f = xb.float()
        touched = set()
        for j in range(B):
            bs = float(best_sim_old_np[j])
            bc = int(best_cid_old_np[j])
            if bs < -1.5 or sizes_np[bc] >= max_size:
                bs = -2.0
                bc = -1
            # Also check centroids created inside this batch
            if k > k_start:
                sims_new = (xb[j : j + 1] @ C_buf[k_start:k].T).squeeze(0).float().cpu().numpy()
                for off in range(k - k_start):
                    cid_n = k_start + off
                    if sizes_np[cid_n] < max_size and float(sims_new[off]) > bs:
                        bs = float(sims_new[off])
                        bc = cid_n

            if bc >= 0 and bs >= tau:
                labels_ord[s + j] = bc
                sizes_np[bc] += 1
                S_buf[bc] += xb_f[j]
                touched.add(bc)
                if sizes_np[bc] >= max_size:
                    full_mask[bc] = True
            elif k < cap_k:
                cid = k
                k += 1
                labels_ord[s + j] = cid
                sizes_np[cid] = 1
                S_buf[cid] = xb_f[j]
                C_buf[cid] = xb[j]
                if max_size <= 1:
                    full_mask[cid] = True
            else:
                # Hit cap_k: assign to closest existing cluster regardless of tau/size
                cid = int(best_cid_old_np[j]) if k_start > 0 else 0
                labels_ord[s + j] = cid
                sizes_np[cid] += 1
                S_buf[cid] += xb_f[j]
                touched.add(cid)

        if touched:
            t_idx = torch.tensor(sorted(touched), device=device, dtype=torch.long)
            C_buf[t_idx] = F.normalize(S_buf[t_idx], dim=-1).to(dtype)

    del X_ord, C_buf, S_buf, full_mask
    if use_cuda:
        torch.cuda.empty_cache()

    labels = np.empty(n, dtype=np.int32)
    labels[ord_idx] = labels_ord
    return labels


# ---------------------------------------------------------------------------
# Algorithm 3: Outlier-Reclustered Spherical K-Means
# ---------------------------------------------------------------------------
def _outlier_recluster_group(
    X_sub: np.ndarray,
    target_k: int,
    max_size: int,
    tau: float,
    rounds: int = 2,
    seed: int = 42,
) -> np.ndarray:
    """Run spherical k-means, eject outliers (cos < tau) and excess (> max_size), recluster."""
    n = X_sub.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.int32)
    final_lbl = np.full(n, -1, dtype=np.int32)
    active = np.arange(n, dtype=np.int64)
    next_cid = 0
    k_cur = max(1, min(target_k, n))

    for r in range(rounds):
        m = len(active)
        if m == 0:
            break
        if m <= max_size and r == rounds - 1:
            sub_lbl = _bisect_group(X_sub[active], np.arange(m, dtype=np.int64), max_size=max_size, tau=tau, cos_mode="p10")
            final_lbl[active] = sub_lbl + next_cid
            next_cid += int(sub_lbl.max()) + 1
            active = np.empty(0, dtype=np.int64)
            break

        k_eff = max(1, min(k_cur, m))
        lbl = base._kmeans_labels(X_sub[active], k_eff, seed=seed + r * 31, niter=10)
        uniq_c = np.unique(lbl)
        leftover_list: List[np.ndarray] = []

        for c in uniq_c:
            loc = np.where(lbl == c)[0]
            if len(loc) == 1:
                # Keep singletons as-is (may merge with head later)
                final_lbl[active[loc]] = next_cid
                next_cid += 1
                continue
            Xc = X_sub[active[loc]]
            cent = Xc.mean(axis=0)
            cent /= max(float(np.linalg.norm(cent)), 1e-8)
            sims = Xc @ cent
            good_mask = sims >= tau
            good_loc = loc[good_mask]
            bad_loc = loc[~good_mask]
            if len(good_loc) > max_size:
                ord_g = np.argsort(-sims[good_mask])
                overflow = good_loc[ord_g[max_size:]]
                good_loc = good_loc[ord_g[:max_size]]
                bad_loc = np.concatenate([bad_loc, overflow]) if len(bad_loc) else overflow

            if len(good_loc) > 0:
                final_lbl[active[good_loc]] = next_cid
                next_cid += 1
            if len(bad_loc) > 0:
                leftover_list.append(active[bad_loc])

        if not leftover_list:
            active = np.empty(0, dtype=np.int64)
            break
        active = np.concatenate(leftover_list)
        k_cur = max(1, int(math.ceil(len(active) / max(4.0, max_size * 0.45))))

    if len(active) > 0:
        # Final adaptive bisect pass on leftovers so no giants survive
        sub_lbl = _bisect_group(X_sub, active, max_size=max_size, tau=tau, cos_mode="p10", max_clusters=25000)
        final_lbl[active] = sub_lbl + next_cid
    return final_lbl


# ---------------------------------------------------------------------------
# Algorithm 4: Size-Capped Balanced Spherical K-Means
# ---------------------------------------------------------------------------
def _capped_kmeans_group_gpu(
    X_sub: np.ndarray,
    k: int,
    max_size: int,
    niter: int = 10,
    top_m: int = 8,
    seed: int = 42,
) -> np.ndarray:
    """Spherical k-means with hard cluster capacity |C_k| <= max_size."""
    n, d = X_sub.shape
    min_k_needed = int(math.ceil(n / max(1, max_size)))
    k = max(min_k_needed, min(k, n))
    if k == 1 or n <= k:
        return np.arange(n, dtype=np.int32) % k

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    rng = np.random.default_rng(seed)

    X_t = torch.from_numpy(np.ascontiguousarray(X_sub, dtype=np.float32)).to(device=device, dtype=dtype)
    init_idx = rng.choice(n, size=k, replace=False)
    C = X_t[torch.from_numpy(init_idx).to(device)].clone()
    tm = min(top_m, k)
    n_chunk = 4096 if k <= 10000 else 2048
    labels_np = np.zeros(n, dtype=np.int32)

    for _ in range(niter):
        Ct = C.T
        top_sims = np.empty((n, tm), dtype=np.float16)
        top_idxs = np.empty((n, tm), dtype=np.int32)
        for s in range(0, n, n_chunk):
            e = min(s + n_chunk, n)
            sims = X_t[s:e] @ Ct
            vs, ix = torch.topk(sims, k=tm, dim=1)
            top_sims[s:e] = vs.to(torch.float16).cpu().numpy()
            top_idxs[s:e] = ix.to(torch.int32).cpu().numpy()

        # Assign confident points first so tight cores stay intact
        order = np.argsort(-top_sims[:, 0], kind="stable")
        counts = np.zeros(k, dtype=np.int32)
        labels_np.fill(-1)
        overflow: List[int] = []
        for idx in order:
            placed = False
            row_ix = top_idxs[idx]
            for j in range(tm):
                cid = int(row_ix[j])
                if counts[cid] < max_size:
                    labels_np[idx] = cid
                    counts[cid] += 1
                    placed = True
                    break
            if not placed:
                overflow.append(int(idx))

        if overflow:
            # Place leftovers into the least-full open clusters (fast fallback)
            open_heap = np.where(counts < max_size)[0].tolist()
            ptr = 0
            for idx in overflow:
                while ptr < len(open_heap) and counts[open_heap[ptr]] >= max_size:
                    ptr += 1
                if ptr >= len(open_heap):
                    # Safety fallback (should not occur since k >= ceil(n/max_size))
                    cid = int(top_idxs[idx, 0])
                else:
                    cid = open_heap[ptr]
                labels_np[idx] = cid
                counts[cid] += 1

        idx_t = torch.from_numpy(labels_np).to(device=device, dtype=torch.long)
        new_C = torch.zeros((k, d), dtype=torch.float32, device=device)
        cnt_t = torch.zeros(k, dtype=torch.float32, device=device)
        new_C.index_add_(0, idx_t, X_t.float())
        cnt_t.index_add_(0, idx_t, torch.ones(n, dtype=torch.float32, device=device))
        empty = cnt_t < 1
        if empty.any():
            rand_fill = rng.choice(n, size=int(empty.sum().item()), replace=False)
            new_C[empty] = X_t[torch.from_numpy(rand_fill).to(device)].float()
        C = F.normalize(new_C, dim=-1).to(dtype)

    del X_t, C
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return labels_np


# ---------------------------------------------------------------------------
# Unified script-partitioned dispatcher
# ---------------------------------------------------------------------------
def build_adaptive_partition(
    name: str,
    family: str,
    params: Dict[str, Any],
    lm_weight_np: np.ndarray,
    emb_norm: np.ndarray,
    emb_norms: np.ndarray,
    train_freq: np.ndarray,
    tok_script: np.ndarray,
    n_head_req: int = 10000,
    use_script: bool = True,
    seed: int = 42,
) -> AdaptivePartition:
    t0 = time.time()
    V = emb_norm.shape[0]
    all_idx = np.arange(V, dtype=np.int64)
    labels = np.empty(V, dtype=np.int32)

    if use_script:
        scripts = tok_script[all_idx]
        uniq_s, cnts_s = np.unique(scripts, return_counts=True)
        groups = [(int(s_id), all_idx[scripts == s_id], int(c)) for s_id, c in zip(uniq_s, cnts_s)]
    else:
        groups = [(0, all_idx, V)]

    next_cid = 0
    for s_id, sub_idx, c in groups:
        frac = c / V
        if family == "kmeans":
            sub_k = max(1, min(c, int(round(params["target_k"] * frac))))
            sub_lbl = base._kmeans_labels(emb_norm[sub_idx], sub_k, seed=seed + s_id * 17, niter=12)
        elif family == "bisect":
            sub_max_k = max(4, int(round(params.get("max_clusters", 45000) * frac)))
            sub_lbl = _bisect_group(
                emb_norm, sub_idx,
                max_size=params["max_size"],
                tau=params["tau"],
                cos_mode=params.get("cos_mode", "p10"),
                max_clusters=sub_max_k,
            )
        elif family == "leader":
            sub_max_k = max(4, int(round(params.get("max_clusters", 45000) * frac)))
            # Sort by train_freq desc, then embedding norm desc
            prio = np.lexsort((-emb_norms[sub_idx], -train_freq[sub_idx]))
            sub_lbl = _leader_group_gpu(
                emb_norm[sub_idx], prio,
                max_size=params["max_size"],
                tau=params["tau"],
                batch_size=128,
                max_k=sub_max_k,
            )
        elif family == "outlier_km":
            sub_k = max(1, min(c, int(round(params["target_k"] * frac))))
            sub_lbl = _outlier_recluster_group(
                emb_norm[sub_idx],
                target_k=sub_k,
                max_size=params["max_size"],
                tau=params["tau"],
                rounds=params.get("rounds", 2),
                seed=seed + s_id * 17,
            )
        elif family == "capped_km":
            sub_k = max(1, min(c, int(round(params["target_k"] * frac))))
            sub_lbl = _capped_kmeans_group_gpu(
                emb_norm[sub_idx],
                k=sub_k,
                max_size=params["max_size"],
                niter=10,
                top_m=params.get("top_m", 8),
                seed=seed + s_id * 17,
            )
        else:
            raise ValueError(f"Unknown family: {family}")

        labels[sub_idx] = sub_lbl + next_cid
        next_cid += int(sub_lbl.max()) + 1 if len(sub_lbl) else 0

    return finalize_cluster_first_partition(
        name=name,
        family=family,
        params=params,
        raw_all_lbl=labels,
        lm_weight_np=lm_weight_np,
        emb_norm=emb_norm,
        emb_norms=emb_norms,
        train_freq=train_freq,
        n_head_req=n_head_req,
        use_script=use_script,
        build_sec=time.time() - t0,
    )


# ---------------------------------------------------------------------------
# Training & exact evaluation (compatible with PoC-D5b metrics + extra modes)
# ---------------------------------------------------------------------------
def train_and_eval_adaptive(
    part: AdaptivePartition,
    lm_weight: torch.Tensor,
    rep_mode: str,  # "l2mean_rem" | "l2mean_orig" | "normw_rem" | "l2mean_rem_disp"
    data: Dict[str, Any],
    ref: Dict[str, Any],
    eval_head_mask_10k: np.ndarray,
    eval_head_mask_24k: np.ndarray,
    device: torch.device,
    epochs: int = 3,
    batch_size: int = 2048,
    lr: float = 5e-2,
    seed: int = 42,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    t_start = time.time()
    H = part.n_head
    K = part.n_clusters

    if rep_mode == "l2mean_orig":
        c_init_np = part.c_init_orig
    elif rep_mode == "normw_rem":
        c_init_np = part.c_init_normw_rem
    else:
        c_init_np = part.c_init_rem

    b_init = np.log(np.maximum(part.cluster_sizes.astype(np.float32), 1.0))

    W_head = lm_weight[torch.from_numpy(part.head_ids)].to(device=device, dtype=torch.float32)
    W_tail = lm_weight[torch.from_numpy(part.tail_ids)].to(device=device, dtype=torch.float32)
    C_param = torch.from_numpy(c_init_np).to(device=device, dtype=torch.float32)

    log_scale = nn.Parameter(torch.tensor(math.log(2.0), device=device, dtype=torch.float32))
    b_param = nn.Parameter(torch.from_numpy(b_init).to(device=device, dtype=torch.float32).clone())
    params: List[nn.Parameter] = [log_scale, b_param]

    # Optional per-cluster dispersion / temperature delta (only +K scalars)
    use_disp = rep_mode == "l2mean_rem_disp"
    delta_log_scale: Optional[nn.Parameter] = None
    if use_disp:
        # Mild negative offset for looser clusters (lower mean_cos)
        d_init = (part.cluster_mean_cos - float(part.cluster_mean_cos.mean())) * 0.5
        delta_log_scale = nn.Parameter(torch.from_numpy(d_init.astype(np.float32)).to(device=device))
        params.append(delta_log_scale)

    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)

    h_tr = data["h_train"]
    t_tr_np = data["t_train"].numpy()
    s1_tgt_tr = torch.from_numpy(part.token_to_stage1[t_tr_np])
    N_tr = h_tr.shape[0]
    tail_frac_tr = float((s1_tgt_tr >= H).float().mean().item())

    for ep in range(epochs):
        perm = torch.randperm(N_tr)
        ep_loss = 0.0
        steps = 0
        for s in range(0, N_tr, batch_size):
            idx = perm[s : s + batch_size]
            hb = h_tr[idx].to(device=device, dtype=torch.float32)
            y1 = s1_tgt_tr[idx].to(device=device, dtype=torch.long)

            logits_h = F.linear(hb, W_head)
            base_s = log_scale.exp().clamp(0.1, 100.0)
            if use_disp and delta_log_scale is not None:
                c_scale = (base_s * delta_log_scale.clamp(-1.0, 1.0).exp()).unsqueeze(0)
                logits_c = F.linear(hb, C_param) * c_scale + b_param
                reg = 0.02 * (delta_log_scale ** 2).mean()
            else:
                logits_c = base_s * F.linear(hb, C_param) + b_param
                reg = 0.0
            logits_s1 = torch.cat([logits_h, logits_c], dim=-1)
            loss = F.cross_entropy(logits_s1, y1) + reg

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            ep_loss += float(loss.item())
            steps += 1
        if ep == epochs - 1:
            print(
                f"    [Train] {part.name} | {rep_mode} | tail_tr={tail_frac_tr*100:.1f}% | "
                f"ep {ep+1}/{epochs} s1_loss={ep_loss/max(1,steps):.4f} scale={float(log_scale.exp().item()):.2f}",
                flush=True,
            )

    # Exact eval (R1 / R3 / R5)
    h_va = data["h_val"]
    t_va_np = data["t_val"].numpy()
    l_va = data["l_val"]
    kb36_va = data["kb36_val"]
    is_code = torch.from_numpy(data["tok_is_code"][t_va_np])
    N_va = h_va.shape[0]

    s1_tgt_va = part.token_to_stage1[t_va_np]
    tail_pos_va = part.token_to_tail_pos[t_va_np]
    is_rare_10k = ~eval_head_mask_10k[t_va_np]
    is_rare_24k = ~eval_head_mask_24k[t_va_np]

    exact_nll = torch.empty(N_va, dtype=torch.float32)
    route_top1_hit = torch.zeros(N_va, dtype=torch.bool)
    route_top3_hit = torch.zeros(N_va, dtype=torch.bool)
    route_top5_hit = torch.zeros(N_va, dtype=torch.bool)
    acc1_r1 = torch.zeros(N_va, dtype=torch.bool)
    acc1_r3 = torch.zeros(N_va, dtype=torch.bool)
    acc1_r5 = torch.zeros(N_va, dtype=torch.bool)
    acc5_r3 = torch.zeros(N_va, dtype=torch.bool)
    acc5_r5 = torch.zeros(N_va, dtype=torch.bool)
    match_full_r3 = torch.zeros(N_va, dtype=torch.bool)
    tail_trig_r1 = torch.zeros(N_va, dtype=torch.bool)
    tail_trig_r3 = torch.zeros(N_va, dtype=torch.bool)
    tail_trig_r5 = torch.zeros(N_va, dtype=torch.bool)

    ref_top1 = ref["top1_ids"]
    offsets_np = part.cluster_offsets
    order_np = part.tail_order_by_cluster
    tail_ids_np = part.tail_ids
    head_ids_np = part.head_ids

    with torch.no_grad():
        scale_val = float(log_scale.exp().clamp(0.1, 100.0).item())
        c_scale_eval = (
            (scale_val * delta_log_scale.clamp(-1.0, 1.0).exp()).unsqueeze(0)
            if (use_disp and delta_log_scale is not None)
            else None
        )
        b_eval = b_param.detach()

        chunk = 512
        for s in range(0, N_va, chunk):
            e = min(s + chunk, N_va)
            B = e - s
            hb = h_va[s:e].to(device=device, dtype=torch.float32)
            logits_h = F.linear(hb, W_head)
            if c_scale_eval is not None:
                logits_c = F.linear(hb, C_param) * c_scale_eval + b_eval
            else:
                logits_c = scale_val * F.linear(hb, C_param) + b_eval
            logits_s1 = torch.cat([logits_h, logits_c], dim=-1)
            logp_s1 = F.log_softmax(logits_s1, dim=-1)

            top5_s1 = torch.topk(logp_s1, k=5, dim=-1).indices
            top5_s1_np = top5_s1.cpu().numpy()
            tail_trig_r1[s:e] = (top5_s1[:, 0] >= H).cpu()
            tail_trig_r3[s:e] = (top5_s1[:, :3] >= H).any(dim=1).cpu()
            tail_trig_r5[s:e] = (top5_s1 >= H).any(dim=1).cpu()

            y1_b = torch.from_numpy(s1_tgt_va[s:e]).to(device=device, dtype=torch.long)
            nll_b = -logp_s1.gather(1, y1_b.unsqueeze(1)).squeeze(1)

            tp_b_np = tail_pos_va[s:e]
            tail_indices = np.where(tp_b_np >= 0)[0]
            if len(tail_indices) > 0:
                by_c: Dict[int, List[int]] = {}
                for bi in tail_indices:
                    cid = int(s1_tgt_va[s + bi] - H)
                    by_c.setdefault(cid, []).append(bi)
                for cid, bi_list in by_c.items():
                    off_s = int(offsets_np[cid])
                    off_e = int(offsets_np[cid + 1])
                    mem_np = order_np[off_s:off_e]
                    c_members = torch.from_numpy(mem_np).to(device=device, dtype=torch.long)
                    W_c = W_tail[c_members]
                    bi_t = torch.tensor(bi_list, device=device, dtype=torch.long)
                    lp_c = F.log_softmax(F.linear(hb[bi_t], W_c), dim=-1)
                    pos_map = {int(v): idx for idx, v in enumerate(mem_np)}
                    local_pos = np.array([pos_map[int(v)] for v in tp_b_np[bi_list]], dtype=np.int64)
                    local_t = torch.from_numpy(local_pos).to(device=device, dtype=torch.long)
                    nll_b[bi_t] = nll_b[bi_t] - lp_c.gather(1, local_t.unsqueeze(1)).squeeze(1)
            exact_nll[s:e] = nll_b.cpu()

            top5_head_lp, top5_head_idx = torch.topk(logp_s1[:, :H], k=5, dim=-1)
            top5_head_lp_np = top5_head_lp.cpu().numpy()
            top5_head_tok_np = head_ids_np[top5_head_idx.cpu().numpy()]
            logp_s1_cpu = logp_s1.cpu().numpy()

            needed_c: Dict[int, List[int]] = {}
            for bi in range(B):
                y1_g = int(s1_tgt_va[s + bi])
                if y1_g >= H:
                    if top5_s1_np[bi, 0] == y1_g:
                        route_top1_hit[s + bi] = True
                    if y1_g in top5_s1_np[bi, :3]:
                        route_top3_hit[s + bi] = True
                    if y1_g in top5_s1_np[bi, :5]:
                        route_top5_hit[s + bi] = True
                for rk in range(5):
                    cand = int(top5_s1_np[bi, rk])
                    if cand >= H:
                        needed_c.setdefault(cand - H, []).append(bi)

            row_r1 = [[(float(top5_head_lp_np[bi, r]), int(top5_head_tok_np[bi, r])) for r in range(5)] for bi in range(B)]
            row_r3 = [list(x) for x in row_r1]
            row_r5 = [list(x) for x in row_r1]

            for cid, bi_list in needed_c.items():
                bi_u = sorted(set(bi_list))
                off_s = int(offsets_np[cid])
                off_e = int(offsets_np[cid + 1])
                c_members_np = order_np[off_s:off_e]
                c_members = torch.from_numpy(c_members_np).to(device=device, dtype=torch.long)
                W_c = W_tail[c_members]
                bi_t = torch.tensor(bi_u, device=device, dtype=torch.long)
                lp_c = F.log_softmax(F.linear(hb[bi_t], W_c), dim=-1)
                kc = min(5, lp_c.shape[1])
                tk_lp, tk_i = torch.topk(lp_c, k=kc, dim=-1)
                tk_lp_np = tk_lp.cpu().numpy()
                tk_tok_np = tail_ids_np[c_members_np[tk_i.cpu().numpy()]]
                for row_k, bi in enumerate(bi_u):
                    c_lp = float(logp_s1_cpu[bi, H + cid])
                    cands = [(c_lp + float(tk_lp_np[row_k, r]), int(tk_tok_np[row_k, r])) for r in range(kc)]
                    row_r5[bi].extend(cands)
                    if (H + cid) in top5_s1_np[bi, :3]:
                        row_r3[bi].extend(cands)
                    if int(top5_s1_np[bi, 0]) == (H + cid):
                        row_r1[bi].extend(cands)

            ref_t1_b = ref_top1[s:e].numpy()
            for bi in range(B):
                tg = int(t_va_np[s + bi])
                row_r1[bi].sort(key=lambda x: -x[0])
                acc1_r1[s + bi] = (row_r1[bi][0][1] == tg)
                row_r3[bi].sort(key=lambda x: -x[0])
                acc1_r3[s + bi] = (row_r3[bi][0][1] == tg)
                acc5_r3[s + bi] = any(x[1] == tg for x in row_r3[bi][:5])
                match_full_r3[s + bi] = (row_r3[bi][0][1] == int(ref_t1_b[bi]))
                row_r5[bi].sort(key=lambda x: -x[0])
                acc1_r5[s + bi] = (row_r5[bi][0][1] == tg)
                acc5_r5[s + bi] = any(x[1] == tg for x in row_r5[bi][:5])

    del W_head, W_tail
    if device.type == "cuda":
        torch.cuda.empty_cache()

    ref_nll_all = ref["summary"]["all"]["nll"]
    r10_m = torch.from_numpy(is_rare_10k)
    r24_m = torch.from_numpy(is_rare_24k)
    tail_own = torch.from_numpy(tail_pos_va >= 0)

    slices = {
        "all": torch.ones(N_va, dtype=torch.bool),
        "en": l_va == 0,
        "ru": l_va == 1,
        "cs": l_va == 2,
        "code_url_json": is_code,
        "kb36": kb36_va == 1,
        "rare_tail_10k": r10_m,
        "rare_tail_24k": r24_m,
    }
    res_slices: Dict[str, Any] = {}
    for name, mask in slices.items():
        if mask.any():
            mn = float(exact_nll[mask].mean().item())
            res_slices[name] = {
                "count": int(mask.sum().item()),
                "nll": mn,
                "ppl": float(math.exp(min(mn, 20.0))),
                "top1_r1": float(acc1_r1[mask].float().mean().item()),
                "top1_r3": float(acc1_r3[mask].float().mean().item()),
                "top1_r5": float(acc1_r5[mask].float().mean().item()),
                "top5_r3": float(acc5_r3[mask].float().mean().item()),
                "top5_r5": float(acc5_r5[mask].float().mean().item()),
                "match_full_r3": float(match_full_r3[mask].float().mean().item()),
            }

    r10_ref1 = float(ref["hit1"][r10_m].float().mean().item()) if r10_m.any() else 1e-6
    r10_ref5 = float(ref["hit5"][r10_m].float().mean().item()) if r10_m.any() else 1e-6
    r24_ref1 = float(ref["hit1"][r24_m].float().mean().item()) if r24_m.any() else 1e-6
    r24_ref5 = float(ref["hit5"][r24_m].float().mean().item()) if r24_m.any() else 1e-6

    out = {
        "name": f"{part.name}__{rep_mode}",
        "family": part.family,
        "params": part.params,
        "rep_mode": rep_mode,
        "geom": part.geom,
        "learned_scale": scale_val,
        "delta_nll_all": res_slices["all"]["nll"] - ref_nll_all,
        "tail_hit_r1": float(tail_trig_r1.float().mean().item()),
        "tail_hit_r3": float(tail_trig_r3.float().mean().item()),
        "tail_hit_r5": float(tail_trig_r5.float().mean().item()),
        "c_hit_r1": float(route_top1_hit[tail_own].float().mean().item()) if tail_own.any() else 0.0,
        "c_hit_r3": float(route_top3_hit[tail_own].float().mean().item()) if tail_own.any() else 0.0,
        "c_hit_r5": float(route_top5_hit[tail_own].float().mean().item()) if tail_own.any() else 0.0,
        "c_hit_r1_10k": float(route_top1_hit[r10_m & tail_own].float().mean().item()) if (r10_m & tail_own).any() else 0.0,
        "c_hit_r3_10k": float(route_top3_hit[r10_m & tail_own].float().mean().item()) if (r10_m & tail_own).any() else 0.0,
        "c_hit_r5_10k": float(route_top5_hit[r10_m & tail_own].float().mean().item()) if (r10_m & tail_own).any() else 0.0,
        # Note: tokens promoted to head automatically count as stage1 hits (no cluster routing loss!)
        "eff_r10k_s1_hit1": float(((route_top1_hit & tail_own) | (~tail_own))[r10_m].float().mean().item()) if r10_m.any() else 0.0,
        "eff_r10k_s1_hit3": float(((route_top3_hit & tail_own) | (~tail_own))[r10_m].float().mean().item()) if r10_m.any() else 0.0,
        "rare10k_rec1_r3": res_slices["rare_tail_10k"]["top1_r3"] / max(r10_ref1, 1e-6),
        "rare10k_rec5_r3": res_slices["rare_tail_10k"]["top5_r3"] / max(r10_ref5, 1e-6),
        "rare10k_rec5_r5": res_slices["rare_tail_10k"]["top5_r5"] / max(r10_ref5, 1e-6),
        "rare24k_rec1_r3": res_slices["rare_tail_24k"]["top1_r3"] / max(r24_ref1, 1e-6),
        "rare24k_rec5_r3": res_slices["rare_tail_24k"]["top5_r3"] / max(r24_ref5, 1e-6),
        "rare24k_rec5_r5": res_slices["rare_tail_24k"]["top5_r5"] / max(r24_ref5, 1e-6),
        "stage1_mb_int8": part.geom["stage1_mb_int8"],
        "elapsed_sec": round(time.time() - t_start, 2),
        "slices": res_slices,
    }
    print(
        f"  => {out['name']:52s}: dNLL={out['delta_nll_all']:+.4f} | t1_r3={res_slices['all']['top1_r3']:.4f} | "
        f"cH1/3/5={out['c_hit_r1']*100:4.1f}/{out['c_hit_r3']*100:4.1f}/{out['c_hit_r5']*100:4.1f}% | "
        f"r10Rec5={out['rare10k_rec5_r3']:.3f}(r5:{out['rare10k_rec5_r5']:.3f}) | "
        f"r24Rec5={out['rare24k_rec5_r3']:.3f} | S1={int(part.geom['stage1_size']):,} "
        f"({out['elapsed_sec']}s)",
        flush=True,
    )
    return out


# ---------------------------------------------------------------------------
# Latency micro-benchmark (FP16 batch=1 on GPU)
# ---------------------------------------------------------------------------
@torch.no_grad()
def bench_lm_head_latency(
    V: int,
    d: int,
    configs: Sequence[Tuple[str, int, int, float]],  # (label, stage1_rows, mean_cluster_sz, tail_rate)
    device: torch.device,
    iters: int = 300,
) -> Dict[str, Any]:
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    x = torch.randn(1, d, device=device, dtype=dtype)
    W_full = torch.randn(V, d, device=device, dtype=dtype)

    def _time_fn(fn) -> float:
        for _ in range(30):
            fn()
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        if device.type == "cuda":
            torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000.0 / iters

    full_ms = _time_fn(lambda: F.linear(x, W_full))
    del W_full
    out: Dict[str, Any] = {"full_152k_ms": round(full_ms, 4), "configs": []}
    for label, s1_rows, mean_sz, tail_rate in configs:
        W1 = torch.randn(s1_rows, d, device=device, dtype=dtype)
        W2 = torch.randn(max(4, int(round(mean_sz))), d, device=device, dtype=dtype)
        s1_ms = _time_fn(lambda: F.linear(x, W1))
        s2_ms = _time_fn(lambda: F.linear(x, W2))
        eff_ms = s1_ms + tail_rate * s2_ms
        out["configs"].append({
            "label": label,
            "stage1_rows": s1_rows,
            "mean_sz": mean_sz,
            "s1_ms": round(s1_ms, 4),
            "s2_ms": round(s2_ms, 4),
            "eff_ms": round(eff_ms, 4),
            "speedup": round(full_ms / max(eff_ms, 1e-6), 2),
        })
        del W1, W2
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Plan D PoC-5c: Adaptive Tail Clustering for lm_head")
    p.add_argument("--model", type=str, default="Qwen/Qwen3-0.6B")
    p.add_argument("--train-tokens", type=int, default=1200000)
    p.add_argument("--val-tokens", type=int, default=40000)
    p.add_argument("--train-docs", type=int, default=6500)
    p.add_argument("--val-docs", type=int, default=700)
    p.add_argument("--max-seq-len", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=24)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--head-batch-size", type=int, default=2048)
    p.add_argument("--max-stage1-size", type=int, default=45000, help="Auto-eval threshold for H_eff + K_eff")
    p.add_argument("--geometry-only", action="store_true")
    p.add_argument("--out-json", type=str, default=str(SCRIPT_DIR / "output" / "exp_plan_d_poc5c_results.json"))
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_total = time.time()

    train_items, val_items = base.build_texts(
        train_docs_limit=args.train_docs,
        val_docs_limit=args.val_docs,
        seed=args.seed,
        use_wikipedia=True,
    )
    data = base.extract_hidden_cache(
        model_name=args.model,
        train_items=train_items,
        val_items=val_items,
        train_tok_limit=args.train_tokens,
        val_tok_limit=args.val_tokens,
        max_seq_len=args.max_seq_len,
        batch_size=args.batch_size,
        device=device,
    )

    lm_weight = data["lm_weight"]
    train_freq = data["train_freq"]
    tok_script = data["tok_script"]
    V, d = lm_weight.shape
    uniq_tr = int((train_freq > 0).sum())

    lm_weight_np = lm_weight.numpy().astype(np.float32)
    emb_norms = np.maximum(np.linalg.norm(lm_weight_np, axis=1), 1e-8)
    emb_norm = lm_weight_np / emb_norms[:, None]

    # ------------------------------------------------------------------
    # Streaming Phase 1 + Phase 2 (O(1) RAM: build -> eval -> save -> free)
    # Leader was eliminated in Run 1 (13.7K-32.7K singletons, max_sz 4.7K-6.2K).
    # ------------------------------------------------------------------
    print("\n=== Computing full-softmax reference on val ===", flush=True)
    ref = base.compute_full_softmax_reference(
        lm_weight=lm_weight,
        h_val=data["h_val"],
        t_val=data["t_val"],
        l_val=data["l_val"],
        kb36_val=data["kb36_val"],
        tok_is_code=data["tok_is_code"],
        device=device,
    )

    order_global = np.argsort(-train_freq, kind="stable")
    eval_head_mask_10k = np.zeros(V, dtype=np.bool_)
    eval_head_mask_10k[order_global[:10000]] = True
    eval_head_mask_24k = np.zeros(V, dtype=np.bool_)
    eval_head_mask_24k[order_global[:24000]] = True

    t_va_np = data["t_val"].numpy()
    r10_rate = float((~eval_head_mask_10k[t_va_np]).mean())
    r24_rate = float((~eval_head_mask_24k[t_va_np]).mean())

    plan_specs: List[Tuple[str, str, Dict[str, Any], List[str]]] = [
        ("kmeans_K20k", "kmeans", {"target_k": 20000}, ["l2mean_rem", "l2mean_orig", "normw_rem", "l2mean_rem_disp"]),
        ("bisect_M24_t040_p10", "bisect", {"max_size": 24, "tau": 0.40, "cos_mode": "p10", "max_clusters": 45000}, ["l2mean_rem"]),
        ("bisect_M16_t045_p10", "bisect", {"max_size": 16, "tau": 0.45, "cos_mode": "p10", "max_clusters": 45000}, ["l2mean_rem", "l2mean_rem_disp"]),
        ("bisect_M16_t055_p10", "bisect", {"max_size": 16, "tau": 0.55, "cos_mode": "p10", "max_clusters": 50000}, ["l2mean_rem"]),
        ("outlier_K18k_M24_t045", "outlier_km", {"target_k": 18000, "max_size": 24, "tau": 0.45, "rounds": 2}, ["l2mean_rem"]),
        ("capped_K20k_M16", "capped_km", {"target_k": 20000, "max_size": 16, "top_m": 8}, ["l2mean_rem", "l2mean_rem_disp"]),
        ("capped_K20k_M24", "capped_km", {"target_k": 20000, "max_size": 24, "top_m": 8}, ["l2mean_rem"]),
    ]

    geom_records: List[Dict[str, Any]] = []
    experiments: List[Dict[str, Any]] = []
    bench_candidates: List[Tuple[str, int, int, float]] = []

    def _flush_json(latency_obj: Optional[Dict[str, Any]] = None) -> None:
        best_e = min(experiments, key=lambda x: x["delta_nll_all"]) if experiments else None
        payload = {
            "meta": {
                "model": args.model,
                "vocab_size": V,
                "hidden_dim": d,
                "train_tokens": int(data["h_train"].shape[0]),
                "uniq_train_tokens": uniq_tr,
                "val_tokens": int(data["h_val"].shape[0]),
                "kb36_tokens": int((data["kb36_val"] == 1).sum().item()),
                "val_rare10k_rate": r10_rate,
                "val_rare24k_rate": r24_rate,
                "device": str(device),
                "total_elapsed_sec": round(time.time() - t_total, 2),
            },
            "reference_full": ref["summary"],
            "geometry_sweep": geom_records,
            "experiments": experiments,
            "best_experiment": best_e["name"] if best_e else None,
            "latency_bench": latency_obj,
        }
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== STREAMING PHASE 1 + 2: Build -> Train/Eval -> Save -> Free ===", flush=True)
    for name, family, params, rep_modes in plan_specs:
        part = build_adaptive_partition(
            name=name,
            family=family,
            params=params,
            lm_weight_np=lm_weight_np,
            emb_norm=emb_norm,
            emb_norms=emb_norms,
            train_freq=train_freq,
            tok_script=tok_script,
            n_head_req=10000,
            use_script=True,
            seed=args.seed,
        )
        geom_records.append({
            "name": name,
            "family": family,
            "params": params,
            "build_sec": round(part.build_sec, 2),
            "geom": part.geom,
        })
        bench_candidates.append((name, int(part.geom["stage1_size"]), int(round(part.geom["mean_sz"])), 0.15))

        if not args.geometry_only:
            for rep in rep_modes:
                experiments.append(
                    train_and_eval_adaptive(
                        part, lm_weight, rep, data, ref,
                        eval_head_mask_10k, eval_head_mask_24k,
                        device=device, epochs=args.epochs, batch_size=args.head_batch_size, seed=args.seed,
                    )
                )
        _flush_json()
        del part
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    latency = None
    if not args.geometry_only and experiments:
        best_exp = min(experiments, key=lambda x: x["delta_nll_all"])
        best_base_name = best_exp["name"].split("__")[0]
        bench_map = {c[0]: c for c in bench_candidates}
        bench_cfgs = [bench_map["kmeans_K20k"]]
        if best_base_name != "kmeans_K20k" and best_base_name in bench_map:
            bench_cfgs.append(bench_map[best_base_name])
        latency = bench_lm_head_latency(V, d, bench_cfgs, device=device)
        print(f"[Bench] {latency}", flush=True)
        _flush_json(latency)
        print(
            f"\n[Done] PoC-D5c finished in {time.time() - t_total:.1f}s. Best: {best_exp['name']} "
            f"(dNLL={best_exp['delta_nll_all']:+.4f}, cHit@3={best_exp['c_hit_r3']*100:.1f}%) | Saved: {out_path}",
            flush=True,
        )
    else:
        print(f"\n[Done] Geometry-only sweep saved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
