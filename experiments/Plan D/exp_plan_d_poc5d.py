"""Plan D Laboratory PoC-5d: Deep Stage-2 Routing (top-1..100, cluster-only, raw-logit rerank, budgeted).

Evaluates the winning PoC-D5c partition (`outlier_K18k_M24_t045__l2mean_rem`,
H_eff=13,169, K_eff=18,052, S1=31,221, max_sz=24, mean_sz=7.7) on the exact same
PoC-D5b/5c cache (Qwen/Qwen3-0.6B, 1.2M train / 40K val, kb36 val-only).

In ONE training run, evaluates on val:
  1) Global top-K across Stage-1 (head + clusters): K in {1, 3, 5, 10, 25, 50, 100}
  2) Cluster-only top-M from logits_c:             M in {1, 3, 5, 10, 25, 50, 100}
     - Both `prob_exact` (log P(c) + log P(t|c)) AND `raw_logit` (direct h @ W_t vs logits_h!)
  3) Budgeted adaptive routing: open top-M (<=50) clusters only if sum(P_c) >= tau_mass
     and P(c) >= eps (reports avg opened clusters, avg stage-2 rows, recall, top-1, match_full).
  4) GPU T4 FP16 batch=1 latency benchmark for full_152k, stage1, and M in {1,3,5,10,25,50,100}.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import exp_plan_d_poc5 as base  # noqa: E402
import exp_plan_d_poc5c as poc5c  # noqa: E402


def _eval_routing_sweep(
    part: poc5c.AdaptivePartition,
    lm_weight: torch.Tensor,
    C_param: torch.Tensor,
    b_eval: torch.Tensor,
    scale_val: float,
    data: Dict[str, Any],
    ref: Dict[str, Any],
    eval_head_mask_10k: np.ndarray,
    eval_head_mask_24k: np.ndarray,
    device: torch.device,
    ks_global: Sequence[int] = (1, 3, 5, 10, 25, 50, 100),
    ms_cluster: Sequence[int] = (1, 3, 5, 10, 25, 50, 100),
) -> Dict[str, Any]:
    H = part.n_head
    K = part.n_clusters
    max_g = max(ks_global)
    max_m = max(ms_cluster)

    W_head = lm_weight[torch.from_numpy(part.head_ids)].to(device=device, dtype=torch.float32)
    W_tail = lm_weight[torch.from_numpy(part.tail_ids)].to(device=device, dtype=torch.float32)
    # Build CSR-reordered tail weight matrix for fast contiguous slicing on GPU
    W_tail_csr = W_tail[torch.from_numpy(part.tail_order_by_cluster).to(device=device, dtype=torch.long)]
    del W_tail
    tail_ids_csr = part.tail_ids[part.tail_order_by_cluster]
    offsets_np = part.cluster_offsets

    # Map each token -> its true cluster (0..K-1) or -1 if in head
    t_va_np = data["t_val"].numpy()
    h_va = data["h_val"]
    N_va = h_va.shape[0]
    s1_tgt_va = part.token_to_stage1[t_va_np]
    tail_own_np = s1_tgt_va >= H
    true_cid_np = np.where(tail_own_np, s1_tgt_va - H, -1)

    is_rare_10k = ~eval_head_mask_10k[t_va_np]
    is_rare_24k = ~eval_head_mask_24k[t_va_np]
    kb36_np = (data["kb36_val"].numpy() == 1)
    is_code_np = data["tok_is_code"][t_va_np]
    ref_top1_np = ref["top1_ids"].numpy()
    ref_hit1_np = ref["hit1"].numpy().astype(np.bool_)
    ref_hit5_np = ref["hit5"].numpy().astype(np.bool_)

    # Also build global token-to-stage1-head-index lookup for fast candidate checks
    # Stage-1 global hit counters
    g_c_hit = {k: np.zeros(N_va, dtype=np.bool_) for k in ks_global}
    c_c_hit = {m: np.zeros(N_va, dtype=np.bool_) for m in ms_cluster}
    g_top1 = {k: np.zeros(N_va, dtype=np.bool_) for k in ks_global}
    g_top5 = {k: np.zeros(N_va, dtype=np.bool_) for k in ks_global}
    g_match = {k: np.zeros(N_va, dtype=np.bool_) for k in ks_global}

    c_prob_top1 = {m: np.zeros(N_va, dtype=np.bool_) for m in ms_cluster}
    c_prob_top5 = {m: np.zeros(N_va, dtype=np.bool_) for m in ms_cluster}
    c_prob_match = {m: np.zeros(N_va, dtype=np.bool_) for m in ms_cluster}

    c_raw_top1 = {m: np.zeros(N_va, dtype=np.bool_) for m in ms_cluster}
    c_raw_top5 = {m: np.zeros(N_va, dtype=np.bool_) for m in ms_cluster}
    c_raw_match = {m: np.zeros(N_va, dtype=np.bool_) for m in ms_cluster}

    # Budgeted policies: (name, tau_tail_mass, eps_cluster_prob, max_m)
    budget_specs = [
        ("mass02_eps0005_M50", 0.02, 0.0005, 50),
        ("mass02_eps001_M50", 0.02, 0.001, 50),
        ("mass02_eps002_M50", 0.02, 0.002, 50),
        ("mass05_eps001_M50", 0.05, 0.001, 50),
        ("any_eps001_M50", 0.0, 0.001, 50),
    ]
    b_top1 = {sp[0]: np.zeros(N_va, dtype=np.bool_) for sp in budget_specs}
    b_top5 = {sp[0]: np.zeros(N_va, dtype=np.bool_) for sp in budget_specs}
    b_match = {sp[0]: np.zeros(N_va, dtype=np.bool_) for sp in budget_specs}
    b_c_hit = {sp[0]: np.zeros(N_va, dtype=np.bool_) for sp in budget_specs}
    b_opened_c = {sp[0]: np.zeros(N_va, dtype=np.int32) for sp in budget_specs}
    b_opened_rows = {sp[0]: np.zeros(N_va, dtype=np.int32) for sp in budget_specs}

    # Track per-token exact cluster sizes for opened-rows accounting
    c_sizes_np = part.cluster_sizes

    def _merge_best_topk(base_scores: np.ndarray, base_toks: np.ndarray, extra_scores: np.ndarray, extra_toks: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        all_s = np.concatenate([base_scores, extra_scores])
        all_t = np.concatenate([base_toks, extra_toks])
        if len(all_s) <= 5:
            ord_i = np.argsort(-all_s)
            return all_s[ord_i], all_t[ord_i]
        idx5 = np.argpartition(-all_s, 5)[:5]
        idx5 = idx5[np.argsort(-all_s[idx5])]
        return all_s[idx5], all_t[idx5]

    print(f"[Eval] Running deep Stage-2 routing sweep on {N_va:,} val tokens...", flush=True)
    t0 = time.time()
    chunk = 256
    with torch.no_grad():
        for s in range(0, N_va, chunk):
            e = min(s + chunk, N_va)
            B = e - s
            hb = h_va[s:e].to(device=device, dtype=torch.float32)
            logits_h = F.linear(hb, W_head)
            logits_c = scale_val * F.linear(hb, C_param) + b_eval
            logits_s1 = torch.cat([logits_h, logits_c], dim=-1)
            logp_s1 = F.log_softmax(logits_s1, dim=-1)

            # Tail mass per token: sum of P(c) over all clusters
            tail_mass_np = torch.exp(logp_s1[:, H:]).sum(dim=1).cpu().numpy()

            # Top-5 head tokens (both logp and raw logit)
            th_lp, th_idx = torch.topk(logp_s1[:, :H], k=5, dim=-1)
            th_lp_np = th_lp.cpu().numpy()
            th_raw_np = logits_h.gather(1, th_idx).cpu().numpy()
            th_tok_np = part.head_ids[th_idx.cpu().numpy()]

            # Global top-max_g across head + clusters
            tg_idx = torch.topk(logp_s1, k=max_g, dim=-1).indices.cpu().numpy()
            # Cluster-only top-max_m across logits_c
            tc_lp, tc_idx = torch.topk(logp_s1[:, H:], k=max_m, dim=-1)
            tc_lp_np = tc_lp.cpu().numpy()
            tc_idx_np = tc_idx.cpu().numpy()
            tc_p_np = np.exp(tc_lp_np)

            # Compute stage-2 token scores for ALL unique (bi, cid) needed across max_g and max_m
            # Build CSR scatter of cluster scores using a fast batched GPU pass grouped by cluster id
            # First gather per-row cluster positions for cluster-only top-M (100)
            # Note: since max_m=100, union of global top-100 clusters and cluster-only top-100 is small.
            row_prob_cands: List[List[Tuple[int, float, int]]] = [[] for _ in range(B)]  # (cid, logp, tok) -> actually store (rank_m, scores)
            # Even faster: store per-(bi, m_rank) the best-1/5? We need exact merged top-5 for each prefix M.
            # So for each bi, compute (tok_id, prob_score, raw_logit) for all tokens inside top-max_m clusters on GPU!
            needed_c: Dict[int, List[Tuple[int, int, float]]] = {}  # cid -> [(bi, rank_in_c, c_logp)]
            for bi in range(B):
                y_cid = int(true_cid_np[s + bi])
                if y_cid >= 0:
                    y_s1 = H + y_cid
                    for k in ks_global:
                        if y_s1 in tg_idx[bi, :k]:
                            g_c_hit[k][s + bi] = True
                    for m in ms_cluster:
                        if y_cid in tc_idx_np[bi, :m]:
                            c_c_hit[m][s + bi] = True

                # Map cid -> rank_m for cluster-only top-max_m
                for r in range(max_m):
                    cid = int(tc_idx_np[bi, r])
                    needed_c.setdefault(cid, []).append((bi, r, float(tc_lp_np[bi, r])))

            # Per-row lists of (rank_m, prob_top5_scores, raw_top5_scores, prob_top5_toks, raw_top5_toks)
            # Using numpy arrays per row? Even cleaner: store best (p_score, r_score, tok) inside each opened cluster slot r in [0..max_m-1]
            # Wait: a cluster can contribute up to 5 tokens to the final top-5, so keep up to 5 per cluster slot!
            slot_p_s: List[List[Optional[np.ndarray]]] = [[None] * max_m for _ in range(B)]
            slot_p_t: List[List[Optional[np.ndarray]]] = [[None] * max_m for _ in range(B)]
            slot_r_s: List[List[Optional[np.ndarray]]] = [[None] * max_m for _ in range(B)]
            slot_r_t: List[List[Optional[np.ndarray]]] = [[None] * max_m for _ in range(B)]

            for cid, entries in needed_c.items():
                off_s = int(offsets_np[cid])
                off_e = int(offsets_np[cid + 1])
                W_c = W_tail_csr[off_s:off_e]
                bi_arr = [x[0] for x in entries]
                bi_t = torch.tensor(bi_arr, device=device, dtype=torch.long)
                raw_c = F.linear(hb[bi_t], W_c)  # [n_ent, sz]
                lp_c = F.log_softmax(raw_c, dim=-1)
                kc = min(5, raw_c.shape[1])
                pk_v, pk_i = torch.topk(lp_c, k=kc, dim=-1)
                rk_v, rk_i = torch.topk(raw_c, k=kc, dim=-1)
                pk_v_np = pk_v.cpu().numpy()
                pk_i_np = pk_i.cpu().numpy()
                rk_v_np = rk_v.cpu().numpy()
                rk_i_np = rk_i.cpu().numpy()
                tok_c_np = tail_ids_csr[off_s:off_e]
                for row_k, (bi, r_m, c_lp) in enumerate(entries):
                    slot_p_s[bi][r_m] = c_lp + pk_v_np[row_k]
                    slot_p_t[bi][r_m] = tok_c_np[pk_i_np[row_k]]
                    slot_r_s[bi][r_m] = rk_v_np[row_k]
                    slot_r_t[bi][r_m] = tok_c_np[rk_i_np[row_k]]

            # Now evaluate ALL global top-K, cluster-only top-M, and budgeted policies in microseconds on CPU
            for bi in range(B):
                gi = s + bi
                tg = int(t_va_np[gi])
                ref1 = int(ref_top1_np[gi])

                # Map global top-K clusters (every cluster in tg_idx[bi, :max_g] is necessarily in tc_idx_np[bi, :max_g]!)
                cid_to_rm = {int(tc_idx_np[bi, r]): r for r in range(max_m)}
                tg_c_rank = []
                for pos in range(max_g):
                    cand = int(tg_idx[bi, pos])
                    if cand >= H:
                        cid = cand - H
                        if cid in cid_to_rm:
                            tg_c_rank.append((pos, cid_to_rm[cid]))

                # 1) Global top-K sweep
                cur_ps, cur_pt = th_lp_np[bi].copy(), th_tok_np[bi].copy()
                ptr_g = 0
                for k in ks_global:
                    while ptr_g < len(tg_c_rank) and tg_c_rank[ptr_g][0] < k:
                        rm = tg_c_rank[ptr_g][1]
                        sp = slot_p_s[bi][rm]
                        if sp is not None:
                            cur_ps, cur_pt = _merge_best_topk(cur_ps, cur_pt, sp, slot_p_t[bi][rm])  # type: ignore[arg-type]
                        ptr_g += 1
                    g_top1[k][gi] = (int(cur_pt[0]) == tg)
                    g_top5[k][gi] = (tg in cur_pt[:5])
                    g_match[k][gi] = (int(cur_pt[0]) == ref1)

                # 2) Cluster-only top-M sweep (both prob_exact and raw_logit)
                cur_ps, cur_pt = th_lp_np[bi].copy(), th_tok_np[bi].copy()
                cur_rs, cur_rt = th_raw_np[bi].copy(), th_tok_np[bi].copy()
                rm_prev = 0
                for m in ms_cluster:
                    for rm in range(rm_prev, m):
                        sp = slot_p_s[bi][rm]
                        if sp is not None:
                            cur_ps, cur_pt = _merge_best_topk(cur_ps, cur_pt, sp, slot_p_t[bi][rm])  # type: ignore[arg-type]
                            cur_rs, cur_rt = _merge_best_topk(cur_rs, cur_rt, slot_r_s[bi][rm], slot_r_t[bi][rm])  # type: ignore[arg-type]
                    rm_prev = m
                    c_prob_top1[m][gi] = (int(cur_pt[0]) == tg)
                    c_prob_top5[m][gi] = (tg in cur_pt[:5])
                    c_prob_match[m][gi] = (int(cur_pt[0]) == ref1)

                    c_raw_top1[m][gi] = (int(cur_rt[0]) == tg)
                    c_raw_top5[m][gi] = (tg in cur_rt[:5])
                    c_raw_match[m][gi] = (int(cur_rt[0]) == ref1)

                # 3) Budgeted adaptive routing
                tm = float(tail_mass_np[bi])
                y_cid = int(true_cid_np[gi])
                for b_name, tau_m, eps_p, m_cap in budget_specs:
                    if tm < tau_m:
                        b_top1[b_name][gi] = (int(th_tok_np[bi, 0]) == tg)
                        b_top5[b_name][gi] = (tg in th_tok_np[bi, :5])
                        b_match[b_name][gi] = (int(th_tok_np[bi, 0]) == ref1)
                        continue
                    bps, bpt = th_lp_np[bi].copy(), th_tok_np[bi].copy()
                    n_open = 0
                    n_rows = 0
                    hit_c = False
                    for rm in range(m_cap):
                        if float(tc_p_np[bi, rm]) < eps_p:
                            break
                        cid = int(tc_idx_np[bi, rm])
                        if cid == y_cid:
                            hit_c = True
                        n_open += 1
                        n_rows += int(c_sizes_np[cid])
                        sp = slot_p_s[bi][rm]
                        if sp is not None:
                            bps, bpt = _merge_best_topk(bps, bpt, sp, slot_p_t[bi][rm])  # type: ignore[arg-type]
                    b_opened_c[b_name][gi] = n_open
                    b_opened_rows[b_name][gi] = n_rows
                    b_c_hit[b_name][gi] = hit_c
                    b_top1[b_name][gi] = (int(bpt[0]) == tg)
                    b_top5[b_name][gi] = (tg in bpt[:5])
                    b_match[b_name][gi] = (int(bpt[0]) == ref1)

    del W_head, W_tail_csr
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print(f"[Eval] Sweep finished in {time.time() - t0:.1f}s", flush=True)

    r10_ref1 = float(ref_hit1_np[is_rare_10k].mean()) if is_rare_10k.any() else 1e-6
    r10_ref5 = float(ref_hit5_np[is_rare_10k].mean()) if is_rare_10k.any() else 1e-6
    r24_ref1 = float(ref_hit1_np[is_rare_24k].mean()) if is_rare_24k.any() else 1e-6
    r24_ref5 = float(ref_hit5_np[is_rare_24k].mean()) if is_rare_24k.any() else 1e-6

    def _pack(hit1_arr: np.ndarray, hit5_arr: np.ndarray, match_arr: np.ndarray, chit_arr: np.ndarray) -> Dict[str, Any]:
        return {
            "top1_all": round(float(hit1_arr.mean()), 5),
            "top5_all": round(float(hit5_arr.mean()), 5),
            "match_full": round(float(match_arr.mean()), 5),
            "c_hit_tail": round(float(chit_arr[tail_own_np].mean()), 5) if tail_own_np.any() else 0.0,
            "r10_rec1": round(float(hit1_arr[is_rare_10k].mean()) / max(r10_ref1, 1e-6), 4),
            "r10_rec5": round(float(hit5_arr[is_rare_10k].mean()) / max(r10_ref5, 1e-6), 4),
            "r24_rec1": round(float(hit1_arr[is_rare_24k].mean()) / max(r24_ref1, 1e-6), 4),
            "r24_rec5": round(float(hit5_arr[is_rare_24k].mean()) / max(r24_ref5, 1e-6), 4),
            "kb36_top1": round(float(hit1_arr[kb36_np].mean()), 5),
            "code_top1": round(float(hit1_arr[is_code_np].mean()), 5),
        }

    out_global = {f"g{k}": _pack(g_top1[k], g_top5[k], g_match[k], g_c_hit[k]) for k in ks_global}
    out_cluster_prob = {f"c{m}": _pack(c_prob_top1[m], c_prob_top5[m], c_prob_match[m], c_c_hit[m]) for m in ms_cluster}
    out_cluster_raw = {f"c{m}": _pack(c_raw_top1[m], c_raw_top5[m], c_raw_match[m], c_c_hit[m]) for m in ms_cluster}
    out_budget = {}
    for b_name, tau_m, eps_p, m_cap in budget_specs:
        d_b = _pack(b_top1[b_name], b_top5[b_name], b_match[b_name], b_c_hit[b_name])
        d_b["tau_mass"] = tau_m
        d_b["eps_prob"] = eps_p
        d_b["max_m"] = m_cap
        d_b["avg_opened_c"] = round(float(b_opened_c[b_name].mean()), 2)
        d_b["avg_s2_rows"] = round(float(b_opened_rows[b_name].mean()), 1)
        d_b["zero_open_frac"] = round(float((b_opened_c[b_name] == 0).mean()), 4)
        out_budget[b_name] = d_b

    return {
        "global_topk": out_global,
        "cluster_only_prob_exact": out_cluster_prob,
        "cluster_only_raw_logit": out_cluster_raw,
        "budgeted": out_budget,
    }


@torch.no_grad()
def bench_gpu_stage2(
    V: int,
    d: int,
    s1_rows: int,
    tail_rows: int,
    mean_sz: int,
    ms: Sequence[int],
    device: torch.device,
    iters: int = 200,
) -> Dict[str, Any]:
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    x = torch.randn(1, d, device=device, dtype=dtype)
    W_full = torch.randn(V, d, device=device, dtype=dtype)
    W1 = torch.randn(s1_rows, d, device=device, dtype=dtype)
    W_tail = torch.randn(tail_rows, d, device=device, dtype=dtype)

    def _time(fn) -> float:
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

    full_ms = _time(lambda: F.linear(x, W_full))
    s1_ms = _time(lambda: F.linear(x, W1))
    logits_s1 = F.linear(x, W1)
    rows_out = []
    for m in ms:
        n_r = m * mean_sz
        idx = torch.randint(0, tail_rows, (n_r,), device=device)
        tk_ms = _time(lambda m=m: torch.topk(logits_s1, m, dim=-1))
        s2_ms = _time(lambda idx=idx: F.linear(x, W_tail[idx]))
        tot = s1_ms + tk_ms + s2_ms
        rows_out.append({
            "M": m,
            "rows": n_r,
            "topk_ms": round(tk_ms, 4),
            "s2_gather_mm_ms": round(s2_ms, 4),
            "total_ms": round(tot, 4),
            "speedup": round(full_ms / max(tot, 1e-6), 2),
        })
    del W_full, W1, W_tail
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {"full_152k_ms": round(full_ms, 4), "stage1_ms": round(s1_ms, 4), "by_M": rows_out}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Plan D PoC-5d: Deep Stage-2 routing sweep")
    p.add_argument("--model", type=str, default="Qwen/Qwen3-0.6B")
    p.add_argument("--train-tokens", type=int, default=1200000)
    p.add_argument("--val-tokens", type=int, default=40000)
    p.add_argument("--train-docs", type=int, default=6500)
    p.add_argument("--val-docs", type=int, default=700)
    p.add_argument("--max-seq-len", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=24)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--head-batch-size", type=int, default=2048)
    p.add_argument("--out-json", type=str, default=str(SCRIPT_DIR / "output" / "exp_plan_d_poc5d_results.json"))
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

    ref = base.compute_full_softmax_reference(
        lm_weight=lm_weight,
        h_val=data["h_val"],
        t_val=data["t_val"],
        l_val=data["l_val"],
        kb36_val=data["kb36_val"],
        tok_is_code=data["tok_is_code"],
        device=device,
    )

    lm_weight_np = lm_weight.numpy().astype(np.float32)
    emb_norms = np.maximum(np.linalg.norm(lm_weight_np, axis=1), 1e-8)
    emb_norm = lm_weight_np / emb_norms[:, None]

    # Build the winning PoC-D5c partition
    part = poc5c.build_adaptive_partition(
        name="outlier_K18k_M24_t045",
        family="outlier_km",
        params={"target_k": 18000, "max_size": 24, "tau": 0.45, "rounds": 2},
        lm_weight_np=lm_weight_np,
        emb_norm=emb_norm,
        emb_norms=emb_norms,
        train_freq=train_freq,
        tok_script=tok_script,
        n_head_req=10000,
        use_script=True,
        seed=args.seed,
    )

    # Train stage-1 Adaptive Softmax calibration (exact same recipe as PoC-D5c)
    torch.manual_seed(args.seed)
    H, K = part.n_head, part.n_clusters
    W_head = lm_weight[torch.from_numpy(part.head_ids)].to(device=device, dtype=torch.float32)
    C_param = torch.from_numpy(part.c_init_rem).to(device=device, dtype=torch.float32)
    b_init = np.log(np.maximum(part.cluster_sizes.astype(np.float32), 1.0))
    log_scale = nn.Parameter(torch.tensor(math.log(2.0), device=device, dtype=torch.float32))
    b_param = nn.Parameter(torch.from_numpy(b_init).to(device=device, dtype=torch.float32).clone())
    opt = torch.optim.AdamW([log_scale, b_param], lr=5e-2, weight_decay=0.0)

    h_tr = data["h_train"]
    s1_tgt_tr = torch.from_numpy(part.token_to_stage1[data["t_train"].numpy()])
    N_tr = h_tr.shape[0]
    for ep in range(args.epochs):
        perm = torch.randperm(N_tr)
        ep_loss = 0.0
        steps = 0
        for s in range(0, N_tr, args.head_batch_size):
            idx = perm[s : s + args.head_batch_size]
            hb = h_tr[idx].to(device=device, dtype=torch.float32)
            y1 = s1_tgt_tr[idx].to(device=device, dtype=torch.long)
            logits_s1 = torch.cat([F.linear(hb, W_head), log_scale.exp().clamp(0.1, 100.0) * F.linear(hb, C_param) + b_param], dim=-1)
            loss = F.cross_entropy(logits_s1, y1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            ep_loss += float(loss.item())
            steps += 1
        print(f"  [Train] ep {ep+1}/{args.epochs} s1_loss={ep_loss/max(1,steps):.4f} scale={float(log_scale.exp().item()):.2f}", flush=True)
    del W_head
    scale_val = float(log_scale.exp().clamp(0.1, 100.0).item())
    b_eval = b_param.detach()

    order_global = np.argsort(-train_freq, kind="stable")
    eval_head_mask_10k = np.zeros(V, dtype=np.bool_)
    eval_head_mask_10k[order_global[:10000]] = True
    eval_head_mask_24k = np.zeros(V, dtype=np.bool_)
    eval_head_mask_24k[order_global[:24000]] = True

    sweep = _eval_routing_sweep(
        part=part,
        lm_weight=lm_weight,
        C_param=C_param,
        b_eval=b_eval,
        scale_val=scale_val,
        data=data,
        ref=ref,
        eval_head_mask_10k=eval_head_mask_10k,
        eval_head_mask_24k=eval_head_mask_24k,
        device=device,
    )

    latency = bench_gpu_stage2(
        V=V,
        d=d,
        s1_rows=int(part.geom["stage1_size"]),
        tail_rows=int(part.geom["tail_tokens"]),
        mean_sz=int(round(part.geom["mean_sz"])),
        ms=(1, 3, 5, 10, 25, 50, 100),
        device=device,
    )

    payload = {
        "meta": {
            "model": args.model,
            "partition": part.name,
            "vocab_size": V,
            "hidden_dim": d,
            "train_tokens": int(N_tr),
            "uniq_train_tokens": uniq_tr,
            "val_tokens": int(data["h_val"].shape[0]),
            "learned_scale": scale_val,
            "total_elapsed_sec": round(time.time() - t_total, 2),
        },
        "geom": part.geom,
        "reference_full": ref["summary"],
        "routing_sweep": sweep,
        "latency_gpu": latency,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    gc.collect()
    print(f"\n[Done] PoC-D5d finished in {time.time() - t_total:.1f}s | Saved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
