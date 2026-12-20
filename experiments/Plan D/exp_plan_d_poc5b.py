"""Plan D Laboratory PoC-5b (Follow-up on 1.2M tokens):
Cluster-First + script-partitioned + N_head=10K Adaptive/C2F lm_head.

Focuses strictly on the winning recipe from PoC-D5 at scale so that the tail
(>10K and >24K) actually receives abundant positive training gradients:
  - 1.2M train tokens (live EN/RU/CS Wikipedia + 15% instruction-KB)
  - 40K val tokens (strictly disjoint, kb36 included in val only)
  - Baselines: Full Softmax (FP16), Truncated 37K / 50K
  - Matrix (~11 configs):
      * cluster_first, H=10K, script, K in {4000, 10000, 20000}: l2mean_orig, l2mean_rem
      * cluster_first, H=10K, script, K=4000 & 10000: learned_c (now with real tail signal!)
      * cluster_first, H=10K, emb-only, K=10000: l2mean_orig (A/B vs script)
      * head_first,    H=10K, script, K=4000 & 10000: l2mean_rem (A/B vs cluster_first)
  - Reports top-1, top-3, AND exact-cluster-oracle (upper bound of partition),
    plus rare10k & rare24k Recall@1/@5 vs full softmax.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import exp_plan_d_poc5 as base  # noqa: E402


def train_and_eval_cluster_head_v2(
    part: base.ClusterPartition,
    lm_weight: torch.Tensor,
    rep_mode: str,  # "l2mean_rem" | "l2mean_orig" | "learned_c"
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
    """Train on exact differentiable Adaptive Softmax and evaluate R1 / R3 / R5 routing."""
    torch.manual_seed(seed)
    t_start = time.time()
    H = part.n_head
    K = part.n_clusters

    c_init_np = part.c_init_orig if (rep_mode == "l2mean_orig" and part.c_init_orig is not None) else part.c_init_rem
    b_init = np.log(np.maximum(part.cluster_sizes.astype(np.float32), 1.0))

    W_head = lm_weight[torch.from_numpy(part.head_ids)].to(device=device, dtype=torch.float32)
    W_tail = lm_weight[torch.from_numpy(part.tail_ids)].to(device=device, dtype=torch.float32)

    params: List[nn.Parameter] = []
    if rep_mode == "learned_c":
        C_param = nn.Parameter(torch.from_numpy(c_init_np).to(device=device, dtype=torch.float32).clone())
        params.append(C_param)
    else:
        C_param = torch.from_numpy(c_init_np).to(device=device, dtype=torch.float32)

    log_scale = nn.Parameter(torch.tensor(math.log(2.0), device=device, dtype=torch.float32))
    b_param = nn.Parameter(torch.from_numpy(b_init).to(device=device, dtype=torch.float32).clone())
    params.extend([log_scale, b_param])

    lr_eff = 1.5e-2 if rep_mode == "learned_c" else lr
    opt = torch.optim.AdamW(params, lr=lr_eff, weight_decay=0.0)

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
            scale = log_scale.exp().clamp(0.1, 100.0)
            logits_c = scale * F.linear(hb, C_param) + b_param
            logits_s1 = torch.cat([logits_h, logits_c], dim=-1)
            loss = F.cross_entropy(logits_s1, y1)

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

    # Evaluation with top-1, top-3, and top-5 cluster routing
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
        C_eval = C_param.detach()
        b_eval = b_param.detach()

        chunk = 512
        for s in range(0, N_va, chunk):
            e = min(s + chunk, N_va)
            B = e - s
            hb = h_va[s:e].to(device=device, dtype=torch.float32)
            logits_h = F.linear(hb, W_head)
            logits_c = scale_val * F.linear(hb, C_eval) + b_eval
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

    d = lm_weight.shape[1]
    bytes_s1_int8 = (H + K) * d + K * 4

    out = {
        "name": f"{part.name}__{rep_mode}",
        "strategy": part.strategy,
        "n_head": H,
        "n_clusters": K,
        "use_script": part.use_script,
        "rep_mode": rep_mode,
        "tail_frac_train": tail_frac_tr,
        "mean_cluster_size": float(part.cluster_sizes.mean()),
        "max_cluster_size": int(part.cluster_sizes.max()),
        "learned_scale": scale_val,
        "delta_nll_all": res_slices["all"]["nll"] - ref_nll_all,
        "tail_hit_r1": float(tail_trig_r1.float().mean().item()),
        "tail_hit_r3": float(tail_trig_r3.float().mean().item()),
        "tail_hit_r5": float(tail_trig_r5.float().mean().item()),
        "c_hit_r1": float(route_top1_hit[tail_own].float().mean().item()) if tail_own.any() else 0.0,
        "c_hit_r3": float(route_top3_hit[tail_own].float().mean().item()) if tail_own.any() else 0.0,
        "c_hit_r5": float(route_top5_hit[tail_own].float().mean().item()) if tail_own.any() else 0.0,
        "rare10k_rec1_r3": res_slices["rare_tail_10k"]["top1_r3"] / max(r10_ref1, 1e-6),
        "rare10k_rec5_r3": res_slices["rare_tail_10k"]["top5_r3"] / max(r10_ref5, 1e-6),
        "rare10k_rec5_r5": res_slices["rare_tail_10k"]["top5_r5"] / max(r10_ref5, 1e-6),
        "rare24k_rec1_r3": res_slices["rare_tail_24k"]["top1_r3"] / max(r24_ref1, 1e-6),
        "rare24k_rec5_r3": res_slices["rare_tail_24k"]["top5_r3"] / max(r24_ref5, 1e-6),
        "rare24k_rec5_r5": res_slices["rare_tail_24k"]["top5_r5"] / max(r24_ref5, 1e-6),
        "stage1_mb_int8": bytes_s1_int8 / (1024 ** 2),
        "elapsed_sec": round(time.time() - t_start, 2),
        "slices": res_slices,
    }
    print(
        f"  => {out['name']}: dNLL={out['delta_nll_all']:+.4f} | t1_r3={res_slices['all']['top1_r3']:.4f} | "
        f"cH1/3/5={out['c_hit_r1']*100:.1f}/{out['c_hit_r3']*100:.1f}/{out['c_hit_r5']*100:.1f}% | "
        f"r10Rec5={out['rare10k_rec5_r3']:.3f}(r5:{out['rare10k_rec5_r5']:.3f}) | "
        f"r24Rec5={out['rare24k_rec5_r3']:.3f} | tailR1/3/5={out['tail_hit_r1']*100:.1f}/{out['tail_hit_r3']*100:.1f}/{out['tail_hit_r5']*100:.1f}% "
        f"({out['elapsed_sec']}s)",
        flush=True,
    )
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Plan D PoC-5b: 1.2M-token Cluster-First + script + H=10K")
    p.add_argument("--model", type=str, default="Qwen/Qwen3-0.6B")
    p.add_argument("--train-tokens", type=int, default=1200000)
    p.add_argument("--val-tokens", type=int, default=40000)
    p.add_argument("--train-docs", type=int, default=6500)
    p.add_argument("--val-docs", type=int, default=700)
    p.add_argument("--max-seq-len", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=24)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--head-batch-size", type=int, default=2048)
    p.add_argument("--out-json", type=str, default=str(SCRIPT_DIR / "output" / "exp_plan_d_poc5b_results.json"))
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

    order_global = np.argsort(-train_freq, kind="stable")
    eval_head_mask_10k = np.zeros(V, dtype=np.bool_)
    eval_head_mask_10k[order_global[:10000]] = True
    eval_head_mask_24k = np.zeros(V, dtype=np.bool_)
    eval_head_mask_24k[order_global[:24000]] = True

    t_va_np = data["t_val"].numpy()
    r10_rate = float((~eval_head_mask_10k[t_va_np]).mean())
    r24_rate = float((~eval_head_mask_24k[t_va_np]).mean())
    print(
        f"[Ref] uniq_train_toks={uniq_tr:,} | val rare(>10K)={r10_rate*100:.2f}%, rare(>24K)={r24_rate*100:.2f}%",
        flush=True,
    )

    baselines: List[Dict[str, Any]] = []
    for keep_k in (37000, 50176):
        baselines.append(
            base.eval_truncated_vocab_baseline(
                lm_weight=lm_weight,
                train_freq=train_freq,
                keep_k=keep_k,
                h_val=data["h_val"],
                t_val=data["t_val"],
                l_val=data["l_val"],
                kb36_val=data["kb36_val"],
                tok_is_code=data["tok_is_code"],
                ref_nll_all=ref["summary"]["all"]["nll"],
                device=device,
            )
        )

    emb_np = lm_weight.numpy().astype(np.float32)
    emb_norm = emb_np / np.maximum(np.linalg.norm(emb_np, axis=1, keepdims=True), 1e-8)

    experiments: List[Dict[str, Any]] = []

    # 1) Main series: Cluster-First + script + H=10K
    for K in (4000, 10000, 20000):
        part = base.build_partition(
            lm_weight, train_freq, tok_script,
            strategy="cluster_first", n_head=10000, target_k=K,
            use_script=True, emb_norm_cache=emb_norm, seed=args.seed,
        )
        experiments.append(
            train_and_eval_cluster_head_v2(
                part, lm_weight, "l2mean_orig", data, ref,
                eval_head_mask_10k, eval_head_mask_24k,
                device=device, epochs=args.epochs, batch_size=args.head_batch_size, seed=args.seed,
            )
        )
        experiments.append(
            train_and_eval_cluster_head_v2(
                part, lm_weight, "l2mean_rem", data, ref,
                eval_head_mask_10k, eval_head_mask_24k,
                device=device, epochs=args.epochs, batch_size=args.head_batch_size, seed=args.seed,
            )
        )
        if K in (4000, 10000):
            experiments.append(
                train_and_eval_cluster_head_v2(
                    part, lm_weight, "learned_c", data, ref,
                    eval_head_mask_10k, eval_head_mask_24k,
                    device=device, epochs=args.epochs, batch_size=args.head_batch_size, seed=args.seed,
                )
            )

    # 2) Controlled A/B: emb-only vs script at K=10000
    part_emb = base.build_partition(
        lm_weight, train_freq, tok_script,
        strategy="cluster_first", n_head=10000, target_k=10000,
        use_script=False, emb_norm_cache=emb_norm, seed=args.seed,
    )
    experiments.append(
        train_and_eval_cluster_head_v2(
            part_emb, lm_weight, "l2mean_orig", data, ref,
            eval_head_mask_10k, eval_head_mask_24k,
            device=device, epochs=args.epochs, batch_size=args.head_batch_size, seed=args.seed,
        )
    )

    # 3) Controlled A/B: head_first + script + H=10K at K=4000 & 10000
    for K in (4000, 10000):
        part_hf = base.build_partition(
            lm_weight, train_freq, tok_script,
            strategy="head_first", n_head=10000, target_k=K,
            use_script=True, emb_norm_cache=emb_norm, seed=args.seed,
        )
        experiments.append(
            train_and_eval_cluster_head_v2(
                part_hf, lm_weight, "l2mean_rem", data, ref,
                eval_head_mask_10k, eval_head_mask_24k,
                device=device, epochs=args.epochs, batch_size=args.head_batch_size, seed=args.seed,
            )
        )

    best_exp = min(experiments, key=lambda x: x["delta_nll_all"])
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
        "baselines_truncated": baselines,
        "experiments": experiments,
        "best_experiment": best_exp["name"],
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    gc.collect()
    print(f"\n[Done] PoC-D5b finished in {time.time() - t_total:.1f}s. Best: {best_exp['name']} | Saved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
