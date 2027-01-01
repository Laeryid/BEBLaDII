"""Plan D Variant B — Full Stage 2 Trainer (Kaggle 2xT4 DDP / Single GPU / CPU smoke).

Implements all verified Stage 2 invariants (ADR 175, 176, 177, 178):
  - Starts from Stage 1 final weights (`planD_stage1_recovery_step_104000_best.pt`,
    `cfg_hash=58837d1d250d2503`, `strict=True` into `backbone`), or resumes a Stage 2 checkpoint.
  - Unfrozen backbone (`Core + AR + OutlierC2FLMHead + CanvasAssessor`) with aux diff_loss
    and `B3_error_assessor` (`assess_target="core_error"`).
  - Fixed `sync_cluster_centroids_ema` is PERMANENTLY OFF (`ema_centroid_every=0`, ADR 177/178).
  - Differentiated LR + warmup: soft LR on backbone (`7.5e-5`), higher LR on Stage 2 adapters (`3e-4`).
  - Balanced EN / RU / shuffled CS (Python + JS/C++/Rust/Go) / CZ mix (`shuffle_all_cs=True`).
  - Full Stage 2 modules:
      1. Core -> AR Bridge (`PartitionedLSEMonoidAdapter`, single-zero init, non-zero `asym_mask_vec`).
      2. 5x Dual-Regime CLM compression (`hybrid_mp_lev_5x`: 60% MeanPool + 40% PureLev_Pool5).
      3. Multi-Doc curriculum (`K=1 -> 2 -> 4 -> 8`) with explicit `CE(chunk_scores, true_idx)` routing
         loss and off-context null/live gate supervision.
      4. D3 Quantum-Logic Grassmann CLM Head (`AND / OR / NOT / COMBO`, randomized `k_pos in 1..4`,
         `L_orth` with `a.detach()`, dedicated `NOT` slot + `g_not`).
      5. Epistemic `ClarityHead` on `[assessor_a_mean, top1_vs_null, margin, ent]`.
  - Portable CPU checkpoints synced to `gs://bebladii-weigths-us/planD/stage2_v1/checkpoints`.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import random
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from storage.components.plan_d import (  # noqa: E402
    PRESET_CONFIGS,
    InterleavedShardReader,
    PlanDStage2Model,
    PlanDVariantBModel,
    ShardCursorReader,
    Stage2Config,
    VariantBConfig,
    build_d3_episodes_from_pool,
    compute_clm_clarity_features,
    compute_config_hash,
    download_from_gcs,
    grassmann_logic_scores_candidates,
    hybrid_mp_lev_chunks,
    init_wandb_safe,
    load_partition,
    load_portable_checkpoint,
    save_portable_checkpoint,
    setup_cloud_secrets,
    sync_to_gcs,
    unwrap_model,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Plan D Variant B — Full Stage 2 Trainer")
    p.add_argument("--preset", choices=list(PRESET_CONFIGS.keys()), default="variant_b")
    p.add_argument("--stage0-dir", type=str, required=True, help="Dir with stage0_manifest.json")
    p.add_argument("--data-dir", type=str, required=True, help="Dir with shard manifest.json & *.bin")
    p.add_argument("--out-dir", type=str, required=True, help="Output dir for checkpoints & metrics")
    p.add_argument(
        "--init-stage1-ckpt",
        type=str,
        default="",
        help="Path to final Stage 1 checkpoint (loaded strictly into backbone if no Stage 2 resume ckpt)",
    )
    p.add_argument("--resume", type=str, default="auto", help="'auto', 'none', or path to Stage 2 .pt ckpt")
    p.add_argument("--backend", choices=["auto", "cuda_single", "cuda_ddp", "cpu"], default="auto")
    p.add_argument("--precision", choices=["fp32", "fp16", "bf16"], default="fp16")
    p.add_argument("--micro-batch", type=int, default=2, help="Per-GPU micro-batch size (2 fits T4 15GB)")
    p.add_argument("--grad-accum", type=int, default=16, help="Grad accum steps (2*16*2=64 seqs on 2xT4)")
    p.add_argument("--seq-len", type=int, default=512, help="Override preset seq_len if > 0")
    # Differentiated LR (ADR 178)
    p.add_argument("--lr-backbone", type=float, default=7.5e-5, help="Soft LR for Stage 1 backbone")
    p.add_argument("--lr-adapters", type=float, default=3.0e-4, help="Higher LR for Stage 2 adapters")
    p.add_argument("--min-lr-ratio", type=float, default=0.15)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--max-steps", type=int, default=40_000)
    p.add_argument("--max-tokens", type=int, default=0)
    p.add_argument("--grad-clip", type=float, default=1.0)
    # Multi-doc curriculum & Stage 2 knobs
    p.add_argument(
        "--curriculum-steps",
        type=str,
        default="4000,10000,18000",
        help="Comma-separated step thresholds for K=1 -> 2 -> 4 -> 8 chunks",
    )
    p.add_argument("--lse-top-k", type=int, default=2)
    p.add_argument("--d3-batch-size", type=int, default=16)
    p.add_argument("--lang-weights", type=str, default="en=0.30,ru=0.22,cs=0.28,cz=0.20")
    p.add_argument("--no-interleave", action="store_true")
    p.add_argument("--no-shuffle-all-cs", action="store_true")
    # Logging, eval & checkpoints
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--eval-batches", type=int, default=4)
    p.add_argument("--snapshot-every", type=int, default=2000)
    p.add_argument("--max-minutes", type=float, default=480.0)
    p.add_argument("--gcs-ckpt-dir", type=str, default="")
    p.add_argument("--wandb-project", type=str, default="")
    p.add_argument("--wandb-run-name", type=str, default="variant_b_stage2_v1")
    p.add_argument("--wandb-run-id", type=str, default="variant_b_stage2_v1")
    p.add_argument("--seed", type=int, default=2027)
    return p.parse_args()


def parse_lang_weights(spec: str) -> Optional[Dict[str, float]]:
    spec = spec.strip()
    if not spec:
        return None
    out: Dict[str, float] = {}
    for item in spec.split(","):
        item = item.strip()
        if not item or "=" not in item:
            continue
        k, v = item.split("=", 1)
        out[k.strip()] = float(v.strip())
    return out or None


def parse_curriculum_steps(spec: str) -> Tuple[int, int, int]:
    parts = [int(x.strip()) for x in spec.split(",") if x.strip()]
    if len(parts) != 3:
        raise ValueError(f"--curriculum-steps expects 3 comma-separated ints (K2,K4,K8), got {spec!r}")
    return parts[0], parts[1], parts[2]


def get_num_chunks_for_step(step: int, thresholds: Tuple[int, int, int]) -> int:
    s2, s4, s8 = thresholds
    if step < s2:
        return 1
    if step < s4:
        return 2
    if step < s8:
        return 4
    return 8


def setup_backend(requested: str):
    world_env = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if requested == "auto":
        if world_env > 1 and torch.cuda.is_available():
            backend = "cuda_ddp"
        elif torch.cuda.is_available():
            backend = "cuda_single"
        else:
            backend = "cpu"
    else:
        backend = requested

    if backend == "cuda_ddp":
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        return backend, device, dist.get_rank(), dist.get_world_size(), local_rank

    if backend == "cuda_single":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return backend, device, 0, 1, 0

    return "cpu", torch.device("cpu"), 0, 1, 0


def get_lr_mult(step: int, warmup_steps: int, max_steps: int, min_lr_ratio: float) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    if max_steps <= warmup_steps:
        return 1.0
    prog = min(1.0, float(step - warmup_steps) / float(max_steps - warmup_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * prog))
    return min_lr_ratio + (1.0 - min_lr_ratio) * cosine


def build_stage1_config(args: argparse.Namespace, stage0_manifest: Dict[str, Any]) -> VariantBConfig:
    base = PRESET_CONFIGS[args.preset]
    cfg = VariantBConfig(**base.to_dict())
    cfg.vocab_size = int(stage0_manifest["tokenizer"]["vocab_size"])
    cfg.zca_dim = int(stage0_manifest["zca_shape"][1])
    cfg.assess_target = "core_error"
    cfg.use_core_to_ar = False
    cfg.mask_min_ratio = 0.15
    cfg.mask_max_ratio = 0.90
    if args.seq_len > 0:
        cfg.seq_len = int(args.seq_len)
    return cfg


def _roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = y_true.astype(np.int64)
    pos = y_true == 1
    n_pos = int(pos.sum())
    n_neg = int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1, dtype=np.float64)
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _extract_concept_pool(batch_tokens: torch.Tensor, vocab_size: int, min_pool: int = 64) -> List[int]:
    """Collect unique non-special Tekken token IDs from current batch for D3 CLM episodes."""
    uniq = torch.unique(batch_tokens).cpu().tolist()
    # Skip lowest special token IDs (< 16) when possible
    pool = [int(t) for t in uniq if 16 <= int(t) < vocab_size]
    if len(pool) < min_pool:
        step = max(1, (vocab_size - 32) // min_pool)
        extra = [16 + (i * step) % max(1, vocab_size - 16) for i in range(min_pool)]
        seen = set(pool)
        for t in extra:
            if t not in seen:
                pool.append(t)
                seen.add(t)
            if len(pool) >= min_pool:
                break
    return pool


@torch.no_grad()
def run_stage2_val_eval(
    model: PlanDStage2Model,
    reader: Any,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    batch_size: int = 4,
    num_batches: int = 4,
) -> Dict[str, float]:
    """Comprehensive Stage 2 validation:
    1. Language & Code (`val_ar_<lang>`, `val_ppl_<lang>`, `val_diff50_<lang>`, `val_err_auc`).
    2. Anti-shortcut Core->AR bridge (`val_ablF`, `val_swpF`, `val_ablE`, `val_swpE`, `val_ablL`).
    3. Multi-Doc LSE-Monoid routing (`C=8`, `route_doc_hit_k1/k2`, `in/off_null_mass`, `in_vs_off`).
    4. Epistemic ClarityHead (`val_clarity_auroc`).
    5. D3 Quantum-Logic CLM (`AND R@1`, `OR`, `NOT win/viol`, `COMBO win`, `g_not_pos/neg`).
    """
    was_train = model.training
    model.eval()
    bb = model.backbone
    s2 = model.s2_cfg
    metrics: Dict[str, float] = {}
    amp_dev = "cuda" if device.type == "cuda" else "cpu"

    langs = reader.langs if hasattr(reader, "langs") else ["mix"]
    n_b = max(1, int(num_batches))

    err_y_all: List[np.ndarray] = []
    err_s_all: List[np.ndarray] = []
    bridge_batches: List[torch.Tensor] = []

    # --- 1. Per-language AR + Diff50 + B3 Error Assessor ---
    ar_means: List[float] = []
    for lang in langs:
        ar_vals: List[float] = []
        d50_vals: List[float] = []
        for b_idx in range(n_b):
            if hasattr(reader, "get_val_batch"):
                arr = reader.get_val_batch(lang, batch_size=batch_size, batch_idx=b_idx, num_batches=n_b)
            else:
                arr = reader.next_batch(batch_size)
            bt = torch.from_numpy(arr).to(device=device, dtype=torch.long)
            if b_idx < 2:
                bridge_batches.append(bt)
            B, Tp1 = bt.shape
            T = Tp1 - 1
            g50 = torch.Generator(device="cpu").manual_seed(1337 + b_idx)
            m50 = (torch.rand((B, T), generator=g50) < 0.50).to(device)
            with torch.amp.autocast(amp_dev, enabled=use_amp, dtype=amp_dtype):
                _, st = bb.forward_stage1(bt, mask_in_override=m50)
                # Re-run assessor score for pooled errAUC on same mask
                x_clean = bb._encode_tokens_to_core(bt[:, :T])
                x_m = torch.where(m50.unsqueeze(-1), bb.mask_vec.to(x_clean.dtype), x_clean)
                core_out = bb._run_core(x_m, prev_draft=None)
                diff_h = F.normalize(bb.core_to_lm(core_out).float(), dim=-1).to(core_out.dtype)
                diff_t = torch.where(m50, bt[:, :T], torch.full_like(bt[:, :T], -100))
                _, dst = bb.lm_head.forward_loss(diff_h, diff_t, return_s1_errors=True)
                a_log, _ = model._run_assessor_with_state(core_out)
            ar_vals.append(float(st["loss_ar"].item()))
            d50_vals.append(float(st["loss_diff"].item()))
            m_cpu = m50.cpu().numpy().reshape(-1)
            err_y_all.append(dst["s1_is_wrong"].cpu().numpy().reshape(-1)[m_cpu])
            err_s_all.append(a_log.float().cpu().numpy().reshape(-1)[m_cpu])

        l_ar = float(sum(ar_vals) / len(ar_vals))
        ar_means.append(l_ar)
        metrics[f"val_ar_{lang}"] = round(l_ar, 4)
        metrics[f"val_ppl_{lang}"] = round(math.exp(min(20.0, l_ar)), 2)
        metrics[f"val_diff50_{lang}"] = round(float(sum(d50_vals) / len(d50_vals)), 4)

    metrics["val_ar_avg"] = round(float(sum(ar_means) / max(1, len(ar_means))), 4)
    if err_y_all:
        auc = _roc_auc(np.concatenate(err_y_all), np.concatenate(err_s_all))
        if not math.isnan(auc):
            metrics["val_err_auc"] = round(auc, 4)

    # --- 2. Anti-Shortcut Core -> AR Bridge Evaluation (ADR 175 & 176) ---
    if bridge_batches:
        all_bt = torch.cat(bridge_batches, dim=0)  # (N_ev, T+1)
        N_ev, Tp1 = all_bt.shape
        T = Tp1 - 1
        split = max(16, min(T - 16, int(round(T * s2.prompt_split_frac))))
        n_slots = max(8, split // max(1, s2.compress_ratio))

        pos_y = torch.arange(1, T + 1, device=device)
        m_full = pos_y >= split
        m_early = (pos_y >= split) & (pos_y < min(T + 1, split + 16))
        m_late = pos_y >= max(split, T + 1 - 64)

        sums = {"tf": 0.0, "zf": 0.0, "sf": 0.0, "te": 0.0, "ze": 0.0, "se": 0.0, "tl": 0.0, "zl": 0.0}
        tot_n = 0
        all_cards: List[torch.Tensor] = []
        all_a_mean: List[torch.Tensor] = []

        for s in range(0, N_ev, batch_size):
            bt = all_bt[s : s + batch_size]
            B = bt.shape[0]
            if B < 2:
                continue
            x_ar = bt[:, :T]
            y_ar = bt[:, 1:]
            hide_all = torch.ones((B,), dtype=torch.bool, device=device)
            with torch.amp.autocast(amp_dev, enabled=use_amp, dtype=amp_dtype):
                x_p = bb._encode_tokens_to_core(bt[:, :split])
                p_out = bb._run_core(x_p, prev_draft=None)
                card_5x, _ = hybrid_mp_lev_chunks(p_out, p_out, n_slots=n_slots, lev_frac=s2.lev_frac)
                all_cards.append(card_5x.float())

                # Assessor state for ClarityHead eval
                x_cl = bb._encode_tokens_to_core(x_ar)
                core_cl = bb._run_core(x_cl, prev_draft=None)
                _, a_st = model._run_assessor_with_state(core_cl)
                all_a_mean.append(a_st.mean(dim=1).float())

                chunks_true = card_5x.unsqueeze(1)
                chunks_swap = torch.roll(card_5x, shifts=1, dims=0).unsqueeze(1)

                ar_t, _ = model._run_ar_with_bridge(x_ar, chunks_true, split, hide_all, cond_mode="true", top_k=1)
                ar_z, _ = model._run_ar_with_bridge(x_ar, chunks_true, split, hide_all, cond_mode="zero", top_k=1)
                ar_s, _ = model._run_ar_with_bridge(x_ar, chunks_swap, split, hide_all, cond_mode="true", top_k=1)

                def _ar_nll(h: torch.Tensor, mask_1d: torch.Tensor) -> float:
                    yt = torch.where(mask_1d.unsqueeze(0).expand(B, -1), y_ar, torch.full_like(y_ar, -100))
                    lv, _ = bb.lm_head.forward_loss(h, yt)
                    return float(lv.item())

                sums["tf"] += _ar_nll(ar_t, m_full) * B
                sums["zf"] += _ar_nll(ar_z, m_full) * B
                sums["sf"] += _ar_nll(ar_s, m_full) * B
                sums["te"] += _ar_nll(ar_t, m_early) * B
                sums["ze"] += _ar_nll(ar_z, m_early) * B
                sums["se"] += _ar_nll(ar_s, m_early) * B
                sums["tl"] += _ar_nll(ar_t, m_late) * B
                sums["zl"] += _ar_nll(ar_z, m_late) * B
                tot_n += B

        if tot_n > 0:
            for k in sums:
                sums[k] /= float(tot_n)
            metrics["val_bridge_ar_true"] = round(sums["tf"], 4)
            metrics["val_ablF"] = round(sums["zf"] - sums["tf"], 4)
            metrics["val_swpF"] = round(sums["sf"] - sums["tf"], 4)
            metrics["val_ablE"] = round(sums["ze"] - sums["te"], 4)
            metrics["val_swpE"] = round(sums["se"] - sums["te"], 4)
            metrics["val_ablL"] = round(sums["zl"] - sums["tl"], 4)
            metrics["bridge_gate"] = round(float(model.lse_bridge.gate.detach().item()), 4)

        # --- 3 & 4. Multi-Doc LSE-Monoid Routing (C=min(8, N_pool)) & ClarityHead AUROC ---
        if all_cards and sum(c.shape[0] for c in all_cards) >= 4:
            card_bank = torch.cat(all_cards, dim=0)     # (M, A, d_core)
            a_bank = torch.cat(all_a_mean, dim=0)       # (M, d_assess)
            M_bank = card_bank.shape[0]
            C_ev = min(8, M_bank - 1)
            n_eval_md = min(M_bank, 16)
            bt_md = all_bt[:n_eval_md]
            x_ar_md = bt_md[:, :T]
            hide_md = torch.ones((n_eval_md,), dtype=torch.bool, device=device)

            g_md = torch.Generator(device="cpu").manual_seed(2027)
            chunks_in = torch.empty((n_eval_md, C_ev, card_bank.shape[1], card_bank.shape[2]), device=device, dtype=card_bank.dtype)
            chunks_off = torch.empty_like(chunks_in)
            true_idx_md = torch.zeros((n_eval_md,), dtype=torch.long, device=device)
            for i in range(n_eval_md):
                others = [j for j in range(M_bank) if j != i]
                perm = torch.randperm(len(others), generator=g_md)[:C_ev].tolist()
                sel = [others[p] for p in perm]
                for c_i in range(C_ev):
                    chunks_off[i, c_i] = card_bank[sel[c_i]]
                chunks_in[i] = chunks_off[i]
                t_pos = i % C_ev
                chunks_in[i, t_pos] = card_bank[i]
                true_idx_md[i] = t_pos

            hit1_l, hit2_l = [], []
            in_null_l, off_null_l = [], []
            in_margin_l, off_margin_l = [], []
            cl_y_l, cl_s_l = [], []

            for s in range(0, n_eval_md, batch_size):
                e = min(n_eval_md, s + batch_size)
                with torch.amp.autocast(amp_dev, enabled=use_amp, dtype=amp_dtype):
                    _, aux_in = model._run_ar_with_bridge(x_ar_md[s:e], chunks_in[s:e], split, hide_md[s:e], cond_mode="true", top_k=s2.lse_top_k)
                    _, aux_off = model._run_ar_with_bridge(x_ar_md[s:e], chunks_off[s:e], split, hide_md[s:e], cond_mode="true", top_k=s2.lse_top_k)

                cs_in = aux_in["chunk_scores"]
                ns_in = aux_in["null_score"]
                cs_off = aux_off["chunk_scores"]
                ns_off = aux_off["null_score"]
                t_sub = true_idx_md[s:e]

                top1 = cs_in.argmax(dim=-1)
                top2 = torch.topk(cs_in, k=min(2, C_ev), dim=-1).indices
                hit1_l.append((top1 == t_sub).float().cpu().numpy())
                hit2_l.append((top2 == t_sub.unsqueeze(1)).any(dim=-1).float().cpu().numpy())
                in_null_l.append(aux_in["null_mass"].cpu().numpy())
                off_null_l.append(aux_off["null_mass"].cpu().numpy())
                in_margin_l.append((cs_in.max(dim=-1).values - ns_in).cpu().numpy())
                off_margin_l.append((cs_off.max(dim=-1).values - ns_off).cpu().numpy())

                # ClarityHead scores: present_fact (y=0) vs missing_fact (y=1)
                f_in = compute_clm_clarity_features(cs_in, ns_in)
                f_off = compute_clm_clarity_features(cs_off, ns_off)
                c_in = model.clarity_head(a_bank[s:e], f_in)
                c_off = model.clarity_head(a_bank[s:e], f_off)
                cl_y_l.append(np.zeros(e - s, dtype=np.int64))
                cl_y_l.append(np.ones(e - s, dtype=np.int64))
                cl_s_l.append(c_in.float().cpu().numpy())
                cl_s_l.append(c_off.float().cpu().numpy())

            metrics["val_route_doc_hit_k1"] = round(float(np.concatenate(hit1_l).mean()), 4)
            metrics["val_route_doc_hit_k2"] = round(float(np.concatenate(hit2_l).mean()), 4)
            metrics["val_in_null_mass"] = round(float(np.concatenate(in_null_l).mean()), 4)
            metrics["val_off_null_mass"] = round(float(np.concatenate(off_null_l).mean()), 4)
            metrics["val_in_vs_off"] = round(
                float(np.concatenate(in_margin_l).mean() - np.concatenate(off_margin_l).mean()), 4
            )
            cl_auc = _roc_auc(np.concatenate(cl_y_l), np.concatenate(cl_s_l))
            if not math.isnan(cl_auc):
                metrics["val_clarity_auroc"] = round(cl_auc, 4)

    # --- 5. D3 Quantum-Logic CLM Benchmark (deterministic held-out suite) ---
    d3_rng = random.Random(777)
    V = bb.cfg.vocab_size
    stride_v = max(1, (V - 64) // 256)
    eval_pool = [32 + (i * stride_v) % max(1, V - 32) for i in range(min(256, max(32, V - 32)))]
    ep = build_d3_episodes_from_pool(
        concept_pool=eval_pool,
        s_bank_zca=bb.s_bank_zca,
        batch_size=64,
        seq_len=s2.d3_seq_len,
        num_axes=s2.d3_num_axes,
        rng=d3_rng,
        device=device,
    )
    with torch.amp.autocast(amp_dev, enabled=use_amp, dtype=amp_dtype):
        op_ids = ep["op_ids"]
        tok_ids = ep["tok_ids"]
        is_c = ep["is_concept"]
        mask_pos = ep["mask_pos"]
        x_tok = bb._encode_tokens_to_core(tok_ids)
        x_op = model.d3_head.op_emb(op_ids).to(x_tok.dtype)
        h_seq = bb._run_core(torch.where(is_c.unsqueeze(-1), x_tok, x_op), prev_draft=None)
        z = h_seq[torch.arange(op_ids.shape[0], device=device), mask_pos]
        s_seq = torch.where(
            is_c.unsqueeze(-1),
            bb.s_bank_zca[tok_ids],
            torch.zeros((op_ids.shape[0], op_ids.shape[1], bb.cfg.zca_dim), device=device, dtype=bb.s_bank_zca.dtype),
        )
        u, a, u_neg, g_not, alpha_or, _, _ = model.d3_head(z, h_seq, s_seq, is_c)
        sc = grassmann_logic_scores_candidates(u, a, u_neg, g_not, alpha_or, ep["cand_frames"])

    pred = sc.argmax(dim=-1)
    qt = ep["q_types"]
    has_not = ep["has_not"] > 0.5
    if (qt == 0).any():
        metrics["val_d3_and_r1"] = round(float((pred[qt == 0] == 0).float().mean().item()), 4)
    if (qt == 1).any():
        metrics["val_d3_or_rec"] = round(float((pred[qt == 1] == 0).float().mean().item()), 4)
    if (qt == 2).any():
        metrics["val_d3_not_win"] = round(float((pred[qt == 2] == 0).float().mean().item()), 4)
    if has_not.any():
        metrics["val_d3_not_viol"] = round(float((pred[has_not] == 1).float().mean().item()), 4)
        metrics["val_d3_g_not_pos"] = round(float(g_not[has_not].mean().item()), 4)
    if (~has_not).any():
        metrics["val_d3_g_not_neg"] = round(float(g_not[~has_not].mean().item()), 4)
    if (qt == 3).any():
        metrics["val_d3_combo_win"] = round(float((pred[qt == 3] == 0).float().mean().item()), 4)

    if was_train:
        model.train()
    return metrics


def main() -> None:
    args = parse_args()
    backend, device, rank, world_size, local_rank = setup_backend(args.backend)
    is_main = rank == 0

    torch.manual_seed(args.seed + rank)
    py_rng = random.Random(args.seed + 1000 + rank)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed + rank)

    curriculum_thresholds = parse_curriculum_steps(args.curriculum_steps)
    lang_weights = parse_lang_weights(args.lang_weights)

    out_dir = Path(args.out_dir)
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
        if args.gcs_ckpt_dir or args.wandb_project:
            cloud_state = setup_cloud_secrets()
            print(f"[cloud] {cloud_state}", flush=True)
        # Pull Stage 2 latest.pt from GCS on rank 0 before resume check
        if args.resume == "auto" and args.gcs_ckpt_dir:
            local_latest = out_dir / "latest.pt"
            if not local_latest.exists():
                gcs_latest = args.gcs_ckpt_dir.rstrip("/") + "/latest.pt"
                download_from_gcs(gcs_latest, local_latest)
    if backend == "cuda_ddp":
        dist.barrier()

    stage0_dir = Path(args.stage0_dir)
    s0_manifest = json.loads((stage0_dir / "stage0_manifest.json").read_text(encoding="utf-8"))
    cfg = build_stage1_config(args, s0_manifest)
    s2_cfg = Stage2Config(lse_top_k=args.lse_top_k, d3_batch_size=args.d3_batch_size)

    stage1_cfg_hash = compute_config_hash(
        {
            "variant_b": cfg.to_dict(),
            "stage0_hash": s0_manifest["config_hash"],
            "tokenizer_hash": s0_manifest["tokenizer"]["tokenizer_hash"],
        }
    )
    stage2_cfg_hash = compute_config_hash(
        {
            "stage1_cfg_hash": stage1_cfg_hash,
            "stage2": s2_cfg.to_dict(),
        }
    )

    partition = load_partition(stage0_dir / "outlier_c2f_partition.pt")
    zca_obj = torch.load(stage0_dir / "s_bank_zca.pt", map_location="cpu", weights_only=False)
    s_bank_zca = zca_obj["s_bank"]

    backbone = PlanDVariantBModel(cfg=cfg, partition=partition, s_bank_zca=s_bank_zca)
    model = PlanDStage2Model(backbone=backbone, s2_cfg=s2_cfg)
    pcount = model.param_count_breakdown()

    if args.no_interleave:
        reader: Any = ShardCursorReader(
            shard_dir=args.data_dir,
            seq_len=cfg.seq_len,
            expected_tokenizer_hash=s0_manifest["tokenizer"]["tokenizer_hash"],
        )
    else:
        reader = InterleavedShardReader(
            shard_dir=args.data_dir,
            seq_len=cfg.seq_len,
            expected_tokenizer_hash=s0_manifest["tokenizer"]["tokenizer_hash"],
            lang_weights=lang_weights,
            shuffle_all_cs=not args.no_shuffle_all_cs,
        )

    # Resolve Stage 2 resume vs fresh start from Stage 1 checkpoint
    resume_path: Optional[Path] = None
    if args.resume == "auto":
        cand = out_dir / "latest.pt"
        if cand.exists():
            resume_path = cand
    elif args.resume != "none":
        resume_path = Path(args.resume)

    global_step = 0
    tokens_seen = 0
    stage1_meta_origin: Dict[str, Any] = {}
    opt_state_to_load: Optional[Dict[str, Any]] = None

    if resume_path is not None and resume_path.exists():
        info = load_portable_checkpoint(
            resume_path,
            model=model,
            optimizer=None,
            expected_config_hash=stage2_cfg_hash,
            strict=True,
            return_optimizer_state=True,
        )
        global_step = int(info["global_step"])
        tokens_seen = int(info["tokens_seen"])
        reader.load_state(info["cursor"])
        opt_state_to_load = info.get("optimizer_state")
        stage1_meta_origin = info.get("meta", {}).get("stage1_origin", {})
        if is_main:
            print(
                f"[resume:stage2] loaded {resume_path} | step={global_step} "
                f"tokens={tokens_seen:,} cursor={info['cursor']}",
                flush=True,
            )
    elif args.init_stage1_ckpt:
        s1_path = Path(args.init_stage1_ckpt)
        if not s1_path.exists():
            raise FileNotFoundError(f"--init-stage1-ckpt not found: {s1_path}")
        s1_info = load_portable_checkpoint(
            s1_path,
            model=model.backbone,
            optimizer=None,
            expected_config_hash=stage1_cfg_hash,
            strict=True,
        )
        stage1_meta_origin = {
            "ckpt_name": s1_path.name,
            "stage1_step": int(s1_info["global_step"]),
            "stage1_tokens_seen": int(s1_info["tokens_seen"]),
            "stage1_cfg_hash": s1_info["config_hash"],
        }
        if is_main:
            print(
                f"[init:stage1] loaded {s1_path} strictly into backbone | "
                f"stage1_step={s1_info['global_step']} stage1_tokens={s1_info['tokens_seen']:,} "
                f"cfg_hash={s1_info['config_hash']} missing={len(s1_info['missing_keys'])} "
                f"unexpected={len(s1_info['unexpected_keys'])}",
                flush=True,
            )
    else:
        if is_main:
            print("[init:scratch] No Stage 2 resume and no --init-stage1-ckpt (smoke/scratch mode).", flush=True)

    # Ensure master weights are strictly float32 before moving to device
    model = model.float().to(device)
    optimizer = torch.optim.AdamW(
        model.param_groups(
            lr_backbone=args.lr_backbone,
            lr_adapters=args.lr_adapters,
            weight_decay=args.weight_decay,
        ),
        betas=(0.9, 0.95),
    )
    if opt_state_to_load is not None:
        optimizer.load_state_dict(opt_state_to_load)

    if backend == "cuda_ddp":
        model_train: torch.nn.Module = DDP(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=True,
        )
    else:
        model_train = model

    use_amp = device.type == "cuda" and args.precision in ("fp16", "bf16")
    amp_dtype = torch.float16 if args.precision == "fp16" else torch.bfloat16
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and args.precision == "fp16"))

    eff_batch_seqs = args.micro_batch * args.grad_accum * world_size
    eff_batch_toks = eff_batch_seqs * cfg.seq_len

    wandb_run = None
    if is_main:
        print("=" * 80, flush=True)
        print(
            f"Plan D Variant B Stage 2 | preset={args.preset} backend={backend} "
            f"world={world_size} precision={args.precision}",
            flush=True,
        )
        print(
            f"Params: total={pcount['total']:,} | backbone={pcount['backbone']:,} | "
            f"stage2_new={pcount['stage2_new']:,} (lse={pcount['lse_bridge']:,}, "
            f"d3={pcount['d3_head']:,}, clarity={pcount['clarity_head']:,})",
            flush=True,
        )
        print(
            f"Effective batch: {eff_batch_seqs} seqs ({eff_batch_toks:,} tok/step) | "
            f"LR backbone={args.lr_backbone} adapters={args.lr_adapters} | "
            f"EMA_CENTROID=OFF (ADR 177/178) | curriculum={curriculum_thresholds}",
            flush=True,
        )
        if hasattr(reader, "langs"):
            l_str = {l: round(float(p), 3) for l, p in zip(reader.langs, reader.probs)}
            print(f"Interleaved langs={l_str} shuffle_all_cs={not args.no_shuffle_all_cs}", flush=True)
        print(f"Stage 2 cfg_hash={stage2_cfg_hash} | out_dir={out_dir}", flush=True)
        print("=" * 80, flush=True)

        if args.wandb_project:
            wandb_run = init_wandb_safe(
                project=args.wandb_project,
                run_name=args.wandb_run_name or f"planD_s2_{args.preset}",
                run_id=args.wandb_run_id or None,
                config={
                    "stage": "stage2",
                    "preset": args.preset,
                    "backend": backend,
                    "precision": args.precision,
                    "world_size": world_size,
                    "micro_batch": args.micro_batch,
                    "grad_accum": args.grad_accum,
                    "eff_batch_toks": eff_batch_toks,
                    "lr_backbone": args.lr_backbone,
                    "lr_adapters": args.lr_adapters,
                    "warmup_steps": args.warmup_steps,
                    "max_steps": args.max_steps,
                    "curriculum_steps": args.curriculum_steps,
                    "ema_centroid_every": 0,
                    "stage2_cfg_hash": stage2_cfg_hash,
                    "stage1_origin": stage1_meta_origin,
                    "params": pcount,
                    "s2_cfg": s2_cfg.to_dict(),
                },
            )

    # Pull prior metrics log from GCS on resume if present
    metrics_path = out_dir / "train_metrics.jsonl"
    if is_main and args.gcs_ckpt_dir and not metrics_path.exists():
        download_from_gcs(args.gcs_ckpt_dir.rstrip("/") + "/train_metrics.jsonl", metrics_path)

    # Rolling distractor card buffer across micro-batches (so C=8 works cleanly even at micro_batch=2)
    card_ring: Deque[torch.Tensor] = deque(maxlen=16)

    start_time = time.perf_counter()
    step_t0 = start_time
    model_train.train()

    # Optional initial eval on step 0 to record Stage 1 baseline in Stage 2 metrics
    if args.eval_every > 0 and global_step == 0:
        if is_main:
            ev0 = run_stage2_val_eval(
                unwrap_model(model_train),
                reader,
                device=device,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
                batch_size=max(2, args.micro_batch),
                num_batches=args.eval_batches,
            )
            print(f"[val step=0] {json.dumps(ev0, ensure_ascii=False)}", flush=True)
            row0 = {"step": 0, "tokens_seen": 0, **ev0}
            with open(metrics_path, "a", encoding="utf-8") as mf:
                mf.write(json.dumps(row0, ensure_ascii=False) + "\n")
            if wandb_run is not None:
                wandb_run.log(ev0, step=0)
        if backend == "cuda_ddp":
            dist.barrier()

    while global_step < args.max_steps:
        if args.max_tokens > 0 and tokens_seen >= args.max_tokens:
            if is_main:
                print(f"[stop] reached max_tokens={args.max_tokens:,}", flush=True)
            break
        if args.max_minutes > 0 and (time.perf_counter() - start_time) >= args.max_minutes * 60.0:
            if is_main:
                print(f"[stop] reached graceful time limit {args.max_minutes} min", flush=True)
            break

        lr_mult = get_lr_mult(global_step, args.warmup_steps, args.max_steps, args.min_lr_ratio)
        lr_bb = args.lr_backbone * lr_mult
        lr_ad = args.lr_adapters * lr_mult
        optimizer.param_groups[0]["lr"] = lr_bb
        optimizer.param_groups[1]["lr"] = lr_ad

        num_chunks = get_num_chunks_for_step(global_step, curriculum_thresholds)

        optimizer.zero_grad(set_to_none=True)
        accum_stats: Dict[str, float] = {}
        d3_ran = False

        for ac in range(args.grad_accum):
            # Advance each rank deterministically on disjoint slices
            batch_np = None
            for r in range(world_size):
                arr = reader.next_batch(args.micro_batch)
                if r == rank:
                    batch_np = arr
            assert batch_np is not None
            batch_t = torch.from_numpy(batch_np).to(device=device, dtype=torch.long, non_blocking=True)

            # Build D3 episode on the last micro-step of grad_accum (1 D3 mini-batch per optimizer step)
            d3_ep = None
            if ac == args.grad_accum - 1:
                pool = _extract_concept_pool(batch_t, cfg.vocab_size, min_pool=64)
                d3_ep = build_d3_episodes_from_pool(
                    concept_pool=pool,
                    s_bank_zca=unwrap_model(model_train).backbone.s_bank_zca,
                    batch_size=s2_cfg.d3_batch_size,
                    seq_len=s2_cfg.d3_seq_len,
                    num_axes=s2_cfg.d3_num_axes,
                    rng=py_rng,
                    device=device,
                )
                d3_ran = True

            dist_pool = torch.cat(list(card_ring), dim=0) if card_ring else None

            sync_ctx = (
                model_train.no_sync()
                if (backend == "cuda_ddp" and ac < args.grad_accum - 1)
                else contextlib.nullcontext()
            )
            with sync_ctx:
                with torch.amp.autocast("cuda" if device.type == "cuda" else "cpu", enabled=use_amp, dtype=amp_dtype):
                    d3_w_mult = float(args.grad_accum) if d3_ep is not None else 1.0
                    if backend == "cuda_ddp":
                        loss, stats, card_det = model_train(
                            batch_t,
                            num_chunks=num_chunks,
                            distractor_pool=dist_pool,
                            d3_episodes=d3_ep,
                            rng=py_rng,
                            d3_weight_mult=d3_w_mult,
                        )
                    else:
                        loss, stats, card_det = unwrap_model(model_train).forward_stage2(
                            batch_t,
                            num_chunks=num_chunks,
                            distractor_pool=dist_pool,
                            d3_episodes=d3_ep,
                            rng=py_rng,
                            d3_weight_mult=d3_w_mult,
                        )
                    loss_scaled = loss / float(args.grad_accum)

                if scaler.is_enabled():
                    scaler.scale(loss_scaled).backward()
                else:
                    loss_scaled.backward()

            # Update rolling distractor ring buffer (on device, tiny ~1 MB)
            card_ring.append(card_det.detach())

            for k, v in stats.items():
                val = float(v.item())
                if k.startswith("d3_") or k.startswith("loss_d3"):
                    if d3_ep is not None:
                        accum_stats[k] = val
                else:
                    accum_stats[k] = accum_stats.get(k, 0.0) + val / float(args.grad_accum)

        if scaler.is_enabled():
            scaler.unscale_(optimizer)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model_train.parameters(), args.grad_clip).item())
            scaler.step(optimizer)
            scaler.update()
        else:
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model_train.parameters(), args.grad_clip).item())
            optimizer.step()

        global_step += 1
        tokens_seen += eff_batch_toks

        if is_main and (global_step % args.log_every == 0 or global_step == 1):
            dt = max(1e-6, time.perf_counter() - step_t0)
            steps_span = 1 if global_step == 1 else args.log_every
            tok_s = (steps_span * eff_batch_toks) / dt
            step_t0 = time.perf_counter()
            row: Dict[str, Any] = {
                "step": global_step,
                "tokens_seen": tokens_seen,
                "num_chunks": num_chunks,
                "lr_bb": round(lr_bb, 8),
                "lr_ad": round(lr_ad, 8),
                "grad_norm": round(grad_norm, 4),
                "tok_per_sec": round(tok_s, 1),
                "elapsed_min": round((time.perf_counter() - start_time) / 60.0, 2),
            }
            for k, v in accum_stats.items():
                row[k] = round(v, 4)

            print(
                f"step={global_step:6d} K={num_chunks} tok={tokens_seen/1e6:7.2f}M | "
                f"tot={row.get('loss_total', 0):.3f} brAR={row.get('loss_bridge_ar', 0):.3f} "
                f"diff={row.get('loss_diff_s1', 0):.3f} rt={row.get('loss_route', 0):.3f} "
                f"rtHit={row.get('route_hit', 0):.2f} d3={row.get('loss_d3', 0):.3f} "
                f"d3Acc={row.get('d3_acc', 0):.2f} notV={row.get('d3_not_viol', 0):.2f} "
                f"cl={row.get('loss_clarity', 0):.3f} gate={row.get('bridge_gate', 0):.3f} | "
                f"{tok_s:6.0f} tok/s",
                flush=True,
            )
            with open(metrics_path, "a", encoding="utf-8") as mf:
                mf.write(json.dumps(row, ensure_ascii=False) + "\n")
            if wandb_run is not None:
                wandb_run.log(row, step=global_step)

        if args.eval_every > 0 and global_step % args.eval_every == 0:
            if is_main:
                ev = run_stage2_val_eval(
                    unwrap_model(model_train),
                    reader,
                    device=device,
                    use_amp=use_amp,
                    amp_dtype=amp_dtype,
                    batch_size=max(2, args.micro_batch),
                    num_batches=args.eval_batches,
                )
                print(f"[val step={global_step}] {json.dumps(ev, ensure_ascii=False)}", flush=True)
                ev_row = {"step": global_step, "tokens_seen": tokens_seen, **ev}
                with open(metrics_path, "a", encoding="utf-8") as mf:
                    mf.write(json.dumps(ev_row, ensure_ascii=False) + "\n")
                if wandb_run is not None:
                    wandb_run.log(ev, step=global_step)
            if backend == "cuda_ddp":
                dist.barrier()

        if is_main and global_step % args.save_every == 0:
            ckpt_p = save_portable_checkpoint(
                out_dir / "latest.pt",
                model=model_train,
                optimizer=optimizer,
                global_step=global_step,
                tokens_seen=tokens_seen,
                stage="stage2",
                cursor=reader.state(),
                config_hash=stage2_cfg_hash,
                meta={
                    "preset": args.preset,
                    "backend": backend,
                    "num_chunks": num_chunks,
                    "stage1_origin": stage1_meta_origin,
                },
            )
            print(f"[ckpt] saved {ckpt_p} (step={global_step})", flush=True)
            if args.gcs_ckpt_dir:
                sync_to_gcs(ckpt_p, args.gcs_ckpt_dir)
                sync_to_gcs(metrics_path, args.gcs_ckpt_dir)

        if is_main and args.snapshot_every > 0 and global_step % args.snapshot_every == 0:
            snap_p = save_portable_checkpoint(
                out_dir / f"step_{global_step}.pt",
                model=model_train,
                optimizer=None,
                global_step=global_step,
                tokens_seen=tokens_seen,
                stage="stage2",
                cursor=reader.state(),
                config_hash=stage2_cfg_hash,
                meta={
                    "preset": args.preset,
                    "backend": backend,
                    "snapshot": True,
                    "num_chunks": num_chunks,
                    "stage1_origin": stage1_meta_origin,
                },
                cast_model_fp16=True,
            )
            print(f"[snapshot] saved {snap_p} (fp16 weights-only)", flush=True)
            if args.gcs_ckpt_dir:
                if sync_to_gcs(snap_p, args.gcs_ckpt_dir):
                    # Keep Kaggle /kaggle/working disk clean once safely uploaded to GCS
                    try:
                        snap_p.unlink()
                    except OSError:
                        pass

    # Final graceful save
    if is_main:
        final_p = save_portable_checkpoint(
            out_dir / "latest.pt",
            model=model_train,
            optimizer=optimizer,
            global_step=global_step,
            tokens_seen=tokens_seen,
            stage="stage2",
            cursor=reader.state(),
            config_hash=stage2_cfg_hash,
            meta={
                "preset": args.preset,
                "backend": backend,
                "final": True,
                "stage1_origin": stage1_meta_origin,
            },
        )
        print(
            f"[done] step={global_step} tokens={tokens_seen:,} "
            f"elapsed={(time.perf_counter() - start_time)/60.0:.2f}m | saved={final_p}",
            flush=True,
        )
        if args.gcs_ckpt_dir:
            sync_to_gcs(final_p, args.gcs_ckpt_dir)
            sync_to_gcs(metrics_path, args.gcs_ckpt_dir)
        if wandb_run is not None:
            wandb_run.finish()

    if backend == "cuda_ddp":
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
