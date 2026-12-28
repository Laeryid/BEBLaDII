"""Portable Stage 1 / 0.5B smoke-run trainer for Plan D Variant B.

Supports three execution backends with identical portable CPU checkpoints:
  - cuda_single : Colab T4 / single GPU (or CPU fallback for local tests)
  - cuda_ddp    : Kaggle 2xT4 via `torchrun --nproc_per_node=2`
  - xla         : Future Kaggle TPU Phase 1 run (enabled only after green smoke-run)

Features:
  - Reads unified uint32 binary shards (`manifest.json` + `*.bin`) from any
    `--data-dir` (Kaggle Dataset `/kaggle/input/...` or GCS-synced folder).
  - Exact deterministic resume (`global_step`, `tokens_seen`, `cursor`).
  - Graceful `--max-minutes` stop that saves `latest.pt` before Kaggle 9h timeout.
  - JSONL metrics log (`loss_total`, `loss_diff`, `loss_ar`, `loss_s1`, `loss_s2`,
    `tail_frac`, `ppl_ar`, `tok_per_sec`).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from storage.components.plan_d import (  # noqa: E402
    PRESET_CONFIGS,
    InterleavedShardReader,
    PlanDVariantBModel,
    ShardCursorReader,
    VariantBConfig,
    compute_config_hash,
    download_from_gcs,
    init_wandb_safe,
    load_partition,
    load_portable_checkpoint,
    save_portable_checkpoint,
    setup_cloud_secrets,
    sync_to_gcs,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Plan D Variant B — Portable Trainer")
    p.add_argument("--preset", choices=list(PRESET_CONFIGS.keys()), default="smoke_mid")
    p.add_argument("--stage0-dir", type=str, required=True, help="Dir with stage0_manifest.json")
    p.add_argument("--data-dir", type=str, required=True, help="Dir with shard manifest.json & *.bin")
    p.add_argument("--out-dir", type=str, required=True, help="Output dir for checkpoints & logs")
    p.add_argument("--backend", choices=["auto", "cuda_single", "cuda_ddp", "xla", "cpu"], default="auto")
    p.add_argument("--precision", choices=["fp32", "fp16", "bf16"], default="fp16")
    p.add_argument("--micro-batch", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=0, help="Override preset seq_len if > 0")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--warmup-steps", type=int, default=200)
    p.add_argument("--max-steps", type=int, default=1000)
    p.add_argument("--max-tokens", type=int, default=0, help="Stop once tokens_seen >= max_tokens (if > 0)")
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--eval-every", type=int, default=500, help="Run held-out EN/RU/CS val eval every N steps (0=off)")
    p.add_argument("--snapshot-every", type=int, default=2500, help="Save versioned step_N.pt every N steps (0=off)")
    p.add_argument("--ema-centroid-every", type=int, default=100, help="Sync OutlierC2FLMHead C_weight EMA every N steps (0=off)")
    p.add_argument("--no-interleave", action="store_true", help="Disable multi-language interleaved shard reading")
    p.add_argument("--max-minutes", type=float, default=0.0, help="Graceful stop before session limit")
    p.add_argument("--resume", type=str, default="none", help="'none', 'auto', or path to .pt ckpt")
    p.add_argument("--gcs-ckpt-dir", type=str, default="", help="Optional gs://bucket/prefix for checkpoint sync")
    p.add_argument("--wandb-project", type=str, default="", help="Optional W&B project name")
    p.add_argument("--wandb-run-name", type=str, default="", help="Optional W&B run name")
    p.add_argument("--wandb-run-id", type=str, default="", help="Optional W&B run id for resume across sessions")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def setup_backend(requested: str):
    """Detect device, rank, world_size, and active backend."""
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
        return backend, device, dist.get_rank(), dist.get_world_size(), local_rank, None

    if backend == "cuda_single":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return backend, device, 0, 1, 0, None

    if backend == "xla":
        import torch_xla.core.xla_model as xm  # type: ignore

        device = xm.xla_device()
        return backend, device, xm.get_ordinal(), xm.xrt_world_size(), 0, xm

    return "cpu", torch.device("cpu"), 0, 1, 0, None


def get_lr_mult(step: int, warmup_steps: int, max_steps: int, min_lr_ratio: float) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    if max_steps <= warmup_steps:
        return 1.0
    prog = min(1.0, float(step - warmup_steps) / float(max_steps - warmup_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * prog))
    return min_lr_ratio + (1.0 - min_lr_ratio) * cosine


def build_config(args: argparse.Namespace, stage0_manifest: Dict[str, Any]) -> VariantBConfig:
    base = PRESET_CONFIGS[args.preset]
    cfg = VariantBConfig(**base.to_dict())
    cfg.vocab_size = int(stage0_manifest["tokenizer"]["vocab_size"])
    cfg.zca_dim = int(stage0_manifest["zca_shape"][1])
    if args.seq_len > 0:
        cfg.seq_len = int(args.seq_len)
    return cfg


@torch.no_grad()
def run_val_eval(
    model: PlanDVariantBModel,
    reader: InterleavedShardReader,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    batch_size: int = 4,
    num_batches: int = 8,
) -> Dict[str, float]:
    """Fixed held-out EN/RU/CS/CZ evaluation (leak-free AR + partial diff, spaced windows)."""
    was_train = model.training
    model.eval()
    metrics: Dict[str, float] = {}
    n_b = max(1, int(num_batches))
    for lang in reader.langs:
        ar_vals = []
        d50_vals = []
        d85_vals = []
        for b_idx in range(n_b):
            arr = reader.get_val_batch(lang, batch_size=batch_size, batch_idx=b_idx, num_batches=n_b)
            bt = torch.from_numpy(arr).to(device=device, dtype=torch.long)
            B, T_plus = bt.shape
            T = T_plus - 1
            g50 = torch.Generator(device=device).manual_seed(1337 + b_idx)
            g85 = torch.Generator(device=device).manual_seed(7331 + b_idx)
            m50 = torch.rand((B, T), generator=g50, device=device) < 0.50
            m85 = torch.rand((B, T), generator=g85, device=device) < 0.85
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                _, s_p50 = model.forward_stage1(bt, mask_in_override=m50)
                _, s_p85 = model.forward_stage1(bt, mask_in_override=m85)
            ar_vals.append(float(s_p50["loss_ar"].item()))
            d50_vals.append(float(s_p50["loss_diff"].item()))
            d85_vals.append(float(s_p85["loss_diff"].item()))
        l_ar = float(sum(ar_vals) / len(ar_vals))
        metrics[f"val_ar_{lang}"] = round(l_ar, 4)
        metrics[f"val_ppl_{lang}"] = round(math.exp(min(20.0, l_ar)), 2)
        metrics[f"val_diff50_{lang}"] = round(float(sum(d50_vals) / len(d50_vals)), 4)
        metrics[f"val_diff85_{lang}"] = round(float(sum(d85_vals) / len(d85_vals)), 4)
    if was_train:
        model.train()
    return metrics


def main() -> None:
    args = parse_args()
    backend, device, rank, world_size, local_rank, xm = setup_backend(args.backend)
    is_main = rank == 0

    torch.manual_seed(args.seed + rank)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed + rank)

    out_dir = Path(args.out_dir)
    cloud_state = {"has_wandb_key": False, "has_gcp_creds": False}
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
        if args.gcs_ckpt_dir or args.wandb_project:
            cloud_state = setup_cloud_secrets()
            print(f"[cloud] {cloud_state}", flush=True)

    # Pull latest.pt from GCS on rank 0 before all ranks resume
    if is_main and args.resume == "auto" and args.gcs_ckpt_dir:
        local_latest = out_dir / "latest.pt"
        if not local_latest.exists():
            gcs_latest = args.gcs_ckpt_dir.rstrip("/") + "/latest.pt"
            download_from_gcs(gcs_latest, local_latest)
    if backend == "cuda_ddp":
        dist.barrier()

    stage0_dir = Path(args.stage0_dir)
    s0_manifest = json.loads((stage0_dir / "stage0_manifest.json").read_text(encoding="utf-8"))
    cfg = build_config(args, s0_manifest)
    cfg_hash = compute_config_hash(
        {
            "variant_b": cfg.to_dict(),
            "stage0_hash": s0_manifest["config_hash"],
            "tokenizer_hash": s0_manifest["tokenizer"]["tokenizer_hash"],
        }
    )

    partition = load_partition(stage0_dir / "outlier_c2f_partition.pt")
    zca_obj = torch.load(stage0_dir / "s_bank_zca.pt", map_location="cpu", weights_only=False)
    s_bank_zca = zca_obj["s_bank"]

    model = PlanDVariantBModel(cfg=cfg, partition=partition, s_bank_zca=s_bank_zca).to(device)
    pcount = model.param_count_breakdown()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.95),
        weight_decay=args.weight_decay,
    )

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
        )

    # Resolve resume checkpoint
    resume_path: Optional[Path] = None
    if args.resume == "auto":
        cand = out_dir / "latest.pt"
        if cand.exists():
            resume_path = cand
    elif args.resume != "none":
        resume_path = Path(args.resume)

    global_step = 0
    tokens_seen = 0
    if resume_path is not None and resume_path.exists():
        meta = load_portable_checkpoint(
            resume_path,
            model=model,
            optimizer=optimizer,
            expected_config_hash=cfg_hash,
            strict=True,
        )
        global_step = meta["global_step"]
        tokens_seen = meta["tokens_seen"]
        reader.load_state(meta["cursor"])
        if is_main:
            print(
                f"[resume] loaded {resume_path} | step={global_step} "
                f"tokens_seen={tokens_seen} cursor={meta['cursor']}"
            )

    train_model: torch.nn.Module = model
    if backend == "cuda_ddp":
        train_model = DDP(
            model,
            device_ids=[local_rank],
            # sc_proj is skipped on ~50% steps (use_sc=False); keep True to avoid DDP reducer error.
            find_unused_parameters=True,
        )

    use_amp = device.type == "cuda" and args.precision in ("fp16", "bf16")
    amp_dtype = torch.float16 if args.precision == "fp16" else torch.bfloat16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and args.precision == "fp16"))

    log_path = out_dir / "train_metrics.jsonl"
    wb_run = None
    if is_main:
        wb_config = {
            "backend": backend,
            "world_size": world_size,
            "precision": args.precision,
            "preset": args.preset,
            "config_hash": cfg_hash,
            "params": pcount,
            "stage1_size": int(s0_manifest["partition_geom"]["stage1_size"]),
            "global_batch_seqs": args.micro_batch * args.grad_accum * world_size,
            "tokens_per_step": args.micro_batch * args.grad_accum * world_size * cfg.seq_len,
            "lr": args.lr,
            "seq_len": cfg.seq_len,
            "gcs_ckpt_dir": args.gcs_ckpt_dir,
        }
        print(json.dumps(wb_config, ensure_ascii=False))
        wb_run = init_wandb_safe(
            project=args.wandb_project,
            run_name=args.wandb_run_name or f"{args.preset}_{backend}",
            run_id=args.wandb_run_id or f"pland_{args.preset}_{cfg_hash[:8]}",
            config=wb_config,
        )

    t_start = time.perf_counter()
    t_log = t_start
    tok_since_log = 0
    tokens_per_step = args.micro_batch * args.grad_accum * world_size * cfg.seq_len

    train_model.train()
    stop_reason = "max_steps"

    while global_step < args.max_steps:
        if args.max_tokens > 0 and tokens_seen >= args.max_tokens:
            stop_reason = "max_tokens"
            break
        if args.max_minutes > 0.0 and (time.perf_counter() - t_start) / 60.0 >= args.max_minutes:
            stop_reason = "max_minutes"
            break

        lr_now = args.lr * get_lr_mult(global_step, args.warmup_steps, args.max_steps, args.min_lr_ratio)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        optimizer.zero_grad(set_to_none=True)
        accum_stats: Dict[str, float] = {}
        accum_counts: Dict[str, int] = {}

        for _ in range(args.grad_accum):
            # Deterministic slice across ranks from shared cursor sequence
            batch_all = reader.next_batch(args.micro_batch * world_size)
            s_i = rank * args.micro_batch
            e_i = s_i + args.micro_batch
            batch_np = batch_all[s_i:e_i]
            batch_t = torch.from_numpy(batch_np).to(device=device, dtype=torch.long)

            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                loss, stats = (
                    train_model.module.forward_stage1(batch_t)
                    if isinstance(train_model, DDP)
                    else train_model.forward_stage1(batch_t)
                )
                scaled_loss = loss / float(args.grad_accum)

            if scaler.is_enabled():
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            for k, v in stats.items():
                val = float(v.item())
                if math.isnan(val):
                    continue
                accum_stats[k] = accum_stats.get(k, 0.0) + val / float(args.grad_accum)
                accum_counts[k] = accum_counts.get(k, 0) + 1

        if backend == "xla" and xm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            xm.optimizer_step(optimizer)
            xm.mark_step()
        else:
            if scaler.is_enabled():
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            if scaler.is_enabled():
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

        global_step += 1
        tokens_seen += tokens_per_step
        tok_since_log += tokens_per_step

        cluster_cos_val: Optional[float] = None
        if args.ema_centroid_every > 0 and (global_step % args.ema_centroid_every == 0):
            cluster_cos_val = model.lm_head.sync_cluster_centroids_ema(decay=0.90)

        if is_main and (global_step % args.log_every == 0 or global_step == 1):
            now = time.perf_counter()
            dt = max(1e-6, now - t_log)
            tok_s = tok_since_log / dt
            loss_ar = accum_stats.get("loss_ar", 0.0)
            row: Dict[str, Any] = {
                "step": global_step,
                "tokens_seen": tokens_seen,
                "lr": round(lr_now, 7),
                "loss_total": round(accum_stats.get("loss_total", 0.0), 4),
                "loss_diff": round(accum_stats.get("loss_diff", 0.0), 4),
                "loss_ar": round(loss_ar, 4),
                "loss_assess": round(accum_stats.get("loss_assess", 0.0), 4),
                "loss_s1": round(accum_stats.get("loss_s1", 0.0), 4),
                "loss_s2": round(accum_stats.get("loss_s2", 0.0), 4),
                "tail_frac": round(accum_stats.get("tail_frac", 0.0), 3),
                "mask_frac": round(accum_stats.get("mask_frac", 0.0), 3),
                "ppl_ar": round(math.exp(min(20.0, loss_ar)), 2),
                "tok_per_sec": round(tok_s, 1),
                "cursor": reader.state(),
            }
            for sk in ("loss_diff_partial", "loss_diff_full", "assess_err_rate"):
                cnt = accum_counts.get(sk, 0)
                if cnt > 0:
                    row[sk] = round(accum_stats[sk] * (float(args.grad_accum) / float(cnt)), 4)
            if cluster_cos_val is not None:
                row["cluster_cos"] = round(cluster_cos_val, 4)

            if (
                args.eval_every > 0
                and isinstance(reader, InterleavedShardReader)
                and (global_step % args.eval_every == 0 or global_step == 1)
            ):
                val_m = run_val_eval(
                    model=model,
                    reader=reader,
                    device=device,
                    use_amp=use_amp,
                    amp_dtype=amp_dtype,
                    batch_size=min(4, max(1, args.micro_batch)),
                )
                row.update(val_m)

            print(json.dumps(row, ensure_ascii=False), flush=True)
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            if wb_run is not None:
                wb_metrics = {k: v for k, v in row.items() if isinstance(v, (int, float))}
                wb_run.log(wb_metrics, step=global_step)
            t_log = now
            tok_since_log = 0

        if is_main and (global_step % args.save_every == 0):
            ckpt_p = save_portable_checkpoint(
                out_dir / "latest.pt",
                model=train_model,
                optimizer=optimizer,
                global_step=global_step,
                tokens_seen=tokens_seen,
                stage="stage1",
                cursor=reader.state(),
                config_hash=cfg_hash,
                meta={"preset": args.preset, "backend": backend},
            )
            if args.gcs_ckpt_dir:
                sync_to_gcs(ckpt_p, args.gcs_ckpt_dir)
                if log_path.exists():
                    sync_to_gcs(log_path, args.gcs_ckpt_dir)

        if is_main and args.snapshot_every > 0 and (global_step % args.snapshot_every == 0):
            snap_p = save_portable_checkpoint(
                out_dir / f"step_{global_step}.pt",
                model=train_model,
                optimizer=None,  # weights-only snapshot (~450 MB vs 2.77 GB)
                global_step=global_step,
                tokens_seen=tokens_seen,
                stage="stage1",
                cursor=reader.state(),
                config_hash=cfg_hash,
                meta={"preset": args.preset, "backend": backend, "snapshot": True},
                cast_model_fp16=True,
            )
            if args.gcs_ckpt_dir:
                sync_to_gcs(snap_p, args.gcs_ckpt_dir)

    if is_main:
        ckpt_p = save_portable_checkpoint(
            out_dir / "latest.pt",
            model=train_model,
            optimizer=optimizer,
            global_step=global_step,
            tokens_seen=tokens_seen,
            stage="stage1",
            cursor=reader.state(),
            config_hash=cfg_hash,
            meta={"preset": args.preset, "backend": backend, "stop_reason": stop_reason},
        )
        if args.gcs_ckpt_dir:
            sync_to_gcs(ckpt_p, args.gcs_ckpt_dir)
            if log_path.exists():
                sync_to_gcs(log_path, args.gcs_ckpt_dir)
        if wb_run is not None:
            wb_run.finish()
        print(
            f"[done] reason={stop_reason} step={global_step} tokens_seen={tokens_seen} "
            f"elapsed_s={round(time.perf_counter() - t_start, 2)}"
        )

    if backend == "cuda_ddp":
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
