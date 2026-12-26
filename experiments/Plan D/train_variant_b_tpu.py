"""Plan D Variant B — Stage 1 TPU Trainer (PyTorch/XLA >= 2.7).

Designed for Kaggle TPU v5e-8 / v3-8 (15.75 GB HBM/chip) and GCP TPU v6e (31.2 GB HBM/chip).
Follows all BEBLaDII TPU invariants (tpu-script-crafting skill + ADR 175):
  - NO `XLA_USE_BF16=1`: master weights & AdamW buffers strictly in float32.
  - Clears `TPU_PROCESS_ADDRESSES="local"` before `import torch_xla` / `xmp.spawn`.
  - Uses `torch_xla.device()` + `torch_xla.runtime` (`xr.world_size`, `xr.global_ordinal`, `xr.local_ordinal`).
  - Zero recompilations: `xla_static=True` + `static_shapes=True` + chunked Stage-1 CE +
    deterministic 50% `sc_mask` + CPU-side mask sampling.
  - Zero `.item()` calls inside the step loop: batched metrics via `xm.add_step_closure(...)`
    registered BEFORE `xm.mark_step()`.
  - LR updated only every 50 steps to prevent XLA graph recompilations.
  - Resume loaded on CPU BEFORE `.to(device)`.
  - `xm.save(..., master_only=True)` + GCS sync via `google-cloud-storage` Python SDK.
  - `B3_error_assessor` (`assess_target="core_error"`), `per-sequence U(0.15, 0.90)`,
    `use_core_to_ar=False`.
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

# [MUST] Clear single-process Kaggle TPU env vars BEFORE importing torch_xla
if os.environ.get("TPU_PROCESS_ADDRESSES") == "local":
    os.environ.pop("TPU_PROCESS_ADDRESSES", None)
    os.environ.pop("CLOUD_TPU_TASK_ID", None)

# Ensure XLA_USE_BF16 is never enabled (7-bit mantissa kills small LR updates)
os.environ.pop("XLA_USE_BF16", None)

import numpy as np
import torch

if hasattr(torch, "_dynamo"):
    torch._dynamo.disable()

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from storage.components.plan_d import (  # noqa: E402
    CHECKPOINT_FORMAT_VERSION,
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
    setup_cloud_secrets,
    sync_to_gcs,
)


def resolve_resource_path(filename: str, local_rel_path: str = "") -> str:
    """Dual Kaggle / local path resolver (never writes to /kaggle/input)."""
    kaggle_in = Path("/kaggle/input")
    if kaggle_in.exists():
        for match in kaggle_in.rglob(filename):
            return str(match)
    base = Path(os.environ.get("PROJECT_ROOT", str(ROOT)))
    return str(base / local_rel_path) if local_rel_path else str(base / filename)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Plan D Variant B — Stage 1 TPU Trainer")
    p.add_argument("--preset", choices=list(PRESET_CONFIGS.keys()), default="variant_b")
    p.add_argument("--stage0-dir", type=str, default="")
    p.add_argument("--data-dir", type=str, default="")
    p.add_argument("--out-dir", type=str, default=str(ROOT / "experiments" / "Plan D" / "output" / "tpu_stage1"))
    p.add_argument("--nprocs", type=int, default=0, help="0=all TPU chips (PJRT nprocs=None), 1=single-process, >1 also uses nprocs=None")
    p.add_argument("--micro-batch", type=int, default=4, help="Per-chip micro-batch size")
    p.add_argument("--grad-accum", type=int, default=2, help="Grad accumulation steps per optimizer step")
    p.add_argument("--seq-len", type=int, default=512, help="Override preset seq_len if > 0")
    p.add_argument("--s1-chunk-size", type=int, default=512, help="Stage-1 CE chunk size for HBM safety")
    p.add_argument("--bf16-autocast", action="store_true", help="Enable XLA bfloat16 autocast (master weights stay fp32)")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--max-steps", type=int, default=50_000)
    p.add_argument("--max-tokens", type=int, default=0)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--lr-update-every", type=int, default=50, help="Update LR every N steps (0=constant LR)")
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--snapshot-every", type=int, default=5000)
    p.add_argument("--ema-centroid-every", type=int, default=200)
    p.add_argument("--no-interleave", action="store_true")
    p.add_argument("--max-minutes", type=float, default=0.0)
    p.add_argument("--resume", type=str, default="auto", help="'none', 'auto', or path to .pt ckpt")
    p.add_argument("--gcs-ckpt-dir", type=str, default="")
    p.add_argument("--wandb-project", type=str, default="")
    p.add_argument("--wandb-run-name", type=str, default="variant_b_stage1_tpu")
    p.add_argument("--wandb-run-id", type=str, default="")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu-dry-run", action="store_true", help="Run tiny smoke step without XLA spawn")
    return p.parse_args()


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
    cfg.assess_target = "core_error"
    cfg.use_core_to_ar = False
    cfg.mask_min_ratio = 0.15
    cfg.mask_max_ratio = 0.90
    if args.seq_len > 0:
        cfg.seq_len = int(args.seq_len)
    return cfg


def sample_mask_cpu(B: int, T: int, min_r: float, max_r: float, gen: torch.Generator) -> torch.Tensor:
    """CPU-side per-sequence continuous masking with static guarantee (>=1 masked, >=1 open)."""
    r_seq = torch.empty((B, 1), dtype=torch.float32).uniform_(min_r, max_r, generator=gen)
    mask_in = torch.rand((B, T), generator=gen, dtype=torch.float32) < r_seq
    col0 = torch.arange(T).unsqueeze(0) == 0
    all_unmasked = (~mask_in.any(dim=1, keepdim=True)) & col0
    mask_in = mask_in | all_unmasked
    if T > 1:
        all_masked = mask_in.all(dim=1, keepdim=True) & col0
        mask_in = mask_in & (~all_masked)
    return mask_in


def _build_ckpt_payload(
    model: PlanDVariantBModel,
    optimizer: Optional[torch.optim.Optimizer],
    global_step: int,
    tokens_seen: int,
    cursor: Dict[str, Any],
    cfg_hash: str,
    meta: Dict[str, Any],
    cast_fp16: bool = False,
) -> Dict[str, Any]:
    state: Dict[str, torch.Tensor] = {}
    for k, v in model.state_dict().items():
        t = v.detach().cpu()
        if cast_fp16 and t.is_floating_point():
            t = t.half()
        state[k] = t
    payload: Dict[str, Any] = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "model": state,
        "global_step": int(global_step),
        "tokens_seen": int(tokens_seen),
        "stage": "stage1",
        "cursor": cursor,
        "config_hash": cfg_hash,
        "meta": meta,
    }
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    return payload


def _train_worker(index: int, args: argparse.Namespace) -> None:
    if args.cpu_dry_run:
        device = torch.device("cpu")
        world_size = 1
        rank = 0
        xm = None
    else:
        import torch_xla
        import torch_xla.core.xla_model as xm  # type: ignore
        import torch_xla.runtime as xr  # type: ignore

        device = torch_xla.device()
        world_size = xr.world_size()
        rank = xr.global_ordinal()

    is_master = rank == 0
    torch.manual_seed(args.seed + rank)
    mask_gen = torch.Generator(device="cpu").manual_seed(args.seed + 1000 + rank)

    out_dir = Path(args.out_dir)
    if is_master:
        out_dir.mkdir(parents=True, exist_ok=True)
        if args.gcs_ckpt_dir or args.wandb_project:
            setup_cloud_secrets()
        if args.resume == "auto" and args.gcs_ckpt_dir:
            local_latest = out_dir / "latest.pt"
            if not local_latest.exists():
                download_from_gcs(args.gcs_ckpt_dir.rstrip("/") + "/latest.pt", local_latest)

    if xm is not None:
        xm.rendezvous("stage1_init_sync")

    stage0_dir = Path(args.stage0_dir) if args.stage0_dir else Path(
        resolve_resource_path("stage0_manifest.json", "experiments/Plan D/output/stage0_tekken_v1/stage0_manifest.json")
    ).parent
    data_dir = Path(args.data_dir) if args.data_dir else Path(
        resolve_resource_path("manifest.json", "experiments/Plan D/output/BEBLaDII-planD-Smoke05B-Data/data/manifest.json")
    ).parent

    s0_manifest = json.loads((stage0_dir / "stage0_manifest.json").read_text(encoding="utf-8"))
    cfg = build_config(args, s0_manifest)
    cfg_hash = compute_config_hash(
        {
            "variant_b": cfg.to_dict(),
            "stage0_hash": s0_manifest["config_hash"],
            "tokenizer_hash": s0_manifest["tokenizer"]["tokenizer_hash"],
        }
    )

    # Load partition, ZCA bank and model STRICTLY on CPU first
    partition = load_partition(stage0_dir / "outlier_c2f_partition.pt")
    zca_obj = torch.load(stage0_dir / "s_bank_zca.pt", map_location="cpu", weights_only=False)
    s_bank_zca = zca_obj["s_bank"]

    # Master weights remain strictly float32
    model = PlanDVariantBModel(cfg=cfg, partition=partition, s_bank_zca=s_bank_zca).float()
    pcount = model.param_count_breakdown()

    if args.no_interleave:
        reader: Any = ShardCursorReader(
            shard_dir=str(data_dir),
            seq_len=cfg.seq_len,
            expected_tokenizer_hash=s0_manifest["tokenizer"]["tokenizer_hash"],
        )
    else:
        reader = InterleavedShardReader(
            shard_dir=str(data_dir),
            seq_len=cfg.seq_len,
            expected_tokenizer_hash=s0_manifest["tokenizer"]["tokenizer_hash"],
        )

    # Resume model weights on CPU BEFORE moving model to TPU device.
    # Optimizer is created AFTER model.to(device) so param references match XLA tensors.
    resume_path: Optional[Path] = None
    if args.resume == "auto":
        cand = out_dir / "latest.pt"
        if cand.exists():
            resume_path = cand
    elif args.resume != "none":
        resume_path = Path(args.resume)

    global_step = 0
    tokens_seen = 0
    opt_state: Optional[Dict[str, Any]] = None
    if resume_path is not None and resume_path.exists():
        meta = load_portable_checkpoint(
            resume_path,
            model=model,
            optimizer=None,
            expected_config_hash=cfg_hash,
            strict=True,
            return_optimizer_state=True,
        )
        global_step = int(meta["global_step"])
        tokens_seen = int(meta["tokens_seen"])
        opt_state = meta.pop("optimizer_state", None)
        reader.load_state(meta["cursor"])
        if is_master:
            print(
                f"[resume] loaded {resume_path} | step={global_step} tokens_seen={tokens_seen}",
                flush=True,
            )

    model = model.to(device)
    model.train()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.95),
        weight_decay=args.weight_decay,
    )
    if opt_state is not None:
        optimizer.load_state_dict(opt_state)
        del opt_state
    assert next(iter(optimizer.param_groups[0]["params"])).device == device

    # Deterministic static 50% self-conditioning mask (1 constant XLA graph)
    sc_mask_static = ((torch.arange(args.micro_batch, device=device) % 2) == 0).view(args.micro_batch, 1, 1)

    log_path = out_dir / "train_metrics.jsonl"
    wb_run = None
    tokens_per_step = args.micro_batch * args.grad_accum * world_size * cfg.seq_len
    if is_master:
        wb_cfg = {
            "backend": "cpu_dry_run" if args.cpu_dry_run else "xla_tpu",
            "world_size": world_size,
            "preset": args.preset,
            "config_hash": cfg_hash,
            "params": pcount,
            "micro_batch": args.micro_batch,
            "grad_accum": args.grad_accum,
            "tokens_per_step": tokens_per_step,
            "seq_len": cfg.seq_len,
            "s1_chunk_size": args.s1_chunk_size,
            "bf16_autocast": bool(args.bf16_autocast),
            "lr": args.lr,
            "assess_target": cfg.assess_target,
        }
        print(json.dumps(wb_cfg, ensure_ascii=False), flush=True)
        if not args.cpu_dry_run:
            wb_run = init_wandb_safe(
                project=args.wandb_project,
                run_name=args.wandb_run_name,
                run_id=args.wandb_run_id or f"pland_tpu_{args.preset}_{cfg_hash[:8]}",
                config=wb_cfg,
            )

    t_start = time.perf_counter()
    log_state: Dict[str, float] = {"t_log": t_start, "tok_since_log": 0.0}
    lr_now = args.lr
    if args.lr_update_every > 0:
        lr_now = args.lr * get_lr_mult(global_step, args.warmup_steps, args.max_steps, args.min_lr_ratio)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now
    stop_reason = "max_steps"
    use_bf16 = bool(args.bf16_autocast and not args.cpu_dry_run)

    while global_step < args.max_steps:
        if args.max_tokens > 0 and tokens_seen >= args.max_tokens:
            stop_reason = "max_tokens"
            break
        if args.max_minutes > 0.0 and (time.perf_counter() - t_start) / 60.0 >= args.max_minutes:
            stop_reason = "max_minutes"
            break

        # Update LR only once every N steps (zero XLA recompilations)
        next_step = global_step + 1
        if args.lr_update_every > 0 and (next_step == 1 or next_step % args.lr_update_every == 0):
            lr_now = args.lr * get_lr_mult(global_step, args.warmup_steps, args.max_steps, args.min_lr_ratio)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

        optimizer.zero_grad(set_to_none=True)

        # Keep scalar sums as device tensors (no .item() inside loop!)
        last_stats: Optional[Dict[str, torch.Tensor]] = None
        for _ in range(args.grad_accum):
            batch_all = reader.next_batch(args.micro_batch * world_size)
            s_i = rank * args.micro_batch
            e_i = s_i + args.micro_batch
            batch_cpu = torch.from_numpy(batch_all[s_i:e_i]).long()
            mask_cpu = sample_mask_cpu(
                args.micro_batch, cfg.seq_len, cfg.mask_min_ratio, cfg.mask_max_ratio, mask_gen
            )
            batch_t = batch_cpu.to(device)
            mask_t = mask_cpu.to(device)

            if use_bf16:
                with torch.autocast("xla", dtype=torch.bfloat16):
                    loss, stats = model.forward_stage1(
                        batch_t,
                        xla_static=True,
                        mask_in_override=mask_t,
                        sc_mask=sc_mask_static,
                        s1_chunk_size=args.s1_chunk_size,
                    )
            else:
                loss, stats = model.forward_stage1(
                    batch_t,
                    xla_static=True,
                    mask_in_override=mask_t,
                    sc_mask=sc_mask_static,
                    s1_chunk_size=args.s1_chunk_size,
                )

            scaled_loss = loss / float(args.grad_accum)
            scaled_loss.backward()
            last_stats = stats
            del loss, scaled_loss

        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        if xm is not None:
            xm.optimizer_step(optimizer)
        else:
            optimizer.step()

        global_step = next_step
        tokens_seen += tokens_per_step
        log_state["tok_since_log"] += float(tokens_per_step)

        # Periodic centroid EMA sync (kept out of normal step graph)
        cluster_cos_t: Optional[torch.Tensor] = None
        if args.ema_centroid_every > 0 and (global_step % args.ema_centroid_every == 0):
            cluster_cos_t = model.lm_head.sync_cluster_centroids_ema(decay=0.90, return_tensor=True)

        # Register async step closure BEFORE xm.mark_step()
        if is_master and last_stats is not None and (global_step % args.log_every == 0 or global_step == 1):
            stacked = torch.stack(
                [
                    last_stats["loss_total"].float(),
                    last_stats["loss_diff"].float(),
                    last_stats["loss_ar"].float(),
                    last_stats["loss_assess"].float(),
                    last_stats["assess_err_rate"].float(),
                    last_stats["loss_s1"].float(),
                    last_stats["loss_s2"].float(),
                    last_stats["tail_frac"].float(),
                    last_stats["mask_frac"].float(),
                ]
            ).detach()
            c_cos_ref = cluster_cos_t.detach() if cluster_cos_t is not None else None
            cur_snapshot = reader.state()
            step_val = global_step
            tok_val = tokens_seen
            lr_val = lr_now

            def _async_log(s_val, t_val, l_val, m_tensor, c_tensor, cur_s):
                vals = m_tensor.cpu().tolist()
                now = time.perf_counter()
                dt = max(1e-6, now - log_state["t_log"])
                tok_s = log_state["tok_since_log"] / dt
                row: Dict[str, Any] = {
                    "step": s_val,
                    "tokens_seen": t_val,
                    "lr": round(l_val, 7),
                    "loss_total": round(vals[0], 4),
                    "loss_diff": round(vals[1], 4),
                    "loss_ar": round(vals[2], 4),
                    "loss_assess": round(vals[3], 4),
                    "assess_err_rate": round(vals[4], 4),
                    "loss_s1": round(vals[5], 4),
                    "loss_s2": round(vals[6], 4),
                    "tail_frac": round(vals[7], 3),
                    "mask_frac": round(vals[8], 3),
                    "ppl_ar": round(math.exp(min(20.0, vals[2])), 2),
                    "tok_per_sec": round(tok_s, 1),
                    "cursor": cur_s,
                }
                if c_tensor is not None:
                    row["cluster_cos"] = round(float(c_tensor.cpu().item()), 4)
                print(json.dumps(row, ensure_ascii=False), flush=True)
                with log_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                if wb_run is not None:
                    wb_metrics = {k: v for k, v in row.items() if isinstance(v, (int, float))}
                    wb_run.log(wb_metrics, step=s_val)
                log_state["t_log"] = now
                log_state["tok_since_log"] = 0.0

            if xm is not None:
                xm.add_step_closure(_async_log, args=(step_val, tok_val, lr_val, stacked, c_cos_ref, cur_snapshot))
            else:
                _async_log(step_val, tok_val, lr_val, stacked, c_cos_ref, cur_snapshot)

        del last_stats, cluster_cos_t
        if xm is not None:
            xm.mark_step()

        # Evaluation (all workers call rendezvous, no eval loop retaining live XLA tensors)
        if args.eval_every > 0 and isinstance(reader, InterleavedShardReader) and (global_step % args.eval_every == 0):
            if is_master:
                model.eval()
                val_m: Dict[str, float] = {}
                with torch.no_grad():
                    for lang in reader.langs:
                        arr = reader.get_val_batch(lang, batch_size=min(4, max(1, args.micro_batch)))
                        bt = torch.from_numpy(arr).long().to(device)
                        m50 = (torch.rand((bt.shape[0], cfg.seq_len), dtype=torch.float32) < 0.50).to(device)
                        m85 = (torch.rand((bt.shape[0], cfg.seq_len), dtype=torch.float32) < 0.85).to(device)
                        _, s50 = model.forward_stage1(bt, xla_static=True, mask_in_override=m50, s1_chunk_size=args.s1_chunk_size)
                        _, s85 = model.forward_stage1(bt, xla_static=True, mask_in_override=m85, s1_chunk_size=args.s1_chunk_size)
                        eval_vals = torch.stack(
                            [s50["loss_ar"].float(), s50["loss_diff"].float(), s85["loss_diff"].float()]
                        ).detach().cpu().tolist()
                        l_ar = float(eval_vals[0])
                        val_m[f"val_ar_{lang}"] = round(l_ar, 4)
                        val_m[f"val_ppl_{lang}"] = round(math.exp(min(20.0, l_ar)), 2)
                        val_m[f"val_diff50_{lang}"] = round(float(eval_vals[1]), 4)
                        val_m[f"val_diff85_{lang}"] = round(float(eval_vals[2]), 4)
                        del s50, s85, bt, m50, m85
                        if xm is not None:
                            xm.mark_step()
                model.train()
                val_row = {"step": global_step, "tokens_seen": tokens_seen, **val_m}
                print(json.dumps(val_row, ensure_ascii=False), flush=True)
                with log_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(val_row, ensure_ascii=False) + "\n")
                if wb_run is not None:
                    wb_run.log(val_m, step=global_step)
            if xm is not None:
                xm.rendezvous(f"eval_done_{global_step}")

        # Checkpoint save (xm.save with master_only=True)
        if args.save_every > 0 and (global_step % args.save_every == 0):
            payload = _build_ckpt_payload(
                model,
                optimizer,
                global_step,
                tokens_seen,
                reader.state(),
                cfg_hash,
                {"preset": args.preset, "backend": "xla_tpu"},
            )
            ckpt_p = out_dir / "latest.pt"
            if xm is not None:
                xm.save(payload, str(ckpt_p), master_only=True)
                xm.rendezvous(f"save_done_{global_step}")
            elif is_master:
                torch.save(payload, str(ckpt_p))
            if is_master and args.gcs_ckpt_dir:
                sync_to_gcs(ckpt_p, args.gcs_ckpt_dir)
                if log_path.exists():
                    sync_to_gcs(log_path, args.gcs_ckpt_dir)
            del payload

        if args.snapshot_every > 0 and (global_step % args.snapshot_every == 0):
            snap_payload = _build_ckpt_payload(
                model,
                None,
                global_step,
                tokens_seen,
                reader.state(),
                cfg_hash,
                {"preset": args.preset, "backend": "xla_tpu", "snapshot": True},
                cast_fp16=True,
            )
            snap_p = out_dir / f"step_{global_step}.pt"
            if xm is not None:
                xm.save(snap_payload, str(snap_p), master_only=True)
                xm.rendezvous(f"snap_done_{global_step}")
            elif is_master:
                torch.save(snap_payload, str(snap_p))
            if is_master and args.gcs_ckpt_dir:
                sync_to_gcs(snap_p, args.gcs_ckpt_dir)
            del snap_payload

    # Final save
    final_payload = _build_ckpt_payload(
        model,
        optimizer,
        global_step,
        tokens_seen,
        reader.state(),
        cfg_hash,
        {"preset": args.preset, "backend": "xla_tpu", "stop_reason": stop_reason},
    )
    ckpt_p = out_dir / "latest.pt"
    if xm is not None:
        xm.save(final_payload, str(ckpt_p), master_only=True)
        xm.rendezvous("final_save_done")
    elif is_master:
        torch.save(final_payload, str(ckpt_p))
    if is_master:
        if args.gcs_ckpt_dir:
            sync_to_gcs(ckpt_p, args.gcs_ckpt_dir)
            if log_path.exists():
                sync_to_gcs(log_path, args.gcs_ckpt_dir)
        if wb_run is not None:
            wb_run.finish()
        print(
            f"[done] reason={stop_reason} step={global_step} tokens_seen={tokens_seen} "
            f"elapsed_s={round(time.perf_counter() - t_start, 2)}",
            flush=True,
        )


def main() -> None:
    args = parse_args()
    if args.cpu_dry_run or args.nprocs == 1:
        _train_worker(0, args)
    else:
        import torch_xla.distributed.xla_multiprocessing as xmp  # type: ignore

        start_method = "fork" if sys.platform != "win32" else "spawn"
        # PJRT only accepts nprocs=1 or nprocs=None (uses all available TPU chips).
        xmp.spawn(_train_worker, args=(args,), nprocs=None, start_method=start_method)


if __name__ == "__main__":
    main()
