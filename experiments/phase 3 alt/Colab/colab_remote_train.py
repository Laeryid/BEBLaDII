"""
Удалённый скрипт запуска обучения BEBLaDII Phase 3 Alt v2 внутри Google Colab VM.
Вызывается автоматически через локальный лаунчер `run_colab_session.py` (colab-cli),
но может быть запущен и напрямую внутри Colab.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List


REPO_URL = "https://github.com/Laeryid/BEBLaDII.git"
PROJECT_ROOT = Path("/content/BEBLaDII")
DATA_ROOT = Path("/content/data")
GCS_DATASET_BUCKET = "gs://bebladii-datasets-us"

PROFILES: Dict[str, Dict[str, Any]] = {
    "safe": {
        "arch_preset": "standard",
        "arch_version": "v2",
        "axis_shift_delta": 0.35,
        "gpu_dynamic_crop": True,
        "gpu_dynamic_crop_full_prob": 0.25,
        "matrix_mode": "safe",
        "init_mode": "all_5",
        "wiener_damp": 0.7,
        "max_steps": 20000,
        "gcs_dir": "gs://bebladii-weigths-us/planC/Phase3_Alt_Diffusion/v2_safe_all5/checkpoints/",
        "wandb_name": "phase3-alt-v2-standard-safe-all5",
    },
    "control": {
        "arch_preset": "standard",
        "arch_version": "v2",
        "axis_shift_delta": 0.35,
        "gpu_dynamic_crop": True,
        "gpu_dynamic_crop_full_prob": 0.25,
        "matrix_mode": "dense",
        "init_mode": "idea4_wiener_head",
        "wiener_damp": 0.7,
        "max_steps": 20000,
        "gcs_dir": "gs://bebladii-weigths-us/planC/Phase3_Alt_Diffusion/v2_control_dense_idea4/checkpoints/",
        "wandb_name": "phase3-alt-v2-standard-dense-idea4-control",
    },
}


def _run(cmd: List[str], check: bool = True, env: Dict[str, str] | None = None) -> int:
    print(f"[Colab Remote] $ {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, env=env)
    if check and res.returncode != 0:
        raise RuntimeError(f"Команда завершилась с кодом {res.returncode}: {' '.join(cmd)}")
    return res.returncode


def _run_stream(cmd: List[str], env: Dict[str, str] | None = None) -> int:
    print(f"[Colab Remote] $ {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    return proc.wait()


def setup_hardware_info() -> None:
    print("=== [1/5] Проверка железа Colab VM ===", flush=True)
    subprocess.run(["nvidia-smi"], check=False)
    try:
        import torch

        print(
            f"[Torch] version={torch.__version__} | cuda={torch.cuda.is_available()} | "
            f"bf16={torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False}",
            flush=True,
        )
        if torch.cuda.is_available():
            print(f"[Torch] device={torch.cuda.get_device_name(0)}", flush=True)
    except Exception as e:
        print(f"[Torch Warning] {e}", flush=True)


def setup_packages() -> None:
    print("=== [2/5] Проверка зависимостей ===", flush=True)
    missing = []
    for pkg in ("einops", "wandb"):
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)
    if missing:
        _run([sys.executable, "-m", "pip", "install", "-q", *missing])
    else:
        print("[Deps] einops и wandb уже установлены.", flush=True)


def setup_auth() -> Dict[str, str]:
    print("=== [3/5] Настройка GCP и W&B ===", flush=True)
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"

    sa_path = Path("/tmp/gcp_sa.json")
    if sa_path.exists():
        env["GOOGLE_APPLICATION_CREDENTIALS"] = str(sa_path)
        _run(["gcloud", "auth", "activate-service-account", f"--key-file={sa_path}"], env=env)
    else:
        print("[Auth Warning] /tmp/gcp_sa.json не найден — GCS может быть недоступен.", flush=True)

    wandb_path = Path("/tmp/wandb_key.txt")
    if wandb_path.exists():
        key = wandb_path.read_text(encoding="utf-8").strip()
        if key:
            env["WANDB_API_KEY"] = key
            print("[Auth] WANDB_API_KEY загружен из /tmp/wandb_key.txt.", flush=True)
    return env


def setup_repo(branch: str = "") -> None:
    print("=== [4/5] Синхронизация репозитория и датасетов из GCS ===", flush=True)
    if not PROJECT_ROOT.exists():
        cmd = ["git", "clone", "--depth", "1"]
        if branch:
            cmd += ["-b", branch]
        cmd += [REPO_URL, str(PROJECT_ROOT)]
        _run(cmd)
    else:
        _run(["git", "-C", str(PROJECT_ROOT), "pull"], check=False)

    # Если локальный лаунчер залил свежие скрипты поверх репо — применяем их
    overrides = [
        (Path("/tmp/train_phase3_alt_override.py"), PROJECT_ROOT / "experiments" / "phase 3 alt" / "train_phase3_alt.py"),
        (Path("/tmp/latent_discriminator_override.py"), PROJECT_ROOT / "experiments" / "phase 3 alt" / "latent_discriminator.py"),
        (Path("/tmp/vocab_optim_override.py"), PROJECT_ROOT / "experiments" / "phase 3 alt" / "vocab_optim.py"),
        (Path("/tmp/train_phase3_override.py"), PROJECT_ROOT / "experiments" / "phase 3" / "train_phase3.py"),
    ]
    for override_py, target_py in overrides:
        if override_py.exists():
            shutil.copy2(override_py, target_py)
            print(f"[Repo] Применён локальный override -> {target_py}", flush=True)


def sync_datasets(env: Dict[str, str], skip_sync: bool = False, dataset_phase: str = "phase2") -> None:
    if skip_sync:
        print("[Data] Пропуск синхронизации GCS (--skip-data-sync).", flush=True)
        return

    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    # Динамически находим точные префиксы в бакете (устойчиво к латинской 'C' / кириллической 'С')
    ls_res = subprocess.run(
        ["gsutil", "ls", f"{GCS_DATASET_BUCKET}/"],
        capture_output=True,
        text=True,
        env=env,
    )
    if ls_res.returncode != 0:
        raise RuntimeError(f"Не удалось выполнить gsutil ls {GCS_DATASET_BUCKET}/: {ls_res.stderr.strip()}")
    bucket_entries = [ln.strip().rstrip("/") for ln in ls_res.stdout.splitlines() if ln.strip()]
    print(f"[Data] Содержимое {GCS_DATASET_BUCKET}: {bucket_entries}", flush=True)

    phase1_matches = [u for u in bucket_entries if u.endswith("Phase1-Data")]
    phase2_matches = [u for u in bucket_entries if u.endswith("Phase2-Data")]
    if not phase1_matches or not phase2_matches:
        raise FileNotFoundError(f"В {GCS_DATASET_BUCKET} не найдены *Phase1-Data / *Phase2-Data: {bucket_entries}")
    p1_src = phase1_matches[0]
    p2_src = phase2_matches[0]

    # Качаем только 5 реально нужных для GPU Phase 3 Alt файлов параллельно (~20-25 сек)
    from concurrent.futures import ThreadPoolExecutor

    if dataset_phase == "phase3":
        phase3_matches = [u for u in bucket_entries if u.endswith("Phase3-Data")]
        if not phase3_matches:
            raise FileNotFoundError(f"В {GCS_DATASET_BUCKET} не найден *Phase3-Data: {bucket_entries}")
        p3_src = phase3_matches[0]
        train_pair = (f"{p3_src}/data/train_phase3.parquet", DATA_ROOT / "phase3" / "data" / "train_phase3.parquet", True)
        val_pair = (f"{p3_src}/data/val_phase3.parquet", DATA_ROOT / "phase3" / "data" / "val_phase3.parquet", True)
    else:
        train_pair = (f"{p2_src}/data/train_phase2.parquet", DATA_ROOT / "phase2" / "data" / "train_phase2.parquet", True)
        val_pair = (f"{p2_src}/data/val_phase2.parquet", DATA_ROOT / "phase2" / "data" / "val_phase2.parquet", True)

    targets = [
        (f"{p1_src}/data/tekken_stopwords_mask.pt", DATA_ROOT / "phase1" / "data" / "tekken_stopwords_mask.pt", True),
        (f"{p1_src}/encoder/weights_emb_int8_fp16.pt", DATA_ROOT / "phase1" / "encoder" / "weights_emb_int8_fp16.pt", True),
        train_pair,
        val_pair,
        (f"{p2_src}/decoder/weights_fp16.pt", DATA_ROOT / "phase2" / "decoder" / "weights_fp16.pt", True),
    ]

    def _download_one(item: tuple) -> None:
        src_uri, dst_path, required = item
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        if dst_path.exists() and dst_path.stat().st_size > 0:
            return
        res = subprocess.run(["gsutil", "-q", "cp", "-n", src_uri, str(dst_path)], capture_output=True, text=True, env=env)
        if res.returncode != 0 and required:
            raise RuntimeError(f"Не удалось скачать {src_uri}: {res.stderr.strip()}")
        mb = dst_path.stat().st_size / (1024 * 1024) if dst_path.exists() else 0.0
        print(f"[Data] OK {dst_path.name} ({mb:.1f} MB)", flush=True)

    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(_download_one, targets))
    print(f"[Data] Синхронизация завершена за {time.time() - t0:.1f}s.", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Remote Colab runner for BEBLaDII Phase 3 Alt v2")
    p.add_argument("--profile", type=str, default="safe", choices=list(PROFILES.keys()))
    p.add_argument("--branch", type=str, default="")
    p.add_argument("--max-steps", type=int, default=20000)
    p.add_argument("--max-session-minutes", type=float, default=95.0)
    p.add_argument("--save-every", type=int, default=250)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--eval-batches", type=int, default=16)
    p.add_argument("--dataset-phase", type=str, default="phase2", choices=["phase2", "phase3"])
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--grad-accum-steps", type=int, default=4)
    p.add_argument("--muon-lr", type=float, default=1e-3)
    p.add_argument("--adamw-lr", type=float, default=3e-4)
    p.add_argument("--dca-lr", type=float, default=1.5e-3)
    p.add_argument("--lr-schedule", type=str, default="cosine", choices=["cosine", "constant"])
    p.add_argument("--ce-weight", type=float, default=0.05)
    p.add_argument("--ce-t-max", type=float, default=0.70)
    p.add_argument("--ce-t-power", type=float, default=1.5)
    p.add_argument("--ce-t-norm-mode", type=str, default="w_sw", choices=["w_sw", "w_tok"])
    p.add_argument("--ce-batch-fraction", type=float, default=0.5)
    p.add_argument("--ce-on-rollout", action="store_true")
    p.add_argument("--rollout-prob", type=float, default=0.35)
    p.add_argument("--rollout-mode", type=str, default="multistep_ode", choices=["twostep_radar", "multistep_ode"])
    p.add_argument("--rollout-warmup-max", type=int, default=5)
    p.add_argument("--rollout-train-steps-max", type=int, default=4)
    p.add_argument("--rollout-t-start-min", type=float, default=0.60)
    p.add_argument("--rollout-t-start-max", type=float, default=0.95)
    p.add_argument("--rollout-pure-noise-prob", type=float, default=0.25)
    p.add_argument("--noise-schedule", type=str, default="high_noise", choices=["high_noise", "balanced", "structured"])
    p.add_argument("--cell-t-jitter", type=float, default=0.55)
    p.add_argument("--cell-t-crystal-prob", type=float, default=0.04)
    p.add_argument("--gan-disc-type", type=str, default="projected_token", choices=["projected_token", "latent_patch"])
    p.add_argument("--gan-prob", type=float, default=0.0)
    p.add_argument("--gan-disc-prob", type=float, default=1.0)
    p.add_argument("--gan-start-step", type=int, default=0)
    p.add_argument("--gan-disc-warmup", type=int, default=200)
    p.add_argument("--gan-g-weight", type=float, default=0.15)
    p.add_argument("--gan-geo-weight", type=float, default=0.05)
    p.add_argument("--gan-batch-size", type=int, default=4)
    p.add_argument("--gan-ode-steps", type=str, default="4,6")
    p.add_argument("--gan-disc-lr", type=float, default=2e-4)
    p.add_argument("--gan-r1-gamma", type=float, default=0.5)
    p.add_argument("--gan-r1-interval", type=int, default=8)
    p.add_argument("--gan-input-noise", type=float, default=0.02)
    p.add_argument("--resume-ckpt", type=str, default="auto")
    p.add_argument("--gcs-dir", type=str, default="")
    p.add_argument("--wandb", type=str, default="auto", choices=["auto", "online", "disabled"])
    p.add_argument("--wandb-name", type=str, default="")
    p.add_argument("--no-gcs", action="store_true")
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--skip-data-sync", action="store_true")
    p.add_argument("--check-only", action="store_true", help="Только проверить GPU, GCS и данные без запуска обучения")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    setup_hardware_info()
    setup_packages()
    env = setup_auth()
    setup_repo(branch=args.branch)
    sync_datasets(env=env, skip_sync=args.skip_data_sync, dataset_phase=args.dataset_phase)

    if args.check_only:
        print("=== [CHECK ONLY] Проверка содержимого /content/data ===", flush=True)
        for p in sorted(DATA_ROOT.rglob("*")):
            if p.is_file():
                mb = p.stat().st_size / (1024 * 1024)
                print(f"  {p} ({mb:.1f} MB)", flush=True)
        print("=== [CHECK ONLY] Готово! ===", flush=True)
        return

    print("=== [5/5] Запуск обучения train_phase3_alt.py ===", flush=True)
    cfg: Dict[str, Any] = dict(PROFILES[args.profile])
    cfg["max_steps"] = args.max_steps
    cfg["max_session_minutes"] = args.max_session_minutes
    cfg["save_every"] = args.save_every
    cfg["eval_every"] = args.eval_every
    cfg["eval_batches"] = args.eval_batches
    if args.dataset_phase == "phase3":
        cfg["data_path"] = str(DATA_ROOT / "phase3" / "data" / "train_phase3.parquet")
        cfg["val_data_path"] = str(DATA_ROOT / "phase3" / "data" / "val_phase3.parquet")
    cfg["batch_size"] = args.batch_size
    cfg["grad_accum_steps"] = args.grad_accum_steps
    cfg["muon_lr"] = args.muon_lr
    cfg["adamw_lr"] = args.adamw_lr
    cfg["dca_lr"] = args.dca_lr
    cfg["lr_schedule"] = args.lr_schedule
    cfg["ce_weight"] = args.ce_weight
    cfg["ce_t_max"] = args.ce_t_max
    cfg["ce_t_power"] = args.ce_t_power
    cfg["ce_t_norm_mode"] = args.ce_t_norm_mode
    cfg["ce_batch_fraction"] = args.ce_batch_fraction
    cfg["ce_on_rollout"] = bool(args.ce_on_rollout)
    cfg["rollout_prob"] = args.rollout_prob
    cfg["rollout_mode"] = args.rollout_mode
    cfg["rollout_warmup_max"] = args.rollout_warmup_max
    cfg["rollout_train_steps_max"] = args.rollout_train_steps_max
    cfg["rollout_t_start_min"] = args.rollout_t_start_min
    cfg["rollout_t_start_max"] = args.rollout_t_start_max
    cfg["rollout_pure_noise_prob"] = args.rollout_pure_noise_prob
    cfg["noise_schedule"] = args.noise_schedule
    cfg["cell_t_jitter"] = args.cell_t_jitter
    cfg["cell_t_crystal_prob"] = args.cell_t_crystal_prob
    cfg["gan_disc_type"] = args.gan_disc_type
    cfg["gan_prob"] = args.gan_prob
    cfg["gan_disc_prob"] = args.gan_disc_prob
    cfg["gan_start_step"] = args.gan_start_step
    cfg["gan_disc_warmup"] = args.gan_disc_warmup
    cfg["gan_g_weight"] = args.gan_g_weight
    cfg["gan_geo_weight"] = args.gan_geo_weight
    cfg["gan_batch_size"] = args.gan_batch_size
    cfg["gan_ode_steps"] = args.gan_ode_steps
    cfg["gan_disc_lr"] = args.gan_disc_lr
    cfg["gan_r1_gamma"] = args.gan_r1_gamma
    cfg["gan_r1_interval"] = args.gan_r1_interval
    cfg["gan_input_noise"] = args.gan_input_noise
    cfg["resume_ckpt"] = args.resume_ckpt
    cfg["no_gcs"] = bool(args.no_gcs)
    cfg["smoke_test"] = bool(args.smoke_test)
    cfg["wandb"] = args.wandb
    if args.gcs_dir:
        cfg["gcs_dir"] = args.gcs_dir
    if args.wandb_name:
        cfg["wandb_name"] = args.wandb_name

    cfg_path = Path("/content/colab_runtime_config.json")
    cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Config] Записан {cfg_path}:\n{json.dumps(cfg, indent=2, ensure_ascii=False)}", flush=True)

    train_script = PROJECT_ROOT / "experiments" / "phase 3 alt" / "train_phase3_alt.py"
    rc = _run_stream([sys.executable, str(train_script), "--config-json", str(cfg_path)], env=env)
    if rc != 0:
        sys.exit(rc)


if __name__ == "__main__":
    main()
