"""
Удалённый скрипт запуска обучения BEBLaDII Phase 1 Alt v2 (Good-View JEPA) внутри Google Colab VM.
Вызывается автоматически через `run_colab_session.py` (colab-cli), но может быть запущен и напрямую в Colab.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List


REPO_URL = "https://github.com/Laeryid/BEBLaDII.git"
PROJECT_ROOT = Path("/content/BEBLaDII")
DATA_ROOT = Path("/content/data")
GCS_DATASET_BUCKET = "gs://bebladii-datasets-us"
DEFAULT_GCS_CKPT_DIR = "gs://bebladii-weigths-us/planC/Phase1_Alt_JEPA_v3/checkpoints/"


def _run(cmd: List[str], check: bool = True, env: Dict[str, str] | None = None) -> int:
    print(f"[Colab Remote] $ {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, env=env)
    if check and res.returncode != 0:
        raise RuntimeError(f"Команда завершилась с кодом {res.returncode}: {' '.join(cmd)}")
    return res.returncode


def _run_stream(cmd: List[str], env: Dict[str, str] | None = None) -> int:
    print(f"[Colab Remote] $ {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    return proc.wait()


def _gcs_cmd(subcmd: str, *args: str) -> List[str]:
    if shutil.which("gsutil"):
        return ["gsutil", subcmd, *args]
    return ["gcloud", "storage", subcmd, *args]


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

    overrides = [
        (Path("/tmp/train_phase1_alt_override.py"), PROJECT_ROOT / "experiments" / "phase 1 alt" / "train_phase1_alt.py"),
        (Path("/tmp/eval_jepa_override.py"), PROJECT_ROOT / "scripts" / "eval_jepa_platonic_alignment.py"),
        (Path("/tmp/word_synonym_pairs.parquet"), DATA_ROOT / "phase1" / "data" / "word_synonym_pairs.parquet"),
    ]
    for src, dst in overrides:
        if src.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            print(f"[Repo] Применён локальный override -> {dst}", flush=True)


def sync_datasets(env: Dict[str, str], skip_sync: bool = False) -> None:
    if skip_sync:
        print("[Data] Пропуск синхронизации GCS (--skip-data-sync).", flush=True)
        return

    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ls_res = subprocess.run(_gcs_cmd("ls", f"{GCS_DATASET_BUCKET}/"), capture_output=True, text=True, env=env)
    if ls_res.returncode != 0:
        raise RuntimeError(f"Не удалось выполнить GCS ls {GCS_DATASET_BUCKET}/: {ls_res.stderr.strip()}")
    entries = [ln.strip().rstrip("/") for ln in ls_res.stdout.splitlines() if ln.strip()]
    print(f"[Data] Содержимое {GCS_DATASET_BUCKET}: {entries}", flush=True)

    p1_matches = [u for u in entries if u.endswith("Phase1-Data")]
    p2_matches = [u for u in entries if u.endswith("Phase2-Data")]
    if not p1_matches or not p2_matches:
        raise FileNotFoundError(f"В {GCS_DATASET_BUCKET} не найдены *Phase1-Data / *Phase2-Data: {entries}")
    p1_src, p2_src = p1_matches[0], p2_matches[0]

    # Скачиваем параллельно только реально нужные файлы (включая good_views_pairs.parquet и tekken_synonym_pairs.pt)
    targets = [
        (f"{p1_src}/data/tekken_stopwords_mask.pt", DATA_ROOT / "phase1" / "data" / "tekken_stopwords_mask.pt", True),
        (f"{p1_src}/data/good_views_pairs.parquet", DATA_ROOT / "phase1" / "data" / "good_views_pairs.parquet", False),
        (f"{p1_src}/data/word_synonym_pairs.parquet", DATA_ROOT / "phase1" / "data" / "word_synonym_pairs.parquet", False),
        (f"{p1_src}/data/tekken_synonym_pairs.pt", DATA_ROOT / "phase1" / "data" / "tekken_synonym_pairs.pt", False),
        (f"{p1_src}/encoder/weights.pt", DATA_ROOT / "phase1" / "encoder" / "weights.pt", False),
        (f"{p2_src}/data/train_phase2.parquet", DATA_ROOT / "phase2" / "data" / "train_phase2.parquet", True),
        (f"{p2_src}/data/val_phase2.parquet", DATA_ROOT / "phase2" / "data" / "val_phase2.parquet", True),
        (f"{p2_src}/decoder/weights.pt", DATA_ROOT / "phase2" / "decoder" / "weights.pt", False),
        (f"{p2_src}/decoder/phase2_decoder_step_25000.pt", DATA_ROOT / "phase2" / "decoder" / "phase2_decoder_step_25000.pt", False),
    ]

    def _dl(item: tuple) -> None:
        src_uri, dst_path, required = item
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        if dst_path.exists() and dst_path.stat().st_size > 0:
            return
        cp_cmd = (
            ["gsutil", "-q", "cp", "-n", src_uri, str(dst_path)]
            if shutil.which("gsutil")
            else ["gcloud", "storage", "cp", "--no-clobber", src_uri, str(dst_path)]
        )
        res = subprocess.run(cp_cmd, capture_output=True, text=True, env=env)
        if res.returncode != 0:
            if required:
                raise RuntimeError(f"Не удалось скачать {src_uri}: {res.stderr.strip()}")
            print(f"[Data Note] Опциональный файл не найден в GCS: {src_uri}", flush=True)
            return
        mb = dst_path.stat().st_size / (1024 * 1024)
        print(f"[Data] OK {dst_path.name} ({mb:.1f} MB)", flush=True)

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(_dl, targets))
    print(f"[Data] Синхронизация завершена за {time.time() - t0:.1f}s.", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Remote Colab runner for BEBLaDII Phase 1 Alt v3")
    p.add_argument("--branch", type=str, default="")
    p.add_argument("--max-steps", type=int, default=10000)
    p.add_argument("--max-session-minutes", type=float, default=360.0)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--num-cells", type=int, default=32)
    p.add_argument("--gv-batch-size", type=int, default=32)
    p.add_argument("--gv-num-cells", type=int, default=12)
    p.add_argument("--syn-batch-size", type=int, default=64)
    p.add_argument("--rand-wrap-size", type=int, default=128)
    p.add_argument("--ceb-weight", type=float, default=1.5)
    p.add_argument("--lr-emb", type=float, default=8e-5)
    p.add_argument("--lr-enc", type=float, default=2e-4)
    p.add_argument("--lr-dec", type=float, default=1e-4)
    p.add_argument("--gv-weight", type=float, default=0.5)
    p.add_argument("--syn-weight", type=float, default=0.5)
    p.add_argument("--temperature", type=float, default=0.12)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--eval-batches", type=int, default=8)
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--resume-ckpt", type=str, default="auto")
    p.add_argument("--gcs-dir", type=str, default=DEFAULT_GCS_CKPT_DIR)
    p.add_argument("--wandb", type=str, default="auto", choices=["auto", "online", "disabled"])
    p.add_argument("--wandb-name", type=str, default="phase1-alt-v3-multitoken-jepa")
    p.add_argument("--no-gcs", action="store_true")
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--skip-data-sync", action="store_true")
    p.add_argument("--check-only", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    setup_hardware_info()
    setup_packages()
    env = setup_auth()
    setup_repo(branch=args.branch)
    sync_datasets(env=env, skip_sync=args.skip_data_sync)

    if args.check_only:
        print("=== [CHECK ONLY] Содержимое /content/data ===", flush=True)
        for p in sorted(DATA_ROOT.rglob("*")):
            if p.is_file():
                print(f"  {p} ({p.stat().st_size / (1024 * 1024):.1f} MB)", flush=True)
        print("=== [CHECK ONLY] Готово! ===", flush=True)
        return

    print("=== [5/5] Запуск train_phase1_alt.py ===", flush=True)
    train_script = PROJECT_ROOT / "experiments" / "phase 1 alt" / "train_phase1_alt.py"
    cmd: List[str] = [
        sys.executable,
        str(train_script),
        "--max-steps", str(args.max_steps),
        "--max-session-minutes", str(args.max_session_minutes),
        "--batch-size", str(args.batch_size),
        "--num-cells", str(args.num_cells),
        "--gv-batch-size", str(args.gv_batch_size),
        "--gv-num-cells", str(args.gv_num_cells),
        "--syn-batch-size", str(args.syn_batch_size),
        "--rand-wrap-size", str(args.rand_wrap_size),
        "--ceb-weight", str(args.ceb_weight),
        "--lr-emb", str(args.lr_emb),
        "--lr-enc", str(args.lr_enc),
        "--lr-dec", str(args.lr_dec),
        "--gv-weight", str(args.gv_weight),
        "--syn-weight", str(args.syn_weight),
        "--temperature", str(args.temperature),
        "--log-every", str(args.log_every),
        "--eval-every", str(args.eval_every),
        "--eval-batches", str(args.eval_batches),
        "--save-every", str(args.save_every),
        "--resume-ckpt", str(args.resume_ckpt),
        "--gcs-dir", str(args.gcs_dir),
        "--wandb", str(args.wandb),
        "--wandb-name", str(args.wandb_name),
    ]
    if args.no_gcs:
        cmd.append("--no-gcs")
    if args.smoke_test:
        cmd.append("--smoke-test")

    rc = _run_stream(cmd, env=env)
    if rc != 0:
        raise RuntimeError(f"train_phase1_alt.py завершился с кодом {rc}")


if __name__ == "__main__":
    main()
