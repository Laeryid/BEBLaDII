"""
Локальный Zero-UI CLI-лаунчер коротких сессий обучения BEBLaDII Phase 1 Alt v2 на Google Colab
через `google-colab-cli` (аналогично `experiments/phase 3 alt/Colab/run_colab_session.py`).

Гарантирует остановку VM (`colab stop`) в блоке `finally`.

Примеры запуска:
  # 1) Проверка GPU, GCS и загрузки датасетов (без обучения):
  .venv\\Scripts\\python.exe "experiments\\phase 1 alt\\Colab\\run_colab_session.py" --gpu T4 --check-only

  # 2) Smoke-тест (3 шага, без записи в GCS и без W&B):
  .venv\\Scripts\\python.exe "experiments\\phase 1 alt\\Colab\\run_colab_session.py" --gpu T4 --smoke-test

  # 3) Боевая сессия на L4 (95 мин, резюм из GCS, W&B online):
  .venv\\Scripts\\python.exe "experiments\\phase 1 alt\\Colab\\run_colab_session.py" --gpu L4 --assign-retries 5 --max-session-minutes 95
"""

from __future__ import annotations

import argparse
import subprocess
import time
from pathlib import Path
from typing import List


COLAB_DIR = Path(__file__).resolve().parent
ALT_DIR = COLAB_DIR.parent
PROJECT_ROOT = ALT_DIR.parents[1]
COLAB_EXE = PROJECT_ROOT / ".venv" / "Scripts" / "colab.exe"
REMOTE_RUNNER = COLAB_DIR / "colab_remote_train.py"
LOCAL_TRAIN_SCRIPT = ALT_DIR / "train_phase1_alt.py"
LOCAL_EVAL_SCRIPT = PROJECT_ROOT / "scripts" / "eval_jepa_platonic_alignment.py"
LOCAL_WORD_SYN = PROJECT_ROOT / "BEBLaDII-plan\u0421-Phase1-Data" / "data" / "word_synonym_pairs.parquet"
GCP_SA_LOCAL = PROJECT_ROOT / ".keys" / "gcp_sa.json"
WANDB_KEY_CANDIDATES = [
    PROJECT_ROOT / ".keys" / "wandb_key.txt",
    PROJECT_ROOT / "wandb_key.txt",
]


def _colab_cmd(auth: str, *args: str) -> List[str]:
    exe = str(COLAB_EXE) if COLAB_EXE.exists() else "colab"
    return [exe, f"--auth={auth}", *args]


def _run(cmd: List[str], check: bool = True) -> int:
    print(f"[Launcher] $ {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd)
    if check and res.returncode != 0:
        raise RuntimeError(f"Команда завершилась с кодом {res.returncode}: {' '.join(cmd)}")
    return res.returncode


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Zero-UI Colab CLI launcher for BEBLaDII Phase 1 Alt v3")
    p.add_argument("--gpu", type=str, default="T4", choices=["T4", "L4", "A100", "H100", "G4"])
    p.add_argument("--fallback-gpu", type=str, default="", choices=["", "T4", "L4", "A100", "H100", "G4"])
    p.add_argument("--assign-retries", type=int, default=3)
    p.add_argument("--assign-backoff-sec", type=float, default=30.0)
    p.add_argument("--auth", type=str, default="oauth2", choices=["oauth2", "adc"])
    p.add_argument("--session", type=str, default="")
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
    p.add_argument("--gcs-dir", type=str, default="gs://bebladii-weigths-us/planC/Phase1_Alt_JEPA_v3/checkpoints/")
    p.add_argument("--wandb", type=str, default="auto", choices=["auto", "online", "disabled"])
    p.add_argument("--wandb-name", type=str, default="phase1-alt-v3-multitoken-jepa")
    p.add_argument("--no-gcs", action="store_true")
    p.add_argument("--no-sync-local-script", action="store_true")
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--check-only", action="store_true")
    p.add_argument("--keep", action="store_true", help="Не останавливать VM после завершения")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    session_name = args.session or f"p1alt-{args.gpu.lower()}-{int(time.time()) % 100000}"
    created = False

    try:
        gpu_plan = [args.gpu] * max(1, args.assign_retries)
        if args.fallback_gpu and args.fallback_gpu != args.gpu:
            gpu_plan.append(args.fallback_gpu)

        for idx, target_gpu in enumerate(gpu_plan, start=1):
            rc = _run(_colab_cmd(args.auth, "new", "-s", session_name, "--gpu", target_gpu), check=False)
            if rc == 0:
                created = True
                break
            if idx < len(gpu_plan):
                wait_s = max(5.0, args.assign_backoff_sec * (2 ** (idx - 1)))
                print(f"[Launcher] Не удалось выделить {target_gpu} (код {rc}), повтор через {wait_s:.0f}с...", flush=True)
                time.sleep(wait_s)
        if not created:
            raise RuntimeError(f"Не удалось выделить Colab VM (пробовали: {gpu_plan}).")

        # Загрузка секретов и скриптов в /tmp/
        if GCP_SA_LOCAL.exists():
            _run(_colab_cmd(args.auth, "upload", "-s", session_name, str(GCP_SA_LOCAL), "/tmp/gcp_sa.json"))
        if args.wandb != "disabled":
            wandb_file = next((p for p in WANDB_KEY_CANDIDATES if p.exists()), None)
            if wandb_file is not None:
                _run(_colab_cmd(args.auth, "upload", "-s", session_name, str(wandb_file), "/tmp/wandb_key.txt"))
        _run(_colab_cmd(args.auth, "upload", "-s", session_name, str(REMOTE_RUNNER), "/content/colab_remote_train.py"))
        if not args.no_sync_local_script:
            for local_py, remote_tmp in (
                (LOCAL_TRAIN_SCRIPT, "/tmp/train_phase1_alt_override.py"),
                (LOCAL_EVAL_SCRIPT, "/tmp/eval_jepa_override.py"),
                (LOCAL_WORD_SYN, "/tmp/word_synonym_pairs.parquet"),
            ):
                if local_py.exists():
                    _run(_colab_cmd(args.auth, "upload", "-s", session_name, str(local_py), remote_tmp))

        remote_argv: List[str] = [
            "python3", "/content/colab_remote_train.py",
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
        if args.branch:
            remote_argv += ["--branch", args.branch]
        if args.no_gcs:
            remote_argv.append("--no-gcs")
        if args.smoke_test:
            remote_argv.append("--smoke-test")
        if args.check_only:
            remote_argv.append("--check-only")

        exec_snippet = (
            "import subprocess\n"
            f"cmd = {remote_argv!r}\n"
            "proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)\n"
            "for line in proc.stdout:\n"
            "    print(line, end='', flush=True)\n"
            "rc = proc.wait()\n"
            "if rc != 0:\n"
            "    raise RuntimeError(f'colab_remote_train.py exited with code {rc}')\n"
        )
        print(f"[Launcher] Запуск обучения в сессии '{session_name}'...", flush=True)
        proc = subprocess.run(_colab_cmd(args.auth, "exec", "-s", session_name, "--timeout", "1800"), input=exec_snippet, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Удалённый запуск завершился с кодом {proc.returncode}")
        print(f"=== Сессия '{session_name}' успешно завершена ===", flush=True)
    finally:
        if created and not args.keep:
            print(f"[Launcher] Останавливаю VM '{session_name}'...", flush=True)
            _run(_colab_cmd(args.auth, "stop", "-s", session_name), check=False)
        _run(_colab_cmd(args.auth, "usage"), check=False)


if __name__ == "__main__":
    main()
