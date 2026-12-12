"""Zero-UI Colab CLI launcher for Plan D Laboratory PoC (exp_plan_d_poc.py).

Runs on Colab T4 (with --fallback-gpu L4), guarantees `colab stop` in `finally`,
and writes nothing to GCS. Optionally runs both ZCA-skeleton (Plan D) and
--random-skeleton (A/B control) in the same VM session to save setup time.
"""
from __future__ import annotations

import argparse
import subprocess
import time
from pathlib import Path
from typing import List

PLAN_D_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PLAN_D_DIR.parents[1]
COLAB_EXE = PROJECT_ROOT / ".venv" / "Scripts" / "colab.exe"
POC_SCRIPT = PLAN_D_DIR / "exp_plan_d_poc.py"
OUT_DIR = PLAN_D_DIR / "output"


def _colab_cmd(auth: str, *args: str) -> List[str]:
    exe = str(COLAB_EXE) if COLAB_EXE.exists() else "colab"
    return [exe, f"--auth={auth}", *args]


def _run(cmd: List[str], check: bool = True) -> int:
    print(f"[PlanD Launcher] $ {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd)
    if check and res.returncode != 0:
        raise RuntimeError(f"Command failed ({res.returncode}): {' '.join(cmd)}")
    return res.returncode


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Plan D PoC on Google Colab GPU")
    p.add_argument("--script", type=str, default="exp_plan_d_poc.py", help="Script filename in experiments/Plan D/")
    p.add_argument("--gpu", type=str, default="T4", choices=["T4", "L4", "A100"])
    p.add_argument("--fallback-gpu", type=str, default="L4", choices=["", "T4", "L4", "A100"])
    p.add_argument("--auth", type=str, default="oauth2", choices=["oauth2", "adc"])
    p.add_argument("--s1-steps", type=int, default=1500)
    p.add_argument("--s2-steps", type=int, default=3000)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--run-ab", action="store_true", help="Also run --random-skeleton A/B control in same session")
    p.add_argument("--download-ckpt", action="store_true", help="Save and download fp16 checkpoint (.pt)")
    p.add_argument("--timeout", type=int, default=5400)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    poc_script = PLAN_D_DIR / args.script
    if not poc_script.exists():
        raise FileNotFoundError(f"PoC script not found: {poc_script}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = poc_script.stem

    session_name = f"bebladii-pland-{int(time.time()) % 100000}"
    created = False
    chosen_gpu = args.gpu
    try:
        gpu_plan = [args.gpu]
        if args.fallback_gpu and args.fallback_gpu != args.gpu:
            gpu_plan.append(args.fallback_gpu)
        for target_gpu in gpu_plan:
            print(f"[PlanD Launcher] Trying GPU={target_gpu}...", flush=True)
            rc = _run(_colab_cmd(args.auth, "new", "-s", session_name, "--gpu", target_gpu), check=False)
            if rc == 0:
                created = True
                chosen_gpu = target_gpu
                break
        if not created:
            raise RuntimeError(f"Failed to allocate Colab VM (tried: {gpu_plan})")

        _run(_colab_cmd(args.auth, "upload", "-s", session_name, str(poc_script), f"/content/{args.script}"))

        runs = [
            ("zca", []),
        ]
        if args.run_ab:
            runs.append(("random", ["--random-skeleton"]))

        ckpt_remote = f"/content/{stem}_ckpt.pt" if args.download_ckpt else ""

        remote_py = f"""
import subprocess, sys, torch

print('[Remote] PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU', flush=True)

print('[Remote] Ensuring sentence-transformers & datasets...', flush=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'sentence-transformers', 'datasets'], check=True)

runs = {runs!r}
for tag, extra in runs:
    print(f'\\n==================== STARTING RUN: {{tag}} ====================', flush=True)
    cmd = [
        sys.executable, '-u', '/content/{args.script}',
        '--s1-steps', '{args.s1_steps}',
        '--s2-steps', '{args.s2_steps}',
        '--eval-every', '{args.eval_every}',
        '--out-json', f'/content/{stem}_{{tag}}.json',
    ] + extra
    if {bool(args.download_ckpt)!r} and tag == 'zca':
        cmd += ['--out-ckpt', {ckpt_remote!r}]
    print('[Remote] Running:', ' '.join(cmd), flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in proc.stdout:
        print(line, end='', flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f'Run {{tag}} failed with exit code {{rc}}')
"""
        print(f"[PlanD Launcher] Starting {args.script} on {chosen_gpu} session '{session_name}'...", flush=True)
        proc = subprocess.run(
            _colab_cmd(args.auth, "exec", "-s", session_name, "--timeout", str(args.timeout)),
            input=remote_py,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Remote execution failed with code {proc.returncode}")

        # Download JSON summaries and optional checkpoint before stopping VM
        for tag, _ in runs:
            local_json = OUT_DIR / f"{stem}_{tag}.json"
            _run(_colab_cmd(args.auth, "download", "-s", session_name, f"/content/{stem}_{tag}.json", str(local_json)), check=False)
        if args.download_ckpt:
            local_ckpt = OUT_DIR / f"{stem}_ckpt.pt"
            _run(_colab_cmd(args.auth, "download", "-s", session_name, ckpt_remote, str(local_ckpt)), check=False)

        print(f"=== Plan D PoC session '{session_name}' finished ===", flush=True)
    finally:
        if created:
            print(f"[PlanD Launcher] Stopping VM '{session_name}'...", flush=True)
            _run(_colab_cmd(args.auth, "stop", "-s", session_name), check=False)
        _run(_colab_cmd(args.auth, "usage"), check=False)


if __name__ == "__main__":
    main()
