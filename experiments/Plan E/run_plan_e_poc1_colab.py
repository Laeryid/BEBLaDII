"""Zero-UI Colab CLI launcher for Plan E Laboratory PoC 1 (exp_plan_e_poc1.py).

Runs on Colab T4 (with --fallback-gpu L4), guarantees `colab stop` in `finally`,
uploads exp_plan_e_poc1.py, ensures recent `transformers` (Qwen3 support) and
`datasets`, executes the experiment, and downloads the JSON summary.
"""
from __future__ import annotations

import argparse
import subprocess
import time
from pathlib import Path
from typing import List

PLAN_E_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PLAN_E_DIR.parents[1]
COLAB_EXE = PROJECT_ROOT / ".venv" / "Scripts" / "colab.exe"
OUT_DIR = PLAN_E_DIR / "output"


def _colab_cmd(auth: str, *args: str) -> List[str]:
    exe = str(COLAB_EXE) if COLAB_EXE.exists() else "colab"
    return [exe, f"--auth={auth}", *args]


def _run(cmd: List[str], check: bool = True) -> int:
    print(f"[PlanE Launcher] $ {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd)
    if check and res.returncode != 0:
        raise RuntimeError(f"Command failed ({res.returncode}): {' '.join(cmd)}")
    return res.returncode


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Plan E PoC 1 on Google Colab GPU")
    p.add_argument("--script", type=str, default="exp_plan_e_poc1.py", help="Script in experiments/Plan E/")
    p.add_argument("--extra-files", type=str, nargs="*", default=[], help="Extra helper .py files in experiments/Plan E/ to upload to /content/")
    p.add_argument("--gpu", type=str, default="T4", choices=["T4", "L4", "A100"])
    p.add_argument("--fallback-gpu", type=str, default="L4", choices=["", "T4", "L4", "A100"])
    p.add_argument("--auth", type=str, default="oauth2", choices=["oauth2", "adc"])
    p.add_argument("--model-id", type=str, default="Qwen/Qwen3-0.6B")
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--eval-every", type=int, default=300)
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--split-layer", type=int, default=12)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--timeout", type=int, default=5400)
    p.add_argument("--download-extra", type=str, nargs="*", default=[], help="Extra remote files to download (remote_path:local_filename)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    poc_script = PLAN_E_DIR / args.script
    if not poc_script.exists():
        raise FileNotFoundError(f"PoC script not found: {poc_script}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = poc_script.stem

    session_name = f"bebladii-plane-{int(time.time()) % 100000}"
    created = False
    chosen_gpu = args.gpu
    try:
        gpu_plan = [args.gpu]
        if args.fallback_gpu and args.fallback_gpu != args.gpu:
            gpu_plan.append(args.fallback_gpu)
        for target_gpu in gpu_plan:
            print(f"[PlanE Launcher] Trying GPU={target_gpu}...", flush=True)
            rc = _run(_colab_cmd(args.auth, "new", "-s", session_name, "--gpu", target_gpu), check=False)
            if rc == 0:
                created = True
                chosen_gpu = target_gpu
                break
        if not created:
            raise RuntimeError(f"Failed to allocate Colab VM (tried: {gpu_plan})")

        _run(_colab_cmd(args.auth, "upload", "-s", session_name, str(poc_script), f"/content/{args.script}"))
        for ef in args.extra_files:
            ef_path = PLAN_E_DIR / ef
            if not ef_path.exists():
                raise FileNotFoundError(f"Extra file not found: {ef_path}")
            _run(_colab_cmd(args.auth, "upload", "-s", session_name, str(ef_path), f"/content/{ef_path.name}"))

        remote_json = f"/content/{stem}_results.json"
        remote_py = f"""
import subprocess, sys, torch

print('[Remote] PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU', flush=True)

print('[Remote] Ensuring transformers>=4.51 & datasets...', flush=True)
subprocess.run(
    [sys.executable, '-m', 'pip', 'install', '-q', '--upgrade', 'transformers>=4.51.0', 'datasets', 'accelerate'],
    check=True,
)

import transformers
print('[Remote] transformers:', transformers.__version__, flush=True)

cmd = [
    sys.executable, '-u', '/content/{args.script}',
    '--model-id', {args.model_id!r},
    '--steps', '{args.steps}',
    '--batch-size', '{args.batch_size}',
    '--eval-every', '{args.eval_every}',
    '--lora-r', '{args.lora_r}',
    '--split-layer', '{args.split_layer}',
    '--lr', '{args.lr}',
    '--out-json', {remote_json!r},
]
print('[Remote] Running:', ' '.join(cmd), flush=True)
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in proc.stdout:
    print(line, end='', flush=True)
rc = proc.wait()
if rc != 0:
    raise RuntimeError(f'PoC failed with exit code {{rc}}')
"""
        print(f"[PlanE Launcher] Starting {args.script} on {chosen_gpu} session '{session_name}'...", flush=True)
        proc = subprocess.run(
            _colab_cmd(args.auth, "exec", "-s", session_name, "--timeout", str(args.timeout)),
            input=remote_py,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Remote execution failed with code {proc.returncode}")

        local_json = OUT_DIR / f"{stem}_results.json"
        _run(_colab_cmd(args.auth, "download", "-s", session_name, remote_json, str(local_json)), check=False)
        for spec in args.download_extra:
            if ":" in spec:
                rem_p, loc_n = spec.split(":", 1)
            else:
                rem_p, loc_n = spec, Path(spec).name
            _run(_colab_cmd(args.auth, "download", "-s", session_name, rem_p, str(OUT_DIR / loc_n)), check=False)
        print(f"=== Plan E PoC 1 session '{session_name}' finished ===", flush=True)
    finally:
        if created:
            print(f"[PlanE Launcher] Stopping VM '{session_name}'...", flush=True)
            _run(_colab_cmd(args.auth, "stop", "-s", session_name), check=False)
        _run(_colab_cmd(args.auth, "usage"), check=False)


if __name__ == "__main__":
    main()
