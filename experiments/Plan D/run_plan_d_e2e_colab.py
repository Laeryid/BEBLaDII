"""Zero-UI Colab CLI launcher for Plan D e2e Mini-Bench (exp_plan_d_e2e.py).

Uploads exp_plan_d_e2e.py, exp_plan_d_poc2/3/4.py, and exp_plan_d_poc2_ckpt.pt to Colab T4/L4,
runs the full e2e benchmark (D2 + D3 + D4 + OutlierC2FLMHead), downloads
exp_plan_d_e2e_results.json, and guarantees `colab stop` in `finally`.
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
OUT_DIR = PLAN_D_DIR / "output"


def _colab_cmd(auth: str, *args: str) -> List[str]:
    exe = str(COLAB_EXE) if COLAB_EXE.exists() else "colab"
    return [exe, f"--auth={auth}", *args]


def _run(cmd: List[str], check: bool = True) -> int:
    print(f"[e2e Launcher] $ {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd)
    if check and res.returncode != 0:
        raise RuntimeError(f"Command failed ({res.returncode}): {' '.join(cmd)}")
    return res.returncode


def parse_args() -> tuple[argparse.Namespace, List[str]]:
    p = argparse.ArgumentParser(description="Run Plan D e2e mini-bench on Google Colab GPU")
    p.add_argument("--gpu", type=str, default="T4", choices=["T4", "L4", "A100"])
    p.add_argument("--fallback-gpu", type=str, default="L4", choices=["", "T4", "L4", "A100"])
    p.add_argument("--auth", type=str, default="oauth2", choices=["oauth2", "adc"])
    p.add_argument("--out-name", type=str, default="exp_plan_d_e2e_results.json")
    p.add_argument("--timeout", type=int, default=2400)
    return p.parse_known_args()


def main() -> None:
    args, passthrough = parse_args()
    files = [
        ("exp_plan_d_poc2.py", PLAN_D_DIR / "exp_plan_d_poc2.py"),
        ("exp_plan_d_poc3.py", PLAN_D_DIR / "exp_plan_d_poc3.py"),
        ("exp_plan_d_poc4.py", PLAN_D_DIR / "exp_plan_d_poc4.py"),
        ("exp_plan_d_e2e.py", PLAN_D_DIR / "exp_plan_d_e2e.py"),
        ("exp_plan_d_poc2_ckpt.pt", OUT_DIR / "exp_plan_d_poc2_ckpt.pt"),
    ]
    for _, fp in files:
        if not fp.exists():
            raise FileNotFoundError(f"Missing required file: {fp}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    session_name = f"bebladii-e2e-{int(time.time()) % 100000}"
    created = False
    chosen_gpu = args.gpu

    try:
        gpu_plan = [args.gpu]
        if args.fallback_gpu and args.fallback_gpu != args.gpu:
            gpu_plan.append(args.fallback_gpu)
        for target_gpu in gpu_plan:
            print(f"[e2e Launcher] Trying GPU={target_gpu}...", flush=True)
            rc = _run(_colab_cmd(args.auth, "new", "-s", session_name, "--gpu", target_gpu), check=False)
            if rc == 0:
                created = True
                chosen_gpu = target_gpu
                break
        if not created:
            raise RuntimeError(f"Failed to allocate Colab VM (tried: {gpu_plan})")

        for remote_name, local_fp in files:
            _run(_colab_cmd(args.auth, "upload", "-s", session_name, str(local_fp), f"/content/{remote_name}"))

        remote_json = f"/content/{args.out_name}"
        remote_py = f"""
import subprocess, sys, torch
print('[Remote] PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU', flush=True)

cmd = [sys.executable, '-u', '/content/exp_plan_d_e2e.py',
       '--ckpt', '/content/exp_plan_d_poc2_ckpt.pt',
       '--out-json', {remote_json!r}] + {passthrough!r}
print('[Remote] Running:', ' '.join(cmd), flush=True)
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in proc.stdout:
    print(line, end='', flush=True)
rc = proc.wait()
if rc != 0:
    raise RuntimeError(f'Plan D e2e failed with exit code {{rc}}')
"""
        print(f"[e2e Launcher] Executing on {chosen_gpu} session '{session_name}'...", flush=True)
        proc = subprocess.run(
            _colab_cmd(args.auth, "exec", "-s", session_name, "--timeout", str(args.timeout)),
            input=remote_py,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Remote execution failed with code {proc.returncode}")

        local_json = OUT_DIR / args.out_name
        _run(_colab_cmd(args.auth, "download", "-s", session_name, remote_json, str(local_json)), check=True)
        print(f"=== Plan D e2e finished and saved to {local_json} ===", flush=True)
    finally:
        if created:
            print(f"[e2e Launcher] Stopping VM '{session_name}'...", flush=True)
            _run(_colab_cmd(args.auth, "stop", "-s", session_name), check=False)
        _run(_colab_cmd(args.auth, "usage"), check=False)


if __name__ == "__main__":
    main()
