"""Zero-UI Colab CLI launcher for Plan D PoC-5 (exp_plan_d_poc5.py).

Runs on Colab L4 (fallback T4), uploads exp_plan_d_poc5.py + plan_f_kb36.py +
build_instruction_kb_dataset.py, installs faiss-cpu if needed, runs the cache+ablation
sweep, downloads JSON results, and guarantees `colab stop` in `finally`.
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
    print(f"[PoC-D5 Launcher] $ {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd)
    if check and res.returncode != 0:
        raise RuntimeError(f"Command failed ({res.returncode}): {' '.join(cmd)}")
    return res.returncode


def parse_args() -> tuple[argparse.Namespace, List[str]]:
    p = argparse.ArgumentParser(description="Run Plan D PoC-5 on Google Colab GPU")
    p.add_argument("--gpu", type=str, default="L4", choices=["T4", "L4", "A100"])
    p.add_argument("--fallback-gpu", type=str, default="T4", choices=["", "T4", "L4", "A100"])
    p.add_argument("--auth", type=str, default="oauth2", choices=["oauth2", "adc"])
    p.add_argument("--timeout", type=int, default=3600)
    return p.parse_known_args()


def main() -> None:
    args, passthrough = parse_args()
    poc_script = PLAN_D_DIR / "exp_plan_d_poc5.py"
    extra_files = [
        PROJECT_ROOT / "experiments" / "Plan F" / "plan_f_kb36.py",
        PROJECT_ROOT / "experiments" / "Plan E" / "kaggle_v2_5" / "build_instruction_kb_dataset.py",
    ]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    session_name = f"bebladii-pocd5-{int(time.time()) % 100000}"
    created = False
    chosen_gpu = args.gpu

    try:
        gpu_plan = [args.gpu]
        if args.fallback_gpu and args.fallback_gpu != args.gpu:
            gpu_plan.append(args.fallback_gpu)
        for target_gpu in gpu_plan:
            print(f"[PoC-D5 Launcher] Trying GPU={target_gpu}...", flush=True)
            rc = _run(_colab_cmd(args.auth, "new", "-s", session_name, "--gpu", target_gpu), check=False)
            if rc == 0:
                created = True
                chosen_gpu = target_gpu
                break
        if not created:
            raise RuntimeError(f"Failed to allocate Colab VM (tried: {gpu_plan})")

        _run(_colab_cmd(args.auth, "upload", "-s", session_name, str(poc_script), "/content/exp_plan_d_poc5.py"))
        for ef in extra_files:
            if ef.exists():
                _run(_colab_cmd(args.auth, "upload", "-s", session_name, str(ef), f"/content/{ef.name}"))
            else:
                print(f"[PoC-D5 Launcher] Warning: optional helper missing: {ef}", flush=True)

        remote_json = "/content/exp_plan_d_poc5_results.json"
        remote_py = f"""
import subprocess, sys, torch
print('[Remote] PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU', flush=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--upgrade', 'transformers', 'accelerate', 'datasets', 'pyarrow', 'faiss-cpu', 'scikit-learn'], check=False)

cmd = [sys.executable, '-u', '/content/exp_plan_d_poc5.py', '--out-json', {remote_json!r}] + {passthrough!r}
print('[Remote] Running:', ' '.join(cmd), flush=True)
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in proc.stdout:
    print(line, end='', flush=True)
rc = proc.wait()
if rc != 0:
    raise RuntimeError(f'PoC-D5 failed with exit code {{rc}}')
"""
        print(f"[PoC-D5 Launcher] Executing on {chosen_gpu} session '{session_name}'...", flush=True)
        proc = subprocess.run(
            _colab_cmd(args.auth, "exec", "-s", session_name, "--timeout", str(args.timeout)),
            input=remote_py,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Remote execution failed with code {proc.returncode}")

        local_json = OUT_DIR / "exp_plan_d_poc5_results.json"
        _run(_colab_cmd(args.auth, "download", "-s", session_name, remote_json, str(local_json)), check=True)
        print(f"=== PoC-D5 finished and saved to {local_json} ===", flush=True)
    finally:
        if created:
            print(f"[PoC-D5 Launcher] Stopping VM '{session_name}'...", flush=True)
            _run(_colab_cmd(args.auth, "stop", "-s", session_name), check=False)
        _run(_colab_cmd(args.auth, "usage"), check=False)


if __name__ == "__main__":
    main()
