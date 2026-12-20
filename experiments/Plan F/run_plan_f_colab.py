"""Zero-UI Colab CLI launcher for Plan F Laboratory PoCs.

Runs on Colab L4 (with --fallback-gpu A100), guarantees `colab stop` in `finally`,
uploads the PoC script + shared helpers (`plan_f_kb36.py`, `build_instruction_kb_dataset.py`),
ensures recent `transformers`, `datasets`, `accelerate`, `bitsandbytes`, `sentencepiece`, `pyarrow`,
executes the experiment, and downloads the JSON summary.
"""
from __future__ import annotations

import argparse
import subprocess
import time
from pathlib import Path
from typing import List

PLAN_F_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PLAN_F_DIR.parents[1]
COLAB_EXE = PROJECT_ROOT / ".venv" / "Scripts" / "colab.exe"
OUT_DIR = PLAN_F_DIR / "output"


def _colab_cmd(auth: str, *args: str) -> List[str]:
    exe = str(COLAB_EXE) if COLAB_EXE.exists() else "colab"
    return [exe, f"--auth={auth}", *args]


def _run(cmd: List[str], check: bool = True) -> int:
    print(f"[PlanF Launcher] $ {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd)
    if check and res.returncode != 0:
        raise RuntimeError(f"Command failed ({res.returncode}): {' '.join(cmd)}")
    return res.returncode


def parse_args() -> tuple[argparse.Namespace, List[str]]:
    p = argparse.ArgumentParser(description="Run Plan F PoC on Google Colab GPU")
    p.add_argument("--script", type=str, default="exp_plan_f_poc1.py", help="Script in experiments/Plan F/")
    p.add_argument(
        "--extra-files",
        type=str,
        nargs="*",
        default=[
            "plan_f_kb36.py",
            "../Plan E/kaggle_v2_5/build_instruction_kb_dataset.py",
        ],
        help="Extra helper .py files (relative to experiments/Plan F/) to upload to /content/",
    )
    p.add_argument("--gpu", type=str, default="L4", choices=["T4", "L4", "A100"])
    p.add_argument("--fallback-gpu", type=str, default="A100", choices=["", "T4", "L4", "A100"])
    p.add_argument("--auth", type=str, default="oauth2", choices=["oauth2", "adc"])
    p.add_argument("--timeout", type=int, default=5400)
    p.add_argument("--retries", type=int, default=1, help="Number of VM allocation attempts")
    p.add_argument("--retry-base-sec", type=int, default=30, help="Base backoff seconds (doubled on each retry)")
    p.add_argument("--download-extra", type=str, nargs="*", default=[], help="Extra remote files (remote_path:local_filename)")
    return p.parse_known_args()


def main() -> None:
    args, passthrough = parse_args()
    poc_script = PLAN_F_DIR / args.script
    if not poc_script.exists():
        raise FileNotFoundError(f"PoC script not found: {poc_script}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = poc_script.stem

    session_name = f"bebladii-planf-{int(time.time()) % 100000}"
    created = False
    chosen_gpu = args.gpu
    try:
        gpu_plan = [args.gpu]
        if args.fallback_gpu and args.fallback_gpu != args.gpu:
            gpu_plan.append(args.fallback_gpu)
        for attempt in range(1, max(1, args.retries) + 1):
            for target_gpu in gpu_plan:
                print(f"[PlanF Launcher] Attempt {attempt}/{args.retries}: Trying GPU={target_gpu}...", flush=True)
                rc = _run(_colab_cmd(args.auth, "new", "-s", session_name, "--gpu", target_gpu), check=False)
                if rc == 0:
                    created = True
                    chosen_gpu = target_gpu
                    break
            if created:
                break
            if attempt < args.retries:
                wait_sec = args.retry_base_sec * (2 ** (attempt - 1))
                print(f"[PlanF Launcher] Allocation failed; waiting {wait_sec}s before retry {attempt + 1}/{args.retries}...", flush=True)
                time.sleep(wait_sec)
        if not created:
            raise RuntimeError(f"Failed to allocate Colab VM after {args.retries} attempts (tried: {gpu_plan})")

        _run(_colab_cmd(args.auth, "upload", "-s", session_name, str(poc_script), f"/content/{poc_script.name}"))
        for ef in args.extra_files:
            ef_path = (PLAN_F_DIR / ef).resolve()
            if not ef_path.exists():
                raise FileNotFoundError(f"Extra file not found: {ef_path}")
            _run(_colab_cmd(args.auth, "upload", "-s", session_name, str(ef_path), f"/content/{ef_path.name}"))

        remote_json = f"/content/{stem}_results.json"
        remote_py = f"""
import subprocess, sys, torch

print('[Remote] PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU', flush=True)

print('[Remote] Ensuring transformers, datasets, accelerate, bitsandbytes, sentencepiece, pyarrow...', flush=True)
subprocess.run(
    [sys.executable, '-m', 'pip', 'install', '-q', '--upgrade',
     'transformers', 'datasets', 'accelerate', 'bitsandbytes', 'sentencepiece', 'pyarrow'],
    check=True,
)

import transformers
print('[Remote] transformers:', transformers.__version__, flush=True)

cmd = [
    sys.executable, '-u', '/content/{poc_script.name}',
    '--out-json', {remote_json!r},
] + {passthrough!r}
print('[Remote] Running:', ' '.join(cmd), flush=True)
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in proc.stdout:
    print(line, end='', flush=True)
rc = proc.wait()
if rc != 0:
    raise RuntimeError(f'PoC failed with exit code {{rc}}')
"""
        print(f"[PlanF Launcher] Starting {poc_script.name} on {chosen_gpu} session '{session_name}'...", flush=True)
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
        print(f"=== Plan F session '{session_name}' finished ===", flush=True)
    finally:
        if created:
            print(f"[PlanF Launcher] Stopping VM '{session_name}'...", flush=True)
            _run(_colab_cmd(args.auth, "stop", "-s", session_name), check=False)
        _run(_colab_cmd(args.auth, "usage"), check=False)


if __name__ == "__main__":
    main()
