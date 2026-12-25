"""Zero-UI Colab CLI launcher for Plan D PoC-D7 (Duo-NTK ideas for CLM & Core->AR)."""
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
DEFAULT_CKPT = PLAN_D_DIR / "checkpoints" / "planD_stage1_tpu_v1_checkpoints_step_26000.pt"


def _colab_cmd(auth: str, *args: str) -> List[str]:
    exe = str(COLAB_EXE) if COLAB_EXE.exists() else "colab"
    return [exe, f"--auth={auth}", *args]


def _run(cmd: List[str], check: bool = True) -> int:
    print(f"[PoC-D7 Launcher] $ {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd)
    if check and res.returncode != 0:
        raise RuntimeError(f"Command failed ({res.returncode}): {' '.join(cmd)}")
    return res.returncode


def parse_args() -> tuple[argparse.Namespace, List[str]]:
    p = argparse.ArgumentParser(description="Run Plan D PoC-D7 on Google Colab GPU")
    p.add_argument("--ckpt", type=str, default=str(DEFAULT_CKPT))
    p.add_argument("--gpu", type=str, default="L4", choices=["T4", "L4", "A100"])
    p.add_argument("--fallback-gpu", type=str, default="T4", choices=["T4", "L4", "A100"])
    p.add_argument("--auth", type=str, default="oauth2", choices=["oauth2", "adc"])
    p.add_argument("--timeout", type=int, default=3600)
    p.add_argument("--reuse-session", type=str, default="", help="Reuse an existing Colab session (skips VM creation & ckpt upload)")
    p.add_argument("--out-name", type=str, default="exp_plan_d_poc7_results.json")
    return p.parse_known_args()


def main() -> None:
    args, passthrough = parse_args()
    ckpt_path = Path(args.ckpt)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing ckpt: {ckpt_path}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    reusing = bool(args.reuse_session.strip())
    session_name = args.reuse_session.strip() if reusing else f"bebladii-pocd7-{int(time.time()) % 100000}"
    created = reusing
    chosen_gpu = args.gpu

    if reusing:
        uploads = [PLAN_D_DIR / "exp_plan_d_poc7.py"]
    else:
        uploads = [
            PLAN_D_DIR / "exp_plan_d_poc7.py",
            ckpt_path,
            PROJECT_ROOT / "storage" / "components" / "tokenizer" / "tokenizer.json",
        ]

    try:
        if not reusing:
            gpu_plan = [args.gpu]
            if args.fallback_gpu != args.gpu:
                gpu_plan.append(args.fallback_gpu)
            for target_gpu in gpu_plan:
                print(f"[PoC-D7 Launcher] Trying GPU={target_gpu}...", flush=True)
                rc = _run(_colab_cmd(args.auth, "new", "-s", session_name, "--gpu", target_gpu), check=False)
                if rc == 0:
                    created = True
                    chosen_gpu = target_gpu
                    break
            if not created:
                raise RuntimeError(f"Failed to allocate Colab VM (tried: {gpu_plan})")
        else:
            print(f"[PoC-D7 Launcher] Reusing live session '{session_name}'...", flush=True)

        for f in uploads:
            if not f.exists():
                raise FileNotFoundError(f"Missing upload: {f}")
            size_mb = f.stat().st_size / 1e6
            if f.stat().st_size > 60 * 1024 * 1024:
                chunk_size = 45 * 1024 * 1024
                chunk_dir = OUT_DIR / f"_chunks_{f.stem}"
                chunk_dir.mkdir(parents=True, exist_ok=True)
                parts: List[Path] = []
                with f.open("rb") as src:
                    idx = 0
                    while True:
                        buf = src.read(chunk_size)
                        if not buf:
                            break
                        part_p = chunk_dir / f"{f.name}.part{idx:03d}"
                        part_p.write_bytes(buf)
                        parts.append(part_p)
                        idx += 1
                print(f"[PoC-D7 Launcher] Uploading {f.name} ({size_mb:.1f} MB) in {len(parts)} chunks...", flush=True)
                for p_file in parts:
                    for attempt in range(3):
                        rc = _run(
                            _colab_cmd(args.auth, "upload", "-s", session_name, str(p_file), f"/content/{p_file.name}"),
                            check=False,
                        )
                        if rc == 0:
                            break
                        if attempt == 2:
                            raise RuntimeError(f"Failed uploading chunk {p_file.name}")
                        time.sleep(2)
                join_py = (
                    "from pathlib import Path\n"
                    f"parts = sorted(Path('/content').glob('{f.name}.part*'))\n"
                    f"out = Path('/content/{f.name}')\n"
                    "with out.open('wb') as dst:\n"
                    "    for p in parts:\n"
                    "        dst.write(p.read_bytes())\n"
                    "        p.unlink()\n"
                    "print('Reassembled', out, round(out.stat().st_size/1e6, 1), 'MB', flush=True)\n"
                )
                rc = subprocess.run(
                    _colab_cmd(args.auth, "exec", "-s", session_name, "--timeout", "120"),
                    input=join_py,
                    text=True,
                ).returncode
                if rc != 0:
                    raise RuntimeError(f"Failed reassembling {f.name}")
                for p_file in parts:
                    p_file.unlink(missing_ok=True)
                chunk_dir.rmdir()
            else:
                print(f"[PoC-D7 Launcher] Uploading {f.name} ({size_mb:.1f} MB)...", flush=True)
                _run(_colab_cmd(args.auth, "upload", "-s", session_name, str(f), f"/content/{f.name}"))

        remote_json = "/content/exp_plan_d_poc7_results.json"
        remote_py = f"""
import subprocess, sys, torch
from pathlib import Path
print('[Remote] PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU', flush=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'datasets', 'tokenizers'], check=False)

repo = Path('/content/BEBLaDII')
if not repo.exists():
    subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/Laeryid/BEBLaDII.git', str(repo)], check=True)
else:
    subprocess.run(['git', '-C', str(repo), 'pull'], check=True)

dest_script = repo / 'experiments' / 'Plan D' / 'exp_plan_d_poc7.py'
dest_script.write_text(Path('/content/exp_plan_d_poc7.py').read_text(encoding='utf-8'), encoding='utf-8')
stage0_dir = repo / 'experiments' / 'Plan D' / 'output' / 'stage0_tekken_v1'

cmd = [
    sys.executable, '-u', str(dest_script),
    '--ckpt', '/content/{ckpt_path.name}',
    '--stage0-dir', str(stage0_dir),
    '--tokenizer', '/content/tokenizer.json',
    '--out-json', {remote_json!r},
] + {passthrough!r}
print('[Remote] Running:', ' '.join(cmd), flush=True)
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, cwd=str(repo))
for line in proc.stdout:
    print(line, end='', flush=True)
rc = proc.wait()
if rc != 0:
    raise RuntimeError(f'PoC-D7 failed with exit code {{rc}}')
"""
        print(f"[PoC-D7 Launcher] Executing on {chosen_gpu} session '{session_name}'...", flush=True)
        proc = subprocess.run(
            _colab_cmd(args.auth, "exec", "-s", session_name, "--timeout", str(args.timeout)),
            input=remote_py,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Remote execution failed with code {proc.returncode}")

        local_json = OUT_DIR / args.out_name
        _run(_colab_cmd(args.auth, "download", "-s", session_name, remote_json, str(local_json)), check=True)
        print(f"[PoC-D7 Launcher] Results saved to: {local_json}", flush=True)
    finally:
        if created:
            print(f"[PoC-D7 Launcher] Stopping VM '{session_name}'...", flush=True)
            _run(_colab_cmd(args.auth, "stop", "-s", session_name), check=False)
        _run(_colab_cmd(args.auth, "usage"), check=False)


if __name__ == "__main__":
    main()
