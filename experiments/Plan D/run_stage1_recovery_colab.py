"""Zero-UI Colab CLI launcher for Plan D Stage 1 Recovery (T4 default for min CU cost)."""
from __future__ import annotations

import argparse
import subprocess
import time
from pathlib import Path
from typing import List

PLAN_D_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PLAN_D_DIR.parents[1]
COLAB_EXE = PROJECT_ROOT / ".venv" / "Scripts" / "colab.exe"
CKPT_DIR = PLAN_D_DIR / "checkpoints"
DEFAULT_CKPT = CKPT_DIR / "planD_stage1_tpu_v1_checkpoints_step_104000.pt"


def _colab_cmd(auth: str, *args: str) -> List[str]:
    exe = str(COLAB_EXE) if COLAB_EXE.exists() else "colab"
    return [exe, f"--auth={auth}", *args]


def _run(cmd: List[str], check: bool = True) -> int:
    print(f"[Recovery Launcher] $ {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd)
    if check and res.returncode != 0:
        raise RuntimeError(f"Command failed ({res.returncode}): {' '.join(cmd)}")
    return res.returncode


def _chunked_upload(auth: str, session: str, local_file: Path, remote_path: str, tmp_root: Path) -> None:
    size_mb = local_file.stat().st_size / 1e6
    if local_file.stat().st_size <= 60 * 1024 * 1024:
        print(f"[Recovery Launcher] Uploading {local_file.name} ({size_mb:.1f} MB)...", flush=True)
        _run(_colab_cmd(auth, "upload", "-s", session, str(local_file), remote_path))
        return

    chunk_size = 45 * 1024 * 1024
    chunk_dir = tmp_root / f"_up_chunks_{local_file.stem}"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    parts: List[Path] = []
    with local_file.open("rb") as src:
        idx = 0
        while True:
            buf = src.read(chunk_size)
            if not buf:
                break
            part_p = chunk_dir / f"{local_file.name}.part{idx:03d}"
            part_p.write_bytes(buf)
            parts.append(part_p)
            idx += 1

    print(f"[Recovery Launcher] Uploading {local_file.name} ({size_mb:.1f} MB) in {len(parts)} chunks...", flush=True)
    for p_file in parts:
        for attempt in range(3):
            rc = _run(_colab_cmd(auth, "upload", "-s", session, str(p_file), f"/content/{p_file.name}"), check=False)
            if rc == 0:
                break
            if attempt == 2:
                raise RuntimeError(f"Failed uploading chunk {p_file.name}")
            time.sleep(2)

    join_py = (
        "from pathlib import Path\n"
        f"parts = sorted(Path('/content').glob('{local_file.name}.part*'))\n"
        f"out = Path({remote_path!r})\n"
        "with out.open('wb') as dst:\n"
        "    for p in parts:\n"
        "        dst.write(p.read_bytes())\n"
        "        p.unlink()\n"
        "print('Reassembled', out, round(out.stat().st_size/1e6, 1), 'MB', flush=True)\n"
    )
    rc = subprocess.run(
        _colab_cmd(auth, "exec", "-s", session, "--timeout", "180"),
        input=join_py,
        text=True,
    ).returncode
    if rc != 0:
        raise RuntimeError(f"Failed reassembling {local_file.name}")
    for p_file in parts:
        p_file.unlink(missing_ok=True)
    chunk_dir.rmdir()


def _chunked_download(auth: str, session: str, remote_path: str, local_dst: Path, tmp_root: Path) -> None:
    """Split large remote checkpoint into 45 MB chunks on Colab, download, and reassemble locally."""
    split_py = (
        "import json\n"
        "from pathlib import Path\n"
        f"src = Path({remote_path!r})\n"
        "assert src.exists(), f'Missing remote file: {src}'\n"
        "chunk_size = 45 * 1024 * 1024\n"
        "out_dir = Path('/content/_dl_chunks')\n"
        "out_dir.mkdir(parents=True, exist_ok=True)\n"
        "for old in out_dir.glob('*'): old.unlink()\n"
        "names = []\n"
        "with src.open('rb') as f:\n"
        "    idx = 0\n"
        "    while True:\n"
        "        buf = f.read(chunk_size)\n"
        "        if not buf: break\n"
        "        p = out_dir / f'part_{idx:03d}.bin'\n"
        "        p.write_bytes(buf)\n"
        "        names.append(p.name)\n"
        "        idx += 1\n"
        "(out_dir / 'manifest.json').write_text(json.dumps({'size': src.stat().st_size, 'parts': names}))\n"
        "print(f'Split {src} ({src.stat().st_size/1e6:.1f} MB) into {len(names)} chunks', flush=True)\n"
    )
    rc = subprocess.run(
        _colab_cmd(auth, "exec", "-s", session, "--timeout", "180"),
        input=split_py,
        text=True,
    ).returncode
    if rc != 0:
        raise RuntimeError(f"Failed splitting remote file {remote_path}")

    dl_dir = tmp_root / f"_dl_chunks_{local_dst.stem}"
    dl_dir.mkdir(parents=True, exist_ok=True)
    man_local = dl_dir / "manifest.json"
    _run(_colab_cmd(auth, "download", "-s", session, "/content/_dl_chunks/manifest.json", str(man_local)), check=True)
    import json
    man = json.loads(man_local.read_text(encoding="utf-8"))
    part_names: List[str] = man["parts"]
    expected_size = int(man["size"])

    print(f"[Recovery Launcher] Downloading {local_dst.name} ({expected_size/1e6:.1f} MB) in {len(part_names)} chunks...", flush=True)
    local_parts: List[Path] = []
    for pname in part_names:
        lp = dl_dir / pname
        for attempt in range(3):
            rc = _run(_colab_cmd(auth, "download", "-s", session, f"/content/_dl_chunks/{pname}", str(lp)), check=False)
            if rc == 0 and lp.exists():
                break
            if attempt == 2:
                raise RuntimeError(f"Failed downloading chunk {pname}")
            time.sleep(2)
        local_parts.append(lp)

    local_dst.parent.mkdir(parents=True, exist_ok=True)
    with local_dst.open("wb") as out_f:
        for lp in local_parts:
            out_f.write(lp.read_bytes())
            lp.unlink(missing_ok=True)
    man_local.unlink(missing_ok=True)
    dl_dir.rmdir()
    got_size = local_dst.stat().st_size
    if got_size != expected_size:
        raise RuntimeError(f"Downloaded size mismatch: {got_size} != {expected_size}")
    print(f"[Recovery Launcher] Saved verified checkpoint: {local_dst} ({got_size/1e6:.1f} MB)", flush=True)


def parse_args() -> tuple[argparse.Namespace, List[str]]:
    p = argparse.ArgumentParser(description="Run Plan D Stage 1 Recovery on Google Colab GPU")
    p.add_argument("--ckpt", type=str, default=str(DEFAULT_CKPT))
    p.add_argument("--gpu", type=str, default="T4", choices=["T4", "L4", "A100"])
    p.add_argument("--fallback-gpu", type=str, default="L4", choices=["T4", "L4", "A100"])
    p.add_argument("--auth", type=str, default="oauth2", choices=["oauth2", "adc"])
    p.add_argument("--timeout", type=int, default=14400, help="4h timeout for 2500 steps on T4")
    p.add_argument("--reuse-session", type=str, default="")
    p.add_argument("--out-ckpt-name", type=str, default="planD_stage1_recovery_step_104000_best.pt")
    p.add_argument("--out-log-name", type=str, default="planD_stage1_recovery_metrics.jsonl")
    return p.parse_known_args()


def main() -> None:
    args, passthrough = parse_args()
    ckpt_path = Path(args.ckpt)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing ckpt: {ckpt_path}")

    tmp_root = PLAN_D_DIR / "output"
    tmp_root.mkdir(parents=True, exist_ok=True)
    reusing = bool(args.reuse_session.strip())
    session_name = args.reuse_session.strip() if reusing else f"bebladii-rec-{int(time.time()) % 100000}"
    created = reusing
    chosen_gpu = args.gpu

    try:
        if not reusing:
            gpu_plan = [args.gpu]
            if args.fallback_gpu != args.gpu:
                gpu_plan.append(args.fallback_gpu)
            for target_gpu in gpu_plan:
                print(f"[Recovery Launcher] Trying GPU={target_gpu}...", flush=True)
                rc = _run(_colab_cmd(args.auth, "new", "-s", session_name, "--gpu", target_gpu), check=False)
                if rc == 0:
                    created = True
                    chosen_gpu = target_gpu
                    break
            if not created:
                raise RuntimeError(f"Failed to allocate Colab VM (tried: {gpu_plan})")
        else:
            print(f"[Recovery Launcher] Reusing live session '{session_name}'...", flush=True)

        # Upload script, patched outlier_c2f_lm_head.py, tokenizer, and base checkpoint
        uploads = [
            (PLAN_D_DIR / "run_stage1_recovery.py", "/content/run_stage1_recovery.py"),
            (PROJECT_ROOT / "storage" / "components" / "plan_d" / "outlier_c2f_lm_head.py", "/content/outlier_c2f_lm_head.py"),
        ]
        if not reusing:
            uploads.extend([
                (PROJECT_ROOT / "storage" / "components" / "tokenizer" / "tokenizer.json", "/content/tokenizer.json"),
                (ckpt_path, f"/content/{ckpt_path.name}"),
            ])

        for local_f, remote_p in uploads:
            if not local_f.exists():
                raise FileNotFoundError(f"Missing upload: {local_f}")
            _chunked_upload(args.auth, session_name, local_f, remote_p, tmp_root)

        remote_py = f"""
import shutil, subprocess, sys, torch
from pathlib import Path
print('[Remote] PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU', flush=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'datasets', 'tokenizers'], check=False)

repo = Path('/content/BEBLaDII')
if not repo.exists():
    subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/Laeryid/BEBLaDII.git', str(repo)], check=True)
else:
    subprocess.run(['git', '-C', str(repo), 'pull'], check=True)

# Apply patched outlier_c2f_lm_head.py (fixed scale * b_head / b_cluster in topk_tokens) and recovery script
shutil.copy2('/content/outlier_c2f_lm_head.py', repo / 'storage' / 'components' / 'plan_d' / 'outlier_c2f_lm_head.py')
dest_script = repo / 'experiments' / 'Plan D' / 'run_stage1_recovery.py'
shutil.copy2('/content/run_stage1_recovery.py', dest_script)
stage0_dir = repo / 'experiments' / 'Plan D' / 'output' / 'stage0_tekken_v1'

cmd = [
    sys.executable, '-u', str(dest_script),
    '--ckpt', '/content/{ckpt_path.name}',
    '--stage0-dir', str(stage0_dir),
    '--tokenizer', '/content/tokenizer.json',
    '--data-cache-dir', '/content/recovery_data',
    '--out-dir', '/content/recovery_out',
] + {passthrough!r}
print('[Remote] Running:', ' '.join(cmd), flush=True)
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, cwd=str(repo))
for line in proc.stdout:
    print(line, end='', flush=True)
rc = proc.wait()
if rc != 0:
    raise RuntimeError(f'Recovery failed with exit code {{rc}}')
"""
        print(f"[Recovery Launcher] Executing on {chosen_gpu} session '{session_name}'...", flush=True)
        proc = subprocess.run(
            _colab_cmd(args.auth, "exec", "-s", session_name, "--timeout", str(args.timeout)),
            input=remote_py,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Remote execution failed with code {proc.returncode}")

        # Download recovery metrics and best checkpoint
        local_log = CKPT_DIR / args.out_log_name
        _run(_colab_cmd(args.auth, "download", "-s", session_name, "/content/recovery_out/recovery_metrics.jsonl", str(local_log)), check=True)
        local_ckpt = CKPT_DIR / args.out_ckpt_name
        _chunked_download(args.auth, session_name, "/content/recovery_out/best_recovery.pt", local_ckpt, tmp_root)
        print(f"[Recovery Launcher] ALL DONE -> {local_ckpt} & {local_log}", flush=True)
    finally:
        if created:
            print(f"[Recovery Launcher] Stopping VM '{session_name}'...", flush=True)
            _run(_colab_cmd(args.auth, "stop", "-s", session_name), check=False)
        _run(_colab_cmd(args.auth, "usage"), check=False)


if __name__ == "__main__":
    main()
