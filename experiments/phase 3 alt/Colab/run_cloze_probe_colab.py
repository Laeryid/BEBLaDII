"""Zero-UI Colab CLI launcher for the isolated Cloze / Latent-MLM capacity probe.

Guarantees VM termination (`colab stop`) in `finally` to avoid burning Compute Units.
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
REMOTE_HELPER = COLAB_DIR / "colab_remote_train.py"
PROBE_SCRIPT = ALT_DIR / "exp_cloze_mlm_probe.py"
GCP_SA_LOCAL = PROJECT_ROOT / ".keys" / "gcp_sa.json"

DEFAULT_CKPT_GCS = "gs://bebladii-weigths-us/planC/Phase3_Alt_Diffusion/v2_safe_all5/checkpoints/phase3_alt_step_76500.pt"


def _colab_cmd(auth: str, *args: str) -> List[str]:
    exe = str(COLAB_EXE) if COLAB_EXE.exists() else "colab"
    return [exe, f"--auth={auth}", *args]


def _run(cmd: List[str], check: bool = True) -> int:
    print(f"[Cloze Launcher] $ {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd)
    if check and res.returncode != 0:
        raise RuntimeError(f"Command failed ({res.returncode}): {' '.join(cmd)}")
    return res.returncode


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Cloze/Latent-MLM probe on Google Colab GPU")
    p.add_argument("--gpu", type=str, default="T4", choices=["T4", "L4", "A100"])
    p.add_argument("--auth", type=str, default="oauth2", choices=["oauth2", "adc"])
    p.add_argument("--dataset-phase", type=str, default="phase3", choices=["phase2", "phase3"])
    p.add_argument("--ckpt-gcs", type=str, default=DEFAULT_CKPT_GCS)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--eval-batches", type=int, default=8)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--timeout", type=int, default=3600)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    session_name = f"bebladii-cloze-{int(time.time()) % 100000}"
    created = False
    try:
        _run(_colab_cmd(args.auth, "new", "-s", session_name, "--gpu", args.gpu))
        created = True

        if GCP_SA_LOCAL.exists():
            _run(_colab_cmd(args.auth, "upload", "-s", session_name, str(GCP_SA_LOCAL), "/tmp/gcp_sa.json"))
        _run(_colab_cmd(args.auth, "upload", "-s", session_name, str(REMOTE_HELPER), "/content/colab_remote_train.py"))
        _run(_colab_cmd(args.auth, "upload", "-s", session_name, str(PROBE_SCRIPT), "/tmp/exp_cloze_mlm_probe.py"))

        remote_py = f"""
import os, shutil, subprocess, sys
from pathlib import Path
sys.path.insert(0, '/content')
import colab_remote_train as crt

crt.setup_hardware_info()
crt.setup_packages()
env = crt.setup_auth()
crt.setup_repo()
crt.sync_datasets(env, skip_sync=False, dataset_phase={args.dataset_phase!r})

dst_probe = crt.PROJECT_ROOT / 'experiments' / 'phase 3 alt' / 'exp_cloze_mlm_probe.py'
shutil.copy2('/tmp/exp_cloze_mlm_probe.py', dst_probe)

ckpt_local = Path('/content/step_76500.pt')
if not ckpt_local.exists():
    print('[Cloze Remote] Downloading checkpoint from GCS...', flush=True)
    subprocess.run(crt._gcs_cmd('cp', {args.ckpt_gcs!r}, str(ckpt_local)), check=True, env=env)

ds_dir = crt.DATA_ROOT / {args.dataset_phase!r} / 'data'
train_pq = ds_dir / f'train_{args.dataset_phase}.parquet'
val_pq = ds_dir / f'val_{args.dataset_phase}.parquet'
enc_w = crt.DATA_ROOT / 'phase1' / 'encoder' / 'weights_emb_int8_fp16.pt'
dec_w = crt.DATA_ROOT / 'phase2' / 'decoder' / 'weights_fp16.pt'
sw_m = crt.DATA_ROOT / 'phase1' / 'data' / 'tekken_stopwords_mask.pt'

cmd = [
    sys.executable, '-u', str(dst_probe),
    '--ckpt', str(ckpt_local),
    '--train-parquet', str(train_pq),
    '--val-parquet', str(val_pq),
    '--encoder-weights', str(enc_w),
    '--decoder-weights', str(dec_w),
    '--stopwords-mask', str(sw_m),
    '--steps', '{args.steps}',
    '--batch-size', '{args.batch_size}',
    '--grad-accum', '{args.grad_accum}',
    '--lr', '{args.lr}',
    '--eval-every', '{args.eval_every}',
    '--eval-batches', '{args.eval_batches}',
    '--log-every', '{args.log_every}',
]
print('[Cloze Remote] Running:', ' '.join(cmd), flush=True)
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
for line in proc.stdout:
    print(line, end='', flush=True)
rc = proc.wait()
if rc != 0:
    raise RuntimeError(f'exp_cloze_mlm_probe.py exited with code {{rc}}')
"""
        print(f"[Cloze Launcher] Starting probe on {args.gpu} session '{session_name}'...", flush=True)
        proc = subprocess.run(
            _colab_cmd(args.auth, "exec", "-s", session_name, "--timeout", str(args.timeout)),
            input=remote_py,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Remote execution failed with code {proc.returncode}")
        print(f"=== Cloze probe session '{session_name}' finished ===", flush=True)
    finally:
        if created:
            print(f"[Cloze Launcher] Stopping VM '{session_name}'...", flush=True)
            _run(_colab_cmd(args.auth, "stop", "-s", session_name), check=False)
        _run(_colab_cmd(args.auth, "usage"), check=False)


if __name__ == "__main__":
    main()
