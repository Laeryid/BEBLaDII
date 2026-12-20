"""Cloud helpers for Plan D Variant B (GCS checkpoints + W&B metrics).

Mirrors the battle-tested pattern from `experiments/Plan E/kaggle_v2/train_plan_e_v2.py`:
- Loads `WANDB_API_KEY` and `GCP_SA_JSON` from Kaggle Secrets, Colab userdata,
  or local temp files (`/tmp/wandb_key.txt`, `/tmp/gcp_sa.json`).
- Uploads/downloads checkpoints to `gs://...` via `google.cloud.storage` SDK
  with automatic `gsutil` / `gcloud storage` CLI fallback.
- Initializes W&B safely (no crash if key or package is absent).
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from google.cloud import storage as gcs_storage  # type: ignore

    HAS_GCS_SDK = True
except Exception:
    gcs_storage = None
    HAS_GCS_SDK = False


def _gcs_cmd(subcmd: str, *args: str) -> List[str]:
    if shutil.which("gsutil"):
        return ["gsutil", subcmd, *args]
    return ["gcloud", "storage", subcmd, *args]


def _parse_gcs_uri(uri: str) -> Tuple[str, str]:
    clean = uri[5:] if uri.startswith("gs://") else uri
    bucket, _, blob = clean.partition("/")
    return bucket, blob.strip("/")


def _activate_gcloud_sa(sa_path: str) -> None:
    os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = sa_path
    if shutil.which("gcloud"):
        subprocess.run(
            ["gcloud", "auth", "activate-service-account", f"--key-file={sa_path}"],
            capture_output=True,
            text=True,
        )


def setup_cloud_secrets() -> Dict[str, bool]:
    """Auto-detect Kaggle / Colab secrets for W&B and GCP Service Account."""
    is_kaggle = os.path.exists("/kaggle/working") or "KAGGLE_KERNEL_RUN_TYPE" in os.environ
    is_colab = os.path.exists("/content") and not is_kaggle

    if is_kaggle:
        try:
            from kaggle_secrets import UserSecretsClient  # type: ignore

            client = UserSecretsClient()
            if not os.environ.get("WANDB_API_KEY", "").strip():
                try:
                    val = client.get_secret("WANDB_API_KEY")
                    if val and val.strip():
                        os.environ["WANDB_API_KEY"] = val.strip()
                        print("[Kaggle Secrets] WANDB_API_KEY loaded.", flush=True)
                except Exception as exc:
                    print(f"[Kaggle Secrets Warning] WANDB_API_KEY not found: {exc}", flush=True)

            if not os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", "").strip():
                try:
                    sa_json = client.get_secret("GCP_SA_JSON")
                    if sa_json and sa_json.strip():
                        sa_path = "/tmp/gcp_sa.json"
                        Path(sa_path).write_text(sa_json.strip(), encoding="utf-8")
                        _activate_gcloud_sa(sa_path)
                        print("[Kaggle Secrets] GCP Service Account activated.", flush=True)
                except Exception as exc:
                    print(f"[Kaggle Secrets Warning] GCP_SA_JSON not found: {exc}", flush=True)
        except Exception:
            pass

    if is_colab:
        if not os.environ.get("WANDB_API_KEY", "").strip():
            for key_path in ("/tmp/wandb_key.txt", "/content/wandb_key.txt"):
                if os.path.exists(key_path):
                    val = Path(key_path).read_text(encoding="utf-8").strip()
                    if val:
                        os.environ["WANDB_API_KEY"] = val
                        print(f"[Colab Secrets] WANDB_API_KEY loaded from {key_path}.", flush=True)
                        break
        if not os.environ.get("WANDB_API_KEY", "").strip():
            try:
                from google.colab import userdata  # type: ignore

                val = userdata.get("WANDB_API_KEY")
                if val and val.strip():
                    os.environ["WANDB_API_KEY"] = val.strip()
                    print("[Colab Secrets] WANDB_API_KEY loaded from userdata.", flush=True)
            except Exception:
                pass

        if not os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", "").strip():
            sa_path = ""
            for cand in ("/tmp/gcp_sa.json", "/content/gcp_sa.json"):
                if os.path.exists(cand):
                    sa_path = cand
                    break
            if not sa_path:
                gcp_env = os.environ.get("GCP_SA_JSON", "").strip()
                if not gcp_env:
                    try:
                        from google.colab import userdata  # type: ignore

                        gcp_env = (userdata.get("GCP_SA_JSON") or "").strip()
                    except Exception:
                        gcp_env = ""
                if gcp_env:
                    if os.path.exists(gcp_env):
                        sa_path = gcp_env
                    else:
                        sa_path = "/tmp/gcp_sa.json"
                        Path(sa_path).write_text(gcp_env, encoding="utf-8")
            if sa_path and os.path.exists(sa_path):
                _activate_gcloud_sa(sa_path)
                print(f"[Colab Secrets] GCP Service Account activated ({sa_path}).", flush=True)

    return {
        "has_wandb_key": bool(os.environ.get("WANDB_API_KEY", "").strip()),
        "has_gcp_creds": bool(os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", "").strip()),
    }


def sync_to_gcs(local_path: str | Path, gcs_dir: str) -> bool:
    """Upload a local file to `gs://bucket/prefix/<basename>`."""
    lpath = str(local_path)
    if not gcs_dir or not os.path.exists(lpath):
        return False
    fname = os.path.basename(lpath)
    dst = gcs_dir.rstrip("/") + "/" + fname
    if HAS_GCS_SDK and os.environ.get("GOOGLE_APPLICATION_CREDENTIALS"):
        try:
            bname, prefix = _parse_gcs_uri(gcs_dir)
            blob_name = f"{prefix}/{fname}" if prefix else fname
            client = gcs_storage.Client()
            client.bucket(bname).blob(blob_name).upload_from_filename(lpath)
            print(f"[GCS Sync SDK] OK -> gs://{bname}/{blob_name}", flush=True)
            return True
        except Exception as exc:
            print(f"[GCS SDK Warning] {exc} -> CLI fallback...", flush=True)
    if shutil.which("gsutil") or shutil.which("gcloud"):
        res = subprocess.run(_gcs_cmd("cp", lpath, dst), capture_output=True, text=True)
        if res.returncode == 0:
            print(f"[GCS Sync CLI] OK -> {dst}", flush=True)
            return True
        print(f"[GCS Sync Warning] Failed {dst}: {res.stderr.strip()}", flush=True)
    return False


def download_from_gcs(gcs_uri: str, local_dst: str | Path) -> bool:
    """Download `gs://bucket/blob` to `local_dst`."""
    dst = str(local_dst)
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    if HAS_GCS_SDK and os.environ.get("GOOGLE_APPLICATION_CREDENTIALS"):
        try:
            bname, blob_name = _parse_gcs_uri(gcs_uri)
            client = gcs_storage.Client()
            blob = client.bucket(bname).blob(blob_name)
            if not blob.exists():
                return False
            blob.download_to_filename(dst)
            ok = os.path.exists(dst)
            if ok:
                print(f"[GCS Download SDK] OK <- {gcs_uri}", flush=True)
            return ok
        except Exception as exc:
            print(f"[GCS Download SDK Warning] {exc} -> CLI fallback...", flush=True)
    if shutil.which("gsutil") or shutil.which("gcloud"):
        res = subprocess.run(_gcs_cmd("cp", gcs_uri, dst), capture_output=True, text=True)
        if res.returncode == 0 and os.path.exists(dst):
            print(f"[GCS Download CLI] OK <- {gcs_uri}", flush=True)
            return True
    return False


def init_wandb_safe(
    project: str,
    run_name: Optional[str],
    run_id: Optional[str],
    config: Dict[str, Any],
) -> Optional[Any]:
    """Initialize W&B if project is set and key/package are available."""
    if not project:
        return None
    if not os.environ.get("WANDB_API_KEY", "").strip():
        print("[W&B] WANDB_API_KEY not set — skipping W&B logging.", flush=True)
        return None
    try:
        import wandb  # type: ignore

        kwargs: Dict[str, Any] = {
            "project": project,
            "name": run_name or None,
            "config": config,
            "resume": "allow",
        }
        if run_id:
            kwargs["id"] = run_id
        run = wandb.init(**kwargs)
        print(f"[W&B] initialized project={project} run={run.name} id={run.id}", flush=True)
        return run
    except Exception as exc:
        print(f"[W&B Warning] failed to init: {exc}", flush=True)
        return None
