"""Portable checkpoint I/O for Plan D Variant B (TPU XLA <-> 2xT4 DDP <-> Colab T4).

Guarantees:
- Pure CPU tensors (no XLA or CUDA storage bindings).
- Strips DDP (`module.`) and torch.compile (`_orig_mod.`) prefixes on save & load.
- Atomic save via temp file + `os.replace`.
- Carries deterministic training progress & data cursor:
  `global_step`, `tokens_seen`, `stage`, `cursor={shard_idx, sample_offset}`,
  `optimizer`, `scheduler`, `config_hash`, `rng_cpu`, `meta`.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Optional, Union

import torch
import torch.nn as nn


CHECKPOINT_FORMAT_VERSION = 1


def compute_config_hash(config: Dict[str, Any]) -> str:
    """Deterministic short SHA-256 hash of a JSON-serializable config dict."""
    payload = json.dumps(config, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def unwrap_model(model: nn.Module) -> nn.Module:
    """Unwrap DDP / DataParallel / torch.compile wrappers."""
    m = model
    while True:
        if hasattr(m, "module") and isinstance(m.module, nn.Module):
            m = m.module
        elif hasattr(m, "_orig_mod") and isinstance(m._orig_mod, nn.Module):
            m = m._orig_mod
        else:
            return m


def strip_state_dict_prefixes(state_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Strip common wrapper prefixes (`module.`, `_orig_mod.`)."""
    out: Dict[str, Any] = {}
    for k, v in state_dict.items():
        nk = k
        while nk.startswith("module.") or nk.startswith("_orig_mod."):
            if nk.startswith("module."):
                nk = nk[len("module.") :]
            elif nk.startswith("_orig_mod."):
                nk = nk[len("_orig_mod.") :]
        out[nk] = v
    return out


def _to_cpu_recursive(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.detach().to("cpu")
    if isinstance(obj, dict):
        return {k: _to_cpu_recursive(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_cpu_recursive(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_to_cpu_recursive(v) for v in obj)
    return obj


def state_dict_to_cpu(state_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Copy a model state_dict to pure CPU tensors with clean keys."""
    clean = strip_state_dict_prefixes(state_dict)
    return {
        k: (v.detach().to("cpu").clone() if isinstance(v, torch.Tensor) else v)
        for k, v in clean.items()
    }


def save_portable_checkpoint(
    path: Union[str, Path],
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    global_step: int = 0,
    tokens_seen: int = 0,
    stage: str = "stage1",
    cursor: Optional[Dict[str, int]] = None,
    config_hash: str = "",
    meta: Optional[Dict[str, Any]] = None,
    cast_model_fp16: bool = False,
) -> Path:
    """Atomically save a portable CPU checkpoint safe across TPU/DDP/T4."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    base_model = unwrap_model(model)
    model_sd = state_dict_to_cpu(base_model.state_dict())
    if cast_model_fp16:
        model_sd = {
            k: (v.half() if isinstance(v, torch.Tensor) and v.is_floating_point() else v)
            for k, v in model_sd.items()
        }

    payload: Dict[str, Any] = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "saved_at_unix": round(time.time(), 2),
        "stage": str(stage),
        "global_step": int(global_step),
        "tokens_seen": int(tokens_seen),
        "cursor": dict(cursor) if cursor is not None else {"shard_idx": 0, "sample_offset": 0},
        "config_hash": str(config_hash),
        "model": model_sd,
        "optimizer": _to_cpu_recursive(optimizer.state_dict()) if optimizer is not None else None,
        "scheduler": _to_cpu_recursive(scheduler.state_dict()) if scheduler is not None else None,
        "rng_cpu": torch.get_rng_state().clone(),
        "meta": dict(meta) if meta is not None else {},
    }

    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent)
    )
    os.close(fd)
    try:
        torch.save(payload, tmp_name)
        os.replace(tmp_name, str(target))
    except Exception:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise
    return target


def load_portable_checkpoint(
    path: Union[str, Path],
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    expected_config_hash: Optional[str] = None,
    strict: bool = True,
    restore_rng: bool = False,
    return_optimizer_state: bool = False,
) -> Dict[str, Any]:
    """Load a portable CPU checkpoint into model (and optional optimizer/scheduler).

    Returns a metadata dict containing `global_step`, `tokens_seen`, `stage`,
    `cursor`, `config_hash`, and `meta`.
    """
    ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    ver = int(ckpt.get("format_version", 0))
    if ver != CHECKPOINT_FORMAT_VERSION:
        raise ValueError(
            f"Unsupported checkpoint format_version={ver} (expected {CHECKPOINT_FORMAT_VERSION})"
        )

    ckpt_hash = str(ckpt.get("config_hash", ""))
    if expected_config_hash and ckpt_hash and ckpt_hash != expected_config_hash:
        raise ValueError(
            f"Config hash mismatch on resume: ckpt={ckpt_hash} vs expected={expected_config_hash}"
        )

    base_model = unwrap_model(model)
    clean_sd = strip_state_dict_prefixes(ckpt["model"])
    missing, unexpected = base_model.load_state_dict(clean_sd, strict=strict)

    if optimizer is not None and ckpt.get("optimizer") is not None:
        optimizer.load_state_dict(ckpt["optimizer"])
    if scheduler is not None and ckpt.get("scheduler") is not None:
        scheduler.load_state_dict(ckpt["scheduler"])
    if restore_rng and ckpt.get("rng_cpu") is not None:
        torch.set_rng_state(ckpt["rng_cpu"])

    out: Dict[str, Any] = {
        "stage": str(ckpt.get("stage", "stage1")),
        "global_step": int(ckpt.get("global_step", 0)),
        "tokens_seen": int(ckpt.get("tokens_seen", 0)),
        "cursor": dict(ckpt.get("cursor", {"shard_idx": 0, "sample_offset": 0})),
        "config_hash": ckpt_hash,
        "meta": dict(ckpt.get("meta", {})),
        "missing_keys": list(missing),
        "unexpected_keys": list(unexpected),
    }
    if return_optimizer_state:
        out["optimizer_state"] = ckpt.get("optimizer")
    return out
