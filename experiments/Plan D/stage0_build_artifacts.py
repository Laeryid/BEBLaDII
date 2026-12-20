"""Stage 0 artifact builder for Plan D Variant B.

Builds and freezes the shared artifacts required before the 0.5B smoke-run and
portable TPU / Kaggle 2xT4 / Colab T4 pretraining:
  1. Tokenizer metadata & deterministic `tokenizer_hash`.
  2. ZCA-whitened `S_bank` (`(V, d_zca)`, default `d_zca=96`) + `(zca_mean, zca_W)`.
  3. Canonical `OutlierC2FLMHead` partition (`Cluster-First H + Outlier K-Means`).
  4. Optional smoke shard (`uint32_le` + `manifest.json`).
  5. `stage0_manifest.json` tying all artifacts together with hashes.

Examples:
  # Fast local CPU smoke test (synthetic embeddings, no download):
  .venv\\Scripts\\python.exe "experiments/Plan D/stage0_build_artifacts.py" \\
      --out-dir "experiments/Plan D/output/stage0_smoke" \\
      --vocab-size 4096 --emb-dim 256 --zca-dim 96 \\
      --n-head 512 --k-init 600 --m-max 24 --tau-cos 0.45 \\
      --mode synthetic --smoke-shards

  # Real 152K artifact build from saved embeddings `.pt` / `.npy`:
  .venv\\Scripts\\python.exe "experiments/Plan D/stage0_build_artifacts.py" \\
      --out-dir "experiments/Plan D/output/stage0_v1" \\
      --mode embeddings --emb-path path/to/embeddings.pt \\
      --tokenizer-dir "storage/components/tokenizer" \\
      --zca-dim 96 --n-head 10000 --k-init 18000 --m-max 24 --tau-cos 0.45
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from storage.components.plan_d import (  # noqa: E402
    ShardWriter,
    build_outlier_c2f_partition,
    compute_config_hash,
    hash_tokenizer_vocab,
    save_partition,
)


def _load_tokenizer_meta(tokenizer_dir: Optional[str], fallback_vocab: int) -> Dict[str, Any]:
    """Read tokenizer metadata and compute deterministic vocab hash."""
    if tokenizer_dir:
        tdir = Path(tokenizer_dir)
        tjson = tdir / "tokenizer.json"
        if tjson.exists():
            data = json.loads(tjson.read_text(encoding="utf-8"))
            vocab_dict: Dict[str, int] = data.get("model", {}).get("vocab", {})
            added = data.get("added_tokens", [])
            items = list(vocab_dict.items()) + [
                (str(tok.get("content", "")), int(tok["id"]))
                for tok in added
                if "id" in tok
            ]
            # Deduplicate by id keeping first
            by_id: Dict[int, str] = {}
            for tok_str, tid in items:
                if tid not in by_id:
                    by_id[int(tid)] = tok_str
            dedup_items = [(v, k) for k, v in by_id.items()]
            tok_hash = hash_tokenizer_vocab(dedup_items)
            vsize = max(by_id.keys()) + 1 if by_id else fallback_vocab
            return {
                "tokenizer_source": str(tdir),
                "tokenizer_hash": tok_hash,
                "vocab_size": int(vsize),
                "num_entries": len(by_id),
            }

    # Synthetic/fallback deterministic identity
    synth_items = [(f"<tok_{i}>", i) for i in range(fallback_vocab)]
    return {
        "tokenizer_source": tokenizer_dir or "synthetic",
        "tokenizer_hash": hash_tokenizer_vocab(synth_items),
        "vocab_size": int(fallback_vocab),
        "num_entries": int(fallback_vocab),
    }


def compute_zca_bank(
    E: np.ndarray,
    zca_dim: int = 96,
    eps: float = 1e-4,
    fit_max_samples: int = 65536,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit ZCA whitening and project embeddings to L2-normalized `(V, zca_dim)` bank."""
    E_f = np.asarray(E, dtype=np.float32)
    V, D = E_f.shape
    out_dim = min(int(zca_dim), D)

    if V > fit_max_samples:
        rng = np.random.default_rng(seed)
        idx = rng.choice(V, size=fit_max_samples, replace=False)
        X_fit = E_f[idx]
    else:
        X_fit = E_f

    mean = X_fit.mean(axis=0, keepdims=True)
    Xc = X_fit - mean
    cov = (Xc.T @ Xc) / max(1, Xc.shape[0] - 1)
    eigvals, eigvecs = np.linalg.eigh(cov.astype(np.float64))
    # Sort descending so top `out_dim` variance axes are kept
    order = np.argsort(eigvals)[::-1][:out_dim]
    evals = np.maximum(eigvals[order], 0.0)
    evecs = eigvecs[:, order]  # (D, out_dim)

    inv_sqrt = 1.0 / np.sqrt(evals + float(eps))
    zca_W = (evecs * inv_sqrt[None, :]).astype(np.float32)  # (D, out_dim)

    S_bank = (E_f - mean) @ zca_W
    norms = np.linalg.norm(S_bank, axis=-1, keepdims=True)
    S_bank = (S_bank / np.maximum(norms, 1e-8)).astype(np.float32)
    return S_bank, mean.squeeze(0).astype(np.float32), zca_W


def _load_or_make_embeddings(args: argparse.Namespace, vocab_size: int) -> torch.Tensor:
    if args.mode == "synthetic":
        g = torch.Generator().manual_seed(args.seed)
        # Create mildly clustered synthetic vectors so outlier k-means behaves realistically
        n_proto = max(16, vocab_size // 32)
        protos = torch.randn(n_proto, args.emb_dim, generator=g)
        protos = protos / protos.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        assign = torch.randint(0, n_proto, (vocab_size,), generator=g)
        noise = torch.randn(vocab_size, args.emb_dim, generator=g) * 0.35
        E = protos[assign] + noise
        E = E / E.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        return E.float()

    if args.mode == "embeddings":
        if not args.emb_path:
            raise ValueError("--emb-path is required for --mode embeddings")
        p = Path(args.emb_path)
        if p.suffix == ".npy":
            arr = np.load(str(p))
            return torch.from_numpy(arr).float()
        obj = torch.load(str(p), map_location="cpu", weights_only=False)
        if isinstance(obj, torch.Tensor):
            return obj.float()
        if isinstance(obj, dict) and "embeddings" in obj:
            return obj["embeddings"].float()
        raise ValueError(f"Unsupported embedding file contents in {p}")

    raise ValueError(f"Unsupported --mode {args.mode}")


def _load_or_make_freq(freq_path: Optional[str], vocab_size: int) -> np.ndarray:
    if freq_path:
        p = Path(freq_path)
        if p.suffix == ".npy":
            arr = np.load(str(p)).astype(np.float64)
        else:
            arr = np.asarray(json.loads(p.read_text(encoding="utf-8")), dtype=np.float64)
        if arr.shape[0] != vocab_size:
            raise ValueError(f"freq length {arr.shape[0]} != vocab_size {vocab_size}")
        return arr
    # Deterministic Zipf proxy when corpus frequencies are not yet computed
    ranks = np.arange(vocab_size, dtype=np.float64)
    return 1.0 / (ranks + 10.0)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Plan D Variant B — Stage 0 Artifact Builder")
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--mode", choices=["synthetic", "embeddings"], default="synthetic")
    p.add_argument("--emb-path", type=str, default=None)
    p.add_argument("--freq-path", type=str, default=None)
    p.add_argument("--tokenizer-dir", type=str, default=None)
    p.add_argument("--vocab-size", type=int, default=4096)
    p.add_argument("--emb-dim", type=int, default=256)
    p.add_argument("--zca-dim", type=int, default=96)
    p.add_argument("--zca-eps", type=float, default=1e-4)
    p.add_argument("--n-head", type=int, default=512)
    p.add_argument("--k-init", type=int, default=600)
    p.add_argument("--m-max", type=int, default=24)
    p.add_argument("--tau-cos", type=float, default=0.45)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke-shards", action="store_true")
    p.add_argument("--smoke-tokens", type=int, default=32768)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tok_meta = _load_tokenizer_meta(args.tokenizer_dir, fallback_vocab=args.vocab_size)
    E = _load_or_make_embeddings(args, vocab_size=tok_meta["vocab_size"])
    vocab_size, emb_dim = int(E.shape[0]), int(E.shape[1])
    if tok_meta["vocab_size"] != vocab_size:
        tok_meta["vocab_size"] = vocab_size

    # 1. Fit ZCA S_bank
    S_bank, zca_mean, zca_W = compute_zca_bank(
        E.numpy(), zca_dim=args.zca_dim, eps=args.zca_eps, seed=args.seed
    )
    zca_path = out_dir / "s_bank_zca.pt"
    torch.save(
        {
            "s_bank": torch.from_numpy(S_bank),
            "zca_mean": torch.from_numpy(zca_mean),
            "zca_W": torch.from_numpy(zca_W),
            "zca_dim": int(S_bank.shape[1]),
            "raw_emb_dim": emb_dim,
            "zca_eps": float(args.zca_eps),
            "tokenizer_hash": tok_meta["tokenizer_hash"],
        },
        str(zca_path),
    )

    # 2. Build canonical OutlierC2FLMHead partition
    freq = _load_or_make_freq(args.freq_path, vocab_size=vocab_size)
    partition = build_outlier_c2f_partition(
        W_vocab=E,
        token_freq=freq,
        n_head_req=args.n_head,
        k_init=args.k_init,
        m_max=args.m_max,
        tau_cos=args.tau_cos,
        rounds=args.rounds,
        seed=args.seed,
    )
    part_path = save_partition(partition, out_dir / "outlier_c2f_partition.pt")

    # 3. Optional smoke shards
    shard_manifest_path: Optional[str] = None
    if args.smoke_shards:
        rng = np.random.default_rng(args.seed)
        writer = ShardWriter(
            out_dir=out_dir / "smoke_shards",
            tokenizer_name=tok_meta["tokenizer_source"],
            tokenizer_hash=tok_meta["tokenizer_hash"],
            vocab_size=vocab_size,
            tokens_per_shard=max(4096, args.smoke_tokens // 2),
            lang="mix",
        )
        toks = rng.integers(0, vocab_size, size=args.smoke_tokens, dtype=np.uint32)
        writer.add_tokens(toks, lang="mix")
        shard_manifest_path = str(writer.close())

    cfg_for_hash = {
        "tokenizer_hash": tok_meta["tokenizer_hash"],
        "vocab_size": vocab_size,
        "zca_dim": int(S_bank.shape[1]),
        "n_head": int(args.n_head),
        "k_init": int(args.k_init),
        "m_max": int(args.m_max),
        "tau_cos": float(args.tau_cos),
        "rounds": int(args.rounds),
    }

    manifest = {
        "stage": "stage0",
        "mode": args.mode,
        "config_hash": compute_config_hash(cfg_for_hash),
        "tokenizer": tok_meta,
        "s_bank_path": str(zca_path),
        "partition_path": str(part_path),
        "smoke_shard_manifest": shard_manifest_path,
        "zca_shape": list(S_bank.shape),
        "partition_geom": partition["geom"],
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    mpath = out_dir / "stage0_manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
