"""Unified binary token shard format for Plan D Variant B.

Format:
- Little-endian uint32 flat token ID arrays (`*.bin`), memory-mappable on CPU.
- `manifest.json` describing tokenizer identity/hash, dtype, vocab_size,
  language tags, token counts, and shard filenames.
- `ShardCursorReader` yields `(batch, seq_len)` batches with exact deterministic
  resume via `(shard_idx, sample_offset)`.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import random
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np


SHARD_FORMAT_VERSION = 1


def hash_tokenizer_vocab(vocab_items: Sequence[Tuple[str, int]]) -> str:
    """Deterministic SHA-256 prefix over sorted (token, id) pairs."""
    h = hashlib.sha256()
    for tok, tid in sorted(vocab_items, key=lambda kv: kv[1]):
        h.update(f"{tid}:{tok}\n".encode("utf-8", errors="replace"))
    return h.hexdigest()[:16]


def _read_shard_array(fpath: Path, cache_dir: Optional[Path] = None) -> Union[np.memmap, np.ndarray]:
    """Open a uint32_le shard as memmap.

    Supports:
    1. Flat raw `*.bin` files (direct memmap).
    2. Kaggle-auto-extracted gzip shards (`shard.bin/shard.bin.gz.tmp`, direct memmap).
    3. Local/Drive compressed `*.bin.gz` files (transparently decompressed to cache).
    """
    if fpath.suffix == ".gz":
        raw_name = fpath.name[:-3]  # strip .gz
        if not fpath.exists():
            kaggle_extracted = fpath.parent / raw_name / (fpath.name + ".tmp")
            if kaggle_extracted.exists():
                return np.memmap(str(kaggle_extracted), dtype="<u4", mode="r")
            raise FileNotFoundError(
                f"Shard not found at {fpath} or Kaggle-extracted path {kaggle_extracted}"
            )
        target_dir = cache_dir if cache_dir is not None else (Path(tempfile.gettempdir()) / "bebladii_shard_cache")
        target_dir.mkdir(parents=True, exist_ok=True)
        raw_path = target_dir / raw_name
        if not raw_path.exists() or raw_path.stat().st_size == 0:
            tmp_path = raw_path.with_suffix(raw_path.suffix + ".tmp")
            with gzip.open(str(fpath), "rb") as fin, open(str(tmp_path), "wb") as fout:
                while True:
                    chunk = fin.read(16 * 1024 * 1024)
                    if not chunk:
                        break
                    fout.write(chunk)
            os.replace(str(tmp_path), str(raw_path))
        return np.memmap(str(raw_path), dtype="<u4", mode="r")
    return np.memmap(str(fpath), dtype="<u4", mode="r")


class ShardWriter:
    """Write flat uint32 token shards with automatic rotation, optional gzip, and resume."""

    def __init__(
        self,
        out_dir: Union[str, Path],
        tokenizer_name: str,
        tokenizer_hash: str,
        vocab_size: int,
        tokens_per_shard: int = 50_000_000,
        lang: str = "mix",
        compress_gzip: bool = False,
        gzip_level: int = 1,
        resume: bool = False,
        on_shard_flush: Optional[Callable[[Dict[str, Any]], None]] = None,
    ):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.tokenizer_name = str(tokenizer_name)
        self.tokenizer_hash = str(tokenizer_hash)
        self.vocab_size = int(vocab_size)
        self.tokens_per_shard = int(tokens_per_shard)
        self.default_lang = str(lang)
        self.compress_gzip = bool(compress_gzip)
        self.gzip_level = int(gzip_level)
        self.on_shard_flush = on_shard_flush

        self._buf: List[np.ndarray] = []
        self._buf_tokens = 0
        self._shards: List[Dict[str, Any]] = []
        self._total_tokens = 0
        self._shard_idx = 0

        mpath = self.out_dir / "manifest.json"
        if resume and mpath.exists():
            prev = json.loads(mpath.read_text(encoding="utf-8"))
            if prev.get("tokenizer_hash") != self.tokenizer_hash:
                raise ValueError(
                    f"Cannot resume: tokenizer_hash mismatch "
                    f"({prev.get('tokenizer_hash')} vs {self.tokenizer_hash})"
                )
            self._shards = list(prev.get("shards", []))
            self._total_tokens = int(sum(int(s["num_tokens"]) for s in self._shards))
            self._shard_idx = len(self._shards)

    def add_tokens(self, token_ids: Union[Sequence[int], np.ndarray], lang: Optional[str] = None) -> None:
        arr = np.asarray(token_ids, dtype=np.uint32).reshape(-1)
        if arr.size == 0:
            return
        if int(arr.max()) >= self.vocab_size:
            raise ValueError(
                f"Token ID {int(arr.max())} >= vocab_size {self.vocab_size}"
            )
        pos = 0
        while pos < arr.size:
            room = self.tokens_per_shard - self._buf_tokens
            take = min(room, arr.size - pos)
            self._buf.append(arr[pos : pos + take])
            self._buf_tokens += take
            pos += take
            if self._buf_tokens >= self.tokens_per_shard:
                self._flush(lang=lang or self.default_lang)

    def _write_manifest(self) -> Path:
        manifest = {
            "format_version": SHARD_FORMAT_VERSION,
            "dtype": "uint32_le",
            "compression": "gzip" if self.compress_gzip else "none",
            "tokenizer_name": self.tokenizer_name,
            "tokenizer_hash": self.tokenizer_hash,
            "vocab_size": self.vocab_size,
            "tokens_per_shard": self.tokens_per_shard,
            "total_tokens": self._total_tokens,
            "num_shards": len(self._shards),
            "shards": self._shards,
        }
        mpath = self.out_dir / "manifest.json"
        tmp = self.out_dir / "manifest.json.tmp"
        tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(str(tmp), str(mpath))
        return mpath

    def _flush(self, lang: str) -> None:
        if self._buf_tokens == 0:
            return
        merged = np.concatenate(self._buf, axis=0).astype("<u4", copy=False)
        ext = ".bin.gz" if self.compress_gzip else ".bin"
        fname = f"shard_{self._shard_idx:05d}_{lang}{ext}"
        fpath = self.out_dir / fname
        tmp_path = self.out_dir / (fname + ".tmp")
        if self.compress_gzip:
            with gzip.open(str(tmp_path), "wb", compresslevel=self.gzip_level) as f:
                f.write(merged.tobytes())
        else:
            merged.tofile(str(tmp_path))
        os.replace(str(tmp_path), str(fpath))
        sha_prefix = hashlib.sha256(merged[: min(4096, merged.size)].tobytes()).hexdigest()[:12]
        meta = {
            "file": fname,
            "num_tokens": int(merged.size),
            "raw_bytes": int(merged.nbytes),
            "file_bytes": int(fpath.stat().st_size),
            "compression": "gzip" if self.compress_gzip else "none",
            "lang": lang,
            "sha256_prefix": sha_prefix,
        }
        self._shards.append(meta)
        self._total_tokens += int(merged.size)
        self._shard_idx += 1
        self._buf.clear()
        self._buf_tokens = 0
        self._write_manifest()
        if self.on_shard_flush is not None:
            self.on_shard_flush(meta)

    def close(self) -> Path:
        self._flush(lang=self.default_lang)
        return self._write_manifest()


def load_shard_manifest(shard_dir: Union[str, Path]) -> Dict[str, Any]:
    mpath = Path(shard_dir) / "manifest.json"
    return json.loads(mpath.read_text(encoding="utf-8"))


class ShardCursorReader:
    """Deterministic sequential reader over uint32 shards with exact cursor resume.

    Each yielded sample has shape `(seq_len + 1,)` so callers can split
    `x = s[:, :-1], y = s[:, 1:]` (or mask arbitrarily for diffusion).
    """

    def __init__(
        self,
        shard_dir: Union[str, Path],
        seq_len: int,
        expected_tokenizer_hash: Optional[str] = None,
    ):
        self.shard_dir = Path(shard_dir)
        self.manifest = load_shard_manifest(self.shard_dir)
        if expected_tokenizer_hash and self.manifest.get("tokenizer_hash") != expected_tokenizer_hash:
            raise ValueError(
                f"Tokenizer hash mismatch: manifest={self.manifest.get('tokenizer_hash')} "
                f"vs expected={expected_tokenizer_hash}"
            )
        self.shards: List[Dict[str, Any]] = list(self.manifest["shards"])
        if not self.shards:
            raise ValueError(f"No shards found in {self.shard_dir}")
        self.seq_len = int(seq_len)
        self.stride = self.seq_len + 1

        self.shard_idx = 0
        self.sample_offset = 0  # in tokens inside current shard
        self._mmap: Optional[np.memmap] = None
        self._open_shard(0)

    def _open_shard(self, idx: int) -> None:
        meta = self.shards[idx]
        fpath = self.shard_dir / meta["file"]
        self._mmap = _read_shard_array(fpath)
        self.shard_idx = idx

    def state(self) -> Dict[str, int]:
        return {"shard_idx": int(self.shard_idx), "sample_offset": int(self.sample_offset)}

    def load_state(self, cursor: Dict[str, int]) -> None:
        s_idx = int(cursor.get("shard_idx", 0)) % len(self.shards)
        offset = max(0, int(cursor.get("sample_offset", 0)))
        self._open_shard(s_idx)
        n = int(self._mmap.shape[0]) if self._mmap is not None else 0
        self.sample_offset = min(offset, max(0, n - self.stride))

    def next_batch(self, batch_size: int) -> np.ndarray:
        """Return int64 array of shape `(batch_size, seq_len + 1)` and advance cursor."""
        out = np.empty((batch_size, self.stride), dtype=np.int64)
        for i in range(batch_size):
            while True:
                assert self._mmap is not None
                n = int(self._mmap.shape[0])
                if self.sample_offset + self.stride <= n:
                    s = self.sample_offset
                    out[i] = self._mmap[s : s + self.stride].astype(np.int64, copy=False)
                    self.sample_offset += self.stride
                    break
                # Wrap to next shard cleanly
                next_idx = (self.shard_idx + 1) % len(self.shards)
                self._open_shard(next_idx)
                self.sample_offset = 0
        return out


class InterleavedShardReader:
    """Deterministic multi-language interleaved reader over existing shards.

    Groups shards by `meta["lang"]` (e.g. `en`, `ru`, `cs`) and pulls every
    batch as a fixed-ratio mix (by default matching the token share of each
    language in the manifest), eliminating language-block catastrophic forgetting
    without having to rewrite the raw shard files.

    Also holds out the last `val_reserve_tokens` of each language group so
    training never overlaps with the fixed validation slices.
    """

    def __init__(
        self,
        shard_dir: Union[str, Path],
        seq_len: int,
        expected_tokenizer_hash: Optional[str] = None,
        lang_weights: Optional[Dict[str, float]] = None,
        val_reserve_tokens: int = 512_000,
        shuffle_all_cs: bool = False,
    ):
        self.shard_dir = Path(shard_dir)
        self.manifest = load_shard_manifest(self.shard_dir)
        if expected_tokenizer_hash and self.manifest.get("tokenizer_hash") != expected_tokenizer_hash:
            raise ValueError(
                f"Tokenizer hash mismatch: manifest={self.manifest.get('tokenizer_hash')} "
                f"vs expected={expected_tokenizer_hash}"
            )
        self.seq_len = int(seq_len)
        self.stride = self.seq_len + 1
        self.val_reserve_tokens = int(val_reserve_tokens)

        # Group shards by language
        by_lang: Dict[str, List[Dict[str, Any]]] = {}
        for sh in self.manifest["shards"]:
            lang = str(sh.get("lang", "mix"))
            by_lang.setdefault(lang, []).append(sh)
        self.langs = sorted(by_lang.keys())
        self.by_lang = by_lang

        # Weights: explicit or proportional to shard counts
        if lang_weights:
            raw_w = {l: float(lang_weights.get(l, 0.0)) for l in self.langs}
        else:
            raw_w = {l: float(sum(int(s["num_tokens"]) for s in by_lang[l])) for l in self.langs}
        w_sum = sum(raw_w.values()) or 1.0
        self.probs = np.array([raw_w[l] / w_sum for l in self.langs], dtype=np.float64)

        self._mmaps: Dict[str, List[np.memmap]] = {}
        self._shard_idx: Dict[str, int] = {}
        self._offset: Dict[str, int] = {}
        self._val_slices: Dict[str, np.ndarray] = {}
        self._val_shard_idx: Dict[str, int] = {}
        for l in self.langs:
            mms = [_read_shard_array(self.shard_dir / s["file"]) for s in by_lang[l]]
            # Hold out tail of the original last shard of each language for deterministic val eval
            orig_last_idx = len(mms) - 1
            last_mm = mms[orig_last_idx]
            take = min(self.val_reserve_tokens, max(self.stride * 2, last_mm.shape[0] // 20))
            self._val_slices[l] = np.array(last_mm[-take:], dtype=np.int64)

            # Deterministically shuffle `cs` shards so Python (0..5) and cs_extra
            # (JS/C++/Rust/Go, 6..N) interleave evenly.
            # Stage 1 default (`shuffle_all_cs=False`) only shuffles tail >= 6 for cursor compat;
            # Stage 2 (`shuffle_all_cs=True`, ADR 177/178) shuffles ALL cs shards to prevent Python forgetting.
            val_idx = orig_last_idx
            if l == "cs" and len(mms) > 1:
                order = list(range(len(mms)))
                if shuffle_all_cs:
                    random.Random(42).shuffle(order)
                elif len(mms) > 7:
                    head_len = 6
                    tail_order = order[head_len:]
                    random.Random(42).shuffle(tail_order)
                    order = order[:head_len] + tail_order
                mms = [mms[i] for i in order]
                by_lang[l] = [by_lang[l][i] for i in order]
                val_idx = order.index(orig_last_idx)

            self._mmaps[l] = mms
            self._shard_idx[l] = 0
            self._offset[l] = 0
            self._val_shard_idx[l] = val_idx

        self._draw_idx = 0

    def _usable_len(self, lang: str, s_idx: int) -> int:
        n = int(self._mmaps[lang][s_idx].shape[0])
        if s_idx == self._val_shard_idx[lang]:
            return max(self.stride, n - int(self._val_slices[lang].shape[0]))
        return n

    def _next_one(self, lang: str) -> np.ndarray:
        while True:
            s_idx = self._shard_idx[lang]
            off = self._offset[lang]
            n = self._usable_len(lang, s_idx)
            if off + self.stride <= n:
                seg = self._mmaps[lang][s_idx][off : off + self.stride].astype(np.int64, copy=False)
                self._offset[lang] = off + self.stride
                return seg
            self._shard_idx[lang] = (s_idx + 1) % len(self._mmaps[lang])
            self._offset[lang] = 0

    def _pick_lang(self) -> str:
        # Smooth deterministic deficit-round-robin so every mini-batch matches exact ratios
        target = self.probs * (self._draw_idx + 1)
        # Approximate using golden-ratio quasi-random sequence for zero state drift
        u = ((self._draw_idx * 0.6180339887498949) % 1.0)
        self._draw_idx += 1
        cdf = np.cumsum(self.probs)
        idx = int(np.searchsorted(cdf, u, side="right"))
        return self.langs[min(idx, len(self.langs) - 1)]

    def next_batch(self, batch_size: int) -> np.ndarray:
        out = np.empty((batch_size, self.stride), dtype=np.int64)
        for i in range(batch_size):
            out[i] = self._next_one(self._pick_lang())
        return out

    def get_val_batch(
        self,
        lang: str,
        batch_size: int = 4,
        batch_idx: int = 0,
        num_batches: int = 1,
    ) -> np.ndarray:
        """Return deterministically spaced validation windows across `_val_slices[lang]`."""
        arr = self._val_slices[lang]
        out = np.empty((batch_size, self.stride), dtype=np.int64)
        total_seqs = max(1, int(batch_size) * max(1, int(num_batches)))
        usable = max(0, int(arr.shape[0]) - self.stride)
        if usable <= 0:
            out[:] = arr[: self.stride]
            return out
        # Spread requested windows evenly across the entire holdout slice
        max_step = max(1, usable // max(1, total_seqs - 1)) if total_seqs > 1 else 0
        for i in range(batch_size):
            g_idx = batch_idx * batch_size + i
            s = min(g_idx * max_step, usable)
            out[i] = arr[s : s + self.stride]
        return out

    def state(self) -> Dict[str, Any]:
        return {
            "interleaved": True,
            "draw_idx": int(self._draw_idx),
            "shard_idx": {l: int(self._shard_idx[l]) for l in self.langs},
            "offset": {l: int(self._offset[l]) for l in self.langs},
        }

    def load_state(self, cursor: Dict[str, Any]) -> None:
        if not cursor.get("interleaved"):
            return
        self._draw_idx = int(cursor.get("draw_idx", 0))
        si_map = cursor.get("shard_idx", {})
        of_map = cursor.get("offset", {})
        for l in self.langs:
            s_idx = int(si_map.get(l, 0)) % len(self._mmaps[l])
            self._shard_idx[l] = s_idx
            n = self._usable_len(l, s_idx)
            self._offset[l] = min(max(0, int(of_map.get(l, 0))), max(0, n - self.stride))
