"""Unified binary token shard format for Plan D Variant B.

Format:
- Little-endian uint32 flat token ID arrays (`*.bin`), memory-mappable on CPU.
- `manifest.json` describing tokenizer identity/hash, dtype, vocab_size,
  language tags, token counts, and shard filenames.
- `ShardCursorReader` yields `(batch, seq_len)` batches with exact deterministic
  resume via `(shard_idx, sample_offset)`.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np


SHARD_FORMAT_VERSION = 1


def hash_tokenizer_vocab(vocab_items: Sequence[Tuple[str, int]]) -> str:
    """Deterministic SHA-256 prefix over sorted (token, id) pairs."""
    h = hashlib.sha256()
    for tok, tid in sorted(vocab_items, key=lambda kv: kv[1]):
        h.update(f"{tid}:{tok}\n".encode("utf-8", errors="replace"))
    return h.hexdigest()[:16]


class ShardWriter:
    """Write flat uint32 token shards with automatic rotation and manifest generation."""

    def __init__(
        self,
        out_dir: Union[str, Path],
        tokenizer_name: str,
        tokenizer_hash: str,
        vocab_size: int,
        tokens_per_shard: int = 50_000_000,
        lang: str = "mix",
    ):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.tokenizer_name = str(tokenizer_name)
        self.tokenizer_hash = str(tokenizer_hash)
        self.vocab_size = int(vocab_size)
        self.tokens_per_shard = int(tokens_per_shard)
        self.default_lang = str(lang)

        self._buf: List[np.ndarray] = []
        self._buf_tokens = 0
        self._shards: List[Dict[str, Any]] = []
        self._total_tokens = 0
        self._shard_idx = 0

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

    def _flush(self, lang: str) -> None:
        if self._buf_tokens == 0:
            return
        merged = np.concatenate(self._buf, axis=0).astype("<u4", copy=False)
        fname = f"shard_{self._shard_idx:05d}_{lang}.bin"
        fpath = self.out_dir / fname
        merged.tofile(str(fpath))
        sha_prefix = hashlib.sha256(merged[: min(4096, merged.size)].tobytes()).hexdigest()[:12]
        self._shards.append(
            {
                "file": fname,
                "num_tokens": int(merged.size),
                "lang": lang,
                "sha256_prefix": sha_prefix,
            }
        )
        self._total_tokens += int(merged.size)
        self._shard_idx += 1
        self._buf.clear()
        self._buf_tokens = 0

    def close(self) -> Path:
        self._flush(lang=self.default_lang)
        manifest = {
            "format_version": SHARD_FORMAT_VERSION,
            "dtype": "uint32_le",
            "tokenizer_name": self.tokenizer_name,
            "tokenizer_hash": self.tokenizer_hash,
            "vocab_size": self.vocab_size,
            "tokens_per_shard": self.tokens_per_shard,
            "total_tokens": self._total_tokens,
            "num_shards": len(self._shards),
            "shards": self._shards,
        }
        mpath = self.out_dir / "manifest.json"
        mpath.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        return mpath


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
        self._mmap = np.memmap(str(fpath), dtype="<u4", mode="r")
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
