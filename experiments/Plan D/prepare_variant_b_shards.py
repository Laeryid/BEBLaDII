"""Streaming shard builder for Plan D Variant B (Tekken 131,072).

Streams multilingual pretraining text directly from Hugging Face (no giant raw
downloads), tokenizes with the local autonomous Tekken tokenizer, writes flat
little-endian uint32 shards (`*.bin` + `manifest.json`), and saves exact token
frequencies (`token_freq.npy`) for OutlierC2FLMHead Cluster-First partitioning.

Default mix (0.5B smoke-run ≈ 2.0 GB on disk):
  - 55% EN : HuggingFaceFW/fineweb-edu (sample-10BT)
  - 30% RU : HuggingFaceFW/fineweb-2 (rus_Cyrl)
  - 15% CS : HuggingFaceTB/smollm-corpus (python-edu) / fallback code source
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from storage.components.plan_d import ShardWriter, hash_tokenizer_vocab  # noqa: E402


DEFAULT_SOURCES: Dict[str, List[Tuple[str, Optional[str], str, Tuple[str, ...]]]] = {
    # (hf_repo, hf_config, split, candidate_text_columns)
    "en": [
        ("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", ("text",)),
    ],
    "ru": [
        ("HuggingFaceFW/fineweb-2", "rus_Cyrl", "train", ("text",)),
    ],
    "cs": [
        ("nvidia/OpenCodeInstruct", None, "train", ("output", "solution", "code")),
        ("bigcode/self-oss-instruct-sc2-exec-filter-50k", None, "train", ("response", "instruction")),
        ("codeparrot/github-code-clean", None, "train", ("code",)),
        ("HuggingFaceH4/CodeAlpaca_20K", None, "train", ("completion", "output")),
    ],
}


def _load_tekken(tokenizer_dir: Path) -> Tuple[Tokenizer, str, int, int]:
    tjson = tokenizer_dir / "tokenizer.json"
    tok = Tokenizer.from_file(str(tjson))
    raw = json.loads(tjson.read_text(encoding="utf-8"))
    vocab_dict: Dict[str, int] = raw.get("model", {}).get("vocab", {})
    added = raw.get("added_tokens", [])
    by_id: Dict[int, str] = {}
    for s, tid in vocab_dict.items():
        if int(tid) not in by_id:
            by_id[int(tid)] = s
    for a in added:
        if "id" in a and int(a["id"]) not in by_id:
            by_id[int(a["id"])] = str(a.get("content", ""))
    tok_hash = hash_tokenizer_vocab([(v, k) for k, v in by_id.items()])
    vocab_size = max(by_id.keys()) + 1 if by_id else 131072
    eos_id = tok.token_to_id("</s>")
    if eos_id is None:
        eos_id = 2
    return tok, tok_hash, int(vocab_size), int(eos_id)


def _open_stream(lang: str):
    last_err: Optional[Exception] = None
    for repo, cfg, split, cols in DEFAULT_SOURCES[lang]:
        try:
            if cfg:
                ds = load_dataset(repo, cfg, split=split, streaming=True)
            else:
                ds = load_dataset(repo, split=split, streaming=True)
            it = iter(ds)
            first = next(it)
            text_col = next((c for c in cols if c in first and isinstance(first[c], str)), None)
            if text_col is None:
                raise RuntimeError(f"Expected one of columns {cols} in {repo}/{cfg}, got {list(first.keys())}")
            sample_val = str(first[text_col])
            if lang == "cs" and ("\n" not in sample_val and " " not in sample_val):
                raise RuntimeError(f"Column '{text_col}' in {repo}/{cfg} looks like an ID, not code: {sample_val[:60]!r}")
            print(f"[stream] {lang}: using {repo} ({cfg or 'default'}) col='{text_col}'", flush=True)
            return repo, cfg, text_col, first, it
        except Exception as exc:
            last_err = exc
            print(f"[stream] {lang}: skip {repo} ({cfg}): {exc}", flush=True)
    raise RuntimeError(f"Failed to open any streaming source for lang={lang}: {last_err}")


def _stream_lang(
    lang: str,
    target_tokens: int,
    tok: Tokenizer,
    eos_id: int,
    writer: ShardWriter,
    freq: np.ndarray,
    batch_docs: int = 256,
    log_every_tokens: int = 25_000_000,
) -> Dict[str, object]:
    if target_tokens <= 0:
        return {"lang": lang, "tokens": 0, "docs": 0, "source": None}

    repo, cfg, text_col, first, it = _open_stream(lang)
    collected = 0
    docs = 0
    next_log = log_every_tokens
    t0 = time.perf_counter()
    buf_texts: List[str] = []

    def _flush_texts() -> None:
        nonlocal collected, docs, next_log
        if not buf_texts:
            return
        encs = tok.encode_batch(buf_texts)
        chunks: List[np.ndarray] = []
        for enc in encs:
            ids = enc.ids
            if not ids:
                continue
            arr = np.empty(len(ids) + 1, dtype=np.uint32)
            arr[:-1] = ids
            arr[-1] = eos_id
            chunks.append(arr)
            docs += 1
        buf_texts.clear()
        if not chunks:
            return
        flat = np.concatenate(chunks, axis=0)
        rem = target_tokens - collected
        if flat.size > rem:
            flat = flat[:rem]
        writer.add_tokens(flat, lang=lang)
        counts = np.bincount(flat.astype(np.int64, copy=False), minlength=freq.shape[0]).astype(np.uint64)
        np.add(freq, counts, out=freq)
        collected += int(flat.size)
        if collected >= next_log or collected >= target_tokens:
            dt = max(1e-6, time.perf_counter() - t0)
            print(
                f"[{lang}] {collected/1e6:6.1f}M / {target_tokens/1e6:6.1f}M tok "
                f"| docs={docs} | rate={collected/dt/1e3:6.1f}K tok/s",
                flush=True,
            )
            next_log += log_every_tokens

    def _push(row: dict) -> None:
        txt = row.get(text_col, "")
        if isinstance(txt, str) and len(txt) >= 32:
            buf_texts.append(txt)
            if len(buf_texts) >= batch_docs:
                _flush_texts()

    _push(first)
    for row in it:
        if collected >= target_tokens:
            break
        _push(row)
    if collected < target_tokens:
        _flush_texts()

    return {
        "lang": lang,
        "source": f"{repo}/{cfg}" if cfg else repo,
        "tokens": int(collected),
        "docs": int(docs),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build Plan D Variant B uint32 shards from HF streams")
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--tokenizer-dir", type=str, default=str(ROOT / "storage/components/tokenizer"))
    p.add_argument("--total-tokens", type=int, default=500_000_000)
    p.add_argument("--tokens-per-shard", type=int, default=50_000_000)
    p.add_argument("--en-frac", type=float, default=0.55)
    p.add_argument("--ru-frac", type=float, default=0.30)
    p.add_argument("--cs-frac", type=float, default=0.15)
    p.add_argument("--batch-docs", type=int, default=256)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    tok, tok_hash, vocab_size, eos_id = _load_tekken(Path(args.tokenizer_dir))
    print(
        f"[init] Tekken vocab={vocab_size} hash={tok_hash} eos_id={eos_id} "
        f"target={args.total_tokens/1e6:.1f}M tok -> {out_dir}",
        flush=True,
    )

    fsum = args.en_frac + args.ru_frac + args.cs_frac
    en_tok = int(round(args.total_tokens * (args.en_frac / fsum)))
    ru_tok = int(round(args.total_tokens * (args.ru_frac / fsum)))
    cs_tok = max(0, args.total_tokens - en_tok - ru_tok)

    writer = ShardWriter(
        out_dir=out_dir,
        tokenizer_name=str(args.tokenizer_dir),
        tokenizer_hash=tok_hash,
        vocab_size=vocab_size,
        tokens_per_shard=args.tokens_per_shard,
        lang="mix",
    )
    freq = np.zeros((vocab_size,), dtype=np.uint64)

    stats = []
    for lang, n_tok in [("en", en_tok), ("ru", ru_tok), ("cs", cs_tok)]:
        stats.append(
            _stream_lang(
                lang=lang,
                target_tokens=n_tok,
                tok=tok,
                eos_id=eos_id,
                writer=writer,
                freq=freq,
                batch_docs=args.batch_docs,
            )
        )

    mpath = writer.close()
    freq_path = out_dir / "token_freq.npy"
    np.save(str(freq_path), freq)

    summary = {
        "manifest": str(mpath),
        "token_freq_path": str(freq_path),
        "tokenizer_hash": tok_hash,
        "vocab_size": vocab_size,
        "total_tokens": int(sum(s["tokens"] for s in stats)),
        "nonzero_vocab": int((freq > 0).sum()),
        "sources": stats,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "build_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
