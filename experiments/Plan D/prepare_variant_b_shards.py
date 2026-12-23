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
import os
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
        ("HuggingFaceFW/fineweb-edu", "sample-100BT", "train", ("text",)),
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
    "cz": [
        ("HuggingFaceFW/fineweb-2", "ces_Latn", "train", ("text",)),
    ],
    "cs_extra": [
        ("openbmb/UltraData-Code", "UltraData-Code-L3", "js", ("full_content", "content")),
        ("openbmb/UltraData-Code", "UltraData-Code-L3", "cpp", ("full_content", "content")),
        ("openbmb/UltraData-Code", "UltraData-Code-L3", "rust", ("full_content", "content")),
        ("openbmb/UltraData-Code", "UltraData-Code-L3", "go", ("full_content", "content")),
        ("openbmb/UltraData-Code", "UltraData-Code-L3", "java", ("full_content", "content")),
        ("openbmb/UltraData-Code", "UltraData-Code-L3", "cs", ("full_content", "content")),
        ("openbmb/UltraData-Code", "UltraData-Code-L3", "sh", ("full_content", "content")),
        ("openbmb/UltraData-Code", "UltraData-Code-L3", "php", ("full_content", "content")),
        ("openbmb/UltraData-Code", "UltraData-Code-L3", "rb", ("full_content", "content")),
        ("openbmb/UltraData-Code", "UltraData-Code-L3", "r", ("full_content", "content")),
        ("openbmb/UltraData-Code", "UltraData-Code-L3", "py", ("full_content", "content")),
        ("codeparrot/codeparrot-clean", None, "train", ("content",)),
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


def _open_stream(lang: str, override_cfg: Optional[str] = None, skip_docs: int = 0, source_idx: int = 0):
    last_err: Optional[Exception] = None
    sources = DEFAULT_SOURCES[lang][source_idx:]
    for offset_idx, (repo, cfg, split, cols) in enumerate(sources):
        use_cfg = override_cfg if override_cfg else cfg
        try:
            if use_cfg:
                ds = load_dataset(repo, use_cfg, split=split, streaming=True)
            else:
                ds = load_dataset(repo, split=split, streaming=True)
            if skip_docs > 0:
                print(f"[stream] {lang}: skipping first {skip_docs} docs for resume...", flush=True)
                ds = ds.skip(skip_docs)
            it = iter(ds)
            first = next(it)
            text_col = next((c for c in cols if c in first and isinstance(first[c], str)), None)
            if text_col is None:
                raise RuntimeError(f"Expected one of columns {cols} in {repo}/{use_cfg}, got {list(first.keys())}")
            sample_val = str(first[text_col])
            if lang == "cs" and ("\n" not in sample_val and " " not in sample_val):
                raise RuntimeError(f"Column '{text_col}' in {repo}/{use_cfg} looks like an ID, not code: {sample_val[:60]!r}")
            print(f"[stream] {lang}: using {repo} ({use_cfg or 'default'} / {split}) col='{text_col}'", flush=True)
            return repo, use_cfg, split, text_col, first, it, source_idx + offset_idx
        except Exception as exc:
            last_err = exc
            print(f"[stream] {lang}: skip {repo} ({use_cfg} / {split}): {exc}", flush=True)
    raise RuntimeError(f"Failed to open any streaming source for lang={lang}: {last_err}")


def _save_freq_and_state(freq_path: Path, freq: np.ndarray, state_path: Path, state: Dict[str, object]) -> None:
    tmp_freq = freq_path.with_suffix(".tmp.npy")
    np.save(str(tmp_freq), freq)
    os.replace(str(tmp_freq), str(freq_path))
    tmp_state = state_path.with_suffix(".tmp.json")
    tmp_state.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(str(tmp_state), str(state_path))


def _stream_lang(
    lang: str,
    target_tokens: int,
    tok: Tokenizer,
    eos_id: int,
    writer: ShardWriter,
    freq: np.ndarray,
    state: Dict[str, object],
    on_checkpoint=None,
    override_cfg: Optional[str] = None,
    batch_docs: int = 512,
    log_every_tokens: int = 50_000_000,
) -> Dict[str, object]:
    if target_tokens <= 0:
        return {"lang": lang, "tokens": 0, "docs": 0, "source": None}

    lang_st = state.setdefault(lang, {"tokens": 0, "docs": 0, "raw_rows": 0})
    collected = int(lang_st.get("tokens", 0))
    docs = int(lang_st.get("docs", 0))
    raw_rows = int(lang_st.get("raw_rows", docs))
    if collected >= target_tokens:
        print(f"[{lang}] already collected {collected/1e6:.1f}M / {target_tokens/1e6:.1f}M tok, skip.", flush=True)
        return {
            "lang": lang,
            "source": str(lang_st.get("source", "")),
            "tokens": collected,
            "docs": docs,
            "elapsed_sec": 0.0,
        }

    repo, cfg, split, text_col, first, it, src_idx = _open_stream(lang, override_cfg=override_cfg, skip_docs=raw_rows)
    lang_st["source"] = f"{repo}/{cfg}/{split}" if cfg else f"{repo}/{split}"
    next_log = ((collected // log_every_tokens) + 1) * log_every_tokens
    t0 = time.perf_counter()
    start_collected = collected
    buf_texts: List[str] = []
    shard_lang = "cs" if lang == "cs_extra" else lang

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
        prev_shards = len(writer._shards)
        counts = np.bincount(flat.astype(np.int64, copy=False), minlength=freq.shape[0]).astype(np.uint64)
        np.add(freq, counts, out=freq)
        collected += int(flat.size)
        lang_st["tokens"] = collected
        lang_st["docs"] = docs
        lang_st["raw_rows"] = raw_rows
        writer.add_tokens(flat, lang=shard_lang)
        if len(writer._shards) > prev_shards and on_checkpoint is not None:
            on_checkpoint()
        if collected >= next_log or collected >= target_tokens:
            dt = max(1e-6, time.perf_counter() - t0)
            rate = (collected - start_collected) / dt / 1e3
            eta_h = (target_tokens - collected) / max(1.0, (collected - start_collected) / dt) / 3600.0
            print(
                f"[{lang}] {collected/1e6:7.1f}M / {target_tokens/1e6:7.1f}M tok "
                f"| docs={docs} | shards={len(writer._shards)} | rate={rate:6.1f}K tok/s | ETA={eta_h:.2f}h",
                flush=True,
            )
            next_log = ((collected // log_every_tokens) + 1) * log_every_tokens

    def _push(row: dict) -> None:
        nonlocal raw_rows
        raw_rows += 1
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

    # Multi-source drain for cs_extra: automatically continue into next split/repo until target_tokens reached
    while lang == "cs_extra" and collected < target_tokens and (src_idx + 1) < len(DEFAULT_SOURCES[lang]):
        try:
            repo, cfg, split, text_col, first, it, src_idx = _open_stream(
                lang, override_cfg=None, skip_docs=0, source_idx=src_idx + 1
            )
            lang_st["source"] = f"{repo}/{cfg}/{split}" if cfg else f"{repo}/{split}"
            _push(first)
            for row in it:
                if collected >= target_tokens:
                    break
                _push(row)
            if collected < target_tokens:
                _flush_texts()
        except Exception as exc:
            print(f"[stream] {lang}: exhausted fallback chain: {exc}", flush=True)
            break

    return {
        "lang": shard_lang,
        "source": str(lang_st.get("source", f"{repo}/{cfg}" if cfg else repo)),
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
    p.add_argument("--lang", type=str, default="all", choices=["all", "en", "ru", "cs", "cz", "cs_extra"])
    p.add_argument("--en-config", type=str, default="sample-100BT")
    p.add_argument("--en-frac", type=float, default=0.55)
    p.add_argument("--ru-frac", type=float, default=0.30)
    p.add_argument("--cs-frac", type=float, default=0.15)
    p.add_argument("--batch-docs", type=int, default=512)
    p.add_argument("--compress-gzip", action="store_true")
    p.add_argument("--gzip-level", type=int, default=1)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--log-every-tokens", type=int, default=50_000_000)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    tok, tok_hash, vocab_size, eos_id = _load_tekken(Path(args.tokenizer_dir))
    print(
        f"[init] Tekken vocab={vocab_size} hash={tok_hash} eos_id={eos_id} "
        f"lang={args.lang} target={args.total_tokens/1e6:.1f}M tok "
        f"gzip={args.compress_gzip}(lvl={args.gzip_level}) resume={args.resume} -> {out_dir}",
        flush=True,
    )

    if args.lang == "all":
        fsum = args.en_frac + args.ru_frac + args.cs_frac
        en_tok = int(round(args.total_tokens * (args.en_frac / fsum)))
        ru_tok = int(round(args.total_tokens * (args.ru_frac / fsum)))
        cs_tok = max(0, args.total_tokens - en_tok - ru_tok)
        plan = [("en", en_tok), ("ru", ru_tok), ("cs", cs_tok)]
        default_lang = "mix"
    else:
        plan = [(args.lang, int(args.total_tokens))]
        default_lang = args.lang

    freq_path = out_dir / "token_freq.npy"
    state_path = out_dir / "resume_state.json"
    if args.resume and freq_path.exists():
        freq = np.load(str(freq_path)).astype(np.uint64)
        print(f"[resume] loaded token_freq.npy nonzero={(freq > 0).sum()}", flush=True)
    else:
        freq = np.zeros((vocab_size,), dtype=np.uint64)

    if args.resume and state_path.exists():
        state: Dict[str, object] = json.loads(state_path.read_text(encoding="utf-8"))
        print(f"[resume] loaded resume_state.json: {state}", flush=True)
    else:
        state = {}

    def _on_flush(meta: Dict[str, object]) -> None:
        ratio = meta["raw_bytes"] / max(1, meta["file_bytes"])
        print(
            f"[shard] saved {meta['file']} ({meta['file_bytes']/1e6:.1f}MB, ratio={ratio:.2f}x)",
            flush=True,
        )

    def _on_checkpoint() -> None:
        _save_freq_and_state(freq_path, freq, state_path, state)

    writer = ShardWriter(
        out_dir=out_dir,
        tokenizer_name=str(args.tokenizer_dir),
        tokenizer_hash=tok_hash,
        vocab_size=vocab_size,
        tokens_per_shard=args.tokens_per_shard,
        lang=default_lang,
        compress_gzip=args.compress_gzip,
        gzip_level=args.gzip_level,
        resume=args.resume,
        on_shard_flush=_on_flush,
    )

    stats = []
    for lang, n_tok in plan:
        stats.append(
            _stream_lang(
                lang=lang,
                target_tokens=n_tok,
                tok=tok,
                eos_id=eos_id,
                writer=writer,
                freq=freq,
                state=state,
                on_checkpoint=_on_checkpoint,
                override_cfg=args.en_config if lang == "en" else None,
                batch_docs=args.batch_docs,
                log_every_tokens=args.log_every_tokens,
            )
        )

    mpath = writer.close()
    _save_freq_and_state(freq_path, freq, state_path, state)

    summary = {
        "manifest": str(mpath),
        "token_freq_path": str(freq_path),
        "tokenizer_hash": tok_hash,
        "vocab_size": vocab_size,
        "compression": "gzip" if args.compress_gzip else "none",
        "gzip_level": int(args.gzip_level) if args.compress_gzip else 0,
        "total_tokens": int(sum(s["tokens"] for s in stats)),
        "num_shards": len(writer._shards),
        "total_file_bytes": int(sum(s.get("file_bytes", 0) for s in writer._shards)),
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
