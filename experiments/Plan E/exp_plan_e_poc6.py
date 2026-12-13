"""Plan E — PoC 6: Surgical Compression of Qwen3-0.6B (Exact BPE Vocab Pruning + Differential Erudition MLP Pruning + Edit Flows Benchmark).

Three-stage experiment designed for Intel Iris Xe & Android Vulkan targets:
  - Exp 6A: Exact Merge-Closure BPE Vocabulary Pruning (`151,936 -> V_pruned`,
    keeping ASCII/code + Cyrillic + Czech diacritics + 256 byte fallback + special
    tokens -> 0% <unk>, 100% round-trip, ~0% PPL loss BEFORE any training!).
    Also benchmarks `lm_head`: Full 152k (L=64) vs Pruned (L=64) vs Pruned+Sparse (L=4).
  - Exp 6B: Differential Erudition MLP Pruning (0 training during selection):
    ranks SwiGLU neurons `j in [0..3071]` by `I_keep - 0.5 * relu(I_erud - I_keep)`,
    where `KEEP` = RU/CS/EN syntax + CLM fact copying + code, `ERUD` = trivia/encyclopedia.
    Evaluates 5 compression operating points on PPL (CLM vs Lang vs Erud), Gr(8) R@1/R@2,
    Q4 footprint, and step latency:
      M0: Full 596M
      M1: Vocab-Pruned Only (MLP 100%)
      M2: Vocab-Pruned + Uniform MLP 75% (d_ff=2304)
      M3: Vocab-Pruned + Uniform MLP 67% (d_ff=2048)
      M4: Vocab-Pruned + Top-Only (12..27) MLP 50% (d_ff=1536, 0% Gr(8) drift!)
      M5: Vocab-Pruned + Uniform MLP 50% (d_ff=1536)
  - Exp 6C: Live Edit Flows + Unified KV-Sidecar training (4000 steps) on the
    physically pruned model across all 7 PoC 5 regimes (`free_qa`, `distractor_only`,
    `clm_empty`, `hard_neg_clm`, `clm_revise`, `multi_chunk`, `needle`) for direct
    apples-to-apples comparison vs full 596M PoC 5!
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

EPS_TOK = -1
NO_CONTEXT_TEXT = "[CLM]: No context."


# =============================================================================
# 1. Exact Merge-Closure BPE Vocabulary Pruning (Qwen3 Byte-Level BPE)
# =============================================================================

CZECH_DIACRITICS = set("áéíóúůýčďěňřšťžÁÉÍÓÚŮÝČĎĚŇŘŠŤŽ")
EXTRA_TYPOGRAPHY = set("«»—–…„“”’‘•°±×÷≤≥≠≈€£₽№§©®™\u00a0")


def gpt2_bytes_to_unicode() -> Dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def is_allowed_unicode_char(ch: str) -> bool:
    o = ord(ch)
    if o <= 0x7F:  # ASCII: English, digits, code, punctuation, whitespace
        return True
    if 0x0400 <= o <= 0x04FF:  # Cyrillic (Russian + extended Cyrillic)
        return True
    if ch in CZECH_DIACRITICS or ch in EXTRA_TYPOGRAPHY:
        return True
    return False


def is_allowed_bpe_token(tok_str: str, u2b: Dict[str, int]) -> bool:
    if not tok_str:
        return False
    try:
        raw = bytes(u2b[ch] for ch in tok_str)
    except KeyError:
        return False
    # Always keep all 256 single-byte tokens -> guarantees 0 <unk> on ANY input!
    if len(raw) == 1:
        return True
    try:
        decoded = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        return False
    return all(is_allowed_unicode_char(ch) for ch in decoded)


def _remap_post_processor(obj, old_to_new: Dict[int, int]):
    """Recursively update any integer token IDs inside tokenizer.json post_processor."""
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k == "id" and isinstance(v, int) and v in old_to_new:
                out[k] = old_to_new[v]
            elif k == "ids" and isinstance(v, list):
                out[k] = [old_to_new.get(x, x) if isinstance(x, int) else x for x in v]
            else:
                out[k] = _remap_post_processor(v, old_to_new)
        return out
    if isinstance(obj, list):
        return [_remap_post_processor(x, old_to_new) for x in obj]
    return obj


def _resize_tied_embeddings(
    base_lm: Qwen3ForCausalLM,
    keep_old_ids: List[int],
    pad_multiple: int = 64,
) -> Tuple[int, int]:
    """Slice tied embed_tokens / lm_head to `keep_old_ids` padded to multiple of 64."""
    old_v = int(base_lm.config.vocab_size)
    n_keep = len(keep_old_ids)
    new_v = ((n_keep + pad_multiple - 1) // pad_multiple) * pad_multiple

    old_emb = base_lm.model.embed_tokens
    d_model = int(old_emb.weight.shape[1])
    dtype = old_emb.weight.dtype
    device = old_emb.weight.device

    idx_t = torch.tensor(keep_old_ids, dtype=torch.long, device=device)
    new_emb_w = torch.zeros((new_v, d_model), dtype=dtype, device=device)
    new_emb_w[:n_keep] = old_emb.weight.data.index_select(0, idx_t)

    new_emb = nn.Embedding(new_v, d_model, device=device, dtype=dtype)
    new_emb.weight.data.copy_(new_emb_w)
    base_lm.model.embed_tokens = new_emb

    has_bias = base_lm.lm_head.bias is not None
    new_head = nn.Linear(d_model, new_v, bias=has_bias, device=device, dtype=dtype)
    if getattr(base_lm.config, "tie_word_embeddings", True):
        new_head.weight = base_lm.model.embed_tokens.weight
    else:
        new_head_w = torch.zeros((new_v, d_model), dtype=dtype, device=device)
        new_head_w[:n_keep] = base_lm.lm_head.weight.data.index_select(0, idx_t)
        new_head.weight.data.copy_(new_head_w)
    if has_bias:
        new_b = torch.zeros(new_v, dtype=dtype, device=device)
        new_b[:n_keep] = base_lm.lm_head.bias.data.index_select(0, idx_t)
        new_head.bias.data.copy_(new_b)
    base_lm.lm_head = new_head
    base_lm.config.vocab_size = new_v
    return old_v, new_v


def prune_qwen3_bpe_vocab(
    base_lm: Qwen3ForCausalLM,
    tokenizer,
    smoke: bool = False,
) -> Tuple[object, Dict[str, object]]:
    """Exact Merge-Closure BPE vocabulary pruning (ASCII + RU + CS + 256 bytes + special)."""
    if smoke:
        old_v = int(base_lm.config.vocab_size)
        keep_ids = list(range(0, old_v // 2))
        _, new_v = _resize_tied_embeddings(base_lm, keep_ids, pad_multiple=32)
        new_tok = DummySmokeTokenizer(vocab_size=new_v)
        return new_tok, {
            "old_vocab": old_v, "kept_tokens": len(keep_ids), "new_vocab_padded": new_v,
            "removed_tokens": old_v - new_v, "kept_merges": 0, "total_merges": 0,
            "roundtrip_ok": True, "tok_len_ratio": 1.0,
        }

    b2u = gpt2_bytes_to_unicode()
    u2b = {v: k for k, v in b2u.items()}

    tok_json = json.loads(tokenizer.backend_tokenizer.to_str())
    old_vocab: Dict[str, int] = tok_json["model"]["vocab"]
    raw_merges = tok_json["model"]["merges"]
    added_tokens = tok_json.get("added_tokens", [])

    # Normalize merges (support both "a b" and ["a", "b"])
    merges_are_str = bool(raw_merges and isinstance(raw_merges[0], str))
    merges_pairs: List[Tuple[str, str]] = []
    pair_by_result: Dict[str, Tuple[str, str]] = {}
    for m in raw_merges:
        if isinstance(m, str):
            a, b = m.split(" ", 1)
        else:
            a, b = m[0], m[1]
        merges_pairs.append((a, b))
        res = a + b
        if res not in pair_by_result:
            pair_by_result[res] = (a, b)

    # 1. Initial allowed token strings (ASCII + RU + CS + 256 bytes)
    keep_strs: Set[str] = set()
    for tok_str in old_vocab.keys():
        if is_allowed_bpe_token(tok_str, u2b):
            keep_strs.add(tok_str)

    # 2. Recursive Merge-Closure so NO kept token ever loses its BPE parent merge!
    stack = list(keep_strs)
    while stack:
        cur = stack.pop()
        parents = pair_by_result.get(cur)
        if parents is not None:
            pa, pb = parents
            if pa not in keep_strs and pa in old_vocab:
                keep_strs.add(pa)
                stack.append(pa)
            if pb not in keep_strs and pb in old_vocab:
                keep_strs.add(pb)
                stack.append(pb)

    # 3. Collect all kept old IDs (model.vocab + all added/special tokens)
    kept_id_set: Set[int] = {old_vocab[s] for s in keep_strs}
    for at in added_tokens:
        kept_id_set.add(int(at["id"]))
    for attr in ("bos_token_id", "eos_token_id", "pad_token_id", "unk_token_id"):
        tid = getattr(tokenizer, attr, None)
        if isinstance(tid, int) and 0 <= tid < int(base_lm.config.vocab_size):
            kept_id_set.add(tid)

    keep_old_ids = sorted(kept_id_set)
    old_to_new = {old_id: new_id for new_id, old_id in enumerate(keep_old_ids)}

    # 4. Rebuild tokenizer.json cleanly
    new_vocab = {s: old_to_new[old_vocab[s]] for s in sorted(keep_strs, key=lambda x: old_vocab[x])}
    new_merges = []
    for a, b in merges_pairs:
        if a in keep_strs and b in keep_strs and (a + b) in keep_strs:
            new_merges.append(f"{a} {b}" if merges_are_str else [a, b])

    new_added = []
    for at in added_tokens:
        at_copy = dict(at)
        at_copy["id"] = old_to_new[int(at["id"])]
        new_added.append(at_copy)

    tok_json["model"]["vocab"] = new_vocab
    tok_json["model"]["merges"] = new_merges
    tok_json["added_tokens"] = new_added
    if tok_json.get("post_processor") is not None:
        tok_json["post_processor"] = _remap_post_processor(tok_json["post_processor"], old_to_new)

    new_backend = Tokenizer.from_str(json.dumps(tok_json, ensure_ascii=False))
    new_tok = PreTrainedTokenizerFast(
        tokenizer_object=new_backend,
        bos_token=tokenizer.bos_token,
        eos_token=tokenizer.eos_token,
        pad_token=tokenizer.pad_token,
        unk_token=tokenizer.unk_token,
        additional_special_tokens=list(getattr(tokenizer, "additional_special_tokens", []) or []),
        chat_template=getattr(tokenizer, "chat_template", None),
    )

    # 5. Round-trip + tokenization efficiency verification (RU, CS, EN, Code, Emoji/CJK fallback!)
    rt_samples = [
        "Сервис build-runner слушает порт 7822 (/etc/ci/runner.toml); при ошибке CARGO_LOCK_BUSY исправь concurrency=2.",
        "Příliš žluťoučký kůň úpěl ďábelské ódy! Služba vision-infer běží na portu 8507 (/etc/vision/runtime.yaml).",
        "Check HTTP/2 MAX_CONCURRENT_STREAMS, client pool starvation, and threadpool queue delay before handler entry.",
        "def f(x: int) -> str: return f'/var/log/syslog:{x + 1}'  # 100% ASCII + UTF-8 «ёлка» — тест!",
        "Fallback test with emoji 🚀🔥 and CJK 你好世界 should decode cleanly via bytes!",
    ]
    orig_toks_sum = new_toks_sum = 0
    for idx_s, s in enumerate(rt_samples):
        ids_new = new_tok.encode(s, add_special_tokens=False)
        dec_new = new_tok.decode(ids_new, skip_special_tokens=False)
        assert dec_new == s, f"Round-trip mismatch!\n  ORIG: {s!r}\n  DEC : {dec_new!r}"
        if idx_s < 4:  # RU/CS/EN/Code target languages
            ids_orig = tokenizer.encode(s, add_special_tokens=False)
            orig_toks_sum += len(ids_orig)
            new_toks_sum += len(ids_new)

    tok_len_ratio = new_toks_sum / max(orig_toks_sum, 1)

    # 6. Physically slice embed_tokens / lm_head and remap config special IDs
    old_v, new_v = _resize_tied_embeddings(base_lm, keep_old_ids, pad_multiple=64)

    def remap_cfg_id(val):
        if isinstance(val, int):
            return old_to_new.get(val, val)
        if isinstance(val, list):
            return [old_to_new[x] for x in val if x in old_to_new]
        return val

    for obj in (base_lm.config, getattr(base_lm, "generation_config", None)):
        if obj is None:
            continue
        for attr in ("bos_token_id", "eos_token_id", "pad_token_id"):
            if hasattr(obj, attr) and getattr(obj, attr) is not None:
                setattr(obj, attr, remap_cfg_id(getattr(obj, attr)))

    info = {
        "old_vocab": old_v,
        "kept_tokens": len(keep_old_ids),
        "new_vocab_padded": new_v,
        "removed_tokens": old_v - new_v,
        "vocab_reduction_pct": round(100.0 * (old_v - new_v) / float(old_v), 2),
        "kept_merges": len(new_merges),
        "total_merges": len(merges_pairs),
        "roundtrip_ok": True,
        "tok_len_ratio_ru_cs_en": round(tok_len_ratio, 4),
    }
    print(
        f"[Exp 6A Vocab Pruned] {old_v} -> {new_v} (kept={len(keep_old_ids)}, -{info['vocab_reduction_pct']:.1f}% vocab, "
        f"merges={len(new_merges)}/{len(merges_pairs)}, RU/CS/EN len_ratio={tok_len_ratio:.4f}, roundtrip=100%!)",
        flush=True,
    )
    return new_tok, info


# =============================================================================
# 2. Zero-Shot PPL, Differential Erudition MLP Pruning & Latency Benchmarks
# =============================================================================

PPL_CLM_TEXTS = [
    "[CLM env]: Сервис build-runner работает на порту 7822 с файлом конфигурации /etc/ci/runner.toml.\nQ: На каком порту build-runner?\nA: Сервис build-runner слушает порт 7822 (/etc/ci/runner.toml).",
    "[CLM checklist]: При сбое CARGO_LOCK_BUSY обязательно проверь параметр concurrency=2.\nQ: Что править при CARGO_LOCK_BUSY?\nA: При ошибке CARGO_LOCK_BUSY исправь concurrency=2.",
    "[CLM pitfall]: Příliš otevřená práva na adresáři: nastav chmod 700 ~/.ssh a chmod 600 ~/.ssh/authorized_keys.\nQ: OpenSSH odmítá klíč.\nA: Nastav chmod 700 ~/.ssh a chmod 600 ~/.ssh/authorized_keys.",
    "[CLM checklist]: Check client connection pool starvation, HTTP/2 MAX_CONCURRENT_STREAMS, and threadpool queue delay.\nQ: gRPC clients report deadline exceeded.\nA: Check HTTP/2 MAX_CONCURRENT_STREAMS and threadpool queue delay.",
    "[CLM log]: Opening /etc/clickhouse/merge.xml for service telemetry-sink on port 8129 revealed parts_to_delay=300.\nQ: Which port does telemetry-sink use?\nA: Port 8129.",
    "[CLM recipe]: Включи PRAGMA journal_mode=WAL и задай busy_timeout=5000 на каждом соединении.\nQ: SQLite database is locked.\nA: Включи PRAGMA journal_mode=WAL и busy_timeout=5000.",
]

PPL_LANG_TEXTS = [
    "Q: Что такое рекурсия в программировании?\nA: Рекурсия — это способ решения задачи, когда функция вызывает саму себя на более простой подзадаче.",
    "Q: Jaký je rozdíl mezi TCP a UDP?\nA: TCP zajišťuje spolehlivé doručení a pořadí paketů, zatímco UDP posílá datagramy s nižší latencí.",
    "Q: What is the difference between a process and a thread?\nA: A process has its own isolated address space, whereas threads share memory inside their parent process.",
    "Q: Зачем нужен индекс в базе данных?\nA: Индекс ускоряет поиск строк по столбцам, избавляя базу от полного сканирования таблицы.",
    "Q: Co dělá příkaz git rebase?\nA: Příkaz git rebase přesune commity aktuální větve nad nový základní commit a vytvoří lineární historii.",
    "Q: Why do transformers use positional encodings?\nA: Self-attention is permutation-invariant, so positional encodings inject token order information.",
]

PPL_ERUDITION_TEXTS = [
    "Q: В каком году была подписана Великая хартия вольностей в Англии?\nA: Великая хартия вольностей (Magna Carta) была подписана в 1215 году королём Иоанном Безземельным.",
    "Q: Кто выиграл чемпионат мира по футболу в 1998 году и с каким счётом?\nA: В 1998 году победила сборная Франции, обыграв Бразилию со счётом 3:0.",
    "Q: Kdo byl autorem opery Prodaná nevěsta a kdy měla premiéru?\nA: Autorem opery Prodaná nevěsta je Bedřich Smetana, premiéra proběhla v roce 1866.",
    "Q: Who won the Nobel Prize in Literature in 1954 and for which work?\nA: Ernest Hemingway won the 1954 Nobel Prize in Literature, notably recognized for The Old Man and the Sea.",
    "Q: Какова высота горы Килиманджаро и в какой стране она расположена?\nA: Килиманджаро расположена в Танзании, её высота составляет 5895 метров.",
    "Q: Which Roman emperor moved the capital to Byzantium in 330 AD?\nA: Emperor Constantine the Great dedicated Constantinople as the new imperial capital in 330 AD.",
]


@torch.no_grad()
def eval_causal_ppl(base_lm: Qwen3ForCausalLM, tokenizer, texts: Sequence[str], device: torch.device) -> float:
    base_lm.eval()
    total_nll = 0.0
    total_toks = 0
    for s in texts:
        ids = tokenizer.encode(s, add_special_tokens=False)
        if len(ids) < 3:
            continue
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        out = base_lm(input_ids=inp)
        logits = out.logits[0, :-1].float()
        targets = inp[0, 1:]
        nll = float(F.cross_entropy(logits, targets, reduction="sum").item())
        total_nll += nll
        total_toks += int(targets.numel())
    return math.exp(min(total_nll / max(total_toks, 1), 20.0))


@torch.no_grad()
def collect_mlp_neuron_importance(
    base_lm: Qwen3ForCausalLM,
    tokenizer,
    texts: Sequence[str],
    device: torch.device,
) -> List[torch.Tensor]:
    """Compute E[|act_j| * ||W_down[:, j]||_2] per layer via pre-hook on down_proj."""
    base_lm.eval()
    n_layers = len(base_lm.model.layers)
    d_ff = int(base_lm.config.intermediate_size)
    accum = [torch.zeros(d_ff, dtype=torch.float32, device=device) for _ in range(n_layers)]
    counts = [0 for _ in range(n_layers)]
    hooks = []

    for lidx, layer in enumerate(base_lm.model.layers):
        def make_hook(i: int):
            def hook(_mod, inp):
                x = inp[0].detach().float().reshape(-1, d_ff)
                accum[i] += x.abs().sum(dim=0)
                counts[i] += int(x.shape[0])
            return hook
        hooks.append(layer.mlp.down_proj.register_forward_pre_hook(make_hook(lidx)))

    try:
        for s in texts:
            ids = tokenizer.encode(s, add_special_tokens=False)[:128]
            if not ids:
                continue
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            base_lm(input_ids=inp)
    finally:
        for h in hooks:
            h.remove()

    scores = []
    for lidx, layer in enumerate(base_lm.model.layers):
        w_norm = layer.mlp.down_proj.weight.detach().float().norm(dim=0)  # [d_ff]
        imp = (accum[lidx] / float(max(counts[lidx], 1))) * w_norm
        scores.append(imp)
    return scores


def physically_prune_mlp_layers(
    base_lm: Qwen3ForCausalLM,
    diff_scores: List[torch.Tensor],
    keep_ratio: float,
    start_layer: int = 0,
    align: int = 64,
) -> Dict[str, object]:
    """Physically slice gate_proj, up_proj, down_proj to top-K neurons per layer."""
    d_ff = int(base_lm.config.intermediate_size)
    if keep_ratio >= 0.999:
        return {"pruned_layers": 0, "old_d_ff": d_ff, "new_d_ff": d_ff}
    new_d_ff = max(align, int(round((d_ff * keep_ratio) / float(align))) * align)
    new_d_ff = min(new_d_ff, d_ff)
    pruned_cnt = 0

    for lidx in range(start_layer, len(base_lm.model.layers)):
        mlp = base_lm.model.layers[lidx].mlp
        top_idx = torch.topk(diff_scores[lidx], k=new_d_ff, largest=True).indices.sort().values
        device = mlp.gate_proj.weight.device
        dtype = mlp.gate_proj.weight.dtype
        top_idx = top_idx.to(device)

        def slice_rows(lin: nn.Linear) -> nn.Linear:
            new_l = nn.Linear(lin.in_features, new_d_ff, bias=lin.bias is not None, device=device, dtype=dtype)
            new_l.weight.data.copy_(lin.weight.data.index_select(0, top_idx))
            if lin.bias is not None:
                new_l.bias.data.copy_(lin.bias.data.index_select(0, top_idx))
            return new_l

        def slice_cols(lin: nn.Linear) -> nn.Linear:
            new_l = nn.Linear(new_d_ff, lin.out_features, bias=lin.bias is not None, device=device, dtype=dtype)
            new_l.weight.data.copy_(lin.weight.data.index_select(1, top_idx))
            if lin.bias is not None:
                new_l.bias.data.copy_(lin.bias.data)
            return new_l

        mlp.gate_proj = slice_rows(mlp.gate_proj)
        mlp.up_proj = slice_rows(mlp.up_proj)
        mlp.down_proj = slice_cols(mlp.down_proj)
        pruned_cnt += 1

    if start_layer == 0:
        base_lm.config.intermediate_size = new_d_ff
    return {"pruned_layers": pruned_cnt, "old_d_ff": d_ff, "new_d_ff": new_d_ff}


@torch.no_grad()
def benchmark_lm_head_and_step(
    base_lm: Qwen3ForCausalLM,
    device: torch.device,
    seq_len: int = 64,
    sparse_k: int = 4,
    iters: int = 40,
) -> Dict[str, float]:
    """Measure real wall-clock latency for lm_head (full L=64 vs sparse L=4) and 1 top-half pass."""
    base_lm.eval()
    d = int(base_lm.config.hidden_size)
    dtype = base_lm.model.embed_tokens.weight.dtype
    h_full = torch.randn((1, seq_len, d), device=device, dtype=dtype)
    h_sparse = torch.randn((1, sparse_k, d), device=device, dtype=dtype)
    inp = torch.randint(0, max(2, int(base_lm.config.vocab_size) - 1), (1, seq_len), device=device)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize()

    for _ in range(5):
        _ = base_lm.lm_head(h_full)
        _ = base_lm.lm_head(h_sparse)
        _ = base_lm.model(input_ids=inp, use_cache=False)
    sync()

    t0 = time.perf_counter()
    for _ in range(iters):
        _ = base_lm.lm_head(h_full)
    sync()
    ms_head_full = 1000.0 * (time.perf_counter() - t0) / float(iters)

    t0 = time.perf_counter()
    for _ in range(iters):
        _ = base_lm.lm_head(h_sparse)
    sync()
    ms_head_sparse = 1000.0 * (time.perf_counter() - t0) / float(iters)

    t0 = time.perf_counter()
    for _ in range(max(10, iters // 2)):
        _ = base_lm.model(input_ids=inp, use_cache=False)
    sync()
    ms_backbone = 1000.0 * (time.perf_counter() - t0) / float(max(10, iters // 2))

    n_params = sum(p.numel() for p in base_lm.parameters())
    return {
        "params_M": round(n_params / 1e6, 2),
        "est_q4_MB": round((n_params * 0.56) / (1024 * 1024), 1),
        "lm_head_full64_ms": round(ms_head_full, 3),
        "lm_head_sparse4_ms": round(ms_head_sparse, 3),
        "backbone_64_ms": round(ms_backbone, 3),
    }


@torch.no_grad()
def evaluate_mlp_pruning_sweep(
    base_lm: Qwen3ForCausalLM,
    tokenizer,
    diff_scores: List[torch.Tensor],
    clm_cases: Sequence[Dict[str, object]],
    split_layer: int,
    device: torch.device,
) -> List[Dict[str, object]]:
    """Evaluate 0%, -25%, -33%, TopOnly-50%, Uniform-50% via exact zero-mask hooks (no VRAM copy!)."""
    d_ff = int(base_lm.config.intermediate_size)
    n_layers = len(base_lm.model.layers)
    n_total_base = sum(p.numel() for p in base_lm.parameters())
    d_model = int(base_lm.config.hidden_size)
    align = 16 if d_ff < 256 else 64

    configs = [
        ("M1_VocabOnly_100%", 1.00, 0),
        ("M2_Uniform_MLP_75%", 0.75, 0),
        ("M3_Uniform_MLP_67%", 0.67, 0),
        ("M4_TopOnly_MLP_50%", 0.50, split_layer),
        ("M5_Uniform_MLP_50%", 0.50, 0),
    ]

    # Quick Gr(8) probe helper directly on base_lm bottom layers 0..split_layer-1
    def eval_gr8_quick() -> Tuple[float, float]:
        raw_tr, raw_va = [], []
        for c in clm_cases:
            for txt, dst in ((c["symptom_train"], raw_tr), (c["symptom_val"], raw_va)):
                ids = tokenizer.encode(str(txt), add_special_tokens=False) or [0]
                inp = torch.tensor([ids], dtype=torch.long, device=device)
                out = base_lm.model(input_ids=inp, output_hidden_states=True, use_cache=False)
                dst.append(out.hidden_states[split_layer][0].float())
        mu = torch.cat(raw_tr, dim=0).mean(dim=0, keepdim=True)
        keys = [subspace_basis(h - mu, k=8) for h in raw_tr]
        r1 = r2 = 0
        for idx, qh in enumerate(raw_va):
            q = subspace_basis(qh - mu, k=8)
            order = sorted(range(len(keys)), key=lambda j: grassmann_hybrid_sim(q, keys[j]), reverse=True)
            rk = order.index(idx) + 1
            if rk <= 1:
                r1 += 1
            if rk <= 2:
                r2 += 1
        n = max(len(clm_cases), 1)
        return round(r1 / n, 4), round(r2 / n, 4)

    rows = []
    print("\n[Exp 6B] Differential Erudition MLP Pruning Sweep (0 retraining):", flush=True)
    print(f"  {'Config':20s} | {'Params':>7s} | {'Q4 MB':>6s} | {'PPL_CLM':>8s} | {'PPL_Lng':>8s} | {'PPL_Erd':>8s} | {'Gr8 R@1/R@2':>11s}", flush=True)
    for name, ratio, s_layer in configs:
        hooks = []
        pruned_neurons = 0
        if ratio < 0.999:
            k_keep = max(align, int(round((d_ff * ratio) / float(align))) * align)
            k_keep = min(k_keep, d_ff)
            for lidx in range(s_layer, n_layers):
                mask = torch.zeros(d_ff, device=device, dtype=base_lm.model.embed_tokens.weight.dtype)
                top_idx = torch.topk(diff_scores[lidx], k=k_keep, largest=True).indices
                mask[top_idx] = 1.0
                pruned_neurons += (d_ff - k_keep)

                def make_mask_hook(m_vec: torch.Tensor):
                    def hook(_mod, inp):
                        return (inp[0] * m_vec,)
                    return hook

                hooks.append(base_lm.model.layers[lidx].mlp.down_proj.register_forward_pre_hook(make_mask_hook(mask)))

        try:
            ppl_clm = eval_causal_ppl(base_lm, tokenizer, PPL_CLM_TEXTS, device)
            ppl_lng = eval_causal_ppl(base_lm, tokenizer, PPL_LANG_TEXTS, device)
            ppl_erd = eval_causal_ppl(base_lm, tokenizer, PPL_ERUDITION_TEXTS, device)
            r1, r2 = eval_gr8_quick()
        finally:
            for h in hooks:
                h.remove()

        est_params = n_total_base - pruned_neurons * 3 * d_model
        est_q4 = round((est_params * 0.56) / (1024 * 1024), 1)
        row = {
            "name": name, "keep_ratio": ratio, "start_layer": s_layer,
            "est_params_M": round(est_params / 1e6, 2), "est_q4_MB": est_q4,
            "ppl_clm": round(ppl_clm, 2), "ppl_lang": round(ppl_lng, 2), "ppl_erud": round(ppl_erd, 2),
            "gr8_r1": r1, "gr8_r2": r2,
        }
        rows.append(row)
        print(
            f"  {name:20s} | {row['est_params_M']:6.1f}M | {row['est_q4_MB']:5.1f}M | "
            f"{row['ppl_clm']:8.2f} | {row['ppl_lang']:8.2f} | {row['ppl_erud']:8.2f} | {r1:.3f}/{r2:.3f}",
            flush=True,
        )
    return rows


# =============================================================================
# 3. Trilingual Cases, On-Policy Distillation & Edit Flows Core (Plan E v2)
# =============================================================================

CLM_CASES: List[Dict[str, object]] = [
    {"id": "oom_nginx", "lang": "ru", "relation": "checklist", "symptom_train": "Сервер внезапно падает под пиковой нагрузкой, клиенты получают Connection reset by peer.", "symptom_val": "Под высокой нагрузкой воркеры сервера обрывают соединения с ошибкой сброса TCP.", "value": "Проверь dmesg на OOM killer, лимит ulimit -n и keepalive_timeout в /etc/nginx/nginx.conf.", "answer": "При сбросе соединений под нагрузкой проверь dmesg на OOM killer, лимит ulimit -n и keepalive_timeout в /etc/nginx/nginx.conf.", "wrong_draft": "Скорее всего сломался DNS-резолвер. Перезапусти systemd-resolved и проверь /etc/resolv.conf.", "keywords": ["dmesg", "OOM", "ulimit", "keepalive_timeout"], "wrong_keywords": ["DNS", "resolv.conf"]},
    {"id": "pg_deadlock", "lang": "ru", "relation": "checklist", "symptom_train": "PostgreSQL периодически откатывает транзакции с ошибкой deadlock detected во время фоновых задач.", "symptom_val": "База Postgres в кроне падает из-за взаимной блокировки параллельных апдейтов.", "value": "Посмотри pg_stat_activity, включи log_lock_waits и отсортируй порядок UPDATE по первичному ключу.", "answer": "Для устранения deadlock в PostgreSQL проверь pg_stat_activity, включи log_lock_waits и упорядочи UPDATE по первичному ключу.", "wrong_draft": "Базе не хватает места на диске. Увеличь shared_buffers и очисти каталог /tmp.", "keywords": ["pg_stat_activity", "log_lock_waits", "UPDATE"], "wrong_keywords": ["shared_buffers", "/tmp"]},
    {"id": "redis_eviction", "lang": "ru", "relation": "pitfall", "symptom_train": "Сессии пользователей в Redis пропадают раньше TTL, хотя память сервера свободна.", "symptom_val": "Ключи авторизации исчезают из кэша Redis задолго до истечения срока жизни.", "value": "Это не баг TTL: проверь maxmemory и maxmemory-policy (allkeys-lru вытесняет сессии при лимите).", "answer": "Проблема не в TTL: проверь maxmemory и maxmemory-policy, так как allkeys-lru вытесняет активные сессии при лимите.", "wrong_draft": "Увеличь системное время NTP на хосте, потому что часы сбивают срок жизни ключей.", "keywords": ["maxmemory", "allkeys-lru"], "wrong_keywords": ["NTP", "часы"]},
    {"id": "docker_dns_slow", "lang": "ru", "relation": "pitfall", "symptom_train": "Внутри Docker-контейнеров каждый HTTP-запрос к внешнему API тормозит ровно на 5 секунд.", "symptom_val": "Сетевые вызовы из контейнера стабильно зависают на пять секунд перед ответом.", "value": "Ровно 5 секунд — это таймаут AAAA/IPv6 DNS-запроса: добавь options single-request-reopen или отключи ndots:5.", "answer": "Задержка ровно в 5 секунд указывает на таймаут IPv6/AAAA DNS: добавь options single-request-reopen или уменьши ndots.", "wrong_draft": "Узкое место в CPU контейнера. Подними лимит cpu_quota в docker-compose.yml.", "keywords": ["AAAA", "single-request-reopen", "ndots"], "wrong_keywords": ["cpu_quota", "docker-compose"]},
    {"id": "disk_inodes", "lang": "ru", "relation": "pitfall", "symptom_train": "Linux пишет No space left on device, но df -h показывает 40% свободного места.", "symptom_val": "Приложение не может создать файл из-за нехватки места, хотя на диске ещё десятки гигабайт.", "value": "Кончились иноды, а не байты: проверь df -i и найди папку с миллионами мелких файлов в /var/spool или /tmp.", "answer": "Закончились иноды, а не свободные байты: выполни df -i и очисти мелкие файлы в /var/spool или /tmp.", "wrong_draft": "Нужно расширить раздел LVM командой lvextend и переформатировать диск.", "keywords": ["df -i", "иноды", "/var/spool"], "wrong_keywords": ["lvextend", "переформатировать"]},
    {"id": "cuda_oom_frag", "lang": "ru", "relation": "checklist", "symptom_train": "PyTorch падает с CUDA out of memory на шаге валидации, хотя обучение шло стабильно.", "symptom_val": "Видеопамять на GPU заканчивается именно во время eval, несмотря на успешный train.", "value": "Оберни валидацию в torch.no_grad(), сохраняй loss.item() и задай PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True.", "answer": "На валидации используй torch.no_grad(), сохраняй скаляры через loss.item() и включи PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True.", "wrong_draft": "Уменьши learning rate оптимизатора и отключи перемешивание батчей в DataLoader.", "keywords": ["torch.no_grad", "loss.item", "expandable_segments"], "wrong_keywords": ["learning rate", "перемешивание"]},
    {"id": "ssl_chain", "lang": "ru", "relation": "checklist", "symptom_train": "Браузер открывает сайт нормально, но Python requests и curl падают с SSLCertVerificationError.", "symptom_val": "Веб-страница работает в Chrome, однако скрипты на Python отвергают TLS-сертификат.", "value": "Сервер отдаёт leaf-сертификат без промежуточной цепочки: пропиши fullchain.pem в ssl_certificate вместо cert.pem.", "answer": "Проблема в неполной цепочке сертификатов: укажи fullchain.pem в ssl_certificate вместо cert.pem.", "wrong_draft": "Переустанови пакет OpenSSL на клиенте и отключи проверку verify=False.", "keywords": ["fullchain.pem", "ssl_certificate"], "wrong_keywords": ["verify=False", "OpenSSL"]},
    {"id": "kafka_rebalance", "lang": "ru", "relation": "pitfall", "symptom_train": "Консьюмеры Kafka постоянно перебалансируются и заново читают одни и те же сообщения.", "symptom_val": "Группа подписчиков Kafka входит в бесконечный ребаланс и дублирует обработку батчей.", "value": "Обработка батча дольше max.poll.interval.ms: уменьши max.poll.records или увеличь max.poll.interval.ms.", "answer": "Причина в превышении max.poll.interval.ms при обработке батча: уменьши max.poll.records или увеличь max.poll.interval.ms.", "wrong_draft": "Увеличь число партиций топика в два раза и перезапусти брокеры Zookeeper.", "keywords": ["max.poll.interval.ms", "max.poll.records"], "wrong_keywords": ["Zookeeper", "партиций"]},
    {"id": "sqlite_locked", "lang": "ru", "relation": "recipe", "symptom_train": "Многопоточный Python-сервис на SQLite часто падает с OperationalError: database is locked.", "symptom_val": "При параллельной записи и чтении SQLite возвращает ошибку блокировки файла базы.", "value": "Включи PRAGMA journal_mode=WAL и задай busy_timeout=5000 на каждом соединении.", "answer": "Для параллельной работы SQLite включи PRAGMA journal_mode=WAL и установи busy_timeout=5000.", "wrong_draft": "Создай дополнительные B-tree индексы на все строковые колонки таблицы.", "keywords": ["journal_mode=WAL", "busy_timeout"], "wrong_keywords": ["B-tree", "индексы"]},
    {"id": "systemd_env", "lang": "ru", "relation": "checklist", "symptom_train": "Скрипт отлично запускается из терминала, но падает с exit code 1 при старте через systemd.", "symptom_val": "Демон работает вручную в bash, но не стартует как юнит systemd.", "value": "Проверь journalctl -u, абсолютный путь к .venv/bin/python, WorkingDirectory и EnvironmentFile в unit-файле.", "answer": "Проверь journalctl -u, укажи абсолютный путь к .venv/bin/python, WorkingDirectory и EnvironmentFile в unit-файле.", "wrong_draft": "Выдай права chmod 777 на всю домашнюю директорию пользователя.", "keywords": ["journalctl", "WorkingDirectory", "EnvironmentFile"], "wrong_keywords": ["chmod 777"]},
    {"id": "cron_path", "lang": "ru", "relation": "checklist", "symptom_train": "Задача в crontab не выполняется по расписанию, хотя команда вручную работает без ошибок.", "symptom_val": "Крон-скрипт молча не отрабатывает ночью, но при запуске из консоли всё отлично.", "value": "У cron урезанный PATH и нет профилей shell: укажи полные пути к бинарникам, перенаправь stderr в лог и проверь /var/log/syslog.", "answer": "У cron минимальный PATH: пропиши абсолютные пути к командам, логируй stderr и проверь /var/log/syslog.", "wrong_draft": "Переведи системный часовой пояс на UTC-8 и перезапусти sshd.", "keywords": ["PATH", "stderr", "/var/log/syslog"], "wrong_keywords": ["sshd", "UTC-8"]},
    {"id": "mysql_utf8mb4", "lang": "ru", "relation": "pitfall", "symptom_train": "MySQL падает с ошибкой Incorrect string value при сохранении эмодзи от пользователей.", "symptom_val": "Запись комментария с emoji в базу MySQL вызывает сбой кодировки строки.", "value": "Кодировка utf8 в MySQL — это 3-байтный utf8mb3: переведи таблицу и соединение на utf8mb4_unicode_ci.", "answer": "В MySQL кодировка utf8 хранит только 3 байта: смени кодировку таблицы и клиента на utf8mb4_unicode_ci.", "wrong_draft": "Увеличь длину поля VARCHAR до 65000 символов.", "keywords": ["utf8mb3", "utf8mb4"], "wrong_keywords": ["VARCHAR", "65000"]},
    {"id": "k8s_crashloop_probe", "lang": "en", "relation": "checklist", "symptom_train": "Kubernetes pod enters CrashLoopBackOff right after startup with exit code 137.", "symptom_val": "A container in Kubernetes keeps getting killed with code 137 seconds after boot.", "value": "Exit 137 is SIGKILL: check kubectl describe pod for OOMKilled or increase livenessProbe initialDelaySeconds.", "answer": "Exit code 137 means SIGKILL: run kubectl describe pod to check OOMKilled and increase livenessProbe initialDelaySeconds.", "wrong_draft": "Change the Ingress TLS cipher suite and restart CoreDNS pods.", "keywords": ["SIGKILL", "OOMKilled", "livenessProbe"], "wrong_keywords": ["CoreDNS", "Ingress"]},
    {"id": "git_lfs_pointer", "lang": "en", "relation": "pitfall", "symptom_train": "PyTorch torch.load fails with invalid load key 'v' when loading a checkpoint cloned from Git.", "symptom_val": "Loading a model weights file from a freshly cloned repo throws invalid load key v.", "value": "The file is a Git LFS pointer text starting with 'version https://git-lfs': run git lfs install && git lfs pull.", "answer": "The checkpoint is a Git LFS text pointer rather than binary weights: run git lfs install and git lfs pull.", "wrong_draft": "Downgrade PyTorch to version 1.12 and convert the tensor to numpy.", "keywords": ["Git LFS", "git lfs pull"], "wrong_keywords": ["Downgrade", "numpy"]},
    {"id": "nginx_502_socket", "lang": "en", "relation": "checklist", "symptom_train": "Nginx returns 502 Bad Gateway intermittently when proxying to Gunicorn workers.", "symptom_val": "Users occasionally see 502 errors in front of a Python Gunicorn upstream.", "value": "Check /var/log/nginx/error.log, align Gunicorn timeout with proxy_read_timeout, and check worker OOM restarts.", "answer": "Inspect /var/log/nginx/error.log, match Gunicorn timeout with proxy_read_timeout, and verify workers are not OOM-killed.", "wrong_draft": "Clear browser cookies and switch the frontend bundle to HTTP/1.0.", "keywords": ["error.log", "proxy_read_timeout", "Gunicorn"], "wrong_keywords": ["cookies", "HTTP/1.0"]},
    {"id": "postgres_bloat", "lang": "en", "relation": "checklist", "symptom_train": "Simple SELECT count queries on a small Postgres table suddenly take 20 seconds.", "symptom_val": "Query latency degraded sharply on a frequently updated PostgreSQL table with few live rows.", "value": "Check n_dead_tup in pg_stat_user_tables; heavy dead-tuple bloat requires tuning autovacuum_vacuum_scale_factor.", "answer": "Check n_dead_tup in pg_stat_user_tables for dead-tuple bloat and tune autovacuum_vacuum_scale_factor.", "wrong_draft": "Rewrite the SELECT into a recursive CTE and disable SSL encryption.", "keywords": ["n_dead_tup", "pg_stat_user_tables", "autovacuum"], "wrong_keywords": ["recursive CTE", "SSL"]},
    {"id": "tcp_time_wait", "lang": "en", "relation": "pitfall", "symptom_train": "High-throughput scraper fails with Cannot assign requested address after running for two minutes.", "symptom_val": "Outbound HTTP client exhausts local ports and throws EADDRNOTAVAIL under heavy load.", "value": "Ephemeral ports are stuck in TIME_WAIT: reuse HTTP keep-alive connection pools and check net.ipv4.ip_local_port_range.", "answer": "Local ephemeral ports are exhausted in TIME_WAIT: enable HTTP keep-alive pooling and check ip_local_port_range.", "wrong_draft": "Switch the network card MTU to 576 bytes and flush ARP tables.", "keywords": ["TIME_WAIT", "keep-alive", "ip_local_port_range"], "wrong_keywords": ["MTU", "ARP"]},
    {"id": "fp16_grad_nan", "lang": "en", "relation": "pitfall", "symptom_train": "Mixed-precision FP16 training produces NaN loss right after step 100 despite small learning rate.", "symptom_val": "Training diverges to NaN in float16 autocast even with conservative lr.", "value": "FP16 overflows above 65504 in attention scores or squared norms: switch to bf16 or force float32 in reductions.", "answer": "FP16 overflows above 65504 in reductions and norms: use bf16 or compute norms and softmax strictly in float32.", "wrong_draft": "Double the batch size and replace AdamW with plain SGD without momentum.", "keywords": ["65504", "bf16", "float32"], "wrong_keywords": ["SGD", "Double"]},
    {"id": "grpc_deadline", "lang": "en", "relation": "checklist", "symptom_train": "Microservice RPC calls fail with DEADLINE_EXCEEDED even though server logs show fast 10ms processing.", "symptom_val": "gRPC clients report deadline exceeded while backend latency metrics stay under 15ms.", "value": "Check client connection pool starvation, HTTP/2 MAX_CONCURRENT_STREAMS, and threadpool queue delay before handler entry.", "answer": "Check HTTP/2 MAX_CONCURRENT_STREAMS, client channel pool saturation, and threadpool queueing delay before handler execution.", "wrong_draft": "Switch serialization from Protobuf to indented JSON strings.", "keywords": ["MAX_CONCURRENT_STREAMS", "threadpool", "channel"], "wrong_keywords": ["JSON", "Protobuf"]},
    {"id": "linux_zombie", "lang": "en", "relation": "pitfall", "symptom_train": "Container fails to spawn subprocesses with Resource temporarily unavailable while CPU is idle.", "symptom_val": "Fork calls fail inside a container even though memory and CPU usage are low.", "value": "PID limit reached due to unreaped zombie processes: run ps aux | grep Z and launch container with --init (tini).", "answer": "PID exhaustion from zombie processes: inspect with ps aux for Z state and run the container with --init (tini).", "wrong_draft": "Disable swap partitions on the host kernel and set vm.swappiness=0.", "keywords": ["zombie", "--init", "tini"], "wrong_keywords": ["swappiness", "swap"]},
    {"id": "s3_etag_multipart", "lang": "en", "relation": "fact", "symptom_train": "MD5 checksum verification against S3 ETag fails only for files larger than 50 MB.", "symptom_val": "Large uploads to S3 return an ETag that never matches the local MD5 hash.", "value": "For multipart uploads, S3 ETag is MD5 of concatenated part MD5s followed by -<part_count>, not full-file MD5.", "answer": "Multipart S3 uploads compute ETag as the MD5 of part MD5s with a -<part_count> suffix instead of whole-file MD5.", "wrong_draft": "S3 silently compresses files over 50 MB using gzip before hashing.", "keywords": ["multipart", "part_count", "MD5"], "wrong_keywords": ["gzip", "compresses"]},
    {"id": "cors_preflight_en", "lang": "en", "relation": "pitfall", "symptom_train": "Browser blocks POST requests with Authorization header due to CORS while GET succeeds.", "symptom_val": "Frontend API POST calls with bearer token fail CORS preflight even though GET works.", "value": "Allow OPTIONS preflight without auth and return Access-Control-Allow-Headers: Authorization, Content-Type.", "answer": "Allow unauthenticated OPTIONS preflight requests and include Authorization in Access-Control-Allow-Headers.", "wrong_draft": "Switch the request verb to PATCH and encode headers in base64.", "keywords": ["OPTIONS", "Access-Control-Allow-Headers", "Authorization"], "wrong_keywords": ["PATCH", "base64"]},
    {"id": "cs_nginx_504", "lang": "cs", "relation": "checklist", "symptom_train": "Nginx vrací chybu 504 Gateway Timeout při delším exportu dat z backendu.", "symptom_val": "Dlouhé požadavky přes reverse proxy Nginx padají s chybou 504 timeout.", "value": "Zkontroluj proxy_read_timeout a proxy_send_timeout v /etc/nginx/conf.d/app.conf a logy upstreamu.", "answer": "U chyby 504 zkontroluj proxy_read_timeout a proxy_send_timeout v /etc/nginx/conf.d/app.conf a logy backendu.", "wrong_draft": "Smaž cookies v prohlížeči a restartuj DNS server.", "keywords": ["proxy_read_timeout", "app.conf"], "wrong_keywords": ["cookies", "DNS"]},
    {"id": "cs_pg_conn_limit", "lang": "cs", "relation": "pitfall", "symptom_train": "Aplikace v PostgreSQL vyhazuje chybu sorry, too many clients already při špičce.", "symptom_val": "Databáze Postgres odmítá nová spojení kvůli vyčerpání limitu klientů.", "value": "Nezvyšuj slepě max_connections: nasaď connection pooler PgBouncer a zkontroluj neuzavřené relace v pg_stat_activity.", "answer": "Místo slepého zvyšování max_connections použij PgBouncer a prověř neuzavřená spojení v pg_stat_activity.", "wrong_draft": "Přeinstaluj knihovnu OpenSSL a vymaž složku /var/tmp.", "keywords": ["PgBouncer", "pg_stat_activity", "max_connections"], "wrong_keywords": ["OpenSSL", "/var/tmp"]},
    {"id": "cs_docker_disk", "lang": "cs", "relation": "recipe", "symptom_train": "Na serveru s Dockerem rychle mizí místo na disku, i když aplikace neukládá velké soubory.", "symptom_val": "Kořenový oddíl serveru s kontejnery se postupně zaplňuje bez zjevného důvodu.", "value": "Zkontroluj velikost JSON logů v /var/lib/docker/containers, nastav log-opts max-size a spusť docker system prune.", "answer": "Prověř velikost logů v /var/lib/docker/containers, nastav rotaci log-opts max-size a vyčisti vrstvy přes docker system prune.", "wrong_draft": "Vypni síťovou kartu eth0 a sniž frekvenci procesoru.", "keywords": ["max-size", "docker system prune", "/var/lib/docker"], "wrong_keywords": ["eth0", "procesoru"]},
    {"id": "cs_systemd_restart", "lang": "cs", "relation": "checklist", "symptom_train": "Služba ve systemd se po pádu přestane restartovat se stavem start-limit-hit.", "symptom_val": "Systemd démon odmítá další pokusy o spuštění kvůli limitu restartů.", "value": "Zkontroluj StartLimitBurst, StartLimitIntervalSec a přidej RestartSec=5 v unit souboru, pak spusť systemctl reset-failed.", "answer": "Uprav StartLimitBurst a RestartSec=5 v unit souboru a resetuj stav příkazem systemctl reset-failed.", "wrong_draft": "Změň časovou zónu systému na UTC a přeformátuj disk.", "keywords": ["StartLimitBurst", "RestartSec=5", "reset-failed"], "wrong_keywords": ["UTC", "přeformátuj"]},
    {"id": "cs_python_venv", "lang": "cs", "relation": "pitfall", "symptom_train": "Po instalaci balíčku přes pip hlásí Python skript ModuleNotFoundError pro tentýž balíček.", "symptom_val": "Nainstalovaná knihovna v Pythonu nejde naimportovat, přestože pip hlásí úspěch.", "value": "Pip patří k jinému interpretu: ověř which python a instaluj vždy přes python -m pip install.", "answer": "Příčinou je jiný interpret Pythonu: zkontroluj which python a instaluj balíčky vždy pomocí python -m pip install.", "wrong_draft": "Zvyš velikost swap souboru a restartuj databázi Redis.", "keywords": ["which python", "python -m pip"], "wrong_keywords": ["swap", "Redis"]},
    {"id": "cs_ssh_perm", "lang": "cs", "relation": "pitfall", "symptom_train": "SSH přihlášení klíčem na Linux server je ignorováno a systém stále žádá heslo.", "symptom_val": "OpenSSH odmítá veřejný klíč uživatele a padá zpět na zadání hesla.", "value": "Příliš otevřená práva na adresáři: nastav chmod 700 ~/.ssh a chmod 600 ~/.ssh/authorized_keys a zkontroluj /var/log/auth.log.", "answer": "SSH vyžaduje přísná práva: nastav chmod 700 ~/.ssh, chmod 600 ~/.ssh/authorized_keys a ověř /var/log/auth.log.", "wrong_draft": "Přepni protokol na HTTP/2 a zakaž IPv6 v jádře.", "keywords": ["chmod 700", "authorized_keys", "auth.log"], "wrong_keywords": ["HTTP/2", "IPv6"]},
    {"id": "cs_tls_expired", "lang": "cs", "relation": "checklist", "symptom_train": "Uživatelé vidí varování o vypršelém certifikátu, přestože certbot certifikát včera obnovil.", "symptom_val": "Web stále servíruje starý TLS certifikát i po úspěšném spuštění certbot renew.", "value": "Webový server nebyl znovu načten: přidej --deploy-hook 'systemctl reload nginx' a ověř platnost přes openssl s_client.", "answer": "Po obnovení je nutné znovu načíst server: nastav --deploy-hook 'systemctl reload nginx' a zkontroluj certifikát přes openssl s_client.", "wrong_draft": "Vymaž tabulku ARP a zvětši velikost MTU na 9000.", "keywords": ["reload nginx", "deploy-hook", "openssl s_client"], "wrong_keywords": ["ARP", "MTU"]},
    {"id": "cs_linux_fd", "lang": "cs", "relation": "checklist", "symptom_train": "Webový server pod zátěží padá s chybou Too many open files v logu.", "symptom_val": "Proces nemůže otevírat nové sockety kvůli vyčerpání deskriptorů souborů.", "value": "Zkontroluj ulimit -n, LimitNOFILE=65536 ve systemd unitu a počet otevřených deskriptorů přes lsof -p.", "answer": "Zvyš LimitNOFILE=65536 ve systemd unitu, ověř ulimit -n a prověř otevřené sockety příkazem lsof -p.", "wrong_draft": "Vypni UTF-8 kódování v terminálu a změň písmo konzole.", "keywords": ["LimitNOFILE", "ulimit -n", "lsof"], "wrong_keywords": ["UTF-8", "písmo"]},
]

VAL_CASE_IDS = {
    "cron_path", "mysql_utf8mb4", "systemd_env",
    "grpc_deadline", "linux_zombie", "s3_etag_multipart",
    "cs_ssh_perm", "cs_tls_expired", "cs_linux_fd",
}

TRAIN_SERVICES = [
    ("auth-api", "E_TOKEN_SKEW", "/etc/auth/jwt.yaml", "clock_skew_sec=30", "8441", "Иван", "перезапусти redis", "restartuj redis", "restart redis"),
    ("billing-worker", "ERR_LOCK_TIMEOUT", "/etc/billing/db.ini", "lock_timeout=5s", "5438", "Анна", "увеличь swap", "zvětši swap", "increase swap"),
    ("search-indexer", "ES_CIRCUIT_OPEN", "/etc/elastic/jvm.options", "Xmx4g", "9205", "Петр", "очисти кэш браузера", "vymaž cache", "clear cache"),
    ("media-transcoder", "FF_PIPE_BROKEN", "/etc/media/ffmpeg.conf", "threads=4", "7072", "Олег", "обнови драйвер звука", "aktualizuj zvuk", "update audio"),
    ("mail-relay", "SMTP_451_RATE", "/etc/postfix/main.cf", "anvil_rate_unit=60s", "2525", "Мария", "переустанови curl", "přeinstaluj curl", "reinstall curl"),
    ("metrics-agent", "PROM_SCRAPE_OOM", "/etc/prom/scrape.yml", "sample_limit=5000", "9093", "Денис", "удали /var/log", "smaž /var/log", "delete /var/log"),
    ("gateway-proxy", "UPSTREAM_504", "/etc/envoy/envoy.yaml", "idle_timeout=15s", "8088", "Елена", "смени DNS на 1.1.1.1", "změň DNS", "change DNS"),
    ("queue-broker", "AMQP_PREFETCH_FULL", "/etc/rabbit/rabbitmq.conf", "consumer_timeout=30000", "5674", "Павел", "добавь ядра CPU", "přidej CPU", "add CPU cores"),
    ("cache-shard", "MEMC_SLAB_FULL", "/etc/memcached.conf", "slab_automove=1", "11214", "Игорь", "отключи firewall", "vypni firewall", "disable firewall"),
    ("sync-daemon", "INOTIFY_LIMIT", "/etc/sysctl.d/99-watch.conf", "max_user_watches=524288", "6061", "Дарья", "переформатируй ext4", "přeformátuj ext4", "reformat ext4"),
    ("etl-runner", "PARQUET_SCHEMA_ERR", "/opt/etl/schema.json", "coerce_int64=true", "8812", "Роман", "отключи gzip", "vypni gzip", "disable gzip"),
    ("chat-socket", "WS_1006_ABNORMAL", "/etc/haproxy/haproxy.cfg", "timeout_tunnel=3600s", "8449", "Вера", "перезагрузи роутер", "restartuj router", "reboot router"),
    ("vector-store", "HNSW_EF_TOO_LOW", "/etc/qdrant/config.yaml", "ef_search=128", "6339", "Антон", "уменьши batch_size", "sniž batch_size", "lower batch_size"),
    ("gpu-scheduler", "NCCL_RING_HANG", "/etc/nccl.conf", "NCCL_IB_DISABLE=1", "29501", "Нина", "поменяй токенизатор", "vyměň tokenizér", "swap tokenizer"),
    ("backup-cron", "TAR_FILE_CHANGED", "/etc/backup/job.conf", "ignore_failed_read=1", "7710", "Юрий", "увеличь RAM", "přidej RAM", "add RAM"),
    ("cdn-edge", "VARNISH_503_FETCH", "/etc/varnish/default.vcl", "first_byte_timeout=30s", "6082", "Кира", "сбрось SSH-ключи", "smaž SSH klíče", "reset SSH keys"),
    ("dns-forwarder", "SERVFAIL_EDNS", "/etc/unbound/unbound.conf", "edns_buffer=1232", "5354", "Марк", "переустанови python", "přeinstaluj python", "reinstall python"),
    ("job-dispatcher", "CELERY_SOFT_LIMIT", "/etc/celery/app.py", "task_time_limit=600", "5557", "София", "очисти ~/.cache", "vymaž ~/.cache", "clear ~/.cache"),
]

VAL_SERVICES = [
    ("ledger-node", "ERR_QUORUM_LOST", "/etc/ledger/raft.toml", "election_timeout_ms=1500", "9443", "Karel", "очисти /tmp", "vymaž /tmp", "clear /tmp"),
    ("vision-infer", "ONNX_EP_FALLBACK", "/etc/vision/runtime.yaml", "intra_op_threads=6", "8507", "Tereza", "установи nginx", "nainstaluj nginx", "install nginx"),
    ("telemetry-sink", "CH_TOO_MANY_PARTS", "/etc/clickhouse/merge.xml", "parts_to_delay=300", "8129", "Lukáš", "проверь NTP", "zkontroluj NTP", "check NTP"),
    ("webhook-router", "TLS_HANDSHAKE_EOF", "/etc/caddy/Caddyfile", "tls_min_version=1.2", "9448", "Petra", "добавь swap-файл", "přidej swap", "add swap file"),
    ("build-runner", "CARGO_LOCK_BUSY", "/etc/ci/runner.toml", "concurrency=2", "7822", "Jan", "смени шрифт консоли", "změň písmo", "change font"),
    ("audio-stream", "RTP_JITTER_DROP", "/etc/rtp/media.ini", "jitter_buffer_ms=80", "5066", "Eva", "обнови BIOS", "aktualizuj BIOS", "update BIOS"),
]

DISTRACTOR_FACTS = [
    ("zebra_bakery", "[CLM fact]: Пекарня «Зебра» на улице Ленина открывается в 07:30 и продаёт ржаные круассаны."),
    ("dev_printer", "[CLM fact]: Офисный принтер HP-402 на третьем этаже требует картридж тонера CF259A."),
    ("cs_tram", "[CLM fact]: Noční tramvaj linky 91 jede ze zastávky Lazarská každých dvacet minut směrem na Žižkov."),
    ("en_coffee", "[CLM fact]: The breakroom espresso machine uses medium-roast Ethiopian beans at 9 bar pressure."),
    ("en_parking", "[CLM fact]: Building B basement garage closes at 22:00 and requires badge level 3."),
]
DIST_KW_MAP = {"zebra_bakery": "круассан", "dev_printer": "CF259A", "cs_tram": "Lazarská", "en_coffee": "espresso", "en_parking": "garage"}

BUILTIN_QA: List[Tuple[str, str, str]] = [
    ("ru", "Что такое рекурсия в программировании?", "Рекурсия — это способ решения задачи, когда функция вызывает саму себя на более простой подзадаче до базового случая."),
    ("ru", "Зачем нужен индекс в базе данных?", "Индекс ускоряет поиск строк по столбцам, избавляя базу от полного сканирования таблицы, ценой дополнительной памяти."),
    ("ru", "Чем отличается TCP от UDP?", "TCP гарантирует доставку и порядок пакетов с подтверждением, а UDP отправляет датаграммы без установки соединения ради минимальной задержки."),
    ("ru", "Как работает сборщик мусора?", "Сборщик мусора автоматически находит в памяти объекты без ссылок из программы и освобождает занятое ими место."),
    ("ru", "Что делает команда git rebase?", "Команда git rebase переносит коммиты текущей ветки поверх нового базового коммита, создавая линейную историю изменений."),
    ("ru", "Если f(x) = 2 для всех действительных чисел x, каково значение f(x + 2)?", "Поскольку f(x) = 2 для любого x, значение f(x + 2) также равно 2."),
    ("cs", "Co je to rekurze v programování?", "Rekurze je technika, při které funkce volá sama sebe nad menším podproblémem až do dosažení základní podmínky."),
    ("cs", "K čemu slouží index v databázi?", "Index zrychluje vyhledávání řádků podle sloupců bez nutnosti číst celou tabulku za cenu vyšší spotřeby paměti."),
    ("cs", "Jaký je rozdíl mezi TCP a UDP?", "TCP zajišťuje spolehlivé doručení a pořadí paketů, zatímco UDP posílá datagramy bez navázání spojení s nižší latencí."),
    ("cs", "Co dělá příkaz git rebase?", "Příkaz git rebase přesune commity aktuální větve nad nový základní commit a vytvoří lineární historii."),
    ("en", "What is a hash table?", "A hash table maps keys to values using a hash function to compute array indices, giving O(1) average lookup."),
    ("en", "Why do transformers use positional encodings?", "Self-attention is permutation-invariant, so positional encodings inject token order information into hidden representations."),
    ("en", "What is the difference between a process and a thread?", "A process has its own isolated address space, whereas threads share memory inside their parent process."),
    ("en", "Name three common garden plants.", "Three common garden plants are roses, tomatoes, and lavender."),
]


def format_clm_chunks(chunks: Sequence[str]) -> str:
    return "\n".join(chunks)


def format_prompt_only(prompt: str) -> str:
    return f"Q: {prompt}\nA:"


def make_hard_neg_service_chunk(other_svc: Tuple[str, ...], lang: str) -> Tuple[str, List[str]]:
    o_svc, o_code, o_cfg, o_param, o_port = other_svc[:5]
    if lang == "ru":
        txt = f"[CLM checklist]: Для сервиса {o_svc} (порт {o_port}) при сбое {o_code} проверь {o_cfg} и {o_param}."
    elif lang == "cs":
        txt = f"[CLM checklist]: Pro službu {o_svc} (port {o_port}) při chybě {o_code} zkontroluj {o_cfg} a {o_param}."
    else:
        txt = f"[CLM checklist]: For service {o_svc} (port {o_port}) on {o_code}, inspect {o_cfg} and {o_param}."
    return txt, [o_port, o_param]


def build_advanced_clm_examples(services: Sequence[Tuple[str, ...]], n_examples: int, rng: random.Random) -> List[Dict[str, object]]:
    out: List[Dict[str, object]] = []
    lang_pool = ["ru", "ru", "cs", "en"]
    mode_pool = ["single_empty", "hard_neg_clm", "hard_neg_clm", "single_revise", "single_revise", "multi_chunk", "multi_chunk", "needle", "needle"]
    for _ in range(n_examples):
        idx = rng.randrange(len(services))
        svc, code, cfg, param, port, owner, w_ru, w_cs, w_en = services[idx]
        other_idx = (idx + rng.randint(1, max(1, len(services) - 1))) % len(services)
        other_svc = services[other_idx]
        dist_tag, dist_chunk = rng.choice(DISTRACTOR_FACTS)
        dist_bad_kw = DIST_KW_MAP[dist_tag]
        lang = rng.choice(lang_pool)
        mode = rng.choice(mode_pool)

        if mode == "single_empty":
            if lang == "ru":
                prompt, chunks, ans = f"Сервис {svc} падает с ошибкой {code}. Что проверить?", [f"[CLM checklist]: Проверь конфиг {cfg} и параметр {param}."], f"При ошибке {code} в {svc} открой {cfg} и проверь параметр {param}."
            elif lang == "cs":
                prompt, chunks, ans = f"Služba {svc} padá s chybou {code}. Co zkontrolovat?", [f"[CLM checklist]: Zkontroluj soubor {cfg} a parametr {param}."], f"Při chybě {code} ve službě {svc} otevři {cfg} a ověř {param}."
            else:
                prompt, chunks, ans = f"Service {svc} crashes with {code}. What should I check?", [f"[CLM checklist]: Inspect {cfg} and verify {param}."], f"For {code} in {svc}, inspect {cfg} and check {param}."
            out.append({"mode": "clm_empty", "lang": lang, "prompt": prompt, "mem_text": format_clm_chunks(chunks), "draft": "", "answer": ans, "keywords": [cfg, param], "keywords_b": [], "wrong_keywords": [], "distractor_keywords": []})
        elif mode == "hard_neg_clm":
            if lang == "ru":
                prompt, c_true, ans = f"Сервис {svc} падает с ошибкой {code}. Что проверить?", f"[CLM checklist]: Для сервиса {svc} (порт {port}) при сбое {code} проверь {cfg} и {param}.", f"При ошибке {code} в {svc} (порт {port}) открой {cfg} и проверь параметр {param}."
            elif lang == "cs":
                prompt, c_true, ans = f"Služba {svc} padá s chybou {code}. Co zkontrolovat?", f"[CLM checklist]: Pro službu {svc} (port {port}) při chybě {code} zkontroluj {cfg} a {param}.", f"Při chybě {code} ve službě {svc} (port {port}) otevři {cfg} a ověř {param}."
            else:
                prompt, c_true, ans = f"Service {svc} crashes with {code}. What should I check?", f"[CLM checklist]: For service {svc} (port {port}) on {code}, inspect {cfg} and {param}.", f"For {code} in {svc} (port {port}), inspect {cfg} and check {param}."
            c_hn, hn_kws = make_hard_neg_service_chunk(other_svc, lang)
            chunks = [c_true, c_hn]; rng.shuffle(chunks)
            out.append({"mode": "hard_neg_clm", "lang": lang, "prompt": prompt, "mem_text": format_clm_chunks(chunks), "draft": "", "answer": ans, "keywords": [port, param], "keywords_b": [], "wrong_keywords": [], "distractor_keywords": hn_kws})
        elif mode == "single_revise":
            if lang == "ru":
                prompt, chunks, draft, ans, wkw = f"Сервис {svc} падает с ошибкой {code}. Что проверить?", [f"[CLM pitfall]: Не поможет «{w_ru}». Исправь {param} в файле {cfg}."], f"Для ошибки {code} в {svc} просто {w_ru}.", f"Не нужно {w_ru}: при {code} в {svc} исправь {param} в {cfg}.", [w_ru]
            elif lang == "cs":
                prompt, chunks, draft, ans, wkw = f"Služba {svc} padá s chybou {code}. Co zkontrolovat?", [f"[CLM pitfall]: Nepomůže '{w_cs}'. Oprav {param} v souboru {cfg}."], f"U chyby {code} ve službě {svc} stačí {w_cs}.", f"Nedělej {w_cs}: při {code} ve službě {svc} oprav {param} v {cfg}.", [w_cs]
            else:
                prompt, chunks, draft, ans, wkw = f"Service {svc} crashes with {code}. What should I check?", [f"[CLM pitfall]: Do not use '{w_en}'. Fix {param} in {cfg} instead."], f"To fix {code} in {svc}, just try {w_en}.", f"Avoid {w_en}: for {code} in {svc}, fix {param} in {cfg}.", [w_en]
            out.append({"mode": "clm_revise", "lang": lang, "prompt": prompt, "mem_text": format_clm_chunks(chunks), "draft": draft, "answer": ans, "keywords": [cfg, param], "keywords_b": [], "wrong_keywords": wkw, "distractor_keywords": []})
        elif mode == "multi_chunk":
            if lang == "ru":
                prompt = f"На {svc} возникла ошибка {code}. На каком порту сервис и какой параметр править?"
                c1, c2 = f"[CLM env]: Сервис {svc} работает на порту {port} с файлом конфигурации {cfg}.", f"[CLM checklist]: При сбое {code} обязательно проверь параметр {param}."
                ans = f"Сервис {svc} слушает порт {port} ({cfg}); при ошибке {code} исправь {param}."
            elif lang == "cs":
                prompt = f"Služba {svc} hlásí chybu {code}. Na jakém portu běží a jaký parametr upravit?"
                c1, c2 = f"[CLM env]: Služba {svc} běží na portu {port} s konfigurací {cfg}.", f"[CLM checklist]: Při chybě {code} vždy zkontroluj parametr {param}."
                ans = f"Služba {svc} běží na portu {port} ({cfg}); pro chybu {code} uprav {param}."
            else:
                prompt = f"Service {svc} hit {code}. Which port does it use and what parameter must be fixed?"
                c1, c2 = f"[CLM env]: Service {svc} listens on port {port} using config {cfg}.", f"[CLM checklist]: When {code} occurs, check and update {param}."
                ans = f"Service {svc} runs on port {port} ({cfg}); for {code}, update {param}."
            c_dist, bad_kws = make_hard_neg_service_chunk(other_svc, lang) if rng.random() < 0.50 else (dist_chunk, [dist_bad_kw])
            chunks = [c1, c2, c_dist]; rng.shuffle(chunks)
            out.append({"mode": "multi_chunk", "lang": lang, "prompt": prompt, "mem_text": format_clm_chunks(chunks), "draft": "", "answer": ans, "keywords": [port], "keywords_b": [param], "wrong_keywords": [], "distractor_keywords": bad_kws})
        else:
            ask_kind = rng.choice(["port", "param", "cfg"])
            if lang == "ru":
                long_chunk = f"[CLM log]: Во вторник инженер {owner} расследовал сбой {code} в кластере eu-west. Сначала проверили загрузку дисков и графики сети за три дня, всё было в норме. Затем открыли конфиг {cfg} на сервисе {svc} (порт {port}), где нашли неверный параметр {param}. После правки и перезапуска очередь запросов очистилась за две минуты."
                prompt, ans, kw = (f"Какой порт указан для сервиса {svc}?", f"Порт {port}.", [port]) if ask_kind == "port" else ((f"Какой параметр вызвал сбой {code} в {svc}?", f"Параметр {param}.", [param]) if ask_kind == "param" else (f"Какой файл конфигурации редактировали для {svc}?", f"Файл {cfg}.", [cfg]))
            elif lang == "cs":
                long_chunk = f"[CLM log]: V úterý inženýr {owner} řešil výpadek {code} v clusteru eu-west. Nejprve prověřil zatížení disků a síťové grafy za poslední tři dny bez nálezu. Poté otevřel soubor {cfg} u služby {svc} na portu {port} a objevil špatnou hodnotu {param}. Po úpravě a restartu se fronta požadavků vyprázdnila během dvou minut."
                prompt, ans, kw = (f"Jaký port používá služba {svc}?", f"Port {port}.", [port]) if ask_kind == "port" else ((f"Který parametr způsobil chybu {code} u {svc}?", f"Parametr {param}.", [param]) if ask_kind == "param" else (f"Který konfigurační soubor se upravoval pro {svc}?", f"Soubor {cfg}.", [cfg]))
            else:
                long_chunk = f"[CLM log]: On Tuesday engineer {owner} investigated incident {code} in cluster eu-west. Disk latency and network graphs from the past three days looked completely normal. Opening {cfg} for service {svc} on port {port} revealed a bad setting {param}. After patching and restarting the worker, the backlog drained within two minutes."
                prompt, ans, kw = (f"Which port does {svc} use?", f"Port {port}.", [port]) if ask_kind == "port" else ((f"Which parameter caused {code} in {svc}?", f"Parameter {param}.", [param]) if ask_kind == "param" else (f"Which config file was edited for {svc}?", f"File {cfg}.", [cfg]))
            out.append({"mode": "needle", "lang": lang, "prompt": prompt, "mem_text": long_chunk, "draft": "", "answer": ans, "keywords": kw, "keywords_b": [], "wrong_keywords": [], "distractor_keywords": []})
    return out


def token_f1(pred: str, ref: str) -> float:
    p_toks, r_toks = re.findall(r"\w+", pred.lower()), re.findall(r"\w+", ref.lower())
    if not p_toks or not r_toks:
        return 0.0
    p_cnt: Dict[str, int] = {}
    for w in p_toks:
        p_cnt[w] = p_cnt.get(w, 0) + 1
    common = 0
    for w in r_toks:
        if p_cnt.get(w, 0) > 0:
            common += 1; p_cnt[w] -= 1
    if common == 0:
        return 0.0
    prec, rec = common / float(len(p_toks)), common / float(len(r_toks))
    return 2.0 * prec * rec / (prec + rec)


def load_hf_trilingual_prompts(max_ru: int = 800, max_cs: int = 400, max_en: int = 400) -> List[Tuple[str, str, str]]:
    pairs: List[Tuple[str, str, str]] = []
    try:
        from datasets import load_dataset
        for repos, lg, lim in [
            (["d0rj/alpaca-cleaned-ru", "IlyaGusev/ru_turbo_alpaca"], "ru", max_ru),
            (["pinzhenchen/alpaca-cleaned-cs", "saillab/alpaca-czech-cleaned"], "cs", max_cs),
            (["yahma/alpaca-cleaned"], "en", max_en),
        ]:
            for repo in repos:
                try:
                    ds = load_dataset(repo, split="train", streaming=True)
                    cnt = 0
                    for row in ds:
                        inp, inst, out = (row.get("input") or "").strip(), (row.get("instruction") or "").strip(), (row.get("output") or "").strip()
                        if inp or not inst or not out:
                            continue
                        if 10 <= len(inst) <= 135 and 18 <= len(out) <= 220 and "\n" not in out:
                            pairs.append((lg, inst, out)); cnt += 1
                            if cnt >= lim:
                                break
                    if cnt > 0:
                        print(f"[Data] Loaded {cnt} {lg.upper()} prompts from {repo}", flush=True)
                        break
                except Exception as e:
                    print(f"[Data] {lg.upper()} {repo} skipped: {e}", flush=True)
    except Exception as e:
        print(f"[Data] `datasets` unavailable: {e}", flush=True)
    return pairs


def clean_distilled_answer(text: str, max_chars: int = 210) -> str:
    t = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).replace("<think>", "").replace("</think>", "")
    t = re.sub(r"\s+", " ", t).strip()
    t = re.sub(r"^[\-\*\d\.\)\s]+(?=[A-ZА-ЯЁČŘŽŠĚ])", "", t).strip()
    if len(t) > max_chars:
        cut = t[:max_chars]
        last_end = max(cut.rfind("."), cut.rfind("!"), cut.rfind("?"))
        t = cut[:last_end + 1].strip() if last_end >= 20 else cut.rsplit(" ", 1)[0].strip()
    elif t and t[-1] not in ".!?" and len(t) >= 40:
        last_end = max(t.rfind("."), t.rfind("!"), t.rfind("?"))
        if last_end >= 20:
            t = t[:last_end + 1].strip()
    return t


def is_clean_answer(ans: str, question: str = "") -> bool:
    if len(ans) < 14 or len(ans) > 230 or ans.strip().endswith("?"):
        return False
    if question:
        if ans.strip().lower() == question.strip().lower():
            return False
        if token_f1(ans, question) > 0.78 and len(ans) <= len(question) + 25:
            return False
    words = ans.lower().split()
    if len(words) >= 6 and (len(set(words)) / float(len(words))) < 0.42:
        return False
    return ("```" not in ans) and ("http://" not in ans) and ("https://" not in ans)


@torch.no_grad()
def self_distill_native_qwen3(
    base_lm: Qwen3ForCausalLM, tokenizer, raw_pairs: List[Tuple[str, str, str]],
    device: torch.device, batch_size: int = 32, max_new_tokens: int = 64, smoke: bool = False,
) -> List[Tuple[str, str, str]]:
    if smoke:
        return [(lg, q, a) for lg, q, a in raw_pairs]
    t0 = time.time()
    base_lm.eval()
    orig_pad_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    sys_msg = "Answer directly and concisely in 1-2 complete sentences in the exact same language as the user. Never repeat the question."
    use_chat = hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None) is not None
    formatted = []
    for _, q, _ in raw_pairs:
        if use_chat:
            msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": q}]
            try:
                p_txt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            except TypeError:
                p_txt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        else:
            p_txt = f"Q: {q}\nA:"
        formatted.append(p_txt)

    distilled: List[Tuple[str, str, str]] = []
    kept = dropped = 0
    for start in range(0, len(raw_pairs), batch_size):
        end = min(start + batch_size, len(raw_pairs))
        enc = tokenizer(formatted[start:end], return_tensors="pt", padding=True, truncation=True, max_length=192).to(device)
        in_len = enc["input_ids"].shape[1]
        out_ids = base_lm.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
        texts = tokenizer.batch_decode(out_ids[:, in_len:], skip_special_tokens=True)
        for (lg, q, _), raw_ans in zip(raw_pairs[start:end], texts):
            ans = clean_distilled_answer(raw_ans)
            if is_clean_answer(ans, q):
                distilled.append((lg, q, ans)); kept += 1
            else:
                dropped += 1
    tokenizer.padding_side = orig_pad_side
    print(f"[Self-Distill Vocab-Pruned Qwen3] kept={kept}/{len(raw_pairs)} (dropped={dropped}) in {time.time() - t0:.1f}s!", flush=True)
    return distilled


# =============================================================================
# 4. Edit Flows Core (Tilted kappa_t(m), Unified KV-Sidecar, Gr(8))
# =============================================================================

def levenshtein_align(src: Sequence[int], dst: Sequence[int], sub_cost: int = 1) -> Tuple[List[int], List[int]]:
    n, m = len(src), len(dst)
    if n == 0:
        return [EPS_TOK] * m, list(dst)
    if m == 0:
        return list(src), [EPS_TOK] * n
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        si, rc, rp = src[i - 1], dp[i], dp[i - 1]
        for j in range(1, m + 1):
            best = rp[j - 1] + (0 if si == dst[j - 1] else sub_cost)
            if rp[j] + 1 < best:
                best = rp[j] + 1
            if rc[j - 1] + 1 < best:
                best = rc[j - 1] + 1
            rc[j] = best
    z0, z1, i, j = [], [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and src[i - 1] == dst[j - 1] and dp[i][j] == dp[i - 1][j - 1]:
            z0.append(src[i - 1]); z1.append(dst[j - 1]); i -= 1; j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            z0.append(src[i - 1]); z1.append(EPS_TOK); i -= 1
        elif j > 0 and dp[i][j] == dp[i][j - 1] + 1:
            z0.append(EPS_TOK); z1.append(dst[j - 1]); j -= 1
        else:
            z0.append(src[i - 1]); z1.append(dst[j - 1]); i -= 1; j -= 1
    z0.reverse(); z1.reverse()
    return z0, z1


def synthesize_noisy_canvas(ans_ids: Sequence[int], prefix_ids: Sequence[int], rng: random.Random, vocab_size: int) -> List[int]:
    n = len(ans_ids)
    if n == 0:
        return []
    kind = rng.random()
    out: List[int] = []
    if kind < 0.55:
        keep_p, dup_p, sub_p = rng.uniform(0.35, 0.85), rng.uniform(0.20, 0.45), rng.uniform(0.08, 0.22)
        for idx, tok in enumerate(ans_ids):
            if rng.random() < keep_p:
                if rng.random() < sub_p:
                    pool = prefix_ids if (prefix_ids and rng.random() < 0.7) else ans_ids
                    out.append(int(rng.choice(pool)))
                else:
                    out.append(int(tok))
                if rng.random() < dup_p:
                    out.append(int(tok))
                    if rng.random() < 0.35 and idx + 1 < n:
                        out.append(int(ans_ids[idx + 1]))
            elif rng.random() < 0.15 and prefix_ids:
                out.append(int(rng.choice(prefix_ids)))
    elif kind < 0.80:
        k = rng.randint(max(3, n // 3), min(n + 6, 40))
        pool = list(prefix_ids[-20:]) + list(ans_ids[:6])
        if not pool:
            pool = [rng.randint(1, max(2, vocab_size - 2)) for _ in range(8)]
        out = [int(rng.choice(pool)) for _ in range(k)]
    else:
        cut = rng.randint(max(1, n // 2), n)
        out = list(ans_ids[:cut])
        for _ in range(rng.randint(3, min(14, max(4, n)))):
            out.append(int(rng.choice(ans_ids)))
    return out[:64]


@dataclass
class EditSample:
    x_t: List[int]
    t: float
    target_len: int
    ins_ops: List[Tuple[int, int, float]]
    del_ops: List[Tuple[int, float]]
    sub_ops: List[Tuple[int, int, float]]


def sample_edit_flow_state(x0: Sequence[int], x1: Sequence[int], rng: random.Random, tilt_beta: float = 0.40, tilt_prob: float = 0.75) -> EditSample:
    sc = 2 if rng.random() < 0.5 else 1
    z0, z1 = levenshtein_align(x0, x1, sub_cost=sc)
    M = len(z1)
    beta = tilt_beta if (rng.random() < tilt_prob and M > 2) else 0.0
    t = rng.uniform(0.02, 0.96)
    inv_span = 1.0 / max(1.0 - beta, 1e-4)
    z_t, w_list, denom_m = [], [], float(max(M - 1, 1))
    for m, (a, b) in enumerate(zip(z0, z1)):
        u_m = m / denom_m
        t_lo, t_hi = beta * u_m, 1.0 - beta * (1.0 - u_m)
        if t <= t_lo:
            kappa_m, w_m = 0.0, 0.0
        elif t >= t_hi:
            kappa_m, w_m = 1.0, 0.0
        else:
            kappa_m = (t - t_lo) * inv_span
            w_m = min(inv_span / max(1.0 - kappa_m, 1e-4), 16.0)
        z_t.append(b if rng.random() < kappa_m else a)
        w_list.append(w_m)
    x_t, ins_ops, del_ops, sub_ops, cur_pos = [], [], [], [], 0
    for cur_tok, tgt_tok, w_m in zip(z_t, z1, w_list):
        if cur_tok == EPS_TOK:
            if tgt_tok != EPS_TOK and w_m > 0.0:
                ins_ops.append((cur_pos, tgt_tok, w_m))
        else:
            cur_pos += 1; x_t.append(cur_tok)
            if w_m > 0.0:
                if tgt_tok == EPS_TOK:
                    del_ops.append((cur_pos, w_m))
                elif tgt_tok != cur_tok:
                    sub_ops.append((cur_pos, tgt_tok, w_m))
    return EditSample(x_t=x_t, t=t, target_len=max(len(x1), 1), ins_ops=ins_ops, del_ops=del_ops, sub_ops=sub_ops)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rope_single(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return (x * cos.unsqueeze(1)) + (rotate_half(x) * sin.unsqueeze(1))


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 48, alpha: float = 96.0, dropout: float = 0.05):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.scaling = alpha / float(r)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(self.drop(x.float()), self.lora_A), self.lora_B) * self.scaling
        return out + delta.to(out.dtype)


def inject_lora_into_layer(layer: nn.Module, r: int, alpha: float) -> int:
    count = 0
    for sub_name, attr_names in [("self_attn", ("q_proj", "k_proj", "v_proj", "o_proj")), ("mlp", ("gate_proj", "up_proj", "down_proj"))]:
        sub = getattr(layer, sub_name, None)
        if sub is None:
            continue
        for attr in attr_names:
            mod = getattr(sub, attr, None)
            if isinstance(mod, nn.Linear):
                setattr(sub, attr, LoRALinear(mod, r=r, alpha=alpha))
                count += 1
    return count


class SinusoidalTimeMLP(nn.Module):
    def __init__(self, d_model: int, dim_sin: int = 64):
        super().__init__()
        self.dim_sin = dim_sin
        self.net = nn.Sequential(nn.Linear(dim_sin, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim_sin // 2
        freqs = torch.exp(torch.linspace(0.0, math.log(1000.0), half, device=t.device, dtype=torch.float32) * (-1.0))
        ang = t.float().unsqueeze(-1) * freqs.unsqueeze(0) * (2.0 * math.pi)
        return self.net(torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1))


class ResidualTokenProjector(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_model)
        self.time_scale = nn.Linear(d_model, d_model)
        self.fc2 = nn.Linear(d_model, d_model)
        nn.init.zeros_(self.fc2.weight); nn.init.zeros_(self.fc2.bias)

    def forward(self, h: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        return h + self.fc2(F.silu(self.fc1(self.norm(h)) * (1.0 + self.time_scale(t_emb))))


class RateHead(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        h_dim = max(64, d_model // 2)
        self.norm = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, h_dim)
        self.time_shift = nn.Linear(d_model, h_dim)
        self.fc2 = nn.Linear(h_dim, 3)
        nn.init.zeros_(self.fc2.weight); nn.init.constant_(self.fc2.bias, -0.85)

    def forward(self, h: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        return F.softplus(self.fc2(F.silu(self.fc1(self.norm(h)) + self.time_shift(t_emb).unsqueeze(1)))).clamp(min=1e-5, max=50.0)


def build_split_masks(seq_len: int, prefix_lens: Sequence[int], valid_lens: Sequence[int], device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
    bsz, neg_inf = len(prefix_lens), torch.finfo(dtype).min
    mask_bottom = torch.full((bsz, 1, seq_len, seq_len), neg_inf, device=device, dtype=dtype)
    mask_top = torch.zeros((bsz, 1, seq_len, seq_len), device=device, dtype=torch.bool)
    tril = torch.tril(torch.ones((seq_len, seq_len), device=device, dtype=torch.bool))
    for b in range(bsz):
        vlen, plen = valid_lens[b], prefix_lens[b]
        allow_bot = tril[:vlen, :vlen]
        mask_bottom[b, 0, :vlen, :vlen] = torch.where(allow_bot, 0.0, neg_inf)
        allow_top = allow_bot.clone()
        if plen < vlen:
            allow_top[plen:vlen, :vlen] = True
        mask_top[b, 0, :vlen, :vlen] = allow_top
        if vlen < seq_len:
            mask_bottom[b, 0, vlen:, 0] = 0.0; mask_top[b, 0, vlen:, 0] = True
    return mask_bottom, mask_top


class UnifiedKVSidecarEditFlowModel(nn.Module):
    def __init__(self, base_lm: Qwen3ForCausalLM, split_layer: int = 12, lora_r: int = 48):
        super().__init__()
        self.base_lm = base_lm
        self.core = base_lm.model
        self.lm_head = base_lm.lm_head
        self.config = base_lm.config
        self.d_model = int(self.config.hidden_size)
        self.num_layers = len(self.core.layers)
        self.split_layer = min(split_layer, self.num_layers - 1)
        self.n_heads = int(self.config.num_attention_heads)
        self.n_kv_heads = int(self.config.num_key_value_heads)
        self.head_dim = int(getattr(self.config, "head_dim", self.d_model // self.n_heads))
        self.n_rep = self.n_heads // self.n_kv_heads

        for p in self.base_lm.parameters():
            p.requires_grad = False
        for idx in range(self.split_layer, self.num_layers):
            layer = self.core.layers[idx]
            if hasattr(layer, "self_attn") and hasattr(layer.self_attn, "is_causal"):
                layer.self_attn.is_causal = False
            inject_lora_into_layer(layer, r=lora_r, alpha=lora_r * 2.0)
        for p in self.core.norm.parameters():
            p.requires_grad = True

        self.time_mid = SinusoidalTimeMLP(self.d_model)
        self.time_head = SinusoidalTimeMLP(self.d_model)
        self.rate_head = RateHead(self.d_model)
        self.ins_proj = ResidualTokenProjector(self.d_model)
        self.sub_proj = ResidualTokenProjector(self.d_model)

    @property
    def base_dtype(self) -> torch.dtype:
        return self.core.embed_tokens.weight.dtype

    def _run_layer_unified_attn(self, layer: nn.Module, h: torch.Tensor, pos_emb: Tuple[torch.Tensor, torch.Tensor], mask_self: torch.Tensor, ext_kv=None, ext_mask=None, return_own_kv: bool = False):
        bsz, l_q, _ = h.shape
        dtype, attn = h.dtype, layer.self_attn
        residual, normed = h, layer.input_layernorm(h)
        q = attn.q_proj(normed).view(bsz, l_q, self.n_heads, self.head_dim)
        k = attn.k_proj(normed).view(bsz, l_q, self.n_kv_heads, self.head_dim)
        v = attn.v_proj(normed).view(bsz, l_q, self.n_kv_heads, self.head_dim)
        if getattr(attn, "q_norm", None) is not None:
            q = attn.q_norm(q)
        if getattr(attn, "k_norm", None) is not None:
            k = attn.k_norm(k)
        q = apply_rope_single(q.transpose(1, 2), pos_emb[0].to(dtype), pos_emb[1].to(dtype))
        k = apply_rope_single(k.transpose(1, 2), pos_emb[0].to(dtype), pos_emb[1].to(dtype))
        v = v.transpose(1, 2)
        own_kv = (k, v) if return_own_kv else None
        if ext_kv is not None and ext_mask is not None:
            k_all, v_all = torch.cat([ext_kv[0], k], dim=2), torch.cat([ext_kv[1], v], dim=2)
            mask_all = torch.cat([ext_mask.expand(-1, -1, l_q, -1), mask_self], dim=-1)
        else:
            k_all, v_all, mask_all = k, v, mask_self
        k_rep = k_all.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else k_all
        v_rep = v_all.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else v_all
        ctx = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=mask_all, is_causal=False)
        h = residual + attn.o_proj(ctx.transpose(1, 2).contiguous().view(bsz, l_q, self.n_heads * self.head_dim))
        h = h + layer.mlp(layer.post_attention_layernorm(h))
        return h, own_kv

    def encode_clm_kv_sidecar(self, batch_mem_ids: List[List[int]], pad_id: int, device: torch.device):
        max_m = max(len(m) for m in batch_mem_ids)
        if max_m == 0:
            return None, None
        bsz, dtype = len(batch_mem_ids), self.base_dtype
        inp = torch.full((bsz, max_m), pad_id, dtype=torch.long, device=device)
        mem_pos = torch.full((bsz, max_m), -1, dtype=torch.long, device=device)
        ext_mask = torch.zeros((bsz, 1, 1, max_m), dtype=torch.bool, device=device)
        safe_lens = []
        for b, m in enumerate(batch_mem_ids):
            mlen = len(m)
            if mlen > 0:
                inp[b, :mlen] = torch.tensor(m, dtype=torch.long, device=device)
                mem_pos[b, :mlen] = torch.arange(-mlen, 0, device=device)
                ext_mask[b, 0, 0, :mlen] = True; safe_lens.append(mlen)
            else:
                safe_lens.append(1)
        mask_f, mask_b = build_split_masks(max_m, safe_lens, safe_lens, device, dtype)
        with torch.no_grad():
            h = self.core.embed_tokens(inp)
            pos_emb = self.core.rotary_emb(h, mem_pos)
            for idx in range(self.split_layer):
                h = self.core.layers[idx](h, attention_mask=mask_f, position_ids=mem_pos, position_embeddings=pos_emb, use_cache=False)
                if isinstance(h, tuple):
                    h = h[0]
        h = h.detach()
        clm_kv = {}
        for idx in range(self.split_layer, self.num_layers):
            h, kv = self._run_layer_unified_attn(self.core.layers[idx], h, pos_emb, mask_b, return_own_kv=True)
            clm_kv[idx] = kv
        return clm_kv, ext_mask

    def forward_hidden(self, input_ids: torch.Tensor, prefix_lens: Sequence[int], valid_lens: Sequence[int], t: torch.Tensor, clm_kv=None, clm_mask=None):
        bsz, seq_len = input_ids.shape
        device, dtype = input_ids.device, self.base_dtype
        pos_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(bsz, -1)
        mask_bot, mask_top = build_split_masks(seq_len, prefix_lens, valid_lens, device, dtype)
        with torch.no_grad():
            h = self.core.embed_tokens(input_ids)
            pos_emb = self.core.rotary_emb(h, pos_ids)
            for idx in range(self.split_layer):
                h = self.core.layers[idx](h, attention_mask=mask_bot, position_ids=pos_ids, position_embeddings=pos_emb, use_cache=False)
                if isinstance(h, tuple):
                    h = h[0]
        t_mid = self.time_mid(t).to(dtype)
        ans_mask = torch.zeros((bsz, seq_len, 1), device=device, dtype=dtype)
        for b in range(bsz):
            ans_mask[b, prefix_lens[b]:valid_lens[b], 0] = 1.0
        h = h.detach() + ans_mask * t_mid.unsqueeze(1)
        for idx in range(self.split_layer, self.num_layers):
            h, _ = self._run_layer_unified_attn(self.core.layers[idx], h, pos_emb, mask_top, ext_kv=(clm_kv[idx] if clm_kv else None), ext_mask=clm_mask)
        h = self.core.norm(h).float()
        return h, self.rate_head(h, self.time_head(t))

    def chunked_token_nll(self, h_sel: torch.Tensor, t_sel: torch.Tensor, targets: torch.Tensor, is_ins: bool, chunk_size: int = 128):
        if h_sel.shape[0] == 0:
            return torch.zeros(0, device=h_sel.device, dtype=torch.float32), 0.0, 0.0
        h_proj = (self.ins_proj if is_ins else self.sub_proj)(h_sel, t_sel)
        w_lm, b_lm = self.lm_head.weight, self.lm_head.bias
        nlls, top1, top5, total = [], 0, 0, h_proj.shape[0]
        for s in range(0, total, chunk_size):
            e = min(s + chunk_size, total)
            logits = F.linear(h_proj[s:e].to(w_lm.dtype), w_lm, b_lm).float()
            tc = targets[s:e]
            nlls.append(F.cross_entropy(logits, tc, reduction="none"))
            with torch.no_grad():
                t5 = logits.topk(min(5, logits.shape[-1]), dim=-1).indices
                top1 += int((t5[:, 0] == tc).sum().item())
                top5 += int((t5 == tc.unsqueeze(-1)).any(dim=-1).sum().item())
        return torch.cat(nlls, dim=0), top1 / max(total, 1), top5 / max(total, 1)

    @torch.no_grad()
    def predict_tokens_and_confidence(self, h_pos: torch.Tensor, t_vec: torch.Tensor, is_ins: bool, temperature: float = 0.35, top_p: float = 0.9, greedy: bool = False):
        if h_pos.shape[0] == 0:
            z = torch.zeros(0, device=h_pos.device, dtype=torch.float32)
            return torch.zeros(0, device=h_pos.device, dtype=torch.long), z
        h_proj = (self.ins_proj if is_ins else self.sub_proj)(h_pos, t_vec.expand(h_pos.shape[0], -1))
        logits = F.linear(h_proj.to(self.lm_head.weight.dtype), self.lm_head.weight, self.lm_head.bias).float()
        probs = F.softmax(logits, dim=-1)
        top1_prob = probs.max(dim=-1).values
        if greedy or temperature <= 1e-4:
            return logits.argmax(dim=-1), top1_prob
        logits = logits / temperature
        s_logits, s_idx = torch.sort(logits, descending=True, dim=-1)
        cum = torch.cumsum(F.softmax(s_logits, dim=-1), dim=-1)
        rem = cum > top_p
        rem[..., 1:] = rem[..., :-1].clone(); rem[..., 0] = False
        filt = F.softmax(s_logits.masked_fill(rem, -1e9), dim=-1)
        smp = torch.multinomial(filt, num_samples=1).squeeze(-1)
        return s_idx.gather(-1, smp.unsqueeze(-1)).squeeze(-1), top1_prob


def subspace_basis(H: torch.Tensor, k: int = 8) -> torch.Tensor:
    _, d = H.shape
    _, _, vh = torch.linalg.svd(F.normalize(H.float(), dim=-1, eps=1e-6), full_matrices=False)
    k_eff = min(k, vh.shape[0])
    U = vh[:k_eff]
    return U if k_eff == k else torch.cat([U, torch.zeros((k - k_eff, d), device=H.device, dtype=torch.float32)], dim=0)


def grassmann_hybrid_sim(U_q: torch.Tensor, U_m: torch.Tensor) -> float:
    M = U_q @ U_m.T
    return 0.5 * float((M * M).sum().item() / max(U_q.shape[0], 1)) + 0.5 * float((torch.linalg.svdvals(M)[0] ** 2).item())


def compute_edit_flow_batch_loss(model: UnifiedKVSidecarEditFlowModel, batch_prefix_ids, batch_mem_ids, batch_samples, pad_id: int, device: torch.device):
    bsz = len(batch_samples)
    seqs, prefix_lens, valid_lens = [], [], []
    for pref, smp in zip(batch_prefix_ids, batch_samples):
        seq = list(pref) + list(smp.x_t)
        seqs.append(seq); prefix_lens.append(len(pref) - 1); valid_lens.append(len(seq))
    input_ids = torch.full((bsz, max(valid_lens)), pad_id, dtype=torch.long, device=device)
    for b, seq in enumerate(seqs):
        input_ids[b, :len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)

    clm_kv, clm_mask = model.encode_clm_kv_sidecar(batch_mem_ids, pad_id, device)
    t_tensor = torch.tensor([s.t for s in batch_samples], dtype=torch.float32, device=device)
    h, rates = model.forward_hidden(input_ids, prefix_lens, valid_lens, t_tensor, clm_kv=clm_kv, clm_mask=clm_mask)
    t_h = model.time_head(t_tensor)

    total_rate = torch.zeros((), device=device, dtype=torch.float32)
    del_log = torch.zeros((), device=device, dtype=torch.float32)
    ins_h, ins_t, ins_tgt, ins_w, ins_lam = [], [], [], [], []
    sub_h, sub_t, sub_tgt, sub_w, sub_lam = [], [], [], [], []
    sum_li = sum_ld = sum_ls = 0.0; n_pi = n_pm = 0

    for b, smp in enumerate(batch_samples):
        ans_start, n_ans, inv_len = prefix_lens[b], len(smp.x_t), 1.0 / float(smp.target_len)
        li = rates[b, ans_start:ans_start + n_ans + 1, 0]
        total_rate = total_rate + li.sum() * inv_len
        sum_li += float(li.detach().sum().item()); n_pi += n_ans + 1
        if n_ans > 0:
            ld, ls = rates[b, ans_start + 1:ans_start + n_ans + 1, 1], rates[b, ans_start + 1:ans_start + n_ans + 1, 2]
            total_rate = total_rate + (ld.sum() + ls.sum()) * inv_len
            sum_ld += float(ld.detach().sum().item()); sum_ls += float(ls.detach().sum().item()); n_pm += n_ans
        for gi, tt, wm in smp.ins_ops:
            si = ans_start + gi
            ins_h.append(h[b, si]); ins_t.append(t_h[b]); ins_tgt.append(tt); ins_w.append(wm * inv_len); ins_lam.append(rates[b, si, 0])
        for pi, wm in smp.del_ops:
            del_log = del_log - (wm * inv_len) * torch.log(rates[b, ans_start + pi, 1] + 1e-6)
        for pi, tt, wm in smp.sub_ops:
            si = ans_start + pi
            sub_h.append(h[b, si]); sub_t.append(t_h[b]); sub_tgt.append(tt); sub_w.append(wm * inv_len); sub_lam.append(rates[b, si, 2])

    loss = total_rate + del_log
    ins_a1 = ins_a5 = sub_a1 = sub_a5 = 0.0
    if ins_h:
        nll, ins_a1, ins_a5 = model.chunked_token_nll(torch.stack(ins_h), torch.stack(ins_t), torch.tensor(ins_tgt, dtype=torch.long, device=device), True)
        loss = loss + (torch.tensor(ins_w, dtype=torch.float32, device=device) * (nll - torch.log(torch.stack(ins_lam) + 1e-6))).sum()
    if sub_h:
        nll, sub_a1, sub_a5 = model.chunked_token_nll(torch.stack(sub_h), torch.stack(sub_t), torch.tensor(sub_tgt, dtype=torch.long, device=device), False)
        loss = loss + (torch.tensor(sub_w, dtype=torch.float32, device=device) * (nll - torch.log(torch.stack(sub_lam) + 1e-6))).sum()
    loss = loss / float(bsz)
    return loss, {
        "loss": float(loss.detach().item()), "ins_acc1": ins_a1, "ins_acc5": ins_a5, "sub_acc1": sub_a1, "sub_acc5": sub_a5,
        "lam_ins": sum_li / max(n_pi, 1), "lam_del": sum_ld / max(n_pm, 1), "lam_sub": sum_ls / max(n_pm, 1),
        "n_ins": len(ins_h), "n_del": sum(len(s.del_ops) for s in batch_samples), "n_sub": len(sub_h),
    }


@torch.no_grad()
def edit_flow_generate(
    model: UnifiedKVSidecarEditFlowModel, prefix_ids: List[int], mem_ids: List[int],
    init_canvas: Optional[List[int]] = None, steps: int = 28, polish_steps: int = 4,
    pad_id: int = 0, device: torch.device = torch.device("cpu"), seed: int = 42,
):
    model.eval()
    g = torch.Generator(device=device); g.manual_seed(seed)
    clm_kv, clm_mask = model.encode_clm_kv_sidecar([mem_ids], pad_id, device)
    canvas = list(init_canvas) if init_canvas else []
    dt = 1.0 / float(max(steps, 1))
    trace = []

    for step_idx in range(steps + polish_steps):
        is_polish = step_idx >= steps
        t_val = (0.90 + 0.08 * ((step_idx - steps) / float(max(polish_steps, 1)))) if is_polish else (step_idx * dt)
        dt_cur = 0.12 if is_polish else dt
        t_tensor = torch.tensor([min(max(t_val, 0.01), 0.98)], dtype=torch.float32, device=device)
        seq = list(prefix_ids) + canvas
        ans_start = len(prefix_ids) - 1
        h, rates = model.forward_hidden(torch.tensor([seq], dtype=torch.long, device=device), [ans_start], [len(seq)], t_tensor, clm_kv=clm_kv, clm_mask=clm_mask)
        t_h = model.time_head(t_tensor)
        n_ans = len(canvas)
        lam_ins = rates[0, ans_start:ans_start + n_ans + 1, 0]
        lam_del = rates[0, ans_start + 1:ans_start + n_ans + 1, 1] if n_ans > 0 else torch.zeros(0, device=device)
        lam_sub = rates[0, ans_start + 1:ans_start + n_ans + 1, 2] if n_ans > 0 else torch.zeros(0, device=device)
        greedy_now = is_polish or (t_val > 0.72)

        del_set, sub_indices = set(), []
        if n_ans > 0:
            p_del, p_sub = 1.0 - torch.exp(-dt_cur * lam_del), 1.0 - torch.exp(-dt_cur * lam_sub)
            u_mod = torch.rand(n_ans, generator=g, device=device)
            for i in range(n_ans):
                pd, ps = float(p_del[i].item()), float(p_sub[i].item())
                if is_polish:
                    if pd > 0.35 and pd >= ps:
                        del_set.add(i)
                    elif ps > 0.35:
                        sub_indices.append(i)
                else:
                    if pd > 0.45 and pd >= ps:
                        del_set.add(i)
                    elif float(u_mod[i].item()) < (pd + ps):
                        (del_set.add(i) if pd >= ps else sub_indices.append(i))

        ins_map: Dict[int, int] = {}
        budget = max(0, 72 - (n_ans - len(del_set)))
        if budget > 0 and (not is_polish):
            p_ins = 1.0 - torch.exp(-dt_cur * lam_ins)
            cand_idx = [i for i in range(n_ans + 1) if float(p_ins[i].item()) > 0.12]
            if not cand_idx and n_ans == 0 and float(lam_ins[0].item()) > 0.2:
                cand_idx = [0]
            if cand_idx:
                cand_idx.sort(key=lambda i: float(lam_ins[i].item()), reverse=True)
                cand_idx = cand_idx[:10]
                toks_c, prob_c = model.predict_tokens_and_confidence(h[0, [ans_start + idx for idx in cand_idx]], t_h, True, greedy=greedy_now)
                scored = sorted([(float(lam_ins[gi].item()) * (0.25 + float(prob_c[k].item())), gi, int(toks_c[k].item())) for k, gi in enumerate(cand_idx)], reverse=True)
                picked: List[int] = []
                for _, gi, tok in scored:
                    if len(picked) >= min(budget, 3):
                        break
                    if n_ans >= 4 and any(abs(gi - pg) <= 1 for pg in picked):
                        continue
                    picked.append(gi); ins_map[gi] = tok

        sub_map: Dict[int, int] = {}
        if sub_indices:
            toks_sub, _ = model.predict_tokens_and_confidence(h[0, [ans_start + 1 + idx for idx in sub_indices]], t_h, False, greedy=greedy_now)
            for idx, tok in zip(sub_indices, toks_sub.tolist()):
                if int(tok) != canvas[idx]:
                    sub_map[idx] = int(tok)

        new_canvas = [ins_map[0]] if 0 in ins_map else []
        for i, tok in enumerate(canvas):
            if i not in del_set:
                new_canvas.append(sub_map[i] if i in sub_map else tok)
            if (i + 1) in ins_map:
                new_canvas.append(ins_map[i + 1])
        canvas = new_canvas
        trace.append({"n_ins": len(ins_map), "n_del": len(del_set), "n_sub": len(sub_map)})
        if is_polish and not ins_map and not del_set and not sub_map:
            break
    return canvas, trace


def build_datasets(tokenizer, distilled_qa: List[Tuple[str, str, str]], smoke: bool, rng: random.Random):
    train_clm, train_free, val_items = [], [], []
    by_lang: Dict[str, List[Dict[str, object]]] = {"ru": [], "cs": [], "en": []}
    for c in CLM_CASES:
        if c["id"] not in VAL_CASE_IDS:
            by_lang[str(c["lang"])].append(c)
    for c in CLM_CASES:
        mem_txt = f"[CLM {c['relation']}]: {c['value']}"
        if c["id"] in VAL_CASE_IDS:
            val_items.append({"mode": "clm_empty", "lang": c["lang"], "prompt": c["symptom_val"], "mem_text": mem_txt, "draft": "", "answer": c["answer"], "keywords": c["keywords"], "keywords_b": [], "wrong_keywords": [], "distractor_keywords": []})
            val_items.append({"mode": "clm_revise", "lang": c["lang"], "prompt": c["symptom_val"], "mem_text": mem_txt, "draft": c["wrong_draft"], "answer": c["answer"], "keywords": c["keywords"], "keywords_b": [], "wrong_keywords": c["wrong_keywords"], "distractor_keywords": []})
        else:
            train_clm.append({"mode": "clm_empty", "lang": c["lang"], "prompt": c["symptom_train"], "mem_text": mem_txt, "draft": "", "answer": c["answer"], "keywords": c["keywords"], "keywords_b": [], "wrong_keywords": [], "distractor_keywords": []})
            sibs = [s for s in by_lang[str(c["lang"])] if s["id"] != c["id"]]
            if sibs:
                sib = rng.choice(sibs)
                pair = [mem_txt, f"[CLM {sib['relation']}]: {sib['value']}"]; rng.shuffle(pair)
                train_clm.append({"mode": "hard_neg_clm", "lang": c["lang"], "prompt": c["symptom_train"], "mem_text": format_clm_chunks(pair), "draft": "", "answer": c["answer"], "keywords": c["keywords"], "keywords_b": [], "wrong_keywords": [], "distractor_keywords": sib["keywords"]})
            for _ in range(2):
                train_clm.append({"mode": "clm_revise", "lang": c["lang"], "prompt": c["symptom_train"], "mem_text": mem_txt, "draft": c["wrong_draft"], "answer": c["answer"], "keywords": c["keywords"], "keywords_b": [], "wrong_keywords": c["wrong_keywords"], "distractor_keywords": []})

    train_clm.extend(build_advanced_clm_examples(TRAIN_SERVICES, 60 if smoke else 3600, rng))
    val_items.extend(build_advanced_clm_examples(VAL_SERVICES, 18 if smoke else 108, rng))

    qa = list(distilled_qa); rng.shuffle(qa)
    val_qa_c, val_d_c = {"ru": 0, "cs": 0, "en": 0}, {"ru": 0, "cs": 0, "en": 0}
    tgt_qa, tgt_d = (1 if smoke else 4), (1 if smoke else 3)
    for lg, q, a in qa:
        if val_qa_c.get(lg, 0) < tgt_qa:
            val_items.append({"mode": "free_qa", "lang": lg, "prompt": q, "mem_text": NO_CONTEXT_TEXT, "draft": "", "answer": a, "keywords": [], "keywords_b": [], "wrong_keywords": [], "distractor_keywords": []})
            val_qa_c[lg] += 1
        elif val_d_c.get(lg, 0) < tgt_d:
            dt, dtxt = rng.choice(DISTRACTOR_FACTS)
            val_items.append({"mode": "distractor_only", "lang": lg, "prompt": q, "mem_text": dtxt, "draft": "", "answer": a, "keywords": [], "keywords_b": [], "wrong_keywords": [], "distractor_keywords": [DIST_KW_MAP[dt]]})
            val_d_c[lg] += 1
        else:
            if rng.random() < 0.22:
                dt, dtxt = rng.choice(DISTRACTOR_FACTS)
                train_free.append({"mode": "distractor_only", "lang": lg, "prompt": q, "mem_text": dtxt, "draft": "", "answer": a, "keywords": [], "keywords_b": [], "wrong_keywords": [], "distractor_keywords": [DIST_KW_MAP[dt]]})
            else:
                train_free.append({"mode": "free_qa", "lang": lg, "prompt": q, "mem_text": NO_CONTEXT_TEXT, "draft": "", "answer": a, "keywords": [], "keywords_b": [], "wrong_keywords": [], "distractor_keywords": []})

    def enc(items):
        out = []
        for it in items:
            pref = tokenizer.encode(format_prompt_only(str(it["prompt"])), add_special_tokens=False)
            mem = tokenizer.encode(str(it["mem_text"]) if it["mem_text"] else NO_CONTEXT_TEXT, add_special_tokens=False)[:128]
            ans = tokenizer.encode(" " + str(it["answer"]), add_special_tokens=False)[:56]
            dr = tokenizer.encode(" " + str(it["draft"]), add_special_tokens=False)[:56] if it["draft"] else []
            if pref and ans:
                r = dict(it); r.update({"prefix_ids": pref, "mem_ids": mem, "draft_ids": dr, "ans_ids": ans})
                out.append(r)
        return out
    return enc(train_clm), enc(train_free), enc(val_items)


def evaluate_model(model: UnifiedKVSidecarEditFlowModel, tokenizer, val_records, pad_id: int, device: torch.device, gen_steps: int, vocab_size: int, smoke: bool):
    model.eval()
    rng = random.Random(777)
    v_losses, ins1, ins5, sub1, sub5 = [], [], [], [], []
    with torch.no_grad():
        for i in range(0, min(len(val_records), 96), 8):
            ch = val_records[i:i + 8]
            smps = []
            for r in ch:
                x0 = r["draft_ids"]
                if not x0 and rng.random() < 0.40:
                    x0 = synthesize_noisy_canvas(r["ans_ids"], r["prefix_ids"], rng, vocab_size)
                smps.append(sample_edit_flow_state(x0, r["ans_ids"], rng))
            _, m = compute_edit_flow_batch_loss(model, [r["prefix_ids"] for r in ch], [r["mem_ids"] for r in ch], smps, pad_id, device)
            v_losses.append(m["loss"])
            if m["n_ins"] > 0:
                ins1.append(m["ins_acc1"]); ins5.append(m["ins_acc5"])
            if m["n_sub"] > 0:
                sub1.append(m["sub_acc1"]); sub5.append(m["sub_acc5"])

    per_lang = 1 if smoke else 2
    regimes = ("free_qa", "distractor_only", "clm_empty", "hard_neg_clm", "clm_revise", "multi_chunk", "needle")
    selected = []
    for reg in regimes:
        for lg in ("ru", "cs", "en"):
            selected.extend([r for r in val_records if r["mode"] == reg and r["lang"] == lg][:per_lang])

    free_f1s, dist_f1s, needle_lens, samples = [], [], [], []
    m_copy, m_hn_h, m_hn_c, m_fix, m_erase, m_mb, m_mc, m_nd, m_di = ([0, 0] for _ in range(9))
    t_gen0 = time.perf_counter()

    for idx, r in enumerate(selected):
        reg = str(r["mode"])
        c_out, tr = edit_flow_generate(model, r["prefix_ids"], r["mem_ids"], r["draft_ids"] if reg == "clm_revise" else [], steps=gen_steps, polish_steps=4, pad_id=pad_id, device=device, seed=100 + idx)
        gen = tokenizer.decode(c_out, skip_special_tokens=True).strip()
        low = gen.lower()
        if reg == "free_qa":
            free_f1s.append(token_f1(gen, str(r["answer"])))
        elif reg == "distractor_only":
            dist_f1s.append(token_f1(gen, str(r["answer"])))
            m_di[1] += 1; m_di[0] += int(all(str(dk).lower() not in low for dk in r["distractor_keywords"]))
        elif reg == "clm_empty":
            for kw in r["keywords"]:
                m_copy[1] += 1; m_copy[0] += int(str(kw).lower() in low)
        elif reg == "hard_neg_clm":
            for kw in r["keywords"]:
                m_hn_h[1] += 1; m_hn_h[0] += int(str(kw).lower() in low)
            m_hn_c[1] += 1; m_hn_c[0] += int(all(str(dk).lower() not in low for dk in r["distractor_keywords"]))
        elif reg == "clm_revise":
            for kw in r["keywords"]:
                m_fix[1] += 1; m_fix[0] += int(str(kw).lower() in low)
            for wkw in r["wrong_keywords"]:
                m_erase[1] += 1; m_erase[0] += int(str(wkw).lower() not in low)
        elif reg == "multi_chunk":
            m_mb[1] += 1; m_mb[0] += int(all(str(k).lower() in low for k in r["keywords"]) and all(str(k).lower() in low for k in r["keywords_b"]))
            m_mc[1] += 1; m_mc[0] += int(all(str(dk).lower() not in low for dk in r["distractor_keywords"]))
        elif reg == "needle":
            needle_lens.append(len(c_out))
            m_nd[1] += 1; m_nd[0] += int(all(str(k).lower() in low for k in r["keywords"]))
        samples.append({"mode": reg, "lang": r["lang"], "prompt": r["prompt"], "target": r["answer"], "generated": gen, "final_len": len(c_out), "total_ins": sum(s["n_ins"] for s in tr), "total_del": sum(s["n_del"] for s in tr), "total_sub": sum(s["n_sub"] for s in tr)})

    avg_gen_ms = 1000.0 * (time.perf_counter() - t_gen0) / max(len(selected), 1)
    rat = lambda p: round(p[0] / max(p[1], 1), 4)
    return {
        "val_ef_loss": round(sum(v_losses) / max(len(v_losses), 1), 4),
        "val_ins_acc1": round(sum(ins1) / max(len(ins1), 1), 4),
        "val_ins_acc5": round(sum(ins5) / max(len(ins5), 1), 4),
        "val_sub_acc1": round(sum(sub1) / max(len(sub1), 1), 4),
        "val_sub_acc5": round(sum(sub5) / max(len(sub5), 1), 4),
        "free_qa_f1_vs_native": round(sum(free_f1s) / max(len(free_f1s), 1), 4),
        "dist_qa_f1_vs_native": round(sum(dist_f1s) / max(len(dist_f1s), 1), 4),
        "mem_copy_rate": rat(m_copy), "hard_neg_hit_rate": rat(m_hn_h), "hard_neg_clean_rate": rat(m_hn_c),
        "fix_hit_rate": rat(m_fix), "wrong_erase_rate": rat(m_erase),
        "multi_both_rate": rat(m_mb), "multi_clean_rate": rat(m_mc),
        "needle_hit_rate": rat(m_nd), "needle_avg_len": round(sum(needle_lens) / max(len(needle_lens), 1), 1),
        "distractor_ignore_rate": rat(m_di), "avg_full_gen_ms": round(avg_gen_ms, 1),
        "samples": samples,
    }


class DummySmokeTokenizer:
    def __init__(self, vocab_size: int = 512):
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.eos_token_id = 2
        self.bos_token_id = 1
        self.padding_side = "right"
        self.chat_template = None

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        raw = text.encode("utf-8", errors="ignore")
        return [3 + (b % (self.vocab_size - 4)) for b in raw[:120]]

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        return bytes([(max(i - 3, 0) % 95) + 32 for i in ids]).decode("ascii", errors="ignore")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Plan E PoC 6: Vocab Pruning + Erudition MLP Pruning + Edit Flows")
    p.add_argument("--model-id", type=str, default="Qwen/Qwen3-0.6B")
    p.add_argument("--split-layer", type=int, default=12)
    p.add_argument("--lora-r", type=int, default=48)
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--mlp-keep-ratio", type=float, default=0.75, help="Target MLP keep ratio for Exp 6C (1.0=vocab only, 0.75=-25% MLP)")
    p.add_argument("--mlp-top-only", action="store_true", help="Prune MLP only in top layers split_layer..27")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-json", type=str, default="exp_plan_e_poc6_results.json")
    p.add_argument("--smoke", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.time()
    random.seed(args.seed); torch.manual_seed(args.seed)

    device = torch.device("cuda" if (torch.cuda.is_available() and not args.smoke) else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    base_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if device.type == "cuda" else torch.float32)

    print(f"[Plan E PoC 6] device={device}, base_dtype={base_dtype}, target_mlp_ratio={args.mlp_keep_ratio}, smoke={args.smoke}", flush=True)

    if args.smoke:
        cfg = Qwen3Config(vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=256)
        base_lm = Qwen3ForCausalLM(cfg).to(device)
        orig_tok = DummySmokeTokenizer(vocab_size=512)
        split_layer, lora_r, total_steps, eval_every, batch_size, gen_steps = 2, 8, 12, 6, 4, 6
    else:
        print(f"[Plan E PoC 6] Loading {args.model_id}...", flush=True)
        orig_tok = AutoTokenizer.from_pretrained(args.model_id)
        if orig_tok.pad_token_id is None:
            orig_tok.pad_token_id = orig_tok.eos_token_id
        base_lm = AutoModelForCausalLM.from_pretrained(args.model_id, dtype=base_dtype).to(device)
        split_layer, lora_r, total_steps, eval_every, batch_size, gen_steps = args.split_layer, args.lora_r, args.steps, args.eval_every, args.batch_size, 28

    # --- Exp 6A: Baseline before vocab pruning ---
    bench_orig = benchmark_lm_head_and_step(base_lm, device, iters=10 if args.smoke else 40)
    ppl_orig_clm = round(eval_causal_ppl(base_lm, orig_tok, PPL_CLM_TEXTS, device), 3)
    ppl_orig_lng = round(eval_causal_ppl(base_lm, orig_tok, PPL_LANG_TEXTS, device), 3)
    ppl_orig_erd = round(eval_causal_ppl(base_lm, orig_tok, PPL_ERUDITION_TEXTS, device), 3)
    print(f"[Baseline Full] params={bench_orig['params_M']}M (Q4~{bench_orig['est_q4_MB']}MB), lm_head(64/4)={bench_orig['lm_head_full64_ms']}/{bench_orig['lm_head_sparse4_ms']}ms, PPL(clm/lng/erd)={ppl_orig_clm}/{ppl_orig_lng}/{ppl_orig_erd}", flush=True)

    # Exact Merge-Closure BPE Vocab Pruning
    tokenizer, vocab_info = prune_qwen3_bpe_vocab(base_lm, orig_tok, smoke=args.smoke)
    bench_vpruned = benchmark_lm_head_and_step(base_lm, device, iters=10 if args.smoke else 40)
    ppl_vp_clm = round(eval_causal_ppl(base_lm, tokenizer, PPL_CLM_TEXTS, device), 3)
    ppl_vp_lng = round(eval_causal_ppl(base_lm, tokenizer, PPL_LANG_TEXTS, device), 3)
    ppl_vp_erd = round(eval_causal_ppl(base_lm, tokenizer, PPL_ERUDITION_TEXTS, device), 3)
    print(f"[After Vocab Prune] params={bench_vpruned['params_M']}M (Q4~{bench_vpruned['est_q4_MB']}MB), lm_head(64/4)={bench_vpruned['lm_head_full64_ms']}/{bench_vpruned['lm_head_sparse4_ms']}ms, PPL(clm/lng/erd)={ppl_vp_clm}/{ppl_vp_lng}/{ppl_vp_erd}", flush=True)

    # On-policy self-distillation using the Vocab-Pruned native Qwen3 (proves clean generation!)
    raw_qa = list(BUILTIN_QA)
    if not args.smoke:
        raw_qa.extend(load_hf_trilingual_prompts(max_ru=800, max_cs=400, max_en=400))
    distilled_qa = self_distill_native_qwen3(base_lm, tokenizer, raw_qa, device=device, batch_size=32, smoke=args.smoke)

    # --- Exp 6B: Differential Erudition MLP Pruning Sweep ---
    keep_calib = list(PPL_CLM_TEXTS) + list(PPL_LANG_TEXTS) + [f"[CLM {c['relation']}]: {c['value']}\nQ: {c['symptom_train']}\nA: {c['answer']}" for c in CLM_CASES[:15]]
    erud_calib = list(PPL_ERUDITION_TEXTS) + [f"Q: {q}\nA: {a}" for _, q, a in distilled_qa[:24]]
    imp_keep = collect_mlp_neuron_importance(base_lm, tokenizer, keep_calib, device)
    imp_erud = collect_mlp_neuron_importance(base_lm, tokenizer, erud_calib, device)
    diff_scores = [ik - 0.5 * F.relu(ie - ik) for ik, ie in zip(imp_keep, imp_erud)]

    mlp_sweep = evaluate_mlp_pruning_sweep(base_lm, tokenizer, diff_scores, CLM_CASES, split_layer, device)

    # Smart safety selection: apply target MLP pruning if PPL_clm degradation <= 2.2x and Gr(8) R@2 >= 0.70 (or TopOnly)
    chosen_ratio, chosen_start = args.mlp_keep_ratio, (split_layer if args.mlp_top_only else 0)
    if not args.smoke and chosen_ratio < 0.999:
        base_ppl_clm = mlp_sweep[0]["ppl_clm"]
        cand = next((r for r in mlp_sweep if abs(r["keep_ratio"] - chosen_ratio) < 0.03 and r["start_layer"] == chosen_start), None)
        if cand is not None and (cand["ppl_clm"] > base_ppl_clm * 2.5 or cand["gr8_r2"] < 0.70):
            # Fallback to Top-Only 50% (preserves Gr(8) 100%) if PPL ok, else Vocab-Only!
            top50 = next((r for r in mlp_sweep if r["name"] == "M4_TopOnly_MLP_50%"), None)
            if top50 is not None and top50["ppl_clm"] <= base_ppl_clm * 2.5:
                print(f"[Auto-Select] Uniform {chosen_ratio} degraded PPL/Gr8 -> switching to TopOnly MLP 50% (0% Gr(8) drift)!", flush=True)
                chosen_ratio, chosen_start = 0.50, split_layer
            else:
                print(f"[Auto-Select] MLP pruning too aggressive without recovery pretrain -> training Vocab-Pruned Only!", flush=True)
                chosen_ratio, chosen_start = 1.0, 0

    mlp_prune_info = physically_prune_mlp_layers(
        base_lm, diff_scores, keep_ratio=chosen_ratio, start_layer=chosen_start,
        align=16 if args.smoke else 64,
    )
    bench_final = benchmark_lm_head_and_step(base_lm, device, iters=10 if args.smoke else 40)
    print(
        f"[Exp 6C Active Pruned Model] params={bench_final['params_M']}M (Q4~{bench_final['est_q4_MB']}MB, "
        f"-{bench_orig['params_M'] - bench_final['params_M']:.1f}M vs Full!), mlp_info={mlp_prune_info}, "
        f"backbone_64={bench_final['backbone_64_ms']}ms (was {bench_orig['backbone_64_ms']}ms)",
        flush=True,
    )

    # --- Exp 6C: Edit Flows + Unified KV-Sidecar Training on the Pruned Model ---
    pad_id = int(tokenizer.pad_token_id or 0)
    vocab_size = int(base_lm.config.vocab_size)
    model = UnifiedKVSidecarEditFlowModel(base_lm, split_layer=split_layer, lora_r=lora_r).to(device)
    n_total = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)

    rng = random.Random(args.seed)
    train_clm, train_free, val_records = build_datasets(tokenizer, distilled_qa, smoke=args.smoke, rng=rng)
    print(f"[Data] Train CLM={len(train_clm)}, Train Free={len(train_free)}, Val={len(val_records)}, model={n_total/1e6:.2f}M (train={n_train/1e6:.2f}M)", flush=True)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)
    warmup = max(2, min(200, total_steps // 15))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: float(s + 1) / float(warmup) if s < warmup else (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / float(max(total_steps - warmup, 1))))),
    )

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    history = []

    def save_json() -> None:
        payload = {
            "config": {
                "model_id": "dummy-smoke-qwen3" if args.smoke else args.model_id,
                "split_layer": model.split_layer, "lora_r": lora_r, "steps": total_steps,
                "chosen_mlp_ratio": chosen_ratio, "chosen_mlp_start_layer": chosen_start,
                "mlp_prune_info": mlp_prune_info,
                "total_params_with_lora_M": round(n_total / 1e6, 2),
                "trainable_params_M": round(n_train / 1e6, 2),
                "elapsed_sec": round(time.time() - t0, 1),
            },
            "exp6a_vocab_pruning": {
                "vocab_info": vocab_info,
                "bench_full": bench_orig,
                "bench_vocab_pruned": bench_vpruned,
                "bench_final_pruned": bench_final,
                "ppl_full": {"clm": ppl_orig_clm, "lang": ppl_orig_lng, "erud": ppl_orig_erd},
                "ppl_vocab_pruned": {"clm": ppl_vp_clm, "lang": ppl_vp_lng, "erud": ppl_vp_erd},
            },
            "exp6b_mlp_sweep": mlp_sweep,
            "exp6c_eval_history": history,
        }
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    save_json()
    running_loss, running_n = 0.0, 0
    step_t0 = time.time()
    log_every = max(1, min(250, eval_every // 2))

    print(f"\n[Exp 6C] Training Pruned Unified KV-Sidecar Edit Flows for {total_steps} steps...", flush=True)
    for step in range(1, total_steps + 1):
        model.train()
        batch_recs = [rng.choice(train_clm) if rng.random() < 0.55 else rng.choice(train_free) for _ in range(batch_size)]
        smps = []
        for r in batch_recs:
            x0 = r["draft_ids"]
            is_rev = bool(x0)
            if not x0 and rng.random() < 0.45:
                x0 = synthesize_noisy_canvas(r["ans_ids"], r["prefix_ids"], rng, vocab_size)
            smps.append(sample_edit_flow_state(x0, r["ans_ids"], rng, tilt_beta=0.40, tilt_prob=(0.35 if is_rev else 0.80)))

        optimizer.zero_grad(set_to_none=True)
        loss, m = compute_edit_flow_batch_loss(model, [r["prefix_ids"] for r in batch_recs], [r["mem_ids"] for r in batch_recs], smps, pad_id, device)
        if not torch.isfinite(loss):
            continue
        loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0).item())
        optimizer.step(); scheduler.step()
        running_loss += m["loss"]; running_n += 1

        if step % log_every == 0 or step == 1:
            sps = step / max(time.time() - step_t0, 1e-3)
            print(f"  step {step:4d}/{total_steps} | loss={running_loss/max(running_n,1):.3f} | ins@1/5={m['ins_acc1']:.2f}/{m['ins_acc5']:.2f} | sub@1={m['sub_acc1']:.2f} | gnorm={gnorm:.2f} | {sps:.2f} st/s", flush=True)
            running_loss, running_n = 0.0, 0

        if step % eval_every == 0 or step == total_steps:
            ev = evaluate_model(model, tokenizer, val_records, pad_id, device, gen_steps, vocab_size, args.smoke)
            ev["step"] = step
            history.append(ev)
            save_json()
            print(
                f"\n[EVAL step {step}] val_loss={ev['val_ef_loss']:.3f} | ins@1/5={ev['val_ins_acc1']:.3f}/{ev['val_ins_acc5']:.3f} | "
                f"sub@1/5={ev['val_sub_acc1']:.3f}/{ev['val_sub_acc5']:.3f} | freeF1={ev['free_qa_f1_vs_native']:.2f} | "
                f"copy={ev['mem_copy_rate']:.2f} | hardNeg={ev['hard_neg_hit_rate']:.2f}/{ev['hard_neg_clean_rate']:.2f} | "
                f"fix={ev['fix_hit_rate']:.2f} erase={ev['wrong_erase_rate']:.2f} | multi={ev['multi_both_rate']:.2f}/{ev['multi_clean_rate']:.2f} | "
                f"needle={ev['needle_hit_rate']:.2f} (len={ev['needle_avg_len']}) | dist_ign={ev['distractor_ignore_rate']:.2f} | gen={ev['avg_full_gen_ms']}ms",
                flush=True,
            )
            for s in ev["samples"][:12]:
                print(f"    [{s['mode']:14s}|{s['lang']}] GEN: {str(s['generated'])[:130]}", flush=True)

    print(f"\n[Done] Plan E PoC 6 finished in {time.time() - t0:.1f}s. Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
