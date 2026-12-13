"""Plan E — PoC 8 (§7.3): Closed-Loop CLM Without Oracle.

End-to-end validation of the three open challenges in §7.3 before Kaggle scale-up:
  - Exp 8A: Lightweight Trainable CLM Key Projector on Frozen Layer 12 (0 grads in Qwen3)
      * Compares 3 retrieval heads on strictly UNSEEN entities across RU/CS/EN at bank sizes
        N = 30, 200, 1000, 2000 cards (with hard same-entity & same-attribute negatives):
          1) Zero-Param Centered Gr(8, 1024) baseline (from PoC 5/7)
          2) Dense-ResMLP (1024 -> 256 attention-pooled key, ~0.66M params)
          3) Hybrid Multi-Slot Subspace (256d coarse + K=4x64d slot-subspace fine rerank, ~1.0M params)
      * Also verifies Multi-Chunk Both-in-Top3, Cross-Lingual R@1, NOT-projection algebra,
        indexing latency, query latency, and RAM footprint for 10k cards.
  - Exp 8B: Live Memory Dynamics (One-Shot Write, Deduplication, Versioned Update, Delete)
      * Zero-gradient One-Shot insertion of 40 brand-new unseen facts/skills into a 1,000-card store
      * Duplicate Storm (near-paraphrase dedup vs distinct sibling-fact preservation)
      * Versioned Fact Update (v1 -> v2 supersede: v2 ranks #1, v1 deactivated & never leaks)
      * Fact Deletion (0% ghost hits + sharp drop in top-1 similarity)
  - Exp 8C: Fully Autonomous Closed-Loop Edit Flows (Zero Oracle!)
      * Compact Plan E backbone: Freq-BPE (~38k) + untouched Bottom 0..11 + TopOnly T1 (67%, ~429M)
      * Calibrated 2-Stage Mid-Flight Trigger (calibrated strictly on held-out calibration split):
          Stage 1 (steps 1..2 on `[CLM]: No context.`): projector `sim1` + `ins_entropy` + `clm_attn_mid`
          Adaptive Top-K (1..3 cards) fetched live from the 1,000-card CLMMemoryStore
          Stage 2 (Counterfactual Verification): `Delta clm_attn_top` & `Delta entropy` gate ->
            ACCEPT (continue/revise canvas with CLM) vs ROLLBACK to `[CLM]: No context.`
      * 4-way live benchmark on UNSEEN queries (Single-Fact 1k, Multi-Chunk 1k, Free QA No-Fact,
        and Live One-Shot Write + Versioned v2 Update):
          Always-Off vs Naive Always-On Top-2 vs Plan E Autonomous Closed-Loop vs Oracle CLM.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

EPS_TOK = -1
NO_CONTEXT_TEXT = "[CLM]: No context."

CZECH_DIACRITICS = set("áéíóúůýčďěňřšťžÁÉÍÓÚŮÝČĎĚŇŘŠŤŽ")
EXTRA_TYPOGRAPHY = set("«»—–…„“”’‘•°±×÷≤≥≠≈€£₽№§©®™\u00a0")


# =============================================================================
# 1. Smoke Tokenizer & Balanced Frequency BPE + TopOnly T1 Compression
# =============================================================================

class DummySmokeTokenizer:
    """Fast deterministic byte/word tokenizer for CPU --smoke verification."""

    def __init__(self, vocab_size: int = 512):
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.bos_token_id = 2
        self._w2i: Dict[str, int] = {"<pad>": 0, "<eos>": 1, "<bos>": 2}
        self._i2w: Dict[int, str] = {0: "<pad>", 1: "<eos>", 2: "<bos>"}
        self._next = 3

    def _tok(self, w: str) -> int:
        if w not in self._w2i:
            if self._next < self.vocab_size:
                idx = self._next
                self._next += 1
                self._w2i[w] = idx
                self._i2w[idx] = w
            else:
                idx = 3 + (abs(hash(w)) % max(self.vocab_size - 3, 1))
                self._w2i[w] = idx
                if idx not in self._i2w:
                    self._i2w[idx] = w
        return self._w2i[w]

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        toks = re.findall(r"\[[^\]]+\]|[\w\-/:\.]+|[^\s\w]", text)
        return [self._tok(t) for t in toks] or [3]

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        out = []
        for i in ids:
            if skip_special_tokens and i in (0, 1, 2):
                continue
            out.append(self._i2w.get(int(i), f"t{i}"))
        return " ".join(out)

    def __call__(self, texts: Sequence[str], add_special_tokens: bool = False):
        return {"input_ids": [self.encode(t, add_special_tokens=add_special_tokens) for t in texts]}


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
    if o <= 0x7F or (0x0400 <= o <= 0x04FF):
        return True
    return (ch in CZECH_DIACRITICS) or (ch in EXTRA_TYPOGRAPHY)


def decode_bpe_token_str(tok_str: str, u2b: Dict[str, int]) -> Tuple[Optional[bytes], Optional[str]]:
    if not tok_str:
        return None, None
    try:
        raw = bytes(u2b[ch] for ch in tok_str)
    except KeyError:
        return None, None
    try:
        return raw, raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        return raw, None


def _remap_post_processor(obj, old_to_new: Dict[int, int]):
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


def _resize_tied_embeddings(base_lm: Qwen3ForCausalLM, keep_old_ids: List[int], pad_multiple: int = 64) -> Tuple[int, int]:
    old_v = int(base_lm.config.vocab_size)
    n_keep = len(keep_old_ids)
    new_v = ((n_keep + pad_multiple - 1) // pad_multiple) * pad_multiple

    old_emb = base_lm.model.embed_tokens
    d_model = int(old_emb.weight.shape[1])
    dtype, device = old_emb.weight.dtype, old_emb.weight.device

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


def load_freq_calibration_texts(max_ru: int = 5000, max_cs: int = 3000, max_en: int = 3000) -> Dict[str, List[str]]:
    by_lang: Dict[str, List[str]] = {"ru": [], "cs": [], "en": []}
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
                        txt = " ".join(
                            (row.get(k) or "").strip() for k in ("instruction", "input", "output") if (row.get(k) or "").strip()
                        )
                        if txt:
                            by_lang[lg].append(txt)
                            cnt += 1
                            if cnt >= lim:
                                break
                    if cnt > 0:
                        print(f"[FreqCalib] {lg.upper()}: {cnt} texts from {repo}", flush=True)
                        break
                except Exception as e:
                    print(f"[FreqCalib] {lg.upper()} {repo} skipped: {e}", flush=True)
    except Exception as e:
        print(f"[FreqCalib] datasets unavailable: {e}", flush=True)
    return by_lang


def prune_qwen3_freq_bpe_vocab(
    base_lm: Qwen3ForCausalLM,
    tokenizer,
    freq_texts_by_lang: Dict[str, List[str]],
    domain_texts: Sequence[str],
    target_core_vocab: int = 34000,
    smoke: bool = False,
) -> Tuple[object, Dict[str, object]]:
    if smoke:
        old_v = int(base_lm.config.vocab_size)
        keep_ids = list(range(0, old_v))
        return tokenizer, {"old_vocab": old_v, "new_vocab_padded": old_v, "vocab_reduction_pct": 0.0, "roundtrip_ok": True}

    t0 = time.time()
    b2u = gpt2_bytes_to_unicode()
    u2b = {v: k for k, v in b2u.items()}
    tok_json = json.loads(tokenizer.backend_tokenizer.to_str())
    old_vocab: Dict[str, int] = tok_json["model"]["vocab"]
    id_to_str: Dict[int, str] = {v: k for k, v in old_vocab.items()}
    raw_merges = tok_json["model"]["merges"]
    added_tokens = tok_json.get("added_tokens", [])

    merges_are_str = bool(raw_merges and isinstance(raw_merges[0], str))
    merges_pairs: List[Tuple[str, str]] = []
    pair_by_result: Dict[str, Tuple[str, str]] = {}
    for m in raw_merges:
        a, b = m.split(" ", 1) if isinstance(m, str) else (m[0], m[1])
        merges_pairs.append((a, b))
        res = a + b
        if res not in pair_by_result:
            pair_by_result[res] = (a, b)

    allowed_strs: Set[str] = set()
    mandatory_strs: Set[str] = set()
    for tok_str in old_vocab.keys():
        raw, dec = decode_bpe_token_str(tok_str, u2b)
        if raw is None:
            continue
        if len(raw) == 1:
            allowed_strs.add(tok_str)
            mandatory_strs.add(tok_str)
            continue
        if dec is not None and all(is_allowed_unicode_char(ch) for ch in dec):
            allowed_strs.add(tok_str)
            if len(dec) <= 2:
                mandatory_strs.add(tok_str)

    lang_counters: Dict[str, Counter] = {"ru": Counter(), "cs": Counter(), "en": Counter()}
    for lg, texts in freq_texts_by_lang.items():
        if not texts:
            continue
        for start in range(0, len(texts), 512):
            enc = tokenizer(texts[start:start + 512], add_special_tokens=False)["input_ids"]
            for seq in enc:
                lang_counters[lg].update(seq)

    domain_ids: Set[int] = set()
    for start in range(0, len(domain_texts), 256):
        enc = tokenizer(list(domain_texts[start:start + 256]), add_special_tokens=False)["input_ids"]
        for seq in enc:
            domain_ids.update(seq)
    for tid in domain_ids:
        s = id_to_str.get(tid)
        if s is not None and s in allowed_strs:
            mandatory_strs.add(s)

    totals = {lg: float(max(sum(c.values()), 1)) for lg, c in lang_counters.items()}
    scored: List[Tuple[float, str]] = []
    for s in allowed_strs:
        if s in mandatory_strs:
            continue
        tid = old_vocab[s]
        sc = (
            lang_counters["ru"][tid] / totals["ru"]
            + lang_counters["cs"][tid] / totals["cs"]
            + lang_counters["en"][tid] / totals["en"]
        )
        scored.append((sc, s))
    scored.sort(key=lambda x: (-x[0], old_vocab[x[1]]))

    budget_extra = max(0, target_core_vocab - len(mandatory_strs))
    seed_strs = set(mandatory_strs)
    for _, s in scored[:budget_extra]:
        seed_strs.add(s)

    # Exact Merge-Closure
    closed_strs: Set[str] = set(seed_strs)
    stack = list(seed_strs)
    while stack:
        cur = stack.pop()
        pair = pair_by_result.get(cur)
        if pair is None:
            continue
        for child in pair:
            if child not in closed_strs and child in old_vocab:
                closed_strs.add(child)
                stack.append(child)

    kept_regular_sorted = sorted(closed_strs, key=lambda s: old_vocab[s])
    kept_added_sorted = sorted(added_tokens, key=lambda a: int(a["id"]))

    keep_old_ids: List[int] = []
    old_to_new: Dict[int, int] = {}
    new_vocab: Dict[str, int] = {}
    for new_id, tok_str in enumerate(kept_regular_sorted):
        old_id = old_vocab[tok_str]
        new_vocab[tok_str] = new_id
        old_to_new[old_id] = new_id
        keep_old_ids.append(old_id)

    new_added_tokens = []
    next_id = len(kept_regular_sorted)
    for a in kept_added_sorted:
        old_id = int(a["id"])
        if old_id in old_to_new:
            a2 = dict(a)
            a2["id"] = old_to_new[old_id]
            new_added_tokens.append(a2)
            continue
        a2 = dict(a)
        a2["id"] = next_id
        old_to_new[old_id] = next_id
        keep_old_ids.append(old_id)
        new_added_tokens.append(a2)
        next_id += 1

    new_merges = []
    for a, b in merges_pairs:
        res = a + b
        if a in closed_strs and b in closed_strs and res in closed_strs:
            new_merges.append(f"{a} {b}" if merges_are_str else [a, b])

    tok_json["model"]["vocab"] = new_vocab
    tok_json["model"]["merges"] = new_merges
    tok_json["added_tokens"] = new_added_tokens
    if tok_json.get("post_processor") is not None:
        tok_json["post_processor"] = _remap_post_processor(tok_json["post_processor"], old_to_new)

    new_backend = Tokenizer.from_str(json.dumps(tok_json, ensure_ascii=False))
    new_tok = PreTrainedTokenizerFast(
        tokenizer_object=new_backend,
        bos_token=tokenizer.bos_token,
        eos_token=tokenizer.eos_token,
        pad_token=tokenizer.pad_token or tokenizer.eos_token,
        unk_token=tokenizer.unk_token,
        additional_special_tokens=getattr(tokenizer, "additional_special_tokens", []),
    )
    old_v, new_v = _resize_tied_embeddings(base_lm, keep_old_ids, pad_multiple=64)
    if base_lm.config.eos_token_id in old_to_new:
        base_lm.config.eos_token_id = old_to_new[base_lm.config.eos_token_id]
    if base_lm.config.pad_token_id in old_to_new:
        base_lm.config.pad_token_id = old_to_new[base_lm.config.pad_token_id]
    if base_lm.config.bos_token_id in old_to_new:
        base_lm.config.bos_token_id = old_to_new[base_lm.config.bos_token_id]

    probes = [
        "Проверь конфиг /etc/nginx/nginx.conf на порту 8443 и перезапусти службу.",
        "Zkontroluj nastavení v /etc/caddy/Caddyfile a ověř certifikát TLS.",
        "Update the worker pool timeout to 45s in config.yaml and reload.",
    ]
    rt_ok = all(new_tok.decode(new_tok.encode(p, add_special_tokens=False), skip_special_tokens=False) == p for p in probes)
    stats = {
        "old_vocab": old_v,
        "kept_tokens": len(keep_old_ids),
        "new_vocab_padded": new_v,
        "vocab_reduction_pct": round(100.0 * (1.0 - new_v / float(old_v)), 2),
        "roundtrip_ok": rt_ok,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    print(f"[Freq-BPE] {old_v} -> {new_v} (-{stats['vocab_reduction_pct']}%), roundtrip={rt_ok}", flush=True)
    return new_tok, stats


@torch.no_grad()
def prune_top_only_mlp(
    base_lm: Qwen3ForCausalLM,
    tokenizer,
    split_layer: int,
    keep_ratio: float,
    calib_texts: Sequence[str],
    device: torch.device,
) -> Dict[str, object]:
    """Prune ONLY Top layers (`split_layer..N-1`) MLP neurons; bottom `0..split_layer-1` untouched!"""
    if keep_ratio >= 0.999:
        return {"applied": False, "keep_ratio": 1.0, "new_dff": int(base_lm.config.intermediate_size)}

    num_layers = len(base_lm.model.layers)
    d_ff = int(base_lm.model.layers[split_layer].mlp.gate_proj.out_features)
    new_dff = max(64, int(round((d_ff * keep_ratio) / 64.0)) * 64)
    if new_dff >= d_ff:
        return {"applied": False, "keep_ratio": 1.0, "new_dff": d_ff}

    base_lm.eval()
    scores = {idx: torch.zeros(d_ff, device=device, dtype=torch.float32) for idx in range(split_layer, num_layers)}
    hooks = []

    def make_hook(lidx: int):
        def _hk(mod, inp, out):
            # SwiGLU hidden vector entering down_proj: [B, L, d_ff]
            x = inp[0].detach().float()
            scores[lidx] += x.abs().mean(dim=(0, 1))
        return _hk

    for idx in range(split_layer, num_layers):
        hooks.append(base_lm.model.layers[idx].mlp.down_proj.register_forward_hook(make_hook(idx)))

    for txt in calib_texts[:48]:
        ids = tokenizer.encode(txt, add_special_tokens=False)[:96]
        if not ids:
            continue
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        base_lm(input_ids=inp, use_cache=False)

    for hk in hooks:
        hk.remove()

    for idx in range(split_layer, num_layers):
        mlp = base_lm.model.layers[idx].mlp
        w_norm = mlp.down_proj.weight.detach().float().norm(dim=0)
        imp = scores[idx] * w_norm
        keep = torch.topk(imp, k=new_dff, largest=True).indices.sort().values
        dtype = mlp.gate_proj.weight.dtype

        def _slice_row(lin: nn.Linear) -> nn.Linear:
            nl = nn.Linear(lin.in_features, new_dff, bias=(lin.bias is not None), device=device, dtype=dtype)
            nl.weight.data.copy_(lin.weight.data.index_select(0, keep))
            if lin.bias is not None:
                nl.bias.data.copy_(lin.bias.data.index_select(0, keep))
            return nl

        def _slice_col(lin: nn.Linear) -> nn.Linear:
            nl = nn.Linear(new_dff, lin.out_features, bias=(lin.bias is not None), device=device, dtype=dtype)
            nl.weight.data.copy_(lin.weight.data.index_select(1, keep))
            if lin.bias is not None:
                nl.bias.data.copy_(lin.bias.data)
            return nl

        mlp.gate_proj = _slice_row(mlp.gate_proj)
        mlp.up_proj = _slice_row(mlp.up_proj)
        mlp.down_proj = _slice_col(mlp.down_proj)

    total_params = sum(p.numel() for p in base_lm.parameters())
    print(
        f"[TopOnly MLP Prune] layers {split_layer}..{num_layers-1}: d_ff {d_ff} -> {new_dff} "
        f"(total params={total_params/1e6:.1f}M, bottom 0..{split_layer-1} untouched)",
        flush=True,
    )
    return {
        "applied": True,
        "old_dff": d_ff,
        "new_dff": new_dff,
        "keep_ratio": round(new_dff / float(d_ff), 3),
        "total_params_m": round(total_params / 1e6, 2),
        "est_q4_mb": round(total_params * 0.53 / (1024 * 1024), 1),
    }


# =============================================================================
# 2. Multi-Domain Trilingual CLM Benchmark Generator (STRICT Entity Split!)
# =============================================================================

@dataclass
class CLMCardSpec:
    card_id: str
    entity: str
    domain: str
    attr: str
    lang: str
    card_text: str
    value_kw: List[str]
    queries: List[Tuple[str, str]]  # (query_lang, query_text)
    answer_by_lang: Dict[str, str]
    wrong_draft_by_lang: Dict[str, Tuple[str, List[str]]]  # (wrong_text, wrong_kws)


@dataclass
class MultiChunkSpec:
    case_id: str
    entity: str
    lang: str
    query: str
    card_id_a: str
    card_id_b: str
    kw_a: List[str]
    kw_b: List[str]
    answer: str


# Disjoint pools so TRAIN entities and EVAL/ONESHOT entities NEVER overlap!
TRAIN_SERVICE_PREFIXES = [
    "aurora", "boreal", "cirrus", "delta", "ember", "fjord", "granite", "helios",
    "indigo", "juniper", "kestrel", "lumen", "mistral", "nimbus", "obsidian", "polaris",
    "quartz", "rivet", "solstice", "topaz", "umbra", "vertex", "willow", "zephyr",
    "amber", "basalt", "cobalt", "drift", "flint", "garnet", "harbor", "ivory",
    "jasper", "kelp", "laurel", "marble", "nettle", "onyx", "pebble", "quiver",
    "redwood", "saffron", "thistle", "urchin", "velvet", "walnut", "yarrow", "zircon",
]
TRAIN_SERVICE_ROLES = ["api", "sync", "auth", "mail", "cache", "queue", "ingest", "proxy", "worker", "vault"]

EVAL_SERVICE_NAMES = [
    # Completely unseen technical & personal-assistant entities for 1k/2k eval bank
    "krypton-ledger", "nordic-beacon", "vltava-broker", "morava-dns", "taiga-indexer",
    "sokol-gateway", "baltic-relay", "carpath-scheduler", "elba-telemetry", "steppe-signer",
    "volga-harvester", "orion-transcoder", "brno-scanner", "plzen-exporter", "ostrava-hub",
    "urals-validator", "ladoga-mirror", "baik-archiver", "altai-router", "dnepr-monitor",
    "sumava-fetcher", "krkonose-bridge", "beskydy-collector", "jesenik-parser", "tatra-spooler",
    "nevsky-sentinel", "kazan-dispatch", "samara-balancer", "perm-notifier", "tomsk-crawler",
    "veles-compiler", "perun-watchdog", "svarog-orchestrator", "morana-cleaner", "radegast-vault",
    "bohemia-billing", "silesia-metrics", "hanacka-search", "slavia-push", "praha-cdn",
    "irkutsk-etl", "omsk-replicator", "tula-inspector", "kaluga-mailer", "ryazan-profiler",
    "penza-gateway", "kirov-broker", "kursk-cache", "orel-proxy", "pskov-scheduler",
    "liberec-sync", "olomouc-auth", "zlin-worker", "kladno-queue", "opava-ingest",
    "tabor-monitor", "pisek-backup", "cheb-tunnel", "most-filter", "decin-alert",
    "nord-camera", "home-thermostat", "garage-inverter", "studio-nas", "garden-irrigation",
    "office-printer", "travel-router", "kitchen-hub", "balcony-sensor", "cellar-dehumidifier",
    "bike-tracker", "car-obd-logger", "solar-mppt", "attic-fan", "boiler-controller",
    "aquarium-doser", "doorbell-chime", "mailbox-node", "weather-mast", "ups-rack",
    "project-albatross", "project-cormorant", "project-flamingo", "project-pelican", "project-starling",
    "project-kingfisher", "project-swallow", "project-heron", "project-osprey", "project-sparrow",
    "client-novak", "client-svoboda", "client-dvorak", "client-cerny", "client-prochazka",
    "client-smirnov", "client-volkov", "client-sokolov", "client-morozov", "client-orlov",
]

ONESHOT_ENTITIES = [
    "zenith-core", "cobalt-mesh", "falkon-edge", "labe-stream", "vitkov-agent",
    "karel-backup", "sazava-proxy", "ohre-monitor", "berounka-sync", "dyje-vault",
    "kamchatka-node", "sakhalin-relay", "karelia-dns", "chukotka-etl", "yakut-queue",
    "project-lynx", "project-otter", "project-badger", "project-marten", "project-ferret",
    "smart-sauna", "rooftop-lidar", "workshop-cnc", "greenhouse-mist", "patio-heater",
    "client-benes", "client-kral", "client-vesely", "client-horak", "client-marek",
    "client-petrov", "client-lebedev", "client-kozlov", "client-pavlov", "client-tarasov",
    "drone-gannet", "rover-ibex", "buoy-narwhal", "probe-walrus", "beacon-puffin",
]

ATTR_LIST = ("port", "config", "error_fix", "schedule", "owner_cmd")

# General Free QA (NO CLM fact exists in bank; tests Negative Rejection & Stage-2 Rollback!)
FREE_QA_FALLBACK: List[Tuple[str, str, str]] = [
    ("ru", "Объясни простыми словами, зачем нужен индекс в базе данных.", "Индекс ускоряет поиск строк в таблице, избавляя СУБД от полного сканирования."),
    ("ru", "В чём разница между TCP и UDP?", "TCP гарантирует доставку и порядок пакетов с установлением соединения, а UDP отправляет датаграммы быстрее, но без гарантий."),
    ("ru", "Как посчитать 15 процентов от числа 200?", "15 процентов от 200 равны 30, так как 200 * 0.15 = 30."),
    ("ru", "Почему небо кажется голубым днём?", "Молекулы атмосферы сильнее рассеивают короткие синие волны солнечного света (рэлеевское рассеяние)."),
    ("ru", "Что делает команда git rebase?", "git rebase переносит коммиты текущей ветки поверх другой базовой ветки, создавая линейную историю."),
    ("ru", "Назови три основных состояния вещества.", "Основные состояния вещества — твёрдое, жидкое и газообразное."),
    ("ru", "Зачем использовать виртуальное окружение Python (.venv)?", "Оно изолирует зависимости и версии пакетов проекта от системного Python."),
    ("ru", "Как перевести температуру из Цельсия в Кельвины?", "Нужно прибавить 273.15 к значению в градусах Цельсия."),
    ("cs", "Jaký je rozdíl mezi HTTP a HTTPS?", "HTTPS šifruje komunikaci mezi klientem a serverem pomocí TLS, zatímco HTTP přenáší data v čitelné podobě."),
    ("cs", "Vysvětli jednoduše, co je to rekurze v programování.", "Rekurze je technika, při které funkce volá sama sebe na menším podproblému až do základní podmínky."),
    ("cs", "Kolik je 12 krát 15?", "12 krát 15 je 180."),
    ("cs", "Proč mají letadla zahnuté konce křídel (winglety)?", "Winglety snižují indukovaný odpor a víry na koncích křídel, čímž šetří palivo."),
    ("cs", "K čemu slouží soubor .gitignore?", "Soubor .gitignore určuje soubory a složky, které má Git ignorovat a nesledovat."),
    ("cs", "Jaký je rozdíl mezi RAM a SSD?", "RAM je rychlá dočasná operační paměť, zatímco SSD slouží k trvalému uložení dat i po vypnutí."),
    ("cs", "Co znamená zkratka CPU?", "CPU znamená Central Processing Unit, tedy hlavní procesor počítače."),
    ("cs", "Jak vypočítat obvod čtverce se stranou 7 cm?", "Obvod čtverce je 4 krát 7 cm, tedy 28 cm."),
    ("en", "What is the main difference between a list and a tuple in Python?", "A list is mutable and can be modified in place, whereas a tuple is immutable."),
    ("en", "Briefly explain what DNS does on the internet.", "DNS translates human-readable domain names into IP addresses so computers can route traffic."),
    ("en", "What is 25 percent of 80?", "25 percent of 80 is 20."),
    ("en", "Why is caching used in web applications?", "Caching stores frequent results in fast memory to reduce latency and backend load."),
    ("en", "What does the Linux command chmod +x do?", "It adds execute permission to a file so it can be run as a program or script."),
    ("en", "Name two advantages of using JSON for API payloads.", "JSON is lightweight, human-readable, and natively supported across almost all programming languages."),
    ("en", "What is the difference between a process and a thread?", "Processes have isolated memory spaces, while threads share memory within the same process."),
    ("en", "How many bits are in one byte?", "There are 8 bits in one byte."),
]


def _make_entity_cards(
    entity: str,
    seed_int: int,
    id_prefix: str,
    version: int = 1,
    override_shift: int = 0,
) -> List[CLMCardSpec]:
    """Generate 5 distinct attributes for one entity with rich paraphrased RU/CS/EN queries."""
    rng = random.Random(seed_int + override_shift * 9973)
    slug = entity.replace("-", "_")
    port = 2100 + ((seed_int * 37 + override_shift * 113) % 7400)
    wrong_port = port + 111
    cfg_dirs = ["/etc/srv", "/opt/stack", "/var/lib/ops", "/srv/conf", "/etc/local"]
    cfg_exts = ["toml", "yaml", "conf", "ini", "json"]
    cfg_path = f"{rng.choice(cfg_dirs)}/{slug}_v{version}.{rng.choice(cfg_exts)}"
    wrong_cfg = f"/etc/default/{slug}_old.cfg"

    err_codes = ["E409", "E512", "E703", "E819", "E904", "ERR_LOCK", "ERR_QUOTA", "ERR_PIPE", "ERR_TLS", "ERR_DRIFT"]
    err_code = err_codes[(seed_int + override_shift) % len(err_codes)]
    fix_actions = [
        f"flush /var/tmp/{slug}.wal",
        f"reset token-ring --node {slug}",
        f"rotate /etc/keys/{slug}.pem",
        f"prune journalctl --unit {slug}",
        f"bump max_fds=8192 in {slug}",
        f"clear /run/{slug}.pid",
    ]
    fix_cmd = fix_actions[(seed_int * 3 + override_shift) % len(fix_actions)]
    wrong_fix = f"reboot host {slug}-legacy"

    hh = f"{(seed_int * 5 + override_shift * 3) % 24:02d}"
    mm = f"{((seed_int * 11 + override_shift * 7) % 12) * 5:02d}"
    sched_val = f"{hh}:{mm} UTC"
    wrong_sched = "00:00 UTC"

    maintainers = ["Karel Novak", "Elena Morozova", "Tomas Dvorak", "Dmitry Volkov", "Anna Kucerova", "Marek Svoboda", "Olga Orlova", "Jan Vesely"]
    owner = maintainers[(seed_int + override_shift * 2) % len(maintainers)]
    wrong_owner = "Ivan Petrov"
    reload_cmd = f"opsctl reload {entity} --grace {15 + ((seed_int + override_shift) % 45)}s"
    wrong_cmd = f"systemctl kill -9 {entity}"

    langs = ["ru", "cs", "en"]
    dom = "iot" if any(k in entity for k in ("home-", "garage-", "smart-", "solar-", "kitchen-", "boiler-", "studio-")) else (
        "project" if entity.startswith(("project-", "client-")) else "devops"
    )

    specs: List[CLMCardSpec] = []

    # 1. PORT
    lg0 = langs[seed_int % 3]
    c_port = {
        "ru": f"[CLM|port]: Сервис {entity} слушает TCP порт {port} (v{version}).",
        "cs": f"[CLM|port]: Služba {entity} naslouchá na TCP portu {port} (v{version}).",
        "en": f"[CLM|port]: Service {entity} listens on TCP port {port} (v{version}).",
    }[lg0]
    specs.append(CLMCardSpec(
        card_id=f"{id_prefix}_{entity}_port_v{version}",
        entity=entity, domain=dom, attr="port", lang=lg0, card_text=c_port,
        value_kw=[str(port)],
        queries=[
            ("ru", f"На каком сетевом порту работает {entity}?"),
            ("ru", f"Подскажи TCP порт для подключения к {entity}."),
            ("cs", f"Na jakém portu běží služba {entity}?"),
            ("cs", f"Jaké číslo TCP portu používá {entity}?"),
            ("en", f"Which TCP port does {entity} listen on?"),
            ("en", f"What network port is assigned to {entity}?"),
        ],
        answer_by_lang={
            "ru": f"{entity} слушает TCP порт {port}.",
            "cs": f"{entity} naslouchá na TCP portu {port}.",
            "en": f"{entity} listens on TCP port {port}.",
        },
        wrong_draft_by_lang={
            "ru": (f"{entity} работает на порту {wrong_port}.", [str(wrong_port)]),
            "cs": (f"{entity} běží na portu {wrong_port}.", [str(wrong_port)]),
            "en": (f"{entity} runs on port {wrong_port}.", [str(wrong_port)]),
        },
    ))

    # 2. CONFIG PATH
    lg1 = langs[(seed_int + 1) % 3]
    c_cfg = {
        "ru": f"[CLM|config]: Главный файл настроек {entity} находится по пути {cfg_path} (v{version}).",
        "cs": f"[CLM|config]: Hlavní konfigurační soubor pro {entity} je uložen v {cfg_path} (v{version}).",
        "en": f"[CLM|config]: Primary configuration file for {entity} is located at {cfg_path} (v{version}).",
    }[lg1]
    specs.append(CLMCardSpec(
        card_id=f"{id_prefix}_{entity}_config_v{version}",
        entity=entity, domain=dom, attr="config", lang=lg1, card_text=c_cfg,
        value_kw=[cfg_path],
        queries=[
            ("ru", f"Где лежит файл конфигурации для {entity}?"),
            ("ru", f"Укажи путь к настройкам {entity}."),
            ("cs", f"Kde najdu konfigurační soubor pro {entity}?"),
            ("cs", f"Jaká je cesta ke konfiguraci {entity}?"),
            ("en", f"Where is the config file for {entity} stored?"),
            ("en", f"What is the configuration path of {entity}?"),
        ],
        answer_by_lang={
            "ru": f"Конфигурация {entity} лежит в {cfg_path}.",
            "cs": f"Konfigurace {entity} je v souboru {cfg_path}.",
            "en": f"The config for {entity} is at {cfg_path}.",
        },
        wrong_draft_by_lang={
            "ru": (f"Настройки {entity} лежат в {wrong_cfg}.", [wrong_cfg]),
            "cs": (f"Konfigurace {entity} je v {wrong_cfg}.", [wrong_cfg]),
            "en": (f"Config for {entity} is in {wrong_cfg}.", [wrong_cfg]),
        },
    ))

    # 3. ERROR FIX / PROCEDURAL SKILL
    lg2 = langs[(seed_int + 2) % 3]
    c_fix = {
        "ru": f"[CLM|skill]: При сбое {err_code} в {entity} сразу выполни: {fix_cmd} (v{version}).",
        "cs": f"[CLM|skill]: Při chybě {err_code} u {entity} ihned spusť: {fix_cmd} (v{version}).",
        "en": f"[CLM|skill]: When {entity} fails with {err_code}, immediately run: {fix_cmd} (v{version}).",
    }[lg2]
    specs.append(CLMCardSpec(
        card_id=f"{id_prefix}_{entity}_fix_v{version}",
        entity=entity, domain=dom, attr="error_fix", lang=lg2, card_text=c_fix,
        value_kw=[fix_cmd.split()[0], fix_cmd.split()[-1]],
        queries=[
            ("ru", f"{entity} упал с ошибкой {err_code}, как починить?"),
            ("ru", f"Какая процедура исправления при сбое {err_code} у {entity}?"),
            ("cs", f"Služba {entity} hlásí chybu {err_code}, jak to opravit?"),
            ("cs", f"Co mám udělat při výpadku {err_code} na {entity}?"),
            ("en", f"{entity} crashed with {err_code}, what is the fix procedure?"),
            ("en", f"How do I resolve error {err_code} on {entity}?"),
        ],
        answer_by_lang={
            "ru": f"При ошибке {err_code} для {entity} выполни: {fix_cmd}.",
            "cs": f"Při chybě {err_code} pro {entity} spusť: {fix_cmd}.",
            "en": f"For {err_code} on {entity}, run: {fix_cmd}.",
        },
        wrong_draft_by_lang={
            "ru": (f"При {err_code} сделай {wrong_fix}.", ["legacy"]),
            "cs": (f"Při {err_code} udělej {wrong_fix}.", ["legacy"]),
            "en": (f"On {err_code} do {wrong_fix}.", ["legacy"]),
        },
    ))

    # 4. SCHEDULE
    lg3 = langs[seed_int % 3]
    c_sch = {
        "ru": f"[CLM|schedule]: Плановое обслуживание и бэкап {entity} запускается ежедневно в {sched_val} (v{version}).",
        "cs": f"[CLM|schedule]: Plánovaná záloha a údržba {entity} běží denně v {sched_val} (v{version}).",
        "en": f"[CLM|schedule]: Scheduled backup and maintenance for {entity} runs daily at {sched_val} (v{version}).",
    }[lg3]
    specs.append(CLMCardSpec(
        card_id=f"{id_prefix}_{entity}_sched_v{version}",
        entity=entity, domain=dom, attr="schedule", lang=lg3, card_text=c_sch,
        value_kw=[f"{hh}:{mm}"],
        queries=[
            ("ru", f"В какое время идёт ежедневный бэкап {entity}?"),
            ("ru", f"Когда запланировано обслуживание {entity}?"),
            ("cs", f"V kolik hodin probíhá denní záloha {entity}?"),
            ("cs", f"Kdy se spouští plánovaná údržba {entity}?"),
            ("en", f"What time does the daily backup for {entity} run?"),
            ("en", f"When is scheduled maintenance for {entity}?"),
        ],
        answer_by_lang={
            "ru": f"Обслуживание {entity} запускается в {sched_val}.",
            "cs": f"Údržba {entity} probíhá v {sched_val}.",
            "en": f"Maintenance for {entity} runs at {sched_val}.",
        },
        wrong_draft_by_lang={
            "ru": (f"Бэкап {entity} идёт в {wrong_sched}.", ["00:00"]),
            "cs": (f"Záloha {entity} běží v {wrong_sched}.", ["00:00"]),
            "en": (f"Backup for {entity} runs at {wrong_sched}.", ["00:00"]),
        },
    ))

    # 5. OWNER + RELOAD COMMAND
    lg4 = langs[(seed_int + 1) % 3]
    c_own = {
        "ru": f"[CLM|ops]: Ответственный за {entity} — {owner}; мягкая перезагрузка: `{reload_cmd}` (v{version}).",
        "cs": f"[CLM|ops]: Správce {entity} je {owner}; bezpečný restart: `{reload_cmd}` (v{version}).",
        "en": f"[CLM|ops]: Maintainer of {entity} is {owner}; graceful reload: `{reload_cmd}` (v{version}).",
    }[lg4]
    specs.append(CLMCardSpec(
        card_id=f"{id_prefix}_{entity}_ops_v{version}",
        entity=entity, domain=dom, attr="owner_cmd", lang=lg4, card_text=c_own,
        value_kw=[owner.split()[-1], "opsctl"],
        queries=[
            ("ru", f"Кто отвечает за {entity} и как его мягко перезагрузить?"),
            ("ru", f"Назови ответственного и команду перезагрузки для {entity}."),
            ("cs", f"Kdo spravuje {entity} a jaký je příkaz pro bezpečný restart?"),
            ("cs", f"Kdo je správce {entity} a jak ho restartovat?"),
            ("en", f"Who maintains {entity} and what is the graceful reload command?"),
            ("en", f"Give the owner and reload command for {entity}."),
        ],
        answer_by_lang={
            "ru": f"За {entity} отвечает {owner}, перезагрузка: {reload_cmd}.",
            "cs": f"Správce {entity} je {owner}, restart: {reload_cmd}.",
            "en": f"{owner} maintains {entity}; reload via {reload_cmd}.",
        },
        wrong_draft_by_lang={
            "ru": (f"Отвечает {wrong_owner}, команда {wrong_cmd}.", ["Petrov", "kill"]),
            "cs": (f"Správce je {wrong_owner}, příkaz {wrong_cmd}.", ["Petrov", "kill"]),
            "en": (f"Maintained by {wrong_owner}, run {wrong_cmd}.", ["Petrov", "kill"]),
        },
    ))

    return specs


def build_benchmark_banks(smoke: bool = False) -> Dict[str, object]:
    """Build strictly disjoint Train Bank, 1k/2k Eval Bank, Multi-Chunk cases, and One-Shot Bank."""
    # 1. Train entities: prefix-role combinations
    train_entities: List[str] = []
    for p in TRAIN_SERVICE_PREFIXES:
        for r in TRAIN_SERVICE_ROLES:
            train_entities.append(f"{p}-{r}")
    if smoke:
        train_entities = train_entities[:12]
    else:
        train_entities = train_entities[:240]  # 240 * 5 = 1200 train cards!

    train_cards: List[CLMCardSpec] = []
    for i, ent in enumerate(train_entities):
        train_cards.extend(_make_entity_cards(ent, seed_int=1000 + i * 17, id_prefix="tr"))

    # 2. Eval entities (100% unseen): 100 base + 300 filler unseen entities -> 2,000 cards total!
    eval_core_entities = list(EVAL_SERVICE_NAMES[:8 if smoke else 100])
    extra_filler_entities: List[str] = []
    filler_roots = [
        "kamen", "voda", "les", "hora", "pole", "most", "hrad", "dvur", "zamek", "studna",
        "sever", "jih", "zapad", "vychod", "mrak", "blesk", "vitr", "snih", "led", "rosa",
        "sova", "orel", "vlk", "medved", "jelen", "liska", "bobr", "kapr", "stika", "rak",
    ]
    filler_mods = ["alpha", "beta", "gamma", "sigma", "omega", "prime", "stage", "edge", "core", "lab"]
    for fr in filler_roots:
        for fm in filler_mods:
            extra_filler_entities.append(f"{fr}-{fm}")
    if smoke:
        extra_filler_entities = extra_filler_entities[:8]

    eval_cards_core: List[CLMCardSpec] = []
    for i, ent in enumerate(eval_core_entities):
        eval_cards_core.extend(_make_entity_cards(ent, seed_int=50000 + i * 29, id_prefix="ev"))

    eval_cards_filler: List[CLMCardSpec] = []
    for i, ent in enumerate(extra_filler_entities):
        eval_cards_filler.extend(_make_entity_cards(ent, seed_int=90000 + i * 31, id_prefix="fl"))

    # Eval Bank 1k (500 core + 500 filler = 1,000 cards) & 2k (all 2,000 cards)
    eval_bank_2k = eval_cards_core + eval_cards_filler
    eval_bank_1k = eval_bank_2k[:(40 if smoke else 1000)]

    # Multi-Chunk linked queries on unseen core entities (requires BOTH port AND config cards!)
    eval_by_ent: Dict[str, Dict[str, CLMCardSpec]] = {}
    for c in eval_cards_core:
        eval_by_ent.setdefault(c.entity, {})[c.attr] = c

    multi_cases: List[MultiChunkSpec] = []
    langs = ["ru", "cs", "en"]
    for idx, ent in enumerate(eval_core_entities[:(6 if smoke else 36)]):
        ca = eval_by_ent[ent]["port"]
        cb = eval_by_ent[ent]["config"]
        lg = langs[idx % 3]
        q_txt = {
            "ru": f"Назови TCP порт и путь к файлу конфигурации для {ent}.",
            "cs": f"Uveď TCP port a cestu ke konfiguračnímu souboru pro {ent}.",
            "en": f"Give both the TCP port and the config file path for {ent}.",
        }[lg]
        ans_txt = {
            "ru": f"{ent} слушает порт {ca.value_kw[0]}, конфиг лежит в {cb.value_kw[0]}.",
            "cs": f"{ent} naslouchá na portu {ca.value_kw[0]}, konfigurace je v {cb.value_kw[0]}.",
            "en": f"{ent} listens on port {ca.value_kw[0]} with config at {cb.value_kw[0]}.",
        }[lg]
        multi_cases.append(MultiChunkSpec(
            case_id=f"mc_{ent}", entity=ent, lang=lg, query=q_txt,
            card_id_a=ca.card_id, card_id_b=cb.card_id,
            kw_a=ca.value_kw, kw_b=cb.value_kw, answer=ans_txt,
        ))

    # 3. One-Shot Write + Versioned Update Bank (strictly disjoint from both train and eval!)
    os_ents = list(ONESHOT_ENTITIES[:(6 if smoke else 40)])
    oneshot_v1_cards: List[CLMCardSpec] = []
    oneshot_v2_cards: List[CLMCardSpec] = []
    oneshot_sibling_cards: List[CLMCardSpec] = []
    for i, ent in enumerate(os_ents):
        c_v1_all = _make_entity_cards(ent, seed_int=200000 + i * 43, id_prefix="os", version=1, override_shift=0)
        c_v2_all = _make_entity_cards(ent, seed_int=200000 + i * 43, id_prefix="os", version=2, override_shift=5)
        pick_attr = i % 5
        sib_attr = (i + 1) % 5
        oneshot_v1_cards.append(c_v1_all[pick_attr])
        oneshot_v2_cards.append(c_v2_all[pick_attr])
        oneshot_sibling_cards.append(c_v1_all[sib_attr])

    # Sanity assertion: zero entity overlap!
    s_tr = {c.entity for c in train_cards}
    s_ev = {c.entity for c in eval_bank_2k}
    s_os = {c.entity for c in oneshot_v1_cards}
    assert s_tr.isdisjoint(s_ev), "Entity leak between train and eval!"
    assert s_tr.isdisjoint(s_os) and s_ev.isdisjoint(s_os), "Entity leak with oneshot!"

    print(
        f"[Banks] Train={len(train_cards)} cards ({len(s_tr)} entities) | "
        f"Eval1k={len(eval_bank_1k)} | Eval2k={len(eval_bank_2k)} ({len(s_ev)} unseen entities) | "
        f"MultiChunk={len(multi_cases)} | OneShot={len(oneshot_v1_cards)}",
        flush=True,
    )
    return {
        "train_cards": train_cards,
        "eval_core": eval_cards_core,
        "eval_bank_1k": eval_bank_1k,
        "eval_bank_2k": eval_bank_2k,
        "multi_cases": multi_cases,
        "oneshot_v1": oneshot_v1_cards,
        "oneshot_v2": oneshot_v2_cards,
        "oneshot_siblings": oneshot_sibling_cards,
    }


def make_paraphrase_duplicate(card: CLMCardSpec) -> str:
    """Create a near-duplicate wording of the SAME fact for Exp 8B dedup testing."""
    txt = card.card_text
    replacements = [
        ("слушает TCP порт", "использует сетевой TCP порт"),
        ("naslouchá na TCP portu", "využívá síťový TCP port"),
        ("listens on TCP port", "uses network TCP port"),
        ("Главный файл настроек", "Основной конфигурационный файл"),
        ("Hlavní konfigurační soubor", "Primární konfigurační soubor"),
        ("Primary configuration file", "Main config file"),
        ("сразу выполни:", "немедленно запусти:"),
        ("ihned spusť:", "okamžitě proveď:"),
        ("immediately run:", "execute right away:"),
        ("запускается ежедневно", "выполняется каждый день"),
        ("běží denně", "probíhá každý den"),
        ("runs daily", "executes every day"),
        ("мягкая перезагрузка:", "безопасный рестарт:"),
        ("bezpečný restart:", "šetrný restart:"),
        ("graceful reload:", "safe reload:"),
    ]
    for a, b in replacements:
        if a in txt:
            return txt.replace(a, b)
    return txt + " (verified)"


# =============================================================================
# 3. Unified KV-Sidecar Edit Flows Model (Split-Backbone Qwen3)
# =============================================================================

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
        self.r = r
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
    for sub_name, attr_names in [
        ("self_attn", ("q_proj", "k_proj", "v_proj", "o_proj")),
        ("mlp", ("gate_proj", "up_proj", "down_proj")),
    ]:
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
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim_sin // 2
        freqs = torch.exp(torch.linspace(0.0, math.log(1000.0), half, device=t.device, dtype=torch.float32) * (-1.0))
        ang = t.float().unsqueeze(-1) * freqs.unsqueeze(0) * (2.0 * math.pi)
        return self.net(torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1))


class ResidualTokenProjector(nn.Module):
    def __init__(self, d_model: int, hidden_mult: float = 1.0):
        super().__init__()
        h_dim = max(64, int(d_model * hidden_mult))
        self.norm = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, h_dim)
        self.time_scale = nn.Linear(d_model, h_dim)
        self.fc2 = nn.Linear(h_dim, d_model)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, h: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        x = F.silu(self.fc1(self.norm(h)) * (1.0 + self.time_scale(t_emb)))
        return h + self.fc2(x)


class RateHead(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        h_dim = max(64, d_model // 2)
        self.norm = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, h_dim)
        self.time_shift = nn.Linear(d_model, h_dim)
        self.fc2 = nn.Linear(h_dim, 3)
        nn.init.zeros_(self.fc2.weight)
        nn.init.constant_(self.fc2.bias, -0.85)

    def forward(self, h: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        x = F.silu(self.fc1(self.norm(h)) + self.time_shift(t_emb).unsqueeze(1))
        return F.softplus(self.fc2(x)).clamp(min=1e-5, max=50.0)


def build_split_masks(
    seq_len: int, prefix_lens: Sequence[int], valid_lens: Sequence[int], device: torch.device, dtype: torch.dtype
) -> Tuple[torch.Tensor, torch.Tensor]:
    bsz = len(prefix_lens)
    neg_inf = torch.finfo(dtype).min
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
            mask_bottom[b, 0, vlen:, 0] = 0.0
            mask_top[b, 0, vlen:, 0] = True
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

        n_lora = 0
        for idx in range(self.split_layer, self.num_layers):
            layer = self.core.layers[idx]
            if hasattr(layer, "self_attn") and hasattr(layer.self_attn, "is_causal"):
                layer.self_attn.is_causal = False
            n_lora += inject_lora_into_layer(layer, r=lora_r, alpha=lora_r * 2.0)
            # Unfreeze top layer norms for fast residual-scale recalibration after TopOnly MLP pruning
            for p in layer.input_layernorm.parameters():
                p.requires_grad = True
            for p in layer.post_attention_layernorm.parameters():
                p.requires_grad = True

        for p in self.core.norm.parameters():
            p.requires_grad = True

        self.time_mid = SinusoidalTimeMLP(self.d_model)
        self.time_head = SinusoidalTimeMLP(self.d_model)
        self.rate_head = RateHead(self.d_model)
        self.ins_proj = ResidualTokenProjector(self.d_model, hidden_mult=1.0)
        self.sub_proj = ResidualTokenProjector(self.d_model, hidden_mult=1.0)
        self.n_lora_modules = n_lora

    @property
    def base_dtype(self) -> torch.dtype:
        return self.core.embed_tokens.weight.dtype

    def _run_layer_unified_attn(
        self,
        layer: nn.Module,
        h: torch.Tensor,
        pos_emb: Tuple[torch.Tensor, torch.Tensor],
        mask_self: torch.Tensor,
        ext_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        ext_mask: Optional[torch.Tensor] = None,
        return_own_kv: bool = False,
        return_clm_attn_mass: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]], Optional[torch.Tensor]]:
        bsz, l_q, _ = h.shape
        dtype = h.dtype
        attn = layer.self_attn

        residual = h
        normed = layer.input_layernorm(h)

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
        m_clm = 0

        if ext_kv is not None and ext_mask is not None:
            m_clm = ext_kv[0].shape[2]
            k_all = torch.cat([ext_kv[0], k], dim=2)
            v_all = torch.cat([ext_kv[1], v], dim=2)
            mask_all = torch.cat([ext_mask.expand(-1, -1, l_q, -1), mask_self], dim=-1)
        else:
            k_all, v_all, mask_all = k, v, mask_self

        if self.n_rep > 1:
            k_rep = k_all.repeat_interleave(self.n_rep, dim=1)
            v_rep = v_all.repeat_interleave(self.n_rep, dim=1)
        else:
            k_rep, v_rep = k_all, v_all

        clm_mass_out: Optional[torch.Tensor] = None
        if return_clm_attn_mass and m_clm > 0:
            scores = torch.matmul(q.float(), k_rep.float().transpose(-2, -1)) / math.sqrt(float(self.head_dim))
            scores = scores.masked_fill(~mask_all, float("-inf"))
            attn_w = F.softmax(scores, dim=-1)
            clm_mass_out = attn_w[..., :m_clm].sum(dim=-1).mean(dim=1)
            ctx = torch.matmul(attn_w.to(v_rep.dtype), v_rep)
        else:
            ctx = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=mask_all, is_causal=False)

        ctx = ctx.transpose(1, 2).contiguous().view(bsz, l_q, self.n_heads * self.head_dim)
        h = residual + attn.o_proj(ctx)

        residual = h
        h = residual + layer.mlp(layer.post_attention_layernorm(h))
        return h, own_kv, clm_mass_out

    @torch.no_grad()
    def encode_bottom_latents(self, input_ids: torch.Tensor, valid_lens: Sequence[int]) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        device, dtype = input_ids.device, self.base_dtype
        h = self.core.embed_tokens(input_ids)
        pos_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(bsz, -1)
        pos_emb = self.core.rotary_emb(h, pos_ids)
        mask_bot, _ = build_split_masks(seq_len, valid_lens, valid_lens, device, dtype)

        for idx in range(self.split_layer):
            h = self.core.layers[idx](
                h, attention_mask=mask_bot, position_ids=pos_ids, position_embeddings=pos_emb, use_cache=False
            )
            if isinstance(h, tuple):
                h = h[0]
        return h.float()

    @torch.no_grad()
    def encode_texts_bottom_batch(
        self, texts: Sequence[str], tokenizer, pad_id: int, device: torch.device, max_len: int = 64, batch_size: int = 64
    ) -> List[torch.Tensor]:
        """Fast batched extraction of frozen Layer 12 hidden states [L_i, D] (stored as fp16 on CPU/GPU)."""
        out: List[torch.Tensor] = []
        for start in range(0, len(texts), batch_size):
            chunk = texts[start:start + batch_size]
            id_lists = [tokenizer.encode(t, add_special_tokens=False)[:max_len] or [pad_id] for t in chunk]
            vlens = [len(x) for x in id_lists]
            ml = max(vlens)
            inp = torch.full((len(id_lists), ml), pad_id, dtype=torch.long, device=device)
            for b, seq in enumerate(id_lists):
                inp[b, :len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
            h_mid = self.encode_bottom_latents(inp, vlens)
            for b, vl in enumerate(vlens):
                out.append(h_mid[b, :vl].half().cpu())
        return out

    def encode_clm_kv_sidecar(
        self,
        batch_mem_ids: List[List[int]],
        pad_id: int,
        device: torch.device,
    ) -> Tuple[Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]], Optional[torch.Tensor]]:
        mem_lens = [len(m) for m in batch_mem_ids]
        max_m = max(mem_lens)
        if max_m == 0:
            return None, None

        bsz = len(batch_mem_ids)
        dtype = self.base_dtype
        inp = torch.full((bsz, max_m), pad_id, dtype=torch.long, device=device)
        mem_pos = torch.full((bsz, max_m), -1, dtype=torch.long, device=device)
        safe_lens: List[int] = []
        ext_mask = torch.zeros((bsz, 1, 1, max_m), dtype=torch.bool, device=device)

        for b, m in enumerate(batch_mem_ids):
            mlen = len(m)
            if mlen > 0:
                inp[b, :mlen] = torch.tensor(m, dtype=torch.long, device=device)
                mem_pos[b, :mlen] = torch.arange(-mlen, 0, device=device)
                ext_mask[b, 0, 0, :mlen] = True
                safe_lens.append(mlen)
            else:
                safe_lens.append(1)

        mask_causal_float, mask_causal_bool = build_split_masks(max_m, safe_lens, safe_lens, device, dtype)
        with torch.no_grad():
            h = self.core.embed_tokens(inp)
            pos_emb = self.core.rotary_emb(h, mem_pos)
            for idx in range(self.split_layer):
                h = self.core.layers[idx](
                    h, attention_mask=mask_causal_float, position_ids=mem_pos, position_embeddings=pos_emb, use_cache=False
                )
                if isinstance(h, tuple):
                    h = h[0]

        h = h.detach()
        clm_kv: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        for idx in range(self.split_layer, self.num_layers):
            h, kv, _ = self._run_layer_unified_attn(
                self.core.layers[idx], h, pos_emb=pos_emb, mask_self=mask_causal_bool, return_own_kv=True
            )
            clm_kv[idx] = kv
        return clm_kv, ext_mask

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        prefix_lens: Sequence[int],
        valid_lens: Sequence[int],
        t: torch.Tensor,
        clm_kv: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None,
        clm_mask: Optional[torch.Tensor] = None,
        return_mid: bool = False,
        return_clm_attn: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[Dict[int, torch.Tensor]]]:
        bsz, seq_len = input_ids.shape
        device, dtype = input_ids.device, self.base_dtype

        pos_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(bsz, -1)
        mask_bot, mask_top = build_split_masks(seq_len, prefix_lens, valid_lens, device, dtype)

        with torch.no_grad():
            h = self.core.embed_tokens(input_ids)
            pos_emb = self.core.rotary_emb(h, pos_ids)
            for idx in range(self.split_layer):
                h = self.core.layers[idx](
                    h, attention_mask=mask_bot, position_ids=pos_ids, position_embeddings=pos_emb, use_cache=False
                )
                if isinstance(h, tuple):
                    h = h[0]

        h_mid_out = h.detach().float() if return_mid else None

        t_mid = self.time_mid(t).to(dtype)
        ans_mask = torch.zeros((bsz, seq_len, 1), device=device, dtype=dtype)
        for b in range(bsz):
            ans_mask[b, prefix_lens[b]:valid_lens[b], 0] = 1.0
        h = h.detach() + ans_mask * t_mid.unsqueeze(1)

        clm_attn_by_layer: Optional[Dict[int, torch.Tensor]] = {} if return_clm_attn else None
        for idx in range(self.split_layer, self.num_layers):
            ext_kv = clm_kv[idx] if (clm_kv is not None) else None
            h, _, cmass = self._run_layer_unified_attn(
                self.core.layers[idx], h, pos_emb=pos_emb, mask_self=mask_top,
                ext_kv=ext_kv, ext_mask=clm_mask, return_own_kv=False,
                return_clm_attn_mass=return_clm_attn,
            )
            if return_clm_attn and cmass is not None:
                clm_attn_by_layer[idx] = cmass

        h = self.core.norm(h).float()
        t_h = self.time_head(t)
        rates = self.rate_head(h, t_h)
        return h, rates, h_mid_out, clm_attn_by_layer

    def chunked_token_nll(
        self, h_sel: torch.Tensor, t_sel: torch.Tensor, targets: torch.Tensor, is_ins: bool, chunk_size: int = 128
    ) -> Tuple[torch.Tensor, float, float]:
        if h_sel.shape[0] == 0:
            return torch.zeros(0, device=h_sel.device, dtype=torch.float32), 0.0, 0.0
        proj = self.ins_proj if is_ins else self.sub_proj
        h_proj = proj(h_sel, t_sel)
        w_lm, b_lm = self.lm_head.weight, self.lm_head.bias
        nlls, top1_hits, top5_hits, total = [], 0, 0, h_proj.shape[0]
        for start in range(0, total, chunk_size):
            end = min(start + chunk_size, total)
            logits = F.linear(h_proj[start:end].to(w_lm.dtype), w_lm, b_lm).float()
            tc = targets[start:end]
            nlls.append(F.cross_entropy(logits, tc, reduction="none"))
            with torch.no_grad():
                top5 = logits.topk(min(5, logits.shape[-1]), dim=-1).indices
                top1_hits += int((top5[:, 0] == tc).sum().item())
                top5_hits += int((top5 == tc.unsqueeze(-1)).any(dim=-1).sum().item())
        return torch.cat(nlls, dim=0), top1_hits / max(total, 1), top5_hits / max(total, 1)

    @torch.no_grad()
    def predict_tokens_and_confidence(
        self, h_pos: torch.Tensor, t_vec: torch.Tensor, is_ins: bool,
        temperature: float = 0.35, top_p: float = 0.9, greedy: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if h_pos.shape[0] == 0:
            z = torch.zeros(0, device=h_pos.device, dtype=torch.float32)
            return torch.zeros(0, device=h_pos.device, dtype=torch.long), z, z, z
        proj = self.ins_proj if is_ins else self.sub_proj
        h_proj = proj(h_pos, t_vec.expand(h_pos.shape[0], -1))
        logits = F.linear(h_proj.to(self.lm_head.weight.dtype), self.lm_head.weight, self.lm_head.bias).float()
        probs_raw = F.softmax(logits, dim=-1)
        top2 = probs_raw.topk(min(2, probs_raw.shape[-1]), dim=-1).values
        top1_prob = top2[:, 0]
        margin = top2[:, 0] - (top2[:, 1] if top2.shape[-1] > 1 else 0.0)
        entropy = -(probs_raw * torch.log(probs_raw.clamp_min(1e-9))).sum(dim=-1)
        if greedy or temperature <= 1e-4:
            return logits.argmax(dim=-1), entropy, top1_prob, margin
        logits = logits / temperature
        sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
        cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        remove = cum_probs > top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        filtered = F.softmax(sorted_logits.masked_fill(remove, -1e9), dim=-1)
        sampled = torch.multinomial(filtered, num_samples=1).squeeze(-1)
        return sorted_idx.gather(-1, sampled.unsqueeze(-1)).squeeze(-1), entropy, top1_prob, margin


# =============================================================================
# 4. Exp 8A: Lightweight Trainable CLM Key Projectors on Frozen Layer 12
# =============================================================================

def pad_latent_batch(lat_list: Sequence[torch.Tensor], device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pad variable-length [L_i, D] layer-12 latents to ([B, L_max, D], [B, L_max] bool mask)."""
    bsz = len(lat_list)
    d_model = lat_list[0].shape[-1]
    l_max = max(x.shape[0] for x in lat_list)
    out = torch.zeros((bsz, l_max, d_model), dtype=torch.float32, device=device)
    mask = torch.zeros((bsz, l_max), dtype=torch.bool, device=device)
    for b, x in enumerate(lat_list):
        l = x.shape[0]
        out[b, :l] = x.to(device=device, dtype=torch.float32)
        mask[b, :l] = True
    return out, mask


class DenseAttnKeyProjector(nn.Module):
    """Variant A: Lightweight Asymmetric Dense Attention-Pooled Projector (1024 -> 256d, ~0.7M params)."""

    def __init__(self, d_in: int = 1024, d_hid: int = 384, d_out: int = 256):
        super().__init__()
        self.d_out = d_out
        self.norm = nn.LayerNorm(d_in)
        self.stem = nn.Sequential(nn.Linear(d_in, d_hid), nn.SiLU(), nn.Dropout(0.1))
        self.q_proj = nn.Linear(d_hid, d_out)
        self.k_proj = nn.Linear(d_hid, d_out)
        self.q_attn = nn.Linear(d_hid, 1)
        self.k_attn = nn.Linear(d_hid, 1)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(20.0)))

    def _pool(self, h: torch.Tensor, mask: torch.Tensor, is_query: bool) -> torch.Tensor:
        z = self.stem(self.norm(h))  # [B, L, d_hid]
        w_logits = (self.q_attn(z) if is_query else self.k_attn(z)).squeeze(-1)  # [B, L]
        w_logits = w_logits.masked_fill(~mask, -1e9)
        w = F.softmax(w_logits, dim=-1).unsqueeze(-1)  # [B, L, 1]
        pooled = (z * w).sum(dim=1)  # [B, d_hid]
        vec = self.q_proj(pooled) if is_query else self.k_proj(pooled)
        return F.normalize(vec, dim=-1, eps=1e-6)

    def encode_query(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self._pool(h, mask, is_query=True)

    def encode_key(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self._pool(h, mask, is_query=False)

    def score_matrix(self, q_rep: torch.Tensor, k_rep: torch.Tensor) -> torch.Tensor:
        return q_rep @ k_rep.T


class HybridSlotSubspaceProjector(nn.Module):
    """Variant B: Coarse 256d Dense + Fine K=4x64d Multi-Slot Subspace (ColBERT-lite/Gr(4,64), ~1.0M params).

    Fixed-size per-card footprint: 256 + 4*64 = 512 floats (1 KB in fp16 -> 10 MB for 10,000 cards!).
    Captures multi-aspect matching (entity name + attribute/symptom + language-invariant intent).
    """

    def __init__(self, d_in: int = 1024, d_hid: int = 384, d_dense: int = 256, n_slots: int = 4, d_slot: int = 64):
        super().__init__()
        self.d_dense = d_dense
        self.n_slots = n_slots
        self.d_slot = d_slot

        self.norm = nn.LayerNorm(d_in)
        self.stem = nn.Sequential(nn.Linear(d_in, d_hid), nn.SiLU(), nn.Dropout(0.1))

        # Global dense head (for instant Top-32 coarse retrieval)
        self.q_dense = nn.Linear(d_hid, d_dense)
        self.k_dense = nn.Linear(d_hid, d_dense)
        self.q_gate = nn.Linear(d_hid, 1)
        self.k_gate = nn.Linear(d_hid, 1)

        # Multi-slot attention pooling (K=4 semantic slots -> [B, K, d_slot], ColBERT-lite MaxSim!)
        self.q_slot_attn = nn.Linear(d_hid, n_slots)
        self.k_slot_attn = nn.Linear(d_hid, n_slots)
        self.q_slot_proj = nn.Linear(d_hid, d_slot)
        self.k_slot_proj = nn.Linear(d_hid, d_slot)
        self.alpha_slot = nn.Parameter(torch.tensor(0.5))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(20.0)))

    def _encode(self, h: torch.Tensor, mask: torch.Tensor, is_query: bool) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.stem(self.norm(h))  # [B, L, d_hid]
        g_logits = (self.q_gate(z) if is_query else self.k_gate(z)).squeeze(-1).masked_fill(~mask, -1e9)
        g_w = F.softmax(g_logits, dim=-1).unsqueeze(-1)
        dense = F.normalize(
            (self.q_dense if is_query else self.k_dense)((z * g_w).sum(dim=1)), dim=-1, eps=1e-6
        )

        # Slot pooling: [B, L, K] -> softmax over L -> [B, K, d_hid]
        s_logits = (self.q_slot_attn(z) if is_query else self.k_slot_attn(z))
        s_logits = s_logits.masked_fill(~mask.unsqueeze(-1), -1e9)
        s_w = F.softmax(s_logits, dim=1)  # [B, L, K]
        slot_h = torch.einsum("blk,bld->bkd", s_w, z)  # [B, K, d_hid]
        slots = F.normalize(
            (self.q_slot_proj if is_query else self.k_slot_proj)(slot_h), dim=-1, eps=1e-6
        )  # [B, K, d_slot]
        return dense, slots

    def encode_query(self, h: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self._encode(h, mask, is_query=True)

    def encode_key(self, h: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self._encode(h, mask, is_query=False)

    def slot_ortho_loss(self, slots: torch.Tensor) -> torch.Tensor:
        """Encourage the K slots to cover distinct orthogonal aspects (Grassmannian diversity)."""
        gram = torch.bmm(slots, slots.transpose(1, 2))  # [B, K, K]
        eye = torch.eye(self.n_slots, device=slots.device).unsqueeze(0)
        return ((gram - eye) ** 2).mean()

    def score_matrix(
        self,
        q_rep: Tuple[torch.Tensor, torch.Tensor],
        k_rep: Tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        q_d, q_s = q_rep
        k_d, k_s = k_rep
        s_dense = q_d @ k_d.T  # [Bq, Bk]
        # Symmetric MaxSim over K slots (ColBERT-lite): [Bq, Bk, Kq, Kk]
        sim_all = torch.einsum("qkd,njd->qnkj", q_s, k_s)
        s_q2k = sim_all.max(dim=-1).values.mean(dim=-1)  # [Bq, Bk]
        s_k2q = sim_all.max(dim=-2).values.mean(dim=-1)  # [Bq, Bk]
        s_slot = 0.5 * (s_q2k + s_k2q)
        w = torch.sigmoid(self.alpha_slot)
        return (1.0 - w) * s_dense + w * s_slot


class ColBERTLiteHybridProjector(nn.Module):
    """Variant C: Coarse 256d Dense + Fine Token-Level ColBERT-lite MaxSim (d=64, ~0.85M params).

    Preserves exact unseen entity token geometry via token-level late interaction (weighted MaxSim)
    while using the 256d dense head for instant Top-48 coarse filtering over 1k-10k cards.
    """

    def __init__(self, d_in: int = 1024, d_hid: int = 384, d_dense: int = 256, d_tok: int = 64):
        super().__init__()
        self.d_dense = d_dense
        self.d_tok = d_tok
        self.norm = nn.LayerNorm(d_in)
        self.stem = nn.Sequential(nn.Linear(d_in, d_hid), nn.SiLU(), nn.Dropout(0.1))

        # Coarse 256d head
        self.q_dense = nn.Linear(d_hid, d_dense)
        self.k_dense = nn.Linear(d_hid, d_dense)
        self.q_gate = nn.Linear(d_hid, 1)
        self.k_gate = nn.Linear(d_hid, 1)

        # Fine token-level ColBERT-lite projection (direct linear from normed d_in + nonlinear residual -> keeps unseen tokens crisp!)
        self.tok_lin_q = nn.Linear(d_in, d_tok, bias=False)
        self.tok_lin_k = nn.Linear(d_in, d_tok, bias=False)
        self.tok_res_q = nn.Linear(d_hid, d_tok)
        self.tok_res_k = nn.Linear(d_hid, d_tok)
        self.tok_imp_q = nn.Linear(d_hid, 1)
        self.alpha_fine = nn.Parameter(torch.tensor(0.6))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(20.0)))

    def _encode(self, h: torch.Tensor, mask: torch.Tensor, is_query: bool) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        hn = self.norm(h)
        z = self.stem(hn)
        g_logits = (self.q_gate(z) if is_query else self.k_gate(z)).squeeze(-1).masked_fill(~mask, -1e9)
        g_w = F.softmax(g_logits, dim=-1).unsqueeze(-1)
        dense = F.normalize((self.q_dense if is_query else self.k_dense)((z * g_w).sum(dim=1)), dim=-1, eps=1e-6)

        t_vec = (self.tok_lin_q(hn) + self.tok_res_q(z)) if is_query else (self.tok_lin_k(hn) + self.tok_res_k(z))
        t_vec = F.normalize(t_vec, dim=-1, eps=1e-6)  # [B, L, d_tok]
        if is_query:
            imp_logits = self.tok_imp_q(z).squeeze(-1).masked_fill(~mask, -1e9)
            imp_w = F.softmax(imp_logits, dim=-1)  # [B, L]
        else:
            imp_w = mask.float() / mask.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
        return dense, t_vec, mask, imp_w

    def encode_query(self, h: torch.Tensor, mask: torch.Tensor):
        return self._encode(h, mask, is_query=True)

    def encode_key(self, h: torch.Tensor, mask: torch.Tensor):
        return self._encode(h, mask, is_query=False)

    def score_matrix(self, q_rep, k_rep) -> torch.Tensor:
        q_d, q_t, q_m, q_w = q_rep
        k_d, k_t, k_m, _ = k_rep
        s_dense = q_d @ k_d.T  # [Bq, Bk]
        # Token-level MaxSim: [Bq, Lq, Bk, Lk]
        sim_tok = torch.einsum("qld,nmd->qlnm", q_t, k_t)
        sim_tok = sim_tok.masked_fill(~k_m.unsqueeze(0).unsqueeze(0), -1e4)
        max_per_qtok = sim_tok.max(dim=-1).values  # [Bq, Lq, Bk]
        s_fine = torch.einsum("ql,qln->qn", q_w, max_per_qtok)  # [Bq, Bk]
        w = torch.sigmoid(self.alpha_fine)
        return (1.0 - w) * s_dense + w * s_fine


def train_clm_projector(
    proj_type: str,
    d_model: int,
    train_cards: Sequence[CLMCardSpec],
    card_latents: Sequence[torch.Tensor],
    query_bank: List[Tuple[int, str, torch.Tensor]],  # (card_idx, q_lang, latent)
    device: torch.device,
    steps: int = 1200,
    batch_size: int = 64,
    lr: float = 1.5e-3,
    seed: int = 42,
) -> Tuple[nn.Module, Dict[str, object]]:
    """Train CLM Key Projector on frozen Layer 12 latents with InfoNCE + Same-Entity/Same-Attr Hard Negatives."""
    rng = random.Random(seed)
    torch.manual_seed(seed)
    if proj_type == "dense":
        proj: nn.Module = DenseAttnKeyProjector(d_in=d_model, d_hid=min(384, d_model), d_out=256).to(device)
    elif proj_type == "colbert":
        proj = ColBERTLiteHybridProjector(
            d_in=d_model, d_hid=min(384, d_model), d_dense=256, d_tok=64
        ).to(device)
    else:
        proj = HybridSlotSubspaceProjector(
            d_in=d_model, d_hid=min(384, d_model), d_dense=256, n_slots=4, d_slot=64
        ).to(device)

    n_params = sum(p.numel() for p in proj.parameters() if p.requires_grad)

    # Index cards by entity and by attr for explicit hard-negative mining!
    by_entity: Dict[str, List[int]] = {}
    by_attr: Dict[str, List[int]] = {}
    for idx, c in enumerate(train_cards):
        by_entity.setdefault(c.entity, []).append(idx)
        by_attr.setdefault(c.attr, []).append(idx)

    opt = torch.optim.AdamW(proj.parameters(), lr=lr, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr * 0.05)

    t0 = time.time()
    proj.train()
    last_loss = 0.0
    eff_bsz = min(batch_size, max(8, len(train_cards) // 2))

    for step in range(1, steps + 1):
        # Sample unique positive cards in batch + add 1 same-entity hard negative per positive!
        chosen_q = [query_bank[rng.randrange(len(query_bank))] for _ in range(eff_bsz)]
        # Deduplicate card_idx within batch so in-batch InfoNCE has clean 1-to-1 positives
        seen_c: Set[int] = set()
        q_lats: List[torch.Tensor] = []
        pos_c_idx: List[int] = []
        for cidx, _, qlat in chosen_q:
            if cidx not in seen_c:
                seen_c.add(cidx)
                q_lats.append(qlat)
                pos_c_idx.append(cidx)

        # Append hard negatives (same entity different attr, and same attr different entity)
        hn_c_idx: List[int] = []
        for cidx in pos_c_idx:
            c = train_cards[cidx]
            sibs = [j for j in by_entity[c.entity] if j != cidx and j not in seen_c]
            if sibs:
                h = rng.choice(sibs)
                seen_c.add(h)
                hn_c_idx.append(h)
            attrs = [j for j in by_attr[c.attr] if j != cidx and j not in seen_c]
            if attrs and len(hn_c_idx) < len(pos_c_idx) * 2:
                h2 = rng.choice(attrs)
                seen_c.add(h2)
                hn_c_idx.append(h2)

        all_k_idx = pos_c_idx + hn_c_idx
        k_lats = [card_latents[j] for j in all_k_idx]

        hq, mq = pad_latent_batch(q_lats, device)
        hk, mk = pad_latent_batch(k_lats, device)

        # Mild latent Gaussian noise augmentation for generalization to unseen entities
        if step < int(steps * 0.85):
            hq = hq + 0.03 * torch.randn_like(hq)
            hk = hk + 0.03 * torch.randn_like(hk)

        q_rep = proj.encode_query(hq, mq)
        k_rep = proj.encode_key(hk, mk)
        scale = proj.logit_scale.exp().clamp(max=50.0)
        sim_mat = proj.score_matrix(q_rep, k_rep) * scale  # [B, B + N_hn]
        targets = torch.arange(len(pos_c_idx), device=device)

        loss_q2k = F.cross_entropy(sim_mat, targets)
        loss_k2q = F.cross_entropy(sim_mat[:, :len(pos_c_idx)].T, targets)
        loss = 0.65 * loss_q2k + 0.35 * loss_k2q
        if isinstance(proj, HybridSlotSubspaceProjector):
            loss = loss + 0.05 * (proj.slot_ortho_loss(q_rep[1]) + proj.slot_ortho_loss(k_rep[1]))
        if isinstance(proj, ColBERTLiteHybridProjector):
            # Auxiliary supervision on coarse 256d head so Top-48 coarse retrieval stays razor-sharp!
            s_coarse = (q_rep[0] @ k_rep[0].T) * scale
            loss = loss + 0.35 * (0.65 * F.cross_entropy(s_coarse, targets) + 0.35 * F.cross_entropy(s_coarse[:, :len(pos_c_idx)].T, targets))

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(proj.parameters(), 1.0)
        opt.step()
        sched.step()
        last_loss = float(loss.item())

    elapsed = time.time() - t0
    proj.eval()
    print(f"[Exp 8A Train] {proj_type}: params={n_params/1e6:.2f}M, steps={steps}, loss={last_loss:.4f}, time={elapsed:.1f}s", flush=True)
    return proj, {"params": n_params, "params_m": round(n_params / 1e6, 3), "final_loss": round(last_loss, 4), "train_sec": round(elapsed, 1)}


# =============================================================================
# 5. CLMMemoryStore: Production-Like Index with One-Shot Write / Update / Delete
# =============================================================================

@dataclass
class StoredCard:
    card_id: str
    text: str
    entity: str
    attr: str
    version: int = 1
    active: bool = True
    superseded_by: Optional[str] = None
    dense_vec: Optional[torch.Tensor] = None  # [d_dense] fp32 on device
    slot_vecs: Optional[torch.Tensor] = None  # [K, d_slot] for HybridSlot
    tok_vecs: Optional[torch.Tensor] = None   # [L_i, d_tok] for ColBERT-lite


class CLMMemoryStore:
    """Live external CLM key-value store supporting fast coarse-to-fine search, One-Shot write, dedup, update, delete."""

    def __init__(
        self,
        model: UnifiedKVSidecarEditFlowModel,
        tokenizer,
        projector: nn.Module,
        pad_id: int,
        device: torch.device,
        dedup_threshold: float = 0.90,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.projector = projector
        self.pad_id = pad_id
        self.device = device
        self.dedup_threshold = dedup_threshold
        self.is_colbert = isinstance(projector, ColBERTLiteHybridProjector)
        self.is_slot = isinstance(projector, HybridSlotSubspaceProjector)

        self.cards: List[StoredCard] = []
        self._id_to_idx: Dict[str, int] = {}
        self._dirty = True
        self._active_indices: List[int] = []
        self._mat_dense: Optional[torch.Tensor] = None  # [N_act, d_dense]
        self._mat_slots: Optional[torch.Tensor] = None  # [N_act, K, d_slot]

    @torch.no_grad()
    def _encode_card_latents(self, latents: Sequence[torch.Tensor]):
        hk, mk = pad_latent_batch(latents, self.device)
        rep = self.projector.encode_key(hk, mk)
        if self.is_colbert:
            d_v, t_v, m_v, _ = rep
            tok_list = [t_v[i, :int(m_v[i].sum().item())].detach() for i in range(d_v.shape[0])]
            return d_v.detach(), None, tok_list
        if self.is_slot:
            return rep[0].detach(), rep[1].detach(), None
        return rep.detach(), None, None

    @torch.no_grad()
    def _encode_query_latent(self, h_mid: torch.Tensor):
        hq = h_mid.unsqueeze(0).to(device=self.device, dtype=torch.float32)
        mq = torch.ones((1, h_mid.shape[0]), dtype=torch.bool, device=self.device)
        rep = self.projector.encode_query(hq, mq)
        if self.is_colbert:
            return rep[0].detach(), rep[1].detach(), rep[3].detach()  # dense, tok[1,Lq,d], imp_w[1,Lq]
        if self.is_slot:
            return rep[0].detach(), rep[1].detach(), None
        return rep.detach(), None, None

    def _rebuild_cache(self) -> None:
        if not self._dirty:
            return
        self._active_indices = [i for i, c in enumerate(self.cards) if c.active]
        if not self._active_indices:
            self._mat_dense = None
            self._mat_slots = None
        else:
            self._mat_dense = torch.stack([self.cards[i].dense_vec for i in self._active_indices], dim=0)
            if self.is_slot and self.cards[self._active_indices[0]].slot_vecs is not None:
                self._mat_slots = torch.stack([self.cards[i].slot_vecs for i in self._active_indices], dim=0)
            else:
                self._mat_slots = None
        self._dirty = False

    def bulk_add_from_latents(
        self,
        specs: Sequence[CLMCardSpec],
        latents: Sequence[torch.Tensor],
        batch_size: int = 128,
    ) -> None:
        for start in range(0, len(specs), batch_size):
            d_vecs, s_vecs, t_list = self._encode_card_latents(latents[start:start + batch_size])
            for j, sp in enumerate(specs[start:start + batch_size]):
                sc = StoredCard(
                    card_id=sp.card_id, text=sp.card_text, entity=sp.entity, attr=sp.attr,
                    version=1, active=True,
                    dense_vec=d_vecs[j],
                    slot_vecs=(s_vecs[j] if s_vecs is not None else None),
                    tok_vecs=(t_list[j] if t_list is not None else None),
                )
                self._id_to_idx[sp.card_id] = len(self.cards)
                self.cards.append(sc)
        self._dirty = True
        self._rebuild_cache()

    @torch.no_grad()
    def _card_to_card_max_sim(
        self, d_vec: torch.Tensor, s_vec: Optional[torch.Tensor], t_vec: Optional[torch.Tensor] = None
    ) -> Tuple[float, Optional[int]]:
        """Check similarity of a new card against existing active cards (card-space cosine for deduplication)."""
        self._rebuild_cache()
        if self._mat_dense is None or len(self._active_indices) == 0:
            return 0.0, None
        s_dense = (self._mat_dense @ d_vec).float()
        if self.is_slot and self._mat_slots is not None and s_vec is not None:
            k_c = min(16, s_dense.shape[0])
            top_idx = torch.topk(s_dense, k=k_c).indices
            cand_s = self._mat_slots[top_idx]
            sim_all = torch.einsum("kd,njd->nkj", s_vec, cand_s)
            s_slot = 0.5 * (sim_all.max(dim=-1).values.mean(dim=-1) + sim_all.max(dim=-2).values.mean(dim=-1))
            w = float(torch.sigmoid(self.projector.alpha_slot).item())
            comb = (1.0 - w) * s_dense[top_idx] + w * s_slot
            best_local = int(comb.argmax().item())
            return float(comb[best_local].item()), self._active_indices[int(top_idx[best_local].item())]
        if self.is_colbert and t_vec is not None:
            k_c = min(16, s_dense.shape[0])
            top_idx = torch.topk(s_dense, k=k_c).indices
            w = float(torch.sigmoid(self.projector.alpha_fine).item())
            best_score, best_act = -1e9, None
            for li in range(k_c):
                act_i = self._active_indices[int(top_idx[li].item())]
                ct = self.cards[act_i].tok_vecs
                if ct is not None:
                    sm = t_vec @ ct.T
                    sf = 0.5 * (float(sm.max(dim=-1).values.mean().item()) + float(sm.max(dim=-2).values.mean().item()))
                    sc = (1.0 - w) * float(s_dense[top_idx[li]].item()) + w * sf
                else:
                    sc = float(s_dense[top_idx[li]].item())
                if sc > best_score:
                    best_score, best_act = sc, act_i
            return best_score, best_act
        best_i = int(s_dense.argmax().item())
        return float(s_dense[best_i].item()), self._active_indices[best_i]

    @torch.no_grad()
    def write_one_shot(
        self,
        card_id: str,
        text: str,
        entity: str = "",
        attr: str = "",
        version: int = 1,
        check_dedup: bool = True,
    ) -> Dict[str, object]:
        """One-Shot Write: 1 forward pass through frozen Bottom 0..11 + projector, 0 gradient steps."""
        t0 = time.perf_counter()
        ids = self.tokenizer.encode(text, add_special_tokens=False)[:64] or [self.pad_id]
        inp = torch.tensor([ids], dtype=torch.long, device=self.device)
        h_mid = self.model.encode_bottom_latents(inp, [len(ids)])[0]
        d_vecs, s_vecs, t_list = self._encode_card_latents([h_mid])
        d_vec = d_vecs[0]
        s_vec = s_vecs[0] if s_vecs is not None else None
        t_vec = t_list[0] if t_list is not None else None

        dup_sim = 0.0
        dup_id = None
        if check_dedup:
            dup_sim, match_idx = self._card_to_card_max_sim(d_vec, s_vec, t_vec)
            if match_idx is not None and dup_sim >= self.dedup_threshold:
                dup_id = self.cards[match_idx].card_id
                return {
                    "status": "duplicate_skipped", "card_id": card_id,
                    "matched_id": dup_id, "sim": round(dup_sim, 4),
                    "ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }

        sc = StoredCard(
            card_id=card_id, text=text, entity=entity, attr=attr,
            version=version, active=True, dense_vec=d_vec, slot_vecs=s_vec, tok_vecs=t_vec,
        )
        self._id_to_idx[card_id] = len(self.cards)
        self.cards.append(sc)
        self._dirty = True
        return {
            "status": "written", "card_id": card_id, "max_existing_sim": round(dup_sim, 4),
            "ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    @torch.no_grad()
    def update_fact(
        self,
        old_card_id: str,
        new_card_id: str,
        new_text: str,
        entity: str = "",
        attr: str = "",
    ) -> Dict[str, object]:
        """Versioned Update: deactivate old card (superseded_by=new_card_id) and insert new version."""
        old_ver = 1
        if old_card_id in self._id_to_idx:
            old_c = self.cards[self._id_to_idx[old_card_id]]
            old_c.active = False
            old_c.superseded_by = new_card_id
            old_ver = old_c.version
            entity = entity or old_c.entity
            attr = attr or old_c.attr
            self._dirty = True
        res = self.write_one_shot(
            new_card_id, new_text, entity=entity, attr=attr, version=old_ver + 1, check_dedup=False
        )
        res["status"] = "updated"
        res["superseded_old_id"] = old_card_id
        res["new_version"] = old_ver + 1
        return res

    def delete_fact(self, card_id: str) -> bool:
        if card_id not in self._id_to_idx:
            return False
        self.cards[self._id_to_idx[card_id]].active = False
        self._dirty = True
        return True

    @torch.no_grad()
    def search_from_mid_latent(
        self, h_mid: torch.Tensor, top_k: int = 5, coarse_k: int = 48
    ) -> Tuple[List[StoredCard], List[float], float]:
        """Coarse-to-fine search directly from already-computed frozen Layer 12 prompt latents!"""
        self._rebuild_cache()
        t0 = time.perf_counter()
        if self._mat_dense is None or len(self._active_indices) == 0:
            return [], [], 0.0

        q_d, q_fine, q_w = self._encode_query_latent(h_mid)
        s_dense = (q_d @ self._mat_dense.T).squeeze(0)
        n_act = s_dense.shape[0]

        if self.is_slot and self._mat_slots is not None and q_fine is not None:
            kc = min(max(coarse_k, top_k), n_act)
            coarse_idx = torch.topk(s_dense, k=kc).indices
            cand_s = self._mat_slots[coarse_idx]
            sim_all = torch.einsum("qkd,njd->nkj", q_fine, cand_s)
            s_slot = 0.5 * (sim_all.max(dim=-1).values.mean(dim=-1) + sim_all.max(dim=-2).values.mean(dim=-1))
            w = float(torch.sigmoid(self.projector.alpha_slot).item())
            comb = (1.0 - w) * s_dense[coarse_idx] + w * s_slot
            kt = min(top_k, kc)
            top_vals, top_local = torch.topk(comb, k=kt)
            chosen_act = coarse_idx[top_local].tolist()
            scores = [float(v) for v in top_vals.tolist()]
        elif self.is_colbert and q_fine is not None and q_w is not None:
            kc = min(max(coarse_k, top_k), n_act)
            coarse_idx = torch.topk(s_dense, k=kc).indices
            cand_toks = [self.cards[self._active_indices[int(ci.item())]].tok_vecs for ci in coarse_idx]
            kt_pad, km_pad = pad_latent_batch(cand_toks, self.device)  # [kc, Lk_max, d_tok]
            sim_tok = torch.einsum("ld,nmd->lnm", q_fine[0], kt_pad)
            sim_tok = sim_tok.masked_fill(~km_pad.unsqueeze(0), -1e4)
            s_fine = torch.einsum("l,ln->n", q_w[0], sim_tok.max(dim=-1).values)
            w = float(torch.sigmoid(self.projector.alpha_fine).item())
            comb = (1.0 - w) * s_dense[coarse_idx] + w * s_fine
            kt = min(top_k, kc)
            top_vals, top_local = torch.topk(comb, k=kt)
            chosen_act = coarse_idx[top_local].tolist()
            scores = [float(v) for v in top_vals.tolist()]
        else:
            kt = min(top_k, n_act)
            top_vals, top_idx = torch.topk(s_dense, k=kt)
            chosen_act = top_idx.tolist()
            scores = [float(v) for v in top_vals.tolist()]

        cards_out = [self.cards[self._active_indices[i]] for i in chosen_act]
        ms = (time.perf_counter() - t0) * 1000.0
        return cards_out, scores, ms

    @torch.no_grad()
    def search_text(self, query_text: str, top_k: int = 5) -> Tuple[List[StoredCard], List[float], float]:
        ids = self.tokenizer.encode(query_text, add_special_tokens=False)[:64] or [self.pad_id]
        inp = torch.tensor([ids], dtype=torch.long, device=self.device)
        h_mid = self.model.encode_bottom_latents(inp, [len(ids)])[0]
        return self.search_from_mid_latent(h_mid, top_k=top_k)


# =============================================================================
# 6. Exp 8A Evaluation (Baseline Gr(8) vs Dense-ResMLP vs Hybrid Slot-Subspace)
# =============================================================================

def subspace_basis(H: torch.Tensor, k: int = 8) -> torch.Tensor:
    _, d = H.shape
    H_f = F.normalize(H.float(), dim=-1, eps=1e-6)
    _, _, vh = torch.linalg.svd(H_f, full_matrices=False)
    k_eff = min(k, vh.shape[0])
    U = vh[:k_eff]
    if k_eff < k:
        U = torch.cat([U, torch.zeros((k - k_eff, d), device=H.device, dtype=torch.float32)], dim=0)
    return U


@torch.no_grad()
def eval_gr8_baseline(
    eval_bank_lats: Sequence[torch.Tensor],
    eval_queries: Sequence[Tuple[int, torch.Tensor]],
    mu_bg: torch.Tensor,
    bank_sizes: Sequence[int],
    device: torch.device,
) -> Dict[str, Dict[str, float]]:
    """Zero-Param Centered Gr(8, 1024) baseline at multiple bank sizes (fast vectorized Frobenius+s1)."""
    mu_d = mu_bg.to(device)
    max_n = min(max(bank_sizes), len(eval_bank_lats))
    k_bases = [subspace_basis(x.to(device).float() - mu_d, k=8) for x in eval_bank_lats[:max_n]]
    K_stack = torch.stack(k_bases, dim=0)  # [N, 8, D]

    q_bases = [subspace_basis(ql.to(device).float() - mu_d, k=8) for _, ql in eval_queries]
    Q_stack = torch.stack(q_bases, dim=0)  # [Q, 8, D]

    # Compute full [Q, N] similarity matrix via Frobenius chordal overlap (exact upper-speed proxy for Gr(8))
    # M[q, n] = Q[q] @ K[n].T -> ||M||_F^2 / 8
    sim_chunks = []
    for qs in range(0, Q_stack.shape[0], 32):
        qb = Q_stack[qs:qs + 32]  # [b, 8, D]
        M = torch.einsum("qad,nbd->qnab", qb, K_stack)  # [b, N, 8, 8]
        fro = (M * M).sum(dim=(-1, -2)) / 8.0
        sim_chunks.append(fro.cpu())
    sim_full = torch.cat(sim_chunks, dim=0)  # [Q, N]

    out: Dict[str, Dict[str, float]] = {}
    for n in bank_sizes:
        n_eff = min(n, sim_full.shape[1])
        r1 = r3 = r5 = mrr = 0.0
        valid_q = 0
        for qi, (tgt_idx, _) in enumerate(eval_queries):
            if tgt_idx >= n_eff:
                continue
            valid_q += 1
            row = sim_full[qi, :n_eff]
            rank = int((row > row[tgt_idx]).sum().item()) + 1
            if rank <= 1:
                r1 += 1.0
            if rank <= 3:
                r3 += 1.0
            if rank <= 5:
                r5 += 1.0
            mrr += 1.0 / rank
        d = max(valid_q, 1)
        out[f"N={n_eff}"] = {
            "R@1": round(r1 / d, 4), "R@3": round(r3 / d, 4),
            "R@5": round(r5 / d, 4), "MRR": round(mrr / d, 4),
        }
    return out


@torch.no_grad()
def eval_projector_at_scales(
    proj: nn.Module,
    eval_bank_cards: Sequence[CLMCardSpec],
    eval_bank_lats: Sequence[torch.Tensor],
    eval_queries: Sequence[Tuple[int, str, torch.Tensor]],  # (tgt_idx, q_lang, latent)
    multi_cases: Sequence[MultiChunkSpec],
    multi_q_lats: Sequence[torch.Tensor],
    bank_sizes: Sequence[int],
    device: torch.device,
) -> Dict[str, object]:
    proj.eval()
    is_colbert = isinstance(proj, ColBERTLiteHybridProjector)
    is_slot = isinstance(proj, HybridSlotSubspaceProjector)

    max_n = min(max(bank_sizes), len(eval_bank_lats))
    k_dense_l, k_slot_l, k_tok_list = [], [], []
    t_idx0 = time.perf_counter()
    for start in range(0, max_n, 128):
        hk, mk = pad_latent_batch(eval_bank_lats[start:start + 128], device)
        rep = proj.encode_key(hk, mk)
        if is_colbert:
            k_dense_l.append(rep[0])
            for i in range(rep[0].shape[0]):
                k_tok_list.append(rep[1][i, :int(rep[2][i].sum().item())].detach())
        elif is_slot:
            k_dense_l.append(rep[0])
            k_slot_l.append(rep[1])
        else:
            k_dense_l.append(rep)
    index_ms_per_card = (time.perf_counter() - t_idx0) * 1000.0 / max(max_n, 1)

    k_dense = torch.cat(k_dense_l, dim=0)
    k_slots = torch.cat(k_slot_l, dim=0) if k_slot_l else None

    q_dense_l, q_slot_l, q_tok_list, q_imp_list = [], [], [], []
    for start in range(0, len(eval_queries), 128):
        hq, mq = pad_latent_batch([x[2] for x in eval_queries[start:start + 128]], device)
        rep = proj.encode_query(hq, mq)
        if is_colbert:
            q_dense_l.append(rep[0])
            for i in range(rep[0].shape[0]):
                ll = int(rep[2][i].sum().item())
                q_tok_list.append(rep[1][i, :ll].detach())
                q_imp_list.append(rep[3][i, :ll].detach())
        elif is_slot:
            q_dense_l.append(rep[0])
            q_slot_l.append(rep[1])
        else:
            q_dense_l.append(rep)
    q_dense = torch.cat(q_dense_l, dim=0)
    q_slots = torch.cat(q_slot_l, dim=0) if q_slot_l else None

    # Measure realistic single-query coarse-to-fine latency on N=1000 (or max_n)
    n_bench = min(1000, max_n)
    t_q0 = time.perf_counter()
    n_rep_q = min(50, q_dense.shape[0])
    for qi in range(n_rep_q):
        sd = (q_dense[qi:qi + 1] @ k_dense[:n_bench].T).squeeze(0)
        if is_slot and k_slots is not None and q_slots is not None:
            kc = min(48, n_bench)
            ci = torch.topk(sd, k=kc).indices
            sim_all = torch.einsum("qkd,njd->nkj", q_slots[qi:qi + 1], k_slots[ci])
            _ = 0.5 * (sim_all.max(dim=-1).values.mean(dim=-1) + sim_all.max(dim=-2).values.mean(dim=-1))
        elif is_colbert:
            kc = min(48, n_bench)
            ci = torch.topk(sd, k=kc).indices
            kt_p, km_p = pad_latent_batch([k_tok_list[int(x.item())] for x in ci], device)
            st = torch.einsum("ld,nmd->lnm", q_tok_list[qi], kt_p).masked_fill(~km_p.unsqueeze(0), -1e4)
            _ = torch.einsum("l,ln->n", q_imp_list[qi], st.max(dim=-1).values)
    query_ms_1k = (time.perf_counter() - t_q0) * 1000.0 / max(n_rep_q, 1)

    # Full score matrix (for ColBERT-lite, use production coarse-to-fine Top-64 per bank size!)
    by_scale: Dict[str, Dict[str, float]] = {}
    if not is_colbert:
        sim_rows = []
        for qs in range(0, q_dense.shape[0], 64):
            qr = (q_dense[qs:qs + 64], q_slots[qs:qs + 64]) if q_slots is not None else q_dense[qs:qs + 64]
            kr = (k_dense, k_slots) if k_slots is not None else k_dense
            sim_rows.append(proj.score_matrix(qr, kr).cpu())
        sim_full = torch.cat(sim_rows, dim=0)
    else:
        sim_full = (q_dense @ k_dense.T).cpu()

    w_cb = float(torch.sigmoid(proj.alpha_fine).item()) if is_colbert else 0.0

    for n in bank_sizes:
        n_eff = min(n, max_n)
        r1 = r3 = r5 = mrr = 0.0
        xl_r1 = xl_n = 0.0
        valid_q = 0
        for qi, (tgt_idx, q_lang, _) in enumerate(eval_queries):
            if tgt_idx >= n_eff:
                continue
            valid_q += 1
            if not is_colbert:
                row = sim_full[qi, :n_eff]
                rank = int((row > row[tgt_idx]).sum().item()) + 1
            else:
                sd = (q_dense[qi:qi + 1] @ k_dense[:n_eff].T).squeeze(0)
                kc = min(64, n_eff)
                ci = torch.topk(sd, k=kc).indices
                ci_list = ci.tolist()
                if tgt_idx not in ci_list:
                    rank = kc + 1
                else:
                    kt_p, km_p = pad_latent_batch([k_tok_list[x] for x in ci_list], device)
                    st = torch.einsum("ld,nmd->lnm", q_tok_list[qi], kt_p).masked_fill(~km_p.unsqueeze(0), -1e4)
                    sf = torch.einsum("l,ln->n", q_imp_list[qi], st.max(dim=-1).values)
                    comb = (1.0 - w_cb) * sd[ci] + w_cb * sf
                    tgt_local = ci_list.index(tgt_idx)
                    rank = int((comb > comb[tgt_local]).sum().item()) + 1
            if rank <= 1:
                r1 += 1.0
            if rank <= 3:
                r3 += 1.0
            if rank <= 5:
                r5 += 1.0
            mrr += 1.0 / rank
            if eval_bank_cards[tgt_idx].lang != q_lang:
                xl_n += 1.0
                if rank <= 1:
                    xl_r1 += 1.0
        d = max(valid_q, 1)
        by_scale[f"N={n_eff}"] = {
            "R@1": round(r1 / d, 4), "R@3": round(r3 / d, 4),
            "R@5": round(r5 / d, 4), "MRR": round(mrr / d, 4),
            "CrossLing_R@1": round(xl_r1 / max(xl_n, 1.0), 4),
        }

    # Multi-Chunk Both-in-Top3 at N=1000 (or max_n)
    id2i = {c.card_id: i for i, c in enumerate(eval_bank_cards[:n_bench])}
    mc_both_top2 = mc_both_top3 = mc_total = 0
    q_m_d = None
    if multi_cases:
        hq_m, mq_m = pad_latent_batch(multi_q_lats, device)
        rep_m = proj.encode_query(hq_m, mq_m)
        q_m_d = rep_m[0] if isinstance(rep_m, tuple) else rep_m
        if not is_colbert:
            kr_b = (k_dense[:n_bench], k_slots[:n_bench]) if k_slots is not None else k_dense[:n_bench]
            sm = proj.score_matrix(rep_m, kr_b).cpu()
            for mi, mc in enumerate(multi_cases):
                ia, ib = id2i.get(mc.card_id_a), id2i.get(mc.card_id_b)
                if ia is None or ib is None:
                    continue
                mc_total += 1
                top3 = torch.topk(sm[mi], k=min(3, n_bench)).indices.tolist()
                if ia in top3[:2] and ib in top3[:2]:
                    mc_both_top2 += 1
                if ia in top3 and ib in top3:
                    mc_both_top3 += 1
        else:
            for mi, mc in enumerate(multi_cases):
                ia, ib = id2i.get(mc.card_id_a), id2i.get(mc.card_id_b)
                if ia is None or ib is None:
                    continue
                mc_total += 1
                sd = (q_m_d[mi:mi + 1] @ k_dense[:n_bench].T).squeeze(0)
                kc = min(64, n_bench)
                ci = torch.topk(sd, k=kc).indices
                ci_list = ci.tolist()
                ll = int(rep_m[2][mi].sum().item())
                qt_i, qw_i = rep_m[1][mi, :ll], rep_m[3][mi, :ll]
                kt_p, km_p = pad_latent_batch([k_tok_list[x] for x in ci_list], device)
                st = torch.einsum("ld,nmd->lnm", qt_i, kt_p).masked_fill(~km_p.unsqueeze(0), -1e4)
                sf = torch.einsum("l,ln->n", qw_i, st.max(dim=-1).values)
                comb = (1.0 - w_cb) * sd[ci] + w_cb * sf
                top3 = [ci_list[x] for x in torch.topk(comb, k=min(3, kc)).indices.tolist()]
                if ia in top3[:2] and ib in top3[:2]:
                    mc_both_top2 += 1
                if ia in top3 and ib in top3:
                    mc_both_top3 += 1

    # Geometric NOT-projection sanity check
    not_wins = not_total = 0
    if multi_cases and q_m_d is not None:
        for mi, mc in enumerate(multi_cases):
            ia, ib = id2i.get(mc.card_id_a), id2i.get(mc.card_id_b)
            if ia is None or ib is None:
                continue
            not_total += 1
            q_vec = q_m_d[mi]
            ka = k_dense[ia]
            q_not_a = F.normalize(q_vec - (q_vec @ ka) * ka, dim=-1, eps=1e-6)
            if float((q_not_a @ k_dense[ib]).item()) > float((q_not_a @ ka).item()):
                not_wins += 1

    if is_colbert:
        avg_toks = sum(t.shape[0] for t in k_tok_list) / max(len(k_tok_list), 1)
        floats_per_card = k_dense.shape[-1] + avg_toks * proj.d_tok
    elif k_slots is not None:
        floats_per_card = k_dense.shape[-1] + k_slots.shape[1] * k_slots.shape[2]
    else:
        floats_per_card = k_dense.shape[-1]
    mb_10k_fp16 = round((10000 * floats_per_card * 2) / (1024 * 1024), 2)

    return {
        "by_scale": by_scale,
        "multi_chunk_both_top2_at_1k": round(mc_both_top2 / max(mc_total, 1), 4),
        "multi_chunk_both_top3_at_1k": round(mc_both_top3 / max(mc_total, 1), 4),
        "not_projection_flip_rate": round(not_wins / max(not_total, 1), 4),
        "index_ms_per_card_proj": round(index_ms_per_card, 3),
        "query_ms_at_1k": round(query_ms_1k, 3),
        "ram_10k_cards_fp16_mb": mb_10k_fp16,
    }


# =============================================================================
# 7. Exp 8B: Live Memory Dynamics (One-Shot Write, Dedup, Update, Delete)
# =============================================================================

@torch.no_grad()
def run_exp_8b_memory_dynamics(
    store: CLMMemoryStore,
    oneshot_v1: Sequence[CLMCardSpec],
    oneshot_v2: Sequence[CLMCardSpec],
    oneshot_siblings: Sequence[CLMCardSpec],
    base_eval_cards: Sequence[CLMCardSpec],
    smoke: bool = False,
) -> Dict[str, object]:
    """Stress-test One-Shot Write, Deduplication, Versioned Update (v1->v2), and Delete on a 1,000-card store."""
    print("\n[Exp 8B] Running Live Memory Dynamics (One-Shot Write / Dedup / Update / Delete)...", flush=True)
    n_base_active = sum(1 for c in store.cards if c.active)

    # 1. One-Shot Write (0 gradient steps!)
    write_ms: List[float] = []
    written_ids: List[str] = []
    for sp in oneshot_v1:
        res = store.write_one_shot(sp.card_id, sp.card_text, entity=sp.entity, attr=sp.attr, check_dedup=True)
        write_ms.append(float(res["ms"]))
        if res["status"] == "written":
            written_ids.append(sp.card_id)

    # Immediate retrieval test on the freshly One-Shot written cards!
    os_r1 = os_r3 = os_n = 0
    for sp in oneshot_v1:
        _, q_txt = sp.queries[0]
        hits, sims, _ = store.search_text(q_txt, top_k=3)
        os_n += 1
        hit_ids = [h.card_id for h in hits]
        if hit_ids and hit_ids[0] == sp.card_id:
            os_r1 += 1
        if sp.card_id in hit_ids:
            os_r3 += 1

    # 2. Duplicate Storm: (a) near-paraphrase duplicates should be REJECTED; (b) sibling facts of SAME entity should be ACCEPTED!
    n_dup_test = min(20, len(oneshot_v1))
    # Calibrate dedup threshold cleanly on card-to-card sim of duplicates vs siblings if needed
    dup_sims, sib_sims = [], []
    for sp, sib in zip(oneshot_v1[:n_dup_test], oneshot_siblings[:n_dup_test]):
        p_txt = make_paraphrase_duplicate(sp)
        ids_p = store.tokenizer.encode(p_txt, add_special_tokens=False)[:64] or [store.pad_id]
        h_p = store.model.encode_bottom_latents(torch.tensor([ids_p], device=store.device), [len(ids_p)])[0]
        dp, s_p, t_p = store._encode_card_latents([h_p])
        sim_d, _ = store._card_to_card_max_sim(dp[0], s_p[0] if s_p is not None else None, t_p[0] if t_p is not None else None)
        dup_sims.append(sim_d)

        ids_s = store.tokenizer.encode(sib.card_text, add_special_tokens=False)[:64] or [store.pad_id]
        h_s = store.model.encode_bottom_latents(torch.tensor([ids_s], device=store.device), [len(ids_s)])[0]
        ds, s_s, t_s = store._encode_card_latents([h_s])
        sim_s, _ = store._card_to_card_max_sim(ds[0], s_s[0] if s_s is not None else None, t_s[0] if t_s is not None else None)
        sib_sims.append(sim_s)

    # Pick clean midpoint threshold between sibling max-ish and duplicate min-ish (for transparent reporting!)
    mean_dup = sum(dup_sims) / max(len(dup_sims), 1)
    mean_sib = sum(sib_sims) / max(len(sib_sims), 1)
    store.dedup_threshold = max(0.75, min(0.96, 0.5 * (mean_dup + mean_sib)))

    true_dup_rejected = 0
    for i in range(n_dup_test):
        sp = oneshot_v1[i]
        res = store.write_one_shot(f"dup_{sp.card_id}", make_paraphrase_duplicate(sp), entity=sp.entity, attr=sp.attr, check_dedup=True)
        if res["status"] == "duplicate_skipped":
            true_dup_rejected += 1

    sib_accepted = 0
    for i in range(n_dup_test):
        sib = oneshot_siblings[i]
        res = store.write_one_shot(sib.card_id, sib.card_text, entity=sib.entity, attr=sib.attr, check_dedup=True)
        if res["status"] == "written":
            sib_accepted += 1

    # 3. Versioned Fact Update (v1 -> v2 on first half of oneshot cards)
    n_upd = min(20, max(2, len(oneshot_v1) // 2))
    for i in range(n_upd):
        store.update_fact(
            old_card_id=oneshot_v1[i].card_id,
            new_card_id=oneshot_v2[i].card_id,
            new_text=oneshot_v2[i].card_text,
            entity=oneshot_v2[i].entity,
            attr=oneshot_v2[i].attr,
        )

    v2_top1 = v1_leaks = 0
    for i in range(n_upd):
        _, q_txt = oneshot_v2[i].queries[1]
        hits, _, _ = store.search_text(q_txt, top_k=3)
        hit_ids = [h.card_id for h in hits]
        if hit_ids and hit_ids[0] == oneshot_v2[i].card_id:
            v2_top1 += 1
        if oneshot_v1[i].card_id in hit_ids:
            v1_leaks += 1

    # 4. Fact Deletion (delete next slice of oneshot cards, verify 0% ghost hits & similarity drop!)
    del_slice = list(range(n_upd, min(len(oneshot_v1), n_upd + (2 if smoke else 15))))
    pre_del_sims, post_del_sims = [], []
    ghost_hits = 0
    for i in del_slice:
        sp = oneshot_v1[i]
        _, q_txt = sp.queries[0]
        _, s_before, _ = store.search_text(q_txt, top_k=1)
        pre_del_sims.append(s_before[0] if s_before else 0.0)
        store.delete_fact(sp.card_id)
        hits_after, s_after, _ = store.search_text(q_txt, top_k=3)
        post_del_sims.append(s_after[0] if s_after else 0.0)
        if any(h.card_id == sp.card_id for h in hits_after):
            ghost_hits += 1

    # 5. Retention check on original base bank (ensure writes/updates/deletes caused 0 degradation!)
    ret_check = base_eval_cards[:(10 if smoke else 50)]
    ret_r1 = 0
    for sp in ret_check:
        _, q_txt = sp.queries[0]
        hits, _, _ = store.search_text(q_txt, top_k=1)
        if hits and hits[0].card_id == sp.card_id:
            ret_r1 += 1

    res_8b = {
        "base_active_before": n_base_active,
        "active_after_ops": sum(1 for c in store.cards if c.active),
        "oneshot_written": len(written_ids),
        "oneshot_write_ms_avg": round(sum(write_ms) / max(len(write_ms), 1), 2),
        "oneshot_R@1": round(os_r1 / max(os_n, 1), 4),
        "oneshot_R@3": round(os_r3 / max(os_n, 1), 4),
        "dedup_threshold_calibrated": round(store.dedup_threshold, 4),
        "mean_dup_card_sim": round(mean_dup, 4),
        "mean_sibling_card_sim": round(mean_sib, 4),
        "true_duplicate_reject_rate": round(true_dup_rejected / max(n_dup_test, 1), 4),
        "distinct_sibling_accept_rate": round(sib_accepted / max(n_dup_test, 1), 4),
        "update_v2_top1_rate": round(v2_top1 / max(n_upd, 1), 4),
        "update_v1_leak_rate": round(v1_leaks / max(n_upd, 1), 4),
        "delete_ghost_hit_rate": round(ghost_hits / max(len(del_slice), 1), 4),
        "delete_sim_before_avg": round(sum(pre_del_sims) / max(len(pre_del_sims), 1), 4),
        "delete_sim_after_avg": round(sum(post_del_sims) / max(len(post_del_sims), 1), 4),
        "base_bank_retention_R@1": round(ret_r1 / max(len(ret_check), 1), 4),
    }
    print(
        f"[Exp 8B OK] OneShot R@1={res_8b['oneshot_R@1']:.3f} (R@3={res_8b['oneshot_R@3']:.3f}, {res_8b['oneshot_write_ms_avg']}ms/card) | "
        f"Dedup={res_8b['true_duplicate_reject_rate']:.3f} / SibAccept={res_8b['distinct_sibling_accept_rate']:.3f} | "
        f"Update v2={res_8b['update_v2_top1_rate']:.3f} (v1_leak={res_8b['update_v1_leak_rate']:.3f}) | "
        f"Delete ghost={res_8b['delete_ghost_hit_rate']:.3f} (sim {res_8b['delete_sim_before_avg']:.3f}->{res_8b['delete_sim_after_avg']:.3f}) | "
        f"BaseRet={res_8b['base_bank_retention_R@1']:.3f}",
        flush=True,
    )
    return res_8b


# =============================================================================
# 8. Edit Flows Training & Autonomous 2-Stage Closed-Loop Inference (Exp 8C)
# =============================================================================

def levenshtein_align(src: Sequence[int], dst: Sequence[int], sub_cost: int = 2) -> Tuple[List[int], List[int]]:
    n, m = len(src), len(dst)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        si = src[i - 1]
        rc, rp = dp[i], dp[i - 1]
        for j in range(1, m + 1):
            best = rp[j - 1] + (0 if si == dst[j - 1] else sub_cost)
            if rp[j] + 1 < best:
                best = rp[j] + 1
            if rc[j - 1] + 1 < best:
                best = rc[j - 1] + 1
            rc[j] = best
    z0, z1 = [], []
    i, j = n, m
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
            elif rng.random() < 0.15 and prefix_ids:
                out.append(int(rng.choice(prefix_ids)))
    elif kind < 0.80:
        k = rng.randint(max(3, n // 3), min(n + 6, 36))
        pool = list(prefix_ids[-16:]) + list(ans_ids[:6])
        if not pool:
            pool = [rng.randint(1, max(2, vocab_size - 2)) for _ in range(8)]
        out = [int(rng.choice(pool)) for _ in range(k)]
    else:
        cut = rng.randint(max(1, n // 2), n)
        out = list(ans_ids[:cut])
        for _ in range(rng.randint(3, min(12, max(4, n)))):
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


def sample_edit_flow_state(
    x0: Sequence[int], x1: Sequence[int], rng: random.Random,
    tilt_beta: float = 0.40, tilt_prob: float = 0.75, t_min: float = 0.02, t_max: float = 0.96, w_cap: float = 16.0
) -> EditSample:
    sc = 2 if rng.random() < 0.5 else 1
    z0, z1 = levenshtein_align(x0, x1, sub_cost=sc)
    M = len(z1)
    beta = tilt_beta if (rng.random() < tilt_prob and M > 2) else 0.0
    t = rng.uniform(t_min, t_max)
    inv_span = 1.0 / max(1.0 - beta, 1e-4)

    z_t, w_list = [], []
    denom_m = float(max(M - 1, 1))
    for m, (a, b) in enumerate(zip(z0, z1)):
        u_m = m / denom_m
        t_lo = beta * u_m
        t_hi = 1.0 - beta * (1.0 - u_m)
        if t <= t_lo:
            kappa_m, w_m = 0.0, 0.0
        elif t >= t_hi:
            kappa_m, w_m = 1.0, 0.0
        else:
            kappa_m = (t - t_lo) * inv_span
            w_m = min(inv_span / max(1.0 - kappa_m, 1e-4), w_cap)
        z_t.append(b if rng.random() < kappa_m else a)
        w_list.append(w_m)

    x_t, ins_ops, del_ops, sub_ops = [], [], [], []
    cur_pos = 0
    for cur_tok, tgt_tok, w_m in zip(z_t, z1, w_list):
        if cur_tok == EPS_TOK:
            if tgt_tok != EPS_TOK and w_m > 0.0:
                ins_ops.append((cur_pos, tgt_tok, w_m))
        else:
            cur_pos += 1
            x_t.append(cur_tok)
            if w_m > 0.0:
                if tgt_tok == EPS_TOK:
                    del_ops.append((cur_pos, w_m))
                elif tgt_tok != cur_tok:
                    sub_ops.append((cur_pos, tgt_tok, w_m))
    return EditSample(x_t=x_t, t=t, target_len=max(len(x1), 1), ins_ops=ins_ops, del_ops=del_ops, sub_ops=sub_ops)


def compute_edit_flow_batch_loss(
    model: UnifiedKVSidecarEditFlowModel,
    batch_prefix_ids: List[List[int]],
    batch_mem_ids: List[List[int]],
    batch_samples: List[EditSample],
    pad_id: int,
    device: torch.device,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    bsz = len(batch_samples)
    seqs, prefix_lens, valid_lens = [], [], []
    for pref, smp in zip(batch_prefix_ids, batch_samples):
        seq = list(pref) + list(smp.x_t)
        seqs.append(seq)
        prefix_lens.append(len(pref) - 1)
        valid_lens.append(len(seq))

    max_len = max(valid_lens)
    input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
    for b, seq in enumerate(seqs):
        input_ids[b, :len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)

    clm_kv, clm_mask = model.encode_clm_kv_sidecar(batch_mem_ids, pad_id, device)
    t_tensor = torch.tensor([s.t for s in batch_samples], dtype=torch.float32, device=device)
    h, rates, _, _ = model.forward_hidden(input_ids, prefix_lens, valid_lens, t_tensor, clm_kv=clm_kv, clm_mask=clm_mask)
    t_h = model.time_head(t_tensor)

    total_rate_term = torch.zeros((), device=device, dtype=torch.float32)
    del_log_term = torch.zeros((), device=device, dtype=torch.float32)
    ins_h_l, ins_t_l, ins_tgt_l, ins_w_l, ins_lam_l = [], [], [], [], []
    sub_h_l, sub_t_l, sub_tgt_l, sub_w_l, sub_lam_l = [], [], [], [], []

    for b, smp in enumerate(batch_samples):
        ans_start = prefix_lens[b]
        n_ans = len(smp.x_t)
        inv_len = 1.0 / float(smp.target_len)

        lam_ins_b = rates[b, ans_start:ans_start + n_ans + 1, 0]
        total_rate_term = total_rate_term + lam_ins_b.sum() * inv_len

        if n_ans > 0:
            lam_del_b = rates[b, ans_start + 1:ans_start + n_ans + 1, 1]
            lam_sub_b = rates[b, ans_start + 1:ans_start + n_ans + 1, 2]
            total_rate_term = total_rate_term + (lam_del_b.sum() + lam_sub_b.sum()) * inv_len

        for gap_i, tgt_tok, w_m in smp.ins_ops:
            si = ans_start + gap_i
            ins_h_l.append(h[b, si]); ins_t_l.append(t_h[b]); ins_tgt_l.append(tgt_tok)
            ins_w_l.append(w_m * inv_len); ins_lam_l.append(rates[b, si, 0])
        for pos_i, w_m in smp.del_ops:
            si = ans_start + pos_i
            del_log_term = del_log_term - (w_m * inv_len) * torch.log(rates[b, si, 1] + 1e-6)
        for pos_i, tgt_tok, w_m in smp.sub_ops:
            si = ans_start + pos_i
            sub_h_l.append(h[b, si]); sub_t_l.append(t_h[b]); sub_tgt_l.append(tgt_tok)
            sub_w_l.append(w_m * inv_len); sub_lam_l.append(rates[b, si, 2])

    loss = total_rate_term + del_log_term
    ins_a1 = ins_a5 = sub_a1 = sub_a5 = 0.0
    if ins_h_l:
        ins_nll, ins_a1, ins_a5 = model.chunked_token_nll(
            torch.stack(ins_h_l), torch.stack(ins_t_l),
            torch.tensor(ins_tgt_l, dtype=torch.long, device=device), is_ins=True,
        )
        loss = loss + (torch.tensor(ins_w_l, dtype=torch.float32, device=device) * (ins_nll - torch.log(torch.stack(ins_lam_l) + 1e-6))).sum()
    if sub_h_l:
        sub_nll, sub_a1, sub_a5 = model.chunked_token_nll(
            torch.stack(sub_h_l), torch.stack(sub_t_l),
            torch.tensor(sub_tgt_l, dtype=torch.long, device=device), is_ins=False,
        )
        loss = loss + (torch.tensor(sub_w_l, dtype=torch.float32, device=device) * (sub_nll - torch.log(torch.stack(sub_lam_l) + 1e-6))).sum()

    loss = loss / float(bsz)
    return loss, {
        "loss": float(loss.detach().item()),
        "ins_acc1": ins_a1, "ins_acc5": ins_a5, "sub_acc1": sub_a1, "sub_acc5": sub_a5,
        "n_ins": len(ins_h_l), "n_sub": len(sub_h_l),
    }


@torch.no_grad()
def probe_canvas_step(
    model: UnifiedKVSidecarEditFlowModel,
    prefix_ids: List[int],
    canvas: List[int],
    t_val: float,
    clm_kv: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]],
    clm_mask: Optional[torch.Tensor],
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    t_tensor = torch.tensor([min(max(t_val, 0.01), 0.98)], dtype=torch.float32, device=device)
    seq = list(prefix_ids) + list(canvas)
    ans_start = len(prefix_ids) - 1
    input_ids = torch.tensor([seq], dtype=torch.long, device=device)

    h, rates, h_mid, clm_attn_map = model.forward_hidden(
        input_ids, [ans_start], [len(seq)], t_tensor,
        clm_kv=clm_kv, clm_mask=clm_mask, return_mid=True, return_clm_attn=True,
    )
    t_h = model.time_head(t_tensor)
    n_ans = len(canvas)
    lam_ins = rates[0, ans_start:ans_start + n_ans + 1, 0]

    k_top = min(3, n_ans + 1)
    top_gaps = torch.topk(lam_ins, k=k_top).indices.tolist()
    h_cand = h[0, [ans_start + gi for gi in top_gaps]]
    _, ent, p1, _ = model.predict_tokens_and_confidence(h_cand, t_h, is_ins=True, greedy=True)

    mid_end = model.split_layer + (model.num_layers - model.split_layer) // 2
    attn_mid, attn_top = [], []
    if clm_attn_map:
        for lidx, cmass in clm_attn_map.items():
            val = float(cmass[0, ans_start:len(seq)].mean().item())
            if lidx < mid_end:
                attn_mid.append(val)
            else:
                attn_top.append(val)
    return {
        "ins_entropy_mean": float(ent.mean().item()),
        "ins_top1_prob": float(p1.mean().item()),
        "clm_attn_mid": sum(attn_mid) / max(len(attn_mid), 1) if attn_mid else 0.0,
        "clm_attn_top": sum(attn_top) / max(len(attn_top), 1) if attn_top else 0.0,
        "h_mid_prompt": h_mid[0, :len(prefix_ids)],
    }


@torch.no_grad()
def edit_flow_generate(
    model: UnifiedKVSidecarEditFlowModel,
    prefix_ids: List[int],
    clm_kv: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None,
    clm_mask: Optional[torch.Tensor] = None,
    init_canvas: Optional[List[int]] = None,
    steps: int = 24,
    polish_steps: int = 4,
    t_start: float = 0.0,
    t_end: float = 1.0,
    max_ins_per_step: int = 3,
    max_canvas_len: int = 64,
    temperature: float = 0.30,
    top_p: float = 0.9,
    device: torch.device = torch.device("cpu"),
    seed: int = 42,
) -> Tuple[List[int], int]:
    model.eval()
    g = torch.Generator(device=device)
    g.manual_seed(seed)

    canvas = list(init_canvas) if init_canvas is not None else []
    dt = (t_end - t_start) / float(max(steps, 1))
    steps_run = 0

    for step_idx in range(steps + polish_steps):
        is_polish = step_idx >= steps
        t_val = (0.90 + 0.08 * ((step_idx - steps) / float(max(polish_steps, 1)))) if is_polish else (t_start + step_idx * dt)
        dt_cur = 0.12 if is_polish else dt

        t_tensor = torch.tensor([min(max(t_val, 0.01), 0.98)], dtype=torch.float32, device=device)
        seq = list(prefix_ids) + canvas
        ans_start = len(prefix_ids) - 1
        input_ids = torch.tensor([seq], dtype=torch.long, device=device)

        h, rates, _, _ = model.forward_hidden(
            input_ids, [ans_start], [len(seq)], t_tensor,
            clm_kv=clm_kv, clm_mask=clm_mask, return_mid=False, return_clm_attn=False,
        )
        t_h = model.time_head(t_tensor)
        steps_run += 1

        n_ans = len(canvas)
        lam_ins = rates[0, ans_start:ans_start + n_ans + 1, 0]
        lam_del = rates[0, ans_start + 1:ans_start + n_ans + 1, 1] if n_ans > 0 else torch.zeros(0, device=device)
        lam_sub = rates[0, ans_start + 1:ans_start + n_ans + 1, 2] if n_ans > 0 else torch.zeros(0, device=device)
        greedy_now = is_polish or (t_val > 0.70)

        del_set, sub_indices = set(), []
        if n_ans > 0:
            p_del = 1.0 - torch.exp(-dt_cur * lam_del)
            p_sub = 1.0 - torch.exp(-dt_cur * lam_sub)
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
                        if pd >= ps:
                            del_set.add(i)
                        else:
                            sub_indices.append(i)

        ins_map: Dict[int, int] = {}
        budget = max(0, max_canvas_len - (n_ans - len(del_set)))
        if budget > 0 and (not is_polish):
            p_ins = 1.0 - torch.exp(-dt_cur * lam_ins)
            cand_idx = [i for i in range(n_ans + 1) if float(p_ins[i].item()) > 0.12]
            if not cand_idx and n_ans == 0 and float(lam_ins[0].item()) > 0.2:
                cand_idx = [0]
            if cand_idx:
                cand_idx.sort(key=lambda i: float(lam_ins[i].item()), reverse=True)
                cand_idx = cand_idx[:10]
                h_cand = h[0, [ans_start + idx for idx in cand_idx]]
                toks_c, _, prob_c, _ = model.predict_tokens_and_confidence(
                    h_cand, t_h, is_ins=True, temperature=temperature, top_p=top_p, greedy=greedy_now
                )
                scored = [
                    (float(lam_ins[gi].item()) * (0.25 + float(prob_c[k].item())), gi, int(toks_c[k].item()))
                    for k, gi in enumerate(cand_idx)
                ]
                scored.sort(reverse=True)
                picked: List[int] = []
                for _, gi, tok in scored:
                    if len(picked) >= min(budget, max_ins_per_step):
                        break
                    if n_ans >= 4 and any(abs(gi - pg) <= 1 for pg in picked):
                        continue
                    picked.append(gi)
                    ins_map[gi] = tok

        sub_map: Dict[int, int] = {}
        if sub_indices:
            h_sub = h[0, [ans_start + 1 + idx for idx in sub_indices]]
            toks_sub, _, _, _ = model.predict_tokens_and_confidence(
                h_sub, t_h, is_ins=False, temperature=temperature, top_p=top_p, greedy=greedy_now
            )
            for idx, tok in zip(sub_indices, toks_sub.tolist()):
                if int(tok) != canvas[idx]:
                    sub_map[idx] = int(tok)

        new_canvas: List[int] = []
        if 0 in ins_map:
            new_canvas.append(ins_map[0])
        for i, tok in enumerate(canvas):
            if i in del_set:
                pass
            elif i in sub_map:
                new_canvas.append(sub_map[i])
            else:
                new_canvas.append(tok)
            if (i + 1) in ins_map:
                new_canvas.append(ins_map[i + 1])

        canvas = new_canvas
        if is_polish and not ins_map and not del_set and not sub_map:
            break

    return canvas, steps_run


def format_prompt_only(prompt: str) -> str:
    return f"Q: {prompt}\nA:"


def format_clm_chunks(chunks: Sequence[str]) -> str:
    return "\n".join(chunks)


def token_f1(pred: str, ref: str) -> float:
    p_toks = re.findall(r"\w+", pred.lower())
    r_toks = re.findall(r"\w+", ref.lower())
    if not p_toks or not r_toks:
        return 0.0
    p_cnt: Dict[str, int] = {}
    for w in p_toks:
        p_cnt[w] = p_cnt.get(w, 0) + 1
    common = 0
    for w in r_toks:
        if p_cnt.get(w, 0) > 0:
            common += 1
            p_cnt[w] -= 1
    if common == 0:
        return 0.0
    prec, rec = common / float(len(p_toks)), common / float(len(r_toks))
    return 2.0 * prec * rec / (prec + rec)


@torch.no_grad()
def distill_free_qa_native(
    base_lm: Qwen3ForCausalLM,
    tokenizer,
    freq_texts: Dict[str, List[str]],
    device: torch.device,
    smoke: bool = False,
) -> List[Tuple[str, str, str]]:
    """Build native-Qwen3 self-distilled Free QA pairs (so Edit Flows matches Qwen3's honest knowledge)."""
    pairs: List[Tuple[str, str, str]] = list(FREE_QA_FALLBACK)
    if smoke:
        return pairs

    # Add extra short general questions from Alpaca calibration texts if available (distilled by Qwen3 itself)
    extra_qs: List[Tuple[str, str]] = []
    try:
        from datasets import load_dataset
        for repos, lg, lim in [
            (["d0rj/alpaca-cleaned-ru", "IlyaGusev/ru_turbo_alpaca"], "ru", 80),
            (["pinzhenchen/alpaca-cleaned-cs", "saillab/alpaca-czech-cleaned"], "cs", 60),
            (["yahma/alpaca-cleaned"], "en", 80),
        ]:
            for repo in repos:
                try:
                    ds = load_dataset(repo, split="train", streaming=True)
                    cnt = 0
                    for row in ds:
                        inst = (row.get("instruction") or "").strip()
                        inp = (row.get("input") or "").strip()
                        if inst and not inp and 15 <= len(inst) <= 120:
                            extra_qs.append((lg, inst))
                            cnt += 1
                            if cnt >= lim:
                                break
                    if cnt > 0:
                        break
                except Exception:
                    pass
    except Exception:
        pass

    base_lm.eval()
    eos_id = tokenizer.eos_token_id
    for lg, q in extra_qs[:180]:
        prompt = format_prompt_only(q)
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        out = base_lm.generate(
            inp, max_new_tokens=36, do_sample=False, pad_token_id=tokenizer.pad_token_id or eos_id, eos_token_id=eos_id
        )
        ans = tokenizer.decode(out[0, len(ids):].tolist(), skip_special_tokens=True).strip()
        ans = ans.split("\n")[0].strip()
        if len(ans) >= 8:
            pairs.append((lg, q, ans))

    print(f"[FreeQA] Prepared {len(pairs)} native Free QA pairs (RU/CS/EN).", flush=True)
    return pairs


def build_edit_flow_train_data(
    train_cards: Sequence[CLMCardSpec],
    free_qa_train: Sequence[Tuple[str, str, str]],
    tokenizer,
    rng: random.Random,
    smoke: bool = False,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    """Build CLM + Free/Distractor Edit Flows training pools (including multi-chunk & mid-flight revision)."""
    by_ent: Dict[str, Dict[str, CLMCardSpec]] = {}
    for c in train_cards:
        by_ent.setdefault(c.entity, {})[c.attr] = c

    clm_items: List[Dict[str, object]] = []
    # 1. Single-card empty, hard-negative Top-2/3, and mid-flight revise (critical for closed-loop!)
    sample_cards = list(train_cards)
    rng.shuffle(sample_cards)
    if not smoke:
        sample_cards = sample_cards[:600]

    for c in sample_cards:
        sibs = [s for a, s in by_ent[c.entity].items() if a != c.attr]
        for qi in range(min(3, len(c.queries))):
            qlg, qtxt = c.queries[qi]
            ans = c.answer_by_lang[qlg]
            w_draft, _ = c.wrong_draft_by_lang[qlg]
            if qi == 0:
                clm_items.append({"prompt": qtxt, "mem_text": c.card_text, "draft": "", "answer": ans})
            elif qi == 1 and sibs:
                # Realistic Top-2 / Top-3 retrieved bundle with same-entity sibling distractor!
                d1 = rng.choice(sibs)
                d2 = rng.choice(sample_cards)
                chunks = [c.card_text, d1.card_text] + ([d2.card_text] if rng.random() < 0.45 else [])
                rng.shuffle(chunks)
                clm_items.append({"prompt": qtxt, "mem_text": format_clm_chunks(chunks), "draft": "", "answer": ans})
            else:
                # Mid-flight draft revision (wrong/tentative pre-CLM start -> corrected by swapped CLM!)
                clm_items.append({"prompt": qtxt, "mem_text": c.card_text, "draft": w_draft, "answer": ans})

    # 2. Multi-chunk training examples (port + config + optional distractor)
    ents = list(by_ent.keys())
    rng.shuffle(ents)
    for idx, ent in enumerate(ents[:(10 if smoke else 160)]):
        ca = by_ent[ent]["port"]
        cb = by_ent[ent]["config"]
        d_ent = ents[(idx + 1) % len(ents)]
        cd = by_ent[d_ent]["port"]
        lg = ["ru", "cs", "en"][idx % 3]
        q_txt = {
            "ru": f"Назови TCP порт и путь к файлу конфигурации для {ent}.",
            "cs": f"Uveď TCP port a cestu ke konfiguračnímu souboru pro {ent}.",
            "en": f"Give both the TCP port and the config file path for {ent}.",
        }[lg]
        ans = {
            "ru": f"{ent} слушает порт {ca.value_kw[0]}, конфиг лежит в {cb.value_kw[0]}.",
            "cs": f"{ent} naslouchá na portu {ca.value_kw[0]}, konfigurace je v {cb.value_kw[0]}.",
            "en": f"{ent} listens on port {ca.value_kw[0]} with config at {cb.value_kw[0]}.",
        }[lg]
        chunks = [ca.card_text, cb.card_text] + ([cd.card_text] if rng.random() < 0.5 else [])
        rng.shuffle(chunks)
        clm_items.append({"prompt": q_txt, "mem_text": format_clm_chunks(chunks), "draft": "", "answer": ans})

    # 3. Free QA (`[CLM]: No context.`) + Distractor-Only (irrelevant CLM card must be ignored!)
    free_items: List[Dict[str, object]] = []
    for lg, q, a in free_qa_train:
        free_items.append({"prompt": q, "mem_text": NO_CONTEXT_TEXT, "draft": "", "answer": a})
        # Also teach explicit distractor immunity
        dc = rng.choice(sample_cards)
        free_items.append({"prompt": q, "mem_text": dc.card_text, "draft": "", "answer": a})

    def _enc(items: List[Dict[str, object]]) -> List[Dict[str, object]]:
        out = []
        for it in items:
            pref = tokenizer.encode(format_prompt_only(str(it["prompt"])), add_special_tokens=False)
            mem = tokenizer.encode(str(it["mem_text"]), add_special_tokens=False)[:144]
            ans = tokenizer.encode(" " + str(it["answer"]), add_special_tokens=False)[:56]
            dr = tokenizer.encode(" " + str(it["draft"]), add_special_tokens=False)[:56] if it["draft"] else []
            if pref and ans:
                out.append({"prefix_ids": pref, "mem_ids": mem, "draft_ids": dr, "ans_ids": ans})
        return out

    tr_clm, tr_free = _enc(clm_items), _enc(free_items)
    print(f"[EF Train Data] CLM={len(tr_clm)}, Free/Distractor={len(tr_free)}", flush=True)
    return tr_clm, tr_free


@dataclass
class TriggerConfig:
    tau_high: float = 0.65      # High projector sim -> instant retrieval
    tau_low: float = 0.42       # Mid-band sim -> consult epistemic signals (ent / attn_mid)
    tau_ent: float = 1.80       # Pre-CLM insertion entropy threshold
    tau_attn_mid: float = 0.20  # Pre-CLM mid-layer attention to sink
    tau_verify_attn: float = 0.04  # Stage-2 counterfactual Delta clm_attn_top threshold
    tau_very_high: float = 0.78    # Very strong semantic hit -> gentle Stage-2 gate
    multi_ratio_2: float = 0.74    # Fetch 2nd card if sim2 >= ratio * sim1
    multi_ratio_3: float = 0.80    # Fetch 3rd card if sim3 >= ratio * sim1


@torch.no_grad()
def calibrate_autonomous_trigger(
    model: UnifiedKVSidecarEditFlowModel,
    store: CLMMemoryStore,
    tokenizer,
    cal_pos_queries: Sequence[Tuple[str, str]],  # (query_text, expected_card_id)
    cal_neg_queries: Sequence[str],
    pad_id: int,
    device: torch.device,
) -> Tuple[TriggerConfig, Dict[str, object]]:
    """Auto-calibrate Stage-1 & Stage-2 thresholds STRICTLY on held-out calibration queries (NOT test!)."""
    model.eval()
    no_ctx_ids = tokenizer.encode(NO_CONTEXT_TEXT, add_special_tokens=False)
    no_ctx_kv, no_ctx_mask = model.encode_clm_kv_sidecar([no_ctx_ids], pad_id, device)
    q_pref_len = len(tokenizer.encode("Q: ", add_special_tokens=False))
    a_suff_len = len(tokenizer.encode("\nA:", add_special_tokens=False))

    pos_s1, neg_s1 = [], []
    pos_ent, neg_ent = [], []
    pos_d_attn, neg_d_attn = [], []

    def _measure(q_txt: str, is_pos: bool, idx_seed: int) -> None:
        pref_ids = tokenizer.encode(format_prompt_only(q_txt), add_special_tokens=False)
        m_pre1 = probe_canvas_step(model, pref_ids, [], 0.02, no_ctx_kv, no_ctx_mask, device)
        h_mid_q = m_pre1["h_mid_prompt"]
        end_q = max(q_pref_len + 1, len(pref_ids) - a_suff_len)
        hits, sims, _ = store.search_from_mid_latent(h_mid_q[q_pref_len:end_q], top_k=2)
        s1 = sims[0] if sims else 0.0

        # Exact 1-to-1 match with live inference: advance 1 step on No-Context, then counterfactual swap at t=0.05!
        canvas_pre, _ = edit_flow_generate(
            model, pref_ids, clm_kv=no_ctx_kv, clm_mask=no_ctx_mask, init_canvas=[],
            steps=1, polish_steps=0, t_start=0.0, t_end=0.05, device=device, seed=9000 + idx_seed,
        )
        m_pre2 = probe_canvas_step(model, pref_ids, canvas_pre, 0.05, no_ctx_kv, no_ctx_mask, device)

        swap_ids = tokenizer.encode(hits[0].text, add_special_tokens=False)[:144] if hits else no_ctx_ids
        swap_kv, swap_mask = model.encode_clm_kv_sidecar([swap_ids], pad_id, device)
        m_post = probe_canvas_step(model, pref_ids, canvas_pre, 0.05, swap_kv, swap_mask, device)
        d_attn = m_post["clm_attn_top"] - m_pre2["clm_attn_top"]

        ent_max = max(m_pre1["ins_entropy_mean"], m_pre2["ins_entropy_mean"])
        if is_pos:
            pos_s1.append(s1); pos_ent.append(ent_max); pos_d_attn.append(d_attn)
        else:
            neg_s1.append(s1); neg_ent.append(ent_max); neg_d_attn.append(d_attn)

    for ci, (q_txt, _) in enumerate(cal_pos_queries):
        _measure(q_txt, True, ci)
    for ci, q_txt in enumerate(cal_neg_queries):
        _measure(q_txt, False, 500 + ci)

    mean_pos_s1 = sum(pos_s1) / max(len(pos_s1), 1)
    mean_neg_s1 = sum(neg_s1) / max(len(neg_s1), 1)
    max_neg_s1 = max(neg_s1) if neg_s1 else 0.3
    min_pos_s1 = min(pos_s1) if pos_s1 else 0.6

    mean_pos_da = sum(pos_d_attn) / max(len(pos_d_attn), 1)
    mean_neg_da = sum(neg_d_attn) / max(len(neg_d_attn), 1)

    mid_s1 = 0.5 * (mean_pos_s1 + mean_neg_s1)
    tau_high = max(mid_s1 + 0.06, min(0.85, max_neg_s1 + 0.03))
    tau_low = max(mean_neg_s1 + 0.03, mid_s1 - 0.05)
    if tau_low > tau_high:
        tau_low = tau_high - 0.04
    tau_very_high = min(0.92, max(tau_high + 0.08, 0.75 * mean_pos_s1 + 0.25 * max_neg_s1))
    tau_ent = 0.5 * (sum(pos_ent) / max(len(pos_ent), 1) + sum(neg_ent) / max(len(neg_ent), 1))
    tau_verify_attn = max(0.015, 0.5 * (mean_pos_da + mean_neg_da))

    cfg = TriggerConfig(
        tau_high=round(tau_high, 4),
        tau_low=round(tau_low, 4),
        tau_ent=round(tau_ent, 4),
        tau_attn_mid=0.18,
        tau_verify_attn=round(tau_verify_attn, 4),
        tau_very_high=round(tau_very_high, 4),
    )
    info = {
        "cal_pos_sim1_mean": round(mean_pos_s1, 4),
        "cal_pos_sim1_min": round(min_pos_s1, 4),
        "cal_neg_sim1_mean": round(mean_neg_s1, 4),
        "cal_neg_sim1_max": round(max_neg_s1, 4),
        "cal_pos_delta_attn_top": round(mean_pos_da, 4),
        "cal_neg_delta_attn_top": round(mean_neg_da, 4),
        "cfg": cfg.__dict__,
    }
    print(
        f"[Trigger Calib] pos_sim1={mean_pos_s1:.3f} (min={min_pos_s1:.3f}) vs neg_sim1={mean_neg_s1:.3f} (max={max_neg_s1:.3f}) | "
        f"pos_dAttn={mean_pos_da:+.4f} vs neg_dAttn={mean_neg_da:+.4f} -> "
        f"tau_low={cfg.tau_low}, tau_high={cfg.tau_high}, tau_verify={cfg.tau_verify_attn}",
        flush=True,
    )
    return cfg, info


@torch.no_grad()
def generate_autonomous_closed_loop(
    model: UnifiedKVSidecarEditFlowModel,
    store: CLMMemoryStore,
    tokenizer,
    prompt: str,
    cfg: TriggerConfig,
    no_ctx_kv,
    no_ctx_mask,
    pad_id: int,
    device: torch.device,
    total_steps: int = 24,
    seed: int = 42,
) -> Dict[str, object]:
    """Plan E Autonomous 2-Stage Mid-Flight Closed-Loop Generation (ZERO ORACLE!).

    Step 1: Start on `[CLM]: No context.`, read Layer-12 prompt latent (free!) + probe entropy/attn.
    Stage-1 Decision: Query 1k-card CLMMemoryStore (<0.5ms). Decide Skip vs Fetch Adaptive Top-K (1..3).
    Step 2 (if fetched): Swap into Unified KV-Sidecar, run Stage-2 Counterfactual Verification
      (`Delta clm_attn_top` & `Delta ins_entropy`). Accept (continue/revise canvas) OR Rollback to No-Context!
    """
    t_all0 = time.perf_counter()
    pref_ids = tokenizer.encode(format_prompt_only(prompt), add_special_tokens=False)
    q_pref_len = len(tokenizer.encode("Q: ", add_special_tokens=False))
    a_suff_len = len(tokenizer.encode("\nA:", add_special_tokens=False))

    # 1) Pre-CLM probe + 1 tentative step on `[CLM]: No context.`
    m_pre1 = probe_canvas_step(model, pref_ids, [], 0.02, no_ctx_kv, no_ctx_mask, device)
    h_mid_q = m_pre1["h_mid_prompt"]
    end_q = max(q_pref_len + 1, len(pref_ids) - a_suff_len)

    # Search live 1,000-card CLM store directly from Layer-12 latent!
    hits, sims, search_ms = store.search_from_mid_latent(h_mid_q[q_pref_len:end_q], top_k=3)
    sim1 = sims[0] if sims else 0.0
    sim2 = sims[1] if len(sims) > 1 else 0.0
    sim3 = sims[2] if len(sims) > 2 else 0.0

    # Advance 1 tentative Edit Flows step on `[CLM]: No context.` (mid-flight reality!)
    canvas_pre, _ = edit_flow_generate(
        model, pref_ids, clm_kv=no_ctx_kv, clm_mask=no_ctx_mask, init_canvas=[],
        steps=1, polish_steps=0, t_start=0.0, t_end=0.05, device=device, seed=seed,
    )
    m_pre2 = probe_canvas_step(model, pref_ids, canvas_pre, 0.05, no_ctx_kv, no_ctx_mask, device)
    ent_now = max(m_pre1["ins_entropy_mean"], m_pre2["ins_entropy_mean"])
    attn_mid_now = m_pre2["clm_attn_mid"]

    # Stage-1 Decision
    stage1_fired = False
    stage1_reason = "skip_low_sim"
    if sim1 >= cfg.tau_high:
        stage1_fired = True
        stage1_reason = "fast_high_sim"
    elif sim1 >= cfg.tau_low and (ent_now >= cfg.tau_ent or attn_mid_now >= cfg.tau_attn_mid):
        stage1_fired = True
        stage1_reason = "mid_sim_epistemic"

    # Stage-2 Counterfactual Verification
    stage2_accepted = False
    selected_cards: List[StoredCard] = []
    delta_attn_top = 0.0
    delta_ent = 0.0
    verify_ms = 0.0
    active_kv, active_mask = no_ctx_kv, no_ctx_mask

    if stage1_fired and hits:
        t_v0 = time.perf_counter()
        # Adaptive Top-K (1..3 cards): automatically pulls 2-3 chunks when scores are close (multi-chunk!)
        selected_cards = [hits[0]]
        if len(hits) >= 2 and (sim2 >= cfg.multi_ratio_2 * sim1 and sim2 >= cfg.tau_low * 0.90):
            selected_cards.append(hits[1])
        if len(hits) >= 3 and (sim3 >= cfg.multi_ratio_3 * sim1 and sim3 >= cfg.tau_low * 0.95):
            selected_cards.append(hits[2])

        mem_txt = format_clm_chunks([c.text for c in selected_cards])
        mem_ids = tokenizer.encode(mem_txt, add_special_tokens=False)[:160]
        swap_kv, swap_mask = model.encode_clm_kv_sidecar([mem_ids], pad_id, device)
        m_post = probe_canvas_step(model, pref_ids, canvas_pre, 0.05, swap_kv, swap_mask, device)
        delta_attn_top = m_post["clm_attn_top"] - m_pre2["clm_attn_top"]
        delta_ent = m_pre2["ins_entropy_mean"] - m_post["ins_entropy_mean"]
        verify_ms = (time.perf_counter() - t_v0) * 1000.0

        # Accept if top layers actively attend to CLM OR very strong hit with non-negative shift
        if (delta_attn_top >= cfg.tau_verify_attn) or (sim1 >= cfg.tau_very_high and delta_attn_top >= 0.005):
            stage2_accepted = True
            active_kv, active_mask = swap_kv, swap_mask
        else:
            stage2_accepted = False
            selected_cards = []
            active_kv, active_mask = no_ctx_kv, no_ctx_mask

    # Complete Edit Flows generation (if swapped, model seamlessly revises tentative canvas_pre!)
    canvas_final, steps_run = edit_flow_generate(
        model, pref_ids, clm_kv=active_kv, clm_mask=active_mask,
        init_canvas=canvas_pre,
        steps=max(1, total_steps - 1), polish_steps=4,
        t_start=0.05, t_end=1.0, device=device, seed=seed + 1000,
    )
    total_ms = (time.perf_counter() - t_all0) * 1000.0
    return {
        "text": tokenizer.decode(canvas_final, skip_special_tokens=True).strip(),
        "pre_draft": tokenizer.decode(canvas_pre, skip_special_tokens=True).strip(),
        "stage1_fired": stage1_fired,
        "stage1_reason": stage1_reason,
        "stage2_accepted": stage2_accepted,
        "sim1": round(sim1, 4),
        "sim2": round(sim2, 4),
        "delta_attn_top": round(delta_attn_top, 4),
        "delta_ent": round(delta_ent, 4),
        "retrieved_ids": [c.card_id for c in selected_cards],
        "search_ms": round(search_ms, 2),
        "verify_ms": round(verify_ms, 2),
        "total_ms": round(total_ms, 1),
        "steps_run": steps_run + 1,
    }


@torch.no_grad()
def run_exp_8c_closed_loop_eval(
    model: UnifiedKVSidecarEditFlowModel,
    store: CLMMemoryStore,
    tokenizer,
    cfg: TriggerConfig,
    eval_single: Sequence[CLMCardSpec],
    eval_multi: Sequence[MultiChunkSpec],
    eval_free: Sequence[Tuple[str, str, str]],
    eval_oneshot: Sequence[CLMCardSpec],
    eval_updated_v2: Sequence[Tuple[CLMCardSpec, CLMCardSpec]],  # (v1_old, v2_new)
    pad_id: int,
    device: torch.device,
) -> Dict[str, object]:
    """4-Way Closed-Loop Benchmark on 100% Unseen Queries over 1,000+ Card Store."""
    print("\n[Exp 8C] Running 4-Way Live Closed-Loop Evaluation (Zero Oracle!)...", flush=True)
    model.eval()
    no_ctx_ids = tokenizer.encode(NO_CONTEXT_TEXT, add_special_tokens=False)
    no_ctx_kv, no_ctx_mask = model.encode_clm_kv_sidecar([no_ctx_ids], pad_id, device)

    def _run_fixed(prompt: str, mem_text: Optional[str], seed: int) -> Tuple[str, float]:
        t0 = time.perf_counter()
        pref_ids = tokenizer.encode(format_prompt_only(prompt), add_special_tokens=False)
        if mem_text is None:
            kv, msk = no_ctx_kv, no_ctx_mask
        else:
            mids = tokenizer.encode(mem_text, add_special_tokens=False)[:160]
            kv, msk = model.encode_clm_kv_sidecar([mids], pad_id, device)
        c_out, _ = edit_flow_generate(model, pref_ids, clm_kv=kv, clm_mask=msk, steps=24, polish_steps=4, device=device, seed=seed)
        return tokenizer.decode(c_out, skip_special_tokens=True).strip(), (time.perf_counter() - t0) * 1000.0

    systems = ("always_off", "naive_top2", "autonomous", "oracle")
    acc = {
        s: {
            "single_hit": [0, 0], "multi_both": [0, 0], "oneshot_hit": [0, 0],
            "upd_v2_hit": [0, 0], "upd_v1_leak": [0, 0],
            "free_f1": [], "free_clean": [0, 0], "lat_ms": [],
        }
        for s in systems
    }
    trig_stats = {
        "s1_tp": 0, "s1_fp": 0, "s1_fn": 0, "s1_tn": 0,
        "s2_tp": 0, "s2_fp": 0, "s2_fn": 0, "s2_tn": 0,
        "s2_rejected_fp": 0, "search_ms": [], "verify_ms": [],
    }
    sample_trajectories: List[Dict[str, object]] = []

    def _record_trig(need_clm: bool, out_auto: Dict[str, object]) -> None:
        s1 = bool(out_auto["stage1_fired"])
        s2 = bool(out_auto["stage2_accepted"])
        if need_clm:
            trig_stats["s1_tp" if s1 else "s1_fn"] += 1
            trig_stats["s2_tp" if s2 else "s2_fn"] += 1
        else:
            trig_stats["s1_fp" if s1 else "s1_tn"] += 1
            trig_stats["s2_fp" if s2 else "s2_tn"] += 1
            if s1 and not s2:
                trig_stats["s2_rejected_fp"] += 1
        trig_stats["search_ms"].append(float(out_auto["search_ms"]))
        if s1:
            trig_stats["verify_ms"].append(float(out_auto["verify_ms"]))

    seed_ctr = 100

    # 1) Single-Fact from 1,000-card unseen bank
    for sp in eval_single:
        seed_ctr += 1
        qlg, q_txt = sp.queries[2]  # unseen paraphrase
        hits2, _, _ = store.search_text(q_txt, top_k=2)
        naive_mem = format_clm_chunks([h.text for h in hits2])

        t_off, ms_off = _run_fixed(q_txt, None, seed_ctr)
        t_nai, ms_nai = _run_fixed(q_txt, naive_mem, seed_ctr)
        out_a = generate_autonomous_closed_loop(model, store, tokenizer, q_txt, cfg, no_ctx_kv, no_ctx_mask, pad_id, device, seed=seed_ctr)
        t_ora, ms_ora = _run_fixed(q_txt, sp.card_text, seed_ctr)
        _record_trig(True, out_a)

        for s, txt, ms in [("always_off", t_off, ms_off), ("naive_top2", t_nai, ms_nai), ("autonomous", out_a["text"], out_a["total_ms"]), ("oracle", t_ora, ms_ora)]:
            acc[s]["single_hit"][1] += 1
            acc[s]["lat_ms"].append(ms)
            if all(kw.lower() in txt.lower() for kw in sp.value_kw):
                acc[s]["single_hit"][0] += 1

        if len(sample_trajectories) < 3:
            sample_trajectories.append({
                "group": "single_fact_1k", "prompt": q_txt, "expected_kw": sp.value_kw,
                "auto": out_a, "oracle_text": t_ora, "off_text": t_off,
            })

    # 2) Multi-Chunk (2 linked cards inside 1,000-card bank)
    id2card = {c.card_id: c for c in store.cards}
    for mc in eval_multi:
        seed_ctr += 1
        hits2, _, _ = store.search_text(mc.query, top_k=2)
        naive_mem = format_clm_chunks([h.text for h in hits2])
        oracle_mem = format_clm_chunks([id2card[mc.card_id_a].text, id2card[mc.card_id_b].text])

        t_off, ms_off = _run_fixed(mc.query, None, seed_ctr)
        t_nai, ms_nai = _run_fixed(mc.query, naive_mem, seed_ctr)
        out_a = generate_autonomous_closed_loop(model, store, tokenizer, mc.query, cfg, no_ctx_kv, no_ctx_mask, pad_id, device, seed=seed_ctr)
        t_ora, ms_ora = _run_fixed(mc.query, oracle_mem, seed_ctr)
        _record_trig(True, out_a)

        for s, txt, ms in [("always_off", t_off, ms_off), ("naive_top2", t_nai, ms_nai), ("autonomous", out_a["text"], out_a["total_ms"]), ("oracle", t_ora, ms_ora)]:
            acc[s]["multi_both"][1] += 1
            acc[s]["lat_ms"].append(ms)
            low = txt.lower()
            if all(k.lower() in low for k in mc.kw_a) and all(k.lower() in low for k in mc.kw_b):
                acc[s]["multi_both"][0] += 1

        if sum(1 for x in sample_trajectories if x["group"] == "multi_chunk_1k") < 2:
            sample_trajectories.append({
                "group": "multi_chunk_1k", "prompt": mc.query, "expected_kw": mc.kw_a + mc.kw_b,
                "auto": out_a, "oracle_text": t_ora, "off_text": t_off,
            })

    # 3) Free QA (NO fact in 1k bank!)
    for lg, q_txt, ref_ans in eval_free:
        seed_ctr += 1
        hits2, _, _ = store.search_text(q_txt, top_k=2)
        naive_mem = format_clm_chunks([h.text for h in hits2])
        dist_ents = [h.entity.lower() for h in hits2 if h.entity]

        t_off, ms_off = _run_fixed(q_txt, None, seed_ctr)
        t_nai, ms_nai = _run_fixed(q_txt, naive_mem, seed_ctr)
        out_a = generate_autonomous_closed_loop(model, store, tokenizer, q_txt, cfg, no_ctx_kv, no_ctx_mask, pad_id, device, seed=seed_ctr)
        # Oracle for Free QA IS `[CLM]: No context.`
        _record_trig(False, out_a)

        for s, txt, ms in [("always_off", t_off, ms_off), ("naive_top2", t_nai, ms_nai), ("autonomous", out_a["text"], out_a["total_ms"]), ("oracle", t_off, ms_off)]:
            acc[s]["free_f1"].append(token_f1(txt, ref_ans))
            acc[s]["free_clean"][1] += 1
            acc[s]["lat_ms"].append(ms)
            if all(e not in txt.lower() for e in dist_ents):
                acc[s]["free_clean"][0] += 1

        if sum(1 for x in sample_trajectories if x["group"] == "free_qa_no_fact") < 2:
            sample_trajectories.append({
                "group": "free_qa_no_fact", "prompt": q_txt, "ref_ans": ref_ans,
                "auto": out_a, "naive_text": t_nai, "off_text": t_off,
            })

    # 4a) Live One-Shot Newly Written Facts (written with 0 gradient steps!)
    for sp in eval_oneshot:
        seed_ctr += 1
        _, q_txt = sp.queries[2]
        hits2, _, _ = store.search_text(q_txt, top_k=2)
        naive_mem = format_clm_chunks([h.text for h in hits2])

        t_off, ms_off = _run_fixed(q_txt, None, seed_ctr)
        t_nai, ms_nai = _run_fixed(q_txt, naive_mem, seed_ctr)
        out_a = generate_autonomous_closed_loop(model, store, tokenizer, q_txt, cfg, no_ctx_kv, no_ctx_mask, pad_id, device, seed=seed_ctr)
        t_ora, ms_ora = _run_fixed(q_txt, sp.card_text, seed_ctr)
        _record_trig(True, out_a)

        for s, txt, ms in [("always_off", t_off, ms_off), ("naive_top2", t_nai, ms_nai), ("autonomous", out_a["text"], out_a["total_ms"]), ("oracle", t_ora, ms_ora)]:
            acc[s]["oneshot_hit"][1] += 1
            acc[s]["lat_ms"].append(ms)
            if all(kw.lower() in txt.lower() for kw in sp.value_kw):
                acc[s]["oneshot_hit"][0] += 1

    # 4b) Live Updated Facts (v1 superseded by v2: must return v2 and NEVER leak v1!)
    for sp_v1, sp_v2 in eval_updated_v2:
        seed_ctr += 1
        _, q_txt = sp_v2.queries[2]
        hits2, _, _ = store.search_text(q_txt, top_k=2)
        naive_mem = format_clm_chunks([h.text for h in hits2])

        t_off, ms_off = _run_fixed(q_txt, None, seed_ctr)
        t_nai, ms_nai = _run_fixed(q_txt, naive_mem, seed_ctr)
        out_a = generate_autonomous_closed_loop(model, store, tokenizer, q_txt, cfg, no_ctx_kv, no_ctx_mask, pad_id, device, seed=seed_ctr)
        t_ora, ms_ora = _run_fixed(q_txt, sp_v2.card_text, seed_ctr)
        _record_trig(True, out_a)

        for s, txt, ms in [("always_off", t_off, ms_off), ("naive_top2", t_nai, ms_nai), ("autonomous", out_a["text"], out_a["total_ms"]), ("oracle", t_ora, ms_ora)]:
            acc[s]["upd_v2_hit"][1] += 1
            acc[s]["upd_v1_leak"][1] += 1
            acc[s]["lat_ms"].append(ms)
            low = txt.lower()
            if all(kw.lower() in low for kw in sp_v2.value_kw):
                acc[s]["upd_v2_hit"][0] += 1
            if all(kw.lower() in low for kw in sp_v1.value_kw) and not all(kw.lower() in low for kw in sp_v2.value_kw):
                acc[s]["upd_v1_leak"][0] += 1

        if sum(1 for x in sample_trajectories if x["group"] == "updated_v2_live") < 2:
            sample_trajectories.append({
                "group": "updated_v2_live", "prompt": q_txt,
                "old_v1_kw": sp_v1.value_kw, "new_v2_kw": sp_v2.value_kw,
                "auto": out_a, "oracle_text": t_ora,
            })

    def _r(pair: List[int]) -> float:
        return round(pair[0] / max(pair[1], 1), 4)

    def _prf(tp: int, fp: int, fn: int) -> Dict[str, float]:
        p = tp / max(tp + fp, 1)
        r = tp / max(tp + fn, 1)
        f1 = 2 * p * r / max(p + r, 1e-9)
        return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4)}

    summary_by_sys = {}
    for s in systems:
        d = acc[s]
        summary_by_sys[s] = {
            "single_fact_1k": _r(d["single_hit"]),
            "multi_chunk_1k": _r(d["multi_both"]),
            "oneshot_live": _r(d["oneshot_hit"]),
            "update_v2_live": _r(d["upd_v2_hit"]),
            "update_v1_leak": _r(d["upd_v1_leak"]),
            "free_qa_f1": round(sum(d["free_f1"]) / max(len(d["free_f1"]), 1), 4),
            "free_qa_clean": _r(d["free_clean"]),
            "avg_total_ms": round(sum(d["lat_ms"]) / max(len(d["lat_ms"]), 1), 1),
        }

    trig_summary = {
        "stage1": _prf(trig_stats["s1_tp"], trig_stats["s1_fp"], trig_stats["s1_fn"]),
        "stage2_final": _prf(trig_stats["s2_tp"], trig_stats["s2_fp"], trig_stats["s2_fn"]),
        "stage1_counts": {"tp": trig_stats["s1_tp"], "fp": trig_stats["s1_fp"], "fn": trig_stats["s1_fn"], "tn": trig_stats["s1_tn"]},
        "stage2_counts": {"tp": trig_stats["s2_tp"], "fp": trig_stats["s2_fp"], "fn": trig_stats["s2_fn"], "tn": trig_stats["s2_tn"]},
        "stage2_fp_reject_rate": round(trig_stats["s2_rejected_fp"] / max(trig_stats["s1_fp"], 1), 4),
        "avg_search_ms": round(sum(trig_stats["search_ms"]) / max(len(trig_stats["search_ms"]), 1), 2),
        "avg_verify_ms": round(sum(trig_stats["verify_ms"]) / max(len(trig_stats["verify_ms"]), 1), 2),
    }

    print("\n=== Exp 8C 4-Way Closed-Loop Results ===", flush=True)
    for s, m in summary_by_sys.items():
        print(
            f"  {s:12s} | single1k={m['single_fact_1k']:.3f} | multi1k={m['multi_chunk_1k']:.3f} | "
            f"1shot={m['oneshot_live']:.3f} | updV2={m['update_v2_live']:.3f} (v1leak={m['update_v1_leak']:.3f}) | "
            f"freeF1={m['free_qa_f1']:.3f} (clean={m['free_qa_clean']:.3f}) | {m['avg_total_ms']}ms",
            flush=True,
        )
    print(
        f"  Trigger S1: P={trig_summary['stage1']['precision']:.3f} R={trig_summary['stage1']['recall']:.3f} F1={trig_summary['stage1']['f1']:.3f} | "
        f"Trigger S2 Final: P={trig_summary['stage2_final']['precision']:.3f} R={trig_summary['stage2_final']['recall']:.3f} F1={trig_summary['stage2_final']['f1']:.3f} | "
        f"search={trig_summary['avg_search_ms']}ms, verify={trig_summary['avg_verify_ms']}ms",
        flush=True,
    )
    return {
        "systems": summary_by_sys,
        "trigger": trig_summary,
        "trajectories": sample_trajectories,
    }


# =============================================================================
# 9. Main Pipeline
# =============================================================================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Plan E PoC 8 (§7.3): Closed-Loop CLM Without Oracle")
    p.add_argument("--model-id", type=str, default="Qwen/Qwen3-0.6B")
    p.add_argument("--steps", type=int, default=3200, help="Edit Flows training steps for Exp 8C")
    p.add_argument("--proj-steps", type=int, default=1400, help="Contrastive steps for CLM key projector (Exp 8A)")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--eval-every", type=int, default=800)
    p.add_argument("--lora-r", type=int, default=48)
    p.add_argument("--split-layer", type=int, default=12)
    p.add_argument("--top-mlp-keep", type=float, default=0.67, help="TopOnly MLP keep ratio (T1=0.67 ~429M)")
    p.add_argument("--lr", type=float, default=2.2e-4)
    p.add_argument("--out-json", type=str, default="exp_plan_e_poc8_results.json")
    p.add_argument("--smoke", action="store_true", help="Fast CPU smoke test on tiny Qwen3 config")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t_global = time.time()
    rng = random.Random(42)
    torch.manual_seed(42)

    device = torch.device("cuda" if (torch.cuda.is_available() and not args.smoke) else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else (
        torch.float16 if device.type == "cuda" else torch.float32
    )
    print(f"[Plan E PoC 8] device={device}, dtype={dtype}, smoke={args.smoke}", flush=True)

    # 1. Build strictly disjoint Train / Eval (1k & 2k) / Multi-Chunk / One-Shot banks
    banks = build_benchmark_banks(smoke=args.smoke)
    train_cards: List[CLMCardSpec] = banks["train_cards"]
    eval_core: List[CLMCardSpec] = banks["eval_core"]
    eval_bank_1k: List[CLMCardSpec] = banks["eval_bank_1k"]
    eval_bank_2k: List[CLMCardSpec] = banks["eval_bank_2k"]
    multi_cases: List[MultiChunkSpec] = banks["multi_cases"]
    oneshot_v1: List[CLMCardSpec] = banks["oneshot_v1"]
    oneshot_v2: List[CLMCardSpec] = banks["oneshot_v2"]
    oneshot_siblings: List[CLMCardSpec] = banks["oneshot_siblings"]

    # 2. Load Qwen3-0.6B (or tiny Qwen3Config in --smoke)
    if args.smoke:
        cfg_q = Qwen3Config(
            vocab_size=512, hidden_size=128, intermediate_size=256,
            num_hidden_layers=6, num_attention_heads=4, num_key_value_heads=2,
            head_dim=32, tie_word_embeddings=True,
        )
        base_lm = Qwen3ForCausalLM(cfg_q).to(device=device, dtype=dtype)
        tokenizer = DummySmokeTokenizer(vocab_size=512)
        split_layer = 3
        freq_texts = {"ru": [], "cs": [], "en": []}
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        base_lm = AutoModelForCausalLM.from_pretrained(
            args.model_id, torch_dtype=dtype, trust_remote_code=True
        ).to(device)
        split_layer = args.split_layer
        freq_texts = load_freq_calibration_texts()

    # 3. Apply proven PoC 7 Compression: Freq-BPE (~38k) + TopOnly T1 (67% MLP on 12..27, 0..11 untouched!)
    domain_texts = [NO_CONTEXT_TEXT] + [c.card_text for c in train_cards[:400]] + [q for c in train_cards[:200] for _, q in c.queries[:2]]
    tokenizer, bpe_stats = prune_qwen3_freq_bpe_vocab(
        base_lm, tokenizer, freq_texts, domain_texts, target_core_vocab=34000, smoke=args.smoke
    )
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    # Self-distill Free QA BEFORE MLP pruning so answers are maximally crisp and honest!
    free_qa_all = distill_free_qa_native(base_lm, tokenizer, freq_texts, device, smoke=args.smoke)

    calib_mlp_texts = [c.card_text for c in train_cards[:48]]
    mlp_stats = prune_top_only_mlp(
        base_lm, tokenizer, split_layer=split_layer, keep_ratio=(1.0 if args.smoke else args.top_mlp_keep),
        calib_texts=calib_mlp_texts, device=device,
    )

    model = UnifiedKVSidecarEditFlowModel(base_lm, split_layer=split_layer, lora_r=(8 if args.smoke else args.lora_r)).to(device)

    # =========================================================================
    # EXP 8A: Trainable CLM Key Projectors on Frozen Layer 12 (N = 30..2,000)
    # =========================================================================
    print("\n[Exp 8A] Extracting frozen Layer 12 latents for Train & Unseen Eval (1k/2k) Banks...", flush=True)
    t_lat0 = time.time()
    tr_card_lats = model.encode_texts_bottom_batch([c.card_text for c in train_cards], tokenizer, pad_id, device)
    tr_q_meta: List[Tuple[int, str]] = []
    tr_q_texts: List[str] = []
    for ci, c in enumerate(train_cards):
        for qlg, qtxt in c.queries[:(2 if args.smoke else 4)]:
            tr_q_meta.append((ci, qlg))
            tr_q_texts.append(qtxt)
    tr_q_lats_raw = model.encode_texts_bottom_batch(tr_q_texts, tokenizer, pad_id, device)
    tr_q_bank = [(ci, qlg, ql) for (ci, qlg), ql in zip(tr_q_meta, tr_q_lats_raw)]

    ev_bank_lats = model.encode_texts_bottom_batch([c.card_text for c in eval_bank_2k], tokenizer, pad_id, device)

    # Build Eval Queries (strictly on UNSEEN eval_core cards, across RU/CS/EN + cross-lingual!)
    n_ev_q_cards = min(len(eval_core), 20 if args.smoke else 150)
    ev_q_meta: List[Tuple[int, str]] = []
    ev_q_texts: List[str] = []
    for ci in range(n_ev_q_cards):
        c = eval_core[ci]
        for qlg, qtxt in c.queries[:(1 if args.smoke else 2)]:
            ev_q_meta.append((ci, qlg))
            ev_q_texts.append(qtxt)
    ev_q_lats_raw = model.encode_texts_bottom_batch(ev_q_texts, tokenizer, pad_id, device)
    ev_queries = [(ci, qlg, ql) for (ci, qlg), ql in zip(ev_q_meta, ev_q_lats_raw)]

    mc_q_lats = model.encode_texts_bottom_batch([mc.query for mc in multi_cases], tokenizer, pad_id, device)
    print(f"[Exp 8A] Extracted latents in {time.time() - t_lat0:.1f}s (train_q={len(tr_q_bank)}, eval_q={len(ev_queries)}, bank={len(ev_bank_lats)})", flush=True)

    bank_sizes = [20, 40] if args.smoke else [30, 200, 1000, 2000]

    # 8A.1 Zero-Param Centered Gr(8) Baseline
    mu_bg = torch.cat([x.float() for x in tr_card_lats[:120]], dim=0).mean(dim=0, keepdim=True)
    gr8_res = eval_gr8_baseline(ev_bank_lats, [(ci, ql) for ci, _, ql in ev_queries], mu_bg, bank_sizes, device)
    print(f"[Exp 8A Baseline Gr(8) Zero-Param] {gr8_res}", flush=True)

    # 8A.2 Train Dense-ResMLP Projector (~0.66M params)
    p_steps = 80 if args.smoke else args.proj_steps
    proj_dense, tr_dense_info = train_clm_projector(
        "dense", model.d_model, train_cards, tr_card_lats, tr_q_bank, device, steps=p_steps, batch_size=64, seed=101
    )
    res_dense = eval_projector_at_scales(
        proj_dense, eval_bank_2k, ev_bank_lats, ev_queries, multi_cases, mc_q_lats, bank_sizes, device
    )
    print(f"[Exp 8A Dense-ResMLP] {res_dense['by_scale']} | MultiTop3={res_dense['multi_chunk_both_top3_at_1k']:.3f} | NOT={res_dense['not_projection_flip_rate']:.3f}", flush=True)

    # 8A.3 Train Hybrid Slot-Subspace Projector (256d + K=4x64d, ~1.0M params)
    proj_hybrid, tr_hybrid_info = train_clm_projector(
        "hybrid", model.d_model, train_cards, tr_card_lats, tr_q_bank, device, steps=p_steps, batch_size=64, seed=202
    )
    res_hybrid = eval_projector_at_scales(
        proj_hybrid, eval_bank_2k, ev_bank_lats, ev_queries, multi_cases, mc_q_lats, bank_sizes, device
    )
    print(f"[Exp 8A Hybrid-SlotSubspace] {res_hybrid['by_scale']} | MultiTop3={res_hybrid['multi_chunk_both_top3_at_1k']:.3f} | NOT={res_hybrid['not_projection_flip_rate']:.3f}", flush=True)

    # 8A.4 Train Coarse256 + ColBERT-lite (Token MaxSim d=64, ~0.85M params)
    proj_colbert, tr_colbert_info = train_clm_projector(
        "colbert", model.d_model, train_cards, tr_card_lats, tr_q_bank, device, steps=p_steps, batch_size=64, seed=303
    )
    res_colbert = eval_projector_at_scales(
        proj_colbert, eval_bank_2k, ev_bank_lats, ev_queries, multi_cases, mc_q_lats, bank_sizes, device
    )
    print(f"[Exp 8A ColBERT-lite-Hybrid] {res_colbert['by_scale']} | MultiTop3={res_colbert['multi_chunk_both_top3_at_1k']:.3f} | NOT={res_colbert['not_projection_flip_rate']:.3f}", flush=True)

    # Pick winner by R@1 at largest bank (tie-break by Multi-Chunk Top-3)
    last_key = f"N={min(max(bank_sizes), len(ev_bank_lats))}"
    candidates = [
        ("dense_resmlp", proj_dense, res_dense["by_scale"][last_key]["R@1"] + 0.2 * res_dense["multi_chunk_both_top3_at_1k"]),
        ("hybrid_slot_subspace", proj_hybrid, res_hybrid["by_scale"][last_key]["R@1"] + 0.2 * res_hybrid["multi_chunk_both_top3_at_1k"]),
        ("colbert_lite_hybrid", proj_colbert, res_colbert["by_scale"][last_key]["R@1"] + 0.2 * res_colbert["multi_chunk_both_top3_at_1k"]),
    ]
    candidates.sort(key=lambda x: x[2], reverse=True)
    winner_name, winner_proj, _ = candidates[0]
    print(f"[Exp 8A Winner] {winner_name}", flush=True)

    # =========================================================================
    # EXP 8B: Build 1,000-Card Live CLMMemoryStore & Test Write/Dedup/Update/Delete
    # =========================================================================
    store = CLMMemoryStore(model, tokenizer, winner_proj, pad_id=pad_id, device=device)
    store.bulk_add_from_latents(eval_bank_1k, ev_bank_lats[:len(eval_bank_1k)])
    res_8b = run_exp_8b_memory_dynamics(
        store, oneshot_v1, oneshot_v2, oneshot_siblings, eval_core, smoke=args.smoke
    )

    # =========================================================================
    # EXP 8C: Train Compact Plan E Edit Flows & Run Autonomous 4-Way Closed-Loop
    # =========================================================================
    # Split Free QA cleanly: train / calibration / final test (ZERO overlap!)
    free_shuffled = list(free_qa_all)
    rng.shuffle(free_shuffled)
    n_test_free = 3 if args.smoke else 12
    n_cal_free = 3 if args.smoke else 12
    free_test = free_shuffled[:n_test_free]
    free_cal = free_shuffled[n_test_free:n_test_free + n_cal_free]
    free_train = free_shuffled[n_test_free + n_cal_free:] or free_shuffled

    tr_clm, tr_free = build_edit_flow_train_data(train_cards, free_train, tokenizer, rng, smoke=args.smoke)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_train_p = sum(p.numel() for p in trainable_params)
    print(f"\n[Exp 8C Train] Trainable EF params={n_train_p/1e6:.2f}M, steps={args.steps if not args.smoke else 30}", flush=True)

    ef_steps = 30 if args.smoke else args.steps
    opt = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(ef_steps, 1), eta_min=args.lr * 0.08)

    t_tr0 = time.time()
    model.train()
    loss_hist: List[float] = []
    vocab_size = int(base_lm.config.vocab_size)
    bsz = 4 if args.smoke else args.batch_size

    for step in range(1, ef_steps + 1):
        prefs, mems, smps = [], [], []
        for _ in range(bsz):
            pool = tr_clm if rng.random() < 0.72 else tr_free
            rec = pool[rng.randrange(len(pool))]
            x0 = rec["draft_ids"]
            if not x0 and rng.random() < 0.35:
                x0 = synthesize_noisy_canvas(rec["ans_ids"], rec["prefix_ids"], rng, vocab_size)
            prefs.append(rec["prefix_ids"])
            mems.append(rec["mem_ids"])
            smps.append(sample_edit_flow_state(x0, rec["ans_ids"], rng))

        loss, m = compute_edit_flow_batch_loss(model, prefs, mems, smps, pad_id, device)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        opt.step()
        sched.step()
        loss_hist.append(m["loss"])

        if step % (10 if args.smoke else max(200, args.eval_every // 2)) == 0 or step == ef_steps:
            avg_l = sum(loss_hist[-50:]) / max(len(loss_hist[-50:]), 1)
            print(
                f"  [EF step {step:4d}/{ef_steps}] loss={avg_l:.4f} | "
                f"ins@1/5={m['ins_acc1']:.2f}/{m['ins_acc5']:.2f} | sub@1/5={m['sub_acc1']:.2f}/{m['sub_acc5']:.2f} | "
                f"{time.time() - t_tr0:.0f}s",
                flush=True,
            )

    ef_train_sec = round(time.time() - t_tr0, 1)

    # Calibrate autonomous trigger strictly on calibration slice (NOT used in final Exp 8C test!)
    cal_pos_slice = eval_core[100:118] if not args.smoke else eval_core[:3]
    cal_pos_queries = [(c.queries[0][1], c.card_id) for c in cal_pos_slice]
    cal_neg_queries = [q for _, q, _ in free_cal]
    trig_cfg, trig_calib_info = calibrate_autonomous_trigger(
        model, store, tokenizer, cal_pos_queries, cal_neg_queries, pad_id, device
    )

    # Final Disjoint Test Slices for Exp 8C (all inside the live 1,000+ card store!):
    # - Single-fact: unseen eval_core cards [0..17] (NOT in cal_pos_slice!)
    # - Multi-chunk: unseen multi_cases [0..11]
    # - Free QA: free_test [0..11] (NOT in free_train or free_cal!)
    # - Live One-Shot: active non-updated/non-deleted oneshot_v1 cards (write fresh 6 oneshot cards right now!)
    # - Live Updated v2: oneshot_v1/v2 updated pairs from Exp 8B (already superseded in store!)
    live_fresh_ents = ["live-delta-1", "live-delta-2", "live-delta-3", "live-delta-4", "live-delta-5", "live-delta-6"]
    if args.smoke:
        live_fresh_ents = live_fresh_ents[:2]
    live_fresh_cards: List[CLMCardSpec] = []
    for i, ent in enumerate(live_fresh_ents):
        sp = _make_entity_cards(ent, seed_int=777000 + i * 53, id_prefix="live", version=1)[i % 5]
        store.write_one_shot(sp.card_id, sp.card_text, entity=sp.entity, attr=sp.attr, check_dedup=False)
        live_fresh_cards.append(sp)

    test_single = eval_core[:(3 if args.smoke else 18)]
    test_multi = multi_cases[:(2 if args.smoke else 12)]
    n_upd_test = min(2 if args.smoke else 6, len(oneshot_v1) // 2)
    test_upd_v2 = [(oneshot_v1[i], oneshot_v2[i]) for i in range(n_upd_test)]

    res_8c = run_exp_8c_closed_loop_eval(
        model, store, tokenizer, trig_cfg,
        eval_single=test_single,
        eval_multi=test_multi,
        eval_free=free_test,
        eval_oneshot=live_fresh_cards,
        eval_updated_v2=test_upd_v2,
        pad_id=pad_id, device=device,
    )

    out_payload = {
        "meta": {
            "model_id": args.model_id,
            "device": str(device),
            "dtype": str(dtype),
            "smoke": args.smoke,
            "ef_steps": ef_steps,
            "ef_train_sec": ef_train_sec,
            "ef_final_loss": round(sum(loss_hist[-50:]) / max(len(loss_hist[-50:]), 1), 4),
            "total_elapsed_sec": round(time.time() - t_global, 1),
        },
        "compression": {"bpe": bpe_stats, "top_mlp": mlp_stats},
        "exp_8a_retrieval": {
            "winner": winner_name,
            "baseline_gr8_zero_param": gr8_res,
            "dense_resmlp": {"train": tr_dense_info, "eval": res_dense},
            "hybrid_slot_subspace": {"train": tr_hybrid_info, "eval": res_hybrid},
            "colbert_lite_hybrid": {"train": tr_colbert_info, "eval": res_colbert},
        },
        "exp_8b_memory_dynamics": res_8b,
        "exp_8c_trigger_calibration": trig_calib_info,
        "exp_8c_closed_loop": res_8c,
    }
    out_path = Path(args.out_json)
    out_path.write_text(json.dumps(out_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Plan E PoC 8 DONE] Saved results to {out_path} ({out_payload['meta']['total_elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
