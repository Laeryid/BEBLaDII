"""Plan D Laboratory PoC-5: Adaptive Softmax + Cluster Coarse-to-Fine lm_head.

Single-pass backbone caching on a frozen multilingual model (default: Qwen/Qwen3-0.6B,
V=151,936, d=1024) so every lm_head variant is evaluated on identical hidden states (h, target_id).

Tests:
  - Baselines: Full Softmax (FP16), Truncated Vocab (37K / 50K)
  - Split strategy: Head-First vs Cluster-First, Head-Extract (N_head=10K, 24K)
  - Cluster count K: 1000, 2000, 4000, 10000, 20000
  - Cluster representation: L2-mean(E_remaining)+b_k, L2-mean(E_original)+b_k, learned c_k+b_k
  - Clustering features: emb-only vs emb+script partition (CYR / CS_DIAC / LAT_CODE / DIGITS_PUNCT / OTHER)
  - Inference step-2 routing: top-1 cluster vs top-3 clusters
  - Compression option: low-rank d->256d head projection + INT8 disk footprint estimate
  - Micro-benchmark: ms/token for full softmax vs two-stage cascade (batch=1)

Training strictly uses exact differentiable Adaptive Softmax factorization (ADR 174):
    P(w in C_k | h) = P(C_k | h) * P(w | h, C_k),   L = -log P(w* | h)
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1] if len(SCRIPT_DIR.parents) >= 2 else SCRIPT_DIR

# Add Plan E / Plan F helper dirs if present (both local repo and Colab /content layout)
for candidate in [
    SCRIPT_DIR,
    PROJECT_ROOT / "experiments" / "Plan F",
    PROJECT_ROOT / "experiments" / "Plan E" / "kaggle_v2_5",
]:
    if candidate.exists() and str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))


# ---------------------------------------------------------------------------
# Data loading & slice tagging
# ---------------------------------------------------------------------------
_RE_CYR = re.compile(r"[\u0400-\u04FF]")
_RE_CS = re.compile(r"[áčďéěíňóřšťúůýžÁČĎÉĚÍŇÓŘŠŤÚŮÝŽ]")
_RE_CODE = re.compile(r"(--[a-zA-Z0-9_-]+|/[a-zA-Z0-9_.-]+|\.[a-z]{2,}|[{}[\]:\"]|https?://|#[a-z0-9-]+)")
_RE_DIGIT_PUNCT = re.compile(r"^[\d\s.,;:!?()\[\]{}\"'`~@#$%^&*+=<>\\/|_-]+$")


def classify_token_script(tok_str: str) -> int:
    """Hard partition ID for script-aware tail clustering.
    0: CYR, 1: CS_DIAC, 2: LAT_CODE, 3: DIGITS_PUNCT, 4: OTHER
    """
    s = tok_str.strip()
    if not s:
        return 3
    if _RE_CYR.search(s):
        return 0
    if _RE_CS.search(s):
        return 1
    if _RE_DIGIT_PUNCT.match(s):
        return 3
    if any(ch in s for ch in ("/", "-", "_", ":", "{", "}", "[", "]", ".", "#", "@", "=")):
        return 2
    if all(ord(ch) < 128 for ch in s):
        return 2
    return 4


def is_code_url_json_token(tok_str: str) -> bool:
    s = tok_str.strip()
    if not s:
        return False
    if any(ch in s for ch in ("/", "{", "}", "[", "]", ":", "=", "_", "-", "#", "@")):
        return True
    if _RE_CODE.search(s):
        return True
    return False


def _format_kb_doc_sample(row: Dict[str, Any]) -> Tuple[str, str]:
    """Convert an instruction-KB row into (text, lang)."""
    lang = str(row.get("lang", "en")).lower()
    if lang not in ("en", "ru", "cs"):
        lang = "en"
    docs = row.get("docs") or row.get("context")
    if docs is None and row.get("docs_json"):
        try:
            docs = json.loads(row["docs_json"])
        except Exception:
            docs = []
    if not docs:
        docs = []
    if isinstance(docs, str):
        docs_text = docs
    else:
        docs_text = "\n".join(str(d) for d in docs)
    prompt = str(row.get("prompt") or row.get("question") or "")
    target = str(row.get("target") or row.get("response") or row.get("answer") or "")
    text = f"{docs_text}\nQuestion: {prompt}\nAnswer: {target}" if docs_text else f"Question: {prompt}\nAnswer: {target}"
    return text, lang


def build_texts(
    train_docs_limit: int = 2400,
    val_docs_limit: int = 600,
    seed: int = 42,
    use_wikipedia: bool = True,
) -> Tuple[List[Tuple[str, str, int]], List[Tuple[str, str, int]]]:
    """Return (train_items, val_items) where item = (text, lang, is_kb36).

    Mixes live trilingual Wikipedia (EN/RU/CS) for realistic rare-tail frequency
    with instruction-KB examples (URL/CLI/JSON/SOP). `kb36` goes ONLY into val.
    """
    rng = random.Random(seed)
    train_items: List[Tuple[str, str, int]] = []
    val_items: List[Tuple[str, str, int]] = []

    kb_frac = 0.20 if use_wikipedia else 1.0
    kb_tr_quota = int(train_docs_limit * kb_frac)
    kb_va_quota = int(val_docs_limit * kb_frac)
    wiki_tr_per_lang = (train_docs_limit - kb_tr_quota) // 3 if use_wikipedia else 0
    wiki_va_per_lang = (val_docs_limit - kb_va_quota) // 3 if use_wikipedia else 0

    if use_wikipedia:
        try:
            from datasets import load_dataset  # type: ignore

            for lg in ("en", "ru", "cs"):
                need = wiki_tr_per_lang + wiki_va_per_lang
                if need <= 0:
                    continue
                cfg = f"20231101.{lg}"
                print(f"[Data] Streaming wikimedia/wikipedia ({cfg}) need={need}...", flush=True)
                ds = load_dataset("wikimedia/wikipedia", cfg, split="train", streaming=True)
                got: List[str] = []
                for row in ds:
                    txt = str(row.get("text", "")).strip()
                    if len(txt) < 120:
                        continue
                    # Take a clean ~1200-char chunk to diversify documents
                    got.append(txt[:1400])
                    if len(got) >= need:
                        break
                rng.shuffle(got)
                for txt in got[:wiki_tr_per_lang]:
                    train_items.append((txt, lg, 0))
                for txt in got[wiki_tr_per_lang : wiki_tr_per_lang + wiki_va_per_lang]:
                    val_items.append((txt, lg, 0))
                print(f"[Data] Loaded wikipedia {lg}: train={min(len(got), wiki_tr_per_lang)}, val={max(0, len(got) - wiki_tr_per_lang)}", flush=True)
        except Exception as exc:
            print(f"[Data] Warning: wikipedia streaming failed ({exc}); increasing instruction-KB share.", flush=True)
            kb_tr_quota = train_docs_limit
            kb_va_quota = val_docs_limit

    try:
        import build_instruction_kb_dataset as bkb  # type: ignore

        if hasattr(bkb, "build_dataset") and (kb_tr_quota + kb_va_quota) > 0:
            rows = bkb.build_dataset(total=kb_tr_quota + kb_va_quota + 400, seed=seed)
        else:
            rows = []
        if rows:
            by_lang: Dict[str, List[Dict[str, Any]]] = {"en": [], "ru": [], "cs": []}
            for r in rows:
                lg = str(r.get("lang", "en")).lower()
                if lg not in by_lang:
                    lg = "en"
                by_lang[lg].append(r)
            for lg in by_lang:
                rng.shuffle(by_lang[lg])
            per_lang_tr = max(1, kb_tr_quota // 3)
            per_lang_va = max(1, kb_va_quota // 3)
            for lg in ("en", "ru", "cs"):
                pool = by_lang[lg]
                for r in pool[:per_lang_tr]:
                    txt, l = _format_kb_doc_sample(r)
                    train_items.append((txt, l, 0))
                for r in pool[per_lang_tr : per_lang_tr + per_lang_va]:
                    txt, l = _format_kb_doc_sample(r)
                    val_items.append((txt, l, 0))
            print(f"[Data] Added instruction-KB: total train={len(train_items)}, val={len(val_items)}", flush=True)
    except Exception as exc:
        print(f"[Data] Warning: build_instruction_kb_dataset failed ({exc}).", flush=True)

    # Fallback only if generator wasn't available
    if len(train_items) == 0:
        templates_en = [
            "Guide KB-NET-{i} (updated 2026-06): Install wireguard-tools, run 'wg genkey', set --env prod, upload to https://ops-{i}.internal/api/v2/keys. JSON: {{\"service\": \"gw-{i}\", \"port\": {p}, \"tls\": true}}.",
            "Policy FIN-{i} (v3, 2026-08): Quarterly invoices over ${amt} require VP approval in #fin-approvals within 48 hours. Export CSV via cli_tool --format json --out /var/exports/q{q}_{i}.json.",
            "Incident Runbook SRE-{i}: Restart service api-gateway-{i} with kubectl rollout restart deploy/api-{i} -n prod-eu. Check latency p99 < 250ms at https://metrics.velox.net/d/{i}.",
        ]
        templates_ru = [
            "[Регламент SEC-{i}, v2, 2026-05] Сброс доступа при утере токена: подайте заявку на portal.velox-{i}.net с кодом MFA-{i}. Руководитель подтверждает личность в Jira за 2 часа. Команда: auth-cli reset --user usr_{i} --ttl 24h.",
            "Документ BILL-{i} (2026-09, v3): Возврат за годовую подписку выполняется в течение 14 рабочих дней через панель CRM. Тег тикета: REFUND-{i}. Проверка JSON: {{\"ticket_id\": \"T-{i}\", \"amount_eur\": {amt}, \"approved\": false}}.",
            "Инструкция OPS-{i}: При росте ошибок 5xx более 1.5% переключите трафик командой route-ctl switch --target eu-central-{q} --drain-sec 60 и уведомите дежурного инженера в #ops-alerts.",
        ]
        templates_cs = [
            "[Směrnice HR-{i} | v2 | 2026-04] Vyúčtování služební cesty: nahrajte účtenky do systému desk.orion-{i}.org nejpozději do 5 pracovních dnů po návratu. Kód projektu: TRIP-{i}. Export: expensify-cli --month 0{q} --json.",
            "Dokument IT-{i} (aktualizace 2026-07): Přístup k databázi vyžaduje schválení vedoucího týmu a certifikát uložený v /etc/ssl/certs/db-{i}.pem. Stav služby sledujte na https://status.meridian-{i}.cz.",
            "Pokyn FIN-{i}, rev.3, 2026-10: Splatnost faktury je 30 dnů. V případě duplicitní platby vytvořte požadavek s parametrem --reason duplicate --invoice INV-{i}. Výstup: {{\"stav\": \"ceka\", \"castka\": {amt}}}.",
        ]
        for i in range(train_docs_limit // 3):
            p = 51800 + (i % 100)
            amt = 1000 + (i * 37) % 9000
            q = 1 + (i % 4)
            train_items.append((rng.choice(templates_en).format(i=i, p=p, amt=amt, q=q), "en", 0))
            train_items.append((rng.choice(templates_ru).format(i=i, p=p, amt=amt, q=q), "ru", 0))
            train_items.append((rng.choice(templates_cs).format(i=i, p=p, amt=amt, q=q), "cs", 0))
        for i in range(train_docs_limit, train_docs_limit + val_docs_limit // 3):
            p = 51800 + (i % 100)
            amt = 1000 + (i * 41) % 9000
            q = 1 + (i % 4)
            val_items.append((rng.choice(templates_en).format(i=i, p=p, amt=amt, q=q), "en", 0))
            val_items.append((rng.choice(templates_ru).format(i=i, p=p, amt=amt, q=q), "ru", 0))
            val_items.append((rng.choice(templates_cs).format(i=i, p=p, amt=amt, q=q), "cs", 0))

    # Add kb36 strictly to val
    try:
        import plan_f_kb36 as kb36  # type: ignore

        suite = kb36.build_assistant_kb_suite()
        for case in suite:
            docs_txt = "\n".join(case.get("docs", []))
            txt = f"{docs_txt}\nQuestion: {case['prompt']}\n"
            lg = str(case.get("lang", "en")).lower()
            val_items.append((txt, lg, 1))
        print(f"[Data] Added {len(suite)} kb36 cases strictly to val.", flush=True)
    except Exception as exc:
        print(f"[Data] Warning: plan_f_kb36 not loaded ({exc}).", flush=True)

    rng.shuffle(train_items)
    rng.shuffle(val_items)
    return train_items, val_items


# ---------------------------------------------------------------------------
# Stage 1: Single-pass hidden state cache extraction
# ---------------------------------------------------------------------------
def extract_hidden_cache(
    model_name: str,
    train_items: Sequence[Tuple[str, str, int]],
    val_items: Sequence[Tuple[str, str, int]],
    train_tok_limit: int,
    val_tok_limit: int,
    max_seq_len: int,
    batch_size: int,
    device: torch.device,
) -> Dict[str, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[Cache] Loading {model_name} on {device}...", flush=True)
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=False)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        trust_remote_code=False,
    ).to(device)
    model.eval()
    print(f"[Cache] Model loaded in {time.time() - t0:.1f}s (dtype={dtype})", flush=True)

    # Extract lm_head weight in fp32 for clustering / reference math
    lm_weight = model.lm_head.weight.detach().float().cpu().clone()
    vocab_size, hidden_dim = lm_weight.shape
    print(f"[Cache] lm_head shape: V={vocab_size:,}, d={hidden_dim}", flush=True)

    # Precompute token metadata
    tok_script = np.zeros(vocab_size, dtype=np.int8)
    tok_is_code = np.zeros(vocab_size, dtype=np.bool_)
    for tid in range(vocab_size):
        try:
            s = tokenizer.decode([tid], skip_special_tokens=False)
        except Exception:
            s = ""
        tok_script[tid] = classify_token_script(s)
        tok_is_code[tid] = is_code_url_json_token(s)

    def _run_split(
        items: Sequence[Tuple[str, str, int]],
        tok_limit: int,
        label: str,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        hs_list: List[torch.Tensor] = []
        tgt_list: List[torch.Tensor] = []
        lang_list: List[torch.Tensor] = []
        kb36_list: List[torch.Tensor] = []
        lang_map = {"en": 0, "ru": 1, "cs": 2}
        collected = 0
        t_split = time.time()

        # Tokenize in batches
        encoded_batch: List[Tuple[List[int], int, int]] = []
        for text, lang, is_kb in items:
            ids = tokenizer.encode(text, add_special_tokens=True)
            if len(ids) < 8:
                continue
            if len(ids) > max_seq_len:
                ids = ids[:max_seq_len]
            encoded_batch.append((ids, lang_map.get(lang, 0), is_kb))

        # Sort slightly for padding efficiency (except keep kb36 included first)
        encoded_batch.sort(key=lambda x: (-x[2], len(x[0])))

        with torch.no_grad():
            for i in range(0, len(encoded_batch), batch_size):
                if collected >= tok_limit:
                    break
                chunk = encoded_batch[i : i + batch_size]
                max_l = max(len(x[0]) for x in chunk)
                pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
                inp = torch.full((len(chunk), max_l), pad_id, dtype=torch.long)
                attn = torch.zeros((len(chunk), max_l), dtype=torch.long)
                for j, (ids, _, _) in enumerate(chunk):
                    inp[j, : len(ids)] = torch.tensor(ids, dtype=torch.long)
                    attn[j, : len(ids)] = 1

                inp_d = inp.to(device)
                attn_d = attn.to(device)
                # Forward through backbone ONLY (no full lm_head projection needed here)
                base_out = model.model(input_ids=inp_d, attention_mask=attn_d, use_cache=False)
                hidden = base_out.last_hidden_state  # [B, T, d]

                for j, (ids, lg, is_kb) in enumerate(chunk):
                    seq_l = len(ids)
                    h_pos = hidden[j, : seq_l - 1, :].detach().to(torch.float16).cpu()
                    t_pos = inp[j, 1:seq_l].clone()
                    remain = tok_limit - collected
                    if is_kb == 0 and h_pos.shape[0] > remain:
                        h_pos = h_pos[:remain]
                        t_pos = t_pos[:remain]
                    n = h_pos.shape[0]
                    if n <= 0:
                        continue
                    hs_list.append(h_pos)
                    tgt_list.append(t_pos)
                    lang_list.append(torch.full((n,), lg, dtype=torch.int8))
                    kb36_list.append(torch.full((n,), is_kb, dtype=torch.int8))
                    collected += n
                    if is_kb == 0 and collected >= tok_limit:
                        break

        h_all = torch.cat(hs_list, dim=0)
        t_all = torch.cat(tgt_list, dim=0)
        l_all = torch.cat(lang_list, dim=0)
        k_all = torch.cat(kb36_list, dim=0)
        print(f"[Cache] {label}: collected {h_all.shape[0]:,} tokens in {time.time() - t_split:.1f}s", flush=True)
        return h_all, t_all, l_all, k_all

    # Make sure kb36 fits in val even if val_tok_limit is tight
    h_tr, t_tr, l_tr, _ = _run_split(train_items, train_tok_limit, "train")
    h_va, t_va, l_va, k_va = _run_split(val_items, val_tok_limit, "val")

    # Token frequencies from train (plus smoothing 1e-3 for tie-breaking)
    freq = np.zeros(vocab_size, dtype=np.int64)
    uniq, cnts = np.unique(t_tr.numpy(), return_counts=True)
    freq[uniq] = cnts

    # Free backbone VRAM
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "lm_weight": lm_weight,  # [V, d] fp32 CPU
        "vocab_size": vocab_size,
        "hidden_dim": hidden_dim,
        "tok_script": tok_script,
        "tok_is_code": tok_is_code,
        "train_freq": freq,
        "h_train": h_tr,
        "t_train": t_tr,
        "l_train": l_tr,
        "h_val": h_va,
        "t_val": t_va,
        "l_val": l_va,
        "kb36_val": k_va,
    }


# ---------------------------------------------------------------------------
# Reference full-softmax metrics on val
# ---------------------------------------------------------------------------
@torch.no_grad()
def compute_full_softmax_reference(
    lm_weight: torch.Tensor,
    h_val: torch.Tensor,
    t_val: torch.Tensor,
    l_val: torch.Tensor,
    kb36_val: torch.Tensor,
    tok_is_code: np.ndarray,
    device: torch.device,
    chunk_size: int = 512,
    topk_save: int = 32,
) -> Dict[str, Any]:
    """Compute exact full-softmax NLL, top-1/5, and save top-K probs for KL."""
    print("[Ref] Computing full-softmax reference on val...", flush=True)
    t0 = time.time()
    W = lm_weight.to(device=device, dtype=torch.float16 if device.type == "cuda" else torch.float32)
    N = h_val.shape[0]

    nlls = torch.empty(N, dtype=torch.float32)
    top1_ids = torch.empty(N, dtype=torch.int32)
    hit1 = torch.empty(N, dtype=torch.bool)
    hit5 = torch.empty(N, dtype=torch.bool)
    ref_topk_ids = torch.empty((N, topk_save), dtype=torch.int32)
    ref_topk_probs = torch.empty((N, topk_save), dtype=torch.float16)

    for s in range(0, N, chunk_size):
        e = min(s + chunk_size, N)
        h = h_val[s:e].to(device=device, dtype=W.dtype)
        t = t_val[s:e].to(device=device)
        logits = F.linear(h, W).float()
        log_probs = F.log_softmax(logits, dim=-1)
        nlls[s:e] = -log_probs.gather(1, t.unsqueeze(1)).squeeze(1).cpu()

        tk_vals, tk_idx = torch.topk(log_probs, k=topk_save, dim=-1)
        top1_ids[s:e] = tk_idx[:, 0].to(torch.int32).cpu()
        hit1[s:e] = (tk_idx[:, 0] == t).cpu()
        hit5[s:e] = (tk_idx[:, :5] == t.unsqueeze(1)).any(dim=1).cpu()
        ref_topk_ids[s:e] = tk_idx.to(torch.int32).cpu()
        ref_topk_probs[s:e] = tk_vals.exp().to(torch.float16).cpu()

    del W
    if device.type == "cuda":
        torch.cuda.empty_cache()

    is_code = torch.from_numpy(tok_is_code[t_val.numpy()])
    slices = {
        "all": torch.ones(N, dtype=torch.bool),
        "en": l_val == 0,
        "ru": l_val == 1,
        "cs": l_val == 2,
        "code_url_json": is_code,
        "kb36": kb36_val == 1,
    }
    summary: Dict[str, Any] = {}
    for name, mask in slices.items():
        if mask.any():
            m_nll = float(nlls[mask].mean().item())
            summary[name] = {
                "count": int(mask.sum().item()),
                "nll": m_nll,
                "ppl": float(math.exp(min(m_nll, 20.0))),
                "top1": float(hit1[mask].float().mean().item()),
                "top5": float(hit5[mask].float().mean().item()),
            }
    print(f"[Ref] Done in {time.time() - t0:.1f}s | all NLL={summary['all']['nll']:.4f}, top1={summary['all']['top1']:.4f}", flush=True)
    return {
        "summary": summary,
        "nlls": nlls,
        "top1_ids": top1_ids,
        "hit1": hit1,
        "hit5": hit5,
        "ref_topk_ids": ref_topk_ids,
        "ref_topk_probs": ref_topk_probs,
    }


@torch.no_grad()
def eval_truncated_vocab_baseline(
    lm_weight: torch.Tensor,
    train_freq: np.ndarray,
    keep_k: int,
    h_val: torch.Tensor,
    t_val: torch.Tensor,
    l_val: torch.Tensor,
    kb36_val: torch.Tensor,
    tok_is_code: np.ndarray,
    ref_nll_all: float,
    device: torch.device,
    chunk_size: int = 512,
) -> Dict[str, Any]:
    """Evaluate a truncated vocabulary baseline (top keep_k tokens).

    OOV target tokens receive an explicit uniform fallback probability over the
    missing tail (1e-6 * oov_rate / missing_size floor -> standard -log(eps) cap at 13.8),
    and we report exact OOV rates per slice alongside in-vocab NLL.
    """
    vocab_size = lm_weight.shape[0]
    order = np.argsort(-train_freq, kind="stable")
    keep_ids = np.sort(order[:keep_k])
    in_vocab = np.zeros(vocab_size, dtype=np.bool_)
    in_vocab[keep_ids] = True
    remap = np.full(vocab_size, -1, dtype=np.int64)
    remap[keep_ids] = np.arange(keep_k, dtype=np.int64)

    W_sub = lm_weight[torch.from_numpy(keep_ids)].to(device=device, dtype=torch.float16 if device.type == "cuda" else torch.float32)
    N = h_val.shape[0]
    t_np = t_val.numpy()
    is_in = in_vocab[t_np]
    nlls = torch.empty(N, dtype=torch.float32)
    hit1 = torch.zeros(N, dtype=torch.bool)
    hit5 = torch.zeros(N, dtype=torch.bool)

    oov_penalty_nll = 12.0  # conservative penalty (~6e-6 probability for missing rare wordform)

    for s in range(0, N, chunk_size):
        e = min(s + chunk_size, N)
        h = h_val[s:e].to(device=device, dtype=W_sub.dtype)
        logits = F.linear(h, W_sub).float()
        log_probs = F.log_softmax(logits, dim=-1)
        t_sub_np = remap[t_np[s:e]]
        in_mask = torch.from_numpy(t_sub_np >= 0).to(device)
        t_safe = torch.from_numpy(np.maximum(t_sub_np, 0)).to(device)
        chunk_nll = -log_probs.gather(1, t_safe.unsqueeze(1)).squeeze(1)
        chunk_nll = torch.where(in_mask, chunk_nll, torch.full_like(chunk_nll, oov_penalty_nll))
        nlls[s:e] = chunk_nll.cpu()

        tk5 = torch.topk(log_probs, k=5, dim=-1).indices
        hit1[s:e] = ((tk5[:, 0] == t_safe) & in_mask).cpu()
        hit5[s:e] = (((tk5 == t_safe.unsqueeze(1)).any(dim=1)) & in_mask).cpu()

    del W_sub
    if device.type == "cuda":
        torch.cuda.empty_cache()

    is_code = torch.from_numpy(tok_is_code[t_np])
    slices = {
        "all": torch.ones(N, dtype=torch.bool),
        "en": l_val == 0,
        "ru": l_val == 1,
        "cs": l_val == 2,
        "code_url_json": is_code,
        "kb36": kb36_val == 1,
    }
    res: Dict[str, Any] = {"name": f"truncated_{keep_k // 1000}k", "keep_k": keep_k, "oov_penalty_nll": oov_penalty_nll}
    for name, mask in slices.items():
        if mask.any():
            m_np = mask.numpy()
            in_m = is_in & m_np
            oov_rate = float(1.0 - (in_m.sum() / max(1, m_np.sum())))
            m_nll = float(nlls[mask].mean().item())
            in_nll = float(nlls[torch.from_numpy(in_m)].mean().item()) if in_m.any() else float("nan")
            res[name] = {
                "nll": m_nll,
                "in_vocab_nll": in_nll,
                "oov_rate": oov_rate,
                "top1": float(hit1[mask].float().mean().item()),
                "top5": float(hit5[mask].float().mean().item()),
            }
    res["delta_nll_all"] = res["all"]["nll"] - ref_nll_all
    print(
        f"[Base] truncated_{keep_k // 1000}k: NLL={res['all']['nll']:.4f} "
        f"(dNLL={res['delta_nll_all']:+.4f}), OOV={res['all']['oov_rate']*100:.2f}%, "
        f"RU_OOV={res['ru']['oov_rate']*100:.2f}%, CS_OOV={res['cs']['oov_rate']*100:.2f}%, "
        f"CODE_OOV={res['code_url_json']['oov_rate']*100:.2f}%",
        flush=True,
    )
    return res


# ---------------------------------------------------------------------------
# Clustering: Head-First vs Cluster-First, Head-Extract
# ---------------------------------------------------------------------------
def _kmeans_labels_gpu(X: np.ndarray, k: int, seed: int = 42, niter: int = 12) -> np.ndarray:
    """Fast chunked spherical k-means in PyTorch on CUDA (handles K=20K in seconds)."""
    n, d = X.shape
    device = torch.device("cuda")
    rng = np.random.default_rng(seed)
    X_t = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)).to(device=device, dtype=torch.float16)
    init_idx = rng.choice(n, size=k, replace=False)
    C = X_t[torch.from_numpy(init_idx).to(device)].clone()  # [K, d] fp16
    labels = torch.empty(n, dtype=torch.int32, device=device)

    n_chunk = 8192 if k <= 4000 else (4096 if k <= 10000 else 2048)
    for _ in range(niter):
        Ct = C.T  # [d, K]
        for s in range(0, n, n_chunk):
            e = min(s + n_chunk, n)
            sims = X_t[s:e] @ Ct  # [chunk, K] fp16
            labels[s:e] = sims.argmax(dim=1).to(torch.int32)
        # Update centroids in fp32 for stability
        new_C = torch.zeros((k, d), dtype=torch.float32, device=device)
        counts = torch.zeros(k, dtype=torch.float32, device=device)
        idx_l = labels.long()
        new_C.index_add_(0, idx_l, X_t.float())
        counts.index_add_(0, idx_l, torch.ones(n, dtype=torch.float32, device=device))
        empty = counts < 1
        if empty.any():
            rand_fill = rng.choice(n, size=int(empty.sum().item()), replace=False)
            new_C[empty] = X_t[torch.from_numpy(rand_fill).to(device)].float()
        new_C = F.normalize(new_C, dim=-1)
        C = new_C.to(torch.float16)

    out = labels.cpu().numpy()
    del X_t, C, labels
    torch.cuda.empty_cache()
    return out


def _kmeans_labels(X: np.ndarray, k: int, seed: int = 42, niter: int = 12) -> np.ndarray:
    """Fast spherical k-means: PyTorch GPU if CUDA available, else faiss / MiniBatchKMeans."""
    n, d = X.shape
    k = max(1, min(k, n))
    if k == 1 or n <= k:
        return np.arange(n, dtype=np.int32) % k
    if torch.cuda.is_available():
        try:
            return _kmeans_labels_gpu(X, k, seed=seed, niter=niter)
        except Exception as exc:
            print(f"  [Cluster] GPU kmeans fallback ({exc})", flush=True)
    X_c = np.ascontiguousarray(X, dtype=np.float32)
    try:
        import faiss  # type: ignore

        km = faiss.Kmeans(d=d, k=k, niter=niter, verbose=False, seed=seed, spherical=True, gpu=False)
        km.train(X_c)
        _, I = km.index.search(X_c, 1)
        return I.reshape(-1).astype(np.int32)
    except Exception:
        from sklearn.cluster import MiniBatchKMeans

        mb = MiniBatchKMeans(n_clusters=k, random_state=seed, batch_size=min(4096, max(256, k * 2)), n_init=3)
        return mb.fit_predict(X_c).astype(np.int32)


def _cluster_indices(
    emb_norm: np.ndarray,
    indices: np.ndarray,
    target_k: int,
    tok_script: np.ndarray,
    use_script: bool,
    seed: int = 42,
) -> np.ndarray:
    """Cluster given token indices into ~target_k clusters (optionally script-partitioned).

    Returns array `labels` aligned with `indices` in [0, actual_k - 1].
    """
    n = len(indices)
    if n == 0:
        return np.empty(0, dtype=np.int32)
    if not use_script:
        return _kmeans_labels(emb_norm[indices], target_k, seed=seed)

    scripts = tok_script[indices]
    uniq_s, cnts_s = np.unique(scripts, return_counts=True)
    # Allocate K proportionally to group size (min 1 per non-empty group)
    alloc: Dict[int, int] = {}
    for s_id, c in zip(uniq_s, cnts_s):
        alloc[int(s_id)] = max(1, int(round(target_k * (c / n))))
    # Rebalance sum to target_k roughly
    labels = np.empty(n, dtype=np.int32)
    next_cid = 0
    for s_id in uniq_s:
        mask = scripts == s_id
        sub_idx = indices[mask]
        sub_k = min(len(sub_idx), alloc[int(s_id)])
        sub_lbl = _kmeans_labels(emb_norm[sub_idx], sub_k, seed=seed + int(s_id) * 17)
        labels[mask] = sub_lbl + next_cid
        next_cid += int(sub_lbl.max()) + 1 if len(sub_lbl) else 0
    return labels


@dataclass
class ClusterPartition:
    name: str
    strategy: str  # "head_first" | "cluster_first"
    n_head_req: int
    k_req: int
    use_script: bool
    head_ids: np.ndarray         # [H] global token ids in head
    tail_ids: np.ndarray         # [T] global token ids in tail clusters
    tail_cluster: np.ndarray     # [T] local cluster id in [0, K-1]
    token_to_stage1: np.ndarray  # [V] index in stage1 (0..H-1 for head, H+c for tail)
    token_to_tail_pos: np.ndarray  # [V] position in tail_ids (-1 if head)
    cluster_offsets: np.ndarray  # [K+1] CSR offsets into tail_order_by_cluster
    tail_order_by_cluster: np.ndarray  # [T] indices into tail_ids grouped by cluster
    cluster_sizes: np.ndarray    # [K]
    c_init_rem: np.ndarray       # [K, d] L2-mean of remaining tail members
    c_init_orig: Optional[np.ndarray]  # [K, d] L2-mean of original full cluster (for cluster_first)
    n_head: int
    n_clusters: int


def build_partition(
    lm_weight: torch.Tensor,
    train_freq: np.ndarray,
    tok_script: np.ndarray,
    strategy: str,
    n_head: int,
    target_k: int,
    use_script: bool,
    emb_norm_cache: np.ndarray,
    seed: int = 42,
) -> ClusterPartition:
    V, d = lm_weight.shape
    order = np.argsort(-train_freq, kind="stable")
    head_set = np.zeros(V, dtype=np.bool_)
    head_set[order[:n_head]] = True

    if strategy == "head_first":
        tail_idx = np.where(~head_set)[0]
        raw_lbl = _cluster_indices(emb_norm_cache, tail_idx, target_k, tok_script, use_script, seed=seed)
        # Re-index compactly and build CSR
        uniq_c, inv = np.unique(raw_lbl, return_inverse=True)
        K = len(uniq_c)
        head_ids = np.where(head_set)[0].astype(np.int64)
        tail_ids = tail_idx.astype(np.int64)
        tail_cluster = inv.astype(np.int32)
        c_init_orig = None
    elif strategy == "cluster_first":
        all_idx = np.arange(V, dtype=np.int64)
        raw_all_lbl = _cluster_indices(emb_norm_cache, all_idx, target_k, tok_script, use_script, seed=seed)
        # Extract head tokens; collapse empty or 1-token remaining clusters into head
        uniq_all, inv_all = np.unique(raw_all_lbl, return_inverse=True)
        n_orig_c = len(uniq_all)
        rem_mask = ~head_set
        rem_counts = np.bincount(inv_all[rem_mask], minlength=n_orig_c)

        # Move singleton remaining tokens into head
        singleton_c = rem_counts == 1
        if singleton_c.any():
            promote = rem_mask & singleton_c[inv_all]
            head_set[promote] = True
            rem_mask = ~head_set
            rem_counts = np.bincount(inv_all[rem_mask], minlength=n_orig_c)

        keep_c_mask = rem_counts >= 2
        old_to_new = np.full(n_orig_c, -1, dtype=np.int32)
        keep_old_ids = np.where(keep_c_mask)[0]
        old_to_new[keep_old_ids] = np.arange(len(keep_old_ids), dtype=np.int32)

        K = len(keep_old_ids)
        head_ids = np.where(head_set)[0].astype(np.int64)
        tail_ids = np.where(rem_mask)[0].astype(np.int64)
        tail_cluster = old_to_new[inv_all[tail_ids]]

        # Compute L2-mean over ORIGINAL full cluster (including extracted head anchors)
        c_init_orig = np.zeros((K, d), dtype=np.float32)
        orig_counts = np.bincount(inv_all, minlength=n_orig_c)
        sums_orig = np.zeros((n_orig_c, d), dtype=np.float32)
        np.add.at(sums_orig, inv_all, emb_norm_cache)
        for new_i, old_i in enumerate(keep_old_ids):
            vec = sums_orig[old_i] / max(1, orig_counts[old_i])
            nrm = float(np.linalg.norm(vec))
            c_init_orig[new_i] = vec / max(nrm, 1e-8)
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    H = len(head_ids)
    T = len(tail_ids)
    # Build c_init_rem
    c_init_rem = np.zeros((K, d), dtype=np.float32)
    np.add.at(c_init_rem, tail_cluster, emb_norm_cache[tail_ids])
    c_sizes = np.bincount(tail_cluster, minlength=K).astype(np.int32)
    norms = np.linalg.norm(c_init_rem, axis=1, keepdims=True)
    c_init_rem = c_init_rem / np.maximum(norms, 1e-8)

    # CSR grouping of tail tokens by cluster
    sort_ord = np.argsort(tail_cluster, kind="stable")
    sorted_c = tail_cluster[sort_ord]
    offsets = np.zeros(K + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(np.bincount(sorted_c, minlength=K))

    token_to_stage1 = np.empty(V, dtype=np.int32)
    token_to_stage1[head_ids] = np.arange(H, dtype=np.int32)
    token_to_stage1[tail_ids] = H + tail_cluster

    token_to_tail_pos = np.full(V, -1, dtype=np.int32)
    token_to_tail_pos[tail_ids] = np.arange(T, dtype=np.int32)

    name = f"{strategy}_H{n_head // 1000}k_K{target_k}_{'script' if use_script else 'emb'}"
    print(
        f"[Cluster] {name}: H={H:,}, T={T:,}, K={K:,}, "
        f"mean_sz={c_sizes.mean():.1f}, max_sz={int(c_sizes.max())}",
        flush=True,
    )
    return ClusterPartition(
        name=name,
        strategy=strategy,
        n_head_req=n_head,
        k_req=target_k,
        use_script=use_script,
        head_ids=head_ids,
        tail_ids=tail_ids,
        tail_cluster=tail_cluster,
        token_to_stage1=token_to_stage1,
        token_to_tail_pos=token_to_tail_pos,
        cluster_offsets=offsets,
        tail_order_by_cluster=sort_ord.astype(np.int32),
        cluster_sizes=c_sizes,
        c_init_rem=c_init_rem,
        c_init_orig=c_init_orig,
        n_head=H,
        n_clusters=K,
    )


# ---------------------------------------------------------------------------
# Differentiable Adaptive Softmax + Cluster C2F Head (training + exact eval)
# ---------------------------------------------------------------------------
def train_and_eval_cluster_head(
    part: ClusterPartition,
    lm_weight: torch.Tensor,
    rep_mode: str,  # "l2mean_rem" | "l2mean_orig" | "learned_c"
    data: Dict[str, Any],
    ref: Dict[str, Any],
    eval_head_mask_24k: np.ndarray,
    device: torch.device,
    epochs: int = 3,
    batch_size: int = 1024,
    lr: float = 5e-2,
    proj_dim: int = 0,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train cluster centroids/biases using exact Adaptive Softmax factorization.

    If proj_dim > 0, trains a bottleneck projection h -> proj_dim -> stage1/stage2
    (tests memory compression option from the PoC-D5 plan).
    """
    torch.manual_seed(seed)
    t_start = time.time()
    H = part.n_head
    K = part.n_clusters
    d = lm_weight.shape[1]

    if rep_mode == "l2mean_orig":
        assert part.c_init_orig is not None
        c_init_np = part.c_init_orig
    else:
        c_init_np = part.c_init_rem

    # Initialize scalar biases with log(cluster_size) to respect volume prior
    b_init = np.log(np.maximum(part.cluster_sizes.astype(np.float32), 1.0))

    W_head = lm_weight[torch.from_numpy(part.head_ids)].to(device=device, dtype=torch.float32)
    W_tail = lm_weight[torch.from_numpy(part.tail_ids)].to(device=device, dtype=torch.float32)

    # Optional narrow projection (d -> proj_dim -> d) applied before head/tail
    proj_down: Optional[nn.Linear] = None
    proj_up: Optional[nn.Linear] = None
    params: List[nn.Parameter] = []

    if rep_mode == "learned_c":
        C_param = nn.Parameter(torch.from_numpy(c_init_np).to(device=device, dtype=torch.float32).clone())
        params.append(C_param)
    else:
        C_param = torch.from_numpy(c_init_np).to(device=device, dtype=torch.float32)

    log_scale = nn.Parameter(torch.tensor(math.log(1.0), device=device, dtype=torch.float32))
    b_param = nn.Parameter(torch.from_numpy(b_init).to(device=device, dtype=torch.float32).clone())
    params.extend([log_scale, b_param])

    if proj_dim > 0:
        # SVD init of lm_head for a strong starting subspace
        print(f"  [Proj] Initializing SVD bottleneck {d} -> {proj_dim}...", flush=True)
        with torch.no_grad():
            sample_w = lm_weight[:: max(1, lm_weight.shape[0] // 8192)].float().to(device)
            _, _, Vh = torch.linalg.svd(sample_w, full_matrices=False)
            basis = Vh[:proj_dim, :]  # [proj_dim, d]
        proj_down = nn.Linear(d, proj_dim, bias=False).to(device)
        proj_up = nn.Linear(proj_dim, d, bias=False).to(device)
        with torch.no_grad():
            proj_down.weight.copy_(basis)
            proj_up.weight.copy_(basis.T)
        params.extend(list(proj_down.parameters()) + list(proj_up.parameters()))

    lr_eff = 3e-3 if proj_dim > 0 else (1e-2 if rep_mode == "learned_c" else lr)
    opt = torch.optim.AdamW(params, lr=lr_eff, weight_decay=0.0)

    h_tr = data["h_train"]
    t_tr_np = data["t_train"].numpy()
    s1_tgt_tr = torch.from_numpy(part.token_to_stage1[t_tr_np])
    tail_pos_tr = torch.from_numpy(part.token_to_tail_pos[t_tr_np])
    N_tr = h_tr.shape[0]

    # Exact differentiable training: Stage 1 CE + Stage 2 CE (only for tail targets if proj_dim>0)
    # Note: when proj_dim == 0, W_tail is frozen so Stage 2 loss has zero gradient wrt C/b/scale!
    train_stage2 = proj_dim > 0
    for ep in range(epochs):
        perm = torch.randperm(N_tr)
        ep_loss = 0.0
        steps = 0
        for s in range(0, N_tr, batch_size):
            idx = perm[s : s + batch_size]
            hb = h_tr[idx].to(device=device, dtype=torch.float32)
            y1 = s1_tgt_tr[idx].to(device=device, dtype=torch.long)

            if proj_down is not None and proj_up is not None:
                hb_eff = proj_up(proj_down(hb))
            else:
                hb_eff = hb

            # Stage 1 logits: [B, H + K]
            logits_h = F.linear(hb_eff, W_head)
            scale = log_scale.exp().clamp(0.1, 100.0)
            if rep_mode == "learned_c":
                C_eff = C_param
            else:
                C_eff = C_param
            logits_c = scale * F.linear(hb_eff, C_eff) + b_param
            logits_s1 = torch.cat([logits_h, logits_c], dim=-1)
            loss = F.cross_entropy(logits_s1, y1)

            if train_stage2:
                tp = tail_pos_tr[idx].to(device=device, dtype=torch.long)
                is_tail = tp >= 0
                if is_tail.any():
                    h_tail = hb_eff[is_tail]
                    tp_tail = tp[is_tail]
                    c_ids = torch.from_numpy(part.tail_cluster[tp_tail.cpu().numpy()]).to(device)
                    # Batched within-cluster CE (group by cluster offset for speed)
                    s2_losses = []
                    for c_val in torch.unique(c_ids).tolist():
                        m = c_ids == c_val
                        off_s = int(part.cluster_offsets[c_val])
                        off_e = int(part.cluster_offsets[c_val + 1])
                        c_members = torch.from_numpy(part.tail_order_by_cluster[off_s:off_e]).to(device)
                        W_c = W_tail[c_members]
                        l_c = F.linear(h_tail[m], W_c)
                        # Map target tail positions to local cluster index
                        local_tgt = (tp_tail[m].unsqueeze(1) == c_members.unsqueeze(0)).float().argmax(dim=1)
                        s2_losses.append(F.cross_entropy(l_c, local_tgt, reduction="sum"))
                    if s2_losses:
                        loss = loss + torch.stack(s2_losses).sum() / hb.shape[0]

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            ep_loss += float(loss.item())
            steps += 1
        # Keep quick log
        if ep == epochs - 1:
            print(f"    [Train] {part.name} | {rep_mode} | p={proj_dim} | ep {ep+1}/{epochs} s1_loss={ep_loss/max(1,steps):.4f} scale={float(log_scale.exp().item()):.2f}", flush=True)

    # ------------------------------------------------------------------
    # Exact Evaluation on val (both Soft/Exact Adaptive NLL and Hard Top-1/Top-3 Routing)
    # ------------------------------------------------------------------
    t_eval = time.time()
    h_va = data["h_val"]
    t_va_np = data["t_val"].numpy()
    l_va = data["l_val"]
    kb36_va = data["kb36_val"]
    is_code = torch.from_numpy(data["tok_is_code"][t_va_np])
    N_va = h_va.shape[0]

    s1_tgt_va = part.token_to_stage1[t_va_np]
    tail_pos_va = part.token_to_tail_pos[t_va_np]
    is_rare_24k = ~eval_head_mask_24k[t_va_np]

    exact_nll = torch.empty(N_va, dtype=torch.float32)
    kl_approx = torch.empty(N_va, dtype=torch.float32)
    route_top1_hit = torch.zeros(N_va, dtype=torch.bool)
    route_top3_hit = torch.zeros(N_va, dtype=torch.bool)
    acc1_top1_route = torch.zeros(N_va, dtype=torch.bool)
    acc1_top3_route = torch.zeros(N_va, dtype=torch.bool)
    acc5_top3_route = torch.zeros(N_va, dtype=torch.bool)
    match_full_top1_r1 = torch.zeros(N_va, dtype=torch.bool)
    match_full_top1_r3 = torch.zeros(N_va, dtype=torch.bool)
    tail_trigger_r1 = torch.zeros(N_va, dtype=torch.bool)
    tail_trigger_r3 = torch.zeros(N_va, dtype=torch.bool)

    ref_tk_ids = ref["ref_topk_ids"]
    ref_tk_probs = ref["ref_topk_probs"]
    ref_top1 = ref["top1_ids"]

    offsets_np = part.cluster_offsets
    order_np = part.tail_order_by_cluster
    tail_ids_np = part.tail_ids
    head_ids_np = part.head_ids

    with torch.no_grad():
        scale_val = float(log_scale.exp().clamp(0.1, 100.0).item())
        C_eval = C_param.detach()
        b_eval = b_param.detach()

        # Pre-compute tail log-softmax denominator? We compute per cluster on demand.
        chunk = 512
        for s in range(0, N_va, chunk):
            e = min(s + chunk, N_va)
            hb = h_va[s:e].to(device=device, dtype=torch.float32)
            if proj_down is not None and proj_up is not None:
                hb_eff = proj_up(proj_down(hb))
            else:
                hb_eff = hb

            logits_h = F.linear(hb_eff, W_head)  # [B, H]
            logits_c = scale_val * F.linear(hb_eff, C_eval) + b_eval  # [B, K]
            logits_s1 = torch.cat([logits_h, logits_c], dim=-1)  # [B, H+K]
            logp_s1 = F.log_softmax(logits_s1, dim=-1)

            B = e - s
            # Stage 1 routing: check if any cluster is in top-1 or top-3
            top3_s1 = torch.topk(logp_s1, k=3, dim=-1).indices  # [B, 3]
            top3_s1_np = top3_s1.cpu().numpy()
            top1_is_c = top3_s1[:, 0] >= H
            top3_has_c = (top3_s1 >= H).any(dim=1)
            tail_trigger_r1[s:e] = top1_is_c.cpu()
            tail_trigger_r3[s:e] = top3_has_c.cpu()

            # Gold target exact NLL (full Adaptive Softmax factorization)
            y1_b = torch.from_numpy(s1_tgt_va[s:e]).to(device=device, dtype=torch.long)
            s1_nll_b = -logp_s1.gather(1, y1_b.unsqueeze(1)).squeeze(1)

            tp_b_np = tail_pos_va[s:e]
            # For head targets, exact_nll = s1_nll_b
            nll_b = s1_nll_b.clone()

            # Track gold cluster inclusion for tail targets
            tail_indices = np.where(tp_b_np >= 0)[0]
            if len(tail_indices) > 0:
                # Group by gold cluster
                by_c: Dict[int, List[int]] = {}
                for bi in tail_indices:
                    cid = int(s1_tgt_va[s + bi] - H)
                    by_c.setdefault(cid, []).append(bi)
                for cid, bi_list in by_c.items():
                    off_s = int(offsets_np[cid])
                    off_e = int(offsets_np[cid + 1])
                    c_members = torch.from_numpy(order_np[off_s:off_e]).to(device=device, dtype=torch.long)
                    W_c = W_tail[c_members]
                    bi_t = torch.tensor(bi_list, device=device, dtype=torch.long)
                    l_c = F.linear(hb_eff[bi_t], W_c)
                    lp_c = F.log_softmax(l_c, dim=-1)
                    # Local target positions
                    mem_np = order_np[off_s:off_e]
                    local_pos = np.searchsorted(mem_np, tp_b_np[bi_list])
                    # Searchsorted works only if sorted; use direct match if needed
                    if not np.all(mem_np[np.minimum(local_pos, len(mem_np) - 1)] == tp_b_np[bi_list]):
                        pos_map = {int(v): idx for idx, v in enumerate(mem_np)}
                        local_pos = np.array([pos_map[int(v)] for v in tp_b_np[bi_list]], dtype=np.int64)
                    local_t = torch.from_numpy(local_pos).to(device=device, dtype=torch.long)
                    nll_b[bi_t] = nll_b[bi_t] - lp_c.gather(1, local_t.unsqueeze(1)).squeeze(1)

            exact_nll[s:e] = nll_b.cpu()

            # Vectorized routing accuracy for head-only rows + explicit stage-2 for routed clusters
            top5_head_lp, top5_head_idx = torch.topk(logp_s1[:, :H], k=5, dim=-1)
            top5_head_lp_np = top5_head_lp.cpu().numpy()
            top5_head_tok_np = head_ids_np[top5_head_idx.cpu().numpy()]

            # Stage 1 gold target check for tail recall
            logp_s1_cpu = logp_s1.cpu().numpy()
            # Pre-group stage-2 candidate clusters needed by top-3 routing in this chunk
            needed_c: Dict[int, List[int]] = {}
            for bi in range(B):
                t_g = int(t_va_np[s + bi])
                y1_g = int(s1_tgt_va[s + bi])
                if y1_g >= H:
                    if top3_s1_np[bi, 0] == y1_g:
                        route_top1_hit[s + bi] = True
                    if y1_g in top3_s1_np[bi]:
                        route_top3_hit[s + bi] = True
                for rank_i in range(3):
                    cand = int(top3_s1_np[bi, rank_i])
                    if cand >= H:
                        needed_c.setdefault(cand - H, []).append(bi)

            # Collect top-5 candidates from routed clusters per row
            row_r1_cands: List[List[Tuple[float, int]]] = [[] for _ in range(B)]
            row_r3_cands: List[List[Tuple[float, int]]] = [[] for _ in range(B)]
            for bi in range(B):
                base = [(float(top5_head_lp_np[bi, r]), int(top5_head_tok_np[bi, r])) for r in range(5)]
                row_r1_cands[bi].extend(base)
                row_r3_cands[bi].extend(base)

            for cid, bi_list in needed_c.items():
                bi_u = sorted(set(bi_list))
                off_s = int(offsets_np[cid])
                off_e = int(offsets_np[cid + 1])
                c_members_np = order_np[off_s:off_e]
                c_members = torch.from_numpy(c_members_np).to(device=device, dtype=torch.long)
                W_c = W_tail[c_members]
                bi_t = torch.tensor(bi_u, device=device, dtype=torch.long)
                lp_c = F.log_softmax(F.linear(hb_eff[bi_t], W_c), dim=-1)
                kc = min(5, lp_c.shape[1])
                tk_lp, tk_i = torch.topk(lp_c, k=kc, dim=-1)
                tk_lp_np = tk_lp.cpu().numpy()
                tk_tok_np = tail_ids_np[c_members_np[tk_i.cpu().numpy()]]
                for row_k, bi in enumerate(bi_u):
                    c_lp = float(logp_s1_cpu[bi, H + cid])
                    cands = [(c_lp + float(tk_lp_np[row_k, r]), int(tk_tok_np[row_k, r])) for r in range(kc)]
                    row_r3_cands[bi].extend(cands)
                    if int(top3_s1_np[bi, 0]) == H + cid:
                        row_r1_cands[bi].extend(cands)

            # Score routed top-1 / top-5 and approx KL on ref top-32
            ref_ids_b = ref_tk_ids[s:e].numpy()
            ref_p_b = ref_tk_probs[s:e].float().numpy()
            ref_t1_b = ref_top1[s:e].numpy()
            for bi in range(B):
                tg = int(t_va_np[s + bi])
                c1 = row_r1_cands[bi]
                c1.sort(key=lambda x: -x[0])
                p1_tok = c1[0][1]
                acc1_top1_route[s + bi] = (p1_tok == tg)
                match_full_top1_r1[s + bi] = (p1_tok == int(ref_t1_b[bi]))

                c3 = row_r3_cands[bi]
                c3.sort(key=lambda x: -x[0])
                p3_tok = c3[0][1]
                acc1_top3_route[s + bi] = (p3_tok == tg)
                match_full_top1_r3[s + bi] = (p3_tok == int(ref_t1_b[bi]))
                top5_toks = [x[1] for x in c3[:5]]
                acc5_top3_route[s + bi] = (tg in top5_toks)

                # Approx KL(P_ref || P_hat) on reference top-32 (stage-1 prob * uniform cluster fallback if not head)
                p_vec = ref_p_b[bi]
                ids_vec = ref_ids_b[bi]
                kl_v = 0.0
                for p_r, id_r in zip(p_vec, ids_vec):
                    if p_r <= 1e-7:
                        continue
                    s1_i = int(part.token_to_stage1[int(id_r)])
                    lp_hat = float(logp_s1_cpu[bi, s1_i])
                    if s1_i >= H:
                        # Rough within-cluster prior approximation when full stage-2 wasn't computed
                        cid_r = s1_i - H
                        lp_hat -= math.log(max(1, int(part.cluster_sizes[cid_r])))
                    kl_v += float(p_r) * (math.log(float(p_r)) - lp_hat)
                kl_approx[s + bi] = max(0.0, kl_v)

    del W_head, W_tail
    if device.type == "cuda":
        torch.cuda.empty_cache()

    ref_nll_all = ref["summary"]["all"]["nll"]
    rare_mask_t = torch.from_numpy(is_rare_24k)
    slices = {
        "all": torch.ones(N_va, dtype=torch.bool),
        "en": l_va == 0,
        "ru": l_va == 1,
        "cs": l_va == 2,
        "code_url_json": is_code,
        "kb36": kb36_va == 1,
        "rare_tail_24k": rare_mask_t,
    }
    res_slices: Dict[str, Any] = {}
    for name, mask in slices.items():
        if mask.any():
            m_nll = float(exact_nll[mask].mean().item())
            res_slices[name] = {
                "count": int(mask.sum().item()),
                "nll": m_nll,
                "ppl": float(math.exp(min(m_nll, 20.0))),
                "top1_r1": float(acc1_top1_route[mask].float().mean().item()),
                "top1_r3": float(acc1_top3_route[mask].float().mean().item()),
                "top5_r3": float(acc5_top3_route[mask].float().mean().item()),
                "match_full_r1": float(match_full_top1_r1[mask].float().mean().item()),
                "match_full_r3": float(match_full_top1_r3[mask].float().mean().item()),
            }

    # Rare tail recall relative to full softmax top1/top5 on rare_tail_24k
    rare_ref_hit1 = ref["hit1"][rare_mask_t].float().mean().item() if rare_mask_t.any() else 0.0
    rare_ref_hit5 = ref["hit5"][rare_mask_t].float().mean().item() if rare_mask_t.any() else 0.0
    tail_own_mask = torch.from_numpy(tail_pos_va >= 0)

    # INT8 weight footprint estimate (bytes)
    bytes_full_int8 = lm_weight.shape[0] * d
    bytes_s1_int8 = (H + K) * d + K * 4  # head + centroids (INT8) + bias (fp32)
    bytes_proj_int8 = (2 * d * proj_dim) if proj_dim > 0 else 0
    bytes_total_int8 = bytes_s1_int8 + (lm_weight.shape[0] - H) * d + bytes_proj_int8

    out = {
        "name": f"{part.name}__{rep_mode}" + (f"__p{proj_dim}" if proj_dim > 0 else ""),
        "strategy": part.strategy,
        "n_head": H,
        "n_clusters": K,
        "use_script": part.use_script,
        "rep_mode": rep_mode,
        "proj_dim": proj_dim,
        "mean_cluster_size": float(part.cluster_sizes.mean()),
        "max_cluster_size": int(part.cluster_sizes.max()),
        "learned_scale": scale_val,
        "delta_nll_all": res_slices["all"]["nll"] - ref_nll_all,
        "kl_approx_top32": float(kl_approx.mean().item()),
        "tail_hit_rate_r1": float(tail_trigger_r1.float().mean().item()),
        "tail_hit_rate_r3": float(tail_trigger_r3.float().mean().item()),
        "cluster_route_hit_r1": float(route_top1_hit[tail_own_mask].float().mean().item()) if tail_own_mask.any() else 0.0,
        "cluster_route_hit_r3": float(route_top3_hit[tail_own_mask].float().mean().item()) if tail_own_mask.any() else 0.0,
        "rare24k_recall1_vs_full": float(res_slices["rare_tail_24k"]["top1_r3"] / max(rare_ref_hit1, 1e-6)) if rare_mask_t.any() else 0.0,
        "rare24k_recall5_vs_full": float(res_slices["rare_tail_24k"]["top5_r3"] / max(rare_ref_hit5, 1e-6)) if rare_mask_t.any() else 0.0,
        "stage1_mb_int8": bytes_s1_int8 / (1024 ** 2),
        "total_head_mb_int8": bytes_total_int8 / (1024 ** 2),
        "full_head_mb_int8": bytes_full_int8 / (1024 ** 2),
        "elapsed_sec": round(time.time() - t_start, 2),
        "slices": res_slices,
    }
    print(
        f"  => {out['name']}: NLL={res_slices['all']['nll']:.4f} (dNLL={out['delta_nll_all']:+.4f}), "
        f"t1_r3={res_slices['all']['top1_r3']:.4f}, rareRec5={out['rare24k_recall5_vs_full']:.3f}, "
        f"cHit1={out['cluster_route_hit_r1']*100:.1f}%, cHit3={out['cluster_route_hit_r3']*100:.1f}%, "
        f"tail_r1={out['tail_hit_rate_r1']*100:.1f}%, tail_r3={out['tail_hit_rate_r3']*100:.1f}%, "
        f"s1={out['stage1_mb_int8']:.1f}MB ({out['elapsed_sec']}s)",
        flush=True,
    )
    return out


# ---------------------------------------------------------------------------
# Micro-benchmark: ms/token for Full Softmax vs Two-Stage Cascade (batch=1)
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_lm_head_microbench(
    vocab_size: int = 151936,
    hidden_dim: int = 1024,
    configs: Sequence[Tuple[str, int, int, int, float]] = (
        ("full_152k", 151936, 0, 0, 0.0),
        ("full_131k_tekken", 131072, 0, 0, 0.0),
        ("H24k_K2k_c54_r1_10pct", 24000, 2000, 64, 0.10),
        ("H24k_K2k_c54_r3_25pct", 24000, 2000, 192, 0.25),
        ("H24k_K4k_c32_r1_10pct", 24000, 4000, 32, 0.10),
        ("H24k_K10k_c13_r1_10pct", 24000, 10000, 13, 0.10),
        ("H10k_K20k_c7_r1_20pct", 10000, 20000, 7, 0.20),
    ),
    iters: int = 200,
    device: Optional[torch.device] = None,
) -> List[Dict[str, Any]]:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    print(f"\n[Bench] Running lm_head micro-benchmark on {device} (dtype={dtype}, iters={iters})...", flush=True)
    x = torch.randn(1, hidden_dim, device=device, dtype=dtype)
    results: List[Dict[str, Any]] = []
    full_ms = None

    for name, n_h, k_c, s2_rows, hit_rate in configs:
        W1 = torch.randn(n_h + k_c, hidden_dim, device=device, dtype=dtype)
        W2 = torch.randn(max(1, s2_rows), hidden_dim, device=device, dtype=dtype) if s2_rows > 0 else None

        # Warmup
        for _ in range(20):
            _ = F.linear(x, W1)
            if W2 is not None:
                _ = F.linear(x, W2)
        if device.type == "cuda":
            torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(iters):
            _ = F.linear(x, W1)
        if device.type == "cuda":
            torch.cuda.synchronize()
        ms_s1 = (time.perf_counter() - t0) * 1000.0 / iters

        ms_s2 = 0.0
        if W2 is not None and hit_rate > 0:
            t1 = time.perf_counter()
            for _ in range(iters):
                _ = F.linear(x, W2)
            if device.type == "cuda":
                torch.cuda.synchronize()
            ms_s2 = (time.perf_counter() - t1) * 1000.0 / iters

        eff_ms = ms_s1 + hit_rate * ms_s2
        if name == "full_152k":
            full_ms = eff_ms
        speedup = (full_ms / eff_ms) if (full_ms and eff_ms > 0) else 1.0
        row = {
            "name": name,
            "device": str(device),
            "dtype": str(dtype),
            "stage1_rows": n_h + k_c,
            "stage2_rows": s2_rows,
            "hit_rate": hit_rate,
            "ms_stage1": round(ms_s1, 4),
            "ms_stage2": round(ms_s2, 4),
            "ms_effective": round(eff_ms, 4),
            "speedup_vs_full152k": round(speedup, 2),
        }
        results.append(row)
        print(f"  {name:26s} | s1={ms_s1:.3f}ms | s2={ms_s2:.3f}ms | eff={eff_ms:.3f}ms | speedup={speedup:.2f}x", flush=True)
        del W1, W2
    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Plan D PoC-5: Adaptive Softmax + Cluster C2F lm_head")
    p.add_argument("--model", type=str, default="Qwen/Qwen3-0.6B")
    p.add_argument("--train-tokens", type=int, default=180000)
    p.add_argument("--val-tokens", type=int, default=35000)
    p.add_argument("--train-docs", type=int, default=2400)
    p.add_argument("--val-docs", type=int, default=600)
    p.add_argument("--max-seq-len", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--head-batch-size", type=int, default=1024)
    p.add_argument("--k-grid", type=str, default="1000,2000,4000,10000,20000")
    p.add_argument("--run-proj-opt", action="store_true", help="Also run d->256d bottleneck on best config")
    p.add_argument("--bench-only", action="store_true", help="Run only lm_head latency micro-benchmark")
    p.add_argument("--bench-iters", type=int, default=200)
    p.add_argument("--out-json", type=str, default=str(SCRIPT_DIR / "output" / "exp_plan_d_poc5_results.json"))
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.bench_only:
        bench = run_lm_head_microbench(iters=args.bench_iters, device=device)
        out_path.write_text(json.dumps({"microbench": bench}, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[Done] Saved micro-benchmark to {out_path}", flush=True)
        return

    k_grid = [int(x.strip()) for x in args.k_grid.split(",") if x.strip()]
    t_total = time.time()

    train_items, val_items = build_texts(
        train_docs_limit=args.train_docs,
        val_docs_limit=args.val_docs,
        seed=args.seed,
    )
    data = extract_hidden_cache(
        model_name=args.model,
        train_items=train_items,
        val_items=val_items,
        train_tok_limit=args.train_tokens,
        val_tok_limit=args.val_tokens,
        max_seq_len=args.max_seq_len,
        batch_size=args.batch_size,
        device=device,
    )

    lm_weight = data["lm_weight"]
    train_freq = data["train_freq"]
    tok_script = data["tok_script"]
    V, d = lm_weight.shape

    ref = compute_full_softmax_reference(
        lm_weight=lm_weight,
        h_val=data["h_val"],
        t_val=data["t_val"],
        l_val=data["l_val"],
        kb36_val=data["kb36_val"],
        tok_is_code=data["tok_is_code"],
        device=device,
    )

    # Eval head 24K mask for apples-to-apples rare_tail comparison across ALL experiments
    order_global = np.argsort(-train_freq, kind="stable")
    eval_head_mask_24k = np.zeros(V, dtype=np.bool_)
    eval_head_mask_24k[order_global[:24000]] = True
    rare24_rate = float((~eval_head_mask_24k[data["t_val"].numpy()]).mean())
    print(f"[Ref] Val rare_tail (>24K) rate: {rare24_rate*100:.2f}% | uniq_train_toks={(train_freq > 0).sum():,}", flush=True)

    baselines: List[Dict[str, Any]] = []
    for keep_k in (37000, 50176):
        if keep_k < V:
            baselines.append(
                eval_truncated_vocab_baseline(
                    lm_weight=lm_weight,
                    train_freq=train_freq,
                    keep_k=keep_k,
                    h_val=data["h_val"],
                    t_val=data["t_val"],
                    l_val=data["l_val"],
                    kb36_val=data["kb36_val"],
                    tok_is_code=data["tok_is_code"],
                    ref_nll_all=ref["summary"]["all"]["nll"],
                    device=device,
                )
            )

    # Precompute L2-normalized embedding matrix for fast clustering
    emb_np = lm_weight.numpy().astype(np.float32)
    emb_norm = emb_np / np.maximum(np.linalg.norm(emb_np, axis=1, keepdims=True), 1e-8)

    experiments: List[Dict[str, Any]] = []

    # 1) Head-First (N_head=24K) over K grid, emb-only with l2mean_rem
    for K in k_grid:
        part = build_partition(
            lm_weight, train_freq, tok_script,
            strategy="head_first", n_head=24000, target_k=K,
            use_script=False, emb_norm_cache=emb_norm, seed=args.seed,
        )
        experiments.append(
            train_and_eval_cluster_head(
                part, lm_weight, "l2mean_rem", data, ref, eval_head_mask_24k,
                device=device, epochs=args.epochs, batch_size=args.head_batch_size, seed=args.seed,
            )
        )
        # Script-aware + learned_c at representative K=2000 & 4000
        if K in (2000, 4000):
            experiments.append(
                train_and_eval_cluster_head(
                    part, lm_weight, "learned_c", data, ref, eval_head_mask_24k,
                    device=device, epochs=args.epochs, batch_size=args.head_batch_size, seed=args.seed,
                )
            )
            part_sc = build_partition(
                lm_weight, train_freq, tok_script,
                strategy="head_first", n_head=24000, target_k=K,
                use_script=True, emb_norm_cache=emb_norm, seed=args.seed,
            )
            experiments.append(
                train_and_eval_cluster_head(
                    part_sc, lm_weight, "l2mean_rem", data, ref, eval_head_mask_24k,
                    device=device, epochs=args.epochs, batch_size=args.head_batch_size, seed=args.seed,
                )
            )

    # 2) Cluster-First, Head-Extract (N_head=24K and N_head=10K)
    cf_configs = [
        (24000, 2000, False),
        (24000, 4000, False),
        (24000, 10000, False),
        (24000, 20000, False),
        (10000, 20000, False),
        (24000, 4000, True),
    ]
    for n_h, K, use_sc in cf_configs:
        if K not in k_grid and K not in (20000,):
            continue
        part_cf = build_partition(
            lm_weight, train_freq, tok_script,
            strategy="cluster_first", n_head=n_h, target_k=K,
            use_script=use_sc, emb_norm_cache=emb_norm, seed=args.seed,
        )
        experiments.append(
            train_and_eval_cluster_head(
                part_cf, lm_weight, "l2mean_rem", data, ref, eval_head_mask_24k,
                device=device, epochs=args.epochs, batch_size=args.head_batch_size, seed=args.seed,
            )
        )
        experiments.append(
            train_and_eval_cluster_head(
                part_cf, lm_weight, "l2mean_orig", data, ref, eval_head_mask_24k,
                device=device, epochs=args.epochs, batch_size=args.head_batch_size, seed=args.seed,
            )
        )
        if K == 4000 and n_h == 24000 and not use_sc:
            experiments.append(
                train_and_eval_cluster_head(
                    part_cf, lm_weight, "learned_c", data, ref, eval_head_mask_24k,
                    device=device, epochs=args.epochs, batch_size=args.head_batch_size, seed=args.seed,
                )
            )

    # Optional: narrow bottleneck d->256d on the best-scoring experiment
    best_exp = min(experiments, key=lambda x: x["delta_nll_all"])
    if args.run_proj_opt:
        print(f"\n[Proj] Running d->256d bottleneck on best config: {best_exp['name']}", flush=True)
        part_best = build_partition(
            lm_weight, train_freq, tok_script,
            strategy=best_exp["strategy"],
            n_head=best_exp["n_head"],
            target_k=best_exp["n_clusters"],
            use_script=best_exp["use_script"],
            emb_norm_cache=emb_norm,
            seed=args.seed,
        )
        experiments.append(
            train_and_eval_cluster_head(
                part_best, lm_weight, best_exp["rep_mode"], data, ref, eval_head_mask_24k,
                device=device, epochs=args.epochs, batch_size=args.head_batch_size,
                proj_dim=256, seed=args.seed,
            )
        )

    # Micro-benchmark on current device using real hit rates from best config
    bench = run_lm_head_microbench(
        vocab_size=V,
        hidden_dim=d,
        configs=(
            ("full_152k", V, 0, 0, 0.0),
            ("full_131k_tekken", 131072, 0, 0, 0.0),
            ("best_r1", best_exp["n_head"], best_exp["n_clusters"], int(round(best_exp["mean_cluster_size"])), best_exp["tail_hit_rate_r1"]),
            ("best_r3", best_exp["n_head"], best_exp["n_clusters"], int(round(best_exp["mean_cluster_size"] * 3)), best_exp["tail_hit_rate_r3"]),
            ("H24k_K2k_r1_10pct", 24000, 2000, 64, 0.10),
            ("H24k_K4k_r1_10pct", 24000, 4000, 32, 0.10),
            ("H24k_K10k_r1_10pct", 24000, 10000, 13, 0.10),
            ("H10k_K20k_r1_20pct", 10000, 20000, 7, 0.20),
        ),
        iters=args.bench_iters,
        device=device,
    )

    payload = {
        "meta": {
            "model": args.model,
            "vocab_size": V,
            "hidden_dim": d,
            "train_tokens": int(data["h_train"].shape[0]),
            "val_tokens": int(data["h_val"].shape[0]),
            "kb36_tokens": int((data["kb36_val"] == 1).sum().item()),
            "device": str(device),
            "total_elapsed_sec": round(time.time() - t_total, 2),
        },
        "reference_full": ref["summary"],
        "baselines_truncated": baselines,
        "experiments": experiments,
        "best_experiment": best_exp["name"],
        "microbench": bench,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[Done] PoC-D5 finished in {time.time() - t_total:.1f}s. Saved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
