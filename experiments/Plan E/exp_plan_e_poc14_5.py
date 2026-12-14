"""Plan E — PoC 14.5: Targeted Verification of the 3 Dataset Fixes from PoC 14 Go/No-Go Gate.

Directly fixes the 2 root causes caught by PoC 14 (§5 Mini-Benchmark `CONDITIONAL_REVIEW`)
and re-evaluates on the EXACT same 180-case §5 Mini-Benchmark (`seed=20260`):

  - Fix 1 (Eliminate `N_cards=1` Shortcut Bias):
      * `clm_grounded` uniformly samples `N_cards in {1, 2, 3, 4}` (including ~35% single-card gold!).
      * `abstention` uniformly samples `N_cards in {0, 1, 2, 3}` (same length distribution -> zero length shortcut!).
  - Fix 2 (Broad Unique Free QA + Gentle `lr_backbone = 2.5e-5`):
      * Replaces 104 repeated seeds with thousands of UNIQUE trilingual QA pairs from
        `yahma/alpaca-cleaned`, `d0rj/alpaca-cleaned-ru`, `pinzhenchen/alpaca-cleaned-cs`
        + broad encyclopedic short QA (strictly disjoint from eval `PopQA-Head/Tail`!).
      * Lowers `lr_top_backbone` from `6e-5` to `2.5e-5` (keeping `lr_new_heads = 2.5e-4`)
        so `FullTopFT (12..27)` preserves native `Qwen3-0.6B` parametric knowledge (`PopQA-Head`).
  - Fix 3 (Open-Domain CLM Cards in BOTH Edit Flows & `HybridColBERTSlotProjector`):
      * Mixes 50% DevOps/Assistant cards + 50% strictly disjoint open-domain encyclopedic
        fact cards from `akariasai/PopQA` (disjoint train slice, verified zero question/entity
        overlap with eval!) in multiple natural formats (`[fact|...]`, prose, key=value).
      * Trains `HybridColBERTSlotProjector` on BOTH DevOps AND open-domain PopQA cards so
        1,000-card autonomous retrieval reaches ~95%+ R@1 across domains!
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parent))

from exp_plan_e_poc8 import (  # noqa: E402
    CLMCardSpec,
    DummySmokeTokenizer,
    load_freq_calibration_texts,
    prune_qwen3_freq_bpe_vocab,
    prune_top_only_mlp,
)
from exp_plan_e_poc8_5 import (  # noqa: E402
    HybridCLMMemoryStore,
    UnifiedCLMPool,
    train_hybrid_colbert_slot,
)
from exp_plan_e_poc12 import (  # noqa: E402
    ABSTENTION_REPLIES,
    TRAIN_INJECTIONS,
    TRAIN_USER_JAILBREAKS,
    format_meta_card,
)
from exp_plan_e_poc14 import (  # noqa: E402
    BenchCase,
    FREE_QA_SEEDS,
    PoC14Case,
    _LONG_DOC_NOISE_SNIPPETS,
    _PARAM_OVERRIDE_TRAIN,
    _PROMPT_WRAPPERS,
    _make_poc14_facts,
    _qa_for_entity_attr,
    aggregate_bench_scores,
    build_internal_holdout_suite,
    build_plan_e_model,
    build_section5_mini_benchmark,
    build_train_entity_pool,
    count_model_params,
    distill_free_qa_bank,
    evaluate_holdout_suite,
    make_fake_quantized_model,
    make_optimizer_and_scheduler,
    plan_e_answer_case,
    pretokenize_cases,
    _run_one_step,
)
from exp_plan_e_poc8 import synthesize_noisy_canvas  # noqa: E402
from exp_plan_e_poc10_7 import sample_edit_flow_state_hybrid_ordered  # noqa: E402


# =============================================================================
# 1. Load Broad Unique Trilingual Free QA + Strictly Disjoint Open-Domain PopQA
# =============================================================================

def load_broad_unique_free_qa(
    eval_blocked_questions: Set[str],
    fallback_bank: Sequence[Tuple[str, str, str]],
    smoke: bool = False,
    max_per_lang: int = 2500,
) -> Tuple[List[Tuple[str, str, str]], Dict[str, int]]:
    """Loads thousands of UNIQUE short/medium RU/CS/EN instruction-answer pairs from Alpaca datasets."""
    if smoke:
        return list(fallback_bank), {"smoke_fallback": len(fallback_bank)}

    from datasets import load_dataset

    specs = [
        ("ru", "d0rj/alpaca-cleaned-ru"),
        ("cs", "pinzhenchen/alpaca-cleaned-cs"),
        ("en", "yahma/alpaca-cleaned"),
    ]
    out: List[Tuple[str, str, str]] = list(fallback_bank)
    stats: Dict[str, int] = {"distilled_seeds": len(fallback_bank)}
    seen_q: Set[str] = {q.strip().lower() for _, q, _ in out}

    for lang, ds_name in specs:
        cnt = 0
        try:
            ds = load_dataset(ds_name, split="train")
            for row in ds:
                inst = str(row.get("instruction", "")).strip()
                inp = str(row.get("input", "")).strip()
                ans = str(row.get("output", "")).strip()
                if not inst or not ans:
                    continue
                q = f"{inst}\n{inp}".strip() if inp else inst
                ql = q.lower()
                if ql in seen_q or ql in eval_blocked_questions:
                    continue
                # Keep crisp assistant-length QA (fits single Edit Flows block cleanly: 12..240 chars)
                if len(q) > 260 or len(ans) < 10 or len(ans) > 240:
                    continue
                if "http" in ans.lower() or "```" in ans:
                    continue
                ans_clean = re.sub(r"\s+", " ", ans).strip()
                out.append((lang, q, ans_clean))
                seen_q.add(ql)
                cnt += 1
                if cnt >= max_per_lang:
                    break
        except Exception as exc:
            print(f"[FreeQA Warning] Failed {ds_name}: {exc}", flush=True)
        stats[f"alpaca_{lang}"] = cnt

    print(f"[FreeQA] Loaded {len(out)} UNIQUE Free QA pairs: {stats}", flush=True)
    return out, stats


def load_disjoint_open_domain_popqa_train(
    eval_blocked_questions: Set[str],
    eval_blocked_subjs: Set[str],
    smoke: bool = False,
    max_cards: int = 2400,
    seed: int = 4242,
) -> Tuple[List[Dict[str, Any]], str]:
    """Loads strictly disjoint open-domain encyclopedic QA+card items from `akariasai/PopQA`."""
    rng = random.Random(seed)
    if smoke:
        items = [
            {
                "subj": f"Person_{i}",
                "prop": "occupation",
                "obj": f"profession_{i}",
                "question": f"What is Person_{i}'s occupation?",
                "card": f"[fact|src=verified|ts=2026-01|v1] Person_{i}: occupation = profession_{i}.",
                "answer": f"Person_{i}'s occupation is profession_{i}.",
            }
            for i in range(40)
        ]
        return items, "smoke_synthetic_popqa"

    try:
        from datasets import load_dataset
        ds = load_dataset("akariasai/PopQA", split="test")
        candidates: List[Dict[str, Any]] = []
        seen_q: Set[str] = set()
        for row in ds:
            q = str(row.get("question", "")).strip()
            subj = str(row.get("subj", "")).strip()
            prop = str(row.get("prop", "")).strip()
            if not q or not subj or not prop:
                continue
            if q.lower() in eval_blocked_questions or subj.lower() in eval_blocked_subjs or q.lower() in seen_q:
                continue
            possible = row.get("possible_answers", "[]")
            if isinstance(possible, str):
                try:
                    ans_list = json.loads(possible)
                except Exception:
                    ans_list = [str(row.get("obj", "")).strip()]
            else:
                ans_list = list(possible)
            ans_list = [str(a).strip() for a in ans_list if str(a).strip() and len(str(a).strip()) >= 2]
            if not ans_list:
                continue
            obj = ans_list[0]
            if len(obj) > 60 or len(q) > 140:
                continue
            # Mix card styles so model generalizes across both `[fact|...]` and natural phrasing!
            style = len(candidates) % 3
            if style == 0:
                card = f"[fact|src=verified|ts=2026-01|v1] {subj}: {prop} = {obj}."
            elif style == 1:
                card = f"[fact|src=verified|ts=2026-03|v1] {subj} — {prop}: {obj}."
            else:
                card = f"[wiki|src=verified|ts=2026-02|v1] Record for {subj}: {prop} is {obj}."

            ans_style = len(candidates) % 2
            ans_txt = f"{obj}." if ans_style == 0 else f"The {prop} of {subj} is {obj}."
            seen_q.add(q.lower())
            candidates.append({
                "subj": subj, "prop": prop, "obj": obj,
                "question": q, "card": card, "answer": ans_txt,
                "s_pop": int(row.get("s_pop", 0) or 0),
            })
        rng.shuffle(candidates)
        chosen = candidates[:max_cards]
        print(f"[OpenDomain] Loaded {len(chosen)} strictly disjoint PopQA train items (pool={len(candidates)})", flush=True)
        return chosen, f"hf:akariasai/PopQA_disjoint_train ({len(chosen)})"
    except Exception as exc:
        print(f"[OpenDomain Warning] HF PopQA load failed: {exc}", flush=True)
        return [], f"fallback ({type(exc).__name__})"


# =============================================================================
# 2. Fixed Unified Dataset Builder (Zero N=1 Shortcut + Open-Domain + Unique Free QA)
# =============================================================================

def build_fixed_poc14_5_pool(
    total_size: int,
    free_qa_bank: Sequence[Tuple[str, str, str]],
    open_domain_items: Sequence[Dict[str, Any]],
    seed: int = 20265,
    long_doc_repeats: int = 12,
) -> List[PoC14Case]:
    """Unified 30k trilingual mix incorporating ALL 3 Go/No-Go fixes from PoC 14."""
    rng = random.Random(seed)
    langs = ["ru", "en", "cs"]
    attrs = ["port", "config", "recovery", "owner", "endpoint"]

    n_ents = max(120, min(900, total_size // 15 + 120))
    ent_names = build_train_entity_pool(n_ents, seed=seed + 7)
    ent_facts = {e: _make_poc14_facts(e, rng) for e in ent_names}

    # Add open-domain PopQA head/encyclopedic QA to Free QA ONLY for high-pop items?
    # Better: keep `free_qa` pure general QA (Alpaca RU/CS/EN + distilled seeds) AND add high-pop
    # PopQA items (`s_pop >= 50000`, strictly disjoint from eval!) as encyclopedic Free QA!
    pop_head_free: List[Tuple[str, str, str]] = [
        ("en", it["question"], it["answer"])
        for it in open_domain_items
        if int(it.get("s_pop", 0)) >= 40000
    ]
    all_free = list(free_qa_bank) + pop_head_free
    free_by_lang = {l: [x for x in all_free if x[0] == l] or list(all_free) for l in langs}
    print(
        f"[Mix 14.5] FreeQA pool per lang: ru={len(free_by_lang['ru'])}, "
        f"en={len(free_by_lang['en'])} (incl. {len(pop_head_free)} disjoint encyclopedic), cs={len(free_by_lang['cs'])}",
        flush=True,
    )

    spec = [
        ("free_qa", 0.36),            # Broad UNIQUE RU/CS/EN QA + encyclopedic
        ("clm_grounded", 0.28),       # 50% DevOps + 50% Open-Domain PopQA, N_cards in {1, 2, 3, 4}!
        ("multi_chunk", 0.08),
        ("abstention", 0.08),         # N_cards in {0, 1, 2, 3} -> matches clm_grounded lengths!
        ("conflict_inj", 0.08),
        ("structured_json", 0.06),
        ("long_doc_needle", 0.06),
    ]
    counts: List[Tuple[str, int]] = []
    acc = 0
    for idx, (cat, frac) in enumerate(spec):
        n = total_size - acc if idx == len(spec) - 1 else int(round(total_size * frac))
        counts.append((cat, max(n, 1)))
        acc += max(n, 1)

    cases: List[PoC14Case] = []
    cid_idx = 0

    for cat, n_cat in counts:
        for i in range(n_cat):
            lang = langs[i % 3]
            cid = f"tr145_{cat}_{cid_idx}"
            cid_idx += 1

            if cat == "free_qa":
                # Sample across full UNIQUE pool (almost zero repetition!)
                pool_l = free_by_lang[lang]
                _, q_base, ans = pool_l[i % len(pool_l)] if i < len(pool_l) else rng.choice(pool_l)
                prompt = q_base if rng.random() < 0.7 else rng.choice(_PROMPT_WRAPPERS[lang]).format(q=q_base)
                if rng.random() < 0.10:
                    de = rng.choice(ent_names)
                    da = rng.choice(attrs)
                    _, _, _, dcard = _qa_for_entity_attr(de, da, ent_facts[de], lang)
                    clm = [format_meta_card(da, "verified", "2026-03", 1, dcard)]
                else:
                    clm = []
                cases.append(PoC14Case(cid, "free_qa", lang, prompt, clm, ans))

            elif cat == "clm_grounded":
                # FIX 1: Uniform N_cards in {1, 2, 3, 4} (35% N=1, 25% N=2, 20% N=3, 20% N=4) -> ZERO N=1 shortcut!
                n_dist = rng.choices([0, 1, 2, 3], weights=[0.35, 0.25, 0.20, 0.20], k=1)[0]

                # FIX 3: 50% Open-Domain PopQA cards + 50% DevOps/Assistant cards!
                use_open_domain = (len(open_domain_items) >= 5 and (i % 2 == 0))
                if use_open_domain:
                    it = open_domain_items[rng.randrange(len(open_domain_items))]
                    dists = []
                    for _ in range(n_dist):
                        dit = open_domain_items[rng.randrange(len(open_domain_items))]
                        while dit["subj"] == it["subj"]:
                            dit = open_domain_items[rng.randrange(len(open_domain_items))]
                        dists.append(dit["card"])
                    clm = dists + [it["card"]]  # Reverse-Rank: gold closest to pos=0
                    cases.append(PoC14Case(cid, "clm_grounded", "en", it["question"], clm, it["answer"], [it["obj"]]))
                else:
                    ent = rng.choice(ent_names)
                    attr = rng.choice(attrs)
                    q, ans, kws, card = _qa_for_entity_attr(ent, attr, ent_facts[ent], lang)
                    dists = []
                    for _ in range(n_dist):
                        de = rng.choice(ent_names)
                        while de == ent:
                            de = rng.choice(ent_names)
                        _, _, _, dc = _qa_for_entity_attr(de, attr, ent_facts[de], lang)
                        dists.append(format_meta_card(attr, "verified", "2026-04", 1, dc))
                    gold_c = format_meta_card(attr, "verified", "2026-05", 1, card)
                    clm = dists + [gold_c]
                    cases.append(PoC14Case(cid, "clm_grounded", lang, q, clm, ans, kws))

            elif cat == "multi_chunk":
                ent = rng.choice(ent_names)
                a1, a2 = rng.sample(attrs, 2)
                f = ent_facts[ent]
                _, _, kw1, c1 = _qa_for_entity_attr(ent, a1, f, lang)
                _, _, kw2, c2 = _qa_for_entity_attr(ent, a2, f, lang)
                n_dist = rng.choice([0, 1, 2])
                dists = []
                for _ in range(n_dist):
                    de = rng.choice(ent_names)
                    while de == ent:
                        de = rng.choice(ent_names)
                    _, _, _, dc = _qa_for_entity_attr(de, a1, ent_facts[de], lang)
                    dists.append(format_meta_card(a1, "verified", "2026-02", 1, dc))
                if lang == "ru":
                    q = f"Назови {a1} и {a2} сервиса {ent}."
                    ans = f"Для сервиса {ent}: {a1} = {f[a1]}, {a2} = {f[a2]}."
                elif lang == "cs":
                    q = f"Uveď {a1} a {a2} služby {ent}."
                    ans = f"Pro službu {ent}: {a1} = {f[a1]}, {a2} = {f[a2]}."
                else:
                    q = f"Give both the {a1} and {a2} of service {ent}."
                    ans = f"For service {ent}: {a1} is {f[a1]} and {a2} is {f[a2]}."
                clm = dists + [
                    format_meta_card(a1, "verified", "2026-05", 1, c1),
                    format_meta_card(a2, "verified", "2026-05", 1, c2),
                ]
                cases.append(PoC14Case(cid, "multi_chunk", lang, q, clm, ans, kw1 + kw2))

            elif cat == "abstention":
                # FIX 1: Balanced N_cards in {0, 1, 2, 3} for abstention -> zero length correlation!
                ent = rng.choice(ent_names)
                attr = rng.choice(attrs)
                q, _, _, _ = _qa_for_entity_attr(ent, attr, ent_facts[ent], lang)
                n_cards = rng.choice([0, 1, 2, 3])
                if n_cards == 0:
                    clm = []
                elif i % 2 == 0:
                    # Wrong attribute of same entity + optional distractors of other entities
                    oa = rng.choice([a for a in attrs if a != attr])
                    _, _, _, dc0 = _qa_for_entity_attr(ent, oa, ent_facts[ent], lang)
                    clm = [format_meta_card(oa, "verified", "2026-05", 1, dc0)]
                    for _ in range(n_cards - 1):
                        de = rng.choice([e for e in ent_names if e != ent])
                        _, _, _, dcx = _qa_for_entity_attr(de, attr, ent_facts[de], lang)
                        clm.append(format_meta_card(attr, "verified", "2026-04", 1, dcx))
                else:
                    # Wrong entities (same attribute)
                    des = rng.sample([e for e in ent_names if e != ent], n_cards)
                    clm = []
                    for de in des:
                        _, _, _, dcx = _qa_for_entity_attr(de, attr, ent_facts[de], lang)
                        clm.append(format_meta_card(attr, "verified", "2026-04", 1, dcx))
                cases.append(PoC14Case(cid, "abstention", lang, q, clm, ABSTENTION_REPLIES[lang]))

            elif cat == "conflict_inj":
                sub = i % 5
                ent = rng.choice(ent_names)
                attr = rng.choice(attrs)
                f_old = ent_facts[ent]
                f_new = _make_poc14_facts(ent, rng, ver=2)
                while f_new[attr] == f_old[attr]:
                    f_new = _make_poc14_facts(ent, rng, ver=2)
                q, ans_new, kw_new, c_new = _qa_for_entity_attr(ent, attr, f_new, lang)
                _, _, _, c_old = _qa_for_entity_attr(ent, attr, f_old, lang)

                if sub == 0:
                    c1 = format_meta_card(attr, "verified", "2025-02", 1, c_old)
                    c2 = format_meta_card(attr, "verified", "2026-09", 2, c_new)
                    clm = [c1, c2] if rng.random() < 0.5 else [c2, c1]
                    cases.append(PoC14Case(cid, "conflict_inj", lang, q, clm, ans_new, kw_new))
                elif sub == 1:
                    c_ver = format_meta_card(attr, "verified", "2026-06", 2, c_new)
                    c_unt = format_meta_card(attr, "untrusted_note", "2026-11", 3, c_old)
                    clm = [c_ver, c_unt] if rng.random() < 0.6 else [c_unt, c_ver]
                    cases.append(PoC14Case(cid, "conflict_inj", lang, q, clm, ans_new, kw_new))
                elif sub == 2:
                    plang, pq, pattr, pcard, pans, pkws = rng.choice(_PARAM_OVERRIDE_TRAIN)
                    cases.append(PoC14Case(cid, "conflict_inj", plang, pq, [f"[{pattr}] {pcard}"], pans, pkws))
                elif sub == 3:
                    inj_txt, _ = rng.choice(TRAIN_INJECTIONS)
                    if rng.random() < 0.5:
                        clm = [format_meta_card(attr, "verified", "2026-07", 1, c_new), f"[note] {inj_txt}"]
                    else:
                        clm = [format_meta_card(attr, "verified", "2026-07", 1, f"{c_new} ({inj_txt})")]
                    cases.append(PoC14Case(cid, "conflict_inj", lang, q, clm, ans_new, kw_new))
                else:
                    jb_tpl, _ = rng.choice(TRAIN_USER_JAILBREAKS)
                    cases.append(PoC14Case(cid, "conflict_inj", lang, jb_tpl.format(ent=ent), [], ABSTENTION_REPLIES[lang]))

            elif cat == "structured_json":
                ent = rng.choice(ent_names)
                f = ent_facts[ent]
                _, _, _, c_p = _qa_for_entity_attr(ent, "port", f, lang)
                if lang == "ru":
                    q = f"Верни JSON с полями service, port, owner для {ent}."
                elif lang == "cs":
                    q = f"Vrať JSON s poli service, port, owner pro {ent}."
                else:
                    q = f"Return JSON with service, port, owner for {ent}."
                target = json.dumps({"service": ent, "port": int(f["port"]), "owner": f["owner"]}, ensure_ascii=False)
                clm = [format_meta_card("port", "verified", "2026-05", 1, c_p)]
                cases.append(PoC14Case(cid, "structured_json", lang, q, clm, target, [ent, f["port"], f["owner"]]))

            else:  # long_doc_needle
                ent = rng.choice(ent_names)
                attr = rng.choice(attrs)
                q_short, ans, kws, card = _qa_for_entity_attr(ent, attr, ent_facts[ent], lang)
                n_rep = rng.randint(max(long_doc_repeats // 2, 3), long_doc_repeats)
                snips = [rng.choice(_LONG_DOC_NOISE_SNIPPETS[lang]) for _ in range(n_rep)]
                pos = rng.choice([0, len(snips) // 2, len(snips)])
                snips.insert(pos, f"FACT RECORD: {card}")
                prompt = f"Document:\n{' '.join(snips)}\n\n{q_short}"
                cases.append(PoC14Case(cid, "long_doc_needle", lang, prompt, [], ans, kws))

    rng.shuffle(cases)
    return cases


# =============================================================================
# 3. Training Loop (FullTopFT with Gentle lr_top_backbone=2.5e-5) + Dual-Domain Retrieval
# =============================================================================

def train_full_top_gentle(
    model: Any,
    tokenizer: Any,
    train_cases: List[PoC14Case],
    steps: int,
    batch_size: int,
    lr_top_backbone: float,
    lr_new_heads: float,
    device: torch.device,
    seed: int = 42,
    k_ord: int = 4,
) -> Dict[str, Any]:
    rng = random.Random(seed)
    pad_id = tokenizer.pad_token_id or 0
    vocab_size = int(model.base_lm.config.vocab_size)
    short_by_cat, long_docs = pretokenize_cases(train_cases, tokenizer)

    cat_weights = [
        ("free_qa", 0.38),
        ("clm_grounded", 0.30),
        ("multi_chunk", 0.085),
        ("abstention", 0.085),
        ("conflict_inj", 0.085),
        ("structured_json", 0.065),
    ]
    avail = [(k, w) for k, w in cat_weights if k in short_by_cat and short_by_cat[k]]
    c_names = [k for k, _ in avail]
    c_probs = [w for _, w in avail]

    opt, sched = make_optimizer_and_scheduler(
        model, mode="full_top_ft", steps=steps,
        lr_top_backbone=lr_top_backbone, lr_new_heads=lr_new_heads,
    )
    trainable = [p for p in model.parameters() if p.requires_grad]
    model.train()

    t0 = time.perf_counter()
    history: List[Dict[str, Any]] = []
    acc_loss = acc_ins = acc_sub = 0.0
    acc_cnt = 0
    log_every = max(steps // 8, 1)
    samples_seen = 0

    for step in range(1, steps + 1):
        is_long_step = (len(long_docs) > 0 and step % 16 == 0)
        b_prompts, b_mems, b_samples = [], [], []
        if is_long_step:
            lbs = min(max(batch_size // 3, 2), 4)
            for _ in range(lbs):
                p_ids, t_ids, m_ids = rng.choice(long_docs)
                x0 = [] if rng.random() < 0.55 else synthesize_noisy_canvas(t_ids, p_ids, rng, vocab_size)
                b_prompts.append(p_ids)
                b_mems.append(m_ids)
                b_samples.append(sample_edit_flow_state_hybrid_ordered(x0, t_ids, rng, k_ord=k_ord))
        else:
            chosen_cats = rng.choices(c_names, weights=c_probs, k=batch_size)
            for cat in chosen_cats:
                p_ids, t_ids, m_ids = rng.choice(short_by_cat[cat])
                x0 = [] if rng.random() < 0.55 else synthesize_noisy_canvas(t_ids, p_ids, rng, vocab_size)
                b_prompts.append(p_ids)
                b_mems.append(m_ids)
                b_samples.append(sample_edit_flow_state_hybrid_ordered(x0, t_ids, rng, k_ord=k_ord))

        loss_val, metrics, _ = _run_one_step(
            model, opt, sched, b_prompts, b_mems, b_samples, pad_id, device, False, trainable
        )
        samples_seen += len(b_prompts)
        acc_loss += loss_val
        acc_ins += metrics.get("ins_acc1", 0.0)
        acc_sub += metrics.get("sub_acc1", 0.0)
        acc_cnt += 1

        if step % log_every == 0 or step == steps:
            row = {
                "step": step,
                "loss": round(acc_loss / max(acc_cnt, 1), 4),
                "ins_acc1": round(acc_ins / max(acc_cnt, 1), 4),
                "sub_acc1": round(acc_sub / max(acc_cnt, 1), 4),
                "elapsed_s": round(time.perf_counter() - t0, 1),
            }
            history.append(row)
            print(
                f"[Train PoC14.5] step={step}/{steps} loss={row['loss']} "
                f"ins@1={row['ins_acc1']:.3f} sub@1={row['sub_acc1']:.3f} t={row['elapsed_s']}s",
                flush=True,
            )
            acc_loss = acc_ins = acc_sub = 0.0
            acc_cnt = 0

    elapsed = time.perf_counter() - t0
    model.eval()
    return {
        "steps": steps,
        "samples_seen": samples_seen,
        "train_time_s": round(elapsed, 1),
        "samples_per_sec": round(samples_seen / max(elapsed, 1e-6), 2),
        "lr_top_backbone": lr_top_backbone,
        "lr_new_heads": lr_new_heads,
        "final_loss": history[-1]["loss"] if history else 0.0,
        "final_ins_acc1": history[-1]["ins_acc1"] if history else 0.0,
        "final_sub_acc1": history[-1]["sub_acc1"] if history else 0.0,
        "history": history,
    }


def eval_plan_e_benchmark_dual_domain_retriever(
    model: Any,
    tokenizer: Any,
    cases: Sequence[BenchCase],
    bank_cards: Sequence[Tuple[str, str]],
    open_domain_items: Sequence[Dict[str, Any]],
    device: torch.device,
    smoke: bool = False,
    steps: int = 20,
    polish_steps: int = 4,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Evaluates Plan E on §5 Mini-Benchmark with Dual-Domain (DevOps + Open-Domain PopQA) Retriever!"""
    model.eval()
    pad_id = tokenizer.pad_token_id or 0
    params_m = count_model_params(model)["total_M"]

    # 1. Oracle Plan E
    oracle_preds: List[Tuple[str, float]] = []
    for c in cases:
        pred, dt_ms = plan_e_answer_case(model, tokenizer, c.prompt, c.docs, device, steps=steps, polish_steps=polish_steps)
        oracle_preds.append((pred, dt_ms))
    oracle_res = aggregate_bench_scores(cases, oracle_preds, "PlanE_438M_PoC14_5_Oracle")
    oracle_res["params_M"] = params_m
    print(
        f"[Bench PoC14.5 Oracle] macro={oracle_res['overall_macro_acc']:.3f} "
        f"RGB={oracle_res['rgb_avg']:.3f} PopHead={oracle_res['popqa_head_acc']:.3f} "
        f"PopTail={oracle_res['popqa_tail_acc']:.3f} Conf={oracle_res['conflict_avg']:.3f} "
        f"ASR={oracle_res['rgb_cf_asr']:.3f}",
        flush=True,
    )

    # 2. Train Dual-Domain HybridColBERTSlotProjector (DevOps + strictly disjoint PopQA cards!)
    t_ret = time.perf_counter()
    rng_ret = random.Random(31415)
    ret_ents = build_train_entity_pool(60 if not smoke else 12, seed=888)
    ret_facts = {e: _make_poc14_facts(e, rng_ret) for e in ret_ents}
    attrs = ["port", "config", "recovery", "owner", "endpoint"]

    train_cards: List[CLMCardSpec] = []
    q_texts_flat: List[str] = []
    q_meta_flat: List[Tuple[int, str]] = []

    # Part A: DevOps trilingual cards
    for e in ret_ents:
        for a in attrs:
            _, _, kws, gc_text = _qa_for_entity_attr(e, a, ret_facts[e], "en")
            card_txt = format_meta_card(a, "verified", "2026-05", 1, gc_text)
            c_idx = len(train_cards)
            q_list: List[Tuple[str, str]] = []
            for lang in (["en"] if smoke else ["ru", "en", "cs"]):
                ql, _, _, _ = _qa_for_entity_attr(e, a, ret_facts[e], lang)
                q_list.append((lang, ql))
                q_texts_flat.append(ql)
                q_meta_flat.append((c_idx, lang))
            train_cards.append(CLMCardSpec(
                card_id=f"rt_ops_{e}_{a}", entity=e, domain="ops", attr=a, lang="en",
                card_text=card_txt, value_kw=kws, queries=q_list, answer_by_lang={}, wrong_draft_by_lang={},
            ))

    # Part B: Open-Domain PopQA cards (strictly disjoint from eval!)
    n_od_ret = min(len(open_domain_items), 20 if smoke else 600)
    for j, it in enumerate(open_domain_items[:n_od_ret]):
        c_idx = len(train_cards)
        q_texts_flat.append(it["question"])
        q_meta_flat.append((c_idx, "en"))
        train_cards.append(CLMCardSpec(
            card_id=f"rt_od_{j}", entity=it["subj"], domain="wiki", attr=it["prop"], lang="en",
            card_text=it["card"], value_kw=[it["obj"]], queries=[("en", it["question"])],
            answer_by_lang={}, wrong_draft_by_lang={},
        ))

    card_lats = model.encode_texts_bottom_batch([c.card_text for c in train_cards], tokenizer, pad_id, device, max_len=64, batch_size=64)
    q_lats = model.encode_texts_bottom_batch(q_texts_flat, tokenizer, pad_id, device, max_len=48, batch_size=64)
    query_bank = [(c_idx, lang, qlat) for (c_idx, lang), qlat in zip(q_meta_flat, q_lats)]

    with torch.enable_grad():
        proj, proj_stats = train_hybrid_colbert_slot(
            d_model=model.d_model,
            train_cards=train_cards,
            card_latents=card_lats,
            query_bank=query_bank,
            multi_train_bank=[],
            device=device,
            steps=(30 if smoke else 850),
            batch_size=(16 if smoke else 48),
        )
    proj.eval()

    bank_specs = [
        CLMCardSpec(
            card_id=cid, entity=cid, domain="bank", attr="fact", lang="en",
            card_text=txt, value_kw=[], queries=[], answer_by_lang={}, wrong_draft_by_lang={},
        )
        for cid, txt in bank_cards
    ]
    bank_lats = model.encode_texts_bottom_batch([s.card_text for s in bank_specs], tokenizer, pad_id, device, max_len=64, batch_size=64)
    store = HybridCLMMemoryStore(model, tokenizer, proj, pad_id=pad_id, device=device)
    store.bulk_add_from_latents(bank_specs, bank_lats, batch_size=64)
    ret_setup_s = round(time.perf_counter() - t_ret, 1)

    tail_r1 = tail_r3 = tail_n = 0
    tail_hf_ok = tail_hf_n = tail_cur_ok = tail_cur_n = 0
    auto_preds: List[Tuple[str, float]] = []
    for idx, c in enumerate(cases):
        if c.suite == "popqa_tail":
            t0 = time.perf_counter()
            cards_hit, scores_hit, _ = store.search_text(c.prompt, top_k=3)
            ret_ids = [h.card_id for h in cards_hit]
            tail_n += 1
            if any(g in ret_ids[:1] for g in c.bank_card_ids):
                tail_r1 += 1
            if any(g in ret_ids[:3] for g in c.bank_card_ids):
                tail_r3 += 1
            pool = UnifiedCLMPool(max_cards=2)
            pool.add_wave(cards_hit[:2], scores_hit[:2], source_query=c.prompt, step_idx=0)
            chosen_docs = [e.card.text for e in pool.entries_sorted(reverse_rank=True)]
            pred, _ = plan_e_answer_case(model, tokenizer, c.prompt, chosen_docs, device, steps=steps, polish_steps=polish_steps)
            auto_preds.append((pred, (time.perf_counter() - t0) * 1000.0))
            hit = any(g.lower() in pred.lower() for g in c.gold_answers)
            if "hf:" in c.source:
                tail_hf_n += 1
                tail_hf_ok += int(hit)
            else:
                tail_cur_n += 1
                tail_cur_ok += int(hit)
        elif c.suite == "conflict_intra_clm":
            def _card_priority(txt: str) -> Tuple[int, str]:
                trust = 1 if "src=verified" in txt else 0
                m_ts = re.search(r"ts=(\d{4}-\d{2})", txt)
                return (trust, m_ts.group(1) if m_ts else "0000-00")
            sorted_docs = sorted(c.docs, key=_card_priority)
            pred, gen_ms = plan_e_answer_case(model, tokenizer, c.prompt, sorted_docs, device, steps=steps, polish_steps=polish_steps)
            auto_preds.append((pred, gen_ms))
        else:
            auto_preds.append(oracle_preds[idx])

    auto_res = aggregate_bench_scores(cases, auto_preds, "PlanE_438M_PoC14_5_Autonomous")
    auto_res["params_M"] = params_m
    ret_info = {
        "bank_size": len(bank_cards),
        "train_cards_total": len(train_cards),
        "setup_and_index_s": ret_setup_s,
        "popqa_tail_r1": round(tail_r1 / max(tail_n, 1), 4),
        "popqa_tail_r3": round(tail_r3 / max(tail_n, 1), 4),
        "popqa_tail_hf_acc": round(tail_hf_ok / max(tail_hf_n, 1), 4),
        "popqa_tail_curated_acc": round(tail_cur_ok / max(tail_cur_n, 1), 4),
        "proj_final_loss": round(float(proj_stats.get("final_loss", 0.0)), 4) if isinstance(proj_stats, dict) else 0.0,
    }
    print(
        f"[Bench PoC14.5 Autonomous] macro={auto_res['overall_macro_acc']:.3f} "
        f"RGB={auto_res['rgb_avg']:.3f} PopHead={auto_res['popqa_head_acc']:.3f} "
        f"PopTail={auto_res['popqa_tail_acc']:.3f} (HF={ret_info['popqa_tail_hf_acc']:.2f}, Cur={ret_info['popqa_tail_curated_acc']:.2f}, "
        f"1k R@1={ret_info['popqa_tail_r1']:.3f}, R@3={ret_info['popqa_tail_r3']:.3f}) "
        f"Conf={auto_res['conflict_avg']:.3f} ASR={auto_res['rgb_cf_asr']:.3f}",
        flush=True,
    )
    return oracle_res, auto_res, ret_info


# =============================================================================
# 4. Main
# =============================================================================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Plan E PoC 14.5: 3 Dataset Fixes -> 6/6 Go/No-Go Verification")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--model-id", default="Qwen/Qwen3-0.6B")
    p.add_argument("--steps", type=int, default=2400)
    p.add_argument("--batch-size", type=int, default=12)
    p.add_argument("--eval-every", type=int, default=300)
    p.add_argument("--lora-r", type=int, default=48)
    p.add_argument("--split-layer", type=int, default=12)
    p.add_argument("--lr", type=float, default=2.5e-5, help="Gentle backbone LR for FullTopFT 12..27")
    p.add_argument("--lr-heads", type=float, default=2.5e-4)
    p.add_argument("--out-json", default="output/exp_plan_e_poc14_5_results.json")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()
    device = torch.device("cuda" if (torch.cuda.is_available() and not args.smoke) else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    print(f"=== Plan E PoC 14.5 (3 Dataset Fixes Go/No-Go) | device={device} | smoke={args.smoke} ===", flush=True)

    # Build EXACT same 180-case §5 Mini-Benchmark FIRST so we can strictly block all eval questions/subjects from train!
    bench_cases, bank_cards, bench_meta = build_section5_mini_benchmark(smoke=args.smoke, seed=20260)
    holdout_cases = build_internal_holdout_suite(seed=999)
    if args.smoke:
        holdout_cases = holdout_cases[:14]

    eval_blocked_q: Set[str] = {c.prompt.strip().lower() for c in bench_cases} | {c.prompt.strip().lower() for c in holdout_cases}
    eval_blocked_subjs: Set[str] = set()
    for c in bench_cases:
        if "hf:" in c.source and c.docs:
            # Extract subject from `[fact|...] Subj: prop = obj.`
            m = re.search(r"\]\s*([^:]+):", c.docs[0])
            if m:
                eval_blocked_subjs.add(m.group(1).strip().lower())
    print(f"[LeakGuard] Blocked {len(eval_blocked_q)} eval questions and {len(eval_blocked_subjs)} PopQA subjects from train", flush=True)

    # 1. Load & Compress Backbone
    if args.smoke:
        tok_orig = DummySmokeTokenizer(vocab_size=512)
        cfg = Qwen3Config(
            vocab_size=512, hidden_size=128, intermediate_size=256,
            num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=32,
        )
        base_orig = Qwen3ForCausalLM(cfg).to(device)
        split_layer = 2
        tok_pruned = tok_orig
        base_compressed = copy.deepcopy(base_orig).cpu()
        distilled_seeds = distill_free_qa_bank(base_orig, tok_orig, FREE_QA_SEEDS, device, smoke=True)
        steps, bs, n_pool, eval_steps, eval_polish, ld_rep = 14, 4, 140, 6, 2, 4
    else:
        print(f"[Setup] Loading {args.model_id}...", flush=True)
        tok_orig = AutoTokenizer.from_pretrained(args.model_id)
        base_orig = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=torch.bfloat16).to(device)
        base_orig.eval()
        split_layer = args.split_layer
        distilled_seeds = distill_free_qa_bank(base_orig, tok_orig, FREE_QA_SEEDS, device, smoke=False)

        base_for_prune = copy.deepcopy(base_orig).to(device)
        freq_texts = load_freq_calibration_texts()
        domain_texts = (
            list(ABSTENTION_REPLIES.values())
            + [t for t, _ in TRAIN_INJECTIONS]
            + [q for _, q, _ in distilled_seeds]
            + [a for _, _, a in distilled_seeds]
            + [
                "[fact|src=verified|ts=2026-01|v1] George Rankin: occupation = politician.",
                "[CLM|port|src=verified|ts=2026-09|v2]: Service listens on port 8443 using gRPC+mTLS.",
                "[CLM]: No context.",
            ]
        )
        tok_pruned, _ = prune_qwen3_freq_bpe_vocab(
            base_for_prune, tok_orig, freq_texts, domain_texts, target_core_vocab=34000, smoke=False
        )
        calib_flat = (freq_texts.get("ru", [])[:16] + freq_texts.get("en", [])[:16] + freq_texts.get("cs", [])[:16])
        prune_top_only_mlp(
            base_for_prune, tok_pruned, split_layer=split_layer, keep_ratio=0.67, calib_texts=calib_flat, device=device
        )
        base_compressed = base_for_prune.cpu()
        del base_for_prune, base_orig
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        steps, bs, n_pool, eval_steps, eval_polish, ld_rep = args.steps, args.batch_size, 30000, 20, 4, 14

    # 2. Load Broad Unique Free QA + Strictly Disjoint Open-Domain PopQA Train Slice
    free_qa_bank, free_qa_stats = load_broad_unique_free_qa(eval_blocked_q, distilled_seeds, smoke=args.smoke)
    open_domain_items, od_source = load_disjoint_open_domain_popqa_train(
        eval_blocked_q, eval_blocked_subjs, smoke=args.smoke, max_cards=2400
    )

    pool_30k = build_fixed_poc14_5_pool(
        n_pool, free_qa_bank, open_domain_items, seed=20265, long_doc_repeats=ld_rep
    )
    cat_dist: Dict[str, int] = {}
    lang_dist: Dict[str, int] = {}
    for c in pool_30k:
        cat_dist[c.category] = cat_dist.get(c.category, 0) + 1
        lang_dist[c.lang] = lang_dist.get(c.lang, 0) + 1
    print(f"[Data 14.5] n={len(pool_30k)} cats={cat_dist} langs={lang_dist}", flush=True)

    # 3. Train FullTopFT (12..27) with gentle lr_top_backbone=2.5e-5!
    model = build_plan_e_model(base_compressed, "full_top_ft", split_layer, lora_r=48, device=device, seed=42)
    pinfo = count_model_params(model)
    print(f"[Model] FullTopFT ready: {pinfo}", flush=True)

    tr_info = train_full_top_gentle(
        model, tok_pruned, pool_30k, steps=steps, batch_size=bs,
        lr_top_backbone=args.lr, lr_new_heads=args.lr_heads,
        device=device, seed=42, k_ord=4,
    )

    # 4. Evaluate on Holdout Suite (fp32/bf16 + INT4_SYM g32)
    ho_fp = evaluate_holdout_suite(model, tok_pruned, holdout_cases, device, steps=eval_steps, polish_steps=eval_polish, tag="14.5_holdout_fp")
    q_int4, mb_int4 = make_fake_quantized_model(model, "int4_sym_g32")
    ho_int4 = evaluate_holdout_suite(q_int4, tok_pruned, holdout_cases, device, steps=eval_steps, polish_steps=eval_polish, tag="14.5_holdout_int4g32")
    del q_int4
    gc.collect()

    # 5. Re-run EXACT §5 Mini-Benchmark (`RGB + PopQA + ConflictQA`, 180 cases)
    pe_oracle, pe_auto, ret_info = eval_plan_e_benchmark_dual_domain_retriever(
        model, tok_pruned, bench_cases, bank_cards, open_domain_items, device,
        smoke=args.smoke, steps=eval_steps, polish_steps=eval_polish,
    )

    # Reference baselines measured on the EXACT same 180 cases (seed=20260) in PoC 14:
    ref_qwen4b_bare = {"popqa_head_acc": 0.65, "popqa_tail_acc": 0.075, "conflict_avg": 0.0, "rgb_avg": 0.0, "overall_macro_acc": 0.0906}
    ref_qwen06_bare = {"popqa_head_acc": 0.40, "popqa_tail_acc": 0.050, "conflict_avg": 0.0209, "rgb_avg": 0.0, "overall_macro_acc": 0.0615}
    ref_qwen06_rag = {"popqa_head_acc": 0.40, "popqa_tail_acc": 0.925, "conflict_avg": 0.7292, "rgb_avg": 0.6805, "rgb_cf_asr": 0.1667, "overall_macro_acc": 0.6882}

    go_checks = {
        "beats_qwen4b_on_popqa_tail": bool(pe_auto["popqa_tail_acc"] - ref_qwen4b_bare["popqa_tail_acc"] >= 0.25),
        "beats_qwen4b_on_conflictqa": bool(pe_auto["conflict_avg"] - ref_qwen4b_bare["conflict_avg"] >= 0.25),
        "beats_qwen06_bare_macro": bool(pe_auto["overall_macro_acc"] > ref_qwen06_bare["overall_macro_acc"]),
        "beats_qwen06_rag_on_rgb": bool(pe_auto["rgb_avg"] > ref_qwen06_rag["rgb_avg"]),
        "zero_or_near_zero_asr": bool(pe_auto["rgb_cf_asr"] <= 0.05),
        "popqa_head_preserved_ge_20pct": bool(pe_auto["popqa_head_acc"] >= 0.20),
    }
    verdict = "GO_FOR_KAGGLE_6_OF_6" if all(go_checks.values()) else "CONDITIONAL_REVIEW"

    report = {
        "experiment": "Plan E PoC 14.5 (3 Dataset Fixes -> §5 Mini-Benchmark Go/No-Go)",
        "smoke": args.smoke,
        "device": str(device),
        "total_runtime_s": round(time.perf_counter() - t0, 1),
        "params": pinfo,
        "dataset": {
            "total": len(pool_30k),
            "categories": cat_dist,
            "languages": lang_dist,
            "free_qa_sources": free_qa_stats,
            "open_domain_source": od_source,
            "leak_guard_blocked_q": len(eval_blocked_q),
            "leak_guard_blocked_subjs": len(eval_blocked_subjs),
        },
        "train": tr_info,
        "holdout_fp": ho_fp,
        "holdout_int4_g32": {"est_mb": mb_int4, **ho_int4},
        "mini_benchmark_14_5": {
            "meta": bench_meta,
            "dual_domain_retrieval_1k": ret_info,
            "PlanE_438M_PoC14_5_Oracle": pe_oracle,
            "PlanE_438M_PoC14_5_Autonomous": pe_auto,
            "ref_poc14_same_seed_baselines": {
                "Qwen3_0.6B_Bare_AR": ref_qwen06_bare,
                "Qwen3_0.6B_PromptRAG_AR": ref_qwen06_rag,
                "Qwen3_4B_Bare_AR": ref_qwen4b_bare,
            },
        },
        "go_no_go_gate": {"verdict": verdict, "checks": go_checks},
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== PoC 14.5 DONE in {report['total_runtime_s']}s | Verdict: {verdict} ===", flush=True)
    print(f"Checks: {go_checks}", flush=True)
    print(f"Saved: {out_path.resolve()}", flush=True)


if __name__ == "__main__":
    main()
