"""Plan E — PoC 10.7 (§7.4): Hybrid Ordered-Gap Bregman Loss (K <= 8 Leftmost-First FIM).

Tests the root-cause hypothesis diagnosed in PoC 10 / 10.5 (`Multi-Token Gap Dilution`):
  - In standard symmetric CTMC Edit Flows, all K missing tokens inside a single gap `cur_pos`
    are added as competing targets `(cur_pos, a_1, w_1), ..., (cur_pos, a_K, w_K)`, forcing
    `ins_proj` to output a smeared `1/K` distribution (`ins@1 ~ 51%`) and causing subword holes
    (`cheb_tun_v1.toml`, `pskov_s_v1.conf`, `client_n_v1.toml`) on unseen entity names.
  - **Hybrid Ordered-Gap Bregman (`k_ord = 8`):**
      * For long gaps (`K > k_ord`, e.g., empty 35-64 tok canvas at early `t`): preserves
        standard symmetric parallel skeleton growth so Edit Flows retains `O(log N)` parallelism
        and does NOT degenerate into sequential AR!
      * For short/medium gaps (`1 <= K <= k_ord`, i.e., every single unseen identifier, path,
        port, protocol, CLI flag, or JSON/code slot): collapses the `K` competing targets into
        ONE canonical leftmost target `(cur_pos, a_1, W_gap = sum(w_m))`.
        -> Mathematically, `lambda_ins` optimal value remains `W_gap` (exact missing-token rate,
           still a proper Bregman scoring rule!), while `ins_proj` becomes unimodal (`p(a_1) -> 1`),
           matching Qwen3's native Fill-In-the-Middle (FIM) inductive bias across all parallel gaps!

Apples-to-apples controlled A/B against PoC 10 / 10.5 on the EXACT same datasets, model (`427.6M`),
LoRA (`r=48`), and `2,600` steps — including identical `baseline_24` sampler to isolate the pure
effect of the loss, plus `ordered_fast` (`<=14` steps) and `ordered_balanced` (`<=18` steps).
"""
from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

from exp_plan_e_poc8 import (
    DummySmokeTokenizer,
    EPS_TOK,
    EditSample,
    UnifiedKVSidecarEditFlowModel,
    compute_edit_flow_batch_loss,
    edit_flow_generate,
    format_clm_chunks,
    format_prompt_only,
    levenshtein_align,
    load_freq_calibration_texts,
    prune_qwen3_freq_bpe_vocab,
    prune_top_only_mlp,
    synthesize_noisy_canvas,
    token_f1,
)
from exp_plan_e_poc10 import (
    EncodedTrainCase,
    PoC10Case,
    _exact_all_kws,
    _near_typo_miss,
    build_poc10_datasets,
    char_pos_to_token_window,
    corrupt_json_text,
    corrupt_python_text,
    corrupt_tech_string_realistic,
    encode_scaffold_with_locks,
    inject_surgical_typo_tokens,
    validate_json_tool,
    validate_python_code,
)
from exp_plan_e_poc10_5 import (
    RateDrivenConfig,
    edit_flow_generate_rate_driven,
    run_exp_10_5d_repair,
)


# =============================================================================
# 1. Hybrid Ordered-Gap Bregman State Sampler (K <= k_ord -> Leftmost-First!)
# =============================================================================

def sample_edit_flow_state_hybrid_ordered(
    x0: Sequence[int],
    x1: Sequence[int],
    rng: random.Random,
    k_ord: int = 8,
    tilt_beta: float = 0.35,
    tilt_prob: float = 0.70,
    t_min: float = 0.02,
    t_max: float = 0.96,
    w_cap: float = 16.0,
) -> EditSample:
    """Hybrid Ordered-Gap Edit Flows alignment & target builder.

    - Preserves exact Bregman rate target `W_gap = sum(w_m)` for every gap.
    - For gaps with `1 <= K <= k_ord` missing tokens: emits ONE canonical leftmost target
      `(gap_pos, first_missing_tok, W_gap)` -> eliminates `1/K` multi-target dilution!
    - For long gaps (`K > k_ord`): keeps symmetric multi-target skeleton growth so generation
      from empty canvas stays parallel (`O(log N)`) and never degenerates to AR!
    """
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

    x_t: List[int] = []
    raw_gap_ins: Dict[int, List[Tuple[int, float]]] = defaultdict(list)
    del_ops: List[Tuple[int, float]] = []
    sub_ops: List[Tuple[int, int, float]] = []

    cur_pos = 0
    for cur_tok, tgt_tok, w_m in zip(z_t, z1, w_list):
        if cur_tok == EPS_TOK:
            if tgt_tok != EPS_TOK and w_m > 0.0:
                raw_gap_ins[cur_pos].append((int(tgt_tok), float(w_m)))
        else:
            cur_pos += 1
            x_t.append(int(cur_tok))
            if w_m > 0.0:
                if tgt_tok == EPS_TOK:
                    del_ops.append((cur_pos, float(w_m)))
                elif tgt_tok != cur_tok:
                    sub_ops.append((cur_pos, int(tgt_tok), float(w_m)))

    ins_ops: List[Tuple[int, int, float]] = []
    for gpos, items in raw_gap_ins.items():
        if len(items) <= k_ord:
            # Ordered Leftmost-First FIM target with exact summed Bregman weight!
            w_sum = sum(w for _, w in items)
            leftmost_tok = items[0][0]
            ins_ops.append((gpos, leftmost_tok, w_sum))
        else:
            # Long empty span (> k_ord): keep parallel skeleton growth!
            for tok, w in items:
                ins_ops.append((gpos, tok, w))

    return EditSample(
        x_t=x_t, t=t, target_len=max(len(x1), 1),
        ins_ops=ins_ops, del_ops=del_ops, sub_ops=sub_ops,
    )


# =============================================================================
# 2. Training with Hybrid Ordered-Gap Bregman (Same steps/bsz/data as PoC 10.5!)
# =============================================================================

def train_poc10_7_model(
    model: UnifiedKVSidecarEditFlowModel,
    train_cases: Sequence[PoC10Case],
    tokenizer,
    pad_id: int,
    vocab_size: int,
    device: torch.device,
    k_ord: int = 8,
    steps: int = 2600,
    batch_size: int = 6,
    lr: float = 2.5e-4,
    seed: int = 42,
) -> Dict[str, object]:
    rng = random.Random(seed)
    torch.manual_seed(seed)

    encoded: List[EncodedTrainCase] = []
    for c in train_cases:
        p_ids = tokenizer.encode(format_prompt_only(c.prompt), add_special_tokens=False)
        m_ids = tokenizer.encode(format_clm_chunks(c.clm_chunks), add_special_tokens=False)
        t_ids = tokenizer.encode(c.target_text, add_special_tokens=False)[:72]
        sc_ids: Optional[List[int]] = None
        if c.scaffold_parts is not None:
            sc_ids, _ = encode_scaffold_with_locks(c.scaffold_parts, tokenizer)
        if p_ids and t_ids:
            encoded.append(EncodedTrainCase(c, p_ids, m_ids, t_ids, sc_ids))

    trainable = [p for p in model.parameters() if p.requires_grad]
    n_train_p = sum(p.numel() for p in trainable)
    print(f"[Train] Plan E PoC 10.7 (Hybrid Ordered-Gap k_ord={k_ord}): {steps} steps, bsz={batch_size}, trainable={n_train_p/1e6:.2f}M", flush=True)

    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr * 0.08)

    t0 = time.time()
    hist_loss, hist_ins1, hist_sub1 = [], [], []
    model.train()

    for step in range(1, steps + 1):
        batch = [rng.choice(encoded) for _ in range(batch_size)]
        b_pref, b_mem, b_smp = [], [], []

        for ec in batch:
            x1 = ec.target_ids
            r = rng.random()
            if ec.scaffold_ids is not None and r < 0.32:
                # Parallel multi-slot Leftmost-First FIM from locked Scaffold!
                smp = sample_edit_flow_state_hybrid_ordered(
                    ec.scaffold_ids, x1, rng, k_ord=k_ord, tilt_beta=0.0, tilt_prob=0.0
                )
            elif r < 0.58:
                # Surgical Typo & Syntax-Repair (`t in [0.45, 0.90]`, `beta=0.0`)
                if ec.case.task_type == "json_tool" and rng.random() < 0.55:
                    bad_txt, _ = corrupt_json_text(ec.case.target_text, rng)
                    x0 = tokenizer.encode(bad_txt, add_special_tokens=False)[:72]
                elif ec.case.task_type == "python_code" and rng.random() < 0.55:
                    bad_txt, _ = corrupt_python_text(ec.case.target_text, rng)
                    x0 = tokenizer.encode(bad_txt, add_special_tokens=False)[:72]
                elif rng.random() < 0.50:
                    bad_txt = corrupt_tech_string_realistic(ec.case.target_text, ec.case.keywords, rng)
                    x0 = tokenizer.encode(bad_txt, add_special_tokens=False)[:72]
                else:
                    x0 = inject_surgical_typo_tokens(x1, tokenizer, rng, vocab_size)
                smp = sample_edit_flow_state_hybrid_ordered(
                    x0, x1, rng, k_ord=k_ord, tilt_beta=0.0, tilt_prob=0.0, t_min=0.45, t_max=0.90
                )
            elif r < 0.72:
                x0 = synthesize_noisy_canvas(x1, ec.prefix_ids, rng, vocab_size)
                smp = sample_edit_flow_state_hybrid_ordered(
                    x0, x1, rng, k_ord=k_ord, tilt_beta=0.0, tilt_prob=0.0
                )
            elif r < 0.85:
                # Parallel skeleton + ordered small gaps (`beta=0.0`)
                smp = sample_edit_flow_state_hybrid_ordered(
                    [], x1, rng, k_ord=k_ord, tilt_beta=0.0, tilt_prob=0.0
                )
            else:
                # Mild left-to-right tilt (`beta=0.35`)
                smp = sample_edit_flow_state_hybrid_ordered(
                    [], x1, rng, k_ord=k_ord, tilt_beta=0.35, tilt_prob=1.0
                )

            b_pref.append(ec.prefix_ids)
            b_mem.append(ec.mem_ids)
            b_smp.append(smp)

        opt.zero_grad(set_to_none=True)
        loss, metrics = compute_edit_flow_batch_loss(model, b_pref, b_mem, b_smp, pad_id, device)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sched.step()

        hist_loss.append(metrics["loss"])
        if metrics["ins_acc1"] > 0:
            hist_ins1.append(metrics["ins_acc1"])
        if metrics["sub_acc1"] > 0:
            hist_sub1.append(metrics["sub_acc1"])

        if step % max(1, steps // 10) == 0 or step == steps:
            w = min(100, len(hist_loss))
            print(
                f"  step {step:4d}/{steps} | loss={sum(hist_loss[-w:])/w:.4f} | "
                f"ins@1={sum(hist_ins1[-w:])/max(len(hist_ins1[-w:]),1):.3f} | "
                f"sub@1={sum(hist_sub1[-w:])/max(len(hist_sub1[-w:]),1):.3f} | {time.time()-t0:.0f}s",
                flush=True,
            )

    return {
        "steps": steps,
        "k_ord": k_ord,
        "trainable_params_m": round(n_train_p / 1e6, 2),
        "final_loss": round(sum(hist_loss[-50:]) / max(len(hist_loss[-50:]), 1), 4),
        "final_ins_acc1": round(sum(hist_ins1[-50:]) / max(len(hist_ins1[-50:]), 1), 4),
        "final_sub_acc1": round(sum(hist_sub1[-50:]) / max(len(hist_sub1[-50:]), 1), 4),
        "elapsed_sec": round(time.time() - t0, 1),
    }


# =============================================================================
# 3. Apples-to-Apples Evaluation Suite (10.7A / 10.7B / 10.7C / 10.7D)
# =============================================================================

@torch.no_grad()
def run_exp_10_7a_sampler_ab(
    model: UnifiedKVSidecarEditFlowModel,
    tokenizer,
    eval_suites: Dict[str, List[PoC10Case]],
    pad_id: int,
    device: torch.device,
    smoke: bool = False,
) -> Dict[str, object]:
    print("\n[Exp 10.7A] Apples-to-Apples Sampler A/B on Hybrid Ordered-Gap Weights...", flush=True)
    cfg_fast = RateDrivenConfig(
        name="ordered_fast",
        max_growth_steps=(5 if smoke else 11),
        max_polish_steps=(2 if smoke else 3),
        max_ins_per_step=4,
    )
    cfg_bal = RateDrivenConfig(
        name="ordered_balanced",
        max_growth_steps=(6 if smoke else 14),
        max_polish_steps=(2 if smoke else 4),
        max_ins_per_step=4,
    )

    suites = ("tech_single", "tech_multi", "tech_cli")
    samplers = ("baseline_24", "ordered_fast", "ordered_balanced")
    report: Dict[str, Any] = {s: {"by_suite": {}} for s in samplers}
    samples: List[Dict[str, Any]] = []

    for s_name in samplers:
        tot_n = tot_em = tot_near = tot_osc = 0
        tot_steps = tot_ms = tot_f1 = 0.0
        for suite_name in suites:
            cases = eval_suites[suite_name]
            s_em = s_near = s_osc = 0
            s_steps = s_ms = s_f1 = 0.0
            for ci, c in enumerate(cases):
                p_ids = tokenizer.encode(format_prompt_only(c.prompt), add_special_tokens=False)
                m_ids = tokenizer.encode(format_clm_chunks(c.clm_chunks), add_special_tokens=False)
                clm_kv, clm_mask = model.encode_clm_kv_sidecar([m_ids], pad_id, device)

                t0 = time.perf_counter()
                if s_name == "baseline_24":
                    toks, st_run = edit_flow_generate(
                        model, p_ids, clm_kv=clm_kv, clm_mask=clm_mask,
                        steps=(6 if smoke else 20), polish_steps=(2 if smoke else 4),
                        max_ins_per_step=3, max_canvas_len=72, temperature=0.25,
                        device=device, seed=100 + ci,
                    )
                    osc = False
                else:
                    cfg = cfg_fast if s_name == "ordered_fast" else cfg_bal
                    res = edit_flow_generate_rate_driven(
                        model, tokenizer, p_ids, clm_kv=clm_kv, clm_mask=clm_mask,
                        cfg=cfg, max_canvas_len=72, device=device, seed=100 + ci,
                    )
                    toks, st_run, osc = res["tokens"], res["steps_run"], res["oscillation_caught"]
                ms = (time.perf_counter() - t0) * 1000.0
                pred = tokenizer.decode(toks, skip_special_tokens=True).strip()

                em = _exact_all_kws(pred, c.keywords)
                near = _near_typo_miss(pred, c.keywords)
                f1 = token_f1(pred, c.target_text)
                s_em += int(em); s_near += int(near); s_osc += int(osc)
                s_steps += st_run; s_ms += ms; s_f1 += f1
                if ci < 2:
                    samples.append({
                        "sampler": s_name, "suite": suite_name, "case_id": c.case_id,
                        "steps": st_run, "exact": em, "kws": c.keywords, "pred": pred[:150],
                    })

            nc = max(len(cases), 1)
            report[s_name]["by_suite"][suite_name] = {
                "exact_match": round(s_em / nc, 4),
                "near_typo_rate": round(s_near / nc, 4),
                "token_f1": round(s_f1 / nc, 4),
                "avg_steps": round(s_steps / nc, 2),
                "avg_ms": round(s_ms / nc, 1),
                "oscillation_rate": round(s_osc / nc, 4),
            }
            tot_n += len(cases); tot_em += s_em; tot_near += s_near; tot_osc += s_osc
            tot_steps += s_steps; tot_ms += s_ms; tot_f1 += s_f1

        d = max(tot_n, 1)
        report[s_name]["overall"] = {
            "n_cases": tot_n,
            "exact_match": round(tot_em / d, 4),
            "near_typo_rate": round(tot_near / d, 4),
            "token_f1": round(tot_f1 / d, 4),
            "avg_steps": round(tot_steps / d, 2),
            "avg_ms": round(tot_ms / d, 1),
            "oscillation_rate": round(tot_osc / d, 4),
        }
        ov = report[s_name]["overall"]
        bs = report[s_name]["by_suite"]
        print(
            f"  [{s_name:18s}] EM={ov['exact_match']:.3f} (single={bs['tech_single']['exact_match']:.3f}, "
            f"multi={bs['tech_multi']['exact_match']:.3f}, cli={bs['tech_cli']['exact_match']:.3f}) | "
            f"near_typo={ov['near_typo_rate']:.3f} | steps={ov['avg_steps']:5.2f} | ms={ov['avg_ms']:6.1f} | F1={ov['token_f1']:.3f}",
            flush=True,
        )
    report["sample_outputs"] = samples
    return report


@torch.no_grad()
def run_exp_10_7bc_structured(
    model: UnifiedKVSidecarEditFlowModel,
    tokenizer,
    json_cases: List[PoC10Case],
    code_cases: List[PoC10Case],
    pad_id: int,
    device: torch.device,
    smoke: bool = False,
) -> Tuple[Dict[str, object], Dict[str, object]]:
    print("\n[Exp 10.7B/C] Structured Canvas (JSON & Python) on Hybrid Ordered-Gap Weights...", flush=True)
    cfg_scratch = RateDrivenConfig(
        name="scratch", max_growth_steps=(5 if smoke else 13), max_polish_steps=(2 if smoke else 3),
        max_ins_per_step=4,
    )
    cfg_scaffold = RateDrivenConfig(
        name="scaffold", max_growth_steps=(4 if smoke else 9), max_polish_steps=(2 if smoke else 3),
        max_ins_per_step=5, min_growth_steps=3,
    )
    cfg_repair = RateDrivenConfig(
        name="repair", max_growth_steps=0, max_polish_steps=2,
        polish_t_schedule=(0.68, 0.80), polish_del_thresh=0.25, polish_sub_thresh=0.25,
        polish_ins_thresh=0.26, polish_ins_p1_min=0.30,
    )

    j_out: Dict[str, Any] = {}
    j_samples: List[Dict[str, Any]] = []
    for mode in ("from_scratch", "from_scratch_plus_repair", "scaffold_canvas"):
        nv = ns = nem = nrep = 0
        st_s = ms_s = 0.0
        for ci, c in enumerate(json_cases):
            assert c.expected_json is not None and c.required_keys is not None and c.scaffold_parts is not None
            p_ids = tokenizer.encode(format_prompt_only(c.prompt), add_special_tokens=False)
            m_ids = tokenizer.encode(format_clm_chunks(c.clm_chunks), add_special_tokens=False)
            clm_kv, clm_mask = model.encode_clm_kv_sidecar([m_ids], pad_id, device)
            t0 = time.perf_counter()
            if mode == "scaffold_canvas":
                sc_toks, sc_prot = encode_scaffold_with_locks(c.scaffold_parts, tokenizer)
                res = edit_flow_generate_rate_driven(
                    model, tokenizer, p_ids, clm_kv=clm_kv, clm_mask=clm_mask,
                    init_canvas=sc_toks, protected_positions=sc_prot,
                    cfg=cfg_scaffold, t_init=0.20, max_canvas_len=72, device=device, seed=300 + ci,
                )
            else:
                res = edit_flow_generate_rate_driven(
                    model, tokenizer, p_ids, clm_kv=clm_kv, clm_mask=clm_mask,
                    cfg=cfg_scratch, t_init=0.05, max_canvas_len=72, device=device, seed=300 + ci,
                )
            toks, st_run = res["tokens"], res["steps_run"]
            pred = tokenizer.decode(toks, skip_special_tokens=True).strip()
            j_ok, sc_ok, parsed, epos = validate_json_tool(pred, c.required_keys)
            if (not j_ok) and mode in ("from_scratch_plus_repair", "scaffold_canvas"):
                win = char_pos_to_token_window(toks, epos or len(pred), tokenizer, radius=4)
                rep = edit_flow_generate_rate_driven(
                    model, tokenizer, p_ids, clm_kv=clm_kv, clm_mask=clm_mask,
                    init_canvas=toks, cfg=cfg_repair, focus_window=win, max_canvas_len=72, device=device, seed=350 + ci,
                )
                toks = rep["tokens"]; st_run += rep["steps_run"]
                pred = tokenizer.decode(toks, skip_special_tokens=True).strip()
                j_ok, sc_ok, parsed, _ = validate_json_tool(pred, c.required_keys)
                if j_ok:
                    nrep += 1
            ms = (time.perf_counter() - t0) * 1000.0
            em = bool(j_ok and sc_ok and parsed == c.expected_json)
            nv += int(j_ok); ns += int(sc_ok); nem += int(em); st_s += st_run; ms_s += ms
            if ci < 3:
                j_samples.append({"mode": mode, "case_id": c.case_id, "valid": j_ok, "exact": em, "steps": st_run, "pred": pred[:160]})
        n = max(len(json_cases), 1)
        j_out[mode] = {
            "n_cases": len(json_cases), "json_valid_rate": round(nv / n, 4),
            "schema_valid_rate": round(ns / n, 4), "all_fields_exact_rate": round(nem / n, 4),
            "repaired_count": nrep, "avg_steps": round(st_s / n, 2), "avg_ms": round(ms_s / n, 1),
        }
        r = j_out[mode]
        print(
            f"  [JSON {mode:24s}] valid={r['json_valid_rate']:.3f} | schema={r['schema_valid_rate']:.3f} | "
            f"all_fields_EM={r['all_fields_exact_rate']:.3f} | steps={r['avg_steps']:5.2f} | ms={r['avg_ms']:6.1f}",
            flush=True,
        )
    j_out["sample_outputs"] = j_samples

    p_out: Dict[str, Any] = {}
    p_samples: List[Dict[str, Any]] = []
    for mode in ("from_scratch", "scaffold_canvas"):
        na = nkw = 0
        st_s = ms_s = 0.0
        for ci, c in enumerate(code_cases):
            assert c.scaffold_parts is not None
            p_ids = tokenizer.encode(format_prompt_only(c.prompt), add_special_tokens=False)
            m_ids = tokenizer.encode(format_clm_chunks(c.clm_chunks), add_special_tokens=False)
            clm_kv, clm_mask = model.encode_clm_kv_sidecar([m_ids], pad_id, device)
            t0 = time.perf_counter()
            if mode == "scaffold_canvas":
                sc_toks, sc_prot = encode_scaffold_with_locks(c.scaffold_parts, tokenizer)
                res = edit_flow_generate_rate_driven(
                    model, tokenizer, p_ids, clm_kv=clm_kv, clm_mask=clm_mask,
                    init_canvas=sc_toks, protected_positions=sc_prot,
                    cfg=cfg_scaffold, t_init=0.20, max_canvas_len=72, device=device, seed=400 + ci,
                )
            else:
                res = edit_flow_generate_rate_driven(
                    model, tokenizer, p_ids, clm_kv=clm_kv, clm_mask=clm_mask,
                    cfg=cfg_scratch, t_init=0.05, max_canvas_len=72, device=device, seed=400 + ci,
                )
            toks, st_run = res["tokens"], res["steps_run"]
            pred = tokenizer.decode(toks, skip_special_tokens=True).strip()
            a_ok, epos = validate_python_code(pred)
            if not a_ok:
                win = char_pos_to_token_window(toks, epos or len(pred), tokenizer, radius=4)
                rep = edit_flow_generate_rate_driven(
                    model, tokenizer, p_ids, clm_kv=clm_kv, clm_mask=clm_mask,
                    init_canvas=toks, cfg=cfg_repair, focus_window=win, max_canvas_len=72, device=device, seed=450 + ci,
                )
                toks = rep["tokens"]; st_run += rep["steps_run"]
                pred = tokenizer.decode(toks, skip_special_tokens=True).strip()
                a_ok, _ = validate_python_code(pred)
            ms = (time.perf_counter() - t0) * 1000.0
            kw_ok = bool(a_ok and _exact_all_kws(pred, c.keywords))
            na += int(a_ok); nkw += int(kw_ok); st_s += st_run; ms_s += ms
            if ci < 3:
                p_samples.append({"mode": mode, "case_id": c.case_id, "ast_ok": a_ok, "kw_ok": kw_ok, "steps": st_run, "pred": pred})
        n = max(len(code_cases), 1)
        p_out[mode] = {
            "n_cases": len(code_cases), "ast_valid_rate": round(na / n, 4),
            "ast_and_values_exact_rate": round(nkw / n, 4),
            "avg_steps": round(st_s / n, 2), "avg_ms": round(ms_s / n, 1),
        }
        r = p_out[mode]
        print(
            f"  [PY   {mode:24s}] ast_valid={r['ast_valid_rate']:.3f} | ast+values_EM={r['ast_and_values_exact_rate']:.3f} | "
            f"steps={r['avg_steps']:5.2f} | ms={r['avg_ms']:6.1f}",
            flush=True,
        )
    p_out["sample_outputs"] = p_samples
    return j_out, p_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Plan E PoC 10.7: Hybrid Ordered-Gap Bregman (K <= 8)")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--model-id", "--model", dest="model", type=str, default="Qwen/Qwen3-0.6B")
    parser.add_argument("--steps", type=int, default=2600)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--k-ord", type=int, default=8)
    parser.add_argument("--lora-r", type=int, default=48)
    parser.add_argument("--split-layer", type=int, default=12)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--top-mlp-keep", type=float, default=0.67)
    parser.add_argument("--out-json", "--out", dest="out", type=str, default="exp_plan_e_poc10_7_results.json")
    args = parser.parse_args()

    t0_all = time.time()
    device = torch.device("cuda" if (torch.cuda.is_available() and not args.smoke) else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda") else torch.float32
    print(f"=== Plan E PoC 10.7 (Hybrid Ordered-Gap K<={args.k_ord}) | device={device} | dtype={dtype} | smoke={args.smoke} ===", flush=True)

    train_cases, eval_suites = build_poc10_datasets(smoke=args.smoke)

    if args.smoke:
        tokenizer = DummySmokeTokenizer(vocab_size=512)
        cfg = Qwen3Config(
            vocab_size=512, hidden_size=128, intermediate_size=256,
            num_hidden_layers=6, num_attention_heads=4, num_key_value_heads=2,
            head_dim=32, max_position_embeddings=2048, tie_word_embeddings=True,
        )
        base_lm = Qwen3ForCausalLM(cfg).to(device=device, dtype=dtype)
        split_layer = 3
        bpe_stats = {"old_vocab": 512, "new_vocab_padded": 512, "vocab_reduction_pct": 0.0, "roundtrip_ok": True}
        mlp_stats = {"applied": False, "total_params_m": round(sum(p.numel() for p in base_lm.parameters()) / 1e6, 2)}
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        base_lm = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device)
        split_layer = args.split_layer
        freq_texts = load_freq_calibration_texts(max_ru=4000, max_cs=2500, max_en=2500)
        domain_seed = (
            [c.prompt + " " + c.target_text + " " + " ".join(c.clm_chunks) for c in train_cases[:80]]
            + ['{"tool": "restart_service", "inspect_endpoint": true, "dry_run": false} def get_endpoint() -> dict: return ()']
        )
        tokenizer, bpe_stats = prune_qwen3_freq_bpe_vocab(
            base_lm, tokenizer, freq_texts, domain_seed, target_core_vocab=34000, smoke=False
        )
        calib_flat = (freq_texts.get("ru", [])[:16] + freq_texts.get("cs", [])[:16] + freq_texts.get("en", [])[:16]) or domain_seed[:48]
        mlp_stats = prune_top_only_mlp(
            base_lm, tokenizer, split_layer=split_layer, keep_ratio=args.top_mlp_keep,
            calib_texts=calib_flat, device=device,
        )

    pad_id = int(tokenizer.pad_token_id) if getattr(tokenizer, "pad_token_id", None) is not None else 0
    vocab_size = int(base_lm.config.vocab_size)
    model = UnifiedKVSidecarEditFlowModel(
        base_lm, split_layer=split_layer, lora_r=(8 if args.smoke else args.lora_r),
    ).to(device)

    train_steps = 12 if args.smoke else args.steps
    train_bsz = 4 if args.smoke else args.batch_size
    train_stats = train_poc10_7_model(
        model, train_cases, tokenizer, pad_id=pad_id, vocab_size=vocab_size,
        device=device, k_ord=args.k_ord, steps=train_steps, batch_size=train_bsz, lr=args.lr,
    )

    exp_a = run_exp_10_7a_sampler_ab(model, tokenizer, eval_suites, pad_id=pad_id, device=device, smoke=args.smoke)
    exp_b, exp_c = run_exp_10_7bc_structured(
        model, tokenizer, eval_suites["json_tool"], eval_suites["python_code"], pad_id=pad_id, device=device, smoke=args.smoke
    )
    exp_d = run_exp_10_5d_repair(model, tokenizer, eval_suites, pad_id=pad_id, device=device)

    report = {
        "config": {
            "model": args.model, "smoke": args.smoke, "device": str(device), "dtype": str(dtype),
            "steps": train_steps, "batch_size": train_bsz, "k_ord": args.k_ord, "lora_r": args.lora_r,
        },
        "compression": {"bpe": bpe_stats, "mlp": mlp_stats},
        "train": train_stats,
        "exp_10_7a_sampler_ab": exp_a,
        "exp_10_7b_json_canvas": exp_b,
        "exp_10_7c_python_canvas": exp_c,
        "exp_10_7d_targeted_repair": exp_d,
        "total_elapsed_sec": round(time.time() - t0_all, 1),
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== PoC 10.7 COMPLETE in {report['total_elapsed_sec']}s -> saved to {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
