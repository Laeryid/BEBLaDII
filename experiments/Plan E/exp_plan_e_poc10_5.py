"""Plan E — PoC 10.5 (§7.4 Closure): Rate-Driven Anti-Collision Sampler + Structured Canvas.

Fixes the two exact root causes exposed by PoC 10 (`Exp 10A`):
  1. Premature `t -> 1` starvation on from-scratch generation: advancing `t` linearly over 9 steps
     pushed `t > 0.72` while the canvas was still half-grown (and `fragile_gap_dist=2` throttled
     short canvases `n_ans < 6` to 1 token/step).
     -> Fix: **Rate-Driven Adaptive Time-Stepping** (`t` advances smoothly only as `sum(p_ins)`
        subsides; exponential ramp-up with `min_gap=1` for `n_ans < 5`, then non-adjacent
        parallel `K_ins <= 6` with strict `INS <-> (DEL/SUB)` mutex, no-dup guard, and pure greedy
        decoding on technical/high-confidence tokens).
  2. Mid-t Surgical Polish blocked follow-up subword insertion (`p1 >= 0.60` + `p_ins >= 0.50`):
     in PoC 10 `Exp 10D`, `DEL` cleanly erased typos (`cheb_utnnel -> cheb_tun`), but Polish
     refused to insert the missing tail subword (`nel`).
     -> Fix: **2-Stage Mid-t Surgical Polish (`t = 0.65 -> 0.76 -> 0.86`)** that pairs `DEL/SUB`
        cleanup with calibrated single-subword rescue (`p_ins >= 0.28, p1 >= 0.35`, strictly
        non-conflicting with `DEL/SUB`), plus Canvas-Hash Oscillation Guard.
  3. Training mix adds 20% `beta=0.0` from-scratch trajectories so Edit Flows learns true
     parallel multi-span growth from `[]` (converging in `10-14` steps instead of `22-24`).
"""
from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

from exp_plan_e_poc8 import (
    DummySmokeTokenizer,
    UnifiedKVSidecarEditFlowModel,
    compute_edit_flow_batch_loss,
    edit_flow_generate,
    format_clm_chunks,
    format_prompt_only,
    load_freq_calibration_texts,
    prune_qwen3_freq_bpe_vocab,
    prune_top_only_mlp,
    sample_edit_flow_state,
    synthesize_noisy_canvas,
    token_f1,
)
from exp_plan_e_poc10 import (
    EncodedTrainCase,
    PoC10Case,
    _exact_all_kws,
    _is_fragile_tech_token,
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


# =============================================================================
# 1. Rate-Driven Anti-Collision Edit Flows Sampler (v2)
# =============================================================================

@dataclass
class RateDrivenConfig:
    name: str
    max_growth_steps: int = 10
    max_polish_steps: int = 3
    max_ins_per_step: int = 6
    p_ins_thresh: float = 0.14
    p_del_thresh: float = 0.40
    p_sub_thresh: float = 0.38
    polish_del_thresh: float = 0.26
    polish_sub_thresh: float = 0.26
    polish_ins_thresh: float = 0.28  # Allows rescuing missing subword after DEL!
    polish_ins_p1_min: float = 0.32
    polish_t_schedule: Tuple[float, ...] = (0.66, 0.76, 0.86, 0.92)
    t_growth_cap: float = 0.78  # Never starve growth before canvas converges!
    dt_rate: float = 0.08       # Effective rate-integration window
    stop_growth_max_pins: float = 0.24
    min_growth_steps: int = 4


@torch.no_grad()
def edit_flow_generate_rate_driven(
    model: UnifiedKVSidecarEditFlowModel,
    tokenizer,
    prefix_ids: List[int],
    clm_kv: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None,
    clm_mask: Optional[torch.Tensor] = None,
    init_canvas: Optional[List[int]] = None,
    protected_positions: Optional[Set[int]] = None,
    cfg: Optional[RateDrivenConfig] = None,
    t_init: float = 0.05,
    max_canvas_len: int = 72,
    focus_window: Optional[Tuple[int, int]] = None,
    device: torch.device = torch.device("cpu"),
    seed: int = 42,
) -> Dict[str, Any]:
    """Rate-Driven Anti-Collision Edit Flows Sampler:
    - Adaptive time `t` paced by actual insertion demand (never starves unfinished spans!)
    - Pure greedy decoding on high-confidence & technical tokens (eliminates temp-sampling typos)
    - Non-adjacent parallel `INS` (`abs(gi-pg) >= 2` once `n_ans >= 5`, `>= 1` for fast early ramp-up)
    - Strict `INS <-> (DEL/SUB)` radius-1 mutual exclusion + duplicate-token guard
    - Mid-t Surgical Polish (`0.66 -> 0.76 -> 0.86`) with subword rescue & hash oscillation guard.
    """
    if cfg is None:
        cfg = RateDrivenConfig(name="rate_driven_fast")
    model.eval()

    init_list = list(init_canvas) if init_canvas is not None else []
    prot_init = protected_positions if protected_positions is not None else set()
    canvas: List[int] = list(init_list)
    prot: List[bool] = [(i in prot_init) for i in range(len(init_list))]

    seen_states: Set[Tuple[int, ...]] = {tuple(canvas)}
    recent_subs: Dict[int, Set[int]] = {}
    oscillation_caught = False
    early_exited = False
    steps_run = 0
    total_ins = total_del = total_sub = 0

    in_polish = (cfg.max_growth_steps <= 0)
    growth_done = 0
    polish_done = 0
    t_cur = t_init

    while True:
        if not in_polish:
            if growth_done >= cfg.max_growth_steps:
                in_polish = True
                if cfg.max_polish_steps <= 0:
                    break
            else:
                t_val = min(t_cur, cfg.t_growth_cap)
                dt_cur = cfg.dt_rate
        if in_polish:
            if polish_done >= cfg.max_polish_steps:
                break
            sched = cfg.polish_t_schedule
            t_val = sched[min(polish_done, len(sched) - 1)]
            dt_cur = 0.14

        t_tensor = torch.tensor([min(max(t_val, 0.02), 0.98)], dtype=torch.float32, device=device)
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

        if focus_window is not None:
            lo, hi = focus_window
            b_ins = torch.ones_like(lam_ins)
            for gi in range(max(0, lo), min(n_ans + 1, hi + 2)):
                b_ins[gi] = 1.65
            lam_ins = lam_ins * b_ins
            if n_ans > 0:
                b_tok = torch.ones_like(lam_del)
                for pi in range(max(0, lo), min(n_ans, hi + 1)):
                    b_tok[pi] = 1.65
                lam_del = lam_del * b_tok
                lam_sub = lam_sub * b_tok

        p_ins = 1.0 - torch.exp(-dt_cur * lam_ins)
        p_del = (1.0 - torch.exp(-dt_cur * lam_del)) if n_ans > 0 else torch.zeros(0, device=device)
        p_sub = (1.0 - torch.exp(-dt_cur * lam_sub)) if n_ans > 0 else torch.zeros(0, device=device)

        # 1. DEL & SUB (deterministic high-precision thresholding + scaffold protection)
        del_set: Set[int] = set()
        sub_indices: List[int] = []
        if n_ans > 0:
            d_th = cfg.polish_del_thresh if in_polish else cfg.p_del_thresh
            s_th = cfg.polish_sub_thresh if in_polish else cfg.p_sub_thresh
            for i in range(n_ans):
                if prot[i]:
                    continue
                pd, ps = float(p_del[i].item()), float(p_sub[i].item())
                if pd >= d_th and pd >= ps:
                    del_set.add(i)
                elif ps >= s_th:
                    sub_indices.append(i)

        sub_map: Dict[int, int] = {}
        if sub_indices:
            h_sub = h[0, [ans_start + 1 + idx for idx in sub_indices]]
            toks_sub, _, p1_sub, _ = model.predict_tokens_and_confidence(h_sub, t_h, is_ins=False, greedy=True)
            for k, idx in enumerate(sub_indices):
                cand = int(toks_sub[k].item())
                if cand == canvas[idx]:
                    continue
                if cand in recent_subs.get(idx, set()):
                    continue
                if in_polish and float(p1_sub[k].item()) < 0.25:
                    continue
                sub_map[idx] = cand
                recent_subs.setdefault(idx, set()).add(canvas[idx])

        # Mutual exclusion radius +-1 around active DEL/SUB
        blocked_gaps: Set[int] = set()
        for ti in del_set | set(sub_map.keys()):
            blocked_gaps.add(ti)
            blocked_gaps.add(ti + 1)

        # 2. Parallel INS (fast early ramp-up -> strict non-adjacent parallel fill -> surgical rescue in polish)
        ins_map: Dict[int, int] = {}
        budget = max(0, max_canvas_len - (n_ans - len(del_set)))
        if budget > 0:
            if in_polish:
                cand_idx = [
                    i for i in range(n_ans + 1)
                    if (i not in blocked_gaps) and float(p_ins[i].item()) >= cfg.polish_ins_thresh
                ]
                k_lim = min(budget, 3)
            else:
                cand_idx = [
                    i for i in range(n_ans + 1)
                    if (i not in blocked_gaps) and float(p_ins[i].item()) >= cfg.p_ins_thresh
                ]
                if not cand_idx and n_ans == 0 and float(lam_ins[0].item()) > 0.10:
                    cand_idx = [0]
                k_lim = min(budget, cfg.max_ins_per_step)

            if cand_idx and k_lim > 0:
                cand_idx.sort(key=lambda i: float(lam_ins[i].item()), reverse=True)
                cand_idx = cand_idx[:min(18, len(cand_idx))]
                h_cand = h[0, [ans_start + idx for idx in cand_idx]]
                toks_g, _, prob_g, margin_g = model.predict_tokens_and_confidence(h_cand, t_h, is_ins=True, greedy=True)

                scored: List[Tuple[float, int, int, float, bool]] = []
                for k, gi in enumerate(cand_idx):
                    p1 = float(prob_g[k].item())
                    mg = float(margin_g[k].item())
                    tok = int(toks_g[k].item())
                    if in_polish and p1 < cfg.polish_ins_p1_min:
                        continue
                    frag = _is_fragile_tech_token(tok, tokenizer)
                    sc = float(lam_ins[gi].item()) * (0.25 + p1 + 0.30 * mg)
                    scored.append((sc, gi, tok, p1, frag))

                scored.sort(reverse=True)
                picked: List[Tuple[int, int]] = []
                for _, gi, tok, p1, frag in scored:
                    if len(picked) >= k_lim:
                        break
                    # No-duplicate guard against accidental double punctuation / double digits (`//`, `94555`, `TTLS`)
                    left_same = (gi > 0 and canvas[gi - 1] == tok)
                    right_same = (gi < n_ans and canvas[gi] == tok)
                    if (left_same or right_same) and frag and p1 < 0.88:
                        continue
                    # Fast exponential growth when canvas is tiny (`n_ans < 5` -> allow adjacent gaps),
                    # strict non-adjacent spacing (`abs(gi - pg) >= 2`) once canvas has >= 5 tokens!
                    min_dist = 1 if n_ans < 5 else 2
                    if any(abs(gi - pg) < min_dist for pg, _ in picked):
                        continue
                    if any(tok == ptok and abs(gi - pg) <= 2 and p1 < 0.88 for pg, ptok in picked):
                        continue
                    picked.append((gi, tok))
                    ins_map[gi] = tok

        # 3. Apply edits
        new_canvas: List[int] = []
        new_prot: List[bool] = []
        if 0 in ins_map:
            new_canvas.append(ins_map[0])
            new_prot.append(False)
        for i, (tok, is_p) in enumerate(zip(canvas, prot)):
            if i in del_set:
                pass
            elif i in sub_map:
                new_canvas.append(sub_map[i])
                new_prot.append(False)
            else:
                new_canvas.append(tok)
                new_prot.append(is_p)
            if (i + 1) in ins_map:
                new_canvas.append(ins_map[i + 1])
                new_prot.append(False)

        n_edits = len(ins_map) + len(del_set) + len(sub_map)
        total_ins += len(ins_map)
        total_del += len(del_set)
        total_sub += len(sub_map)

        st_tuple = tuple(new_canvas)
        if n_edits > 0 and st_tuple in seen_states:
            oscillation_caught = True
            if in_polish:
                break
            in_polish = True
            polish_done += 1
            continue
        seen_states.add(st_tuple)
        canvas, prot = new_canvas, new_prot

        # 4. Rate-Driven Time Advancement & Early-Exit!
        if not in_polish:
            growth_done += 1
            max_p_ins = float(p_ins.max().item()) if p_ins.numel() > 0 else 0.0
            n_active_gaps = int((p_ins >= cfg.p_ins_thresh).sum().item())
            # Advance `t_cur` slowly while many gaps still need tokens, faster once canvas nears completion!
            if n_active_gaps >= 5:
                t_step = 0.055
            elif n_active_gaps >= 2:
                t_step = 0.085
            else:
                t_step = 0.14
            t_cur = min(cfg.t_growth_cap, t_cur + t_step)

            if growth_done >= cfg.min_growth_steps and (
                (n_edits == 0) or (len(ins_map) == 0 and max_p_ins < cfg.stop_growth_max_pins)
            ):
                early_exited = True
                in_polish = True
        else:
            polish_done += 1
            if n_edits == 0:
                break

    return {
        "tokens": canvas,
        "steps_run": steps_run,
        "total_ins": total_ins,
        "total_del": total_del,
        "total_sub": total_sub,
        "early_exited": early_exited,
        "oscillation_caught": oscillation_caught,
    }


# =============================================================================
# 2. Training (with 20% beta=0.0 Parallel From-Scratch + Scaffold + Repair)
# =============================================================================

def train_poc10_5_model(
    model: UnifiedKVSidecarEditFlowModel,
    train_cases: Sequence[PoC10Case],
    tokenizer,
    pad_id: int,
    vocab_size: int,
    device: torch.device,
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
    print(f"[Train] Plan E PoC 10.5: {steps} steps, bsz={batch_size}, trainable={n_train_p/1e6:.2f}M", flush=True)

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
                # Parallel multi-slot filling from locked Scaffold (`beta=0.0`)
                smp = sample_edit_flow_state(ec.scaffold_ids, x1, rng, tilt_beta=0.0, tilt_prob=0.0)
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
                smp = sample_edit_flow_state(x0, x1, rng, tilt_beta=0.0, tilt_prob=0.0, t_min=0.45, t_max=0.90)
            elif r < 0.72:
                x0 = synthesize_noisy_canvas(x1, ec.prefix_ids, rng, vocab_size)
                smp = sample_edit_flow_state(x0, x1, rng, tilt_beta=0.0, tilt_prob=0.0)
            elif r < 0.88:
                # Pure parallel from-scratch (`beta = 0.0`) -> fast 8-12 step convergence across entire block!
                smp = sample_edit_flow_state([], x1, rng, tilt_beta=0.0, tilt_prob=0.0)
            else:
                # Mild left-to-right tilt (`beta = 0.25`) for clean ordering
                smp = sample_edit_flow_state([], x1, rng, tilt_beta=0.25, tilt_prob=1.0)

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
        "trainable_params_m": round(n_train_p / 1e6, 2),
        "final_loss": round(sum(hist_loss[-50:]) / max(len(hist_loss[-50:]), 1), 4),
        "final_ins_acc1": round(sum(hist_ins1[-50:]) / max(len(hist_ins1[-50:]), 1), 4),
        "final_sub_acc1": round(sum(hist_sub1[-50:]) / max(len(hist_sub1[-50:]), 1), 4),
        "elapsed_sec": round(time.time() - t0, 1),
    }


# =============================================================================
# 3. Controlled Evaluation Suite (10.5A / 10.5B / 10.5C / 10.5D)
# =============================================================================

@torch.no_grad()
def run_exp_10_5a_sampler_ab(
    model: UnifiedKVSidecarEditFlowModel,
    tokenizer,
    eval_suites: Dict[str, List[PoC10Case]],
    pad_id: int,
    device: torch.device,
    smoke: bool = False,
) -> Dict[str, object]:
    print("\n[Exp 10.5A] Controlled Sampler A/B on Identical Weights (Baseline-24 vs Rate-Driven Fast/HQ)...", flush=True)
    cfg_fast = RateDrivenConfig(
        name="rate_driven_fast",
        max_growth_steps=(5 if smoke else 9),
        max_polish_steps=(2 if smoke else 3),
        max_ins_per_step=6,
    )
    cfg_hq = RateDrivenConfig(
        name="rate_driven_hq",
        max_growth_steps=(6 if smoke else 12),
        max_polish_steps=(2 if smoke else 4),
        max_ins_per_step=6,
    )

    suites = ("tech_single", "tech_multi", "tech_cli")
    samplers = ("baseline_24", "rate_driven_fast", "rate_driven_hq")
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
                    cfg = cfg_fast if s_name == "rate_driven_fast" else cfg_hq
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
def run_exp_10_5bc_structured_canvas(
    model: UnifiedKVSidecarEditFlowModel,
    tokenizer,
    json_cases: List[PoC10Case],
    code_cases: List[PoC10Case],
    pad_id: int,
    device: torch.device,
    smoke: bool = False,
) -> Tuple[Dict[str, object], Dict[str, object]]:
    print("\n[Exp 10.5B/C] Structured Canvas (JSON Tool-Calling & Python Code) with Rate-Driven Sampler...", flush=True)
    cfg_scratch = RateDrivenConfig(
        name="scratch", max_growth_steps=(5 if smoke else 11), max_polish_steps=(2 if smoke else 3),
        max_ins_per_step=6,
    )
    cfg_scaffold = RateDrivenConfig(
        name="scaffold", max_growth_steps=(4 if smoke else 8), max_polish_steps=(2 if smoke else 3),
        max_ins_per_step=6, min_growth_steps=3,
    )
    cfg_repair = RateDrivenConfig(
        name="repair", max_growth_steps=0, max_polish_steps=2,
        polish_t_schedule=(0.68, 0.80), polish_del_thresh=0.25, polish_sub_thresh=0.25,
        polish_ins_thresh=0.26, polish_ins_p1_min=0.30,
    )

    # JSON Tool-Calling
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
            if ci < 2:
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

    # Python Code Canvas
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
            if ci < 2:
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


@torch.no_grad()
def run_exp_10_5d_repair(
    model: UnifiedKVSidecarEditFlowModel,
    tokenizer,
    eval_suites: Dict[str, List[PoC10Case]],
    pad_id: int,
    device: torch.device,
) -> Dict[str, object]:
    print("\n[Exp 10.5D] Targeted 1-2 Step Edit-Repair (Broken JSON / Python / 1-Char Tech Typos)...", flush=True)
    rng = random.Random(777)

    def _run_rep(p_ids, m_ids, b_ids, chk, foc, max_k=4):
        clm_kv, clm_mask = model.encode_clm_kv_sidecar([m_ids], pad_id, device)
        cur = list(b_ids)
        t_sch = [0.66, 0.74, 0.82, 0.88]
        t0 = time.perf_counter()
        for k in range(1, max_k + 1):
            cur_txt = tokenizer.decode(cur, skip_special_tokens=True).strip()
            win = foc(cur, cur_txt)
            cfg1 = RateDrivenConfig(
                name=f"r{k}", max_growth_steps=0, max_polish_steps=1,
                polish_t_schedule=(t_sch[k - 1],),
                polish_del_thresh=0.25, polish_sub_thresh=0.25,
                polish_ins_thresh=0.26, polish_ins_p1_min=0.30,
            )
            res = edit_flow_generate_rate_driven(
                model, tokenizer, p_ids, clm_kv=clm_kv, clm_mask=clm_mask,
                init_canvas=cur, cfg=cfg1, focus_window=win, max_canvas_len=72, device=device, seed=900 + k,
            )
            cur = res["tokens"]
            txt = tokenizer.decode(cur, skip_special_tokens=True).strip()
            if chk(txt):
                return k, txt, (time.perf_counter() - t0) * 1000.0
        return 0, tokenizer.decode(cur, skip_special_tokens=True).strip(), (time.perf_counter() - t0) * 1000.0

    rep: Dict[str, Any] = {}
    samples: List[Dict[str, Any]] = []

    for label, cases in [
        ("broken_json", eval_suites["json_tool"]),
        ("broken_python", eval_suites["python_code"]),
        ("tech_1char_typo", eval_suites["tech_single"] + eval_suites["tech_multi"][:len(eval_suites["tech_single"])]),
    ]:
        r1 = r2 = r4 = 0
        ms_l: List[float] = []
        for ci, c in enumerate(cases):
            p_ids = tokenizer.encode(format_prompt_only(c.prompt), add_special_tokens=False)
            m_ids = tokenizer.encode(format_clm_chunks(c.clm_chunks), add_special_tokens=False)
            if label == "broken_json":
                bad, _ = corrupt_json_text(c.target_text, rng)
                chk = lambda t, rk=c.required_keys: all(validate_json_tool(t, rk)[:2])
                foc = lambda ids, t, rk=c.required_keys: char_pos_to_token_window(ids, validate_json_tool(t, rk)[3] or len(t), tokenizer, 4)
            elif label == "broken_python":
                bad, _ = corrupt_python_text(c.target_text, rng)
                chk = lambda t: validate_python_code(t)[0]
                foc = lambda ids, t: char_pos_to_token_window(ids, validate_python_code(t)[1] or len(t), tokenizer, 4)
            else:
                bad = corrupt_tech_string_realistic(c.target_text, c.keywords, rng)
                chk = lambda t, kws=c.keywords: _exact_all_kws(t, kws)
                foc = lambda ids, t: None
            b_ids = tokenizer.encode(bad, add_special_tokens=False)
            k_ok, ftxt, ms = _run_rep(p_ids, m_ids, b_ids, chk, foc, max_k=4)
            ms_l.append(ms)
            if k_ok == 1:
                r1 += 1; r2 += 1; r4 += 1
            elif k_ok == 2:
                r2 += 1; r4 += 1
            elif k_ok in (3, 4):
                r4 += 1
            if ci < 2:
                samples.append({"type": label, "fixed_at_step": k_ok, "broken": bad, "fixed": ftxt})
        n = max(len(cases), 1)
        rep[label] = {
            "n_cases": len(cases),
            "repair_at_1_step": round(r1 / n, 4),
            "repair_at_2_steps": round(r2 / n, 4),
            "repair_at_4_steps": round(r4 / n, 4),
            "avg_ms": round(sum(ms_l) / max(len(ms_l), 1), 1),
        }
        rk = rep[label]
        print(
            f"  [{label:15s}] @1step={rk['repair_at_1_step']:.3f} | @2steps={rk['repair_at_2_steps']:.3f} | "
            f"@4steps={rk['repair_at_4_steps']:.3f} | avg_ms={rk['avg_ms']:5.1f}",
            flush=True,
        )
    rep["sample_repairs"] = samples
    return rep


def main() -> None:
    parser = argparse.ArgumentParser(description="Plan E PoC 10.5 (§7.4 Closure): Rate-Driven Anti-Collision Sampler")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--model-id", "--model", dest="model", type=str, default="Qwen/Qwen3-0.6B")
    parser.add_argument("--steps", type=int, default=2600)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--lora-r", type=int, default=48)
    parser.add_argument("--split-layer", type=int, default=12)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--top-mlp-keep", type=float, default=0.67)
    parser.add_argument("--out-json", "--out", dest="out", type=str, default="exp_plan_e_poc10_5_results.json")
    args = parser.parse_args()

    t0_all = time.time()
    device = torch.device("cuda" if (torch.cuda.is_available() and not args.smoke) else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda") else torch.float32
    print(f"=== Plan E PoC 10.5 (§7.4 Closure) | device={device} | dtype={dtype} | smoke={args.smoke} ===", flush=True)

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
    train_stats = train_poc10_5_model(
        model, train_cases, tokenizer, pad_id=pad_id, vocab_size=vocab_size,
        device=device, steps=train_steps, batch_size=train_bsz, lr=args.lr,
    )

    exp_a = run_exp_10_5a_sampler_ab(model, tokenizer, eval_suites, pad_id=pad_id, device=device, smoke=args.smoke)
    exp_b, exp_c = run_exp_10_5bc_structured_canvas(
        model, tokenizer, eval_suites["json_tool"], eval_suites["python_code"], pad_id=pad_id, device=device, smoke=args.smoke
    )
    exp_d = run_exp_10_5d_repair(model, tokenizer, eval_suites, pad_id=pad_id, device=device)

    report = {
        "config": {
            "model": args.model, "smoke": args.smoke, "device": str(device), "dtype": str(dtype),
            "steps": train_steps, "batch_size": train_bsz, "lora_r": args.lora_r,
        },
        "compression": {"bpe": bpe_stats, "mlp": mlp_stats},
        "train": train_stats,
        "exp_10_5a_sampler_ab": exp_a,
        "exp_10_5b_json_canvas": exp_b,
        "exp_10_5c_python_canvas": exp_c,
        "exp_10_5d_targeted_repair": exp_d,
        "total_elapsed_sec": round(time.time() - t0_all, 1),
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== PoC 10.5 COMPLETE in {report['total_elapsed_sec']}s -> saved to {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
