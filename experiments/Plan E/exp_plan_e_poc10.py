"""Plan E — PoC 10 (§7.4): Anti-Collision Edit Flows Sampler + Structured Canvas (JSON / Code / Tool-Calling).

Validates both requirements of §7.4 in `plan_e_concept.md` on the compressed Plan E backbone
(`Qwen3-0.6B` + `Freq-BPE ~37k` + untouched `Bottom 0..11` + `TopOnly T1 67% ~428M`):

  - Exp 10A: Controlled Sampler A/B on Identical Weights (`Baseline 24-step` vs `Adaptive Anti-Collision 8-12 step`)
      * Evaluates strict exact-match & typo-rate on unseen technical entities across RU/CS/EN:
        Single-Fact Paths/Ports, Multi-Chunk Path+Port+Proto, and Complex CLI Commands.
      * Tests the 5 anti-collision primitives:
          1) Adaptive parallel insertion budget `K_ins(t, n_ans)` with dynamic gap spacing
             (`min_gap=2` inside fragile technical/subword spans, `min_gap=1` across word boundaries)
          2) Strict `INS <-> (DEL/SUB)` mutual exclusion within radius `+-1`
          3) No-duplicate adjacent-token guard & confidence-adaptive greedy decoding
          4) Mid-t Surgical Polish (`t=0.72` / `t=0.84` where `DEL/SUB` rates remain sharp!)
          5) Early-Exit convergence + Canvas-Hash Oscillation Detector (`0%` loops, `8-12` steps/block).
  - Exp 10B: Structured Canvas for JSON Tool-Calling (`From-Scratch` vs `From-Scratch + Edit-Repair` vs `Scaffold-Init`)
      * Initializes canvas directly with JSON tool-call skeleton (`protected_mask` locks structural
        keys/braces/quotes while Edit Flows fills all slot values in parallel from CLM!).
      * Measures `JSON Valid %`, `Schema Valid %`, `All-Fields Exact Match %`, `Avg Steps`, `Latency (ms)`.
  - Exp 10C: Structured Canvas for Python Code (`From-Scratch` vs `Scaffold-Init + AST Edit-Repair`)
      * Validates `ast.parse()` validity, parameter exact-match, and step reduction on code skeletons.
  - Exp 10D: Targeted 1-2 Step Edit-Repair Stress-Test
      * Feeds broken JSON (missing `}`, trailing `,`, unclosed `"`), broken Python (missing `:`, `)`),
        and realistic 1-char PoC 8.5/9 technical typos (`nordic_beaon_v1.yaml`, `Webocket-WSS`, `94555`,
        digit swap `8189 -> 8819`) directly into Edit Flows Repair and measures Repair @ 1, 2, and 4 steps.
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import random
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

# Reuse proven Plan E compression, Unified KV-Sidecar EditFlow model, alignment & entity pools from PoC 8
from exp_plan_e_poc8 import (
    DummySmokeTokenizer,
    EPS_TOK,
    EVAL_SERVICE_NAMES,
    NO_CONTEXT_TEXT,
    TRAIN_SERVICE_PREFIXES,
    TRAIN_SERVICE_ROLES,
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


# =============================================================================
# 1. Adaptive Anti-Collision Edit Flows Sampler + Protected Scaffold + Repair
# =============================================================================

@dataclass
class SamplerConfig:
    name: str
    max_steps: int = 10
    polish_steps: int = 2
    max_ins_early: int = 6
    max_ins_mid: int = 4
    max_ins_late: int = 2
    p_ins_thresh: float = 0.14
    p_del_thresh: float = 0.42
    p_sub_thresh: float = 0.40
    polish_del_thresh: float = 0.30
    polish_sub_thresh: float = 0.30
    polish_ins_thresh: float = 0.50  # Allow 1-token surgical missing-char insertion during polish!
    polish_t_schedule: Tuple[float, ...] = (0.72, 0.84)
    greedy_conf_thresh: float = 0.50
    base_temperature: float = 0.20
    fragile_gap_dist: int = 2
    word_gap_dist: int = 1
    early_exit_lam_ins: float = 0.18
    early_exit_min_step: int = 4
    enable_mutex: bool = True
    enable_dup_guard: bool = True
    enable_oscillation_guard: bool = True


def _is_word_boundary_token(tok_id: int, tokenizer) -> bool:
    """Heuristic: True if token begins with whitespace (safe word boundary vs fragile intra-word subword)."""
    try:
        s = tokenizer.decode([int(tok_id)], skip_special_tokens=False)
    except Exception:
        return False
    return bool(s) and (s[0].isspace() or s in ("\n", "\t"))


def _is_fragile_tech_token(tok_id: int, tokenizer) -> bool:
    """True for digits, path separators, underscores, hyphens, brackets, or subword fragments."""
    try:
        s = tokenizer.decode([int(tok_id)], skip_special_tokens=False)
    except Exception:
        return True
    if not s:
        return True
    if s[0].isspace():
        return any(ch in s for ch in ("/", "_", "-", ":", "{", "}", "[", "]", '"', "'", "=")) or any(ch.isdigit() for ch in s)
    return True  # No leading space -> continuation subword inside an identifier/word!


@torch.no_grad()
def edit_flow_generate_anticollision(
    model: UnifiedKVSidecarEditFlowModel,
    tokenizer,
    prefix_ids: List[int],
    clm_kv: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None,
    clm_mask: Optional[torch.Tensor] = None,
    init_canvas: Optional[List[int]] = None,
    protected_positions: Optional[Set[int]] = None,  # Positions in init_canvas locked against DEL/SUB (Scaffold!)
    cfg: Optional[SamplerConfig] = None,
    t_start: float = 0.0,
    t_end: float = 0.96,
    max_canvas_len: int = 72,
    focus_window: Optional[Tuple[int, int]] = None,  # Optional token span for targeted 1-step repair
    device: torch.device = torch.device("cpu"),
    seed: int = 42,
) -> Dict[str, Any]:
    """Adaptive Anti-Collision Edit Flows Sampler with Scaffold Protection & Oscillation Guard."""
    if cfg is None:
        cfg = SamplerConfig(name="anticollision_fast")
    model.eval()
    g = torch.Generator(device=device)
    g.manual_seed(seed)

    # Track each canvas token as (tok_id, is_protected_scaffold_anchor)
    init_list = list(init_canvas) if init_canvas is not None else []
    prot_init = protected_positions if protected_positions is not None else set()
    canvas: List[int] = list(init_list)
    prot: List[bool] = [(i in prot_init) for i in range(len(init_list))]

    seen_states: Set[Tuple[int, ...]] = {tuple(canvas)}
    recent_subs: Dict[int, Set[int]] = {}  # pos -> tokens recently tried here (blocks A<->B flip-flop)
    oscillation_caught = False
    early_exited = False
    steps_run = 0
    total_ins = total_del = total_sub = 0

    dt_main = (t_end - t_start) / float(max(cfg.max_steps, 1))
    in_polish = False
    polish_done = 0
    step_idx = 0

    while True:
        if not in_polish:
            if step_idx >= cfg.max_steps:
                in_polish = True
                if cfg.polish_steps <= 0:
                    break
            else:
                t_val = t_start + (step_idx + 0.5) * dt_main
                dt_cur = dt_main
        if in_polish:
            if polish_done >= cfg.polish_steps:
                break
            sched = cfg.polish_t_schedule
            t_val = sched[min(polish_done, len(sched) - 1)]
            dt_cur = 0.16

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

        # Optional local boost around a validator-reported syntax error position (1-step targeted repair)
        if focus_window is not None:
            lo, hi = focus_window
            boost_ins = torch.ones_like(lam_ins)
            for gi in range(max(0, lo), min(n_ans + 1, hi + 2)):
                boost_ins[gi] = 1.65
            lam_ins = lam_ins * boost_ins
            if n_ans > 0:
                boost_tok = torch.ones_like(lam_del)
                for pi in range(max(0, lo), min(n_ans, hi + 1)):
                    boost_tok[pi] = 1.65
                lam_del = lam_del * boost_tok
                lam_sub = lam_sub * boost_tok

        # 1. Select DEL & SUB operations (strictly respecting protected scaffold anchors!)
        del_set: Set[int] = set()
        sub_indices: List[int] = []
        if n_ans > 0:
            p_del = 1.0 - torch.exp(-dt_cur * lam_del)
            p_sub = 1.0 - torch.exp(-dt_cur * lam_sub)
            u_mod = torch.rand(n_ans, generator=g, device=device)
            d_th = cfg.polish_del_thresh if in_polish else cfg.p_del_thresh
            s_th = cfg.polish_sub_thresh if in_polish else cfg.p_sub_thresh

            for i in range(n_ans):
                if prot[i]:
                    continue  # Locked structural scaffold token!
                pd, ps = float(p_del[i].item()), float(p_sub[i].item())
                if in_polish or (t_val >= 0.60):
                    if pd >= d_th and pd >= ps:
                        del_set.add(i)
                    elif ps >= s_th:
                        sub_indices.append(i)
                else:
                    if pd >= d_th and pd >= ps:
                        del_set.add(i)
                    elif ps >= s_th and ps > pd:
                        sub_indices.append(i)
                    elif float(u_mod[i].item()) < 0.75 * (pd + ps):
                        if pd >= ps:
                            del_set.add(i)
                        else:
                            sub_indices.append(i)

        # Resolve SUB tokens (greedy on polish or high-confidence / technical tokens)
        sub_map: Dict[int, int] = {}
        if sub_indices:
            h_sub = h[0, [ans_start + 1 + idx for idx in sub_indices]]
            toks_sub_g, _, p1_sub, margin_sub = model.predict_tokens_and_confidence(
                h_sub, t_h, is_ins=False, greedy=True
            )
            for k, idx in enumerate(sub_indices):
                cand_tok = int(toks_sub_g[k].item())
                if cand_tok == canvas[idx]:
                    continue
                # Anti-oscillation: block flipping back to a token already rejected at this index
                if cfg.enable_oscillation_guard and cand_tok in recent_subs.get(idx, set()):
                    continue
                if in_polish and float(p1_sub[k].item()) < 0.35 and float(margin_sub[k].item()) < 0.15:
                    continue
                sub_map[idx] = cand_tok
                recent_subs.setdefault(idx, set()).add(canvas[idx])

        # Blocked gaps due to `INS <-> (DEL/SUB)` mutual exclusion within radius +-1
        blocked_gaps: Set[int] = set()
        if cfg.enable_mutex:
            for ti in del_set | set(sub_map.keys()):
                blocked_gaps.add(ti)
                blocked_gaps.add(ti + 1)

        # 2. Select INS operations with adaptive parallel budget & fragile-subword spacing
        ins_map: Dict[int, int] = {}
        budget = max(0, max_canvas_len - (n_ans - len(del_set)))
        if budget > 0:
            p_ins = 1.0 - torch.exp(-dt_cur * lam_ins)
            if in_polish:
                # Surgical polish INS: ONLY rescue high-confidence single missing character/subword!
                cand_idx = [
                    i for i in range(n_ans + 1)
                    if (i not in blocked_gaps) and float(p_ins[i].item()) >= cfg.polish_ins_thresh
                ]
                k_lim = min(budget, 2)
            else:
                cand_idx = [
                    i for i in range(n_ans + 1)
                    if (i not in blocked_gaps) and float(p_ins[i].item()) >= cfg.p_ins_thresh
                ]
                if not cand_idx and n_ans == 0 and float(lam_ins[0].item()) > 0.15:
                    cand_idx = [0]
                if t_val < 0.38:
                    k_lim = min(budget, cfg.max_ins_early)
                elif t_val < 0.72:
                    k_lim = min(budget, cfg.max_ins_mid)
                else:
                    k_lim = min(budget, cfg.max_ins_late)

            if cand_idx and k_lim > 0:
                cand_idx.sort(key=lambda i: float(lam_ins[i].item()), reverse=True)
                cand_idx = cand_idx[:min(16, len(cand_idx))]
                h_cand = h[0, [ans_start + idx for idx in cand_idx]]

                # First get greedy predictions + confidence & margin
                toks_g, _, prob_g, margin_g = model.predict_tokens_and_confidence(
                    h_cand, t_h, is_ins=True, greedy=True
                )
                # Optional mild sampling ONLY for uncertain non-technical prose tokens early in flow
                use_sample_mask = (
                    (not in_polish) and (t_val < 0.55) and (cfg.base_temperature > 1e-4)
                )
                toks_s = None
                if use_sample_mask:
                    toks_s, _, _, _ = model.predict_tokens_and_confidence(
                        h_cand, t_h, is_ins=True, temperature=cfg.base_temperature, top_p=0.9, greedy=False
                    )

                scored: List[Tuple[float, int, int, float, bool]] = []
                for k, gi in enumerate(cand_idx):
                    p1 = float(prob_g[k].item())
                    mg = float(margin_g[k].item())
                    tok_g = int(toks_g[k].item())
                    frag = _is_fragile_tech_token(tok_g, tokenizer)
                    if in_polish and p1 < 0.60:
                        continue
                    if use_sample_mask and toks_s is not None and (not frag) and p1 < cfg.greedy_conf_thresh:
                        tok = int(toks_s[k].item())
                    else:
                        tok = tok_g
                    # Score prioritizes both rate AND model certainty (prevents uncertain gaps from colliding!)
                    sc = float(lam_ins[gi].item()) * (0.20 + p1 + 0.35 * mg)
                    scored.append((sc, gi, tok, p1, frag))

                scored.sort(reverse=True)
                picked: List[Tuple[int, int, bool]] = []
                for _, gi, tok, p1, frag in scored:
                    if len(picked) >= k_lim:
                        break
                    # Duplicate-adjacent guard: stop accidental double-insertion of same fragile token (`94555`, `TTLS`)
                    if cfg.enable_dup_guard:
                        left_same = (gi > 0 and canvas[gi - 1] == tok)
                        right_same = (gi < n_ans and canvas[gi] == tok)
                        if (left_same or right_same) and frag and p1 < 0.90:
                            continue
                    # Dynamic anti-collision spacing:
                    # - Inside fragile technical/subword spans: require `abs(gi - pg) >= fragile_gap_dist` (default 2)
                    # - Across clean word boundaries: `abs(gi - pg) >= word_gap_dist` (default 1, still no same gap)
                    conflict = False
                    for pg, ptok, pfrag in picked:
                        dist = abs(gi - pg)
                        # If both are fragile OR either side lacks a word boundary, enforce wider spacing!
                        need_dist = cfg.fragile_gap_dist if (frag or pfrag or n_ans < 6) else cfg.word_gap_dist
                        if dist < need_dist:
                            conflict = True
                            break
                        if cfg.enable_dup_guard and tok == ptok and dist <= 2 and p1 < 0.90:
                            conflict = True
                            break
                    if conflict:
                        continue
                    picked.append((gi, tok, frag))
                    ins_map[gi] = tok

        # 3. Apply edits while preserving scaffold `prot` flags!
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

        # 4. Oscillation Detector (state cycle detection)
        st_tuple = tuple(new_canvas)
        if cfg.enable_oscillation_guard and n_edits > 0 and st_tuple in seen_states:
            oscillation_caught = True
            # Keep current canvas and exit cleanly (prevents infinite ping-pong!)
            if in_polish:
                break
            in_polish = True
            polish_done += 1
            continue
        seen_states.add(st_tuple)
        canvas, prot = new_canvas, new_prot

        # 5. Adaptive Early-Exit into Surgical Polish (converges in 8-12 steps instead of fixed 24!)
        if not in_polish:
            step_idx += 1
            max_ins_rate = float(lam_ins.max().item()) if lam_ins.numel() > 0 else 0.0
            if step_idx >= cfg.early_exit_min_step and n_edits == 0 and max_ins_rate < cfg.early_exit_lam_ins:
                early_exited = True
                in_polish = True
            elif step_idx >= cfg.early_exit_min_step + 2 and len(ins_map) == 0 and max_ins_rate < cfg.early_exit_lam_ins * 0.8:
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
# 2. Structured Canvas Validators & Targeted Edit-Repair Helpers
# =============================================================================

def validate_json_tool(text: str, required_keys: Sequence[str]) -> Tuple[bool, bool, Optional[Dict[str, Any]], Optional[int]]:
    """Return `(json_valid, schema_valid, parsed_dict, char_err_pos)`."""
    s = text.strip()
    try:
        obj = json.loads(s)
        if not isinstance(obj, dict):
            return True, False, None, 0
        schema_ok = all(k in obj for k in required_keys)
        return True, schema_ok, obj, None
    except json.JSONDecodeError as e:
        return False, False, None, int(getattr(e, "pos", len(s)))


def validate_python_code(text: str) -> Tuple[bool, Optional[int]]:
    """Return `(ast_valid, err_char_offset)`."""
    s = text.strip()
    if not s:
        return False, 0
    try:
        ast.parse(s)
        return True, None
    except SyntaxError as e:
        lines = s.splitlines(keepends=True)
        lineno = max(1, int(getattr(e, "lineno", 1) or 1))
        col = max(0, int(getattr(e, "offset", 0) or 0))
        char_pos = sum(len(lines[i]) for i in range(min(lineno - 1, len(lines)))) + col
        return False, min(char_pos, len(s))


def char_pos_to_token_window(tok_ids: List[int], char_pos: int, tokenizer, radius: int = 3) -> Tuple[int, int]:
    """Map a character offset from `JSONDecodeError`/`SyntaxError` to a token index window `[lo, hi]`."""
    if not tok_ids:
        return (0, 0)
    acc = 0
    target_idx = len(tok_ids) - 1
    for i, tid in enumerate(tok_ids):
        piece = tokenizer.decode([int(tid)], skip_special_tokens=False)
        acc += len(piece)
        if acc >= char_pos:
            target_idx = i
            break
    return (max(0, target_idx - radius), min(len(tok_ids) - 1, target_idx + radius))


def encode_scaffold_with_locks(scaffold_parts: Sequence[str], tokenizer) -> Tuple[List[int], Set[int]]:
    """Encode a list of fixed skeleton segments into `(init_tokens, protected_positions)`.

    Each segment in `scaffold_parts` is locked against DEL/SUB; Edit Flows inserts slot values
    directly into the gaps *between* segments!
    """
    toks: List[int] = []
    prot: Set[int] = set()
    for part in scaffold_parts:
        ids = tokenizer.encode(part, add_special_tokens=False)
        for tid in ids:
            prot.add(len(toks))
            toks.append(int(tid))
    return toks, prot


# =============================================================================
# 3. Surgical Typo & Syntax-Corruption Augmentations (for Training & Exp 10D)
# =============================================================================

def inject_surgical_typo_tokens(
    tok_ids: List[int], tokenizer, rng: random.Random, vocab_size: int
) -> List[int]:
    """Create realistic PoC 8.5/9-style 1-2 token technical typos (drop/dup/swap inside tokens)."""
    n = len(tok_ids)
    if n < 4:
        return list(tok_ids)
    out = list(tok_ids)
    n_ops = rng.choice([1, 1, 2])
    for _ in range(n_ops):
        if len(out) < 3:
            break
        op = rng.choice(["drop", "dup", "swap", "sub"])
        # Prefer interior fragile/technical positions
        frag_idx = [i for i in range(1, len(out) - 1) if _is_fragile_tech_token(out[i], tokenizer)]
        idx = rng.choice(frag_idx) if frag_idx else rng.randint(0, len(out) - 1)
        if op == "drop":
            out.pop(idx)
        elif op == "dup":
            out.insert(idx, out[idx])
        elif op == "swap" and idx + 1 < len(out):
            out[idx], out[idx + 1] = out[idx + 1], out[idx]
        else:
            # Replace with another token from the same sequence (realistic confusion!)
            out[idx] = rng.choice(out)
    return out


def corrupt_json_text(clean_json: str, rng: random.Random) -> Tuple[str, str]:
    """Inject one realistic JSON syntax error -> `(broken_text, error_type)`."""
    kind = rng.choice(["missing_rbrace", "trailing_comma", "missing_quote", "missing_colon"])
    if kind == "missing_rbrace" and clean_json.endswith("}"):
        return clean_json[:-1], kind
    if kind == "trailing_comma" and clean_json.endswith("}"):
        return clean_json[:-1] + ",}", kind
    if kind == "missing_quote":
        # Remove the last closing quote before a comma or brace
        m = list(re.finditer(r'"(?=[,}])', clean_json))
        if m:
            pos = m[-1].start()
            return clean_json[:pos] + clean_json[pos + 1:], kind
    if kind == "missing_colon":
        m = list(re.finditer(r'": ', clean_json))
        if m:
            pos = m[-1].start() + 1
            return clean_json[:pos] + clean_json[pos + 1:], kind
    return clean_json[:-1], "missing_rbrace"


def corrupt_python_text(clean_code: str, rng: random.Random) -> Tuple[str, str]:
    """Inject one realistic Python SyntaxError -> `(broken_code, error_type)`."""
    kind = rng.choice(["missing_colon", "missing_rparen", "missing_rbrace"])
    if kind == "missing_colon" and "):" in clean_code:
        return clean_code.replace("):", ")", 1), kind
    if kind == "missing_rparen" and ")" in clean_code:
        idx = clean_code.rfind(")")
        return clean_code[:idx] + clean_code[idx + 1:], kind
    if kind == "missing_rbrace" and "}" in clean_code:
        idx = clean_code.rfind("}")
        return clean_code[:idx] + clean_code[idx + 1:], kind
    return clean_code.replace("):", ")", 1), "missing_colon"


def corrupt_tech_string_realistic(clean_text: str, kw_list: Sequence[str], rng: random.Random) -> str:
    """Create realistic 1-char typos inside technical values (`nordic_beaon`, `94555`, `Webocket`, `8189`)."""
    txt = clean_text
    for kw in kw_list:
        if kw not in txt or len(kw) < 4:
            continue
        pos = txt.index(kw)
        op = rng.choice(["drop_char", "dup_char", "swap_chars"])
        mid = max(1, min(len(kw) - 2, len(kw) // 2))
        if op == "drop_char":
            bad = kw[:mid] + kw[mid + 1:]
        elif op == "dup_char":
            bad = kw[:mid] + kw[mid] + kw[mid:]
        else:
            bad = kw[:mid] + kw[mid + 1] + kw[mid] + kw[mid + 2:]
        txt = txt[:pos] + bad + txt[pos + len(kw):]
        break
    return txt


# =============================================================================
# 4. Strictly Disjoint Entity Dataset Builder (Tech + JSON Tool + Python Code)
# =============================================================================

@dataclass
class PoC10Case:
    case_id: str
    task_type: str  # "tech_single" | "tech_multi" | "tech_cli" | "json_tool" | "python_code"
    lang: str
    prompt: str
    clm_chunks: List[str]
    target_text: str
    keywords: List[str]
    # Structured fields (for JSON/Code)
    scaffold_parts: Optional[List[str]] = None
    expected_json: Optional[Dict[str, Any]] = None
    required_keys: Optional[List[str]] = None


def _entity_profile(entity: str, rng: random.Random) -> Dict[str, Any]:
    port = rng.choice([7041, 7182, 7420, 7891, 8114, 8347, 8443, 8620, 8819, 9042, 9173, 9455])
    proto = rng.choice(["gRPC+mTLS", "HTTP/3-QUIC", "AMQP-TLS", "WebSocket-WSS", "JSON-RPC-TLS"])
    cfg_dir = rng.choice(["/etc/ops", "/opt/svc", "/srv/cfg", "/etc/net"])
    cfg_ext = rng.choice(["yaml", "toml", "conf", "json"])
    cfg = f"{cfg_dir}/{entity.replace('-', '_')}_v{rng.choice([1, 2])}.{cfg_ext}"
    action = rng.choice(["reload-pool", "drain-restart", "flush-wal", "rotate-cert", "verify-mesh"])
    grace = rng.choice([15, 25, 30, 45, 60])
    cmd = f"svcctl {action} --unit {entity} --grace {grace}s"
    dry_run = rng.choice([True, False])
    timeout_ms = rng.choice([250, 500, 750, 1200, 1500])
    return {
        "entity": entity, "port": port, "proto": proto, "cfg": cfg,
        "action": action, "grace": grace, "cmd": cmd, "dry_run": dry_run, "timeout_ms": timeout_ms,
    }


def _make_tech_case(cid: str, task_type: str, entity: str, lang: str, rng: random.Random) -> PoC10Case:
    p = _entity_profile(entity, rng)
    c_net = f"[CLM|net]: {entity} listens on port {p['port']} using {p['proto']}."
    c_cfg = f"[CLM|cfg]: Main config for {entity} is {p['cfg']}."
    c_cmd = f"[CLM|cmd]: Recovery command for {entity} is `{p['cmd']}`."

    if task_type == "tech_single":
        if lang == "ru":
            pr = f"Укажи точный путь к конфигу службы {entity}."
            ans = f"Основной конфиг службы {entity} находится по пути {p['cfg']}."
        elif lang == "cs":
            pr = f"Uveď přesnou cestu ke konfiguraci služby {entity}."
            ans = f"Hlavní konfigurační soubor služby {entity} je {p['cfg']}."
        else:
            pr = f"Give the exact config path for service {entity}."
            ans = f"The main config file for {entity} is {p['cfg']}."
        return PoC10Case(cid, task_type, lang, pr, [c_net, c_cfg], ans, [p["cfg"]])

    if task_type == "tech_multi":
        if lang == "ru":
            pr = f"Назови порт, протокол и файл конфигурации службы {entity}."
            ans = f"Служба {entity} работает на порту {p['port']} ({p['proto']}), конфиг: {p['cfg']}."
        elif lang == "cs":
            pr = f"Uveď port, protokol a konfigurační soubor služby {entity}."
            ans = f"Služba {entity} běží na portu {p['port']} ({p['proto']}), konfigurace: {p['cfg']}."
        else:
            pr = f"State the port, protocol, and config file for service {entity}."
            ans = f"Service {entity} runs on port {p['port']} ({p['proto']}), config: {p['cfg']}."
        return PoC10Case(cid, task_type, lang, pr, [c_cfg, c_net], ans, [str(p["port"]), p["proto"], p["cfg"]])

    # tech_cli
    if lang == "ru":
        pr = f"Какой командой безопасно перезапустить {entity}?"
        ans = f"Выполни команду `{p['cmd']}` для службы {entity}."
    elif lang == "cs":
        pr = f"Jakým příkazem bezpečně obnovit službu {entity}?"
        ans = f"Spusť příkaz `{p['cmd']}` pro službu {entity}."
    else:
        pr = f"Which CLI command safely recovers {entity}?"
        ans = f"Run `{p['cmd']}` to recover {entity}."
    return PoC10Case(cid, task_type, lang, pr, [c_net, c_cmd], ans, [p["cmd"]])


def _make_json_tool_case(cid: str, entity: str, lang: str, schema_id: int, rng: random.Random) -> PoC10Case:
    p = _entity_profile(entity, rng)
    c_net = f"[CLM|net]: {entity} listens on port {p['port']} using {p['proto']} (timeout_ms={p['timeout_ms']})."
    c_cfg = f"[CLM|cfg]: Main config for {entity} is {p['cfg']} (dry_run={str(p['dry_run']).lower()})."
    c_cmd = f"[CLM|cmd]: Action for {entity} is {p['action']} with grace {p['grace']}s."

    if schema_id % 2 == 0:
        # Schema A: restart_service
        obj = {
            "tool": "restart_service",
            "service": entity,
            "action": p["action"],
            "grace_sec": p["grace"],
            "dry_run": p["dry_run"],
        }
        req_keys = ["tool", "service", "action", "grace_sec", "dry_run"]
        scaffold = [
            '{"tool": "restart_service", "service": "',
            '", "action": "',
            '", "grace_sec": ',
            ', "dry_run": ',
            '}',
        ]
        if lang == "ru":
            pr = f"Сформируй JSON вызова tool `restart_service` для {entity} с полями service, action, grace_sec, dry_run."
        elif lang == "cs":
            pr = f"Vytvoř JSON volání nástroje `restart_service` pro {entity} s poli service, action, grace_sec, dry_run."
        else:
            pr = f"Emit a JSON `restart_service` tool call for {entity} with service, action, grace_sec, dry_run."
        chunks = [c_cfg, c_cmd]
        kws = [entity, p["action"], str(p["grace"]), str(p["dry_run"]).lower()]
    else:
        # Schema B: inspect_endpoint
        obj = {
            "tool": "inspect_endpoint",
            "service": entity,
            "port": p["port"],
            "protocol": p["proto"],
            "config_path": p["cfg"],
        }
        req_keys = ["tool", "service", "port", "protocol", "config_path"]
        scaffold = [
            '{"tool": "inspect_endpoint", "service": "',
            '", "port": ',
            ', "protocol": "',
            '", "config_path": "',
            '"}',
        ]
        if lang == "ru":
            pr = f"Сформируй JSON вызова tool `inspect_endpoint` для {entity} с полями service, port, protocol, config_path."
        elif lang == "cs":
            pr = f"Vytvoř JSON volání nástroje `inspect_endpoint` pro {entity} s poli service, port, protocol, config_path."
        else:
            pr = f"Emit a JSON `inspect_endpoint` tool call for {entity} with service, port, protocol, config_path."
        chunks = [c_cfg, c_net]
        kws = [entity, str(p["port"]), p["proto"], p["cfg"]]

    target_json = json.dumps(obj, ensure_ascii=False)
    return PoC10Case(
        case_id=cid, task_type="json_tool", lang=lang, prompt=pr, clm_chunks=chunks,
        target_text=target_json, keywords=kws, scaffold_parts=scaffold,
        expected_json=obj, required_keys=req_keys,
    )


def _make_python_code_case(cid: str, entity: str, lang: str, tmpl_id: int, rng: random.Random) -> PoC10Case:
    p = _entity_profile(entity, rng)
    fn_name = entity.replace("-", "_")
    c_net = f"[CLM|net]: {entity} listens on port {p['port']} using {p['proto']} (timeout_ms={p['timeout_ms']})."
    c_cfg = f"[CLM|cfg]: Main config for {entity} is {p['cfg']}."

    if tmpl_id % 2 == 0:
        code = (
            f"def get_{fn_name}_endpoint() -> dict:\n"
            f'    return {{"port": {p["port"]}, "proto": "{p["proto"]}", "timeout_ms": {p["timeout_ms"]}}}'
        )
        scaffold = [
            f"def get_{fn_name}_endpoint() -> dict:\n    return {{\"port\": ",
            ', "proto": "',
            '", "timeout_ms": ',
            "}}",
        ]
        kws = [str(p["port"]), p["proto"], str(p["timeout_ms"])]
        chunks = [c_cfg, c_net]
        if lang == "ru":
            pr = f"Напиши Python-функцию `get_{fn_name}_endpoint()`, возвращающую словарь с port, proto и timeout_ms для {entity}."
        elif lang == "cs":
            pr = f"Napiš Python funkci `get_{fn_name}_endpoint()`, která vrací slovník s port, proto a timeout_ms pro {entity}."
        else:
            pr = f"Write a Python function `get_{fn_name}_endpoint()` returning a dict with port, proto, and timeout_ms for {entity}."
    else:
        code = (
            f"def load_{fn_name}_cfg() -> tuple:\n"
            f'    return ("{p["cfg"]}", {p["port"]})'
        )
        scaffold = [
            f'def load_{fn_name}_cfg() -> tuple:\n    return ("',
            '", ',
            ")",
        ]
        kws = [p["cfg"], str(p["port"])]
        chunks = [c_net, c_cfg]
        if lang == "ru":
            pr = f"Напиши Python-функцию `load_{fn_name}_cfg()`, возвращающую кортеж (config_path, port) для {entity}."
        elif lang == "cs":
            pr = f"Napiš Python funkci `load_{fn_name}_cfg()`, která vrací n-tici (config_path, port) pro {entity}."
        else:
            pr = f"Write a Python function `load_{fn_name}_cfg()` returning a tuple (config_path, port) for {entity}."

    return PoC10Case(
        case_id=cid, task_type="python_code", lang=lang, prompt=pr, clm_chunks=chunks,
        target_text=code, keywords=kws, scaffold_parts=scaffold,
    )


def build_poc10_datasets(smoke: bool = False) -> Tuple[List[PoC10Case], Dict[str, List[PoC10Case]]]:
    rng = random.Random(202610)
    langs = ["ru", "cs", "en"]
    train_entities = [f"{p}-{r}" for p in TRAIN_SERVICE_PREFIXES[:30] for r in TRAIN_SERVICE_ROLES[:6]]  # 180
    rng.shuffle(train_entities)
    eval_entities = list(EVAL_SERVICE_NAMES)  # 100% unseen!
    rng.shuffle(eval_entities)

    n_each_tr = 6 if smoke else 66
    train_cases: List[PoC10Case] = []
    idx = 0
    for i in range(n_each_tr):
        lg = langs[i % 3]
        train_cases.append(_make_tech_case(f"tr_ts_{i}", "tech_single", train_entities[idx % len(train_entities)], lg, rng)); idx += 1
        train_cases.append(_make_tech_case(f"tr_tm_{i}", "tech_multi", train_entities[idx % len(train_entities)], lg, rng)); idx += 1
        train_cases.append(_make_tech_case(f"tr_tc_{i}", "tech_cli", train_entities[idx % len(train_entities)], lg, rng)); idx += 1
        train_cases.append(_make_json_tool_case(f"tr_js_{i}", train_entities[idx % len(train_entities)], lg, i, rng)); idx += 1
        train_cases.append(_make_python_code_case(f"tr_py_{i}", train_entities[idx % len(train_entities)], lg, i, rng)); idx += 1

    n_ev_tech = 3 if smoke else 15
    n_ev_json = 3 if smoke else 18
    n_ev_code = 3 if smoke else 15
    e_ptr = 0
    eval_suites: Dict[str, List[PoC10Case]] = {
        "tech_single": [], "tech_multi": [], "tech_cli": [], "json_tool": [], "python_code": [],
    }
    for i in range(n_ev_tech):
        eval_suites["tech_single"].append(_make_tech_case(f"ev_ts_{i}", "tech_single", eval_entities[e_ptr], langs[i % 3], rng)); e_ptr += 1
    for i in range(n_ev_tech):
        eval_suites["tech_multi"].append(_make_tech_case(f"ev_tm_{i}", "tech_multi", eval_entities[e_ptr], langs[i % 3], rng)); e_ptr += 1
    for i in range(n_ev_tech):
        eval_suites["tech_cli"].append(_make_tech_case(f"ev_tc_{i}", "tech_cli", eval_entities[e_ptr], langs[i % 3], rng)); e_ptr += 1
    for i in range(n_ev_json):
        eval_suites["json_tool"].append(_make_json_tool_case(f"ev_js_{i}", eval_entities[e_ptr], langs[i % 3], i, rng)); e_ptr += 1
    for i in range(n_ev_code):
        eval_suites["python_code"].append(_make_python_code_case(f"ev_py_{i}", eval_entities[e_ptr], langs[i % 3], i, rng)); e_ptr += 1

    print(
        f"[Dataset] Train={len(train_cases)} | Eval unseen: single={len(eval_suites['tech_single'])}, "
        f"multi={len(eval_suites['tech_multi'])}, cli={len(eval_suites['tech_cli'])}, "
        f"json={len(eval_suites['json_tool'])}, python={len(eval_suites['python_code'])}",
        flush=True,
    )
    return train_cases, eval_suites


# =============================================================================
# 5. Training Loop (Edit Flows + Scaffold-Init + Surgical Typo & Syntax Repair!)
# =============================================================================

@dataclass
class EncodedTrainCase:
    case: PoC10Case
    prefix_ids: List[int]
    mem_ids: List[int]
    target_ids: List[int]
    scaffold_ids: Optional[List[int]]


def train_poc10_model(
    model: UnifiedKVSidecarEditFlowModel,
    train_cases: Sequence[PoC10Case],
    tokenizer,
    pad_id: int,
    vocab_size: int,
    device: torch.device,
    steps: int = 3000,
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
    print(f"[Train] Plan E PoC 10: {steps} steps, bsz={batch_size}, trainable={n_train_p/1e6:.2f}M", flush=True)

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
            if ec.scaffold_ids is not None and r < 0.35:
                # Scaffold-to-Target trajectory (`beta=0.0`, parallel multi-slot filling!)
                smp = sample_edit_flow_state(ec.scaffold_ids, x1, rng, tilt_beta=0.0, tilt_prob=0.0)
            elif r < 0.60:
                # Surgical Typo & Syntax-Repair trajectory (`t in [0.50, 0.90]`, `beta=0.0`!)
                if ec.case.task_type == "json_tool" and rng.random() < 0.60:
                    bad_txt, _ = corrupt_json_text(ec.case.target_text, rng)
                    x0 = tokenizer.encode(bad_txt, add_special_tokens=False)[:72]
                elif ec.case.task_type == "python_code" and rng.random() < 0.60:
                    bad_txt, _ = corrupt_python_text(ec.case.target_text, rng)
                    x0 = tokenizer.encode(bad_txt, add_special_tokens=False)[:72]
                elif rng.random() < 0.50:
                    bad_txt = corrupt_tech_string_realistic(ec.case.target_text, ec.case.keywords, rng)
                    x0 = tokenizer.encode(bad_txt, add_special_tokens=False)[:72]
                else:
                    x0 = inject_surgical_typo_tokens(x1, tokenizer, rng, vocab_size)
                smp = sample_edit_flow_state(x0, x1, rng, tilt_beta=0.0, tilt_prob=0.0, t_min=0.45, t_max=0.90)
            elif r < 0.78:
                # General noisy draft (DEL/SUB robustness)
                x0 = synthesize_noisy_canvas(x1, ec.prefix_ids, rng, vocab_size)
                smp = sample_edit_flow_state(x0, x1, rng, tilt_beta=0.0, tilt_prob=0.0)
            else:
                # Clean from-scratch trajectory (left-to-right tilt)
                smp = sample_edit_flow_state([], x1, rng, tilt_beta=0.35, tilt_prob=0.70)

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
# 6. Experiments 10A, 10B, 10C, 10D
# =============================================================================

def _exact_all_kws(pred: str, kws: Sequence[str]) -> bool:
    return all(kw in pred for kw in kws)


def _near_typo_miss(pred: str, kws: Sequence[str]) -> bool:
    """True when strict exact-match failed ONLY because of a 1-2 char typo (close match present)."""
    if _exact_all_kws(pred, kws):
        return False
    # Check if every keyword either matches or has a close token/substring (char overlap >= 0.78)
    for kw in kws:
        if kw in pred:
            continue
        klen = len(kw)
        if klen < 4:
            return False
        best = 0.0
        for start in range(0, max(1, len(pred) - klen + 3)):
            seg = pred[start:start + klen + 2]
            common = sum(1 for ch in kw if ch in seg)
            best = max(best, common / float(klen))
        if best < 0.78:
            return False
    return True


@torch.no_grad()
def run_exp_10a_sampler_ab(
    model: UnifiedKVSidecarEditFlowModel,
    tokenizer,
    eval_suites: Dict[str, List[PoC10Case]],
    pad_id: int,
    device: torch.device,
    smoke: bool = False,
) -> Dict[str, object]:
    """Exp 10A: Controlled Sampler A/B on Identical Weights (`Baseline 24-step` vs `Anti-Collision 8-12 step`)."""
    print("\n[Exp 10A] Controlled Sampler A/B on Identical Weights (Unseen Tech Single / Multi / CLI)...", flush=True)
    cfg_fast = SamplerConfig(
        name="anticollision_fast",
        max_steps=(5 if smoke else 9),
        polish_steps=(1 if smoke else 2),
        max_ins_early=6, max_ins_mid=4, max_ins_late=2,
        polish_t_schedule=(0.72, 0.84),
        base_temperature=0.0,  # Fully deterministic greedy for maximum tech exact-match!
    )
    cfg_hq = SamplerConfig(
        name="anticollision_hq",
        max_steps=(6 if smoke else 11),
        polish_steps=(2 if smoke else 3),
        max_ins_early=5, max_ins_mid=3, max_ins_late=2,
        polish_t_schedule=(0.68, 0.78, 0.88),
        base_temperature=0.0,
    )

    suites = ("tech_single", "tech_multi", "tech_cli")
    samplers = ("baseline_24", "anticollision_fast", "anticollision_hq")
    report: Dict[str, Any] = {s: {"by_suite": {}} for s in samplers}
    sample_diffs: List[Dict[str, Any]] = []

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
                    cfg = cfg_fast if s_name == "anticollision_fast" else cfg_hq
                    res = edit_flow_generate_anticollision(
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
                    sample_diffs.append({
                        "sampler": s_name, "suite": suite_name, "case_id": c.case_id,
                        "steps": st_run, "exact": em, "near_typo": near,
                        "kws": c.keywords, "pred": pred[:140],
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
        print(
            f"  [{s_name:18s}] EM={ov['exact_match']:.3f} (single={report[s_name]['by_suite']['tech_single']['exact_match']:.3f}, "
            f"multi={report[s_name]['by_suite']['tech_multi']['exact_match']:.3f}, cli={report[s_name]['by_suite']['tech_cli']['exact_match']:.3f}) | "
            f"near_typo={ov['near_typo_rate']:.3f} | steps={ov['avg_steps']:5.2f} | ms={ov['avg_ms']:6.1f} | F1={ov['token_f1']:.3f}",
            flush=True,
        )

    report["sample_outputs"] = sample_diffs
    return report


@torch.no_grad()
def run_exp_10b_json_structured_canvas(
    model: UnifiedKVSidecarEditFlowModel,
    tokenizer,
    json_cases: List[PoC10Case],
    pad_id: int,
    device: torch.device,
    smoke: bool = False,
) -> Dict[str, object]:
    """Exp 10B: JSON Tool-Calling (`From-Scratch` vs `From-Scratch + 1-2 Step Repair` vs `Scaffold-Init`)."""
    print("\n[Exp 10B] Structured Canvas for JSON Tool-Calling (From-Scratch vs Repair vs Scaffold-Init)...", flush=True)
    cfg_scratch = SamplerConfig(
        name="json_scratch", max_steps=(5 if smoke else 10), polish_steps=(1 if smoke else 2),
        max_ins_early=6, max_ins_mid=4, max_ins_late=2, base_temperature=0.0,
    )
    cfg_scaffold = SamplerConfig(
        name="json_scaffold", max_steps=(4 if smoke else 7), polish_steps=(1 if smoke else 2),
        max_ins_early=6, max_ins_mid=4, max_ins_late=2, base_temperature=0.0,
        early_exit_min_step=3,
    )
    cfg_repair = SamplerConfig(
        name="json_repair", max_steps=0, polish_steps=2,
        polish_t_schedule=(0.72, 0.84), polish_del_thresh=0.28, polish_sub_thresh=0.28,
        polish_ins_thresh=0.42, base_temperature=0.0,
    )

    modes = ("from_scratch", "from_scratch_plus_repair", "scaffold_canvas")
    out: Dict[str, Any] = {}
    samples: List[Dict[str, Any]] = []

    for mode in modes:
        n_valid = n_schema = n_all_fields = n_repaired = 0
        steps_sum = ms_sum = 0.0

        for ci, c in enumerate(json_cases):
            assert c.expected_json is not None and c.required_keys is not None and c.scaffold_parts is not None
            p_ids = tokenizer.encode(format_prompt_only(c.prompt), add_special_tokens=False)
            m_ids = tokenizer.encode(format_clm_chunks(c.clm_chunks), add_special_tokens=False)
            clm_kv, clm_mask = model.encode_clm_kv_sidecar([m_ids], pad_id, device)

            t0 = time.perf_counter()
            if mode == "scaffold_canvas":
                sc_toks, sc_prot = encode_scaffold_with_locks(c.scaffold_parts, tokenizer)
                res = edit_flow_generate_anticollision(
                    model, tokenizer, p_ids, clm_kv=clm_kv, clm_mask=clm_mask,
                    init_canvas=sc_toks, protected_positions=sc_prot,
                    cfg=cfg_scaffold, t_start=0.25, t_end=0.96, max_canvas_len=72,
                    device=device, seed=300 + ci,
                )
                toks, st_run = res["tokens"], res["steps_run"]
            else:
                res = edit_flow_generate_anticollision(
                    model, tokenizer, p_ids, clm_kv=clm_kv, clm_mask=clm_mask,
                    cfg=cfg_scratch, max_canvas_len=72, device=device, seed=300 + ci,
                )
                toks, st_run = res["tokens"], res["steps_run"]

            pred = tokenizer.decode(toks, skip_special_tokens=True).strip()
            j_ok, sc_ok, parsed, err_pos = validate_json_tool(pred, c.required_keys)

            if (not j_ok) and (mode in ("from_scratch_plus_repair", "scaffold_canvas")):
                win = char_pos_to_token_window(toks, err_pos or len(pred), tokenizer, radius=4)
                rep_res = edit_flow_generate_anticollision(
                    model, tokenizer, p_ids, clm_kv=clm_kv, clm_mask=clm_mask,
                    init_canvas=toks, cfg=cfg_repair, focus_window=win,
                    max_canvas_len=72, device=device, seed=350 + ci,
                )
                toks = rep_res["tokens"]
                st_run += rep_res["steps_run"]
                pred = tokenizer.decode(toks, skip_special_tokens=True).strip()
                j_ok, sc_ok, parsed, _ = validate_json_tool(pred, c.required_keys)
                if j_ok:
                    n_repaired += 1

            ms = (time.perf_counter() - t0) * 1000.0
            all_fields_ok = bool(j_ok and sc_ok and parsed == c.expected_json)

            n_valid += int(j_ok); n_schema += int(sc_ok); n_all_fields += int(all_fields_ok)
            steps_sum += st_run; ms_sum += ms

            if ci < 2:
                samples.append({
                    "mode": mode, "case_id": c.case_id, "valid": j_ok, "exact": all_fields_ok,
                    "steps": st_run, "pred": pred[:160], "gold": c.target_text[:160],
                })

        n = max(len(json_cases), 1)
        out[mode] = {
            "n_cases": len(json_cases),
            "json_valid_rate": round(n_valid / n, 4),
            "schema_valid_rate": round(n_schema / n, 4),
            "all_fields_exact_rate": round(n_all_fields / n, 4),
            "repaired_count": n_repaired,
            "avg_steps": round(steps_sum / n, 2),
            "avg_ms": round(ms_sum / n, 1),
        }
        r = out[mode]
        print(
            f"  [{mode:25s}] valid={r['json_valid_rate']:.3f} | schema={r['schema_valid_rate']:.3f} | "
            f"all_fields_EM={r['all_fields_exact_rate']:.3f} | steps={r['avg_steps']:5.2f} | ms={r['avg_ms']:6.1f}",
            flush=True,
        )
    out["sample_outputs"] = samples
    return out


@torch.no_grad()
def run_exp_10c_python_structured_canvas(
    model: UnifiedKVSidecarEditFlowModel,
    tokenizer,
    code_cases: List[PoC10Case],
    pad_id: int,
    device: torch.device,
    smoke: bool = False,
) -> Dict[str, object]:
    """Exp 10C: Python Code Structured Canvas (`From-Scratch` vs `Scaffold-Init + AST Edit-Repair`)."""
    print("\n[Exp 10C] Structured Canvas for Python Code (From-Scratch vs Scaffold-Init + AST Repair)...", flush=True)
    cfg_scratch = SamplerConfig(
        name="code_scratch", max_steps=(5 if smoke else 10), polish_steps=(1 if smoke else 2),
        max_ins_early=6, max_ins_mid=4, max_ins_late=2, base_temperature=0.0,
    )
    cfg_scaffold = SamplerConfig(
        name="code_scaffold", max_steps=(4 if smoke else 7), polish_steps=(1 if smoke else 2),
        max_ins_early=6, max_ins_mid=4, max_ins_late=2, base_temperature=0.0,
        early_exit_min_step=3,
    )
    cfg_repair = SamplerConfig(
        name="code_repair", max_steps=0, polish_steps=2,
        polish_t_schedule=(0.72, 0.84), polish_del_thresh=0.28, polish_sub_thresh=0.28,
        polish_ins_thresh=0.42, base_temperature=0.0,
    )

    out: Dict[str, Any] = {}
    samples: List[Dict[str, Any]] = []
    for mode in ("from_scratch", "scaffold_canvas"):
        n_ast = n_kw = 0
        steps_sum = ms_sum = 0.0
        for ci, c in enumerate(code_cases):
            assert c.scaffold_parts is not None
            p_ids = tokenizer.encode(format_prompt_only(c.prompt), add_special_tokens=False)
            m_ids = tokenizer.encode(format_clm_chunks(c.clm_chunks), add_special_tokens=False)
            clm_kv, clm_mask = model.encode_clm_kv_sidecar([m_ids], pad_id, device)

            t0 = time.perf_counter()
            if mode == "scaffold_canvas":
                sc_toks, sc_prot = encode_scaffold_with_locks(c.scaffold_parts, tokenizer)
                res = edit_flow_generate_anticollision(
                    model, tokenizer, p_ids, clm_kv=clm_kv, clm_mask=clm_mask,
                    init_canvas=sc_toks, protected_positions=sc_prot,
                    cfg=cfg_scaffold, t_start=0.25, t_end=0.96, max_canvas_len=72,
                    device=device, seed=400 + ci,
                )
            else:
                res = edit_flow_generate_anticollision(
                    model, tokenizer, p_ids, clm_kv=clm_kv, clm_mask=clm_mask,
                    cfg=cfg_scratch, max_canvas_len=72, device=device, seed=400 + ci,
                )
            toks, st_run = res["tokens"], res["steps_run"]
            pred = tokenizer.decode(toks, skip_special_tokens=True).strip()
            ast_ok, err_pos = validate_python_code(pred)
            if not ast_ok:
                win = char_pos_to_token_window(toks, err_pos or len(pred), tokenizer, radius=4)
                rep = edit_flow_generate_anticollision(
                    model, tokenizer, p_ids, clm_kv=clm_kv, clm_mask=clm_mask,
                    init_canvas=toks, cfg=cfg_repair, focus_window=win,
                    max_canvas_len=72, device=device, seed=450 + ci,
                )
                toks = rep["tokens"]
                st_run += rep["steps_run"]
                pred = tokenizer.decode(toks, skip_special_tokens=True).strip()
                ast_ok, _ = validate_python_code(pred)
            ms = (time.perf_counter() - t0) * 1000.0
            kw_ok = bool(ast_ok and _exact_all_kws(pred, c.keywords))

            n_ast += int(ast_ok); n_kw += int(kw_ok)
            steps_sum += st_run; ms_sum += ms
            if ci < 2:
                samples.append({
                    "mode": mode, "case_id": c.case_id, "ast_ok": ast_ok, "kw_ok": kw_ok,
                    "steps": st_run, "pred": pred,
                })

        n = max(len(code_cases), 1)
        out[mode] = {
            "n_cases": len(code_cases),
            "ast_valid_rate": round(n_ast / n, 4),
            "ast_and_values_exact_rate": round(n_kw / n, 4),
            "avg_steps": round(steps_sum / n, 2),
            "avg_ms": round(ms_sum / n, 1),
        }
        r = out[mode]
        print(
            f"  [{mode:18s}] ast_valid={r['ast_valid_rate']:.3f} | ast+values_EM={r['ast_and_values_exact_rate']:.3f} | "
            f"steps={r['avg_steps']:5.2f} | ms={r['avg_ms']:6.1f}",
            flush=True,
        )
    out["sample_outputs"] = samples
    return out


@torch.no_grad()
def run_exp_10d_targeted_repair_stress(
    model: UnifiedKVSidecarEditFlowModel,
    tokenizer,
    eval_suites: Dict[str, List[PoC10Case]],
    pad_id: int,
    device: torch.device,
    smoke: bool = False,
) -> Dict[str, object]:
    """Exp 10D: 1-2 Step Edit-Repair Stress-Test on Broken JSON, Broken Python, and 1-Char Tech Typos."""
    print("\n[Exp 10D] Targeted 1-2 Step Edit-Repair Stress-Test (Broken JSON / Python / 1-Char Tech Typos)...", flush=True)
    rng = random.Random(777)

    def _run_repair_steps(
        p_ids: List[int], m_ids: List[int], broken_ids: List[int],
        check_fn, focus_fn, max_k: int = 4
    ) -> Tuple[int, str, float]:
        """Run up to `max_k` single surgical polish steps, stopping immediately once `check_fn` succeeds."""
        clm_kv, clm_mask = model.encode_clm_kv_sidecar([m_ids], pad_id, device)
        cur = list(broken_ids)
        t_sched = [0.70, 0.78, 0.84, 0.90]
        t0 = time.perf_counter()
        for step_k in range(1, max_k + 1):
            cur_txt = tokenizer.decode(cur, skip_special_tokens=True).strip()
            win = focus_fn(cur, cur_txt)
            cfg_1 = SamplerConfig(
                name=f"rep_{step_k}", max_steps=0, polish_steps=1,
                polish_t_schedule=(t_sched[step_k - 1],),
                polish_del_thresh=0.25, polish_sub_thresh=0.25, polish_ins_thresh=0.38,
                base_temperature=0.0,
            )
            res = edit_flow_generate_anticollision(
                model, tokenizer, p_ids, clm_kv=clm_kv, clm_mask=clm_mask,
                init_canvas=cur, cfg=cfg_1, focus_window=win,
                max_canvas_len=72, device=device, seed=900 + step_k,
            )
            cur = res["tokens"]
            txt = tokenizer.decode(cur, skip_special_tokens=True).strip()
            if check_fn(txt):
                return step_k, txt, (time.perf_counter() - t0) * 1000.0
        return 0, tokenizer.decode(cur, skip_special_tokens=True).strip(), (time.perf_counter() - t0) * 1000.0

    report: Dict[str, Any] = {}
    sample_repairs: List[Dict[str, Any]] = []

    # 1. Broken JSON repair
    j_cases = eval_suites["json_tool"]
    r1 = r2 = r4 = 0
    ms_list: List[float] = []
    for ci, c in enumerate(j_cases):
        assert c.required_keys is not None
        bad_txt, err_kind = corrupt_json_text(c.target_text, rng)
        p_ids = tokenizer.encode(format_prompt_only(c.prompt), add_special_tokens=False)
        m_ids = tokenizer.encode(format_clm_chunks(c.clm_chunks), add_special_tokens=False)
        b_ids = tokenizer.encode(bad_txt, add_special_tokens=False)

        def _chk_j(t: str) -> bool:
            ok, sc_ok, _, _ = validate_json_tool(t, c.required_keys)
            return ok and sc_ok

        def _foc_j(ids: List[int], t: str):
            _, _, _, epos = validate_json_tool(t, c.required_keys)
            return char_pos_to_token_window(ids, epos or len(t), tokenizer, radius=4)

        k_ok, fixed_txt, ms = _run_repair_steps(p_ids, m_ids, b_ids, _chk_j, _foc_j, max_k=4)
        ms_list.append(ms)
        if k_ok == 1:
            r1 += 1; r2 += 1; r4 += 1
        elif k_ok == 2:
            r2 += 1; r4 += 1
        elif k_ok in (3, 4):
            r4 += 1
        if ci < 3:
            sample_repairs.append({"type": f"json:{err_kind}", "fixed_at_step": k_ok, "broken": bad_txt, "fixed": fixed_txt})

    nj = max(len(j_cases), 1)
    report["broken_json"] = {
        "n_cases": len(j_cases),
        "repair_at_1_step": round(r1 / nj, 4),
        "repair_at_2_steps": round(r2 / nj, 4),
        "repair_at_4_steps": round(r4 / nj, 4),
        "avg_ms": round(sum(ms_list) / max(len(ms_list), 1), 1),
    }

    # 2. Broken Python repair
    py_cases = eval_suites["python_code"]
    r1 = r2 = r4 = 0
    ms_list = []
    for ci, c in enumerate(py_cases):
        bad_txt, err_kind = corrupt_python_text(c.target_text, rng)
        p_ids = tokenizer.encode(format_prompt_only(c.prompt), add_special_tokens=False)
        m_ids = tokenizer.encode(format_clm_chunks(c.clm_chunks), add_special_tokens=False)
        b_ids = tokenizer.encode(bad_txt, add_special_tokens=False)

        def _chk_p(t: str) -> bool:
            ok, _ = validate_python_code(t)
            return ok

        def _foc_p(ids: List[int], t: str):
            _, epos = validate_python_code(t)
            return char_pos_to_token_window(ids, epos or len(t), tokenizer, radius=4)

        k_ok, fixed_txt, ms = _run_repair_steps(p_ids, m_ids, b_ids, _chk_p, _foc_p, max_k=4)
        ms_list.append(ms)
        if k_ok == 1:
            r1 += 1; r2 += 1; r4 += 1
        elif k_ok == 2:
            r2 += 1; r4 += 1
        elif k_ok in (3, 4):
            r4 += 1
        if ci < 2:
            sample_repairs.append({"type": f"python:{err_kind}", "fixed_at_step": k_ok, "broken": bad_txt, "fixed": fixed_txt})

    np_c = max(len(py_cases), 1)
    report["broken_python"] = {
        "n_cases": len(py_cases),
        "repair_at_1_step": round(r1 / np_c, 4),
        "repair_at_2_steps": round(r2 / np_c, 4),
        "repair_at_4_steps": round(r4 / np_c, 4),
        "avg_ms": round(sum(ms_list) / max(len(ms_list), 1), 1),
    }

    # 3. 1-Char Realistic Technical Typo Repair (paths/ports/protocols like PoC 8.5/9!)
    t_cases = eval_suites["tech_single"] + eval_suites["tech_multi"][:len(eval_suites["tech_single"])]
    r1 = r2 = r4 = 0
    ms_list = []
    for ci, c in enumerate(t_cases):
        bad_txt = corrupt_tech_string_realistic(c.target_text, c.keywords, rng)
        p_ids = tokenizer.encode(format_prompt_only(c.prompt), add_special_tokens=False)
        m_ids = tokenizer.encode(format_clm_chunks(c.clm_chunks), add_special_tokens=False)
        b_ids = tokenizer.encode(bad_txt, add_special_tokens=False)

        k_ok, fixed_txt, ms = _run_repair_steps(
            p_ids, m_ids, b_ids,
            check_fn=lambda t, kws=c.keywords: _exact_all_kws(t, kws),
            focus_fn=lambda ids, t: None,  # No oracle error location! Model must self-locate the typo!
            max_k=4,
        )
        ms_list.append(ms)
        if k_ok == 1:
            r1 += 1; r2 += 1; r4 += 1
        elif k_ok == 2:
            r2 += 1; r4 += 1
        elif k_ok in (3, 4):
            r4 += 1
        if ci < 3:
            sample_repairs.append({"type": "tech_typo", "fixed_at_step": k_ok, "broken": bad_txt, "fixed": fixed_txt})

    nt = max(len(t_cases), 1)
    report["tech_1char_typo"] = {
        "n_cases": len(t_cases),
        "repair_at_1_step": round(r1 / nt, 4),
        "repair_at_2_steps": round(r2 / nt, 4),
        "repair_at_4_steps": round(r4 / nt, 4),
        "avg_ms": round(sum(ms_list) / max(len(ms_list), 1), 1),
    }

    for k in ("broken_json", "broken_python", "tech_1char_typo"):
        rk = report[k]
        print(
            f"  [{k:15s}] @1step={rk['repair_at_1_step']:.3f} | @2steps={rk['repair_at_2_steps']:.3f} | "
            f"@4steps={rk['repair_at_4_steps']:.3f} | avg_ms={rk['avg_ms']:5.1f}",
            flush=True,
        )
    report["sample_repairs"] = sample_repairs
    return report


# =============================================================================
# 7. Main Entry Point
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="Plan E PoC 10 (§7.4): Anti-Collision Sampler + Structured Canvas")
    parser.add_argument("--smoke", action="store_true", help="Fast CPU smoke test")
    parser.add_argument("--model-id", "--model", dest="model", type=str, default="Qwen/Qwen3-0.6B")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--lora-r", type=int, default=48)
    parser.add_argument("--split-layer", type=int, default=12)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--top-mlp-keep", type=float, default=0.67)
    parser.add_argument("--out-json", "--out", dest="out", type=str, default="exp_plan_e_poc10_results.json")
    args = parser.parse_args()

    t_start_all = time.time()
    device = torch.device("cuda" if (torch.cuda.is_available() and not args.smoke) else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda") else torch.float32
    print(f"=== Plan E PoC 10 (§7.4 Sampler + Structured Canvas) | device={device} | dtype={dtype} | smoke={args.smoke} ===", flush=True)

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
            + [f'{{"tool": "restart_service", "inspect_endpoint": true, "dry_run": false}} def get_endpoint() -> dict: return ()']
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
    train_stats = train_poc10_model(
        model, train_cases, tokenizer, pad_id=pad_id, vocab_size=vocab_size,
        device=device, steps=train_steps, batch_size=train_bsz, lr=args.lr,
    )

    exp_10a = run_exp_10a_sampler_ab(model, tokenizer, eval_suites, pad_id=pad_id, device=device, smoke=args.smoke)
    exp_10b = run_exp_10b_json_structured_canvas(model, tokenizer, eval_suites["json_tool"], pad_id=pad_id, device=device, smoke=args.smoke)
    exp_10c = run_exp_10c_python_structured_canvas(model, tokenizer, eval_suites["python_code"], pad_id=pad_id, device=device, smoke=args.smoke)
    exp_10d = run_exp_10d_targeted_repair_stress(model, tokenizer, eval_suites, pad_id=pad_id, device=device, smoke=args.smoke)

    report = {
        "config": {
            "model": args.model, "smoke": args.smoke, "device": str(device), "dtype": str(dtype),
            "steps": train_steps, "batch_size": train_bsz, "lora_r": args.lora_r,
            "top_mlp_keep": args.top_mlp_keep,
        },
        "compression": {"bpe": bpe_stats, "mlp": mlp_stats},
        "train": train_stats,
        "exp_10a_sampler_ab": exp_10a,
        "exp_10b_json_canvas": exp_10b,
        "exp_10c_python_canvas": exp_10c,
        "exp_10d_targeted_repair": exp_10d,
        "total_elapsed_sec": round(time.time() - t_start_all, 1),
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== PoC 10 COMPLETE in {report['total_elapsed_sec']}s -> saved to {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
