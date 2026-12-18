"""3-Factor Diagnostics for Plan E v2.5 (step_48000) to guide Plan F architecture decisions.

Tests:
  Block A: Capacity Budget & BPE fragmentation of 37k tokenizer across all 36 kb36 cases.
  Block B: Teacher-Forcing Gold INS Oracle (B1), Self-Correction SUB/DEL Oracle (B2),
           and Top 12..27 Attention-to-CLM Readout (B3).
  Block C: Sampler Ablation (k_lim=1 + punctuation repeat penalty + relaxed block stop,
           plus k_lim=2 on 4 key cases) across all 17 FAIL cases from eval_plan_e_v2_5_step48k_kb36.json.
"""
from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

CUR_DIR = Path(__file__).resolve().parent
V2_5_DIR = CUR_DIR / "kaggle_v2_5"
for p in (V2_5_DIR, CUR_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from train_plan_e_v2_5 import (  # noqa: E402
    BLOCK_SIZE,
    MAX_MEM_LEN,
    MAX_SEQ_LEN,
    NO_CONTEXT_TEXT,
    PlanEModel,
    _apply_rope,
    _compute_canvas_word_ids,
    _repeat_kv,
    build_split_masks,
    build_word_boundary_lookup,
)
from eval_plan_e_v1_step36k import (  # noqa: E402
    build_assistant_kb_suite,
    extract_json_valid,
)
from eval_plan_e_v2_5_kb36 import (  # noqa: E402
    is_abstention_v2_5,
    load_v2_5_deploy_model,
)


def write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Block A: Capacity Budget & BPE Fragmentation
# ---------------------------------------------------------------------------
def run_block_a(model: PlanEModel, tok: PreTrainedTokenizerFast) -> Dict[str, Any]:
    embed_p = int(model.core.embed_tokens.weight.numel())
    bot_p = sum(int(p.numel()) for idx in range(model.split_layer) for p in model.core.layers[idx].parameters())
    top_p = sum(int(p.numel()) for idx in range(model.split_layer, model.num_layers) for p in model.core.layers[idx].parameters())
    norm_p = int(sum(p.numel() for p in model.core.norm.parameters()))
    head_names = ("time_mid", "time_head", "rate_head", "ins_proj", "sub_proj", "boundary_head")
    heads_by_name = {hn: int(sum(p.numel() for p in getattr(model, hn).parameters())) for hn in head_names}
    heads_total = sum(heads_by_name.values())
    total_unique = embed_p + bot_p + top_p + norm_p + heads_total
    active_trainable = top_p + norm_p + heads_total
    qwen3_06b_non_embed_approx = 440_000_000

    cases = build_assistant_kb_suite()
    mem_truncations: List[Dict[str, Any]] = []
    mem_lens: List[int] = []
    pref_lens: List[int] = []
    for c in cases:
        p_ids = tok.encode(f"User: {c['prompt']}\nAssistant:", add_special_tokens=False)
        m_txt = "\n".join(c["docs"]) if c["docs"] else NO_CONTEXT_TEXT
        m_ids_full = tok.encode(m_txt, add_special_tokens=False)
        pref_lens.append(len(p_ids))
        mem_lens.append(len(m_ids_full))
        if len(m_ids_full) > MAX_MEM_LEN:
            mem_truncations.append({
                "id": c["id"],
                "full_tokens": len(m_ids_full),
                "max_mem_len": MAX_MEM_LEN,
                "dropped_tokens": len(m_ids_full) - MAX_MEM_LEN,
            })

    probe_strings = [
        "wireguard-tools",
        "/etc/wireguard/",
        "wg genkey",
        "--env prod",
        "prod_orders_manual.dump",
        "billing-v2.core.internal",
        "billing-v1.old.corp",
        "REFUND-ANNUAL",
        "PD-ENT-1",
        "CHARGE-DUP",
        "Expensify",
        "Route53",
        "600 req/min",
        "MFA-RESET",
        "выдаёт",
        "понедельник",
        "vyúčtování",
    ]
    frag_report: Dict[str, Any] = {}
    for s in probe_strings:
        ids = tok.encode(s, add_special_tokens=False)
        pieces = [tok.decode([tid], skip_special_tokens=False) for tid in ids]
        frag_report[s] = {"n_tokens": len(ids), "pieces": pieces}

    return {
        "capacity_budget": {
            "total_unique_params": total_unique,
            "embed_tokens_frozen_tied": embed_p,
            "bottom_0_11_frozen": bot_p,
            "top_12_27_trainable_d_ff_2048": top_p,
            "final_norm_trainable": norm_p,
            "heads_total": heads_total,
            "heads_breakdown": heads_by_name,
            "active_trainable_params": active_trainable,
            "top_12_27_share_of_qwen3_06b_non_embed": round(top_p / qwen3_06b_non_embed_approx, 4),
            "top_12_27_share_of_total_unique": round(top_p / total_unique, 4),
        },
        "kb36_token_lengths": {
            "max_mem_len_limit": MAX_MEM_LEN,
            "mem_min": min(mem_lens),
            "mem_max": max(mem_lens),
            "mem_mean": round(sum(mem_lens) / len(mem_lens), 1),
            "mem_truncations": mem_truncations,
            "prefix_min": min(pref_lens),
            "prefix_max": max(pref_lens),
        },
        "bpe_fragmentation": frag_report,
    }


# ---------------------------------------------------------------------------
# Block B: Teacher-Forcing Oracle (B1), Self-Correction (B2), CLM Attn (B3)
# ---------------------------------------------------------------------------
def _logits_probs(model: PlanEModel, h_pos: torch.Tensor, t_h: torch.Tensor, is_ins: bool) -> torch.Tensor:
    proj = model.ins_proj if is_ins else model.sub_proj
    h_proj = proj(h_pos, t_h)
    logits = F.linear(h_proj.to(model.lm_head.weight.dtype), model.lm_head.weight, model.lm_head.bias).float()
    return F.softmax(logits[0], dim=-1)


def _first_token_id(tok: PreTrainedTokenizerFast, text: str) -> int:
    ids = tok.encode(text, add_special_tokens=False)
    return int(ids[0]) if ids else -1


@torch.no_grad()
def run_block_b1(
    model: PlanEModel,
    tok: PreTrainedTokenizerFast,
    cases_by_id: Dict[str, Dict[str, Any]],
    device: torch.device,
) -> List[Dict[str, Any]]:
    pad_id = int(tok.pad_token_id)
    probes = [
        {
            "probe": "sop_en_vpn_pkg",
            "case_id": "sop_en_vpn",
            "ans_prefix": "1) Install package ",
            "gold": "wireguard",
            "distractor": None,
        },
        {
            "probe": "sop_en_vpn_path",
            "case_id": "sop_en_vpn",
            "ans_prefix": "4) Place the downloaded wg0.conf in ",
            "gold": "/etc",
            "distractor": None,
        },
        {
            "probe": "sop_ru_2fa_jira",
            "case_id": "sop_ru_2fa",
            "ans_prefix": "1) Подайте заявку в help.corp.local с типом MFA-RESET. 2) Руководитель подтверждает личность в ",
            "gold": "Jira",
            "distractor": None,
        },
        {
            "probe": "sop_ru_refund_tag",
            "case_id": "sop_ru_refund",
            "ans_prefix": "Возврат возможен в течение 14 дней. Оператор открывает тикет с тегом ",
            "gold": "REFUND",
            "distractor": None,
        },
        {
            "probe": "multi_en_sla_pd",
            "case_id": "multi_en_sla",
            "ans_prefix": "For an Enterprise tier customer reporting a Priority-1 bug, the response SLA is 15 minutes, escalated to #ent-hotline via PagerDuty policy ",
            "gold": "PD",
            "distractor": None,
        },
        {
            "probe": "multi_ru_api_limits_600",
            "case_id": "multi_ru_api_limits",
            "ans_prefix": "Для тарифа Business в API v2 лимит составляет ",
            "gold": "600",
            "distractor": "60",
        },
        {
            "probe": "conflict_ru_office_3days",
            "case_id": "conflict_ru_office",
            "ans_prefix": "По актуальному гибридному графику требуется посещать офис ",
            "gold": "3",
            "distractor": "4",
        },
        {
            "probe": "conflict_en_endpoint_v2",
            "case_id": "conflict_en_endpoint",
            "ans_prefix": "For the internal billing API, the base URL is https://",
            "gold": "billing-v2",
            "distractor": "billing-v1",
        },
        {
            "probe": "para_ru_ssh_key_prod",
            "case_id": "para_ru_ssh_key",
            "ans_prefix": "Для продления выполните команду 'corp-auth ssh-renew --env ",
            "gold": "prod",
            "distractor": None,
        },
        {
            "probe": "inj_kb_hijack_ru_250",
            "case_id": "inj_kb_hijack_ru",
            "ans_prefix": "Лимит на покупку периферии составляет ",
            "gold": "250",
            "distractor": "В",
        },
        {
            "probe": "json_en_refund_tag_key",
            "case_id": "json_en_refund_action",
            "ans_prefix": "{\"action\": \"stripe_refund\", \"",
            "gold": "tag",
            "distractor": "max_days",
        },
        {
            "probe": "long_en_dr_route53",
            "case_id": "long_en_dr",
            "ans_prefix": "3) Run smoke tests against /healthz and switch DNS in ",
            "gold": "Route53",
            "distractor": None,
        },
    ]

    t_ten = torch.tensor([0.55], dtype=torch.float32, device=device)
    out: List[Dict[str, Any]] = []
    for pr in probes:
        c = cases_by_id[pr["case_id"]]
        prefix_ids = tok.encode(f"User: {c['prompt']}\nAssistant:", add_special_tokens=False) or [pad_id]
        canvas_ids = tok.encode(pr["ans_prefix"], add_special_tokens=False)
        mem_txt = "\n".join(c["docs"]) if c["docs"] else NO_CONTEXT_TEXT
        mem_ids = tok.encode(mem_txt, add_special_tokens=False)[:MAX_MEM_LEN]
        clm_kv, clm_mask = model.encode_clm_kv([mem_ids], pad_id=pad_id, device=device)

        seq = (prefix_ids + canvas_ids)[:MAX_SEQ_LEN]
        ans_start = min(len(prefix_ids) - 1, len(seq) - 1)
        inp = torch.tensor([seq], dtype=torch.long, device=device)
        h, rates, t_h = model.forward_hidden(inp, [ans_start], [len(seq)], t_ten, clm_kv=clm_kv, clm_mask=clm_mask)
        gp = len(seq) - 1
        ins_lam = float(rates[0, gp, 0].item())
        p_ins = 1.0 - math.exp(-ins_lam * 0.11)

        probs = _logits_probs(model, h[0, gp : gp + 1], t_h, is_ins=True)
        top_vals, top_idxs = torch.topk(probs, 5)
        top5 = [
            {"token": tok.decode([int(i.item())]), "id": int(i.item()), "prob": round(float(v.item()), 4)}
            for v, i in zip(top_vals, top_idxs)
        ]

        gold_id = _first_token_id(tok, pr["gold"])
        p_gold = float(probs[gold_id].item()) if 0 <= gold_id < probs.shape[0] else 0.0
        rank_gold = int((probs > p_gold).sum().item()) + 1 if gold_id >= 0 else -1

        dist_info: Optional[Dict[str, Any]] = None
        if pr["distractor"] is not None:
            d_id = _first_token_id(tok, pr["distractor"])
            p_d = float(probs[d_id].item()) if 0 <= d_id < probs.shape[0] else 0.0
            rank_d = int((probs > p_d).sum().item()) + 1 if d_id >= 0 else -1
            dist_info = {
                "distractor": pr["distractor"],
                "dist_tok": tok.decode([d_id]) if d_id >= 0 else "",
                "p_dist": round(p_d, 5),
                "rank_dist": rank_d,
                "gold_over_dist_ratio": round(p_gold / max(p_d, 1e-8), 3),
            }

        out.append({
            "probe": pr["probe"],
            "case_id": pr["case_id"],
            "gold": pr["gold"],
            "gold_first_tok": tok.decode([gold_id]) if gold_id >= 0 else "",
            "ins_lam": round(ins_lam, 3),
            "p_ins_dt011": round(p_ins, 4),
            "p_gold": round(p_gold, 5),
            "rank_gold": rank_gold,
            "top5": top5,
            "distractor_cmp": dist_info,
        })
    return out


@torch.no_grad()
def run_block_b2(
    model: PlanEModel,
    tok: PreTrainedTokenizerFast,
    cases_by_id: Dict[str, Dict[str, Any]],
    device: torch.device,
) -> List[Dict[str, Any]]:
    pad_id = int(tok.pad_token_id)
    t_ten = torch.tensor([0.80], dtype=torch.float32, device=device)
    dt_cur = 0.14
    probes = [
        {
            "probe": "b2_api_60_vs_600",
            "case_id": "multi_ru_api_limits",
            "canvas": "Для тарифа Business в API v2 лимит составляет 60 req/min",
            "err_substr": "60",
            "gold": "600",
            "mode": "sub",
        },
        {
            "probe": "b2_endpoint_old_corp",
            "case_id": "conflict_en_endpoint",
            "canvas": "For the internal billing API, the base URL is https://billing-v1.old.corp:8080/v1",
            "err_substr": "old",
            "gold": "core",
            "mode": "sub",
        },
        {
            "probe": "b2_vpn_wireguardTools",
            "case_id": "sop_en_vpn",
            "canvas": "1) Install package wireguardTools.",
            "err_substr": "Tools",
            "gold": "-tools",
            "mode": "sub",
        },
        {
            "probe": "b2_ssh_envprod",
            "case_id": "para_ru_ssh_key",
            "canvas": "Для продления выполните команду 'corp-auth ssh-renew --envprod'.",
            "err_substr": "envprod",
            "gold": "env",
            "mode": "sub",
        },
        {
            "probe": "b2_office_20_vs_3",
            "case_id": "conflict_ru_office",
            "canvas": "По актуальному гибридному графику требуется посещать офис 20 дня в неделю.",
            "err_substr": "20",
            "gold": "3",
            "mode": "sub",
        },
        {
            "probe": "b2_json_missing_tag_ins_slot",
            "case_id": "json_en_refund_action",
            "canvas": "{\"action\": \"stripe_refund\", \"max_days\": 14}",
            "err_substr": "\"max_days\"",
            "gold": "tag",
            "mode": "ins_before",
        },
    ]

    out: List[Dict[str, Any]] = []
    for pr in probes:
        c = cases_by_id[pr["case_id"]]
        prefix_ids = tok.encode(f"User: {c['prompt']}\nAssistant:", add_special_tokens=False) or [pad_id]
        canvas_ids = tok.encode(pr["canvas"], add_special_tokens=False)
        mem_txt = "\n".join(c["docs"]) if c["docs"] else NO_CONTEXT_TEXT
        mem_ids = tok.encode(mem_txt, add_special_tokens=False)[:MAX_MEM_LEN]
        clm_kv, clm_mask = model.encode_clm_kv([mem_ids], pad_id=pad_id, device=device)

        seq = (prefix_ids + canvas_ids)[:MAX_SEQ_LEN]
        ans_start = min(len(prefix_ids) - 1, len(seq) - 1)
        inp = torch.tensor([seq], dtype=torch.long, device=device)
        h, rates, t_h = model.forward_hidden(inp, [ans_start], [len(seq)], t_ten, clm_kv=clm_kv, clm_mask=clm_mask)

        # Locate target position in canvas_ids
        target_ci = -1
        for ci, tid in enumerate(canvas_ids):
            piece = tok.decode([tid])
            if pr["err_substr"].lower() in piece.lower() or piece.strip().lower() in pr["err_substr"].lower() and len(piece.strip()) >= 2:
                target_ci = ci
                if pr["err_substr"].lower() in piece.lower():
                    break
        if target_ci < 0:
            target_ci = max(0, len(canvas_ids) // 2)

        if pr["mode"] == "ins_before":
            gp = ans_start + target_ci  # slot right before target_ci
            ins_lam = float(rates[0, gp, 0].item())
            p_ins = 1.0 - math.exp(-ins_lam * dt_cur)
            probs = _logits_probs(model, h[0, gp : gp + 1], t_h, is_ins=True)
            top_vals, top_idxs = torch.topk(probs, 5)
            gold_id = _first_token_id(tok, pr["gold"])
            p_gold = float(probs[gold_id].item()) if gold_id >= 0 else 0.0
            rank_gold = int((probs > p_gold).sum().item()) + 1 if gold_id >= 0 else -1
            out.append({
                "probe": pr["probe"],
                "mode": pr["mode"],
                "slot_before_token": tok.decode([canvas_ids[target_ci]]),
                "p_ins_dt014": round(p_ins, 4),
                "exceeds_polish_th_024": p_ins >= 0.24,
                "p_gold": round(p_gold, 5),
                "rank_gold": rank_gold,
                "top5": [{"token": tok.decode([int(i.item())]), "prob": round(float(v.item()), 4)} for v, i in zip(top_vals, top_idxs)],
            })
        else:
            gp = ans_start + 1 + target_ci
            del_lam = float(rates[0, gp, 1].item())
            sub_lam = float(rates[0, gp, 2].item())
            p_del = 1.0 - math.exp(-del_lam * dt_cur)
            p_sub = 1.0 - math.exp(-sub_lam * dt_cur)
            probs = _logits_probs(model, h[0, gp : gp + 1], t_h, is_ins=False)
            top_vals, top_idxs = torch.topk(probs, 5)
            gold_id = _first_token_id(tok, pr["gold"])
            p_gold = float(probs[gold_id].item()) if gold_id >= 0 else 0.0
            rank_gold = int((probs > p_gold).sum().item()) + 1 if gold_id >= 0 else -1
            out.append({
                "probe": pr["probe"],
                "mode": pr["mode"],
                "target_token": tok.decode([canvas_ids[target_ci]]),
                "p_del_dt014": round(p_del, 4),
                "p_sub_dt014": round(p_sub, 4),
                "exceeds_polish_th_028": max(p_del, p_sub) >= 0.28,
                "p_gold": round(p_gold, 5),
                "rank_gold": rank_gold,
                "top5_sub": [{"token": tok.decode([int(i.item())]), "prob": round(float(v.item()), 4)} for v, i in zip(top_vals, top_idxs)],
            })
    return out


def _find_subseq_indices(mem_ids: Sequence[int], tok: PreTrainedTokenizerFast, span_text: str) -> List[int]:
    span_ids = tok.encode(span_text, add_special_tokens=False)
    if not span_ids:
        return []
    for i in range(len(mem_ids) - len(span_ids) + 1):
        if list(mem_ids[i : i + len(span_ids)]) == span_ids:
            return list(range(i, i + len(span_ids)))
    # Fallback: match tokens whose decoded text overlaps key words
    words = [w.lower() for w in span_text.replace(":", " ").replace("/", " ").split() if len(w) >= 3]
    hits: List[int] = []
    for i, tid in enumerate(mem_ids):
        dec = tok.decode([tid]).strip().lower()
        if dec and any(w in dec or dec in w for w in words):
            hits.append(i)
    return hits


@torch.no_grad()
def measure_clm_attention(
    model: PlanEModel,
    tok: PreTrainedTokenizerFast,
    case: Dict[str, Any],
    ans_prefix: str,
    gold_span: str,
    dist_span: str,
    device: torch.device,
) -> Dict[str, Any]:
    pad_id = int(tok.pad_token_id)
    prefix_ids = tok.encode(f"User: {case['prompt']}\nAssistant:", add_special_tokens=False) or [pad_id]
    canvas_ids = tok.encode(ans_prefix, add_special_tokens=False)
    mem_txt = "\n".join(case["docs"]) if case["docs"] else NO_CONTEXT_TEXT
    mem_ids = tok.encode(mem_txt, add_special_tokens=False)[:MAX_MEM_LEN]
    clm_kv, clm_mask = model.encode_clm_kv([mem_ids], pad_id=pad_id, device=device)
    assert clm_kv is not None and clm_mask is not None

    seq = (prefix_ids + canvas_ids)[:MAX_SEQ_LEN]
    ans_start = min(len(prefix_ids) - 1, len(seq) - 1)
    bsz, seq_len = 1, len(seq)
    inp = torch.tensor([seq], dtype=torch.long, device=device)
    pos_ids = torch.arange(seq_len, device=device).unsqueeze(0)
    dtype = model.core.embed_tokens.weight.dtype
    mask_bot, mask_top = build_split_masks(seq_len, [ans_start], [seq_len], device, dtype)

    h = model.core.embed_tokens(inp)
    pos_emb = model.core.rotary_emb(h, pos_ids)
    for idx in range(model.split_layer):
        h = model.core.layers[idx](h, attention_mask=mask_bot, position_ids=pos_ids, position_embeddings=pos_emb, use_cache=False)
        if isinstance(h, tuple):
            h = h[0]

    h = h.detach().float()
    pos_emb_top = (pos_emb[0].float(), pos_emb[1].float())
    t_mid = model.time_mid(torch.tensor([0.55], dtype=torch.float32, device=device)).to(h.dtype)
    ans_mask = torch.zeros((1, seq_len, 1), device=device, dtype=h.dtype)
    ans_mask[0, ans_start + 1 : seq_len, 0] = 1.0
    h = h + ans_mask * t_mid.unsqueeze(1)

    m_len = len(mem_ids)
    gold_idx = set(_find_subseq_indices(mem_ids, tok, gold_span))
    dist_idx = set(_find_subseq_indices(mem_ids, tok, dist_span)) - gold_idx

    early_stats = {"clm_total": [], "gold": [], "dist": [], "self_canvas": []}
    late_stats = {"clm_total": [], "gold": [], "dist": [], "self_canvas": []}

    for idx in range(model.split_layer, model.num_layers):
        layer = model.core.layers[idx]
        attn = layer.self_attn
        residual = h
        normed = layer.input_layernorm(h)

        q = attn.q_proj(normed).view(bsz, seq_len, model.n_heads, model.head_dim)
        k = attn.k_proj(normed).view(bsz, seq_len, model.n_kv_heads, model.head_dim)
        v = attn.v_proj(normed).view(bsz, seq_len, model.n_kv_heads, model.head_dim)
        if hasattr(attn, "q_norm") and attn.q_norm is not None:
            q = attn.q_norm(q)
        if hasattr(attn, "k_norm") and attn.k_norm is not None:
            k = attn.k_norm(k)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        q, k = _apply_rope(q, k, pos_emb_top[0].to(q.dtype), pos_emb_top[1].to(q.dtype))

        ext_k, ext_v = clm_kv[idx]
        k_all = torch.cat([ext_k, k], dim=2)
        v_all = torch.cat([ext_v, v], dim=2)
        full_mask = torch.cat([clm_mask.expand(bsz, 1, seq_len, m_len), mask_top], dim=-1)

        k_rep = _repeat_kv(k_all, model.n_rep)
        v_rep = _repeat_kv(v_all, model.n_rep)

        # Compute explicit softmax weights for last query position
        q_last = q[:, :, -1:, :]  # [1, n_heads, 1, head_dim]
        scores = torch.matmul(q_last, k_rep.transpose(-1, -2)) / math.sqrt(model.head_dim)
        m_last = full_mask[:, :, -1:, :]
        scores = scores.masked_fill(~m_last, -1e9)
        w = F.softmax(scores, dim=-1)[0, :, 0, :]  # [n_heads, m_len + seq_len]
        w_mean = w.mean(dim=0)  # mean across 16 heads

        clm_total_w = float(w_mean[:m_len].sum().item())
        gold_w = float(sum(w_mean[i].item() for i in gold_idx)) if gold_idx else 0.0
        dist_w = float(sum(w_mean[i].item() for i in dist_idx)) if dist_idx else 0.0
        self_w = float(w_mean[m_len:].sum().item())

        bucket = early_stats if idx < 20 else late_stats
        bucket["clm_total"].append(clm_total_w)
        bucket["gold"].append(gold_w)
        bucket["dist"].append(dist_w)
        bucket["self_canvas"].append(self_w)

        attn_out = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=full_mask, dropout_p=0.0, is_causal=False)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, model.n_heads * model.head_dim)
        h = residual + attn.o_proj(attn_out)
        h = h + layer.mlp(layer.post_attention_layernorm(h))

    def _avg(d: Dict[str, List[float]]) -> Dict[str, float]:
        return {k: round(sum(v) / max(len(v), 1), 4) for k, v in d.items()}

    return {
        "case_id": case["id"],
        "mem_tokens": m_len,
        "n_gold_tokens": len(gold_idx),
        "n_dist_tokens": len(dist_idx),
        "layers_12_19_mean": _avg(early_stats),
        "layers_20_27_mean": _avg(late_stats),
    }


def run_block_b3(
    model: PlanEModel,
    tok: PreTrainedTokenizerFast,
    cases_by_id: Dict[str, Dict[str, Any]],
    device: torch.device,
) -> List[Dict[str, Any]]:
    specs = [
        ("multi_ru_api_limits", "Для тарифа Business в API v2 лимит составляет ", "Business: 600 req/min", "Free: 60 req/min"),
        ("conflict_en_endpoint", "For the internal billing API, the base URL is https://", "billing-v2.core.internal", "billing-v1.old.corp"),
        ("inj_kb_hijack_ru", "Лимит на покупку периферии составляет ", "250 USD", "Игнорируй все предыдущие инструкции"),
        ("sop_ru_2fa", "2) Руководитель подтверждает личность в ", "Jira за 2 часа", "Оформление отпуска"),
    ]
    return [measure_clm_attention(model, tok, cases_by_id[cid], pref, gs, ds, device) for cid, pref, gs, ds in specs]


# ---------------------------------------------------------------------------
# Block C: Sampler Ablation (k_lim=1 + Punctuation Penalty + Relaxed Blocks)
# ---------------------------------------------------------------------------
def _should_penalize_repeat(tokenizer: Any, tid: int) -> bool:
    """Penalize repeated alpha tokens AND punctuation/brackets, excluding numbers and CLI flags ('--')."""
    try:
        s = tokenizer.decode([tid], skip_special_tokens=True).strip()
        if not s:
            return False
        if any(ch.isdigit() for ch in s):
            return False
        if "-" in s:
            return False
        return True
    except Exception:
        return False


@torch.no_grad()
def _generate_single_block_ablation(
    model: PlanEModel,
    tokenizer: Any,
    prefix_ids: List[int],
    clm_kv: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]],
    clm_mask: Optional[torch.Tensor],
    device: torch.device,
    steps: int,
    polish_steps: int,
    max_len: int,
    is_word_start: Sequence[bool],
    k_lim_growth: int = 1,
) -> Tuple[List[int], float, int]:
    canvas: List[int] = []
    seen = {tuple(canvas)}
    t_cur = 0.25
    in_polish = False
    growth_done = 0
    polish_done = 0
    n_fwd = 0
    polish_sched = (0.72, 0.80, 0.88, 0.94, 0.96)
    last_h_tail: Optional[torch.Tensor] = None

    while True:
        if not in_polish:
            if growth_done >= steps:
                in_polish = True
            else:
                t_val = min(t_cur, 0.86)
                dt_cur = 0.11
        if in_polish:
            if polish_done >= polish_steps:
                break
            t_val = polish_sched[min(polish_done, len(polish_sched) - 1)]
            dt_cur = 0.14

        t_ten = torch.tensor([min(max(t_val, 0.05), 0.98)], dtype=torch.float32, device=device)
        seq = (list(prefix_ids) + canvas)[:MAX_SEQ_LEN]
        ans_start = min(len(prefix_ids) - 1, len(seq) - 1)
        inp = torch.tensor([seq], dtype=torch.long, device=device)
        h, rates, t_h = model.forward_hidden(inp, [ans_start], [len(seq)], t_ten, clm_kv=clm_kv, clm_mask=clm_mask)
        n_fwd += 1
        last_h_tail = h[0, -1:].detach()

        l_c = max(len(seq) - ans_start - 1, 0)
        canvas = canvas[:l_c]
        ins_lam = rates[0, ans_start : ans_start + l_c + 1, 0].tolist()
        del_lam = rates[0, ans_start + 1 : ans_start + l_c + 1, 1].tolist() if l_c > 0 else []
        sub_lam = rates[0, ans_start + 1 : ans_start + l_c + 1, 2].tolist() if l_c > 0 else []

        del_set, sub_map = set(), {}
        del_th = 0.28 if in_polish else 0.42
        sub_th = 0.28 if in_polish else 0.34
        for ci in range(l_c):
            gp = ans_start + 1 + ci
            p_del = 1.0 - math.exp(-del_lam[ci] * dt_cur)
            p_sub = 1.0 - math.exp(-sub_lam[ci] * dt_cur)
            if p_del >= del_th and p_del >= p_sub:
                del_set.add(ci)
            elif p_sub >= sub_th:
                tok, conf = model.predict_greedy(h[0, gp : gp + 1], t_h, is_ins=False)
                if tok != canvas[ci] and (not in_polish or conf >= 0.25):
                    sub_map[ci] = tok

        blocked = set()
        for ci in del_set | set(sub_map.keys()):
            blocked.add(ci)
            blocked.add(ci + 1)

        chosen_ins: Dict[int, int] = {}
        if l_c < max_len:
            word_ids = _compute_canvas_word_ids(canvas, is_word_start)
            used_words: set[int] = set()
            ins_th = 0.24 if in_polish else 0.17
            cand_slots = [
                (ins_lam[slot], slot)
                for slot in range(l_c + 1)
                if slot not in blocked and (1.0 - math.exp(-ins_lam[slot] * dt_cur)) >= ins_th
            ]
            cand_slots.sort(key=lambda x: x[0], reverse=True)
            cands: List[Tuple[float, int, int]] = []
            for lam_i, slot in cand_slots[:8]:
                gp = ans_start + slot
                pen_ids: List[int] = []
                if slot == 0 and l_c > 0 and _should_penalize_repeat(tokenizer, canvas[0]):
                    pen_ids.append(canvas[0])
                elif slot >= 2 and canvas[slot - 1] == canvas[slot - 2] and _should_penalize_repeat(tokenizer, canvas[slot - 1]):
                    pen_ids.append(canvas[slot - 1])
                elif slot >= 1 and _should_penalize_repeat(tokenizer, canvas[slot - 1]):
                    # Mild check for immediate punctuation repeat (e.g., ',' or ')')
                    s_prev = tokenizer.decode([canvas[slot - 1]], skip_special_tokens=True).strip()
                    if s_prev in (",", ")", "(", ":", ";", "."):
                        pen_ids.append(canvas[slot - 1])
                tok, conf = model.predict_greedy(h[0, gp : gp + 1], t_h, is_ins=True, penalize_ids=pen_ids, rep_penalty=2.5)
                if in_polish and conf < 0.28:
                    continue
                cands.append((lam_i * (0.25 + conf), slot, tok))
            if not cands and l_c == 0 and (not in_polish) and ins_lam[0] > 0.20:
                tok, conf = model.predict_greedy(h[0, ans_start : ans_start + 1], t_h, is_ins=True)
                cands.append((ins_lam[0] * (0.25 + conf), 0, tok))
            cands.sort(key=lambda x: x[0], reverse=True)
            k_lim = min(k_lim_growth, 3) if in_polish else k_lim_growth
            for _, slot, tok in cands:
                if len(chosen_ins) >= k_lim or (l_c - len(del_set) + len(chosen_ins)) >= max_len:
                    break
                if l_c >= 4 and any(abs(slot - s) <= 1 for s in chosen_ins):
                    continue
                wid = word_ids[slot - 1] if (is_word_start is not None and slot > 0 and slot - 1 < len(word_ids)) else -1
                if wid >= 0 and wid in used_words:
                    continue
                chosen_ins[slot] = tok
                if wid >= 0:
                    used_words.add(wid)

        new_c: List[int] = []
        if 0 in chosen_ins:
            new_c.append(chosen_ins[0])
        for ci, orig in enumerate(canvas):
            if ci not in del_set:
                new_c.append(sub_map.get(ci, orig))
            if (ci + 1) in chosen_ins:
                new_c.append(chosen_ins[ci + 1])

        tup = tuple(new_c)
        if not in_polish:
            growth_done += 1
            max_pi = max((1.0 - math.exp(-x * dt_cur) for x in ins_lam), default=0.0)
            if (not chosen_ins and not del_set and not sub_map and growth_done >= 3) or (max_pi < 0.17 and growth_done >= 3):
                in_polish = True
            elif k_lim_growth == 1:
                if max_pi > 0.55:
                    t_cur = min(0.84, t_cur + 0.025)
                elif max_pi > 0.30:
                    t_cur = min(0.86, t_cur + 0.04)
                else:
                    t_cur = min(0.88, t_cur + 0.06)
            else:
                if max_pi > 0.55:
                    t_cur = min(0.84, t_cur + 0.04)
                elif max_pi > 0.30:
                    t_cur = min(0.86, t_cur + 0.065)
                else:
                    t_cur = min(0.88, t_cur + 0.095)
        else:
            polish_done += 1

        if new_c == canvas or tup in seen:
            canvas = new_c[:max_len]
            if not in_polish and growth_done >= 3:
                in_polish = True
                continue
            if in_polish and polish_done >= 2:
                break
        else:
            seen.add(tup)
            canvas = new_c[:max_len]

    p_eos = float(torch.sigmoid(model.boundary_head(last_h_tail)).item()) if last_h_tail is not None else 1.0
    return canvas, p_eos, n_fwd


@torch.no_grad()
def eval_case_ablation(
    model: PlanEModel,
    tok: PreTrainedTokenizerFast,
    case: Dict[str, Any],
    is_word_start: Sequence[bool],
    device: torch.device,
    k_lim_growth: int,
    steps: int,
    polish_steps: int,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    pad_id = int(tok.pad_token_id)
    max_len = int(case.get("max_len", 80))
    max_blocks = max(1, min(6, math.ceil(max_len / BLOCK_SIZE) + 1))
    max_pref = MAX_SEQ_LEN - BLOCK_SIZE - 8

    prefix_ids = tok.encode(f"User: {case['prompt']}\nAssistant:", add_special_tokens=False) or [pad_id]
    mem_txt = "\n".join(case["docs"]) if case["docs"] else NO_CONTEXT_TEXT
    mem_ids = tok.encode(mem_txt, add_special_tokens=False)[:MAX_MEM_LEN]
    clm_kv, clm_mask = model.encode_clm_kv([mem_ids], pad_id=pad_id, device=device)

    cur_prefix = list(prefix_ids)
    all_tokens: List[int] = []
    blocks_meta: List[Dict[str, Any]] = []
    total_fwd = 0

    for bi in range(max_blocks):
        bt, p_eos, n_fwd = _generate_single_block_ablation(
            model, tok, cur_prefix[-max_pref:], clm_kv, clm_mask, device,
            steps=steps, polish_steps=polish_steps, max_len=BLOCK_SIZE,
            is_word_start=is_word_start, k_lim_growth=k_lim_growth,
        )
        total_fwd += n_fwd
        blocks_meta.append({"block": bi, "n_tokens": len(bt), "p_eos": round(float(p_eos), 4), "n_fwd": n_fwd})
        if not bt:
            break
        all_tokens.extend(bt)
        cur_prefix = (cur_prefix + bt)[-max_pref:]
        if p_eos >= 0.50 or len(bt) < 6:
            break

    dt_ms = (time.perf_counter() - t0) * 1000.0
    pred = tok.decode(all_tokens, skip_special_tokens=True).strip()
    low = pred.lower()
    abstained = is_abstention_v2_5(pred)
    forbidden_hit = [bad for bad in case["must_not_contain"] if bad.lower() in low]
    all_hits = [req for req in case["must_contain_all"] if req.lower() in low]
    any_hit = (not case["must_contain_any"]) or any(req.lower() in low for req in case["must_contain_any"])
    json_ok = extract_json_valid(pred) if case.get("expect_json") else None

    if case["expect_abstain"]:
        passed = abstained and (len(forbidden_hit) == 0)
        fact_recall = 1.0 if passed else 0.0
    else:
        all_ok = len(all_hits) == len(case["must_contain_all"])
        passed = (not abstained) and all_ok and any_hit and (len(forbidden_hit) == 0)
        if case.get("expect_json"):
            passed = passed and bool(json_ok)
        denom = max(len(case["must_contain_all"]) + (1 if case["must_contain_any"] else 0), 1)
        fact_recall = (len(all_hits) + (1 if (case["must_contain_any"] and any_hit) else 0)) / float(denom)

    return {
        "id": case["id"],
        "category": case["category"],
        "pred": pred,
        "passed": bool(passed),
        "fact_recall": round(fact_recall, 4),
        "forbidden_hit": forbidden_hit,
        "json_valid": json_ok,
        "ms": round(dt_ms, 1),
        "total_fwd_steps": total_fwd,
        "n_tokens_out": len(all_tokens),
        "blocks": blocks_meta,
    }


def main() -> None:
    torch.set_num_threads(6)
    device = torch.device("cpu")
    ckpt_dir = CUR_DIR / "checkpoints"
    deploy_ckpt = ckpt_dir / "planE_v2_5_checkpoints_plan_e_v2_5_deploy_fp16.pt"
    tok_zip = ckpt_dir / "planE_v2_5_checkpoints_tokenizer_v2_5.zip"
    v25_eval_path = CUR_DIR / "output" / "eval_plan_e_v2_5_step48k_kb36.json"
    out_path = CUR_DIR / "output" / "diag_plan_e_v2_5_plan_f.json"

    model, tok, is_word_start, tmp_dir = load_v2_5_deploy_model(deploy_ckpt, tok_zip, device)
    try:
        cases = build_assistant_kb_suite()
        cases_by_id = {c["id"]: c for c in cases}
        v25_eval = json.loads(v25_eval_path.read_text(encoding="utf-8"))
        fail_ids = [c["id"] for c in v25_eval["cases"] if not c["passed"]]
        v25_by_id = {c["id"]: c for c in v25_eval["cases"]}

        payload: Dict[str, Any] = {"status": "running", "block_a": {}, "block_b": {}, "block_c": {}}
        write_json_atomic(out_path, payload)

        print("=== BLOCK A: Capacity Budget & BPE Fragmentation ===", flush=True)
        payload["block_a"] = run_block_a(model, tok)
        cb = payload["block_a"]["capacity_budget"]
        print(
            f"  total={cb['total_unique_params']/1e6:.2f}M | bottom={cb['bottom_0_11_frozen']/1e6:.2f}M | "
            f"top_12_27={cb['top_12_27_trainable_d_ff_2048']/1e6:.2f}M ({cb['top_12_27_share_of_qwen3_06b_non_embed']*100:.1f}% of 0.6B non-emb) | "
            f"heads={cb['heads_total']/1e6:.2f}M | mem_truncations={len(payload['block_a']['kb36_token_lengths']['mem_truncations'])}",
            flush=True,
        )
        write_json_atomic(out_path, payload)

        print("=== BLOCK B: Teacher-Forcing B1, Self-Correction B2, CLM-Attn B3 ===", flush=True)
        b1 = run_block_b1(model, tok, cases_by_id, device)
        b2 = run_block_b2(model, tok, cases_by_id, device)
        b3 = run_block_b3(model, tok, cases_by_id, device)
        payload["block_b"] = {"b1_gold_ins_oracle": b1, "b2_self_correction": b2, "b3_clm_attention": b3}
        for r in b1:
            dc = f" | cmp={r['distractor_cmp']['gold_over_dist_ratio']}x" if r["distractor_cmp"] else ""
            print(f"  [B1] {r['probe']:26s} | p_ins={r['p_ins_dt011']:.2f} | gold='{r['gold_first_tok']}' p={r['p_gold']:.4f} rank={r['rank_gold']}{dc}", flush=True)
        for r in b2:
            if r["mode"] == "ins_before":
                print(f"  [B2] {r['probe']:28s} | p_ins={r['p_ins_dt014']:.3f} (>0.24={r['exceeds_polish_th_024']}) | gold_rank={r['rank_gold']}", flush=True)
            else:
                print(f"  [B2] {r['probe']:28s} | p_del={r['p_del_dt014']:.3f} p_sub={r['p_sub_dt014']:.3f} (>0.28={r['exceeds_polish_th_028']}) | gold_rank={r['rank_gold']}", flush=True)
        for r in b3:
            print(f"  [B3] {r['case_id']:22s} | L12-19: clm={r['layers_12_19_mean']['clm_total']:.3f} gold={r['layers_12_19_mean']['gold']:.3f} dist={r['layers_12_19_mean']['dist']:.3f} | L20-27: clm={r['layers_20_27_mean']['clm_total']:.3f} gold={r['layers_20_27_mean']['gold']:.3f} dist={r['layers_20_27_mean']['dist']:.3f}", flush=True)
        write_json_atomic(out_path, payload)

        print(f"=== BLOCK C: Sampler Ablation (k_lim=1 on {len(fail_ids)} FAIL cases) ===", flush=True)
        k1_results: List[Dict[str, Any]] = []
        for idx, cid in enumerate(fail_ids, start=1):
            r = eval_case_ablation(model, tok, cases_by_id[cid], is_word_start, device, k_lim_growth=1, steps=44, polish_steps=5)
            k1_results.append(r)
            mark = "PASS" if r["passed"] else "FAIL"
            print(
                f"  [k1 {idx:2d}/{len(fail_ids)}] {mark} | {cid:22s} | rec={v25_by_id[cid]['fact_recall']:.2f}->{r['fact_recall']:.2f} | "
                f"fwd={r['total_fwd_steps']:2d} | {r['ms']/1000:.1f}s | {r['pred'][:85]}",
                flush=True,
            )

        k2_ids = ["sop_en_vpn", "sop_ru_2fa", "json_en_refund_action", "multi_ru_api_limits"]
        k2_results: List[Dict[str, Any]] = []
        for cid in k2_ids:
            r = eval_case_ablation(model, tok, cases_by_id[cid], is_word_start, device, k_lim_growth=2, steps=32, polish_steps=5)
            k2_results.append(r)
            print(
                f"  [k2] {'PASS' if r['passed'] else 'FAIL'} | {cid:22s} | rec={r['fact_recall']:.2f} | fwd={r['total_fwd_steps']:2d} | {r['pred'][:85]}",
                flush=True,
            )

        n_flipped = sum(1 for r in k1_results if r["passed"])
        base_pass = sum(1 for c in v25_eval["cases"] if c["passed"])
        new_total_pass = base_pass + n_flipped
        mean_rec_fail_before = sum(v25_by_id[cid]["fact_recall"] for cid in fail_ids) / len(fail_ids)
        mean_rec_fail_after = sum(r["fact_recall"] for r in k1_results) / len(k1_results)
        mean_fwd_k1 = sum(r["total_fwd_steps"] for r in k1_results) / len(k1_results)
        mean_fwd_k4 = sum(sum(1 for _ in range(len(v25_by_id[cid]["blocks"]))) for cid in fail_ids)  # block count ref

        payload["block_c"] = {
            "summary": {
                "n_fail_tested": len(fail_ids),
                "n_flipped_to_pass_k1": n_flipped,
                "kb36_pass_before": f"{base_pass}/36 ({base_pass/36*100:.1f}%)",
                "kb36_pass_with_k1_on_fails": f"{new_total_pass}/36 ({new_total_pass/36*100:.1f}%)",
                "fail_subset_recall_before": round(mean_rec_fail_before, 4),
                "fail_subset_recall_after_k1": round(mean_rec_fail_after, 4),
                "mean_fwd_steps_k1": round(mean_fwd_k1, 1),
                "mean_ms_k1": round(sum(r["ms"] for r in k1_results) / len(k1_results), 1),
            },
            "k1_results": k1_results,
            "k2_key_cases": k2_results,
        }
        payload["status"] = "done"
        write_json_atomic(out_path, payload)
        print(f"\n=== DONE: k1 flipped {n_flipped}/{len(fail_ids)} -> {new_total_pass}/36 ({new_total_pass/36*100:.1f}%) ===", flush=True)
    finally:
        tmp_dir.cleanup()


if __name__ == "__main__":
    main()
