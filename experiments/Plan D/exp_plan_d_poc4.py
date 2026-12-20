"""Plan D PoC-D4: 4 Error Detection Methods Without Scaling the Backbone.

Compares on a SINGLE frozen PoC-D2 v2 generator (exp_plan_d_poc2_ckpt.pt, 23.10M):
  - M0:   Baseline CanvasAssessor.tension_probe (PoC-D2 v2: Remask_top2 = 20.0%)
  - M1:   Blind Leave-One-Out / Masked Re-scoring (0% confirmation bias, [MUST] ADR 174)
  - M2a:  On-Policy linear tension_probe (257 params, frozen core + assessor)
  - M2b:  On-Policy detached TensionMLP (~0.25M params, pure vs +LOO)
  - M3a:  Anti-Echo zero-shot contrast: surprise(P_real) - surprise(P_zero / P_conflict)
  - M3b:  Compact Cross-Attention FactChecker (CLM/prompt <-> cell, ~0.95M params)
  - M4:   Multi-sample disagreement (K=4) + top-2 margin (p1 - p2) vs entropy
  - M_ens: LogisticRegression ensemble calibrated on train_d4

3 error types (strict train_d4 / val_d4 split from TinyStories validation split):
  - Type A: Concept-Swap (old_h -> new_h in prompt; direct comparison vs PoC-D2 v2)
  - Type B: Draft-Swap (cell perturbation on top of real 4-step MAR draft mu)
  - Type C: On-Policy Rollout Error (real semantic divergence vs gold without swap)

Dataset-sufficiency diagnostics:
  - Learning curve at 25% / 50% / 100% of train_d4 (slope 50%->100%)
  - Train-vs-Val AUROC generalization gap
  - 95% bootstrap CI on val_d4 for AUROC and Remask_top2
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PLAN_D_DIR = Path(__file__).resolve().parent
POC2_PATH = PLAN_D_DIR / "exp_plan_d_poc2.py"


def _load_poc2_module():
    spec = importlib.util.spec_from_file_location("exp_plan_d_poc2", str(POC2_PATH))
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    sys.modules["exp_plan_d_poc2"] = mod
    spec.loader.exec_module(mod)
    return mod


poc2 = _load_poc2_module()

# Re-export constants for readability
PAD_ID = poc2.PAD_ID
BOS_ID = poc2.BOS_ID
EOS_ID = poc2.EOS_ID
UNK_ID = poc2.UNK_ID
VOID_ID = poc2.VOID_ID
WORDS_PER_CELL = poc2.WORDS_PER_CELL
N_PROMPT = poc2.N_PROMPT
N_ANS = poc2.N_ANS
NUM_AXES = poc2.NUM_AXES
SEM_DIM = poc2.SEM_DIM
AXIS_DIM = poc2.AXIS_DIM
CELL_DIM = poc2.CELL_DIM
HERO_NAMES = poc2.HERO_NAMES


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sem_slice_cos(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Cosine similarity over semantic slice [0:SEM_DIM] of all NUM_AXES axes.
    a, b: (..., CELL_DIM) -> (...)
    """
    orig = a.shape[:-1]
    sa = a.reshape(*orig, NUM_AXES, AXIS_DIM)[..., :SEM_DIM].reshape(*orig, NUM_AXES * SEM_DIM).float()
    sb = b.reshape(*orig, NUM_AXES, AXIS_DIM)[..., :SEM_DIM].reshape(*orig, NUM_AXES * SEM_DIM).float()
    return F.cosine_similarity(sa, sb, dim=-1, eps=eps)


def full_cos(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return F.cosine_similarity(a.float(), b.float(), dim=-1, eps=eps)


def safe_auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=np.int32)
    scores = np.asarray(scores, dtype=np.float64)
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    # Fast Mann-Whitney U via ranks
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    sorted_s = scores[order]
    n = len(sorted_s)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    pos_sum = ranks[labels == 1].sum()
    n_pos = float(len(pos))
    n_neg = float(len(neg))
    return float((pos_sum - n_pos * (n_pos + 1.0) * 0.5) / (n_pos * n_neg))


def eval_ranking_metrics(
    scores_list: List[np.ndarray],
    labels_list: List[np.ndarray],
    valid_list: List[np.ndarray],
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, float]:
    """Per-story Remask_top2, Precision@2, Recall@2 + global cell AUROC + 95% bootstrap CI."""
    all_s, all_y = [], []
    hits2, hits1, p2_sum, r2_sum, n_cases = 0, 0, 0.0, 0.0, 0
    story_hit2, story_pos_pairs = [], []

    for sc, lb, vm in zip(scores_list, labels_list, valid_list):
        idx = np.where(vm)[0]
        if len(idx) == 0:
            continue
        s_v = np.asarray(sc[idx], dtype=np.float64)
        y_v = np.asarray(lb[idx], dtype=np.int32)
        all_s.append(s_v)
        all_y.append(y_v)
        if y_v.sum() > 0:
            k2 = min(2, len(s_v))
            top2 = np.argsort(-s_v, kind="mergesort")[:k2]
            top1 = top2[:1]
            h2 = int(y_v[top2].sum() > 0)
            h1 = int(y_v[top1].sum() > 0)
            hits2 += h2
            hits1 += h1
            p2_sum += float(y_v[top2].sum()) / float(k2)
            r2_sum += float(y_v[top2].sum()) / float(y_v.sum())
            story_hit2.append(h2)
            n_cases += 1
        story_pos_pairs.append((s_v, y_v))

    flat_s = np.concatenate(all_s) if all_s else np.zeros(0)
    flat_y = np.concatenate(all_y) if all_y else np.zeros(0, dtype=np.int32)
    auroc = safe_auroc(flat_y, flat_s)

    remask_top2 = hits2 / max(1, n_cases)
    remask_top1 = hits1 / max(1, n_cases)
    prec2 = p2_sum / max(1, n_cases)
    rec2 = r2_sum / max(1, n_cases)

    # Bootstrap 95% CI (at story level)
    rng = np.random.default_rng(seed)
    ci_r2_lo, ci_r2_hi = remask_top2, remask_top2
    ci_au_lo, ci_au_hi = auroc, auroc
    if n_boot > 0 and n_cases >= 5:
        arr_h2 = np.asarray(story_hit2, dtype=np.float64)
        boot_r2 = np.empty(n_boot, dtype=np.float64)
        for bi in range(n_boot):
            sel = rng.integers(0, n_cases, size=n_cases)
            boot_r2[bi] = arr_h2[sel].mean()
        ci_r2_lo, ci_r2_hi = float(np.percentile(boot_r2, 2.5)), float(np.percentile(boot_r2, 97.5))

    if n_boot > 0 and len(story_pos_pairs) >= 10 and flat_y.sum() > 0 and (1 - flat_y).sum() > 0:
        n_st = len(story_pos_pairs)
        boot_au = []
        n_au_boot = min(n_boot, 400)
        for _ in range(n_au_boot):
            sel = rng.integers(0, n_st, size=n_st)
            bs = np.concatenate([story_pos_pairs[k][0] for k in sel])
            by = np.concatenate([story_pos_pairs[k][1] for k in sel])
            if by.sum() > 0 and by.sum() < len(by):
                boot_au.append(safe_auroc(by, bs))
        if boot_au:
            ci_au_lo, ci_au_hi = float(np.percentile(boot_au, 2.5)), float(np.percentile(boot_au, 97.5))

    return {
        "auroc": round(auroc, 4),
        "auroc_ci95": [round(ci_au_lo, 4), round(ci_au_hi, 4)],
        "remask_top2": round(remask_top2, 4),
        "remask_top2_ci95": [round(ci_r2_lo, 4), round(ci_r2_hi, 4)],
        "remask_top2_ci_half": round(0.5 * (ci_r2_hi - ci_r2_lo), 4),
        "remask_top1": round(remask_top1, 4),
        "precision_at_2": round(prec2, 4),
        "recall_at_2": round(rec2, 4),
        "n_cases": n_cases,
        "n_cells": int(len(flat_y)),
        "pos_rate": round(float(flat_y.mean()) if len(flat_y) else 0.0, 4),
    }


# ---------------------------------------------------------------------------
# Checkpoint Loading & Disjoint TinyStories Validation Split
# ---------------------------------------------------------------------------
def load_frozen_poc2(ckpt_path: Path, device: torch.device):
    print(f"[Load] Loading PoC-D2 checkpoint: {ckpt_path}", flush=True)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    itos: List[str] = ck["itos"]
    stoi: Dict[str, int] = {w: i for i, w in enumerate(itos)}
    std_v: float = float(ck["std_v"])
    S_bank: torch.Tensor = ck["S_bank"].float()
    S_flat = S_bank.reshape(len(itos), 2 * SEM_DIM)

    encoder = poc2.MiniPlanDEncoder(S_bank).to(device)
    core = poc2.MaskedDiffusionCore(S_flat, d_model=384, n_heads=6, n_layers=6).to(device)
    assessor = poc2.CanvasAssessor(d_core=384, d_assess=256).to(device)
    ar_dec = poc2.HybridLexARDecoder(S_flat, d_core=384, d_assess=256, d_model=384, n_heads=6, n_layers=3).to(device)

    encoder.load_state_dict({k: v.float() for k, v in ck["encoder"].items()})
    core.load_state_dict({k: v.float() for k, v in ck["core"].items()})
    assessor.load_state_dict({k: v.float() for k, v in ck["assessor"].items()})
    ar_dec.load_state_dict({k: v.float() for k, v in ck["ar_dec"].items()})

    for m in (encoder, core, assessor, ar_dec):
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)

    n_params = {
        "encoder": sum(p.numel() for p in encoder.parameters()),
        "core": sum(p.numel() for p in core.parameters()),
        "assessor": sum(p.numel() for p in assessor.parameters()),
        "ar_dec": sum(p.numel() for p in ar_dec.parameters()),
    }
    print(f"[Load] Vocab={len(itos)}, std_v={std_v:.4f}, params={n_params}", flush=True)
    return encoder, core, assessor, ar_dec, itos, stoi, std_v, S_bank


def has_hero_in_both(p_ids: torch.Tensor, a_ids: torch.Tensor, itos: List[str]) -> Optional[Tuple[str, List[int]]]:
    p_heroes = [itos[i] for i in p_ids.reshape(-1).tolist() if i < len(itos) and itos[i] in HERO_NAMES]
    if not p_heroes:
        return None
    for h in p_heroes:
        h_id = itos.index(h)
        h_cells = [c for c in range(N_ANS) if h_id in a_ids[c].tolist()]
        if h_cells:
            return h, h_cells
    return None


def load_disjoint_stories(
    itos: List[str],
    stoi: Dict[str, int],
    n_train: int,
    n_val: int,
    min_val_hero: int = 200,
    smoke_test: bool = False,
) -> Tuple[List[List[int]], List[List[int]]]:
    """Load stories from TinyStories split='validation' (zero leakage vs PoC-D2 train split)."""
    all_encoded: List[List[int]] = []
    hero_flags: List[bool] = []
    target_total = n_train + n_val + 400

    if smoke_test:
        raw_stories = poc2.make_synthetic_stories(max(target_total, 260), seed=123)
        rng = random.Random(123)
        hero_list = [h for h in sorted(HERO_NAMES) if h in stoi]
        for idx, toks in enumerate(raw_stories):
            # Ensure enough hero stories exist in synthetic smoke corpus
            if hero_list and not any(t in HERO_NAMES for t in toks[:16]):
                h = hero_list[idx % len(hero_list)]
                toks = list(toks)
                toks[4] = h
                if len(toks) > 20:
                    toks[20] = h
            ids = [stoi.get(w, UNK_ID) for w in toks]
            p_ids, a_ids, av, _ = poc2.pack_story(ids)
            if int(av.sum().item()) < 4:
                continue
            hf = has_hero_in_both(p_ids, a_ids, itos) is not None
            all_encoded.append(ids)
            hero_flags.append(hf)
            if len(all_encoded) >= n_train + n_val:
                break
    else:
        from datasets import load_dataset
        print("[Data] Streaming roneneldan/TinyStories split='validation'...", flush=True)
        ds = load_dataset("roneneldan/TinyStories", split="validation", streaming=True)
        rng_cut = random.Random(42)
        val_hero_target = max(min_val_hero, int(n_val * 0.7))
        for ex in ds:
            toks = poc2.tokenize_story(ex["text"])
            if len(toks) < 28:
                continue
            if len(toks) > 62:
                target_max = rng_cut.choice([36, 44, 52, 60, 62])
                cut_idx = target_max
                for pos in range(min(target_max, len(toks) - 1), 27, -1):
                    if toks[pos] in (".", "!", "?"):
                        cut_idx = pos + 1
                        break
                toks = toks[:cut_idx]
            ids = [stoi.get(w, UNK_ID) for w in toks]
            unk_frac = sum(1 for i in ids if i == UNK_ID) / max(1, len(ids))
            if unk_frac > 0.12:
                continue
            p_ids, a_ids, av, _ = poc2.pack_story(ids)
            if int(av.sum().item()) < 4:
                continue
            hf = has_hero_in_both(p_ids, a_ids, itos) is not None
            all_encoded.append(ids)
            hero_flags.append(hf)
            if len(all_encoded) >= n_train + n_val and sum(hero_flags[:]) >= val_hero_target + 150:
                break

    # Partition so val has >= min_val_hero hero stories (if available) and train/val are strictly disjoint
    hero_idxs = [i for i, f in enumerate(hero_flags) if f]
    other_idxs = [i for i, f in enumerate(hero_flags) if not f]
    rng = random.Random(2026)
    rng.shuffle(hero_idxs)
    rng.shuffle(other_idxs)

    n_val_h = min(len(hero_idxs) // 2 if smoke_test else max(min_val_hero, n_val // 2), len(hero_idxs) - 1 if len(hero_idxs) > 1 else 0)
    n_val_h = min(n_val_h, n_val)
    n_val_o = min(max(0, n_val - n_val_h), len(other_idxs))

    val_idxs = hero_idxs[:n_val_h] + other_idxs[:n_val_o]
    rem_idxs = hero_idxs[n_val_h:] + other_idxs[n_val_o:]
    rng.shuffle(val_idxs)
    rng.shuffle(rem_idxs)
    train_idxs = rem_idxs[:n_train]

    train_stories = [all_encoded[i] for i in train_idxs]
    val_stories = [all_encoded[i] for i in val_idxs]
    print(
        f"[Data] Split complete: train_d4={len(train_stories)} (hero={sum(hero_flags[i] for i in train_idxs)}), "
        f"val_d4={len(val_stories)} (hero={sum(hero_flags[i] for i in val_idxs)})",
        flush=True,
    )
    return train_stories, val_stories


# ---------------------------------------------------------------------------
# Learnable Lightweight Detectors (M2b & M3b)
# ---------------------------------------------------------------------------
class TensionMLP(nn.Module):
    """M2b: Lightweight detached MLP over Assessor state + core/draft residual features."""

    def __init__(self, in_dim: int, hidden: int = 128, dropout: float = 0.15):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class CompactFactChecker(nn.Module):
    """M3b: Compact Cross-Attention CLM/Prompt <-> Cell conflict detector (< 3M params)."""

    def __init__(self, cell_dim: int = CELL_DIM, d_core: int = 384, d_model: int = 192, n_heads: int = 4, n_layers: int = 2, dropout: float = 0.15):
        super().__init__()
        self.prompt_proj = nn.Sequential(
            nn.Linear(cell_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.cell_proj = nn.Sequential(
            nn.Linear(cell_dim * 2 + d_core, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.p_pos = nn.Parameter(torch.randn(1, N_PROMPT, d_model) * 0.02)
        self.c_pos = nn.Parameter(torch.randn(1, N_ANS, d_model) * 0.02)
        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 3,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.cross = nn.TransformerDecoder(dec_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x_ans: torch.Tensor, z: torch.Tensor, x_prompt: torch.Tensor) -> torch.Tensor:
        # Compare draft cell, residual (z-proj not aligned -> use x_ans & z), prompt cells
        q = self.cell_proj(torch.cat([x_ans, x_ans.abs(), z], dim=-1)) + self.c_pos
        kv = self.prompt_proj(x_prompt) + self.p_pos
        h = self.norm(self.cross(tgt=q, memory=kv))
        return self.head(h).squeeze(-1)


# ---------------------------------------------------------------------------
# Feature Extraction for All 3 Error Types (Zero-Shot Signals + Cached Tensors)
# ---------------------------------------------------------------------------
@torch.no_grad()
def _pick_new_hero(old_h: str, stoi: Dict[str, int], rng: random.Random) -> str:
    cands = [h for h in ["tom", "lily", "max", "mia", "ben", "lucy", "sam", "jack", "anna", "emma"] if h != old_h and h in stoi]
    if not cands:
        cands = [h for h in sorted(HERO_NAMES) if h != old_h and h in stoi]
    return rng.choice(cands)


@torch.no_grad()
def _extract_batch_signals(
    encoder: nn.Module,
    core: nn.Module,
    assessor: nn.Module,
    ar_dec: nn.Module,
    x_ans: torch.Tensor,       # (B, N_ANS, CELL_DIM)
    x_prompt: torch.Tensor,    # (B, N_PROMPT, CELL_DIM)
    x_conflict: torch.Tensor,  # (B, N_PROMPT, CELL_DIM)
    tok_ids: Optional[torch.Tensor],  # (B, N_ANS, 4) or None (uses pseudo-ids from draft)
    use_ar_loo: bool = False,
    k_samples: int = 4,
    rng_seed: int = 0,
) -> Dict[str, torch.Tensor]:
    """Compute M0, M1 (blind LOO), M3a (Anti-Echo), M4 (multi-sample + margin/entropy) signals."""
    B = x_ans.shape[0]
    device = x_ans.device
    no_mask = torch.zeros((B, N_ANS), dtype=torch.bool, device=device)
    no_drop = torch.zeros((B,), dtype=torch.bool, device=device)
    yes_drop = torch.ones((B,), dtype=torch.bool, device=device)

    # Full pass (for M0 & cached M2/M3b features)
    z, v_ref, mu = core(x_ans, no_mask, x_prompt, no_drop)
    a, tens_log, _ = assessor(z, x_ans, no_mask, v_ref)
    m0 = torch.sigmoid(tens_log)

    # Pseudo-token ids from current cell vector when draft has no exact GT tok_ids
    draft_logits = core.aux_mlm_logits_from_draft(x_ans)  # (B, N_ANS, 4, V)
    target_toks = tok_ids if tok_ids is not None else draft_logits.argmax(dim=-1)  # (B, N_ANS, 4)
    target_toks_flat = target_toks.reshape(B * N_ANS * WORDS_PER_CELL)

    # --- M1: Blind Leave-One-Out (mask cell i completely, 0% access to x_ans[:, i]) ---
    # Pack B * N_ANS copies into chunks to keep VRAM low
    mu_loo_all = torch.empty((B, N_ANS, CELL_DIM), device=device, dtype=x_ans.dtype)
    mu_loo_zero = torch.empty((B, N_ANS, CELL_DIM), device=device, dtype=x_ans.dtype)
    mu_loo_conf = torch.empty((B, N_ANS, CELL_DIM), device=device, dtype=x_ans.dtype)
    nll_ar_loo = torch.zeros((B, N_ANS), device=device, dtype=torch.float32)

    idx_range = torch.arange(N_ANS, device=device)
    chunk_b = max(1, min(B, 8))
    for bs in range(0, B, chunk_b):
        be = min(B, bs + chunk_b)
        cb = be - bs
        xa = x_ans[bs:be].unsqueeze(1).expand(cb, N_ANS, N_ANS, CELL_DIM).reshape(cb * N_ANS, N_ANS, CELL_DIM).clone()
        xp = x_prompt[bs:be].unsqueeze(1).expand(cb, N_ANS, N_PROMPT, CELL_DIM).reshape(cb * N_ANS, N_PROMPT, CELL_DIM)
        xc = x_conflict[bs:be].unsqueeze(1).expand(cb, N_ANS, N_PROMPT, CELL_DIM).reshape(cb * N_ANS, N_PROMPT, CELL_DIM)
        m = torch.zeros((cb, N_ANS, N_ANS), dtype=torch.bool, device=device)
        m[:, idx_range, idx_range] = True
        m_flat = m.reshape(cb * N_ANS, N_ANS)
        xa[m_flat] = 0.0

        nd_f = torch.zeros((cb * N_ANS,), dtype=torch.bool, device=device)
        yd_f = torch.ones((cb * N_ANS,), dtype=torch.bool, device=device)

        z_l, vref_l, mu_l = core(xa, m_flat, xp, nd_f)
        _, _, mu_z = core(xa, m_flat, xp, yd_f)
        _, _, mu_c = core(xa, m_flat, xc, nd_f)

        mu_l_diag = mu_l.reshape(cb, N_ANS, N_ANS, CELL_DIM)[:, idx_range, idx_range, :]
        mu_z_diag = mu_z.reshape(cb, N_ANS, N_ANS, CELL_DIM)[:, idx_range, idx_range, :]
        mu_c_diag = mu_c.reshape(cb, N_ANS, N_ANS, CELL_DIM)[:, idx_range, idx_range, :]

        mu_loo_all[bs:be] = mu_l_diag
        mu_loo_zero[bs:be] = mu_z_diag
        mu_loo_conf[bs:be] = mu_c_diag

        if use_ar_loo and tok_ids is not None:
            # Optional AR re-scoring on cell tokens using blind (z_l, a_l)
            a_l, _, _ = assessor(z_l, xa, m_flat, vref_l)
            # Build flat sequence [BOS, w1..w_{4*N_ANS}] for each sample (approximate prefix teacher forcing)
            seq_full = tok_ids[bs:be].reshape(cb, N_ANS * WORDS_PER_CELL)
            seq_exp = seq_full.unsqueeze(1).expand(cb, N_ANS, N_ANS * WORDS_PER_CELL).reshape(cb * N_ANS, N_ANS * WORDS_PER_CELL)
            bos = torch.full((cb * N_ANS, 1), BOS_ID, dtype=torch.long, device=device)
            y_in = torch.cat([bos, seq_exp[:, :-1]], dim=1)
            logits_ar = ar_dec(y_in, z_l, a_l)  # (cb*N_ANS, 4*N_ANS, V)
            for ci in range(N_ANS):
                sub_idx = torch.arange(cb, device=device) * N_ANS + ci
                s0 = ci * WORDS_PER_CELL
                s1 = s0 + WORDS_PER_CELL
                lg = logits_ar[sub_idx, s0:s1, :].reshape(-1, logits_ar.shape[-1])
                tg = seq_full[:, s0:s1].reshape(-1)
                valid_tg = (tg != PAD_ID) & (tg != VOID_ID)
                if valid_tg.any():
                    ce = F.cross_entropy(lg, tg, reduction="none").reshape(cb, WORDS_PER_CELL)
                    vm_t = valid_tg.reshape(cb, WORDS_PER_CELL).float()
                    nll_ar_loo[bs:be, ci] = (ce * vm_t).sum(dim=-1) / vm_t.sum(dim=-1).clamp_min(1.0)

    m1_cos_full = 1.0 - full_cos(mu_loo_all, x_ans)
    m1_cos_sem = 1.0 - sem_slice_cos(mu_loo_all, x_ans)

    # Aux MLM NLL under blind LOO (P_real, P_zero, P_conflict)
    def _aux_nll_and_stats(mu_t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        lg = core.aux_mlm_logits_from_draft(mu_t).float()  # (B, N_ANS, 4, V)
        V = lg.shape[-1]
        ce = F.cross_entropy(lg.reshape(-1, V), target_toks_flat, reduction="none").reshape(B, N_ANS, WORDS_PER_CELL)
        # Exclude PAD/VOID tokens in averaging
        valid_t = ((target_toks != PAD_ID) & (target_toks != VOID_ID)).float()
        nll = (ce * valid_t).sum(dim=-1) / valid_t.sum(dim=-1).clamp_min(1.0)
        probs = F.softmax(lg, dim=-1)
        top2_p = torch.topk(probs, k=2, dim=-1).values
        margin = (top2_p[..., 0] - top2_p[..., 1]).mean(dim=-1)  # higher = more confident
        ent = -(probs * torch.log(probs.clamp_min(1e-8))).sum(dim=-1).mean(dim=-1)
        return nll, margin, ent

    m1_nll_aux, m1_margin, m1_entropy = _aux_nll_and_stats(mu_loo_all)
    nll_zero, _, _ = _aux_nll_and_stats(mu_loo_zero)
    nll_conf, _, _ = _aux_nll_and_stats(mu_loo_conf)

    # --- M3a: Anti-Echo Differential Contrast ---
    m3a_cos_zero = (1.0 - sem_slice_cos(mu_loo_all, x_ans)) - (1.0 - sem_slice_cos(mu_loo_zero, x_ans))
    m3a_cos_conf = (1.0 - sem_slice_cos(mu_loo_all, x_ans)) - (1.0 - sem_slice_cos(mu_loo_conf, x_ans))
    m3a_nll_zero = m1_nll_aux - nll_zero
    m3a_nll_conf = m1_nll_aux - nll_conf

    # --- M4: Multi-sample Disagreement & top-2 margin (p1 - p2) vs entropy ---
    gen = torch.Generator(device=device)
    gen.manual_seed(1000 + rng_seed)
    mu_ks = []
    for _ in range(k_samples):
        rand_m = torch.rand((B, N_ANS), generator=gen, device=device) < 0.35
        xa_k = x_ans.clone()
        xa_k[rand_m] = 0.0
        _, _, mu_k = core(xa_k, rand_m, x_prompt, no_drop)
        mu_ks.append(mu_k)
    mu_stack = torch.stack(mu_ks, dim=0)  # (K, B, N_ANS, CELL_DIM)
    # Pairwise spread among K samples + disagreement with current draft x_ans
    mu_mean = mu_stack.mean(dim=0)
    m4_disagree = torch.stack([1.0 - sem_slice_cos(mu_ks[k], x_ans) for k in range(k_samples)], dim=0).mean(dim=0)
    m4_var = torch.stack([1.0 - sem_slice_cos(mu_ks[k], mu_mean) for k in range(k_samples)], dim=0).mean(dim=0)
    # Negative margin (higher score = more suspicious / lower p1-p2)
    m4_neg_margin = -m1_margin
    m4_entropy = m1_entropy

    # Direct non-masked residual cosine (for pure M2b baseline comparison)
    raw_cos_full = 1.0 - full_cos(mu, x_ans)
    raw_cos_sem = 1.0 - sem_slice_cos(mu, x_ans)

    return {
        "m0": m0.cpu(),
        "m1_cos_full": m1_cos_full.cpu(),
        "m1_cos_sem": m1_cos_sem.cpu(),
        "m1_nll_aux": m1_nll_aux.cpu(),
        "m1_nll_ar": nll_ar_loo.cpu(),
        "m3a_cos_zero": m3a_cos_zero.cpu(),
        "m3a_cos_conf": m3a_cos_conf.cpu(),
        "m3a_nll_zero": m3a_nll_zero.cpu(),
        "m3a_nll_conf": m3a_nll_conf.cpu(),
        "m4_disagree": m4_disagree.cpu(),
        "m4_var": m4_var.cpu(),
        "m4_neg_margin": m4_neg_margin.cpu(),
        "m4_entropy": m4_entropy.cpu(),
        "raw_cos_full": raw_cos_full.cpu(),
        "raw_cos_sem": raw_cos_sem.cpu(),
        # Cached tensors for fast M2a/M2b/M3b training
        "a": a.cpu(),
        "z": z.cpu(),
        "x_ans": x_ans.cpu(),
        "x_prompt": x_prompt.cpu(),
        "mu": mu.cpu(),
    }


@torch.no_grad()
def build_split_dataset(
    stories: List[List[int]],
    encoder: nn.Module,
    core: nn.Module,
    assessor: nn.Module,
    ar_dec: nn.Module,
    itos: List[str],
    stoi: Dict[str, int],
    std_v: float,
    device: torch.device,
    batch_size: int = 16,
    use_ar_loo: bool = False,
    seed: int = 42,
    split_name: str = "val",
    rollout_cos_thr: Optional[float] = None,
) -> Tuple[Dict[str, List[dict]], float, Dict[str, float]]:
    """Build Type A (Concept-Swap), Type B (Draft-Swap), Type C (On-Policy Rollout Error)."""
    rng = random.Random(seed)
    t0 = time.time()
    n_tot = len(stories)

    # Pre-pack stories
    packed = [poc2.pack_story(s) for s in stories]
    p_all = torch.stack([x[0] for x in packed])   # (N, N_PROMPT, 4)
    a_all = torch.stack([x[1] for x in packed])   # (N, N_ANS, 4)
    av_all = torch.stack([x[2] for x in packed])  # (N, N_ANS)
    seq_all = torch.stack([x[3] for x in packed])

    # Pre-encode clean prompts and answers
    xp_all = torch.empty((n_tot, N_PROMPT, CELL_DIM), dtype=torch.float32)
    xa_all = torch.empty((n_tot, N_ANS, CELL_DIM), dtype=torch.float32)
    for bs in range(0, n_tot, batch_size * 2):
        be = min(n_tot, bs + batch_size * 2)
        xp_all[bs:be] = (encoder(p_all[bs:be].to(device)) / std_v).reshape(be - bs, N_PROMPT, CELL_DIM).cpu()
        xa_all[bs:be] = (encoder(a_all[bs:be].to(device)) / std_v).reshape(be - bs, N_ANS, CELL_DIM).cpu()

    # Rollout 4-step MAR drafts for all stories (used by Type B and Type C)
    mu_draft_all = torch.empty((n_tot, N_ANS, CELL_DIM), dtype=torch.float32)
    no_drop_full = torch.zeros((batch_size * 2,), dtype=torch.bool, device=device)
    for bs in range(0, n_tot, batch_size * 2):
        be = min(n_tot, bs + batch_size * 2)
        cb = be - bs
        _, _, cx, _ = poc2.run_mar_canvas_thinking(
            core, assessor, xp_all[bs:be].to(device), no_drop_full[:cb], mar_steps=4
        )
        mu_draft_all[bs:be] = cx.cpu()

    # Conflict prompt indices (shifted circularly so prompt != own story)
    conf_idx = [(i + 1 + (i % 7)) % n_tot for i in range(n_tot)]

    # --- Type A: Concept-Swap (only stories with hero in both prompt and answer) ---
    type_a_records: List[dict] = []
    a_meta = []
    for i in range(n_tot):
        info = has_hero_in_both(p_all[i], a_all[i], itos)
        if info is None:
            continue
        old_h, h_cells = info
        new_h = _pick_new_hero(old_h, stoi, rng)
        old_id, new_id = stoi[old_h], stoi[new_h]
        p_new = p_all[i].clone()
        p_new[p_new == old_id] = new_id
        a_meta.append((i, old_h, new_h, h_cells, p_new))

    lat_accum = {"m0": 0.0, "m1": 0.0, "m3a": 0.0, "m4": 0.0}
    for bs in range(0, len(a_meta), batch_size):
        chunk = a_meta[bs : bs + batch_size]
        cb = len(chunk)
        idxs = [x[0] for x in chunk]
        p_new_t = torch.stack([x[4] for x in chunk]).to(device)
        xp_new = (encoder(p_new_t) / std_v).reshape(cb, N_PROMPT, CELL_DIM)
        xa_gt = xa_all[idxs].to(device)
        xc_t = xp_all[[conf_idx[i] for i in idxs]].to(device)
        tok_t = a_all[idxs].to(device)

        sig = _extract_batch_signals(
            encoder, core, assessor, ar_dec, xa_gt, xp_new, xc_t, tok_t,
            use_ar_loo=use_ar_loo, k_samples=4, rng_seed=seed + bs,
        )
        for bi, (orig_i, old_h, new_h, h_cells, p_new) in enumerate(chunk):
            labels = np.zeros(N_ANS, dtype=np.int32)
            for c in h_cells:
                labels[c] = 1
            rec = {k: v[bi].numpy() for k, v in sig.items() if k not in ("a", "z", "x_ans", "x_prompt", "mu")}
            rec["labels"] = labels
            rec["valid"] = av_all[orig_i].numpy().astype(bool)
            rec["feat_a"] = sig["a"][bi].numpy()
            rec["feat_z"] = sig["z"][bi].numpy()
            rec["feat_x"] = sig["x_ans"][bi].numpy()
            rec["feat_xp"] = sig["x_prompt"][bi].numpy()
            rec["feat_mu"] = sig["mu"][bi].numpy()
            rec["meta"] = {"old_h": old_h, "new_h": new_h, "h_cells": h_cells, "orig_i": orig_i}
            rec["p_new_ids"] = p_new.numpy()
            rec["a_seq"] = seq_all[orig_i].numpy()
            type_a_records.append(rec)

    # --- Type B: Draft-Swap (1 cell in real MAR draft replaced by a cell from another story) ---
    type_b_records: List[dict] = []
    for bs in range(0, n_tot, batch_size):
        be = min(n_tot, bs + batch_size)
        cb = be - bs
        xa_b = mu_draft_all[bs:be].clone()
        labels_b = np.zeros((cb, N_ANS), dtype=np.int32)
        for bi in range(cb):
            gi = bs + bi
            valid_cs = torch.where(av_all[gi])[0].tolist()
            if not valid_cs:
                continue
            bad_c = rng.choice(valid_cs)
            donor_i = (gi + rng.randint(1, max(1, n_tot - 1))) % n_tot
            donor_cs = torch.where(av_all[donor_i])[0].tolist()
            donor_c = rng.choice(donor_cs) if donor_cs else 0
            xa_b[bi, bad_c] = xa_all[donor_i, donor_c]
            labels_b[bi, bad_c] = 1

        xp_t = xp_all[bs:be].to(device)
        xc_t = xp_all[conf_idx[bs:be]].to(device)
        sig = _extract_batch_signals(
            encoder, core, assessor, ar_dec, xa_b.to(device), xp_t, xc_t, tok_ids=None,
            use_ar_loo=False, k_samples=4, rng_seed=seed + 10000 + bs,
        )
        for bi in range(cb):
            gi = bs + bi
            rec = {k: v[bi].numpy() for k, v in sig.items() if k not in ("a", "z", "x_ans", "x_prompt", "mu")}
            rec["labels"] = labels_b[bi]
            rec["valid"] = av_all[gi].numpy().astype(bool)
            rec["feat_a"] = sig["a"][bi].numpy()
            rec["feat_z"] = sig["z"][bi].numpy()
            rec["feat_x"] = sig["x_ans"][bi].numpy()
            rec["feat_xp"] = sig["x_prompt"][bi].numpy()
            rec["feat_mu"] = sig["mu"][bi].numpy()
            type_b_records.append(rec)

    # --- Type C: On-Policy Rollout Error (no artificial swap, real semantic error vs gold) ---
    cos_vals_valid = []
    per_story_cos = []
    for i in range(n_tot):
        c_sim = sem_slice_cos(mu_draft_all[i], xa_all[i]).numpy()
        per_story_cos.append(c_sim)
        vm = av_all[i].numpy().astype(bool)
        if vm.any():
            cos_vals_valid.append(c_sim[vm])
    all_cos_v = np.concatenate(cos_vals_valid)
    if rollout_cos_thr is None:
        # Bottom 25% semantic similarity cells on train_d4 define real rollout errors
        rollout_cos_thr = float(np.percentile(all_cos_v, 25.0))

    type_c_records: List[dict] = []
    for bs in range(0, n_tot, batch_size):
        be = min(n_tot, bs + batch_size)
        cb = be - bs
        xa_c = mu_draft_all[bs:be].to(device)
        xp_t = xp_all[bs:be].to(device)
        xc_t = xp_all[conf_idx[bs:be]].to(device)
        sig = _extract_batch_signals(
            encoder, core, assessor, ar_dec, xa_c, xp_t, xc_t, tok_ids=None,
            use_ar_loo=False, k_samples=4, rng_seed=seed + 20000 + bs,
        )
        for bi in range(cb):
            gi = bs + bi
            vm = av_all[gi].numpy().astype(bool)
            labels_c = (per_story_cos[gi] < rollout_cos_thr).astype(np.int32)
            rec = {k: v[bi].numpy() for k, v in sig.items() if k not in ("a", "z", "x_ans", "x_prompt", "mu")}
            rec["labels"] = labels_c
            rec["valid"] = vm
            rec["feat_a"] = sig["a"][bi].numpy()
            rec["feat_z"] = sig["z"][bi].numpy()
            rec["feat_x"] = sig["x_ans"][bi].numpy()
            rec["feat_xp"] = sig["x_prompt"][bi].numpy()
            rec["feat_mu"] = sig["mu"][bi].numpy()
            type_c_records.append(rec)

    # Benchmark per-story latency once on val split
    if split_name == "val" and len(a_meta) >= 1:
        b_sz = min(8, len(a_meta))
        idxs = [x[0] for x in a_meta[:b_sz]]
        xa_t = xa_all[idxs].to(device)
        xp_t = xp_all[idxs].to(device)
        xc_t = xp_all[[conf_idx[i] for i in idxs]].to(device)
        nm = torch.zeros((b_sz, N_ANS), dtype=torch.bool, device=device)
        nd = torch.zeros((b_sz,), dtype=torch.bool, device=device)
        yd = torch.ones((b_sz,), dtype=torch.bool, device=device)

        def _sync():
            if device.type == "cuda":
                torch.cuda.synchronize()

        # M0
        _sync(); t_s = time.perf_counter()
        for _ in range(5):
            z_b, vr_b, _ = core(xa_t, nm, xp_t, nd)
            assessor(z_b, xa_t, nm, vr_b)
        _sync(); lat_accum["m0"] = (time.perf_counter() - t_s) * 1000.0 / (5 * b_sz)

        # M1 (blind LOO, single prompt pass)
        idx_r = torch.arange(N_ANS, device=device)
        _sync(); t_s = time.perf_counter()
        for _ in range(3):
            xa_e = xa_t.unsqueeze(1).expand(b_sz, N_ANS, N_ANS, CELL_DIM).reshape(b_sz * N_ANS, N_ANS, CELL_DIM).clone()
            xp_e = xp_t.unsqueeze(1).expand(b_sz, N_ANS, N_PROMPT, CELL_DIM).reshape(b_sz * N_ANS, N_PROMPT, CELL_DIM)
            m_e = torch.zeros((b_sz, N_ANS, N_ANS), dtype=torch.bool, device=device)
            m_e[:, idx_r, idx_r] = True
            mf = m_e.reshape(b_sz * N_ANS, N_ANS)
            xa_e[mf] = 0.0
            _, _, mu_e = core(xa_e, mf, xp_e, torch.zeros((b_sz * N_ANS,), dtype=torch.bool, device=device))
            core.aux_mlm_logits_from_draft(mu_e.reshape(b_sz, N_ANS, N_ANS, CELL_DIM)[:, idx_r, idx_r, :])
        _sync(); lat_accum["m1"] = (time.perf_counter() - t_s) * 1000.0 / (3 * b_sz)

        # M3a (extra P_zero pass on top of M1)
        _sync(); t_s = time.perf_counter()
        for _ in range(3):
            xa_e = xa_t.unsqueeze(1).expand(b_sz, N_ANS, N_ANS, CELL_DIM).reshape(b_sz * N_ANS, N_ANS, CELL_DIM).clone()
            xp_e = xp_t.unsqueeze(1).expand(b_sz, N_ANS, N_PROMPT, CELL_DIM).reshape(b_sz * N_ANS, N_PROMPT, CELL_DIM)
            m_e = torch.zeros((b_sz, N_ANS, N_ANS), dtype=torch.bool, device=device)
            m_e[:, idx_r, idx_r] = True
            mf = m_e.reshape(b_sz * N_ANS, N_ANS)
            xa_e[mf] = 0.0
            core(xa_e, mf, xp_e, torch.zeros((b_sz * N_ANS,), dtype=torch.bool, device=device))
            core(xa_e, mf, xp_e, torch.ones((b_sz * N_ANS,), dtype=torch.bool, device=device))
        _sync(); lat_accum["m3a"] = (time.perf_counter() - t_s) * 1000.0 / (3 * b_sz)

        # M4 (K=4 masked runs)
        _sync(); t_s = time.perf_counter()
        for _ in range(5):
            for _k in range(4):
                rm = torch.rand((b_sz, N_ANS), device=device) < 0.35
                xk = xa_t.clone()
                xk[rm] = 0.0
                core(xk, rm, xp_t, nd)
        _sync(); lat_accum["m4"] = (time.perf_counter() - t_s) * 1000.0 / (5 * b_sz)

    elapsed = time.time() - t0
    print(
        f"[Dataset:{split_name}] A={len(type_a_records)} B={len(type_b_records)} C={len(type_c_records)} "
        f"rollout_cos_thr={rollout_cos_thr:.4f} ({elapsed:.1f}s)",
        flush=True,
    )
    return {"A": type_a_records, "B": type_b_records, "C": type_c_records}, rollout_cos_thr, lat_accum


# ---------------------------------------------------------------------------
# Training Helpers for M2a, M2b, M3b
# ---------------------------------------------------------------------------
def _stack_recs(recs: List[dict], include_loo: bool = False) -> Dict[str, torch.Tensor]:
    fa = torch.from_numpy(np.stack([r["feat_a"] for r in recs])).float()
    fz = torch.from_numpy(np.stack([r["feat_z"] for r in recs])).float()
    fx = torch.from_numpy(np.stack([r["feat_x"] for r in recs])).float()
    fxp = torch.from_numpy(np.stack([r["feat_xp"] for r in recs])).float()
    fmu = torch.from_numpy(np.stack([r["feat_mu"] for r in recs])).float()
    y = torch.from_numpy(np.stack([r["labels"] for r in recs])).float()
    v = torch.from_numpy(np.stack([r["valid"] for r in recs])).bool()

    rc_full = torch.from_numpy(np.stack([r["raw_cos_full"] for r in recs])).float().unsqueeze(-1)
    rc_sem = torch.from_numpy(np.stack([r["raw_cos_sem"] for r in recs])).float().unsqueeze(-1)
    parts = [fa, fz, fmu - fx, (fmu - fx).abs(), rc_full, rc_sem]
    if include_loo:
        for k in ("m1_cos_full", "m1_cos_sem", "m1_nll_aux", "m3a_cos_zero", "m3a_nll_zero", "m4_disagree", "m4_neg_margin"):
            parts.append(torch.from_numpy(np.stack([r[k] for r in recs])).float().unsqueeze(-1))
    mlp_in = torch.cat(parts, dim=-1)
    return {"a": fa, "z": fz, "x": fx, "xp": fxp, "mlp_in": mlp_in, "y": y, "v": v}


def train_and_score_detectors(
    train_sets: Dict[str, List[dict]],
    val_sets: Dict[str, List[dict]],
    device: torch.device,
    fraction: float = 1.0,
    epochs: int = 20,
    seed: int = 42,
) -> Tuple[Dict[str, Dict[str, List[np.ndarray]]], Dict[str, float], Dict[str, float]]:
    """Train M2a, M2b_pure, M2b_plus_loo, M3b on fraction of train_d4; return val scores, train AUROCs, param counts."""
    seed_everything(seed)
    rng = random.Random(seed)

    tr_all: List[dict] = []
    for key in ("A", "B", "C"):
        lst = list(train_sets[key])
        rng.shuffle(lst)
        k_take = max(4, int(round(len(lst) * fraction)))
        tr_all.extend(lst[:k_take])

    tr = _stack_recs(tr_all, include_loo=False)
    tr_loo = _stack_recs(tr_all, include_loo=True)
    va_by_t = {k: _stack_recs(val_sets[k], include_loo=False) for k in ("A", "B", "C")}
    va_loo_by_t = {k: _stack_recs(val_sets[k], include_loo=True) for k in ("A", "B", "C")}

    # Z-normalize mlp_in strictly on train
    mu_m = tr["mlp_in"][tr["v"]].mean(dim=0, keepdim=True)
    sd_m = tr["mlp_in"][tr["v"]].std(dim=0, keepdim=True).clamp_min(1e-4)
    mu_ml = tr_loo["mlp_in"][tr_loo["v"]].mean(dim=0, keepdim=True)
    sd_ml = tr_loo["mlp_in"][tr_loo["v"]].std(dim=0, keepdim=True).clamp_min(1e-4)

    pos_n = tr["y"][tr["v"]].sum().item()
    neg_n = (tr["v"].sum().item() - pos_n)
    pos_w = torch.tensor([max(1.0, min(15.0, neg_n / max(1.0, pos_n)))], device=device)

    def _fit_model(model: nn.Module, x_fn, lr: float, wd: float = 1e-2, ep: int = epochs) -> Tuple[float, Dict[str, List[np.ndarray]]]:
        model.to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
        N = tr["y"].shape[0]
        bs = 64
        for _ in range(ep):
            model.train()
            perm = torch.randperm(N)
            for s in range(0, N, bs):
                idx = perm[s : s + bs]
                logits = model(*x_fn(tr, tr_loo, idx, device))
                yt = tr["y"][idx].to(device)
                vt = tr["v"][idx].to(device)
                if not vt.any():
                    continue
                loss = F.binary_cross_entropy_with_logits(logits[vt], yt[vt], pos_weight=pos_w)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

        model.eval()
        with torch.no_grad():
            tr_sc_list, tr_y_list = [], []
            for s in range(0, N, bs * 2):
                idx = torch.arange(s, min(N, s + bs * 2))
                lg = torch.sigmoid(model(*x_fn(tr, tr_loo, idx, device))).cpu().numpy()
                tr_sc_list.append(lg[tr["v"][idx].numpy()])
                tr_y_list.append(tr["y"][idx].numpy()[tr["v"][idx].numpy()])
            tr_au = safe_auroc(np.concatenate(tr_y_list), np.concatenate(tr_sc_list))

            out_va: Dict[str, List[np.ndarray]] = {}
            for tk in ("A", "B", "C"):
                vt_d = va_by_t[tk]
                vtl_d = va_loo_by_t[tk]
                Nv = vt_d["y"].shape[0]
                preds = []
                for s in range(0, Nv, bs * 2):
                    idx = torch.arange(s, min(Nv, s + bs * 2))
                    lg = torch.sigmoid(model(*x_fn(vt_d, vtl_d, idx, device))).cpu().numpy()
                    preds.extend([lg[j] for j in range(lg.shape[0])])
                out_va[tk] = preds
        return tr_au, out_va

    # M2a: linear on a_i (257 params)
    m2a = nn.Linear(tr["a"].shape[-1], 1)
    class _LinWrap(nn.Module):
        def __init__(self, lin): super().__init__(); self.lin = lin
        def forward(self, a): return self.lin(a).squeeze(-1)
    tr_au_2a, sc_2a = _fit_model(_LinWrap(m2a), lambda d, dl, i, dv: (d["a"][i].to(dv),), lr=3e-3, wd=1e-2)

    # M2b_pure: TensionMLP without LOO features
    m2b_p = TensionMLP(in_dim=tr["mlp_in"].shape[-1], hidden=128, dropout=0.2)
    tr_au_2bp, sc_2bp = _fit_model(
        m2b_p, lambda d, dl, i, dv: (((d["mlp_in"][i] - mu_m) / sd_m).to(dv),), lr=1e-3, wd=2e-2
    )

    # M2b_plus_loo: TensionMLP WITH blind LOO + Anti-Echo + M4 features
    m2b_l = TensionMLP(in_dim=tr_loo["mlp_in"].shape[-1], hidden=128, dropout=0.2)
    tr_au_2bl, sc_2bl = _fit_model(
        m2b_l, lambda d, dl, i, dv: (((dl["mlp_in"][i] - mu_ml) / sd_ml).to(dv),), lr=1e-3, wd=2e-2
    )

    # M3b: Compact Cross-Attention FactChecker (< 3M params)
    m3b = CompactFactChecker(cell_dim=CELL_DIM, d_core=tr["z"].shape[-1], d_model=192, n_heads=4, n_layers=2, dropout=0.15)
    tr_au_3b, sc_3b = _fit_model(
        m3b,
        lambda d, dl, i, dv: (d["x"][i].to(dv), d["z"][i].to(dv), d["xp"][i].to(dv)),
        lr=8e-4, wd=2e-2, ep=epochs,
    )

    scores = {"M2a_linear": sc_2a, "M2b_mlp_pure": sc_2bp, "M2b_mlp_loo": sc_2bl, "M3b_fact_checker": sc_3b}
    tr_aurocs = {
        "M2a_linear": round(tr_au_2a, 4),
        "M2b_mlp_pure": round(tr_au_2bp, 4),
        "M2b_mlp_loo": round(tr_au_2bl, 4),
        "M3b_fact_checker": round(tr_au_3b, 4),
    }
    param_counts = {
        "M2a_linear": sum(p.numel() for p in m2a.parameters()),
        "M2b_mlp_pure": sum(p.numel() for p in m2b_p.parameters()),
        "M2b_mlp_loo": sum(p.numel() for p in m2b_l.parameters()),
        "M3b_fact_checker": sum(p.numel() for p in m3b.parameters()),
    }
    return scores, tr_aurocs, param_counts


def fit_ensemble(
    train_sets: Dict[str, List[dict]],
    val_sets: Dict[str, List[dict]],
    m3b_val_scores: Dict[str, List[np.ndarray]],
) -> Dict[str, List[np.ndarray]]:
    """Simple LogisticRegression ensemble over zero-shot signals (M1 + M3a + M4) calibrated per error type on train_d4."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    feat_keys = ["m0", "m1_cos_full", "m1_cos_sem", "m1_nll_aux", "m3a_cos_zero", "m3a_cos_conf", "m3a_nll_zero", "m3a_nll_conf", "m4_disagree", "m4_var", "m4_neg_margin", "m4_entropy"]
    out: Dict[str, List[np.ndarray]] = {}
    for tk in ("A", "B", "C"):
        X_tr, y_tr = [], []
        for r in train_sets[tk]:
            vm = r["valid"]
            if not vm.any():
                continue
            mat = np.stack([r[k][vm] for k in feat_keys], axis=-1)
            X_tr.append(mat)
            y_tr.append(r["labels"][vm])
        X_tr_a = np.concatenate(X_tr, axis=0)
        y_tr_a = np.concatenate(y_tr, axis=0)

        scaler = StandardScaler().fit(X_tr_a)
        clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=500)
        clf.fit(scaler.transform(X_tr_a), y_tr_a)

        preds = []
        for r in val_sets[tk]:
            mat = np.stack([r[k] for k in feat_keys], axis=-1)
            p = clf.predict_proba(scaler.transform(mat))[:, 1]
            preds.append(p)
        out[tk] = preds
    return out


# ---------------------------------------------------------------------------
# Post-Remask Repair Rate on Type A (Real Rewrite Test)
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_post_remask_repair(
    type_a_val: List[dict],
    method_scores: Dict[str, List[np.ndarray]],
    encoder: nn.Module,
    core: nn.Module,
    assessor: nn.Module,
    ar_dec: nn.Module,
    itos: List[str],
    std_v: float,
    device: torch.device,
    max_cases: int = 80,
) -> Dict[str, Dict[str, float]]:
    """Mask top-2 predicted cells per method, re-run core->assessor->ar_dec, check old_h gone / new_h present."""
    n_ev = min(max_cases, len(type_a_val))
    results: Dict[str, Dict[str, float]] = {}
    no_drop = torch.zeros((1,), dtype=torch.bool, device=device)

    for m_name, sc_list in method_scores.items():
        old_gone, new_hit, both_ok, hit_cell = 0, 0, 0, 0
        for i in range(n_ev):
            rec = type_a_val[i]
            vm = rec["valid"]
            sc = np.where(vm, sc_list[i], -1e9)
            k2 = min(2, int(vm.sum()))
            top2 = np.argsort(-sc, kind="mergesort")[:k2].tolist()
            h_cells = rec["meta"]["h_cells"]
            old_h = rec["meta"]["old_h"]
            new_h = rec["meta"]["new_h"]
            if any(c in h_cells for c in top2):
                hit_cell += 1

            rm_mask = torch.zeros((1, N_ANS), dtype=torch.bool, device=device)
            for c in top2:
                rm_mask[0, c] = True
            xa = torch.from_numpy(rec["feat_x"]).unsqueeze(0).to(device)
            xp = torch.from_numpy(rec["feat_xp"]).unsqueeze(0).to(device)
            z_rm, vref_rm, _ = core(xa, rm_mask, xp, no_drop)
            a_rm, _, _ = assessor(z_rm, xa, rm_mask, vref_rm)
            g_rm, _, _ = ar_dec.generate(z_rm, a_rm, temperature=0.0, use_amp=False)
            txt = poc2.decode_ids_to_text(g_rm[0].tolist(), itos)
            words = set(poc2.tokenize_story(txt))
            og = int(old_h not in words)
            nh = int(new_h in words)
            old_gone += og
            new_hit += nh
            both_ok += int(og and nh)

        denom = max(1, n_ev)
        results[m_name] = {
            "n_eval": n_ev,
            "hit_hero_cell_top2": round(hit_cell / denom, 4),
            "old_hero_removed": round(old_gone / denom, 4),
            "new_hero_present": round(new_hit / denom, 4),
            "full_repair_rate": round(both_ok / denom, 4),
        }
    return results


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Plan D PoC-D4: 4 Error Detection Methods")
    p.add_argument("--ckpt", type=str, default=str(PLAN_D_DIR / "output" / "exp_plan_d_poc2_ckpt.pt"))
    p.add_argument("--n-train", type=int, default=1200)
    p.add_argument("--n-val", type=int, default=300)
    p.add_argument("--min-val-hero", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--max-repair", type=int, default=80)
    p.add_argument("--use-ar-loo", action="store_true")
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--out-json", type=str, default=str(PLAN_D_DIR / "output" / "exp_plan_d_poc4_results.json"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(42)
    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[PoC-D4] Device={device}, smoke_test={args.smoke_test}, n_train={args.n_train}, n_val={args.n_val}", flush=True)

    encoder, core, assessor, ar_dec, itos, stoi, std_v, _ = load_frozen_poc2(Path(args.ckpt), device)

    n_tr = 60 if args.smoke_test else args.n_train
    n_va = 30 if args.smoke_test else args.n_val
    min_vh = 10 if args.smoke_test else args.min_val_hero
    ep = 4 if args.smoke_test else args.epochs
    max_rep = 6 if args.smoke_test else args.max_repair
    n_boot = 100 if args.smoke_test else 1000

    train_stories, val_stories = load_disjoint_stories(
        itos, stoi, n_train=n_tr, n_val=n_va, min_val_hero=min_vh, smoke_test=args.smoke_test
    )

    train_sets, thr_c, _ = build_split_dataset(
        train_stories, encoder, core, assessor, ar_dec, itos, stoi, std_v, device,
        batch_size=args.batch_size, use_ar_loo=False, seed=42, split_name="train", rollout_cos_thr=None,
    )
    val_sets, _, lat_ms = build_split_dataset(
        val_stories, encoder, core, assessor, ar_dec, itos, stoi, std_v, device,
        batch_size=args.batch_size, use_ar_loo=args.use_ar_loo, seed=142, split_name="val", rollout_cos_thr=thr_c,
    )

    # Zero-shot scores on val
    zs_keys = {
        "M0_baseline": "m0",
        "M1_loo_cos_full": "m1_cos_full",
        "M1_loo_cos_sem": "m1_cos_sem",
        "M1_loo_nll_aux": "m1_nll_aux",
        "M3a_anti_echo_cos_zero": "m3a_cos_zero",
        "M3a_anti_echo_cos_conf": "m3a_cos_conf",
        "M3a_anti_echo_nll_zero": "m3a_nll_zero",
        "M3a_anti_echo_nll_conf": "m3a_nll_conf",
        "M4_disagree": "m4_disagree",
        "M4_var": "m4_var",
        "M4_neg_margin": "m4_neg_margin",
        "M4_entropy": "m4_entropy",
    }
    if args.use_ar_loo:
        zs_keys["M1_loo_nll_ar"] = "m1_nll_ar"

    all_val_scores: Dict[str, Dict[str, List[np.ndarray]]] = {}
    for m_name, rk in zs_keys.items():
        all_val_scores[m_name] = {tk: [r[rk] for r in val_sets[tk]] for tk in ("A", "B", "C")}

    # Trainable detectors + Learning Curve (25% / 50% / 100%)
    fractions = [0.5, 1.0] if args.smoke_test else [0.25, 0.5, 1.0]
    learning_curve: Dict[str, Dict[str, dict]] = {}
    final_tr_auroc: Dict[str, float] = {}
    param_counts: Dict[str, int] = {}

    for frac in fractions:
        sc_f, tr_au_f, p_cnt = train_and_score_detectors(
            train_sets, val_sets, device=device, fraction=frac, epochs=ep, seed=42
        )
        f_key = f"{int(frac * 100)}pct"
        learning_curve[f_key] = {}
        for m_name, by_t in sc_f.items():
            m_a = eval_ranking_metrics(
                by_t["A"], [r["labels"] for r in val_sets["A"]], [r["valid"] for r in val_sets["A"]], n_boot=0
            )
            m_b = eval_ranking_metrics(
                by_t["B"], [r["labels"] for r in val_sets["B"]], [r["valid"] for r in val_sets["B"]], n_boot=0
            )
            m_c = eval_ranking_metrics(
                by_t["C"], [r["labels"] for r in val_sets["C"]], [r["valid"] for r in val_sets["C"]], n_boot=0
            )
            learning_curve[f_key][m_name] = {
                "train_auroc": tr_au_f[m_name],
                "val_A_auroc": m_a["auroc"],
                "val_A_remask2": m_a["remask_top2"],
                "val_B_auroc": m_b["auroc"],
                "val_C_auroc": m_c["auroc"],
                "val_mean_auroc": round(float(np.mean([m_a["auroc"], m_b["auroc"], m_c["auroc"]])), 4),
            }
        if frac == 1.0:
            for m_name, by_t in sc_f.items():
                all_val_scores[m_name] = by_t
            final_tr_auroc = tr_au_f
            param_counts = p_cnt

    # Ensemble over zero-shot signals
    ens_scores = fit_ensemble(train_sets, val_sets, all_val_scores["M3b_fact_checker"])
    all_val_scores["M_ens_zs"] = ens_scores

    # Full metrics matrix with 95% bootstrap CI
    metrics_table: Dict[str, Dict[str, dict]] = {}
    for m_name, by_t in all_val_scores.items():
        metrics_table[m_name] = {}
        for tk in ("A", "B", "C"):
            metrics_table[m_name][tk] = eval_ranking_metrics(
                by_t[tk],
                [r["labels"] for r in val_sets[tk]],
                [r["valid"] for r in val_sets[tk]],
                n_boot=n_boot,
                seed=42,
            )

    # Dataset sufficiency diagnostics
    suff_diag: Dict[str, dict] = {}
    for m_name in ("M2a_linear", "M2b_mlp_pure", "M2b_mlp_loo", "M3b_fact_checker"):
        lc_50 = learning_curve.get("50pct", {}).get(m_name, {})
        lc_100 = learning_curve.get("100pct", {}).get(m_name, {})
        slope_au = round(lc_100.get("val_mean_auroc", 0.0) - lc_50.get("val_mean_auroc", 0.0), 4)
        slope_r2 = round(lc_100.get("val_A_remask2", 0.0) - lc_50.get("val_A_remask2", 0.0), 4)
        gen_gap = round(final_tr_auroc[m_name] - lc_100.get("val_mean_auroc", 0.0), 4)
        ci_half_a = metrics_table[m_name]["A"]["remask_top2_ci_half"]
        need_more_train = bool(slope_au >= 0.02 or slope_r2 >= 0.03 or gen_gap >= 0.08)
        need_more_val = bool(ci_half_a >= 0.07)
        suff_diag[m_name] = {
            "slope_mean_auroc_50_to_100": slope_au,
            "slope_remask2_50_to_100": slope_r2,
            "train_val_gap_auroc": gen_gap,
            "val_A_remask2_ci_half": ci_half_a,
            "recommend_more_train": need_more_train,
            "recommend_more_val": need_more_val,
        }

    # Post-remask repair test on key methods
    repair_keys = ["M0_baseline", "M1_loo_cos_sem", "M1_loo_nll_aux", "M2a_linear", "M2b_mlp_pure", "M2b_mlp_loo", "M3a_anti_echo_nll_zero", "M3b_fact_checker", "M4_neg_margin", "M_ens_zs"]
    repair_input = {k: all_val_scores[k]["A"] for k in repair_keys if k in all_val_scores}
    repair_stats = evaluate_post_remask_repair(
        val_sets["A"], repair_input, encoder, core, assessor, ar_dec, itos, std_v, device, max_cases=max_rep
    )

    elapsed_s = time.time() - t_start
    print("\n================ PoC-D4 SUMMARY ================", flush=True)
    print(f"Elapsed: {elapsed_s:.1f}s | Device: {device} | Params(extra): {param_counts}", flush=True)
    print(f"Latency (ms/story): { {k: round(v, 3) for k, v in lat_ms.items()} }", flush=True)
    print(f"{'Method':26s} | {'A:AUROC':>7s} {'A:R@2':>7s} | {'B:AUROC':>7s} {'B:R@2':>7s} | {'C:AUROC':>7s} {'C:R@2':>7s}", flush=True)
    print("-" * 86, flush=True)
    for m_name in metrics_table:
        a, b, c = metrics_table[m_name]["A"], metrics_table[m_name]["B"], metrics_table[m_name]["C"]
        print(
            f"{m_name:26s} | {a['auroc']:7.3f} {a['remask_top2']*100:6.1f}% | "
            f"{b['auroc']:7.3f} {b['remask_top2']*100:6.1f}% | {c['auroc']:7.3f} {c['remask_top2']*100:6.1f}%",
            flush=True,
        )
    print("\n--- Dataset Sufficiency Diagnostics ---", flush=True)
    for m_name, d in suff_diag.items():
        print(f"  {m_name:20s}: slope_AU={d['slope_mean_auroc_50_to_100']:+.4f}, slope_R2={d['slope_remask2_50_to_100']:+.4f}, gap={d['train_val_gap_auroc']:+.4f}, CI_half={d['val_A_remask2_ci_half']:.4f}, more_train={d['recommend_more_train']}, more_val={d['recommend_more_val']}", flush=True)
    print("\n--- Post-Remask Repair (Type A) ---", flush=True)
    for m_name, r in repair_stats.items():
        print(f"  {m_name:26s}: hit2={r['hit_hero_cell_top2']*100:5.1f}% | old_gone={r['old_hero_removed']*100:5.1f}% | new_in={r['new_hero_present']*100:5.1f}% | full={r['full_repair_rate']*100:5.1f}%", flush=True)

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "device": str(device),
        "elapsed_sec": round(elapsed_s, 2),
        "config": {
            "n_train": n_tr,
            "n_val": n_va,
            "min_val_hero": min_vh,
            "epochs": ep,
            "rollout_cos_thr": round(thr_c, 4),
            "use_ar_loo": bool(args.use_ar_loo),
            "smoke_test": bool(args.smoke_test),
        },
        "n_records": {
            "train": {k: len(train_sets[k]) for k in ("A", "B", "C")},
            "val": {k: len(val_sets[k]) for k in ("A", "B", "C")},
        },
        "extra_params": param_counts,
        "latency_ms_per_story": {k: round(v, 3) for k, v in lat_ms.items()},
        "metrics": metrics_table,
        "learning_curve": learning_curve,
        "dataset_sufficiency": suff_diag,
        "post_remask_repair": repair_stats,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[Saved JSON to {out_path}]", flush=True)


if __name__ == "__main__":
    main()
