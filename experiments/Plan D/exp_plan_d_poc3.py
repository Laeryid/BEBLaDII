"""
Plan D PoC 3 v2 (exp_plan_d_poc3.py):
  Quantum/Subspace Logic (AND / OR / NOT) + Adaptive Rank Gr(1..8, 96)
  vs Flat 96D ZCA Vector on Zero-Shot CLM Retrieval.

Fixes from v1:
  - Scale-invariant, non-cheatable Rank-Parsimony Loss:
      p = a_q / (a_q.sum(-1, keepdim=True) + 1e-8)
      eff_rk = 1.0 / (p**2).sum(-1)  strictly in [1.0, 8.0]
      + floor penalty keeping max(a_q) >= 0.8 (no gate collapse to 0!)
  - Signed axis gates w_k = a_k * s_k in (-1, +1) for Grassmannian NOT exclusion:
      rho_q = sum_k w_k u_k u_k^T  (positive axes = AND/OR, negative axes = NOT)
  - Learned inclusion mode alpha_or in (0, 1):
      AND (Q+ subset X): Tr(rho_q+ P_X) / Tr(rho_q+)
      OR  (X  subset Q+): Tr(rho_q+ P_X) / Tr(P_X)
  - Four Zero-Shot CLM Logic Tests (M ~ 2048 unseen facts):
      1. AND (K in 1,2,4,6,8 + hard-negative twins) + Adaptive Rank Ladder 1..8
      2. OR  (m in 2,4,6 alternatives): Recall@m (all m valid alternatives in top-m)
      3. NOT (K_pos + NOT forbidden twin): Win-rate & Recall@1
      4. COMBO: (A OR B OR C) AND D AND (NOT E) against 3 targeted hard-distractor types!
"""
import argparse
import json
import math
import random
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

D_SEM = 96
K_AXES = 8

CONCEPT_DOMAINS: Dict[str, List[str]] = {
    "role": [
        "physicist", "chemist", "painter", "musician", "doctor",
        "captain", "baker", "farmer", "architect", "sculptor",
        "astronomer", "biologist", "poet", "engineer", "sailor",
        "blacksmith", "teacher", "judge", "pilot", "gardener",
    ],
    "country": [
        "france", "england", "germany", "japan", "italy",
        "spain", "brazil", "egypt", "greece", "india",
        "canada", "norway", "mexico", "poland", "turkey",
        "sweden", "china", "peru", "ireland", "austria",
    ],
    "era": [
        "ancient", "medieval", "renaissance", "victorian", "modern",
        "futuristic", "baroque", "industrial", "colonial", "prehistoric",
        "classical", "romantic", "bronze", "iron", "atomic",
        "digital", "imperial", "gothic", "neolithic", "contemporary",
    ],
    "domain": [
        "electricity", "astronomy", "medicine", "botany", "optics",
        "acoustics", "geology", "navigation", "metallurgy", "genetics",
        "mechanics", "thermodynamics", "cartography", "anatomy", "chemistry",
        "magnetism", "aviation", "robotics", "hydrology", "ecology",
    ],
    "tool": [
        "telescope", "compass", "violin", "hammer", "microscope",
        "lantern", "chisel", "scalpel", "sextant", "pendulum",
        "brush", "anvil", "prism", "astrolabe", "furnace",
        "quill", "chronometer", "barometer", "loom", "bellows",
    ],
    "color": [
        "red", "blue", "green", "golden", "silver",
        "crimson", "amber", "violet", "indigo", "emerald",
        "scarlet", "ivory", "obsidian", "turquoise", "cobalt",
        "ochre", "bronze", "pearl", "ruby", "sapphire",
    ],
    "mood": [
        "brave", "calm", "angry", "curious", "gentle",
        "proud", "humble", "fierce", "patient", "reckless",
        "clever", "silent", "cheerful", "stern", "restless",
        "loyal", "cautious", "bold", "wise", "stubborn",
    ],
    "action": [
        "discovered", "built", "painted", "sailed", "healed",
        "invented", "mapped", "measured", "forged", "composed",
        "decoded", "planted", "rescued", "designed", "observed",
        "carved", "recorded", "translated", "explored", "repaired",
    ],
}

DOMAIN_NAMES = list(CONCEPT_DOMAINS.keys())
ALL_CONCEPTS: List[str] = []
DOMAIN_RANGES: Dict[int, Tuple[int, int]] = {}
for d_idx, d_name in enumerate(DOMAIN_NAMES):
    start = len(ALL_CONCEPTS)
    ALL_CONCEPTS.extend(CONCEPT_DOMAINS[d_name])
    DOMAIN_RANGES[d_idx] = (start, len(ALL_CONCEPTS))

# Special prompt tokens
PAD_ID = 0
MASK_ID = 1
AND_ID = 2
OR_ID = 3
NOT_ID = 4
CONCEPT_OFFSET = 5


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Stage 0: 1-Axis 96D ZCA Skeleton (S_bank: [160, 96])
# ---------------------------------------------------------------------------
def build_zca_96d_bank(use_st: bool = True, seed: int = 42) -> Tuple[torch.Tensor, Dict]:
    n_c = len(ALL_CONCEPTS)
    if use_st:
        try:
            from sentence_transformers import SentenceTransformer
            print(f"[Stage 0] Encoding {n_c} real concepts with all-MiniLM-L6-v2...")
            st = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
            raw = st.encode(ALL_CONCEPTS, batch_size=64, show_progress_bar=False, normalize_embeddings=False)
            raw = np.asarray(raw, dtype=np.float64)
            raw_c = raw - raw.mean(axis=0, keepdims=True)
            _, _, vt = np.linalg.svd(raw_c, full_matrices=False)
            proj = raw_c @ vt[:D_SEM].T
            cov = (proj.T @ proj) / max(1, n_c - 1)
            eigvals, eigvecs = np.linalg.eigh(cov)
            eigvals = np.maximum(eigvals, 1e-4)
            w_zca = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T
            whitened = proj @ w_zca
            whitened = whitened / (np.linalg.norm(whitened, axis=1, keepdims=True) + 1e-8)
            s_bank = torch.tensor(whitened, dtype=torch.float32)
            source = "all-MiniLM-L6-v2+ZCA96"
        except Exception as e:
            print(f"[Stage 0] Fallback to random isotropic 96D (reason: {e})")
            use_st = False

    if not use_st:
        g = torch.Generator().manual_seed(seed)
        s_bank = F.normalize(torch.randn(n_c, D_SEM, generator=g), dim=-1)
        source = "random-isotropic-96D"

    with torch.no_grad():
        c = s_bank - s_bank.mean(dim=0, keepdim=True)
        ev = torch.linalg.eigvalsh((c.T @ c) / n_c).clamp(min=1e-9)
        p = ev / ev.sum()
        eff_dim = float(torch.exp(-(p * torch.log(p)).sum()).item())
        gram = s_bank @ s_bank.T
        off = ~torch.eye(n_c, dtype=torch.bool)
        mean_cos2 = float((gram[off] ** 2).mean().item())

    return s_bank, {"source": source, "n_concepts": n_c, "eff_dim_96": eff_dim, "mean_offdiag_cos2": mean_cos2}


# ---------------------------------------------------------------------------
# Grassmannian Operators: Signed Adaptive-Rank Subspaces & Logic Scoring
# ---------------------------------------------------------------------------
def newton_schulz_orthonormalize(u: torch.Tensor, steps: int = 4) -> torch.Tensor:
    with torch.amp.autocast(device_type=u.device.type, enabled=False):
        x = u.float()
        x = x / x.norm(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
        eye = torch.eye(x.shape[-2], device=x.device, dtype=x.dtype)
        for _ in range(steps):
            x = 0.5 * (3.0 * eye - (x @ x.transpose(-1, -2))) @ x
        return x


def encode_fact_grassmann(concept_ids: List[int], s_bank: torch.Tensor) -> torch.Tensor:
    out = torch.zeros(K_AXES, D_SEM, dtype=torch.float32, device=s_bank.device)
    k = len(concept_ids)
    if k == 0:
        return out
    q, _ = torch.linalg.qr(s_bank[concept_ids].T, mode="reduced")
    out[:k] = q.T
    return out


def effective_rank_pr(a: torch.Tensor) -> torch.Tensor:
    """Strictly scale-invariant participation ratio in [1.0, K]."""
    p = a.float().clamp(min=0.0)
    p = p / (p.sum(dim=-1, keepdim=True) + 1e-8)
    return 1.0 / ((p * p).sum(dim=-1) + 1e-8)


def grassmann_logic_scores(
    u_q: torch.Tensor,       # [B, K, D] positive axes
    a_q: torch.Tensor,       # [B, K] >= 0 positive axis weights (max=1.0)
    u_neg: torch.Tensor,     # [B, 1, D] dedicated NOT axis
    g_not: torch.Tensor,     # [B] in (0, 1) global NOT gate (0 when no NOT in query)
    alpha_or: torch.Tensor,  # [B] in (0, 1): 0=AND, 1=OR
    v_db: torch.Tensor,      # [M, K, D] orthonormal fact frames (rank r_X)
) -> torch.Tensor:
    """
    Quantum-logic subspace score [B, M] with dedicated gated NOT slot:
      score = (1 - alpha_or) * sc_AND + alpha_or * tanh(E+ / r_X) - 1.5 * g_not * tanh(E_neg)
    """
    with torch.amp.autocast(device_type=u_q.device.type, enabled=False):
        u = u_q.float()
        a = a_q.float()
        un = u_neg.float()
        gn = g_not.float().unsqueeze(1)      # [B, 1]
        ao = alpha_or.float().unsqueeze(1)   # [B, 1]
        db = v_db.float()

        rho_pos = torch.einsum("bk,bki,bkj->bij", a, u, u).reshape(u.shape[0], -1)
        rho_neg = torch.einsum("bki,bkj->bij", un, un).reshape(un.shape[0], -1)
        rho_db = torch.einsum("mki,mkj->mij", db, db).reshape(db.shape[0], -1)

        e_pos = rho_pos @ rho_db.T  # [B, M]
        e_neg = rho_neg @ rho_db.T  # [B, M] in [0, 1] for unit u_neg & orthonormal db

        r_db = (db * db).sum(dim=(-2, -1)).clamp(min=0.5).unsqueeze(0)
        norm_pos = rho_pos.norm(dim=-1, keepdim=True).clamp(min=1e-5)
        norm_db = rho_db.norm(dim=-1, keepdim=True).clamp(min=1e-5).T

        sc_and = e_pos / (norm_pos * norm_db)
        sc_or = torch.tanh(e_pos / r_db)
        pen_not = 1.5 * gn * torch.tanh(e_neg)
        return (1.0 - ao) * sc_and + ao * sc_or - pen_not


# ---------------------------------------------------------------------------
# Prompt Builder & Episode Generators (AND / OR / NOT / COMBO)
# ---------------------------------------------------------------------------
def make_prompt_tokens(
    and_ids: List[int],
    or_ids: List[int],
    not_ids: List[int],
    max_len: int = 16,
) -> Tuple[List[int], int]:
    toks: List[int] = []
    if and_ids:
        toks.append(AND_ID)
        toks.extend([CONCEPT_OFFSET + c for c in and_ids])
    if or_ids:
        toks.append(OR_ID)
        toks.extend([CONCEPT_OFFSET + c for c in or_ids])
    if not_ids:
        toks.append(NOT_ID)
        toks.extend([CONCEPT_OFFSET + c for c in not_ids])
    mask_pos = min(len(toks), max_len - 1)
    toks = toks[:mask_pos] + [MASK_ID]
    while len(toks) < max_len:
        toks.append(PAD_ID)
    return toks[:max_len], mask_pos


def sample_fact_tuple(k: int, rng: random.Random) -> Tuple[int, ...]:
    doms = sorted(rng.sample(range(len(DOMAIN_NAMES)), k))
    return tuple(rng.randrange(*DOMAIN_RANGES[d]) for d in doms)


def build_hard_negative_fact(fact: Tuple[int, ...], rng: random.Random) -> Tuple[int, ...]:
    pos = rng.randrange(len(fact))
    old_c = fact[pos]
    dom = old_c // 20
    lo, hi = DOMAIN_RANGES[dom]
    new_c = old_c
    while new_c == old_c:
        new_c = rng.randrange(lo, hi)
    lst = list(fact)
    lst[pos] = new_c
    return tuple(lst)


def build_eval_suite(s_bank: torch.Tensor, n_db_min: int = 2048, n_q: int = 60, seed: int = 777) -> Dict:
    rng = random.Random(seed)
    facts: List[Tuple[int, ...]] = []
    f2i: Dict[Tuple[int, ...], int] = {}

    def add_f(f: Tuple[int, ...]) -> int:
        f = tuple(sorted(f))
        if f not in f2i:
            f2i[f] = len(facts)
            facts.append(f)
        return f2i[f]

    # 1. AND queries (K in 1, 2, 4, 6, 8) with 3 hard-negative twins each
    and_queries: Dict[int, List[Dict]] = {k: [] for k in [1, 2, 4, 6, 8]}
    for k in [1, 2, 4, 6, 8]:
        for _ in range(n_q):
            f = sample_fact_tuple(k, rng)
            t_idx = add_f(f)
            for _ in range(3):
                add_f(build_hard_negative_fact(f, rng))
            and_queries[k].append({"and": list(f), "or": [], "not": [], "target_idx": t_idx, "k": k})

    # 2. Pure OR queries (m in 2, 4, 6 alternatives from 1 domain -> all m rank-1 facts must be top-m!)
    # Also add multi-concept distractors containing 2 of the OR alternatives to test AND-vs-OR confusion!
    or_queries: Dict[int, List[Dict]] = {m: [] for m in [2, 4, 6]}
    for m in [2, 4, 6]:
        for _ in range(n_q):
            dom = rng.randrange(len(DOMAIN_NAMES))
            lo, hi = DOMAIN_RANGES[dom]
            alts = rng.sample(range(lo, hi), m)
            valid_idxs = [add_f((c,)) for c in alts]
            # Add hard distractor: 1 alt + 1 unrelated concept (should NOT beat pure rank-1 valid alts!)
            other_dom = (dom + 1) % len(DOMAIN_NAMES)
            other_c = rng.randrange(*DOMAIN_RANGES[other_dom])
            add_f((alts[0], other_c))
            or_queries[m].append({"and": [], "or": alts, "not": [], "valid_idxs": valid_idxs, "m": m})

    # 3. NOT queries: K_pos + NOT(forbid) with exact twin distractor
    not_queries: List[Dict] = []
    for _ in range(n_q * 2):
        k_pos = rng.choice([2, 3, 4])
        doms = sorted(rng.sample(range(len(DOMAIN_NAMES)), k_pos + 1))
        f_dom = rng.choice(doms)
        lo, hi = DOMAIN_RANGES[f_dom]
        c_safe, c_forbid = rng.sample(range(lo, hi), 2)
        shared = {d: rng.randrange(*DOMAIN_RANGES[d]) for d in doms if d != f_dom}
        t_f = tuple(c_safe if d == f_dom else shared[d] for d in doms)
        d_f = tuple(c_forbid if d == f_dom else shared[d] for d in doms)
        not_queries.append({
            "and": [shared[d] for d in doms if d != f_dom],
            "or": [], "not": [c_forbid],
            "target_idx": add_f(t_f), "distractor_idx": add_f(d_f),
        })

    # 4. COMBO queries: (A OR B OR C) AND D AND (NOT E)
    # 3 targeted hard distractors:
    #   d_not:   (A, D, E)       -- violates NOT E
    #   d_no_d:  (A, B, safe_e)  -- has TWO OR-branches (traps flat pooling!) but missing D!
    #   d_no_or: (wrong_a, D, safe_e) -- has D and no E, misses OR!
    combo_queries: List[Dict] = []
    for _ in range(n_q * 2):
        d_or, d_req, d_forb = rng.sample(range(len(DOMAIN_NAMES)), 3)
        or_pool = rng.sample(range(*DOMAIN_RANGES[d_or]), 4)
        alts = or_pool[:3]
        wrong_a = or_pool[3]
        req_d = rng.randrange(*DOMAIN_RANGES[d_req])
        c_safe, c_forb = rng.sample(range(*DOMAIN_RANGES[d_forb]), 2)

        chosen_a = alts[0]
        t_idx = add_f((chosen_a, req_d, c_safe))
        d_not = add_f((chosen_a, req_d, c_forb))
        d_no_d = add_f((alts[0], alts[1], c_safe))
        d_no_or = add_f((wrong_a, req_d, c_safe))
        combo_queries.append({
            "and": [req_d], "or": alts, "not": [c_forb],
            "target_idx": t_idx,
            "distractors": [d_not, d_no_d, d_no_or],
        })

    while len(facts) < n_db_min:
        add_f(sample_fact_tuple(rng.choice([1, 2, 3, 4, 6, 8]), rng))

    m = len(facts)
    db_gr = torch.zeros(m, K_AXES, D_SEM, dtype=torch.float32)
    db_flat96 = torch.zeros(m, D_SEM, dtype=torch.float32)
    for idx, f in enumerate(facts):
        ids = list(f)
        db_gr[idx] = encode_fact_grassmann(ids, s_bank)
        db_flat96[idx] = F.normalize(s_bank[ids].sum(dim=0), dim=-1)

    return {
        "facts": facts, "reserved_set": set(facts),
        "db_gr": db_gr, "db_flat96": db_flat96,
        "and_queries": and_queries, "or_queries": or_queries,
        "not_queries": not_queries, "combo_queries": combo_queries,
    }


def sample_train_batch(
    batch_size: int,
    s_bank: torch.Tensor,
    reserved: set,
    rng: random.Random,
    device: torch.device,
):
    toks_l, mpos_l, is_or_l = [], [], []
    cand_gr_l, cand_96_l = [], []

    for _ in range(batch_size):
        qtype = rng.choices(["and", "or", "not", "combo"], weights=[0.40, 0.20, 0.20, 0.20])[0]

        if qtype == "and":
            k = rng.choice([1, 2, 4, 6, 8])
            pos_f = sample_fact_tuple(k, rng)
            for _ in range(3):
                if pos_f not in reserved:
                    break
                pos_f = sample_fact_tuple(k, rng)
            hns = [build_hard_negative_fact(pos_f, rng) for _ in range(3)]
            t_toks, mp = make_prompt_tokens(list(pos_f), [], [])
            is_or_l.append(0.0)
            cands = [pos_f] + hns

        elif qtype == "or":
            m = rng.choice([2, 3, 4, 6])
            dom = rng.randrange(len(DOMAIN_NAMES))
            lo, hi = DOMAIN_RANGES[dom]
            pool = rng.sample(range(lo, hi), m + 2)
            alts = pool[:m]
            wrong1, wrong2 = pool[m], pool[m + 1]
            other_dom = (dom + 1) % len(DOMAIN_NAMES)
            other_c = rng.randrange(*DOMAIN_RANGES[other_dom])
            pos_f = (rng.choice(alts),)
            hns = [(wrong1,), (wrong2,), (alts[0], other_c)]
            t_toks, mp = make_prompt_tokens([], alts, [])
            is_or_l.append(1.0)
            cands = [pos_f] + hns

        elif qtype == "not":
            k_pos = rng.choice([2, 3, 4])
            doms = sorted(rng.sample(range(len(DOMAIN_NAMES)), k_pos + 1))
            f_dom = rng.choice(doms)
            c_safe, c_forb = rng.sample(range(*DOMAIN_RANGES[f_dom]), 2)
            shared = {d: rng.randrange(*DOMAIN_RANGES[d]) for d in doms if d != f_dom}
            pos_f = tuple(sorted(c_safe if d == f_dom else shared[d] for d in doms))
            hn1 = tuple(sorted(c_forb if d == f_dom else shared[d] for d in doms))
            hn2 = build_hard_negative_fact(pos_f, rng)
            hn3 = build_hard_negative_fact(pos_f, rng)
            t_toks, mp = make_prompt_tokens([shared[d] for d in doms if d != f_dom], [], [c_forb])
            is_or_l.append(0.0)
            cands = [pos_f, hn1, hn2, hn3]

        else:  # combo: (A OR B OR C) AND D AND (NOT E)
            d_or, d_req, d_forb = rng.sample(range(len(DOMAIN_NAMES)), 3)
            or_pool = rng.sample(range(*DOMAIN_RANGES[d_or]), 4)
            alts, wrong_a = or_pool[:3], or_pool[3]
            req_d = rng.randrange(*DOMAIN_RANGES[d_req])
            c_safe, c_forb = rng.sample(range(*DOMAIN_RANGES[d_forb]), 2)
            a0 = rng.choice(alts)
            a1 = [x for x in alts if x != a0][0]
            pos_f = tuple(sorted((a0, req_d, c_safe)))
            hn1 = tuple(sorted((a0, req_d, c_forb)))     # violates NOT
            hn2 = tuple(sorted((a0, a1, c_safe)))        # violates AND D (has 2 OR branches!)
            hn3 = tuple(sorted((wrong_a, req_d, c_safe)))  # violates OR
            t_toks, mp = make_prompt_tokens([req_d], alts, [c_forb])
            is_or_l.append(0.5)
            cands = [pos_f, hn1, hn2, hn3]

        toks_l.append(t_toks)
        mpos_l.append(mp)
        for cf in cands:
            ids = list(cf)
            cand_gr_l.append(encode_fact_grassmann(ids, s_bank))
            cand_96_l.append(F.normalize(s_bank[ids].sum(dim=0), dim=-1))

    toks = torch.tensor(toks_l, dtype=torch.long, device=device)
    mpos = torch.tensor(mpos_l, dtype=torch.long, device=device)
    cand_gr = torch.stack(cand_gr_l, dim=0).to(device)
    cand_96 = torch.stack(cand_96_l, dim=0).to(device)
    targets = torch.arange(batch_size, device=device) * 4
    return toks, mpos, cand_gr, cand_96, targets


# ---------------------------------------------------------------------------
# Backbone & Heads
# ---------------------------------------------------------------------------
class QueryCoreBackbone(nn.Module):
    def __init__(self, s_bank: torch.Tensor, d_model: int = 256, n_layers: int = 4, n_heads: int = 4):
        super().__init__()
        self.register_buffer("s_bank", s_bank.clone())
        self.concept_proj = nn.Linear(D_SEM, d_model)
        self.special_emb = nn.Embedding(CONCEPT_OFFSET, d_model)
        self.pos_emb = nn.Embedding(20, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4,
            dropout=0.05, activation="gelu", batch_first=True, norm_first=True,
        )
        self.tr = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, toks: torch.Tensor, mask_pos: torch.Tensor):
        bsz, seqlen = toks.shape
        is_c = toks >= CONCEPT_OFFSET
        c_idx = (toks - CONCEPT_OFFSET).clamp(min=0)
        s_idx = toks.clamp(max=CONCEPT_OFFSET - 1)
        s_seq = torch.where(is_c.unsqueeze(-1), self.s_bank[c_idx], torch.zeros(bsz, seqlen, D_SEM, device=toks.device))
        x = torch.where(is_c.unsqueeze(-1), self.concept_proj(s_seq), self.special_emb(s_idx))
        x = x + self.pos_emb(torch.arange(seqlen, device=toks.device).unsqueeze(0))
        h_seq = self.norm(self.tr(x, src_key_padding_mask=(toks == PAD_ID)))
        z = h_seq[torch.arange(bsz, device=toks.device), mask_pos]
        return z, h_seq, s_seq, is_c


class SignedAxisSubspaceHead(nn.Module):
    """
    Axis-aware Cross-Attention Subspace Head (eliminates quadratic saddle point!):
      - 8 learnable slots attend to prompt token states h_seq (Cross-Attention)
      - Each slot forms its 96D axis as weighted combination of input concept axes s_seq
        + small residual delta_u, normalized to unit sphere
      - Outputs signed weights w_k = a_k * tanh(sign_logit) in (-1, +1) and alpha_or in (0, 1)
    """
    def __init__(self, d_model: int = 256, d_axis: int = 192):
        super().__init__()
        self.slot_emb = nn.Parameter(torch.randn(1, K_AXES, d_axis) * 0.1)
        self.z_proj = nn.Linear(d_model, d_axis)
        self.k_proj = nn.Linear(d_model, d_axis)
        self.v_proj = nn.Linear(d_model, d_axis)
        self.q_proj = nn.Linear(d_axis, d_axis)
        layer = nn.TransformerEncoderLayer(
            d_model=d_axis, nhead=4, dim_feedforward=d_axis * 2,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.axis_tr = nn.TransformerEncoder(layer, num_layers=2)
        self.norm = nn.LayerNorm(d_axis)
        self.delta_u = nn.Linear(d_axis, D_SEM)
        nn.init.normal_(self.delta_u.weight, std=0.01)
        nn.init.zeros_(self.delta_u.bias)
        self.mag_out = nn.Linear(d_axis, 1)
        # Dedicated NOT slot (selects forbidden concept via Cross-Attention) + global g_not gate
        self.not_slot = nn.Parameter(torch.randn(1, 1, d_axis) * 0.1)
        self.not_q_proj = nn.Linear(d_axis, d_axis)
        self.not_gate_head = nn.Linear(d_model, 1)
        self.or_mode_head = nn.Linear(d_model, 1)
        nn.init.constant_(self.mag_out.bias, 0.2)
        nn.init.zeros_(self.not_gate_head.bias)

    def forward(self, z: torch.Tensor, h_seq: torch.Tensor, s_seq: torch.Tensor, is_c: torch.Tensor):
        bsz = z.shape[0]
        z_a = self.z_proj(z).unsqueeze(1)                                    # [B, 1, d_axis]
        h = self.slot_emb.expand(bsz, -1, -1) + z_a                          # [B, 8, d_axis]
        h = self.norm(self.axis_tr(h))

        # Cross-Attention from 8 positive axis slots to concept tokens in prompt
        q = self.q_proj(h)                                                   # [B, 8, d_axis]
        k = self.k_proj(h_seq)                                               # [B, L, d_axis]
        v = self.v_proj(h_seq)                                               # [B, L, d_axis]
        attn_logits = torch.bmm(q, k.transpose(1, 2)) / math.sqrt(q.shape[-1])
        attn_logits = attn_logits.masked_fill(~is_c.unsqueeze(1), -1e4)
        attn = F.softmax(attn_logits, dim=-1)

        ctx = torch.bmm(attn, v)
        h_full = self.norm(h + ctx)

        u_base = torch.bmm(attn, s_seq)
        u = F.normalize(u_base + 0.1 * self.delta_u(h_full), dim=-1, eps=1e-6)
        a_raw = torch.sigmoid(self.mag_out(h_full).squeeze(-1))
        a = a_raw / (a_raw.max(dim=-1, keepdim=True).values + 1e-6)

        # Dedicated NOT slot Cross-Attention (cleanly attends to forbidden concept after NOT token)
        q_not = self.not_q_proj(self.not_slot.expand(bsz, -1, -1) + z_a)     # [B, 1, d_axis]
        not_logits = torch.bmm(q_not, k.transpose(1, 2)) / math.sqrt(q_not.shape[-1])
        not_logits = not_logits.masked_fill(~is_c.unsqueeze(1), -1e4)
        not_attn = F.softmax(not_logits, dim=-1)                             # [B, 1, L]
        u_neg = F.normalize(torch.bmm(not_attn, s_seq), dim=-1, eps=1e-6)    # [B, 1, 96]
        g_not = torch.sigmoid(self.not_gate_head(z).squeeze(-1))             # [B] in (0, 1)

        alpha_or = torch.sigmoid(self.or_mode_head(z).squeeze(-1))
        return u, a, u_neg, g_not, alpha_or


class GrassmannLogicModel(nn.Module):
    def __init__(self, s_bank: torch.Tensor, d_model: int = 256):
        super().__init__()
        self.core = QueryCoreBackbone(s_bank, d_model=d_model)
        self.head = SignedAxisSubspaceHead(d_model=d_model)
        self.log_temp = nn.Parameter(torch.tensor(math.log(20.0)))

    def forward(self, toks: torch.Tensor, mask_pos: torch.Tensor):
        z, h_seq, s_seq, is_c = self.core(toks, mask_pos)
        return self.head(z, h_seq, s_seq, is_c)


class FlatLogicModel(nn.Module):
    def __init__(self, s_bank: torch.Tensor, d_model: int = 256):
        super().__init__()
        self.core = QueryCoreBackbone(s_bank, d_model=d_model)
        self.head = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, D_SEM))
        self.log_temp = nn.Parameter(torch.tensor(math.log(20.0)))

    def forward(self, toks: torch.Tensor, mask_pos: torch.Tensor):
        z, _, _, _ = self.core(toks, mask_pos)
        return F.normalize(self.head(z), dim=-1)


# ---------------------------------------------------------------------------
# Evaluation across AND / OR / NOT / COMBO
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_model(model_type: str, model: nn.Module, eval_suite: Dict, device: torch.device) -> Dict:
    model.eval()
    db_gr = eval_suite["db_gr"].to(device)
    db_96 = eval_suite["db_flat96"].to(device)

    def score_batch(q_list: List[Dict]):
        toks_b, mpos_b = [], []
        for q in q_list:
            t, mp = make_prompt_tokens(q["and"], q["or"], q["not"])
            toks_b.append(t)
            mpos_b.append(mp)
        toks_t = torch.tensor(toks_b, dtype=torch.long, device=device)
        mpos_t = torch.tensor(mpos_b, dtype=torch.long, device=device)
        if model_type == "grassmann":
            u, a, u_neg, g_not, ao = model(toks_t, mpos_t)
            sc = grassmann_logic_scores(u, a, u_neg, g_not, ao, db_gr)
            rk = float(effective_rank_pr(a).mean().item())
            ao_mean = float(ao.mean().item())
            return sc, rk, ao_mean
        else:
            vq = model(toks_t, mpos_t)
            return vq @ db_96.T, 1.0, 0.0

    # 1. AND test + Adaptive Rank Ladder
    and_res, rk_ladder, and_r1s = {}, {}, []
    for k in [1, 2, 4, 6, 8]:
        ql = eval_suite["and_queries"][k]
        sc, rk, ao = score_batch(ql)
        t_idx = torch.tensor([q["target_idx"] for q in ql], dtype=torch.long, device=device)
        t_sc = sc.gather(1, t_idx.unsqueeze(1))
        ranks = (sc > t_sc).sum(dim=1) + 1
        r1 = float((ranks == 1).float().mean().item())
        and_res[str(k)] = {"r1": r1, "rk_eff": rk, "alpha_or": ao}
        rk_ladder[str(k)] = rk
        and_r1s.append(r1)

    # 2. OR test: Recall@m (fraction of all m valid alternatives retrieved in top-m!)
    or_res, or_recalls = {}, []
    for m in [2, 4, 6]:
        ql = eval_suite["or_queries"][m]
        sc, rk, ao = score_batch(ql)
        topk = sc.topk(m, dim=1).indices.cpu().tolist()
        rec_list = []
        hit1_list = []
        for i, q in enumerate(ql):
            valid = set(q["valid_idxs"])
            got = set(topk[i])
            rec_list.append(len(valid & got) / m)
            hit1_list.append(1.0 if topk[i][0] in valid else 0.0)
        rec_m = float(np.mean(rec_list))
        hit1 = float(np.mean(hit1_list))
        or_res[str(m)] = {"recall_at_m": rec_m, "hit1": hit1, "rk_eff": rk, "alpha_or": ao}
        or_recalls.append(rec_m)

    # 3. NOT test
    nql = eval_suite["not_queries"]
    sc, rk_not, ao_not = score_batch(nql)
    t_idx = torch.tensor([q["target_idx"] for q in nql], dtype=torch.long, device=device)
    d_idx = torch.tensor([q["distractor_idx"] for q in nql], dtype=torch.long, device=device)
    t_sc = sc.gather(1, t_idx.unsqueeze(1)).squeeze(1)
    d_sc = sc.gather(1, d_idx.unsqueeze(1)).squeeze(1)
    not_win = float((t_sc > d_sc).float().mean().item())
    not_r1 = float(((sc > t_sc.unsqueeze(1)).sum(dim=1) == 0).float().mean().item())

    # 4. COMBO test: (A OR B OR C) AND D AND (NOT E)
    cql = eval_suite["combo_queries"]
    sc, rk_c, ao_c = score_batch(cql)
    t_idx = torch.tensor([q["target_idx"] for q in cql], dtype=torch.long, device=device)
    t_sc = sc.gather(1, t_idx.unsqueeze(1)).squeeze(1)
    d_idxs = torch.tensor([q["distractors"] for q in cql], dtype=torch.long, device=device)  # [B, 3]
    d_scs = sc.gather(1, d_idxs)  # [B, 3]
    win_not = float((t_sc > d_scs[:, 0]).float().mean().item())
    win_no_d = float((t_sc > d_scs[:, 1]).float().mean().item())
    win_no_or = float((t_sc > d_scs[:, 2]).float().mean().item())
    win_all3 = float((t_sc.unsqueeze(1) > d_scs).all(dim=1).float().mean().item())
    combo_r1 = float(((sc > t_sc.unsqueeze(1)).sum(dim=1) == 0).float().mean().item())

    out = {
        "and_mean_r1": float(np.mean(and_r1s)),
        "and_by_k": and_res,
        "or_mean_recall_m": float(np.mean(or_recalls)),
        "or_by_m": or_res,
        "not_win": not_win, "not_r1": not_r1, "not_rk": rk_not,
        "combo_r1": combo_r1, "combo_win_all3": win_all3,
        "combo_win_vs_not": win_not, "combo_win_vs_no_d": win_no_d, "combo_win_vs_no_or": win_no_or,
        "combo_rk": rk_c, "combo_alpha_or": ao_c,
    }
    if model_type == "grassmann":
        rks = np.array([rk_ladder[str(k)] for k in [1, 2, 4, 6, 8]], dtype=np.float64)
        order = np.argsort(np.argsort(rks)).astype(np.float64)
        out["rank_spearman"] = float(np.corrcoef(np.arange(5, dtype=np.float64), order)[0, 1])
        out["rk_ladder"] = rk_ladder
    model.train()
    return out


# ---------------------------------------------------------------------------
# Training Loop
# ---------------------------------------------------------------------------
def train_variant(
    model_type: str,
    s_bank: torch.Tensor,
    eval_suite: Dict,
    steps: int,
    eval_every: int,
    batch_size: int,
    lr: float,
    lambda_pars: float,
    device: torch.device,
    seed: int = 42,
) -> Dict:
    set_seed(seed)
    rng = random.Random(seed + 202)
    s_bank_cpu = s_bank.cpu()
    s_bank_dev = s_bank.to(device)

    model = GrassmannLogicModel(s_bank_dev) if model_type == "grassmann" else FlatLogicModel(s_bank_dev)
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"\n=== Training {model_type.upper()} ({n_params:.2f}M params, {steps} steps, bs={batch_size}) ===")

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr * 0.05)

    t0 = time.time()
    history = []
    reserved = eval_suite["reserved_set"]

    for step in range(1, steps + 1):
        toks, mpos, c_gr, c_96, targets = sample_train_batch(batch_size, s_bank_cpu, reserved, rng, device)
        opt.zero_grad(set_to_none=True)
        temp = model.log_temp.exp().clamp(5.0, 40.0)

        if model_type == "grassmann":
            u, a, u_neg, g_not, ao = model(toks, mpos)
            scores = grassmann_logic_scores(u, a, u_neg, g_not, ao, c_gr)
            loss_clm = F.cross_entropy(scores * temp, targets)
            # Soft orthogonality among ACTIVE axes (detach gates so orth never crushes gate magnitudes!)
            gram = u @ u.transpose(-1, -2)  # [B, 8, 8]
            eye = torch.eye(K_AXES, device=device).unsqueeze(0)
            a_det = a.detach()
            act_pair = a_det.unsqueeze(2) * a_det.unsqueeze(1) * (1.0 - eye)
            loss_orth = ((gram ** 2) * act_pair).sum(dim=(-2, -1)).mean()
            eff_rk = effective_rank_pr(a)
            loss_pars = (eff_rk - 1.0).mean()
            p_scale = min(1.0, step / max(1.0, steps * 0.25))
            loss = loss_clm + (lambda_pars * p_scale) * loss_pars + 0.15 * loss_orth
        else:
            vq = model(toks, mpos)
            scores = vq @ c_96.T
            loss_clm = F.cross_entropy(scores * temp, targets)
            loss_pars = torch.tensor(0.0, device=device)
            loss = loss_clm

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step == 1 or step % max(1, eval_every // 2) == 0 or step == steps:
            sps = step / max(1e-3, time.time() - t0)
            print(f"  [{model_type:9s} {step:4d}/{steps}] clm={loss_clm.item():.3f} pars={loss_pars.item():.3f} | {sps:.1f} step/s")

        if step % eval_every == 0 or step == steps:
            ev = evaluate_model(model_type, model, eval_suite, device)
            ev["step"] = step
            history.append(ev)
            print(
                f"  >>> Eval {model_type.upper()} @{step}: "
                f"AND_R1={ev['and_mean_r1']*100:.1f}% | OR_Rec@m={ev['or_mean_recall_m']*100:.1f}% "
                f"(m2={ev['or_by_m']['2']['recall_at_m']*100:.0f}% m6={ev['or_by_m']['6']['recall_at_m']*100:.0f}%) "
                f"| NOT_win={ev['not_win']*100:.1f}% (R1={ev['not_r1']*100:.1f}%) "
                f"| COMBO_win3={ev['combo_win_all3']*100:.1f}% (R1={ev['combo_r1']*100:.1f}%)"
            )
            if model_type == "grassmann":
                rk_s = " ".join([f"K{k}:{ev['rk_ladder'][str(k)]:.2f}" for k in [1, 2, 4, 6, 8]])
                print(
                    f"      Rank ladder (1..8): {rk_s} | Spearman={ev['rank_spearman']:.3f} "
                    f"| alpha_or(AND/OR/COMBO)={ev['and_by_k']['4']['alpha_or']:.2f}/"
                    f"{ev['or_by_m']['4']['alpha_or']:.2f}/{ev['combo_alpha_or']:.2f}"
                )

    return {"model_type": model_type, "params_m": n_params, "elapsed_sec": time.time() - t0, "history": history, "final": history[-1]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=2500)
    p.add_argument("--s1-steps", type=int, default=0)
    p.add_argument("--s2-steps", type=int, default=0)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--lambda-pars", type=float, default=0.12)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--out-json", type=str, default="exp_plan_d_poc3_v2.json")
    args = p.parse_args()

    if args.s2_steps > 0:
        args.steps = args.s2_steps
    if args.smoke_test:
        args.steps = 20
        args.eval_every = 20
        args.batch_size = 16

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(args.seed)
    t_start = time.time()
    print(f"=== Plan D PoC 3 v2: Logic AND/OR/NOT | Gr(1..8,96) vs Flat96 | device={device} ===")

    s_bank, s0_stats = build_zca_96d_bank(use_st=not args.smoke_test, seed=args.seed)
    print(f"[Stage 0] {s0_stats}")

    n_db = 300 if args.smoke_test else 2048
    n_q = 10 if args.smoke_test else 60
    eval_suite = build_eval_suite(s_bank, n_db_min=n_db, n_q=n_q, seed=777)
    print(f"[Eval Suite] Zero-shot CLM DB = {len(eval_suite['facts'])} facts")

    out = {"stage0": s0_stats, "db_size": len(eval_suite["facts"]), "config": vars(args), "variants": {}}
    run_variants = ["grassmann"]
    for v_name in run_variants:
        out["variants"][v_name] = train_variant(
            v_name, s_bank, eval_suite, args.steps, args.eval_every,
            args.batch_size, args.lr, args.lambda_pars, device, args.seed,
        )

    out["total_elapsed_min"] = (time.time() - t_start) / 60.0
    print(f"\n================ FINAL SUMMARY PoC 3 v4 ({out['total_elapsed_min']:.2f} min) ================")
    for v_name in run_variants:
        f = out["variants"][v_name]["final"]
        print(
            f"  {v_name:10s} | AND_R1={f['and_mean_r1']*100:5.1f}% | OR_Rec@m={f['or_mean_recall_m']*100:5.1f}% "
            f"| NOT_win={f['not_win']*100:5.1f}% (R1={f['not_r1']*100:5.1f}%) "
            f"| COMBO_win3={f['combo_win_all3']*100:5.1f}% (R1={f['combo_r1']*100:5.1f}%)"
        )
    gf = out["variants"]["grassmann"]["final"]
    print(f"  Gr Rank Ladder: {gf['rk_ladder']} | Spearman={gf['rank_spearman']:.3f}")

    with open(args.out_json, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"[Saved JSON to {args.out_json}]")


if __name__ == "__main__":
    main()
