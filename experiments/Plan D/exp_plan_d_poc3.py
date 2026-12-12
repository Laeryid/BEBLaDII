"""
Plan D PoC 3 (exp_plan_d_poc3.py):
  Adaptive-Rank Grassmannian Subspaces Gr(1..8, 96) ("1 axis = 1 simple concept")
  vs Flat 96D vs Flat 768D for Complex Multi-Attribute CLM Retrieval & NOT-Exclusion.

Core hypothesis tested:
  1. With weighted subspaces V = diag(sqrt(w)) U (w in [0,1]^8, U orthonormal via
     Newton-Schulz) + Rank-Parsimony L1 loss + Hard-Negative Contrastive CLM loss,
     the diffusion/concept core AUTOMATICALLY learns:
       - rk_eff ~ 1.0..1.5 for simple 1-concept queries,
       - rk_eff ~ 6.0..8.0 for complex 6..8-concept queries.
  2. On zero-shot CLM databases with HARD NEGATIVES (distractors matching K-1 of K
     attributes) and NOT-exclusion queries, Gr(1..8, 96) beats Flat 96D (and is
     benchmarked fairly against Flat 768D of equal float count 8*96).

Runs locally with --smoke-test (CPU) or on Colab T4 (~5-7 min).
"""
import argparse
import json
import math
import random
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

D_SEM = 96
K_AXES = 8
D_FLAT_BIG = D_SEM * K_AXES  # 768

# 8 semantic domains x 20 real English words = 160 real concepts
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
NOT_ID = 2
FIND_ID = 3
CONCEPT_OFFSET = 4
VOCAB_SIZE = CONCEPT_OFFSET + len(ALL_CONCEPTS)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Stage 0: Build 1-axis 96D ZCA Skeleton (S_bank: [N_concepts, 96])
# ---------------------------------------------------------------------------
def build_zca_96d_bank(use_st: bool = True, seed: int = 42) -> Tuple[torch.Tensor, Dict]:
    """Build 96D ZCA-whitened unit vectors (1 axis per concept)."""
    n_c = len(ALL_CONCEPTS)
    if use_st:
        try:
            from sentence_transformers import SentenceTransformer
            print(f"[Stage 0] Encoding {n_c} real concepts with all-MiniLM-L6-v2...")
            st = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
            raw = st.encode(ALL_CONCEPTS, batch_size=64, show_progress_bar=False, normalize_embeddings=False)
            raw = np.asarray(raw, dtype=np.float64)
            # PCA 384 -> 96
            raw_c = raw - raw.mean(axis=0, keepdims=True)
            _, _, vt = np.linalg.svd(raw_c, full_matrices=False)
            proj = raw_c @ vt[:D_SEM].T
            # Float32/64 ZCA whitening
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
        raw = torch.randn(n_c, D_SEM, generator=g)
        s_bank = F.normalize(raw, dim=-1)
        source = "random-isotropic-96D"

    # Measure geometry: eff_dim and mean off-diagonal cos^2
    with torch.no_grad():
        c = s_bank - s_bank.mean(dim=0, keepdim=True)
        cov = (c.T @ c) / n_c
        ev = torch.linalg.eigvalsh(cov).clamp(min=1e-9)
        p = ev / ev.sum()
        eff_dim = float(torch.exp(-(p * torch.log(p)).sum()).item())
        gram = s_bank @ s_bank.T
        off_mask = ~torch.eye(n_c, dtype=torch.bool)
        mean_cos2 = float((gram[off_mask] ** 2).mean().item())
        max_cos = float(gram[off_mask].abs().max().item())

    stats = {
        "source": source,
        "n_concepts": n_c,
        "eff_dim_96": eff_dim,
        "mean_offdiag_cos2": mean_cos2,
        "max_offdiag_abs_cos": max_cos,
    }
    return s_bank, stats


# ---------------------------------------------------------------------------
# Differentiable Orthonormalization (Newton-Schulz) & Grassmannian Metrics
# ---------------------------------------------------------------------------
def newton_schulz_orthonormalize(u: torch.Tensor, steps: int = 4) -> torch.Tensor:
    """
    Orthonormalize rows of U: [..., K, D] (K <= D) so U @ U^T -> I_K.
    Differentiable, fast on GPU, no SVD needed.
    """
    with torch.amp.autocast(device_type=u.device.type, enabled=False):
        x = u.float()
        # Scale by spectral norm bound (Frobenius norm / sqrt(K) or Frobenius norm)
        norm = x.norm(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
        x = x / norm
        eye = torch.eye(x.shape[-2], device=x.device, dtype=x.dtype)
        for _ in range(steps):
            a = x @ x.transpose(-1, -2)
            x = 0.5 * (3.0 * eye - a) @ x
        return x


def encode_fact_grassmann(concept_ids: List[int], s_bank: torch.Tensor) -> torch.Tensor:
    """
    Encode a fact of K in [1..8] concepts into V in R^{8 x 96}:
      first K rows = orthonormalized span of s_bank[concept_ids], remaining 8-K rows = 0.
    Exact rank = K.
    """
    k = len(concept_ids)
    out = torch.zeros(K_AXES, D_SEM, dtype=torch.float32, device=s_bank.device)
    if k == 0:
        return out
    vecs = s_bank[concept_ids]  # [k, 96]
    # QR orthonormalization on rows: transpose -> [96, k] -> Q [96, k]
    q, _ = torch.linalg.qr(vecs.T, mode="reduced")
    out[:k] = q.T
    return out


def effective_rank_from_weights(w: torch.Tensor) -> torch.Tensor:
    """
    Effective rank (exp of Shannon entropy of squared singular values / weights w_k).
    w: [..., K] >= 0. Returns [...].
    """
    p = w.float().clamp(min=0.0)
    s = p.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    p = (p / s).clamp(min=1e-9)
    ent = -(p * torch.log(p)).sum(dim=-1)
    return torch.exp(ent)


def grassmann_inclusion_scores(v_q: torch.Tensor, v_db: torch.Tensor) -> torch.Tensor:
    """
    Compute asymmetric/normalized subspace inclusion score:
      score(q, k) = ||V_q V_k^T||_F^2 / (||V_q||_F^2 + eps) = Tr(rho_q rho_k) / Tr(rho_q).
    v_q:  [B, K, D]  (weighted frame: rows scaled by sqrt(w_i), so Tr(rho_q) = sum(w_i))
    v_db: [M, K, D]  (orthonormal frame of rank r_k: V_k V_k^T = I_{r_k})
    Returns: [B, M] in [0, 1].
    If all active axes of q lie inside span(V_k), score = 1.0 regardless of r_q and r_k!
    If 1 of K equal-weight axes of q is orthogonal to V_k, score drops to (K-1)/K.
    """
    with torch.amp.autocast(device_type=v_q.device.type, enabled=False):
        q = v_q.float()
        db = v_db.float()
        # Overlap: [B, M, K, K] via einsum -> Frobenius^2 [B, M]
        # Equivalent to Tr( (V_q^T V_q) (V_db^T V_db) ) = sum_{i,j} (v_{q,i} . v_{db,j})^2
        # Faster via flattened outer products: [B, D*D] @ [M, D*D]^T? D=96 => D^2=9216!
        # Even faster: rho_q = V_q^T V_q [B, 96, 96] -> [B, 9216], rho_db [M, 9216], single matmul!
        rho_q = torch.einsum("bki,bkj->bij", q, q).reshape(q.shape[0], -1)
        rho_db = torch.einsum("mki,mkj->mij", db, db).reshape(db.shape[0], -1)
        tr_q = (q * q).sum(dim=(-2, -1)).clamp(min=1e-6)  # [B]
        scores = (rho_q @ rho_db.T) / tr_q.unsqueeze(1)
        return scores


def grassmann_symmetric_scores(v_q: torch.Tensor, v_db: torch.Tensor) -> torch.Tensor:
    """
    Symmetric cosine-like Grassmannian score: Tr(rho_q rho_k) / sqrt(Tr(rho_q^2) Tr(rho_k^2)).
    Penalizes BOTH missing query attributes AND extra unmatched attributes in DB fact.
    """
    with torch.amp.autocast(device_type=v_q.device.type, enabled=False):
        q = v_q.float()
        db = v_db.float()
        rho_q = torch.einsum("bki,bkj->bij", q, q).reshape(q.shape[0], -1)
        rho_db = torch.einsum("mki,mkj->mij", db, db).reshape(db.shape[0], -1)
        nq = rho_q.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        ndb = rho_db.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        return (rho_q / nq) @ (rho_db / ndb).T


# ---------------------------------------------------------------------------
# Data Generator: Training Episodes & Zero-Shot Eval CLM Database
# ---------------------------------------------------------------------------
def sample_fact_tuple(k: int, rng: random.Random) -> Tuple[int, ...]:
    """Sample k concepts from k distinct domains (sorted by domain index)."""
    doms = sorted(rng.sample(range(len(DOMAIN_NAMES)), k))
    return tuple(rng.randrange(*DOMAIN_RANGES[d]) for d in doms)


def build_hard_negative_fact(fact: Tuple[int, ...], rng: random.Random) -> Tuple[int, ...]:
    """Create a twin fact that differs in EXACTLY 1 attribute (hard negative)."""
    pos = rng.randrange(len(fact))
    old_c = fact[pos]
    # Find domain of old_c
    dom = old_c // 20
    lo, hi = DOMAIN_RANGES[dom]
    new_c = old_c
    while new_c == old_c:
        new_c = rng.randrange(lo, hi)
    lst = list(fact)
    lst[pos] = new_c
    return tuple(lst)


def build_eval_suite(
    s_bank: torch.Tensor,
    proj_768: torch.Tensor,
    n_db_base: int = 1024,
    n_queries_per_k: int = 80,
    seed: int = 777,
):
    """
    Build a ZERO-SHOT eval CLM database (~2048 facts) and query sets for:
      - Standard multi-attribute queries: K in [1, 2, 4, 6, 8]
      - NOT-exclusion queries: K_pos in [3, 5], 1 forbidden attribute
    Returns db_facts, db_gr, db_flat96, db_flat768, queries_by_k, not_queries, reserved_set.
    """
    rng = random.Random(seed)
    facts_list: List[Tuple[int, ...]] = []
    fact_to_idx: Dict[Tuple[int, ...], int] = {}

    def add_fact(f: Tuple[int, ...]) -> int:
        if f not in fact_to_idx:
            fact_to_idx[f] = len(facts_list)
            facts_list.append(f)
        return fact_to_idx[f]

    # 1. Queries by K = 1, 2, 4, 6, 8 (each target gets 3 hard-negative twins in DB!)
    queries_by_k: Dict[int, List[Dict]] = {k: [] for k in [1, 2, 4, 6, 8]}
    for k in [1, 2, 4, 6, 8]:
        for _ in range(n_queries_per_k):
            f = sample_fact_tuple(k, rng)
            t_idx = add_fact(f)
            # Add 3 hard negative twins differing in 1 attribute
            for _ in range(3):
                hn = build_hard_negative_fact(f, rng)
                add_fact(hn)
            queries_by_k[k].append({
                "pos": list(f),
                "neg": None,
                "target_idx": t_idx,
                "k": k,
            })

    # 2. NOT-exclusion queries:
    # Target has K_pos + 1 attributes (e.g. 4 pos + 1 safe alt attribute in a 5th domain).
    # Distractor has the SAME K_pos attributes + 1 FORBIDDEN attribute in that 5th domain!
    # Query gives K_pos attributes + NOT(forbidden). Only target satisfies it!
    not_queries: List[Dict] = []
    for _ in range(120):
        k_pos = rng.choice([3, 5])
        doms = sorted(rng.sample(range(len(DOMAIN_NAMES)), k_pos + 1))
        forbid_dom_pos = rng.randrange(len(doms))
        forbid_dom = doms[forbid_dom_pos]
        lo, hi = DOMAIN_RANGES[forbid_dom]
        c_safe, c_forbid = rng.sample(range(lo, hi), 2)
        shared = {}
        for d in doms:
            if d != forbid_dom:
                shared[d] = rng.randrange(*DOMAIN_RANGES[d])
        target_f = tuple(c_safe if d == forbid_dom else shared[d] for d in doms)
        distractor_f = tuple(c_forbid if d == forbid_dom else shared[d] for d in doms)
        t_idx = add_fact(target_f)
        d_idx = add_fact(distractor_f)
        not_queries.append({
            "pos": [shared[d] for d in doms if d != forbid_dom],
            "neg": c_forbid,
            "target_idx": t_idx,
            "distractor_idx": d_idx,
            "k": k_pos,
        })

    # 3. Fill remaining DB up to ~2048 with diverse background facts
    while len(facts_list) < max(n_db_base, len(facts_list)):
        k = rng.choice([1, 2, 4, 6, 8])
        add_fact(sample_fact_tuple(k, rng))

    # Encode DB in all 3 representations
    m = len(facts_list)
    db_gr = torch.zeros(m, K_AXES, D_SEM, dtype=torch.float32)
    db_flat96 = torch.zeros(m, D_SEM, dtype=torch.float32)
    db_flat768 = torch.zeros(m, D_FLAT_BIG, dtype=torch.float32)
    s_bank_768 = F.normalize(s_bank @ proj_768, dim=-1)

    for idx, f in enumerate(facts_list):
        ids = list(f)
        db_gr[idx] = encode_fact_grassmann(ids, s_bank)
        db_flat96[idx] = F.normalize(s_bank[ids].sum(dim=0), dim=-1)
        db_flat768[idx] = F.normalize(s_bank_768[ids].sum(dim=0), dim=-1)

    return {
        "facts": facts_list,
        "reserved_set": set(facts_list),
        "db_gr": db_gr,
        "db_flat96": db_flat96,
        "db_flat768": db_flat768,
        "queries_by_k": queries_by_k,
        "not_queries": not_queries,
    }


def make_prompt_tokens(pos: List[int], neg: int = None, max_len: int = 12) -> Tuple[List[int], int]:
    """Encode query as [FIND, c_1, ..., c_k, (NOT, c_neg), MASK, PAD...]. Returns (tokens, mask_pos)."""
    toks = [FIND_ID] + [CONCEPT_OFFSET + c for c in pos]
    if neg is not None:
        toks.extend([NOT_ID, CONCEPT_OFFSET + neg])
    mask_pos = len(toks)
    toks.append(MASK_ID)
    while len(toks) < max_len:
        toks.append(PAD_ID)
    return toks[:max_len], mask_pos


def sample_train_batch(
    batch_size: int,
    s_bank: torch.Tensor,
    s_bank_768: torch.Tensor,
    reserved_set: set,
    rng: random.Random,
    device: torch.device,
):
    """
    Sample an episode batch of B queries (mix of K=1,2,4,6,8 + 20% NOT queries).
    For each query i, builds 1 positive fact + 3 hard negative facts (all unseen in eval!).
    """
    toks_list, mask_pos_list, k_list = [], [], []
    neg_ids = []  # -1 if no NOT
    has_not = []

    # Candidate pool for contrastive loss: [B, 1 + 3] = 4 per query + in-batch negatives!
    # Total candidates per batch: 4 * B
    cand_gr_list, cand_96_list, cand_768_list = [], [], []
    neg_c_list = []

    for _ in range(batch_size):
        is_not = (rng.random() < 0.20)
        if is_not:
            k_pos = rng.choice([2, 3, 4, 5])
            doms = sorted(rng.sample(range(len(DOMAIN_NAMES)), k_pos + 1))
            f_pos = rng.randrange(len(doms))
            f_dom = doms[f_pos]
            lo, hi = DOMAIN_RANGES[f_dom]
            c_safe, c_forbid = rng.sample(range(lo, hi), 2)
            shared = {d: rng.randrange(*DOMAIN_RANGES[d]) for d in doms if d != f_dom}
            pos_f = tuple(c_safe if d == f_dom else shared[d] for d in doms)
            hn1 = tuple(c_forbid if d == f_dom else shared[d] for d in doms)
            hn2 = build_hard_negative_fact(pos_f, rng)
            hn3 = build_hard_negative_fact(pos_f, rng)
            pos_ids = [shared[d] for d in doms if d != f_dom]
            t_toks, m_pos = make_prompt_tokens(pos_ids, neg=c_forbid)
            neg_c_list.append(c_forbid)
            has_not.append(True)
            k_eff = k_pos
        else:
            k_eff = rng.choice([1, 2, 4, 6, 8])
            pos_f = sample_fact_tuple(k_eff, rng)
            # Avoid exact eval facts
            tries = 0
            while pos_f in reserved_set and tries < 5:
                pos_f = sample_fact_tuple(k_eff, rng)
                tries += 1
            hn1 = build_hard_negative_fact(pos_f, rng)
            hn2 = build_hard_negative_fact(pos_f, rng)
            hn3 = build_hard_negative_fact(pos_f, rng)
            t_toks, m_pos = make_prompt_tokens(list(pos_f), neg=None)
            neg_c_list.append(0)
            has_not.append(False)

        toks_list.append(t_toks)
        mask_pos_list.append(m_pos)
        k_list.append(k_eff)

        for cf in (pos_f, hn1, hn2, hn3):
            ids = list(cf)
            cand_gr_list.append(encode_fact_grassmann(ids, s_bank))
            cand_96_list.append(F.normalize(s_bank[ids].sum(dim=0), dim=-1))
            cand_768_list.append(F.normalize(s_bank_768[ids].sum(dim=0), dim=-1))

    toks = torch.tensor(toks_list, dtype=torch.long, device=device)
    mask_pos = torch.tensor(mask_pos_list, dtype=torch.long, device=device)
    ks = torch.tensor(k_list, dtype=torch.float32, device=device)
    neg_c = torch.tensor(neg_c_list, dtype=torch.long, device=device)
    has_not_t = torch.tensor(has_not, dtype=torch.bool, device=device)

    cand_gr = torch.stack(cand_gr_list, dim=0).to(device)      # [4B, 8, 96]
    cand_96 = torch.stack(cand_96_list, dim=0).to(device)      # [4B, 96]
    cand_768 = torch.stack(cand_768_list, dim=0).to(device)    # [4B, 768]
    # Positive index for query i is 4*i
    targets = torch.arange(batch_size, device=device) * 4

    return toks, mask_pos, ks, neg_c, has_not_t, cand_gr, cand_96, cand_768, targets


# ---------------------------------------------------------------------------
# Shared Core Backbone + 3 Output Heads (Grassmann / Flat96 / Flat768)
# ---------------------------------------------------------------------------
class QueryCoreBackbone(nn.Module):
    """Bidirectional Transformer Core reading ZCA concept embeddings + special tokens."""
    def __init__(self, s_bank: torch.Tensor, d_model: int = 256, n_layers: int = 4, n_heads: int = 4):
        super().__init__()
        self.register_buffer("s_bank", s_bank.clone())  # [160, 96]
        self.concept_proj = nn.Linear(D_SEM, d_model)
        self.special_emb = nn.Embedding(CONCEPT_OFFSET, d_model)
        self.pos_emb = nn.Embedding(16, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4,
            dropout=0.05, activation="gelu", batch_first=True, norm_first=True,
        )
        self.tr = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, toks: torch.Tensor, mask_pos: torch.Tensor) -> torch.Tensor:
        bsz, seqlen = toks.shape
        is_concept = toks >= CONCEPT_OFFSET
        c_idx = (toks - CONCEPT_OFFSET).clamp(min=0)
        s_idx = toks.clamp(max=CONCEPT_OFFSET - 1)

        c_emb = self.concept_proj(self.s_bank[c_idx])
        s_emb = self.special_emb(s_idx)
        x = torch.where(is_concept.unsqueeze(-1), c_emb, s_emb)
        pos = torch.arange(seqlen, device=toks.device).unsqueeze(0)
        x = x + self.pos_emb(pos)
        pad_mask = (toks == PAD_ID)
        h = self.norm(self.tr(x, src_key_padding_mask=pad_mask))
        # Gather representation at [MASK] position
        z = h[torch.arange(bsz, device=toks.device), mask_pos]  # [B, d_model]
        return z


class AxisSubspaceHead(nn.Module):
    """
    Produces adaptive-rank weighted subspace V = diag(sqrt(w)) U in R^{8 x 96}:
      - 8 learnable axis slots attend to each other (AxisAttn) conditioned on z
      - U orthonormalized via Newton-Schulz (4 steps)
      - w = sigmoid(gate) in [0, 1]^8 controls active rank (1..8 axes)
    """
    def __init__(self, d_model: int = 256, d_axis: int = 192):
        super().__init__()
        self.slot_emb = nn.Parameter(torch.randn(1, K_AXES, d_axis) * 0.05)
        self.z_proj = nn.Linear(d_model, d_axis)
        layer = nn.TransformerEncoderLayer(
            d_model=d_axis, nhead=4, dim_feedforward=d_axis * 2,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.axis_tr = nn.TransformerEncoder(layer, num_layers=2)
        self.norm = nn.LayerNorm(d_axis)
        self.axis_out = nn.Linear(d_axis, D_SEM)
        self.gate_out = nn.Linear(d_axis, 1)
        # Initialize gates slightly open (~0.5) so gradients flow to all 8 axes initially
        nn.init.zeros_(self.gate_out.bias)

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz = z.shape[0]
        h = self.slot_emb.expand(bsz, -1, -1) + self.z_proj(z).unsqueeze(1)
        h = self.norm(self.axis_tr(h))
        raw_u = self.axis_out(h)                             # [B, 8, 96]
        u = newton_schulz_orthonormalize(raw_u, steps=4)     # [B, 8, 96], U U^T = I
        w = torch.sigmoid(self.gate_out(h).squeeze(-1))      # [B, 8] in (0, 1)
        v = u * torch.sqrt(w.clamp(min=1e-6)).unsqueeze(-1)  # [B, 8, 96]
        return v, u, w


class GrassmannCLMModel(nn.Module):
    def __init__(self, s_bank: torch.Tensor, d_model: int = 256):
        super().__init__()
        self.core = QueryCoreBackbone(s_bank, d_model=d_model)
        self.head = AxisSubspaceHead(d_model=d_model)
        self.log_temp = nn.Parameter(torch.tensor(math.log(20.0)))

    def forward(self, toks: torch.Tensor, mask_pos: torch.Tensor):
        z = self.core(toks, mask_pos)
        v, u, w = self.head(z)
        return v, u, w


class FlatCLMModel(nn.Module):
    def __init__(self, s_bank: torch.Tensor, out_dim: int, d_model: int = 256):
        super().__init__()
        self.core = QueryCoreBackbone(s_bank, d_model=d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, out_dim),
        )
        self.log_temp = nn.Parameter(torch.tensor(math.log(20.0)))

    def forward(self, toks: torch.Tensor, mask_pos: torch.Tensor):
        z = self.core(toks, mask_pos)
        return F.normalize(self.head(z), dim=-1)


# ---------------------------------------------------------------------------
# Evaluation on Zero-Shot CLM Database
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_model(
    model_type: str,
    model: nn.Module,
    eval_suite: Dict,
    s_bank: torch.Tensor,
    device: torch.device,
) -> Dict:
    model.eval()
    db_gr = eval_suite["db_gr"].to(device)
    db_96 = eval_suite["db_flat96"].to(device)
    db_768 = eval_suite["db_flat768"].to(device)
    s_bank_dev = s_bank.to(device)

    results = {"by_k": {}, "not_test": {}}
    all_r1, all_r5, all_mrr = [], [], []
    rk_by_k = {}

    for k, q_list in eval_suite["queries_by_k"].items():
        toks_b, mpos_b, targets_b = [], [], []
        for q in q_list:
            t, mp = make_prompt_tokens(q["pos"], neg=None)
            toks_b.append(t)
            mpos_b.append(mp)
            targets_b.append(q["target_idx"])
        toks_t = torch.tensor(toks_b, dtype=torch.long, device=device)
        mpos_t = torch.tensor(mpos_b, dtype=torch.long, device=device)
        targets_t = torch.tensor(targets_b, dtype=torch.long, device=device)

        if model_type == "grassmann":
            v_q, _, w_q = model(toks_t, mpos_t)
            scores = grassmann_symmetric_scores(v_q, db_gr)
            rk = float(effective_rank_from_weights(w_q).mean().item())
            w_sum = float(w_q.sum(dim=-1).mean().item())
            rk_by_k[k] = rk
        elif model_type == "flat96":
            v_q = model(toks_t, mpos_t)
            scores = v_q @ db_96.T
            rk, w_sum = 1.0, 1.0
        else:
            v_q = model(toks_t, mpos_t)
            scores = v_q @ db_768.T
            rk, w_sum = 1.0, 1.0

        # Rank of target
        target_scores = scores.gather(1, targets_t.unsqueeze(1))
        ranks = (scores > target_scores).sum(dim=1) + 1  # 1-indexed
        r1 = float((ranks == 1).float().mean().item())
        r5 = float((ranks <= 5).float().mean().item())
        mrr = float((1.0 / ranks.float()).mean().item())

        results["by_k"][str(k)] = {
            "r1": r1, "r5": r5, "mrr": mrr, "rk_eff": rk, "w_sum": w_sum,
        }
        all_r1.append(r1)
        all_r5.append(r5)
        all_mrr.append(mrr)

    # NOT-exclusion test
    nq_list = eval_suite["not_queries"]
    toks_b, mpos_b, targets_b, dist_b, neg_b = [], [], [], [], []
    for q in nq_list:
        t, mp = make_prompt_tokens(q["pos"], neg=q["neg"])
        toks_b.append(t)
        mpos_b.append(mp)
        targets_b.append(q["target_idx"])
        dist_b.append(q["distractor_idx"])
        neg_b.append(q["neg"])

    toks_t = torch.tensor(toks_b, dtype=torch.long, device=device)
    mpos_t = torch.tensor(mpos_b, dtype=torch.long, device=device)
    targets_t = torch.tensor(targets_b, dtype=torch.long, device=device)
    dist_t = torch.tensor(dist_b, dtype=torch.long, device=device)
    neg_t = torch.tensor(neg_b, dtype=torch.long, device=device)

    if model_type == "grassmann":
        v_q, _, w_q = model(toks_t, mpos_t)
        scores = grassmann_inclusion_scores(v_q, db_gr)
        # Also test explicit algebraic exclusion: subtract forbidden axis from query?
        # Here we measure what the learned query V_q itself achieves!
        s_neg = s_bank_dev[neg_t]  # [B, 96]
        proj_neg = (torch.einsum("bkd,bd->bk", v_q.float(), s_neg) ** 2).sum(dim=-1)
        tr_q = (v_q.float() ** 2).sum(dim=(-2, -1)).clamp(min=1e-6)
        neg_cos2 = float((proj_neg / tr_q).mean().item())
        not_rk = float(effective_rank_from_weights(w_q).mean().item())
    elif model_type == "flat96":
        v_q = model(toks_t, mpos_t)
        scores = v_q @ db_96.T
        s_neg = s_bank_dev[neg_t]
        neg_cos2 = float(((v_q * s_neg).sum(dim=-1) ** 2).mean().item())
        not_rk = 1.0
    else:
        v_q = model(toks_t, mpos_t)
        scores = v_q @ db_768.T
        neg_cos2 = 0.0
        not_rk = 1.0

    # Pairwise win rate: target_score > distractor_score (the exact NOT-twin!)
    t_sc = scores.gather(1, targets_t.unsqueeze(1)).squeeze(1)
    d_sc = scores.gather(1, dist_t.unsqueeze(1)).squeeze(1)
    not_win = float((t_sc > d_sc).float().mean().item())
    ranks = (scores > t_sc.unsqueeze(1)).sum(dim=1) + 1
    not_r1 = float((ranks == 1).float().mean().item())
    not_r5 = float((ranks <= 5).float().mean().item())

    results["not_test"] = {
        "r1": not_r1, "r5": not_r5, "win_vs_forbidden_twin": not_win,
        "neg_cos2": neg_cos2, "rk_eff": not_rk,
    }
    results["mean_r1"] = float(np.mean(all_r1))
    results["mean_r5"] = float(np.mean(all_r5))
    results["mean_mrr"] = float(np.mean(all_mrr))
    results["hard_k68_r1"] = float(0.5 * (results["by_k"]["6"]["r1"] + results["by_k"]["8"]["r1"]))

    if model_type == "grassmann":
        ks_arr = np.array([1, 2, 4, 6, 8], dtype=np.float64)
        rks_arr = np.array([rk_by_k[k] for k in [1, 2, 4, 6, 8]], dtype=np.float64)
        # Pearson & Spearman correlation between K and rk_eff
        r_order = np.argsort(np.argsort(rks_arr)).astype(np.float64)
        k_order = np.arange(len(ks_arr), dtype=np.float64)
        spearman = float(np.corrcoef(k_order, r_order)[0, 1])
        results["rank_spearman"] = spearman
        results["rk_ladder"] = {str(k): rk_by_k[k] for k in [1, 2, 4, 6, 8]}
    model.train()
    return results


# ---------------------------------------------------------------------------
# Training Loop for a Single Model Variant
# ---------------------------------------------------------------------------
def train_variant(
    model_type: str,
    s_bank: torch.Tensor,
    proj_768: torch.Tensor,
    eval_suite: Dict,
    steps: int,
    eval_every: int,
    batch_size: int,
    lr: float,
    lambda_parsimony: float,
    device: torch.device,
    seed: int = 42,
) -> Dict:
    set_seed(seed)
    rng = random.Random(seed + 101)
    s_bank_cpu = s_bank.cpu()
    s_bank_768_cpu = F.normalize(s_bank_cpu @ proj_768.cpu(), dim=-1)
    s_bank_dev = s_bank.to(device)

    if model_type == "grassmann":
        model = GrassmannCLMModel(s_bank_dev, d_model=256).to(device)
    elif model_type == "flat96":
        model = FlatCLMModel(s_bank_dev, out_dim=D_SEM, d_model=256).to(device)
    elif model_type == "flat768":
        model = FlatCLMModel(s_bank_dev, out_dim=D_FLAT_BIG, d_model=256).to(device)
    else:
        raise ValueError(model_type)

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"\n=== Training {model_type.upper()} ({n_params:.2f}M params, {steps} steps, bs={batch_size}) ===")

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr * 0.05)

    t0 = time.time()
    history = []
    reserved = eval_suite["reserved_set"]

    for step in range(1, steps + 1):
        toks, mpos, ks, neg_c, has_not, c_gr, c_96, c_768, targets = sample_train_batch(
            batch_size, s_bank_cpu, s_bank_768_cpu, reserved, rng, device
        )
        opt.zero_grad(set_to_none=True)
        temp = model.log_temp.exp().clamp(5.0, 40.0)

        if model_type == "grassmann":
            v_q, _, w_q = model(toks, mpos)
            # Symmetric score for standard queries (exact attribute match),
            # inclusion score for NOT queries (target has 1 extra safe attribute)
            sc_sym = grassmann_symmetric_scores(v_q, c_gr)
            sc_inc = grassmann_inclusion_scores(v_q, c_gr)
            scores = torch.where(has_not.unsqueeze(1), sc_inc, sc_sym)
            loss_clm = F.cross_entropy(scores * temp, targets)

            # Scale-invariant Rank-Parsimony Loss: Participation Ratio (sum w)^2 / sum(w^2) in [1, 8].
            # Cannot be cheated by shrinking all w_k equally; forces unused axes to 0!
            pr_rank = (w_q.sum(dim=-1) ** 2) / ((w_q ** 2).sum(dim=-1).clamp(min=1e-6))
            loss_pars = (pr_rank - 1.0).mean()

            # Explicit NOT-orthogonality loss when NOT is present
            if has_not.any():
                vq_n = v_q[has_not]
                s_neg = s_bank_dev[neg_c[has_not]]
                proj_neg = (torch.einsum("bkd,bd->bk", vq_n.float(), s_neg) ** 2).sum(dim=-1)
                tr_n = (vq_n.float() ** 2).sum(dim=(-2, -1)).clamp(min=1e-6)
                loss_not = (proj_neg / tr_n).mean()
            else:
                loss_not = torch.tensor(0.0, device=device)

            # Warmup parsimony weight over first 20% steps so model first learns retrieval
            p_scale = min(1.0, step / max(1.0, steps * 0.20))
            loss = loss_clm + (lambda_parsimony * p_scale) * loss_pars + 1.0 * loss_not
        elif model_type == "flat96":
            v_q = model(toks, mpos)
            scores = v_q @ c_96.T
            loss_clm = F.cross_entropy(scores * temp, targets)
            loss_pars = torch.tensor(0.0, device=device)
            if has_not.any():
                s_neg = s_bank_dev[neg_c[has_not]]
                loss_not = ((v_q[has_not] * s_neg).sum(dim=-1) ** 2).mean()
            else:
                loss_not = torch.tensor(0.0, device=device)
            loss = loss_clm + 1.0 * loss_not
        else:
            v_q = model(toks, mpos)
            scores = v_q @ c_768.T
            loss_clm = F.cross_entropy(scores * temp, targets)
            loss_pars = torch.tensor(0.0, device=device)
            if has_not.any():
                s_neg_768 = F.normalize(s_bank_dev[neg_c[has_not]] @ proj_768.to(device), dim=-1)
                loss_not = ((v_q[has_not] * s_neg_768).sum(dim=-1) ** 2).mean()
            else:
                loss_not = torch.tensor(0.0, device=device)
            loss = loss_clm + 1.0 * loss_not

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step == 1 or step % max(1, eval_every // 2) == 0 or step == steps:
            sps = step / max(1e-3, time.time() - t0)
            print(
                f"  [{model_type:9s} {step:4d}/{steps}] clm={loss_clm.item():.3f} "
                f"pars={loss_pars.item():.3f} not={loss_not.item():.3f} | {sps:.1f} step/s"
            )

        if step % eval_every == 0 or step == steps:
            ev = evaluate_model(model_type, model, eval_suite, s_bank_cpu, device)
            ev["step"] = step
            history.append(ev)
            r1_k = " ".join([f"K{k}={ev['by_k'][str(k)]['r1']*100:.1f}%" for k in [1, 2, 4, 6, 8]])
            line = (
                f"  >>> Eval {model_type.upper()} @{step}: MeanR1={ev['mean_r1']*100:.1f}% "
                f"| Hard(K6,8)={ev['hard_k68_r1']*100:.1f}% | {r1_k} "
                f"| NOT_win={ev['not_test']['win_vs_forbidden_twin']*100:.1f}% "
                f"(R1={ev['not_test']['r1']*100:.1f}%)"
            )
            print(line)
            if model_type == "grassmann":
                rk_str = " ".join([f"K{k}:{ev['rk_ladder'][str(k)]:.2f}" for k in [1, 2, 4, 6, 8]])
                print(
                    f"      Rank ladder (1..8): {rk_str} | Spearman={ev['rank_spearman']:.3f} "
                    f"| NOT_cos2={ev['not_test']['neg_cos2']:.4f}"
                )

    return {
        "model_type": model_type,
        "params_m": n_params,
        "elapsed_sec": time.time() - t0,
        "history": history,
        "final": history[-1],
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=2500)
    p.add_argument("--s1-steps", type=int, default=0, help="Launcher compatibility (unused)")
    p.add_argument("--s2-steps", type=int, default=0, help="Launcher alias for --steps")
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--lambda-parsimony", type=float, default=0.06)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--out-json", type=str, default="exp_plan_d_poc3_results.json")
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
    print(f"=== Plan D PoC 3: Adaptive-Rank Gr(1..8, 96) vs Flat96 vs Flat768 | device={device} ===")

    s_bank, s0_stats = build_zca_96d_bank(use_st=not args.smoke_test, seed=args.seed)
    print(f"[Stage 0] {s0_stats}")

    # Fixed random orthogonal-like projection 96 -> 768 for Flat768 baseline
    g = torch.Generator().manual_seed(args.seed + 555)
    proj_768 = torch.randn(D_SEM, D_FLAT_BIG, generator=g) / math.sqrt(D_SEM)

    n_db = 256 if args.smoke_test else 2048
    n_q = 12 if args.smoke_test else 80
    eval_suite = build_eval_suite(s_bank, proj_768, n_db_base=n_db, n_queries_per_k=n_q, seed=777)
    print(f"[Eval Suite] Zero-shot CLM DB size = {len(eval_suite['facts'])} facts (with hard-negative twins)")

    out = {
        "stage0": s0_stats,
        "db_size": len(eval_suite["facts"]),
        "config": vars(args),
        "variants": {},
    }

    for v_name in ["grassmann", "flat96", "flat768"]:
        res = train_variant(
            model_type=v_name,
            s_bank=s_bank,
            proj_768=proj_768,
            eval_suite=eval_suite,
            steps=args.steps,
            eval_every=args.eval_every,
            batch_size=args.batch_size,
            lr=args.lr,
            lambda_parsimony=args.lambda_parsimony,
            device=device,
            seed=args.seed,
        )
        out["variants"][v_name] = res

    out["total_elapsed_min"] = (time.time() - t_start) / 60.0
    print(f"\n================ FINAL SUMMARY PoC 3 ({out['total_elapsed_min']:.2f} min) ================")
    for v_name in ["grassmann", "flat96", "flat768"]:
        f = out["variants"][v_name]["final"]
        print(
            f"  {v_name:10s} | MeanR1={f['mean_r1']*100:5.1f}% | Hard(K6,8)={f['hard_k68_r1']*100:5.1f}% "
            f"| K1={f['by_k']['1']['r1']*100:5.1f}% K4={f['by_k']['4']['r1']*100:5.1f}% "
            f"K8={f['by_k']['8']['r1']*100:5.1f}% | NOT_win={f['not_test']['win_vs_forbidden_twin']*100:5.1f}% "
            f"(R1={f['not_test']['r1']*100:5.1f}%)"
        )
    gr_f = out["variants"]["grassmann"]["final"]
    print(f"  Gr(1..8,96) Rank Ladder: {gr_f['rk_ladder']} | Spearman={gr_f['rank_spearman']:.3f} | NOT_cos2={gr_f['not_test']['neg_cos2']:.4f}")

    with open(args.out_json, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"[Saved JSON to {args.out_json}]")


if __name__ == "__main__":
    main()
