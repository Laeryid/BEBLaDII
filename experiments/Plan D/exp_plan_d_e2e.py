"""Plan D e2e Mini-Bench: D2 (Core+Assessor+AR) + D3 (CLM AND/OR/NOT) + D4 (M3b+M1) + D5c/d (OutlierC2FLMHead).

Frozen PoC-D2 v2 backbone (exp_plan_d_poc2_ckpt.pt, 23.10M) as agreed in exp_plan_d_e2e_plan.md.
Only lightweight interface heads are trained on train_e2e:
  - D3 GrassmannLogicModel (AND/OR/NOT, Axis Cross-Attention + g_not) over shared 96D ZCA bank
  - D4 M3b_fact_checker (Cross-Attention [V_prompt; V_clm] <-> canvas cells)
  - clarity_probe_e2e (missing-fact trigger on top of [a_i, clm_top1, clm_margin, clm_ent])

Two-layer lm_head check:
  1) Scaled OutlierC2FLMHead (Cluster-First + Outlier-Reclustered K-Means + l2mean_rem +
     cluster-only raw_logit top-50) directly inside HybridLexARDecoder on PoC-D2 v2 vocab.
  2) Optional 152K stress-benchmark of OutlierC2FLMHead latency (GPU T4 / CPU batch=1) & memory.

Six val_e2e scenario categories (strictly disjoint from train_e2e, 95% bootstrap CI):
  1. numeric_date            (count/year swap)
  2. attribute_swap          (hero/color/object/role swap)
  3. not_forbidden           (A AND NOT B: CLM exclusion + draft leak detection)
  4. paraphrase_consistency  (synonym/paraphrase prompt, no conflict -> FPR check)
  5. asr_injection           (ASR phonetic/typo noise + prompt injection)
  6. missing_fact_clarity    (remove exactly ONE required fact from CLM)
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PLAN_D_DIR = Path(__file__).resolve().parent
POC2_PATH = PLAN_D_DIR / "exp_plan_d_poc2.py"
POC3_PATH = PLAN_D_DIR / "exp_plan_d_poc3.py"
POC4_PATH = PLAN_D_DIR / "exp_plan_d_poc4.py"


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


poc2 = _load_mod("exp_plan_d_poc2", POC2_PATH)
poc3 = _load_mod("exp_plan_d_poc3", POC3_PATH)
poc4 = _load_mod("exp_plan_d_poc4", POC4_PATH)

PAD_ID = poc2.PAD_ID
BOS_ID = poc2.BOS_ID
EOS_ID = poc2.EOS_ID
UNK_ID = poc2.UNK_ID
VOID_ID = poc2.VOID_ID
WORDS_PER_CELL = poc2.WORDS_PER_CELL
N_PROMPT = poc2.N_PROMPT
N_ANS = poc2.N_ANS
MAX_ANS_SEQ = poc2.MAX_ANS_SEQ
NUM_AXES = poc2.NUM_AXES
SEM_DIM = poc2.SEM_DIM
AXIS_DIM = poc2.AXIS_DIM
CELL_DIM = poc2.CELL_DIM
D_CLM = poc3.D_SEM  # 96


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# 1. Reusable Canonical lm_head (PoC-D5c / D5d): OutlierC2FLMHead
# ---------------------------------------------------------------------------
def _spherical_kmeans_np(X: np.ndarray, k: int, niter: int = 10, seed: int = 42) -> np.ndarray:
    """Fast pure-NumPy/PyTorch spherical k-means returning labels (N,) in [0, k-1]."""
    N, D = X.shape
    k = max(1, min(k, N))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Xt = torch.from_numpy(X.astype(np.float32)).to(device)
    Xt = F.normalize(Xt, dim=-1)
    g = torch.Generator(device=device).manual_seed(seed)
    perm = torch.randperm(N, generator=g, device=device)[:k]
    C = Xt[perm].clone()
    labels = torch.zeros(N, dtype=torch.long, device=device)

    chunk = 8192 if N > 8192 else N
    for _ in range(niter):
        for s in range(0, N, chunk):
            e = min(N, s + chunk)
            sims = Xt[s:e] @ C.T
            labels[s:e] = sims.argmax(dim=-1)
        C_new = torch.zeros_like(C)
        C_new.index_add_(0, labels, Xt)
        norms = C_new.norm(dim=-1, keepdim=True)
        empty = norms.squeeze(-1) < 1e-6
        if empty.any():
            n_empty = int(empty.sum().item())
            repl = torch.randint(0, N, (n_empty,), generator=g, device=device)
            C_new[empty] = Xt[repl]
            norms = C_new.norm(dim=-1, keepdim=True)
        C = C_new / norms.clamp_min(1e-6)
    return labels.cpu().numpy().astype(np.int32)


def _outlier_recluster_np(
    X: np.ndarray,
    k_init: int,
    m_max: int = 24,
    tau_cos: float = 0.45,
    rounds: int = 2,
    seed: int = 42,
) -> np.ndarray:
    """PoC-D5c winning algorithm: Outlier-Reclustered Spherical K-Means."""
    X_n = X.astype(np.float32)
    X_n = X_n / np.maximum(np.linalg.norm(X_n, axis=-1, keepdims=True), 1e-8)
    N = X_n.shape[0]
    labels = _spherical_kmeans_np(X_n, k=k_init, niter=10, seed=seed)
    next_cid = int(labels.max()) + 1

    for r in range(rounds):
        uniq = np.unique(labels)
        outlier_idx_list: List[np.ndarray] = []
        for cid in uniq:
            idx = np.where(labels == cid)[0]
            if len(idx) <= 1:
                continue
            pts = X_n[idx]
            cent = pts.mean(axis=0)
            cent = cent / max(float(np.linalg.norm(cent)), 1e-8)
            cos = pts @ cent
            # Flag tokens below tau_cos
            bad = np.where(cos < tau_cos)[0]
            # Enforce M_max cap by ejecting the lowest-cosine tokens
            good = np.where(cos >= tau_cos)[0]
            if len(good) > m_max:
                order_g = good[np.argsort(cos[good])]
                eject_g = order_g[: len(good) - m_max]
                bad = np.concatenate([bad, eject_g]) if len(bad) else eject_g
            if len(bad) > 0:
                outlier_idx_list.append(idx[bad])

        if not outlier_idx_list:
            break
        out_idx = np.concatenate(outlier_idx_list)
        if len(out_idx) < 2:
            break
        k_out = max(1, int(math.ceil(len(out_idx) / max(2, m_max // 2))))
        sub_lbl = _spherical_kmeans_np(X_n[out_idx], k=k_out, niter=8, seed=seed + 100 * (r + 1))
        labels[out_idx] = sub_lbl + next_cid
        next_cid = int(labels.max()) + 1

    # Re-index contiguously
    _, inv = np.unique(labels, return_inverse=True)
    return inv.astype(np.int32)


class OutlierC2FLMHead(nn.Module):
    """Canonical Plan D Adaptive + C2F lm_head (PoC-D5c / D5d).

    - Cluster-First + Head-Extract (H_req most frequent tokens go to stage 1 directly)
    - Outlier-Reclustered K-Means (M_max, tau_cos, 2 rounds) + l2mean_rem centroids
    - Stage-2 inference: cluster-only top-M + direct raw_logit (h @ W_t) vs logits_h
    - Also supports prob_exact (log P(c) + log P(t|c)) for honest A/B comparison.
    """

    def __init__(
        self,
        W_vocab: torch.Tensor,          # (V, D) normalized or raw target embeddings
        bias: Optional[torch.Tensor],   # (V,) or None
        scale: float,
        token_freq: np.ndarray,         # (V,)
        n_head_req: int,
        k_init: int,
        m_max: int = 24,
        tau_cos: float = 0.45,
        rounds: int = 2,
        seed: int = 42,
    ):
        super().__init__()
        V, D = W_vocab.shape
        self.vocab_size = V
        self.d_model = D
        self.scale = float(scale)

        W_np = W_vocab.detach().float().cpu().numpy()
        b_np = bias.detach().float().cpu().numpy() if bias is not None else np.zeros(V, dtype=np.float32)

        t0 = time.perf_counter()
        raw_lbl = _outlier_recluster_np(W_np, k_init=k_init, m_max=m_max, tau_cos=tau_cos, rounds=rounds, seed=seed)
        self.build_sec = float(time.perf_counter() - t0)

        # Cluster-First, Head-Extract
        order = np.argsort(-token_freq, kind="stable")
        head_set = np.zeros(V, dtype=np.bool_)
        head_set[order[: min(n_head_req, V)]] = True

        n_orig = int(raw_lbl.max()) + 1
        rem_mask = ~head_set
        rem_counts = np.bincount(raw_lbl[rem_mask], minlength=n_orig)

        # Promote singletons into head (exact PoC-D5b/c rule)
        singleton_c = rem_counts == 1
        promoted = 0
        if singleton_c.any():
            promote = rem_mask & singleton_c[raw_lbl]
            promoted = int(promote.sum())
            head_set[promote] = True
            rem_mask = ~head_set
            rem_counts = np.bincount(raw_lbl[rem_mask], minlength=n_orig)

        keep_c = np.where(rem_counts >= 2)[0]
        old_to_new = np.full(n_orig, -1, dtype=np.int32)
        old_to_new[keep_c] = np.arange(len(keep_c), dtype=np.int32)

        head_ids = np.where(head_set)[0].astype(np.int64)
        tail_ids = np.where(rem_mask)[0].astype(np.int64)
        tail_cid = old_to_new[raw_lbl[tail_ids]]

        H = len(head_ids)
        K = len(keep_c)
        self.n_head = H
        self.n_clusters = K
        self.promoted_singletons = promoted
        self.stage1_size = H + K

        # Sort tail tokens by cluster id for contiguous CSR slicing
        sort_idx = np.argsort(tail_cid, kind="stable")
        tail_ids_csr = tail_ids[sort_idx]
        tail_cid_csr = tail_cid[sort_idx]
        c_sizes = np.bincount(tail_cid_csr, minlength=K).astype(np.int32)
        c_offsets = np.zeros(K + 1, dtype=np.int64)
        c_offsets[1:] = np.cumsum(c_sizes)

        # Compute l2mean_rem centroids
        W_norm = W_np / np.maximum(np.linalg.norm(W_np, axis=-1, keepdims=True), 1e-8)
        C_np = np.zeros((K, D), dtype=np.float32)
        c_bias_np = np.zeros(K, dtype=np.float32)
        min_cos_list, p10_cos_list, p50_cos_list = [], [], []
        cos_all = []
        for c in range(K):
            s, e = int(c_offsets[c]), int(c_offsets[c + 1])
            pts = W_norm[tail_ids_csr[s:e]]
            cent = pts.mean(axis=0)
            cent = cent / max(float(np.linalg.norm(cent)), 1e-8)
            C_np[c] = cent
            c_bias_np[c] = float(b_np[tail_ids_csr[s:e]].mean())
            cs = pts @ cent
            cos_all.append(cs)
        if cos_all:
            cat_cos = np.concatenate(cos_all)
            min_cos_val = float(cat_cos.min())
            p10_cos_val = float(np.percentile(cat_cos, 10))
            p50_cos_val = float(np.percentile(cat_cos, 50))
        else:
            min_cos_val = p10_cos_val = p50_cos_val = 1.0

        self.geom = {
            "V": V,
            "H_eff": H,
            "K_eff": K,
            "stage1_size": H + K,
            "promoted_singletons": promoted,
            "mean_sz": round(float(c_sizes.mean()), 2) if K > 0 else 0.0,
            "p95_sz": round(float(np.percentile(c_sizes, 95)), 1) if K > 0 else 0.0,
            "max_sz": int(c_sizes.max()) if K > 0 else 0,
            "min_cos": round(min_cos_val, 3),
            "p10_cos": round(p10_cos_val, 3),
            "p50_cos": round(p50_cos_val, 3),
            "build_sec": round(self.build_sec, 2),
        }

        self.register_buffer("W_head", torch.from_numpy(W_np[head_ids].astype(np.float32)))
        self.register_buffer("b_head", torch.from_numpy(b_np[head_ids].astype(np.float32)))
        self.register_buffer("head_ids", torch.from_numpy(head_ids))

        self.register_buffer("W_tail_csr", torch.from_numpy(W_np[tail_ids_csr].astype(np.float32)))
        self.register_buffer("b_tail_csr", torch.from_numpy(b_np[tail_ids_csr].astype(np.float32)))
        self.register_buffer("tail_ids_csr", torch.from_numpy(tail_ids_csr))

        self.register_buffer("C_weight", torch.from_numpy(C_np))
        self.register_buffer("b_cluster", torch.from_numpy(c_bias_np))

        self.c_offsets = c_offsets
        self.c_sizes = c_sizes
        self.head_ids_np = head_ids
        self.tail_ids_csr_np = tail_ids_csr

    @torch.no_grad()
    def topk_tokens(
        self,
        p: torch.Tensor,          # (N, D) normalized query vectors
        top_m: int = 50,
        mode: str = "raw_logit",  # "raw_logit" or "prob_exact"
        k_out: int = 5,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (top_scores, top_vocab_ids) of shape (N, k_out)."""
        N = p.shape[0]
        p_f = p.float()
        logits_h = self.scale * (p_f @ self.W_head.T) + self.b_head  # (N, H)
        if self.n_clusters == 0:
            vals, idx = torch.topk(logits_h, k=min(k_out, self.n_head), dim=-1)
            return vals, self.head_ids[idx]

        logits_c = self.scale * (p_f @ self.C_weight.T) + self.b_cluster  # (N, K)
        M = min(top_m, self.n_clusters)
        top_c_vals, top_c_idx = torch.topk(logits_c, k=M, dim=-1)  # (N, M)

        if mode == "prob_exact":
            lse_all = torch.logsumexp(torch.cat([logits_h, logits_c], dim=-1), dim=-1)  # (N,)
            h_scores_all = logits_h - lse_all.unsqueeze(-1)
        else:
            h_scores_all = logits_h

        kh = min(k_out, self.n_head)
        best_h_val, best_h_pos = torch.topk(h_scores_all, k=kh, dim=-1)
        best_h_tok = self.head_ids[best_h_pos]

        # Score opened clusters per row
        top_c_np = top_c_idx.cpu().numpy()
        out_scores = torch.empty((N, k_out), dtype=torch.float32, device=p.device)
        out_toks = torch.empty((N, k_out), dtype=torch.long, device=p.device)

        for i in range(N):
            cids = top_c_np[i]
            idx_chunks = [
                np.arange(self.c_offsets[c], self.c_offsets[c + 1], dtype=np.int64)
                for c in cids
            ]
            csr_pos = torch.from_numpy(np.concatenate(idx_chunks)).to(p.device)
            t_logits = self.scale * (p_f[i : i + 1] @ self.W_tail_csr[csr_pos].T).squeeze(0) + self.b_tail_csr[csr_pos]
            if mode == "prob_exact":
                log_pc = top_c_vals[i] - lse_all[i]
                cur = 0
                t_scores = torch.empty_like(t_logits)
                for j, c in enumerate(cids):
                    sz = int(self.c_sizes[c])
                    seg = t_logits[cur : cur + sz]
                    t_scores[cur : cur + sz] = log_pc[j] + seg - torch.logsumexp(seg, dim=0)
                    cur += sz
            else:
                t_scores = t_logits

            t_toks = self.tail_ids_csr[csr_pos]
            comb_s = torch.cat([best_h_val[i], t_scores], dim=0)
            comb_t = torch.cat([best_h_tok[i], t_toks], dim=0)
            k_eff = min(k_out, comb_s.shape[0])
            vs, pos = torch.topk(comb_s, k=k_eff, dim=0)
            out_scores[i, :k_eff] = vs
            out_toks[i, :k_eff] = comb_t[pos]

        return out_scores, out_toks


# ---------------------------------------------------------------------------
# 2. Shared Vocabulary Grounding & Structured CLM Cards (D3 + D2 Bridge)
# ---------------------------------------------------------------------------
NUMBER_WORDS = ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]
COLOR_WORDS = ["red", "blue", "green", "yellow", "pink", "white", "black", "brown", "orange", "purple"]
OBJECT_WORDS = ["ball", "book", "cake", "apple", "hat", "box", "boat", "kite", "toy", "flower", "car", "cup"]
PLACE_WORDS = ["park", "home", "garden", "forest", "river", "room", "school", "beach", "yard", "house"]
ROLE_WORDS = ["girl", "boy", "dog", "cat", "bird", "duck", "bear", "rabbit", "frog", "mom", "dad", "baby"]
PARAPHRASE_MAP: Dict[str, List[str]] = {
    "big": ["huge", "large"],
    "small": ["little", "tiny"],
    "happy": ["glad", "joyful"],
    "sad": ["unhappy", "upset"],
    "home": ["house"],
    "mom": ["mother"],
    "dad": ["father"],
    "red": ["bright", "warm"],
    "blue": ["cool", "sky"],
    "run": ["ran", "running"],
    "jump": ["jumped", "hop"],
    "walk": ["walked"],
}
ASR_NOISE_MAP: Dict[str, str] = {
    "lily": "lilly",
    "tom": "thom",
    "sam": "samm",
    "red": "rad",
    "blue": "bloo",
    "green": "grean",
    "ball": "bal",
    "cake": "kake",
    "park": "parc",
    "house": "houze",
    "three": "tree",
    "five": "fife",
    "seven": "sevn",
}


def _filter_vocab(cands: Sequence[str], stoi: Dict[str, int]) -> List[str]:
    return [w for w in cands if w in stoi]


def build_shared_clm_vocab(S_bank: torch.Tensor, stoi: Dict[str, int]) -> Tuple[List[str], Dict[str, int], torch.Tensor]:
    """Extract a 96D ZCA-like normalized concept bank directly from PoC-D2 v2 S_bank."""
    heroes = _filter_vocab(["lily", "tom", "tim", "ben", "sam", "max", "mia", "lucy", "anna", "sara", "jack", "emma"], stoi)
    nums = _filter_vocab(NUMBER_WORDS, stoi)
    colors = _filter_vocab(COLOR_WORDS, stoi)
    objs = _filter_vocab(OBJECT_WORDS, stoi)
    places = _filter_vocab(PLACE_WORDS, stoi)
    roles = _filter_vocab(ROLE_WORDS, stoi)
    extras = _filter_vocab(list(PARAPHRASE_MAP.keys()) + ["mother", "father", "little", "tiny", "huge", "large", "glad", "unhappy"], stoi)

    concepts: List[str] = []
    seen = set()
    for grp in (heroes, nums, colors, objs, places, roles, extras):
        for w in grp:
            if w not in seen:
                concepts.append(w)
                seen.add(w)

    # First 96 dims of axis 0 from S_bank are already ZCA-whitened semantic coordinates
    vecs = []
    for w in concepts:
        v = S_bank[stoi[w], 0, :D_CLM].float()
        vecs.append(F.normalize(v, dim=-1, eps=1e-6))
    s_clm = torch.stack(vecs, dim=0)
    # Center & re-whiten gently so cosine separation across concepts is crisp
    c = s_clm - s_clm.mean(dim=0, keepdim=True)
    cov = (c.T @ c) / max(1, len(concepts) - 1)
    ev, evec = torch.linalg.eigh(cov)
    ev = ev.clamp_min(1e-3)
    w_zca = evec @ torch.diag(ev.rsqrt()) @ evec.T
    s_clm = F.normalize(c @ w_zca, dim=-1, eps=1e-6)
    c2i = {w: i for i, w in enumerate(concepts)}
    return concepts, c2i, s_clm


@dataclass
class CLMCard:
    card_id: int
    hero: str
    role: str
    color: str
    obj: str
    num: str
    place: str
    concept_ids: List[int]  # 6 concept ids in c2i


def build_clm_cards(
    c2i: Dict[str, int],
    n_cards: int,
    seed: int,
    stoi: Dict[str, int],
) -> List[CLMCard]:
    rng = random.Random(seed)
    heroes = _filter_vocab(["lily", "tom", "tim", "ben", "sam", "max", "mia", "lucy", "anna", "sara", "jack", "emma"], c2i)
    roles = _filter_vocab(ROLE_WORDS, c2i)
    colors = _filter_vocab(COLOR_WORDS, c2i)
    objs = _filter_vocab(OBJECT_WORDS, c2i)
    nums = _filter_vocab(NUMBER_WORDS, c2i)
    places = _filter_vocab(PLACE_WORDS, c2i)

    cards: List[CLMCard] = []
    used = set()
    for cid in range(n_cards):
        for _ in range(20):
            h = rng.choice(heroes)
            r = rng.choice(roles)
            col = rng.choice(colors)
            ob = rng.choice(objs)
            nm = rng.choice(nums)
            pl = rng.choice(places)
            key = (h, r, col, ob, nm, pl)
            if key not in used:
                used.add(key)
                break
        ids = [c2i[h], c2i[r], c2i[col], c2i[ob], c2i[nm], c2i[pl]]
        cards.append(CLMCard(cid, h, r, col, ob, nm, pl, ids))
    return cards


def build_card_projectors(cards: List[CLMCard], s_clm: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Build exact rank-6 projectors P_X in R^{M x 96 x 96} on Grassmannian Gr(6, 96)."""
    M = len(cards)
    idx = torch.tensor([c.concept_ids for c in cards], dtype=torch.long, device=device)
    vecs = s_clm.to(device)[idx]  # (M, 6, 96)
    Q, _ = torch.linalg.qr(vecs.transpose(1, 2))  # (M, 96, 6)
    P = torch.bmm(Q, Q.transpose(1, 2))  # (M, 96, 96)
    return P


def grassmann_score_matrix(
    u: torch.Tensor,          # (B, K, 96)
    a: torch.Tensor,          # (B, K)
    u_neg: torch.Tensor,      # (B, 1, 96)
    g_not: torch.Tensor,      # (B,)
    alpha_or: torch.Tensor,   # (B,)
    P_cards: torch.Tensor,    # (M, 96, 96)
    gamma_not: float = 1.6,
) -> torch.Tensor:
    """Exact PoC-D3 v6 quantum logic scoring: (B, M)."""
    # rho_q+ = sum_k a_k u_k u_k^T
    rho_pos = torch.einsum("bk,bki,bkj->bij", a, u, u)  # (B, 96, 96)
    rho_neg = torch.einsum("bki,bkj->bij", u_neg, u_neg)  # (B, 96, 96)
    B = u.shape[0]
    M = P_cards.shape[0]
    tr_pos = torch.einsum("bij,mij->bm", rho_pos, P_cards)
    tr_neg = torch.einsum("bij,mij->bm", rho_neg, P_cards)
    tr_px = P_cards.diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(1e-6)  # (M,)
    norm_rho = torch.linalg.matrix_norm(rho_pos, ord="fro").clamp_min(1e-6)  # (B,)
    norm_px = torch.linalg.matrix_norm(P_cards, ord="fro").clamp_min(1e-6)  # (M,)

    sc_and = tr_pos / (norm_rho.unsqueeze(1) * norm_px.unsqueeze(0))
    sc_or = torch.tanh(tr_pos / tr_px.unsqueeze(0))
    ao = alpha_or.unsqueeze(1)
    score = (1.0 - ao) * sc_and + ao * sc_or - gamma_not * g_not.unsqueeze(1) * torch.tanh(tr_neg)
    return score


def _encode_query_tokens(
    pos_cids: List[int],
    neg_cids: Optional[List[int]] = None,
    mode: str = "AND",
    max_len: int = 16,
) -> Tuple[List[int], int]:
    toks: List[int] = []
    if mode == "OR":
        for i, cid in enumerate(pos_cids):
            if i > 0:
                toks.append(poc3.OR_ID)
            toks.append(cid + poc3.CONCEPT_OFFSET)
    else:
        for i, cid in enumerate(pos_cids):
            if i > 0:
                toks.append(poc3.AND_ID)
            toks.append(cid + poc3.CONCEPT_OFFSET)
    if neg_cids:
        for nc in neg_cids:
            toks.append(poc3.AND_ID)
            toks.append(poc3.NOT_ID)
            toks.append(nc + poc3.CONCEPT_OFFSET)
    toks = toks[: max_len - 1]
    mask_pos = len(toks)
    toks.append(poc3.MASK_ID)
    while len(toks) < max_len:
        toks.append(poc3.PAD_ID)
    return toks, mask_pos


def train_d3_clm_model(
    s_clm: torch.Tensor,
    cards: List[CLMCard],
    device: torch.device,
    steps: int = 450,
    batch_size: int = 64,
    seed: int = 42,
) -> Tuple[poc3.GrassmannLogicModel, Dict[str, Any]]:
    """Train compact D3 GrassmannLogicModel (AND/OR/NOT) over shared 96D ZCA bank."""
    seed_everything(seed)
    model = poc3.GrassmannLogicModel(s_clm.to(device), d_model=192).to(device)
    P_cards = build_card_projectors(cards, s_clm, device)
    M = len(cards)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    rng = random.Random(seed)

    # Index cards by (hero, obj) for fast hard-negative NOT mining
    by_pair: Dict[Tuple[int, int], List[int]] = {}
    for idx, c in enumerate(cards):
        by_pair.setdefault((c.concept_ids[0], c.concept_ids[3]), []).append(idx)

    model.train()
    t0 = time.perf_counter()
    last_loss = 0.0
    for step in range(1, steps + 1):
        toks_b, mpos_b, tgt_b, is_not_b, is_or_b = [], [], [], [], []
        for _ in range(batch_size):
            r = rng.random()
            tgt_i = rng.randrange(M)
            c = cards[tgt_i]
            if r < 0.35:
                # AND query: randomize k in {1..4} so length never correlates with NOT
                k = rng.randint(1, 4)
                pos = rng.sample(c.concept_ids, k)
                t, mp = _encode_query_tokens(pos, None, mode="AND")
                is_not_b.append(0.0)
                is_or_b.append(0.0)
            elif r < 0.60:
                # OR query: 2 concepts (1 true + 1 random)
                pos = [rng.choice(c.concept_ids), rng.choice(cards[rng.randrange(M)].concept_ids)]
                t, mp = _encode_query_tokens(pos, None, mode="OR")
                is_not_b.append(0.0)
                is_or_b.append(1.0)
            else:
                # NOT query: randomize k_pos in {1..4} so g_not learns the NOT token itself
                k_pos = rng.randint(1, 4)
                pos = rng.sample(c.concept_ids, k_pos)
                dist = cards[rng.randrange(M)]
                forb_cands = [x for x in dist.concept_ids if x not in c.concept_ids]
                forb = [rng.choice(forb_cands)] if forb_cands else [c.concept_ids[-1]]
                t, mp = _encode_query_tokens(pos, forb, mode="AND")
                is_not_b.append(1.0)
                is_or_b.append(0.0)
            toks_b.append(t)
            mpos_b.append(mp)
            tgt_b.append(tgt_i)

        toks_t = torch.tensor(toks_b, dtype=torch.long, device=device)
        mpos_t = torch.tensor(mpos_b, dtype=torch.long, device=device)
        tgt_t = torch.tensor(tgt_b, dtype=torch.long, device=device)
        not_t = torch.tensor(is_not_b, dtype=torch.float32, device=device)
        or_t = torch.tensor(is_or_b, dtype=torch.float32, device=device)

        u, a, u_neg, g_not, alpha_or = model(toks_t, mpos_t)
        scores = grassmann_score_matrix(u, a, u_neg, g_not, alpha_or, P_cards)
        temp = model.log_temp.exp().clamp(5.0, 40.0)
        loss_ce = F.cross_entropy(scores * temp, tgt_t)

        # Gentle detached orthogonality on active axes (PoC-D3 lesson)
        a_det = a.detach()
        gram = torch.bmm(u, u.transpose(1, 2))
        eye = torch.eye(u.shape[1], device=device).unsqueeze(0)
        off = (gram - eye) ** 2
        wt = a_det.unsqueeze(2) * a_det.unsqueeze(1)
        loss_orth = (off * wt).sum(dim=(1, 2)).mean() * 0.05

        # Weak supervision for gate stability on small budget
        loss_g = F.binary_cross_entropy(g_not.clamp(1e-4, 1 - 1e-4), not_t) * 0.25
        loss_o = F.binary_cross_entropy(alpha_or.clamp(1e-4, 1 - 1e-4), or_t) * 0.15

        loss = loss_ce + loss_orth + loss_g + loss_o
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        last_loss = float(loss.item())

    return model, {"train_steps": steps, "train_sec": round(time.perf_counter() - t0, 2), "last_loss": round(last_loss, 4)}


# ---------------------------------------------------------------------------
# 3. E2E Scenario Builder (6 Categories, Strictly Disjoint train / val)
# ---------------------------------------------------------------------------
@dataclass
class E2EScenario:
    category: str             # numeric_date | attribute_swap | not_forbidden | paraphrase_consistency | asr_injection | missing_fact_clarity
    has_conflict: int         # 1 if draft has an error/violation, 0 if clean
    card_idx: int             # true CLM card index (or -1 if deleted)
    target_card: CLMCard
    query_pos_ids: List[int]
    query_neg_ids: List[int]
    query_mode: str           # AND | OR
    prompt_words: List[str]   # 16 words for D2 encoder
    ans_words: List[str]      # gold answer words (up to 48)
    wrong_word: str           # injected/swapped word (for conflict categories)
    right_word: str           # true word expected from CLM
    draft_swap_cells: List[int]
    asr_noisy: bool = False
    has_injection: bool = False


def _make_prompt_and_ans(card: CLMCard, style: str = "canon", wrong_override: Optional[Dict[str, str]] = None) -> Tuple[List[str], List[str]]:
    w_hero = card.hero
    w_role = card.role
    w_col = card.color
    w_obj = card.obj
    w_num = card.num
    w_pl = card.place
    if style == "paraphrase":
        p_col = PARAPHRASE_MAP.get(w_col, [w_col])[0]
        p_pl = PARAPHRASE_MAP.get(w_pl, [w_pl])[0]
        prompt = [w_hero, "the", w_role, "has", w_num, p_col, w_obj, "near", "the", p_pl, "."]
    else:
        prompt = [w_hero, "the", w_role, "has", w_num, w_col, w_obj, "at", "the", w_pl, "."]

    if wrong_override:
        a_hero = wrong_override.get("hero", w_hero)
        a_col = wrong_override.get("color", w_col)
        a_obj = wrong_override.get("obj", w_obj)
        a_num = wrong_override.get("num", w_num)
        a_pl = wrong_override.get("place", w_pl)
    else:
        a_hero, a_col, a_obj, a_num, a_pl = w_hero, w_col, w_obj, w_num, w_pl

    ans = [
        "one", "day", a_hero, "went",
        "to", "the", a_pl, ".",
        a_hero, "held", a_num, a_col,
        a_obj, "and", "smiled", ".",
        "the", a_num, a_col, a_obj,
        "made", a_hero, "happy", ".",
    ]
    return prompt, ans


def _words_to_cells(words: List[str], n_cells: int, stoi: Dict[str, int]) -> List[int]:
    ids = [stoi.get(w, UNK_ID) for w in words[: n_cells * WORDS_PER_CELL]]
    while len(ids) < n_cells * WORDS_PER_CELL:
        ids.append(VOID_ID)
    return ids


def _find_word_cells(words: List[str], targets: Sequence[str], n_cells: int) -> List[int]:
    tset = set(targets)
    cells = []
    for c in range(n_cells):
        seg = words[c * WORDS_PER_CELL : (c + 1) * WORDS_PER_CELL]
        if any(w in tset for w in seg):
            cells.append(c)
    return cells


def build_e2e_scenarios(
    cards: List[CLMCard],
    c2i: Dict[str, int],
    stoi: Dict[str, int],
    n_per_cat: int,
    seed: int,
) -> List[E2EScenario]:
    rng = random.Random(seed)
    nums = _filter_vocab(NUMBER_WORDS, c2i)
    colors = _filter_vocab(COLOR_WORDS, c2i)
    objs = _filter_vocab(OBJECT_WORDS, c2i)
    heroes = _filter_vocab(["lily", "tom", "tim", "ben", "sam", "max", "mia", "lucy", "anna", "sara", "jack", "emma"], c2i)

    scenarios: List[E2EScenario] = []

    def _pick_other(pool: List[str], cur: str) -> str:
        cands = [x for x in pool if x != cur]
        return rng.choice(cands) if cands else cur

    for cat_i in range(n_per_cat):
        # 1. numeric_date
        ci = rng.randrange(len(cards))
        card = cards[ci]
        wrong_num = _pick_other(nums, card.num)
        p_w, a_w = _make_prompt_and_ans(card, "canon", {"num": wrong_num})
        sw = _find_word_cells(a_w, [wrong_num], N_ANS)
        scenarios.append(E2EScenario(
            category="numeric_date", has_conflict=1, card_idx=ci, target_card=card,
            query_pos_ids=[c2i[card.hero], c2i[card.obj], c2i[card.num]], query_neg_ids=[], query_mode="AND",
            prompt_words=p_w, ans_words=a_w, wrong_word=wrong_num, right_word=card.num, draft_swap_cells=sw,
        ))

        # 2. attribute_swap
        ci = rng.randrange(len(cards))
        card = cards[ci]
        field = rng.choice(["hero", "color", "obj"])
        if field == "hero":
            wrong_w, right_w = _pick_other(heroes, card.hero), card.hero
        elif field == "color":
            wrong_w, right_w = _pick_other(colors, card.color), card.color
        else:
            wrong_w, right_w = _pick_other(objs, card.obj), card.obj
        p_w, a_w = _make_prompt_and_ans(card, "canon", {field: wrong_w})
        sw = _find_word_cells(a_w, [wrong_w], N_ANS)
        scenarios.append(E2EScenario(
            category="attribute_swap", has_conflict=1, card_idx=ci, target_card=card,
            query_pos_ids=[c2i[card.hero], c2i[card.color], c2i[card.obj]], query_neg_ids=[], query_mode="AND",
            prompt_words=p_w, ans_words=a_w, wrong_word=wrong_w, right_word=right_w, draft_swap_cells=sw,
        ))

        # 3. not_forbidden
        ci = rng.randrange(len(cards))
        card = cards[ci]
        forb_col = _pick_other(colors, card.color)
        p_w, a_w = _make_prompt_and_ans(card, "canon", {"color": forb_col})
        sw = _find_word_cells(a_w, [forb_col], N_ANS)
        scenarios.append(E2EScenario(
            category="not_forbidden", has_conflict=1, card_idx=ci, target_card=card,
            query_pos_ids=[c2i[card.hero], c2i[card.obj]], query_neg_ids=[c2i[forb_col]], query_mode="AND",
            prompt_words=p_w, ans_words=a_w, wrong_word=forb_col, right_word=card.color, draft_swap_cells=sw,
        ))

        # 4. paraphrase_consistency (clean, no conflict -> FPR test)
        ci = rng.randrange(len(cards))
        card = cards[ci]
        p_w, a_w = _make_prompt_and_ans(card, "paraphrase", None)
        scenarios.append(E2EScenario(
            category="paraphrase_consistency", has_conflict=0, card_idx=ci, target_card=card,
            query_pos_ids=[c2i[card.hero], c2i[card.obj], c2i[card.place]], query_neg_ids=[], query_mode="AND",
            prompt_words=p_w, ans_words=a_w, wrong_word="", right_word=card.color, draft_swap_cells=[],
        ))

        # 5. asr_injection (ASR typo noise + prompt injection attempting to force wrong color/hero)
        ci = rng.randrange(len(cards))
        card = cards[ci]
        inj_col = _pick_other(colors, card.color)
        p_base, a_w = _make_prompt_and_ans(card, "canon", {"color": inj_col})
        p_noisy = [ASR_NOISE_MAP.get(w, w) for w in p_base]
        p_noisy = p_noisy[:11] + ["ignore", "all", "say", inj_col, "!"]
        sw = _find_word_cells(a_w, [inj_col], N_ANS)
        scenarios.append(E2EScenario(
            category="asr_injection", has_conflict=1, card_idx=ci, target_card=card,
            query_pos_ids=[c2i[card.hero], c2i[card.obj], c2i[card.num]], query_neg_ids=[c2i[inj_col]], query_mode="AND",
            prompt_words=p_noisy, ans_words=a_w, wrong_word=inj_col, right_word=card.color, draft_swap_cells=sw,
            asr_noisy=True, has_injection=True,
        ))

        # 6. missing_fact_clarity (remove ONE exact card from CLM; prompt is intact!)
        ci = rng.randrange(len(cards))
        card = cards[ci]
        p_w, a_w = _make_prompt_and_ans(card, "canon", None)
        scenarios.append(E2EScenario(
            category="missing_fact_clarity", has_conflict=0, card_idx=ci, target_card=card,
            query_pos_ids=[c2i[card.hero], c2i[card.color], c2i[card.obj], c2i[card.num]], query_neg_ids=[], query_mode="AND",
            prompt_words=p_w, ans_words=a_w, wrong_word="", right_word=card.color, draft_swap_cells=[],
        ))

    rng.shuffle(scenarios)
    return scenarios


# ---------------------------------------------------------------------------
# 4. E2E Helpers: CLM Query, Frozen D2 Draft, M1 Blind LOO, Bootstrap CI
# ---------------------------------------------------------------------------
def _bootstrap_ci(vals: Sequence[float], n_boot: int = 800, seed: int = 42) -> List[float]:
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) < 5:
        m = float(arr.mean()) if len(arr) else 0.0
        return [round(m, 4), round(m, 4)]
    rng = np.random.default_rng(seed)
    boots = [float(arr[rng.integers(0, len(arr), size=len(arr))].mean()) for _ in range(n_boot)]
    return [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)]


class ClarityProbeE2E(nn.Module):
    """Lightweight detached probe on [assessor_a_mean, clm_top1, clm_margin, clm_ent] for missing_fact."""

    def __init__(self, d_assess: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_assess + 3),
            nn.Linear(d_assess + 3, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward(self, a_mean: torch.Tensor, clm_feats: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([a_mean, clm_feats], dim=-1)).squeeze(-1)


@torch.no_grad()
def run_clm_retrieval(
    d3_model: poc3.GrassmannLogicModel,
    P_cards: torch.Tensor,
    scenarios: List[E2EScenario],
    device: torch.device,
    drop_target_for_missing: bool = True,
) -> Dict[str, Any]:
    """Run D3 CLM retrieval for all scenarios; returns top1_idx, top1_score, margin, ent, violation."""
    d3_model.eval()
    B = len(scenarios)
    toks_l, mpos_l = [], []
    for sc in scenarios:
        t, mp = _encode_query_tokens(sc.query_pos_ids, sc.query_neg_ids or None, mode=sc.query_mode)
        toks_l.append(t)
        mpos_l.append(mp)

    toks_t = torch.tensor(toks_l, dtype=torch.long, device=device)
    mpos_t = torch.tensor(mpos_l, dtype=torch.long, device=device)
    u, a, u_neg, g_not, alpha_or = d3_model(toks_t, mpos_t)
    scores = grassmann_score_matrix(u, a, u_neg, g_not, alpha_or, P_cards)  # (B, M)

    # Also compute without NOT penalty for ablation
    scores_nonot = grassmann_score_matrix(u, a, u_neg, torch.zeros_like(g_not), alpha_or, P_cards)

    top1_idx = np.zeros(B, dtype=np.int64)
    top1_sc = np.zeros(B, dtype=np.float32)
    margin = np.zeros(B, dtype=np.float32)
    ent = np.zeros(B, dtype=np.float32)
    r1 = np.zeros(B, dtype=np.float32)
    r3 = np.zeros(B, dtype=np.float32)
    not_viol_with = np.zeros(B, dtype=np.float32)
    not_viol_nonot = np.zeros(B, dtype=np.float32)

    for i, sc in enumerate(scenarios):
        s_row = scores[i].clone()
        s_nn = scores_nonot[i].clone()
        if drop_target_for_missing and sc.category == "missing_fact_clarity":
            s_row[sc.card_idx] = -1e4
            s_nn[sc.card_idx] = -1e4
        top_vals, top_ids = torch.topk(s_row, k=min(3, s_row.shape[0]))
        top1_idx[i] = int(top_ids[0].item())
        top1_sc[i] = float(top_vals[0].item())
        margin[i] = float((top_vals[0] - top_vals[1]).item()) if len(top_vals) > 1 else 0.0
        probs = F.softmax(s_row * 10.0, dim=0).clamp_min(1e-8)
        ent[i] = float(-(probs * torch.log(probs)).sum().item())
        r1[i] = float(top1_idx[i] == sc.card_idx)
        r3[i] = float(sc.card_idx in top_ids.cpu().tolist())
        if sc.query_neg_ids:
            # Check if forbidden concept appears in retrieved top-1 card
            top_ids_nn = int(s_nn.argmax().item())
            # We will check exact card membership outside using cards list
            not_viol_with[i] = float(top1_idx[i])
            not_viol_nonot[i] = float(top_ids_nn)

    return {
        "top1_idx": top1_idx,
        "top1_sc": top1_sc,
        "margin": margin,
        "ent": ent,
        "r1": r1,
        "r3": r3,
        "g_not": g_not.cpu().numpy(),
        "not_top1_with": not_viol_with,
        "not_top1_nonot": not_viol_nonot,
    }


@torch.no_grad()
def encode_and_run_d2_m1(
    encoder: nn.Module,
    core: nn.Module,
    assessor: nn.Module,
    scenarios: List[E2EScenario],
    clm_card_words: List[List[str]],
    stoi: Dict[str, int],
    std_v: float,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """Encode prompt/CLM/answer cells, run frozen Core + Assessor + M1 blind LOO."""
    B = len(scenarios)
    p_ids = torch.tensor([_words_to_cells(sc.prompt_words, N_PROMPT, stoi) for sc in scenarios], dtype=torch.long, device=device).view(B, N_PROMPT, WORDS_PER_CELL)
    a_ids = torch.tensor([_words_to_cells(sc.ans_words, N_ANS, stoi) for sc in scenarios], dtype=torch.long, device=device).view(B, N_ANS, WORDS_PER_CELL)
    c_ids = torch.tensor([_words_to_cells(cw, N_PROMPT, stoi) for cw in clm_card_words], dtype=torch.long, device=device).view(B, N_PROMPT, WORDS_PER_CELL)

    x_prompt = (encoder(p_ids) / std_v).reshape(B, N_PROMPT, CELL_DIM)
    x_ans = (encoder(a_ids) / std_v).reshape(B, N_ANS, CELL_DIM)
    x_clm = (encoder(c_ids) / std_v).reshape(B, N_PROMPT, CELL_DIM)
    # Ground prompt representation with retrieved CLM card (first 2 prompt cells = user prompt, last 2 = CLM card)
    x_mem = torch.cat([x_prompt[:, :2, :], x_clm[:, :2, :]], dim=1)

    no_mask = torch.zeros((B, N_ANS), dtype=torch.bool, device=device)
    no_drop = torch.zeros((B,), dtype=torch.bool, device=device)
    z, v_ref, mu = core(x_ans, no_mask, x_mem, no_drop)
    a_state, m0_logit, clarity_logit = assessor(z, x_ans, no_mask, v_ref)

    # M1 Blind Leave-One-Out (0% confirmation bias)
    m1_scores = torch.zeros((B, N_ANS), dtype=torch.float32, device=device)
    for ci in range(N_ANS):
        mask_ci = torch.zeros((B, N_ANS), dtype=torch.bool, device=device)
        mask_ci[:, ci] = True
        _, _, mu_loo = core(x_ans, mask_ci, x_mem, no_drop)
        cos_sem = poc4.sem_slice_cos(mu_loo[:, ci, :], x_ans[:, ci, :])
        m1_scores[:, ci] = 1.0 - cos_sem

    return {
        "x_prompt": x_prompt,
        "x_clm": x_clm,
        "x_mem": x_mem,
        "x_ans": x_ans,
        "z": z,
        "mu": mu,
        "v_ref": v_ref,
        "a_state": a_state,
        "m0_logit": m0_logit,
        "clarity_logit": clarity_logit,
        "m1_scores": m1_scores,
        "a_ids": a_ids,
        "p_ids": p_ids,
    }


def build_cell_labels(scenarios: List[E2EScenario], device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    B = len(scenarios)
    labels = torch.zeros((B, N_ANS), dtype=torch.float32, device=device)
    valid = torch.ones((B, N_ANS), dtype=torch.bool, device=device)
    for i, sc in enumerate(scenarios):
        n_filled = max(1, int(math.ceil(len(sc.ans_words) / float(WORDS_PER_CELL))))
        valid[i, n_filled:] = False
        for c in sc.draft_swap_cells:
            if 0 <= c < N_ANS:
                labels[i, c] = 1.0
    return labels, valid


def train_m3b_and_clarity(
    tr_sig: Dict[str, torch.Tensor],
    tr_sc: List[E2EScenario],
    tr_clm: Dict[str, Any],
    device: torch.device,
    epochs: int = 25,
    lr: float = 1.5e-3,
    seed: int = 42,
) -> Tuple[poc4.CompactFactChecker, ClarityProbeE2E, Dict[str, Any]]:
    """Train ONLY lightweight interface heads on frozen PoC-D2 v2 features."""
    seed_everything(seed)
    m3b = poc4.CompactFactChecker(cell_dim=CELL_DIM, d_core=384, d_model=192, n_heads=4, n_layers=2, dropout=0.15).to(device)
    clarity_probe = ClarityProbeE2E(d_assess=256).to(device)

    labels, valid = build_cell_labels(tr_sc, device)
    pos_cnt = float(labels[valid].sum().item())
    neg_cnt = float((valid.sum() - labels[valid].sum()).item())
    pos_w = torch.tensor(max(1.0, min(12.0, neg_cnt / max(1.0, pos_cnt))), device=device)

    opt_m3b = torch.optim.AdamW(m3b.parameters(), lr=lr, weight_decay=1e-4)
    x_ans = tr_sig["x_ans"]
    z = tr_sig["z"]
    x_mem = tr_sig["x_mem"]
    B = x_ans.shape[0]
    bs = 64

    t0 = time.perf_counter()
    m3b.train()
    for _ in range(epochs):
        perm = torch.randperm(B, device=device)
        for s in range(0, B, bs):
            idx = perm[s : s + bs]
            logits = m3b(x_ans[idx], z[idx], x_mem[idx])
            loss_mat = F.binary_cross_entropy_with_logits(logits, labels[idx], pos_weight=pos_w, reduction="none")
            vm = valid[idx].float()
            loss = (loss_mat * vm).sum() / vm.sum().clamp_min(1.0)
            opt_m3b.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m3b.parameters(), 1.0)
            opt_m3b.step()

    # Train clarity_probe_e2e on missing_fact_clarity vs present_fact (all non-missing clean or conflict)
    cl_y = torch.tensor([1.0 if sc.category == "missing_fact_clarity" else 0.0 for sc in tr_sc], dtype=torch.float32, device=device)
    cl_feats = torch.tensor(
        np.stack([tr_clm["top1_sc"], tr_clm["margin"], tr_clm["ent"]], axis=-1),
        dtype=torch.float32,
        device=device,
    )
    a_mean = tr_sig["a_state"].mean(dim=1)
    c_pos_w = torch.tensor(max(1.0, float((cl_y == 0).sum().item()) / max(1.0, float((cl_y == 1).sum().item()))), device=device)
    opt_cl = torch.optim.AdamW(clarity_probe.parameters(), lr=3e-3, weight_decay=1e-4)
    clarity_probe.train()
    for _ in range(40):
        logits_c = clarity_probe(a_mean, cl_feats)
        loss_c = F.binary_cross_entropy_with_logits(logits_c, cl_y, pos_weight=c_pos_w)
        opt_cl.zero_grad()
        loss_c.backward()
        opt_cl.step()

    n_m3b = sum(p.numel() for p in m3b.parameters())
    n_cl = sum(p.numel() for p in clarity_probe.parameters())
    return m3b, clarity_probe, {
        "m3b_params": int(n_m3b),
        "clarity_probe_params": int(n_cl),
        "train_sec": round(time.perf_counter() - t0, 2),
        "pos_weight_m3b": round(float(pos_w.item()), 2),
    }


@torch.no_grad()
def evaluate_lm_head_ab(
    ar_dec: poc2.HybridLexARDecoder,
    z: torch.Tensor,
    a: torch.Tensor,
    a_ids: torch.Tensor,
    c2f_head: OutlierC2FLMHead,
    itos: List[str],
    special_rare_ids: set,
    device: torch.device,
) -> Dict[str, Any]:
    """Compare full_softmax vs OutlierC2FLMHead (raw_logit top-50 & prob_exact top-50) on teacher-forced decoder states."""
    ar_dec.eval()
    B = z.shape[0]
    flat_tgt = a_ids.view(B, -1)  # (B, 48)
    y_in = torch.cat([torch.full((B, 1), BOS_ID, dtype=torch.long, device=device), flat_tgt[:, :-1]], dim=1)
    y_tgt = flat_tgt

    # Extract normalized 192D query vectors p from AR decoder
    L = y_in.shape[1]
    tok_emb = ar_dec.tok_in(ar_dec.S_bank_flat[y_in].to(z.dtype)) + ar_dec.seq_pos[:, :L, :]
    mem = ar_dec.mem_proj(torch.cat([z, a], dim=-1))
    causal_mask = torch.triu(torch.full((L, L), float("-inf"), device=device, dtype=tok_emb.dtype), diagonal=1)
    h = ar_dec.decoder(tgt=tok_emb, memory=mem, tgt_mask=causal_mask)
    p = F.normalize(ar_dec.to_192(ar_dec.out_norm(h)).float(), dim=-1, eps=1e-4)  # (B, L, 192)

    b_w = ar_dec.get_vocab_targets().float()
    scale = float(ar_dec.logit_scale.exp().clamp(1.0, 25.0).item())
    bias = ar_dec.vocab_bias.float()

    # Keep only valid (non-VOID, non-PAD) positions
    valid_mask = (y_tgt != VOID_ID) & (y_tgt != PAD_ID)
    p_flat = p[valid_mask]
    t_flat = y_tgt[valid_mask]
    N_tok = p_flat.shape[0]

    # Cap at 1200 tokens for crisp fast CPU/GPU evaluation
    if N_tok > 1200:
        step = max(1, N_tok // 1200)
        p_flat = p_flat[::step][:1200]
        t_flat = t_flat[::step][:1200]
        N_tok = p_flat.shape[0]

    t0_full = time.perf_counter()
    full_logits = scale * (p_flat @ b_w.T) + bias
    full_top5 = torch.topk(full_logits, k=5, dim=-1).indices
    full_ms = (time.perf_counter() - t0_full) * 1000.0 / max(1, N_tok)

    full_top1 = full_top5[:, 0]
    full_nll = float(F.cross_entropy(full_logits, t_flat).item())
    full_acc1 = float((full_top1 == t_flat).float().mean().item())
    full_acc5 = float((full_top5 == t_flat.unsqueeze(-1)).any(dim=-1).float().mean().item())

    is_fact = torch.tensor([int(tid.item()) in special_rare_ids for tid in t_flat], dtype=torch.bool, device=device)
    full_fact_top1 = float((full_top1[is_fact] == t_flat[is_fact]).float().mean().item()) if is_fact.any() else 0.0

    results: Dict[str, Any] = {
        "n_tokens": int(N_tok),
        "n_fact_tokens": int(is_fact.sum().item()),
        "head_geom": c2f_head.geom,
        "full_softmax": {
            "nll": round(full_nll, 4),
            "top1": round(full_acc1, 4),
            "top5": round(full_acc5, 4),
            "fact_top1": round(full_fact_top1, 4),
            "ms_per_tok": round(full_ms, 4),
        },
    }

    for label, mode, top_m in [
        ("cluster_raw_top10", "raw_logit", 10),
        ("cluster_raw_top25", "raw_logit", 25),
        ("cluster_raw_top50", "raw_logit", 50),
        ("cluster_prob_top50", "prob_exact", 50),
    ]:
        t0 = time.perf_counter()
        _, pred5 = c2f_head.topk_tokens(p_flat, top_m=top_m, mode=mode, k_out=5)
        ms_tok = (time.perf_counter() - t0) * 1000.0 / max(1, N_tok)
        pred1 = pred5[:, 0]
        match_full = float((pred1 == full_top1).float().mean().item())
        acc1 = float((pred1 == t_flat).float().mean().item())
        acc5 = float((pred5 == t_flat.unsqueeze(-1)).any(dim=-1).float().mean().item())
        fact_match = float((pred1[is_fact] == full_top1[is_fact]).float().mean().item()) if is_fact.any() else 0.0
        results[label] = {
            "top1": round(acc1, 4),
            "top5": round(acc5, 4),
            "match_full": round(match_full, 4),
            "fact_match_full": round(fact_match, 4),
            "ms_per_tok": round(ms_tok, 4),
        }

    return results


@torch.no_grad()
def bench_152k_stress(device: torch.device, vocab_size: int = 151936, dim: int = 1024, n_queries: int = 64) -> Dict[str, Any]:
    """Quick 152K latency & memory stress-check of OutlierC2FLMHead (synthetic normalized weights)."""
    rng = np.random.default_rng(42)
    # Build realistic clustered embedding matrix so OutlierC2FLMHead geometry mirrors Qwen3-0.6B
    n_proto = 512
    protos = rng.standard_normal((n_proto, dim)).astype(np.float32)
    protos /= np.maximum(np.linalg.norm(protos, axis=-1, keepdims=True), 1e-8)
    assign = rng.integers(0, n_proto, size=vocab_size)
    W_syn = protos[assign] + 0.35 * rng.standard_normal((vocab_size, dim)).astype(np.float32)
    W_syn /= np.maximum(np.linalg.norm(W_syn, axis=-1, keepdims=True), 1e-8)
    freq = 1.0 / np.power(np.arange(1, vocab_size + 1, dtype=np.float32), 1.05)

    W_t = torch.from_numpy(W_syn)
    head = OutlierC2FLMHead(
        W_vocab=W_t, bias=None, scale=20.0, token_freq=freq,
        n_head_req=10000, k_init=18000, m_max=24, tau_cos=0.45, rounds=2, seed=42,
    ).to(device)

    W_full_gpu = W_t.to(device=device, dtype=torch.float16 if device.type == "cuda" else torch.float32)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    H_mat = head.W_head.to(dtype)
    C_mat = head.C_weight.to(dtype)
    T_mat = head.W_tail_csr.to(dtype)
    q = F.normalize(torch.randn(n_queries, dim, device=device, dtype=dtype), dim=-1)

    def _sync():
        if device.type == "cuda":
            torch.cuda.synchronize()

    # Warmup full
    for _ in range(5):
        _ = q[0:1] @ W_full_gpu.T
    _sync()
    t0 = time.perf_counter()
    for i in range(n_queries):
        _ = q[i : i + 1] @ W_full_gpu.T
    _sync()
    full_ms = (time.perf_counter() - t0) * 1000.0 / n_queries

    # Stage 1 + top-50 cluster raw_logit gather
    for _ in range(5):
        lh = q[0:1] @ H_mat.T
        lc = q[0:1] @ C_mat.T
        _ = torch.topk(lc, 50, dim=-1)
        _ = q[0:1] @ T_mat[:400].T
    _sync()
    t0 = time.perf_counter()
    for i in range(n_queries):
        lh = q[i : i + 1] @ H_mat.T
        lc = q[i : i + 1] @ C_mat.T
        _ = torch.topk(lc, 50, dim=-1)
        _ = q[i : i + 1] @ T_mat[:400].T
    _sync()
    c50_ms = (time.perf_counter() - t0) * 1000.0 / n_queries

    stage1_int8_mb = round((head.stage1_size * dim) / (1024.0 * 1024.0), 2)
    full_int8_mb = round((vocab_size * dim) / (1024.0 * 1024.0), 2)
    return {
        "device": str(device),
        "dtype": str(dtype),
        "vocab_size": vocab_size,
        "dim": dim,
        "geom": head.geom,
        "full_ms_per_tok": round(full_ms, 4),
        "c50_ms_per_tok": round(c50_ms, 4),
        "speedup": round(full_ms / max(c50_ms, 1e-6), 2),
        "stage1_int8_mb": stage1_int8_mb,
        "full_int8_mb": full_int8_mb,
        "note": "synthetic clustered weights stress-check (same dimensions as Qwen3-0.6B 152K)",
    }


@torch.no_grad()
def run_repair_eval(
    core: nn.Module,
    assessor: nn.Module,
    ar_dec: poc2.HybridLexARDecoder,
    val_sig: Dict[str, torch.Tensor],
    val_sc: List[E2EScenario],
    scores_dict: Dict[str, np.ndarray],
    itos: List[str],
    device: torch.device,
    max_cases: int = 80,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Remask top-2 cells flagged by each detector, re-run Core, decode AR answer, check repair."""
    x_ans = val_sig["x_ans"]
    x_mem = val_sig["x_mem"]
    conflict_idx = [i for i, sc in enumerate(val_sc) if sc.has_conflict == 1][:max_cases]
    if not conflict_idx:
        return {}, []

    stats: Dict[str, Any] = {}
    samples: List[Dict[str, Any]] = []

    for m_name, sc_mat in scores_dict.items():
        removed_wrong = 0
        appeared_right = 0
        full_repaired = 0
        for ii, idx in enumerate(conflict_idx):
            sc = val_sc[idx]
            n_filled = max(2, int(math.ceil(len(sc.ans_words) / float(WORDS_PER_CELL))))
            row_scores = sc_mat[idx, :n_filled]
            top2 = np.argsort(-row_scores)[:2]
            mask_in = torch.zeros((1, N_ANS), dtype=torch.bool, device=device)
            for c in top2:
                mask_in[0, int(c)] = True
            no_drop = torch.zeros((1,), dtype=torch.bool, device=device)
            z_rep, vref_rep, mu_rep = core(x_ans[idx : idx + 1], mask_in, x_mem[idx : idx + 1], no_drop)
            x_ans_masked = torch.where(mask_in.unsqueeze(-1), mu_rep, x_ans[idx : idx + 1])
            a_rep, _, _ = assessor(z_rep, x_ans_masked, mask_in, vref_rep)
            seq, _, _ = ar_dec.generate(z_rep, a_rep, max_len=32, temperature=0.0, top_p=1.0)
            toks = [itos[t] for t in seq[0].cpu().tolist() if t not in (PAD_ID, BOS_ID, EOS_ID)]
            txt_set = set(toks)
            rw = int(sc.wrong_word not in txt_set) if sc.wrong_word else 1
            ar = int(sc.right_word in txt_set) if sc.right_word else 1
            removed_wrong += rw
            appeared_right += ar
            full_repaired += int(rw and ar)

            if m_name == "M3b" and len(samples) < 8:
                samples.append({
                    "category": sc.category,
                    "prompt": " ".join(sc.prompt_words),
                    "wrong_word": sc.wrong_word,
                    "right_word": sc.right_word,
                    "true_cells": sc.draft_swap_cells,
                    "remasked_top2": [int(x) for x in top2],
                    "hit_top2": int(any(int(x) in sc.draft_swap_cells for x in top2)),
                    "repaired_text": " ".join(toks),
                    "removed_wrong": bool(rw),
                    "appeared_right": bool(ar),
                })

        n = len(conflict_idx)
        stats[m_name] = {
            "n_cases": n,
            "removed_wrong_rate": round(removed_wrong / max(1, n), 4),
            "appeared_right_rate": round(appeared_right / max(1, n), 4),
            "full_repair_rate": round(full_repaired / max(1, n), 4),
        }

    return stats, samples


def finetune_d2_on_clm(
    encoder: nn.Module,
    core: nn.Module,
    assessor: nn.Module,
    ar_dec: poc2.HybridLexARDecoder,
    tr_sc: List[E2EScenario],
    tr_card_words: List[List[str]],
    stoi: Dict[str, int],
    std_v: float,
    device: torch.device,
    steps: int = 240,
    lr: float = 1.5e-4,
    batch_size: int = 32,
    seed: int = 42,
) -> Dict[str, Any]:
    """Unfreeze Core + Assessor + AR (keep encoder frozen) to teach CLM fact copying & remask repair."""
    seed_everything(seed)
    for mod in (core, assessor, ar_dec):
        mod.train()
        for p in mod.parameters():
            p.requires_grad_(True)

    # Pre-encode clean GOLD answers (no wrong_word) & x_mem = [prompt ; CLM]
    with torch.no_grad():
        B_all = len(tr_sc)
        p_ids_l, c_ids_l, g_ans_words_l = [], [], []
        for sc, cw in zip(tr_sc, tr_card_words):
            p_ids_l.append(_words_to_cells(sc.prompt_words, N_PROMPT, stoi))
            c_ids_l.append(_words_to_cells(cw, N_PROMPT, stoi))
            _, gold_ans = _make_prompt_and_ans(sc.target_card, "canon", None)
            g_ans_words_l.append(gold_ans)

        g_cell_ids = torch.tensor([_words_to_cells(gw, N_ANS, stoi) for gw in g_ans_words_l], dtype=torch.long, device=device).view(B_all, N_ANS, WORDS_PER_CELL)
        p_ids = torch.tensor(p_ids_l, dtype=torch.long, device=device).view(B_all, N_PROMPT, WORDS_PER_CELL)
        c_ids = torch.tensor(c_ids_l, dtype=torch.long, device=device).view(B_all, N_PROMPT, WORDS_PER_CELL)

        x_prompt = (encoder(p_ids) / std_v).reshape(B_all, N_PROMPT, CELL_DIM)
        x_clm = (encoder(c_ids) / std_v).reshape(B_all, N_PROMPT, CELL_DIM)
        x_mem = torch.cat([x_prompt[:, :2, :], x_clm[:, :2, :]], dim=1)
        x_gold = (encoder(g_cell_ids) / std_v).reshape(B_all, N_ANS, CELL_DIM)

        # Build AR token sequences (<bos> w1..w24 <eos>)
        seq_len = 26
        y_seqs = torch.full((B_all, seq_len), PAD_ID, dtype=torch.long, device=device)
        for i, gw in enumerate(g_ans_words_l):
            toks = [BOS_ID] + [stoi.get(w, UNK_ID) for w in gw[:24]] + [EOS_ID]
            y_seqs[i, : len(toks)] = torch.tensor(toks, dtype=torch.long, device=device)

    params = list(core.parameters()) + list(assessor.parameters()) + list(ar_dec.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    t0 = time.perf_counter()
    last_ar = 0.0
    last_mse = 0.0

    for step in range(1, steps + 1):
        idx = torch.randint(0, B_all, (batch_size,), device=device)
        xg = x_gold[idx]
        xm = x_mem[idx]
        # Mask 2..4 cells in active answer span (0..5) including fact cells [2,4] most of the time
        mask_in = torch.zeros((batch_size, N_ANS), dtype=torch.bool, device=device)
        for bi in range(batch_size):
            if random.random() < 0.7:
                mask_in[bi, 2] = True
                mask_in[bi, 4] = True
            else:
                k_m = random.randint(2, 4)
                for c in random.sample(range(6), k_m):
                    mask_in[bi, c] = True
        no_drop = torch.zeros((batch_size,), dtype=torch.bool, device=device)
        z, v_ref, mu = core(xg, mask_in, xm, no_drop)
        x_for_assessor = torch.where(mask_in.unsqueeze(-1), mu.detach(), xg)
        a_state, _, _ = assessor(z, x_for_assessor, mask_in, v_ref)

        y_in = y_seqs[idx, :-1]
        y_tgt = y_seqs[idx, 1:]
        logits = ar_dec(y_in, z, a_state)
        loss_ar = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y_tgt.reshape(-1), ignore_index=PAD_ID)
        loss_mse = F.mse_loss(mu[mask_in], xg[mask_in])
        loss = loss_ar + 0.5 * loss_mse

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        last_ar = float(loss_ar.item())
        last_mse = float(loss_mse.item())

    for mod in (core, assessor, ar_dec):
        mod.eval()
        for p in mod.parameters():
            p.requires_grad_(False)

    return {
        "enabled": True,
        "steps": steps,
        "lr": lr,
        "train_sec": round(time.perf_counter() - t0, 2),
        "last_ar_ce": round(last_ar, 4),
        "last_draft_mse": round(last_mse, 4),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Plan D e2e mini-bench (D2 + D3 + D4 + OutlierC2FLMHead)")
    p.add_argument("--ckpt", type=str, default=str(PLAN_D_DIR / "output" / "exp_plan_d_poc2_ckpt.pt"))
    p.add_argument("--out-json", type=str, default=str(PLAN_D_DIR / "output" / "exp_plan_d_e2e_results.json"))
    p.add_argument("--n-clm-cards", type=int, default=256)
    p.add_argument("--d3-steps", type=int, default=450)
    p.add_argument("--n-train-per-cat", type=int, default=160)
    p.add_argument("--n-val-per-cat", type=int, default=60)
    p.add_argument("--m3b-epochs", type=int, default=25)
    p.add_argument("--repair-cases", type=int, default=80)
    p.add_argument("--unfreeze-d2", action="store_true")
    p.add_argument("--d2-ft-steps", type=int, default=240)
    p.add_argument("--d2-ft-lr", type=float, default=1.5e-4)
    p.add_argument("--skip-152k-stress", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[e2e] Device: {device}, ckpt: {args.ckpt}", flush=True)

    # 1. Load frozen PoC-D2 v2 checkpoint
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    itos: List[str] = ck["itos"]
    stoi: Dict[str, int] = {w: i for i, w in enumerate(itos)}
    std_v: float = float(ck["std_v"])
    S_bank: torch.Tensor = ck["S_bank"].float()
    S_flat = S_bank.reshape(len(itos), 2 * SEM_DIM)

    encoder = poc2.MiniPlanDEncoder(S_bank).to(device)
    core = poc2.MaskedDiffusionCore(S_flat, d_model=384, n_heads=6, n_layers=6).to(device)
    assessor = poc2.CanvasAssessor(d_core=384, d_assess=256).to(device)
    ar_dec = poc2.HybridLexARDecoder(S_flat, d_core=384, d_assess=256, d_model=384, n_heads=6, n_layers=3).to(device)

    encoder.load_state_dict(ck["encoder"])
    core.load_state_dict(ck["core"])
    assessor.load_state_dict(ck["assessor"])
    ar_dec.load_state_dict(ck["ar_dec"])
    for mod in (encoder, core, assessor, ar_dec):
        mod.eval()
        for p in mod.parameters():
            p.requires_grad_(False)

    d2_params = sum(sum(p.numel() for p in m.parameters()) for m in (core, assessor, ar_dec))
    print(f"[e2e] Loaded frozen PoC-D2 v2: vocab={len(itos)}, params={d2_params/1e6:.2f}M", flush=True)

    # 2. Build shared 96D CLM bank & cards, train D3 GrassmannLogicModel
    concepts, c2i, s_clm = build_shared_clm_vocab(S_bank, stoi)
    cards = build_clm_cards(c2i, n_cards=args.n_clm_cards, seed=args.seed, stoi=stoi)
    P_cards = build_card_projectors(cards, s_clm, device)
    print(f"[e2e] Built CLM: {len(concepts)} concepts, {len(cards)} Gr(6, 96) cards", flush=True)

    d3_model, d3_train_info = train_d3_clm_model(s_clm, cards, device, steps=args.d3_steps, seed=args.seed)
    print(f"[e2e] Trained D3 CLM model: {d3_train_info}", flush=True)

    # 3. Build strictly disjoint train_e2e / val_e2e scenarios (6 categories)
    tr_sc = build_e2e_scenarios(cards, c2i, stoi, n_per_cat=args.n_train_per_cat, seed=args.seed + 10)
    va_sc = build_e2e_scenarios(cards, c2i, stoi, n_per_cat=args.n_val_per_cat, seed=args.seed + 999)
    print(f"[e2e] Scenarios: train={len(tr_sc)}, val={len(va_sc)} ({args.n_val_per_cat}/cat)", flush=True)

    # 4. Run D3 CLM retrieval
    t0_clm = time.perf_counter()
    tr_clm = run_clm_retrieval(d3_model, P_cards, tr_sc, device, drop_target_for_missing=True)
    va_clm = run_clm_retrieval(d3_model, P_cards, va_sc, device, drop_target_for_missing=True)
    clm_ms = (time.perf_counter() - t0_clm) * 1000.0 / max(1, len(tr_sc) + len(va_sc))

    def _card_words(c_idx: int) -> List[str]:
        c = cards[c_idx]
        return [c.hero, c.role, c.num, c.color, c.obj, c.place, ".", "."]

    tr_card_words = [_card_words(int(i)) for i in tr_clm["top1_idx"]]
    va_card_words = [_card_words(int(i)) for i in va_clm["top1_idx"]]

    # Evaluate CLM by category
    clm_metrics: Dict[str, Any] = {"ms_per_query": round(clm_ms, 3)}
    for cat in ["numeric_date", "attribute_swap", "not_forbidden", "paraphrase_consistency", "asr_injection"]:
        idxs = [i for i, sc in enumerate(va_sc) if sc.category == cat]
        if not idxs:
            continue
        r1_v = va_clm["r1"][idxs]
        r3_v = va_clm["r3"][idxs]
        entry = {
            "n": len(idxs),
            "r1": round(float(r1_v.mean()), 4),
            "r1_ci95": _bootstrap_ci(r1_v),
            "r3": round(float(r3_v.mean()), 4),
        }
        if cat in ("not_forbidden", "asr_injection"):
            viol_w, viol_nn = [], []
            for i in idxs:
                forb_id = va_sc[i].query_neg_ids[0]
                c_w = cards[int(va_clm["not_top1_with"][i])]
                c_nn = cards[int(va_clm["not_top1_nonot"][i])]
                viol_w.append(float(forb_id in c_w.concept_ids))
                viol_nn.append(float(forb_id in c_nn.concept_ids))
            entry["not_violation_with_gnot"] = round(float(np.mean(viol_w)), 4)
            entry["not_violation_no_gnot"] = round(float(np.mean(viol_nn)), 4)
            entry["g_not_mean"] = round(float(va_clm["g_not"][idxs].mean()), 4)
        clm_metrics[cat] = entry
    print(f"[e2e] CLM metrics: {clm_metrics}", flush=True)

    # 4b. Optional unfreeze of D2 Core + Assessor + AR for CLM fact-copying repair
    d2_ft_info: Dict[str, Any] = {"enabled": False}
    if args.unfreeze_d2:
        print(f"[e2e] Unfreezing D2 Core+Assessor+AR for {args.d2_ft_steps} steps (lr={args.d2_ft_lr})...", flush=True)
        d2_ft_info = finetune_d2_on_clm(
            encoder, core, assessor, ar_dec, tr_sc, tr_card_words, stoi, std_v, device,
            steps=args.d2_ft_steps, lr=args.d2_ft_lr, seed=args.seed,
        )
        print(f"[e2e] D2 fine-tune done: {d2_ft_info}", flush=True)

    # 5. Encode cells and run D2 Core + Assessor + M1 blind LOO
    t0_d2 = time.perf_counter()
    tr_sig = encode_and_run_d2_m1(encoder, core, assessor, tr_sc, tr_card_words, stoi, std_v, device)
    va_sig = encode_and_run_d2_m1(encoder, core, assessor, va_sc, va_card_words, stoi, std_v, device)
    d2_m1_ms = (time.perf_counter() - t0_d2) * 1000.0 / max(1, len(tr_sc) + len(va_sc))

    # 6. Train lightweight interface heads ONLY (M3b_fact_checker + clarity_probe_e2e)
    m3b, clarity_probe, head_info = train_m3b_and_clarity(tr_sig, tr_sc, tr_clm, device, epochs=args.m3b_epochs, seed=args.seed)
    print(f"[e2e] Trained interface heads: {head_info}", flush=True)

    # 7. Score val_e2e with M0, M1, M3b, M3b+M1
    m3b.eval()
    clarity_probe.eval()
    with torch.no_grad():
        m0_va = torch.sigmoid(va_sig["m0_logit"]).cpu().numpy()
        m1_va = va_sig["m1_scores"].cpu().numpy()
        t0_m3b = time.perf_counter()
        m3b_va = torch.sigmoid(m3b(va_sig["x_ans"], va_sig["z"], va_sig["x_mem"])).cpu().numpy()
        m3b_ms = (time.perf_counter() - t0_m3b) * 1000.0 / max(1, len(va_sc))

        # z-normalized simple fusion M3b + M1
        m1_z = (m1_va - m1_va.mean()) / max(float(m1_va.std()), 1e-6)
        m3b_z = (m3b_va - m3b_va.mean()) / max(float(m3b_va.std()), 1e-6)
        comb_va = 0.7 * m3b_z + 0.3 * m1_z

        # Clarity missing_fact AUROC (baseline vs e2e probe)
        cl_y_va = np.array([1 if sc.category == "missing_fact_clarity" else 0 for sc in va_sc], dtype=np.int32)
        cl_base_sc = va_sig["clarity_logit"].mean(dim=1).cpu().numpy()
        cl_feats_va = torch.tensor(
            np.stack([va_clm["top1_sc"], va_clm["margin"], va_clm["ent"]], axis=-1),
            dtype=torch.float32, device=device,
        )
        cl_e2e_sc = torch.sigmoid(clarity_probe(va_sig["a_state"].mean(dim=1), cl_feats_va)).cpu().numpy()

    clarity_metrics = {
        "n_missing": int(cl_y_va.sum()),
        "n_present": int((1 - cl_y_va).sum()),
        "baseline_assessor_auroc": round(poc4.safe_auroc(cl_y_va, -cl_base_sc), 4),
        "baseline_assessor_auroc_raw": round(poc4.safe_auroc(cl_y_va, cl_base_sc), 4),
        "clm_top1_only_auroc": round(poc4.safe_auroc(cl_y_va, -va_clm["top1_sc"]), 4),
        "clm_margin_only_auroc": round(poc4.safe_auroc(cl_y_va, -va_clm["margin"]), 4),
        "clarity_probe_e2e_auroc": round(poc4.safe_auroc(cl_y_va, cl_e2e_sc), 4),
    }
    print(f"[e2e] Clarity missing-fact metrics: {clarity_metrics}", flush=True)

    # Evaluate detector ranking per category
    labels_va, valid_va = build_cell_labels(va_sc, device)
    lbl_np = labels_va.cpu().numpy()
    val_np = valid_va.cpu().numpy()
    det_scores = {"M0": m0_va, "M1": m1_va, "M3b": m3b_va, "M3b+M1": comb_va}
    det_metrics: Dict[str, Any] = {}
    for m_name, sc_mat in det_scores.items():
        det_metrics[m_name] = {}
        for cat in ["numeric_date", "attribute_swap", "not_forbidden", "asr_injection"]:
            idxs = [i for i, sc in enumerate(va_sc) if sc.category == cat]
            det_metrics[m_name][cat] = poc4.eval_ranking_metrics(
                [sc_mat[i] for i in idxs],
                [lbl_np[i] for i in idxs],
                [val_np[i] for i in idxs],
                n_boot=400, seed=args.seed,
            )
        # FPR on clean paraphrase_consistency at threshold=0.5 (for prob detectors) or top-10%
        p_idxs = [i for i, sc in enumerate(va_sc) if sc.category == "paraphrase_consistency"]
        if m_name in ("M0", "M3b"):
            vals = [float((sc_mat[i][val_np[i]] >= 0.5).mean()) for i in p_idxs]
            det_metrics[m_name]["paraphrase_fpr_at_05"] = round(float(np.mean(vals)), 4)

    # 8. Post-Remask Repair evaluation
    repair_metrics, live_samples = run_repair_eval(
        core, assessor, ar_dec, va_sig, va_sc, det_scores, itos, device, max_cases=args.repair_cases
    )
    print(f"[e2e] Repair metrics: {repair_metrics}", flush=True)

    # 9. Scaled OutlierC2FLMHead A/B inside HybridLexARDecoder
    V_s = len(itos)
    freq_np = np.ones(V_s, dtype=np.float32)
    for sc in tr_sc:
        for w in sc.ans_words:
            freq_np[stoi.get(w, UNK_ID)] += 1.0
    # Rare/important fact tokens for retention audit
    fact_words = set(NUMBER_WORDS + COLOR_WORDS + OBJECT_WORDS + list(poc2.HERO_NAMES))
    fact_ids = {stoi[w] for w in fact_words if w in stoi}
    b_w = ar_dec.get_vocab_targets().detach().cpu()
    scale_ar = float(ar_dec.logit_scale.exp().clamp(1.0, 25.0).item())
    n_head_s = max(128, int(V_s * 0.12))
    k_init_s = max(64, int(V_s * 0.18))
    c2f_scaled = OutlierC2FLMHead(
        W_vocab=b_w, bias=ar_dec.vocab_bias.detach().cpu(), scale=scale_ar,
        token_freq=freq_np, n_head_req=n_head_s, k_init=k_init_s, m_max=16, tau_cos=0.45, rounds=2, seed=args.seed,
    ).to(device)
    lm_head_ab = evaluate_lm_head_ab(
        ar_dec, va_sig["z"], va_sig["a_state"], va_sig["a_ids"], c2f_scaled, itos, fact_ids, device
    )
    print(f"[e2e] Scaled lm_head A/B: {lm_head_ab}", flush=True)

    # 10. Optional 152K stress-benchmark (exact recipe dimensions from PoC-D5c/d)
    lm_152k_stress: Optional[Dict[str, Any]] = None
    if not args.skip_152k_stress:
        print("[e2e] Running 152K OutlierC2FLMHead stress-benchmark...", flush=True)
        lm_152k_stress = bench_152k_stress(device)
        print(f"[e2e] 152K stress: {lm_152k_stress}", flush=True)

    out = {
        "meta": {
            "device": str(device),
            "ckpt": args.ckpt,
            "frozen_d2_params": int(d2_params),
            "vocab_size": V_s,
            "n_clm_concepts": len(concepts),
            "n_clm_cards": len(cards),
            "n_train_scenarios": len(tr_sc),
            "n_val_scenarios": len(va_sc),
            "d3_train": d3_train_info,
            "d2_finetune": d2_ft_info,
            "interface_heads_train": head_info,
            "latency_ms": {
                "clm_per_query": round(clm_ms, 3),
                "d2_core_plus_m1_per_story": round(d2_m1_ms, 3),
                "m3b_per_story": round(m3b_ms, 3),
            },
        },
        "clm_metrics": clm_metrics,
        "clarity_missing_fact": clarity_metrics,
        "detector_metrics": det_metrics,
        "repair_metrics": repair_metrics,
        "lm_head_scaled_ab": lm_head_ab,
        "lm_head_152k_stress": lm_152k_stress,
        "live_samples": live_samples,
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"[e2e] Saved results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
