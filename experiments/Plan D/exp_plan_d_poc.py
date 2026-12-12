"""Autonomous Laboratory PoC for Plan D (BEBLaDII).

Tests the core hypothesis of Plan D (experiments/Plan D/plan_d_concept.md, ADR 163):
In a smooth, semantically clustered Grassmannian space Gr(8, 128) anchored by a
2-axis ZCA skeleton (silhouette > +0.25), the combination:
    Masked Diffusion Core + FlowHead + Copy-Adapter + Bidirectional HybridLex Decoder
breaks the FlowHead MSE plateau, produces sharp 4-word cells without chimeras,
and generates coherent stories from 100% [MASK] with hero-name copying.

Stages:
  Stage 0: 2-axis ZCA skeleton from all-MiniLM-L6-v2 (or --random-skeleton for A/B).
  Stage 1: Mini System 1 (~2M params) — Encoder + 1->4 HybridLex Decoder + NoiseRadar.
  Stage 2: Mini System 2 (~4.5M params) — Masked Diffusion Core + Copy-Adapter + FlowHead.
  Eval:    4 mandatory tests every --eval-every steps + Test 5 (Remasking) at the end.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
UNK_ID = 3
VOID_ID = 4
SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<unk>", "<void>"]

WORDS_PER_CELL = 4
N_PROMPT = 4       # 16 words
N_ANS = 12         # 48 words
N_TOTAL = N_PROMPT + N_ANS

NUM_AXES = 8
SEM_DIM = 96
SYN_DIM = 16
POS_DIM = 16
AXIS_DIM = SEM_DIM + SYN_DIM + POS_DIM  # 128
CELL_DIM = NUM_AXES * AXIS_DIM          # 1024

# Semantic clusters for silhouette evaluation (common TinyStories words)
SEMANTIC_CLUSTERS: Dict[str, List[str]] = {
    "animals": ["dog", "cat", "bird", "fish", "bear", "rabbit", "duck", "frog", "horse", "mouse", "cow", "pig"],
    "family": ["mom", "dad", "mother", "father", "sister", "brother", "baby", "grandma", "grandpa", "family"],
    "emotions": ["happy", "sad", "angry", "scared", "excited", "proud", "sorry", "afraid", "glad", "tired"],
    "food": ["apple", "cake", "bread", "milk", "cookie", "soup", "candy", "ice", "cream", "pie", "cheese", "banana"],
    "colors": ["red", "blue", "green", "yellow", "pink", "purple", "orange", "white", "black", "brown"],
    "nature": ["sun", "tree", "flower", "rain", "wind", "sky", "grass", "river", "forest", "mountain", "snow", "star"],
    "motion": ["run", "walk", "jump", "fly", "swim", "climb", "dance", "hop", "fall", "ride"],
    "names": ["lily", "tom", "tim", "ben", "sam", "max", "mia", "lucy", "anna", "sara", "jack", "emma"],
}

HERO_NAMES = {
    "lily", "tom", "tim", "ben", "sam", "max", "mia", "lucy", "anna", "sara",
    "jack", "emma", "bob", "leo", "amy", "ella", "noah", "eva", "dan", "may",
    "suzy", "john", "mary", "jane", "kate", "alex", "luke", "zoe", "ruby", "milo",
}


# ---------------------------------------------------------------------------
# Reproducibility & Grassmannian Geometry
# ---------------------------------------------------------------------------
def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def safe_lorentzian_eigh(G: torch.Tensor, eps: float = 1e-4) -> Tuple[torch.Tensor, torch.Tensor]:
    """Deterministic symmetric eigendecomposition with strictly monotonic diagonal shift."""
    K = G.shape[-1]
    diag_shift = torch.linspace(1.0, float(K), K, device=G.device, dtype=torch.float32) * (eps * 1e-2)
    G_reg = G.float() + torch.diag(diag_shift)
    eigvals, eigvecs = torch.linalg.eigh(G_reg)
    return eigvals, eigvecs


def canonicalize_cell_basis(V: torch.Tensor, eps: float = 1e-4) -> Tuple[torch.Tensor, torch.Tensor]:
    """Strictly deterministic O(K)-invariant canonicalization of cell basis V in R^{..., K, D}.

    1. Computes Gram matrix G = V V^T in float32 (no autocast).
    2. Diagonalizes G via safe_lorentzian_eigh.
    3. Orders eigenvectors by descending eigenvalues.
    4. Aligns basis V_aligned = Q_desc^T V.
    5. Fixes sign of each row deterministically by its max-abs coordinate.
    """
    orig_dtype = V.dtype
    with torch.amp.autocast(device_type=V.device.type, enabled=False):
        V_f32 = torch.nan_to_num(V.float(), nan=0.0, posinf=65000.0, neginf=-65000.0)
        G = torch.matmul(V_f32, V_f32.transpose(-2, -1))
        G = 0.5 * (G + G.transpose(-2, -1))
        eigvals, eigvecs = safe_lorentzian_eigh(G, eps=eps)
        eigvals_desc = F.relu(torch.flip(eigvals, dims=[-1]))
        Q_desc = torch.flip(eigvecs, dims=[-1])

        V_aligned = torch.matmul(Q_desc.transpose(-2, -1), V_f32)
        max_idx = torch.argmax(torch.abs(V_aligned), dim=-1, keepdim=True)
        max_vals = torch.gather(V_aligned, dim=-1, index=max_idx)
        signs = torch.where(max_vals >= 0.0, torch.ones_like(max_vals), -torch.ones_like(max_vals))
        V_canon = V_aligned * signs.detach()
    return V_canon.to(orig_dtype), eigvals_desc.to(orig_dtype)


def sim_gr(V1: torch.Tensor, V2: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """O(K)-invariant Grassmannian density-operator cosine similarity Tr(rho1 rho2)/(||rho1||_F ||rho2||_F).
    Runs strictly in float32 with autocast disabled to avoid fp16 overflow in Gram squares.
    """
    with torch.amp.autocast(device_type=V1.device.type, enabled=False):
        v1 = V1.float()
        v2 = V2.float()
        cross = torch.matmul(v1, v2.transpose(-2, -1))
        num = (cross * cross).sum(dim=(-2, -1))
        g1 = torch.matmul(v1, v1.transpose(-2, -1))
        g2 = torch.matmul(v2, v2.transpose(-2, -1))
        n1 = torch.sqrt((g1 * g1).sum(dim=(-2, -1)).clamp_min(eps * eps))
        n2 = torch.sqrt((g2 * g2).sum(dim=(-2, -1)).clamp_min(eps * eps))
        return num / (n1 * n2 + eps)


def effective_rank(V: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Effective rank exp(H(p)) of Gram matrix G = V V^T."""
    with torch.amp.autocast(device_type=V.device.type, enabled=False):
        v = V.float()
        G = torch.matmul(v, v.transpose(-2, -1))
        G = 0.5 * (G + G.transpose(-2, -1))
        eigvals = torch.linalg.eigvalsh(G).clamp_min(0.0)
        p = eigvals / (eigvals.sum(dim=-1, keepdim=True) + eps)
        ent = -(p * torch.log(p.clamp_min(eps))).sum(dim=-1)
        return torch.exp(ent)


def compute_silhouette_score(emb: np.ndarray, labels: np.ndarray) -> float:
    """Exact cosine silhouette score without requiring scikit-learn."""
    X = emb / (np.linalg.norm(emb, axis=-1, keepdims=True) + 1e-8)
    sim = X @ X.T
    dist = np.clip(1.0 - sim, 0.0, 2.0)
    n = len(labels)
    unique_labels = np.unique(labels)
    if len(unique_labels) < 2 or n < 4:
        return 0.0
    s_vals = []
    for i in range(n):
        same = (labels == labels[i])
        same[i] = False
        if not np.any(same):
            continue
        a_i = float(dist[i, same].mean())
        b_i = min(float(dist[i, labels == lbl].mean()) for lbl in unique_labels if lbl != labels[i])
        denom = max(a_i, b_i, 1e-8)
        s_vals.append((b_i - a_i) / denom)
    return float(np.mean(s_vals)) if s_vals else 0.0


def compute_gram_silhouette(V_words: torch.Tensor, labels: np.ndarray) -> float:
    """Silhouette score using Grassmannian distance d = 1 - sim_gr(V_i, V_j)."""
    n = V_words.shape[0]
    v = V_words.float()
    # Compute pairwise sim_gr
    # V_words: (N, K, D) -> rho_i = V_i^T V_i, ||rho_i||_F = ||V_i V_i^T||_F
    # Efficiently: flatten rho_i = (V_i^T V_i) normalized -> cosine similarity = sim_gr!
    rho = torch.matmul(v.transpose(-2, -1), v).reshape(n, -1)
    rho = F.normalize(rho, dim=-1).cpu().numpy()
    return compute_silhouette_score(rho, labels)


def random_orthogonal_batch(shape_prefix: Tuple[int, ...], k: int, device: torch.device) -> torch.Tensor:
    """Sample random O(k) matrices via QR decomposition."""
    mat = torch.randn(*shape_prefix, k, k, device=device, dtype=torch.float32)
    q, r = torch.linalg.qr(mat)
    d = torch.sign(torch.diagonal(r, dim1=-2, dim2=-1))
    d = torch.where(d == 0, torch.ones_like(d), d)
    return q * d.unsqueeze(-2)


# ---------------------------------------------------------------------------
# Data Loading & Packing (TinyStories -> Whole-Word Cells)
# ---------------------------------------------------------------------------
WORD_RE = re.compile(r"[A-Za-z']+|[.,!?;:]")


def tokenize_story(text: str) -> List[str]:
    return [w.lower() for w in WORD_RE.findall(text)]


def make_synthetic_stories(n_stories: int, seed: int = 42) -> List[List[str]]:
    """Fast synthetic stories for --smoke-test on CPU without internet."""
    rng = random.Random(seed)
    names = SEMANTIC_CLUSTERS["names"]
    animals = SEMANTIC_CLUSTERS["animals"]
    colors = SEMANTIC_CLUSTERS["colors"]
    foods = SEMANTIC_CLUSTERS["food"]
    emotions = SEMANTIC_CLUSTERS["emotions"]
    places = ["park", "garden", "forest", "house", "river", "hill"]
    actions = SEMANTIC_CLUSTERS["motion"]
    stories: List[List[str]] = []
    for _ in range(n_stories):
        hero = rng.choice(names)
        pet = rng.choice(animals)
        col = rng.choice(colors)
        food = rng.choice(foods)
        emo = rng.choice(emotions)
        place = rng.choice(places)
        act = rng.choice(actions)
        txt = (
            f"once upon a time , {hero} had a little {col} {pet} . "
            f"one day , {hero} went to the {place} to {act} and play . "
            f"{hero} found a sweet {food} under a big tree . "
            f"the {pet} was very {emo} and gave {hero} a warm hug . "
            f"{hero} smiled and went home to mom and dad ."
        )
        stories.append(tokenize_story(txt))
    return stories


def load_tinystories_corpus(
    n_train: int,
    n_val: int,
    vocab_size: int,
    smoke_test: bool = False,
) -> Tuple[List[List[int]], List[List[int]], List[str], Dict[str, int]]:
    """Load TinyStories, build whole-word vocab, filter and encode stories."""
    if smoke_test:
        all_toks = make_synthetic_stories(n_train + n_val + 32)
    else:
        from datasets import load_dataset
        print("[Data] Streaming roneneldan/TinyStories...", flush=True)
        ds = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
        needed = int((n_train + n_val) * 1.25)
        all_toks = []
        rng_cut = random.Random(42)
        for ex in ds:
            toks = tokenize_story(ex["text"])
            if len(toks) < 28:
                continue
            if len(toks) > 62:
                # Cut cleanly at sentence end between 32..62 tokens (so dataset has natural variable lengths & <void>)
                target_max = rng_cut.choice([40, 48, 56, 62, 62])
                cut_idx = target_max
                for pos in range(min(target_max, len(toks) - 1), 27, -1):
                    if toks[pos] in (".", "!", "?"):
                        cut_idx = pos + 1
                        break
                toks = toks[:cut_idx]
            all_toks.append(toks)
            if len(all_toks) >= needed:
                break
        print(f"[Data] Collected {len(all_toks)} stories (28..62 words).", flush=True)

    # Build whole-word vocabulary
    counts = Counter()
    for toks in all_toks:
        counts.update(toks)
    # Ensure cluster words & hero names present in corpus are prioritized
    most_common = [w for w, _ in counts.most_common(vocab_size)]
    itos = list(SPECIAL_TOKENS) + [w for w in most_common if w not in SPECIAL_TOKENS]
    stoi = {w: i for i, w in enumerate(itos)}

    # Encode and filter out stories with >10% UNK
    encoded: List[List[int]] = []
    for toks in all_toks:
        ids = [stoi.get(w, UNK_ID) for w in toks]
        unk_frac = sum(1 for i in ids if i == UNK_ID) / max(1, len(ids))
        if unk_frac <= 0.10:
            encoded.append(ids)
            if len(encoded) >= n_train + n_val:
                break

    if len(encoded) < n_train + n_val:
        # Fallback if strict filtering gave slightly fewer
        n_val = min(n_val, max(16, len(encoded) // 10))
        n_train = len(encoded) - n_val

    val_data = encoded[:n_val]
    train_data = encoded[n_val : n_val + n_train]
    print(f"[Data] Vocab={len(itos)}, train={len(train_data)}, val={len(val_data)}", flush=True)
    return train_data, val_data, itos, stoi


def pack_story_to_cells(token_ids: List[int]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack token_ids into:
      prompt_ids: (N_PROMPT, 4)
      ans_ids:    (N_ANS, 4)
      ans_valid:  (N_ANS,) bool (True for content cells, False for VOID cells)
    """
    n_p_toks = N_PROMPT * WORDS_PER_CELL  # 16
    p_toks = list(token_ids[:n_p_toks])
    while len(p_toks) < n_p_toks:
        p_toks.append(PAD_ID)

    rest = list(token_ids[n_p_toks : n_p_toks + N_ANS * WORDS_PER_CELL - 1]) + [EOS_ID]
    n_content_cells = min(N_ANS, max(1, math.ceil(len(rest) / WORDS_PER_CELL)))
    padded_len = n_content_cells * WORDS_PER_CELL
    while len(rest) < padded_len:
        rest.append(PAD_ID)
    rest = rest[:padded_len]

    ans_cells = []
    ans_valid = []
    for c in range(N_ANS):
        if c < n_content_cells:
            ans_cells.append(rest[c * WORDS_PER_CELL : (c + 1) * WORDS_PER_CELL])
            ans_valid.append(True)
        else:
            ans_cells.append([VOID_ID] * WORDS_PER_CELL)
            ans_valid.append(False)

    prompt_t = torch.tensor(p_toks, dtype=torch.long).view(N_PROMPT, WORDS_PER_CELL)
    ans_t = torch.tensor(ans_cells, dtype=torch.long).view(N_ANS, WORDS_PER_CELL)
    valid_t = torch.tensor(ans_valid, dtype=torch.bool)
    return prompt_t, ans_t, valid_t


class TinyStoriesCellDataset(Dataset):
    def __init__(self, stories: List[List[int]]):
        self.items = [pack_story_to_cells(s) for s in stories]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.items[idx]


def decode_ids_to_text(ids: List[int], itos: List[str], stop_at_void: bool = True) -> str:
    words = []
    for i in ids:
        if i == VOID_ID and stop_at_void:
            break
        if i in (PAD_ID, BOS_ID, VOID_ID):
            continue
        if i == EOS_ID:
            break
        words.append(itos[i] if 0 <= i < len(itos) else "<unk>")
    # Pretty punctuation spacing
    out = " ".join(words)
    out = re.sub(r"\s+([.,!?;:])", r"\1", out)
    return out


# ---------------------------------------------------------------------------
# Stage 0: 2-Axis ZCA Skeleton (S_bank in R^{V x 2 x 96})
# ---------------------------------------------------------------------------
def orthogonalize_2x96(raw: np.ndarray) -> np.ndarray:
    """Orthonormalize each (2, 96) frame via Gram-Schmidt -> rk_eff = 2.0 exactly."""
    V = raw.shape[0]
    out = np.zeros((V, 2, SEM_DIM), dtype=np.float32)
    u0 = raw[:, 0, :]
    u0 = u0 / (np.linalg.norm(u0, axis=-1, keepdims=True) + 1e-8)
    r1 = raw[:, 1, :]
    proj = np.sum(r1 * u0, axis=-1, keepdims=True) * u0
    u1 = r1 - proj
    u1 = u1 / (np.linalg.norm(u1, axis=-1, keepdims=True) + 1e-8)
    out[:, 0, :] = u0
    out[:, 1, :] = u1
    return out


def build_skeleton_bank(
    itos: List[str],
    random_skeleton: bool = False,
    smoke_test: bool = False,
    seed: int = 42,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Build frozen S_bank in R^{V x 2 x 96}.

    If random_skeleton=True, builds an isotropic random orthonormal 2-axis bank
    (same rk_eff=2.0 and eff_dim~96, but zero semantic clustering) for A/B control.
    """
    V = len(itos)
    rng = np.random.RandomState(seed)

    if random_skeleton or smoke_test:
        tag = "RANDOM-SKELETON (A/B)" if random_skeleton else "SMOKE-SYNTHETIC"
        print(f"[Stage 0] Building {tag} 2-axis bank (V={V})...", flush=True)
        raw = rng.randn(V, 2, SEM_DIM).astype(np.float32)
        if smoke_test and not random_skeleton:
            # Give semantic clusters shared centroids so smoke-test exercises cluster geometry
            stoi = {w: i for i, w in enumerate(itos)}
            for cname, words in SEMANTIC_CLUSTERS.items():
                center = rng.randn(2, SEM_DIM).astype(np.float32)
                for w in words:
                    if w in stoi:
                        raw[stoi[w]] = center + 0.25 * rng.randn(2, SEM_DIM).astype(np.float32)
        S_np = orthogonalize_2x96(raw)
    else:
        from sentence_transformers import SentenceTransformer
        print(f"[Stage 0] Encoding {V} words with sentence-transformers/all-MiniLM-L6-v2...", flush=True)
        st = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        # Encode regular words (skip special tokens)
        reg_words = itos[len(SPECIAL_TOKENS):]
        emb384 = st.encode(reg_words, batch_size=256, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)

        # PCA/SVD 384D -> 192D (float32)
        mu = emb384.mean(axis=0, keepdims=True)
        centered = emb384 - mu
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        emb192 = centered @ vt[: 2 * SEM_DIM].T  # (V_reg, 192)

        # Interleave PCA components into 2 axes so both axes carry balanced semantic variance
        # Axis 0 gets even PCs (0, 2, 4, ...), Axis 1 gets odd PCs (1, 3, 5, ...)
        cov = (emb192.T @ emb192) / float(len(emb192))
        eigvals, eigvecs = np.linalg.eigh(cov)
        eigvals = np.maximum(eigvals, 1e-6)

        stoi_tmp = {w: i for i, w in enumerate(itos)}
        c_ids_tmp, c_lbl_tmp = [], []
        for cid, (_, words) in enumerate(SEMANTIC_CLUSTERS.items()):
            for w in words:
                if w in stoi_tmp:
                    c_ids_tmp.append(stoi_tmp[w])
                    c_lbl_tmp.append(cid)

        # Build 2-axis frame: axis 0 = top-96 PCs (carries primary semantic clusters),
        # axis 1 = PCs 96:192 (carries fine-grained orthogonal semantics)
        best_S_np = None
        best_score = -1e9
        for power in (0.25, 0.15, 0.05, 0.0):
            inv_p = np.power(eigvals + 0.05, -power)
            W_zca = (eigvecs * inv_p[None, :]) @ eigvecs.T
            zca = emb192 @ W_zca

            raw_cand = np.zeros((V, 2, SEM_DIM), dtype=np.float32)
            raw_cand[len(SPECIAL_TOKENS):, 0, :] = zca[:, :SEM_DIM]
            raw_cand[len(SPECIAL_TOKENS):, 1, :] = zca[:, SEM_DIM : 2 * SEM_DIM]
            raw_cand[:len(SPECIAL_TOKENS)] = rng.randn(len(SPECIAL_TOKENS), 2, SEM_DIM).astype(np.float32)
            S_cand = orthogonalize_2x96(raw_cand)

            # Evaluate silhouette (Grassmannian + axis-0 cosine) & eff_dim
            S_t = torch.from_numpy(S_cand)
            sil_gr = compute_gram_silhouette(S_t[c_ids_tmp], np.array(c_lbl_tmp)) if len(c_ids_tmp) >= 8 else 0.0
            sil_cos = compute_silhouette_score(S_cand[c_ids_tmp, 0, :], np.array(c_lbl_tmp)) if len(c_ids_tmp) >= 8 else 0.0
            reg_f = S_t[len(SPECIAL_TOKENS):].reshape(-1, SEM_DIM)
            ev96 = torch.linalg.eigvalsh((reg_f.T @ reg_f) / float(reg_f.shape[0])).clamp_min(1e-12)
            p96 = ev96 / ev96.sum()
            ed96 = float(torch.exp(-(p96 * torch.log(p96)).sum()).item())
            print(f"  [Stage 0 ZCA sweep] power={power:.2f} -> eff_dim_96={ed96:.2f}, sil_gr={sil_gr:+.4f}, sil_cos0={sil_cos:+.4f}", flush=True)
            if sil_cos >= 0.25 and ed96 >= 45.0:
                best_S_np = S_cand
                break
            if sil_cos > best_score:
                best_score = sil_cos
                best_S_np = S_cand
        S_np = best_S_np

    S_bank = torch.from_numpy(S_np)  # (V, 2, 96)

    # Compute Stage 0 geometry diagnostics
    reg_flat = S_bank[len(SPECIAL_TOKENS):].reshape(-1, SEM_DIM)  # (2*V_reg, 96)
    cov96 = (reg_flat.T @ reg_flat) / float(reg_flat.shape[0])
    ev = torch.linalg.eigvalsh(cov96).clamp_min(1e-12)
    p = ev / ev.sum()
    eff_dim = float(torch.exp(-(p * torch.log(p)).sum()).item())
    rk_mean = float(effective_rank(S_bank[len(SPECIAL_TOKENS):]).mean().item())

    # Cluster silhouette on SEMANTIC_CLUSTERS
    stoi = {w: i for i, w in enumerate(itos)}
    c_ids, c_labels = [], []
    for cid, (_, words) in enumerate(SEMANTIC_CLUSTERS.items()):
        for w in words:
            if w in stoi:
                c_ids.append(stoi[w])
                c_labels.append(cid)
    sil = compute_gram_silhouette(S_bank[c_ids], np.array(c_labels)) if len(c_ids) >= 8 else 0.0

    stats = {"eff_dim_96": eff_dim, "rk_eff_word": rk_mean, "silhouette_sbank": sil, "n_cluster_words": len(c_ids)}
    print(
        f"[Stage 0] S_bank ready: shape={tuple(S_bank.shape)}, "
        f"eff_dim_96={eff_dim:.2f}, rk_eff={rk_mean:.3f}, silhouette={sil:+.4f} (n={len(c_ids)})",
        flush=True,
    )
    return S_bank, stats


# ---------------------------------------------------------------------------
# Stage 1: Mini System 1 (~2M params)
# ---------------------------------------------------------------------------
class MiniPlanDEncoder(nn.Module):
    """Encodes 4 words into a canonicalized Gr(8, 128) cell.

    - Semantic channels 0:96: frozen 2-axis S_bank + lightweight residual adapter delta_in.
    - Syntax channels 96:112: 2-layer Transformer over the 4 slots (captures local phrase syntax).
    - Position channels 112:128: fixed orthonormal slot signatures + light learned refinement.
    - Output passes through strictly deterministic canonicalize_cell_basis(V).
    """

    def __init__(self, S_bank: torch.Tensor, d_syn: int = 192, use_eigh_canon: bool = False):
        super().__init__()
        V = S_bank.shape[0]
        self.use_eigh_canon = use_eigh_canon
        self.register_buffer("S_bank", S_bank.clone())  # (V, 2, 96)

        # Lightweight semantic adapter (zero-initialized output -> starts on exact ZCA skeleton)
        self.delta_in = nn.Sequential(
            nn.Linear(2 * SEM_DIM, 192),
            nn.SiLU(),
            nn.Linear(192, 2 * SEM_DIM),
        )
        nn.init.zeros_(self.delta_in[-1].weight)
        nn.init.zeros_(self.delta_in[-1].bias)
        self.sem_delta_scale = 0.25

        # Context-syntax module across the 4 word slots of a cell
        self.slot_proj = nn.Linear(2 * SEM_DIM, d_syn)
        self.slot_pos = nn.Parameter(torch.randn(1, WORDS_PER_CELL, d_syn) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_syn, nhead=4, dim_feedforward=d_syn * 2, dropout=0.0,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.syn_tr = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.syn_out = nn.Linear(d_syn, 2 * SYN_DIM)  # 2 axes x 16D per word

        # Fixed orthonormal position signatures for 4 slots (2 axes x 16D each)
        pos_init = torch.zeros(WORDS_PER_CELL, 2, POS_DIM)
        for s in range(WORDS_PER_CELL):
            pos_init[s, 0, s * 4 : s * 4 + 2] = 1.0 / math.sqrt(2.0)
            pos_init[s, 1, s * 4 + 2 : s * 4 + 4] = 1.0 / math.sqrt(2.0)
        self.register_buffer("pos_sig", pos_init)
        self.pos_scale = nn.Parameter(torch.tensor(0.35))
        self.syn_scale = nn.Parameter(torch.tensor(0.30))

    def encode_single_words(self, word_ids: torch.Tensor) -> torch.Tensor:
        """Encode isolated single words into (B, 2, 96) semantic frames (for L_anchor & L_rank_word)."""
        s = self.S_bank[word_ids]  # (..., 2, 96)
        s_flat = s.reshape(*word_ids.shape, 2 * SEM_DIM)
        delta = self.delta_in(s_flat).reshape(*word_ids.shape, 2, SEM_DIM)
        sem = s + self.sem_delta_scale * delta
        # Normalize each axis to unit norm (preserves ~2-axis structure)
        sem = F.normalize(sem, dim=-1)
        return sem

    def forward(self, word_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """word_ids: (B, N, 4) -> V_canon: (B, N, 8, 128), eigvals: (B, N, 8)."""
        B, N, W = word_ids.shape
        assert W == WORDS_PER_CELL
        flat_ids = word_ids.reshape(B * N, W)

        # 1. Semantic 0:96 from frozen S_bank + light adapter
        sem = self.encode_single_words(flat_ids)  # (BN, 4, 2, 96)
        # Scale down PAD slots slightly in semantics so isolated words keep rk_eff ~ 2.0
        is_pad = (flat_ids == PAD_ID).unsqueeze(-1).unsqueeze(-1)
        sem_masked = torch.where(is_pad, sem * 0.15, sem)

        # 2. Syntax 96:112 via 2-layer Transformer over the 4 slots
        h = self.slot_proj(sem.reshape(B * N, W, 2 * SEM_DIM)) + self.slot_pos
        h = self.syn_tr(h)
        syn = F.normalize(self.syn_out(h).reshape(B * N, W, 2, SYN_DIM), dim=-1) * self.syn_scale.clamp(0.05, 0.8)

        # 3. Position 112:128
        pos = self.pos_sig.unsqueeze(0).expand(B * N, -1, -1, -1) * self.pos_scale.clamp(0.1, 0.8)

        # Assemble (BN, 8, 128)
        V_raw = torch.cat([sem_masked, syn, pos], dim=-1).reshape(B, N, NUM_AXES, AXIS_DIM)
        # Normalize overall cell scale to ~unit Frobenius norm per axis
        V_raw = V_raw / math.sqrt(float(NUM_AXES))
        if self.use_eigh_canon:
            V_out, eigvals = canonicalize_cell_basis(V_raw)
        else:
            # Slot-aligned canonical basis: axes (2s, 2s+1) stay smoothly bound to slot s
            # (eliminates discontinuous eigh axis-swaps on near-degenerate spectra for FlowHead!)
            V_out = V_raw
            eigvals = None
        return V_out, eigvals


class SetCrossAttentionUnpacker(nn.Module):
    """O(8)-invariant 1->4 unpacker via Cross-Attention from 4 slot queries to 8 cell axes."""

    def __init__(self, d_model: int = 256, n_heads: int = 4):
        super().__init__()
        self.axis_proj = nn.Sequential(
            nn.Linear(AXIS_DIM, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.slot_queries = nn.Parameter(torch.randn(1, WORDS_PER_CELL, d_model) * 0.05)
        self.cross_attn1 = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )
        self.norm3 = nn.LayerNorm(d_model)

    def forward(self, V: torch.Tensor) -> torch.Tensor:
        """V: (B, N, 8, 128) -> slots: (B, N, 4, d_model)."""
        B, N, K, D = V.shape
        kv = self.axis_proj(V.reshape(B * N, K, D))  # (BN, 8, d_model)
        q = self.slot_queries.expand(B * N, -1, -1)  # (BN, 4, d_model)
        h, _ = self.cross_attn1(q, kv, kv, need_weights=False)
        h = self.norm1(q + h)
        h2, _ = self.self_attn(h, h, h, need_weights=False)
        h = self.norm2(h + h2)
        h = self.norm3(h + self.ffn(h))
        return h.reshape(B, N, WORDS_PER_CELL, -1)


class NoiseRadarHead(nn.Module):
    """O(8)-invariant noise estimator predicting corruption level sigma in [0, 1]."""

    def __init__(self, hidden: int = 128):
        super().__init__()
        self.axis_mlp = nn.Sequential(
            nn.Linear(AXIS_DIM, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden + NUM_AXES + 2, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, V: torch.Tensor) -> torch.Tensor:
        """V: (..., 8, 128) -> sigma_hat: (...,) in [0, 1]."""
        orig_shape = V.shape[:-2]
        v = V.reshape(-1, NUM_AXES, AXIS_DIM)
        with torch.amp.autocast(device_type=V.device.type, enabled=False):
            vf = v.float() * 25.0  # bring typical std ~0.04 to O(1) for strong spectral signal
            G = torch.matmul(vf, vf.transpose(-2, -1))
            G = 0.5 * (G + G.transpose(-2, -1))
            eigvals = torch.flip(torch.linalg.eigvalsh(G).clamp_min(0.0), dims=[-1])  # (M, 8)
            norm_sq = (vf * vf).sum(dim=(-2, -1), keepdim=False).unsqueeze(-1) / 100.0
            p = eigvals / (eigvals.sum(dim=-1, keepdim=True) + 1e-8)
            rk = torch.exp(-(p * torch.log(p.clamp_min(1e-8))).sum(dim=-1, keepdim=True)) / float(NUM_AXES)
            eig_feat = torch.log1p(eigvals)
        h_axes = self.axis_mlp(vf.to(v.dtype)).mean(dim=-2)  # O(8) symmetric mean over axes
        feat = torch.cat([h_axes, eig_feat.to(h_axes.dtype), norm_sq.to(h_axes.dtype), rk.to(h_axes.dtype)], dim=-1)
        return torch.sigmoid(self.head(feat).squeeze(-1)).reshape(orig_shape)


class MiniPlanDDecoder(nn.Module):
    """Bidirectional 1->4 HybridLex Decoder with 192D cosine logits over S_bank + delta_word."""

    def __init__(self, S_bank: torch.Tensor, d_model: int = 256):
        super().__init__()
        V = S_bank.shape[0]
        self.register_buffer("S_bank_flat", S_bank.reshape(V, 2 * SEM_DIM).clone())
        self.unpacker = SetCrossAttentionUnpacker(d_model=d_model, n_heads=4)

        # 2 contextual layers across cells (operating on pooled cell representation + residual to slots)
        self.cell_in = nn.Linear(WORDS_PER_CELL * d_model, d_model)
        ctx_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=d_model * 2, dropout=0.0,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.ctx_tr = nn.TransformerEncoder(ctx_layer, num_layers=2)
        self.ctx_gate = nn.Linear(d_model, d_model)
        nn.init.zeros_(self.ctx_gate.weight)
        nn.init.zeros_(self.ctx_gate.bias)

        self.to_192 = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 2 * SEM_DIM),
        )
        self.delta_word = nn.Sequential(
            nn.Linear(2 * SEM_DIM, 192),
            nn.SiLU(),
            nn.Linear(192, 2 * SEM_DIM),
        )
        nn.init.zeros_(self.delta_word[-1].weight)
        nn.init.zeros_(self.delta_word[-1].bias)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(20.0)))
        self.vocab_bias = nn.Parameter(torch.zeros(V))
        self.radar = NoiseRadarHead(hidden=128)

    def get_vocab_targets(self) -> torch.Tensor:
        return F.normalize(self.S_bank_flat + 0.25 * self.delta_word(self.S_bank_flat), dim=-1)

    def forward(self, V: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """V: (B, N, 8, 128) -> logits: (B, N, 4, V), radar_sigma: (B, N)."""
        B, N, _, _ = V.shape
        slots = self.unpacker(V)  # (B, N, 4, d_model)
        if N > 1:
            cell_ctx = self.cell_in(slots.reshape(B, N, -1))
            cell_ctx = self.ctx_tr(cell_ctx)
            slots = slots + self.ctx_gate(cell_ctx).unsqueeze(2)
        p = F.normalize(self.to_192(slots), dim=-1)  # (B, N, 4, 192)
        b_w = self.get_vocab_targets()  # (V, 192)
        scale = self.logit_scale.exp().clamp(1.0, 50.0)
        logits = scale * torch.matmul(p, b_w.T) + self.vocab_bias
        radar_sigma = self.radar(V)
        return logits, radar_sigma


# ---------------------------------------------------------------------------
# Stage 2: Mini System 2 (~4.5M params) — Masked Diffusion + Copy-Adapter + FlowHead
# ---------------------------------------------------------------------------
class MaskedDiffusionBlock(nn.Module):
    """Transformer block with Self-Attention on canvas + Cross-Attention on prompt (returns attn weights)."""

    def __init__(self, d_model: int = 384, n_heads: int = 6):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm3 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 3),
            nn.GELU(),
            nn.Linear(d_model * 3, d_model),
        )

    def forward(
        self,
        x: torch.Tensor,
        p_mem: torch.Tensor,
        prompt_dropped: torch.Tensor,
        need_attn_weights: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        h = self.norm1(x)
        sa, _ = self.self_attn(h, h, h, need_weights=False)
        x = x + sa

        h2 = self.norm2(x)
        ca, attn_w = self.cross_attn(
            h2, p_mem, p_mem, need_weights=need_attn_weights, average_attn_weights=True
        )
        # Zero out prompt cross-attention for CFG-unconditioned items
        keep = (~prompt_dropped).float().view(-1, 1, 1).to(ca.dtype)
        x = x + ca * keep

        x = x + self.ffn(self.norm3(x))
        return x, attn_w


class MaskedDiffusionCore(nn.Module):
    """6-layer Masked Diffusion Core (~2.5M) + Copy-Adapter (~0.2M) + Tension Head + Aux 192D MLM Head."""

    def __init__(self, S_bank_flat: torch.Tensor, d_model: int = 384, n_heads: int = 6, n_layers: int = 6):
        super().__init__()
        self.d_model = d_model
        V = S_bank_flat.shape[0]
        self.register_buffer("S_bank_flat", F.normalize(S_bank_flat.clone().float(), dim=-1))  # (V, 192)
        self.in_proj = nn.Sequential(
            nn.Linear(CELL_DIM, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.prompt_proj = nn.Sequential(
            nn.Linear(CELL_DIM, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.mask_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.05)
        self.ans_pos = nn.Parameter(torch.randn(1, N_ANS, d_model) * 0.02)
        self.prompt_pos = nn.Parameter(torch.randn(1, N_PROMPT, d_model) * 0.02)
        self.null_prompt = nn.Parameter(torch.randn(1, N_PROMPT, d_model) * 0.02)

        self.blocks = nn.ModuleList([MaskedDiffusionBlock(d_model, n_heads) for _ in range(n_layers)])
        self.out_norm = nn.LayerNorm(d_model)

        # Copy-Adapter: sharp cross-attention pointer + scalar copy gate g_i in [0, 1]
        self.copy_sharpness = nn.Parameter(torch.tensor(4.0))
        self.copy_gate_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, 1),
        )
        nn.init.constant_(self.copy_gate_head[-1].bias, 0.0)

        # Lightweight tension head for Concept-Swap / Remasking
        self.tension_head = nn.Sequential(
            nn.Linear(d_model + CELL_DIM, 192),
            nn.SiLU(),
            nn.Linear(192, 1),
        )

        # Core draft head: predicts normalized cell draft mu(z_i) in (B, N_ANS, 1024)
        # Used as the starting prior x_1 = mu(z_i) + sigma_bridge * eps for Bridge AxisFlowHead,
        # and supervised directly via MSE + 192D semantic CE over frozen S_bank.
        self.draft_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, CELL_DIM),
        )
        self.aux_logit_scale = nn.Parameter(torch.tensor(math.log(20.0)))
        self.aux_vocab_bias = nn.Parameter(torch.zeros(V))

    def predict_draft(self, z: torch.Tensor) -> torch.Tensor:
        """Predict cell draft mu(z) in normalized cell space (..., 1024)."""
        return self.draft_head(z)

    def aux_mlm_logits_from_draft(self, mu: torch.Tensor) -> torch.Tensor:
        """Project draft semantics mu[..., :96] -> 4 x 192D cosine logits over frozen S_bank."""
        orig = mu.shape[:-1]
        sem = mu.reshape(*orig, NUM_AXES, AXIS_DIM)[..., :SEM_DIM]
        p = sem.reshape(*orig, WORDS_PER_CELL, 2 * SEM_DIM)
        p = F.normalize(p.float(), dim=-1, eps=1e-4)
        scale = self.aux_logit_scale.exp().clamp(1.0, 50.0).float()
        return scale * torch.matmul(p, self.S_bank_flat.T) + self.aux_vocab_bias.float()

    def forward(
        self,
        x_ans_norm: torch.Tensor,
        mask_in: torch.Tensor,
        x_prompt_norm: torch.Tensor,
        prompt_dropped: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        x_ans_norm:    (B, N_ANS, 1024) normalized clean canvas cells
        mask_in:       (B, N_ANS) bool (True -> replaced by [MASK])
        x_prompt_norm: (B, N_PROMPT, 1024) normalized prompt cells
        prompt_dropped:(B,) bool (True -> CFG unconditional)
        Returns:
          z:           (B, N_ANS, d_model)
          v_ref:       (B, N_ANS, 1024) Copy-Adapter weighted prompt latent (0 if dropped)
          copy_gate:   (B, N_ANS, 1) in [0, 1]
          tension_log: (B, N_ANS) logits for Concept-Swap conflict detection
        """
        B = x_ans_norm.shape[0]
        h_ans = self.in_proj(x_ans_norm)
        m = mask_in.unsqueeze(-1)
        h_ans = torch.where(m, self.mask_token.expand(B, N_ANS, -1), h_ans) + self.ans_pos

        h_prompt = self.prompt_proj(x_prompt_norm) + self.prompt_pos
        drop_mask = prompt_dropped.view(B, 1, 1)
        h_prompt = torch.where(drop_mask, self.null_prompt.expand(B, -1, -1), h_prompt)

        attn_w = None
        for idx, blk in enumerate(self.blocks):
            is_last = (idx == len(self.blocks) - 1)
            h_ans, w = blk(h_ans, h_prompt, prompt_dropped, need_attn_weights=is_last)
            if is_last:
                attn_w = w  # (B, N_ANS, N_PROMPT)

        z = self.out_norm(h_ans)

        # Copy-Adapter: sharpen cross-attention weights -> V_ref
        sharp = self.copy_sharpness.clamp(1.0, 12.0)
        alpha = F.softmax(torch.log(attn_w.clamp_min(1e-6)) * sharp, dim=-1)  # (B, N_ANS, N_PROMPT)
        v_ref = torch.bmm(alpha, x_prompt_norm)  # (B, N_ANS, 1024)
        keep_p = (~prompt_dropped).float().view(B, 1, 1).to(v_ref.dtype)
        v_ref = v_ref * keep_p
        copy_gate = torch.sigmoid(self.copy_gate_head(z)) * keep_p  # (B, N_ANS, 1)

        # Tension logits on current canvas cells
        tension_in = torch.cat([z, x_ans_norm], dim=-1)
        tension_log = self.tension_head(tension_in).squeeze(-1)
        return z, v_ref, copy_gate, tension_log


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_dim: int, freq_dim: int = 128):
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.freq_dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(1, half))
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0) * 100.0
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return self.mlp(emb.to(self.mlp[0].weight.dtype))


class IntraCellAxisBlock(nn.Module):
    """Intra-cell cross-axis Transformer block with AdaLN-Zero conditioning (no bottleneck)."""

    def __init__(self, d_axis: int = 256, n_heads: int = 4):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_axis, elementwise_affine=False, eps=1e-6)
        self.attn = nn.MultiheadAttention(d_axis, n_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(d_axis, elementwise_affine=False, eps=1e-6)
        self.ffn = nn.Sequential(
            nn.Linear(d_axis, d_axis * 2),
            nn.GELU(),
            nn.Linear(d_axis * 2, d_axis),
        )
        self.ada = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_axis, d_axis),
            nn.SiLU(),
            nn.Linear(d_axis, 6 * d_axis),
        )
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """x: (M, 8, d_axis), c: (M, 8, d_axis)."""
        sh1, sc1, g1, sh2, sc2, g2 = self.ada(c).chunk(6, dim=-1)
        h1 = self.norm1(x) * (1.0 + sc1) + sh1
        attn_out, _ = self.attn(h1, h1, h1, need_weights=False)
        x = x + g1 * attn_out
        h2 = self.norm2(x) * (1.0 + sc2) + sh2
        x = x + g2 * self.ffn(h2)
        return x


class FlowHead(nn.Module):
    """AxisFlowHead: intra-cell cross-axis Transformer over 8 axes (d_axis=256 -> 2048D total, no bottleneck).

    Uses x_0-parameterization (predicts clean normalized cell x_0 directly) with Rectified Flow
    ODE sampling v = (x_t - x0_hat) / t, allowing direct 192D semantic CE supervision on x0_hat
    without running the full decoder.
    """

    def __init__(
        self,
        cell_dim: int = CELL_DIM,
        cond_dim: int = 384,
        d_axis: int = 256,
        depth: int = 4,
        n_heads: int = 4,
    ):
        super().__init__()
        self.d_axis = d_axis
        self.in_proj = nn.Linear(AXIS_DIM, d_axis)
        self.axis_pos = nn.Parameter(torch.randn(1, NUM_AXES, d_axis) * 0.02)

        # Per-axis conditioning from core context z_i (384 -> 8 x 256)
        self.z_proj = nn.Sequential(
            nn.LayerNorm(cond_dim, eps=1e-6),
            nn.Linear(cond_dim, d_axis * 2),
            nn.SiLU(),
            nn.Linear(d_axis * 2, NUM_AXES * d_axis),
        )
        # Per-axis conditioning from Copy-Adapter reference (8 x 128 -> 8 x 256)
        self.copy_proj = nn.Sequential(
            nn.LayerNorm(AXIS_DIM, eps=1e-6),
            nn.Linear(AXIS_DIM, d_axis),
        )
        nn.init.normal_(self.copy_proj[-1].weight, std=0.02)
        nn.init.zeros_(self.copy_proj[-1].bias)

        self.t_emb = TimestepEmbedder(d_axis)
        self.blocks = nn.ModuleList([IntraCellAxisBlock(d_axis=d_axis, n_heads=n_heads) for _ in range(depth)])
        self.final_norm = nn.LayerNorm(d_axis, elementwise_affine=False, eps=1e-6)
        self.final_ada = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_axis, d_axis),
            nn.SiLU(),
            nn.Linear(d_axis, 2 * d_axis),
        )
        self.out_proj = nn.Linear(d_axis, AXIS_DIM)
        nn.init.zeros_(self.final_ada[-1].weight)
        nn.init.zeros_(self.final_ada[-1].bias)
        nn.init.normal_(self.out_proj.weight, std=0.05)
        nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        x_t: torch.Tensor,
        t_loc: torch.Tensor,
        z: torch.Tensor,
        copy_vec: torch.Tensor,
    ) -> torch.Tensor:
        """Predict clean x_0 in (M, 1024) from noisy x_t (M, 1024), t_loc (M,), z (M, 384), copy_vec (M, 1024)."""
        M = x_t.shape[0]
        h = self.in_proj(x_t.reshape(M, NUM_AXES, AXIS_DIM)) + self.axis_pos
        c_z = self.z_proj(z).reshape(M, NUM_AXES, self.d_axis)
        c_copy = self.copy_proj(copy_vec.reshape(M, NUM_AXES, AXIS_DIM))
        c_t = self.t_emb(t_loc).unsqueeze(1)
        c = c_z + c_copy + c_t + self.axis_pos

        for blk in self.blocks:
            h = blk(h, c)
        shift, scale = self.final_ada(c).chunk(2, dim=-1)
        h = self.final_norm(h) * (1.0 + scale) + shift
        x0_pred = self.out_proj(h).reshape(M, CELL_DIM)
        return x0_pred

    @torch.no_grad()
    def sample(
        self,
        z_cond: torch.Tensor,
        copy_cond: torch.Tensor,
        mu_cond: torch.Tensor,
        z_uncond: Optional[torch.Tensor] = None,
        copy_uncond: Optional[torch.Tensor] = None,
        mu_uncond: Optional[torch.Tensor] = None,
        sigma_bridge: float = 0.65,
        std_v: float = 1.0,
        cfg: float = 1.0,
        steps: int = 20,
        noise: Optional[torch.Tensor] = None,
        use_amp: bool = False,
        amp_dtype: torch.dtype = torch.float16,
    ) -> torch.Tensor:
        """Bridge Rectified Flow Euler integration t: 1.0 -> 0.0 starting from x_1 = mu(z) + sigma_bridge * eps."""
        orig_shape = z_cond.shape[:-1]
        zc = z_cond.reshape(-1, z_cond.shape[-1])
        cc = copy_cond.reshape(-1, CELL_DIM)
        mc = mu_cond.reshape(-1, CELL_DIM).float()
        use_cfg = (z_uncond is not None and cfg != 1.0)
        zu = z_uncond.reshape(-1, z_cond.shape[-1]) if use_cfg else None
        cu = copy_uncond.reshape(-1, CELL_DIM) if (use_cfg and copy_uncond is not None) else (torch.zeros_like(cc) if use_cfg else None)
        mu_start = mc
        M = zc.shape[0]
        device = zc.device

        eps = noise.reshape(M, CELL_DIM).to(device=device, dtype=torch.float32) if noise is not None else torch.randn((M, CELL_DIM), device=device, dtype=torch.float32)
        x = mu_start + float(sigma_bridge) * eps
        t_grid = torch.linspace(1.0, 0.0, steps + 1, device=device, dtype=torch.float32)
        for s in range(steps):
            tc = float(t_grid[s].item())
            tn = float(t_grid[s + 1].item())
            t_vec = torch.full((M,), tc, device=device, dtype=torch.float32)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                x0_c = self.forward(x, t_vec, zc, cc).float()
                if use_cfg:
                    x0_u = self.forward(x, t_vec, zu, cu).float()
                    x0_hat = x0_u + float(cfg) * (x0_c - x0_u)
                else:
                    x0_hat = x0_c
            if s == steps - 1 or tc <= 1e-4:
                x = x0_hat
            else:
                alpha = tn / tc
                x = alpha * x + (1.0 - alpha) * x0_hat

        V = (x * std_v).view(*orig_shape, NUM_AXES, AXIS_DIM)
        return V


# ---------------------------------------------------------------------------
# Stage 1 Training & Validation Gate
# ---------------------------------------------------------------------------
def evaluate_system1(
    encoder: MiniPlanDEncoder,
    decoder: MiniPlanDDecoder,
    val_loader: DataLoader,
    itos: List[str],
    device: torch.device,
) -> Dict[str, float]:
    encoder.eval()
    decoder.eval()
    clean_ok, clean_tot = 0, 0
    noisy_ok, noisy_tot = 0, 0
    rk_cells: List[float] = []
    radar_err_clean: List[float] = []
    radar_err_noisy: List[float] = []

    with torch.no_grad():
        for p_ids, a_ids, _ in val_loader:
            all_ids = torch.cat([p_ids, a_ids], dim=1).to(device)  # (B, 16, 4)
            V, _ = encoder(all_ids)
            rk_cells.append(float(effective_rank(V).mean().item()))

            logits, rad = decoder(V)
            preds = logits.argmax(dim=-1)
            clean_ok += int((preds == all_ids).sum().item())
            clean_tot += int(all_ids.numel())
            radar_err_clean.append(float(rad.mean().item()))

            # sigma = 0.2 noise corruption
            std_v = float(V.std().item()) + 1e-6
            V_noisy, _ = canonicalize_cell_basis(V + 0.2 * std_v * torch.randn_like(V))
            logits_n, rad_n = decoder(V_noisy)
            preds_n = logits_n.argmax(dim=-1)
            noisy_ok += int((preds_n == all_ids).sum().item())
            noisy_tot += int(all_ids.numel())
            radar_err_noisy.append(float(rad_n.mean().item()))

        # Isolated single-word metrics: rk_eff(word) & cluster/silhouette
        stoi = {w: i for i, w in enumerate(itos)}
        c_ids, c_labels = [], []
        for cid, (_, words) in enumerate(SEMANTIC_CLUSTERS.items()):
            for w in words:
                if w in stoi:
                    c_ids.append(stoi[w])
                    c_labels.append(cid)
        if len(c_ids) >= 8:
            w_t = torch.tensor(c_ids, device=device, dtype=torch.long)
            sem_w = encoder.encode_single_words(w_t)  # (M, 2, 96)
            rk_word = float(effective_rank(sem_w).mean().item())
            sil = compute_gram_silhouette(sem_w, np.array(c_labels))
        else:
            rk_word, sil = 2.0, 0.0

    return {
        "tok_acc_clean": clean_ok / max(1, clean_tot),
        "tok_acc_sigma02": noisy_ok / max(1, noisy_tot),
        "silhouette": sil,
        "rk_eff_word": rk_word,
        "rk_eff_cell": float(np.mean(rk_cells)),
        "rad_clean": float(np.mean(radar_err_clean)),
        "rad_sigma02": float(np.mean(radar_err_noisy)),
    }


def train_system1(
    encoder: MiniPlanDEncoder,
    decoder: MiniPlanDDecoder,
    train_loader: DataLoader,
    val_loader: DataLoader,
    itos: List[str],
    steps: int,
    lr: float,
    device: torch.device,
    use_amp: bool,
    random_skeleton: bool,
) -> Dict[str, float]:
    params = list(encoder.parameters()) + list(decoder.parameters())
    n_params = sum(p.numel() for p in params if p.requires_grad)
    print(f"\n=== Stage 1: Training Mini System 1 ({n_params/1e6:.2f}M params, {steps} steps) ===", flush=True)

    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr * 0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    V_vocab = len(itos)
    it = iter(train_loader)
    t0 = time.time()

    for step in range(1, steps + 1):
        encoder.train()
        decoder.train()
        try:
            p_ids, a_ids, _ = next(it)
        except StopIteration:
            it = iter(train_loader)
            p_ids, a_ids, _ = next(it)

        all_ids = torch.cat([p_ids, a_ids], dim=1).to(device)  # (B, 16, 4)
        B, N, _ = all_ids.shape

        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            V_clean, _ = encoder(all_ids)
            std_v = V_clean.detach().std().clamp_min(1e-4)

            # Noise corruption: 30% clean (sigma=0), 70% sigma ~ Uniform(0, 0.55)
            sigma = torch.rand((B, N), device=device) * 0.55
            is_clean = torch.rand((B, N), device=device) < 0.30
            sigma = torch.where(is_clean, torch.zeros_like(sigma), sigma)
            noise = torch.randn_like(V_clean) * (sigma.unsqueeze(-1).unsqueeze(-1) * std_v)
            V_in = V_clean + noise
            # Random O(8) rotation on 50% of cells to enforce exact O(8) invariance in decoder/radar
            if step % 2 == 0:
                R = random_orthogonal_batch((B, N), NUM_AXES, device).to(V_in.dtype)
                V_in = torch.matmul(R, V_in)

            logits, rad_pred = decoder(V_in)
            loss_ce = F.cross_entropy(logits.reshape(-1, V_vocab), all_ids.reshape(-1))
            loss_radar = F.mse_loss(rad_pred.float(), sigma.float())

            # Single-word anchor & rank regularization on random subset of vocabulary
            w_sample = torch.randint(len(SPECIAL_TOKENS), V_vocab, (128,), device=device)
            sem_w = encoder.encode_single_words(w_sample)  # (128, 2, 96)
            s_ref = encoder.S_bank[w_sample]
            loss_anchor = (1.0 - sim_gr(sem_w, s_ref)).mean()
            rk_w = effective_rank(sem_w)
            loss_rank = F.huber_loss(rk_w, torch.full_like(rk_w, 2.0), delta=0.2)

            loss = loss_ce + 1.0 * loss_anchor + 0.5 * loss_rank + 10.0 * loss_radar

        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()

        if step == 1 or step % max(1, steps // 5) == 0 or step == steps:
            elapsed = time.time() - t0
            print(
                f"  [S1 step {step:4d}/{steps}] loss={loss.item():.4f} "
                f"(ce={loss_ce.item():.4f}, anc={loss_anchor.item():.4f}, rk={loss_rank.item():.4f}, rad={loss_radar.item():.4f}) "
                f"[{elapsed:.1f}s]",
                flush=True,
            )

    metrics = evaluate_system1(encoder, decoder, val_loader, itos, device)
    print(
        f"[S1 Gate] TokAcc(clean)={metrics['tok_acc_clean']*100:.2f}% | "
        f"TokAcc(s=0.2)={metrics['tok_acc_sigma02']*100:.2f}% | "
        f"silhouette={metrics['silhouette']:+.4f} | "
        f"rk_word={metrics['rk_eff_word']:.2f} | rk_cell={metrics['rk_eff_cell']:.2f} | "
        f"rad(clean/0.2)={metrics['rad_clean']:.3f}/{metrics['rad_sigma02']:.3f}",
        flush=True,
    )

    gate_ok = (
        metrics["tok_acc_clean"] > 0.98
        and metrics["tok_acc_sigma02"] > 0.93
        and (random_skeleton or metrics["silhouette"] > 0.25)
        and (1.8 <= metrics["rk_eff_word"] <= 2.5)
        and (5.5 <= metrics["rk_eff_cell"] <= 7.5)
    )
    print(f"[S1 Gate] Status: {'PASS' if gate_ok else 'SOFT-WARN (continuing to Stage 2)'}", flush=True)
    return metrics


# ---------------------------------------------------------------------------
# Stage 2: MAR Masking, Training & 5 Validation Tests
# ---------------------------------------------------------------------------
def sample_mar_mask(ans_valid: torch.Tensor, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Cosine MAR mask in [0.10, 1.00] (15% full 100% [MASK]). Balances content vs VOID in loss_mask."""
    B, N = ans_valid.shape
    mask_in = torch.zeros((B, N), dtype=torch.bool, device=device)
    loss_mask = torch.zeros((B, N), dtype=torch.bool, device=device)

    for b in range(B):
        r = random.random()
        if r < 0.15:
            frac = 1.0
        elif r < 0.30:
            frac = 0.15
        else:
            u = random.random()
            frac = max(0.10, math.cos(u * math.pi * 0.5))

        k = max(1, int(round(N * frac)))
        if k >= N:
            mask_in[b] = True
        else:
            perm = torch.randperm(N, device=device)[:k]
            mask_in[b, perm] = True

        m_content = mask_in[b] & ans_valid[b]
        m_void = mask_in[b] & (~ans_valid[b])
        loss_mask[b] |= m_content
        n_c = int(m_content.sum().item())
        void_idx = torch.nonzero(m_void, as_tuple=False).squeeze(-1)
        if void_idx.numel() > 0:
            n_keep_v = min(int(void_idx.numel()), max(2, n_c))
            sel = void_idx[torch.randperm(void_idx.numel(), device=device)[:n_keep_v]]
            loss_mask[b, sel] = True
        if not loss_mask[b].any():
            loss_mask[b] = mask_in[b]

    return mask_in, loss_mask


@torch.no_grad()
def compute_latent_std(encoder: MiniPlanDEncoder, val_loader: DataLoader, device: torch.device) -> float:
    encoder.eval()
    vals = []
    for p_ids, a_ids, _ in val_loader:
        all_ids = torch.cat([p_ids, a_ids], dim=1).to(device)
        V, _ = encoder(all_ids)
        vals.append(V.float())
    cat = torch.cat(vals, dim=0)
    return float(cat.std().item())


@torch.no_grad()
def run_mar_generation(
    core: MaskedDiffusionCore,
    flow_head: FlowHead,
    decoder: MiniPlanDDecoder,
    V_prompt: torch.Tensor,
    std_v: float,
    mar_steps: int = 12,
    flow_steps: int = 20,
    cfg: float = 1.5,
    sigma_bridge: float = 0.20,
    use_amp: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate full N_ANS canvas from 100% [MASK] via MAR crystallization by radar_sigma."""
    B = V_prompt.shape[0]
    device = V_prompt.device
    x_prompt = (V_prompt / std_v).reshape(B, N_PROMPT, CELL_DIM)

    canvas_V = torch.zeros((B, N_ANS, NUM_AXES, AXIS_DIM), device=device, dtype=torch.float32)
    is_masked = torch.ones((B, N_ANS), dtype=torch.bool, device=device)
    cond_drop = torch.zeros((B,), dtype=torch.bool, device=device)
    uncond_drop = torch.ones((B,), dtype=torch.bool, device=device)

    for s in range(mar_steps):
        if not is_masked.any():
            break
        x_ans = (canvas_V / std_v).reshape(B, N_ANS, CELL_DIM)
        z_c, vref_c, g_c, _ = core(x_ans, is_masked, x_prompt, cond_drop)
        z_u, vref_u, g_u, _ = core(x_ans, is_masked, x_prompt, uncond_drop)
        mu_c = core.predict_draft(z_c)
        mu_u = core.predict_draft(z_u)

        V_samp = flow_head.sample(
            z_cond=z_c, copy_cond=g_c * vref_c, mu_cond=mu_c,
            z_uncond=z_u, copy_uncond=g_u * vref_u, mu_uncond=mu_u,
            sigma_bridge=sigma_bridge, std_v=std_v, cfg=cfg, steps=flow_steps, use_amp=use_amp,
        )
        _, rad = decoder(V_samp)  # (B, N_ANS)

        # Number of cells to keep masked after this step (cosine schedule)
        frac_next = math.cos(((s + 1) / float(mar_steps)) * math.pi * 0.5)
        n_keep_masked = 0 if (s == mar_steps - 1) else max(0, int(round(N_ANS * frac_next)))

        for b in range(B):
            m_idx = torch.nonzero(is_masked[b], as_tuple=False).squeeze(-1)
            if m_idx.numel() == 0:
                continue
            n_commit = max(1, int(m_idx.numel()) - n_keep_masked)
            # Commit cells with lowest radar_sigma (sharpest / most confident)
            rad_m = rad[b, m_idx]
            order = torch.argsort(rad_m, descending=False)[:n_commit]
            commit_idx = m_idx[order]
            canvas_V[b, commit_idx] = V_samp[b, commit_idx]
            is_masked[b, commit_idx] = False

    logits, rad_final = decoder(canvas_V)
    return canvas_V, logits


@torch.no_grad()
def evaluate_system2(
    step: int,
    encoder: MiniPlanDEncoder,
    decoder: MiniPlanDDecoder,
    core: MaskedDiffusionCore,
    flow_head: FlowHead,
    val_loader: DataLoader,
    itos: List[str],
    std_v: float,
    device: torch.device,
    use_amp: bool,
    flow_steps: int = 20,
    mar_steps: int = 12,
    cfg: float = 1.5,
    sigma_bridge: float = 0.20,
) -> Dict[str, float]:
    """Run the 4 mandatory Plan D validation tests."""
    core.eval()
    flow_head.eval()
    encoder.eval()
    decoder.eval()

    # Collect a fixed validation slice (up to 64 stories)
    val_p, val_a, val_v = [], [], []
    for p_ids, a_ids, av in val_loader:
        val_p.append(p_ids)
        val_a.append(a_ids)
        val_v.append(av)
        if sum(x.shape[0] for x in val_p) >= 64:
            break
    p_ids = torch.cat(val_p, dim=0)[:64].to(device)
    a_ids = torch.cat(val_a, dim=0)[:64].to(device)
    av = torch.cat(val_v, dim=0)[:64].to(device)
    B = p_ids.shape[0]

    V_prompt, _ = encoder(p_ids)
    V_ans, _ = encoder(a_ids)
    x_prompt = (V_prompt / std_v).reshape(B, N_PROMPT, CELL_DIM)
    x_ans = (V_ans / std_v).reshape(B, N_ANS, CELL_DIM)
    no_drop = torch.zeros((B,), dtype=torch.bool, device=device)

    # --- Test 1 & 2: Cloze rand15% (Flow MSE, SimGr, rad, Ent, TokAcc, Top5) ---
    rng_state = torch.get_rng_state()
    torch.manual_seed(12345)
    mask_cloze = torch.zeros((B, N_ANS), dtype=torch.bool, device=device)
    for b in range(B):
        valid_idx = torch.nonzero(av[b], as_tuple=False).squeeze(-1)
        k = max(1, int(round(valid_idx.numel() * 0.15)))
        sel = valid_idx[torch.randperm(valid_idx.numel(), device=device)[:k]]
        mask_cloze[b, sel] = True

    z_c, vref_c, g_c, _ = core(x_ans, mask_cloze, x_prompt, no_drop)

    # Val Bridge Flow x0-MSE on masked cells (at t=1.0 — true inference starting point!)
    m_z = z_c[mask_cloze]
    m_copy = (g_c * vref_c)[mask_cloze]
    m_x0 = x_ans[mask_cloze]
    m_mu = core.predict_draft(m_z)
    eps = torch.randn_like(m_x0)
    t_val = torch.ones(m_x0.shape[0], device=device)
    x_1_val = m_mu + float(sigma_bridge) * eps
    x0_pred_val = flow_head(x_1_val, t_val, m_z, m_copy)
    val_flow_mse = float(F.mse_loss(x0_pred_val.float(), m_x0.float()).item())

    # Aux MLM probe directly from core draft mu(z_c)
    m_gt_ids = a_ids[mask_cloze]         # (M, 4)
    aux_m_logits = core.aux_mlm_logits_from_draft(m_mu)  # (M, 4, V)
    aux_tok_acc = float((aux_m_logits.argmax(dim=-1) == m_gt_ids).float().mean().item())
    aux_top5 = float((aux_m_logits.topk(5, dim=-1).indices == m_gt_ids.unsqueeze(-1)).any(dim=-1).float().mean().item())

    # Sample masked cells via Bridge AxisFlowHead (starting from mu(z_c) + sigma_bridge * eps)
    V_pred_m = flow_head.sample(m_z, m_copy, mu_cond=m_mu, sigma_bridge=sigma_bridge, std_v=std_v, cfg=1.0, steps=flow_steps, use_amp=use_amp)
    V_gt_m = V_ans[mask_cloze]
    cloze_simgr = float(sim_gr(V_pred_m, V_gt_m).mean().item())

    # Insert predicted cells back into canvas for full contextual decoding
    V_canvas_cloze = V_ans.clone()
    V_canvas_cloze[mask_cloze] = V_pred_m
    logits_cloze, rad_cloze = decoder(V_canvas_cloze)

    m_logits = logits_cloze[mask_cloze]  # (M, 4, V)
    m_gt_ids = a_ids[mask_cloze]         # (M, 4)
    probs = F.softmax(m_logits.float(), dim=-1)
    ent = float((-(probs * torch.log(probs.clamp_min(1e-9))).sum(dim=-1)).mean().item())
    rad_val = float(rad_cloze[mask_cloze].mean().item())
    tok_acc = float((m_logits.argmax(dim=-1) == m_gt_ids).float().mean().item())
    top5 = float((m_logits.topk(5, dim=-1).indices == m_gt_ids.unsqueeze(-1)).any(dim=-1).float().mean().item())

    # --- Test 3: Multi-sampling K=4 (Epistemic spread on 1 masked cell) ---
    K = 4
    n_epi = min(16, B)
    mask_1 = torch.zeros((n_epi, N_ANS), dtype=torch.bool, device=device)
    target_cells = []
    for b in range(n_epi):
        v_idx = torch.nonzero(av[b], as_tuple=False).squeeze(-1)
        pos = int(v_idx[min(2, v_idx.numel() - 1)].item())
        mask_1[b, pos] = True
        target_cells.append(pos)

    z_1, vref_1, g_1, _ = core(x_ans[:n_epi], mask_1, x_prompt[:n_epi], no_drop[:n_epi])
    mu_1 = core.predict_draft(z_1)
    z_1m = z_1[mask_1].unsqueeze(1).expand(-1, K, -1)         # (n_epi, K, d)
    c_1m = (g_1 * vref_1)[mask_1].unsqueeze(1).expand(-1, K, -1)
    mu_1m = mu_1[mask_1].unsqueeze(1).expand(-1, K, -1)
    V_k = flow_head.sample(z_1m, c_1m, mu_cond=mu_1m, sigma_bridge=sigma_bridge, std_v=std_v, cfg=1.0, steps=flow_steps, use_amp=use_amp)  # (n_epi, K, 8, 128)

    pw_sims, pw_sem, pw_syn = [], [], []
    per_item_pw = []
    for b in range(n_epi):
        sims_b = []
        for i in range(K):
            for j in range(i + 1, K):
                s_all = float(sim_gr(V_k[b, i], V_k[b, j]).item())
                s_sem = float(sim_gr(V_k[b, i, :, :SEM_DIM], V_k[b, j, :, :SEM_DIM]).item())
                s_syn = float(sim_gr(V_k[b, i, :, SEM_DIM : SEM_DIM + SYN_DIM], V_k[b, j, :, SEM_DIM : SEM_DIM + SYN_DIM]).item())
                sims_b.append(s_all)
                pw_sims.append(s_all)
                pw_sem.append(s_sem)
                pw_syn.append(s_syn)
        per_item_pw.append(float(np.mean(sims_b)))

    # --- Test 4: Generation from 100% [MASK] + Copy-Adapter hero-name rate ---
    n_gen = min(16, B)
    V_gen, logits_gen = run_mar_generation(
        core, flow_head, decoder, V_prompt[:n_gen], std_v=std_v,
        mar_steps=mar_steps, flow_steps=flow_steps, cfg=cfg, sigma_bridge=sigma_bridge, use_amp=use_amp,
    )
    gen_ids = logits_gen.argmax(dim=-1)  # (n_gen, N_ANS, 4)
    _, rad_gen = decoder(V_gen)
    gen_rad_mean = float(rad_gen.mean().item())

    hero_hits, hero_total = 0, 0
    gen_samples = []
    for b in range(n_gen):
        p_txt = decode_ids_to_text(p_ids[b].reshape(-1).tolist(), itos, stop_at_void=False)
        g_txt = decode_ids_to_text(gen_ids[b].reshape(-1).tolist(), itos, stop_at_void=True)
        p_words = set(p_txt.split())
        g_words = set(g_txt.split())
        heroes_in_prompt = p_words & HERO_NAMES
        if heroes_in_prompt:
            hero_total += 1
            if heroes_in_prompt & g_words:
                hero_hits += 1
        if b < 4:
            gen_samples.append((p_txt, g_txt))

    hero_copy_rate = hero_hits / max(1, hero_total)

    # Print concise report + live examples
    print(f"\n--- [Eval step {step}] ---", flush=True)
    print(
        f"  Test 1 (Plateau):  val_flow_mse={val_flow_mse:.4f} | Cloze_SimGr={cloze_simgr:.4f}",
        flush=True,
    )
    print(
        f"  Test 2 (Cloze):    rad={rad_val:.4f} | Ent={ent:.3f} | TokAcc={tok_acc*100:.1f}% | Top5={top5*100:.1f}% | "
        f"AuxCore(Acc/Top5)={aux_tok_acc*100:.1f}%/{aux_top5*100:.1f}%",
        flush=True,
    )
    print(
        f"  Test 3 (K=4 Epi):  pwSim={np.mean(pw_sims):.3f} (min={np.min(per_item_pw):.3f}, max={np.max(per_item_pw):.3f}) | "
        f"sem={np.mean(pw_sem):.3f} | syn={np.mean(pw_syn):.3f}",
        flush=True,
    )
    print(
        f"  Test 4 (100%MASK): gen_rad={gen_rad_mean:.4f} | hero_copy_rate={hero_copy_rate*100:.1f}% ({hero_hits}/{hero_total}) | "
        f"mean_copy_gate={float(g_c.mean().item()):.3f}",
        flush=True,
    )

    # Print 3 Cloze live examples
    m_preds = m_logits.argmax(dim=-1)
    print("  [Cloze examples]:", flush=True)
    for idx in range(min(3, m_gt_ids.shape[0])):
        gt_s = decode_ids_to_text(m_gt_ids[idx].tolist(), itos, stop_at_void=False)
        pr_s = decode_ids_to_text(m_preds[idx].tolist(), itos, stop_at_void=False)
        print(f"    GT: '{gt_s}'  ->  PRED: '{pr_s}'", flush=True)

    # Print 2 Multi-sampling K=4 examples (most confident + most diverse)
    idx_hi = int(np.argmax(per_item_pw))
    idx_lo = int(np.argmin(per_item_pw))
    print("  [Multi-sampling K=4 examples]:", flush=True)
    for label, bi in [("High-conf", idx_hi), ("Open/div ", idx_lo)]:
        pos = target_cells[bi]
        gt_s = decode_ids_to_text(a_ids[bi, pos].tolist(), itos, stop_at_void=False)
        variants = []
        for k_i in range(K):
            V_tmp = V_ans[bi : bi + 1].clone()
            V_tmp[0, pos] = V_k[bi, k_i]
            lg_tmp, _ = decoder(V_tmp)
            variants.append(decode_ids_to_text(lg_tmp[0, pos].argmax(dim=-1).tolist(), itos, stop_at_void=False))
        print(f"    {label} (pwSim={per_item_pw[bi]:.2f}, GT='{gt_s}'): {variants}", flush=True)

    # Print 3 Generation from 100% [MASK] examples
    print("  [100% MASK Generation examples]:", flush=True)
    for p_txt, g_txt in gen_samples[:3]:
        print(f"    PROMPT: {p_txt}", flush=True)
        print(f"    GEN:    {g_txt}", flush=True)

    torch.set_rng_state(rng_state)
    return {
        "step": step,
        "val_flow_mse": val_flow_mse,
        "cloze_simgr": cloze_simgr,
        "rad": rad_val,
        "ent": ent,
        "tok_acc": tok_acc,
        "top5": top5,
        "aux_tok_acc": aux_tok_acc,
        "aux_top5": aux_top5,
        "pw_sim": float(np.mean(pw_sims)),
        "pw_sim_min": float(np.min(per_item_pw)),
        "pw_sim_max": float(np.max(per_item_pw)),
        "gen_rad": gen_rad_mean,
        "hero_copy_rate": hero_copy_rate,
    }


@torch.no_grad()
def run_test5_remasking(
    encoder: MiniPlanDEncoder,
    decoder: MiniPlanDDecoder,
    core: MaskedDiffusionCore,
    flow_head: FlowHead,
    val_loader: DataLoader,
    itos: List[str],
    stoi: Dict[str, int],
    std_v: float,
    device: torch.device,
    use_amp: bool,
    sigma_bridge: float = 0.20,
) -> Dict[str, float]:
    """Test 5 (Optional): Remasking after changing hero name in prompt."""
    core.eval()
    flow_head.eval()
    encoder.eval()
    decoder.eval()

    hits, total = 0, 0
    examples = []
    for p_ids, a_ids, av in val_loader:
        for b in range(p_ids.shape[0]):
            p_flat = p_ids[b].reshape(-1).tolist()
            a_flat = a_ids[b].reshape(-1).tolist()
            p_heroes = [itos[i] for i in p_flat if itos[i] in HERO_NAMES]
            if not p_heroes:
                continue
            old_hero = p_heroes[0]
            old_id = stoi[old_hero]
            # Check hero appears in answer cells
            hero_cells = [c for c in range(N_ANS) if old_id in a_ids[b, c].tolist()]
            if not hero_cells:
                continue
            # Pick a replacement hero name in vocab
            new_hero = next((h for h in ["tom", "lily", "max", "mia", "ben", "lucy"] if h != old_hero and h in stoi), None)
            if new_hero is None:
                continue
            new_id = stoi[new_hero]

            # Build modified prompt
            p_new = p_ids[b : b + 1].clone().to(device)
            p_new[p_new == old_id] = new_id
            a_orig = a_ids[b : b + 1].to(device)

            V_p_new, _ = encoder(p_new)
            V_a_orig, _ = encoder(a_orig)
            x_p_new = (V_p_new / std_v).reshape(1, N_PROMPT, CELL_DIM)
            x_a_orig = (V_a_orig / std_v).reshape(1, N_ANS, CELL_DIM)

            no_mask = torch.zeros((1, N_ANS), dtype=torch.bool, device=device)
            no_drop = torch.zeros((1,), dtype=torch.bool, device=device)
            z_new, vref_new, g_new, t_log = core(x_a_orig, no_mask, x_p_new, no_drop)

            # Compute FlowHead discrepancy tension ||x_a_orig - x0_pred(x_a_orig, t=0.2, z_new)||
            t_vec = torch.full((N_ANS,), 0.2, device=device)
            x0_tens = flow_head(x_a_orig[0], t_vec, z_new[0], (g_new * vref_new)[0])
            tension = (x_a_orig[0] - x0_tens).norm(dim=-1) + 0.5 * torch.sigmoid(t_log[0]) * 10.0
            valid_mask = av[b].to(device)
            tension = torch.where(valid_mask, tension, torch.full_like(tension, -1e9))

            top2 = torch.topk(tension, k=min(2, int(valid_mask.sum().item()))).indices.tolist()
            hit = any(c in hero_cells for c in top2)
            hits += int(hit)
            total += 1

            # Remask top-2 cells and regenerate them
            if len(examples) < 2:
                rm_mask = torch.zeros((1, N_ANS), dtype=torch.bool, device=device)
                for c in top2:
                    rm_mask[0, c] = True
                z_rm, vref_rm, g_rm, _ = core(x_a_orig, rm_mask, x_p_new, no_drop)
                mu_rm = core.predict_draft(z_rm)
                V_rm = flow_head.sample(z_rm[rm_mask], (g_rm * vref_rm)[rm_mask], mu_cond=mu_rm[rm_mask], sigma_bridge=sigma_bridge, std_v=std_v, cfg=1.0, steps=20, use_amp=use_amp)
                V_fixed = V_a_orig.clone()
                V_fixed[rm_mask] = V_rm
                lg_fix, _ = decoder(V_fixed)
                txt_old = decode_ids_to_text(a_flat, itos)
                txt_new = decode_ids_to_text(lg_fix[0].argmax(dim=-1).reshape(-1).tolist(), itos)
                examples.append((old_hero, new_hero, hero_cells, top2, txt_old, txt_new))

            if total >= 20:
                break
        if total >= 20:
            break

    rate = hits / max(1, total)
    print(f"\n=== Test 5 (Remasking): top2_hero_detection={rate*100:.1f}% ({hits}/{total}) ===", flush=True)
    for old_h, new_h, h_cells, top2, t_old, t_new in examples:
        print(f"  Swap {old_h} -> {new_h} | hero_cells={h_cells} | peak_tension_top2={top2}", flush=True)
        print(f"    BEFORE: {t_old[:140]}", flush=True)
        print(f"    AFTER:  {t_new[:140]}", flush=True)
    return {"remask_top2_acc": rate, "remask_n": total}


def train_system2(
    encoder: MiniPlanDEncoder,
    decoder: MiniPlanDDecoder,
    core: MaskedDiffusionCore,
    flow_head: FlowHead,
    train_loader: DataLoader,
    val_loader: DataLoader,
    itos: List[str],
    stoi: Dict[str, int],
    steps: int,
    eval_every: int,
    lr: float,
    k_noise: int,
    device: torch.device,
    use_amp: bool,
    sigma_bridge: float = 0.20,
    core_warmup_steps: int = 2000,
    smoke_test: bool = False,
) -> Tuple[List[Dict[str, float]], Dict[str, float]]:
    # Freeze System 1
    for p in encoder.parameters():
        p.requires_grad = False
    for p in decoder.parameters():
        p.requires_grad = False
    encoder.eval()
    decoder.eval()

    std_v = compute_latent_std(encoder, val_loader, device)
    params = list(core.parameters()) + list(flow_head.parameters())
    n_core = sum(p.numel() for p in core.parameters() if p.requires_grad)
    n_flow = sum(p.numel() for p in flow_head.parameters() if p.requires_grad)
    print(
        f"\n=== Stage 2: Training Mini System 2 (Core={n_core/1e6:.2f}M, FlowHead={n_flow/1e6:.2f}M, "
        f"total={(n_core+n_flow)/1e6:.2f}M, std_V={std_v:.5f}, {steps} steps) ===",
        flush=True,
    )

    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    warmup = min(150, max(1, steps // 10))

    def lr_lambda(s: int) -> float:
        if s < warmup:
            return float(s + 1) / float(warmup)
        prog = float(s - warmup) / float(max(1, steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history: List[Dict[str, float]] = []
    it = iter(train_loader)
    t0 = time.time()
    flow_steps_eval = 4 if smoke_test else 20
    mar_steps_eval = 4 if smoke_test else 12

    for step in range(1, steps + 1):
        core.train()
        flow_head.train()
        try:
            p_ids, a_ids, av = next(it)
        except StopIteration:
            it = iter(train_loader)
            p_ids, a_ids, av = next(it)

        p_ids = p_ids.to(device)
        a_ids = a_ids.to(device)
        av = av.to(device)
        B = p_ids.shape[0]

        with torch.no_grad():
            V_prompt, _ = encoder(p_ids)
            V_ans, _ = encoder(a_ids)
            x_prompt = (V_prompt / std_v).reshape(B, N_PROMPT, CELL_DIM)
            x_ans = (V_ans / std_v).reshape(B, N_ANS, CELL_DIM)

        mask_in, loss_mask = sample_mar_mask(av, device)
        prompt_dropped = torch.rand((B,), device=device) < 0.10  # 10% CFG dropout

        # ~10% Concept-Swap on unmasked clean cells for tension_head supervision
        x_ans_in = x_ans.clone()
        swap_labels = torch.zeros((B, N_ANS), device=device, dtype=torch.float32)
        if B > 1:
            do_swap = (torch.rand((B,), device=device) < 0.12) & (~mask_in).any(dim=1)
            for b in range(B):
                if do_swap[b]:
                    clean_idx = torch.nonzero((~mask_in[b]) & av[b], as_tuple=False).squeeze(-1)
                    if clean_idx.numel() > 0:
                        c = int(clean_idx[torch.randint(0, clean_idx.numel(), (1,)).item()].item())
                        donor = (b + 1) % B
                        x_ans_in[b, c] = x_ans[donor, c]
                        swap_labels[b, c] = 1.0

        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            z, v_ref, copy_gate, tension_log = core(x_ans_in, mask_in, x_prompt, prompt_dropped)

            # Extract masked cells
            m_z = z[loss_mask]                      # (M, d_model)
            m_copy = (copy_gate * v_ref)[loss_mask] # (M, 1024)
            m_x0 = x_ans[loss_mask]                 # (M, 1024)
            m_mu = core.predict_draft(m_z)          # (M, 1024) core draft prior
            M = m_x0.shape[0]

            in_warmup = (step <= core_warmup_steps)
            if not in_warmup:
                # Repeat K_noise times for Bridge AxisFlowHead
                z_k = m_z.unsqueeze(1).expand(M, k_noise, -1).reshape(M * k_noise, -1)
                c_k = m_copy.unsqueeze(1).expand(M, k_noise, -1).reshape(M * k_noise, -1)
                x0_k = m_x0.unsqueeze(1).expand(M, k_noise, -1).reshape(M * k_noise, -1)
                mu_k = m_mu.detach().unsqueeze(1).expand(M, k_noise, -1).reshape(M * k_noise, -1)

                eps = torch.randn_like(x0_k)
                t_u = 0.05 + 0.95 * torch.rand(M * k_noise, device=device)
                t_loc = torch.where(torch.rand(M * k_noise, device=device) < 0.30, torch.ones_like(t_u), t_u)

                x_1 = mu_k + float(sigma_bridge) * eps
                x_t = (1.0 - t_loc.unsqueeze(-1)) * x0_k + t_loc.unsqueeze(-1) * x_1
                x0_pred = flow_head(x_t, t_loc, z_k, c_k)

        # Compute all losses strictly in float32 outside autocast
        loss_draft_mse = F.mse_loss(m_mu.float(), m_x0.float())
        aux_logits = core.aux_mlm_logits_from_draft(m_mu)  # (M, 4, V)
        loss_aux_ce = F.cross_entropy(aux_logits.reshape(-1, aux_logits.shape[-1]), a_ids[loss_mask].reshape(-1))

        unmasked = ~mask_in
        if unmasked.any():
            loss_tension = F.binary_cross_entropy_with_logits(
                tension_log[unmasked].float(), swap_labels[unmasked]
            )
        else:
            loss_tension = torch.tensor(0.0, device=device)

        if in_warmup:
            loss_mse = loss_draft_mse.detach()
            loss_flow_ce = loss_aux_ce.detach()
            loss_simgr = torch.tensor(0.0, device=device)
            loss = loss_draft_mse + 1.0 * loss_aux_ce + 0.1 * loss_tension
        else:
            x0_pred_f = x0_pred.float()
            x0_true_f = x0_k.float()
            loss_mse = F.mse_loss(x0_pred_f, x0_true_f)

            sem_pred_192 = F.normalize(
                x0_pred_f.reshape(-1, NUM_AXES, AXIS_DIM)[:, :, :SEM_DIM].reshape(-1, WORDS_PER_CELL, 2 * SEM_DIM),
                dim=-1,
                eps=1e-4,
            )
            flow_logits = 20.0 * torch.matmul(sem_pred_192, core.S_bank_flat.T)  # (M*K, 4, V)
            target_ids_k = a_ids[loss_mask].unsqueeze(1).expand(M, k_noise, WORDS_PER_CELL).reshape(M * k_noise, WORDS_PER_CELL)
            loss_flow_ce = F.cross_entropy(flow_logits.reshape(-1, flow_logits.shape[-1]), target_ids_k.reshape(-1))

            x0_hat_cell = x0_pred_f.reshape(-1, NUM_AXES, AXIS_DIM)
            x0_true_cell = x0_true_f.reshape(-1, NUM_AXES, AXIS_DIM)
            loss_simgr = (1.0 - sim_gr(x0_hat_cell, x0_true_cell)).mean()

            loss = loss_mse + 0.3 * loss_flow_ce + 0.1 * loss_simgr + 0.5 * loss_draft_mse + 0.5 * loss_aux_ce + 0.1 * loss_tension

        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()

        if step == 1 or step % max(1, min(100, eval_every)) == 0:
            dt = time.time() - t0
            sps = step / max(1e-6, dt)
            print(
                f"  [S2 step {step:4d}/{steps}] x0_mse={loss_mse.item():.4f} | flow_ce={loss_flow_ce.item():.3f} | "
                f"aux_ce={loss_aux_ce.item():.3f} | 1-simgr={loss_simgr.item():.4f} | tens={loss_tension.item():.4f} | "
                f"lr={sched.get_last_lr()[0]:.2e} | {sps:.2f} step/s",
                flush=True,
            )

        if step % eval_every == 0 or step == steps:
            ev = evaluate_system2(
                step, encoder, decoder, core, flow_head, val_loader, itos, std_v, device, use_amp,
                flow_steps=flow_steps_eval, mar_steps=mar_steps_eval, sigma_bridge=sigma_bridge,
            )
            history.append(ev)

    remask_res = run_test5_remasking(
        encoder, decoder, core, flow_head, val_loader, itos, stoi, std_v, device, use_amp, sigma_bridge=sigma_bridge
    )
    return history, remask_res


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Plan D Laboratory PoC (exp_plan_d_poc)")
    p.add_argument("--smoke-test", action="store_true", help="2-step CPU smoke test with synthetic data")
    p.add_argument("--random-skeleton", action="store_true", help="A/B control: random orthonormal 2-axis S_bank")
    p.add_argument("--eigh-canon", action="store_true", help="Use eigh canonicalize_cell_basis instead of slot-aligned basis")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-train", type=int, default=20000)
    p.add_argument("--n-val", type=int, default=512)
    p.add_argument("--vocab-size", type=int, default=3500)
    p.add_argument("--s1-steps", type=int, default=1500)
    p.add_argument("--s1-bs", type=int, default=64)
    p.add_argument("--s1-lr", type=float, default=1e-3)
    p.add_argument("--s2-steps", type=int, default=3000)
    p.add_argument("--s2-bs", type=int, default=32)
    p.add_argument("--s2-lr", type=float, default=3e-4)
    p.add_argument("--k-noise", type=int, default=4)
    p.add_argument("--sigma-bridge", type=float, default=0.20)
    p.add_argument("--core-warmup-steps", type=int, default=2000)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--out-json", type=str, default="", help="Optional path to save summary JSON")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)

    if args.smoke_test:
        args.n_train = 64
        args.n_val = 16
        args.s1_steps = 2
        args.s1_bs = 16
        args.s2_steps = 2
        args.s2_bs = 8
        args.core_warmup_steps = 1
        args.eval_every = 2

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (device.type == "cuda")
    t_start = time.time()
    mode_str = "RANDOM-SKELETON (A/B)" if args.random_skeleton else "ZCA-SKELETON (Plan D)"
    print(f"=== Plan D PoC | mode={mode_str} | device={device} | amp={use_amp} ===", flush=True)

    # Data
    train_stories, val_stories, itos, stoi = load_tinystories_corpus(
        n_train=args.n_train, n_val=args.n_val, vocab_size=args.vocab_size, smoke_test=args.smoke_test
    )
    train_ds = TinyStoriesCellDataset(train_stories)
    val_ds = TinyStoriesCellDataset(val_stories)
    s1_train_loader = DataLoader(train_ds, batch_size=args.s1_bs, shuffle=True, drop_last=True)
    s2_train_loader = DataLoader(train_ds, batch_size=args.s2_bs, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)

    # Stage 0: 2-axis ZCA skeleton
    S_bank, s0_stats = build_skeleton_bank(
        itos, random_skeleton=args.random_skeleton, smoke_test=args.smoke_test, seed=args.seed
    )

    # Stage 1: Mini System 1
    encoder = MiniPlanDEncoder(S_bank, use_eigh_canon=args.eigh_canon).to(device)
    decoder = MiniPlanDDecoder(S_bank).to(device)
    s1_metrics = train_system1(
        encoder, decoder, s1_train_loader, val_loader, itos,
        steps=args.s1_steps, lr=args.s1_lr, device=device,
        use_amp=use_amp, random_skeleton=args.random_skeleton,
    )

    # Stage 2: Mini System 2
    core = MaskedDiffusionCore(S_bank.reshape(len(itos), 2 * SEM_DIM), d_model=384, n_heads=6, n_layers=6).to(device)
    flow_head = FlowHead(cell_dim=CELL_DIM, cond_dim=384, d_axis=256, depth=4, n_heads=4).to(device)
    s2_history, remask_res = train_system2(
        encoder, decoder, core, flow_head, s2_train_loader, val_loader, itos, stoi,
        steps=args.s2_steps, eval_every=args.eval_every, lr=args.s2_lr, k_noise=args.k_noise,
        device=device, use_amp=use_amp, sigma_bridge=args.sigma_bridge,
        core_warmup_steps=args.core_warmup_steps, smoke_test=args.smoke_test,
    )

    total_min = (time.time() - t_start) / 60.0
    final_s2 = s2_history[-1] if s2_history else {}
    print(f"\n================ FINAL SUMMARY ({mode_str}, {total_min:.2f} min) ================", flush=True)
    print(f"Stage 0: {s0_stats}", flush=True)
    print(f"Stage 1: {s1_metrics}", flush=True)
    print(f"Stage 2 (final): {final_s2}", flush=True)
    print(f"Test 5 (Remask): {remask_res}", flush=True)

    if args.out_json:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "mode": mode_str,
            "random_skeleton": args.random_skeleton,
            "elapsed_min": total_min,
            "stage0": s0_stats,
            "stage1": s1_metrics,
            "stage2_history": s2_history,
            "test5_remask": remask_res,
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[Saved summary to {out_path}]", flush=True)


if __name__ == "__main__":
    main()
