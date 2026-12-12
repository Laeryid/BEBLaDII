"""Autonomous Laboratory PoC 2 for Plan D (BEBLaDII).

Tests the two-component architecture over the Gr(8, 128) meaning canvas
(experiments/Plan D/exp_plan_d_poc2_plan.md):
    Prompt -> MaskedDiffusionCore Gr(8, 128) -> CanvasAssessor (a_i) -> HybridLexARDecoder (<bos>..<eos>)

Key ideas:
  1. Drops 1024D FlowHead and rigid "4 words per cell" output constraint.
  2. CanvasAssessor produces per-cell state vectors a_i fed directly into the
     variable-length AR decoder (trained end-to-end by text L_CE), plus light
     linear calibration probes for Remasking (tension_i) and CLM trigger (clarity_i).
  3. HybridLexARDecoder attends ONLY to [z_i ; a_i] (forcing all prompt/hero/story
     info to flow through the Gr(8, 128) Core + Assessor) and outputs 192D cosine
     logits over the frozen 2-axis ZCA skeleton S_bank.
  4. Evaluates 4 mandatory tests every --eval-every steps and saves fp16 weights.
"""
from __future__ import annotations

import argparse
import json
import math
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
N_PROMPT = 4          # 16 words
N_ANS = 12            # up to 48 words on canvas
MAX_ANS_SEQ = 50      # <bos> + up to 48 words + <eos>

NUM_AXES = 8
SEM_DIM = 96
SYN_DIM = 16
POS_DIM = 16
AXIS_DIM = SEM_DIM + SYN_DIM + POS_DIM  # 128
CELL_DIM = NUM_AXES * AXIS_DIM          # 1024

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
# Reproducibility & Geometry Helpers
# ---------------------------------------------------------------------------
def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sim_gr(V1: torch.Tensor, V2: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """O(K)-invariant Grassmannian similarity in float32 (autocast disabled)."""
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
    with torch.amp.autocast(device_type=V.device.type, enabled=False):
        v = V.float()
        G = torch.matmul(v, v.transpose(-2, -1))
        G = 0.5 * (G + G.transpose(-2, -1))
        eigvals = torch.linalg.eigvalsh(G).clamp_min(0.0)
        p = eigvals / (eigvals.sum(dim=-1, keepdim=True) + eps)
        ent = -(p * torch.log(p.clamp_min(eps))).sum(dim=-1)
        return torch.exp(ent)


def compute_silhouette_score(emb: np.ndarray, labels: np.ndarray) -> float:
    X = emb / (np.linalg.norm(emb, axis=-1, keepdims=True) + 1e-8)
    dist = np.clip(1.0 - (X @ X.T), 0.0, 2.0)
    unique_labels = np.unique(labels)
    if len(unique_labels) < 2 or len(labels) < 4:
        return 0.0
    s_vals = []
    for i in range(len(labels)):
        same = (labels == labels[i])
        same[i] = False
        if not np.any(same):
            continue
        a_i = float(dist[i, same].mean())
        b_i = min(float(dist[i, labels == lbl].mean()) for lbl in unique_labels if lbl != labels[i])
        s_vals.append((b_i - a_i) / max(a_i, b_i, 1e-8))
    return float(np.mean(s_vals)) if s_vals else 0.0


def compute_auroc(pos_scores: List[float], neg_scores: List[float]) -> float:
    """Exact AUROC via Mann-Whitney U without sklearn."""
    if not pos_scores or not neg_scores:
        return 0.5
    wins = 0.0
    for p in pos_scores:
        for n in neg_scores:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / float(len(pos_scores) * len(neg_scores))


def random_orthogonal_batch(shape_prefix: Tuple[int, ...], k: int, device: torch.device) -> torch.Tensor:
    mat = torch.randn(*shape_prefix, k, k, device=device, dtype=torch.float32)
    q, r = torch.linalg.qr(mat)
    d = torch.sign(torch.diagonal(r, dim1=-2, dim2=-1))
    d = torch.where(d == 0, torch.ones_like(d), d)
    return q * d.unsqueeze(-2)


# ---------------------------------------------------------------------------
# Data Loading & Packing (Cells for Core + Free-Length Sequence for AR Decoder)
# ---------------------------------------------------------------------------
WORD_RE = re.compile(r"[A-Za-z']+|[.,!?;:]")


def tokenize_story(text: str) -> List[str]:
    return [w.lower() for w in WORD_RE.findall(text)]


def make_synthetic_stories(n_stories: int, seed: int = 42) -> List[List[str]]:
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
                target_max = rng_cut.choice([36, 44, 52, 60, 62])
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

    counts = Counter()
    for toks in all_toks:
        counts.update(toks)
    most_common = [w for w, _ in counts.most_common(vocab_size)]
    itos = list(SPECIAL_TOKENS) + [w for w in most_common if w not in SPECIAL_TOKENS]
    stoi = {w: i for i, w in enumerate(itos)}

    encoded: List[List[int]] = []
    for toks in all_toks:
        ids = [stoi.get(w, UNK_ID) for w in toks]
        unk_frac = sum(1 for i in ids if i == UNK_ID) / max(1, len(ids))
        if unk_frac <= 0.10:
            encoded.append(ids)
            if len(encoded) >= n_train + n_val:
                break

    if len(encoded) < n_train + n_val:
        n_val = min(n_val, max(16, len(encoded) // 10))
        n_train = len(encoded) - n_val

    val_data = encoded[:n_val]
    train_data = encoded[n_val : n_val + n_train]
    print(f"[Data] Vocab={len(itos)}, train={len(train_data)}, val={len(val_data)}", flush=True)
    return train_data, val_data, itos, stoi


def pack_story(token_ids: List[int]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack story into:
      prompt_cells: (N_PROMPT, 4)
      ans_cells:    (N_ANS, 4)
      ans_valid:    (N_ANS,) bool
      ans_seq:      (MAX_ANS_SEQ,) free-length [<bos>, w_1, ..., w_L, <eos>, <pad>...]
    """
    n_p = N_PROMPT * WORDS_PER_CELL  # 16
    p_toks = list(token_ids[:n_p])
    while len(p_toks) < n_p:
        p_toks.append(PAD_ID)

    ans_words = list(token_ids[n_p : n_p + (MAX_ANS_SEQ - 2)])  # up to 48 words
    ans_seq = [BOS_ID] + ans_words + [EOS_ID]
    while len(ans_seq) < MAX_ANS_SEQ:
        ans_seq.append(PAD_ID)

    # Canvas cells for Core
    rest = list(ans_words[: N_ANS * WORDS_PER_CELL - 1]) + [EOS_ID]
    n_content = min(N_ANS, max(1, math.ceil(len(rest) / WORDS_PER_CELL)))
    while len(rest) < n_content * WORDS_PER_CELL:
        rest.append(PAD_ID)
    rest = rest[: n_content * WORDS_PER_CELL]

    ans_cells, ans_valid = [], []
    for c in range(N_ANS):
        if c < n_content:
            ans_cells.append(rest[c * WORDS_PER_CELL : (c + 1) * WORDS_PER_CELL])
            ans_valid.append(True)
        else:
            ans_cells.append([VOID_ID] * WORDS_PER_CELL)
            ans_valid.append(False)

    return (
        torch.tensor(p_toks, dtype=torch.long).view(N_PROMPT, WORDS_PER_CELL),
        torch.tensor(ans_cells, dtype=torch.long).view(N_ANS, WORDS_PER_CELL),
        torch.tensor(ans_valid, dtype=torch.bool),
        torch.tensor(ans_seq, dtype=torch.long),
    )


class TinyStoriesPoC2Dataset(Dataset):
    def __init__(self, stories: List[List[int]]):
        self.items = [pack_story(s) for s in stories]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        return self.items[idx]


def decode_ids_to_text(ids: List[int], itos: List[str]) -> str:
    words = []
    for i in ids:
        if i in (EOS_ID, VOID_ID):
            break
        if i in (PAD_ID, BOS_ID):
            continue
        words.append(itos[i] if 0 <= i < len(itos) else "<unk>")
    out = " ".join(words)
    return re.sub(r"\s+([.,!?;:])", r"\1", out)


# ---------------------------------------------------------------------------
# Stage 0: 2-Axis ZCA Skeleton (S_bank in R^{V x 2 x 96})
# ---------------------------------------------------------------------------
def orthogonalize_2x96(raw: np.ndarray) -> np.ndarray:
    V = raw.shape[0]
    out = np.zeros((V, 2, SEM_DIM), dtype=np.float32)
    u0 = raw[:, 0, :]
    u0 = u0 / (np.linalg.norm(u0, axis=-1, keepdims=True) + 1e-8)
    r1 = raw[:, 1, :]
    u1 = r1 - np.sum(r1 * u0, axis=-1, keepdims=True) * u0
    u1 = u1 / (np.linalg.norm(u1, axis=-1, keepdims=True) + 1e-8)
    out[:, 0, :] = u0
    out[:, 1, :] = u1
    return out


def build_skeleton_bank(itos: List[str], smoke_test: bool = False, seed: int = 42) -> Tuple[torch.Tensor, Dict[str, float]]:
    V = len(itos)
    rng = np.random.RandomState(seed)
    if smoke_test:
        print(f"[Stage 0] Building SMOKE-SYNTHETIC 2-axis bank (V={V})...", flush=True)
        raw = rng.randn(V, 2, SEM_DIM).astype(np.float32)
        stoi = {w: i for i, w in enumerate(itos)}
        for _, words in SEMANTIC_CLUSTERS.items():
            center = rng.randn(2, SEM_DIM).astype(np.float32)
            for w in words:
                if w in stoi:
                    raw[stoi[w]] = center + 0.25 * rng.randn(2, SEM_DIM).astype(np.float32)
        S_np = orthogonalize_2x96(raw)
    else:
        from sentence_transformers import SentenceTransformer
        print(f"[Stage 0] Encoding {V} words with sentence-transformers/all-MiniLM-L6-v2...", flush=True)
        st = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        reg_words = itos[len(SPECIAL_TOKENS):]
        emb384 = st.encode(reg_words, batch_size=256, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
        centered = emb384 - emb384.mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        emb192 = centered @ vt[: 2 * SEM_DIM].T

        raw = np.zeros((V, 2, SEM_DIM), dtype=np.float32)
        raw[len(SPECIAL_TOKENS):, 0, :] = emb192[:, :SEM_DIM]
        raw[len(SPECIAL_TOKENS):, 1, :] = emb192[:, SEM_DIM : 2 * SEM_DIM]
        raw[:len(SPECIAL_TOKENS)] = rng.randn(len(SPECIAL_TOKENS), 2, SEM_DIM).astype(np.float32)
        S_np = orthogonalize_2x96(raw)

    S_bank = torch.from_numpy(S_np)
    reg_f = S_bank[len(SPECIAL_TOKENS):].reshape(-1, SEM_DIM)
    ev96 = torch.linalg.eigvalsh((reg_f.T @ reg_f) / float(reg_f.shape[0])).clamp_min(1e-12)
    p96 = ev96 / ev96.sum()
    ed96 = float(torch.exp(-(p96 * torch.log(p96)).sum()).item())

    stoi = {w: i for i, w in enumerate(itos)}
    c_ids, c_lbl = [], []
    for cid, (_, words) in enumerate(SEMANTIC_CLUSTERS.items()):
        for w in words:
            if w in stoi:
                c_ids.append(stoi[w])
                c_lbl.append(cid)
    sil_cos0 = compute_silhouette_score(S_np[c_ids, 0, :], np.array(c_lbl)) if len(c_ids) >= 8 else 0.0
    stats = {"eff_dim_96": ed96, "rk_eff_word": 2.0, "sil_cos0": sil_cos0, "n_cluster_words": len(c_ids)}
    print(f"[Stage 0] S_bank ready: shape={tuple(S_bank.shape)}, eff_dim_96={ed96:.2f}, sil_cos0={sil_cos0:+.4f}", flush=True)
    return S_bank, stats


# ---------------------------------------------------------------------------
# Stage 1: Mini System 1 Encoder (frozen during Stage 2)
# ---------------------------------------------------------------------------
class MiniPlanDEncoder(nn.Module):
    def __init__(self, S_bank: torch.Tensor, d_syn: int = 192):
        super().__init__()
        self.register_buffer("S_bank", S_bank.clone())
        self.delta_in = nn.Sequential(
            nn.Linear(2 * SEM_DIM, 192),
            nn.SiLU(),
            nn.Linear(192, 2 * SEM_DIM),
        )
        nn.init.zeros_(self.delta_in[-1].weight)
        nn.init.zeros_(self.delta_in[-1].bias)
        self.sem_delta_scale = 0.25

        self.slot_proj = nn.Linear(2 * SEM_DIM, d_syn)
        self.slot_pos = nn.Parameter(torch.randn(1, WORDS_PER_CELL, d_syn) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_syn, nhead=4, dim_feedforward=d_syn * 2, dropout=0.0,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.syn_tr = nn.TransformerEncoder(enc_layer, num_layers=2, enable_nested_tensor=False)
        self.syn_out = nn.Linear(d_syn, 2 * SYN_DIM)

        pos_init = torch.zeros(WORDS_PER_CELL, 2, POS_DIM)
        for s in range(WORDS_PER_CELL):
            pos_init[s, 0, s * 4 : s * 4 + 2] = 1.0 / math.sqrt(2.0)
            pos_init[s, 1, s * 4 + 2 : s * 4 + 4] = 1.0 / math.sqrt(2.0)
        self.register_buffer("pos_sig", pos_init)
        self.pos_scale = nn.Parameter(torch.tensor(0.35))
        self.syn_scale = nn.Parameter(torch.tensor(0.30))

    def encode_single_words(self, word_ids: torch.Tensor) -> torch.Tensor:
        s = self.S_bank[word_ids]
        delta = self.delta_in(s.reshape(*word_ids.shape, 2 * SEM_DIM)).reshape(*word_ids.shape, 2, SEM_DIM)
        return F.normalize(s + self.sem_delta_scale * delta, dim=-1)

    def forward(self, word_ids: torch.Tensor) -> torch.Tensor:
        B, N, W = word_ids.shape
        flat_ids = word_ids.reshape(B * N, W)
        sem = self.encode_single_words(flat_ids)
        is_pad = (flat_ids == PAD_ID).unsqueeze(-1).unsqueeze(-1)
        sem_masked = torch.where(is_pad, sem * 0.15, sem)

        h = self.slot_proj(sem.reshape(B * N, W, 2 * SEM_DIM)) + self.slot_pos
        h = self.syn_tr(h)
        syn = F.normalize(self.syn_out(h).reshape(B * N, W, 2, SYN_DIM), dim=-1) * self.syn_scale.clamp(0.05, 0.8)
        pos = self.pos_sig.unsqueeze(0).expand(B * N, -1, -1, -1) * self.pos_scale.clamp(0.1, 0.8)

        V = torch.cat([sem_masked, syn, pos], dim=-1).reshape(B, N, NUM_AXES, AXIS_DIM)
        return V / math.sqrt(float(NUM_AXES))


class CellQuickDecoder(nn.Module):
    """Lightweight O(8)-invariant 1->4 decoder used only to warm up MiniPlanDEncoder in Stage 1."""

    def __init__(self, S_bank: torch.Tensor, d_model: int = 256):
        super().__init__()
        V = S_bank.shape[0]
        self.register_buffer("S_bank_flat", F.normalize(S_bank.reshape(V, 2 * SEM_DIM).clone(), dim=-1))
        self.axis_proj = nn.Sequential(nn.Linear(AXIS_DIM, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.slot_q = nn.Parameter(torch.randn(1, WORDS_PER_CELL, d_model) * 0.05)
        self.ca = nn.MultiheadAttention(d_model, 4, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.to_192 = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 2 * SEM_DIM))
        self.scale = nn.Parameter(torch.tensor(math.log(20.0)))
        self.bias = nn.Parameter(torch.zeros(V))

    def forward(self, V: torch.Tensor) -> torch.Tensor:
        B, N, K, D = V.shape
        kv = self.axis_proj(V.reshape(B * N, K, D))
        q = self.slot_q.expand(B * N, -1, -1)
        h, _ = self.ca(q, kv, kv, need_weights=False)
        p = F.normalize(self.to_192(self.norm(q + h)), dim=-1)
        logits = self.scale.exp().clamp(1.0, 50.0) * torch.matmul(p, self.S_bank_flat.T) + self.bias
        return logits.reshape(B, N, WORDS_PER_CELL, -1)


def train_encoder_stage1(
    encoder: MiniPlanDEncoder,
    train_loader: DataLoader,
    val_loader: DataLoader,
    S_bank: torch.Tensor,
    steps: int,
    device: torch.device,
    use_amp: bool,
) -> Dict[str, float]:
    quick_dec = CellQuickDecoder(S_bank).to(device)
    params = list(encoder.parameters()) + list(quick_dec.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=5e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    V_vocab = S_bank.shape[0]
    it = iter(train_loader)
    t0 = time.time()
    print(f"\n=== Stage 1: Warming up MiniPlanDEncoder ({steps} steps) ===", flush=True)
    for step in range(1, steps + 1):
        encoder.train()
        quick_dec.train()
        try:
            p_ids, a_ids, _, _ = next(it)
        except StopIteration:
            it = iter(train_loader)
            p_ids, a_ids, _, _ = next(it)
        all_ids = torch.cat([p_ids, a_ids], dim=1).to(device)
        B, N, _ = all_ids.shape

        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            V = encoder(all_ids)
            if step % 2 == 0:
                R = random_orthogonal_batch((B, N), NUM_AXES, device).to(V.dtype)
                V_dec = torch.matmul(R, V)
            else:
                V_dec = V
            logits = quick_dec(V_dec)
            loss_ce = F.cross_entropy(logits.reshape(-1, V_vocab), all_ids.reshape(-1))
            w_s = torch.randint(len(SPECIAL_TOKENS), V_vocab, (128,), device=device)
            sem_w = encoder.encode_single_words(w_s)
            loss_anc = (1.0 - sim_gr(sem_w, encoder.S_bank[w_s])).mean()
            loss = loss_ce + 1.0 * loss_anc

        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()

        if step == 1 or step == steps or step % max(1, steps // 3) == 0:
            print(f"  [S1 {step:4d}/{steps}] ce={loss_ce.item():.4f} anc={loss_anc.item():.4f} [{time.time()-t0:.1f}s]", flush=True)

    encoder.eval()
    quick_dec.eval()
    ok, tot = 0, 0
    rks = []
    with torch.no_grad():
        for p_ids, a_ids, _, _ in val_loader:
            all_ids = torch.cat([p_ids, a_ids], dim=1).to(device)
            V = encoder(all_ids)
            rks.append(float(effective_rank(V).mean().item()))
            preds = quick_dec(V).argmax(dim=-1)
            ok += int((preds == all_ids).sum().item())
            tot += int(all_ids.numel())
    acc = ok / max(1, tot)
    rk_cell = float(np.mean(rks))
    print(f"[S1 Done] Encoder TokAcc={acc*100:.2f}%, rk_cell={rk_cell:.2f}", flush=True)
    return {"s1_tok_acc": acc, "rk_cell": rk_cell}


# ---------------------------------------------------------------------------
# Stage 2: Core (Gr 8x128) -> CanvasAssessor (a_i) -> HybridLexARDecoder
# ---------------------------------------------------------------------------
class MaskedDiffusionBlock(nn.Module):
    def __init__(self, d_model: int = 384, n_heads: int = 6):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm3 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_model * 3), nn.GELU(), nn.Linear(d_model * 3, d_model))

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
        ca, attn_w = self.cross_attn(h2, p_mem, p_mem, need_weights=need_attn_weights, average_attn_weights=True)
        keep = (~prompt_dropped).float().view(-1, 1, 1).to(ca.dtype)
        x = x + ca * keep
        x = x + self.ffn(self.norm3(x))
        return x, attn_w


class MaskedDiffusionCore(nn.Module):
    """6-layer Masked Diffusion Core over Gr(8, 128) cells."""

    def __init__(self, S_bank_flat: torch.Tensor, d_model: int = 384, n_heads: int = 6, n_layers: int = 6):
        super().__init__()
        self.d_model = d_model
        V = S_bank_flat.shape[0]
        self.register_buffer("S_bank_flat", F.normalize(S_bank_flat.clone().float(), dim=-1))

        self.in_proj = nn.Sequential(nn.Linear(CELL_DIM, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.prompt_proj = nn.Sequential(nn.Linear(CELL_DIM, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.mask_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.05)
        self.ans_pos = nn.Parameter(torch.randn(1, N_ANS, d_model) * 0.02)
        self.prompt_pos = nn.Parameter(torch.randn(1, N_PROMPT, d_model) * 0.02)
        self.null_prompt = nn.Parameter(torch.randn(1, N_PROMPT, d_model) * 0.02)

        self.blocks = nn.ModuleList([MaskedDiffusionBlock(d_model, n_heads) for _ in range(n_layers)])
        self.out_norm = nn.LayerNorm(d_model)

        self.copy_sharpness = nn.Parameter(torch.tensor(4.0))
        self.draft_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Linear(d_model * 2, CELL_DIM))
        self.aux_logit_scale = nn.Parameter(torch.tensor(math.log(20.0)))
        self.aux_vocab_bias = nn.Parameter(torch.zeros(V))

    def forward(
        self,
        x_ans_norm: torch.Tensor,
        mask_in: torch.Tensor,
        x_prompt_norm: torch.Tensor,
        prompt_dropped: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = x_ans_norm.shape[0]
        h_ans = self.in_proj(x_ans_norm)
        h_ans = torch.where(mask_in.unsqueeze(-1), self.mask_token.expand(B, N_ANS, -1), h_ans) + self.ans_pos

        h_prompt = self.prompt_proj(x_prompt_norm) + self.prompt_pos
        h_prompt = torch.where(prompt_dropped.view(B, 1, 1), self.null_prompt.expand(B, -1, -1), h_prompt)

        attn_w = None
        for idx, blk in enumerate(self.blocks):
            is_last = (idx == len(self.blocks) - 1)
            h_ans, w = blk(h_ans, h_prompt, prompt_dropped, need_attn_weights=is_last)
            if is_last:
                attn_w = w

        z = self.out_norm(h_ans)
        sharp = self.copy_sharpness.clamp(1.0, 12.0)
        alpha = F.softmax(torch.log(attn_w.clamp_min(1e-6)) * sharp, dim=-1)
        v_ref = torch.bmm(alpha, x_prompt_norm) * (~prompt_dropped).float().view(B, 1, 1).to(z.dtype)
        mu = self.draft_head(z)
        return z, v_ref, mu

    def aux_mlm_logits_from_draft(self, mu: torch.Tensor) -> torch.Tensor:
        orig = mu.shape[:-1]
        sem = mu.reshape(*orig, NUM_AXES, AXIS_DIM)[..., :SEM_DIM]
        p = F.normalize(sem.reshape(*orig, WORDS_PER_CELL, 2 * SEM_DIM).float(), dim=-1, eps=1e-4)
        scale = self.aux_logit_scale.exp().clamp(1.0, 50.0).float()
        return scale * torch.matmul(p, self.S_bank_flat.T) + self.aux_vocab_bias.float()


class CanvasAssessor(nn.Module):
    """Component 1: Parallel canvas evaluator producing per-cell state vectors a_i for the AR Decoder,
    plus calibrated linear probes for tension (Remasking) and clarity (CLM trigger).
    """

    def __init__(self, d_core: int = 384, d_assess: int = 256):
        super().__init__()
        self.x_proj = nn.Linear(CELL_DIM, 128)
        self.vref_proj = nn.Linear(CELL_DIM, 128)
        self.mask_emb = nn.Embedding(2, 16)
        self.in_fuse = nn.Sequential(
            nn.Linear(d_core + 128 + 128 + 16, d_assess),
            nn.LayerNorm(d_assess),
            nn.GELU(),
        )
        self.pos = nn.Parameter(torch.randn(1, N_ANS, d_assess) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_assess, nhead=4, dim_feedforward=d_assess * 2, dropout=0.0,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.tr = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(d_assess)

        # Light linear probes on a_i (do not distort a_i's main role of feeding AR Decoder)
        self.tension_probe = nn.Linear(d_assess, 1)
        self.clarity_probe = nn.Linear(d_assess, 1)

    def forward(
        self,
        z: torch.Tensor,
        x_in: torch.Tensor,
        mask_in: torch.Tensor,
        v_ref: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        m_emb = self.mask_emb(mask_in.long())
        feat = torch.cat([z, self.x_proj(x_in), self.vref_proj(v_ref), m_emb], dim=-1)
        h = self.in_fuse(feat) + self.pos
        a = self.out_norm(self.tr(h))
        tension_logit = self.tension_probe(a).squeeze(-1)  # (B, N_ANS)
        clarity_logit = self.clarity_probe(a).squeeze(-1)  # (B, N_ANS)
        return a, tension_logit, clarity_logit


class HybridLexARDecoder(nn.Module):
    """Component 2: Variable-length Causal AR Decoder over 192D S_bank.
    Attends ONLY to combined canvas memory [z_i ; a_i] so all prompt/story info must pass through Core + Assessor.
    """

    def __init__(self, S_bank_flat: torch.Tensor, d_core: int = 384, d_assess: int = 256, d_model: int = 384, n_heads: int = 6, n_layers: int = 3):
        super().__init__()
        V = S_bank_flat.shape[0]
        self.register_buffer("S_bank_flat", F.normalize(S_bank_flat.clone().float(), dim=-1))

        self.tok_in = nn.Sequential(nn.Linear(2 * SEM_DIM, d_model), nn.LayerNorm(d_model))
        self.seq_pos = nn.Parameter(torch.randn(1, MAX_ANS_SEQ, d_model) * 0.02)

        # Fuse Core canvas z_i + Assessor state a_i into decoder Cross-Attention memory
        self.mem_proj = nn.Sequential(
            nn.Linear(d_core + d_assess, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 3, dropout=0.05,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=n_layers)
        self.out_norm = nn.LayerNorm(d_model)
        self.to_192 = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 2 * SEM_DIM))

        self.delta_word = nn.Sequential(nn.Linear(2 * SEM_DIM, 192), nn.SiLU(), nn.Linear(192, 2 * SEM_DIM))
        nn.init.zeros_(self.delta_word[-1].weight)
        nn.init.zeros_(self.delta_word[-1].bias)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(20.0)))
        self.vocab_bias = nn.Parameter(torch.zeros(V))

    def get_vocab_targets(self) -> torch.Tensor:
        return F.normalize(self.S_bank_flat + 0.25 * self.delta_word(self.S_bank_flat), dim=-1)

    def forward(self, y_in: torch.Tensor, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        """y_in: (B, L), z: (B, N_ANS, d_core), a: (B, N_ANS, d_assess) -> logits: (B, L, V)."""
        B, L = y_in.shape
        tok_emb = self.tok_in(self.S_bank_flat[y_in].to(z.dtype)) + self.seq_pos[:, :L, :]
        mem = self.mem_proj(torch.cat([z, a], dim=-1))  # (B, N_ANS, d_model)

        causal_mask = torch.triu(torch.full((L, L), float("-inf"), device=y_in.device, dtype=tok_emb.dtype), diagonal=1)
        h = self.decoder(tgt=tok_emb, memory=mem, tgt_mask=causal_mask)
        p = F.normalize(self.to_192(self.out_norm(h)).float(), dim=-1, eps=1e-4)
        b_w = self.get_vocab_targets().float()
        scale = self.logit_scale.exp().clamp(1.0, 25.0).float()
        return scale * torch.matmul(p, b_w.T) + self.vocab_bias.float()

    @torch.no_grad()
    def generate(
        self,
        z: torch.Tensor,
        a: torch.Tensor,
        max_len: int = MAX_ANS_SEQ,
        temperature: float = 0.7,
        top_p: float = 0.9,
        use_amp: bool = False,
    ) -> Tuple[torch.Tensor, List[int], List[bool]]:
        """Autoregressively decode free-length token sequence from [z ; a] until <eos>."""
        B = z.shape[0]
        device = z.device
        seq = torch.full((B, 1), BOS_ID, dtype=torch.long, device=device)
        finished = torch.zeros(B, dtype=torch.bool, device=device)
        lengths = [max_len - 1] * B

        for t in range(1, max_len):
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = self.forward(seq, z, a)[:, -1, :].float()
            logits[:, PAD_ID] = -1e9
            logits[:, BOS_ID] = -1e9
            logits[:, VOID_ID] = -1e9

            if temperature <= 1e-4:
                next_tok = logits.argmax(dim=-1)
            else:
                probs = F.softmax(logits / temperature, dim=-1)
                sorted_p, sorted_idx = torch.sort(probs, descending=True, dim=-1)
                cum_p = torch.cumsum(sorted_p, dim=-1)
                mask_rm = cum_p - sorted_p > top_p
                sorted_p = torch.where(mask_rm, torch.zeros_like(sorted_p), sorted_p)
                sorted_p = sorted_p / sorted_p.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                sampled = torch.multinomial(sorted_p, 1).squeeze(-1)
                next_tok = sorted_idx.gather(-1, sampled.unsqueeze(-1)).squeeze(-1)

            next_tok = torch.where(finished, torch.full_like(next_tok, PAD_ID), next_tok)
            seq = torch.cat([seq, next_tok.unsqueeze(-1)], dim=1)
            newly_done = (~finished) & (next_tok == EOS_ID)
            for b in range(B):
                if newly_done[b]:
                    lengths[b] = t - 1
            finished = finished | newly_done
            if finished.all():
                break

        return seq[:, 1:], lengths, [bool(f.item()) for f in finished]


# ---------------------------------------------------------------------------
# MAR Canvas Thinking Phase + 4 Mandatory Validation Tests
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_mar_canvas_thinking(
    core: MaskedDiffusionCore,
    assessor: CanvasAssessor,
    x_prompt: torch.Tensor,
    prompt_dropped: torch.Tensor,
    mar_steps: int = 4,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Iterative thinking on Gr(8, 128) canvas from 100% [MASK] using Assessor clarity to crystallize cells."""
    B = x_prompt.shape[0]
    device = x_prompt.device
    canvas_x = torch.zeros((B, N_ANS, CELL_DIM), device=device, dtype=x_prompt.dtype)
    is_masked = torch.ones((B, N_ANS), dtype=torch.bool, device=device)

    z, a, clarity_log = None, None, None
    for s in range(mar_steps):
        z, v_ref, mu = core(canvas_x, is_masked, x_prompt, prompt_dropped)
        a, _, clarity_log = assessor(z, canvas_x, is_masked, v_ref)
        if s == mar_steps - 1:
            break
        # Commit top-k clearest masked cells onto the canvas
        n_commit = max(1, N_ANS // mar_steps)
        clarity_prob = torch.sigmoid(clarity_log)
        for b in range(B):
            m_idx = torch.nonzero(is_masked[b], as_tuple=False).squeeze(-1)
            if m_idx.numel() == 0:
                continue
            k = min(n_commit, int(m_idx.numel()))
            top_rel = torch.topk(clarity_prob[b, m_idx], k=k).indices
            sel = m_idx[top_rel]
            canvas_x[b, sel] = mu[b, sel].to(canvas_x.dtype)
            is_masked[b, sel] = False

    return z, a, canvas_x, torch.sigmoid(clarity_log)


@torch.no_grad()
def evaluate_poc2(
    step: int,
    encoder: MiniPlanDEncoder,
    core: MaskedDiffusionCore,
    assessor: CanvasAssessor,
    ar_dec: HybridLexARDecoder,
    val_loader: DataLoader,
    itos: List[str],
    stoi: Dict[str, int],
    std_v: float,
    device: torch.device,
    use_amp: bool,
) -> Dict[str, float]:
    encoder.eval()
    core.eval()
    assessor.eval()
    ar_dec.eval()

    # Collect 64 validation stories
    vp, va, vv, vs = [], [], [], []
    for p_ids, a_ids, av, a_seq in val_loader:
        vp.append(p_ids)
        va.append(a_ids)
        vv.append(av)
        vs.append(a_seq)
        if sum(x.shape[0] for x in vp) >= 64:
            break
    p_ids = torch.cat(vp, dim=0)[:64].to(device)
    a_ids = torch.cat(va, dim=0)[:64].to(device)
    av = torch.cat(vv, dim=0)[:64].to(device)
    a_seq = torch.cat(vs, dim=0)[:64].to(device)
    B = p_ids.shape[0]

    V_prompt = encoder(p_ids)
    V_ans = encoder(a_ids)
    x_prompt = (V_prompt / std_v).reshape(B, N_PROMPT, CELL_DIM)
    x_ans = (V_ans / std_v).reshape(B, N_ANS, CELL_DIM)
    no_drop = torch.zeros((B,), dtype=torch.bool, device=device)
    all_drop = torch.ones((B,), dtype=torch.bool, device=device)

    y_in = a_seq[:, :-1]
    y_tgt = a_seq[:, 1:]
    non_pad = (y_tgt != PAD_ID)

    # --- Test 1: 100% [MASK] MAR Thinking -> AR Decoder (PPL, Acc, Top5, Live Stories, Hero Copy) ---
    z_m, a_m, _, clarity_vis = run_mar_canvas_thinking(core, assessor, x_prompt, no_drop, mar_steps=4)
    logits_m = ar_dec(y_in, z_m, a_m)
    loss_m = F.cross_entropy(logits_m.reshape(-1, logits_m.shape[-1]), y_tgt.reshape(-1), ignore_index=PAD_ID)
    ppl_mask = float(math.exp(min(20.0, loss_m.item())))
    ar_acc = float(((logits_m.argmax(dim=-1) == y_tgt) & non_pad).sum().item() / max(1, non_pad.sum().item()))
    ar_top5 = float(((logits_m.topk(5, dim=-1).indices == y_tgt.unsqueeze(-1)).any(dim=-1) & non_pad).sum().item() / max(1, non_pad.sum().item()))

    # Free-length generation from 100% [MASK]
    n_gen = min(32, B)
    gen_seq, gen_lens, gen_eos = ar_dec.generate(z_m[:n_gen], a_m[:n_gen], temperature=0.7, top_p=0.9, use_amp=use_amp)

    hero_hits, hero_tot = 0, 0
    gen_samples = []
    for b in range(n_gen):
        p_txt = decode_ids_to_text(p_ids[b].reshape(-1).tolist(), itos)
        g_txt = decode_ids_to_text(gen_seq[b].tolist(), itos)
        p_heroes = set(p_txt.split()) & HERO_NAMES
        if p_heroes:
            hero_tot += 1
            if p_heroes & set(g_txt.split()):
                hero_hits += 1
        if b < 4:
            gen_samples.append((p_txt, g_txt))
    hero_copy_rate = hero_hits / max(1, hero_tot)

    # --- Test 2: Canvas Ablation (Real [z;a] vs Clean GT Canvas vs Zero Canvas vs Swapped Canvas) ---
    # Clean GT canvas
    no_mask = torch.zeros((B, N_ANS), dtype=torch.bool, device=device)
    z_cln, vref_cln, _ = core(x_ans, no_mask, x_prompt, no_drop)
    a_cln, _, _ = assessor(z_cln, x_ans, no_mask, vref_cln)
    logits_cln = ar_dec(y_in, z_cln, a_cln)
    ppl_clean = float(math.exp(min(20.0, F.cross_entropy(logits_cln.reshape(-1, logits_cln.shape[-1]), y_tgt.reshape(-1), ignore_index=PAD_ID).item())))

    # Zero canvas [0; 0]
    logits_zero = ar_dec(y_in, torch.zeros_like(z_m), torch.zeros_like(a_m))
    ppl_zero = float(math.exp(min(20.0, F.cross_entropy(logits_zero.reshape(-1, logits_zero.shape[-1]), y_tgt.reshape(-1), ignore_index=PAD_ID).item())))

    # Swapped canvas (from another story in batch)
    z_swap = torch.roll(z_m, shifts=1, dims=0)
    a_swap = torch.roll(a_m, shifts=1, dims=0)
    logits_swap = ar_dec(y_in, z_swap, a_swap)
    ppl_swap = float(math.exp(min(20.0, F.cross_entropy(logits_swap.reshape(-1, logits_swap.shape[-1]), y_tgt.reshape(-1), ignore_index=PAD_ID).item())))

    # --- Test 3a: Assessor CLM Epistemic Trigger AUROC (Prompt visible vs Prompt hidden) ---
    _, _, _, clarity_hid = run_mar_canvas_thinking(core, assessor, x_prompt, all_drop, mar_steps=4)
    cl_pos = clarity_vis.mean(dim=-1).cpu().tolist()
    cl_neg = clarity_hid.mean(dim=-1).cpu().tolist()
    auroc_clarity = compute_auroc(cl_pos, cl_neg)

    # --- Test 3b: Assessor Remasking (Hero Swap in Prompt -> tension_i peak + rewrite) ---
    rm_hits, rm_tot = 0, 0
    rm_example = None
    for b in range(B):
        p_heroes = [itos[i] for i in p_ids[b].reshape(-1).tolist() if itos[i] in HERO_NAMES]
        if not p_heroes:
            continue
        old_h = p_heroes[0]
        old_id = stoi[old_h]
        h_cells = [c for c in range(N_ANS) if old_id in a_ids[b, c].tolist()]
        if not h_cells:
            continue
        new_h = next((h for h in ["tom", "lily", "max", "mia", "ben", "lucy"] if h != old_h and h in stoi), None)
        if new_h is None:
            continue
        new_id = stoi[new_h]
        p_new = p_ids[b : b + 1].clone()
        p_new[p_new == old_id] = new_id
        x_p_new = (encoder(p_new) / std_v).reshape(1, N_PROMPT, CELL_DIM)

        z_n, vref_n, _ = core(x_ans[b : b + 1], no_mask[:1], x_p_new, no_drop[:1])
        _, tens_log, _ = assessor(z_n, x_ans[b : b + 1], no_mask[:1], vref_n)
        tens = torch.where(av[b : b + 1], torch.sigmoid(tens_log), torch.full_like(tens_log, -1.0))[0]
        top2 = torch.topk(tens, k=min(2, int(av[b].sum().item()))).indices.tolist()
        rm_hits += int(any(c in h_cells for c in top2))
        rm_tot += 1

        if rm_example is None:
            rm_mask = torch.zeros((1, N_ANS), dtype=torch.bool, device=device)
            for c in top2:
                rm_mask[0, c] = True
            z_rm, vref_rm, _ = core(x_ans[b : b + 1], rm_mask, x_p_new, no_drop[:1])
            a_rm, _, _ = assessor(z_rm, x_ans[b : b + 1], rm_mask, vref_rm)
            g_rm, _, _ = ar_dec.generate(z_rm, a_rm, temperature=0.5, top_p=0.9, use_amp=use_amp)
            rm_example = (
                old_h, new_h, h_cells, top2,
                decode_ids_to_text(a_seq[b].tolist(), itos),
                decode_ids_to_text(g_rm[0].tolist(), itos),
            )
        if rm_tot >= 20:
            break
    remask_acc = rm_hits / max(1, rm_tot)

    # --- Test 4: Free-Length Stats ---
    eos_rate = sum(gen_eos) / max(1, len(gen_eos))
    len_min, len_mean, len_max = int(np.min(gen_lens)), float(np.mean(gen_lens)), int(np.max(gen_lens))

    print(f"\n--- [PoC 2 Eval step {step}] ---", flush=True)
    print(f"  Test 1 (100%MASK):  val_ppl={ppl_mask:.2f} | AR_Acc={ar_acc*100:.1f}% | Top5={ar_top5*100:.1f}% | hero_copy={hero_copy_rate*100:.1f}% ({hero_hits}/{hero_tot})", flush=True)
    print(f"  Test 2 (Ablation):  ppl_clean={ppl_clean:.2f} | ppl_mask={ppl_mask:.2f} | ppl_zero={ppl_zero:.2f} | ppl_swap={ppl_swap:.2f}", flush=True)
    print(f"  Test 3 (Assessor):  AUROC(clarity/CLM)={auroc_clarity:.3f} (vis={np.mean(cl_pos):.2f} vs hid={np.mean(cl_neg):.2f}) | Remask_top2={remask_acc*100:.1f}% ({rm_hits}/{rm_tot})", flush=True)
    print(f"  Test 4 (FreeLen):   len={len_min}/{len_mean:.1f}/{len_max} (min/mean/max) | clean_eos={eos_rate*100:.1f}%", flush=True)

    print("  [100% MASK Generated Stories]:", flush=True)
    for p_txt, g_txt in gen_samples[:3]:
        print(f"    PROMPT: {p_txt}", flush=True)
        print(f"    GEN:    {g_txt}", flush=True)
    if rm_example is not None:
        oh, nh, hc, t2, bold, baft = rm_example
        print(f"  [Remasking example] Swap {oh} -> {nh} (hero_cells={hc}, peak_top2={t2}):", flush=True)
        print(f"    ORIG:   {bold[:140]}", flush=True)
        print(f"    REWRIT: {baft[:140]}", flush=True)

    return {
        "step": step,
        "ppl_mask": ppl_mask,
        "ppl_clean": ppl_clean,
        "ppl_zero": ppl_zero,
        "ppl_swap": ppl_swap,
        "ar_acc": ar_acc,
        "ar_top5": ar_top5,
        "hero_copy_rate": hero_copy_rate,
        "auroc_clarity": auroc_clarity,
        "remask_top2_acc": remask_acc,
        "len_min": len_min,
        "len_mean": len_mean,
        "len_max": len_max,
        "eos_rate": eos_rate,
    }


# ---------------------------------------------------------------------------
# Stage 2 Joint Training
# ---------------------------------------------------------------------------
def sample_canvas_mask(B: int, device: torch.device) -> torch.Tensor:
    """25% full 100% [MASK], 15% clean 0% [MASK], 60% cosine MAR in [0.10, 0.95]."""
    mask_in = torch.zeros((B, N_ANS), dtype=torch.bool, device=device)
    for b in range(B):
        r = random.random()
        if r < 0.25:
            mask_in[b] = True
        elif r < 0.40:
            pass  # clean canvas
        else:
            u = random.random()
            frac = max(0.10, min(0.95, math.cos(u * math.pi * 0.5)))
            k = max(1, int(round(N_ANS * frac)))
            perm = torch.randperm(N_ANS, device=device)[:k]
            mask_in[b, perm] = True
    return mask_in


@torch.no_grad()
def compute_latent_std(encoder: MiniPlanDEncoder, val_loader: DataLoader, device: torch.device) -> float:
    encoder.eval()
    vals = []
    for p_ids, a_ids, _, _ in val_loader:
        all_ids = torch.cat([p_ids, a_ids], dim=1).to(device)
        vals.append(encoder(all_ids).float())
    return float(torch.cat(vals, dim=0).std().item())


def train_poc2_stage2(
    encoder: MiniPlanDEncoder,
    core: MaskedDiffusionCore,
    assessor: CanvasAssessor,
    ar_dec: HybridLexARDecoder,
    train_loader: DataLoader,
    val_loader: DataLoader,
    itos: List[str],
    stoi: Dict[str, int],
    steps: int,
    eval_every: int,
    lr: float,
    device: torch.device,
    use_amp: bool,
) -> Tuple[List[Dict[str, float]], float]:
    for p in encoder.parameters():
        p.requires_grad = False
    encoder.eval()

    std_v = compute_latent_std(encoder, val_loader, device)
    params = list(core.parameters()) + list(assessor.parameters()) + list(ar_dec.parameters())
    n_c = sum(p.numel() for p in core.parameters() if p.requires_grad)
    n_a = sum(p.numel() for p in assessor.parameters() if p.requires_grad)
    n_d = sum(p.numel() for p in ar_dec.parameters() if p.requires_grad)
    print(
        f"\n=== Stage 2 (PoC 2): Joint Training Core={n_c/1e6:.2f}M + Assessor={n_a/1e6:.2f}M + AR_Dec={n_d/1e6:.2f}M "
        f"(total={(n_c+n_a+n_d)/1e6:.2f}M, std_V={std_v:.5f}, {steps} steps) ===",
        flush=True,
    )

    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    warmup = min(200, max(1, steps // 10))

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

    for step in range(1, steps + 1):
        core.train()
        assessor.train()
        ar_dec.train()
        try:
            p_ids, a_ids, av, a_seq = next(it)
        except StopIteration:
            it = iter(train_loader)
            p_ids, a_ids, av, a_seq = next(it)

        p_ids = p_ids.to(device)
        a_ids = a_ids.to(device)
        av = av.to(device)
        a_seq = a_seq.to(device)
        B = p_ids.shape[0]

        with torch.no_grad():
            V_prompt = encoder(p_ids)
            V_ans = encoder(a_ids)
            x_prompt = (V_prompt / std_v).reshape(B, N_PROMPT, CELL_DIM)
            x_ans = (V_ans / std_v).reshape(B, N_ANS, CELL_DIM)

        # --- Self-conditioning training schedule ---
        # 50% self-conditioning on Core's own draft mu (eliminates OOD gap during MAR inference!)
        # 25% pure 100% [MASK] (step 0 of MAR)
        # 25% partial/clean GT canvas with Concept-Swap (preserves exact decoding & Remasking)
        mode_r = random.random()
        prompt_dropped = torch.rand((B,), device=device) < 0.15
        swap_labels = torch.zeros((B, N_ANS), device=device, dtype=torch.float32)

        if mode_r < 0.50:
            # Self-conditioning: step 1 with 100% [MASK] (no_grad) -> place real draft mu into k cells
            all_mask = torch.ones((B, N_ANS), dtype=torch.bool, device=device)
            zeros_in = torch.zeros_like(x_ans)
            with torch.no_grad():
                with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    z0, vr0, mu0 = core(zeros_in, all_mask, x_prompt, prompt_dropped)
                    _, _, cl0 = assessor(z0, zeros_in, all_mask, vr0)
            mu0 = mu0.float().to(x_ans.dtype)
            cl0_p = torch.sigmoid(cl0.float())

            x_ans_in = torch.zeros_like(x_ans)
            mask_in = torch.ones((B, N_ANS), dtype=torch.bool, device=device)
            for b in range(B):
                # Commit 25%..85% of clearest draft cells onto canvas
                k_commit = random.randint(3, N_ANS - 2)
                sel = torch.topk(cl0_p[b], k=k_commit).indices
                x_ans_in[b, sel] = mu0[b, sel]
                mask_in[b, sel] = False
            # Clarity target: 0.75 for self-conditioned draft (visible prompt), 0.45 masked, 0.0 prompt hidden
            clarity_tgt = torch.where(mask_in, torch.full((B, N_ANS), 0.45, device=device), torch.full((B, N_ANS), 0.75, device=device))
            clarity_tgt = torch.where(prompt_dropped.unsqueeze(1), torch.zeros_like(clarity_tgt), clarity_tgt)
            do_tension_loss = False
        elif mode_r < 0.75:
            # Pure 100% [MASK]
            x_ans_in = torch.zeros_like(x_ans)
            mask_in = torch.ones((B, N_ANS), dtype=torch.bool, device=device)
            clarity_tgt = torch.where(prompt_dropped.unsqueeze(1), torch.zeros((B, N_ANS), device=device), torch.full((B, N_ANS), 0.50, device=device))
            do_tension_loss = False
        else:
            # Partial / clean GT canvas + 40% Concept-Swap for strong Remasking signal
            mask_in = sample_canvas_mask(B, device)
            x_ans_in = x_ans.clone()
            if B > 1:
                do_swap = (torch.rand((B,), device=device) < 0.40) & (~mask_in).any(dim=1)
                for b in range(B):
                    if do_swap[b]:
                        c_idx = torch.nonzero((~mask_in[b]) & av[b], as_tuple=False).squeeze(-1)
                        if c_idx.numel() > 0:
                            k_sw = min(2, int(c_idx.numel()))
                            sel = c_idx[torch.randperm(c_idx.numel(), device=device)[:k_sw]]
                            donor = (b + 1) % B
                            x_ans_in[b, sel] = x_ans[donor, sel]
                            swap_labels[b, sel] = 1.0
            clarity_tgt = torch.where(mask_in, torch.full((B, N_ANS), 0.50, device=device), torch.ones((B, N_ANS), device=device))
            clarity_tgt = torch.where(prompt_dropped.unsqueeze(1), torch.zeros_like(clarity_tgt), clarity_tgt)
            clarity_tgt = torch.where(swap_labels > 0.5, torch.zeros_like(clarity_tgt), clarity_tgt)
            do_tension_loss = True

        y_in = a_seq[:, :-1]
        y_tgt = a_seq[:, 1:]

        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            z, v_ref, mu = core(x_ans_in, mask_in, x_prompt, prompt_dropped)
            a, tension_log, clarity_log = assessor(z, x_ans_in, mask_in, v_ref)
            ar_logits = ar_dec(y_in, z, a)

        # Losses strictly in float32 (with mild label_smoothing=0.05 to prevent overconfident PPL blowup)
        loss_ar = F.cross_entropy(
            ar_logits.float().reshape(-1, ar_logits.shape[-1]),
            y_tgt.reshape(-1),
            ignore_index=PAD_ID,
            label_smoothing=0.05,
        )

        # Supervise draft mu on ALL cells when self-conditioning/masked (so Core improves full story plan)
        sup_mask = mask_in if do_tension_loss else torch.ones_like(mask_in)
        if sup_mask.any():
            loss_draft = F.mse_loss(mu[sup_mask].float(), x_ans[sup_mask].float())
            aux_logits = core.aux_mlm_logits_from_draft(mu[sup_mask])
            loss_aux = F.cross_entropy(aux_logits.reshape(-1, aux_logits.shape[-1]), a_ids[sup_mask].reshape(-1))
        else:
            loss_draft = torch.tensor(0.0, device=device)
            loss_aux = torch.tensor(0.0, device=device)

        unmasked = ~mask_in
        if do_tension_loss and unmasked.any():
            loss_tens = F.binary_cross_entropy_with_logits(tension_log[unmasked].float(), swap_labels[unmasked])
        else:
            loss_tens = torch.tensor(0.0, device=device)

        loss_clar = F.binary_cross_entropy_with_logits(clarity_log.float(), clarity_tgt.float())

        loss = loss_ar + 0.3 * loss_draft + 0.25 * loss_aux + 0.5 * loss_tens + 0.15 * loss_clar

        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()

        if step == 1 or step % max(1, min(200, eval_every)) == 0:
            sps = step / max(1e-6, time.time() - t0)
            print(
                f"  [S2 {step:4d}/{steps}] ar_ce={loss_ar.item():.3f} (ppl={math.exp(min(20, loss_ar.item())):.1f}) | "
                f"draft={loss_draft.item():.3f} | aux={loss_aux.item():.3f} | "
                f"tens={loss_tens.item():.3f} | clar={loss_clar.item():.3f} | {sps:.1f} step/s",
                flush=True,
            )

        if step % eval_every == 0 or step == steps:
            ev = evaluate_poc2(step, encoder, core, assessor, ar_dec, val_loader, itos, stoi, std_v, device, use_amp)
            history.append(ev)

    return history, std_v


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Plan D PoC 2: Core Gr(8,128) -> CanvasAssessor -> AR Decoder")
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-train", type=int, default=20000)
    p.add_argument("--n-val", type=int, default=512)
    p.add_argument("--vocab-size", type=int, default=3500)
    p.add_argument("--s1-steps", type=int, default=800)
    p.add_argument("--s2-steps", type=int, default=5000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--out-json", type=str, default="")
    p.add_argument("--out-ckpt", type=str, default="", help="Optional path to save fp16 checkpoint")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    if args.smoke_test:
        args.n_train = 64
        args.n_val = 16
        args.s1_steps = 2
        args.s2_steps = 2
        args.batch_size = 8
        args.eval_every = 2

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (device.type == "cuda")
    t0 = time.time()
    print(f"=== Plan D PoC 2 (Core -> Assessor -> AR Decoder) | device={device} | amp={use_amp} ===", flush=True)

    train_stories, val_stories, itos, stoi = load_tinystories_corpus(
        n_train=args.n_train, n_val=args.n_val, vocab_size=args.vocab_size, smoke_test=args.smoke_test
    )
    train_ds = TinyStoriesPoC2Dataset(train_stories)
    val_ds = TinyStoriesPoC2Dataset(val_stories)
    s1_loader = DataLoader(train_ds, batch_size=min(64, len(train_ds)), shuffle=True, drop_last=True)
    s2_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)

    # Stage 0
    S_bank, s0_stats = build_skeleton_bank(itos, smoke_test=args.smoke_test, seed=args.seed)

    # Stage 1
    encoder = MiniPlanDEncoder(S_bank).to(device)
    s1_stats = train_encoder_stage1(encoder, s1_loader, val_loader, S_bank, steps=args.s1_steps, device=device, use_amp=use_amp)

    # Stage 2
    S_flat = S_bank.reshape(len(itos), 2 * SEM_DIM)
    core = MaskedDiffusionCore(S_flat, d_model=384, n_heads=6, n_layers=6).to(device)
    assessor = CanvasAssessor(d_core=384, d_assess=256).to(device)
    ar_dec = HybridLexARDecoder(S_flat, d_core=384, d_assess=256, d_model=384, n_heads=6, n_layers=3).to(device)

    history, std_v = train_poc2_stage2(
        encoder, core, assessor, ar_dec, s2_loader, val_loader, itos, stoi,
        steps=args.s2_steps, eval_every=args.eval_every, lr=args.lr, device=device, use_amp=use_amp,
    )

    elapsed_min = (time.time() - t0) / 60.0
    final_ev = history[-1] if history else {}
    print(f"\n================ FINAL SUMMARY PoC 2 ({elapsed_min:.2f} min) ================", flush=True)
    print(f"Stage 0: {s0_stats}", flush=True)
    print(f"Stage 1: {s1_stats}", flush=True)
    print(f"Stage 2 (final): {final_ev}", flush=True)

    if args.out_json:
        p_out = Path(args.out_json)
        p_out.parent.mkdir(parents=True, exist_ok=True)
        p_out.write_text(json.dumps({
            "elapsed_min": elapsed_min,
            "std_v": std_v,
            "stage0": s0_stats,
            "stage1": s1_stats,
            "stage2_history": history,
        }, indent=2), encoding="utf-8")
        print(f"[Saved JSON to {p_out}]", flush=True)

    if args.out_ckpt:
        p_ck = Path(args.out_ckpt)
        p_ck.parent.mkdir(parents=True, exist_ok=True)
        def _to_fp16(sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
            return {k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu()) for k, v in sd.items()}
        torch.save({
            "itos": itos,
            "std_v": std_v,
            "S_bank": S_bank.half(),
            "encoder": _to_fp16(encoder.state_dict()),
            "core": _to_fp16(core.state_dict()),
            "assessor": _to_fp16(assessor.state_dict()),
            "ar_dec": _to_fp16(ar_dec.state_dict()),
            "stage2_final": final_ev,
        }, p_ck)
        sz_mb = p_ck.stat().st_size / (1024 * 1024)
        print(f"[Saved fp16 checkpoint to {p_ck} ({sz_mb:.1f} MB)]", flush=True)


if __name__ == "__main__":
    main()
