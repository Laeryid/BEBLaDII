"""PoC-D7: Practical Validation of Duo-NTK (arXiv:2612.37426v1) Ideas for BEBLaDII CLM & Plan D.

Evaluates the actionable mechanisms from Duo-NTK directly on the trained Plan D
Variant B checkpoint (`planD_stage1_tpu_v1_checkpoints_step_26000.pt`):

  Block A — Zero-Training CLM Compression & Needle Retrieval Benchmark (5x compression):
    Tests Ridge-Leverage + 5-gram Span Salience Pooling (`AvgPool1D(w=5)`) without vector
    averaging vs Attention-Only (`semantic_clm_compression.md`), MeanPool-5x, Gr(8) SVD
    subspace (Theorem 3.1 Smoothness-Recall Paradox), and Random-5x on 192 real EN/RU/CS
    documents with injected multi-token needles (codes, IDs, CLI flags) + natural spans.

  Block B1 — 5x Prompt Compression across the Core -> AR Cross-Attention Bridge:
    Measures how much of full 1x prompt bridge gain (`abl_full`, `abl_swap`, `abl_early`)
    is retained at 5x compression (26 slots vs 128) by Duo-CLM anchors vs Attn-Only vs
    MeanPool-5x.

  Block B2 — Multi-Doc Distractors (1 True + 7 Distractors) & Off-Context Safety (0 True + 8):
    Compares standard Concat Cross-Attention (with learned null-sink) vs Partitioned
    LSE-Monoid with Top-k chunk routing (`k in {1, 2, 4, 8}`), measuring both multi-doc
    retrieval gain (`abl_swap`) and off-context derailment (`off_ctx_drift`).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from storage.components.plan_d import (  # noqa: E402
    PRESET_CONFIGS,
    PlanDVariantBModel,
    VariantBConfig,
    load_partition,
)
from storage.components.plan_d.model_variant_b import _apply_rope  # noqa: E402


# ============================================================================
# 1. Data preparation (real EN / RU / CS streams)
# ============================================================================

def _collect_stream_tokens(
    tok: Tokenizer,
    candidates: List[Tuple[str, Optional[str], str, str]],
    target_tokens: int,
    label: str,
) -> np.ndarray:
    from datasets import load_dataset

    chunks: List[np.ndarray] = []
    total = 0
    eos_id = 2
    for repo, cfg, split, col in candidates:
        try:
            print(f"[data:{label}] trying {repo} ({cfg}) split={split} ...", flush=True)
            ds = load_dataset(repo, cfg, split=split, streaming=True)
            for row in ds:
                text = row.get(col, "")
                if not isinstance(text, str) or len(text) < 80:
                    continue
                ids = tok.encode(text).ids
                if len(ids) < 24:
                    continue
                ids.append(eos_id)
                arr = np.asarray(ids, dtype=np.uint32)
                chunks.append(arr)
                total += arr.size
                if total >= target_tokens:
                    break
            print(f"[data:{label}] collected {total:,} tokens from {repo}", flush=True)
            if total >= target_tokens:
                break
        except Exception as e:
            print(f"[data:{label}] failed {repo}: {e}", flush=True)
    if total < target_tokens // 4:
        raise RuntimeError(f"Insufficient tokens for {label}: {total:,}")
    return np.concatenate(chunks, axis=0)[: min(total, target_tokens)]


def prepare_data(
    tokenizer_path: Path,
    cache_dir: Path,
    tokens_en: int = 2_600_000,
    tokens_ru: int = 1_800_000,
    tokens_cs: int = 1_800_000,
    val_tokens: int = 160_000,
) -> Dict[str, Any]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_path = cache_dir / "meta.json"
    if meta_path.exists():
        print(f"[data] using cached {cache_dir}", flush=True)
        return json.loads(meta_path.read_text(encoding="utf-8"))

    tok = Tokenizer.from_file(str(tokenizer_path))
    specs = {
        "en": (
            tokens_en + val_tokens,
            [
                ("wikimedia/wikipedia", "20231101.en", "train", "text"),
                ("Salesforce/wikitext", "wikitext-103-raw-v1", "train", "text"),
            ],
        ),
        "ru": (
            tokens_ru + val_tokens,
            [("wikimedia/wikipedia", "20231101.ru", "train", "text")],
        ),
        "cs": (
            tokens_cs + val_tokens,
            [
                ("flytech/python-codes-25k", None, "train", "output"),
                ("iamtarun/python_code_instructions_18k_alpaca", None, "train", "output"),
                ("codeparrot/codeparrot-clean-valid", None, "train", "content"),
            ],
        ),
    }
    meta: Dict[str, Any] = {"langs": {}}
    for lang, (n_tok, cands) in specs.items():
        arr = _collect_stream_tokens(tok, cands, n_tok, lang)
        tr = arr[:-val_tokens]
        va = arr[-val_tokens:]
        tr_p = cache_dir / f"train_{lang}.bin"
        va_p = cache_dir / f"val_{lang}.bin"
        tr.astype("<u4").tofile(tr_p)
        va.astype("<u4").tofile(va_p)
        meta["langs"][lang] = {
            "train_path": str(tr_p),
            "val_path": str(va_p),
            "train_tokens": int(tr.size),
            "val_tokens": int(va.size),
        }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


class MultiLangStream:
    def __init__(self, meta: Dict[str, Any], seq_len: int, split: str = "train", seed: int = 42):
        self.seq_len = seq_len
        self.langs = ["en", "ru", "cs"]
        self.probs = np.array([0.40, 0.30, 0.30], dtype=np.float64)
        self.arrs = {
            l: np.fromfile(meta["langs"][l][f"{split}_path"], dtype="<u4").astype(np.int64)
            for l in self.langs
        }
        self.rng = np.random.default_rng(seed)

    def sample_batch(self, batch_size: int) -> torch.Tensor:
        out = np.empty((batch_size, self.seq_len), dtype=np.int64)
        for i in range(batch_size):
            l = str(self.rng.choice(self.langs, p=self.probs))
            arr = self.arrs[l]
            start = int(self.rng.integers(0, arr.size - self.seq_len - 1))
            out[i] = arr[start : start + self.seq_len]
        return torch.from_numpy(out)


def build_fixed_val_batches(meta: Dict[str, Any], seq_len: int, n_seqs_per_lang: int = 64) -> Dict[str, torch.Tensor]:
    val_batches: Dict[str, torch.Tensor] = {}
    for lang in ("en", "ru", "cs"):
        arr = np.fromfile(meta["langs"][lang]["val_path"], dtype="<u4").astype(np.int64)
        seqs = np.empty((n_seqs_per_lang, seq_len), dtype=np.int64)
        stride = max(1, (arr.size - seq_len - 1) // n_seqs_per_lang)
        for i in range(n_seqs_per_lang):
            st = min(i * stride, arr.size - seq_len - 1)
            seqs[i] = arr[st : st + seq_len]
        val_batches[lang] = torch.from_numpy(seqs)
    return val_batches


# ============================================================================
# 2. Core Forward with Attention Extraction + Duo-NTK Salience Scoring
# ============================================================================

def run_core_with_salience_signals(
    model: PlanDVariantBModel,
    x_in: torch.Tensor,
    last_k_layers: int = 3,
    tail_window: int = 24,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run MaskedDiffusionCore and extract incoming attention mass from the last k layers.

    Returns:
      core_out : (B, T, d_core)
      s_attn   : (B, T) global incoming attention score averaged over last_k_layers & heads
      s_tail   : (B, T) attention score from trailing `tail_window` query positions
    """
    h = x_in
    rope = (model.core_rope_cos, model.core_rope_sin)
    n_layers = len(model.core_blocks)
    start_extract = max(0, n_layers - last_k_layers)

    s_attn_acc: Optional[torch.Tensor] = None
    s_tail_acc: Optional[torch.Tensor] = None

    for idx, blk in enumerate(model.core_blocks):
        if idx < start_extract:
            h = blk(h, is_causal=False, rope=rope)
        else:
            B, T, D = h.shape
            xn = blk.norm1(h)
            qkv = blk.qkv(xn).view(B, T, 3, blk.n_heads, blk.head_dim)
            q, k, v = qkv.unbind(dim=2)
            q = _apply_rope(q.transpose(1, 2), rope[0], rope[1])
            k = _apply_rope(k.transpose(1, 2), rope[0], rope[1])
            v = v.transpose(1, 2)

            scale = 1.0 / math.sqrt(blk.head_dim)
            logits = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
            probs = torch.softmax(logits, dim=-1)  # (B, H, T, T)
            with torch.no_grad():
                g_score = probs.mean(dim=(1, 2))  # (B, T)
                tw = min(tail_window, T)
                t_score = probs[:, :, -tw:, :].mean(dim=(1, 2))  # (B, T)
                s_attn_acc = g_score if s_attn_acc is None else (s_attn_acc + g_score)
                s_tail_acc = t_score if s_tail_acc is None else (s_tail_acc + t_score)

            y = torch.matmul(probs.to(v.dtype), v)
            y = y.transpose(1, 2).contiguous().view(B, T, D)
            h = h + blk.o_proj(y)
            h = h + blk.ff(blk.norm2(h))

    core_out = model.core_norm(h)
    denom = float(n_layers - start_extract)
    assert s_attn_acc is not None and s_tail_acc is not None
    return core_out, (s_attn_acc / denom).detach(), (s_tail_acc / denom).detach()


@torch.no_grad()
def compute_ridge_leverage(H: torch.Tensor) -> torch.Tensor:
    """Exact centered Nyström ridge leverage scores via L x L dual Woodbury identity.

    For centered H_c in R^{L x D},
      diag(H_c (H_c^T H_c + mu I_D)^{-1} H_c^T) == diag(G (G + mu I_L)^{-1})
                                                 == 1 - mu * diag((G + mu I_L)^{-1})
    where G = H_c H_c^T in R^{L x L}. Numerically identical to the D x D Cholesky in
    Duo-NTK Algorithm 1 and much faster when L <= D.
    """
    with torch.amp.autocast("cuda", enabled=False):
        H_f = H.float()
        B, L, D = H_f.shape
        H_c = H_f - H_f.mean(dim=1, keepdim=True)
        mu = (H_c.pow(2).sum(dim=(1, 2)) / (2.0 * float(D) * float(L))).clamp_min(1e-4)  # (B,)
        G = torch.bmm(H_c, H_c.transpose(1, 2))  # (B, L, L) fp32
        eye = torch.eye(L, device=H.device, dtype=torch.float32).unsqueeze(0)
        A = G + mu.view(B, 1, 1) * eye
        L_chol = torch.linalg.cholesky(A)
        X = torch.cholesky_solve(G, L_chol)
        lev = torch.diagonal(X, dim1=1, dim2=2).clamp_min(0.0)
        return lev / lev.sum(dim=-1, keepdim=True).clamp_min(1e-8)


@torch.no_grad()
def select_anchor_indices(
    H: torch.Tensor,
    s_attn: torch.Tensor,
    s_tail: torch.Tensor,
    n_anchors: int,
    method: str,
    rng_seed: int = 42,
) -> torch.Tensor:
    """Return sorted anchor indices of shape (B, n_anchors) for a given pruning method."""
    B, L, _ = H.shape
    device = H.device
    p_attn = s_attn.float() / s_attn.float().sum(dim=-1, keepdim=True).clamp_min(1e-8)
    p_tail = s_tail.float() / s_tail.float().sum(dim=-1, keepdim=True).clamp_min(1e-8)

    if method == "random":
        g = torch.Generator(device="cpu").manual_seed(rng_seed)
        scores = torch.rand(B, L, generator=g).to(device)
    elif method == "attn_only_w1":
        scores = p_attn
    elif method == "attn_only_pool5":
        scores = F.avg_pool1d(p_attn.unsqueeze(1), kernel_size=5, stride=1, padding=2).squeeze(1)
    elif method == "pure_lev_w1":
        scores = compute_ridge_leverage(H)
    elif method == "pure_lev_pool5":
        p_lev = compute_ridge_leverage(H)
        scores = F.avg_pool1d(p_lev.unsqueeze(1), kernel_size=5, stride=1, padding=2).squeeze(1)
    elif method == "duo_w1_015":
        p_lev = compute_ridge_leverage(H)
        scores = 0.50 * p_tail + 0.35 * p_attn + 0.15 * p_lev
    elif method == "duo_pool5_015":
        p_lev = compute_ridge_leverage(H)
        raw = 0.50 * p_tail + 0.35 * p_attn + 0.15 * p_lev
        scores = F.avg_pool1d(raw.unsqueeze(1), kernel_size=5, stride=1, padding=2).squeeze(1)
    elif method == "duo_w1_035":
        p_lev = compute_ridge_leverage(H)
        scores = 0.35 * p_tail + 0.30 * p_attn + 0.35 * p_lev
    elif method == "duo_pool5_035":
        p_lev = compute_ridge_leverage(H)
        raw = 0.35 * p_tail + 0.30 * p_attn + 0.35 * p_lev
        scores = F.avg_pool1d(raw.unsqueeze(1), kernel_size=5, stride=1, padding=2).squeeze(1)
    else:
        raise ValueError(f"Unknown anchor selection method: {method}")

    idx = torch.topk(scores, k=n_anchors, dim=-1, largest=True, sorted=False).indices
    idx, _ = torch.sort(idx, dim=-1)
    return idx


def gather_anchors(H: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Gather un-averaged vectors H[b, idx[b]] -> (B, K, D)."""
    D = H.shape[-1]
    return torch.gather(H, dim=1, index=idx.unsqueeze(-1).expand(-1, -1, D))


def mean_pool_chunks(H: torch.Tensor, n_slots: int) -> torch.Tensor:
    """Uniformly average-pool H (B, L, D) into n_slots contiguous bins."""
    return F.adaptive_avg_pool1d(H.transpose(1, 2), output_size=n_slots).transpose(1, 2).contiguous()


def hybrid_mp_lev_chunks(
    H: torch.Tensor,
    H_score: torch.Tensor,
    n_slots: int,
    lev_frac: float = 0.40,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Dual-Regime CLM compression at strictly matched total budget `n_slots`:
    - (1 - lev_frac) slots: coarse contiguous MeanPool blocks (100% positional gist coverage)
    - lev_frac slots: un-averaged sharp anchors via AvgPool1D(w=5)(Ridge-Leverage) (rare entities/needles)
    """
    n_lev = max(4, int(round(n_slots * lev_frac)))
    n_mp = max(4, n_slots - n_lev)
    mp_part = mean_pool_chunks(H, n_mp)
    dummy = torch.ones(H.shape[:2], device=H.device, dtype=torch.float32)
    lev_idx = select_anchor_indices(H_score.detach(), dummy, dummy, n_lev, "pure_lev_pool5")
    lev_part = gather_anchors(H, lev_idx)
    return torch.cat([mp_part, lev_part], dim=1), lev_idx


# ============================================================================
# 3. Block A: Zero-Training CLM Compression & Needle Retrieval Benchmark
# ============================================================================

def _build_needle_strings(n_per_lang: int) -> Dict[str, List[Tuple[str, str]]]:
    """Generate unique realistic multi-token needles (full_sentence, short_query) per language."""
    en_names = ["Kestrel", "Valkyrie", "Helios", "Obsidian", "Zephyr", "Boreal", "Cobalt", "Aegis"]
    ru_names = ["Вега", "Альтаир", "Кобальт", "Корсар", "Мистраль", "Гранит", "Сириус", "Орион"]
    cs_flags = ["retry-budget", "cache-shard", "quorum-ttl", "lease-epoch", "anchor-rank", "lse-margin", "pipe-depth", "sync-stride"]

    out: Dict[str, List[Tuple[str, str]]] = {"en": [], "ru": [], "cs": []}
    for i in range(n_per_lang):
        code_en = f"ZX-{14200 + i * 317}"
        proj_en = f"{en_names[i % len(en_names)]}-{11 + (i % 89)}"
        out["en"].append(
            (f" Reference key {code_en} is bound to module {proj_en}. ", f"{code_en} {proj_en}")
        )
        code_ru = f"КБ-{23100 + i * 283}"
        proj_ru = f"{ru_names[i % len(ru_names)]}-{13 + (i % 83)}"
        out["ru"].append(
            (f" Код доступа {code_ru} назначен узлу {proj_ru}. ", f"{code_ru} {proj_ru}")
        )
        flag_cs = f"--{cs_flags[i % len(cs_flags)]}={4100 + i * 197}"
        host_cs = f"svc-{17 + (i % 79)}.internal"
        out["cs"].append(
            (f" # config: {flag_cs} --host={host_cs}\n", f"{flag_cs} {host_cs}")
        )
    return out


@torch.no_grad()
def run_block_a(
    model: PlanDVariantBModel,
    tok: Tokenizer,
    val_batches: Dict[str, torch.Tensor],
    device: torch.device,
    use_amp: bool,
    n_per_lang: int = 64,
    compress_ratio: int = 5,
) -> Dict[str, Any]:
    print("\n" + "=" * 76, flush=True)
    print("BLOCK A: Zero-Training CLM Compression & Needle Retrieval (5x budget)", flush=True)
    print("=" * 76, flush=True)
    t0 = time.perf_counter()
    model.eval()

    rng = np.random.default_rng(12345)
    needles = _build_needle_strings(n_per_lang)

    docs_list: List[torch.Tensor] = []
    needle_spans: List[Tuple[int, int]] = []
    needle_queries: List[List[int]] = []
    natural_spans: List[Tuple[int, int]] = []
    natural_queries: List[List[int]] = []
    doc_langs: List[str] = []

    L = val_batches["en"].shape[1]
    n_anchors = max(8, L // compress_ratio)  # 256 // 5 = 51 (~5.02x)

    for lang in ("en", "ru", "cs"):
        base_seqs = val_batches[lang][:n_per_lang].numpy()
        for i in range(n_per_lang):
            seq = base_seqs[i].copy()
            full_str, q_str = needles[lang][i]
            n_ids = tok.encode(full_str).ids
            q_ids = tok.encode(q_str).ids
            # Inject needle into middle region [32, L - 48 - len(n_ids)] (outside sink/tail)
            max_pos = max(33, L - 48 - len(n_ids))
            pos = int(rng.integers(32, max_pos))
            seq[pos : pos + len(n_ids)] = np.asarray(n_ids, dtype=np.int64)

            # Pick a natural 8-token span away from needle for natural retrieval test
            nat_pos = 16 if pos > 64 else (L - 36)
            nat_ids = seq[nat_pos : nat_pos + 8].tolist()

            docs_list.append(torch.from_numpy(seq))
            needle_spans.append((pos, pos + len(n_ids)))
            needle_queries.append(q_ids)
            natural_spans.append((nat_pos, nat_pos + 8))
            natural_queries.append(nat_ids)
            doc_langs.append(lang)

    docs_t = torch.stack(docs_list, dim=0)  # (N, L)
    N = docs_t.shape[0]
    print(f"[Block A] N_docs={N} (EN/RU/CS x {n_per_lang}), L={L}, n_anchors={n_anchors} ({L/n_anchors:.2f}x)", flush=True)

    # Encode all docs through frozen Core and extract hidden states + attention salience
    all_core = []
    all_lm = []
    all_s_attn = []
    all_s_tail = []
    bs = 16
    for s in range(0, N, bs):
        b = docs_t[s : s + bs].to(device)
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
            x_clean = model._encode_tokens_to_core(b)
            core_out, s_attn, s_tail = run_core_with_salience_signals(model, x_clean, last_k_layers=3)
            lm_h = F.normalize(model.core_to_lm(core_out).float(), dim=-1)
        all_core.append(core_out.float().cpu())
        all_lm.append(lm_h.float().cpu())
        all_s_attn.append(s_attn.float().cpu())
        all_s_tail.append(s_tail.float().cpu())

    H_core = torch.cat(all_core, dim=0).to(device)   # (N, L, d_core)
    H_lm = torch.cat(all_lm, dim=0).to(device)       # (N, L, d_ar), unit-norm
    S_attn = torch.cat(all_s_attn, dim=0).to(device) # (N, L)
    S_tail = torch.cat(all_s_tail, dim=0).to(device) # (N, L)

    # Encode needle & natural queries (padded batch through Core -> unit-norm lm_h)
    def encode_queries(q_lists: List[List[int]]) -> Tuple[torch.Tensor, torch.Tensor]:
        max_q = max(len(q) for q in q_lists)
        q_pad = torch.zeros((N, max_q), dtype=torch.long)
        q_mask = torch.zeros((N, max_q), dtype=torch.bool)
        for idx_q, q in enumerate(q_lists):
            q_pad[idx_q, : len(q)] = torch.tensor(q, dtype=torch.long)
            q_mask[idx_q, : len(q)] = True
        q_vecs = []
        for s in range(0, N, 32):
            qb = q_pad[s : s + 32].to(device)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
                xc = model._encode_tokens_to_core(qb)
                co = model._run_core(xc, prev_draft=None)
                qh = F.normalize(model.core_to_lm(co).float(), dim=-1)
            q_vecs.append(qh.float())
        return torch.cat(q_vecs, dim=0), q_mask.to(device)

    Q_needle, Q_needle_mask = encode_queries(needle_queries)
    Q_nat, Q_nat_mask = encode_queries(natural_queries)

    # Helper: MaxSim retrieval R@1 / R@5 across all N=192 documents
    def eval_maxsim_retrieval(
        doc_bank: torch.Tensor,  # (N, K, D) unit-norm
        Q: torch.Tensor,         # (N, Lq, D) unit-norm
        Q_mask: torch.Tensor,    # (N, Lq) bool
        is_subspace: bool = False,
    ) -> Dict[str, float]:
        # Score matrix S[i, j] = similarity of query i against doc j
        scores = torch.empty((N, N), device=device, dtype=torch.float32)
        q_len = Q_mask.float().sum(dim=-1).clamp_min(1.0)
        for i in range(N):
            qi = Q[i : i + 1]  # (1, Lq, D)
            # (N, Lq, K) = einsum("qld,nkd->nlk")
            sim = torch.einsum("qld,nkd->nlk", qi, doc_bank)
            if is_subspace:
                # Grassmann projection energy per query token: sum_k <q, u_k>^2
                tok_score = sim.pow(2).sum(dim=-1)  # (N, Lq)
            else:
                tok_score = sim.max(dim=-1).values  # (N, Lq)
            masked = tok_score * Q_mask[i].float().unsqueeze(0)
            scores[i] = masked.sum(dim=-1) / q_len[i]

        ranks = (scores > scores.diag().unsqueeze(1)).sum(dim=1)  # 0-indexed rank
        r1 = float((ranks < 1).float().mean().item())
        r5 = float((ranks < 5).float().mean().item())
        mrr = float((1.0 / (ranks.float() + 1.0)).mean().item())
        return {"r1": round(r1 * 100, 2), "r5": round(r5 * 100, 2), "mrr": round(mrr * 100, 2)}

    # Helper: Smoothness vs Sharp Recall Cosine (Theorem 3.1 diagnostic)
    # Diffuse target: mean of all doc vectors; Sharp target: exact needle token vectors
    def eval_smoothness_vs_sharp(doc_bank: torch.Tensor, is_subspace: bool = False) -> Dict[str, float]:
        # Diffuse: cosine of mean(doc_bank) vs mean(H_lm)
        true_mean = F.normalize(H_lm.mean(dim=1), dim=-1)  # (N, D)
        if is_subspace:
            # Best rank-8 projection of true_mean onto subspace V_j
            proj = torch.einsum("nd,nkd->nk", true_mean, doc_bank)
            recon_mean = F.normalize(torch.einsum("nk,nkd->nd", proj, doc_bank), dim=-1)
            diffuse_cos = float((true_mean * recon_mean).sum(dim=-1).mean().item())
        else:
            approx_mean = F.normalize(doc_bank.mean(dim=1), dim=-1)
            diffuse_cos = float((true_mean * approx_mean).sum(dim=-1).mean().item())

        # Sharp: for each needle token vector v_t, best cosine approximation in doc_bank
        sharp_vals = []
        for i in range(N):
            st, en = needle_spans[i]
            ntoks = H_lm[i, st:en]  # (m, D)
            if is_subspace:
                # Projection cosine = ||V_i v_t||_2
                c = torch.matmul(ntoks, doc_bank[i].T).pow(2).sum(dim=-1).clamp(0, 1).sqrt()
            else:
                c = torch.matmul(ntoks, doc_bank[i].T).max(dim=-1).values
            sharp_vals.append(float(c.mean().item()))
        return {
            "diffuse_cos": round(diffuse_cos, 4),
            "sharp_needle_cos": round(float(np.mean(sharp_vals)), 4),
        }

    # Precompute Gr(8) orthonormal basis per doc via SVD on H_lm
    U_s, S_s, Vh_s = torch.linalg.svd(H_lm, full_matrices=False)  # Vh_s: (N, L, D)
    gr8_basis = Vh_s[:, :8, :].contiguous()  # (N, 8, D) orthonormal rows

    results: Dict[str, Any] = {}

    # 1) Full 1x Oracle
    r_full_n = eval_maxsim_retrieval(H_lm, Q_needle, Q_needle_mask)
    r_full_nat = eval_maxsim_retrieval(H_lm, Q_nat, Q_nat_mask)
    ss_full = eval_smoothness_vs_sharp(H_lm)
    results["Full_1x (256)"] = {
        "slots": L, "needle_tok_rec": 100.0, "needle_span80_rec": 100.0, "needle_span100_rec": 100.0,
        "rare_tok_rec": 100.0, "needle_ret": r_full_n, "nat_ret": r_full_nat, **ss_full,
    }

    # 2) Gr(8) SVD Subspace (8 axes — Theorem 3.1 check)
    r_gr8_n = eval_maxsim_retrieval(gr8_basis, Q_needle, Q_needle_mask, is_subspace=True)
    r_gr8_nat = eval_maxsim_retrieval(gr8_basis, Q_nat, Q_nat_mask, is_subspace=True)
    ss_gr8 = eval_smoothness_vs_sharp(gr8_basis, is_subspace=True)
    results["Gr8_SVD (8 axes)"] = {
        "slots": 8, "needle_tok_rec": None, "needle_span80_rec": None, "needle_span100_rec": None,
        "rare_tok_rec": None, "needle_ret": r_gr8_n, "nat_ret": r_gr8_nat, **ss_gr8,
    }

    # 3) MeanPool 5x (51 averaged blocks — Proposition 3.2 averaging blur check)
    mp_bank = F.normalize(mean_pool_chunks(H_lm, n_anchors), dim=-1)
    r_mp_n = eval_maxsim_retrieval(mp_bank, Q_needle, Q_needle_mask)
    r_mp_nat = eval_maxsim_retrieval(mp_bank, Q_nat, Q_nat_mask)
    ss_mp = eval_smoothness_vs_sharp(mp_bank)
    results["MeanPool_5x (51)"] = {
        "slots": n_anchors, "needle_tok_rec": None, "needle_span80_rec": None, "needle_span100_rec": None,
        "rare_tok_rec": None, "needle_ret": r_mp_n, "nat_ret": r_mp_nat, **ss_mp,
    }

    # 3b) Hybrid Dual-Regime: 60% coarse MeanPool + 40% un-averaged PureLev_Pool5 anchors (= 51 slots)
    hyb_bank_raw, hyb_idx = hybrid_mp_lev_chunks(H_lm, H_core, n_anchors, lev_frac=0.40)
    hyb_bank = F.normalize(hyb_bank_raw, dim=-1)
    r_hyb_n = eval_maxsim_retrieval(hyb_bank, Q_needle, Q_needle_mask)
    r_hyb_nat = eval_maxsim_retrieval(hyb_bank, Q_nat, Q_nat_mask)
    ss_hyb = eval_smoothness_vs_sharp(hyb_bank)
    hyb_idx_cpu = hyb_idx.cpu().numpy()
    hyb_tok_recs, hyb_sp80, hyb_sp100 = [], [], []
    for i in range(N):
        sel_set = set(hyb_idx_cpu[i].tolist())
        st, en = needle_spans[i]
        hits = sum(1 for p in range(st, en) if p in sel_set)
        rec = hits / float(en - st)
        hyb_tok_recs.append(rec)
        hyb_sp80.append(1.0 if rec >= 0.80 else 0.0)
        hyb_sp100.append(1.0 if hits == (en - st) else 0.0)
    results["Hybrid_MP+Lev5 (51)"] = {
        "slots": n_anchors,
        "needle_tok_rec": round(float(np.mean(hyb_tok_recs)) * 100, 2),
        "needle_span80_rec": round(float(np.mean(hyb_sp80)) * 100, 2),
        "needle_span100_rec": round(float(np.mean(hyb_sp100)) * 100, 2),
        "rare_tok_rec": None,
        "needle_ret": r_hyb_n,
        "nat_ret": r_hyb_nat,
        **ss_hyb,
    }

    # 4) Token/Anchor Selection methods (all strictly 51 un-averaged anchors)
    anchor_methods = [
        ("Random_5x", "random"),
        ("AttnOnly_w1", "attn_only_w1"),
        ("AttnOnly_Pool5", "attn_only_pool5"),
        ("PureLev_w1", "pure_lev_w1"),
        ("PureLev_Pool5", "pure_lev_pool5"),
        ("Duo_w1_015", "duo_w1_015"),
        ("Duo_Pool5_015", "duo_pool5_015"),
        ("Duo_w1_035", "duo_w1_035"),
        ("Duo_Pool5_035", "duo_pool5_035"),
    ]
    rare_mask_all = (docs_t >= 10000)  # (N, L) CPU bool

    for label, m_name in anchor_methods:
        idx = select_anchor_indices(H_core, S_attn, S_tail, n_anchors=n_anchors, method=m_name)
        bank = gather_anchors(H_lm, idx)
        idx_cpu = idx.cpu().numpy()

        tok_recs, span80_hits, span100_hits, rare_recs = [], [], [], []
        for i in range(N):
            sel_set = set(idx_cpu[i].tolist())
            st, en = needle_spans[i]
            n_len = en - st
            hits = sum(1 for p in range(st, en) if p in sel_set)
            rec = hits / float(n_len)
            tok_recs.append(rec)
            span80_hits.append(1.0 if rec >= 0.80 else 0.0)
            span100_hits.append(1.0 if hits == n_len else 0.0)

            r_pos = torch.nonzero(rare_mask_all[i], as_tuple=False).squeeze(-1).tolist()
            if r_pos:
                rare_recs.append(sum(1 for p in r_pos if p in sel_set) / float(len(r_pos)))

        r_n = eval_maxsim_retrieval(bank, Q_needle, Q_needle_mask)
        r_nat = eval_maxsim_retrieval(bank, Q_nat, Q_nat_mask)
        ss = eval_smoothness_vs_sharp(bank)
        results[label] = {
            "slots": n_anchors,
            "needle_tok_rec": round(float(np.mean(tok_recs)) * 100, 2),
            "needle_span80_rec": round(float(np.mean(span80_hits)) * 100, 2),
            "needle_span100_rec": round(float(np.mean(span100_hits)) * 100, 2),
            "rare_tok_rec": round(float(np.mean(rare_recs)) * 100, 2),
            "needle_ret": r_n,
            "nat_ret": r_nat,
            **ss,
        }

    print(
        f"\n{'Method':20s} | {'NdlTok':>6s} | {'Spn80':>6s} | {'Spn100':>6s} | {'Rare':>6s} | "
        f"{'NdlR@1':>6s} | {'NdlR@5':>6s} | {'NatR@1':>6s} | {'DiffCos':>7s} | {'ShrpCos':>7s}",
        flush=True,
    )
    print("-" * 104, flush=True)
    for name, r in results.items():
        nt = f"{r['needle_tok_rec']:5.1f}%" if r["needle_tok_rec"] is not None else "   —  "
        s8 = f"{r['needle_span80_rec']:5.1f}%" if r["needle_span80_rec"] is not None else "   —  "
        s1 = f"{r['needle_span100_rec']:5.1f}%" if r["needle_span100_rec"] is not None else "   —  "
        rr = f"{r['rare_tok_rec']:5.1f}%" if r["rare_tok_rec"] is not None else "   —  "
        print(
            f"{name:20s} | {nt} | {s8} | {s1} | {rr} | "
            f"{r['needle_ret']['r1']:5.1f}% | {r['needle_ret']['r5']:5.1f}% | "
            f"{r['nat_ret']['r1']:5.1f}% | {r['diffuse_cos']:7.4f} | {r['sharp_needle_cos']:7.4f}",
            flush=True,
        )
    print(f"[Block A] Finished in {time.perf_counter() - t0:.1f}s", flush=True)
    return {"elapsed_s": round(time.perf_counter() - t0, 1), "n_docs": N, "L": L, "n_anchors": n_anchors, "methods": results}


# ============================================================================
# 4. Block B1 & B2 Adapters (Standard Concat CA vs Partitioned LSE-Monoid Top-k)
# ============================================================================

class CrossAttnDraftAdapter(nn.Module):
    """Standard Cross-Attention bridge with single-zero gate init (ADR 175) & optional null sink."""

    def __init__(self, d_core: int, d_ar: int, n_heads: int = 8, use_null_sink: bool = False):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_ar // n_heads
        self.norm_q = nn.LayerNorm(d_ar)
        self.norm_kv = nn.LayerNorm(d_core)
        self.q_proj = nn.Linear(d_ar, d_ar, bias=False)
        self.kv_proj = nn.Linear(d_core, 2 * d_ar, bias=False)
        self.o_proj = nn.Linear(d_ar, d_ar, bias=False)
        nn.init.normal_(self.o_proj.weight, mean=0.0, std=0.02)
        self.gate = nn.Parameter(torch.zeros(1))
        self.use_null_sink = use_null_sink
        if use_null_sink:
            self.null_k = nn.Parameter(torch.randn(1, n_heads, 1, self.head_dim) * 0.02)
            self.null_bias = nn.Parameter(torch.zeros(1, n_heads, 1, 1))

    def forward(self, ar_h: torch.Tensor, core_kv: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        B, T, D = ar_h.shape
        L = core_kv.shape[1]
        q = self.q_proj(self.norm_q(ar_h)).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        kv = self.kv_proj(self.norm_kv(core_kv)).view(B, L, 2, self.n_heads, self.head_dim)
        k, v = kv.unbind(dim=2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        stats: Dict[str, float] = {}
        if not self.use_null_sink:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        else:
            # Explicit attention with null-sink (zero value) so Concat-CA has a fair off-context escape hatch
            scale = 1.0 / math.sqrt(self.head_dim)
            logits = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale  # (B, H, T, L)
            null_logit = (torch.matmul(q.float(), self.null_k.float().transpose(-2, -1)) * scale) + self.null_bias.float()
            all_logits = torch.cat([null_logit, logits], dim=-1)  # (B, H, T, 1 + L)
            probs = torch.softmax(all_logits, dim=-1)
            stats["null_mass"] = float(probs[..., 0].mean().item())
            y = torch.matmul(probs[..., 1:].to(v.dtype), v)

        y = y.transpose(1, 2).contiguous().view(B, T, D)
        return self.gate * self.o_proj(y), stats


class PartitionedLSEMonoidAdapter(nn.Module):
    """Duo-NTK Partitioned LSE-Monoid Cross-Attention with Top-k Chunk Routing & Null-Live Gate.

    Each mounted CLM chunk c in {1..C} produces exact (O_c, LSE_c) independently.
    A learned live/null anchor supplies (O_null=0, LSE_null) for automatic off-context
    suppression when LSE_null >> max_c LSE_c. At routing budget k < C, only the Top-k
    chunks per (query, head) are fused via the exact associative LSE monoid (Eq. 4-5).
    """

    def __init__(self, d_core: int, d_ar: int, n_heads: int = 8):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_ar // n_heads
        self.norm_q = nn.LayerNorm(d_ar)
        self.norm_kv = nn.LayerNorm(d_core)
        self.q_proj = nn.Linear(d_ar, d_ar, bias=False)
        self.kv_proj = nn.Linear(d_core, 2 * d_ar, bias=False)
        self.o_proj = nn.Linear(d_ar, d_ar, bias=False)
        nn.init.normal_(self.o_proj.weight, mean=0.0, std=0.02)
        self.gate = nn.Parameter(torch.zeros(1))
        self.null_k = nn.Parameter(torch.randn(1, n_heads, 1, self.head_dim) * 0.02)
        self.null_bias = nn.Parameter(torch.zeros(1, n_heads, 1, 1))

    def forward_chunks(
        self,
        ar_h: torch.Tensor,          # (B, T, D)
        chunks_kv: torch.Tensor,     # (B, C, A, d_core)
        top_k: int = 2,
        true_chunk_idx: Optional[torch.Tensor] = None,  # (B,) int64 for routing diagnostics
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        B, T, D = ar_h.shape
        _, C, A, _ = chunks_kv.shape
        H, hd = self.n_heads, self.head_dim
        scale = 1.0 / math.sqrt(hd)

        q = self.q_proj(self.norm_q(ar_h)).view(B, T, H, hd).transpose(1, 2)  # (B, H, T, hd)
        kv = self.kv_proj(self.norm_kv(chunks_kv)).view(B, C, A, 2, H, hd)
        k, v = kv.unbind(dim=3)  # each (B, C, A, H, hd)
        k = k.permute(0, 3, 1, 2, 4).contiguous()  # (B, H, C, A, hd)
        v = v.permute(0, 3, 1, 2, 4).contiguous()

        # Per-chunk exact (O_c, LSE_c) in fp32 for numeric stability
        # logits: (B, H, C, T, A)
        logits = torch.einsum("bhtd,bhcad->bhcta", q.float(), k.float()) * scale
        lse_c = torch.logsumexp(logits, dim=-1)  # (B, H, C, T)
        probs_c = torch.softmax(logits, dim=-1)  # (B, H, C, T, A)
        o_c = torch.einsum("bhcta,bhcad->bhctd", probs_c, v.float())  # (B, H, C, T, hd)

        # Transpose chunk dim to last for top-k routing: lse_c -> (B, H, T, C)
        lse_htc = lse_c.permute(0, 1, 3, 2).contiguous()
        o_htcd = o_c.permute(0, 1, 3, 2, 4).contiguous()  # (B, H, T, C, hd)

        k_eff = min(top_k, C)
        top_vals, top_idx = torch.topk(lse_htc, k=k_eff, dim=-1, largest=True, sorted=False)  # (B, H, T, k)
        o_sel = torch.gather(o_htcd, dim=3, index=top_idx.unsqueeze(-1).expand(-1, -1, -1, -1, hd))

        # Exact partitioned LSE monoid fusion with null/live slot (O_null = 0)
        lse_null = (torch.matmul(q.float(), self.null_k.float().transpose(-2, -1)) * scale) + self.null_bias.float()
        all_lse = torch.cat([lse_null, top_vals], dim=-1)  # (B, H, T, 1 + k)
        w = torch.softmax(all_lse, dim=-1)  # (B, H, T, 1 + k)
        w_chunks = w[..., 1:]  # (B, H, T, k)
        y = (w_chunks.unsqueeze(-1) * o_sel).sum(dim=3).to(ar_h.dtype)  # (B, H, T, hd)
        y = y.transpose(1, 2).contiguous().view(B, T, D)

        stats: Dict[str, float] = {"null_mass": float(w[..., 0].mean().item())}
        if true_chunk_idx is not None:
            # Fraction of (batch, head, answer-query) where true_chunk_idx is in top-k
            t_exp = true_chunk_idx.view(B, 1, 1, 1).expand(-1, H, T, k_eff)
            hit = (top_idx == t_exp).any(dim=-1).float().mean().item()
            # Also chunk-level majority hit across heads & queries
            mean_lse = lse_htc.mean(dim=(1, 2))  # (B, C)
            top_doc = torch.topk(mean_lse, k=k_eff, dim=-1).indices
            doc_hit = (top_doc == true_chunk_idx.unsqueeze(1)).any(dim=-1).float().mean().item()
            stats["route_tok_hit"] = float(hit)
            stats["route_doc_hit"] = float(doc_hit)

        return self.gate * self.o_proj(y), stats


# ============================================================================
# 5. Block B1: 5x Prompt Compression across Core -> AR Bridge
# ============================================================================

def _build_mask_slice(T: int, split: int, device: torch.device, mode: str) -> torch.Tensor:
    pos_y = torch.arange(1, T, device=device)
    if mode == "full":
        return pos_y >= split
    if mode == "early":
        return (pos_y >= split) & (pos_y < min(T, split + 16))
    raise ValueError(mode)


def _compress_prompt_kv(
    prompt_h: torch.Tensor,
    s_attn_p: torch.Tensor,
    s_tail_p: torch.Tensor,
    mode: str,
    compress_ratio: int = 5,
) -> torch.Tensor:
    L_p = prompt_h.shape[1]
    n_slots = max(8, L_p // compress_ratio)
    if mode == "full_1x":
        return prompt_h
    if mode == "meanpool_5x":
        return mean_pool_chunks(prompt_h, n_slots)
    if mode == "attn_5x":
        idx = select_anchor_indices(prompt_h.detach(), s_attn_p, s_tail_p, n_slots, "attn_only_w1")
        return gather_anchors(prompt_h, idx)
    if mode == "pure_lev_pool5_5x":
        idx = select_anchor_indices(prompt_h.detach(), s_attn_p, s_tail_p, n_slots, "pure_lev_pool5")
        return gather_anchors(prompt_h, idx)
    if mode == "hybrid_mp_lev_5x":
        hyb, _ = hybrid_mp_lev_chunks(prompt_h, prompt_h, n_slots, lev_frac=0.40)
        return hyb
    if mode == "duo_clm_5x":
        idx = select_anchor_indices(prompt_h.detach(), s_attn_p, s_tail_p, n_slots, "duo_pool5_035")
        return gather_anchors(prompt_h, idx)
    raise ValueError(f"Unknown B1 compression mode: {mode}")


def forward_b1(
    model: PlanDVariantBModel,
    comp_mode: str,
    batch: torch.Tensor,
    split: int,
    adapter: CrossAttnDraftAdapter,
    asym_mask_vec: nn.Parameter,
    aux_diff_w: float = 0.20,
    cond_mode: str = "true",
    target_mode: str = "full",
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    B, T = batch.shape
    device = batch.device
    x_ar = batch[:, :-1]
    y_ar = batch[:, 1:]

    ans_mask = _build_mask_slice(T, split, device, "full").unsqueeze(0).expand(B, -1)
    eval_mask = _build_mask_slice(T, split, device, target_mode).unsqueeze(0).expand(B, -1)
    y_targets = torch.where(eval_mask, y_ar, torch.full_like(y_ar, -100))

    # Encode prompt ONLY in Core (clean prompt chunk — true CLM card scenario!)
    x_prompt = model._encode_tokens_to_core(batch[:, :split])
    if comp_mode in ("attn_5x", "duo_clm_5x"):
        prompt_out, s_attn_p, s_tail_p = run_core_with_salience_signals(model, x_prompt, last_k_layers=3)
    else:
        prompt_out = model._run_core(x_prompt, prev_draft=None)
        s_attn_p = torch.ones((B, split), device=device)
        s_tail_p = s_attn_p

    # Aux diffusion loss on prompt/answer masked core to keep Core grounded
    core_mask = (torch.arange(T, device=device).unsqueeze(0) >= split).expand(B, -1)
    x_clean = model._encode_tokens_to_core(batch)
    x_masked = torch.where(core_mask.unsqueeze(-1), model.mask_vec.to(x_clean.dtype), x_clean)
    core_full = model._run_core(x_masked, prev_draft=None)
    diff_targets = torch.where(core_mask, batch, torch.full_like(batch, -100))
    diff_h = F.normalize(model.core_to_lm(core_full).float(), dim=-1).to(core_full.dtype)
    loss_diff, _ = model.lm_head.forward_loss(diff_h, diff_targets)

    kv = _compress_prompt_kv(prompt_out, s_attn_p, s_tail_p, comp_mode, compress_ratio=5)
    if cond_mode == "swap":
        kv = torch.roll(kv, shifts=1, dims=0)

    # AR sees NO raw prompt tokens
    ar_h = model.tok_emb(x_ar)
    p_hide = (torch.arange(T - 1, device=device) < split).view(1, T - 1, 1)
    ar_h = torch.where(p_hide, asym_mask_vec.to(ar_h.dtype), ar_h)

    rope = (model.ar_rope_cos, model.ar_rope_sin)
    mid = len(model.ar_blocks) // 2
    for idx, blk in enumerate(model.ar_blocks):
        ar_h = blk(ar_h, is_causal=True, rope=rope)
        if idx == mid - 1 and cond_mode != "zero":
            delta, _ = adapter(ar_h, kv)
            ar_h = ar_h + torch.where(ans_mask.unsqueeze(-1), delta, torch.zeros_like(delta))

    ar_h = F.normalize(model.ar_norm(ar_h).float(), dim=-1).to(ar_h.dtype)
    loss_ar, _ = model.lm_head.forward_loss(ar_h, y_targets)
    total = loss_ar + aux_diff_w * loss_diff
    return total, {"loss_ar": loss_ar.detach(), "loss_diff": loss_diff.detach()}


@torch.no_grad()
def eval_b1(
    model: PlanDVariantBModel,
    comp_mode: str,
    adapter: CrossAttnDraftAdapter,
    asym_mask_vec: nn.Parameter,
    val_batches: Dict[str, torch.Tensor],
    device: torch.device,
    split: int,
    use_amp: bool,
    batch_size: int = 16,
) -> Dict[str, float]:
    was_train = model.training
    model.eval()
    adapter.eval()
    sums = {"tf": 0.0, "zf": 0.0, "sf": 0.0, "te": 0.0, "ze": 0.0, "se": 0.0}
    tot = 0
    for _, tensor in val_batches.items():
        for s in range(0, tensor.shape[0], batch_size):
            b = tensor[s : s + batch_size].to(device)
            bsz = b.shape[0]
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
                _, st_tf = forward_b1(model, comp_mode, b, split, adapter, asym_mask_vec, cond_mode="true", target_mode="full")
                _, st_zf = forward_b1(model, comp_mode, b, split, adapter, asym_mask_vec, cond_mode="zero", target_mode="full")
                _, st_sf = forward_b1(model, comp_mode, b, split, adapter, asym_mask_vec, cond_mode="swap", target_mode="full")
                _, st_te = forward_b1(model, comp_mode, b, split, adapter, asym_mask_vec, cond_mode="true", target_mode="early")
                _, st_ze = forward_b1(model, comp_mode, b, split, adapter, asym_mask_vec, cond_mode="zero", target_mode="early")
                _, st_se = forward_b1(model, comp_mode, b, split, adapter, asym_mask_vec, cond_mode="swap", target_mode="early")
            sums["tf"] += float(st_tf["loss_ar"].item()) * bsz
            sums["zf"] += float(st_zf["loss_ar"].item()) * bsz
            sums["sf"] += float(st_sf["loss_ar"].item()) * bsz
            sums["te"] += float(st_te["loss_ar"].item()) * bsz
            sums["ze"] += float(st_ze["loss_ar"].item()) * bsz
            sums["se"] += float(st_se["loss_ar"].item()) * bsz
            tot += bsz
    if was_train:
        model.train()
        adapter.train()
    m = {k: v / tot for k, v in sums.items()}
    return {
        "ar_nll": round(m["tf"], 4),
        "zero_nll": round(m["zf"], 4),
        "swap_nll": round(m["sf"], 4),
        "abl_full": round(m["zf"] - m["tf"], 4),
        "abl_swap": round(m["sf"] - m["tf"], 4),
        "abl_early": round(m["ze"] - m["te"], 4),
        "swap_early": round(m["se"] - m["te"], 4),
        "gate": round(float(adapter.gate.item()), 4),
    }


def run_block_b1(
    base_state: Dict[str, torch.Tensor],
    cfg: VariantBConfig,
    partition: Dict[str, Any],
    s_bank_zca: torch.Tensor,
    train_stream: MultiLangStream,
    val_batches: Dict[str, torch.Tensor],
    device: torch.device,
    steps: int = 800,
    batch_size: int = 16,
    seq_len: int = 256,
    modes: Optional[List[str]] = None,
) -> Dict[str, Any]:
    print("\n" + "=" * 76, flush=True)
    print(f"BLOCK B1: 5x Prompt Compression across Core -> AR Bridge ({steps} steps/variant)", flush=True)
    print("=" * 76, flush=True)
    use_amp = device.type == "cuda"
    split = seq_len // 2
    if not modes:
        modes = ["full_1x", "meanpool_5x", "attn_5x", "pure_lev_pool5_5x", "hybrid_mp_lev_5x"]
    out: Dict[str, Any] = {}

    for mode in modes:
        torch.manual_seed(42)
        np.random.seed(42)
        model = PlanDVariantBModel(cfg=cfg, partition=partition, s_bank_zca=s_bank_zca).to(device)
        model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in base_state.items()}, strict=True)
        adapter = CrossAttnDraftAdapter(cfg.d_core, cfg.d_ar, n_heads=cfg.n_ar_heads, use_null_sink=False).to(device)
        asym_mask_vec = nn.Parameter(torch.randn(1, 1, cfg.d_ar, device=device) * 0.02)

        backbone_p = [p for n, p in model.named_parameters() if not n.startswith("assess_")]
        for n, p in model.named_parameters():
            if n.startswith("assess_"):
                p.requires_grad_(False)
        extra_p = list(adapter.parameters()) + [asym_mask_vec]
        opt = torch.optim.AdamW(
            [{"params": backbone_p, "lr": 3e-5, "weight_decay": 0.01}, {"params": extra_p, "lr": 4e-4, "weight_decay": 0.0}],
            betas=(0.9, 0.95),
        )
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        t0 = time.perf_counter()
        model.train()
        adapter.train()
        hist = []
        for step in range(1, steps + 1):
            prog = step / float(steps)
            lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
            opt.param_groups[0]["lr"] = 3e-5 * lr_mult
            opt.param_groups[1]["lr"] = 4e-4 * lr_mult

            b = train_stream.sample_batch(batch_size).to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
                loss, _ = forward_b1(model, mode, b, split, adapter, asym_mask_vec)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(backbone_p + extra_p, 1.0)
            scaler.step(opt)
            scaler.update()

            if step % (steps // 2) == 0 or step == steps:
                ev = eval_b1(model, mode, adapter, asym_mask_vec, val_batches, device, split, use_amp)
                ev["step"] = step
                ev["elapsed_s"] = round(time.perf_counter() - t0, 1)
                hist.append(ev)
                print(
                    f"  [B1:{mode:11s}] step={step:4d}/{steps} ({ev['elapsed_s']:5.1f}s) | "
                    f"ar={ev['ar_nll']:.4f} ablF={ev['abl_full']:+.4f} swpF={ev['abl_swap']:+.4f} | "
                    f"ablE={ev['abl_early']:+.4f} swpE={ev['swap_early']:+.4f} gate={ev['gate']:.4f}",
                    flush=True,
                )
        out[mode] = {"final": hist[-1], "history": hist, "elapsed_s": round(time.perf_counter() - t0, 1)}
        del model, adapter, opt
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if "full_1x" in out:
        full_swp = max(out["full_1x"]["final"]["abl_swap"], 1e-6)
        full_ear = max(out["full_1x"]["final"]["swap_early"], 1e-6)
        print("\n--- Block B1 Summary (% of Full 1x semantic bridge retained at 5x compression) ---", flush=True)
        for m in modes:
            f = out[m]["final"]
            print(
                f"  {m:18s} | ablF={f['abl_full']:+.4f} | swpF={f['abl_swap']:+.4f} ({100*f['abl_swap']/full_swp:5.1f}%) | "
                f"swpE={f['swap_early']:+.4f} ({100*f['swap_early']/full_ear:5.1f}%)",
                flush=True,
            )
    return out


# ============================================================================
# 6. Block B2: Multi-Doc Distractors (K=8 cards) & Off-Context Safety
# ============================================================================

def _build_multidoc_bank(
    cards: torch.Tensor,  # (B, A, d_core)
    num_cards: int,
    off_context: bool,
    rng: torch.Generator,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Assemble K=num_cards CLM cards per batch item from other items in the batch.

    - In-Context (`off_context=False`): 1 true card + (K-1) distinct distractor cards at random slots.
    - Off-Context (`off_context=True`): K distinct distractor cards (0 true cards!).
    """
    B, A, D = cards.shape
    device = cards.device
    assert B >= num_cards + 1, f"batch_size ({B}) must be >= num_cards + 1 ({num_cards + 1})"

    bank_idx = torch.empty((B, num_cards), dtype=torch.long)
    true_pos = torch.empty((B,), dtype=torch.long)
    for i in range(B):
        others = [j for j in range(B) if j != i]
        perm = torch.randperm(len(others), generator=rng).tolist()
        distractors = [others[p] for p in perm[:num_cards]]
        if off_context:
            bank_idx[i] = torch.tensor(distractors, dtype=torch.long)
        else:
            slot = int(torch.randint(0, num_cards, (1,), generator=rng).item())
            chosen = distractors[: num_cards - 1]
            chosen.insert(slot, i)
            bank_idx[i] = torch.tensor(chosen, dtype=torch.long)
            true_pos[i] = slot

    bank_idx = bank_idx.to(device)
    bank = cards[bank_idx]  # (B, K, A, D)
    return bank, (None if off_context else true_pos.to(device))


def forward_b2(
    model: PlanDVariantBModel,
    arch: str,  # "concat_ca" | "lse_monoid"
    batch: torch.Tensor,
    split: int,
    adapter: nn.Module,
    asym_mask_vec: nn.Parameter,
    num_cards: int = 8,
    top_k: int = 2,
    cond_mode: str = "in_context",  # "in_context" | "off_context" | "zero"
    target_mode: str = "full",
    rng_seed: int = 0,
    aux_diff_w: float = 0.15,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    B, T = batch.shape
    device = batch.device
    x_ar = batch[:, :-1]
    y_ar = batch[:, 1:]

    ans_mask = _build_mask_slice(T, split, device, "full").unsqueeze(0).expand(B, -1)
    eval_mask = _build_mask_slice(T, split, device, target_mode).unsqueeze(0).expand(B, -1)
    y_targets = torch.where(eval_mask, y_ar, torch.full_like(y_ar, -100))

    # Build 5x Dual-Regime (MeanPool + PureLev_Pool5) compressed cards from each sequence's prompt
    x_prompt = model._encode_tokens_to_core(batch[:, :split])
    prompt_out = model._run_core(x_prompt, prev_draft=None)
    dummy = torch.ones((B, split), device=device, dtype=torch.float32)
    cards = _compress_prompt_kv(prompt_out, dummy, dummy, "hybrid_mp_lev_5x", compress_ratio=5)  # (B, A, d_core)

    g = torch.Generator(device="cpu").manual_seed(rng_seed)
    bank, true_pos = _build_multidoc_bank(
        cards, num_cards=num_cards, off_context=(cond_mode == "off_context"), rng=g
    )

    ar_h = model.tok_emb(x_ar)
    p_hide = (torch.arange(T - 1, device=device) < split).view(1, T - 1, 1)
    ar_h = torch.where(p_hide, asym_mask_vec.to(ar_h.dtype), ar_h)

    rope = (model.ar_rope_cos, model.ar_rope_sin)
    mid = len(model.ar_blocks) // 2
    ad_stats: Dict[str, float] = {}
    for idx, blk in enumerate(model.ar_blocks):
        ar_h = blk(ar_h, is_causal=True, rope=rope)
        if idx == mid - 1 and cond_mode != "zero":
            if arch == "concat_ca":
                flat_kv = bank.reshape(B, num_cards * bank.shape[2], bank.shape[3])
                delta, ad_stats = adapter(ar_h, flat_kv)
            elif arch == "lse_monoid":
                delta, ad_stats = adapter.forward_chunks(ar_h, bank, top_k=top_k, true_chunk_idx=true_pos)
            else:
                raise ValueError(arch)
            ar_h = ar_h + torch.where(ans_mask.unsqueeze(-1), delta, torch.zeros_like(delta))

    ar_h = F.normalize(model.ar_norm(ar_h).float(), dim=-1).to(ar_h.dtype)
    loss_ar, _ = model.lm_head.forward_loss(ar_h, y_targets)

    # Keep Core stable via small aux diffusion loss on prompt->answer
    if aux_diff_w > 0.0 and model.training:
        core_mask = (torch.arange(T, device=device).unsqueeze(0) >= split).expand(B, -1)
        x_clean = model._encode_tokens_to_core(batch)
        x_masked = torch.where(core_mask.unsqueeze(-1), model.mask_vec.to(x_clean.dtype), x_clean)
        core_full = model._run_core(x_masked, prev_draft=None)
        diff_targets = torch.where(core_mask, batch, torch.full_like(batch, -100))
        diff_h = F.normalize(model.core_to_lm(core_full).float(), dim=-1).to(core_full.dtype)
        loss_diff, _ = model.lm_head.forward_loss(diff_h, diff_targets)
        total = loss_ar + aux_diff_w * loss_diff
    else:
        total = loss_ar

    ad_stats["loss_ar"] = float(loss_ar.detach().item())
    return total, ad_stats


@torch.no_grad()
def eval_b2(
    model: PlanDVariantBModel,
    arch: str,
    adapter: nn.Module,
    asym_mask_vec: nn.Parameter,
    val_batches: Dict[str, torch.Tensor],
    device: torch.device,
    split: int,
    use_amp: bool,
    num_cards: int = 8,
    top_k: int = 2,
    batch_size: int = 16,
) -> Dict[str, float]:
    was_train = model.training
    model.eval()
    adapter.eval()

    sums = {
        "in_full": 0.0, "off_full": 0.0, "zero_full": 0.0,
        "in_early": 0.0, "off_early": 0.0, "zero_early": 0.0,
        "in_null": 0.0, "off_null": 0.0, "route_tok": 0.0, "route_doc": 0.0,
    }
    tot = 0
    step_seed = 777
    for _, tensor in val_batches.items():
        for s in range(0, tensor.shape[0], batch_size):
            b = tensor[s : s + batch_size].to(device)
            bsz = b.shape[0]
            if bsz < num_cards + 1:
                continue
            step_seed += 1
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
                _, st_in = forward_b2(model, arch, b, split, adapter, asym_mask_vec, num_cards, top_k, "in_context", "full", step_seed, 0.0)
                _, st_off = forward_b2(model, arch, b, split, adapter, asym_mask_vec, num_cards, top_k, "off_context", "full", step_seed, 0.0)
                _, st_z = forward_b2(model, arch, b, split, adapter, asym_mask_vec, num_cards, top_k, "zero", "full", step_seed, 0.0)
                _, st_ine = forward_b2(model, arch, b, split, adapter, asym_mask_vec, num_cards, top_k, "in_context", "early", step_seed, 0.0)
                _, st_offe = forward_b2(model, arch, b, split, adapter, asym_mask_vec, num_cards, top_k, "off_context", "early", step_seed, 0.0)
                _, st_ze = forward_b2(model, arch, b, split, adapter, asym_mask_vec, num_cards, top_k, "zero", "early", step_seed, 0.0)
            sums["in_full"] += st_in["loss_ar"] * bsz
            sums["off_full"] += st_off["loss_ar"] * bsz
            sums["zero_full"] += st_z["loss_ar"] * bsz
            sums["in_early"] += st_ine["loss_ar"] * bsz
            sums["off_early"] += st_offe["loss_ar"] * bsz
            sums["zero_early"] += st_ze["loss_ar"] * bsz
            sums["in_null"] += st_in.get("null_mass", 0.0) * bsz
            sums["off_null"] += st_off.get("null_mass", 0.0) * bsz
            sums["route_tok"] += st_in.get("route_tok_hit", 0.0) * bsz
            sums["route_doc"] += st_in.get("route_doc_hit", 0.0) * bsz
            tot += bsz

    if was_train:
        model.train()
        adapter.train()

    m = {k: v / max(tot, 1) for k, v in sums.items()}
    return {
        "in_nll": round(m["in_full"], 4),
        "off_nll": round(m["off_full"], 4),
        "zero_nll": round(m["zero_full"], 4),
        "abl_in_vs_zero": round(m["zero_full"] - m["in_full"], 4),
        "abl_in_vs_off": round(m["off_full"] - m["in_full"], 4),
        "off_ctx_drift": round(m["off_full"] - m["zero_full"], 4),  # <= 0 or ~0 means ZERO derailment!
        "early_in_vs_off": round(m["off_early"] - m["in_early"], 4),
        "early_off_drift": round(m["off_early"] - m["zero_early"], 4),
        "in_null_mass": round(m["in_null"], 4),
        "off_null_mass": round(m["off_null"], 4),
        "route_tok_hit": round(m["route_tok"] * 100, 2),
        "route_doc_hit": round(m["route_doc"] * 100, 2),
        "gate": round(float(adapter.gate.item()), 4),
    }


def run_block_b2(
    base_state: Dict[str, torch.Tensor],
    cfg: VariantBConfig,
    partition: Dict[str, Any],
    s_bank_zca: torch.Tensor,
    train_stream: MultiLangStream,
    val_batches: Dict[str, torch.Tensor],
    device: torch.device,
    steps: int = 1000,
    batch_size: int = 16,
    seq_len: int = 256,
    num_cards: int = 8,
) -> Dict[str, Any]:
    print("\n" + "=" * 76, flush=True)
    print(f"BLOCK B2: Multi-Doc Distractors (K={num_cards} cards) & Off-Context Safety ({steps} steps)", flush=True)
    print("=" * 76, flush=True)
    use_amp = device.type == "cuda"
    split = seq_len // 2
    out: Dict[str, Any] = {}

    for arch in ("concat_ca", "lse_monoid"):
        torch.manual_seed(42)
        np.random.seed(42)
        model = PlanDVariantBModel(cfg=cfg, partition=partition, s_bank_zca=s_bank_zca).to(device)
        model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in base_state.items()}, strict=True)
        if arch == "concat_ca":
            adapter: nn.Module = CrossAttnDraftAdapter(cfg.d_core, cfg.d_ar, n_heads=cfg.n_ar_heads, use_null_sink=True).to(device)
        else:
            adapter = PartitionedLSEMonoidAdapter(cfg.d_core, cfg.d_ar, n_heads=cfg.n_ar_heads).to(device)
        asym_mask_vec = nn.Parameter(torch.randn(1, 1, cfg.d_ar, device=device) * 0.02)

        backbone_p = [p for n, p in model.named_parameters() if not n.startswith("assess_")]
        for n, p in model.named_parameters():
            if n.startswith("assess_"):
                p.requires_grad_(False)
        extra_p = list(adapter.parameters()) + [asym_mask_vec]
        opt = torch.optim.AdamW(
            [{"params": backbone_p, "lr": 3e-5, "weight_decay": 0.01}, {"params": extra_p, "lr": 4e-4, "weight_decay": 0.0}],
            betas=(0.9, 0.95),
        )
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        t0 = time.perf_counter()
        model.train()
        adapter.train()
        hist = []
        for step in range(1, steps + 1):
            prog = step / float(steps)
            lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
            opt.param_groups[0]["lr"] = 3e-5 * lr_mult
            opt.param_groups[1]["lr"] = 4e-4 * lr_mult

            b = train_stream.sample_batch(batch_size).to(device)
            # 75% in-context (1 true + 7 distractors), 25% off-context (0 true + 8 distractors)
            cond = "off_context" if (step % 4 == 0) else "in_context"
            # Curriculum for LSE routing: warm up all K=8 for first 25% steps, then Top-k=2
            train_k = num_cards if step <= (steps // 4) else 2

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
                loss, _ = forward_b2(
                    model, arch, b, split, adapter, asym_mask_vec,
                    num_cards=num_cards, top_k=train_k, cond_mode=cond, rng_seed=1000 + step,
                )
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(backbone_p + extra_p, 1.0)
            scaler.step(opt)
            scaler.update()

            if step % (steps // 2) == 0 or step == steps:
                ev = eval_b2(model, arch, adapter, asym_mask_vec, val_batches, device, split, use_amp, num_cards, top_k=2)
                ev["step"] = step
                ev["elapsed_s"] = round(time.perf_counter() - t0, 1)
                hist.append(ev)
                print(
                    f"  [B2:{arch:10s}] step={step:4d}/{steps} ({ev['elapsed_s']:5.1f}s) | "
                    f"in={ev['in_nll']:.4f} off={ev['off_nll']:.4f} zero={ev['zero_nll']:.4f} | "
                    f"in-vs-off={ev['abl_in_vs_off']:+.4f} early={ev['early_in_vs_off']:+.4f} | "
                    f"offDrift={ev['off_ctx_drift']:+.4f} null(in/off)={ev['in_null_mass']:.2f}/{ev['off_null_mass']:.2f} "
                    f"hit(tok/doc)={ev['route_tok_hit']:.1f}%/{ev['route_doc_hit']:.1f}%",
                    flush=True,
                )

        # Decode-time Top-k Pareto scan without retraining (for lse_monoid)
        pareto: Dict[str, Any] = {}
        if arch == "lse_monoid":
            for k_scan in (1, 2, 4, num_cards):
                pareto[f"k={k_scan}"] = eval_b2(
                    model, arch, adapter, asym_mask_vec, val_batches, device, split, use_amp, num_cards, top_k=k_scan
                )
            print("  [B2:lse_monoid] Decode-Time Top-k Routing Pareto (no retraining):", flush=True)
            for kk, pv in pareto.items():
                print(
                    f"    {kk:4s} | in={pv['in_nll']:.4f} in-vs-off={pv['abl_in_vs_off']:+.4f} "
                    f"early={pv['early_in_vs_off']:+.4f} offDrift={pv['off_ctx_drift']:+.4f} "
                    f"docHit={pv['route_doc_hit']:.1f}%",
                    flush=True,
                )

        out[arch] = {
            "final": hist[-1],
            "history": hist,
            "pareto": pareto,
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        del model, adapter, opt
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return out


# ============================================================================
# 7. Main
# ============================================================================

def main() -> None:
    p = argparse.ArgumentParser(description="PoC-D7: Duo-NTK practical validation for BEBLaDII CLM & Plan D")
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--stage0-dir", type=str, required=True)
    p.add_argument("--tokenizer", type=str, required=True)
    p.add_argument("--cache-dir", type=str, default="/content/pocd7_data")
    p.add_argument("--out-json", type=str, default="/content/exp_plan_d_poc7_results.json")
    p.add_argument("--b1-steps", type=int, default=800)
    p.add_argument("--b2-steps", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--blocks", type=str, default="A,B1,B2")
    p.add_argument("--b1-modes", type=str, default="full_1x,meanpool_5x,attn_5x,pure_lev_pool5_5x,hybrid_mp_lev_5x")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"[PoC-D7] device={device} blocks={args.blocks} b1_steps={args.b1_steps} b2_steps={args.b2_steps}", flush=True)

    meta = prepare_data(Path(args.tokenizer), Path(args.cache_dir))
    tok = Tokenizer.from_file(str(args.tokenizer))
    train_stream = MultiLangStream(meta, seq_len=args.seq_len, split="train", seed=42)
    val_batches = build_fixed_val_batches(meta, seq_len=args.seq_len, n_seqs_per_lang=64)

    stage0_dir = Path(args.stage0_dir)
    s0 = json.loads((stage0_dir / "stage0_manifest.json").read_text(encoding="utf-8"))
    cfg = VariantBConfig(**PRESET_CONFIGS["variant_b"].to_dict())
    cfg.vocab_size = int(s0["tokenizer"]["vocab_size"])
    cfg.zca_dim = int(s0["zca_shape"][1])
    partition = load_partition(stage0_dir / "outlier_c2f_partition.pt")
    s_bank_zca = torch.load(stage0_dir / "s_bank_zca.pt", map_location="cpu", weights_only=False)["s_bank"]

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    base_state = ck["model"]
    print(f"[PoC-D7] loaded base ckpt step={ck.get('global_step')} tokens={ck.get('tokens_seen')}", flush=True)

    run_blocks = {b.strip().upper() for b in args.blocks.split(",") if b.strip()}
    payload: Dict[str, Any] = {
        "config": vars(args),
        "base_step": ck.get("global_step"),
        "base_tokens": ck.get("tokens_seen"),
    }
    out_path = Path(args.out_json)

    def _save() -> None:
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if "A" in run_blocks:
        model_a = PlanDVariantBModel(cfg=cfg, partition=partition, s_bank_zca=s_bank_zca).to(device)
        model_a.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in base_state.items()}, strict=True)
        payload["block_a"] = run_block_a(model_a, tok, val_batches, device, use_amp)
        del model_a
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        _save()

    if "B1" in run_blocks:
        b1_modes = [m.strip() for m in args.b1_modes.split(",") if m.strip()]
        payload["block_b1"] = run_block_b1(
            base_state, cfg, partition, s_bank_zca, train_stream, val_batches,
            device, steps=args.b1_steps, batch_size=args.batch_size, seq_len=args.seq_len,
            modes=b1_modes,
        )
        _save()

    if "B2" in run_blocks:
        payload["block_b2"] = run_block_b2(
            base_state, cfg, partition, s_bank_zca, train_stream, val_batches,
            device, steps=args.b2_steps, batch_size=args.batch_size, seq_len=args.seq_len,
        )
        _save()

    print(f"\n[PoC-D7] ALL DONE. Saved results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
