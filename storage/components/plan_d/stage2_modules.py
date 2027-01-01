"""Plan D Variant B — Stage 2 Modules (Core->AR Bridge, Hybrid 5x CLM, LSE-Monoid, D3 CLM, Clarity).

Implements all verified invariants from ADR 175, ADR 176, ADR 177, ADR 178, PoC-D3 v6, PoC-D6c, PoC-D7, e2e v3:
  1. `hybrid_mp_lev_chunks` (ADR 176): 60% coarse MeanPool + 40% un-averaged AvgPool1D(w=5)(Ridge-Leverage)
     at 5x compression, computed in fp32 without causal `p_tail` or attention-map extraction.
  2. `PartitionedLSEMonoidAdapter` (ADR 175 & 176): single-zero gate init (`o_proj=normal(0, 0.02)`, `gate=0.0`),
     non-zero `asym_mask_vec=randn*0.02` (safe under fp16 RMSNorm), exact partitioned `(O_c, LSE_c)` top-k fusion
     with null/live anchor, plus explicit `CE(chunk_scores, true_idx)` routing & off-context supervision.
  3. `D3CLMSubspaceHead` (PoC-D3 v6 / e2e v3): 8 positive slots with Axis Cross-Attention over `core_out` and
     `s_bank_zca`, `a = a_raw / a_raw.max()`, `L_orth` strictly with `a.detach()`, dedicated `NOT` slot + `g_not`,
     and randomized `k_pos in {1..4}` across all logic branches (AND/OR/NOT/COMBO).
  4. `ClarityHead` (e2e v1-v3): missing-fact trigger on `[assessor_a_mean, clm_top1_sim, clm_margin, clm_ent]`.
  5. `PlanDStage2Model`: wraps frozen-schema Stage 1 `PlanDVariantBModel` (`strict=True` load from Stage 1 ckpt)
     with all Stage 2 adapters and differentiated LR parameter groups (ADR 178).
"""
from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model_variant_b import PlanDVariantBModel, VariantBConfig


# ============================================================================
# 0. Stage 2 Config
# ============================================================================

@dataclass
class Stage2Config:
    # Core -> AR Bridge & Hybrid 5x Compression
    compress_ratio: int = 5
    lev_frac: float = 0.40
    prompt_split_frac: float = 0.50       # split = int(seq_len * prompt_split_frac)
    p_hide_prompt: float = 0.85           # probability AR prompt tokens are replaced by asym_mask_vec
    p_plan_only_kv: float = 0.35          # anti-shortcut D4b branch: KV from core_out[:, split:]
    p_off_context: float = 0.15           # off-context episodes (0 relevant + C distractors)
    lse_top_k: int = 2                    # top-k chunks fused in PartitionedLSEMonoidAdapter
    # D3 CLM Logic Head (AND / OR / NOT / COMBO)
    d3_num_axes: int = 8
    d3_d_axis: int = 192
    d3_seq_len: int = 16
    d3_batch_size: int = 16
    # Loss weights
    w_bridge_ar: float = 1.0
    w_aux_diff: float = 0.25              # ADR 175: keep Core grounded while unfrozen
    w_stage1_lm: float = 0.35             # regular Stage-1 AR + B3 assessor preservation
    w_assess_bce: float = 0.25
    w_route_ce: float = 0.30              # ADR 176: explicit LSE routing supervision
    w_offctx_bce: float = 0.20            # null/live gate separation (in-context vs off-context)
    w_d3_logic: float = 0.35              # D3 Grassmann AND/OR/NOT/COMBO loss
    w_clarity_bce: float = 0.15           # ClarityHead missing-fact BCE

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ============================================================================
# 1. Dual-Regime 5x CLM Compression (ADR 176: hybrid_mp_lev_5x)
# ============================================================================

@torch.no_grad()
def compute_ridge_leverage(H: torch.Tensor) -> torch.Tensor:
    """Exact centered Nyström ridge leverage scores via L x L dual Woodbury identity.

    Always executes in float32 (autocast disabled) for fp16 AMP stability.
    """
    with torch.amp.autocast(device_type=H.device.type, enabled=False):
        H_f = H.float()
        B, L, D = H_f.shape
        H_c = H_f - H_f.mean(dim=1, keepdim=True)
        mu = (H_c.pow(2).sum(dim=(1, 2)) / (2.0 * float(D) * float(L))).clamp_min(1e-4)
        G = torch.bmm(H_c, H_c.transpose(1, 2))  # (B, L, L)
        eye = torch.eye(L, device=H.device, dtype=torch.float32).unsqueeze(0)
        A = G + mu.view(B, 1, 1) * eye
        try:
            L_chol = torch.linalg.cholesky(A)
            X = torch.cholesky_solve(G, L_chol)
        except RuntimeError:
            X = torch.linalg.solve(A, G)
        lev = torch.diagonal(X, dim1=1, dim2=2).clamp_min(0.0)
        return lev / lev.sum(dim=-1, keepdim=True).clamp_min(1e-8)


def mean_pool_chunks(H: torch.Tensor, n_slots: int) -> torch.Tensor:
    """Uniformly average-pool H (B, L, D) into n_slots contiguous bins."""
    return F.adaptive_avg_pool1d(H.transpose(1, 2), output_size=n_slots).transpose(1, 2).contiguous()


def hybrid_mp_lev_chunks(
    H: torch.Tensor,
    H_score: Optional[torch.Tensor] = None,
    n_slots: int = 51,
    lev_frac: float = 0.40,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Dual-Regime 5x CLM compression (ADR 176 winner: hybrid_mp_lev_5x):
    - (1 - lev_frac) slots: coarse contiguous MeanPool blocks (100% gist coverage)
    - lev_frac slots: un-averaged anchors via AvgPool1D(w=5)(Ridge-Leverage) (sharp needles)
    """
    B, L, D = H.shape
    score_src = H if H_score is None else H_score
    n_slots_eff = max(2, min(int(n_slots), L))
    n_lev = max(1, min(L, int(round(n_slots_eff * lev_frac))))
    n_mp = max(1, n_slots_eff - n_lev)

    mp_part = mean_pool_chunks(H, n_mp)
    p_lev = compute_ridge_leverage(score_src.detach())
    if L >= 5:
        p_lev = F.avg_pool1d(p_lev.unsqueeze(1), kernel_size=5, stride=1, padding=2).squeeze(1)
    idx = torch.topk(p_lev, k=n_lev, dim=-1, largest=True, sorted=False).indices
    idx, _ = torch.sort(idx, dim=-1)
    lev_part = torch.gather(H, dim=1, index=idx.unsqueeze(-1).expand(-1, -1, D))
    return torch.cat([mp_part, lev_part], dim=1), idx


# ============================================================================
# 2. Core -> AR Partitioned LSE-Monoid Bridge Adapter (ADR 175 & 176)
# ============================================================================

class PartitionedLSEMonoidAdapter(nn.Module):
    """Unified Core -> AR Cross-Attention & Multi-Doc Partitioned LSE-Monoid Router.

    - Single-zero gate init (ADR 175): `o_proj = normal(0, 0.02)`, `gate = 0.0`.
    - Exact partitioned `(O_c, LSE_c)` top-k fusion with learned null/live anchor (`O_null = 0`).
    - When `C = 1` (curriculum start), behaves as `CrossAttnDraftAdapter` + null-sink.
    - Returns differentiable `chunk_scores (B, C)` and `null_score (B,)` for explicit routing CE
      and off-context BCE supervision (ADR 176).
    """

    def __init__(self, d_core: int, d_ar: int, n_heads: int = 8):
        super().__init__()
        assert d_ar % n_heads == 0, f"d_ar={d_ar} not divisible by n_heads={n_heads}"
        self.n_heads = n_heads
        self.head_dim = d_ar // n_heads
        self.norm_q = nn.LayerNorm(d_ar)
        self.norm_kv = nn.LayerNorm(d_core)
        self.q_proj = nn.Linear(d_ar, d_ar, bias=False)
        self.kv_proj = nn.Linear(d_core, 2 * d_ar, bias=False)
        self.o_proj = nn.Linear(d_ar, d_ar, bias=False)
        # [MUST] Single-zero init (ADR 175): never zero both o_proj and gate!
        nn.init.normal_(self.o_proj.weight, mean=0.0, std=0.02)
        self.gate = nn.Parameter(torch.zeros(1))
        self.null_k = nn.Parameter(torch.randn(1, n_heads, 1, self.head_dim) * 0.02)
        self.null_bias = nn.Parameter(torch.zeros(1, n_heads, 1, 1))

    def forward_chunks(
        self,
        ar_h: torch.Tensor,                      # (B, T, d_ar)
        chunks_kv: torch.Tensor,                 # (B, C, A, d_core)
        top_k: int = 2,
        ans_mask: Optional[torch.Tensor] = None, # (B, T) bool
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        B, T, D = ar_h.shape
        _, C, A, _ = chunks_kv.shape
        H, hd = self.n_heads, self.head_dim
        scale = 1.0 / math.sqrt(hd)

        q = self.q_proj(self.norm_q(ar_h)).view(B, T, H, hd).transpose(1, 2)  # (B, H, T, hd)
        kv = self.kv_proj(self.norm_kv(chunks_kv)).view(B, C, A, 2, H, hd)
        k, v = kv.unbind(dim=3)
        k = k.permute(0, 3, 1, 2, 4).contiguous()  # (B, H, C, A, hd)
        v = v.permute(0, 3, 1, 2, 4).contiguous()

        with torch.amp.autocast(device_type=ar_h.device.type, enabled=False):
            q_f = q.float()
            k_f = k.float()
            v_f = v.float()
            logits = torch.einsum("bhtd,bhcad->bhcta", q_f, k_f) * scale  # (B, H, C, T, A)
            lse_c = torch.logsumexp(logits, dim=-1)                       # (B, H, C, T)
            probs_c = torch.softmax(logits, dim=-1)                       # (B, H, C, T, A)
            o_c = torch.einsum("bhcta,bhcad->bhctd", probs_c, v_f)        # (B, H, C, T, hd)

            lse_htc = lse_c.permute(0, 1, 3, 2).contiguous()              # (B, H, T, C)
            o_htcd = o_c.permute(0, 1, 3, 2, 4).contiguous()              # (B, H, T, C, hd)

            k_eff = min(max(1, int(top_k)), C)
            top_vals, top_idx = torch.topk(lse_htc, k=k_eff, dim=-1, largest=True, sorted=False)
            o_sel = torch.gather(o_htcd, dim=3, index=top_idx.unsqueeze(-1).expand(-1, -1, -1, -1, hd))

            # Learned null/live slot (O_null = 0)
            lse_null = (
                torch.matmul(q_f, self.null_k.float().transpose(-2, -1)) * scale
                + self.null_bias.float()
            )  # (B, H, T, 1)
            all_lse = torch.cat([lse_null, top_vals], dim=-1)             # (B, H, T, 1 + k)
            w = torch.softmax(all_lse, dim=-1)
            w_chunks = w[..., 1:]
            y_f = (w_chunks.unsqueeze(-1) * o_sel).sum(dim=3)             # (B, H, T, hd)

            # Differentiable answer-region pooled chunk & null scores for routing / off-context / clarity
            if ans_mask is not None:
                m_f = ans_mask.float().view(B, 1, T, 1)
                denom = m_f.sum(dim=2).clamp_min(1.0)                     # (B, 1, 1)
                chunk_scores = ((lse_htc * m_f).sum(dim=2) / denom).mean(dim=1)            # (B, C)
                null_score = ((lse_null * m_f).sum(dim=2) / denom).mean(dim=1).squeeze(-1) # (B,)
                null_mass = ((w[..., 0:1] * m_f).sum(dim=2) / denom).mean(dim=1).squeeze(-1)  # (B,)
            else:
                chunk_scores = lse_htc.mean(dim=(1, 2))                   # (B, C)
                null_score = lse_null.mean(dim=(1, 2)).squeeze(-1)        # (B,)
                null_mass = w[..., 0].mean(dim=(1, 2))                    # (B,)

        y = y_f.to(ar_h.dtype).transpose(1, 2).contiguous().view(B, T, D)
        delta = self.gate * self.o_proj(y)
        aux = {
            "chunk_scores": chunk_scores,   # (B, C) fp32
            "null_score": null_score,       # (B,) fp32
            "null_mass": null_mass,         # (B,) fp32
            "lse_htc": lse_htc.detach(),    # (B, H, T, C) fp32
            "top_idx": top_idx.detach(),    # (B, H, T, k_eff) int64
        }
        return delta, aux


# ============================================================================
# 3. D3 Quantum-Logic Grassmann CLM Head (PoC-D3 v6 / e2e v3)
# ============================================================================

D3_OP_AND = 0
D3_OP_OR = 1
D3_OP_NOT = 2
D3_OP_MASK_Q = 3
D3_OP_PAD = 4


def effective_rank_pr(a: torch.Tensor) -> torch.Tensor:
    """Strictly scale-invariant participation ratio in [1.0, K]."""
    p = a.float().clamp(min=0.0)
    p = p / (p.sum(dim=-1, keepdim=True) + 1e-8)
    return 1.0 / ((p * p).sum(dim=-1) + 1e-8)


def encode_fact_grassmann(concept_vecs: torch.Tensor, k_axes: int = 8) -> torch.Tensor:
    """Encode `(k, D)` concept vectors into `(k_axes, D)` orthonormal Grassmann frame."""
    k, d = concept_vecs.shape
    out = torch.zeros((k_axes, d), dtype=torch.float32, device=concept_vecs.device)
    if k == 0:
        return out
    k_use = min(k, k_axes)
    q, _ = torch.linalg.qr(concept_vecs[:k_use].float().T, mode="reduced")
    out[:k_use] = q.T
    return out


def grassmann_logic_scores_candidates(
    u_q: torch.Tensor,       # (B, K, D) positive axes
    a_q: torch.Tensor,       # (B, K) >= 0 positive axis weights (max=1.0)
    u_neg: torch.Tensor,     # (B, 1, D) dedicated NOT axis
    g_not: torch.Tensor,     # (B,) in (0, 1) global NOT gate
    alpha_or: torch.Tensor,  # (B,) in (0, 1): 0=AND, 1=OR
    v_cands: torch.Tensor,   # (B, M, K, D) per-query candidate orthonormal fact frames
) -> torch.Tensor:
    """Quantum-logic subspace score `(B, M)` against per-query candidates `v_cands`."""
    with torch.amp.autocast(device_type=u_q.device.type, enabled=False):
        u = u_q.float()
        a = a_q.float()
        un = u_neg.float()
        gn = g_not.float().unsqueeze(1)      # (B, 1)
        ao = alpha_or.float().unsqueeze(1)   # (B, 1)
        db = v_cands.float()                 # (B, M, K, D)

        # Positive & negative query density matrices: (B, D*D)
        rho_pos = torch.einsum("bk,bki,bkj->bij", a, u, u).reshape(u.shape[0], -1)
        rho_neg = torch.einsum("bki,bkj->bij", un, un).reshape(un.shape[0], -1)
        # Candidate density matrices: (B, M, D*D)
        rho_db = torch.einsum("bmki,bmkj->bmij", db, db).reshape(db.shape[0], db.shape[1], -1)

        e_pos = torch.einsum("bd,bmd->bm", rho_pos, rho_db)
        e_neg = torch.einsum("bd,bmd->bm", rho_neg, rho_db)

        r_db = (db * db).sum(dim=(-2, -1)).clamp(min=0.5)               # (B, M)
        norm_pos = rho_pos.norm(dim=-1, keepdim=True).clamp(min=1e-5)   # (B, 1)
        norm_db = rho_db.norm(dim=-1).clamp(min=1e-5)                   # (B, M)

        sc_and = e_pos / (norm_pos * norm_db)
        sc_or = torch.tanh(e_pos / r_db)
        pen_not = 1.5 * gn * torch.tanh(e_neg)
        return (1.0 - ao) * sc_and + ao * sc_or - pen_not


class D3CLMSubspaceHead(nn.Module):
    """Axis-aware Cross-Attention Subspace Head operating directly on `d_core` + `s_bank_zca` (96D).

    All verified PoC-D3 v6 / e2e v3 invariants preserved:
      - 8 positive slots attend to concept tokens via Axis Cross-Attention (+ 0.1 * delta_u residual).
      - `a = a_raw / (a_raw.max() + 1e-6)` prevents gate collapse.
      - Dedicated `NOT` slot (`not_slot`) + global `g_not` gate (eliminates spurious NOT penalty).
      - Lightweight operator embeddings (`AND, OR, NOT, MASK_Q, PAD`) injected into shared `Core`.
    """

    def __init__(self, d_core: int, zca_dim: int = 96, num_axes: int = 8, d_axis: int = 192):
        super().__init__()
        self.d_core = d_core
        self.zca_dim = zca_dim
        self.num_axes = num_axes
        self.d_axis = d_axis

        self.op_emb = nn.Embedding(5, d_core)
        nn.init.normal_(self.op_emb.weight, mean=0.0, std=0.02)

        self.slot_emb = nn.Parameter(torch.randn(1, num_axes, d_axis) * 0.1)
        self.z_proj = nn.Linear(d_core, d_axis)
        self.k_proj = nn.Linear(d_core, d_axis)
        self.v_proj = nn.Linear(d_core, d_axis)
        self.q_proj = nn.Linear(d_axis, d_axis)

        layer = nn.TransformerEncoderLayer(
            d_model=d_axis,
            nhead=4,
            dim_feedforward=d_axis * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.axis_tr = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_axis)
        self.delta_u = nn.Linear(d_axis, zca_dim)
        nn.init.normal_(self.delta_u.weight, std=0.01)
        nn.init.zeros_(self.delta_u.bias)
        self.mag_out = nn.Linear(d_axis, 1)
        nn.init.constant_(self.mag_out.bias, 0.2)

        self.not_slot = nn.Parameter(torch.randn(1, 1, d_axis) * 0.1)
        self.not_q_proj = nn.Linear(d_axis, d_axis)
        self.not_gate_head = nn.Linear(d_core, 1)
        self.or_mode_head = nn.Linear(d_core, 1)
        nn.init.zeros_(self.not_gate_head.bias)
        nn.init.zeros_(self.or_mode_head.bias)
        self.log_temp = nn.Parameter(torch.tensor(math.log(20.0)))

    def forward(
        self,
        z: torch.Tensor,      # (B, d_core) query slot state
        h_seq: torch.Tensor,  # (B, L, d_core) sequence states from Core
        s_seq: torch.Tensor,  # (B, L, zca_dim) ZCA concept vectors
        is_c: torch.Tensor,   # (B, L) bool mask of concept positions
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = z.shape[0]
        with torch.amp.autocast(device_type=z.device.type, enabled=False):
            z_f = z.float()
            h_f = h_seq.float()
            s_f = s_seq.float()

            z_a = self.z_proj(z_f).unsqueeze(1)  # (B, 1, d_axis)
            h = self.slot_emb.float().expand(B, -1, -1) + z_a
            h = self.norm(self.axis_tr(h))

            q = self.q_proj(h)
            k = self.k_proj(h_f)
            v = self.v_proj(h_f)
            attn_logits = torch.bmm(q, k.transpose(1, 2)) / math.sqrt(self.d_axis)
            attn_logits = attn_logits.masked_fill(~is_c.unsqueeze(1), -1e4)
            attn = F.softmax(attn_logits, dim=-1)

            ctx = torch.bmm(attn, v)
            h_full = self.norm(h + ctx)

            u_base = torch.bmm(attn, s_f)
            u = F.normalize(u_base + 0.1 * self.delta_u(h_full), dim=-1, eps=1e-6)
            a_raw = torch.sigmoid(self.mag_out(h_full).squeeze(-1))
            a = a_raw / (a_raw.max(dim=-1, keepdim=True).values + 1e-6)

            q_not = self.not_q_proj(self.not_slot.float().expand(B, -1, -1) + z_a)
            not_logits = torch.bmm(q_not, k.transpose(1, 2)) / math.sqrt(self.d_axis)
            not_logits = not_logits.masked_fill(~is_c.unsqueeze(1), -1e4)
            not_attn = F.softmax(not_logits, dim=-1)
            u_neg = F.normalize(torch.bmm(not_attn, s_f), dim=-1, eps=1e-6)

            g_not_logit = self.not_gate_head(z_f).squeeze(-1)
            or_logit = self.or_mode_head(z_f).squeeze(-1)
            g_not = torch.sigmoid(g_not_logit)
            alpha_or = torch.sigmoid(or_logit)

        return u, a, u_neg, g_not, alpha_or, g_not_logit, or_logit


def build_d3_episodes_from_pool(
    concept_pool: List[int],
    s_bank_zca: torch.Tensor,  # (V, zca_dim) on CPU or device
    batch_size: int,
    seq_len: int,
    num_axes: int,
    rng: random.Random,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """Build self-supervised AND/OR/NOT/COMBO episodes over real Tekken token IDs & `s_bank_zca`.

    [MUST] e2e v2 invariant: randomizes `k_pos in {1, 2, 3, 4}` across ALL branches so `g_not`
    cannot shortcut on query length!
    """
    pool_size = len(concept_pool)
    assert pool_size >= 16, f"Need >= 16 unique concepts for D3 episodes, got {pool_size}"
    n_cands = 6  # index 0 = positive, 1..3 = hard twin negatives, 4..5 = random distractors

    op_ids = torch.full((batch_size, seq_len), D3_OP_PAD, dtype=torch.long)
    tok_ids = torch.zeros((batch_size, seq_len), dtype=torch.long)
    is_concept = torch.zeros((batch_size, seq_len), dtype=torch.bool)
    mask_pos = torch.zeros((batch_size,), dtype=torch.long)
    has_not = torch.zeros((batch_size,), dtype=torch.float32)
    is_or = torch.zeros((batch_size,), dtype=torch.float32)
    q_types = torch.zeros((batch_size,), dtype=torch.long)  # 0=and, 1=or, 2=not, 3=combo

    s_cpu = s_bank_zca.detach().float().cpu()
    zca_dim = s_cpu.shape[1]
    cand_frames = torch.zeros((batch_size, n_cands, num_axes, zca_dim), dtype=torch.float32)

    def _pick_distinct(n: int, exclude: set) -> List[int]:
        out: List[int] = []
        tries = 0
        while len(out) < n and tries < n * 20:
            c = concept_pool[rng.randrange(pool_size)]
            if c not in exclude and c not in out:
                out.append(c)
            tries += 1
        while len(out) < n:
            out.append(concept_pool[rng.randrange(pool_size)])
        return out

    def _write_prompt(b_idx: int, and_c: List[int], or_c: List[int], not_c: List[int]) -> None:
        pos = 0
        def _put_op(op_code: int) -> None:
            nonlocal pos
            if pos < seq_len - 1:
                op_ids[b_idx, pos] = op_code
                pos += 1
        def _put_c(cid: int) -> None:
            nonlocal pos
            if pos < seq_len - 1:
                tok_ids[b_idx, pos] = cid
                is_concept[b_idx, pos] = True
                pos += 1

        if and_c:
            _put_op(D3_OP_AND)
            for c in and_c:
                _put_c(c)
        if or_c:
            _put_op(D3_OP_OR)
            for c in or_c:
                _put_c(c)
        if not_c:
            _put_op(D3_OP_NOT)
            for c in not_c:
                _put_c(c)
        m_p = min(pos, seq_len - 1)
        op_ids[b_idx, m_p] = D3_OP_MASK_Q
        is_concept[b_idx, m_p] = False
        mask_pos[b_idx] = m_p

    for b in range(batch_size):
        qtype = rng.choices([0, 1, 2, 3], weights=[0.35, 0.20, 0.25, 0.20])[0]
        q_types[b] = qtype

        if qtype == 0:  # AND (k_pos in 1..4)
            k_pos = rng.choice([1, 2, 3, 4])
            pos_c = _pick_distinct(k_pos, set())
            excl = set(pos_c)
            alts = _pick_distinct(5, excl)
            hn1 = pos_c[:-1] + [alts[0]]
            hn2 = [alts[1]] + pos_c[1:] if k_pos > 1 else [alts[1]]
            hn3 = pos_c[:-1] + [alts[2]]
            rd1 = _pick_distinct(rng.choice([1, 2, 3]), excl)
            rd2 = _pick_distinct(rng.choice([2, 3, 4]), excl)
            cands = [pos_c, hn1, hn2, hn3, rd1, rd2]
            _write_prompt(b, pos_c, [], [])
            has_not[b] = 0.0
            is_or[b] = 0.0

        elif qtype == 1:  # OR (m in 2..4)
            m_alt = rng.choice([2, 3, 4])
            alts = _pick_distinct(m_alt, set())
            excl = set(alts)
            wrongs = _pick_distinct(5, excl)
            pos_c = [alts[rng.randrange(m_alt)]]
            hn1 = [wrongs[0]]
            hn2 = [wrongs[1]]
            # Multi-concept distractor: 1 alt + 1 unrelated concept (tests pure OR vs AND)
            hn3 = [alts[0], wrongs[2]]
            rd1 = [wrongs[3]]
            rd2 = [wrongs[4], wrongs[2]]
            cands = [pos_c, hn1, hn2, hn3, rd1, rd2]
            _write_prompt(b, [], alts, [])
            has_not[b] = 0.0
            is_or[b] = 1.0

        elif qtype == 2:  # NOT (randomized k_pos in 1..4 + 1 forbidden)
            k_pos = rng.choice([1, 2, 3, 4])
            req = _pick_distinct(k_pos, set())
            extra = _pick_distinct(5, set(req))
            c_safe, c_forb = extra[0], extra[1]
            pos_c = req + [c_safe]
            # Exact twin violating NOT!
            hn_viol = req + [c_forb]
            hn2 = req[:-1] + [extra[2], c_safe] if k_pos > 1 else [extra[2], c_safe]
            hn3 = req + [c_forb, extra[3]]
            rd1 = _pick_distinct(k_pos + 1, set(req) | {c_safe})
            rd2 = [extra[4], c_forb]
            cands = [pos_c, hn_viol, hn2, hn3, rd1, rd2]
            _write_prompt(b, req, [], [c_forb])
            has_not[b] = 1.0
            is_or[b] = 0.0

        else:  # COMBO: (A OR B OR C) AND req(1..2) AND NOT(forb)
            n_req = rng.choice([1, 2])
            alts = _pick_distinct(3, set())
            req = _pick_distinct(n_req, set(alts))
            extra = _pick_distinct(5, set(alts) | set(req))
            c_safe, c_forb, wrong_a = extra[0], extra[1], extra[2]
            chosen_a = alts[0]
            pos_c = [chosen_a] + req + [c_safe]
            hn_not = [chosen_a] + req + [c_forb]       # violates NOT
            hn_no_req = [alts[0], alts[1], c_safe]     # traps flat pooling
            hn_no_or = [wrong_a] + req + [c_safe]      # misses OR
            rd1 = [extra[3], extra[4], c_safe]
            rd2 = [wrong_a, c_forb]
            cands = [pos_c, hn_not, hn_no_req, hn_no_or, rd1, rd2]
            _write_prompt(b, req, alts, [c_forb])
            has_not[b] = 1.0
            is_or[b] = 0.0

        for m_i, c_list in enumerate(cands):
            vecs = s_cpu[c_list]
            cand_frames[b, m_i] = encode_fact_grassmann(vecs, k_axes=num_axes)

    return {
        "op_ids": op_ids.to(device),
        "tok_ids": tok_ids.to(device),
        "is_concept": is_concept.to(device),
        "mask_pos": mask_pos.to(device),
        "has_not": has_not.to(device),
        "is_or": is_or.to(device),
        "q_types": q_types.to(device),
        "cand_frames": cand_frames.to(device),
    }


# ============================================================================
# 4. Epistemic Clarity Head (e2e v1-v3: Assessor + explicit CLM stats)
# ============================================================================

class ClarityHead(nn.Module):
    """Missing-fact detector on `[assessor_a_mean (d_assess), clm_top1_sim, clm_margin, clm_ent]`."""

    def __init__(self, d_assess: int = 384, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_assess + 3),
            nn.Linear(d_assess + 3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, a_mean: torch.Tensor, clm_feats: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=a_mean.device.type, enabled=False):
            inp = torch.cat([a_mean.float(), clm_feats.float()], dim=-1)
            return self.net(inp).squeeze(-1)


def compute_clm_clarity_features(
    chunk_scores: torch.Tensor,  # (B, C) fp32
    null_score: torch.Tensor,    # (B,) fp32
) -> torch.Tensor:
    """Compute `(B, 3)` explicit CLM confidence features: `[top1_vs_null, margin, entropy]`."""
    B, C = chunk_scores.shape
    # Include null anchor as a competing candidate so C=1 still has a meaningful margin & entropy
    all_sc = torch.cat([chunk_scores, null_score.unsqueeze(-1)], dim=-1)  # (B, C + 1)
    top1_vs_null = chunk_scores.max(dim=-1).values - null_score           # (B,)
    if C >= 2:
        top2 = torch.topk(chunk_scores, k=2, dim=-1).values
        margin = top2[:, 0] - top2[:, 1]
    else:
        margin = top1_vs_null
    probs = F.softmax(all_sc, dim=-1).clamp_min(1e-8)
    ent = -(probs * torch.log(probs)).sum(dim=-1)
    return torch.stack([top1_vs_null, margin, ent], dim=-1).detach()


# ============================================================================
# 5. Unified Plan D Variant B Stage 2 Model
# ============================================================================

class PlanDStage2Model(nn.Module):
    """Wraps Stage 1 `PlanDVariantBModel` (unfrozen) with all Stage 2 CLM & Bridge adapters."""

    def __init__(
        self,
        backbone: PlanDVariantBModel,
        s2_cfg: Stage2Config,
    ):
        super().__init__()
        self.backbone = backbone
        self.cfg: VariantBConfig = backbone.cfg
        self.s2_cfg = s2_cfg

        # [MUST] Non-zero asym_mask_vec (ADR 175: never zeros in RMSNorm under fp16!)
        self.asym_mask_vec = nn.Parameter(torch.randn(1, 1, self.cfg.d_ar) * 0.02)

        # Mid-AR Partitioned LSE-Monoid Bridge Adapter (ADR 175 & 176)
        self.lse_bridge = PartitionedLSEMonoidAdapter(
            d_core=self.cfg.d_core,
            d_ar=self.cfg.d_ar,
            n_heads=self.cfg.n_ar_heads,
        )

        # D3 Quantum-Logic Grassmann CLM Head (PoC-D3 v6 / e2e v3)
        self.d3_head = D3CLMSubspaceHead(
            d_core=self.cfg.d_core,
            zca_dim=self.cfg.zca_dim,
            num_axes=s2_cfg.d3_num_axes,
            d_axis=s2_cfg.d3_d_axis,
        )

        # Epistemic Missing-Fact Clarity Head (e2e v1-v3)
        self.clarity_head = ClarityHead(d_assess=self.cfg.d_assess, hidden_dim=64)

    def stage2_adapter_modules(self) -> List[nn.Module]:
        return [self.lse_bridge, self.d3_head, self.clarity_head]

    def param_groups(
        self,
        lr_backbone: float,
        lr_adapters: float,
        weight_decay: float = 0.05,
    ) -> List[Dict[str, Any]]:
        """Differentiated LR parameter groups (ADR 178): soft LR for backbone, higher LR for adapters."""
        backbone_params = [p for p in self.backbone.parameters() if p.requires_grad]
        adapter_params: List[nn.Parameter] = [self.asym_mask_vec]
        for mod in self.stage2_adapter_modules():
            adapter_params.extend(p for p in mod.parameters() if p.requires_grad)
        return [
            {"name": "backbone", "params": backbone_params, "lr": lr_backbone, "weight_decay": weight_decay},
            {"name": "adapters", "params": adapter_params, "lr": lr_adapters, "weight_decay": weight_decay},
        ]

    def param_count_breakdown(self) -> Dict[str, int]:
        bb = sum(p.numel() for p in self.backbone.parameters())
        lse = sum(p.numel() for p in self.lse_bridge.parameters()) + self.asym_mask_vec.numel()
        d3 = sum(p.numel() for p in self.d3_head.parameters())
        cl = sum(p.numel() for p in self.clarity_head.parameters())
        return {
            "total": bb + lse + d3 + cl,
            "backbone": bb,
            "lse_bridge": lse,
            "d3_head": d3,
            "clarity_head": cl,
            "stage2_new": lse + d3 + cl,
        }

    def _run_assessor_with_state(self, core_out: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run backbone CanvasAssessor returning `(assess_logits (B, T), a_state (B, T, d_assess))`."""
        bb = self.backbone
        a = bb.assess_in(core_out)
        rope = (bb.assess_rope_cos, bb.assess_rope_sin)
        for blk in bb.assess_blocks:
            a = blk(a, is_causal=False, rope=rope)
        a_state = bb.assess_norm(a)
        logits = bb.assess_head(a_state).squeeze(-1)
        return logits, a_state

    def _run_ar_with_bridge(
        self,
        x_ar: torch.Tensor,                        # (B, T)
        chunks_kv: torch.Tensor,                   # (B, C, A, d_core)
        split: int,
        hide_prompt: torch.Tensor,                 # (B,) bool: whether to mask prompt in AR
        cond_mode: str = "true",                   # "true" | "zero"
        top_k: int = 2,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Run causal AR decoder with mid-layer PartitionedLSEMonoidAdapter."""
        bb = self.backbone
        B, T = x_ar.shape
        device = x_ar.device

        ar_h = bb.tok_emb(x_ar)
        p_pos = (torch.arange(T, device=device) < split).view(1, T, 1)
        p_hide = p_pos & hide_prompt.view(B, 1, 1)
        ar_h = torch.where(p_hide, self.asym_mask_vec.to(ar_h.dtype), ar_h)

        ans_mask = (torch.arange(1, T + 1, device=device) >= split).unsqueeze(0).expand(B, -1)
        rope = (bb.ar_rope_cos, bb.ar_rope_sin)
        mid = len(bb.ar_blocks) // 2

        bridge_aux: Dict[str, torch.Tensor] = {}
        for idx, blk in enumerate(bb.ar_blocks):
            ar_h = blk(ar_h, is_causal=True, rope=rope)
            if idx == mid - 1 and cond_mode != "zero":
                delta, bridge_aux = self.lse_bridge.forward_chunks(
                    ar_h, chunks_kv, top_k=top_k, ans_mask=ans_mask
                )
                ar_h = ar_h + torch.where(ans_mask.unsqueeze(-1), delta, torch.zeros_like(delta))

        ar_normed = F.normalize(bb.ar_norm(ar_h).float(), dim=-1).to(ar_h.dtype)
        return ar_normed, bridge_aux

    def build_multidoc_chunks(
        self,
        true_card: torch.Tensor,  # (B, A, d_core)
        num_chunks: int,
        off_context_mask: torch.Tensor,  # (B,) bool: True -> 0 relevant + C distractors
        distractor_pool: Optional[torch.Tensor] = None,  # (N_pool, A, d_core)
        rng_gen: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Assemble `(B, C, A, d_core)` chunks with 1 true card + (C-1) distractors (or C distractors if off-ctx)."""
        B, A, D = true_card.shape
        device = true_card.device
        C = max(1, int(num_chunks))

        # Pool of distractors: detach other batch items (plus optional extra pool from previous micro-batches)
        pool = true_card.detach() if distractor_pool is None else torch.cat([true_card.detach(), distractor_pool.detach()], dim=0)
        P = pool.shape[0]

        if C == 1:
            # For off-context items when C == 1, roll by 1 so the sole card is wrong
            wrong = torch.roll(true_card.detach(), shifts=1, dims=0)
            card = torch.where(off_context_mask.view(B, 1, 1), wrong, true_card)
            return card.unsqueeze(1), torch.zeros((B,), dtype=torch.long, device=device)

        chunks = torch.empty((B, C, A, D), dtype=true_card.dtype, device=device)
        true_idx = torch.randint(0, C, (B,), generator=rng_gen, device=device)
        for b in range(B):
            # Pick C distinct distractor indices != b
            cand_ids = [i for i in range(P) if i != b]
            if len(cand_ids) < C:
                cand_ids = (cand_ids * (C // max(1, len(cand_ids)) + 1))[:C]
            perm = torch.randperm(len(cand_ids), generator=rng_gen)[:C].tolist()
            sel = [cand_ids[p] for p in perm]
            for c_i in range(C):
                chunks[b, c_i] = pool[sel[c_i]]
            if not bool(off_context_mask[b].item()):
                chunks[b, int(true_idx[b].item())] = true_card[b]
        return chunks, true_idx

    def forward_d3_step(
        self,
        episodes: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Run D3 quantum-logic Grassmann CLM step through shared `Core` + `D3CLMSubspaceHead`."""
        bb = self.backbone
        op_ids = episodes["op_ids"]
        tok_ids = episodes["tok_ids"]
        is_c = episodes["is_concept"]
        mask_pos = episodes["mask_pos"]
        has_not = episodes["has_not"]
        is_or = episodes["is_or"]
        cand_frames = episodes["cand_frames"]

        Bq, Lq = op_ids.shape
        device = op_ids.device

        # Concept positions use backbone token->core encoder; operator positions use op_emb
        x_tok = bb._encode_tokens_to_core(tok_ids)
        x_op = self.d3_head.op_emb(op_ids).to(x_tok.dtype)
        x_in = torch.where(is_c.unsqueeze(-1), x_tok, x_op)

        h_seq = bb._run_core(x_in, prev_draft=None)
        z = h_seq[torch.arange(Bq, device=device), mask_pos]

        s_seq = torch.where(
            is_c.unsqueeze(-1),
            bb.s_bank_zca[tok_ids],
            torch.zeros((Bq, Lq, self.cfg.zca_dim), device=device, dtype=bb.s_bank_zca.dtype),
        )

        u, a, u_neg, g_not, alpha_or, g_not_logit, or_logit = self.d3_head(z, h_seq, s_seq, is_c)
        scores = grassmann_logic_scores_candidates(u, a, u_neg, g_not, alpha_or, cand_frames)  # (Bq, M)
        temp = self.d3_head.log_temp.float().exp().clamp(5.0, 40.0)

        targets = torch.zeros((Bq,), dtype=torch.long, device=device)
        loss_ce = F.cross_entropy(scores * temp, targets)

        # [MUST] PoC-D3 invariant: L_orth strictly with a.detach()
        gram = torch.bmm(u, u.transpose(1, 2))  # (Bq, K, K)
        eye = torch.eye(u.shape[1], device=device).unsqueeze(0)
        a_det = a.detach()
        w_pair = a_det.unsqueeze(2) * a_det.unsqueeze(1) * (1.0 - eye)
        loss_orth = ((gram.pow(2) * w_pair).sum(dim=(1, 2)) / w_pair.sum(dim=(1, 2)).clamp_min(1.0)).mean()
        loss_pars = (effective_rank_pr(a) - 1.0).clamp_min(0.0).mean()

        loss_gnot = F.binary_cross_entropy_with_logits(g_not_logit, has_not)
        loss_or = F.binary_cross_entropy_with_logits(or_logit, is_or)
        loss_total = loss_ce + 0.05 * loss_orth + 0.01 * loss_pars + 0.25 * loss_gnot + 0.10 * loss_or

        with torch.no_grad():
            pred = scores.argmax(dim=-1)
            acc = (pred == 0).float().mean()
            not_mask = has_not > 0.5
            # Candidate 1 on NOT/COMBO episodes is the exact NOT-violating twin
            not_viol = (pred[not_mask] == 1).float().mean() if not_mask.any() else torch.tensor(0.0, device=device)

        stats = {
            "loss_d3": loss_total.detach(),
            "loss_d3_ce": loss_ce.detach(),
            "d3_acc": acc,
            "d3_not_viol": not_viol,
            "d3_g_not_pos": g_not[not_mask].mean().detach() if not_mask.any() else torch.tensor(0.0, device=device),
            "d3_g_not_neg": g_not[~not_mask].mean().detach() if (~not_mask).any() else torch.tensor(0.0, device=device),
        }
        return loss_total, stats

    def forward(
        self,
        batch_tokens: torch.Tensor,
        num_chunks: int = 1,
        distractor_pool: Optional[torch.Tensor] = None,
        d3_episodes: Optional[Dict[str, torch.Tensor]] = None,
        rng: Optional[random.Random] = None,
        d3_weight_mult: float = 1.0,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], torch.Tensor]:
        return self.forward_stage2(
            batch_tokens=batch_tokens,
            num_chunks=num_chunks,
            distractor_pool=distractor_pool,
            d3_episodes=d3_episodes,
            rng=rng,
            d3_weight_mult=d3_weight_mult,
        )

    def forward_stage2(
        self,
        batch_tokens: torch.Tensor,                      # (B, T + 1) int64
        num_chunks: int = 1,
        distractor_pool: Optional[torch.Tensor] = None,  # optional (P, A, d_core) cached compressed cards
        d3_episodes: Optional[Dict[str, torch.Tensor]] = None,
        rng: Optional[random.Random] = None,
        d3_weight_mult: float = 1.0,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], torch.Tensor]:
        """Full Stage 2 training step combining:
        1. Core -> AR Bridge (`hybrid_mp_lev_5x` + D4b plan-only mix) via `PartitionedLSEMonoidAdapter`
           with explicit routing CE and off-context null/live BCE.
        2. Unfrozen Core aux diffusion loss (`prompt_clean | answer_masked`) + regular Stage 1
           `per-sequence U(0.15, 0.90)` MLM & `B3_error_assessor` (`core_error`) preservation.
        3. D3 Quantum-Logic Grassmann CLM episode step (`AND / OR / NOT / COMBO`).
        4. `ClarityHead` missing-fact detection on `[assessor_a_mean, top1_vs_null, margin, ent]`.

        Returns `(total_loss, stats_dict, prompt_card_5x_detached)` so caller can keep a rolling
        cross-microbatch distractor bank for multi-doc curriculum `C > 1`.
        """
        bb = self.backbone
        s2 = self.s2_cfg
        B, Tp1 = batch_tokens.shape
        T = Tp1 - 1
        x_ar = batch_tokens[:, :T]
        y_ar = batch_tokens[:, 1:]
        device = batch_tokens.device
        py_rng = rng if rng is not None else random.Random()

        split = max(16, min(T - 16, int(round(T * s2.prompt_split_frac))))
        n_slots = max(8, split // max(1, s2.compress_ratio))

        # --- A. Encode clean prompt card & 5x hybrid_mp_lev compression (ADR 176) ---
        x_prompt = bb._encode_tokens_to_core(batch_tokens[:, :split])
        prompt_out = bb._run_core(x_prompt, prev_draft=None)
        prompt_card_5x, _ = hybrid_mp_lev_chunks(prompt_out, prompt_out, n_slots=n_slots, lev_frac=s2.lev_frac)

        # --- B. Unfrozen Core aux diffusion (prompt clean | answer masked) + D4b plan-only mix ---
        core_mask = (torch.arange(T, device=device).unsqueeze(0) >= split).expand(B, -1)
        x_clean = bb._encode_tokens_to_core(x_ar)
        x_masked = torch.where(core_mask.unsqueeze(-1), bb.mask_vec.to(x_clean.dtype), x_clean)
        core_full = bb._run_core(x_masked, prev_draft=None)
        diff_targets = torch.where(core_mask, x_ar, torch.full_like(x_ar, -100))
        diff_h = F.normalize(bb.core_to_lm(core_full).float(), dim=-1).to(core_full.dtype)
        loss_aux_diff, _ = bb.lm_head.forward_loss(diff_h, diff_targets)

        # Mix prompt_5x (65%) and D4b plan-only compressed answer draft (35%) per ADR 175/176
        use_plan_only = py_rng.random() < s2.p_plan_only_kv
        if use_plan_only:
            plan_slice = core_full[:, split:, :]
            active_card, _ = hybrid_mp_lev_chunks(plan_slice, plan_slice, n_slots=n_slots, lev_frac=s2.lev_frac)
        else:
            active_card = prompt_card_5x

        # --- C. Build Multi-Doc Chunks (curriculum C = 1 -> 2 -> 4 -> 8) + off-context episodes ---
        off_mask = torch.rand((B,), device=device) < s2.p_off_context
        # Ensure at least one in-context sample per micro-batch for clean AR & routing gradients
        if off_mask.all():
            off_mask[0] = False
        has_rel = ~off_mask

        chunks_kv, true_chunk_idx = self.build_multidoc_chunks(
            true_card=active_card,
            num_chunks=num_chunks,
            off_context_mask=off_mask,
            distractor_pool=distractor_pool,
        )

        # --- D. Run AR Decoder with Core -> AR Bridge ---
        hide_prompt = torch.rand((B,), device=device) < s2.p_hide_prompt
        # On off-context episodes, force hidden prompt so AR relies on null-gate instead of cheating
        hide_prompt = hide_prompt | off_mask
        ar_h, bridge_aux = self._run_ar_with_bridge(
            x_ar=x_ar,
            chunks_kv=chunks_kv,
            split=split,
            hide_prompt=hide_prompt,
            cond_mode="true",
            top_k=s2.lse_top_k,
        )

        ans_mask = (torch.arange(1, T + 1, device=device) >= split).unsqueeze(0).expand(B, -1)
        # Train bridge AR loss on answer tokens (full sequence for visible-prompt items)
        ar_eval_mask = torch.where(hide_prompt.unsqueeze(1), ans_mask, torch.ones_like(ans_mask))
        y_targets = torch.where(ar_eval_mask, y_ar, torch.full_like(y_ar, -100))
        loss_bridge_ar, _ = bb.lm_head.forward_loss(ar_h, y_targets)

        # --- E. Explicit LSE-Monoid Routing CE & Off-Context Null-Live BCE (ADR 176) ---
        chunk_scores = bridge_aux["chunk_scores"]  # (B, C) fp32
        null_score = bridge_aux["null_score"]      # (B,) fp32
        null_mass = bridge_aux["null_mass"]        # (B,) fp32

        if num_chunks > 1 and has_rel.any():
            loss_route = F.cross_entropy(chunk_scores[has_rel], true_chunk_idx[has_rel])
        else:
            loss_route = torch.zeros((), device=device, dtype=torch.float32)

        # Margin between best chunk LSE and null_score predicts `has_rel` (1=in-context, 0=off-context)
        live_margin = chunk_scores.max(dim=-1).values - null_score
        loss_offctx = F.binary_cross_entropy_with_logits(live_margin, has_rel.float())

        # --- F. Stage 1 Backbone + B3 Error Assessor Preservation (ADR 175 & 178) ---
        # Per-sequence U(0.15, 0.90) masking with self-conditioning & B3 core_error BCE
        r_seq = torch.empty((B, 1), device=device).uniform_(self.cfg.mask_min_ratio, self.cfg.mask_max_ratio)
        m_s1 = torch.rand((B, T), device=device) < r_seq
        all_unm = ~m_s1.any(dim=1)
        if all_unm.any():
            m_s1[all_unm, 0] = True
        all_m = m_s1.all(dim=1)
        if all_m.any():
            m_s1[all_m, 0] = False
        x_m1 = torch.where(m_s1.unsqueeze(-1), bb.mask_vec.to(x_clean.dtype), x_clean)
        if py_rng.random() < 0.50:
            with torch.no_grad():
                mu_prev = bb._run_core(x_m1, prev_draft=None)
        else:
            mu_prev = None
        core_s1 = bb._run_core(x_m1, prev_draft=mu_prev)
        diff_s1_targets = torch.where(m_s1, x_ar, torch.full_like(x_ar, -100))
        diff_s1_h = F.normalize(bb.core_to_lm(core_s1).float(), dim=-1).to(core_s1.dtype)
        loss_diff_s1, s1_stats = bb.lm_head.forward_loss(diff_s1_h, diff_s1_targets, return_s1_errors=True)

        assess_logits, a_state = self._run_assessor_with_state(core_s1.detach())
        err_target = s1_stats["s1_is_wrong"].float()
        loss_assess_raw = F.binary_cross_entropy_with_logits(assess_logits, err_target, reduction="none")
        m_f = m_s1.float()
        loss_assess = (loss_assess_raw * m_f).sum() / m_f.sum().clamp_min(1.0)

        # --- G. Epistemic ClarityHead (missing_fact = off_mask, with explicit CLM stats) ---
        clm_feats = compute_clm_clarity_features(chunk_scores, null_score)
        a_mean = a_state.mean(dim=1).detach()
        clarity_logits = self.clarity_head(a_mean, clm_feats)
        loss_clarity = F.binary_cross_entropy_with_logits(clarity_logits, off_mask.float())

        # --- H. D3 Quantum-Logic Grassmann CLM Episode ---
        if d3_episodes is not None:
            loss_d3, d3_stats = self.forward_d3_step(d3_episodes)
        else:
            loss_d3 = torch.zeros((), device=device, dtype=torch.float32)
            d3_stats = {
                "loss_d3": loss_d3,
                "loss_d3_ce": loss_d3,
                "d3_acc": loss_d3,
                "d3_not_viol": loss_d3,
                "d3_g_not_pos": loss_d3,
                "d3_g_not_neg": loss_d3,
            }

        total_loss = (
            s2.w_bridge_ar * loss_bridge_ar
            + s2.w_aux_diff * loss_aux_diff
            + s2.w_stage1_lm * loss_diff_s1
            + s2.w_assess_bce * loss_assess
            + s2.w_route_ce * loss_route
            + s2.w_offctx_bce * loss_offctx
            + (s2.w_d3_logic * float(d3_weight_mult)) * loss_d3
            + s2.w_clarity_bce * loss_clarity
        )

        with torch.no_grad():
            route_hit = (
                (chunk_scores[has_rel].argmax(dim=-1) == true_chunk_idx[has_rel]).float().mean()
                if (num_chunks > 1 and has_rel.any())
                else torch.tensor(1.0, device=device)
            )
            in_null = null_mass[has_rel].mean() if has_rel.any() else torch.tensor(0.0, device=device)
            off_null = null_mass[off_mask].mean() if off_mask.any() else torch.tensor(0.0, device=device)

        stats: Dict[str, torch.Tensor] = {
            "loss_total": total_loss.detach(),
            "loss_bridge_ar": loss_bridge_ar.detach(),
            "loss_aux_diff": loss_aux_diff.detach(),
            "loss_diff_s1": loss_diff_s1.detach(),
            "loss_assess": loss_assess.detach(),
            "loss_route": loss_route.detach(),
            "loss_offctx": loss_offctx.detach(),
            "loss_clarity": loss_clarity.detach(),
            "route_hit": route_hit,
            "in_null_mass": in_null,
            "off_null_mass": off_null,
            "bridge_gate": self.lse_bridge.gate.detach().squeeze().abs(),
            **d3_stats,
        }
        return total_loss, stats, prompt_card_5x.detach()
