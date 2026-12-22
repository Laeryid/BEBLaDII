"""Plan D Variant B — Core Language & Diffusion Architecture (~120-150M active params).

Implements all proven [MUST] invariants from PoC 1-5d and e2e v1-v3:
1. Self-conditioning in MaskedDiffusionCore (50% draft mu / 25% full MASK / 25% GT).
2. No x_ans leak into CanvasAssessor on masked positions (`mask_in` replaced by `mu_rep`).
3. Canonical OutlierC2FLMHead (`trainable=True`, Adaptive Softmax CE, no full 131K softmax).
4. Pure PyTorch / XLA-friendly ops (no dynamic Python loops in forward pass).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .outlier_c2f_lm_head import OutlierC2FLMHead


@dataclass
class VariantBConfig:
    vocab_size: int = 131072
    seq_len: int = 512
    zca_dim: int = 96
    axis_dim: int = 128
    num_axes: int = 8          # cell = 8 x 128 = 1024
    # MaskedDiffusionCore (System 2)
    d_core: int = 640
    n_core_layers: int = 12
    n_core_heads: int = 10
    # CanvasAssessor (System 2)
    d_assess: int = 384
    n_assess_layers: int = 2
    n_assess_heads: int = 6
    # HybridLexARDecoder (System 1)
    d_ar: int = 512
    n_ar_layers: int = 6
    n_ar_heads: int = 8
    # Regularization / scaling
    ff_mult: float = 2.67      # SwiGLU-friendly width (~2.67 * d)
    dropout: float = 0.0
    label_smoothing: float = 0.05
    logit_scale: float = 16.0  # capped <= 25 per PoC 2 v2
    # Loss weights (Stage 1)
    w_diff_lm: float = 1.0
    w_ar_lm: float = 1.0
    w_assess_bce: float = 0.25
    # CanvasAssessor target: "core_error" (PoC-D6 B3 winner, AUROC 0.439 -> 0.809) or legacy "mask_in"
    assess_target: str = "core_error"
    # Stage 1 per-sequence continuous masking range (no dead unconditional mask=1.0)
    mask_min_ratio: float = 0.15
    mask_max_ratio: float = 0.90
    # Core -> AR bridge is disabled in Stage 1 (enabled in Stage 2 / PoC-D6b with prompt/CLM)
    use_core_to_ar: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


PRESET_CONFIGS: Dict[str, VariantBConfig] = {
    # Full Variant B target (~120-150M active core + OutlierC2FLMHead weights)
    "variant_b": VariantBConfig(),
    # Tiny fast preset for local CPU / quick smoke sanity check
    "tiny": VariantBConfig(
        vocab_size=4096,
        seq_len=64,
        zca_dim=96,
        axis_dim=32,
        num_axes=4,
        d_core=192,
        n_core_layers=4,
        n_core_heads=6,
        d_assess=128,
        n_assess_layers=2,
        n_assess_heads=4,
        d_ar=192,
        n_ar_layers=2,
        n_ar_heads=6,
        logit_scale=12.0,
    ),
    # Mid smoke preset (~45M) for quick Kaggle 2xT4 / Colab T4 curve checks
    "smoke_mid": VariantBConfig(
        vocab_size=131072,
        seq_len=256,
        zca_dim=96,
        axis_dim=64,
        num_axes=6,
        d_core=384,
        n_core_layers=6,
        n_core_heads=6,
        d_assess=256,
        n_assess_layers=2,
        n_assess_heads=4,
        d_ar=384,
        n_ar_layers=4,
        n_ar_heads=6,
        logit_scale=16.0,
    ),
}


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, dim: int, mult: float = 2.67, dropout: float = 0.0):
        super().__init__()
        hidden = int(math.ceil((dim * mult) / 64.0) * 64)
        self.w12 = nn.Linear(dim, 2 * hidden, bias=False)
        self.w3 = nn.Linear(hidden, dim, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.drop(self.w3(F.silu(a) * b))


def _build_rope_cache(seq_len: int, head_dim: int, base: float = 10000.0, device=None) -> Tuple[torch.Tensor, torch.Tensor]:
    """Precompute XLA/CUDA-friendly rotary position embedding tables (cos, sin)."""
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=device, dtype=torch.float32) / float(half)))
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)  # (T, half)
    cos = freqs.cos()[None, None, :, :]  # (1, 1, T, half)
    sin = freqs.sin()[None, None, :, :]
    return cos, sin


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary embedding to tensor x of shape (B, H, T, D) where D is even."""
    T = x.shape[2]
    x_f = x.float()
    x1, x2 = x_f[..., ::2], x_f[..., 1::2]
    c = cos[:, :, :T, :].to(x_f.device)
    s = sin[:, :, :T, :].to(x_f.device)
    y1 = x1 * c - x2 * s
    y2 = x1 * s + x2 * c
    out = torch.stack([y1, y2], dim=-1).flatten(-2)
    return out.to(x.dtype)


class TransformerBlock(nn.Module):
    """Pre-RMSNorm Transformer block with RoPE and optional causal mask."""

    def __init__(self, dim: int, n_heads: int, ff_mult: float = 2.67, dropout: float = 0.0):
        super().__init__()
        assert dim % n_heads == 0, f"dim={dim} not divisible by n_heads={n_heads}"
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        assert self.head_dim % 2 == 0, f"head_dim={self.head_dim} must be even for RoPE"
        self.norm1 = RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.norm2 = RMSNorm(dim)
        self.ff = SwiGLU(dim, mult=ff_mult, dropout=dropout)
        self.dropout = float(dropout)

    def forward(
        self,
        x: torch.Tensor,
        is_causal: bool = False,
        rope: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        B, T, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        if rope is not None:
            cos, sin = rope
            q = _apply_rope(q, cos, sin)
            k = _apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout if self.training else 0.0, is_causal=is_causal
        )
        y = y.transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.o_proj(y)
        x = x + self.ff(self.norm2(x))
        return x


class PlanDVariantBModel(nn.Module):
    """Unified Stage 1 model: ZCA Skeleton + Diffusion Core + Leak-Free Assessor + AR Decoder + OutlierC2FLMHead."""

    def __init__(
        self,
        cfg: VariantBConfig,
        partition: Dict[str, Any],
        s_bank_zca: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.cfg = cfg
        cell_dim = cfg.num_axes * cfg.axis_dim
        self.cell_dim = cell_dim

        # Token embedding in compact d_ar space (trainable from scratch for Tekken 131K)
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_ar)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)

        # Optional frozen ZCA skeleton buffer (V, zca_dim) projected into core/AR
        if s_bank_zca is not None:
            self.register_buffer("s_bank_zca", s_bank_zca.float(), persistent=False)
            self.has_zca = True
        else:
            self.register_buffer("s_bank_zca", torch.zeros(1, cfg.zca_dim), persistent=False)
            self.has_zca = False

        self.zca_proj = nn.Linear(cfg.zca_dim, cfg.d_core, bias=False)
        # Learnable gate starts at 0 so a synthetic/bootstrap ZCA bank never
        # injects random noise into MaskedDiffusionCore during early Stage 1.
        self.zca_gate = nn.Parameter(torch.zeros(1))
        self.emb_to_core = nn.Linear(cfg.d_ar, cfg.d_core, bias=False)

        # Precomputed RoPE tables (non-persistent buffers, XLA/CUDA-friendly)
        c_cos, c_sin = _build_rope_cache(cfg.seq_len, cfg.d_core // cfg.n_core_heads)
        a_cos, a_sin = _build_rope_cache(cfg.seq_len, cfg.d_assess // cfg.n_assess_heads)
        r_cos, r_sin = _build_rope_cache(cfg.seq_len, cfg.d_ar // cfg.n_ar_heads)
        self.register_buffer("core_rope_cos", c_cos, persistent=False)
        self.register_buffer("core_rope_sin", c_sin, persistent=False)
        self.register_buffer("assess_rope_cos", a_cos, persistent=False)
        self.register_buffer("assess_rope_sin", a_sin, persistent=False)
        self.register_buffer("ar_rope_cos", r_cos, persistent=False)
        self.register_buffer("ar_rope_sin", r_sin, persistent=False)

        # Learnable [MASK] token & self-conditioning projection
        self.mask_vec = nn.Parameter(torch.randn(1, 1, cfg.d_core) * 0.02)
        self.sc_proj = nn.Linear(cfg.d_core, cfg.d_core, bias=False)

        # System 2: MaskedDiffusionCore
        self.core_blocks = nn.ModuleList(
            [
                TransformerBlock(cfg.d_core, cfg.n_core_heads, cfg.ff_mult, cfg.dropout)
                for _ in range(cfg.n_core_layers)
            ]
        )
        self.core_norm = RMSNorm(cfg.d_core)
        self.core_to_lm = nn.Linear(cfg.d_core, cfg.d_ar, bias=False)

        # System 2: CanvasAssessor (leak-free: masked slots see draft mu_rep, NOT raw x_ans!)
        self.assess_in = nn.Linear(cfg.d_core, cfg.d_assess, bias=False)
        self.assess_blocks = nn.ModuleList(
            [
                TransformerBlock(cfg.d_assess, cfg.n_assess_heads, cfg.ff_mult, cfg.dropout)
                for _ in range(cfg.n_assess_layers)
            ]
        )
        self.assess_norm = RMSNorm(cfg.d_assess)
        self.assess_head = nn.Linear(cfg.d_assess, 1)  # predicts mask/error probability per slot

        # System 1: HybridLexARDecoder (optional Core -> AR bridge for Stage 2 / PoC-D6b)
        self.ar_cond_proj = (
            nn.Linear(cfg.d_core, cfg.d_ar, bias=False) if cfg.use_core_to_ar else None
        )
        self.ar_blocks = nn.ModuleList(
            [
                TransformerBlock(cfg.d_ar, cfg.n_ar_heads, cfg.ff_mult, cfg.dropout)
                for _ in range(cfg.n_ar_layers)
            ]
        )
        self.ar_norm = RMSNorm(cfg.d_ar)

        # Canonical OutlierC2FLMHead (Adaptive Softmax CE on full 131K vocab)
        # Initialize with unit-norm vectors so W_head, W_tail and C_weight share
        # identical norm scale (matching PoC-D5c/d cosine logit scale <= 25).
        init_W = F.normalize(self.tok_emb.weight.detach().float(), dim=-1).clone()
        self.lm_head = OutlierC2FLMHead(
            W_vocab=init_W,
            scale=min(float(cfg.logit_scale), 25.0),
            partition=partition,
            trainable=True,
            label_smoothing=cfg.label_smoothing,
        )

    def _encode_tokens_to_core(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.emb_to_core(self.tok_emb(input_ids))
        if self.has_zca:
            x = x + self.zca_gate * self.zca_proj(self.s_bank_zca[input_ids])
        return x

    def _run_core(self, x_in: torch.Tensor, prev_draft: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = x_in if prev_draft is None else (x_in + self.sc_proj(prev_draft))
        rope = (self.core_rope_cos, self.core_rope_sin)
        for blk in self.core_blocks:
            h = blk(h, is_causal=False, rope=rope)
        return self.core_norm(h)

    def _run_assessor_leak_free(
        self, x_clean: torch.Tensor, mu_draft: torch.Tensor, mask_in: torch.Tensor
    ) -> torch.Tensor:
        """[MUST] invariant #2: same-domain input for CanvasAssessor.

        Never feed raw `x_clean` on unmasked positions alongside RMSNorm'd
        `mu_draft` on masked positions — the assessor trivially memorizes the
        domain boundary in <150 steps (observed in smoke05b v1). Instead, score
        every position strictly in the `core_out` domain (or post-Core draft).
        """
        a = self.assess_in(mu_draft)
        rope = (self.assess_rope_cos, self.assess_rope_sin)
        for blk in self.assess_blocks:
            a = blk(a, is_causal=False, rope=rope)
        a = self.assess_norm(a)
        return self.assess_head(a).squeeze(-1)  # (B, T)

    def _run_causal_ar(
        self,
        x_ids: torch.Tensor,
        prefix_cond: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Purely causal HybridLexARDecoder with RoPE and zero future-token leakage."""
        ar_h = self.tok_emb(x_ids)
        if prefix_cond is not None and self.ar_cond_proj is not None:
            ar_h = ar_h + self.ar_cond_proj(prefix_cond)
        rope = (self.ar_rope_cos, self.ar_rope_sin)
        for blk in self.ar_blocks:
            ar_h = blk(ar_h, is_causal=True, rope=rope)
        return F.normalize(self.ar_norm(ar_h).float(), dim=-1).to(ar_h.dtype)

    def forward_stage1(
        self,
        batch_tokens: torch.Tensor,  # (B, T + 1) int64
        mask_ratio: Optional[float] = None,
        return_detail: bool = False,
        xla_static: bool = False,
        mask_in_override: Optional[torch.Tensor] = None,
        sc_mask: Optional[torch.Tensor] = None,
        s1_chunk_size: int = 0,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Leak-free Stage 1 step:
        1. MaskedDiffusionCore predicts masked tokens `x_ids[mask_in]` from
           unmasked context `x_ids[~mask_in]` (with self-conditioning mix).
        2. HybridLexARDecoder is STRICTLY causal: it predicts `y_ids = x_{t+1}`
           ONLY from past tokens `x_{<=t}` (no future-token leakage).
        3. CanvasAssessor runs strictly in the single `core_out` domain.

        When `xla_static=True`, eliminates all `.item()` calls and data-dependent
        Python branches so PyTorch/XLA executes strictly ONE constant HLO graph.
        """
        B, Tp1 = batch_tokens.shape
        T = Tp1 - 1
        x_ids = batch_tokens[:, :T]
        y_ids = batch_tokens[:, 1:]
        device = batch_tokens.device

        # Clean core representation (B, T, d_core)
        x_clean = self._encode_tokens_to_core(x_ids)

        is_full_mask = False
        if mask_in_override is not None:
            mask_in = mask_in_override
        elif xla_static:
            if mask_ratio is None:
                r_seq = torch.empty(B, 1, device=device).uniform_(
                    self.cfg.mask_min_ratio, self.cfg.mask_max_ratio
                )
                mask_in = torch.rand(B, T, device=device) < r_seq
            else:
                r = float(mask_ratio)
                is_full_mask = r >= 0.999
                mask_in = (
                    torch.ones(B, T, dtype=torch.bool, device=device)
                    if is_full_mask
                    else (torch.rand(B, T, device=device) < r)
                )
            # Static branchless guarantee: >=1 masked and >=1 unmasked anchor token
            if not is_full_mask and T > 1:
                col0_mask = torch.arange(T, device=device).unsqueeze(0) == 0
                all_unmasked = (~mask_in.any(dim=1, keepdim=True)) & col0_mask
                all_masked = mask_in.all(dim=1, keepdim=True) & col0_mask
                mask_in = mask_in | all_unmasked
                mask_in = mask_in & (~all_masked)
        elif mask_ratio is None:
            r_seq = torch.empty(B, 1, device=device).uniform_(
                self.cfg.mask_min_ratio, self.cfg.mask_max_ratio
            )
            mask_in = torch.rand(B, T, device=device) < r_seq
            all_unmasked = ~mask_in.any(dim=1)
            if all_unmasked.any():
                mask_in[all_unmasked, 0] = True
            if T > 1:
                all_masked = mask_in.all(dim=1)
                if all_masked.any():
                    mask_in[all_masked, 0] = False
        else:
            r = float(mask_ratio)
            is_full_mask = r >= 0.999
            if is_full_mask:
                mask_in = torch.ones(B, T, dtype=torch.bool, device=device)
            else:
                mask_in = torch.rand(B, T, device=device) < r
                all_unmasked = ~mask_in.any(dim=1)
                if all_unmasked.any():
                    mask_in[all_unmasked, 0] = True

        x_masked = torch.where(mask_in.unsqueeze(-1), self.mask_vec.to(x_clean.dtype), x_clean)

        # [MUST] invariant #1: Self-conditioning mix (50% draft mu / 50% fresh)
        if xla_static:
            with torch.no_grad():
                mu_raw = self._run_core(x_masked, prev_draft=None)
            if sc_mask is None:
                sc_mask = ((torch.arange(B, device=device) % 2) == 0).view(B, 1, 1).to(mu_raw.dtype)
            else:
                sc_mask = sc_mask.view(B, 1, 1).to(mu_raw.dtype)
            mu_prev: Optional[torch.Tensor] = mu_raw * sc_mask
        else:
            use_sc = float(torch.rand(1).item()) < 0.50
            if use_sc:
                with torch.no_grad():
                    mu_prev = self._run_core(x_masked, prev_draft=None)
            else:
                mu_prev = None

        core_out = self._run_core(x_masked, prev_draft=mu_prev)

        # Diffusion LM loss ONLY on masked tokens (unit-norm query matches PoC-D5c/d)
        diff_targets = torch.where(mask_in, x_ids, torch.full_like(x_ids, -100))
        diff_h = F.normalize(self.core_to_lm(core_out).float(), dim=-1).to(core_out.dtype)
        use_error_assessor = getattr(self.cfg, "assess_target", "core_error") == "core_error"
        loss_diff, diff_stats = self.lm_head.forward_loss(
            diff_h,
            diff_targets,
            return_s1_errors=use_error_assessor,
            static_shapes=xla_static,
            s1_chunk_size=s1_chunk_size,
        )

        # Same-domain CanvasAssessor:
        #   - "core_error" (PoC-D6 B3_error_assessor): proper scoring rule predicting
        #     on-policy Stage-1 error P(argmax(s1) != gold_s1 | mask_in=1, core_out).
        #   - "mask_in" (legacy): predicts input mask flag (trivial loss ~0.002).
        assess_logits = self._run_assessor_leak_free(x_clean.detach(), core_out.detach(), mask_in)
        if use_error_assessor:
            err_target = diff_stats["s1_is_wrong"].float()
            loss_assess_raw = F.binary_cross_entropy_with_logits(
                assess_logits, err_target, reduction="none"
            )
            m_f = mask_in.float()
            denom = m_f.sum().clamp_min(1.0)
            loss_assess = (loss_assess_raw * m_f).sum() / denom
            assess_err_rate = ((err_target * m_f).sum() / denom).detach()
        else:
            loss_assess = F.binary_cross_entropy_with_logits(assess_logits, mask_in.float())
            assess_err_rate = torch.tensor(float("nan"), device=device)

        # LEAK-FREE HybridLexARDecoder:
        # Strictly NEVER pass non-causal `core_out` that saw `x_{t+1}`!
        # Pure causal next-token prediction from `x_{<=t}` only.
        ar_h = self._run_causal_ar(x_ids, prefix_cond=None)
        loss_ar, ar_stats = self.lm_head.forward_loss(
            ar_h,
            y_ids,
            static_shapes=xla_static,
            s1_chunk_size=s1_chunk_size,
        )

        total = (
            self.cfg.w_diff_lm * loss_diff
            + self.cfg.w_ar_lm * loss_ar
            + self.cfg.w_assess_bce * loss_assess
        )

        stats: Dict[str, torch.Tensor] = {
            "loss_total": total.detach(),
            "loss_diff": loss_diff.detach(),
            "loss_diff_partial": loss_diff.detach() if not is_full_mask else torch.tensor(float("nan"), device=device),
            "loss_diff_full": loss_diff.detach() if is_full_mask else torch.tensor(float("nan"), device=device),
            "loss_ar": loss_ar.detach(),
            "loss_assess": loss_assess.detach(),
            "assess_err_rate": assess_err_rate,
            "loss_s1": ar_stats["loss_stage1"],
            "loss_s2": ar_stats["loss_stage2"],
            "tail_frac": ar_stats["tail_frac"],
            "mask_frac": mask_in.float().mean().detach(),
            "diff_s1": diff_stats["loss_stage1"],
        }
        return total, stats

    def param_count_breakdown(self) -> Dict[str, int]:
        lm_head_p = sum(p.numel() for p in self.lm_head.parameters())
        tok_emb_p = sum(p.numel() for p in self.tok_emb.parameters())
        total_p = sum(p.numel() for p in self.parameters())
        active_core_p = total_p - lm_head_p - tok_emb_p
        return {
            "total": int(total_p),
            "active_core": int(active_core_p),
            "tok_emb": int(tok_emb_p),
            "lm_head": int(lm_head_p),
        }
