"""
Латентный условный Patch + Global R3GAN-дискриминатор для BEBLaDII Phase 3 Alt v2.

Назначение:
- Обучает генератор при полном шуме (t=1.0 -> 0) выходить из барицентра и строить
  когерентные ответы без авторегрессионной блокировки и без ручных геометрических признаков
  на входе критика (во избежание shortcut по gram_diag / neighbor SimGr).
- Использует явное математическое внимание (_math_attention) вместо SDPA, чтобы гарантировать
  корректный double backward при расчете R1/R2 penalty.
"""

from __future__ import annotations

import math
from typing import Callable, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiscRMSNorm(nn.Module):
    """Float32-safe RMSNorm для дискриминатора (совместимо с double backward)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        out = (xf * rms).to(orig_dtype) * self.weight.to(orig_dtype)
        return out


class RotaryEmbedding1D(nn.Module):
    """Стандартный 1D RoPE по позициям ячеек для головы размерности head_dim."""

    def __init__(self, head_dim: int = 64, max_seq_len: int = 256, theta: float = 10000.0):
        super().__init__()
        self.head_dim = int(head_dim)
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / float(head_dim)))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_seq_len, device=inv_freq.device)

    def _build_cache(self, seq_len: int, device: torch.device) -> None:
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq.to(device))
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def forward(self, seq_len: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        if seq_len > self.cos_cached.shape[0] or self.cos_cached.device != device:
            self._build_cache(max(seq_len, self.cos_cached.shape[0]), device=device)
        return self.cos_cached[:seq_len], self.sin_cached[:seq_len]


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    d2 = x.shape[-1] // 2
    return torch.cat((-x[..., d2:], x[..., :d2]), dim=-1)


def _apply_rope_1d(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, L, dh), cos/sin: (L, dh)
    c = cos.to(x.dtype).unsqueeze(0).unsqueeze(0)
    s = sin.to(x.dtype).unsqueeze(0).unsqueeze(0)
    return (x * c) + (_rotate_half(x) * s)


def _math_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Явное математическое внимание без FlashAttention/MemEff SDPA.
    Обязательно для корректного create_graph=True при расчете R1/R2.
    q: (B, H, L_q, dh), k/v: (B, H, L_k, dh), attn_mask: (B, 1, 1, L_k) или совместимая аддитивная маска.
    """
    dh = q.shape[-1]
    scale = 1.0 / math.sqrt(float(dh))
    scores = torch.matmul(q, k.transpose(-2, -1)) * scale
    if attn_mask is not None:
        scores = scores + attn_mask.to(scores.dtype)
    probs = F.softmax(scores.float(), dim=-1).to(q.dtype)
    return torch.matmul(probs, v)


class DiscSwiGLU(nn.Module):
    """SwiGLU FFN без bias."""

    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.gate = nn.Linear(d_model, d_ff, bias=False)
        self.up = nn.Linear(d_model, d_ff, bias=False)
        self.down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class DiscPromptBlock(nn.Module):
    """Bidirectional Self-Attention + SwiGLU для контекстуализации промпта в критике."""

    def __init__(self, d_model: int = 256, n_heads: int = 4, d_ff: int = 512):
        super().__init__()
        self.n_heads = int(n_heads)
        self.head_dim = d_model // self.n_heads
        self.norm1 = DiscRMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.q_norm = DiscRMSNorm(self.head_dim)
        self.k_norm = DiscRMSNorm(self.head_dim)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        self.norm2 = DiscRMSNorm(d_model)
        self.ffn = DiscSwiGLU(d_model, d_ff)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, L, D = x.shape
        H, dh = self.n_heads, self.head_dim

        h = self.norm1(x)
        qkv = self.qkv(h).view(B, L, 3, H, dh).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = _apply_rope_1d(self.q_norm(q), cos, sin)
        k = _apply_rope_1d(self.k_norm(k), cos, sin)
        attn = _math_attention(q, k, v, attn_mask=attn_mask)
        attn = attn.permute(0, 2, 1, 3).reshape(B, L, D)
        x = x + self.o_proj(attn)

        x = x + self.ffn(self.norm2(x))
        return x


class DiscAnswerBlock(nn.Module):
    """Блок критика для ответа: Bidirectional SA (1D RoPE) + CA к H_prompt + SwiGLU."""

    def __init__(self, d_model: int = 256, n_heads: int = 4, d_ff: int = 512):
        super().__init__()
        self.n_heads = int(n_heads)
        self.head_dim = d_model // self.n_heads

        # Self-Attention
        self.norm_sa = DiscRMSNorm(d_model)
        self.sa_qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.sa_q_norm = DiscRMSNorm(self.head_dim)
        self.sa_k_norm = DiscRMSNorm(self.head_dim)
        self.sa_o = nn.Linear(d_model, d_model, bias=False)

        # Cross-Attention к промпту (без RoPE)
        self.norm_ca = DiscRMSNorm(d_model)
        self.ca_q = nn.Linear(d_model, d_model, bias=False)
        self.ca_kv = nn.Linear(d_model, 2 * d_model, bias=False)
        self.ca_q_norm = DiscRMSNorm(self.head_dim)
        self.ca_k_norm = DiscRMSNorm(self.head_dim)
        self.ca_o = nn.Linear(d_model, d_model, bias=False)

        # FFN
        self.norm_ffn = DiscRMSNorm(d_model)
        self.ffn = DiscSwiGLU(d_model, d_ff)

    def forward(
        self,
        x: torch.Tensor,
        h_prompt: torch.Tensor,
        cos_a: torch.Tensor,
        sin_a: torch.Tensor,
        prompt_attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, L_a, D = x.shape
        L_p = h_prompt.shape[1]
        H, dh = self.n_heads, self.head_dim

        # 1. Self-Attention по всему ответу
        h = self.norm_sa(x)
        qkv = self.sa_qkv(h).view(B, L_a, 3, H, dh).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = _apply_rope_1d(self.sa_q_norm(q), cos_a, sin_a)
        k = _apply_rope_1d(self.sa_k_norm(k), cos_a, sin_a)
        sa_out = _math_attention(q, k, v, attn_mask=None).permute(0, 2, 1, 3).reshape(B, L_a, D)
        x = x + self.sa_o(sa_out)

        # 2. Cross-Attention к контекстуализированному промпту (без RoPE)
        h2 = self.norm_ca(x)
        cq = self.ca_q_norm(self.ca_q(h2).view(B, L_a, H, dh).permute(0, 2, 1, 3))
        ckv = self.ca_kv(h_prompt).view(B, L_p, 2, H, dh).permute(2, 0, 3, 1, 4)
        ck, cv = self.ca_k_norm(ckv[0]), ckv[1]
        ca_out = _math_attention(cq, ck, cv, attn_mask=prompt_attn_mask).permute(0, 2, 1, 3).reshape(B, L_a, D)
        x = x + self.ca_o(ca_out)

        # 3. FFN
        x = x + self.ffn(self.norm_ffn(x))
        return x


class LatentPatchDiscriminator(nn.Module):
    """
    Чистый трансформерный латентный критик (~4.8M) без ручных геометрических признаков.
    Выдает поклеточные (patch_logits) и глобальный (global_logit) скоры.
    """

    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 4,
        d_ff: int = 512,
        num_layers: int = 4,
        prompt_layers: int = 1,
        input_noise_std: float = 0.02,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.input_noise_std = float(input_noise_std)

        self.register_buffer("steps_trained", torch.tensor(0, dtype=torch.long))

        self.ans_in = nn.Linear(1024, self.d_model, bias=True)
        self.ans_in_norm = DiscRMSNorm(self.d_model)
        self.prompt_in = nn.Linear(1024, self.d_model, bias=True)
        self.prompt_in_norm = DiscRMSNorm(self.d_model)

        self.rope = RotaryEmbedding1D(head_dim=self.head_dim, max_seq_len=256)

        self.prompt_blocks = nn.ModuleList(
            [DiscPromptBlock(self.d_model, self.n_heads, d_ff) for _ in range(int(prompt_layers))]
        )
        self.ans_blocks = nn.ModuleList(
            [DiscAnswerBlock(self.d_model, self.n_heads, d_ff) for _ in range(int(num_layers))]
        )

        self.final_norm = DiscRMSNorm(self.d_model)
        self.patch_head = nn.Linear(self.d_model, 1, bias=True)
        self.global_head = nn.Linear(self.d_model, 1, bias=True)

    def forward(
        self,
        V_ans: torch.Tensor,
        V_prompt: torch.Tensor,
        prompt_valid_mask: Optional[torch.Tensor] = None,
        add_noise: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        V_ans: (B, N_ans, 8, 128)
        V_prompt: (B, N_p, 8, 128)
        prompt_valid_mask: (B, N_p) bool
        """
        B, N_ans, K_a, D_a = V_ans.shape
        N_p = V_prompt.shape[1]

        x_ans = V_ans.reshape(B, N_ans, K_a * D_a)
        if add_noise and self.training and self.input_noise_std > 0.0:
            x_ans = x_ans + torch.randn_like(x_ans) * self.input_noise_std

        x_p = V_prompt.reshape(B, N_p, K_a * D_a)

        h_a = self.ans_in_norm(self.ans_in(x_ans))
        h_p = self.prompt_in_norm(self.prompt_in(x_p))

        prompt_attn_mask = None
        if prompt_valid_mask is not None:
            safe_mask = prompt_valid_mask.clone()
            empty_rows = ~safe_mask.any(dim=-1)
            if empty_rows.any():
                safe_mask[empty_rows, 0] = True
            prompt_attn_mask = torch.zeros(B, 1, 1, N_p, device=h_p.device, dtype=h_p.dtype)
            prompt_attn_mask = prompt_attn_mask.masked_fill(~safe_mask[:, None, None, :], -10000.0)

        cos_p, sin_p = self.rope(N_p, h_p.device)
        for blk in self.prompt_blocks:
            h_p = blk(h_p, cos_p, sin_p, attn_mask=prompt_attn_mask)

        cos_a, sin_a = self.rope(N_ans, h_a.device)
        for blk in self.ans_blocks:
            h_a = blk(h_a, h_p, cos_a, sin_a, prompt_attn_mask=prompt_attn_mask)

        h_out = self.final_norm(h_a)
        patch_logits = self.patch_head(h_out).squeeze(-1)         # (B, N_ans)
        global_logit = self.global_head(h_out.mean(dim=1)).squeeze(-1)  # (B,)
        return patch_logits.float(), global_logit.float()


def r3gan_disc_loss(
    d_real_p: torch.Tensor,
    d_real_g: torch.Tensor,
    d_fake_p: torch.Tensor,
    d_fake_g: torch.Tensor,
    d_wrong_p: Optional[torch.Tensor] = None,
    d_wrong_g: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Релятивистский GAN-лосс дискриминатора (RpGAN / R3GAN) с опциональными wrong-prompt негативами."""
    l_fake = 0.5 * F.softplus(-(d_real_p - d_fake_p)).mean() + 0.5 * F.softplus(-(d_real_g - d_fake_g)).mean()
    metrics: Dict[str, float] = {}
    if d_wrong_p is not None and d_wrong_g is not None:
        l_wrong = 0.5 * F.softplus(-(d_real_p - d_wrong_p)).mean() + 0.5 * F.softplus(-(d_real_g - d_wrong_g)).mean()
        loss = 0.7 * l_fake + 0.3 * l_wrong
        with torch.no_grad():
            metrics["d_wrong_acc"] = float((d_real_g > d_wrong_g).float().mean().item())
    else:
        loss = l_fake

    with torch.no_grad():
        acc_g = (d_real_g > d_fake_g).float().mean()
        acc_p = (d_real_p.mean(dim=-1) > d_fake_p.mean(dim=-1)).float().mean()
        metrics["d_acc"] = float((0.5 * (acc_g + acc_p)).item())
        gap_g = (d_real_g - d_fake_g).mean()
        gap_p = (d_real_p - d_fake_p).mean()
        metrics["d_gap"] = float((0.5 * (gap_g + gap_p)).item())
    return loss, metrics


def r3gan_gen_loss(
    d_fake_p: torch.Tensor,
    d_fake_g: torch.Tensor,
    d_real_p_det: torch.Tensor,
    d_real_g_det: torch.Tensor,
) -> torch.Tensor:
    """Релятивистский GAN-лосс генератора против замороженных логитов реала."""
    return 0.5 * F.softplus(-(d_fake_p - d_real_p_det)).mean() + 0.5 * F.softplus(-(d_fake_g - d_real_g_det)).mean()


def compute_r1_r2_penalty(
    disc: nn.Module,
    V_real_ans: torch.Tensor,
    V_fake_ans: torch.Tensor,
    V_prompt: torch.Tensor,
    prompt_valid_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, float, float]:
    """
    Совмещенный R1 + R2 градиентный штраф в строгом float32 (требует math attention).
    Возвращает (r1 + r2, r1_scalar, r2_scalar).
    """
    device_type = V_real_ans.device.type
    with torch.autocast(device_type=device_type, enabled=False):
        x_r = V_real_ans.detach().float().requires_grad_(True)
        x_f = V_fake_ans.detach().float().requires_grad_(True)
        vp = V_prompt.detach().float()

        rp, rg = disc(x_r, vp, prompt_valid_mask, add_noise=False)
        s_r = 0.5 * rp.mean(dim=-1) + 0.5 * rg
        g_r = torch.autograd.grad(outputs=s_r.sum(), inputs=x_r, create_graph=True, retain_graph=True)[0]
        r1 = g_r.pow(2).reshape(x_r.shape[0], -1).sum(dim=-1).mean()

        fp, fg = disc(x_f, vp, prompt_valid_mask, add_noise=False)
        s_f = 0.5 * fp.mean(dim=-1) + 0.5 * fg
        g_f = torch.autograd.grad(outputs=s_f.sum(), inputs=x_f, create_graph=True, retain_graph=True)[0]
        r2 = g_f.pow(2).reshape(x_f.shape[0], -1).sum(dim=-1).mean()

    return r1 + r2, float(r1.detach().item()), float(r2.detach().item())


def compute_gen_geo_reg(
    V_gen_ans: torch.Tensor,
    V_real_ans: torch.Tensor,
    void_ref: torch.Tensor,
    detect_void_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Легкий геометрический регуляризатор сгенерированного холста (ортогональность + спектр диагонали Грама
    на не-VOID ячейках по эталону не-VOID ячеек реала).
    """
    v_gen_f = V_gen_ans.float()
    v_real_f = V_real_ans.detach().float()

    G_gen = torch.matmul(v_gen_f, v_gen_f.transpose(-2, -1))  # (B, N_ans, 8, 8)
    diag_g = torch.diagonal(G_gen, dim1=-2, dim2=-1)          # (B, N_ans, 8)
    g_frob_sq = (G_gen ** 2).sum(dim=(-2, -1))
    offdiag_sq = torch.clamp(g_frob_sq - (diag_g ** 2).sum(dim=-1), min=0.0)
    l_orth = (offdiag_sq / (g_frob_sq + 1e-8)).mean()

    with torch.no_grad():
        is_v_gen = detect_void_fn(v_gen_f.detach(), void_ref)
        is_v_real = detect_void_fn(v_real_f, void_ref)
        G_real = torch.matmul(v_real_f, v_real_f.transpose(-2, -1))
        diag_real = torch.diagonal(G_real, dim1=-2, dim2=-1)  # (B, N_ans, 8)
        content_real = ~is_v_real
        if bool(content_real.any().item()):
            target_diag = diag_real[content_real].mean(dim=0)  # (8,)
        else:
            target_diag = diag_real.mean(dim=(0, 1))           # (8,)

    content_mask = (~is_v_gen).float()
    c_sum = content_mask.sum()
    if float(c_sum.detach().item()) > 0.0:
        elem_spec = F.smooth_l1_loss(
            diag_g,
            target_diag.view(1, 1, 8).expand_as(diag_g),
            beta=0.05,
            reduction="none",
        ).mean(dim=-1)
        l_spec = (elem_spec * content_mask).sum() / c_sum.clamp(min=1.0)
    else:
        l_spec = v_gen_f.sum() * 0.0

    return l_orth, l_spec


def rollout_pure_noise_ode_diff(
    model: nn.Module,
    V_prompt: torch.Tensor,
    p_valid: torch.Tensor,
    sep_exp: torch.Tensor,
    n_canvas: int,
    num_steps: int,
    axis_shift_delta: float,
    sigma_noise: float,
    build_t_grid_fn: Callable[..., torch.Tensor],
    compute_axis_t_fn: Callable[..., torch.Tensor],
    radar_decoder: Optional[nn.Module] = None,
    compute_radar_fn: Optional[Callable[..., Optional[torch.Tensor]]] = None,
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.bfloat16,
    with_grad: bool = True,
) -> torch.Tensor:
    """
    Дифференцируемый ODE_euler rollout из полного шума t=1.0 -> 0 с gradient checkpointing
    по шагам (чтобы градиент доходил обратно до k=0).
    """
    B, _, K_ax, D_ax = sep_exp.shape
    N = int(n_canvas)
    device = V_prompt.device
    in_dtype = amp_dtype if use_amp else torch.float32
    sep_f = sep_exp[:, :1].float()
    vp_in = V_prompt.to(in_dtype)
    m_full = torch.ones(B, device=device, dtype=torch.float32)

    eps = torch.randn((B, N - 1, K_ax, D_ax), device=device, dtype=torch.float32) * float(sigma_noise)
    V_cur = torch.cat([sep_f, eps], dim=1)
    t_grid = build_t_grid_fn(int(num_steps), device=device, mode="sd3", shift=0.55)

    def _ode_step_fn(
        v_in: torch.Tensor,
        tm_arg: torch.Tensor,
        rk_arg: Optional[torch.Tensor],
        ratio_arg: torch.Tensor,
        is_final: bool,
    ) -> torch.Tensor:
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            v0_k, _, _ = model(
                V_t=v_in.to(in_dtype),
                t_mat=tm_arg,
                V_prompt=vp_in,
                prompt_valid_mask=p_valid,
                prompt_attn_mask=p_valid,
                m_prompt=m_full,
                radar_sigma=rk_arg,
                return_sink_weights=False,
            )
        v0_f = v0_k.float()
        if is_final:
            return torch.cat([sep_f, v0_f[:, 1:]], dim=1)
        return torch.cat([sep_f, v0_f[:, 1:] + ratio_arg * (v_in[:, 1:] - v0_f[:, 1:])], dim=1)

    for k in range(int(num_steps)):
        tc = float(t_grid[k].item())
        tn = float(t_grid[k + 1].item())
        is_final = tn <= 1e-6
        tm = torch.full((B, N), tc, device=device, dtype=torch.float32)
        tm[:, 0] = 0.0

        with torch.no_grad():
            rk = (
                compute_radar_fn(radar_decoder, V_cur.detach(), use_amp=use_amp, amp_dtype=amp_dtype)
                if (radar_decoder is not None and compute_radar_fn is not None)
                else None
            )

        tc_ax = compute_axis_t_fn(
            torch.tensor(tc, device=device, dtype=torch.float32), delta=float(axis_shift_delta)
        ).view(1, 1, K_ax, 1).clamp(min=1e-4)
        tn_ax = compute_axis_t_fn(
            torch.tensor(tn, device=device, dtype=torch.float32), delta=float(axis_shift_delta)
        ).view(1, 1, K_ax, 1)
        ratio_ax = tn_ax / tc_ax

        if with_grad:
            V_cur = torch.utils.checkpoint.checkpoint(
                _ode_step_fn, V_cur, tm, rk, ratio_ax, is_final, use_reentrant=False
            )
        else:
            with torch.no_grad():
                V_cur = _ode_step_fn(V_cur, tm, rk, ratio_ax, is_final)

    return V_cur
