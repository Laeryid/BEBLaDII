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
from typing import Any, Callable, Dict, List, Optional, Tuple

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
        use_math_attn: bool = False,
    ) -> torch.Tensor:
        B, L, D = x.shape
        H, dh = self.n_heads, self.head_dim

        h = self.norm1(x)
        qkv = self.qkv(h).view(B, L, 3, H, dh).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = _apply_rope_1d(self.q_norm(q), cos, sin)
        k = _apply_rope_1d(self.k_norm(k), cos, sin)
        if use_math_attn:
            attn = _math_attention(q, k, v, attn_mask=attn_mask)
        else:
            sdpa_mask = attn_mask.to(q.dtype) if attn_mask is not None else None
            attn = F.scaled_dot_product_attention(q, k, v, attn_mask=sdpa_mask)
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
        use_math_attn: bool = False,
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
        if use_math_attn:
            sa_raw = _math_attention(q, k, v, attn_mask=None)
        else:
            sa_raw = F.scaled_dot_product_attention(q, k, v, attn_mask=None)
        sa_out = sa_raw.permute(0, 2, 1, 3).reshape(B, L_a, D)
        x = x + self.sa_o(sa_out)

        # 2. Cross-Attention к контекстуализированному промпту (без RoPE)
        h2 = self.norm_ca(x)
        cq = self.ca_q_norm(self.ca_q(h2).view(B, L_a, H, dh).permute(0, 2, 1, 3))
        ckv = self.ca_kv(h_prompt).view(B, L_p, 2, H, dh).permute(2, 0, 3, 1, 4)
        ck, cv = self.ca_k_norm(ckv[0]), ckv[1]
        if use_math_attn:
            ca_raw = _math_attention(cq, ck, cv, attn_mask=prompt_attn_mask)
        else:
            sdpa_mask = prompt_attn_mask.to(cq.dtype) if prompt_attn_mask is not None else None
            ca_raw = F.scaled_dot_product_attention(cq, ck, cv, attn_mask=sdpa_mask)
        ca_out = ca_raw.permute(0, 2, 1, 3).reshape(B, L_a, D)
        x = x + self.ca_o(ca_out)

        # 3. FFN
        x = x + self.ffn(self.norm_ffn(x))
        return x


class AttentionPool1D(nn.Module):
    """Обучаемый Attention Pooling по последовательности (устойчив к длине VOID-хвоста)."""

    def __init__(self, d_model: int):
        super().__init__()
        self.norm = DiscRMSNorm(d_model)
        self.score_proj = nn.Linear(d_model, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.score_proj(self.norm(x)).float().squeeze(-1)  # (B, L)
        weights = F.softmax(logits, dim=-1).to(x.dtype)
        return (x * weights.unsqueeze(-1)).sum(dim=1)


class LatentPatchDiscriminator(nn.Module):
    """
    Полноценный трансформерный латентный смысловой критик (~14.5M по умолчанию) поверх Gr(8, 128)
    без декодера и без ручных геометрических признаков.
    Выдает поклеточные (patch_logits) и глобальный (global_logit через AttentionPool1D) скоры.
    """

    def __init__(
        self,
        d_model: int = 384,
        n_heads: int = 6,
        d_ff: int = 1024,
        num_layers: int = 6,
        prompt_layers: int = 2,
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
        self.global_pool = AttentionPool1D(self.d_model)
        self.global_head = nn.Linear(self.d_model, 1, bias=True)

    def forward(
        self,
        V_ans: torch.Tensor,
        V_prompt: torch.Tensor,
        prompt_valid_mask: Optional[torch.Tensor] = None,
        add_noise: bool = False,
        use_math_attn: bool = False,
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
            h_p = blk(h_p, cos_p, sin_p, attn_mask=prompt_attn_mask, use_math_attn=use_math_attn)

        cos_a, sin_a = self.rope(N_ans, h_a.device)
        for blk in self.ans_blocks:
            h_a = blk(h_a, h_p, cos_a, sin_a, prompt_attn_mask=prompt_attn_mask, use_math_attn=use_math_attn)

        h_out = self.final_norm(h_a)
        patch_logits = self.patch_head(h_out).squeeze(-1)                # (B, N_ans)
        global_logit = self.global_head(self.global_pool(h_out)).squeeze(-1)  # (B,)
        return patch_logits.float(), global_logit.float()


class AdaptiveDiscController:
    """
    Адаптивный контроллер дискриминатора (ADA-style + Hysteresis Freeze-D, ADR 158):
      - Отслеживает EMA вероятности p(D_real > D_fake) = sigmoid(d_real - d_fake).
      - Держит D в рабочем коридоре [target_low, target_high] (по умолчанию [0.65, 0.80]),
        плавно снижая lr_D при перевесе D и возвращая при отставании.
      - При сильном перевесе (ema_p_fake > target_high) плавно режет вес fake-терма
        в r3gan_disc_loss до fake_min_weight (0.05).
      - Hysteresis Freeze-D (freeze_high > 0):
          * При ema_p_fake >= freeze_high (по умолчанию 0.85) ПОЛНОСТЬЮ замораживает обновления D
            (d_paused = True, 0 шагов opt_disc.step()), пока ema_p_fake не опустится <= unfreeze_low (0.70).
          * Страховка max_pause_g_steps (по умолчанию 150): если G сделал >= max_pause_g_steps
            GAN-шагов при замороженном D, временно снимает паузу на 1 проверочный шаг D
            (чтобы G не эксплуатировал полностью статичного критика).
    """

    def __init__(
        self,
        enabled: bool = True,
        target_low: float = 0.65,
        target_high: float = 0.80,
        gate_high: float = 0.88,
        ema_beta: float = 0.90,
        min_lr_mult: float = 0.05,
        max_lr_mult: float = 1.0,
        step_down: float = 0.92,
        step_up: float = 1.05,
        base_fake_weight: float = 0.45,
        min_fake_weight: float = 0.05,
        freeze_high: float = 0.85,
        unfreeze_low: float = 0.70,
        max_pause_g_steps: int = 150,
    ) -> None:
        self.enabled = bool(enabled)
        self.target_low = float(target_low)
        self.target_high = float(target_high)
        self.gate_high = float(max(gate_high, target_high + 1e-3))
        self.ema_beta = float(ema_beta)
        self.min_lr_mult = float(min_lr_mult)
        self.max_lr_mult = float(max_lr_mult)
        self.step_down = float(step_down)
        self.step_up = float(step_up)
        self.base_fake_weight = float(base_fake_weight)
        self.min_fake_weight = float(min_fake_weight)
        self.freeze_high = float(freeze_high)
        self.unfreeze_low = float(min(unfreeze_low, freeze_high - 0.02)) if freeze_high > 0.0 else 0.0
        self.max_pause_g_steps = max(0, int(max_pause_g_steps))

        self.ema_p_fake: float = 0.5
        self.lr_mult: float = 1.0
        self.updates: int = 0
        self.d_paused: bool = False
        self.pause_g_steps: int = 0
        self.pause_events: int = 0

    def is_paused(self) -> bool:
        return bool(self.enabled and self.freeze_high > 0.0 and self.d_paused)

    def get_fake_weight(self) -> float:
        if not self.enabled or self.updates == 0:
            return self.base_fake_weight
        if self.ema_p_fake <= self.target_high:
            return self.base_fake_weight
        if self.ema_p_fake >= self.gate_high:
            return self.min_fake_weight
        frac = (self.ema_p_fake - self.target_high) / (self.gate_high - self.target_high)
        return self.base_fake_weight + frac * (self.min_fake_weight - self.base_fake_weight)

    def update(self, p_fake: float) -> Tuple[float, float]:
        p_val = float(max(0.0, min(1.0, p_fake)))
        if self.updates == 0:
            self.ema_p_fake = p_val
        else:
            self.ema_p_fake = self.ema_beta * self.ema_p_fake + (1.0 - self.ema_beta) * p_val
        self.updates += 1
        if self.enabled:
            if self.ema_p_fake > self.target_high:
                self.lr_mult = max(self.min_lr_mult, self.lr_mult * self.step_down)
            elif self.ema_p_fake < self.target_low:
                self.lr_mult = min(self.max_lr_mult, self.lr_mult * self.step_up)

            if self.freeze_high > 0.0:
                if (not self.d_paused) and self.ema_p_fake >= self.freeze_high:
                    self.d_paused = True
                    self.pause_g_steps = 0
                    self.pause_events += 1
                elif self.d_paused and self.ema_p_fake <= self.unfreeze_low:
                    self.d_paused = False
                    self.pause_g_steps = 0
        return self.lr_mult, self.ema_p_fake

    def step_gen_while_paused(self) -> bool:
        """
        Учитывает шаг G при замороженном D.
        Возвращает True, если сработал защитный потолок max_pause_g_steps и пауза временно снята.
        """
        if not self.is_paused():
            return False
        self.pause_g_steps += 1
        if self.max_pause_g_steps > 0 and self.pause_g_steps >= self.max_pause_g_steps:
            self.d_paused = False
            self.pause_g_steps = 0
            return True
        return False

    def apply_lr(self, opt_disc: torch.optim.Optimizer, base_lr: float) -> float:
        eff_lr = float(base_lr) * (self.lr_mult if self.enabled else 1.0)
        for pg in opt_disc.param_groups:
            pg["lr"] = eff_lr
        return eff_lr

    def state_dict(self) -> Dict[str, Any]:
        return {
            "ema_p_fake": float(self.ema_p_fake),
            "lr_mult": float(self.lr_mult),
            "updates": int(self.updates),
            "d_paused": bool(self.d_paused),
            "pause_g_steps": int(self.pause_g_steps),
            "pause_events": int(self.pause_events),
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        if not isinstance(state, dict):
            return
        if "ema_p_fake" in state:
            self.ema_p_fake = float(state["ema_p_fake"])
        if "lr_mult" in state:
            self.lr_mult = float(max(self.min_lr_mult, min(self.max_lr_mult, float(state["lr_mult"]))))
        if "updates" in state:
            self.updates = int(state["updates"])
        if "d_paused" in state:
            self.d_paused = bool(state["d_paused"])
        elif self.enabled and self.freeze_high > 0.0 and self.updates > 0 and self.ema_p_fake >= self.freeze_high:
            # При возобновлении из старого чекпоинта (до Stage 3d), где D уже перегнал G, сразу ставим на паузу.
            self.d_paused = True
        if "pause_g_steps" in state:
            self.pause_g_steps = int(state["pause_g_steps"])
        if "pause_events" in state:
            self.pause_events = int(state["pause_events"])


class CriticReadinessGate:
    """
    Metric-gated шлюз включения критика (без жёсткого числа шагов warmup):
      - Пока ready == False: критик учится независимо ТОЛЬКО на реальных данных и смысловых
        негативах (wrong_prompt, mix, shuffle, repeat, blur), генератор не получает GAN-градиента.
      - Как только EMA-точности по всем 4 смысловым задачам держатся >= порогов подряд
        streak_required обновлений D, шлюз открывается (ready = True) и генератор плавно
        (линейный ramp за ramp_steps обновлений G) подключается к критику + Mode-Seeking.
    """

    def __init__(
        self,
        enabled: bool = True,
        thr_wrong: float = 0.72,
        thr_mix: float = 0.75,
        thr_shuf: float = 0.72,
        thr_rep: float = 0.80,
        ema_beta: float = 0.95,
        streak_required: int = 15,
        ramp_steps: int = 100,
    ) -> None:
        self.enabled = bool(enabled)
        self.thr_wrong = float(thr_wrong)
        self.thr_mix = float(thr_mix)
        self.thr_shuf = float(thr_shuf)
        self.thr_rep = float(thr_rep)
        self.ema_beta = float(ema_beta)
        self.streak_required = max(1, int(streak_required))
        self.ramp_steps = max(1, int(ramp_steps))

        self.ema_wrong: float = 0.50
        self.ema_mix: float = 0.50
        self.ema_shuf: float = 0.50
        self.ema_rep: float = 0.50
        self.streak: int = 0
        self.ready: bool = not self.enabled
        self.post_gate_g_steps: int = 0
        self.updates: int = 0

    def update(self, metrics: Dict[str, float]) -> bool:
        """Обновляет EMA смысловых точностей. Возвращает True, если шлюз только что открылся."""
        b = self.ema_beta
        if "d_wrong_acc" in metrics:
            self.ema_wrong = b * self.ema_wrong + (1.0 - b) * float(metrics["d_wrong_acc"])
        if "d_mix_acc" in metrics:
            self.ema_mix = b * self.ema_mix + (1.0 - b) * float(metrics["d_mix_acc"])
        if "d_shuf_acc" in metrics:
            self.ema_shuf = b * self.ema_shuf + (1.0 - b) * float(metrics["d_shuf_acc"])
        if "d_rep_acc" in metrics:
            self.ema_rep = b * self.ema_rep + (1.0 - b) * float(metrics["d_rep_acc"])
        self.updates += 1

        if self.ready or not self.enabled:
            self.ready = True
            return False

        avg_sem = (
            0.35 * self.ema_wrong
            + 0.25 * self.ema_mix
            + 0.20 * self.ema_shuf
            + 0.20 * self.ema_rep
        )
        thr_avg = (
            0.35 * self.thr_wrong
            + 0.25 * self.thr_mix
            + 0.20 * self.thr_shuf
            + 0.20 * self.thr_rep
        )
        passed = (
            avg_sem >= thr_avg
            and self.ema_wrong >= min(self.thr_wrong, 0.70)
            and self.ema_mix >= min(self.thr_mix, 0.65)
            and self.ema_shuf >= min(self.thr_shuf, 0.58)
            and self.ema_rep >= min(self.thr_rep, 0.75)
        )
        if passed:
            self.streak += 1
            if self.streak >= self.streak_required:
                self.ready = True
                return True
        else:
            self.streak = 0
        return False

    def get_g_scale(self) -> float:
        if not self.ready:
            return 0.0
        if not self.enabled:
            return 1.0
        return float(min(1.0, max(0.05, float(self.post_gate_g_steps + 1) / float(self.ramp_steps))))

    def step_gen(self) -> None:
        if self.ready:
            self.post_gate_g_steps += 1

    def state_dict(self) -> Dict[str, Any]:
        return {
            "ema_wrong": float(self.ema_wrong),
            "ema_mix": float(self.ema_mix),
            "ema_shuf": float(self.ema_shuf),
            "ema_rep": float(self.ema_rep),
            "streak": int(self.streak),
            "ready": bool(self.ready),
            "post_gate_g_steps": int(self.post_gate_g_steps),
            "updates": int(self.updates),
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        if not isinstance(state, dict):
            return
        if "ema_wrong" in state:
            self.ema_wrong = float(state["ema_wrong"])
        if "ema_mix" in state:
            self.ema_mix = float(state["ema_mix"])
        if "ema_shuf" in state:
            self.ema_shuf = float(state["ema_shuf"])
        if "ema_rep" in state:
            self.ema_rep = float(state["ema_rep"])
        if "streak" in state:
            self.streak = int(state["streak"])
        if "ready" in state:
            self.ready = bool(state["ready"]) or (not self.enabled)
        if "post_gate_g_steps" in state:
            self.post_gate_g_steps = int(state["post_gate_g_steps"])
        if "updates" in state:
            self.updates = int(state["updates"])


def r3gan_disc_loss(
    d_real_p: torch.Tensor,
    d_real_g: torch.Tensor,
    d_fake_p: Optional[torch.Tensor] = None,
    d_fake_g: Optional[torch.Tensor] = None,
    d_wrong_p: Optional[torch.Tensor] = None,
    d_wrong_g: Optional[torch.Tensor] = None,
    d_real_full_p: Optional[torch.Tensor] = None,
    d_real_full_g: Optional[torch.Tensor] = None,
    d_mix_p: Optional[torch.Tensor] = None,
    d_mix_g: Optional[torch.Tensor] = None,
    mix_valid: Optional[torch.Tensor] = None,
    d_shuf_p: Optional[torch.Tensor] = None,
    d_shuf_g: Optional[torch.Tensor] = None,
    shuf_valid: Optional[torch.Tensor] = None,
    d_rep_p: Optional[torch.Tensor] = None,
    d_rep_g: Optional[torch.Tensor] = None,
    rep_valid: Optional[torch.Tensor] = None,
    d_blur_p: Optional[torch.Tensor] = None,
    d_blur_g: Optional[torch.Tensor] = None,
    blur_valid: Optional[torch.Tensor] = None,
    w_fake: float = 0.45,
    w_wrong: float = 0.35,
    w_mix: float = 0.10,
    w_shuf: float = 0.10,
    w_rep: float = 0.10,
    w_blur: float = 0.10,
    loss_type: str = "rp_softplus",
    hinge_margin: float = 2.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Релятивистский GAN-лосс дискриминатора (RpGAN / R3GAN или Relativistic Hinge GAN, ADR 159) с поддержкой:
      - fake (генератор)
      - wrong_prompt (чужой промпт)
      - mix (подмена фрагментов от другого примера батча — чистота языка/темы)
      - shuf (перестановка контентных блоков — локальный синтаксис)
      - rep / blur
    При loss_type="rp_hinge" градиент по каждой паре обнуляется при достижении зазора >= hinge_margin
    (по умолчанию 2.0: sigmoid(2.0)=0.88 > freeze_high=0.85), не позволяя лёгким задачам (blur/fake)
    раздувать логиты до +-7 и вытеснять семантику (wrong/mix/shuf).
    """
    rp_full = d_real_full_p if d_real_full_p is not None else d_real_p
    rg_full = d_real_full_g if d_real_full_g is not None else d_real_g
    use_hinge = str(loss_type).lower() in ("rp_hinge", "hinge")
    margin = float(hinge_margin)

    def _rp_pair(
        rp: torch.Tensor,
        rg: torch.Tensor,
        np_: torch.Tensor,
        ng: torch.Tensor,
        valid: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, float]:
        if use_hinge:
            per_p = F.relu(margin - (rp - np_)).mean(dim=-1)
            per_g = F.relu(margin - (rg - ng))
        else:
            per_p = F.softplus(-(rp - np_)).mean(dim=-1)
            per_g = F.softplus(-(rg - ng))
        per_ex = 0.5 * per_p + 0.5 * per_g
        with torch.no_grad():
            score_r = 0.5 * rp.mean(dim=-1) + 0.5 * rg
            score_n = 0.5 * np_.mean(dim=-1) + 0.5 * ng
            acc_vec = (score_r > score_n).float()
        if valid is not None:
            v = valid.bool()
            if bool(v.any().item()):
                return per_ex[v].mean(), float(acc_vec[v].mean().item())
            return per_ex.sum() * 0.0, 0.0
        return per_ex.mean(), float(acc_vec.mean().item())

    terms: List[Tuple[float, torch.Tensor]] = []
    metrics: Dict[str, float] = {}

    if d_fake_p is not None and d_fake_g is not None:
        l_fake, _ = _rp_pair(d_real_p, d_real_g, d_fake_p, d_fake_g)
        if float(w_fake) > 0.0:
            terms.append((float(w_fake), l_fake))
        with torch.no_grad():
            acc_g = (d_real_g > d_fake_g).float().mean()
            acc_p = (d_real_p.mean(dim=-1) > d_fake_p.mean(dim=-1)).float().mean()
            metrics["d_acc"] = float((0.5 * (acc_g + acc_p)).item())
            p_g = torch.sigmoid(d_real_g - d_fake_g).mean()
            p_p = torch.sigmoid(d_real_p.mean(dim=-1) - d_fake_p.mean(dim=-1)).mean()
            metrics["d_p_fake"] = float((0.5 * (p_g + p_p)).item())
            gap_g = (d_real_g - d_fake_g).mean()
            gap_p = (d_real_p - d_fake_p).mean()
            metrics["d_gap"] = float((0.5 * (gap_g + gap_p)).item())

    if d_wrong_p is not None and d_wrong_g is not None:
        l_wrong, w_acc = _rp_pair(rp_full, rg_full, d_wrong_p, d_wrong_g)
        if float(w_wrong) > 0.0:
            terms.append((float(w_wrong), l_wrong))
        metrics["d_wrong_acc"] = w_acc

    if d_mix_p is not None and d_mix_g is not None:
        if mix_valid is None or bool(mix_valid.any().item()):
            l_mix, m_acc = _rp_pair(rp_full, rg_full, d_mix_p, d_mix_g, valid=mix_valid)
            if float(w_mix) > 0.0:
                terms.append((float(w_mix), l_mix))
            metrics["d_mix_acc"] = m_acc

    if d_shuf_p is not None and d_shuf_g is not None:
        if shuf_valid is None or bool(shuf_valid.any().item()):
            l_shuf, s_acc = _rp_pair(rp_full, rg_full, d_shuf_p, d_shuf_g, valid=shuf_valid)
            if float(w_shuf) > 0.0:
                terms.append((float(w_shuf), l_shuf))
            metrics["d_shuf_acc"] = s_acc

    if d_rep_p is not None and d_rep_g is not None:
        if rep_valid is None or bool(rep_valid.any().item()):
            l_rep, r_acc = _rp_pair(rp_full, rg_full, d_rep_p, d_rep_g, valid=rep_valid)
            if float(w_rep) > 0.0:
                terms.append((float(w_rep), l_rep))
            metrics["d_rep_acc"] = r_acc

    if d_blur_p is not None and d_blur_g is not None:
        if blur_valid is None or bool(blur_valid.any().item()):
            l_blur, b_acc = _rp_pair(rp_full, rg_full, d_blur_p, d_blur_g, valid=blur_valid)
            if float(w_blur) > 0.0:
                terms.append((float(w_blur), l_blur))
            metrics["d_blur_acc"] = b_acc

    if not terms:
        zero = rp_full.sum() * 0.0
        return zero, metrics

    total_w = sum(w for w, _ in terms)
    loss = sum((w / total_w) * t for w, t in terms)
    return loss, metrics


def r3gan_gen_loss(
    d_fake_p: torch.Tensor,
    d_fake_g: torch.Tensor,
    d_real_p_det: torch.Tensor,
    d_real_g_det: torch.Tensor,
    loss_type: str = "rp_softplus",
    hinge_margin: float = 2.0,
) -> torch.Tensor:
    """Релятивистский GAN-лосс генератора против замороженных логитов реала (RpSoftplus или RpHinge)."""
    if str(loss_type).lower() in ("rp_hinge", "hinge"):
        m = float(hinge_margin)
        return (
            0.5 * F.relu(m - (d_fake_p - d_real_p_det)).mean()
            + 0.5 * F.relu(m - (d_fake_g - d_real_g_det)).mean()
        )
    return 0.5 * F.softplus(-(d_fake_p - d_real_p_det)).mean() + 0.5 * F.softplus(-(d_fake_g - d_real_g_det)).mean()


def compute_r1_r2_penalty(
    disc: nn.Module,
    V_real_ans: torch.Tensor,
    V_fake_ans: Optional[torch.Tensor],
    V_prompt: torch.Tensor,
    prompt_valid_mask: Optional[torch.Tensor] = None,
    max_batch: int = 4,
) -> Tuple[torch.Tensor, float, float]:
    """
    Совмещенный R1 + R2 градиентный штраф в строгом float32 (требует math attention).
    Если V_fake_ans is None (Фаза A до открытия Gate), считается только R1 на реальных латентах.
    Возвращает (r1 + r2, r1_scalar, r2_scalar).
    """
    device_type = V_real_ans.device.type
    B_r = min(int(max_batch), int(V_real_ans.shape[0]))
    with torch.autocast(device_type=device_type, enabled=False):
        x_r = V_real_ans[:B_r].detach().float().requires_grad_(True)
        vp_r = V_prompt[:B_r].detach().float()
        pm_r = prompt_valid_mask[:B_r] if prompt_valid_mask is not None else None

        rp, rg = disc(x_r, vp_r, pm_r, add_noise=False, use_math_attn=True)
        s_r = 0.5 * rp.mean(dim=-1) + 0.5 * rg
        g_r = torch.autograd.grad(outputs=s_r.sum(), inputs=x_r, create_graph=True, retain_graph=True)[0]
        r1 = g_r.pow(2).reshape(B_r, -1).sum(dim=-1).mean()

        if V_fake_ans is not None and int(V_fake_ans.shape[0]) > 0:
            B_f = min(B_r, int(V_fake_ans.shape[0]))
            x_f = V_fake_ans[:B_f].detach().float().requires_grad_(True)
            vp_f = V_prompt[:B_f].detach().float()
            pm_f = prompt_valid_mask[:B_f] if prompt_valid_mask is not None else None

            fp, fg = disc(x_f, vp_f, pm_f, add_noise=False, use_math_attn=True)
            s_f = 0.5 * fp.mean(dim=-1) + 0.5 * fg
            g_f = torch.autograd.grad(outputs=s_f.sum(), inputs=x_f, create_graph=True, retain_graph=True)[0]
            r2 = g_f.pow(2).reshape(B_f, -1).sum(dim=-1).mean()
        else:
            r2 = r1.sum() * 0.0

    return r1 + r2, float(r1.detach().item()), float(r2.detach().item())


def compute_gen_radar_loss(
    decoder: Optional[nn.Module],
    V_gen_ans: torch.Tensor,
    void_vec: torch.Tensor,
    detect_void_mask_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    target_rad: float = 0.05,
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> Tuple[torch.Tensor, float]:
    """
    Manifold Anchor (Stage 3d, ADR 158): дифференцируемый margin-штраф NoiseRadarHead
    на сгенерированный холст V_gen_ans (B, N_ans, 8, 128).
    Удерживает одношаговую генерацию на многообразии валидных концептов (sigma_cell <= target_rad),
    не пуская G в off-manifold (<pad> / битые UTF-8 байты).
    Градиент идёт через decode_stage1 (eigvals + h_cell) -> cell_mlp, без графа через 131K-словарь.
    """
    zero = V_gen_ans.sum() * 0.0
    if (
        decoder is None
        or not hasattr(decoder, "estimate_noise")
        or getattr(decoder, "noise_radar", None) is None
    ):
        return zero, 0.0

    dec_dtype = next(decoder.parameters()).dtype
    v_in = V_gen_ans.to(dtype=amp_dtype if use_amp else dec_dtype)
    with torch.autocast(device_type=V_gen_ans.device.type, dtype=amp_dtype, enabled=use_amp):
        sigma_cell_hat, _, radar_dict = decoder.estimate_noise(v_in)

    sigma_f32 = sigma_cell_hat.float()
    with torch.no_grad():
        non_void = ~detect_void_mask_fn(V_gen_ans.detach().float(), void_vec)

    # Штрафуем в пространстве логитов (sigma_cell_logits), чтобы не было затухания градиента sigmoid
    # при сильном уходе с многообразия (sigma_cell_hat -> 1.0).
    t_rad = float(min(0.95, max(1e-3, target_rad)))
    if isinstance(radar_dict, dict) and "sigma_cell_logits" in radar_dict:
        target_logit = math.log(t_rad / (1.0 - t_rad))
        excess = 0.25 * F.relu(radar_dict["sigma_cell_logits"].float() - target_logit)
    else:
        excess = F.relu(sigma_f32 - t_rad)

    if bool(non_void.any().item()):
        loss = excess[non_void].mean()
        mean_rad = float(sigma_f32.detach()[non_void].mean().item())
    else:
        loss = excess.mean()
        mean_rad = float(sigma_f32.detach().mean().item())
    return loss, mean_rad


def compute_mode_seeking_loss(
    V_gen_1: torch.Tensor,
    V_gen_2: torch.Tensor,
    void_ref: torch.Tensor,
    detect_void_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    target_sim: float = 0.35,
) -> Tuple[torch.Tensor, float]:
    """
    Mode-Seeking регуляризатор для t=1.0:
    штрафует сходство SimGr(G(eps1), G(eps2)) выше target_sim на объединённой не-VOID области,
    чтобы заставить генератор реально опираться на стартовый шум eps вместо коллапса в G(prompt).
    """
    v1 = V_gen_1.float()
    v2 = V_gen_2.float()
    g1 = torch.matmul(v1, v1.transpose(-2, -1))
    g2 = torch.matmul(v2, v2.transpose(-2, -1))
    n1 = torch.sqrt((g1 ** 2).sum(dim=(-2, -1)) + 1e-12)
    n2 = torch.sqrt((g2 ** 2).sum(dim=(-2, -1)) + 1e-12)
    cross = torch.matmul(v1, v2.transpose(-2, -1))  # (B, N, 8, 8)
    sim_cell = (cross ** 2).sum(dim=(-2, -1)) / (n1 * n2 + 1e-8)  # (B, N) in [0, 1]

    with torch.no_grad():
        is_v1 = detect_void_fn(v1.detach(), void_ref)
        is_v2 = detect_void_fn(v2.detach(), void_ref)
        active = (~is_v1) | (~is_v2)

    if bool(active.any().item()):
        sim_mean = (sim_cell * active.float()).sum() / active.float().sum().clamp(min=1.0)
    else:
        sim_mean = sim_cell.mean()

    loss = F.relu(sim_mean - float(target_sim))
    return loss, float(sim_mean.detach().item())


@torch.no_grad()
def build_latent_mix_negative(
    V_real: torch.Tensor,
    i_last: torch.Tensor,
    mix_ratio_range: Tuple[float, float] = (0.35, 0.55),
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Подменяет 35-55% контентных ячеек Gr(8, 128) из другого примера батча."""
    B, n_cells = int(V_real.shape[0]), int(V_real.shape[1])
    V_mix = V_real.clone()
    valid = torch.zeros(B, device=V_real.device, dtype=torch.bool)
    if B < 2 or n_cells < 4:
        return V_mix, valid

    for b in range(B):
        shift = int(torch.randint(1, B, (1,), device=V_real.device).item()) if B > 2 else 1
        donor = (b + shift) % B
        c_lim = min(n_cells, int(i_last[b].item()), int(i_last[donor].item()))
        if c_lim < 4:
            continue
        ratio = float(mix_ratio_range[0]) + float(torch.rand(1, device=V_real.device).item()) * (
            float(mix_ratio_range[1]) - float(mix_ratio_range[0])
        )
        k_swap = max(1, min(c_lim - 1, int(round(c_lim * ratio))))
        perm = torch.randperm(c_lim, device=V_real.device)[:k_swap]
        V_mix[b, perm] = V_real[donor, perm]
        valid[b] = True
    return V_mix, valid


@torch.no_grad()
def build_latent_shuffle_negative(
    V_real: torch.Tensor,
    i_last: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Переставляет контентные ячейки Gr(8, 128) внутри ответа, не трогая VOID-хвост."""
    B, n_cells = int(V_real.shape[0]), int(V_real.shape[1])
    V_shuf = V_real.clone()
    valid = torch.zeros(B, device=V_real.device, dtype=torch.bool)
    if n_cells < 4:
        return V_shuf, valid

    for b in range(B):
        c_lim = min(n_cells, int(i_last[b].item()))
        if c_lim < 4:
            continue
        ref = torch.arange(c_lim, device=V_real.device)
        perm = torch.randperm(c_lim, device=V_real.device)
        if torch.equal(perm, ref):
            perm = torch.roll(ref, shifts=1, dims=0)
        V_shuf[b, :c_lim] = V_real[b, perm]
        valid[b] = True
    return V_shuf, valid


@torch.no_grad()
def build_latent_repeat_negative(
    V_real: torch.Tensor,
    i_last: torch.Tensor,
    full_canvas_prob: float = 0.40,
    noise_std: float = 0.02,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Заполняет контентную область (и с вероятностью full_canvas_prob весь холст) повторами 1-3 ячеек."""
    B, n_cells = int(V_real.shape[0]), int(V_real.shape[1])
    V_rep = V_real.clone()
    valid = torch.zeros(B, device=V_real.device, dtype=torch.bool)
    if n_cells < 4:
        return V_rep, valid

    for b in range(B):
        c_lim = min(n_cells, int(i_last[b].item()))
        if c_lim < 3:
            continue
        k_src = int(torch.randint(1, min(4, c_lim), (1,), device=V_real.device).item())
        src_idx = torch.randperm(c_lim, device=V_real.device)[:k_src]
        donors = V_real[b, src_idx]
        fill_len = n_cells if (float(torch.rand(1, device=V_real.device).item()) < float(full_canvas_prob)) else c_lim
        pick = torch.randint(0, k_src, (fill_len,), device=V_real.device)
        filled = donors[pick]
        if noise_std > 0.0:
            filled = filled + torch.randn_like(filled) * float(noise_std)
        V_rep[b, :fill_len] = filled
        valid[b] = True
    return V_rep, valid


@torch.no_grad()
def build_latent_blur_negative(
    V_real: torch.Tensor,
    i_last: torch.Tensor,
    alpha_range: Tuple[float, float] = (0.55, 0.85),
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Барицентр-негатив: смешивает контентные ячейки с их средним по ответу с восстановлением
    нормы ячеек, чтобы D учился отличать чёткий концепт-план от размытого барицентра.
    """
    B, n_cells = int(V_real.shape[0]), int(V_real.shape[1])
    V_blur = V_real.clone()
    valid = torch.zeros(B, device=V_real.device, dtype=torch.bool)
    if n_cells < 4:
        return V_blur, valid

    for b in range(B):
        c_lim = min(n_cells, int(i_last[b].item()))
        if c_lim < 4:
            continue
        alpha = float(alpha_range[0]) + float(torch.rand(1, device=V_real.device).item()) * (
            float(alpha_range[1]) - float(alpha_range[0])
        )
        content = V_real[b, :c_lim].float()
        mean_cell = content.mean(dim=0, keepdim=True)
        mixed = (1.0 - alpha) * content + alpha * mean_cell
        orig_norm = content.flatten(1).norm(dim=-1, keepdim=True).clamp(min=1e-6)
        mix_norm = mixed.flatten(1).norm(dim=-1, keepdim=True).clamp(min=1e-6)
        mixed = mixed * (orig_norm / mix_norm).view(-1, 1, 1)
        V_blur[b, :c_lim] = mixed.to(V_real.dtype)
        valid[b] = True
    return V_blur, valid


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
    V_0_ans: Optional[torch.Tensor] = None,
    t_start: float = 1.0,
    add_noise_fn: Optional[Callable[..., torch.Tensor]] = None,
    cfg_scale: float = 1.0,
    detach_t_mid: Optional[float] = None,
) -> torch.Tensor:
    """
    Дифференцируемый ODE_euler rollout из t_start -> 0 (по умолчанию t_start=1.0, полный шум;
    при t_start < 1.0 и переданном V_0_ans — curriculum partial-noise rollout) с gradient checkpointing
    по шагам и опциональным CFG (uncond-ветка под no_grad для экономии VRAM и усиления cond-градиента).

    Если задан detach_t_mid in (0.05, 0.98) (Stage 3f, ADR 160 — 2-Step Detached Euler Rollout):
      - Шаг 0 (1.0 -> detach_t_mid) выполняется под torch.no_grad(), делая неполный Euler ODE шаг
        с тем же шумом eps_1: V_mid = v0_1 + (t_mid_ax / t_1_ax) * (V_1 - v0_1).
      - Шаг 1 (detach_t_mid -> 0.0) выполняется с with_grad (обучая модель исправлять и дожимать
        собственный черновик на t_mid в точности по геометрии инференса).
    """
    B, _, K_ax, D_ax = sep_exp.shape
    N = int(n_canvas)
    device = V_prompt.device
    in_dtype = amp_dtype if use_amp else torch.float32
    sep_f = sep_exp[:, :1].float()
    vp_in = V_prompt.to(in_dtype)
    m_full = torch.ones(B, device=device, dtype=torch.float32)
    m_zero = torch.zeros(B, device=device, dtype=torch.float32)
    p_zero = torch.zeros_like(p_valid)
    t_s = float(max(0.05, min(1.0, t_start)))
    cfg_val = float(cfg_scale)
    use_detach_twostep = detach_t_mid is not None and 0.05 < float(detach_t_mid) < 0.98

    eps_raw = torch.randn((B, N - 1, K_ax, D_ax), device=device, dtype=torch.float32)
    if use_detach_twostep:
        v_ans_init = eps_raw * float(sigma_noise)
        t_grid = torch.tensor([1.0, float(detach_t_mid), 0.0], device=device, dtype=torch.float32)
        eff_steps = 2
    elif t_s < 0.999 and V_0_ans is not None and add_noise_fn is not None:
        t_init = torch.full((B, N - 1), t_s, device=device, dtype=torch.float32)
        v_ans_init = add_noise_fn(
            V_0_ans.float(), t_init, eps_raw, delta=float(axis_shift_delta), sigma_noise=float(sigma_noise)
        )
        t_grid = build_t_grid_fn(int(num_steps), device=device, mode="sd3", shift=0.55) * t_s
        eff_steps = int(num_steps)
    else:
        v_ans_init = eps_raw * float(sigma_noise)
        t_grid = build_t_grid_fn(int(num_steps), device=device, mode="sd3", shift=0.55)
        eff_steps = int(num_steps)

    V_cur = torch.cat([sep_f, v_ans_init], dim=1)

    def _ode_step_fn(
        v_in: torch.Tensor,
        tm_arg: torch.Tensor,
        rk_arg: Optional[torch.Tensor],
        ratio_arg: torch.Tensor,
        is_final: bool,
        step_cfg: float,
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
        if abs(step_cfg - 1.0) > 1e-4:
            with torch.no_grad():
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    v0_u, _, _ = model(
                        V_t=v_in.detach().to(in_dtype),
                        t_mat=tm_arg,
                        V_prompt=vp_in,
                        prompt_valid_mask=p_valid,
                        prompt_attn_mask=p_zero,
                        m_prompt=m_zero,
                        radar_sigma=rk_arg,
                        return_sink_weights=False,
                    )
            v0_u_f = v0_u.float().detach()
            v0_f = v0_u_f + step_cfg * (v0_f - v0_u_f)
        if is_final:
            return torch.cat([sep_f, v0_f[:, 1:]], dim=1)
        return torch.cat([sep_f, v0_f[:, 1:] + ratio_arg * (v_in[:, 1:] - v0_f[:, 1:])], dim=1)

    for k in range(eff_steps):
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
        step_cfg = cfg_val if (abs(cfg_val - 1.0) > 1e-4 and 0.25 <= tc <= 0.95) else 1.0

        step_with_grad = bool(with_grad) and (not (use_detach_twostep and k == 0))
        if step_with_grad:
            V_cur = torch.utils.checkpoint.checkpoint(
                _ode_step_fn, V_cur, tm, rk, ratio_ax, is_final, step_cfg, use_reentrant=False
            )
        else:
            with torch.no_grad():
                V_cur = _ode_step_fn(V_cur, tm, rk, ratio_ax, is_final, step_cfg).detach()

    return V_cur


# ==============================================================================
# Projected Token Cross-Encoder R3GAN с TokenDepthDCA (ADR 151)
# ==============================================================================

@torch.no_grad()
def extract_prompt_token_features(
    encoder: nn.Module,
    prompt_ids: torch.Tensor,
    pad_token_id: int = 10,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Извлекает чистые эмбеддинги токенов промпта из encoder.embeddings (tied space R^1024)
    без искажений цикла Encoder->Decoder. Возвращает (h_prompt (B, L_p, 1024), prompt_tok_mask (B, L_p)).
    """
    raw_enc = getattr(encoder, "module", encoder)
    ids = prompt_ids
    if ids.ndim == 3:
        ids = ids.reshape(ids.shape[0], -1)
    safe_ids = torch.where(ids < 0, torch.full_like(ids, int(pad_token_id)), ids)
    h_p = raw_enc.embeddings(safe_ids)
    prompt_tok_mask = (ids >= 0) & (ids != int(pad_token_id))
    return h_p, prompt_tok_mask


def extract_decoder_token_features(
    decoder: nn.Module,
    V_ans: torch.Tensor,
    use_checkpoint: bool = False,
) -> torch.Tensor:
    """
    Проекция ячеек ответа V_ans (B, N_a, 8, 128) -> токенные состояния h_ans (B, 4*N_a, 1024)
    через замороженный GrassmannianDecoder (decode_stage1 + zero-noise cond bias + dec_smooth_layers
    + dec_final_norm), но БЕЗ NoiseRadarHead (131K dict_stats) и БЕЗ lm_head.
    """
    raw_dec = getattr(decoder, "module", decoder)
    dec_dtype = next(raw_dec.parameters()).dtype

    def _forward_dec_fast(v_in: torch.Tensor) -> torch.Tensor:
        v_work_in = v_in.to(dec_dtype)
        stage1 = raw_dec.decode_stage1(v_work_in)
        x = stage1["h_unpacked"]

        noise_cond_proj = getattr(raw_dec, "noise_cond_proj", None)
        if getattr(raw_dec, "enable_noise_radar", False) and noise_cond_proj is not None:
            cond_w_dtype = noise_cond_proj[0].weight.dtype
            zeros_sig = torch.zeros((1, 1, 1), device=x.device, dtype=cond_w_dtype)
            if cond_w_dtype == torch.float32:
                with torch.autocast(device_type=x.device.type, enabled=False):
                    cond0 = noise_cond_proj(zeros_sig.float()).to(x.dtype)
            else:
                cond0 = noise_cond_proj(zeros_sig).to(x.dtype)
            x = x + cond0

        cos_full, sin_full = raw_dec.rope(x, x.shape[1])
        for layer in raw_dec.dec_smooth_layers:
            x = layer(x, cos_full, sin_full)
        return raw_dec.dec_final_norm(x)

    if use_checkpoint and torch.is_grad_enabled() and V_ans.requires_grad:
        return torch.utils.checkpoint.checkpoint(_forward_dec_fast, V_ans, use_reentrant=False)
    return _forward_dec_fast(V_ans)


class MultiScaleConvStem1D(nn.Module):
    """Параллельные depthwise-separable 1D свёртки (k=3,5,9) для детекции n-грамм и стыков ячеек."""

    def __init__(self, d_model: int = 384):
        super().__init__()
        self.norm = DiscRMSNorm(d_model)
        self.conv3 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=d_model, bias=False)
        self.conv5 = nn.Conv1d(d_model, d_model, kernel_size=5, padding=2, groups=d_model, bias=False)
        self.conv9 = nn.Conv1d(d_model, d_model, kernel_size=9, padding=4, groups=d_model, bias=False)
        self.out_proj = nn.Linear(3 * d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor, valid_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if valid_mask is not None:
            m = valid_mask.unsqueeze(-1).to(x.dtype)
            x_in = x * m
        else:
            m = None
            x_in = x

        xt = self.norm(x_in).transpose(1, 2)  # (B, D, L)
        cat = torch.cat([self.conv3(xt), self.conv5(xt), self.conv9(xt)], dim=1).transpose(1, 2)
        delta = self.out_proj(F.silu(cat))
        if m is not None:
            delta = delta * m
        return x_in + delta


class TokenDepthDCA(nn.Module):
    """Выпуклый межслойный Depth-wise Attention (Attention Residuals) по стеку предыдущих слоёв."""

    def __init__(self, d_model: int, num_sources: int):
        super().__init__()
        self.d_model = int(d_model)
        self.num_sources = int(num_sources)
        self.norm = DiscRMSNorm(self.d_model)
        self.query = nn.Parameter(torch.zeros(self.d_model))
        init_b = torch.zeros(self.num_sources, dtype=torch.float32)
        init_b[-1] = 2.0
        self.source_bias = nn.Parameter(init_b)

    def forward(self, layers: List[torch.Tensor]) -> torch.Tensor:
        H = torch.stack(layers, dim=2)  # (B, L, S, D)
        Hn = self.norm(H)
        scores = (
            torch.einsum("blsd,d->bls", Hn.float(), self.query.float()) / math.sqrt(float(self.d_model))
            + self.source_bias.float().view(1, 1, -1)
        )
        weights = F.softmax(scores, dim=-1).to(H.dtype)
        return (H * weights.unsqueeze(-1)).sum(dim=2)


class CrossEncoderBlock(nn.Module):
    """Bidirectional Transformer-блок с 1D RoPE, QK-Norm, SwiGLU и переключением SDPA / math_attention."""

    def __init__(self, d_model: int = 384, n_heads: int = 6, d_ff: int = 1024):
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
        use_math_attn: bool = False,
    ) -> torch.Tensor:
        B, L, D = x.shape
        H, dh = self.n_heads, self.head_dim

        h = self.norm1(x)
        qkv = self.qkv(h).view(B, L, 3, H, dh).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = _apply_rope_1d(self.q_norm(q), cos, sin)
        k = _apply_rope_1d(self.k_norm(k), cos, sin)

        if use_math_attn:
            attn = _math_attention(q, k, v, attn_mask=attn_mask)
        else:
            sdpa_mask = attn_mask.to(q.dtype) if attn_mask is not None else None
            attn = F.scaled_dot_product_attention(q, k, v, attn_mask=sdpa_mask)

        attn = attn.permute(0, 2, 1, 3).reshape(B, L, D)
        x = x + self.o_proj(attn)
        x = x + self.ffn(self.norm2(x))
        return x


class ProjectedTokenDiscriminator(nn.Module):
    """
    Projected Token Cross-Encoder R3GAN-дискриминатор поверх общего tied-пространства R^1024:
      - h_prompt: encoder.embeddings(prompt_ids)
      - h_ans:    decoder без lm_head и без 131K NoiseRadarHead
      - Общая входная проекция + Multi-Scale 1D Conv Stem (k=3,5,9)
      - 4 слоя Bidirectional Cross-Encoder с TokenDepthDCA и двумя специализированными головами.
    """

    def __init__(
        self,
        in_dim: int = 1024,
        d_model: int = 384,
        n_heads: int = 6,
        d_ff: int = 1024,
        num_layers: int = 4,
        input_noise_std: float = 0.02,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.num_layers = int(num_layers)
        self.input_noise_std = float(input_noise_std)

        self.register_buffer("steps_trained", torch.tensor(0, dtype=torch.long))

        self.prompt_in_norm = DiscRMSNorm(self.in_dim)
        self.ans_in_norm = DiscRMSNorm(self.in_dim)
        self.shared_in = nn.Linear(self.in_dim, self.d_model, bias=True)
        self.shared_in_norm = DiscRMSNorm(self.d_model)
        self.segment_emb = nn.Parameter(torch.randn(2, self.d_model) * 0.02)

        self.conv_stem = MultiScaleConvStem1D(self.d_model)
        self.rope = RotaryEmbedding1D(head_dim=self.head_dim, max_seq_len=1024)

        self.blocks = nn.ModuleList(
            [CrossEncoderBlock(self.d_model, self.n_heads, d_ff) for _ in range(self.num_layers)]
        )
        self.block_dcas = nn.ModuleList(
            [TokenDepthDCA(self.d_model, num_sources=i + 1) if i > 0 else nn.Identity() for i in range(self.num_layers)]
        )

        self.final_dca_token = TokenDepthDCA(self.d_model, num_sources=self.num_layers + 1)
        self.final_norm_token = DiscRMSNorm(self.d_model)
        self.token_head = nn.Linear(self.d_model, 1, bias=True)

        self.final_dca_global = TokenDepthDCA(self.d_model, num_sources=self.num_layers + 1)
        self.final_norm_global = DiscRMSNorm(self.d_model)
        self.global_pool = AttentionPool1D(self.d_model)
        self.global_head = nn.Linear(self.d_model, 1, bias=True)

    def forward(
        self,
        h_ans: torch.Tensor,
        h_prompt: torch.Tensor,
        prompt_tok_mask: Optional[torch.Tensor] = None,
        add_noise: bool = False,
        use_math_attn: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, L_a, _ = h_ans.shape
        L_p = h_prompt.shape[1]

        if add_noise and self.training and self.input_noise_std > 0.0:
            h_ans = h_ans + torch.randn_like(h_ans) * self.input_noise_std

        hp = self.shared_in_norm(self.shared_in(self.prompt_in_norm(h_prompt)))
        ha = self.shared_in_norm(self.shared_in(self.ans_in_norm(h_ans)))

        hp = self.conv_stem(hp, valid_mask=prompt_tok_mask)
        ha = self.conv_stem(ha, valid_mask=None)

        hp = hp + self.segment_emb[0].to(hp.dtype).view(1, 1, -1)
        ha = ha + self.segment_emb[1].to(ha.dtype).view(1, 1, -1)
        x = torch.cat([hp, ha], dim=1)  # (B, L_p + L_a, D)
        L_tot = L_p + L_a

        attn_mask: Optional[torch.Tensor] = None
        if prompt_tok_mask is not None:
            safe_p = prompt_tok_mask.bool().clone()
            empty_rows = ~safe_p.any(dim=-1)
            if empty_rows.any():
                safe_p[empty_rows, 0] = True
            ans_valid = torch.ones((B, L_a), device=x.device, dtype=torch.bool)
            full_valid = torch.cat([safe_p, ans_valid], dim=1)  # (B, L_tot)
            attn_mask = torch.zeros((B, 1, 1, L_tot), device=x.device, dtype=x.dtype)
            attn_mask = attn_mask.masked_fill(~full_valid[:, None, None, :], -10000.0)

        cos, sin = self.rope(L_tot, x.device)
        layer_states: List[torch.Tensor] = [x]
        for idx, (blk, dca) in enumerate(zip(self.blocks, self.block_dcas)):
            x_in = x if idx == 0 else dca(layer_states)
            x = blk(x_in, cos, sin, attn_mask=attn_mask, use_math_attn=use_math_attn)
            layer_states.append(x)

        ans_states = [s[:, L_p:] for s in layer_states]

        h_tok = self.final_norm_token(self.final_dca_token(ans_states))
        token_logits = self.token_head(h_tok).squeeze(-1)  # (B, L_a)

        h_glob = self.final_norm_global(self.final_dca_global(ans_states))
        pooled = self.global_pool(h_glob)
        global_logit = self.global_head(pooled).squeeze(-1)  # (B,)

        return token_logits.float(), global_logit.float()


@torch.no_grad()
def build_token_mix_negative(
    h_real: torch.Tensor,
    i_last: torch.Tensor,
    chunk_size: int = 4,
    mix_ratio_range: Tuple[float, float] = (0.35, 0.55),
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Контрастивный негатив для детектора смешения языков/тем:
    подменяет 35-55% 4-слотовых блоков из другого примера батча строго внутри контентной области
    [0 : min(i_last_b, i_last_donor) * chunk_size], не затрагивая границу VOID.
    """
    B, L_a, _ = h_real.shape
    n_cells = L_a // chunk_size
    h_mix = h_real.clone()
    valid = torch.zeros(B, device=h_real.device, dtype=torch.bool)
    if B < 2 or n_cells < 4:
        return h_mix, valid

    for b in range(B):
        shift = int(torch.randint(1, B, (1,), device=h_real.device).item()) if B > 2 else 1
        donor = (b + shift) % B
        c_lim = min(n_cells, int(i_last[b].item()), int(i_last[donor].item()))
        if c_lim < 4:
            continue
        ratio = float(mix_ratio_range[0]) + float(torch.rand(1, device=h_real.device).item()) * (
            float(mix_ratio_range[1]) - float(mix_ratio_range[0])
        )
        k_swap = max(1, min(c_lim - 1, int(round(c_lim * ratio))))
        perm = torch.randperm(c_lim, device=h_real.device)[:k_swap]
        src_view = h_real[donor, : c_lim * chunk_size].view(c_lim, chunk_size, -1)
        dst_view = h_mix[b, : c_lim * chunk_size].view(c_lim, chunk_size, -1)
        dst_view[perm] = src_view[perm]
        valid[b] = True
    return h_mix, valid


@torch.no_grad()
def build_token_shuffle_negative(
    h_real: torch.Tensor,
    i_last: torch.Tensor,
    chunk_size: int = 4,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Контрастивный негатив для детектора межъячеечного синтаксиса:
    переставляет 4-слотовые блоки строго внутри контентной области [0 : i_last_b * chunk_size],
    оставляя VOID-хвост нетронутым.
    """
    B, L_a, _ = h_real.shape
    n_cells = L_a // chunk_size
    h_shuf = h_real.clone()
    valid = torch.zeros(B, device=h_real.device, dtype=torch.bool)
    if n_cells < 4:
        return h_shuf, valid

    for b in range(B):
        c_lim = min(n_cells, int(i_last[b].item()))
        if c_lim < 4:
            continue
        ref = torch.arange(c_lim, device=h_real.device)
        perm = torch.randperm(c_lim, device=h_real.device)
        if torch.equal(perm, ref):
            perm = torch.roll(ref, shifts=1, dims=0)
        src_view = h_real[b, : c_lim * chunk_size].view(c_lim, chunk_size, -1)
        h_shuf[b, : c_lim * chunk_size] = src_view[perm].reshape(c_lim * chunk_size, -1)
        valid[b] = True
    return h_shuf, valid


@torch.no_grad()
def build_token_repeat_negative(
    h_real: torch.Tensor,
    i_last: torch.Tensor,
    chunk_size: int = 4,
    full_canvas_prob: float = 0.40,
    noise_std: float = 0.02,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Контрастивный негатив против mode collapse / схлопывания ячеек в повторы:
    выбирает 1..3 контентных 4-слотовых блока и заполняет ими контентную область
    (а с вероятностью full_canvas_prob — весь холст целиком, имитируя ещё и пропажу VOID-хвоста)
    с лёгким шумом, чтобы D учился ловить семантический повтор, а не побитовое равенство.
    """
    B, L_a, D = h_real.shape
    n_cells = L_a // chunk_size
    h_rep = h_real.clone()
    valid = torch.zeros(B, device=h_real.device, dtype=torch.bool)
    if n_cells < 4:
        return h_rep, valid

    for b in range(B):
        c_lim = min(n_cells, int(i_last[b].item()))
        if c_lim < 3:
            continue
        k_src = int(torch.randint(1, min(4, c_lim), (1,), device=h_real.device).item())
        src_idx = torch.randperm(c_lim, device=h_real.device)[:k_src]
        src_view = h_real[b, : c_lim * chunk_size].view(c_lim, chunk_size, D)
        donors = src_view[src_idx]  # (k_src, chunk_size, D)

        fill_len = n_cells if (float(torch.rand(1, device=h_real.device).item()) < float(full_canvas_prob)) else c_lim
        pick = torch.randint(0, k_src, (fill_len,), device=h_real.device)
        filled = donors[pick].reshape(fill_len * chunk_size, D)
        if noise_std > 0.0:
            filled = filled + torch.randn_like(filled) * float(noise_std)
        h_rep[b, : fill_len * chunk_size] = filled
        valid[b] = True
    return h_rep, valid


def compute_projected_r1_r2_penalty(
    disc: nn.Module,
    h_real: torch.Tensor,
    h_fake: Optional[torch.Tensor],
    h_prompt: torch.Tensor,
    prompt_tok_mask: Optional[torch.Tensor] = None,
    max_batch: int = 4,
) -> Tuple[torch.Tensor, float, float]:
    """
    Projected R1 + R2 градиентный штраф по токенному входу h_ans (в строгом float32 и math attention),
    без двойного дифференцирования через GrassmannianDecoder / eigh.
    """
    device_type = h_real.device.type
    B_r = min(int(max_batch), int(h_real.shape[0]))
    with torch.autocast(device_type=device_type, enabled=False):
        xr = h_real[:B_r].detach().float().requires_grad_(True)
        hp_r = h_prompt[:B_r].detach().float()
        pm_r = prompt_tok_mask[:B_r] if prompt_tok_mask is not None else None

        rp, rg = disc(xr, hp_r, pm_r, add_noise=False, use_math_attn=True)
        sr = 0.5 * rp.mean(dim=-1) + 0.5 * rg
        gr = torch.autograd.grad(outputs=sr.sum(), inputs=xr, create_graph=True, retain_graph=True)[0]
        r1 = gr.pow(2).reshape(B_r, -1).sum(dim=-1).mean()

        if h_fake is not None and int(h_fake.shape[0]) > 0:
            B_f = min(B_r, int(h_fake.shape[0]))
            xf = h_fake[:B_f].detach().float().requires_grad_(True)
            hp_f = h_prompt[:B_f].detach().float()
            pm_f = prompt_tok_mask[:B_f] if prompt_tok_mask is not None else None

            fp, fg = disc(xf, hp_f, pm_f, add_noise=False, use_math_attn=True)
            sf = 0.5 * fp.mean(dim=-1) + 0.5 * fg
            gf = torch.autograd.grad(outputs=sf.sum(), inputs=xf, create_graph=True, retain_graph=True)[0]
            r2 = gf.pow(2).reshape(B_f, -1).sum(dim=-1).mean()
        else:
            r2 = r1.sum() * 0.0

    return r1 + r2, float(r1.detach().item()), float(r2.detach().item())
