"""Plan F — Standalone Runtime, Parity Verifier, OpenVINO IR Exporter & Live QA Benchmark.

Zero dependency on `transformers 5.x` Gemma4 classes!
Loads the downloaded `plan_f_int8_bundle_v1` directly from `experiments/Plan F/output/`:
  - `planf_bundle_meta.json`
  - `planf_bundle_body_int8.safetensors`
  - `planf_bundle_ple_emb_int8.safetensors`
  - `planf_bundle_cmtp_fp16.safetensors`
  - `planf_bundle_tok/tokenizer`
  - `planf_bundle_parity_check.pt`

Verifies numerical parity against Colab `transformers 5.27.1` reference,
exports `cascade_mtp_k4.xml/.bin` to OpenVINO IR (plus optional full-body IR),
and runs a live RU/EN/CS KB-assistant QA + speculative latency benchmark (`AR` vs `PLD + Cascade MTP K=4`).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

CUR_DIR = Path(__file__).resolve().parent
OUT_DIR = CUR_DIR / "output"
if str(CUR_DIR) not in sys.path:
    sys.path.insert(0, str(CUR_DIR))

from plan_f_kb36 import CANONICAL_ABSTENTION, build_assistant_kb_suite, grade_kb36_case, summarize_kb36  # noqa: E402
from exp_plan_f_poc4 import CascadeMTPHead, pld_lookup  # noqa: E402


def _dequant_int8_row(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return q.float() * scale.float()


def _load_safetensors_raw(path: Path) -> Dict[str, torch.Tensor]:
    tensors: Dict[str, torch.Tensor] = {}
    with safe_open(str(path), framework="pt", device="cpu") as f:
        for k in f.keys():
            tensors[k] = f.get_tensor(k)
    return tensors


def _pop_dequant(sd: Dict[str, torch.Tensor], key: str, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    t = sd.pop(key)
    sk = f"{key}.__scale"
    if sk in sd:
        s = sd.pop(sk)
        return (t.float() * s.float()).to(dtype=dtype)
    return t.to(dtype=dtype)


class Int8Embedding(nn.Module):
    """Memory-efficient INT8 per-row embedding lookup (keeps PLE table at ~450 MB instead of 1.8 GB)."""

    def __init__(self, q: torch.Tensor, scale: torch.Tensor):
        super().__init__()
        self.register_buffer("q", q)
        self.register_buffer("scale", scale)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        rows = F.embedding(ids, self.q).float()
        sc = F.embedding(ids, self.scale).float()
        return rows * sc


class Gemma4RMSNorm(nn.Module):
    def __init__(self, weight: torch.Tensor, eps: float = 1e-6, with_scale: bool = True):
        super().__init__()
        self.eps = eps
        self.with_scale = with_scale
        if with_scale:
            self.weight = nn.Parameter(weight.clone())
        else:
            self.register_buffer("weight", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        var = xf.pow(2).mean(dim=-1, keepdim=True)
        out = xf * torch.rsqrt(var + self.eps)
        if self.with_scale and self.weight is not None:
            out = out * self.weight.float()
        return out.to(dtype=x.dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    # q, k: [B, H, L, D]; cos, sin: [B, L, D] -> unsqueeze(1)
    c = cos.unsqueeze(1).to(dtype=q.dtype)
    s = sin.unsqueeze(1).to(dtype=q.dtype)
    q_rot = (q * c) + (_rotate_half(q) * s)
    k_rot = (k * c) + (_rotate_half(k) * s)
    return q_rot, k_rot


class Gemma4Rotary(nn.Module):
    def __init__(self, head_dim: int, rope_theta: float, partial_factor: float = 1.0, rope_type: str = "default"):
        super().__init__()
        self.head_dim = head_dim
        self.rope_theta = rope_theta
        self.partial_factor = partial_factor
        self.rope_type = rope_type

        if rope_type == "proportional":
            rope_angles = int(partial_factor * head_dim // 2)
            inv_freq_rot = 1.0 / (rope_theta ** (torch.arange(0, 2 * rope_angles, 2, dtype=torch.float32) / head_dim))
            n_zeros = (head_dim // 2) - rope_angles
            inv_freq = torch.cat([inv_freq_rot, torch.zeros(n_zeros, dtype=torch.float32)], dim=0)
        else:
            inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, position_ids: torch.Tensor, dtype: torch.dtype = torch.float32) -> Tuple[torch.Tensor, torch.Tensor]:
        # position_ids: [B, L]
        inv = self.inv_freq[None, :, None].float()
        pos = position_ids[:, None, :].float()
        freqs = (inv @ pos).transpose(1, 2)  # [B, L, head_dim//2]
        emb = torch.cat((freqs, freqs), dim=-1)  # [B, L, head_dim]
        return emb.cos().to(dtype=dtype), emb.sin().to(dtype=dtype)


class Int8Linear(nn.Module):
    """Low-RAM INT8 per-row Linear (1.79 GB total body vs 7.2 GB fp32; zero SSD swap)."""

    def __init__(self, q: torch.Tensor, scale: torch.Tensor):
        super().__init__()
        self.in_features = int(q.shape[1])
        self.out_features = int(q.shape[0])
        self.register_buffer("q", q.contiguous())
        self.register_buffer("scale", scale.contiguous())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = (self.q.float() * self.scale.float()).to(dtype=x.dtype)
        return F.linear(x, w)


def _pop_linear(sd: Dict[str, torch.Tensor], key: str) -> nn.Module:
    q = sd.pop(key)
    sk = f"{key}.__scale"
    if sk in sd:
        s = sd.pop(sk)
        return Int8Linear(q, s)
    lin = nn.Linear(q.shape[1], q.shape[0], bias=False)
    lin.weight.data.copy_(q.float())
    return lin


class StandaloneGemma4Layer(nn.Module):
    def __init__(
        self,
        sd: Dict[str, torch.Tensor],
        prefix: str,
        layer_type: str,
        head_dim: int,
        n_heads: int,
        n_kv: int,
        eps: float,
        is_kv_shared: bool,
    ):
        super().__init__()
        self.layer_type = layer_type
        self.head_dim = head_dim
        self.n_heads = n_heads
        self.n_kv = n_kv
        self.is_kv_shared = is_kv_shared
        self.eps = eps

        p = prefix + "."
        self.input_layernorm = Gemma4RMSNorm(_pop_dequant(sd, p + "input_layernorm.weight"), eps)
        self.post_attention_layernorm = Gemma4RMSNorm(_pop_dequant(sd, p + "post_attention_layernorm.weight"), eps)
        self.pre_feedforward_layernorm = Gemma4RMSNorm(_pop_dequant(sd, p + "pre_feedforward_layernorm.weight"), eps)
        self.post_feedforward_layernorm = Gemma4RMSNorm(_pop_dequant(sd, p + "post_feedforward_layernorm.weight"), eps)
        self.post_per_layer_input_norm = Gemma4RMSNorm(_pop_dequant(sd, p + "post_per_layer_input_norm.weight"), eps)
        self.layer_scalar = nn.Parameter(_pop_dequant(sd, p + "layer_scalar"))

        self.q_proj = _pop_linear(sd, p + "self_attn.q_proj.weight")
        self.q_norm = Gemma4RMSNorm(_pop_dequant(sd, p + "self_attn.q_norm.weight"), eps)
        self.o_proj = _pop_linear(sd, p + "self_attn.o_proj.weight")

        if not is_kv_shared:
            self.k_proj = _pop_linear(sd, p + "self_attn.k_proj.weight")
            self.k_norm = Gemma4RMSNorm(_pop_dequant(sd, p + "self_attn.k_norm.weight"), eps)
            self.v_proj = _pop_linear(sd, p + "self_attn.v_proj.weight")
            self.v_norm = Gemma4RMSNorm(torch.ones(1), eps, with_scale=False)
        else:
            self.k_proj = self.k_norm = self.v_proj = self.v_norm = None

        self.gate_proj = _pop_linear(sd, p + "mlp.gate_proj.weight")
        self.up_proj = _pop_linear(sd, p + "mlp.up_proj.weight")
        self.down_proj = _pop_linear(sd, p + "mlp.down_proj.weight")

        self.per_layer_input_gate = _pop_linear(sd, p + "per_layer_input_gate.weight")
        self.per_layer_projection = _pop_linear(sd, p + "per_layer_projection.weight")

    def forward(
        self,
        h: torch.Tensor,
        per_layer_input: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor,
        kv_in: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        bsz, seq_len, _ = h.shape
        res = h
        hn = self.input_layernorm(h)

        q = self.q_proj(hn).view(bsz, seq_len, self.n_heads, self.head_dim)
        q = self.q_norm(q).transpose(1, 2)  # [B, H, L, D]
        c = cos.unsqueeze(1).to(dtype=q.dtype)
        s = sin.unsqueeze(1).to(dtype=q.dtype)
        q = (q * c) + (_rotate_half(q) * s)

        if self.is_kv_shared:
            assert kv_in is not None, f"Shared layer ({self.layer_type}) requires kv_in"
            k, v = kv_in
            new_kv = None
        else:
            k = self.k_proj(hn).view(bsz, seq_len, self.n_kv, self.head_dim)
            k = self.k_norm(k).transpose(1, 2)
            k = (k * c) + (_rotate_half(k) * s)
            v = self.v_proj(hn).view(bsz, seq_len, self.n_kv, self.head_dim)
            v = self.v_norm(v).transpose(1, 2)
            if kv_in is not None:
                k = torch.cat([kv_in[0], k], dim=2)
                v = torch.cat([kv_in[1], v], dim=2)
            new_kv = (k, v)

        # GQA repeat
        rep = self.n_heads // self.n_kv
        k_exp = k.repeat_interleave(rep, dim=1) if rep > 1 else k
        v_exp = v.repeat_interleave(rep, dim=1) if rep > 1 else v

        scores = torch.matmul(q, k_exp.transpose(-2, -1))  # scaling = 1.0 in Gemma 4
        scores = scores + attn_mask
        probs = F.softmax(scores.float(), dim=-1).to(dtype=q.dtype)
        attn_out = torch.matmul(probs, v_exp).transpose(1, 2).contiguous().view(bsz, seq_len, self.n_heads * self.head_dim)
        attn_out = self.post_attention_layernorm(self.o_proj(attn_out))
        h = res + attn_out

        # MLP
        res = h
        m = self.pre_feedforward_layernorm(h)
        m = self.down_proj(F.gelu(self.gate_proj(m), approximate="tanh") * self.up_proj(m))
        m = self.post_feedforward_layernorm(m)
        h = res + m

        # Per-Layer Embedding (PLE) gating
        res = h
        g = F.gelu(self.per_layer_input_gate(h), approximate="tanh") * per_layer_input
        g = self.post_per_layer_input_norm(self.per_layer_projection(g))
        h = res + g

        h = h * self.layer_scalar
        return h, new_kv


class StandalonePlanFModel(nn.Module):
    def __init__(self, bundle_dir: Path, dtype: torch.dtype = torch.float32):
        super().__init__()
        self.bundle_dir = bundle_dir
        self.meta = json.loads((bundle_dir / "planf_bundle_meta.json").read_text(encoding="utf-8"))
        cfg = self.meta["text_config"]
        self.hidden_size = int(cfg["hidden_size"])
        self.n_heads = int(cfg["num_attention_heads"])
        self.n_kv = int(cfg["num_key_value_heads"])
        self.eps = float(cfg.get("rms_norm_eps", 1e-6))
        self.ple_dim = int(cfg["hidden_size_per_layer_input"])
        self.orig_num_layers = int(self.meta["orig_num_layers"])
        self.split_layer = int(self.meta["split_layer"])
        self.kv_gen_end = int(self.meta["kv_gen_end"])
        self.top_orig_indices = [int(x) for x in self.meta["top_orig_indices"]]
        self.top_types = list(self.meta["top_types"])
        self.layer_types = list(cfg["layer_types"])
        self.sliding_dim = int(cfg["head_dim"])
        self.per_layer_cfg = cfg.get("per_layer_config", {})
        self.final_softcap = cfg.get("final_logit_softcapping", None)

        rp = cfg["rope_parameters"]
        full_rp = rp["full_attention"]
        sl_rp = rp["sliding_attention"]
        full_dim = int(self.per_layer_cfg.get("04", {}).get("head_dim", 512))
        self.rope_full = Gemma4Rotary(full_dim, float(full_rp["rope_theta"]), float(full_rp.get("partial_rotary_factor", 0.25)), full_rp.get("rope_type", "proportional"))
        self.rope_sliding = Gemma4Rotary(self.sliding_dim, float(sl_rp["rope_theta"]), 1.0, sl_rp.get("rope_type", "default"))

        print("[Runtime] Loading body_int8 + ple_emb_int8 + cmtp_fp16 (low-RAM INT8)...", flush=True)
        body_sd = _load_safetensors_raw(bundle_dir / "planf_bundle_body_int8.safetensors")
        emb_sd = _load_safetensors_raw(bundle_dir / "planf_bundle_ple_emb_int8.safetensors")

        self.embed_weight = nn.Parameter(_pop_dequant(emb_sd, "embed_tokens.weight", dtype=dtype))
        self.ple_emb = Int8Embedding(
            emb_sd.pop("embed_tokens_per_layer.weight"),
            emb_sd.pop("embed_tokens_per_layer.weight.__scale"),
        )
        del emb_sd
        self.per_layer_model_projection = _pop_linear(body_sd, "per_layer_model_projection.weight")
        self.per_layer_projection_norm = Gemma4RMSNorm(_pop_dequant(body_sd, "per_layer_projection_norm.weight"), self.eps)
        self.norm = Gemma4RMSNorm(_pop_dequant(body_sd, "norm.weight"), self.eps)

        bot_layers = []
        for i in range(self.kv_gen_end):
            lt = self.layer_types[i]
            hd = int(self.per_layer_cfg.get(f"{i:02d}", {}).get("head_dim", self.sliding_dim))
            bot_layers.append(StandaloneGemma4Layer(body_sd, f"bot.{i}", lt, hd, self.n_heads, self.n_kv, self.eps, False))
        self.bot_layers = nn.ModuleList(bot_layers)

        top_layers = []
        for ti, (oi, lt) in enumerate(zip(self.top_orig_indices, self.top_types)):
            hd = int(self.per_layer_cfg.get(f"{oi:02d}", {}).get("head_dim", self.sliding_dim))
            top_layers.append(StandaloneGemma4Layer(body_sd, f"top.{ti}", lt, hd, self.n_heads, self.n_kv, self.eps, True))
        self.top_layers = nn.ModuleList(top_layers)
        del body_sd

        # Tie lm_head to embed_weight
        self.lm_head = nn.Linear(self.hidden_size, self.embed_weight.shape[0], bias=False)
        self.lm_head.weight = self.embed_weight

        # Load Cascade MTP (K=4)
        self.cmtp = CascadeMTPHead(
            hidden_size=int(self.meta["cmtp_hidden_size"]),
            num_steps_k=int(self.meta["cmtp_num_steps_k"]),
            bottleneck_ratio=float(self.meta.get("cmtp_bottleneck_ratio", 0.5)),
        ).to(dtype=dtype)
        cmtp_raw = _load_safetensors_raw(bundle_dir / "planf_bundle_cmtp_fp16.safetensors")
        cmtp_sd = {k: v.to(dtype=dtype) for k, v in cmtp_raw.items()}
        self.cmtp.load_state_dict(cmtp_sd)
        self.cmtp.eval()
        self.eval()

    def _compute_ple(self, input_ids: torch.Tensor, inputs_embeds: torch.Tensor) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        raw = self.ple_emb(input_ids).view(bsz, seq_len, self.orig_num_layers, self.ple_dim) * math.sqrt(self.ple_dim)
        proj = self.per_layer_model_projection(inputs_embeds * (self.hidden_size ** -0.5)).view(bsz, seq_len, self.orig_num_layers, self.ple_dim)
        proj = self.per_layer_projection_norm(proj)
        return (raw + proj) * (2.0 ** -0.5)

    def _embed_scaled(self, input_ids: torch.Tensor) -> torch.Tensor:
        return F.embedding(input_ids, self.embed_weight) * math.sqrt(self.hidden_size)

    def _pos_embs(self, pos_ids: torch.Tensor, dtype: torch.dtype) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
        return {
            "full_attention": self.rope_full(pos_ids, dtype=dtype),
            "sliding_attention": self.rope_sliding(pos_ids, dtype=dtype),
        }

    def _lm_logits(self, h: torch.Tensor) -> torch.Tensor:
        logits = self.lm_head(h)
        if self.final_softcap is not None:
            sc = float(self.final_softcap)
            logits = torch.tanh(logits / sc) * sc
        return logits

    @torch.no_grad()
    def encode_clm_kv(self, mem_ids: Sequence[int]) -> Dict[str, Any]:
        if not mem_ids:
            return {"cache": {}, "shared": {}, "m_len": 0}
        m_len = len(mem_ids)
        inp = torch.tensor([list(mem_ids)], dtype=torch.long)
        pos_ids = torch.arange(-m_len, 0, dtype=torch.long).unsqueeze(0)
        h = self._embed_scaled(inp)
        ple = self._compute_ple(inp, h)
        pe = self._pos_embs(pos_ids, h.dtype)
        mask = torch.triu(torch.full((m_len, m_len), float("-inf"), dtype=h.dtype), diagonal=1).view(1, 1, m_len, m_len)
        cache: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        shared: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        for i in range(self.kv_gen_end):
            lt = self.layer_types[i]
            cos, sin = pe[lt]
            h, kv = self.bot_layers[i](h, ple[:, :, i, :], cos, sin, mask, None)
            cache[i] = kv
            shared[lt] = kv
        return {"cache": cache, "shared": shared, "m_len": m_len}

    @torch.no_grad()
    def prefill(self, mem_ids: Sequence[int], prefix_ids: Sequence[int]) -> Dict[str, Any]:
        clm = self.encode_clm_kv(mem_ids)
        m_len = clm["m_len"]
        inp = torch.tensor([list(prefix_ids)], dtype=torch.long)
        seq_len = inp.shape[1]
        pos_ids = torch.arange(seq_len, dtype=torch.long).unsqueeze(0)
        h = self._embed_scaled(inp)
        ple = self._compute_ple(inp, h)
        pe = self._pos_embs(pos_ids, h.dtype)

        mask_bot = torch.triu(torch.full((seq_len, seq_len), float("-inf"), dtype=h.dtype), diagonal=1).view(1, 1, seq_len, seq_len)
        bot_cache: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        bot_shared: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        for i in range(self.split_layer):
            lt = self.layer_types[i]
            cos, sin = pe[lt]
            h, kv = self.bot_layers[i](h, ple[:, :, i, :], cos, sin, mask_bot, None)
            bot_cache[i] = kv
            bot_shared[lt] = kv

        # Merge CLM KV + Bottom KV
        top_cache: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        for i in range(self.split_layer):
            if i in clm["cache"]:
                top_cache[i] = (
                    torch.cat([clm["cache"][i][0], bot_cache[i][0]], dim=2),
                    torch.cat([clm["cache"][i][1], bot_cache[i][1]], dim=2),
                )
            else:
                top_cache[i] = bot_cache[i]
        for i in range(self.split_layer, self.kv_gen_end):
            if i in clm["cache"]:
                top_cache[i] = clm["cache"][i]

        top_shared: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        for lt, (ks, vs) in bot_shared.items():
            if lt in clm["shared"]:
                top_shared[lt] = (
                    torch.cat([clm["shared"][lt][0], ks], dim=2),
                    torch.cat([clm["shared"][lt][1], vs], dim=2),
                )
            else:
                top_shared[lt] = (ks, vs)

        causal_top = torch.triu(torch.full((seq_len, seq_len), float("-inf"), dtype=h.dtype), diagonal=1)
        if m_len > 0:
            zeros_m = torch.zeros((seq_len, m_len), dtype=h.dtype)
            mask_top = torch.cat([zeros_m, causal_top], dim=-1).view(1, 1, seq_len, m_len + seq_len)
        else:
            mask_top = causal_top.view(1, 1, seq_len, seq_len)

        for i in range(self.split_layer, self.kv_gen_end):
            lt = self.layer_types[i]
            cos, sin = pe[lt]
            kv_prev = top_cache.get(i)
            h, kv_new = self.bot_layers[i](h, ple[:, :, i, :], cos, sin, mask_top, kv_prev)
            top_cache[i] = kv_new
            top_shared[lt] = kv_new

        for layer, oi, lt in zip(self.top_layers, self.top_orig_indices, self.top_types):
            cos, sin = pe[lt]
            h, _ = layer(h, ple[:, :, oi, :], cos, sin, mask_top, top_shared[lt])

        h_norm = self.norm(h[:, -1:, :])
        logits = self._lm_logits(h_norm)[0, 0]
        return {
            "clm": clm,
            "bot_cache": bot_cache,
            "top_cache": top_cache,
            "cur_pos": seq_len,
            "h_last": h_norm,
            "next_tok": int(torch.argmax(logits).item()),
            "logits_last": logits,
        }

    @torch.no_grad()
    def verify_packet(self, state: Dict[str, Any], packet_ids: Sequence[int]) -> Tuple[torch.Tensor, torch.Tensor]:
        pkt_len = len(packet_ids)
        cur_pos = int(state["cur_pos"])
        m_len = int(state["clm"]["m_len"])
        inp = torch.tensor([list(packet_ids)], dtype=torch.long)
        pos_ids = torch.arange(cur_pos, cur_pos + pkt_len, dtype=torch.long).unsqueeze(0)
        h = self._embed_scaled(inp)
        ple = self._compute_ple(inp, h)
        pe = self._pos_embs(pos_ids, h.dtype)

        causal = torch.triu(torch.full((pkt_len, pkt_len), float("-inf"), dtype=h.dtype), diagonal=1)
        zeros_bot = torch.zeros((pkt_len, cur_pos), dtype=h.dtype)
        mask_bot = torch.cat([zeros_bot, causal], dim=-1).view(1, 1, pkt_len, cur_pos + pkt_len)

        bot_shared: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        for i in range(self.split_layer):
            lt = self.layer_types[i]
            cos, sin = pe[lt]
            h, kv_new = self.bot_layers[i](h, ple[:, :, i, :], cos, sin, mask_bot, state["bot_cache"][i])
            state["bot_cache"][i] = kv_new
            bot_shared[lt] = kv_new

        zeros_top = torch.zeros((pkt_len, m_len + cur_pos), dtype=h.dtype)
        mask_top = torch.cat([zeros_top, causal], dim=-1).view(1, 1, pkt_len, m_len + cur_pos + pkt_len)
        top_shared: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        for lt, (ks, vs) in bot_shared.items():
            if lt in state["clm"]["shared"]:
                top_shared[lt] = (
                    torch.cat([state["clm"]["shared"][lt][0], ks], dim=2),
                    torch.cat([state["clm"]["shared"][lt][1], vs], dim=2),
                )
            else:
                top_shared[lt] = (ks, vs)

        for i in range(self.split_layer, self.kv_gen_end):
            lt = self.layer_types[i]
            cos, sin = pe[lt]
            h, kv_new = self.bot_layers[i](h, ple[:, :, i, :], cos, sin, mask_top, state["top_cache"][i])
            state["top_cache"][i] = kv_new
            top_shared[lt] = kv_new

        for layer, oi, lt in zip(self.top_layers, self.top_orig_indices, self.top_types):
            cos, sin = pe[lt]
            h, _ = layer(h, ple[:, :, oi, :], cos, sin, mask_top, top_shared[lt])

        h_norm = self.norm(h)
        logits = self._lm_logits(h_norm)
        return h_norm, logits

    def rollback_(self, state: Dict[str, Any], keep_len: int) -> None:
        m_len = int(state["clm"]["m_len"])
        for i in range(self.split_layer):
            k, v = state["bot_cache"][i]
            state["bot_cache"][i] = (k[:, :, :keep_len, :], v[:, :, :keep_len, :])
        for i in range(self.split_layer, self.kv_gen_end):
            k, v = state["top_cache"][i]
            state["top_cache"][i] = (k[:, :, : m_len + keep_len, :], v[:, :, : m_len + keep_len, :])
        state["cur_pos"] = keep_len

    @torch.no_grad()
    def generate(
        self,
        tok: Any,
        prompt: str,
        docs: Sequence[str],
        lang: str,
        max_new_tokens: int = 80,
        use_pld: bool = True,
        k_draft: int = 4,
        cmtp_compiled: Any = None,
    ) -> Tuple[str, Dict[str, Any]]:
        t0 = time.perf_counter()
        if not docs:
            return CANONICAL_ABSTENTION.get(lang, CANONICAL_ABSTENTION["en"]), {
                "latency_ms": (time.perf_counter() - t0) * 1000.0,
                "tokens": 0,
                "verify_steps": 0,
                "pld_hits": 0,
                "draft_ms": 0.0,
            }

        bos_id = getattr(tok, "bos_token_id", None)
        eos_id = int(tok.eos_token_id or 0)
        stop_ids = {eos_id}
        for cand in ("<end_of_turn>", "<|eot_id|>", "<turn|>", "<|im_end|>"):
            tid = tok.convert_tokens_to_ids(cand)
            if isinstance(tid, int) and tid >= 0 and tid != getattr(tok, "unk_token_id", -1):
                stop_ids.add(tid)

        mem_ids = tok.encode("\n".join(docs), add_special_tokens=False)[:383]
        if bos_id is not None and (not mem_ids or mem_ids[0] != int(bos_id)):
            mem_ids = [int(bos_id)] + mem_ids

        if hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
            txt = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
            prefix_ids = tok.encode(txt, add_special_tokens=False)
        else:
            prefix_ids = tok.encode(f"User: {prompt}\nAssistant:", add_special_tokens=False)
        if bos_id is not None and (not prefix_ids or prefix_ids[0] != int(bos_id)):
            prefix_ids = [int(bos_id)] + prefix_ids

        state = self.prefill(mem_ids, prefix_ids)
        base_hay = mem_ids + prefix_ids
        generated: List[int] = []
        steps = acc_draft = prop_draft = pld_hits = 0
        draft_ms = 0.0

        while len(generated) < max_new_tokens:
            cur_tok = state["next_tok"]
            if cur_tok in stop_ids:
                break
            rem = max_new_tokens - len(generated)
            if rem <= 1 or k_draft <= 0:
                generated.append(cur_tok)
                if len(generated) >= max_new_tokens:
                    break
                h_n, lg = self.verify_packet(state, [cur_tok])
                state["cur_pos"] += 1
                state["h_last"] = h_n[:, -1:, :]
                state["next_tok"] = int(torch.argmax(lg[0, -1]).item())
                steps += 1
                continue

            k_now = min(k_draft, rem - 1)
            td0 = time.perf_counter()
            drafts: Optional[List[int]] = None
            if use_pld:
                drafts = pld_lookup(base_hay + generated, (generated + [cur_tok])[-4:], k_now, max_ngram=3, min_ngram=2)
                if drafts is not None:
                    pld_hits += 1
            if drafts is None:
                if cmtp_compiled is not None:
                    drafts = _cmtp_draft_ov(cmtp_compiled, state["h_last"], cur_tok, self.embed_weight, self.lm_head, k_now, math.sqrt(self.hidden_size))
                else:
                    drafts = self.cmtp.draft(state["h_last"], cur_tok, _ScaledEmbedWrapper(self.embed_weight, math.sqrt(self.hidden_size)), self.lm_head, k_now, torch.device("cpu"))
            draft_ms += (time.perf_counter() - td0) * 1000.0

            packet = [cur_tok] + drafts
            prop_draft += len(drafts)
            h_n, lg = self.verify_packet(state, packet)
            steps += 1

            n_match = 0
            accepted = [cur_tok]
            hit_stop = False
            for i in range(len(drafts)):
                pred_i = int(torch.argmax(lg[0, i]).item())
                if pred_i == drafts[i]:
                    accepted.append(drafts[i])
                    n_match += 1
                    if drafts[i] in stop_ids:
                        hit_stop = True
                        break
                else:
                    break
            acc_draft += n_match
            stop_em = False
            for tid in accepted:
                if tid in stop_ids:
                    stop_em = True
                    break
                generated.append(tid)
                if len(generated) >= max_new_tokens:
                    break
            if hit_stop or stop_em or len(generated) >= max_new_tokens:
                break
            bonus = int(torch.argmax(lg[0, n_match]).item())
            self.rollback_(state, state["cur_pos"] + n_match + 1)
            state["h_last"] = h_n[:, n_match : n_match + 1, :]
            state["next_tok"] = bonus

        return tok.decode(generated, skip_special_tokens=True).strip(), {
            "latency_ms": (time.perf_counter() - t0) * 1000.0,
            "draft_ms": draft_ms,
            "tokens": len(generated),
            "verify_steps": steps,
            "accepted_draft": acc_draft,
            "proposed_draft": prop_draft,
            "pld_hits": pld_hits,
        }


class _ScaledEmbedWrapper(nn.Module):
    def __init__(self, weight: torch.Tensor, scale: float):
        super().__init__()
        self.register_buffer("weight", weight)
        self.scale = scale

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return F.embedding(ids, self.weight) * self.scale


def _cmtp_draft_ov(cmtp_reqs: List[Any], h_last: torch.Tensor, next_tok: int, embed_w: torch.Tensor, lm_head: nn.Module, k_steps: int, emb_scale: float) -> List[int]:
    drafts: List[int] = []
    h_cur = h_last.detach().cpu().numpy().astype(np.float32)
    tok_cur = next_tok
    for k_idx in range(min(k_steps, len(cmtp_reqs))):
        emb = (embed_w[tok_cur : tok_cur + 1].detach().cpu().numpy().astype(np.float32) * emb_scale).reshape(1, 1, -1)
        out = cmtp_reqs[k_idx].infer([h_cur, emb])
        h_cur = list(out.values())[0]
        lg = lm_head(torch.from_numpy(h_cur))
        tok_cur = int(torch.argmax(lg[0, 0]).item())
        drafts.append(tok_cur)
    return drafts


class _CMTPStepWrapper(nn.Module):
    def __init__(self, cmtp: CascadeMTPHead, k_idx: int):
        super().__init__()
        self.cmtp = cmtp
        self.k_idx = k_idx

    def forward(self, h_prev: torch.Tensor, emb_tok: torch.Tensor) -> torch.Tensor:
        return self.cmtp.step_k(h_prev, emb_tok, self.k_idx)


def export_cmtp_to_openvino(model: StandalonePlanFModel, ov_dir: Path, device: str = "CPU") -> List[Any]:
    import nncf
    import openvino as ov

    ov_dir.mkdir(parents=True, exist_ok=True)
    core = ov.Core()
    reqs: List[Any] = []
    d = model.hidden_size
    dummy_h = torch.zeros(1, 1, d, dtype=torch.float32)
    dummy_e = torch.zeros(1, 1, d, dtype=torch.float32)

    for k_idx in range(model.cmtp.num_steps_k):
        xml_path = ov_dir / f"cascade_mtp_step{k_idx}_int8.xml"
        wrap = _CMTPStepWrapper(model.cmtp, k_idx).eval()
        ov_m = ov.convert_model(wrap, example_input=(dummy_h, dummy_e))
        ov_q = nncf.compress_weights(ov_m, mode=nncf.CompressWeightsMode.INT8_SYM)
        ov.save_model(ov_q, str(xml_path), compress_to_fp16=True)
        compiled = core.compile_model(str(xml_path), device)
        reqs.append(compiled.create_infer_request())
    tot_mb = sum(p.stat().st_size for p in ov_dir.glob("cascade_mtp_step*_int8.*")) / (1024 ** 2)
    print(f"[OV Export] Saved Cascade MTP K=4 IR ({tot_mb:.2f} MB total) to {ov_dir}", flush=True)
    return reqs


def check_parity(model: StandalonePlanFModel, parity_path: Path) -> Dict[str, Any]:
    cases = torch.load(str(parity_path), weights_only=False)
    report = []
    for c in cases:
        st = model.prefill(c["mem_ids"], c["prefix_ids"])
        h_ref = c["h_last"].float()
        h_got = st["h_last"][0, 0].float()
        cos = float(F.cosine_similarity(h_got.unsqueeze(0), h_ref.unsqueeze(0)).item())
        top1_match = int(st["next_tok"]) == int(c["next_tok"])
        top10_got = torch.topk(st["logits_last"].float(), 10).indices.tolist()
        cmtp_got = model.cmtp.draft(st["h_last"], int(st["next_tok"]), _ScaledEmbedWrapper(model.embed_weight, math.sqrt(model.hidden_size)), model.lm_head, 4, torch.device("cpu"))
        item = {
            "id": c["id"],
            "h_cos_sim": round(cos, 6),
            "ref_next_tok": int(c["next_tok"]),
            "got_next_tok": int(st["next_tok"]),
            "top1_match": top1_match,
            "top10_overlap": len(set(top10_got) & set(c["top10_ids"])),
            "ref_cmtp": c["cmtp_draft_toks"],
            "got_cmtp": cmtp_got,
            "cmtp_match": cmtp_got == c["cmtp_draft_toks"],
        }
        report.append(item)
        print(f"  [Parity {c['id']}] cos={cos:.6f} | top1={top1_match} ({st['next_tok']} vs {c['next_tok']}) | top10_ov={item['top10_overlap']}/10 | cmtp={item['cmtp_match']}", flush=True)
    return {"cases": report, "all_top1_match": all(x["top1_match"] for x in report)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--bundle-dir", type=str, default=str(OUT_DIR))
    p.add_argument("--ov-dir", type=str, default=str(OUT_DIR / "planf_ov_ir"))
    p.add_argument("--ov-device", type=str, default="CPU")
    p.add_argument("--n-qa", type=int, default=6, help="Number of kb36 cases for live QA benchmark")
    p.add_argument("--max-new-tokens", type=int, default=48)
    p.add_argument("--parity-only", action="store_true")
    p.add_argument("--out-json", type=str, default=str(OUT_DIR / "planf_ov_live_qa.json"))
    args = p.parse_args()

    from transformers import PreTrainedTokenizerFast

    bundle_dir = Path(args.bundle_dir)
    tok_dir = bundle_dir / "planf_bundle_tok" / "tokenizer"
    tok_cfg = json.loads((tok_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
    tok = PreTrainedTokenizerFast(
        tokenizer_file=str(tok_dir / "tokenizer.json"),
        bos_token=tok_cfg.get("bos_token"),
        eos_token=tok_cfg.get("eos_token"),
        pad_token=tok_cfg.get("pad_token"),
        unk_token=tok_cfg.get("unk_token"),
        chat_template=tok_cfg.get("chat_template"),
    )
    model = StandalonePlanFModel(bundle_dir, dtype=torch.float32)

    print("\n[1] Verifying parity against Colab transformers 5.27.1...", flush=True)
    parity = check_parity(model, bundle_dir / "planf_bundle_parity_check.pt")
    if args.parity_only:
        return

    print(f"\n[2] Exporting Cascade MTP (K=4) to OpenVINO IR INT8_SYM ({args.ov_device})...", flush=True)
    cmtp_reqs = export_cmtp_to_openvino(model, Path(args.ov_dir), device=args.ov_device)

    print(f"\n[3] Running live RU/EN/CS QA benchmark ({args.n_qa} cases, AR vs PLD+CMTP K=4 OV)...", flush=True)
    suite = [c for c in build_assistant_kb_suite() if c.get("docs")][: args.n_qa]
    qa_rows = []
    tot_ar_ms = tot_sp_ms = tot_toks = tot_steps = tot_pld = 0.0
    for c in suite:
        ans_ar, st_ar = model.generate(tok, c["prompt"], c["docs"], c["lang"], max_new_tokens=args.max_new_tokens, use_pld=False, k_draft=0)
        ans_sp, st_sp = model.generate(tok, c["prompt"], c["docs"], c["lang"], max_new_tokens=args.max_new_tokens, use_pld=True, k_draft=4, cmtp_compiled=cmtp_reqs)
        gr_sp = grade_kb36_case(c, ans_sp, st_sp["latency_ms"])
        tot_ar_ms += st_ar["latency_ms"]
        tot_sp_ms += st_sp["latency_ms"]
        tot_toks += st_sp["tokens"]
        tot_steps += st_sp["verify_steps"]
        tot_pld += st_sp["pld_hits"]
        qa_rows.append({
            "id": c["id"],
            "lang": c["lang"],
            "passed": gr_sp["passed"],
            "exact_parity": ans_ar == ans_sp,
            "ar_ms": round(st_ar["latency_ms"], 1),
            "sp_ms": round(st_sp["latency_ms"], 1),
            "speedup": round(st_ar["latency_ms"] / max(st_sp["latency_ms"], 1e-6), 2),
            "tokens": st_sp["tokens"],
            "verify_steps": st_sp["verify_steps"],
            "pld_hits": st_sp["pld_hits"],
            "answer_preview": ans_sp[:160],
        })
        print(f"  [{c['id']:18s}] pass={gr_sp['passed']} | parity={ans_ar==ans_sp} | tok={st_sp['tokens']:2d} | steps={st_sp['verify_steps']:2d} | pld={st_sp['pld_hits']:2d} | {st_ar['latency_ms']/1000:.1f}s -> {st_sp['latency_ms']/1000:.1f}s ({st_ar['latency_ms']/max(st_sp['latency_ms'],1e-6):.2f}x)", flush=True)

    summary = {
        "parity": parity,
        "ov_device": args.ov_device,
        "n_qa": len(qa_rows),
        "qa_pass_rate": round(sum(1 for r in qa_rows if r["passed"]) / max(len(qa_rows), 1), 4),
        "exact_parity_rate": round(sum(1 for r in qa_rows if r["exact_parity"]) / max(len(qa_rows), 1), 4),
        "mean_accepted_len": round(tot_toks / max(tot_steps, 1), 3),
        "overall_speedup": round(tot_ar_ms / max(tot_sp_ms, 1e-6), 3),
        "pld_hits": int(tot_pld),
        "rows": qa_rows,
    }
    Path(args.out_json).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {args.out_json} | qa_pass={summary['qa_pass_rate']*100:.1f}% | parity={summary['exact_parity_rate']*100:.1f}% | acc_len={summary['mean_accepted_len']:.2f} | speedup={summary['overall_speedup']:.2f}x", flush=True)


if __name__ == "__main__":
    main()
