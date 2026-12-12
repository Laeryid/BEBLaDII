"""Proof-of-Concept: Masked Diffusion + FlowHead (MAR / Diffusion-LCM style)
on top of BEBLaDII Plan C (step_76500.pt).

Key ideas tested:
  1. Core (GrassmannianAltDiffusionCore) never sees Gaussian noise — only clean
     cells and a learnable deterministic [MASK] cell with MAR cosine masking
     schedule mask_frac in [0.10, 1.00] (including 100% masked starts + VOID).
  2. Context vector z_i (1024D) is extracted right before output_head via a
     forward pre-hook (no edits to core modules).
  3. FlowHead (4-layer AdaLN-Zero MLP, no Attention, ~11.5M params) predicts
     Rectified Flow velocity in scaled cell space (x_0 = V_0 / 0.05) with
     K_noise=4 noise multiplicity per masked cell (MAR trick).
  4. Zero decoder passes during training -> ~3-5x faster on T4/L4!
  5. Evaluates every --eval-every steps on:
     - Test A: Cloze rand15% sharpness (rad, Ent, TokAcc, Top5, CE, GT vs PRED)
     - Test B: Multi-sampling K=4 epistemic spread on 1 masked cell
     - Test C: Full from-scratch generation (100% [MASK] -> 16 MAR steps x 20
       FlowHead steps, CFG=3.0, crystallization by radar_sigma)
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

ALT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = ALT_DIR.parents[1]
PHASE3_DIR = PROJECT_ROOT / "experiments" / "phase 3"
for p in (str(PROJECT_ROOT), str(PHASE3_DIR), str(ALT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from matrix_layers import build_matrix_alt_core
from storage.components.decoder import get_decoder
from storage.components.encoder import get_encoder
from storage.components.plan_c_layers import canonicalize_cell_basis
from storage.components.tokenizer import get_tokenizer
from train_phase3 import (
    N_ANS,
    N_CANVAS,
    N_PROMPT,
    PAD_TOKEN_ID,
    PromptAnswerDataset,
    T_PROMPT,
    compute_radar_sigma,
    detect_void_mask,
    encode_token_ids,
    make_pooling_weights,
    sim_gr,
)

NUM_AXES = 8
AXIS_DIM = 128
CELL_DIM = NUM_AXES * AXIS_DIM  # 1024
LATENT_SCALE = 0.05  # std(V_0) ~ 0.05 -> x_0 = V_0 / 0.05 has std ~ 1.0


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_dim: int, freq_dim: int = 256):
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t: (N,) in [0, 1]
        half = self.freq_dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(1, half)
        )
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0) * 100.0
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return self.mlp(emb.to(self.mlp[0].weight.dtype))


class AdaLNResBlock(nn.Module):
    """MAR-style AdaLN-Zero residual MLP block (bottleneck AdaLN for compact params)."""

    def __init__(self, dim: int = 1024, adaln_r: int = 256):
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.ada = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, adaln_r),
            nn.SiLU(),
            nn.Linear(adaln_r, 3 * dim),
        )
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift, scale, gate = self.ada(c).chunk(3, dim=-1)
        h = self.norm(x) * (1.0 + scale) + shift
        h = self.fc2(F.silu(self.fc1(h)))
        return x + gate * h


class FlowHead(nn.Module):
    """Per-cell Rectified Flow sampler: predicts velocity v = eps - x_0 given (x_t, t, z)."""

    def __init__(self, cell_dim: int = CELL_DIM, cond_dim: int = CELL_DIM, hidden_dim: int = 1024, depth: int = 4, adaln_r: int = 256):
        super().__init__()
        self.in_proj = nn.Linear(cell_dim, hidden_dim)
        self.z_proj = nn.Sequential(
            nn.LayerNorm(cond_dim, eps=1e-6),
            nn.Linear(cond_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.t_emb = TimestepEmbedder(hidden_dim)
        self.blocks = nn.ModuleList([AdaLNResBlock(hidden_dim, adaln_r=adaln_r) for _ in range(depth)])
        self.final_norm = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.final_ada = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_dim, adaln_r),
            nn.SiLU(),
            nn.Linear(adaln_r, 2 * hidden_dim),
        )
        self.out_proj = nn.Linear(hidden_dim, cell_dim)
        nn.init.zeros_(self.final_ada[-1].weight)
        nn.init.zeros_(self.final_ada[-1].bias)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x_t: torch.Tensor, t_loc: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        c = self.z_proj(z) + self.t_emb(t_loc)
        h = self.in_proj(x_t)
        for blk in self.blocks:
            h = blk(h, c)
        shift, scale = self.final_ada(c).chunk(2, dim=-1)
        h = self.final_norm(h) * (1.0 + scale) + shift
        return self.out_proj(h)

    @torch.no_grad()
    def sample(
        self,
        z_cond: torch.Tensor,
        z_uncond: torch.Tensor | None = None,
        cfg: float = 1.0,
        steps: int = 20,
        noise: torch.Tensor | None = None,
        use_amp: bool = False,
        amp_dtype: torch.dtype = torch.float16,
    ) -> torch.Tensor:
        """Euler integration t: 1.0 -> 0.0. Returns canonicalized V in (..., 8, 128)."""
        orig_shape = z_cond.shape[:-1]
        zc = z_cond.reshape(-1, CELL_DIM)
        zu = z_uncond.reshape(-1, CELL_DIM) if (z_uncond is not None and cfg != 1.0) else None
        M = zc.shape[0]
        device = zc.device

        x = noise.reshape(M, CELL_DIM).to(device=device, dtype=torch.float32) if noise is not None else torch.randn((M, CELL_DIM), device=device, dtype=torch.float32)
        t_grid = torch.linspace(1.0, 0.0, steps + 1, device=device, dtype=torch.float32)
        for s in range(steps):
            tc = t_grid[s]
            dt = tc - t_grid[s + 1]
            t_vec = torch.full((M,), float(tc.item()), device=device, dtype=torch.float32)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                vc = self.forward(x, t_vec, zc).float()
                if zu is not None:
                    vu = self.forward(x, t_vec, zu).float()
                    v = vu + float(cfg) * (vc - vu)
                else:
                    v = vc
            x = x - dt * v

        V = (x * LATENT_SCALE).view(*orig_shape, NUM_AXES, AXIS_DIM)
        V_canon, _ = canonicalize_cell_basis(V)
        return V_canon


def extract_core_context(
    model: nn.Module,
    V_in: torch.Tensor,
    t_mat: torch.Tensor,
    Vp: torch.Tensor,
    pv: torch.Tensor,
    mf: torch.Tensor,
    rk: torch.Tensor,
) -> torch.Tensor:
    """Run core and capture pre-output_head hidden state x_ans -> (B, N_CANVAS, 1024)."""
    captured: Dict[str, torch.Tensor] = {}

    def _hook(_mod, inputs):
        captured["x_ans"] = inputs[0]

    h = model.output_head.register_forward_pre_hook(_hook)
    try:
        model(
            V_t=V_in,
            t_mat=t_mat,
            V_prompt=Vp,
            prompt_valid_mask=pv,
            prompt_attn_mask=pv,
            m_prompt=mf,
            radar_sigma=rk,
        )
    finally:
        h.remove()

    x_ans = captured["x_ans"]
    return x_ans.reshape(V_in.shape[0], V_in.shape[1], CELL_DIM)


def sample_mar_mask(av: torch.Tensor, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample MAR cosine mask across ALL N_ANS cells (content + VOID) so model learns length too.
    Returns:
      mask_in:   (B, N_ANS) bool — cells replaced with [MASK]
      loss_mask: (B, N_ANS) bool — balanced subset of masked cells used for FlowHead loss
                 (all masked content + up to max(16, n_masked_content) masked VOID cells)
    """
    B, N = av.shape
    mask_in = torch.zeros((B, N), dtype=torch.bool, device=device)
    loss_mask = torch.zeros((B, N), dtype=torch.bool, device=device)

    for b in range(B):
        r = float(torch.rand(1).item())
        if r < 0.15:
            frac = 1.0
        elif r < 0.30:
            frac = 0.15
        else:
            u = float(torch.rand(1).item())
            frac = max(0.08, math.cos(u * math.pi * 0.5))

        k = max(1, int(round(N * frac)))
        if k >= N:
            mask_in[b] = True
        else:
            perm = torch.randperm(N, device=device)[:k]
            mask_in[b, perm] = True

        # Balance content vs VOID in FlowHead loss so VOID doesn't dominate 3:1
        m_content = mask_in[b] & av[b]
        m_void = mask_in[b] & (~av[b])
        loss_mask[b] |= m_content
        void_idx = torch.nonzero(m_void, as_tuple=False).squeeze(-1)
        n_c = int(m_content.sum().item())
        n_v_keep = min(int(void_idx.numel()), max(16, n_c))
        if n_v_keep > 0:
            v_perm = torch.randperm(int(void_idx.numel()), device=device)[:n_v_keep]
            loss_mask[b, void_idx[v_perm]] = True

    return mask_in, loss_mask


@torch.no_grad()
def encode_batch(
    batch: Dict[str, torch.Tensor],
    encoder: nn.Module,
    sw_mask: torch.Tensor,
    sep_canon: torch.Tensor,
    void_canon: torch.Tensor,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> Dict[str, torch.Tensor]:
    p_ids = batch["prompt_ids"].to(device, non_blocking=True)
    a_ids = batch["ans_ids"].to(device, non_blocking=True)
    B = p_ids.shape[0]
    w_p = batch["prompt_weights"].to(device, non_blocking=True) if "prompt_weights" in batch else make_pooling_weights(p_ids, sw_mask)
    w_a = batch["ans_weights"].to(device, non_blocking=True) if "ans_weights" in batch else make_pooling_weights(a_ids, sw_mask)

    pv = (p_ids.view(B, N_PROMPT, 4) != PAD_TOKEN_ID).sum(dim=-1) > 0
    av = (a_ids.view(B, N_ANS, 4) != PAD_TOKEN_ID).sum(dim=-1) > 0

    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        Vp_raw = encoder(p_ids, w_p).float()
        Va_raw = encoder(a_ids, w_a).float()

    Vp, _ = canonicalize_cell_basis(Vp_raw)
    Va, _ = canonicalize_cell_basis(Va_raw)
    Vp = torch.where(pv.unsqueeze(-1).unsqueeze(-1), Vp, void_canon.expand(B, N_PROMPT, NUM_AXES, AXIS_DIM))
    Va = torch.where(av.unsqueeze(-1).unsqueeze(-1), Va, void_canon.expand(B, N_ANS, NUM_AXES, AXIS_DIM))
    V_0 = torch.cat([sep_canon.expand(B, 1, NUM_AXES, AXIS_DIM), Va], dim=1)
    return {
        "V_prompt": Vp,
        "V_0": V_0,
        "V_ans": Va,
        "pv": pv,
        "av": av,
        "a_toks": a_ids.view(B, N_ANS, 4),
    }


@torch.no_grad()
def mar_generate(
    model: nn.Module,
    flow_head: FlowHead,
    mask_cell: nn.Parameter,
    decoder: nn.Module,
    Vp: torch.Tensor,
    pv: torch.Tensor,
    sep_canon: torch.Tensor,
    void_canon: torch.Tensor,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    mar_steps: int = 16,
    flow_steps: int = 20,
    cfg: float = 3.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """From-scratch generation: 100% [MASK] -> mar_steps MAR crystallization by radar_sigma."""
    B = Vp.shape[0]
    V_ans = mask_cell.expand(B, N_ANS, NUM_AXES, AXIS_DIM).clone()
    is_masked = torch.ones((B, N_ANS), dtype=torch.bool, device=device)
    mf1 = torch.ones((B, 1), dtype=torch.float32, device=device)
    mf0 = torch.zeros((B, 1), dtype=torch.float32, device=device)

    for s in range(mar_steps):
        t_mat = torch.zeros((B, N_CANVAS), dtype=torch.float32, device=device)
        t_mat[:, 1:] = is_masked.float()
        V_in = torch.cat([sep_canon.expand(B, 1, NUM_AXES, AXIS_DIM), V_ans], dim=1)
        rk = compute_radar_sigma(decoder, V_in, use_amp=use_amp, amp_dtype=amp_dtype)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            z_c = extract_core_context(model, V_in, t_mat, Vp, pv, mf1, rk)[:, 1:]
            z_u = extract_core_context(model, V_in, t_mat, Vp, pv, mf0, rk)[:, 1:] if cfg != 1.0 else None

        # Sample ALL currently masked cells via FlowHead
        V_cand = V_ans.clone()
        if is_masked.any():
            zc_m = z_c[is_masked]
            zu_m = z_u[is_masked] if z_u is not None else None
            V_samp = flow_head.sample(zc_m, zu_m, cfg=cfg, steps=flow_steps, use_amp=use_amp, amp_dtype=amp_dtype)
            V_cand[is_masked] = V_samp

        if s == mar_steps - 1:
            V_ans = V_cand
            is_masked.zero_()
            break

        # Score candidates by NoiseRadarHead (lower radar = sharper/more confident)
        V_cand_full = torch.cat([sep_canon.expand(B, 1, NUM_AXES, AXIS_DIM), V_cand], dim=1)
        rad_cand = compute_radar_sigma(decoder, V_cand_full, use_amp=use_amp, amp_dtype=amp_dtype)[:, 1:]

        # Cosine schedule: how many cells should remain masked after step s
        ratio = float(s + 1) / float(mar_steps)
        n_remain = int(round(N_ANS * math.cos(ratio * math.pi * 0.5)))

        for b in range(B):
            m_idx = torch.nonzero(is_masked[b], as_tuple=False).squeeze(-1)
            n_cur = int(m_idx.numel())
            n_commit = max(1, n_cur - n_remain)
            n_commit = min(n_commit, n_cur)
            scores = rad_cand[b, m_idx]
            # Small left-to-right tie-break bias so narrative flows naturally
            pos_bias = (m_idx.float() / float(N_ANS)) * 0.03
            best_local = torch.argsort(scores + pos_bias)[:n_commit]
            commit_idx = m_idx[best_local]
            V_ans[b, commit_idx] = V_cand[b, commit_idx]
            is_masked[b, commit_idx] = False

    V_final_full = torch.cat([sep_canon.expand(B, 1, NUM_AXES, AXIS_DIM), V_ans], dim=1)
    rad_final = compute_radar_sigma(decoder, V_final_full, use_amp=use_amp, amp_dtype=amp_dtype)[:, 1:]
    return V_ans, rad_final


@torch.no_grad()
def evaluate_mar(
    step: int,
    model: nn.Module,
    flow_head: FlowHead,
    mask_cell: nn.Parameter,
    encoder: nn.Module,
    decoder: nn.Module,
    tokenizer,
    val_cache: List[Dict[str, torch.Tensor]],
    fixed_prompts: Tuple[List[str], torch.Tensor, torch.Tensor],
    sep_canon: torch.Tensor,
    void_canon: torch.Tensor,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    flow_steps: int = 20,
    mar_steps: int = 16,
) -> None:
    model.eval()
    flow_head.eval()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    g = torch.Generator(device="cpu").manual_seed(1234)
    tot_sim, tot_acc, tot_acc_np, tot_top5, tot_ce, tot_ent, tot_rad = [], [], [], [], [], [], []
    cloze_examples: List[str] = []
    multisamp_logs: List[str] = []

    for b_idx, item in enumerate(val_cache):
        Vp = item["V_prompt"].to(device)
        V_0 = item["V_0"].to(device)
        Va = item["V_ans"].to(device)
        pv = item["pv"].to(device)
        av = item["av"].to(device)
        a_toks = item["a_toks"].to(device)
        B = V_0.shape[0]
        mf1 = torch.ones((B, 1), dtype=torch.float32, device=device)

        # --- Test A: Cloze rand15% on content cells ---
        mask = torch.zeros((B, N_ANS), dtype=torch.bool, device=device)
        for b in range(B):
            v_idx = torch.nonzero(av[b], as_tuple=False).squeeze(-1)
            n_v = int(v_idx.numel())
            if n_v >= 2:
                k = max(1, int(round(n_v * 0.15)))
                perm = torch.randperm(n_v, generator=g)[:k].to(device)
                mask[b, v_idx[perm]] = True

        t_mat = torch.zeros((B, N_CANVAS), dtype=torch.float32, device=device)
        t_mat[:, 1:] = mask.float()
        V_in = V_0.clone()
        V_in[:, 1:] = torch.where(mask.unsqueeze(-1).unsqueeze(-1), mask_cell.expand(B, N_ANS, NUM_AXES, AXIS_DIM), Va)
        rk = compute_radar_sigma(decoder, V_in, use_amp=use_amp, amp_dtype=amp_dtype)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            z_ans = extract_core_context(model, V_in, t_mat, Vp, pv, mf1, rk)[:, 1:]

        V_pred_ans = Va.clone()
        V_samp = flow_head.sample(z_ans[mask], steps=flow_steps, use_amp=use_amp, amp_dtype=amp_dtype)
        V_pred_ans[mask] = V_samp

        V_pred_full = torch.cat([sep_canon.expand(B, 1, NUM_AXES, AXIS_DIM), V_pred_ans], dim=1)
        rad_hat = compute_radar_sigma(decoder, V_pred_full, use_amp=use_amp, amp_dtype=amp_dtype)[:, 1:]
        s_gr = sim_gr(V_pred_ans, Va)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            logits = decoder(V_pred_ans).float().view(B, N_ANS, 4, -1)

        m_lg = logits[mask]
        m_tg = a_toks[mask]
        del logits
        m_pr = m_lg.argmax(dim=-1)
        m_t5 = m_lg.topk(5, dim=-1).indices
        m_pb = F.softmax(m_lg, dim=-1)
        m_ent = -(m_pb * m_pb.clamp_min(1e-12).log()).sum(dim=-1)

        tot_sim.append(float(s_gr[mask].mean().item()))
        tot_acc.append(float((m_pr == m_tg).float().mean().item()))
        np_m = m_tg != PAD_TOKEN_ID
        if np_m.any():
            tot_acc_np.append(float((m_pr[np_m] == m_tg[np_m]).float().mean().item()))
        tot_top5.append(float((m_t5 == m_tg.unsqueeze(-1)).any(dim=-1).float().mean().item()))
        tot_ce.append(float(F.cross_entropy(m_lg.reshape(-1, m_lg.shape[-1]), m_tg.reshape(-1)).item()))
        tot_ent.append(float(m_ent.mean().item()))
        tot_rad.append(float(rad_hat[mask].mean().item()))
        del m_lg, m_pb

        # --- Test B: Single-cell Cloze + Multi-sampling K=4 on batch 0 ---
        if b_idx == 0:
            for b in range(min(4, B)):
                n_c = int(av[b].sum().item())
                if n_c < 4:
                    continue
                mid = min(max(2, n_c // 3), n_c - 1)
                c_mask = torch.zeros((1, N_ANS), dtype=torch.bool, device=device)
                c_mask[0, mid] = True
                t_c = torch.zeros((1, N_CANVAS), dtype=torch.float32, device=device)
                t_c[0, 1 + mid] = 1.0
                V_in_c = V_0[b : b + 1].clone()
                V_in_c[0, 1 + mid] = mask_cell[0, 0]
                rk_c = compute_radar_sigma(decoder, V_in_c, use_amp=use_amp, amp_dtype=amp_dtype)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    z_1 = extract_core_context(model, V_in_c, t_c, Vp[b : b + 1], pv[b : b + 1], mf1[:1], rk_c)[0, 1 + mid]

                # Sample K=4 independent cells from FlowHead
                K = 4
                z_k = z_1.unsqueeze(0).expand(K, CELL_DIM)
                V_k = flow_head.sample(z_k, steps=flow_steps, use_amp=use_amp, amp_dtype=amp_dtype)  # (K, 8, 128)
                # Pairwise similarity across K samples (epistemic spread!)
                pw_sims = []
                for i in range(K):
                    for j in range(i + 1, K):
                        pw_sims.append(float(sim_gr(V_k[i : i + 1], V_k[j : j + 1]).item()))
                pw_mean = sum(pw_sims) / max(1, len(pw_sims))

                # Decode all K samples in context
                V_ctx_k = Va[b : b + 1].expand(K, N_ANS, NUM_AXES, AXIS_DIM).clone()
                V_ctx_k[:, mid] = V_k
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    lg_k = decoder(V_ctx_k).float().view(K, N_ANS, 4, -1)[:, mid]
                preds_k = lg_k.argmax(dim=-1)  # (K, 4)
                del lg_k

                gt_s = tokenizer.decode(a_toks[b, mid].tolist()).replace("\n", "\\n")
                cl = tokenizer.decode(a_toks[b, max(0, mid - 2) : mid].reshape(-1).tolist()).replace("\n", "\\n")
                cr = tokenizer.decode(a_toks[b, mid + 1 : min(N_ANS, mid + 3)].reshape(-1).tolist()).replace("\n", "\\n")
                s0 = tokenizer.decode(preds_k[0].tolist()).replace("\n", "\\n")
                cloze_examples.append(f"    [cloze b={b} cell={mid}] '{cl}' | GT='{gt_s}' vs S0='{s0}' | '{cr}'")
                if b < 2:
                    all_s = [tokenizer.decode(preds_k[k_i].tolist()).replace("\n", "\\n") for k_i in range(K)]
                    multisamp_logs.append(f"    [multiK=4 b={b} pwSim={pw_mean:.3f}] GT='{gt_s}' | samples={all_s}")

        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(
        f"\n[EVAL step={step:4d}] Test A (rand15% + FlowHead): SimGr={sum(tot_sim)/len(tot_sim):.4f} "
        f"TokAcc={sum(tot_acc)/len(tot_acc):.3f} (noPad={sum(tot_acc_np)/max(1,len(tot_acc_np)):.3f}) "
        f"Top5={sum(tot_top5)/len(tot_top5):.3f} CE={sum(tot_ce)/len(tot_ce):.2f} "
        f"Ent={sum(tot_ent)/len(tot_ent):.2f} rad={sum(tot_rad)/len(tot_rad):.3f}",
        flush=True,
    )
    for ln in cloze_examples:
        print(ln, flush=True)
    for ln in multisamp_logs:
        print(ln, flush=True)

    # --- Test C: Full from-scratch generation (100% [MASK] -> MAR + FlowHead, CFG=3.0) ---
    q_texts, Vp_fix, pv_fix = fixed_prompts
    V_gen, rad_gen = mar_generate(
        model, flow_head, mask_cell, decoder,
        Vp_fix.to(device), pv_fix.to(device), sep_canon, void_canon,
        device, use_amp, amp_dtype, mar_steps=mar_steps, flow_steps=flow_steps, cfg=3.0,
    )
    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        lg_g = decoder(V_gen).float().view(len(q_texts), N_ANS, 4, -1)
    pb_g = F.softmax(lg_g, dim=-1)
    ent_g = -(pb_g * pb_g.clamp_min(1e-12).log()).sum(dim=-1)
    toks_g = lg_g.argmax(dim=-1)
    del lg_g, pb_g

    print(f"  Test C (100% [MASK] -> {mar_steps} MAR steps x {flow_steps} Flow steps, CFG=3.0):", flush=True)
    for i, q in enumerate(q_texts):
        is_v = detect_void_mask(V_gen[i : i + 1], void_canon.view(NUM_AXES, AXIS_DIM))[0]
        v_idx = torch.where(is_v)[0]
        vs = int(v_idx[0].item()) if v_idx.numel() > 0 else -1
        nk = vs if vs > 0 else 32
        rad_k = float(rad_gen[i, : max(1, nk)].mean().item())
        ent_k = float(ent_g[i, : max(1, nk)].mean().item())
        txt = tokenizer.decode(toks_g[i, : min(nk, 32)].reshape(-1).tolist()).replace("\n", "\\n")
        print(f"    [{i}] void={vs:3d} rad={rad_k:.3f} ent={ent_k:.2f} | Q='{q[:55]}...' -> A='{txt[:150]}'", flush=True)

    if device.type == "cuda":
        torch.cuda.empty_cache()
    model.train()
    flow_head.train()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MAR Masked Diffusion + FlowHead PoC on Plan C")
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--train-parquet", type=str, required=True)
    p.add_argument("--val-parquet", type=str, required=True)
    p.add_argument("--encoder-weights", type=str, default="")
    p.add_argument("--decoder-weights", type=str, default="")
    p.add_argument("--stopwords-mask", type=str, default="")
    p.add_argument("--steps", type=int, default=2500)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--lr-core", type=float, default=1.5e-4)
    p.add_argument("--lr-flow", type=float, default=3e-4)
    p.add_argument("--warmup-steps", type=int, default=150)
    p.add_argument("--k-noise", type=int, default=4, help="MAR noise multiplicity per masked cell")
    p.add_argument("--flow-depth", type=int, default=4)
    p.add_argument("--flow-steps", type=int, default=20)
    p.add_argument("--mar-steps", type=int, default=16)
    p.add_argument("--cfg-drop", type=float, default=0.10)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--eval-batches", type=int, default=6)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--max-train-rows", type=int, default=40000)
    p.add_argument("--max-val-rows", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke-test", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.smoke_test:
        args.steps = 2
        args.batch_size = 2
        args.grad_accum = 1
        args.eval_every = 2
        args.eval_batches = 1
        args.log_every = 1
        args.max_train_rows = 8
        args.max_val_rows = 4
        args.flow_steps = 4
        args.mar_steps = 4

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.get_device_capability()[0] >= 8) else torch.float16
    print(
        f"[MAR+FlowHead Probe] device={device} | amp={use_amp}({amp_dtype}) | "
        f"steps={args.steps} | bs={args.batch_size}x{args.grad_accum} | K_noise={args.k_noise}",
        flush=True,
    )

    tokenizer = get_tokenizer()
    enc_kwargs = {"device": device}
    if args.encoder_weights:
        enc_kwargs["weights_path"] = args.encoder_weights
    encoder = get_encoder(**enc_kwargs)
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad_(False)

    dec_kwargs = {"device": device, "encoder": encoder}
    if args.decoder_weights:
        dec_kwargs["weights_path"] = args.decoder_weights
    decoder = get_decoder(**dec_kwargs)
    decoder.eval()
    for p in decoder.parameters():
        p.requires_grad_(False)

    sep_vec = torch.load(PROJECT_ROOT / "storage" / "components" / "sep_concept.pt", map_location=device, weights_only=True).float()
    void_vec = torch.load(PROJECT_ROOT / "storage" / "components" / "void_concept.pt", map_location=device, weights_only=True).float()
    sep_canon, _ = canonicalize_cell_basis(sep_vec.view(1, 1, NUM_AXES, AXIS_DIM))
    void_canon, _ = canonicalize_cell_basis(void_vec.view(1, 1, NUM_AXES, AXIS_DIM))

    if args.stopwords_mask and os.path.exists(args.stopwords_mask):
        sw_mask = torch.load(args.stopwords_mask, map_location="cpu", weights_only=False)
        if isinstance(sw_mask, dict):
            sw_mask = next(v for v in sw_mask.values() if isinstance(v, torch.Tensor))
        sw_mask = sw_mask.to(device)
    else:
        sw_mask = torch.zeros(int(getattr(tokenizer, "vocab_size", 131072)), dtype=torch.bool, device=device)

    model = build_matrix_alt_core(
        void_ref=void_canon.view(NUM_AXES, AXIS_DIM),
        variant="all_matrix_safe",
        preset="standard",
        arch_version="v2",
        phm_rank=4,
        adaln_bottleneck_r=64,
        output_head_phm_rank=8,
    ).to(device)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    sd = ck.get("ema_state_dict") or ck.get("model_state_dict")
    sd = {k: v for k, v in sd.items() if k != "__num_updates__"}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    # Freeze unused output_head so 100% gradient flows cleanly through pre-output_head z_i
    for p in model.output_head.parameters():
        p.requires_grad_(False)

    flow_head = FlowHead(cell_dim=CELL_DIM, cond_dim=CELL_DIM, hidden_dim=1024, depth=args.flow_depth, adaln_r=256).to(device)
    mask_cell = nn.Parameter(torch.zeros((1, 1, NUM_AXES, AXIS_DIM), device=device, dtype=torch.float32))
    n_flow = sum(p.numel() for p in flow_head.parameters()) / 1e6
    print(f"[Model] Loaded {args.ckpt} (step={ck.get('step')}) | FlowHead={n_flow:.2f}M params", flush=True)

    train_ds = PromptAnswerDataset(args.train_parquet, tokenizer, sw_mask.cpu(), max_rows=args.max_train_rows, is_validation=False)
    val_ds = PromptAnswerDataset(args.val_parquet, tokenizer, sw_mask.cpu(), max_rows=args.max_val_rows, is_validation=True)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=min(4, args.batch_size), shuffle=False, drop_last=False, num_workers=0)

    print(f"[Val Cache] Pre-encoding {args.eval_batches} validation batches...", flush=True)
    val_cache = []
    for i, vb in enumerate(val_loader):
        if i >= args.eval_batches:
            break
        enc_v = encode_batch(vb, encoder, sw_mask, sep_canon, void_canon, device, use_amp, amp_dtype)
        val_cache.append({k: v.cpu() for k, v in enc_v.items()})

    # Fixed prompts for Test C (from-scratch 100% [MASK] generation)
    q_texts = [
        "Explain why normalized Grassmannian density similarity stays bounded in [0, 1].",
        "Write a short Python function that checks whether an integer is prime.",
        "What is the Hausdorff dimension of the Sierpinski triangle if the iteration process is repeated 7 times?",
    ]
    q_ids_list = []
    for q in q_texts:
        ids = encode_token_ids(tokenizer, q)[:T_PROMPT]
        ids = ids + [PAD_TOKEN_ID] * (T_PROMPT - len(ids))
        q_ids_list.append(ids)
    q_ids = torch.tensor(q_ids_list, dtype=torch.long, device=device)
    pv_fix = (q_ids.view(len(q_texts), N_PROMPT, 4) != PAD_TOKEN_ID).sum(dim=-1) > 0
    w_qf = make_pooling_weights(q_ids, sw_mask)
    with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        Vp_fix, _ = canonicalize_cell_basis(encoder(q_ids, w_qf).float())
    Vp_fix = torch.where(pv_fix.unsqueeze(-1).unsqueeze(-1), Vp_fix, void_canon.expand(len(q_texts), N_PROMPT, NUM_AXES, AXIS_DIM))
    fixed_prompts = (q_texts, Vp_fix.cpu(), pv_fix.cpu())

    core_params = [p for p in model.parameters() if p.requires_grad] + [mask_cell]
    flow_params = list(flow_head.parameters())
    opt = torch.optim.AdamW(
        [
            {"params": core_params, "lr": args.lr_core},
            {"params": flow_params, "lr": args.lr_flow},
        ],
        weight_decay=0.01,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    def lr_scale(step_i: int) -> float:
        if step_i < args.warmup_steps:
            return float(step_i + 1) / float(max(1, args.warmup_steps))
        prog = float(step_i - args.warmup_steps) / float(max(1, args.steps - args.warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    # Baseline eval at step 0 (untrained FlowHead -> sanity check)
    evaluate_mar(
        0, model, flow_head, mask_cell, encoder, decoder, tokenizer, val_cache, fixed_prompts,
        sep_canon, void_canon, device, use_amp, amp_dtype, flow_steps=args.flow_steps, mar_steps=args.mar_steps,
    )

    model.train()
    flow_head.train()
    train_iter = iter(train_loader)
    t_start = time.time()
    acc_loss = 0.0
    log_n = 0

    for step in range(1, args.steps + 1):
        sc = lr_scale(step - 1)
        opt.param_groups[0]["lr"] = args.lr_core * sc
        opt.param_groups[1]["lr"] = args.lr_flow * sc
        opt.zero_grad(set_to_none=True)

        step_loss = 0.0
        for _ in range(args.grad_accum):
            try:
                batch = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                batch = next(train_iter)

            enc = encode_batch(batch, encoder, sw_mask, sep_canon, void_canon, device, use_amp, amp_dtype)
            Vp, V_0, Va, pv, av = enc["V_prompt"], enc["V_0"], enc["V_ans"], enc["pv"], enc["av"]
            B = V_0.shape[0]
            mask_in, loss_mask = sample_mar_mask(av, device)

            t_mat = torch.zeros((B, N_CANVAS), dtype=torch.float32, device=device)
            t_mat[:, 1:] = mask_in.float()
            V_in = V_0.clone()
            V_in[:, 1:] = torch.where(
                mask_in.unsqueeze(-1).unsqueeze(-1),
                mask_cell.expand(B, N_ANS, NUM_AXES, AXIS_DIM),
                Va,
            )
            mf = (torch.rand((B, 1), device=device) >= args.cfg_drop).float()
            with torch.no_grad():
                rk = compute_radar_sigma(decoder, V_in, use_amp=use_amp, amp_dtype=amp_dtype)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                z_ans = extract_core_context(model, V_in, t_mat, Vp, pv, mf, rk)[:, 1:]
                z_m = z_ans[loss_mask]  # (M, 1024)
                x0_m = Va[loss_mask].float().reshape(-1, CELL_DIM) / LATENT_SCALE  # (M, 1024)

                # MAR noise multiplicity: K_noise independent (t_loc, eps) per masked cell
                M = z_m.shape[0]
                K = args.k_noise
                z_rep = z_m.unsqueeze(1).expand(M, K, CELL_DIM).reshape(M * K, CELL_DIM)
                x0_rep = x0_m.unsqueeze(1).expand(M, K, CELL_DIM).reshape(M * K, CELL_DIM)
                # Logit-normal timestep sampling (SD3 / Flux)
                t_loc = torch.sigmoid(torch.randn((M * K,), device=device, dtype=torch.float32))
                eps = torch.randn_like(x0_rep)
                x_t = (1.0 - t_loc.unsqueeze(-1)) * x0_rep + t_loc.unsqueeze(-1) * eps
                v_target = eps - x0_rep

                v_pred = flow_head(x_t, t_loc, z_rep).float()
                loss = F.mse_loss(v_pred, v_target) / float(args.grad_accum)

            scaler.scale(loss).backward()
            step_loss += float(loss.item())
            del z_ans, z_m, x0_m, z_rep, x0_rep, v_pred, loss

        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(core_params + flow_params, 1.0)
        scaler.step(opt)
        scaler.update()

        acc_loss += step_loss
        log_n += 1

        if step % args.log_every == 0 or step == 1:
            el = time.time() - t_start
            sps = step / max(el, 1e-6)
            print(
                f"[step {step:4d}/{args.steps}] flow_mse={acc_loss/log_n:.4f} "
                f"lr_c={opt.param_groups[0]['lr']:.2e} lr_f={opt.param_groups[1]['lr']:.2e} "
                f"| {sps:.2f} step/s ({el:.0f}s)",
                flush=True,
            )
            acc_loss = 0.0
            log_n = 0

        if step % args.eval_every == 0 or step == args.steps:
            evaluate_mar(
                step, model, flow_head, mask_cell, encoder, decoder, tokenizer, val_cache, fixed_prompts,
                sep_canon, void_canon, device, use_amp, amp_dtype, flow_steps=args.flow_steps, mar_steps=args.mar_steps,
            )

    print(f"\n[Done] Total elapsed: {(time.time() - t_start)/60.0:.1f} min", flush=True)


if __name__ == "__main__":
    main()
