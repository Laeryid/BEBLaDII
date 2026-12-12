"""Clean Latent-MLM / Cloze Diagnostic Experiment for BEBLaDII Phase 3 Alt v2.

Purpose:
  Test whether the 22.9M GrassmannianAltDiffusionCore CAN learn true contextual
  language modeling in the continuous 4-token-per-cell (8, 128) latent space
  when local Gaussian denoising (t < 0.8) is completely removed.

Setup:
  - Starts from a Phase 3 Alt v2 checkpoint (EMA weights, e.g., step_76500.pt).
  - Replaces Gaussian noise with a clean learnable deterministic [MASK] cell
    at t=1.0 on 15% of content cells (mixture of random masks, 1-cell cloze,
    and 2-4 cell contiguous spans); all other cells remain clean (t=0.0).
  - Loss:
      L = L_ce_mask (through frozen Plan C decoder on full sequence context)
        + 0.5 * L_grass_mask (keeps V_hat on Grassmannian manifold)
        + 0.2 * L_anchor_clean (preserves clean context cells)
  - Validates every --eval-every steps on:
      (1) rand_15% masking: SimGr, TokAcc, Top5, CE, radar, clean_keep_Acc
      (2) cloze_1cell (single masked cell): metrics + printed GT vs PRED text
      (3) iterative 4-cell completion with discrete re-encoding (decode -> encode)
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
    compute_radar_sigma,
    make_pooling_weights,
    sim_gr,
)

NUM_AXES = 8
AXIS_DIM = 128


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Latent-MLM / Cloze capacity probe for BEBLaDII Plan C")
    p.add_argument("--ckpt", type=str, required=True, help="Path to Phase 3 Alt v2 checkpoint (.pt)")
    p.add_argument("--train-parquet", type=str, required=True)
    p.add_argument("--val-parquet", type=str, required=True)
    p.add_argument("--encoder-weights", type=str, default="")
    p.add_argument("--decoder-weights", type=str, default="")
    p.add_argument("--stopwords-mask", type=str, default="")
    p.add_argument("--steps", type=int, default=2500)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--warmup-steps", type=int, default=100)
    p.add_argument("--mask-frac", type=float, default=0.15)
    p.add_argument("--w-ce", type=float, default=1.0)
    p.add_argument("--w-grass", type=float, default=0.5)
    p.add_argument("--w-anchor", type=float, default=0.2)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--eval-batches", type=int, default=8)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--max-train-rows", type=int, default=40000)
    p.add_argument("--max-val-rows", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke-test", action="store_true")
    return p.parse_args()


def sample_mlm_mask(av: torch.Tensor, mask_frac: float, device: torch.device) -> torch.Tensor:
    """Sample boolean mask (B, N_ANS) strictly inside content cells `av`.
    Mix: 75% random cells (~mask_frac), 15% contiguous span (2..4 cells), 10% single cloze cell.
    """
    B, N = av.shape
    mask = torch.zeros((B, N), dtype=torch.bool, device=device)
    for b in range(B):
        valid_idx = torch.nonzero(av[b], as_tuple=False).squeeze(-1)
        n_v = int(valid_idx.numel())
        if n_v < 2:
            if n_v == 1:
                mask[b, valid_idx[0]] = True
            continue
        r = float(torch.rand(1).item())
        if r < 0.10:
            # Single cloze cell
            pick = int(torch.randint(0, n_v, (1,)).item())
            mask[b, valid_idx[pick]] = True
        elif r < 0.25 and n_v >= 4:
            # Contiguous span of 2..4 cells
            span_len = min(int(torch.randint(2, 5, (1,)).item()), max(2, n_v // 3))
            start = int(torch.randint(0, n_v - span_len + 1, (1,)).item())
            mask[b, valid_idx[start : start + span_len]] = True
        else:
            # Random cells (~mask_frac)
            k = max(1, int(round(n_v * mask_frac)))
            perm = torch.randperm(n_v, device=device)[:k]
            mask[b, valid_idx[perm]] = True
    return mask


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
def evaluate_cloze(
    step: int,
    model: nn.Module,
    mask_cell: nn.Parameter,
    encoder: nn.Module,
    decoder: nn.Module,
    tokenizer,
    val_cache: List[Dict[str, torch.Tensor]],
    sw_mask: torch.Tensor,
    sep_canon: torch.Tensor,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    mask_frac: float,
) -> Dict[str, float]:
    model.eval()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    g = torch.Generator(device="cpu").manual_seed(1234)

    # 1) Rand 15% masking across val_cache
    tot_sim, tot_acc, tot_acc_nopad, tot_acc5, tot_ce, tot_ent, tot_rad, tot_clean_acc = [], [], [], [], [], [], [], []
    # 2) Single-cell cloze across val_cache
    c1_sim, c1_acc, c1_acc_nopad, c1_acc5, c1_ce = [], [], [], [], []
    cloze_examples: List[str] = []

    for b_idx, item in enumerate(val_cache):
        Vp = item["V_prompt"].to(device)
        V_0 = item["V_0"].to(device)
        Va = item["V_ans"].to(device)
        pv = item["pv"].to(device)
        av = item["av"].to(device)
        a_toks = item["a_toks"].to(device)
        B = V_0.shape[0]
        mf = torch.ones((B, 1), dtype=torch.float32, device=device)

        # --- Rand 15% ---
        mask = torch.zeros((B, N_ANS), dtype=torch.bool, device=device)
        for b in range(B):
            valid_idx = torch.nonzero(av[b], as_tuple=False).squeeze(-1)
            n_v = int(valid_idx.numel())
            if n_v >= 2:
                k = max(1, int(round(n_v * mask_frac)))
                perm = torch.randperm(n_v, generator=g)[:k].to(device)
                mask[b, valid_idx[perm]] = True

        t_mat = torch.zeros((B, N_CANVAS), dtype=torch.float32, device=device)
        t_mat[:, 1:] = mask.float()
        V_in = V_0.clone()
        V_in[:, 1:] = torch.where(mask.unsqueeze(-1).unsqueeze(-1), mask_cell.expand(B, N_ANS, NUM_AXES, AXIS_DIM), Va)
        rk = compute_radar_sigma(decoder, V_in, use_amp=use_amp, amp_dtype=amp_dtype)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            v0_hat, _, _ = model(
                V_t=V_in,
                t_mat=t_mat,
                V_prompt=Vp,
                prompt_valid_mask=pv,
                prompt_attn_mask=pv,
                m_prompt=mf,
                radar_sigma=rk,
            )
            v_ans_hat = v0_hat[:, 1:].float()
            v_dec_in = torch.where(mask.unsqueeze(-1).unsqueeze(-1), v_ans_hat, Va)
            logits_m = decoder(v_dec_in).float().view(B, N_ANS, 4, -1)

        rad_hat = compute_radar_sigma(decoder, v0_hat.float(), use_amp=use_amp, amp_dtype=amp_dtype)[:, 1:]
        s_gr = sim_gr(v_ans_hat, Va)

        m_logits = logits_m[mask]
        m_targ = a_toks[mask]
        del logits_m
        m_probs = F.softmax(m_logits, dim=-1)
        m_ent = -(m_probs * m_probs.clamp_min(1e-12).log()).sum(dim=-1)
        m_pred = m_logits.argmax(dim=-1)
        m_top5 = m_logits.topk(5, dim=-1).indices

        tot_sim.append(float(s_gr[mask].mean().item()))
        tot_acc.append(float((m_pred == m_targ).float().mean().item()))
        nopad = m_targ != PAD_TOKEN_ID
        if nopad.any():
            tot_acc_nopad.append(float((m_pred[nopad] == m_targ[nopad]).float().mean().item()))
        tot_acc5.append(float((m_top5 == m_targ.unsqueeze(-1)).any(dim=-1).float().mean().item()))
        tot_ce.append(float(F.cross_entropy(m_logits.reshape(-1, m_logits.shape[-1]), m_targ.reshape(-1)).item()))
        tot_ent.append(float(m_ent.mean().item()))
        tot_rad.append(float(rad_hat[mask].mean().item()))
        del m_logits, m_probs

        clean_m = av & (~mask)
        if clean_m.any():
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits_full = decoder(v_ans_hat).float().view(B, N_ANS, 4, -1)
            c_pred = logits_full[clean_m].argmax(dim=-1)
            tot_clean_acc.append(float((c_pred == a_toks[clean_m]).float().mean().item()))
            del logits_full

        # --- Single-cell Cloze (on first 2 val batches) ---
        if b_idx < 2:
            c_mask = torch.zeros((B, N_ANS), dtype=torch.bool, device=device)
            chosen_idx = []
            for b in range(B):
                n_c = int(av[b].sum().item())
                mid = min(max(2, n_c // 3), max(0, n_c - 1))
                c_mask[b, mid] = True
                chosen_idx.append(mid)
            t_c = torch.zeros((B, N_CANVAS), dtype=torch.float32, device=device)
            t_c[:, 1:] = c_mask.float()
            V_in_c = V_0.clone()
            V_in_c[:, 1:] = torch.where(c_mask.unsqueeze(-1).unsqueeze(-1), mask_cell.expand(B, N_ANS, NUM_AXES, AXIS_DIM), Va)
            rk_c = compute_radar_sigma(decoder, V_in_c, use_amp=use_amp, amp_dtype=amp_dtype)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                v0_c, _, _ = model(
                    V_t=V_in_c,
                    t_mat=t_c,
                    V_prompt=Vp,
                    prompt_valid_mask=pv,
                    prompt_attn_mask=pv,
                    m_prompt=mf,
                    radar_sigma=rk_c,
                )
                v_c_ans = v0_c[:, 1:].float()
                v_c_dec = torch.where(c_mask.unsqueeze(-1).unsqueeze(-1), v_c_ans, Va)
                lg_c = decoder(v_c_dec).float().view(B, N_ANS, 4, -1)
            s_c = sim_gr(v_c_ans, Va)
            cm_lg = lg_c[c_mask]
            cm_tg = a_toks[c_mask]
            cm_pr = cm_lg.argmax(dim=-1)
            cm_t5 = cm_lg.topk(5, dim=-1).indices
            c1_sim.append(float(s_c[c_mask].mean().item()))
            c1_acc.append(float((cm_pr == cm_tg).float().mean().item()))
            c_nopad = cm_tg != PAD_TOKEN_ID
            if c_nopad.any():
                c1_acc_nopad.append(float((cm_pr[c_nopad] == cm_tg[c_nopad]).float().mean().item()))
            c1_acc5.append(float((cm_t5 == cm_tg.unsqueeze(-1)).any(dim=-1).float().mean().item()))
            c1_ce.append(float(F.cross_entropy(cm_lg.reshape(-1, cm_lg.shape[-1]), cm_tg.reshape(-1)).item()))

            if b_idx == 0:
                for b in range(min(4, B)):
                    idx = chosen_idx[b]
                    gt_s = tokenizer.decode(a_toks[b, idx].tolist()).replace("\n", "\\n")
                    pr_s = tokenizer.decode(lg_c[b, idx].argmax(dim=-1).tolist()).replace("\n", "\\n")
                    cl = tokenizer.decode(a_toks[b, max(0, idx - 2) : idx].reshape(-1).tolist()).replace("\n", "\\n")
                    cr = tokenizer.decode(a_toks[b, idx + 1 : min(N_ANS, idx + 3)].reshape(-1).tolist()).replace("\n", "\\n")
                    cloze_examples.append(f"    [b={b} cell={idx}] '{cl}' | GT='{gt_s}' vs PRED='{pr_s}' | '{cr}'")
            del lg_c, cm_lg
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # --- 3) Iterative 4-cell re-encoding test on batch 0, sample 0..1 ---
    item0 = val_cache[0]
    Vp0 = item0["V_prompt"][:2].to(device)
    V_00 = item0["V_0"][:2].to(device)
    Va0 = item0["V_ans"][:2].to(device)
    pv0 = item0["pv"][:2].to(device)
    av0 = item0["av"][:2].to(device)
    at0 = item0["a_toks"][:2].to(device)
    B0 = Vp0.shape[0]
    mf0 = torch.ones((B0, 1), dtype=torch.float32, device=device)

    iter_hits = []
    iter_snips = []
    for b in range(B0):
        n_c = int(av0[b].sum().item())
        if n_c < 8:
            continue
        start = max(4, n_c // 2)
        span = min(4, n_c - start)
        cur_va = Va0[b : b + 1].clone()
        cur_toks = at0[b : b + 1].clone()
        # Mask out [start : start + span]
        for j in range(span):
            cur_va[0, start + j] = mask_cell[0, 0]
        pred_span_toks = []
        for j in range(span):
            pos = start + j
            t_it = torch.zeros((1, N_CANVAS), dtype=torch.float32, device=device)
            t_it[0, 1 + pos : 1 + start + span] = 1.0
            V_it = torch.cat([sep_canon.expand(1, 1, NUM_AXES, AXIS_DIM), cur_va], dim=1)
            rk_it = compute_radar_sigma(decoder, V_it, use_amp=use_amp, amp_dtype=amp_dtype)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                v0_it, _, _ = model(
                    V_t=V_it,
                    t_mat=t_it,
                    V_prompt=Vp0[b : b + 1],
                    prompt_valid_mask=pv0[b : b + 1],
                    prompt_attn_mask=pv0[b : b + 1],
                    m_prompt=mf0[b : b + 1],
                    radar_sigma=rk_it,
                )
                v_it_ans = v0_it[:, 1:].float()
                lg_it = decoder(v_it_ans).float().view(1, N_ANS, 4, -1)
            pred_4 = lg_it[0, pos].argmax(dim=-1)  # (4,)
            pred_span_toks.append(pred_4)
            # Re-encode predicted tokens cleanly back into latent canvas!
            cur_toks[0, pos] = pred_4
            flat_ids = cur_toks.view(1, N_ANS * 4)
            w_re = make_pooling_weights(flat_ids, sw_mask)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                re_va, _ = canonicalize_cell_basis(encoder(flat_ids, w_re).float())
            cur_va[0, pos] = re_va[0, pos]

        pred_span = torch.stack(pred_span_toks, dim=0)  # (span, 4)
        gt_span = at0[b, start : start + span]
        iter_hits.append(float((pred_span == gt_span).float().mean().item()))
        gt_txt = tokenizer.decode(gt_span.reshape(-1).tolist()).replace("\n", "\\n")
        pr_txt = tokenizer.decode(pred_span.reshape(-1).tolist()).replace("\n", "\\n")
        iter_snips.append(f"    [iter4 b={b} pos={start}..{start+span-1}] GT='{gt_txt}' vs PRED='{pr_txt}'")

    res = {
        "sim": sum(tot_sim) / max(1, len(tot_sim)),
        "acc": sum(tot_acc) / max(1, len(tot_acc)),
        "acc_nopad": sum(tot_acc_nopad) / max(1, len(tot_acc_nopad)),
        "acc5": sum(tot_acc5) / max(1, len(tot_acc5)),
        "ce": sum(tot_ce) / max(1, len(tot_ce)),
        "ent": sum(tot_ent) / max(1, len(tot_ent)),
        "rad": sum(tot_rad) / max(1, len(tot_rad)),
        "clean_acc": sum(tot_clean_acc) / max(1, len(tot_clean_acc)),
        "c1_sim": sum(c1_sim) / max(1, len(c1_sim)),
        "c1_acc": sum(c1_acc) / max(1, len(c1_acc)),
        "c1_acc_nopad": sum(c1_acc_nopad) / max(1, len(c1_acc_nopad)),
        "c1_acc5": sum(c1_acc5) / max(1, len(c1_acc5)),
        "c1_ce": sum(c1_ce) / max(1, len(c1_ce)),
        "iter4_acc": sum(iter_hits) / max(1, len(iter_hits)),
    }
    print(
        f"\n[EVAL step={step:4d}] rand15%: SimGr={res['sim']:.4f} TokAcc={res['acc']:.3f} (noPad={res['acc_nopad']:.3f}) "
        f"Top5={res['acc5']:.3f} CE={res['ce']:.2f} Ent={res['ent']:.2f} rad={res['rad']:.3f} "
        f"cleanKeep={res['clean_acc']:.3f}\n"
        f"                 cloze1 : SimGr={res['c1_sim']:.4f} TokAcc={res['c1_acc']:.3f} (noPad={res['c1_acc_nopad']:.3f}) "
        f"Top5={res['c1_acc5']:.3f} CE={res['c1_ce']:.2f} | iter4_reencode_Acc={res['iter4_acc']:.3f}",
        flush=True,
    )
    for ln in cloze_examples:
        print(ln, flush=True)
    for ln in iter_snips:
        print(ln, flush=True)
    model.train()
    return res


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

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.get_device_capability()[0] >= 8) else torch.float16
    print(f"[Cloze Probe] device={device} | amp={use_amp}({amp_dtype}) | steps={args.steps} | bs={args.batch_size}x{args.grad_accum}", flush=True)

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
        vocab_sz = int(getattr(tokenizer, "vocab_size", 131072))
        sw_mask = torch.zeros(vocab_sz, dtype=torch.bool, device=device)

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
    print(f"[Ckpt] Loaded {args.ckpt} (step={ck.get('step')}) | missing={len(missing)} unexpected={len(unexpected)}", flush=True)

    # Learnable deterministic [MASK] cell initialized to small scale
    mask_cell = nn.Parameter(torch.zeros((1, 1, NUM_AXES, AXIS_DIM), device=device, dtype=torch.float32))

    train_ds = PromptAnswerDataset(
        parquet_path=args.train_parquet,
        tokenizer=tokenizer,
        stopword_mask=sw_mask.cpu(),
        max_rows=args.max_train_rows,
        is_validation=False,
    )
    val_ds = PromptAnswerDataset(
        parquet_path=args.val_parquet,
        tokenizer=tokenizer,
        stopword_mask=sw_mask.cpu(),
        max_rows=args.max_val_rows,
        is_validation=True,
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=0)
    val_bs = min(4, args.batch_size)
    val_loader = DataLoader(val_ds, batch_size=val_bs, shuffle=False, drop_last=False, num_workers=0)

    print(f"[Val Cache] Pre-encoding {args.eval_batches} validation batches...", flush=True)
    val_cache = []
    for i, vb in enumerate(val_loader):
        if i >= args.eval_batches:
            break
        enc_v = encode_batch(vb, encoder, sw_mask, sep_canon, void_canon, device, use_amp, amp_dtype)
        val_cache.append({k: v.cpu() for k, v in enc_v.items()})

    # Step 0 baseline evaluation
    evaluate_cloze(
        0, model, mask_cell, encoder, decoder, tokenizer, val_cache, sw_mask, sep_canon,
        device, use_amp, amp_dtype, args.mask_frac,
    )

    opt = torch.optim.AdamW(
        [{"params": list(model.parameters()) + [mask_cell], "lr": args.lr}],
        weight_decay=0.01,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    def get_lr(step_i: int) -> float:
        if step_i < args.warmup_steps:
            return args.lr * float(step_i + 1) / float(max(1, args.warmup_steps))
        prog = float(step_i - args.warmup_steps) / float(max(1, args.steps - args.warmup_steps))
        return args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    model.train()
    train_iter = iter(train_loader)
    t_start = time.time()
    acc_loss = acc_ce = acc_gr = acc_an = 0.0
    log_n = 0

    for step in range(1, args.steps + 1):
        lr_now = get_lr(step - 1)
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        opt.zero_grad(set_to_none=True)

        step_loss = step_ce = step_gr = step_an = 0.0
        for _ in range(args.grad_accum):
            try:
                batch = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                batch = next(train_iter)

            enc = encode_batch(batch, encoder, sw_mask, sep_canon, void_canon, device, use_amp, amp_dtype)
            Vp, V_0, Va, pv, av, a_toks = enc["V_prompt"], enc["V_0"], enc["V_ans"], enc["pv"], enc["av"], enc["a_toks"]
            B = V_0.shape[0]
            mask = sample_mlm_mask(av, args.mask_frac, device)
            clean_m = av & (~mask)

            t_mat = torch.zeros((B, N_CANVAS), dtype=torch.float32, device=device)
            t_mat[:, 1:] = mask.float()
            V_in = V_0.clone()
            V_in[:, 1:] = torch.where(
                mask.unsqueeze(-1).unsqueeze(-1),
                mask_cell.expand(B, N_ANS, NUM_AXES, AXIS_DIM),
                Va,
            )
            mf = torch.ones((B, 1), dtype=torch.float32, device=device)
            with torch.no_grad():
                rk = compute_radar_sigma(decoder, V_in, use_amp=use_amp, amp_dtype=amp_dtype)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                v0_hat, _, _ = model(
                    V_t=V_in,
                    t_mat=t_mat,
                    V_prompt=Vp,
                    prompt_valid_mask=pv,
                    prompt_attn_mask=pv,
                    m_prompt=mf,
                    radar_sigma=rk,
                )
                v_ans_hat = v0_hat[:, 1:]
                # Feed V_hat at masked cells and GT at clean cells into frozen decoder
                v_dec_in = torch.where(mask.unsqueeze(-1).unsqueeze(-1), v_ans_hat, Va.to(v_ans_hat.dtype))
                logits = decoder(v_dec_in).float().view(B, N_ANS, 4, -1)

                m_logits = logits[mask]
                m_targ = a_toks[mask]
                l_ce = F.cross_entropy(m_logits.reshape(-1, m_logits.shape[-1]), m_targ.reshape(-1))
                s_all = sim_gr(v_ans_hat.float(), Va.float())
                l_gr = (1.0 - s_all[mask]).mean()
                l_an = (1.0 - s_all[clean_m]).mean() if clean_m.any() else torch.zeros((), device=device)
                loss = (args.w_ce * l_ce + args.w_grass * l_gr + args.w_anchor * l_an) / float(args.grad_accum)

            scaler.scale(loss).backward()
            step_loss += float(loss.item())
            step_ce += float(l_ce.item()) / float(args.grad_accum)
            step_gr += float(l_gr.item()) / float(args.grad_accum)
            step_an += float(l_an.item()) / float(args.grad_accum)
            del logits, m_logits, loss, l_ce, l_gr, l_an, v0_hat, v_ans_hat, v_dec_in

        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(list(model.parameters()) + [mask_cell], 1.0)
        scaler.step(opt)
        scaler.update()

        acc_loss += step_loss
        acc_ce += step_ce
        acc_gr += step_gr
        acc_an += step_an
        log_n += 1

        if step % args.log_every == 0 or step == 1:
            el = time.time() - t_start
            sps = step / max(el, 1e-6)
            print(
                f"[step {step:4d}/{args.steps}] loss={acc_loss/log_n:.3f} ce={acc_ce/log_n:.3f} "
                f"grass={acc_gr/log_n:.4f} anc={acc_an/log_n:.4f} lr={lr_now:.2e} | {sps:.2f} step/s ({el:.0f}s)",
                flush=True,
            )
            acc_loss = acc_ce = acc_gr = acc_an = 0.0
            log_n = 0

        if step % args.eval_every == 0 or step == args.steps:
            evaluate_cloze(
                step, model, mask_cell, encoder, decoder, tokenizer, val_cache, sw_mask, sep_canon,
                device, use_amp, amp_dtype, args.mask_frac,
            )

    print(f"\n[Done] Total elapsed: {(time.time() - t_start)/60.0:.1f} min", flush=True)


if __name__ == "__main__":
    main()
