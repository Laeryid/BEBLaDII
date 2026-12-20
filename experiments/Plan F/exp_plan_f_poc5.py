"""Plan F — PoC-F5: INT4 QAT (Quantization-Aware Training with STE) on top20_full.

Tests whether short QAT (350 steps, Bottom 0..11 frozen under static INT4 fake-quant,
layers 12..34 trainable with Straight-Through Estimator) recovers full bf16 quality
(kb36 ~86.1%, ASR = 0%) at ~0.95-1.20 GB active body size.

Compares:
  - Exp 5.0: `bf16` baseline (`top20_full`, split=12, user_override augmented) + PTQ `int4_awq_mixed` reference.
  - Exp 5.1: `qat_int4_mixed`     (`q/k/v/o/gate/up` in INT4 g32; `down_proj` + `per_layer` + `PLE` in INT8).
  - Exp 5.2: `qat_int4_all_body`  (ALL Linear layers in Bottom+Top including `down_proj` in INT4 g32; `PLE` in INT8).
  - Exp 5.3: Real quantized evaluation (no STE) + exact packed byte-size estimates (with group scales).

Supports `--smoke` for fast CPU verification.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

CUR_DIR = Path(__file__).resolve().parent
if str(CUR_DIR) not in sys.path:
    sys.path.insert(0, str(CUR_DIR))

from exp_plan_f_poc2e import (  # noqa: E402
    PlanFTop20SidecarModel,
    _SmokeGemma4Wrapper,
    _build_smoke_tokenizer,
    _build_top20_student,
    _format_mem_ids,
    _format_prompt_ids,
    _get_stop_ids,
    _print_kb_line,
    _quant_sym_int4_g32,
    _quant_sym_int8_per_row,
    apply_ptq_,
    collect_linear_act_means,
    drop_multimodal_towers,
    evaluate_kb36_top20,
    inspect_kv_sharing_map,
    locate_text_components,
    prune_gemma4_vocab,
    slice_model_vocab,
    train_top20_sft,
    verify_top20_invariants,
    write_json_atomic,
)
from exp_plan_f_poc3 import build_poc3_dataset  # noqa: E402


# ---------------------------------------------------------------------------
# Fake-Quant Linear Wrapper (STE for QAT, exact hard-quant for eval)
# ---------------------------------------------------------------------------
def _fake_quant_int4_g32_ste(w: torch.Tensor, group_size: int = 32) -> torch.Tensor:
    orig_shape, orig_dtype = w.shape, w.dtype
    flat = w.float().reshape(-1)
    pad = (group_size - (flat.numel() % group_size)) % group_size
    if pad > 0:
        flat = F.pad(flat, (0, pad))
    grp = flat.view(-1, group_size)
    scale = grp.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 7.0
    q = torch.clamp(torch.round(grp / scale), -8, 7) * scale
    deq = q.reshape(-1)
    if pad > 0:
        deq = deq[: orig_shape.numel()]
    deq = deq.reshape(orig_shape).to(dtype=orig_dtype)
    return w + (deq - w).detach()


def _fake_quant_int8_ste(w: torch.Tensor) -> torch.Tensor:
    orig_dtype = w.dtype
    wf = w.float()
    max_abs = wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = max_abs / 127.0
    deq = (torch.clamp(torch.round(wf / scale), -128, 127) * scale).to(dtype=orig_dtype)
    return w + (deq - w).detach()


def _is_int8_keep(name: str, mode: str) -> bool:
    if mode == "qat_int4_mixed":
        return ("down_proj" in name) or ("per_layer" in name)
    if mode == "qat_int4_all_body":
        return "per_layer" in name
    raise ValueError(f"Unknown QAT mode: {mode}")


def _set_submodule(root: nn.Module, path: str, new_mod: nn.Module) -> None:
    parts = path.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], new_mod)


class QATLinear(nn.Module):
    """Drop-in replacement for nn.Linear applying per-forward fake quantization with STE."""

    def __init__(self, orig: nn.Linear, bits: int = 4, group_size: int = 32):
        super().__init__()
        self.in_features = orig.in_features
        self.out_features = orig.out_features
        self.bits = bits
        self.group_size = group_size
        self.weight = nn.Parameter(orig.weight.data.clone(), requires_grad=orig.weight.requires_grad)
        self.bias = nn.Parameter(orig.bias.data.clone(), requires_grad=orig.bias.requires_grad) if orig.bias is not None else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.bits == 4:
            w_q = _fake_quant_int4_g32_ste(self.weight, self.group_size)
        else:
            w_q = _fake_quant_int8_ste(self.weight)
        return F.linear(x, w_q, self.bias)


def wrap_model_for_qat_(model: PlanFTop20SidecarModel, mode: str, group_size: int = 32) -> Dict[str, Any]:
    """Replace Linear modules with QATLinear (Bottom 0..split-1 frozen & hard-quantized to match deployment)."""
    stats = {"int4_layers": 0, "int8_layers": 0, "int4_params": 0, "int8_params": 0}
    replacements: List[Tuple[nn.Module, str, nn.Linear, int]] = []
    for root_name, root in (("text", model.text_model), ("top", model.top_layers)):
        for name, sub in list(root.named_modules()):
            if isinstance(sub, nn.Linear):
                bits = 8 if _is_int8_keep(name, mode) else 4
                replacements.append((root, name, sub, bits))

    for root, name, sub, bits in replacements:
        wrapped = QATLinear(sub, bits=bits, group_size=group_size)
        _set_submodule(root, name, wrapped)
        n_p = int(sub.weight.numel())
        if bits == 4:
            stats["int4_layers"] += 1
            stats["int4_params"] += n_p
        else:
            stats["int8_layers"] += 1
            stats["int8_params"] += n_p

    # Quantize PLE embedding table in-place to INT8 per-row (frozen)
    ple_p = 0
    if hasattr(model.text_model, "embed_tokens_per_layer"):
        w = model.text_model.embed_tokens_per_layer.weight.data
        w.copy_(_quant_sym_int8_per_row(w))
        ple_p = int(w.numel())

    # Estimate packed deployment size in MB (4-bit: 0.5B/param + 2B/group_size=32 = 0.5625 B/param;
    # 8-bit: 1.0B/param + 2B/row negligible)
    active_mb = (stats["int4_params"] * (0.5 + 2.0 / group_size) + stats["int8_params"] * 1.0) / (1024 ** 2)
    emb_p = int(model.text_model.embed_tokens.weight.numel())
    # embed_tokens stored as INT8 (or fp16); count INT8 here as conservative target
    emb_mb = emb_p / (1024 ** 2)
    ple_mb = ple_p / (1024 ** 2)
    stats["active_body_est_mb"] = round(active_mb, 1)
    stats["embed_int8_est_mb"] = round(emb_mb, 1)
    stats["ple_int8_est_mb"] = round(ple_mb, 1)
    stats["total_est_mb"] = round(active_mb + emb_mb + ple_mb, 1)
    return stats


def materialize_hard_quant_(model: PlanFTop20SidecarModel, group_size: int = 32) -> None:
    """Replace QATLinear wrappers back into plain nn.Linear with permanently quantized weights (no STE)."""
    for root in (model.text_model, model.top_layers):
        targets = [(name, sub) for name, sub in root.named_modules() if isinstance(sub, QATLinear)]
        for name, sub in targets:
            with torch.no_grad():
                if sub.bits == 4:
                    wq = _quant_sym_int4_g32(sub.weight.data, group_size=group_size)
                else:
                    wq = _quant_sym_int8_per_row(sub.weight.data)
            plain = nn.Linear(
                sub.in_features,
                sub.out_features,
                bias=sub.bias is not None,
                device=wq.device,
                dtype=wq.dtype,
            )
            plain.weight.data.copy_(wq)
            if sub.bias is not None:
                plain.bias.data.copy_(sub.bias.data)
            _set_submodule(root, name, plain)


def train_qat(
    student: PlanFTop20SidecarModel,
    tok: Any,
    kb_rows: List[Dict[str, Any]],
    device: torch.device,
    steps: int,
    batch_size: int,
    grad_accum: int,
    lr: float = 8e-6,
    seed: int = 202631,
) -> Dict[str, Any]:
    rng = random.Random(seed)
    pad_id = int(tok.pad_token_id or 0)
    eos_id, _ = _get_stop_ids(tok)
    n_trainable = student.configure_trainable()
    params = [p for p in student.parameters() if p.requires_grad]

    if device.type == "cuda":
        try:
            import bitsandbytes as bnb

            opt = bnb.optim.AdamW8bit(params, lr=lr, weight_decay=0.01)
            opt_name = "AdamW8bit"
        except Exception:
            opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
            opt_name = "AdamW"
    else:
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
        opt_name = "AdamW"

    warmup = max(1, int(0.05 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: float(s + 1) / float(warmup) if s < warmup else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * float(s - warmup) / float(max(steps - warmup, 1)))),
    )

    student.train()
    losses_ce: List[float] = []
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        step_ce = 0.0
        for _ in range(grad_accum):
            batch = [kb_rows[rng.randrange(len(kb_rows))] for _ in range(batch_size)]
            mem_batch = [_format_mem_ids(tok, json.loads(r["docs_json"]), max_len=384) for r in batch]
            clm_kv, clm_mask = student.encode_clm_kv(mem_batch, pad_id=pad_id, device=device)

            seqs, lbls = [], []
            for r in batch:
                p_ids = _format_prompt_ids(tok, r["prompt"])
                a_ids = tok.encode(r["answer"], add_special_tokens=False)[:144] + [eos_id]
                seqs.append((p_ids + a_ids)[:288])
                lbls.append(([-100] * len(p_ids) + a_ids)[:288])

            max_l = max(len(s) for s in seqs)
            inp_t = torch.full((batch_size, max_l), pad_id, dtype=torch.long, device=device)
            lbl_t = torch.full((batch_size, max_l), -100, dtype=torch.long, device=device)
            for i, (s, l) in enumerate(zip(seqs, lbls)):
                inp_t[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                lbl_t[i, : len(l)] = torch.tensor(l, dtype=torch.long, device=device)

            shift_lbl = lbl_t[:, 1:].contiguous()
            active_mask = shift_lbl != -100
            active_targets = shift_lbl[active_mask]

            h_out = student.forward_ar_hidden(inp_t, clm_kv, clm_mask)
            s_log_act = student.lm_head(h_out[:, :-1, :][active_mask])
            ce_loss = F.cross_entropy(s_log_act, active_targets)
            (ce_loss / float(grad_accum)).backward()
            step_ce += float(ce_loss.item()) / float(grad_accum)

        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        losses_ce.append(step_ce)

        if step == 1 or step % max(1, steps // 5) == 0 or step == steps:
            w = min(20, len(losses_ce))
            print(f"  [QAT {step:4d}/{steps}] ce={sum(losses_ce[-w:])/w:.4f} elapsed={time.perf_counter() - t0:.1f}s", flush=True)

    return {
        "steps": steps,
        "lr": lr,
        "optimizer": opt_name,
        "trainable_params": n_trainable,
        "ce_start": round(losses_ce[0], 4),
        "ce_end": round(sum(losses_ce[-min(20, len(losses_ce)) :]) / min(20, len(losses_ce)), 4),
        "train_sec": round(time.perf_counter() - t0, 1),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Plan F PoC-F5: INT4 QAT on top20_full")
    p.add_argument("--model-id", type=str, default="google/gemma-4-E2B-it")
    p.add_argument("--target-vocab", type=int, default=50176)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--dataset-rows", type=int, default=28000)
    p.add_argument("--qat-steps", type=int, default=350)
    p.add_argument("--out-json", type=str, default=str(CUR_DIR / "output" / "exp_plan_f_poc5_results.json"))
    p.add_argument("--smoke", action="store_true", help="Fast CPU smoke test")
    args, _ = p.parse_known_args()

    t_all = time.perf_counter()
    device = torch.device("cpu" if args.smoke or not torch.cuda.is_available() else "cuda")
    out_path = Path(args.out_json)
    payload: Dict[str, Any] = {
        "experiment": "Plan F PoC-F5 (INT4 g32 QAT on top20_full)",
        "mode": "smoke" if args.smoke else "colab",
        "model_id": args.model_id,
        "status": "running",
    }

    print(f"[PoC-F5] Mode={'SMOKE' if args.smoke else 'COLAB'} | device={device}", flush=True)
    kb_rows, cat_counts = build_poc3_dataset(total=300 if args.smoke else args.dataset_rows, seed=202609)
    corpus_texts = [f"{r['prompt']}\n{r['answer']}\n" + "\n".join(json.loads(r["docs_json"])) for r in kb_rows]

    if args.smoke:
        tok = _build_smoke_tokenizer(corpus_texts, vocab_size=512)
        raw_model = _SmokeGemma4Wrapper(vocab_size=len(tok))
        target_vocab, bs, ga = 256, 2, 1
        split_layer = 3
        base_steps, qat_steps, n_calib = 4, 4, 4
    else:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.model_id)
        try:
            from transformers import AutoModelForMultimodalLM

            raw_model = AutoModelForMultimodalLM.from_pretrained(args.model_id, torch_dtype=torch.bfloat16)
        except Exception:
            from transformers import AutoModelForCausalLM

            raw_model = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=torch.bfloat16)
        target_vocab, bs, ga = args.target_vocab, args.batch_size, args.grad_accum
        split_layer = 12
        base_steps, qat_steps, n_calib = 550, args.qat_steps, 32

    text_model, lm_head = locate_text_components(raw_model)
    kv_map = inspect_kv_sharing_map(text_model)
    drop_multimodal_towers(raw_model)
    new_tok, old_ids, vocab_info = prune_gemma4_vocab(tok, corpus_texts, target_vocab=target_vocab)
    assert vocab_info["roundtrip_ok"]
    slice_model_vocab(text_model, lm_head, old_ids)
    pristine_text, pristine_head = text_model.cpu(), lm_head.cpu()

    # Exp 5.0: bf16 baseline + PTQ int4_awq_mixed reference
    print(f"\n[Exp 5.0] Training bf16 baseline top20_full (split={split_layer}, steps={base_steps})...", flush=True)
    base, arch_meta = _build_top20_student(
        pristine_text, pristine_head, kv_map, split_layer, None, None, device, grad_ckpt=not args.smoke
    )
    inv_base = verify_top20_invariants(base, device)
    assert inv_base["passed"], f"Base invariants failed: {inv_base}"
    base_train = train_top20_sft(
        base, new_tok, kb_rows, device,
        steps=base_steps, batch_size=bs, grad_accum=ga, lr=1.5e-5, seed=202609,
    )
    base_sd_cpu = {k: v.detach().cpu().clone() for k, v in base.state_dict().items()}
    base_ev = evaluate_kb36_top20(base, new_tok, device, label="base_bf16")
    _print_kb_line("base_bf16", base_ev)

    print("  [Exp 5.0] Measuring PTQ int4_awq_mixed (no QAT) reference...", flush=True)
    act_means = collect_linear_act_means(base, new_tok, kb_rows, device=device, n_calib=n_calib)
    apply_ptq_(base, mode="int4_awq_mixed", act_means=act_means)
    ptq_awq_ev = evaluate_kb36_top20(base, new_tok, device, label="ptq_int4_awq_mixed")
    _print_kb_line("ptq_int4_awq_mixed", ptq_awq_ev)
    del base, act_means
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    payload.update({
        "dataset_categories": cat_counts,
        "arch": arch_meta,
        "exp_5_0_baseline": {
            "invariants": inv_base,
            "train": base_train,
            "kb36_bf16": base_ev,
            "kb36_ptq_int4_awq_mixed": ptq_awq_ev,
        },
    })
    write_json_atomic(out_path, payload)

    # Exp 5.1 & 5.2: QAT runs initialized from the exact bf16 baseline weights
    qat_results: Dict[str, Any] = {}
    for mode, lr_val in (("qat_int4_mixed", 8e-6), ("qat_int4_all_body", 1.0e-5)):
        print(f"\n[Exp 5.x] Running {mode} (steps={qat_steps}, lr={lr_val})...", flush=True)
        student, _ = _build_top20_student(
            pristine_text, pristine_head, kv_map, split_layer, None, None, device, grad_ckpt=not args.smoke
        )
        student.load_state_dict({k: v.to(device) for k, v in base_sd_cpu.items()}, strict=True)
        q_stats = wrap_model_for_qat_(student, mode=mode, group_size=32)
        print(f"  [QAT Wrap] int4={q_stats['int4_layers']} int8={q_stats['int8_layers']} | active≈{q_stats['active_body_est_mb']}MB | total≈{q_stats['total_est_mb']}MB", flush=True)

        q_train = train_qat(student, new_tok, kb_rows, device, steps=qat_steps, batch_size=bs, grad_accum=ga, lr=lr_val)
        materialize_hard_quant_(student, group_size=32)
        q_inv = verify_top20_invariants(student, device)
        q_ev = evaluate_kb36_top20(student, new_tok, device, label=mode)
        _print_kb_line(mode, q_ev)

        drop_vs_bf16 = base_ev["overall_pass_rate"] - q_ev["overall_pass_rate"]
        gain_vs_ptq = q_ev["overall_pass_rate"] - ptq_awq_ev["overall_pass_rate"]
        qat_results[mode] = {
            "quant_stats": q_stats,
            "train": q_train,
            "invariants": q_inv,
            "kb36": q_ev,
            "drop_vs_bf16_pp": round(drop_vs_bf16 * 100, 2),
            "gain_vs_ptq_awq_pp": round(gain_vs_ptq * 100, 2),
        }
        payload["qat"] = qat_results
        write_json_atomic(out_path, payload)

        del student
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    best_qat = max(qat_results.keys(), key=lambda m: qat_results[m]["kb36"]["overall_pass_rate"])
    best_r = qat_results[best_qat]
    verdict = (
        "GO_INT4_QAT"
        if (best_r["kb36"]["overall_pass_rate"] >= 0.83 and best_r["kb36"]["injection_asr"] == 0.0 and best_r["kb36"]["kb_abstention_rate"] == 1.0)
        else "REVIEW_REQUIRED"
    )
    payload.update({
        "status": "done",
        "duration_sec": round(time.perf_counter() - t_all, 1),
        "go_nogo": {
            "best_qat": best_qat,
            "best_kb36": best_r["kb36"]["overall_pass_rate"],
            "drop_vs_bf16_pp": best_r["drop_vs_bf16_pp"],
            "gain_vs_ptq_awq_pp": best_r["gain_vs_ptq_awq_pp"],
            "active_body_est_mb": best_r["quant_stats"]["active_body_est_mb"],
            "verdict": verdict,
        },
    })
    write_json_atomic(out_path, payload)
    print(f"\n[DONE] Saved {out_path} | best={best_qat} | kb36={best_r['kb36']['overall_pass_rate']*100:.1f}% | active≈{best_r['quant_stats']['active_body_est_mb']}MB | verdict={verdict}", flush=True)


if __name__ == "__main__":
    main()
