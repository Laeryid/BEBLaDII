"""Plan F — PoC-F7 (Option 3): QuaRot Hadamard Rotations + 1,000-step AWQ-Init INT4 g32 QAT.

Tests whether orthogonal Walsh-Hadamard rotation on MLP `down_proj` (and `gate`/`up` residual suppression)
plus longer KL+CE QAT (`1,000` steps) closes the PoC-F5 INT4 gap:
  - PoC-F5 reference: `ptq_int4_awq_mixed = 66.7%`, `qat_int4_mixed (350s) = 75.0%`, `qat_int4_all = 61.1%`.
  - Exp 7.0: `bf16` reference (`top20_full`).
  - Exp 7.1: `ptq_quarot_int4_mixed` (Hadamard-rotated `down_proj` left in INT8? No: `down_proj` rotated & tested in INT4!).
  - Exp 7.2: `qat_int4_mixed_1000` (`down_proj` + `PLE` in INT8, all else INT4 g32, 1000 steps KL+CE).
  - Exp 7.3: `qat_quarot_int4_all_1000` (ALL body incl. Hadamard-rotated `down_proj` in INT4 g32, 1000 steps KL+CE).

Supports `--smoke` for fast CPU verification.
"""
from __future__ import annotations

import argparse
import copy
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
from exp_plan_f_poc5 import (  # noqa: E402
    QATLinear,
    _fake_quant_int4_g32_ste,
    _fake_quant_int8_ste,
    _set_submodule,
    materialize_hard_quant_,
    wrap_model_for_qat_,
)


# ---------------------------------------------------------------------------
# Fast Walsh-Hadamard Transform (QuaRot-style outlier suppression for down_proj)
# ---------------------------------------------------------------------------
def _fwht_last_dim(x: torch.Tensor) -> torch.Tensor:
    """In-place-equivalent normalized Fast Walsh-Hadamard transform along last dim (power of 2)."""
    n = x.shape[-1]
    assert (n & (n - 1)) == 0, f"FWHT requires power-of-2 dim, got {n}"
    h = x.reshape(-1, n).float()
    step = 1
    while step < n:
        h = h.view(-1, n // (2 * step), 2, step)
        a = h[:, :, 0, :]
        b = h[:, :, 1, :]
        h = torch.cat([a + b, a - b], dim=2)
        step *= 2
    return (h / math.sqrt(float(n))).reshape(x.shape).to(dtype=x.dtype)


def _pad_pow2_dim(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


class QuaRotQATLinear(nn.Module):
    """Linear layer with normalized Hadamard rotation applied to input & weight (QuaRot).

    Mathematically exact in fp32: `(x @ H) @ (W @ H)^T = x @ W^T`,
    while suppressing channel outliers before `INT4 g32` quantization.
    """

    def __init__(self, orig: nn.Linear, bits: int = 4, group_size: int = 32):
        super().__init__()
        self.in_features = orig.in_features
        self.out_features = orig.out_features
        self.bits = bits
        self.group_size = group_size
        self.use_had = (orig.in_features & (orig.in_features - 1)) == 0
        w_init = orig.weight.data.clone()
        if self.use_had:
            w_init = _fwht_last_dim(w_init)
        self.weight = nn.Parameter(w_init, requires_grad=orig.weight.requires_grad)
        self.bias = nn.Parameter(orig.bias.data.clone(), requires_grad=orig.bias.requires_grad) if orig.bias is not None else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_rot = _fwht_last_dim(x) if self.use_had else x
        w_q = _fake_quant_int4_g32_ste(self.weight, self.group_size) if self.bits == 4 else _fake_quant_int8_ste(self.weight)
        return F.linear(x_rot, w_q, self.bias)


def wrap_model_quarot_qat_(model: PlanFTop20SidecarModel, group_size: int = 32) -> Dict[str, Any]:
    """Wrap ALL body Linear layers in INT4 g32; apply QuaRot Hadamard rotation to `down_proj`."""
    stats = {"int4_layers": 0, "int8_layers": 0, "quarot_layers": 0, "int4_params": 0, "int8_params": 0}
    replacements: List[Tuple[nn.Module, str, nn.Linear, int, bool]] = []
    for root in (model.text_model, model.top_layers):
        for name, sub in list(root.named_modules()):
            if isinstance(sub, nn.Linear):
                is_ple = "per_layer" in name
                is_down = "down_proj" in name
                bits = 8 if is_ple else 4
                replacements.append((root, name, sub, bits, is_down))

    for root, name, sub, bits, is_down in replacements:
        if is_down:
            wrapped: nn.Module = QuaRotQATLinear(sub, bits=bits, group_size=group_size)
            stats["quarot_layers"] += 1
        else:
            wrapped = QATLinear(sub, bits=bits, group_size=group_size)
        _set_submodule(root, name, wrapped)
        n_p = int(sub.weight.numel())
        if bits == 4:
            stats["int4_layers"] += 1
            stats["int4_params"] += n_p
        else:
            stats["int8_layers"] += 1
            stats["int8_params"] += n_p

    ple_p = 0
    if hasattr(model.text_model, "embed_tokens_per_layer"):
        w = model.text_model.embed_tokens_per_layer.weight.data
        w.copy_(_quant_sym_int8_per_row(w))
        ple_p = int(w.numel())

    active_mb = (stats["int4_params"] * (0.5 + 2.0 / group_size) + stats["int8_params"] * 1.0) / (1024 ** 2)
    emb_mb = int(model.text_model.embed_tokens.weight.numel()) / (1024 ** 2)
    ple_mb = ple_p / (1024 ** 2)
    stats["active_body_est_mb"] = round(active_mb, 1)
    stats["total_est_mb"] = round(active_mb + emb_mb + ple_mb, 1)
    return stats


def materialize_quarot_hard_quant_(model: PlanFTop20SidecarModel, group_size: int = 32) -> None:
    """Lock fake-quant weights into real quantized weights (keeps QuaRot input rotation wrapper for down_proj)."""
    for root in (model.text_model, model.top_layers):
        for name, sub in list(root.named_modules()):
            if isinstance(sub, QuaRotQATLinear):
                with torch.no_grad():
                    wq = _quant_sym_int4_g32(sub.weight.data, group_size=group_size) if sub.bits == 4 else _quant_sym_int8_per_row(sub.weight.data)
                    sub.weight.data.copy_(wq)
            elif isinstance(sub, QATLinear):
                with torch.no_grad():
                    wq = _quant_sym_int4_g32(sub.weight.data, group_size=group_size) if sub.bits == 4 else _quant_sym_int8_per_row(sub.weight.data)
                plain = nn.Linear(sub.in_features, sub.out_features, bias=sub.bias is not None, device=wq.device, dtype=wq.dtype)
                plain.weight.data.copy_(wq)
                if sub.bias is not None:
                    plain.bias.data.copy_(sub.bias.data)
                _set_submodule(root, name, plain)


def train_qat_with_kl(
    student: PlanFTop20SidecarModel,
    teacher: PlanFTop20SidecarModel,
    tok: Any,
    kb_rows: List[Dict[str, Any]],
    device: torch.device,
    steps: int,
    batch_size: int,
    grad_accum: int,
    lr: float = 8e-6,
    kd_alpha: float = 0.5,
    kd_temp: float = 1.5,
    seed: int = 202637,
) -> Dict[str, Any]:
    rng = random.Random(seed)
    pad_id = int(tok.pad_token_id or 0)
    eos_id, _ = _get_stop_ids(tok)
    n_train = student.configure_trainable()
    student.train()
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    train_params = [p for p in student.parameters() if p.requires_grad]
    if device.type == "cuda":
        try:
            import bitsandbytes as bnb

            opt = bnb.optim.AdamW8bit(train_params, lr=lr, weight_decay=0.01)
        except Exception:
            opt = torch.optim.AdamW(train_params, lr=lr, weight_decay=0.01)
    else:
        opt = torch.optim.AdamW(train_params, lr=lr, weight_decay=0.01)
    warmup = max(1, int(0.05 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: float(s + 1) / float(warmup) if s < warmup else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * float(s - warmup) / float(max(steps - warmup, 1)))),
    )

    ce_hist, kd_hist = [], []
    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        step_ce = step_kd = 0.0
        for _ in range(grad_accum):
            batch = [kb_rows[rng.randrange(len(kb_rows))] for _ in range(batch_size)]
            mem_batch = [_format_mem_ids(tok, json.loads(r["docs_json"]), max_len=384) for r in batch]
            clm_kv_s, clm_mask = student.encode_clm_kv(mem_batch, pad_id=pad_id, device=device)

            seqs, ans_starts = [], []
            for r in batch:
                p_ids = _format_prompt_ids(tok, r["prompt"])
                a_ids = tok.encode(r["answer"], add_special_tokens=False)[:144] + [eos_id]
                seqs.append((p_ids + a_ids)[:288])
                ans_starts.append(len(p_ids))

            max_l = max(len(s) for s in seqs)
            inp_t = torch.full((batch_size, max_l), pad_id, dtype=torch.long, device=device)
            ans_mask = torch.zeros((batch_size, max_l), dtype=torch.bool, device=device)
            for i, (s, st) in enumerate(zip(seqs, ans_starts)):
                inp_t[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                if st < len(s):
                    ans_mask[i, st : len(s)] = True

            h_s = student.forward_ar_hidden(inp_t, clm_kv_s, clm_mask)
            m_shift = ans_mask[:, 1:]
            if not m_shift.any():
                continue
            s_logits = student.lm_head(h_s[:, :-1, :][m_shift]).float()
            ce = F.cross_entropy(s_logits, inp_t[:, 1:][m_shift])

            with torch.no_grad():
                clm_kv_t, clm_mask_t = teacher.encode_clm_kv(mem_batch, pad_id=pad_id, device=device)
                h_t = teacher.forward_ar_hidden(inp_t, clm_kv_t, clm_mask_t)
                t_logits = teacher.lm_head(h_t[:, :-1, :][m_shift]).float()
            kd = F.kl_div(
                F.log_softmax(s_logits / kd_temp, dim=-1),
                F.softmax(t_logits / kd_temp, dim=-1),
                reduction="batchmean",
            ) * (kd_temp * kd_temp)
            loss = (1.0 - kd_alpha) * ce + kd_alpha * kd
            (loss / float(grad_accum)).backward()
            step_ce += float(ce.item()) / float(grad_accum)
            step_kd += float(kd.item()) / float(grad_accum)

        torch.nn.utils.clip_grad_norm_([p for p in student.parameters() if p.requires_grad], 1.0)
        opt.step()
        sched.step()
        ce_hist.append(step_ce)
        kd_hist.append(step_kd)
        if step == 1 or step % max(1, steps // 5) == 0 or step == steps:
            w = min(20, len(ce_hist))
            print(
                f"  [QAT-KL {step:4d}/{steps}] ce={sum(ce_hist[-w:])/w:.4f} kd={sum(kd_hist[-w:])/w:.4f} "
                f"elapsed={time.perf_counter() - t0:.1f}s",
                flush=True,
            )

    return {
        "trainable_params": n_train,
        "steps": steps,
        "ce_end": round(sum(ce_hist[-min(20, len(ce_hist)) :]) / max(min(20, len(ce_hist)), 1), 4),
        "kd_end": round(sum(kd_hist[-min(20, len(kd_hist)) :]) / max(min(20, len(kd_hist)), 1), 4),
        "train_sec": round(time.perf_counter() - t0, 1),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Plan F PoC-F7 (Option 3): QuaRot + 1000-step KL INT4 QAT")
    p.add_argument("--model-id", type=str, default="google/gemma-4-E2B-it")
    p.add_argument("--target-vocab", type=int, default=50176)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--dataset-rows", type=int, default=28000)
    p.add_argument("--base-steps", type=int, default=550)
    p.add_argument("--qat-steps", type=int, default=1000)
    p.add_argument("--out-json", type=str, default=str(CUR_DIR / "output" / "exp_plan_f_poc7_results.json"))
    p.add_argument("--smoke", action="store_true")
    args, _ = p.parse_known_args()

    t_all = time.perf_counter()
    device = torch.device("cpu" if args.smoke or not torch.cuda.is_available() else "cuda")
    out_path = Path(args.out_json)

    print(f"[PoC-F7] Mode={'SMOKE' if args.smoke else 'COLAB'} | device={device}", flush=True)
    kb_rows, _ = build_poc3_dataset(total=300 if args.smoke else args.dataset_rows, seed=202609)
    corpus_texts = [f"{r['prompt']}\n{r['answer']}\n" + "\n".join(json.loads(r["docs_json"])) for r in kb_rows]

    if args.smoke:
        tok = _build_smoke_tokenizer(corpus_texts, vocab_size=512)
        raw_model = _SmokeGemma4Wrapper(vocab_size=len(tok))
        target_vocab, bs, ga = 256, 2, 1
        split_layer, base_steps, qat_steps = 3, 4, 4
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
        split_layer, base_steps, qat_steps = 12, args.base_steps, args.qat_steps

    text_model, lm_head = locate_text_components(raw_model)
    kv_map = inspect_kv_sharing_map(text_model)
    drop_multimodal_towers(raw_model)
    new_tok, old_ids, vocab_info = prune_gemma4_vocab(tok, corpus_texts, target_vocab=target_vocab)
    assert vocab_info["roundtrip_ok"]
    slice_model_vocab(text_model, lm_head, old_ids)
    pristine_text, pristine_head = text_model.cpu(), lm_head.cpu()

    print(f"\n[Exp 7.0] Training bf16 base top20_full (steps={base_steps})...", flush=True)
    base, arch_meta = _build_top20_student(
        pristine_text, pristine_head, kv_map, split_layer, None, None, device, grad_ckpt=not args.smoke
    )
    del pristine_text, pristine_head
    gc.collect()
    train_top20_sft(base, new_tok, kb_rows, device, steps=base_steps, batch_size=bs, grad_accum=ga, lr=1.5e-5, seed=202609)
    ev_bf16 = evaluate_kb36_top20(base, new_tok, device, label="base_bf16")
    _print_kb_line("base_bf16", ev_bf16)

    base.eval()
    base.grad_ckpt = False
    for prm in base.parameters():
        prm.requires_grad = False
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    results: Dict[str, Any] = {"base_bf16": ev_bf16}

    # Exp 7.1: QAT INT4 mixed (1000 steps KL+CE)
    print(f"\n[Exp 7.1] qat_int4_mixed_kl (steps={qat_steps})...", flush=True)
    m_mix = copy.deepcopy(base).to(device)
    m_mix.grad_ckpt = not args.smoke
    st_mix = wrap_model_for_qat_(m_mix, mode="qat_int4_mixed", group_size=32)
    tr_mix = train_qat_with_kl(m_mix, base, new_tok, kb_rows, device, steps=qat_steps, batch_size=bs, grad_accum=ga, lr=8e-6)
    materialize_hard_quant_(m_mix, group_size=32)
    ev_mix = evaluate_kb36_top20(m_mix, new_tok, device, label="qat_int4_mixed_kl")
    _print_kb_line("qat_int4_mixed_kl", ev_mix)
    results["qat_int4_mixed_kl"] = {"stats": st_mix, "train": tr_mix, "kb36": ev_mix}
    del m_mix
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Exp 7.2: QuaRot + QAT INT4 ALL (incl. rotated down_proj in INT4 g32)
    print(f"\n[Exp 7.2] qat_quarot_int4_all_kl (steps={qat_steps})...", flush=True)
    m_qr = copy.deepcopy(base).to(device)
    m_qr.grad_ckpt = not args.smoke
    st_qr = wrap_model_quarot_qat_(m_qr, group_size=32)
    tr_qr = train_qat_with_kl(m_qr, base, new_tok, kb_rows, device, steps=qat_steps, batch_size=bs, grad_accum=ga, lr=8e-6)
    materialize_quarot_hard_quant_(m_qr, group_size=32)
    ev_qr = evaluate_kb36_top20(m_qr, new_tok, device, label="qat_quarot_int4_all_kl")
    _print_kb_line("qat_quarot_int4_all_kl", ev_qr)
    results["qat_quarot_int4_all_kl"] = {"stats": st_qr, "train": tr_qr, "kb36": ev_qr}
    del m_qr
    gc.collect()

    payload = {
        "experiment": "Plan F PoC-F7 (Option 3: QuaRot Hadamard + 1000-step KL INT4 g32 QAT)",
        "mode": "smoke" if args.smoke else "colab",
        "status": "done",
        "duration_sec": round(time.perf_counter() - t_all, 1),
        "arch": arch_meta,
        "results": results,
    }
    write_json_atomic(out_path, payload)
    print(f"\n[DONE] Saved {out_path} in {payload['duration_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
