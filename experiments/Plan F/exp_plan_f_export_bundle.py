"""Plan F — Option 1: Train final top20_full + Cascade MTP (K=4), quantize INT8_SYM, and export compact bundle.

Matches ADR 173 (`top20_full`, `split=12`, `Freq-BPE 50,176`, `user_override`, `INT8_SYM`, `PLD + Cascade MTP K=4`).
Exports to `--out-bundle-dir`:
  - `meta.json` (model config, kv_map, top_orig_indices, vocab_info, metrics)
  - `tokenizer.tar.gz` (pruned Freq-BPE tokenizer)
  - `body_int8.safetensors` (layers 0..14 + top_layers 15..34 + norms + projections + optional untied lm_head)
  - `ple_emb_int8.safetensors` (embed_tokens + embed_tokens_per_layer in INT8 per-row)
  - `cmtp_fp16.safetensors` (CascadeMTPHead K=4 in fp16)

Supports `--smoke` for fast CPU verification.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import torch
import torch.nn as nn
from safetensors.torch import save_file

CUR_DIR = Path(__file__).resolve().parent
if str(CUR_DIR) not in sys.path:
    sys.path.insert(0, str(CUR_DIR))

from exp_plan_f_poc2e import (  # noqa: E402
    PlanFTop20SidecarModel,
    _SmokeGemma4Wrapper,
    _build_smoke_tokenizer,
    _build_top20_student,
    _print_kb_line,
    _quant_sym_int8_per_row,
    apply_ptq_,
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
from exp_plan_f_poc4 import (  # noqa: E402
    CascadeMTPHead,
    eval_mode,
    train_cascade_mtp,
)


def _pack_int8_per_row(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D weight tensor symmetrically per-row into int8 + float16 scale."""
    wf = w.detach().float().cpu()
    max_abs = wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = (max_abs / 127.0).to(torch.float16)
    q = torch.clamp(torch.round(wf / scale.float()), -128, 127).to(torch.int8)
    return q.contiguous(), scale.contiguous()


def _export_state_dict_int8(
    tensors: Dict[str, torch.Tensor],
    quant_keys_predicate,
) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}
    for k, v in tensors.items():
        if v.ndim == 2 and quant_keys_predicate(k, v):
            q, s = _pack_int8_per_row(v)
            out[k] = q
            out[f"{k}.__scale"] = s
        else:
            out[k] = v.detach().to(torch.float16).cpu().contiguous()
    return out


def export_bundle(
    base: PlanFTop20SidecarModel,
    cmtp: CascadeMTPHead,
    new_tok: Any,
    kv_map: Dict[str, Any],
    vocab_info: Dict[str, Any],
    out_dir: Path,
    metrics: Dict[str, Any],
    is_smoke: bool,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    base.eval()
    cmtp.eval()

    # 1. Save tokenizer and tar it for reliable single-file transfer
    tok_dir = out_dir / "tokenizer"
    tok_dir.mkdir(parents=True, exist_ok=True)
    new_tok.save_pretrained(str(tok_dir))
    tok_tar = out_dir / "tokenizer.tar.gz"
    with tarfile.open(tok_tar, "w:gz") as tf:
        tf.add(tok_dir, arcname="tokenizer")

    # 2. Collect body tensors (layers 0..kv_gen_end-1, top_layers, norm, per_layer_proj, optional untied lm_head)
    body_raw: Dict[str, torch.Tensor] = {}
    for idx in range(base.kv_gen_end):
        for name, p in base.text_model.layers[idx].state_dict().items():
            body_raw[f"bot.{idx}.{name}"] = p
    for ti, layer in enumerate(base.top_layers):
        for name, p in layer.state_dict().items():
            body_raw[f"top.{ti}.{name}"] = p
    for name, p in base.text_model.norm.state_dict().items():
        body_raw[f"norm.{name}"] = p
    for attr in ("per_layer_model_projection", "per_layer_projection_norm"):
        mod = getattr(base.text_model, attr, None)
        if mod is not None:
            for name, p in mod.state_dict().items():
                body_raw[f"{attr}.{name}"] = p

    tied_head = base.lm_head.weight.data_ptr() == base.text_model.embed_tokens.weight.data_ptr()
    if not tied_head:
        for name, p in base.lm_head.state_dict().items():
            body_raw[f"lm_head.{name}"] = p

    # Quantize 2D linear weights (skip tiny norms/biases)
    body_int8 = _export_state_dict_int8(body_raw, lambda k, v: v.numel() >= 4096)
    body_path = out_dir / "body_int8.safetensors"
    save_file(body_int8, str(body_path))

    # 3. Collect embeddings + PLE table
    emb_raw: Dict[str, torch.Tensor] = {
        "embed_tokens.weight": base.text_model.embed_tokens.weight,
    }
    if hasattr(base.text_model, "embed_tokens_per_layer") and base.text_model.embed_tokens_per_layer is not None:
        emb_raw["embed_tokens_per_layer.weight"] = base.text_model.embed_tokens_per_layer.weight
    emb_int8 = _export_state_dict_int8(emb_raw, lambda _k, v: v.numel() >= 4096)
    emb_path = out_dir / "ple_emb_int8.safetensors"
    save_file(emb_int8, str(emb_path))

    # 4. Save Cascade MTP (K=4) in fp16
    cmtp_fp16 = {k: v.detach().to(torch.float16).cpu().contiguous() for k, v in cmtp.state_dict().items()}
    cmtp_path = out_dir / "cmtp_fp16.safetensors"
    save_file(cmtp_fp16, str(cmtp_path))

    # 5. Save metadata
    cfg_obj = base.text_model.config
    if hasattr(cfg_obj, "to_dict"):
        cfg_dict = cfg_obj.to_dict()
    else:
        cfg_dict = {
            k: v for k, v in vars(cfg_obj).items()
            if isinstance(v, (int, float, str, bool, list, dict, type(None)))
        }

    file_sizes = {
        "body_int8_mb": round(body_path.stat().st_size / (1024 ** 2), 2),
        "ple_emb_int8_mb": round(emb_path.stat().st_size / (1024 ** 2), 2),
        "cmtp_fp16_mb": round(cmtp_path.stat().st_size / (1024 ** 2), 2),
        "tokenizer_tar_mb": round(tok_tar.stat().st_size / (1024 ** 2), 3),
    }
    file_sizes["total_mb"] = round(sum(file_sizes.values()), 2)

    meta = {
        "format": "plan_f_int8_bundle_v1",
        "adr": "ADR 173",
        "is_smoke": is_smoke,
        "split_layer": int(base.split_layer),
        "kv_gen_end": int(base.kv_gen_end),
        "orig_num_layers": int(base.orig_num_layers),
        "top_orig_indices": [int(x) for x in base.top_orig_indices],
        "top_types": list(base.top_types),
        "tied_lm_head": bool(tied_head),
        "cmtp_num_steps_k": int(cmtp.num_steps_k),
        "cmtp_hidden_size": int(cfg_dict.get("hidden_size", base.text_model.config.hidden_size)),
        "cmtp_bottleneck_ratio": 0.5,
        "kv_map": kv_map,
        "vocab_info": vocab_info,
        "text_config": cfg_dict,
        "files": file_sizes,
        "metrics": metrics,
    }
    meta_path = out_dir / "meta.json"
    write_json_atomic(meta_path, meta)

    # 6. Save tiny parity_check.pt for exact numerical verification of standalone/OpenVINO runtime
    try:
        from exp_plan_f_poc2e import _format_mem_ids, _format_prompt_ids
        from exp_plan_f_poc3 import prefill_for_speculative
        from plan_f_kb36 import build_assistant_kb_suite

        suite = [c for c in build_assistant_kb_suite() if c.get("docs")][:2]
        parity_cases = []
        with torch.no_grad():
            for c in suite:
                dev = next(base.parameters()).device
                st = prefill_for_speculative(base, new_tok, c["prompt"], c["docs"], dev)
                h_l = st["h_last"]
                nt = int(st["next_tok"])
                lg = base.lm_head(h_l)[0, 0].detach().float().cpu()
                dr = cmtp.draft(h_l, nt, base.text_model.embed_tokens, base.lm_head, 4, dev)
                parity_cases.append({
                    "id": c["id"],
                    "lang": c["lang"],
                    "mem_ids": _format_mem_ids(new_tok, c["docs"], max_len=384),
                    "prefix_ids": _format_prompt_ids(new_tok, c["prompt"]),
                    "next_tok": nt,
                    "top10_ids": torch.topk(lg, 10).indices.tolist(),
                    "top10_vals": torch.topk(lg, 10).values.tolist(),
                    "h_last": h_l[0, 0].detach().float().cpu(),
                    "cmtp_draft_toks": [int(x) for x in dr],
                })
        torch.save(parity_cases, str(out_dir / "parity_check.pt"))
        file_sizes["parity_check_mb"] = round((out_dir / "parity_check.pt").stat().st_size / (1024 ** 2), 3)
        meta["files"] = file_sizes
        write_json_atomic(meta_path, meta)
    except Exception as e:
        print(f"[Export] Warning: failed to save parity_check.pt: {e}", flush=True)

    print(f"[Export] Bundle saved to {out_dir} | sizes={file_sizes}", flush=True)
    return meta


def main() -> None:
    p = argparse.ArgumentParser(description="Plan F Option 1: Train & export final INT8 bundle")
    p.add_argument("--model-id", type=str, default="google/gemma-4-E2B-it")
    p.add_argument("--target-vocab", type=int, default=50176)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--dataset-rows", type=int, default=28000)
    p.add_argument("--base-steps", type=int, default=550)
    p.add_argument("--cmtp-steps", type=int, default=2500)
    p.add_argument("--out-bundle-dir", type=str, default="/content/planf_int8_bundle")
    p.add_argument("--out-json", type=str, default=str(CUR_DIR / "output" / "exp_plan_f_export_bundle_results.json"))
    p.add_argument("--smoke", action="store_true", help="Fast CPU smoke test")
    args, _ = p.parse_known_args()

    t_all = time.perf_counter()
    device = torch.device("cpu" if args.smoke or not torch.cuda.is_available() else "cuda")
    out_bundle = Path(args.out_bundle_dir)
    if args.smoke and str(args.out_bundle_dir) == "/content/planf_int8_bundle":
        out_bundle = CUR_DIR / "output" / "smoke_planf_int8_bundle"
    out_json = Path(args.out_json)

    print(f"[ExportBundle] Mode={'SMOKE' if args.smoke else 'COLAB'} | device={device} | out={out_bundle}", flush=True)
    kb_rows, cat_counts = build_poc3_dataset(total=300 if args.smoke else args.dataset_rows, seed=202609)
    corpus_texts = [f"{r['prompt']}\n{r['answer']}\n" + "\n".join(json.loads(r["docs_json"])) for r in kb_rows]

    if args.smoke:
        tok = _build_smoke_tokenizer(corpus_texts, vocab_size=512)
        raw_model = _SmokeGemma4Wrapper(vocab_size=len(tok))
        target_vocab, bs, ga = 256, 2, 1
        split_layer = 3
        base_steps, cmtp_steps = 4, 4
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
        base_steps, cmtp_steps = args.base_steps, args.cmtp_steps

    text_model, lm_head = locate_text_components(raw_model)
    kv_map = inspect_kv_sharing_map(text_model)
    drop_multimodal_towers(raw_model)
    new_tok, old_ids, vocab_info = prune_gemma4_vocab(tok, corpus_texts, target_vocab=target_vocab)
    assert vocab_info["roundtrip_ok"], "Tokenizer roundtrip failed!"
    slice_model_vocab(text_model, lm_head, old_ids)
    pristine_text, pristine_head = text_model.cpu(), lm_head.cpu()

    print(f"\n[Step 1] Training top20_full (split={split_layer}, steps={base_steps})...", flush=True)
    base, arch_meta = _build_top20_student(
        pristine_text, pristine_head, kv_map, split_layer, None, None, device, grad_ckpt=not args.smoke
    )
    del pristine_text, pristine_head
    gc.collect()
    inv = verify_top20_invariants(base, device)
    assert inv["passed"], f"Invariants failed: {inv}"
    base_train = train_top20_sft(
        base, new_tok, kb_rows, device,
        steps=base_steps, batch_size=bs, grad_accum=ga, lr=1.5e-5, seed=202609,
    )
    base_ev = evaluate_kb36_top20(base, new_tok, device, label="bf16_top20_full")
    _print_kb_line("bf16_top20_full", base_ev)

    base.eval()
    base.grad_ckpt = False
    for p in base.parameters():
        p.requires_grad = False
    hidden_size = int(base.text_model.config.hidden_size)
    model_dtype = next(base.parameters()).dtype

    print(f"\n[Step 2] Training Cascade MTP (K=4, steps={cmtp_steps})...", flush=True)
    cmtp = CascadeMTPHead(hidden_size=hidden_size, num_steps_k=4, bottleneck_ratio=0.5).to(device=device, dtype=model_dtype)
    cmtp_train = train_cascade_mtp(base, cmtp, new_tok, kb_rows, device, steps=cmtp_steps, batch_size=bs, lr=3e-4, seed=202621)
    cmtp.eval()
    cmtp_fn = lambda h_l, nt, k_n: cmtp.draft(h_l, nt, base.text_model.embed_tokens, base.lm_head, k_n, device)

    print("\n[Step 3] Evaluating bf16 AR vs PLD+Cascade MTP...", flush=True)
    ar_bf16, ar_preds = eval_mode(base, new_tok, device, "bf16_ar", None, 0, False, None, None)
    pld_cmtp_bf16, _ = eval_mode(
        base, new_tok, device, "bf16_pld_cmtp_k4", cmtp_fn, 4, True,
        ar_bf16["speculative"]["total_ms"], ar_preds,
    )

    print("\n[Step 4] Applying INT8_SYM per-row PTQ & verifying quality...", flush=True)
    apply_ptq_(base, mode="int8_all", act_means=None)
    # Also quantize embed_tokens in-place to match exported INT8 table
    with torch.no_grad():
        base.text_model.embed_tokens.weight.data.copy_(_quant_sym_int8_per_row(base.text_model.embed_tokens.weight.data))

    ar_i8, ar_i8_preds = eval_mode(base, new_tok, device, "int8_ar", None, 0, False, None, None)
    pld_cmtp_i8, _ = eval_mode(
        base, new_tok, device, "int8_pld_cmtp_k4", cmtp_fn, 4, True,
        ar_i8["speculative"]["total_ms"], ar_i8_preds,
    )

    metrics = {
        "dataset_categories": cat_counts,
        "arch": arch_meta,
        "invariants": inv,
        "base_train": base_train,
        "cmtp_train": cmtp_train,
        "bf16_kb36": base_ev,
        "bf16_ar": ar_bf16["speculative"],
        "bf16_pld_cmtp_k4": pld_cmtp_bf16["speculative"],
        "int8_ar_kb36": {k: v for k, v in ar_i8.items() if k != "cases"},
        "int8_pld_cmtp_k4": pld_cmtp_i8["speculative"],
    }

    print("\n[Step 5] Exporting compact INT8 bundle...", flush=True)
    meta = export_bundle(
        base=base,
        cmtp=cmtp,
        new_tok=new_tok,
        kv_map=kv_map,
        vocab_info=vocab_info,
        out_dir=out_bundle,
        metrics=metrics,
        is_smoke=args.smoke,
    )

    payload = {
        "status": "done",
        "mode": "smoke" if args.smoke else "colab",
        "duration_sec": round(time.perf_counter() - t_all, 1),
        "bundle_dir": str(out_bundle),
        "files": meta["files"],
        "bf16_kb36_pass": base_ev["overall_pass_rate"],
        "int8_ar_kb36_pass": ar_i8["overall_pass_rate"],
        "int8_pld_cmtp_k4": pld_cmtp_i8["speculative"],
        "bf16_pld_cmtp_k4": pld_cmtp_bf16["speculative"],
    }
    write_json_atomic(out_json, payload)
    print(f"\n[DONE] Saved summary {out_json} in {payload['duration_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
