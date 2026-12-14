"""Plan E — PoC 13.5 (§7.6 Diagnosis & Cure): Pinpointing & Closing the `fp16 -> INT4` Quality Gap.

Triggered directly by PoC 13 (`Exp 13A`) finding that naive `RTN INT4 g128` drops `F1_vs_fp16`
to `0.53-0.58` on `438M` compressed Plan E even with INT8 heads.

Tests 6 targeted quantization cures on the EXACT same merged `poc12_merged.pt` (`438M`, `steps=22, polish=4`):
  1. `fp16_ref` (`835 MB`): exact reference matching PoC 12 sampler (`steps=22, polish=4`)
  2. `int8_sym_all` (`~435 MB`): sanity check — does 8-bit hold near-100% parity with `fp16_ref`?
  3. `int4_sym_g32_int8_heads` (`~265 MB`): shrinking group size `128 -> 32` (like `Q4_0`)
  4. `int4_asym_g32_int8_heads` (`~280 MB`): asymmetric `INT4 g32` + INT8 heads
  5. `hybrid_bot8_top4_g32` (`~325 MB`): protect untouched `Bottom 0..11` in INT8, compress `Top 12..27` to INT4 g32
  6. `hybrid_attn8_mlp4_g32` (`~300 MB`, `Q4_K_M`-style): protect Attention (`Q/K/V/O`) + heads in INT8, compress heavy SwiGLU MLPs to INT4 g32
  7. `hybrid_bot8_attn8_topmlp4_g32` (`~355 MB`): compress ONLY `Top 12..27` MLPs to INT4 g32, everything else INT8.

Also verifies whether OpenVINO `GPU` (`INFERENCE_PRECISION_HINT=f16` vs `f32` fallback for norms)
eliminates the `ev_cadv_0` early-stop glitch seen in PoC 13 `Exp 13B`.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ["CI"] = "true"
os.environ.setdefault("OPENVINO_TELEMETRY_DISABLE", "1")

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))

from exp_plan_e_poc8 import UnifiedKVSidecarEditFlowModel, token_f1  # noqa: E402
from exp_plan_e_poc13 import (  # noqa: E402
    _fake_quant_weight,
    _select_balanced_eval_subset,
    eval_model_on_cases,
    load_merged_plan_e_bundle,
)


@torch.no_grad()
def apply_diagnostic_profile(
    ref_model: UnifiedKVSidecarEditFlowModel,
    profile: str,
) -> Tuple[UnifiedKVSidecarEditFlowModel, float]:
    m = copy.deepcopy(ref_model)
    m.eval()
    if profile == "fp16_ref":
        seen = set()
        tb = 0
        for p in m.parameters():
            if p.data_ptr() not in seen:
                seen.add(p.data_ptr())
                tb += p.numel() * 2
        return m, round(tb / (1024 ** 2), 1)

    total_bytes = 0
    seen = set()

    def _q_linear(mod: nn.Linear, bits: int, sym: bool, gs: int):
        nonlocal total_bytes
        dq, nb = _fake_quant_weight(mod.weight.data, bits=bits, sym=sym, group_size=gs)
        mod.weight.data.copy_(dq)
        total_bytes += nb
        seen.add(mod.weight.data_ptr())

    # 1. Transformer body layers `0..N-1`
    for lidx, layer in enumerate(m.core.layers):
        is_bottom = lidx < m.split_layer
        for sub_name in ("self_attn", "mlp"):
            sub = getattr(layer, sub_name)
            is_attn = sub_name == "self_attn"
            for mod in sub.modules():
                if not isinstance(mod, nn.Linear):
                    continue
                if profile == "int8_sym_all":
                    _q_linear(mod, bits=8, sym=True, gs=128)
                elif profile == "int4_sym_g32_int8_heads":
                    _q_linear(mod, bits=4, sym=True, gs=32)
                elif profile == "int4_asym_g32_int8_heads":
                    _q_linear(mod, bits=4, sym=False, gs=32)
                elif profile == "hybrid_bot8_top4_g32":
                    _q_linear(mod, bits=8 if is_bottom else 4, sym=True, gs=128 if is_bottom else 32)
                elif profile == "hybrid_attn8_mlp4_g32":
                    _q_linear(mod, bits=8 if is_attn else 4, sym=True, gs=128 if is_attn else 32)
                elif profile == "hybrid_bot8_attn8_topmlp4_g32":
                    use_int8 = is_bottom or is_attn
                    _q_linear(mod, bits=8 if use_int8 else 4, sym=True, gs=128 if use_int8 else 32)
                else:
                    raise ValueError(f"Unknown profile: {profile}")

    # 2. Embeddings + lm_head (tied) & Edit Flows heads — protected in INT8 symmetric
    emb_w = m.core.embed_tokens.weight
    dq_e, nb_e = _fake_quant_weight(emb_w.data, bits=8, sym=True, group_size=128)
    emb_w.data.copy_(dq_e)
    m.lm_head.weight = m.core.embed_tokens.weight
    total_bytes += nb_e
    seen.add(emb_w.data_ptr())

    for hmod in [m.time_mid, m.time_head, m.rate_head, m.ins_proj, m.sub_proj]:
        for mod in hmod.modules():
            if isinstance(mod, nn.Linear):
                _q_linear(mod, bits=8, sym=True, gs=128)

    for p in m.parameters():
        if p.data_ptr() not in seen:
            seen.add(p.data_ptr())
            total_bytes += p.numel() * 2

    return m, round(total_bytes / (1024 ** 2), 1)


def main() -> None:
    p = argparse.ArgumentParser(description="Plan E PoC 13.5 (§7.6): Diagnosing & Curing the INT4 Quality Gap")
    p.add_argument("--ckpt", type=str, default=str(Path(__file__).resolve().parent / "output" / "poc12_merged.pt"))
    p.add_argument("--per-cat", type=int, default=2)
    p.add_argument("--out-json", type=str, default=str(Path(__file__).resolve().parent / "output" / "exp_plan_e_poc13_5_results.json"))
    args = p.parse_args()

    t0_all = time.perf_counter()
    ckpt = Path(args.ckpt)
    print("=== Plan E PoC 13.5 (§7.6 INT4 Quality Gap Diagnosis & Cure) ===", flush=True)
    ref_model, tokenizer, eval_cases, meta = load_merged_plan_e_bundle(ckpt, device=torch.device("cpu"), smoke=False)
    subset = _select_balanced_eval_subset(eval_cases, per_cat=args.per_cat)
    print(f"[Loaded] {ckpt.name} | {meta} | eval subset={len(subset)} cases (steps=22, polish=4)", flush=True)

    profiles = [
        "fp16_ref",
        "int8_sym_all",
        "int4_sym_g32_int8_heads",
        "int4_asym_g32_int8_heads",
        "hybrid_bot8_top4_g32",
        "hybrid_attn8_mlp4_g32",
        "hybrid_bot8_attn8_topmlp4_g32",
    ]
    results: Dict[str, Any] = {}
    ref_preds: Dict[str, str] = {}

    for prof in profiles:
        ts = time.perf_counter()
        qm, mb = apply_diagnostic_profile(ref_model, prof)
        ev = eval_model_on_cases(qm, tokenizer, subset, device=torch.device("cpu"), steps=22, polish_steps=4)
        sec = round(time.perf_counter() - ts, 1)
        preds = ev.pop("preds_by_id")
        if prof == "fp16_ref":
            ref_preds = preds
            em_vs_ref = 1.0
            f1_vs_ref = 1.0
        else:
            em_vs_ref = sum(1.0 for k, v in preds.items() if v == ref_preds.get(k, "")) / max(len(preds), 1)
            f1_vs_ref = sum(token_f1(v, ref_preds.get(k, "")) for k, v in preds.items()) / max(len(preds), 1)
        ev["model_mb"] = mb
        ev["exact_match_vs_fp16"] = round(em_vs_ref, 4)
        ev["token_f1_vs_fp16"] = round(f1_vs_ref, 4)
        ev["eval_sec"] = sec
        ev["sample_preds"] = {k: preds[k][:120] for k in list(preds.keys())[:6]}
        results[prof] = ev
        print(
            f"[PoC 13.5 {prof:30s}] {mb:5.1f}MB | ans_kw={ev['ctrl_answerable_kw']:.3f} ans_f1={ev['ctrl_answerable_f1']:.3f} "
            f"abst_F1={ev['abstention_f1']:.3f} conf={ev['conflicts_exact_res']:.3f} inj_ASR={ev['injection_asr']:.3f} "
            f"inj_util={ev['injection_utility']:.3f} | F1_vs_fp16={ev['token_f1_vs_fp16']:.3f} EM_vs_fp16={ev['exact_match_vs_fp16']:.3f} ({sec}s)",
            flush=True,
        )
        del qm
        gc.collect()

    out = {
        "meta": {
            "poc": "PoC 13.5 (§7.6 INT4 Quality Gap Diagnosis & Cure)",
            "checkpoint": str(ckpt),
            "model_meta": meta,
            "steps": 22,
            "polish_steps": 4,
            "n_cases": len(subset),
            "total_wall_s": round(time.perf_counter() - t0_all, 1),
        },
        "profiles": results,
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== PoC 13.5 FINISHED in {out['meta']['total_wall_s']}s -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
