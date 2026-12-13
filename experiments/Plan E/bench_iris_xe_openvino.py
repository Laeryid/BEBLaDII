"""
Local Intel Iris Xe (iGPU) & Core i7-1165G7 (CPU) OpenVINO INT4/FP16 Benchmark
for Plan E PoC 7: Full Qwen3-0.6B (596M) vs Compressed Split-Backbone Plan E (~405M).

Note: Uses exact Qwen3-0.6B tensor geometry (hidden=1024, heads=16, kv_heads=8,
head_dim=128, split_layer=12, 28 layers total) with unique random weights per layer
so memory bandwidth (LPDDR) is measured honestly without L3 cache reuse artifacts.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import openvino as ov
import nncf
from nncf import CompressWeightsMode


# Exact Qwen3-0.6B geometry
HIDDEN = 1024
NUM_HEADS = 16
NUM_KV_HEADS = 8
HEAD_DIM = 128  # Qwen3-0.6B uses head_dim=128 (q_proj: 1024->2048, k/v_proj: 1024->1024)
N_BOTTOM = 12   # layers 0..11 (untouched in PoC 7!)
N_TOP = 16      # layers 12..27 (LoRA-adapted, TopOnly MLP pruned to 1536 in PoC 7)
DFF_FULL = 3072
DFF_PRUNED = 1536
VOCAB_FULL = 151936
VOCAB_PRUNED = 40960


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        var = x.pow(2).mean(dim=-1, keepdim=True)
        return x * torch.rsqrt(var + self.eps) * self.weight


class Qwen3Layer(nn.Module):
    """Exact Qwen3 decoder layer with QK-Norm, GQA (16Q/8KV, head_dim=128), and SwiGLU.
    Accepts precomputed cached KV (CLM KV-Sidecar or AR KV-cache) of length M.
    """

    def __init__(self, hidden: int, num_heads: int, num_kv_heads: int, head_dim: int, d_ff: int):
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.groups = num_heads // num_kv_heads
        self.scale = head_dim ** -0.5

        self.input_layernorm = RMSNorm(hidden)
        self.q_proj = nn.Linear(hidden, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden, bias=False)
        self.q_norm = RMSNorm(head_dim)
        self.k_norm = RMSNorm(head_dim)

        self.post_attention_layernorm = RMSNorm(hidden)
        self.gate_proj = nn.Linear(hidden, d_ff, bias=False)
        self.up_proj = nn.Linear(hidden, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, hidden, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        past_k: torch.Tensor,
        past_v: torch.Tensor,
    ) -> torch.Tensor:
        # x: [1, L, hidden], past_k/v: [1, num_kv_heads, M, head_dim]
        bsz, seq_len, _ = x.shape
        h = self.input_layernorm(x)

        q = self.q_proj(h).view(bsz, seq_len, self.num_heads, self.head_dim)
        k = self.k_proj(h).view(bsz, seq_len, self.num_kv_heads, self.head_dim)
        v = self.v_proj(h).view(bsz, seq_len, self.num_kv_heads, self.head_dim)

        q = self.q_norm(q).transpose(1, 2)  # [1, H, L, D]
        k = self.k_norm(k).transpose(1, 2)  # [1, KV, L, D]
        v = v.transpose(1, 2)               # [1, KV, L, D]

        # Unified KV-Sidecar / KV-cache concat along sequence dim
        k_all = torch.cat([past_k, k], dim=2)  # [1, KV, M+L, D]
        v_all = torch.cat([past_v, v], dim=2)  # [1, KV, M+L, D]

        # GQA expand (8 -> 16)
        k_exp = k_all.unsqueeze(2).expand(bsz, self.num_kv_heads, self.groups, -1, self.head_dim)
        k_exp = k_exp.reshape(bsz, self.num_heads, -1, self.head_dim)
        v_exp = v_all.unsqueeze(2).expand(bsz, self.num_kv_heads, self.groups, -1, self.head_dim)
        v_exp = v_exp.reshape(bsz, self.num_heads, -1, self.head_dim)

        attn = torch.matmul(q, k_exp.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        out = torch.matmul(attn, v_exp)  # [1, H, L, D]
        out = out.transpose(1, 2).reshape(bsz, seq_len, self.num_heads * self.head_dim)
        x = x + self.o_proj(out)

        h2 = self.post_attention_layernorm(x)
        mlp = self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return x + mlp


class Qwen3Stack(nn.Module):
    """Stack of N unique Qwen3 layers (with per-layer cached KV)."""

    def __init__(self, n_layers: int, d_ff: int, with_final_norm: bool = False):
        super().__init__()
        self.layers = nn.ModuleList(
            [Qwen3Layer(HIDDEN, NUM_HEADS, NUM_KV_HEADS, HEAD_DIM, d_ff) for _ in range(n_layers)]
        )
        self.final_norm = RMSNorm(HIDDEN) if with_final_norm else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        past_k: torch.Tensor,
        past_v: torch.Tensor,
    ) -> torch.Tensor:
        # past_k/v: [n_layers, 1, KV, M, D]
        for i, layer in enumerate(self.layers):
            x = layer(x, past_k[i], past_v[i])
        return self.final_norm(x)


class LMHeadBlock(nn.Module):
    def __init__(self, vocab_size: int):
        super().__init__()
        self.lm_head = nn.Linear(HIDDEN, vocab_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lm_head(x)


def count_params(mod: nn.Module) -> int:
    return sum(p.numel() for p in mod.parameters())


def benchmark_ov_module(
    core: ov.Core,
    name: str,
    pt_model: nn.Module,
    example_inputs: tuple[torch.Tensor, ...],
    devices: list[str],
    quant_mode: str,
    warmup: int,
    iters: int,
) -> dict[str, Any]:
    pt_model.eval()
    n_params = count_params(pt_model)
    print(f"\n--- [{name}] params={n_params/1e6:.2f}M | quant={quant_mode} ---")

    t0 = time.perf_counter()
    with torch.no_grad():
        ov_model = ov.convert_model(pt_model, example_input=example_inputs)
    convert_s = time.perf_counter() - t0

    compress_s = 0.0
    if quant_mode == "INT4":
        t1 = time.perf_counter()
        ov_model = nncf.compress_weights(
            ov_model,
            mode=CompressWeightsMode.INT4_SYM,
            group_size=128,
            ratio=1.0,
        )
        compress_s = time.perf_counter() - t1

    np_inputs = [t.detach().cpu().numpy().astype(np.float32) for t in example_inputs]
    res: dict[str, Any] = {
        "params_M": round(n_params / 1e6, 2),
        "quant": quant_mode,
        "convert_s": round(convert_s, 2),
        "compress_s": round(compress_s, 2),
        "devices": {},
    }

    for dev in devices:
        cfg: dict[str, Any] = {}
        if dev == "GPU":
            cfg = {"INFERENCE_PRECISION_HINT": "f16", "PERFORMANCE_HINT": "LATENCY"}
        else:
            cfg = {"PERFORMANCE_HINT": "LATENCY"}
        try:
            tc0 = time.perf_counter()
            compiled = core.compile_model(ov_model, dev, cfg)
            compile_s = time.perf_counter() - tc0

            req = compiled.create_infer_request()
            feed = {compiled.inputs[i].any_name: np_inputs[i] for i in range(len(np_inputs))}

            for _ in range(warmup):
                out = req.infer(feed)
            first_out = next(iter(out.values()))
            finite = bool(np.isfinite(first_out).all())

            times_ms = []
            for _ in range(iters):
                ts = time.perf_counter()
                req.infer(feed)
                times_ms.append((time.perf_counter() - ts) * 1000.0)

            p50 = float(np.median(times_ms))
            p90 = float(np.percentile(times_ms, 90))
            mean_ms = float(np.mean(times_ms))
            min_ms = float(np.min(times_ms))
            res["devices"][dev] = {
                "compile_s": round(compile_s, 2),
                "median_ms": round(p50, 2),
                "mean_ms": round(mean_ms, 2),
                "min_ms": round(min_ms, 2),
                "p90_ms": round(p90, 2),
                "finite": finite,
            }
            print(
                f"  [{dev:3s}] compile={compile_s:5.2f}s | "
                f"median={p50:7.2f} ms (min={min_ms:7.2f}, p90={p90:7.2f}) | finite={finite}"
            )
            del req, compiled
            gc.collect()
        except Exception as e:
            print(f"  [{dev:3s}] ERROR: {e}")
            res["devices"][dev] = {"error": str(e)}

    del ov_model
    gc.collect()
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--devices", default="GPU,CPU", help="Comma-separated OpenVINO devices")
    parser.add_argument("--quant", default="INT4", choices=["INT4", "FP16"])
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=8)
    parser.add_argument(
        "--out",
        default="experiments/Plan E/output/bench_iris_xe_results.json",
    )
    args = parser.parse_args()

    torch.manual_seed(42)
    core = ov.Core()
    avail = core.available_devices
    req_devices = [d.strip() for d in args.devices.split(",") if d.strip() in avail]

    print(f"OpenVINO {ov.__version__} | available={avail} | benchmarking={req_devices} | quant={args.quant}")
    dev_names = {}
    for d in req_devices:
        dev_names[d] = core.get_property(d, "FULL_DEVICE_NAME")
        print(f"  {d}: {dev_names[d]}")

    results: dict[str, Any] = {
        "openvino_version": ov.__version__,
        "devices_info": dev_names,
        "quant": args.quant,
        "geometry": {
            "hidden": HIDDEN,
            "num_heads": NUM_HEADS,
            "num_kv_heads": NUM_KV_HEADS,
            "head_dim": HEAD_DIM,
            "n_bottom": N_BOTTOM,
            "n_top": N_TOP,
            "dff_full": DFF_FULL,
            "dff_pruned": DFF_PRUNED,
            "vocab_full": VOCAB_FULL,
            "vocab_pruned": VOCAB_PRUNED,
        },
        "benchmarks": {},
    }

    # 1. Bottom 12 layers (shared between Full and PoC 7 — untouched in PoC 7!)
    bottom12 = Qwen3Stack(N_BOTTOM, DFF_FULL, with_final_norm=False)
    for label, L, M in [
        ("bottom12_prefill_L64", 64, 1),
        ("bottom12_ar_L1_M128", 1, 128),
    ]:
        x = torch.randn(1, L, HIDDEN) * 0.02
        pk = torch.randn(N_BOTTOM, 1, NUM_KV_HEADS, M, HEAD_DIM) * 0.02
        pv = torch.randn(N_BOTTOM, 1, NUM_KV_HEADS, M, HEAD_DIM) * 0.02
        results["benchmarks"][label] = benchmark_ov_module(
            core, label, bottom12, (x, pk, pv), req_devices, args.quant, args.warmup, args.iters
        )
    del bottom12
    gc.collect()

    # 2. Top 16 layers FULL (d_ff=3072)
    top16_full = Qwen3Stack(N_TOP, DFF_FULL, with_final_norm=True)
    for label, L, M in [
        ("top16_full_ef_L64_M64", 64, 64),
        ("top16_full_ar_L1_M128", 1, 128),
    ]:
        x = torch.randn(1, L, HIDDEN) * 0.02
        pk = torch.randn(N_TOP, 1, NUM_KV_HEADS, M, HEAD_DIM) * 0.02
        pv = torch.randn(N_TOP, 1, NUM_KV_HEADS, M, HEAD_DIM) * 0.02
        results["benchmarks"][label] = benchmark_ov_module(
            core, label, top16_full, (x, pk, pv), req_devices, args.quant, args.warmup, args.iters
        )
    del top16_full
    gc.collect()

    # 3. Top 16 layers PRUNED PoC 7 (TopOnly d_ff=1536)
    top16_pruned = Qwen3Stack(N_TOP, DFF_PRUNED, with_final_norm=True)
    for label, L, M in [
        ("top16_pruned_ef_L64_M64", 64, 64),
        ("top16_pruned_ef_L32_M64", 32, 64),
        ("top16_pruned_ar_L1_M128", 1, 128),
    ]:
        x = torch.randn(1, L, HIDDEN) * 0.02
        pk = torch.randn(N_TOP, 1, NUM_KV_HEADS, M, HEAD_DIM) * 0.02
        pv = torch.randn(N_TOP, 1, NUM_KV_HEADS, M, HEAD_DIM) * 0.02
        results["benchmarks"][label] = benchmark_ov_module(
            core, label, top16_pruned, (x, pk, pv), req_devices, args.quant, args.warmup, args.iters
        )
    del top16_pruned
    gc.collect()

    # 4. LM Heads (Full 151,936 vs Pruned 40,960)
    lm_full = LMHeadBlock(VOCAB_FULL)
    for label, L in [
        ("lm_full_L64", 64),
        ("lm_full_L4_sparse", 4),
        ("lm_full_L1_ar", 1),
    ]:
        x = torch.randn(1, L, HIDDEN) * 0.02
        results["benchmarks"][label] = benchmark_ov_module(
            core, label, lm_full, (x,), req_devices, args.quant, args.warmup, args.iters
        )
    del lm_full
    gc.collect()

    lm_pruned = LMHeadBlock(VOCAB_PRUNED)
    for label, L in [
        ("lm_pruned_L64", 64),
        ("lm_pruned_L4_sparse", 4),
        ("lm_pruned_L1_ar", 1),
    ]:
        x = torch.randn(1, L, HIDDEN) * 0.02
        results["benchmarks"][label] = benchmark_ov_module(
            core, label, lm_pruned, (x,), req_devices, args.quant, args.warmup, args.iters
        )
    del lm_pruned
    gc.collect()

    # End-to-end 64-token answer synthesis summary
    summary: dict[str, Any] = {}
    b = results["benchmarks"]
    for dev in req_devices:
        def get_ms(key: str) -> float:
            return float(b[key]["devices"][dev]["median_ms"])

        try:
            # 1-token AR latency (ms/tok)
            ar_full_tok_ms = get_ms("bottom12_ar_L1_M128") + get_ms("top16_full_ar_L1_M128") + get_ms("lm_full_L1_ar")
            ar_pruned_tok_ms = get_ms("bottom12_ar_L1_M128") + get_ms("top16_pruned_ar_L1_M128") + get_ms("lm_pruned_L1_ar")

            # Prefill 64-token prompt once (bottom12 + top16)
            prefill_full_ms = get_ms("bottom12_prefill_L64") + get_ms("top16_full_ef_L64_M64")
            prefill_pruned_ms = get_ms("bottom12_prefill_L64")  # Split-Backbone: bottom 0..11 once!

            # 1 Edit Flows step latency (ms/step)
            ef_full_step_ms = get_ms("top16_full_ef_L64_M64") + get_ms("lm_full_L64")
            ef_pruned_L64_sparse_step_ms = get_ms("top16_pruned_ef_L64_M64") + get_ms("lm_pruned_L4_sparse")
            ef_pruned_L32_sparse_step_ms = get_ms("top16_pruned_ef_L32_M64") + get_ms("lm_pruned_L4_sparse")

            # Total wall time for a 64-token answer
            ar_full_64_ms = prefill_full_ms + 64 * ar_full_tok_ms
            ar_pruned_64_ms = get_ms("bottom12_prefill_L64") + get_ms("top16_pruned_ef_L64_M64") + 64 * ar_pruned_tok_ms
            ef_full_20_ms = prefill_pruned_ms + 20 * ef_full_step_ms
            ef_pruned_L64_20_ms = prefill_pruned_ms + 20 * ef_pruned_L64_sparse_step_ms
            ef_pruned_L64_12_ms = prefill_pruned_ms + 12 * ef_pruned_L64_sparse_step_ms
            ef_pruned_L32_12_ms = prefill_pruned_ms + 12 * ef_pruned_L32_sparse_step_ms

            summary[dev] = {
                "ar_full_tok_ms": round(ar_full_tok_ms, 2),
                "ar_full_tok_s": round(1000.0 / ar_full_tok_ms, 2),
                "ar_pruned_tok_ms": round(ar_pruned_tok_ms, 2),
                "ar_pruned_tok_s": round(1000.0 / ar_pruned_tok_ms, 2),
                "ef_full_step_ms": round(ef_full_step_ms, 2),
                "ef_pruned_L64_sparse_step_ms": round(ef_pruned_L64_sparse_step_ms, 2),
                "ef_pruned_L32_sparse_step_ms": round(ef_pruned_L32_sparse_step_ms, 2),
                "total_64tok_ar_full_ms": round(ar_full_64_ms, 1),
                "total_64tok_ar_pruned_ms": round(ar_pruned_64_ms, 1),
                "total_64tok_ef_full_20st_ms": round(ef_full_20_ms, 1),
                "total_64tok_ef_pruned_L64_20st_ms": round(ef_pruned_L64_20_ms, 1),
                "total_64tok_ef_pruned_L64_12st_ms": round(ef_pruned_L64_12_ms, 1),
                "total_32tok_ef_pruned_L32_12st_ms": round(ef_pruned_L32_12_ms, 1),
                "speedup_ef_pruned_step_vs_ef_full": round(ef_full_step_ms / ef_pruned_L64_sparse_step_ms, 2),
                "speedup_ef_pruned_12st_vs_ar_full_64": round(ar_full_64_ms / ef_pruned_L64_12_ms, 2),
                "speedup_ef_pruned_20st_vs_ar_full_64": round(ar_full_64_ms / ef_pruned_L64_20_ms, 2),
                "speedup_ar_pruned_vs_ar_full": round(ar_full_tok_ms / ar_pruned_tok_ms, 2),
            }
        except KeyError as e:
            summary[dev] = {"error": f"missing {e}"}

    results["summary"] = summary

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n================ SUMMARY ================")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
