"""Local OpenVINO 2026.1.0 micro-benchmark for Plan F PoC-F3 (`top20_full` INT8).

Measures per-step latency on Intel Iris Xe (`GPU`) and `CPU` for:
  - Baseline AR verify step (`L = 1`) vs speculative verify packets (`L = 5` for K=4, `L = 7` for K=6)
  - `Parallel MTP (K=4)` draft overhead (`9.44M` params + `lm_head 1536 -> 50,176`)
  - `1-layer EAGLE` draft overhead (`21.24M` params + `lm_head`, 4 and 6 serial steps)

Uses exact layer dimensions of `Gemma 4 E2B` (`top20_full`, `d_model=1536`, `d_ff=6144`, `n_heads=8`,
`n_kv=1`, `head_dim=256`, `vocab=50,176`) with compressed INT8 weights in OpenVINO IR.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import openvino as ov
from openvino import opset13 as ops


def _make_int8_matmul(inp: Any, in_dim: int, out_dim: int, rng: np.random.Generator, name: str) -> Any:
    w_int8 = rng.integers(-64, 64, size=(out_dim, in_dim), dtype=np.int8)
    scale = np.full((out_dim, 1), 1.0 / 64.0, dtype=np.float16)
    c_w = ops.constant(w_int8, name=f"{name}_w")
    c_w_f = ops.convert(c_w, np.float16)
    c_s = ops.constant(scale, name=f"{name}_s")
    w_deq = ops.multiply(c_w_f, c_s)
    return ops.matmul(inp, w_deq, transpose_a=False, transpose_b=True)


def build_gemma4_layer_model(
    seq_len: int,
    d_model: int = 1536,
    d_ff: int = 6144,
    with_kv: bool = True,
    n_q_out: int = 2048,
    n_kv_out: int = 256,
    seed: int = 42,
) -> ov.Model:
    rng = np.random.default_rng(seed)
    x = ops.parameter([1, seq_len, d_model], np.float16, name="x")
    q = _make_int8_matmul(x, d_model, n_q_out, rng, "q")
    if with_kv:
        k = _make_int8_matmul(x, d_model, n_kv_out, rng, "k")
        v = _make_int8_matmul(x, d_model, n_kv_out, rng, "v")
        _ = ops.add(k, v)
    o = _make_int8_matmul(q, n_q_out, d_model, rng, "o")
    h = ops.add(x, o)
    gate = ops.gelu(_make_int8_matmul(h, d_model, d_ff, rng, "gate"), "tanh")
    up = _make_int8_matmul(h, d_model, d_ff, rng, "up")
    down = _make_int8_matmul(ops.multiply(gate, up), d_ff, d_model, rng, "down")
    out = ops.add(h, down)
    return ov.Model([out], [x], f"g4_layer_kv{int(with_kv)}_L{seq_len}")


def build_lm_head_model(seq_len: int, d_model: int = 1536, vocab: int = 50176, seed: int = 7) -> ov.Model:
    rng = np.random.default_rng(seed)
    x = ops.parameter([1, seq_len, d_model], np.float16, name="x")
    logits = _make_int8_matmul(x, d_model, vocab, rng, "lm_head")
    return ov.Model([logits], [x], f"lm_head_L{seq_len}")


def build_mtp_head_model(d_model: int = 1536, mid: int = 768, k_heads: int = 4, vocab: int = 50176, seed: int = 11) -> ov.Model:
    rng = np.random.default_rng(seed)
    x = ops.parameter([1, 1, d_model], np.float16, name="x")
    outs = []
    for k in range(k_heads):
        h1 = ops.gelu(_make_int8_matmul(x, d_model, mid, rng, f"mtp_{k}_1"), "tanh")
        h2 = ops.add(x, _make_int8_matmul(h1, mid, d_model, rng, f"mtp_{k}_2"))
        outs.append(h2)
    h_cat = ops.concat(outs, axis=1)  # [1, K, d_model]
    logits = _make_int8_matmul(h_cat, d_model, vocab, rng, "mtp_lm_head")
    return ov.Model([logits], [x], "parallel_mtp_k4")


def build_eagle_step_model(d_model: int = 1536, d_ff: int = 2048, vocab: int = 50176, seed: int = 19) -> ov.Model:
    rng = np.random.default_rng(seed)
    x_cat = ops.parameter([1, 1, d_model * 2], np.float16, name="x_cat")
    x = _make_int8_matmul(x_cat, d_model * 2, d_model, rng, "fc")
    q = _make_int8_matmul(x, d_model, d_model, rng, "q")
    o = _make_int8_matmul(q, d_model, d_model, rng, "o")
    h = ops.add(x, o)
    gate = ops.gelu(_make_int8_matmul(h, d_model, d_ff, rng, "gate"), "tanh")
    up = _make_int8_matmul(h, d_model, d_ff, rng, "up")
    down = _make_int8_matmul(ops.multiply(gate, up), d_ff, d_model, rng, "down")
    h_out = ops.add(h, down)
    logits = _make_int8_matmul(h_out, d_model, vocab, rng, "eagle_lm_head")
    return ov.Model([logits, h_out], [x_cat], "eagle_1layer_step")


def bench_model(core: ov.Core, model: ov.Model, device: str, inp_shape: Tuple[int, ...], warmup: int = 3, iters: int = 15) -> float:
    compiled = core.compile_model(model, device)
    req = compiled.create_infer_request()
    x = np.random.randn(*inp_shape).astype(np.float16)
    for _ in range(warmup):
        req.infer([x])
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        req.infer([x])
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times))


def run_for_device(core: ov.Core, device: str, acc_len_mtp: float, acc_len_eagle: float) -> Dict[str, Any]:
    res: Dict[str, Any] = {}
    for seq_len in (1, 5, 7):
        t_kv = bench_model(core, build_gemma4_layer_model(seq_len, with_kv=True), device, (1, seq_len, 1536))
        t_sh = bench_model(core, build_gemma4_layer_model(seq_len, with_kv=False), device, (1, seq_len, 1536))
        t_lm = bench_model(core, build_lm_head_model(seq_len), device, (1, seq_len, 1536))
        total_step_ms = 15.0 * t_kv + 20.0 * t_sh + t_lm
        res[f"verify_L{seq_len}"] = {
            "layer_kv_ms": round(t_kv, 3),
            "layer_shared_ms": round(t_sh, 3),
            "lm_head_ms": round(t_lm, 3),
            "total_step_ms": round(total_step_ms, 2),
        }

    t_mtp_draft = bench_model(core, build_mtp_head_model(), device, (1, 1, 1536))
    t_eagle_1 = bench_model(core, build_eagle_step_model(), device, (1, 1, 3072))

    ar_ms = res["verify_L1"]["total_step_ms"]
    ar_tok_s = 1000.0 / ar_ms

    # Projected throughput using PoC-F3 measured acceptance lengths (and target 2.5 / 3.0)
    mtp_step_ms = res["verify_L5"]["total_step_ms"] + t_mtp_draft
    eagle4_step_ms = res["verify_L5"]["total_step_ms"] + 4.0 * t_eagle_1
    eagle6_step_ms = res["verify_L7"]["total_step_ms"] + 6.0 * t_eagle_1

    res["draft"] = {
        "parallel_mtp_k4_ms": round(t_mtp_draft, 2),
        "eagle_1step_ms": round(t_eagle_1, 2),
        "eagle_k4_ms": round(4.0 * t_eagle_1, 2),
        "eagle_k6_ms": round(6.0 * t_eagle_1, 2),
    }
    res["throughput"] = {
        "baseline_ar_tok_s": round(ar_tok_s, 2),
        "mtp_k4_at_measured_acc": {
            "acc_len": acc_len_mtp,
            "step_ms": round(mtp_step_ms, 2),
            "tok_s": round(1000.0 * acc_len_mtp / mtp_step_ms, 2),
            "speedup": round((1000.0 * acc_len_mtp / mtp_step_ms) / ar_tok_s, 2),
        },
        "eagle_k4_at_measured_acc": {
            "acc_len": acc_len_eagle,
            "step_ms": round(eagle4_step_ms, 2),
            "tok_s": round(1000.0 * acc_len_eagle / eagle4_step_ms, 2),
            "speedup": round((1000.0 * acc_len_eagle / eagle4_step_ms) / ar_tok_s, 2),
        },
        "eagle_k4_if_acc_2_5": {
            "acc_len": 2.5,
            "tok_s": round(1000.0 * 2.5 / eagle4_step_ms, 2),
            "speedup": round((1000.0 * 2.5 / eagle4_step_ms) / ar_tok_s, 2),
        },
        "mtp_k4_if_acc_2_5": {
            "acc_len": 2.5,
            "tok_s": round(1000.0 * 2.5 / mtp_step_ms, 2),
            "speedup": round((1000.0 * 2.5 / mtp_step_ms) / ar_tok_s, 2),
        },
        "eagle_k6_at_measured_acc": {
            "acc_len": acc_len_eagle,
            "step_ms": round(eagle6_step_ms, 2),
            "tok_s": round(1000.0 * acc_len_eagle / eagle6_step_ms, 2),
            "speedup": round((1000.0 * acc_len_eagle / eagle6_step_ms) / ar_tok_s, 2),
        },
    }
    return res


def main() -> None:
    core = ov.Core()
    devs = [d for d in ("GPU", "CPU") if d in core.available_devices]
    print(f"[OpenVINO {ov.__version__}] Devices: {devs}", flush=True)

    # Read PoC-F3 measured acceptance lengths if present
    poc3_path = Path(__file__).resolve().parent / "output" / "exp_plan_f_poc3_results.json"
    acc_mtp, acc_eagle = 1.424, 1.524
    if poc3_path.exists():
        d = json.loads(poc3_path.read_text(encoding="utf-8"))
        acc_mtp = float(d["exp_3_3_speed_bench"]["parallel_mtp_k4"]["mean_accepted_len"])
        acc_eagle = float(d["exp_3_3_speed_bench"]["eagle_1layer_k4"]["mean_accepted_len"])

    out: Dict[str, Any] = {
        "openvino_version": ov.__version__,
        "measured_acc_len": {"parallel_mtp_k4": acc_mtp, "eagle_1layer_k4": acc_eagle},
        "devices": {},
    }
    for dev in devs:
        print(f"  [Bench] Device={dev}...", flush=True)
        try:
            r = run_for_device(core, dev, acc_mtp, acc_eagle)
            out["devices"][dev] = r
            print(f"    L1={r['verify_L1']['total_step_ms']}ms | L5={r['verify_L5']['total_step_ms']}ms | L7={r['verify_L7']['total_step_ms']}ms | draft_mtp={r['draft']['parallel_mtp_k4_ms']}ms | draft_eagle4={r['draft']['eagle_k4_ms']}ms", flush=True)
            print(f"    AR={r['throughput']['baseline_ar_tok_s']} tok/s | MTP(meas)={r['throughput']['mtp_k4_at_measured_acc']['tok_s']} ({r['throughput']['mtp_k4_at_measured_acc']['speedup']}x) | EAGLE4(meas)={r['throughput']['eagle_k4_at_measured_acc']['tok_s']} ({r['throughput']['eagle_k4_at_measured_acc']['speedup']}x) | MTP(2.5)={r['throughput']['mtp_k4_if_acc_2_5']['speedup']}x", flush=True)
        except Exception as e:
            out["devices"][dev] = {"error": str(e)}
            print(f"    [WARN] Device={dev} failed: {e}", flush=True)

    out_path = Path(__file__).resolve().parent / "output" / "bench_plan_f_openvino.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
