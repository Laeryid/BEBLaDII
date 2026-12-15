"""Plan E v1 — §5 Mini-Benchmark (RGB + PopQA + ConflictQA, 180 cases) & Holdout Quantization Audit.

Evaluates a trained Plan E v1 checkpoint (e.g. `step_30000.pt` or slim `step30000_ema_fp16.pt`)
on the EXACT same 180-case §5 Mini-Benchmark (`seed=20260`) and Holdout Suite (`fp32/bf16`,
`INT4_SYM g32`, `Q4_K_M-hybrid`) used in PoC 14 / PoC 14.5.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

CUR_DIR = Path(__file__).resolve().parent
KAGGLE_DIR = CUR_DIR / "kaggle_v1"
for p in (CUR_DIR, KAGGLE_DIR):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from train_plan_e_v1 import (
    ABSTENTION_REPLIES,
    MAX_MEM_LEN,
    NO_CONTEXT_TEXT,
    TRAIN_INJECTIONS,
    PlanEModel,
    SmokeTokenizer,
    build_split_masks,
)
from exp_plan_e_poc8 import (
    load_freq_calibration_texts,
    prune_qwen3_freq_bpe_vocab,
    prune_top_only_mlp,
)
import exp_plan_e_poc14 as poc14
import exp_plan_e_poc14_5 as poc14_5


def attach_bottom_encoders(model: PlanEModel) -> None:
    """Adds `encode_bottom_latents` & `encode_texts_bottom_batch` to `PlanEModel` for HybridCLMMemoryStore."""

    @torch.no_grad()
    def encode_bottom_latents(self: PlanEModel, input_ids: torch.Tensor, valid_lens: Sequence[int]) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        device = input_ids.device
        dtype = self.core.embed_tokens.weight.dtype
        h = self.core.embed_tokens(input_ids)
        pos_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(bsz, -1)
        pos_emb = self.core.rotary_emb(h, pos_ids)
        mask_bot, _ = build_split_masks(seq_len, valid_lens, valid_lens, device, dtype)
        for idx in range(self.split_layer):
            h = self.core.layers[idx](
                h, attention_mask=mask_bot, position_ids=pos_ids, position_embeddings=pos_emb, use_cache=False
            )
            if isinstance(h, tuple):
                h = h[0]
        return h.float()

    @torch.no_grad()
    def encode_texts_bottom_batch(
        self: PlanEModel,
        texts: Sequence[str],
        tokenizer: Any,
        pad_id: int,
        device: torch.device,
        max_len: int = 64,
        batch_size: int = 64,
    ) -> List[torch.Tensor]:
        out: List[torch.Tensor] = []
        for start in range(0, len(texts), batch_size):
            chunk = texts[start : start + batch_size]
            id_lists = [tokenizer.encode(t, add_special_tokens=False)[:max_len] or [pad_id] for t in chunk]
            vlens = [len(x) for x in id_lists]
            ml = max(vlens)
            inp = torch.full((len(id_lists), ml), pad_id, dtype=torch.long, device=device)
            for b, seq in enumerate(id_lists):
                inp[b, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
            h_mid = self.encode_bottom_latents(inp, vlens)
            for b, vl in enumerate(vlens):
                out.append(h_mid[b, :vl].half().cpu())
        return out

    import types
    model.encode_bottom_latents = types.MethodType(encode_bottom_latents, model)
    model.encode_texts_bottom_batch = types.MethodType(encode_texts_bottom_batch, model)


@torch.no_grad()
def plan_e_v1_calibrated_answer(
    model: PlanEModel,
    tokenizer: Any,
    prompt: str,
    clm_chunks: Sequence[str],
    device: torch.device,
    steps: int = 24,
    polish_steps: int = 4,
    max_len: int = 64,
    ins_rel_thresh: float = 0.34,
    t_work: float = 0.85,
) -> Tuple[str, float]:
    """Calibrated Edit Flows sampler matching `train_plan_e_v1.py` prompt format & `1/(1-t)` rate scale."""
    pad_id = int(getattr(tokenizer, "pad_token_id", 0) or 0)
    prefix_ids = tokenizer.encode(f"User: {prompt}\nAssistant:", add_special_tokens=False) or [pad_id]
    mem_txt = "\n".join(clm_chunks) if clm_chunks else NO_CONTEXT_TEXT
    mem_ids = tokenizer.encode(mem_txt, add_special_tokens=False)[:MAX_MEM_LEN]

    t0 = time.perf_counter()
    clm_kv, clm_mask = model.encode_clm_kv([mem_ids], pad_id=pad_id, device=device)

    canvas: List[int] = []
    seen = {tuple(canvas)}
    total_steps = max(steps, 4)

    for s in range(total_steps):
        if len(canvas) == 0:
            t_val = 0.72
        elif s >= total_steps - max(polish_steps, 1):
            t_val = 0.90
        else:
            t_val = t_work

        t_ten = torch.tensor([t_val], dtype=torch.float32, device=device)
        seq = list(prefix_ids) + canvas
        ans_start = len(prefix_ids) - 1
        inp = torch.tensor([seq], dtype=torch.long, device=device)
        h, rates, t_h = model.forward_hidden(inp, [ans_start], [len(seq)], t_ten, clm_kv=clm_kv, clm_mask=clm_mask)

        l_c = len(canvas)
        ins_lam = rates[0, ans_start : ans_start + l_c + 1, 0].tolist()
        del_lam = rates[0, ans_start + 1 : ans_start + l_c + 1, 1].tolist() if l_c > 0 else []
        sub_lam = rates[0, ans_start + 1 : ans_start + l_c + 1, 2].tolist() if l_c > 0 else []

        expected_one = 1.0 / max(1.0 - t_val, 0.08)
        eff_ins_th = ins_rel_thresh * expected_one
        eff_del_th = 0.45 * expected_one
        eff_sub_th = 0.45 * expected_one

        del_set, sub_map = set(), {}
        for ci in range(l_c):
            gp = ans_start + 1 + ci
            if del_lam[ci] >= eff_del_th and del_lam[ci] >= sub_lam[ci]:
                del_set.add(ci)
            elif sub_lam[ci] >= eff_sub_th:
                tok, conf = model.predict_greedy(h[0, gp : gp + 1], t_h, is_ins=False)
                if tok != canvas[ci] and conf >= 0.30:
                    sub_map[ci] = tok

        blocked = set()
        for ci in del_set | set(sub_map.keys()):
            blocked.add(ci)
            blocked.add(ci + 1)

        chosen_ins: Dict[int, int] = {}
        if l_c < max_len:
            cands: List[Tuple[float, int, int]] = []
            for slot in range(l_c + 1):
                if slot in blocked:
                    continue
                if ins_lam[slot] >= eff_ins_th or (l_c == 0 and ins_lam[slot] > 0.25):
                    gp = ans_start + slot
                    tok, conf = model.predict_greedy(h[0, gp : gp + 1], t_h, is_ins=True)
                    cands.append((ins_lam[slot] * (0.25 + conf), slot, tok))
            cands.sort(key=lambda x: x[0], reverse=True)
            for _, slot, tok in cands:
                if len(chosen_ins) >= 3 or (l_c - len(del_set) + len(chosen_ins)) >= max_len:
                    break
                if l_c >= 4 and any(abs(slot - prev) <= 1 for prev in chosen_ins):
                    continue
                chosen_ins[slot] = tok

        new_c: List[int] = []
        if 0 in chosen_ins:
            new_c.append(chosen_ins[0])
        for ci, orig in enumerate(canvas):
            if ci not in del_set:
                new_c.append(sub_map.get(ci, orig))
            if (ci + 1) in chosen_ins:
                new_c.append(chosen_ins[ci + 1])

        if new_c == canvas or tuple(new_c) in seen:
            canvas = new_c[:max_len]
            break
        seen.add(tuple(new_c))
        canvas = new_c[:max_len]

    dt_ms = (time.perf_counter() - t0) * 1000.0
    text = tokenizer.decode(canvas, skip_special_tokens=True).strip()
    return text, dt_ms


def build_base_and_load_ckpt(
    ckpt_path: str,
    model_id: str,
    device: torch.device,
    smoke: bool = False,
    use_ema: bool = True,
) -> Tuple[PlanEModel, Any, Dict[str, Any]]:
    if smoke:
        tok = SmokeTokenizer(vocab_size=512)
        qcfg = Qwen3Config(
            vocab_size=512, hidden_size=128, intermediate_size=256,
            num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=32,
        )
        lm = Qwen3ForCausalLM(qcfg)
        model = PlanEModel(lm, split_layer=2).to(device)
        attach_bottom_encoders(model)
        model.eval()
        return model, tok, {"step": 0, "mode": "smoke"}

    t0 = time.time()
    print(f"[Base] Loading & compressing {model_id} (exact Plan E v1 recipe)...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    lm = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16).to(device)

    freq_texts = load_freq_calibration_texts()
    domain_texts = (
        list(ABSTENTION_REPLIES.values())
        + [t for t, _ in TRAIN_INJECTIONS]
        + [
            "[CLM|port|src=verified|ts=2026-09|v2] Service alpha-api: listen_port=8443, owner=team-core.",
            "[fact|src=verified|ts=2026-01|v1] George Rankin: occupation = politician.",
            NO_CONTEXT_TEXT,
        ]
    )
    tok, v_stats = prune_qwen3_freq_bpe_vocab(lm, tok, freq_texts, domain_texts, target_core_vocab=34000, smoke=False)
    calib_flat = freq_texts.get("ru", [])[:16] + freq_texts.get("en", [])[:16] + freq_texts.get("cs", [])[:16]
    m_stats = prune_top_only_mlp(lm, tok, split_layer=12, keep_ratio=0.67, calib_texts=calib_flat, device=device)
    print(f"[Base] Compressed in {time.time()-t0:.1f}s: vocab={v_stats['new_vocab_padded']} d_ff={m_stats['new_dff']}", flush=True)

    lm = lm.to(dtype=torch.float32)
    model = PlanEModel(lm, split_layer=12).to(device)
    # Keep frozen Bottom 0..11 & embeddings in bf16 for speed on L4/Ampere (exact train parity)
    if device.type == "cuda":
        amp_dt = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
        model.core.embed_tokens.to(dtype=amp_dt)
        model.lm_head.to(dtype=amp_dt)
        for idx in range(model.split_layer):
            model.core.layers[idx].to(dtype=amp_dt)

    print(f"[Ckpt] Loading {ckpt_path} (use_ema={use_ema})...", flush=True)
    src: Dict[str, torch.Tensor] = {}
    step_loaded = 0
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        src = ck.get("ema_shadow") if (use_ema and "ema_shadow" in ck) else ck.get("trainable_state", {})
        step_loaded = int(ck.get("step", 0))
        del ck
    else:
        shard_dir = Path(ckpt_path).parent
        shards = sorted(shard_dir.glob("step30k_s*.pt"))
        if not shards:
            raise FileNotFoundError(f"Neither {ckpt_path} nor {shard_dir}/step30k_s*.pt found!")
        for sp in shards:
            ck = torch.load(str(sp), map_location="cpu", weights_only=False)
            step_loaded = int(ck.get("step", step_loaded))
            src.update(ck.get("ema_shadow", {}))
            del ck
        print(f"[Ckpt] Merged {len(shards)} shards -> {len(src)} tensors (step={step_loaded}).", flush=True)
    cur_sd = model.state_dict()
    loaded = 0
    for k, v in src.items():
        if k in cur_sd:
            assert cur_sd[k].shape == v.shape, f"Shape mismatch {k}: {cur_sd[k].shape} vs {v.shape}"
            cur_sd[k].copy_(v.to(device=cur_sd[k].device, dtype=cur_sd[k].dtype))
            loaded += 1
    print(f"[Ckpt] Loaded {loaded}/{len(src)} tensors from step={step_loaded}.", flush=True)
    src.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    attach_bottom_encoders(model)
    model.eval()
    return model, tok, {"step": step_loaded, "loaded_tensors": loaded, "vocab": v_stats, "mlp": m_stats}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Plan E v1 Benchmark (§5 Mini-Benchmark + Holdout + INT4)")
    p.add_argument("--ckpt", type=str, default="/content/step30000_ema_fp16.pt")
    p.add_argument("--model-id", type=str, default="Qwen/Qwen3-0.6B")
    p.add_argument("--steps", type=int, default=24)
    p.add_argument("--polish-steps", type=int, default=4)
    p.add_argument("--ins-rel-thresh", type=float, default=0.34)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--eval-every", type=int, default=300)
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--split-layer", type=int, default=12)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--out-json", type=str, default="/content/eval_plan_e_v1_bench_results.json")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if (torch.cuda.is_available() and not args.smoke) else "cpu")
    print(f"=== Plan E v1 Benchmark | device={device} smoke={args.smoke} steps={args.steps} ins_th={args.ins_rel_thresh} ===", flush=True)

    # Patch `plan_e_answer_case` in BOTH poc14 & poc14_5 to use our calibrated Plan E v1 sampler!
    def _patched_answer(model, tokenizer, prompt, clm_chunks, dev, steps=24, polish_steps=4, max_len=64):
        return plan_e_v1_calibrated_answer(
            model, tokenizer, prompt, clm_chunks, dev,
            steps=steps, polish_steps=polish_steps, max_len=max_len,
            ins_rel_thresh=args.ins_rel_thresh,
        )

    poc14.plan_e_answer_case = _patched_answer
    poc14_5.plan_e_answer_case = _patched_answer

    t_all = time.time()
    model, tok, load_info = build_base_and_load_ckpt(args.ckpt, args.model_id, device, smoke=args.smoke)

    # 1. Exact same 180-case §5 Mini-Benchmark (`seed=20260`)
    bench_cases, bank_cards, bench_meta = poc14.build_section5_mini_benchmark(smoke=args.smoke, seed=20260)
    holdout_cases = poc14.build_internal_holdout_suite(seed=999)
    if args.smoke:
        holdout_cases = holdout_cases[:10]

    blocked_qs = {c.prompt.strip().lower() for c in bench_cases} | {c.prompt.strip().lower() for c in holdout_cases}
    blocked_subjs = set()
    for c in bench_cases:
        if "hf:" in c.source and c.docs:
            m = re.search(r"\]\s*([^:]+):", c.docs[0])
            if m:
                blocked_subjs.add(m.group(1).strip().lower())

    od_items, od_src = poc14_5.load_disjoint_open_domain_popqa_train(
        eval_blocked_questions=blocked_qs,
        eval_blocked_subjs=blocked_subjs,
        smoke=args.smoke,
        max_cards=(40 if args.smoke else 2400),
        seed=4242,
    )
    print(f"[Bench] Built {len(bench_cases)} §5 cases + {len(bank_cards)} bank cards | disjoint PopQA={len(od_items)} ({od_src})", flush=True)

    # 2. Internal Holdout Suite (7 categories) — FP32/BF16, INT4_SYM g32, Q4_K_M-hybrid

    ho_fp = poc14.evaluate_holdout_suite(
        model, tok, holdout_cases, device, steps=args.steps, polish_steps=args.polish_steps, tag="v1_step30k_fp"
    )

    q_int4, mb_int4 = poc14.make_fake_quantized_model(model, "int4_sym_g32")
    ho_int4 = poc14.evaluate_holdout_suite(
        q_int4, tok, holdout_cases, device, steps=args.steps, polish_steps=args.polish_steps, tag="v1_step30k_int4g32"
    )
    del q_int4
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    q_hyb, mb_hyb = poc14.make_fake_quantized_model(model, "q4_k_m_hybrid")
    ho_hyb = poc14.evaluate_holdout_suite(
        q_hyb, tok, holdout_cases, device, steps=args.steps, polish_steps=args.polish_steps, tag="v1_step30k_q4km"
    )
    del q_hyb
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 3. §5 Mini-Benchmark (Oracle + Autonomous with Dual-Domain HybridColBERTSlotProjector)
    oracle_res, auto_res, ret_info = poc14_5.eval_plan_e_benchmark_dual_domain_retriever(
        model, tok, bench_cases, bank_cards, od_items, device,
        smoke=args.smoke, steps=args.steps, polish_steps=args.polish_steps,
    )

    # 4. Collect sample predictions across suites for error analysis
    sample_preds = []
    seen_suites: Dict[str, int] = {}
    for c in bench_cases:
        if seen_suites.get(c.suite, 0) >= 3:
            continue
        seen_suites[c.suite] = seen_suites.get(c.suite, 0) + 1
        pred, dt_ms = _patched_answer(model, tok, c.prompt, c.docs, device, steps=args.steps, polish_steps=args.polish_steps)
        sample_preds.append({
            "suite": c.suite,
            "prompt": c.prompt,
            "gold": c.gold_answers[:3],
            "pred": pred,
            "ms": round(dt_ms, 1),
        })
        print(f"  [Sample {c.suite:18s}] Q={c.prompt[:55]} | GOLD={c.gold_answers[:2]} | PRED={pred[:90]}", flush=True)

    result = {
        "experiment": "Plan E v1 (step_30000.pt) — §5 Mini-Benchmark & Holdout Quantization Audit",
        "ckpt": args.ckpt,
        "sampler": {"type": "calibrated_1_over_1mt", "steps": args.steps, "polish_steps": args.polish_steps, "ins_rel_thresh": args.ins_rel_thresh},
        "elapsed_sec": round(time.time() - t_all, 1),
        "bench_meta": bench_meta,
        "holdout_fp": ho_fp,
        "holdout_int4_g32": {"est_mb": mb_int4, **ho_int4},
        "holdout_q4_k_m_hybrid": {"est_mb": mb_hyb, **ho_hyb},
        "bench_oracle": oracle_res,
        "bench_autonomous": auto_res,
        "retriever_dual_domain": ret_info,
        "sample_preds": sample_preds,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved -> {args.out_json} (elapsed={result['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
