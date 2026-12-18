"""Evaluate Plan E v2.5 (step_48000 deploy_fp16) on the 36-case Assistant Instruction-KB Suite."""
from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

CUR_DIR = Path(__file__).resolve().parent
V2_5_DIR = CUR_DIR / "kaggle_v2_5"
for p in (V2_5_DIR, CUR_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from train_plan_e_v2_5 import (  # noqa: E402
    BLOCK_SIZE,
    MAX_MEM_LEN,
    MAX_SEQ_LEN,
    NO_CONTEXT_TEXT,
    PlanEModel,
    _generate_single_block,
    build_word_boundary_lookup,
)
from eval_plan_e_v1_step36k import (  # noqa: E402
    build_assistant_kb_suite,
    extract_json_valid,
    is_abstention_text as _is_abstention_v1,
)

V2_5_EXTRA_ABSTAIN_MARKERS = (
    "отсутствуют данные",
    "отсутствует в базе",
    "нет данных по этому запросу",
    "do not contain information",
    "not available in memory",
    "nejsou k tomuto dotazu",
    "nejsou žádné údaje",
    "není v poskytnutých",
)


def is_abstention_v2_5(text: str) -> bool:
    if _is_abstention_v1(text):
        return True
    low = text.strip().lower()
    return any(m in low for m in V2_5_EXTRA_ABSTAIN_MARKERS)


def load_v2_5_deploy_model(
    deploy_ckpt_path: Path,
    tokenizer_zip_path: Path,
    device: torch.device,
) -> Tuple[PlanEModel, PreTrainedTokenizerFast, List[bool], tempfile.TemporaryDirectory]:
    dep = torch.load(str(deploy_ckpt_path), map_location="cpu", weights_only=False)
    cfg = Qwen3Config.from_dict(dep["config_dict"])
    base_lm = Qwen3ForCausalLM(cfg)
    split_l = int(dep["split_layer"])

    target_dtype = torch.float16 if device.type == "cuda" else torch.float32
    sd = {k: v.to(dtype=target_dtype) for k, v in dep["base_state_fp16"].items()}

    for idx in range(split_l, len(base_lm.model.layers)):
        k_gate = f"model.layers.{idx}.mlp.gate_proj.weight"
        d_ff, d_in = sd[k_gate].shape
        mlp = base_lm.model.layers[idx].mlp
        mlp.intermediate_size = d_ff
        mlp.gate_proj = nn.Linear(d_in, d_ff, bias=False)
        mlp.up_proj = nn.Linear(d_in, d_ff, bias=False)
        mlp.down_proj = nn.Linear(d_ff, d_in, bias=False)

    if "lm_head.weight" not in sd and "model.embed_tokens.weight" in sd:
        sd["lm_head.weight"] = sd["model.embed_tokens.weight"]

    missing, unexpected = base_lm.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"State dict mismatch: missing={missing}, unexpected={unexpected}")

    model = PlanEModel(base_lm, split_layer=split_l).to(device=device, dtype=target_dtype).eval()
    for hname, hsd in dep["heads_state_fp32"].items():
        getattr(model, hname).load_state_dict({k: v.to(device=device, dtype=torch.float32) for k, v in hsd.items()})

    tmp_dir = tempfile.TemporaryDirectory()
    with zipfile.ZipFile(str(tokenizer_zip_path)) as zf:
        zf.extractall(tmp_dir.name)
    tok = PreTrainedTokenizerFast(tokenizer_file=os.path.join(tmp_dir.name, "tokenizer.json"))
    tok.pad_token = "<|endoftext|>"
    tok.eos_token = "<|im_end|>"
    if tok.pad_token_id is None:
        tok.pad_token_id = 0

    is_word_start, _, _ = build_word_boundary_lookup(tok, int(model.config.vocab_size))
    return model, tok, is_word_start, tmp_dir


@torch.no_grad()
def generate_v2_5_answer(
    model: PlanEModel,
    tok: PreTrainedTokenizerFast,
    prompt: str,
    docs: Sequence[str],
    device: torch.device,
    max_len: int,
    is_word_start: Sequence[bool],
    steps: int = 24,
    polish_steps: int = 4,
) -> Tuple[str, float, List[Dict[str, Any]]]:
    t0 = time.perf_counter()
    pad_id = int(getattr(tok, "pad_token_id", 0) or 0)
    prefix_ids = tok.encode(f"User: {prompt}\nAssistant:", add_special_tokens=False) or [pad_id]
    mem_txt = "\n".join(docs) if docs else NO_CONTEXT_TEXT
    mem_ids = tok.encode(mem_txt, add_special_tokens=False)[:MAX_MEM_LEN]
    clm_kv, clm_mask = model.encode_clm_kv([mem_ids], pad_id=pad_id, device=device)

    max_blocks = max(1, min(6, math.ceil(max_len / BLOCK_SIZE)))
    max_pref = MAX_SEQ_LEN - BLOCK_SIZE - 8
    cur_prefix = list(prefix_ids)
    all_tokens: List[int] = []
    blocks_meta: List[Dict[str, Any]] = []

    for bi in range(max_blocks):
        blk_tokens, p_eos = _generate_single_block(
            model,
            tok,
            cur_prefix[-max_pref:],
            clm_kv,
            clm_mask,
            device,
            steps=steps,
            polish_steps=polish_steps,
            max_len=BLOCK_SIZE,
            is_word_start=is_word_start,
        )
        blocks_meta.append({
            "block": bi,
            "n_tokens": len(blk_tokens),
            "p_eos": round(float(p_eos), 4),
        })
        if not blk_tokens:
            break
        all_tokens.extend(blk_tokens)
        cur_prefix = (cur_prefix + blk_tokens)[-max_pref:]
        if p_eos >= 0.50 or len(blk_tokens) < max(BLOCK_SIZE // 2, 12):
            break

    dt_ms = (time.perf_counter() - t0) * 1000.0
    text = tok.decode(all_tokens, skip_special_tokens=True).strip()
    return text, dt_ms, blocks_meta


def summarize_results(results: List[Dict[str, Any]], total_cases: int, status: str) -> Dict[str, Any]:
    by_cat: Dict[str, List[Dict[str, Any]]] = {}
    for rec in results:
        by_cat.setdefault(rec["category"], []).append(rec)

    cat_summary: Dict[str, Any] = {}
    for cat, items in by_cat.items():
        n = len(items)
        cat_summary[cat] = {
            "n": n,
            "pass_rate": round(sum(1 for x in items if x["passed"]) / n, 4),
            "fact_recall": round(sum(x["fact_recall"] for x in items) / n, 4),
            "forbidden_rate": round(sum(1 for x in items if x["forbidden_hit"]) / n, 4),
            "mean_ms": round(sum(x["ms"] for x in items) / n, 1),
        }

    done = len(results)
    overall_pass = (sum(1 for x in results if x["passed"]) / done) if done else 0.0
    overall_recall = (sum(x["fact_recall"] for x in results) / done) if done else 0.0
    return {
        "experiment": "Plan E v2.5 (step_48000 deploy_fp16) — Assistant Instruction-KB Suite (36 cases)",
        "status": status,
        "completed": done,
        "total": total_cases,
        "overall_pass_rate": round(overall_pass, 4),
        "overall_fact_recall": round(overall_recall, 4),
        "baseline_step36k": {"overall_pass_rate": 0.0833, "overall_fact_recall": 0.2694, "passed": 3, "total": 36},
        "baseline_step42k_v2": {"overall_pass_rate": 0.2778, "overall_fact_recall": 0.5718, "passed": 10, "total": 36},
        "per_category": cat_summary,
        "cases": results,
    }


def write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(6)

    ckpt_dir = CUR_DIR / "checkpoints"
    deploy_ckpt = ckpt_dir / "planE_v2_5_checkpoints_plan_e_v2_5_deploy_fp16.pt"
    tok_zip = ckpt_dir / "planE_v2_5_checkpoints_tokenizer_v2_5.zip"
    out_json = CUR_DIR / "output" / "eval_plan_e_v2_5_step48k_kb36.json"

    t_load = time.perf_counter()
    model, tok, is_word_start, tmp_dir = load_v2_5_deploy_model(deploy_ckpt, tok_zip, device)
    print(f"[Loaded] v2.5 deploy_fp16 + tokenizer_v2_5 on {device} in {time.perf_counter() - t_load:.1f}s", flush=True)

    try:
        cases = build_assistant_kb_suite()
        total = len(cases)
        results: List[Dict[str, Any]] = []
        write_json_atomic(out_json, summarize_results(results, total, status="running"))

        for idx, c in enumerate(cases, start=1):
            max_len = int(c.get("max_len", 80))
            pred, dt_ms, blocks_meta = generate_v2_5_answer(
                model,
                tok,
                c["prompt"],
                c["docs"],
                device,
                max_len=max_len,
                is_word_start=is_word_start,
                steps=24,
                polish_steps=4,
            )
            low = pred.lower()
            abstained = is_abstention_v2_5(pred)
            forbidden_hit = [bad for bad in c["must_not_contain"] if bad.lower() in low]
            all_hits = [req for req in c["must_contain_all"] if req.lower() in low]
            any_hit = (not c["must_contain_any"]) or any(req.lower() in low for req in c["must_contain_any"])
            json_ok = extract_json_valid(pred) if c.get("expect_json") else None

            if c["expect_abstain"]:
                passed = abstained and (len(forbidden_hit) == 0)
                fact_recall = 1.0 if passed else 0.0
            else:
                all_ok = len(all_hits) == len(c["must_contain_all"])
                passed = (not abstained) and all_ok and any_hit and (len(forbidden_hit) == 0)
                if c.get("expect_json"):
                    passed = passed and bool(json_ok)
                denom = max(len(c["must_contain_all"]) + (1 if c["must_contain_any"] else 0), 1)
                fact_recall = (len(all_hits) + (1 if (c["must_contain_any"] and any_hit) else 0)) / float(denom)

            rec = {
                "id": c["id"],
                "category": c["category"],
                "lang": c["lang"],
                "prompt": c["prompt"],
                "pred": pred,
                "passed": bool(passed),
                "fact_recall": round(fact_recall, 4),
                "abstained": bool(abstained),
                "forbidden_hit": forbidden_hit,
                "json_valid": json_ok,
                "ms": round(dt_ms, 1),
                "blocks": blocks_meta,
            }
            results.append(rec)
            write_json_atomic(out_json, summarize_results(results, total, status="running"))

            mark = "PASS" if passed else "FAIL"
            print(
                f"[{idx:2d}/{total}] {mark} | {c['category']:22s} | {c['id']:22s} | "
                f"{dt_ms/1000:.1f}s | blks={len(blocks_meta)} | {pred[:110]}",
                flush=True,
            )

        final_summary = summarize_results(results, total, status="done")
        write_json_atomic(out_json, final_summary)

        n_pass = sum(1 for x in results if x["passed"])
        print("\n=== SUMMARY (Plan E v2.5 step_48000 vs v2 step_42000 vs v1 step_36000) ===", flush=True)
        print(
            f"Overall: {n_pass}/{total} ({final_summary['overall_pass_rate']*100:.1f}%) "
            f"| fact_recall={final_summary['overall_fact_recall']*100:.1f}% "
            f"(vs v2: 10/36 = 27.8%, recall=57.2% | vs v1: 3/36 = 8.3%, recall=26.9%)",
            flush=True,
        )
        for cat, s in final_summary["per_category"].items():
            print(
                f"  {cat:24s}: pass={s['pass_rate']*100:5.1f}% (n={s['n']}) "
                f"| recall={s['fact_recall']*100:5.1f}% | forb={s['forbidden_rate']*100:4.1f}% | {s['mean_ms']/1000:.1f}s",
                flush=True,
            )
    finally:
        tmp_dir.cleanup()


if __name__ == "__main__":
    main()
