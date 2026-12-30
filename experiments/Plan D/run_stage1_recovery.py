"""Plan D Variant B — Stage 1 Recovery / Cooldown Runner (from step_104000.pt).

Fixes two specific Stage 1 regressions without losing EN/RU/JS/Core gains:
  1. Disables `sync_cluster_centroids_ema` (`ema_centroid_every=0`), which distorted
     `C_weight` at low LR and hurt tail-heavy CZ (`61.4%` tail tokens).
  2. Rebalances the code & language mix to restore Python (catastrophically forgotten
     during `cs_extra` shards 6..10) and CZ while maintaining EN, RU, JS, and C++.

Saves a portable fp16 Stage 1 checkpoint (`best_recovery.pt` + `final_recovery.pt`)
fully compatible with Stage 2 (`format_version=1`, identical `config_hash`).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from storage.components.plan_d import (  # noqa: E402
    PRESET_CONFIGS,
    PlanDVariantBModel,
    VariantBConfig,
    compute_config_hash,
    load_partition,
    load_portable_checkpoint,
    save_portable_checkpoint,
)


# Reference short probes matching our local diagnostic table (26k / 56k / 82k / 104k / 115k)
SHORT_PROBES: Dict[str, str] = {
    "PY": (
        "def merge_sort(arr):\n"
        "    if len(arr) <= 1:\n"
        "        return arr\n"
        "    mid = len(arr) // 2\n"
        "    left = merge_sort(arr[:mid])\n"
        "    right = merge_sort(arr[mid:])\n"
        "    result = []\n"
        "    i = j = 0\n"
        "    while i < len(left) and j < len(right):\n"
        "        if left[i] < right[j]:\n"
        "            result.append(left[i]); i += 1\n"
        "        else:\n"
        "            result.append(right[j]); j += 1\n"
        "    return result + left[i:] + right[j:]\n"
    ),
    "JS": (
        "function mergeSort(arr) {\n"
        "  if (arr.length <= 1) return arr;\n"
        "  const mid = Math.floor(arr.length / 2);\n"
        "  const left = mergeSort(arr.slice(0, mid));\n"
        "  const right = mergeSort(arr.slice(mid));\n"
        "  const result = [];\n"
        "  let i = 0, j = 0;\n"
        "  while (i < left.length && j < right.length) {\n"
        "    if (left[i] < right[j]) result.push(left[i++]);\n"
        "    else result.push(right[j++]);\n"
        "  }\n"
        "  return result.concat(left.slice(i), right.slice(j));\n"
        "}\n"
    ),
    "CPP": (
        "#include <vector>\n"
        "int binary_search(const std::vector<int>& arr, int target) {\n"
        "    int left = 0, right = static_cast<int>(arr.size()) - 1;\n"
        "    while (left <= right) {\n"
        "        int mid = left + (right - left) / 2;\n"
        "        if (arr[mid] == target) return mid;\n"
        "        if (arr[mid] < target) left = mid + 1;\n"
        "        else right = mid - 1;\n"
        "    }\n"
        "    return -1;\n"
        "}\n"
    ),
    "CZ": (
        "Hlavní město České republiky je Praha, která leží ve středních Čechách na řece Vltavě. "
        "Praha je politickým, kulturním a hospodářským centrem země s bohatou historií sahající až do devátého století. "
        "V centru města se nachází Pražský hrad, Karlův most a Staroměstské náměstí s orlojem. "
        "Každý rok město navštíví miliony turistů z celého světa."
    ),
}

GEN_PROMPTS: List[Tuple[str, str]] = [
    ("EN", "The history of artificial intelligence began in"),
    ("CS_py", "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n"),
    ("CS_js", "function binarySearch(arr, target) {\n    let left = 0;\n"),
    ("CZ", "Hlavní město České republiky je Praha, která"),
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Plan D Variant B — Stage 1 Recovery")
    p.add_argument("--ckpt", type=str, required=True, help="Starting Stage 1 checkpoint (e.g. step_104000.pt)")
    p.add_argument("--stage0-dir", type=str, required=True)
    p.add_argument("--tokenizer", type=str, required=True)
    p.add_argument("--data-cache-dir", type=str, default="/content/recovery_data")
    p.add_argument("--out-dir", type=str, default="/content/recovery_out")
    p.add_argument("--steps", type=int, default=2500)
    p.add_argument("--warmup-steps", type=int, default=200)
    p.add_argument("--lr", type=float, default=6e-5)
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--micro-batch", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=16, help="4 * 16 * 512 = 32,768 tok/step")
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--val-tokens", type=int, default=200_000)
    p.add_argument("--seed", type=int, default=104)
    p.add_argument("--precision", choices=["auto", "fp16", "bf16", "fp32"], default="auto")
    return p.parse_args()


def _roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = y_true.astype(np.int64)
    pos = y_true == 1
    n_pos = int(pos.sum())
    n_neg = int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1, dtype=np.float64)
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _collect_stream_tokens(
    tok: Tokenizer,
    sources: List[Tuple[str, Optional[str], str, Tuple[str, ...], int]],
    label: str,
    eos_id: int = 2,
) -> np.ndarray:
    """Fast batched streaming tokenization from Hugging Face datasets."""
    from datasets import load_dataset

    t0 = time.perf_counter()
    all_chunks: List[np.ndarray] = []
    total_all = 0

    for repo, cfg, split, cols, target_tok in sources:
        if target_tok <= 0:
            continue
        collected = 0
        try:
            print(f"[data:{label}] streaming {repo} ({cfg}/{split}) target={target_tok:,}...", flush=True)
            ds = load_dataset(repo, cfg, split=split, streaming=True) if cfg else load_dataset(repo, split=split, streaming=True)
            it = iter(ds)
            buf: List[str] = []
            text_col: Optional[str] = None
            for row in it:
                if text_col is None:
                    text_col = next((c for c in cols if c in row and isinstance(row[c], str)), None)
                    if text_col is None:
                        raise RuntimeError(f"No matching col in {list(row.keys())} (want {cols})")
                txt = row.get(text_col, "")
                if not isinstance(txt, str) or len(txt) < 60:
                    continue
                buf.append(txt)
                if len(buf) >= 256:
                    encs = tok.encode_batch(buf)
                    buf.clear()
                    flat: List[int] = []
                    for enc in encs:
                        if len(enc.ids) >= 16:
                            flat.extend(enc.ids)
                            flat.append(eos_id)
                    if flat:
                        arr = np.asarray(flat, dtype=np.uint32)
                        all_chunks.append(arr)
                        collected += arr.size
                        total_all += arr.size
                    if collected >= target_tok:
                        break
            if buf and collected < target_tok:
                encs = tok.encode_batch(buf)
                flat = []
                for enc in encs:
                    if len(enc.ids) >= 16:
                        flat.extend(enc.ids)
                        flat.append(eos_id)
                if flat:
                    arr = np.asarray(flat, dtype=np.uint32)
                    all_chunks.append(arr)
                    collected += arr.size
                    total_all += arr.size
            print(
                f"[data:{label}] got {collected:,} tok from {repo}/{split} ({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )
        except Exception as exc:
            print(f"[data:{label}] skip {repo} ({cfg}/{split}): {exc}", flush=True)

    if total_all == 0:
        raise RuntimeError(f"Failed to collect any tokens for domain '{label}'")
    merged = np.concatenate(all_chunks, axis=0)
    print(f"[data:{label}] TOTAL={merged.size:,} tok in {time.perf_counter() - t0:.1f}s", flush=True)
    return merged


def _collect_with_fallback(
    tok: Tokenizer,
    candidates: List[Tuple[str, Optional[str], str, Tuple[str, ...]]],
    target_tok: int,
    label: str,
    eos_id: int = 2,
) -> np.ndarray:
    """Try candidate HF repos in order until `target_tok` tokens are gathered."""
    chunks: List[np.ndarray] = []
    got = 0
    for repo, cfg, split, cols in candidates:
        need = target_tok - got
        if need <= 0:
            break
        try:
            arr = _collect_stream_tokens(tok, [(repo, cfg, split, cols, need)], label=label, eos_id=eos_id)
            chunks.append(arr)
            got += int(arr.size)
        except Exception as exc:
            print(f"[data:{label}] fallback after {repo}: {exc}", flush=True)
    if got < max(500_000, target_tok // 3):
        raise RuntimeError(f"Insufficient tokens for {label}: {got:,} < {target_tok:,}")
    return np.concatenate(chunks, axis=0)[: min(got, target_tok)]


def prepare_recovery_data(
    tok: Tokenizer,
    cache_dir: Path,
    total_train_tokens: int,
    val_tokens: int,
) -> Dict[str, Any]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_p = cache_dir / "recovery_data_meta.json"
    if meta_p.exists():
        print(f"[data] reusing cached recovery data from {cache_dir}", flush=True)
        return json.loads(meta_p.read_text(encoding="utf-8"))

    # Balanced recovery proportions (sums to 1.0):
    # High PY (22%) and CZ (20%) to heal both regressions; EN/RU/code_other keep full coverage.
    weights = {
        "en": 0.26,
        "ru": 0.20,
        "py": 0.22,
        "code_other": 0.12,
        "cz": 0.20,
    }
    # Slight 1.1x headroom so every domain stays ~1-epoch without heavy repetition
    headroom = 1.10
    eos_id = tok.token_to_id("</s>")
    if eos_id is None:
        eos_id = 2

    en_n = int(total_train_tokens * weights["en"] * headroom) + val_tokens
    ru_n = int(total_train_tokens * weights["ru"] * headroom) + val_tokens
    py_n = int(total_train_tokens * weights["py"] * headroom) + val_tokens
    co_n = int(total_train_tokens * weights["code_other"] * headroom) + val_tokens
    cz_n = int(total_train_tokens * weights["cz"] * headroom) + val_tokens

    arrays: Dict[str, np.ndarray] = {}
    arrays["en"] = _collect_with_fallback(
        tok,
        [
            ("HuggingFaceFW/fineweb-edu", "sample-100BT", "train", ("text",)),
            ("wikimedia/wikipedia", "20231101.en", "train", ("text",)),
        ],
        en_n,
        "en",
        eos_id,
    )
    arrays["ru"] = _collect_with_fallback(
        tok,
        [
            ("HuggingFaceFW/fineweb-2", "rus_Cyrl", "train", ("text",)),
            ("wikimedia/wikipedia", "20231101.ru", "train", ("text",)),
        ],
        ru_n,
        "ru",
        eos_id,
    )
    arrays["py"] = _collect_with_fallback(
        tok,
        [
            ("nvidia/OpenCodeInstruct", None, "train", ("output", "solution", "code")),
            ("openbmb/UltraData-Code", "UltraData-Code-L3", "py", ("full_content", "content")),
            ("flytech/python-codes-25k", None, "train", ("output",)),
        ],
        py_n,
        "py",
        eos_id,
    )
    # Multi-language code mix (JS + C++ + Rust + Go) to preserve Stage 1 cs_extra gains
    co_parts = _collect_stream_tokens(
        tok,
        [
            ("openbmb/UltraData-Code", "UltraData-Code-L3", "js", ("full_content", "content"), int(co_n * 0.42)),
            ("openbmb/UltraData-Code", "UltraData-Code-L3", "cpp", ("full_content", "content"), int(co_n * 0.30)),
            ("openbmb/UltraData-Code", "UltraData-Code-L3", "rust", ("full_content", "content"), int(co_n * 0.14)),
            ("openbmb/UltraData-Code", "UltraData-Code-L3", "go", ("full_content", "content"), int(co_n * 0.14)),
        ],
        label="code_other",
        eos_id=eos_id,
    )
    # Interleave 4K-token blocks of JS/C++/Rust/Go so train & val cover all languages uniformly
    blk = 4096
    n_blks = co_parts.size // blk
    if n_blks > 1:
        rng_co = np.random.default_rng(42)
        perm = rng_co.permutation(n_blks)
        co_parts = co_parts[: n_blks * blk].reshape(n_blks, blk)[perm].reshape(-1)
    arrays["code_other"] = co_parts[: min(co_parts.size, co_n)]
    arrays["cz"] = _collect_with_fallback(
        tok,
        [
            ("HuggingFaceFW/fineweb-2", "ces_Latn", "train", ("text",)),
            ("wikimedia/wikipedia", "20231101.cs", "train", ("text",)),
        ],
        cz_n,
        "cz",
        eos_id,
    )

    meta: Dict[str, Any] = {"weights": weights, "domains": {}}
    for dom, arr in arrays.items():
        v_take = min(val_tokens, arr.size // 5)
        tr = arr[:-v_take]
        va = arr[-v_take:]
        tr_p = cache_dir / f"train_{dom}.bin"
        va_p = cache_dir / f"val_{dom}.bin"
        tr.astype("<u4").tofile(tr_p)
        va.astype("<u4").tofile(va_p)
        meta["domains"][dom] = {
            "train_path": str(tr_p),
            "val_path": str(va_p),
            "train_tokens": int(tr.size),
            "val_tokens": int(va.size),
        }
    meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


class BalancedDomainSampler:
    """Sequential per-domain cursor sampler with golden-ratio quasi-random interleaving."""

    def __init__(self, meta: Dict[str, Any], seq_len: int):
        self.seq_len = int(seq_len)
        self.stride = self.seq_len + 1
        self.domains = sorted(meta["domains"].keys())
        w = meta["weights"]
        raw = np.array([float(w[d]) for d in self.domains], dtype=np.float64)
        self.probs = raw / raw.sum()
        self.cdf = np.cumsum(self.probs)
        self._mmaps = {
            d: np.memmap(meta["domains"][d]["train_path"], dtype="<u4", mode="r")
            for d in self.domains
        }
        self._val_arrs = {
            d: np.fromfile(meta["domains"][d]["val_path"], dtype="<u4").astype(np.int64)
            for d in self.domains
        }
        self._offsets = {d: 0 for d in self.domains}
        self._draw_idx = 0

    def _pick_domain(self) -> str:
        u = (self._draw_idx * 0.6180339887498949) % 1.0
        self._draw_idx += 1
        idx = int(np.searchsorted(self.cdf, u, side="right"))
        return self.domains[min(idx, len(self.domains) - 1)]

    def _next_one(self, dom: str) -> np.ndarray:
        mm = self._mmaps[dom]
        n = int(mm.shape[0])
        off = self._offsets[dom]
        if off + self.stride > n:
            off = 0
        seg = mm[off : off + self.stride].astype(np.int64, copy=False)
        self._offsets[dom] = off + self.stride
        return seg

    def next_batch(self, batch_size: int) -> np.ndarray:
        out = np.empty((batch_size, self.stride), dtype=np.int64)
        for i in range(batch_size):
            out[i] = self._next_one(self._pick_domain())
        return out

    def get_val_batches(self, dom: str, batch_size: int = 4, num_batches: int = 4) -> List[np.ndarray]:
        arr = self._val_arrs[dom]
        total_seqs = batch_size * num_batches
        usable = max(0, int(arr.shape[0]) - self.stride)
        step = max(1, usable // max(1, total_seqs - 1)) if total_seqs > 1 else 0
        batches: List[np.ndarray] = []
        for b in range(num_batches):
            out = np.empty((batch_size, self.stride), dtype=np.int64)
            for i in range(batch_size):
                s = min((b * batch_size + i) * step, usable)
                out[i] = arr[s : s + self.stride]
            batches.append(out)
        return batches


def get_lr(step: int, total_steps: int, warmup_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * float(step + 1) / float(max(1, warmup_steps))
    if total_steps <= warmup_steps:
        return max_lr
    prog = min(1.0, float(step - warmup_steps) / float(total_steps - warmup_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * prog))
    return min_lr + (max_lr - min_lr) * cosine


@torch.no_grad()
def evaluate_recovery(
    model: PlanDVariantBModel,
    sampler: BalancedDomainSampler,
    short_batches: Dict[str, torch.Tensor],
    tok: Tokenizer,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    do_gen: bool = True,
) -> Dict[str, Any]:
    was_train = model.training
    model.eval()
    metrics: Dict[str, Any] = {}
    all_y: List[np.ndarray] = []
    all_s: List[np.ndarray] = []

    for dom in sampler.domains:
        ar_vals, d50_vals = [], []
        batches = sampler.get_val_batches(dom, batch_size=4, num_batches=4)
        for b_idx, arr in enumerate(batches):
            bt = torch.from_numpy(arr).to(device=device, dtype=torch.long)
            B, Tp1 = bt.shape
            T = Tp1 - 1
            g50 = torch.Generator(device=device).manual_seed(1337 + b_idx)
            m50 = torch.rand((B, T), generator=g50, device=device) < 0.50
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                _, st = model.forward_stage1(bt, mask_in_override=m50)
            ar_vals.append(float(st["loss_ar"].item()))
            d50_vals.append(float(st["loss_diff"].item()))

            # Fast errAUC on batch 0 of each domain
            if b_idx == 0:
                x_ids = bt[:, :T]
                x_clean = model._encode_tokens_to_core(x_ids)
                x_m = torch.where(m50.unsqueeze(-1), model.mask_vec.to(x_clean.dtype), x_clean)
                with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                    c0 = model._run_core(x_m, prev_draft=None)
                    c1 = model._run_core(x_m, prev_draft=c0)
                    diff_t = torch.where(m50, x_ids, torch.full_like(x_ids, -100))
                    h1 = F.normalize(model.core_to_lm(c1).float(), dim=-1).to(c1.dtype)
                    _, h_st = model.lm_head.forward_loss(h1, diff_t, return_s1_errors=True)
                    a_p = torch.sigmoid(model._run_assessor_leak_free(x_clean, c1, m50))
                all_y.append(h_st["s1_is_wrong"][m50].detach().cpu().numpy().astype(np.int64))
                all_s.append(a_p[m50].detach().float().cpu().numpy())

        l_ar = float(np.mean(ar_vals))
        l_d50 = float(np.mean(d50_vals))
        metrics[f"val_ar_{dom}"] = round(l_ar, 4)
        metrics[f"val_ppl_{dom}"] = round(math.exp(min(20.0, l_ar)), 2)
        metrics[f"val_diff50_{dom}"] = round(l_d50, 4)

    metrics["avg_val_ar"] = round(float(np.mean([metrics[f"val_ar_{d}"] for d in sampler.domains])), 4)
    metrics["avg_val_diff50"] = round(float(np.mean([metrics[f"val_diff50_{d}"] for d in sampler.domains])), 4)
    metrics["pooled_err_auc"] = round(_roc_auc(np.concatenate(all_y), np.concatenate(all_s)), 4)

    # Short probes (1-to-1 with local diagnostic table)
    for k, bt in short_batches.items():
        bt_d = bt.to(device)
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
            ar_h = model._run_causal_ar(bt_d[:, :-1], prefix_cond=None)
            l_ar, _ = model.lm_head.forward_loss(ar_h, bt_d[:, 1:])
        metrics[f"probe_ppl_{k.lower()}"] = round(math.exp(min(20.0, float(l_ar.item()))), 2)

    if do_gen:
        gens: Dict[str, str] = {}
        for lbl, text in GEN_PROMPTS:
            ids = tok.encode(text).ids
            x = torch.tensor([ids], dtype=torch.long, device=device)
            for _ in range(28):
                ar_h = model._run_causal_ar(x, prefix_cond=None)[:, -1, :]
                _, nxt_t = model.lm_head.topk_tokens(ar_h.float(), top_m=50, mode="prob_exact", k_out=1)
                nxt = int(nxt_t[0, 0].item())
                x = torch.cat([x, torch.tensor([[nxt]], dtype=torch.long, device=device)], dim=1)
                if nxt == 2:
                    break
            gens[lbl] = tok.decode(x[0, len(ids) :].tolist()).replace("\n", "\\n")
        metrics["samples"] = gens

    if was_train:
        model.train()
    return metrics


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        gpu_name = torch.cuda.get_device_name(0)
        bf16_ok = torch.cuda.is_bf16_supported()
    else:
        gpu_name = "cpu"
        bf16_ok = False

    if args.precision == "auto":
        prec = "bf16" if (device.type == "cuda" and bf16_ok and "T4" not in gpu_name) else ("fp16" if device.type == "cuda" else "fp32")
    else:
        prec = args.precision
    use_amp = device.type == "cuda" and prec in ("fp16", "bf16")
    amp_dtype = torch.bfloat16 if prec == "bf16" else torch.float16

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "recovery_metrics.jsonl"

    stage0_dir = Path(args.stage0_dir)
    s0 = json.loads((stage0_dir / "stage0_manifest.json").read_text(encoding="utf-8"))
    cfg = VariantBConfig(**PRESET_CONFIGS["variant_b"].to_dict())
    cfg.vocab_size = int(s0["tokenizer"]["vocab_size"])
    cfg.zca_dim = int(s0["zca_shape"][1])
    cfg.seq_len = int(args.seq_len)
    cfg_hash = compute_config_hash(
        {
            "variant_b": cfg.to_dict(),
            "stage0_hash": s0["config_hash"],
            "tokenizer_hash": s0["tokenizer"]["tokenizer_hash"],
        }
    )

    tok = Tokenizer.from_file(args.tokenizer)
    tokens_per_step = args.micro_batch * args.grad_accum * cfg.seq_len
    total_train_tokens = args.steps * tokens_per_step
    print(
        f"[recovery] device={gpu_name} prec={prec} steps={args.steps} "
        f"tok/step={tokens_per_step:,} total_tok={total_train_tokens:,} "
        f"lr={args.lr}->{args.min_lr} warmup={args.warmup_steps} wd={args.weight_decay} ema=OFF",
        flush=True,
    )

    # 1. Prepare balanced HF recovery dataset
    data_meta = prepare_recovery_data(
        tok=tok,
        cache_dir=Path(args.data_cache_dir),
        total_train_tokens=total_train_tokens,
        val_tokens=args.val_tokens,
    )
    sampler = BalancedDomainSampler(data_meta, seq_len=cfg.seq_len)
    short_batches = {k: torch.tensor([tok.encode(v).ids], dtype=torch.long) for k, v in SHORT_PROBES.items()}

    # 2. Load Stage 1 checkpoint (step_104000.pt)
    part = load_partition(stage0_dir / "outlier_c2f_partition.pt")
    zca = torch.load(stage0_dir / "s_bank_zca.pt", map_location="cpu", weights_only=False)["s_bank"]
    model = PlanDVariantBModel(cfg=cfg, partition=part, s_bank_zca=zca)
    src_meta = load_portable_checkpoint(args.ckpt, model=model, expected_config_hash=cfg_hash, strict=True)
    base_step = int(src_meta["global_step"])
    base_tokens = int(src_meta["tokens_seen"])
    base_cursor = src_meta.get("cursor", {})
    model = model.float().to(device)
    print(f"[recovery] loaded base ckpt step={base_step} tokens_seen={base_tokens:,} cfg_hash={cfg_hash}", flush=True)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.95),
        weight_decay=args.weight_decay,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and prec == "fp16"))

    # 3. Baseline eval at recovery step 0
    val0 = evaluate_recovery(model, sampler, short_batches, tok, device, use_amp, amp_dtype, do_gen=True)
    row0 = {"rec_step": 0, "global_step": base_step, "tokens_seen": base_tokens, **val0}
    print(f"[eval step=0] {json.dumps({k: v for k, v in val0.items() if k != 'samples'}, ensure_ascii=False)}", flush=True)
    print(f"[samples step=0] {json.dumps(val0.get('samples', {}), ensure_ascii=False)}", flush=True)
    with log_path.open("w", encoding="utf-8") as f:
        f.write(json.dumps(row0, ensure_ascii=False) + "\n")

    base_en_ar = float(val0["val_ar_en"])
    base_ru_ar = float(val0["val_ar_ru"])
    best_score = float(val0["avg_val_ar"])
    best_step = 0

    # 4. Recovery training loop (ema_centroid_every=0 — NO C_weight drift!)
    model.train()
    t_start = time.perf_counter()
    t_log = t_start
    tok_since_log = 0

    for step in range(1, args.steps + 1):
        lr_now = get_lr(step - 1, args.steps, args.warmup_steps, args.lr, args.min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        optimizer.zero_grad(set_to_none=True)
        accum: Dict[str, float] = {}
        for _ in range(args.grad_accum):
            batch_np = sampler.next_batch(args.micro_batch)
            bt = torch.from_numpy(batch_np).to(device=device, dtype=torch.long)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                loss, stats = model.forward_stage1(bt)
                scaled = loss / float(args.grad_accum)
            if scaler.is_enabled():
                scaler.scale(scaled).backward()
            else:
                scaled.backward()
            for k in ("loss_total", "loss_diff", "loss_ar", "loss_assess", "loss_s1", "loss_s2", "assess_err_rate"):
                if k in stats:
                    v = float(stats[k].item())
                    if not math.isnan(v):
                        accum[k] = accum.get(k, 0.0) + v / float(args.grad_accum)

        if scaler.is_enabled():
            scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        if scaler.is_enabled():
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        tok_since_log += tokens_per_step
        g_step = base_step + step
        g_tok = base_tokens + step * tokens_per_step

        if step % args.log_every == 0 or step == 1:
            now = time.perf_counter()
            dt = max(1e-6, now - t_log)
            tps = tok_since_log / dt
            eta_m = (args.steps - step) * tokens_per_step / max(1.0, tps) / 60.0
            row = {
                "rec_step": step,
                "global_step": g_step,
                "tokens_seen": g_tok,
                "lr": round(lr_now, 7),
                **{k: round(v, 4) for k, v in accum.items()},
                "tok_per_sec": round(tps, 1),
                "eta_min": round(eta_m, 1),
            }
            print(json.dumps(row, ensure_ascii=False), flush=True)
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            t_log = now
            tok_since_log = 0

        if step % args.eval_every == 0 or step == args.steps:
            val_m = evaluate_recovery(model, sampler, short_batches, tok, device, use_amp, amp_dtype, do_gen=True)
            eval_row = {"rec_step": step, "global_step": g_step, "tokens_seen": g_tok, "lr": round(lr_now, 7), **val_m}
            print(
                f"[eval step={step}] {json.dumps({k: v for k, v in val_m.items() if k != 'samples'}, ensure_ascii=False)}",
                flush=True,
            )
            print(f"[samples step={step}] {json.dumps(val_m.get('samples', {}), ensure_ascii=False)}", flush=True)
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(eval_row, ensure_ascii=False) + "\n")

            en_ok = float(val_m["val_ar_en"]) <= base_en_ar + 0.05
            ru_ok = float(val_m["val_ar_ru"]) <= base_ru_ar + 0.05
            score = float(val_m["avg_val_ar"])
            if en_ok and ru_ok and score < best_score:
                best_score = score
                best_step = step
                save_portable_checkpoint(
                    out_dir / "best_recovery.pt",
                    model=model,
                    optimizer=None,
                    global_step=g_step,
                    tokens_seen=g_tok,
                    stage="stage1",
                    cursor=base_cursor,
                    config_hash=cfg_hash,
                    meta={
                        "preset": "variant_b",
                        "backend": f"colab_{prec}",
                        "snapshot": True,
                        "recovery_from_step": base_step,
                        "recovery_steps": step,
                        "avg_val_ar": best_score,
                        "probe_ppl_py": val_m["probe_ppl_py"],
                        "probe_ppl_js": val_m["probe_ppl_js"],
                        "probe_ppl_cz": val_m["probe_ppl_cz"],
                    },
                    cast_model_fp16=True,
                )
                print(
                    f"[save best] rec_step={step} global_step={g_step} avg_val_ar={best_score:.4f} "
                    f"(PY={val_m['probe_ppl_py']} JS={val_m['probe_ppl_js']} CZ={val_m['probe_ppl_cz']})",
                    flush=True,
                )

    # Always save final recovery checkpoint too
    save_portable_checkpoint(
        out_dir / "final_recovery.pt",
        model=model,
        optimizer=None,
        global_step=base_step + args.steps,
        tokens_seen=base_tokens + args.steps * tokens_per_step,
        stage="stage1",
        cursor=base_cursor,
        config_hash=cfg_hash,
        meta={
            "preset": "variant_b",
            "backend": f"colab_{prec}",
            "snapshot": True,
            "recovery_from_step": base_step,
            "recovery_steps": args.steps,
            "best_rec_step": best_step,
        },
        cast_model_fp16=True,
    )
    if not (out_dir / "best_recovery.pt").exists():
        import shutil
        shutil.copy2(out_dir / "final_recovery.pt", out_dir / "best_recovery.pt")

    print(
        f"[recovery DONE] total_min={(time.perf_counter() - t_start)/60.0:.1f} "
        f"best_rec_step={best_step} best_avg_val_ar={best_score:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
