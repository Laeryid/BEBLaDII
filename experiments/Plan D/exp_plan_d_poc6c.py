"""PoC-D6c: Long-horizon (5K steps) joint Core <-> AR ceiling & shortcut audit.

Directly answers whether the target Plan D paradigm (Core = meaning/plan, AR = text)
learns genuine prompt->plan->text semantics or collapses into shortcuts:

  - D4a_full_kv_joint      : AR prompt hidden; Core UNFROZEN (+0.2*diff_ans);
                             AR Cross-Attends to FULL core_out (prompt + answer_draft).
  - D4b_plan_only_kv_joint : AR prompt hidden; Core UNFROZEN (+0.2*diff_ans);
                             AR Cross-Attends ONLY to core_out[:, split:] (answer plan).

Anti-shortcut metrics logged every `eval_every` (default 500) steps:
  - ablΔ_full  = loss(zero_cond) - loss(true_cond)
  - ablΔ_swap  = loss(wrong_prompt_plan) - loss(true_cond)   [gold semantic test!]
  - ablΔ_early = loss(zero_cond) - loss(true_cond) on first 16 answer tokens
  - ablΔ_late  = loss(zero_cond) - loss(true_cond) on last 64 answer tokens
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
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from storage.components.plan_d import (  # noqa: E402
    PRESET_CONFIGS,
    PlanDVariantBModel,
    VariantBConfig,
    load_partition,
)


# ============================================================================
# 1. Data preparation (~21M real EN/RU/CS tokens for 1-epoch 5K-step training)
# ============================================================================

def _collect_stream_tokens(
    tok: Tokenizer,
    candidates: List[Tuple[str, Optional[str], str, str]],
    target_tokens: int,
    label: str,
) -> np.ndarray:
    from datasets import load_dataset

    chunks: List[np.ndarray] = []
    total = 0
    eos_id = 2
    for repo, cfg, split, col in candidates:
        try:
            print(f"[data:{label}] trying {repo} ({cfg}) split={split} ...", flush=True)
            ds = load_dataset(repo, cfg, split=split, streaming=True)
            for row in ds:
                text = row.get(col, "")
                if not isinstance(text, str) or len(text) < 80:
                    continue
                ids = tok.encode(text).ids
                if len(ids) < 16:
                    continue
                ids.append(eos_id)
                arr = np.asarray(ids, dtype=np.uint32)
                chunks.append(arr)
                total += arr.size
                if total >= target_tokens:
                    break
            print(f"[data:{label}] collected {total:,} tokens from {repo}", flush=True)
            if total >= target_tokens:
                break
        except Exception as e:
            print(f"[data:{label}] failed {repo}: {e}", flush=True)
    if total < target_tokens // 4:
        raise RuntimeError(f"Insufficient tokens for {label}: {total:,}")
    return np.concatenate(chunks, axis=0)[: min(total, target_tokens)]


def prepare_data(
    tokenizer_path: Path,
    cache_dir: Path,
    tokens_en: int = 9_000_000,
    tokens_ru: int = 6_000_000,
    tokens_cs: int = 6_000_000,
    val_tokens: int = 120_000,
) -> Dict[str, Any]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_path = cache_dir / "meta.json"
    if meta_path.exists():
        print(f"[data] using cached {cache_dir}", flush=True)
        return json.loads(meta_path.read_text(encoding="utf-8"))

    tok = Tokenizer.from_file(str(tokenizer_path))
    specs = {
        "en": (
            tokens_en + val_tokens,
            [
                ("wikimedia/wikipedia", "20231101.en", "train", "text"),
                ("Salesforce/wikitext", "wikitext-103-raw-v1", "train", "text"),
            ],
        ),
        "ru": (
            tokens_ru + val_tokens,
            [("wikimedia/wikipedia", "20231101.ru", "train", "text")],
        ),
        "cs": (
            tokens_cs + val_tokens,
            [
                ("flytech/python-codes-25k", None, "train", "output"),
                ("iamtarun/python_code_instructions_18k_alpaca", None, "train", "output"),
                ("codeparrot/codeparrot-clean-valid", None, "train", "content"),
            ],
        ),
    }
    meta: Dict[str, Any] = {"langs": {}}
    for lang, (n_tok, cands) in specs.items():
        arr = _collect_stream_tokens(tok, cands, n_tok, lang)
        tr = arr[:-val_tokens]
        va = arr[-val_tokens:]
        tr_p = cache_dir / f"train_{lang}.bin"
        va_p = cache_dir / f"val_{lang}.bin"
        tr.astype("<u4").tofile(tr_p)
        va.astype("<u4").tofile(va_p)
        meta["langs"][lang] = {
            "train_path": str(tr_p),
            "val_path": str(va_p),
            "train_tokens": int(tr.size),
            "val_tokens": int(va.size),
        }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


class MultiLangStream:
    def __init__(self, meta: Dict[str, Any], seq_len: int, split: str = "train", seed: int = 42):
        self.seq_len = seq_len
        self.langs = ["en", "ru", "cs"]
        self.probs = np.array([0.40, 0.30, 0.30], dtype=np.float64)
        self.arrs = {
            l: np.fromfile(meta["langs"][l][f"{split}_path"], dtype="<u4").astype(np.int64)
            for l in self.langs
        }
        self.rng = np.random.default_rng(seed)

    def sample_batch(self, batch_size: int) -> torch.Tensor:
        out = np.empty((batch_size, self.seq_len), dtype=np.int64)
        for i in range(batch_size):
            l = str(self.rng.choice(self.langs, p=self.probs))
            arr = self.arrs[l]
            start = int(self.rng.integers(0, arr.size - self.seq_len - 1))
            out[i] = arr[start : start + self.seq_len]
        return torch.from_numpy(out)


def build_fixed_val_batches(meta: Dict[str, Any], seq_len: int, n_seqs_per_lang: int = 96) -> Dict[str, torch.Tensor]:
    val_batches: Dict[str, torch.Tensor] = {}
    for lang in ("en", "ru", "cs"):
        arr = np.fromfile(meta["langs"][lang]["val_path"], dtype="<u4").astype(np.int64)
        seqs = np.empty((n_seqs_per_lang, seq_len), dtype=np.int64)
        stride = max(1, (arr.size - seq_len - 1) // n_seqs_per_lang)
        for i in range(n_seqs_per_lang):
            st = min(i * stride, arr.size - seq_len - 1)
            seqs[i] = arr[st : st + seq_len]
        val_batches[lang] = torch.from_numpy(seqs)
    return val_batches


# ============================================================================
# 2. Cross-Attention bridge adapter (safe single-zero gate init)
# ============================================================================

class CrossAttnDraftAdapter(nn.Module):
    """AR answer slots attend to Core output (full or plan-only).

    Single-zero init: o_proj uses normal(0, 0.02), gate starts at 0.0 so step 0
    matches standalone AR exactly AND dL/dgate != 0 on step 1.
    """

    def __init__(self, d_core: int, d_ar: int, n_heads: int = 8):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_ar // n_heads
        self.norm_q = nn.LayerNorm(d_ar)
        self.norm_kv = nn.LayerNorm(d_core)
        self.q_proj = nn.Linear(d_ar, d_ar, bias=False)
        self.kv_proj = nn.Linear(d_core, 2 * d_ar, bias=False)
        self.o_proj = nn.Linear(d_ar, d_ar, bias=False)
        nn.init.normal_(self.o_proj.weight, mean=0.0, std=0.02)
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(self, ar_h: torch.Tensor, core_kv: torch.Tensor) -> torch.Tensor:
        B, T, D = ar_h.shape
        L = core_kv.shape[1]
        q = self.q_proj(self.norm_q(ar_h)).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        kv = self.kv_proj(self.norm_kv(core_kv)).view(B, L, 2, self.n_heads, self.head_dim)
        k, v = kv.unbind(dim=2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        y = y.transpose(1, 2).contiguous().view(B, T, D)
        return self.gate * self.o_proj(y)


# ============================================================================
# 3. Forward step & anti-shortcut evaluation
# ============================================================================

def _build_mask_slice(T: int, split: int, device: torch.device, mode: str) -> torch.Tensor:
    """Boolean mask of shape (T - 1,) aligned with y_ar = batch[:, 1:]."""
    pos_y = torch.arange(1, T, device=device)
    if mode == "full":
        return pos_y >= split
    if mode == "early":
        return (pos_y >= split) & (pos_y < min(T, split + 16))
    if mode == "late":
        return pos_y >= max(split, T - 64)
    raise ValueError(f"Unknown mode: {mode}")


def forward_joint_bridge(
    model: PlanDVariantBModel,
    variant: str,
    batch: torch.Tensor,
    split: int,
    adapter: CrossAttnDraftAdapter,
    asym_mask_vec: nn.Parameter,
    aux_diff_w: float = 0.20,
    cond_mode: str = "true",  # "true" | "zero" | "swap"
    target_mode: str = "full",  # "full" | "early" | "late"
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    B, T = batch.shape
    device = batch.device
    x_ar = batch[:, :-1]
    y_ar = batch[:, 1:]

    ans_mask_1d = _build_mask_slice(T, split, device, "full")
    ans_mask = ans_mask_1d.unsqueeze(0).expand(B, -1)

    eval_mask_1d = _build_mask_slice(T, split, device, target_mode)
    eval_mask = eval_mask_1d.unsqueeze(0).expand(B, -1)
    y_targets = torch.where(eval_mask, y_ar, torch.full_like(y_ar, -100))

    # Core sees strictly [prompt_clean | answer_masked] (UNFROZEN during training!)
    core_mask = (torch.arange(T, device=device).unsqueeze(0) >= split).expand(B, -1)
    x_clean = model._encode_tokens_to_core(batch)
    x_masked = torch.where(core_mask.unsqueeze(-1), model.mask_vec.to(x_clean.dtype), x_clean)
    core_out = model._run_core(x_masked, prev_draft=None)

    diff_targets = torch.where(core_mask, batch, torch.full_like(batch, -100))
    diff_h = F.normalize(model.core_to_lm(core_out).float(), dim=-1).to(core_out.dtype)
    loss_diff, _ = model.lm_head.forward_loss(diff_h, diff_targets)

    # AR sees NO prompt tokens (replaced by learned non-zero asym_mask_vec)
    ar_h = model.tok_emb(x_ar)
    p_hide = (torch.arange(T - 1, device=device) < split).view(1, T - 1, 1)
    ar_h = torch.where(p_hide, asym_mask_vec.to(ar_h.dtype), ar_h)

    rope = (model.ar_rope_cos, model.ar_rope_sin)
    mid = len(model.ar_blocks) // 2
    for idx, blk in enumerate(model.ar_blocks):
        ar_h = blk(ar_h, is_causal=True, rope=rope)
        if idx == mid - 1 and cond_mode != "zero":
            if variant == "D4a_full_kv_joint":
                kv = core_out
            elif variant == "D4b_plan_only_kv_joint":
                kv = core_out[:, split:, :]
            else:
                raise ValueError(f"Unknown variant: {variant}")
            if cond_mode == "swap":
                kv = torch.roll(kv, shifts=1, dims=0)
            delta = adapter(ar_h, kv)
            ar_h = ar_h + torch.where(ans_mask.unsqueeze(-1), delta, torch.zeros_like(delta))

    ar_h = F.normalize(model.ar_norm(ar_h).float(), dim=-1).to(ar_h.dtype)
    loss_ar, _ = model.lm_head.forward_loss(ar_h, y_targets)
    total = loss_ar + aux_diff_w * loss_diff
    return total, {"loss_ar": loss_ar.detach(), "loss_diff": loss_diff.detach()}


@torch.no_grad()
def evaluate_shortcuts(
    model: PlanDVariantBModel,
    variant: str,
    adapter: CrossAttnDraftAdapter,
    asym_mask_vec: nn.Parameter,
    val_batches: Dict[str, torch.Tensor],
    device: torch.device,
    split: int,
    use_amp: bool,
    batch_size: int = 16,
) -> Dict[str, float]:
    was_train = model.training
    model.eval()
    adapter.eval()

    sums = {
        "true_full": 0.0, "zero_full": 0.0, "swap_full": 0.0,
        "true_early": 0.0, "zero_early": 0.0, "swap_early": 0.0,
        "true_late": 0.0, "zero_late": 0.0, "diff": 0.0,
    }
    per_lang: Dict[str, float] = {}
    tot_n = 0
    for lang, tensor in val_batches.items():
        n = tensor.shape[0]
        l_sum = 0.0
        for s in range(0, n, batch_size):
            b = tensor[s : s + batch_size].to(device)
            bsz = b.shape[0]
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
                _, st_tf = forward_joint_bridge(model, variant, b, split, adapter, asym_mask_vec, cond_mode="true", target_mode="full")
                _, st_zf = forward_joint_bridge(model, variant, b, split, adapter, asym_mask_vec, cond_mode="zero", target_mode="full")
                _, st_sf = forward_joint_bridge(model, variant, b, split, adapter, asym_mask_vec, cond_mode="swap", target_mode="full")
                _, st_te = forward_joint_bridge(model, variant, b, split, adapter, asym_mask_vec, cond_mode="true", target_mode="early")
                _, st_ze = forward_joint_bridge(model, variant, b, split, adapter, asym_mask_vec, cond_mode="zero", target_mode="early")
                _, st_se = forward_joint_bridge(model, variant, b, split, adapter, asym_mask_vec, cond_mode="swap", target_mode="early")
                _, st_tl = forward_joint_bridge(model, variant, b, split, adapter, asym_mask_vec, cond_mode="true", target_mode="late")
                _, st_zl = forward_joint_bridge(model, variant, b, split, adapter, asym_mask_vec, cond_mode="zero", target_mode="late")
            tf = float(st_tf["loss_ar"].item())
            l_sum += tf * bsz
            sums["true_full"] += tf * bsz
            sums["zero_full"] += float(st_zf["loss_ar"].item()) * bsz
            sums["swap_full"] += float(st_sf["loss_ar"].item()) * bsz
            sums["true_early"] += float(st_te["loss_ar"].item()) * bsz
            sums["zero_early"] += float(st_ze["loss_ar"].item()) * bsz
            sums["swap_early"] += float(st_se["loss_ar"].item()) * bsz
            sums["true_late"] += float(st_tl["loss_ar"].item()) * bsz
            sums["zero_late"] += float(st_zl["loss_ar"].item()) * bsz
            sums["diff"] += float(st_tf["loss_diff"].item()) * bsz
            tot_n += bsz
        per_lang[lang] = l_sum / n

    if was_train:
        model.train()
        adapter.train()

    m = {k: v / tot_n for k, v in sums.items()}
    return {
        "ar_ans_nll": round(m["true_full"], 4),
        "ar_zero_nll": round(m["zero_full"], 4),
        "ar_swap_nll": round(m["swap_full"], 4),
        "abl_full": round(m["zero_full"] - m["true_full"], 4),
        "abl_swap": round(m["swap_full"] - m["true_full"], 4),
        "abl_early": round(m["zero_early"] - m["true_early"], 4),
        "swap_early": round(m["swap_early"] - m["true_early"], 4),
        "abl_late": round(m["zero_late"] - m["true_late"], 4),
        "diff_ans_nll": round(m["diff"], 4),
        "ar_en": round(per_lang["en"], 4),
        "ar_ru": round(per_lang["ru"], 4),
        "ar_cs": round(per_lang["cs"], 4),
        "gate": round(float(adapter.gate.item()), 4),
    }


def run_variant(
    variant: str,
    base_state: Dict[str, torch.Tensor],
    cfg: VariantBConfig,
    partition: Dict[str, Any],
    s_bank_zca: torch.Tensor,
    train_stream: MultiLangStream,
    val_batches: Dict[str, torch.Tensor],
    device: torch.device,
    steps: int,
    eval_every: int,
    batch_size: int,
    seq_len: int,
    lr_backbone: float,
    lr_adapter: float,
    aux_diff_w: float,
    seed: int = 42,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    use_amp = device.type == "cuda"

    model = PlanDVariantBModel(cfg=cfg, partition=partition, s_bank_zca=s_bank_zca).to(device)
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in base_state.items()}, strict=True)

    adapter = CrossAttnDraftAdapter(cfg.d_core, cfg.d_ar, n_heads=cfg.n_ar_heads).to(device)
    asym_mask_vec = nn.Parameter(torch.randn(1, 1, cfg.d_ar, device=device) * 0.02)

    trainable_backbone = []
    for n, p in model.named_parameters():
        if not n.startswith("assess_"):
            trainable_backbone.append(p)
        else:
            p.requires_grad_(False)
    extra_params = list(adapter.parameters()) + [asym_mask_vec]

    opt = torch.optim.AdamW(
        [
            {"params": trainable_backbone, "lr": lr_backbone, "weight_decay": 0.01},
            {"params": extra_params, "lr": lr_adapter, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.95),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    split_eval = seq_len // 2
    t0 = time.perf_counter()
    history: List[Dict[str, Any]] = []
    ev0 = evaluate_shortcuts(model, variant, adapter, asym_mask_vec, val_batches, device, split_eval, use_amp)
    ev0["step"] = 0
    history.append(ev0)
    print(f"\n[{variant}] step=   0 | {ev0}", flush=True)

    model.train()
    adapter.train()
    n_skipped = 0
    for step in range(1, steps + 1):
        prog = step / float(steps)
        lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        opt.param_groups[0]["lr"] = lr_backbone * lr_mult
        opt.param_groups[1]["lr"] = lr_adapter * lr_mult

        b = train_stream.sample_batch(batch_size).to(device)
        split = int(torch.randint(seq_len // 3, (2 * seq_len) // 3, (1,)).item())

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
            loss, st = forward_joint_bridge(
                model, variant, b, split, adapter, asym_mask_vec, aux_diff_w=aux_diff_w, cond_mode="true", target_mode="full"
            )
        prev_scale = scaler.get_scale() if use_amp else 1.0
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        gn = float(torch.nn.utils.clip_grad_norm_(trainable_backbone + extra_params, 1.0).item())
        scaler.step(opt)
        scaler.update()
        if use_amp and scaler.get_scale() < prev_scale:
            n_skipped += 1

        if step % eval_every == 0 or step == steps:
            ev = evaluate_shortcuts(model, variant, adapter, asym_mask_vec, val_batches, device, split_eval, use_amp)
            ev["step"] = step
            ev["gn"] = round(gn, 2)
            ev["skip"] = n_skipped
            ev["elapsed_s"] = round(time.perf_counter() - t0, 1)
            history.append(ev)
            print(
                f"  [{variant}] step={step:4d}/{steps} ({ev['elapsed_s']:6.1f}s) | "
                f"ar={ev['ar_ans_nll']:.4f} zero={ev['ar_zero_nll']:.4f} swap={ev['ar_swap_nll']:.4f} | "
                f"ablF={ev['abl_full']:+.4f} swpF={ev['abl_swap']:+.4f} | "
                f"ablE={ev['abl_early']:+.4f} swpE={ev['swap_early']:+.4f} ablL={ev['abl_late']:+.4f} | "
                f"diff={ev['diff_ans_nll']:.3f} gate={ev['gate']:.4f} skip={n_skipped}",
                flush=True,
            )

    elapsed = time.perf_counter() - t0
    return {"variant": variant, "elapsed_s": round(elapsed, 1), "history": history, "final": history[-1]}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--stage0-dir", type=str, required=True)
    p.add_argument("--tokenizer", type=str, required=True)
    p.add_argument("--cache-dir", type=str, default="/content/pocd6c_data")
    p.add_argument("--out-json", type=str, default="/content/exp_plan_d_poc6c_results.json")
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--lr-backbone", type=float, default=5e-5)
    p.add_argument("--lr-adapter", type=float, default=3e-4)
    p.add_argument("--aux-diff-w", type=float, default=0.20)
    p.add_argument("--variants", type=str, default="D4a_full_kv_joint,D4b_plan_only_kv_joint")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[PoC-D6c] device={device} steps={args.steps} batch={args.batch_size} seq_len={args.seq_len}", flush=True)

    meta = prepare_data(Path(args.tokenizer), Path(args.cache_dir))
    train_stream = MultiLangStream(meta, seq_len=args.seq_len, split="train", seed=42)
    val_batches = build_fixed_val_batches(meta, seq_len=args.seq_len, n_seqs_per_lang=96)

    stage0_dir = Path(args.stage0_dir)
    s0 = json.loads((stage0_dir / "stage0_manifest.json").read_text(encoding="utf-8"))
    cfg = VariantBConfig(**PRESET_CONFIGS["variant_b"].to_dict())
    cfg.vocab_size = int(s0["tokenizer"]["vocab_size"])
    cfg.zca_dim = int(s0["zca_shape"][1])
    partition = load_partition(stage0_dir / "outlier_c2f_partition.pt")
    s_bank_zca = torch.load(stage0_dir / "s_bank_zca.pt", map_location="cpu", weights_only=False)["s_bank"]

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    base_state = ck["model"]
    print(f"[PoC-D6c] loaded base ckpt step={ck.get('global_step')} tokens={ck.get('tokens_seen')}", flush=True)

    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    out_path = Path(args.out_json)
    results: List[Dict[str, Any]] = []
    for v in variants:
        res = run_variant(
            variant=v,
            base_state=base_state,
            cfg=cfg,
            partition=partition,
            s_bank_zca=s_bank_zca,
            train_stream=train_stream,
            val_batches=val_batches,
            device=device,
            steps=args.steps,
            eval_every=args.eval_every,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            lr_backbone=args.lr_backbone,
            lr_adapter=args.lr_adapter,
            aux_diff_w=args.aux_diff_w,
        )
        results.append(res)
        # Incremental save after each variant finishes
        out_path.write_text(
            json.dumps(
                {
                    "config": vars(args),
                    "base_step": ck.get("global_step"),
                    "base_tokens": ck.get("tokens_seen"),
                    "results": results,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"[PoC-D6c] checkpointed {len(results)}/{len(variants)} variants to {out_path}", flush=True)

    print("\n=== PoC-D6c Final Summary ===", flush=True)
    for r in results:
        f = r["final"]
        print(
            f"  {r['variant']:24s} | ar={f['ar_ans_nll']:.4f} zero={f['ar_zero_nll']:.4f} swap={f['ar_swap_nll']:.4f} | "
            f"ablF={f['abl_full']:+.4f} swpF={f['abl_swap']:+.4f} | "
            f"ablE={f['abl_early']:+.4f} swpE={f['swap_early']:+.4f} ablL={f['abl_late']:+.4f} | "
            f"diff={f['diff_ans_nll']:.3f} gate={f['gate']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
