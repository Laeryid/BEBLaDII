"""PoC-D6b: Controlled A/B test of Core -> AR bridges on top of trained smoke05b_v4 (step=7000).

Why PoC-D6b instead of PoC-D6:
  In PoC-D6 (from scratch, 800 tiny steps), B2 passed `mean_pool(core(x[:split]))` to AR,
  which AR already saw via causal self-attention (Data Processing Inequality => ablΔ=+0.005).
  Here we start from the real trained Plan D Variant B checkpoint (v4, step=7000, 229.4M tok)
  and test *mathematically non-redundant* Core -> AR bridges with zero future leakage:

  - D0_ar_only           : standalone causal AR baseline on answer tokens.
  - D1_future_draft_det  : Core runs on [prompt_clean | answer_masked]; detached future draft
                           mu_draft[t] is added (zero-init proj) at AR step predicting answer[t].
  - D2_future_draft_joint: Same as D1, without detach (+ 0.2 * diff_ans loss to preserve Core).
  - D3_future_draft_xattn: Zero-gated Cross-Attention from AR answer slots to full Core draft
                           sequence of the answer (global lookahead, detached Core).
  - D4_asym_ctx_bridge   : Asymmetric context (System 2 holds prompt; AR prompt masked out).
                           Tests whether AR physically extracts prompt facts from Core draft.
"""
from __future__ import annotations

import argparse
import copy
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
# 1. Data preparation (real EN/RU/CS stream encoded with Tekken 131K)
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
    tokens_en: int = 2_000_000,
    tokens_ru: int = 1_200_000,
    tokens_cs: int = 1_500_000,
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

    def sample_batch(self, batch_size: int, lang: Optional[str] = None) -> torch.Tensor:
        out = np.empty((batch_size, self.seq_len), dtype=np.int64)
        for i in range(batch_size):
            l = lang if lang is not None else str(self.rng.choice(self.langs, p=self.probs))
            arr = self.arrs[l]
            start = int(self.rng.integers(0, arr.size - self.seq_len - 1))
            out[i] = arr[start : start + self.seq_len]
        return torch.from_numpy(out)


def build_fixed_val_batches(meta: Dict[str, Any], seq_len: int, n_seqs_per_lang: int = 96) -> Dict[str, torch.Tensor]:
    rng = np.random.default_rng(2026)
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
# 2. Bridge adapters (zero-init so step 0 == exact D0 baseline)
# ============================================================================

class AdditiveDraftAdapter(nn.Module):
    """Adds zero-init projected Core future draft vector into AR input space."""

    def __init__(self, d_core: int, d_ar: int):
        super().__init__()
        self.proj = nn.Linear(d_core, d_ar, bias=False)
        nn.init.normal_(self.proj.weight, mean=0.0, std=0.02)
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(self, core_draft: torch.Tensor) -> torch.Tensor:
        return self.gate * self.proj(core_draft)


class CrossAttnDraftAdapter(nn.Module):
    """Zero-gated Cross-Attention: AR answer slots attend to entire Core future draft."""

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
        # ar_h: (B, T, d_ar), core_kv: (B, L_kv, d_core)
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
# 3. Forward helpers (strictly leak-free [prompt_clean | answer_masked])
# ============================================================================

def compute_step(
    model: PlanDVariantBModel,
    variant: str,
    batch: torch.Tensor,
    split: int,
    adapter: Optional[nn.Module],
    zero_cond: bool = False,
    asym_mask_vec: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """
    batch: (B, T) token ids.
      prompt = batch[:, :split]
      answer = batch[:, split:]
    Core sees ONLY [prompt_clean | answer_masked] => strictly zero future leak.
    AR receives x_ar = batch[:, :-1] and predicts y_ar = batch[:, 1:].
    Loss is evaluated strictly on answer targets (i + 1 >= split).
    """
    B, T = batch.shape
    device = batch.device
    x_ar = batch[:, :-1]
    y_ar = batch[:, 1:]

    pos_y = torch.arange(1, T, device=device)
    ans_mask = (pos_y >= split).unsqueeze(0).expand(B, -1)  # (B, T - 1)
    y_ans_targets = torch.where(ans_mask, y_ar, torch.full_like(y_ar, -100))

    # 1. Core forward on [prompt_clean | answer_masked]
    core_mask = torch.arange(T, device=device).unsqueeze(0) >= split
    core_mask = core_mask.expand(B, -1)
    with torch.set_grad_enabled(variant == "D2_future_draft_joint"):
        x_clean = model._encode_tokens_to_core(batch)
        x_masked = torch.where(core_mask.unsqueeze(-1), model.mask_vec.to(x_clean.dtype), x_clean)
        core_out = model._run_core(x_masked, prev_draft=None)
        if variant != "D2_future_draft_joint":
            core_out = core_out.detach()

    # Core's own diffusion NLL on answer_masked (diagnostic + auxiliary loss for D2)
    diff_targets = torch.where(core_mask, batch, torch.full_like(batch, -100))
    diff_h = F.normalize(model.core_to_lm(core_out).float(), dim=-1).to(core_out.dtype)
    if variant == "D2_future_draft_joint":
        loss_diff, _ = model.lm_head.forward_loss(diff_h, diff_targets)
    else:
        with torch.no_grad():
            loss_diff, _ = model.lm_head.forward_loss(diff_h, diff_targets)

    # 2. Build AR input representation
    if variant == "D4_asym_ctx_bridge":
        # Hide prompt tokens completely from AR (simulates CLM/RAG context residing only in Core)
        ar_h = model.tok_emb(x_ar)
        p_hide = (torch.arange(T - 1, device=device) < split).view(1, T - 1, 1)
        assert asym_mask_vec is not None
        ar_h = torch.where(p_hide, asym_mask_vec.to(ar_h.dtype), ar_h)
    else:
        ar_h = model.tok_emb(x_ar)

    # 3. Apply bridge conditioning
    if variant in ("D1_future_draft_det", "D2_future_draft_joint"):
        assert isinstance(adapter, AdditiveDraftAdapter)
        # Aligned future draft: AR index i predicts batch[:, i + 1], whose Core draft is core_out[:, i + 1]
        aligned_draft = core_out[:, 1:, :]
        if zero_cond:
            cond = torch.zeros_like(ar_h)
        else:
            cond = adapter(aligned_draft)
            cond = torch.where(ans_mask.unsqueeze(-1), cond, torch.zeros_like(cond))
        ar_h = ar_h + cond

    # Run AR transformer blocks (causal)
    rope = (model.ar_rope_cos, model.ar_rope_sin)
    mid = len(model.ar_blocks) // 2
    for idx, blk in enumerate(model.ar_blocks):
        ar_h = blk(ar_h, is_causal=True, rope=rope)
        if variant in ("D3_future_draft_xattn", "D4_asym_ctx_bridge") and idx == mid - 1:
            assert isinstance(adapter, CrossAttnDraftAdapter)
            if not zero_cond:
                # For D3: attend to future draft of answer (core_out[:, split:])
                # For D4: attend to FULL Core output (prompt + answer draft) since AR has no prompt!
                kv = core_out if variant == "D4_asym_ctx_bridge" else core_out[:, split:, :]
                delta = adapter(ar_h, kv)
                ar_h = ar_h + torch.where(ans_mask.unsqueeze(-1), delta, torch.zeros_like(delta))

    ar_h = F.normalize(model.ar_norm(ar_h).float(), dim=-1).to(ar_h.dtype)
    loss_ar, _ = model.lm_head.forward_loss(ar_h, y_ans_targets)

    if variant == "D2_future_draft_joint":
        total = loss_ar + 0.20 * loss_diff
    else:
        total = loss_ar

    return total, {"loss_ar": loss_ar.detach(), "loss_diff": loss_diff.detach()}


@torch.no_grad()
def evaluate_variant(
    model: PlanDVariantBModel,
    variant: str,
    adapter: Optional[nn.Module],
    asym_mask_vec: Optional[torch.Tensor],
    val_batches: Dict[str, torch.Tensor],
    device: torch.device,
    split: int,
    use_amp: bool,
    batch_size: int = 16,
) -> Dict[str, float]:
    model.eval()
    if adapter is not None:
        adapter.eval()

    per_lang_true: Dict[str, float] = {}
    per_lang_zero: Dict[str, float] = {}
    per_lang_diff: Dict[str, float] = {}
    for lang, tensor in val_batches.items():
        n = tensor.shape[0]
        lt_sum = lz_sum = ld_sum = 0.0
        cnt = 0
        for s in range(0, n, batch_size):
            b = tensor[s : s + batch_size].to(device)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
                _, st_t = compute_step(model, variant, b, split, adapter, zero_cond=False, asym_mask_vec=asym_mask_vec)
                _, st_z = compute_step(model, variant, b, split, adapter, zero_cond=True, asym_mask_vec=asym_mask_vec)
            bsz = b.shape[0]
            lt_sum += float(st_t["loss_ar"].item()) * bsz
            lz_sum += float(st_z["loss_ar"].item()) * bsz
            ld_sum += float(st_t["loss_diff"].item()) * bsz
            cnt += bsz
        per_lang_true[lang] = lt_sum / cnt
        per_lang_zero[lang] = lz_sum / cnt
        per_lang_diff[lang] = ld_sum / cnt

    ar_true = sum(per_lang_true.values()) / 3.0
    ar_zero = sum(per_lang_zero.values()) / 3.0
    diff_m = sum(per_lang_diff.values()) / 3.0
    return {
        "ar_ans_nll": round(ar_true, 4),
        "ar_zero_nll": round(ar_zero, 4),
        "ablation_delta": round(ar_zero - ar_true, 4),
        "diff_ans_nll": round(diff_m, 4),
        "ar_en": round(per_lang_true["en"], 4),
        "ar_ru": round(per_lang_true["ru"], 4),
        "ar_cs": round(per_lang_true["cs"], 4),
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
    batch_size: int,
    seq_len: int,
    lr_backbone: float,
    lr_adapter: float,
    seed: int = 42,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    use_amp = device.type == "cuda"

    model = PlanDVariantBModel(cfg=cfg, partition=partition, s_bank_zca=s_bank_zca).to(device)
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in base_state.items()}, strict=True)

    adapter: Optional[nn.Module] = None
    asym_mask_vec: Optional[nn.Parameter] = None
    extra_params: List[nn.Parameter] = []

    if variant in ("D1_future_draft_det", "D2_future_draft_joint"):
        adapter = AdditiveDraftAdapter(cfg.d_core, cfg.d_ar).to(device)
        extra_params.extend(list(adapter.parameters()))
    elif variant in ("D3_future_draft_xattn", "D4_asym_ctx_bridge"):
        adapter = CrossAttnDraftAdapter(cfg.d_core, cfg.d_ar, n_heads=cfg.n_ar_heads).to(device)
        extra_params.extend(list(adapter.parameters()))
        if variant == "D4_asym_ctx_bridge":
            asym_mask_vec = nn.Parameter(torch.randn(1, 1, cfg.d_ar, device=device) * 0.02)
            extra_params.append(asym_mask_vec)

    # Backbone param groups: only AR (+ Core if D2) + lm_head/tok_emb
    trainable_backbone = []
    if variant == "D2_future_draft_joint":
        for n, p in model.named_parameters():
            if not n.startswith("assess_"):
                trainable_backbone.append(p)
            else:
                p.requires_grad_(False)
    else:
        for n, p in model.named_parameters():
            if n.startswith("ar_") or n.startswith("tok_emb") or n.startswith("lm_head"):
                trainable_backbone.append(p)
            else:
                p.requires_grad_(False)

    param_groups = [{"params": trainable_backbone, "lr": lr_backbone, "weight_decay": 0.01}]
    if extra_params:
        param_groups.append({"params": extra_params, "lr": lr_adapter, "weight_decay": 0.0})

    opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.95))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    split_eval = seq_len // 2
    t0 = time.perf_counter()
    init_eval = evaluate_variant(model, variant, adapter, asym_mask_vec, val_batches, device, split_eval, use_amp)
    print(f"\n[{variant}] step=0 init: {init_eval}", flush=True)

    model.train()
    if adapter is not None:
        adapter.train()

    log_every = max(1, steps // 6)
    n_skipped = 0
    for step in range(1, steps + 1):
        # Cosine LR decay
        prog = step / float(steps)
        lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        opt.param_groups[0]["lr"] = lr_backbone * lr_mult
        if len(opt.param_groups) > 1:
            opt.param_groups[1]["lr"] = lr_adapter * lr_mult

        b = train_stream.sample_batch(batch_size).to(device)
        split = int(torch.randint(seq_len // 3, (2 * seq_len) // 3, (1,)).item())

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
            loss, st = compute_step(model, variant, b, split, adapter, zero_cond=False, asym_mask_vec=asym_mask_vec)
        prev_scale = scaler.get_scale() if use_amp else 1.0
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        gn = float(torch.nn.utils.clip_grad_norm_(trainable_backbone + extra_params, 1.0).item())
        scaler.step(opt)
        scaler.update()
        if use_amp and scaler.get_scale() < prev_scale:
            n_skipped += 1

        if step % log_every == 0 or step == steps:
            g_str = ""
            if adapter is not None and hasattr(adapter, "gate"):
                g_str = f" gate={adapter.gate.item():.4f}"
            print(
                f"  [{variant}] step={step:4d}/{steps} ar={st['loss_ar'].item():.3f} "
                f"diff={st['loss_diff'].item():.3f}{g_str} gn={gn:.2f} skip={n_skipped}",
                flush=True,
            )

    final_eval = evaluate_variant(model, variant, adapter, asym_mask_vec, val_batches, device, split_eval, use_amp)
    elapsed = time.perf_counter() - t0
    final_gate = float(adapter.gate.item()) if (adapter is not None and hasattr(adapter, "gate")) else 0.0
    print(f"[{variant}] FINAL ({elapsed:.1f}s): {final_eval} | gate={final_gate:.4f}", flush=True)
    return {
        "variant": variant,
        "elapsed_s": round(elapsed, 1),
        "init": init_eval,
        "final": final_eval,
        "final_gate": round(final_gate, 4),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--stage0-dir", type=str, required=True)
    p.add_argument("--tokenizer", type=str, required=True)
    p.add_argument("--cache-dir", type=str, default="/content/pocd6b_data")
    p.add_argument("--out-json", type=str, default="/content/exp_plan_d_poc6b_results.json")
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--lr-backbone", type=float, default=1e-4)
    p.add_argument("--lr-adapter", type=float, default=5e-4)
    p.add_argument(
        "--variants",
        type=str,
        default="D0_ar_only,D1_future_draft_det,D2_future_draft_joint,D3_future_draft_xattn,D4_asym_ctx_bridge",
    )
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[PoC-D6b] device={device} steps={args.steps} batch={args.batch_size} seq_len={args.seq_len}", flush=True)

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
    print(f"[PoC-D6b] loaded base ckpt step={ck.get('global_step')} tokens={ck.get('tokens_seen')}", flush=True)

    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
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
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            lr_backbone=args.lr_backbone,
            lr_adapter=args.lr_adapter,
        )
        results.append(res)

    d0_nll = next((r["final"]["ar_ans_nll"] for r in results if r["variant"] == "D0_ar_only"), None)
    print("\n=== PoC-D6b Summary ===", flush=True)
    for r in results:
        f = r["final"]
        gain = f"{(d0_nll - f['ar_ans_nll']):+.4f}" if d0_nll is not None else "n/a"
        print(
            f"  {r['variant']:22s} | ar_ans={f['ar_ans_nll']:.4f} (gain_vs_D0={gain}) | "
            f"ablΔ={f['ablation_delta']:+.4f} | diff_ans={f['diff_ans_nll']:.4f} | "
            f"EN={f['ar_en']:.3f} RU={f['ar_ru']:.3f} CS={f['ar_cs']:.3f} | gate={r['final_gate']:.4f}",
            flush=True,
        )

    out_path = Path(args.out_json)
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
    print(f"[PoC-D6b] saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
