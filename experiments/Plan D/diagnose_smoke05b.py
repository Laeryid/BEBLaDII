"""Deep local diagnostic for Plan D Variant B 0.5B smoke-run checkpoint."""
from __future__ import annotations

import json
import math
import statistics as st
import sys
from pathlib import Path
from typing import Dict, List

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
    load_partition,
    load_portable_checkpoint,
)


def analyze_jsonl(jpath: Path) -> None:
    rows = [json.loads(l) for l in jpath.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"=== JSONL: {len(rows)} rows | step {rows[0]['step']} -> {rows[-1]['step']} | tokens={rows[-1]['tokens_seen']:,} ===")

    def _sum(label: str, sub: List[dict]) -> None:
        if not sub:
            return
        print(f"\n--- {label} (n={len(sub)}, steps {sub[0]['step']}..{sub[-1]['step']}) ---")
        for k in ("loss_total", "loss_diff", "loss_ar", "loss_s1", "loss_s2", "loss_assess", "ppl_ar", "tail_frac", "tok_per_sec"):
            vals = [r[k] for r in sub]
            print(f"  {k:12s}: first={vals[0]:8.4f} | last={vals[-1]:8.4f} | min={min(vals):8.4f} | med={st.median(vals):8.4f}")

    _sum("EN steady (5000..8350)", [r for r in rows if 5000 <= r["step"] <= 8350])
    _sum("RU steady (10500..12900)", [r for r in rows if 10500 <= r["step"] <= 12900])
    _sum("CS steady (14000..15200)", [r for r in rows if 14000 <= r["step"] <= 15200])
    print("\n--- Last 4 rows ---")
    for r in rows[-4:]:
        print(f"  step={r['step']} tok={r['tokens_seen']:,} diff={r['loss_diff']} ar={r['loss_ar']} ppl={r['ppl_ar']} tail={r['tail_frac']} cur={r['cursor']}")


@torch.no_grad()
def eval_diffusion_and_ar(model: PlanDVariantBModel, data_dir: Path, device: torch.device) -> None:
    model.eval()
    shards = {
        "EN": ("shard_00000_en.bin", 10_000_000),
        "RU": ("shard_00006_ru.bin", 10_000_000),
        "CS": ("shard_00009_cs.bin", 10_000_000),
    }
    T = model.cfg.seq_len
    B = 2
    print("\n=== Diagnostic: Diffusion Core vs AR Decoder (real held-out slices) ===")
    for lang, (fname, offset) in shards.items():
        arr = np.memmap(data_dir / fname, dtype="<u4", mode="r")
        seqs = np.stack([arr[offset + i * (T + 1) : offset + (i + 1) * (T + 1)].astype(np.int64) for i in range(B)], axis=0)
        batch = torch.from_numpy(seqs).to(device)
        x_ids, y_ids = batch[:, :T], batch[:, 1:]
        x_clean = model._encode_tokens_to_core(x_ids)

        print(f"\n[{lang}] ({fname} @ {offset:,})")
        for r in (0.20, 0.50, 0.85, 1.00):
            if r >= 1.0:
                mask_in = torch.ones((B, T), dtype=torch.bool, device=device)
            else:
                g = torch.Generator(device=device).manual_seed(123)
                mask_in = torch.rand((B, T), generator=g, device=device) < r
                if not mask_in.any():
                    mask_in[:, 0] = True

            x_masked = torch.where(mask_in.unsqueeze(-1), model.mask_vec.to(x_clean.dtype), x_clean)
            c0 = model._run_core(x_masked, prev_draft=None)
            c1 = model._run_core(x_masked, prev_draft=c0)

            diff_t = torch.where(mask_in, x_ids, torch.full_like(x_ids, -100))
            h0 = F.normalize(model.core_to_lm(c0).float(), dim=-1)
            h1 = F.normalize(model.core_to_lm(c1).float(), dim=-1)
            l0, _ = model.lm_head.forward_loss(h0, diff_t)
            l1, _ = model.lm_head.forward_loss(h1, diff_t)

            # Check AR with core_out vs zeroed core_out
            pos_ar = torch.arange(T, device=device).unsqueeze(0)
            ar_with = model.tok_emb(x_ids) + model.pos_emb_ar(pos_ar) + model.ar_cond_proj(c1)
            ar_zero = model.tok_emb(x_ids) + model.pos_emb_ar(pos_ar)
            for blk in model.ar_blocks:
                ar_with = blk(ar_with, is_causal=True)
                ar_zero = blk(ar_zero, is_causal=True)
            lar_w, _ = model.lm_head.forward_loss(F.normalize(model.ar_norm(ar_with).float(), dim=-1), y_ids)
            lar_0, _ = model.lm_head.forward_loss(F.normalize(model.ar_norm(ar_zero).float(), dim=-1), y_ids)

            print(
                f"  mask={r:.2f} | diff(no_sc)={l0.item():.4f} | diff(sc1)={l1.item():.4f} "
                f"| ar(with_core)={lar_w.item():.4f} | ar(no_core)={lar_0.item():.4f}"
            )


@torch.no_grad()
def inspect_weights_and_clusters(model: PlanDVariantBModel) -> None:
    print("\n=== Weights & OutlierC2FLMHead Cluster Health ===")
    n_nan = sum(int(torch.isnan(p).sum().item()) for p in model.parameters())
    n_inf = sum(int(torch.isinf(p).sum().item()) for p in model.parameters())
    print(f"  NaN params: {n_nan} | Inf params: {n_inf}")
    print(f"  tok_emb norm mean={model.tok_emb.weight.norm(dim=-1).mean().item():.4f} std={model.tok_emb.weight.norm(dim=-1).std().item():.4f}")
    print(f"  W_head  norm mean={model.lm_head.W_head.norm(dim=-1).mean().item():.4f}")
    print(f"  W_tail  norm mean={model.lm_head.W_tail_csr.norm(dim=-1).mean().item():.4f}")
    print(f"  C_wt    norm mean={model.lm_head.C_weight.norm(dim=-1).mean().item():.4f}")

    # Measure intra-cluster cosine of learned W_tail vs C_weight (first 2000 clusters)
    head = model.lm_head
    K_check = min(2000, head.n_clusters)
    C_n = F.normalize(head.C_weight[:K_check].float(), dim=-1)
    cos_vals = []
    for c in range(K_check):
        s, e = int(head.c_offsets[c]), int(head.c_offsets[c + 1])
        if e > s:
            W_n = F.normalize(head.W_tail_csr[s:e].float(), dim=-1)
            cos_vals.append((W_n @ C_n[c]).cpu().numpy())
    all_cos = np.concatenate(cos_vals)
    print(
        f"  Learned W_tail <-> C_weight cos (2K clusters): "
        f"mean={all_cos.mean():.3f} | p10={np.percentile(all_cos, 10):.3f} | "
        f"p50={np.percentile(all_cos, 50):.3f} | p90={np.percentile(all_cos, 90):.3f}"
    )

    # Also check alignment between tok_emb and W_head (since not weight-tied)
    E_h = F.normalize(model.tok_emb.weight[head.head_ids].float(), dim=-1)
    W_h = F.normalize(head.W_head.float(), dim=-1)
    ew_cos = (E_h * W_h).sum(dim=-1)
    print(f"  tok_emb <-> W_head cos (head tokens): mean={ew_cos.mean().item():.3f} | p50={ew_cos.median().item():.3f}")


@torch.no_grad()
def generate_samples(model: PlanDVariantBModel, tok: Tokenizer, device: torch.device) -> None:
    print("\n=== Greedy Generation Samples (AR + OutlierC2FLMHead top-50 raw_logit) ===")
    prompts = [
        ("EN", "The history of artificial intelligence began in"),
        ("RU", "История искусственного интеллекта началась в"),
        ("CS", "```python\ndef fibonacci(n):\n"),
    ]
    T_max = 36
    for lang, text in prompts:
        ids = tok.encode(text).ids
        x = torch.tensor([ids], dtype=torch.long, device=device)
        for _ in range(T_max):
            if x.shape[1] >= model.cfg.seq_len:
                break
            x_clean = model._encode_tokens_to_core(x)
            c = model._run_core(x_clean, prev_draft=None)
            pos = torch.arange(x.shape[1], device=device).unsqueeze(0)
            h = model.tok_emb(x) + model.pos_emb_ar(pos) + model.ar_cond_proj(c)
            for blk in model.ar_blocks:
                h = blk(h, is_causal=True)
            h_last = F.normalize(model.ar_norm(h[:, -1, :]).float(), dim=-1)
            _, next_toks = model.lm_head.topk_tokens(h_last, top_m=50, mode="raw_logit", k_out=1)
            nxt = int(next_toks[0, 0].item())
            x = torch.cat([x, torch.tensor([[nxt]], dtype=torch.long, device=device)], dim=1)
            if nxt == 2:  # </s>
                break
        print(f"\n[{lang}] {tok.decode(x[0].tolist())!r}")


def main() -> None:
    ckpt_dir = ROOT / "experiments" / "Plan D" / "checkpoints"
    ckpt_path = ckpt_dir / "planD_smoke05b_checkpoints_latest.pt"
    jsonl_path = ckpt_dir / "planD_smoke05b_checkpoints_train_metrics.jsonl"
    stage0_dir = ROOT / "experiments" / "Plan D" / "output" / "stage0_tekken_v1"
    data_dir = ROOT / "experiments" / "Plan D" / "output" / "BEBLaDII-planD-Smoke05B-Data" / "data"

    analyze_jsonl(jsonl_path)

    s0 = json.loads((stage0_dir / "stage0_manifest.json").read_text(encoding="utf-8"))
    cfg = VariantBConfig(**PRESET_CONFIGS["variant_b"].to_dict())
    cfg.vocab_size = int(s0["tokenizer"]["vocab_size"])
    cfg.zca_dim = int(s0["zca_shape"][1])

    part = load_partition(stage0_dir / "outlier_c2f_partition.pt")
    zca = torch.load(stage0_dir / "s_bank_zca.pt", map_location="cpu", weights_only=False)["s_bank"]

    device = torch.device("cpu")
    model = PlanDVariantBModel(cfg=cfg, partition=part, s_bank_zca=zca).to(device)
    meta = load_portable_checkpoint(ckpt_path, model=model, strict=True)
    print(f"\n=== Checkpoint Meta ===\n  stage={meta['stage']} step={meta['global_step']} tokens_seen={meta['tokens_seen']:,} cursor={meta['cursor']} meta={meta['meta']}")

    inspect_weights_and_clusters(model)
    eval_diffusion_and_ar(model, data_dir, device)
    tok = Tokenizer.from_file(str(ROOT / "storage" / "components" / "tokenizer" / "tokenizer.json"))
    generate_samples(model, tok, device)


if __name__ == "__main__":
    main()
