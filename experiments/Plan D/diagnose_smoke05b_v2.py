"""Deep diagnostic for Plan D Variant B smoke05b v2 checkpoint."""
from __future__ import annotations

import json
import sys
from pathlib import Path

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


def summarize_jsonl(jpath: Path) -> None:
    rows = [json.loads(l) for l in jpath.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"=== JSONL: {len(rows)} rows | step {rows[0]['step']} -> {rows[-1]['step']} | tokens={rows[-1]['tokens_seen']:,} ===")
    print("\n--- Last 3 train rows ---")
    for r in rows[-3:]:
        print(
            f"  step={r['step']} tok={r['tokens_seen']:,} "
            f"diff={r['loss_diff']} (p={r.get('loss_diff_partial')}, f={r.get('loss_diff_full')}) "
            f"ar={r['loss_ar']} ppl={r['ppl_ar']} assess={r['loss_assess']} "
            f"s1={r['loss_s1']} s2={r['loss_s2']} tail={r['tail_frac']} tps={r['tok_per_sec']}"
        )

    val_rows = [r for r in rows if "val_ar_en" in r]
    if val_rows:
        print(f"\n--- Val trajectory (first / mid / last of {len(val_rows)} evals) ---")
        picks = [val_rows[0], val_rows[len(val_rows) // 2], val_rows[-1]]
        for r in picks:
            print(
                f"  step={r['step']:5d} | "
                f"EN: ar={r['val_ar_en']:.3f} (ppl={r['val_ppl_en']:.1f}) d50={r['val_diff50_en']:.3f} d100={r['val_diff100_en']:.3f} | "
                f"RU: ar={r['val_ar_ru']:.3f} (ppl={r['val_ppl_ru']:.1f}) d50={r['val_diff50_ru']:.3f} d100={r['val_diff100_ru']:.3f} | "
                f"CS: ar={r['val_ar_cs']:.3f} (ppl={r['val_ppl_cs']:.1f}) d50={r['val_diff50_cs']:.3f} d100={r['val_diff100_cs']:.3f}"
            )

    cos_rows = [r["cluster_cos"] for r in rows if "cluster_cos" in r]
    if cos_rows:
        print(f"\n  cluster_cos: first={cos_rows[0]:.4f} -> last={cos_rows[-1]:.4f}")
    tps_vals = [r["tok_per_sec"] for r in rows if r["tok_per_sec"] > 13000]
    if tps_vals:
        print(f"  steady tok_per_sec: median={float(np.median(tps_vals)):.1f} | max={max(tps_vals):.1f}")


@torch.no_grad()
def inspect_weights_and_clusters(model: PlanDVariantBModel) -> None:
    print("\n=== Weights & Cluster Health ===")
    n_nan = sum(int(torch.isnan(p).sum().item()) for p in model.parameters())
    n_inf = sum(int(torch.isinf(p).sum().item()) for p in model.parameters())
    print(f"  NaN={n_nan} Inf={n_inf}")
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
        f"  W_tail <-> C_weight cos (2K): mean={all_cos.mean():.3f} | "
        f"p10={np.percentile(all_cos, 10):.3f} | p50={np.percentile(all_cos, 50):.3f} | p90={np.percentile(all_cos, 90):.3f}"
    )
    E_h = F.normalize(model.tok_emb.weight[head.head_ids].float(), dim=-1)
    W_h = F.normalize(head.W_head.float(), dim=-1)
    ew = (E_h * W_h).sum(dim=-1)
    print(f"  tok_emb <-> W_head cos: mean={ew.mean().item():.3f} | p50={ew.median().item():.3f}")
    # Norm diagnostics on core_to_lm & mask_vec
    print(f"  mask_vec norm={model.mask_vec.norm().item():.4f} | ar_norm_w mean={model.ar_norm.weight.mean().item():.4f} | core_norm_w mean={model.core_norm.weight.mean().item():.4f}")


@torch.no_grad()
def eval_mask_sweep(model: PlanDVariantBModel, data_dir: Path, device: torch.device) -> None:
    model.eval()
    shards = {
        "EN": ("shard_00000_en.bin", 10_000_000),
        "RU": ("shard_00006_ru.bin", 10_000_000),
        "CS": ("shard_00009_cs.bin", 10_000_000),
    }
    T = model.cfg.seq_len
    print("\n=== Diffusion Core Mask Sweep vs Leak-Free AR (real slices) ===")
    for lang, (fname, offset) in shards.items():
        arr = np.memmap(data_dir / fname, dtype="<u4", mode="r")
        seqs = np.stack([arr[offset + i * (T + 1) : offset + (i + 1) * (T + 1)].astype(np.int64) for i in range(2)], axis=0)
        batch = torch.from_numpy(seqs).to(device)
        x_ids, y_ids = batch[:, :T], batch[:, 1:]
        x_clean = model._encode_tokens_to_core(x_ids)

        # Leak-free AR baseline
        ar_h = model._run_causal_ar(x_ids, prefix_cond=None)
        l_ar, _ = model.lm_head.forward_loss(ar_h, y_ids)
        print(f"\n[{lang}] leak-free AR loss={l_ar.item():.4f} (ppl={np.exp(min(20, l_ar.item())):.1f})")

        for r in (0.05, 0.15, 0.30, 0.50, 0.85, 1.00):
            if r >= 1.0:
                mask_in = torch.ones((2, T), dtype=torch.bool, device=device)
            else:
                g = torch.Generator(device=device).manual_seed(123)
                mask_in = torch.rand((2, T), generator=g, device=device) < r
                if not mask_in.any():
                    mask_in[:, 0] = True
            x_masked = torch.where(mask_in.unsqueeze(-1), model.mask_vec.to(x_clean.dtype), x_clean)
            c0 = model._run_core(x_masked, prev_draft=None)
            c1 = model._run_core(x_masked, prev_draft=c0)
            diff_t = torch.where(mask_in, x_ids, torch.full_like(x_ids, -100))
            l0, _ = model.lm_head.forward_loss(F.normalize(model.core_to_lm(c0).float(), dim=-1), diff_t)
            l1, _ = model.lm_head.forward_loss(F.normalize(model.core_to_lm(c1).float(), dim=-1), diff_t)
            # Also check Top-1 accuracy on masked tokens using stage1 head+clusters (fast)
            print(f"  mask={r:.2f} (n={int(mask_in.sum().item()):4d}) | diff(no_sc)={l0.item():.4f} | diff(sc1)={l1.item():.4f}")


@torch.no_grad()
def test_fill_in_blank(model: PlanDVariantBModel, tok: Tokenizer, device: torch.device) -> None:
    print("\n=== Core Fill-in-the-Blank Test (1 masked word) ===")
    tests = [
        ("EN", "The capital of France is Paris and the capital of Germany is Berlin.", "Paris"),
        ("RU", "Столица Франции называется Париж, а столица России называется Москва.", "Париж"),
        ("CS", "def add(a, b):\n    return a + b\n", "return"),
    ]
    for lang, text, target_word in tests:
        ids = tok.encode(text).ids
        x_ids = torch.tensor([ids], dtype=torch.long, device=device)
        # Find token containing target_word
        pos = None
        for i, tid in enumerate(ids):
            if target_word.lower() in tok.decode([tid]).lower():
                pos = i
                break
        if pos is None:
            pos = len(ids) // 2
        x_clean = model._encode_tokens_to_core(x_ids)
        mask_in = torch.zeros_like(x_ids, dtype=torch.bool)
        mask_in[0, pos] = True
        x_m = torch.where(mask_in.unsqueeze(-1), model.mask_vec.to(x_clean.dtype), x_clean)
        c0 = model._run_core(x_m, prev_draft=None)
        c1 = model._run_core(x_m, prev_draft=c0)
        q = F.normalize(model.core_to_lm(c1[0, pos : pos + 1]).float(), dim=-1)
        _, top_ids = model.lm_head.topk_tokens(q, top_m=50, mode="raw_logit", k_out=5)
        preds = [tok.decode([int(t)]) for t in top_ids[0].tolist()]
        gold = tok.decode([ids[pos]])
        print(f"  [{lang}] gold={gold!r} | top5={preds}")


@torch.no_grad()
def generate_ar_samples(model: PlanDVariantBModel, tok: Tokenizer, device: torch.device) -> None:
    print("\n=== Leak-Free Greedy AR Generation Samples (no Core!) ===")
    prompts = [
        ("EN", "The history of artificial intelligence began in"),
        ("EN2", "In mathematics, a prime number is"),
        ("RU", "История искусственного интеллекта началась в"),
        ("RU2", "Столица Франции — это город"),
        ("CS", "```python\ndef fibonacci(n):\n"),
    ]
    for label, text in prompts:
        ids = tok.encode(text).ids
        x = torch.tensor([ids], dtype=torch.long, device=device)
        for _ in range(36):
            if x.shape[1] >= model.cfg.seq_len:
                break
            ar_h = model._run_causal_ar(x, prefix_cond=None)[:, -1, :]
            _, nxt_t = model.lm_head.topk_tokens(ar_h.float(), top_m=50, mode="raw_logit", k_out=1)
            nxt = int(nxt_t[0, 0].item())
            x = torch.cat([x, torch.tensor([[nxt]], dtype=torch.long, device=device)], dim=1)
            if nxt == 2:
                break
        print(f"\n[{label}] {tok.decode(x[0].tolist())!r}")


def main() -> None:
    ckpt_dir = ROOT / "experiments" / "Plan D" / "checkpoints"
    snap_path = ckpt_dir / "planD_smoke05b_v2_checkpoints_step_15000.pt"
    jsonl_path = ckpt_dir / "planD_smoke05b_v2_checkpoints_train_metrics.jsonl"
    stage0_dir = ROOT / "experiments" / "Plan D" / "output" / "stage0_tekken_v1"
    data_dir = ROOT / "experiments" / "Plan D" / "output" / "BEBLaDII-planD-Smoke05B-Data" / "data"

    summarize_jsonl(jsonl_path)

    s0 = json.loads((stage0_dir / "stage0_manifest.json").read_text(encoding="utf-8"))
    cfg = VariantBConfig(**PRESET_CONFIGS["variant_b"].to_dict())
    cfg.vocab_size = int(s0["tokenizer"]["vocab_size"])
    cfg.zca_dim = int(s0["zca_shape"][1])
    part = load_partition(stage0_dir / "outlier_c2f_partition.pt")
    zca = torch.load(stage0_dir / "s_bank_zca.pt", map_location="cpu", weights_only=False)["s_bank"]

    device = torch.device("cpu")
    model = PlanDVariantBModel(cfg=cfg, partition=part, s_bank_zca=zca).to(device)
    meta = load_portable_checkpoint(snap_path, model=model, strict=True)
    # Ensure float32 on CPU after loading fp16 snapshot
    model = model.float()
    print(f"\n=== Snapshot Meta ===\n  step={meta['global_step']} tokens_seen={meta['tokens_seen']:,} meta={meta['meta']}")

    inspect_weights_and_clusters(model)
    eval_mask_sweep(model, data_dir, device)
    tok = Tokenizer.from_file(str(ROOT / "storage" / "components" / "tokenizer" / "tokenizer.json"))
    test_fill_in_blank(model, tok, device)
    generate_ar_samples(model, tok, device)


if __name__ == "__main__":
    main()
