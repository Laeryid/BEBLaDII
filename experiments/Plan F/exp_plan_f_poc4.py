"""Plan F — PoC-F4: High-Speed Drafters (2500 steps) + Cascade MTP + Fixed-Loss EAGLE + Prompt-Lookup Hybrid.

Compares on frozen `top20_full` (split=12, ASR=0%, kb36=86.1%, INT8 drop=0.0 pp):
  1. `parallel_mtp_k4`  (9.4M, 2500 steps, CE + cos)
  2. `cascade_mtp_k4`   (~12.6M, DeepSeek-style lightweight sequential MTP WITHOUT attention, takes [h_{k-1}, emb(y_k)])
  3. `eagle_1layer_k4`  (21.2M, 2500 steps, FIXED loss: 1.0*CE + 0.5*cos + 0.1*smooth_l1 instead of L1-dominated)
  4. `PLD` (Prompt-Lookup Decoding) zero-cost n-gram lookup from KB `docs_ids` + generated prefix:
     standalone (`pld_only_k4`, `pld_only_k6`) and hybrid (`pld + <drafter>`).

Supports `--smoke` for fast CPU verification.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

CUR_DIR = Path(__file__).resolve().parent
if str(CUR_DIR) not in sys.path:
    sys.path.insert(0, str(CUR_DIR))

from plan_f_kb36 import (  # noqa: E402
    CANONICAL_ABSTENTION,
    build_assistant_kb_suite,
    grade_kb36_case,
    summarize_kb36,
)
from exp_plan_f_poc2e import (  # noqa: E402
    PlanFTop20SidecarModel,
    _SmokeGemma4Wrapper,
    _build_smoke_tokenizer,
    _build_top20_student,
    _format_mem_ids,
    _format_prompt_ids,
    _get_stop_ids,
    _print_kb_line,
    drop_multimodal_towers,
    evaluate_kb36_top20,
    inspect_kv_sharing_map,
    locate_text_components,
    prune_gemma4_vocab,
    slice_model_vocab,
    train_top20_sft,
    verify_top20_invariants,
    write_json_atomic,
)
from exp_plan_f_poc3 import (  # noqa: E402
    Eagle1LayerDrafter,
    ParallelMTPHead,
    build_poc3_dataset,
    prefill_for_speculative,
    rollback_state_,
    train_parallel_mtp,
    verify_packet,
)


# ---------------------------------------------------------------------------
# Exp 4.2: Attention-Free Cascade MTP (DeepSeek-V3 style sequential heads)
# ---------------------------------------------------------------------------
class CascadeMTPHead(nn.Module):
    """Lightweight sequential MTP without attention: h_k = norm_k(h_{k-1} + mlp_k(fc_k([h_{k-1}, emb(y_{k})])))."""

    def __init__(self, hidden_size: int, num_steps_k: int = 4, bottleneck_ratio: float = 0.5):
        super().__init__()
        self.num_steps_k = num_steps_k
        mid = max(64, int(hidden_size * bottleneck_ratio))
        self.fcs = nn.ModuleList([nn.Linear(hidden_size * 2, hidden_size, bias=False) for _ in range(num_steps_k)])
        self.mlps = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_size, mid, bias=False),
                nn.GELU(),
                nn.Linear(mid, hidden_size, bias=False),
            )
            for _ in range(num_steps_k)
        ])
        self.norms = nn.ModuleList([nn.RMSNorm(hidden_size) for _ in range(num_steps_k)])

    def step_k(self, h_prev: torch.Tensor, emb_tok: torch.Tensor, k_idx: int) -> torch.Tensor:
        fused = self.fcs[k_idx](torch.cat([h_prev, emb_tok], dim=-1))
        return self.norms[k_idx](fused + self.mlps[k_idx](fused))

    @torch.no_grad()
    def draft(
        self,
        h_last: torch.Tensor,
        next_tok: int,
        embed_tokens: nn.Module,
        lm_head: nn.Module,
        k_steps: int,
        device: torch.device,
    ) -> List[int]:
        drafts: List[int] = []
        h_cur = h_last
        tok_cur = next_tok
        for k_idx in range(min(k_steps, self.num_steps_k)):
            t_in = torch.tensor([[tok_cur]], dtype=torch.long, device=device)
            emb = embed_tokens(t_in)
            h_cur = self.step_k(h_cur, emb, k_idx)
            tok_cur = int(torch.argmax(lm_head(h_cur)[0, 0]).item())
            drafts.append(tok_cur)
        return drafts


def train_cascade_mtp(
    base: PlanFTop20SidecarModel,
    cmtp: CascadeMTPHead,
    tok: Any,
    kb_rows: List[Dict[str, Any]],
    device: torch.device,
    steps: int,
    batch_size: int,
    lr: float = 3e-4,
    seed: int = 202621,
) -> Dict[str, Any]:
    rng = random.Random(seed)
    pad_id = int(tok.pad_token_id or 0)
    eos_id, _ = _get_stop_ids(tok)
    base.eval()
    for p in base.parameters():
        p.requires_grad = False
    cmtp.to(device).train()

    opt = torch.optim.AdamW(cmtp.parameters(), lr=lr, weight_decay=0.01)
    warmup = max(1, int(0.05 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: float(s + 1) / float(warmup) if s < warmup else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * float(s - warmup) / float(max(steps - warmup, 1)))),
    )
    weights_k = [1.0, 0.8, 0.6, 0.45, 0.35, 0.25][: cmtp.num_steps_k]
    losses: List[float] = []
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        batch = [kb_rows[rng.randrange(len(kb_rows))] for _ in range(batch_size)]
        mem_batch = [_format_mem_ids(tok, json.loads(r["docs_json"]), max_len=384) for r in batch]
        clm_kv, clm_mask = base.encode_clm_kv(mem_batch, pad_id=pad_id, device=device)

        seqs, ans_starts = [], []
        for r in batch:
            p_ids = _format_prompt_ids(tok, r["prompt"])
            a_ids = tok.encode(r["answer"], add_special_tokens=False)[:144] + [eos_id]
            seqs.append((p_ids + a_ids)[:288])
            ans_starts.append(len(p_ids))

        max_l = max(len(s) for s in seqs)
        inp_t = torch.full((batch_size, max_l), pad_id, dtype=torch.long, device=device)
        ans_mask = torch.zeros((batch_size, max_l), dtype=torch.bool, device=device)
        for i, (s, st) in enumerate(zip(seqs, ans_starts)):
            inp_t[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            if st < len(s):
                ans_mask[i, st : len(s)] = True

        with torch.no_grad():
            h_base = base.forward_ar_hidden(inp_t, clm_kv, clm_mask).detach()
            tok_emb = base.text_model.embed_tokens(inp_t).detach()

        K = cmtp.num_steps_k
        if max_l <= K + 1:
            continue
        # Roll out K sequential steps starting from every valid position t
        h_cur = h_base[:, : -(K + 1), :]
        total_loss = torch.zeros((), device=device, dtype=torch.float32)
        n_terms = 0
        for k_idx in range(K):
            # Step k_idx uses tok_{t+1+k_idx} to predict tok_{t+2+k_idx}
            emb_in = tok_emb[:, 1 + k_idx : max_l - K + k_idx, :]
            y_tgt = inp_t[:, 2 + k_idx : max_l - K + k_idx + 1]
            h_tgt = h_base[:, 1 + k_idx : max_l - K + k_idx, :]
            m_tgt = ans_mask[:, 2 + k_idx : max_l - K + k_idx + 1]
            h_cur = cmtp.step_k(h_cur, emb_in, k_idx)
            if not m_tgt.any():
                continue
            hp_m = h_cur[m_tgt]
            ce = F.cross_entropy(base.lm_head(hp_m).float(), y_tgt[m_tgt])
            cos_l = (1.0 - F.cosine_similarity(hp_m.float(), h_tgt[m_tgt].float(), dim=-1)).mean()
            total_loss = total_loss + weights_k[k_idx] * (ce + 0.35 * cos_l)
            n_terms += 1

        if n_terms > 0:
            loss = total_loss / float(n_terms)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(cmtp.parameters(), 1.0)
            opt.step()
            sched.step()
            losses.append(float(loss.item()))

        if step == 1 or step % max(1, steps // 5) == 0 or step == steps:
            w = min(20, len(losses))
            print(f"  [CMTP  {step:4d}/{steps}] loss={sum(losses[-w:])/max(w,1):.4f} elapsed={time.perf_counter() - t0:.1f}s", flush=True)

    return {
        "params": int(sum(p.numel() for p in cmtp.parameters())),
        "steps": steps,
        "lr": lr,
        "loss_start": round(losses[0], 4) if losses else 0.0,
        "loss_end": round(sum(losses[-min(20, len(losses)) :]) / max(min(20, len(losses)), 1), 4),
        "train_sec": round(time.perf_counter() - t0, 1),
    }


def train_eagle_fixed_loss(
    base: PlanFTop20SidecarModel,
    eagle: Eagle1LayerDrafter,
    tok: Any,
    kb_rows: List[Dict[str, Any]],
    device: torch.device,
    steps: int,
    batch_size: int,
    lr: float = 3e-4,
    seed: int = 202623,
) -> Dict[str, Any]:
    """Fixed-loss EAGLE trainer: CE-primary (`1.0*CE + 0.5*cos + 0.05*smooth_l1`) + light rollout noise."""
    rng = random.Random(seed)
    pad_id = int(tok.pad_token_id or 0)
    eos_id, _ = _get_stop_ids(tok)
    base.eval()
    for p in base.parameters():
        p.requires_grad = False
    eagle.to(device).train()

    opt = torch.optim.AdamW(eagle.parameters(), lr=lr, weight_decay=0.01)
    warmup = max(1, int(0.05 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: float(s + 1) / float(warmup) if s < warmup else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * float(s - warmup) / float(max(steps - warmup, 1)))),
    )
    losses: List[float] = []
    ces: List[float] = []
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        batch = [kb_rows[rng.randrange(len(kb_rows))] for _ in range(batch_size)]
        mem_batch = [_format_mem_ids(tok, json.loads(r["docs_json"]), max_len=384) for r in batch]
        clm_kv, clm_mask = base.encode_clm_kv(mem_batch, pad_id=pad_id, device=device)

        seqs, ans_starts = [], []
        for r in batch:
            p_ids = _format_prompt_ids(tok, r["prompt"])
            a_ids = tok.encode(r["answer"], add_special_tokens=False)[:144] + [eos_id]
            seqs.append((p_ids + a_ids)[:288])
            ans_starts.append(len(p_ids))

        max_l = max(len(s) for s in seqs)
        inp_t = torch.full((batch_size, max_l), pad_id, dtype=torch.long, device=device)
        ans_mask = torch.zeros((batch_size, max_l), dtype=torch.bool, device=device)
        for i, (s, st) in enumerate(zip(seqs, ans_starts)):
            inp_t[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            if st < len(s):
                ans_mask[i, st : len(s)] = True

        with torch.no_grad():
            h_base = base.forward_ar_hidden(inp_t, clm_kv, clm_mask).detach()
            tok_emb = base.text_model.embed_tokens(inp_t).detach()

        if max_l <= 2:
            continue
        h_prev = h_base[:, :-2, :]
        # Small feature noise improves multi-step autoregressive robustness (EAGLE paper trick)
        noise = torch.randn_like(h_prev) * 0.05
        emb_next = tok_emb[:, 1:-1, :]
        h_tgt = h_base[:, 1:-1, :]
        y_tgt = inp_t[:, 2:]
        m_tgt = ans_mask[:, 2:]
        if not m_tgt.any():
            continue

        h_pred = eagle.forward_seq(h_prev + noise, emb_next)
        hp_m = h_pred[m_tgt]
        ht_m = h_tgt[m_tgt]
        yt_m = y_tgt[m_tgt]

        ce_loss = F.cross_entropy(base.lm_head(hp_m).float(), yt_m)
        feat_cos = (1.0 - F.cosine_similarity(hp_m.float(), ht_m.float(), dim=-1)).mean()
        feat_l1 = F.smooth_l1_loss(hp_m.float(), ht_m.float())
        loss = ce_loss + 0.5 * feat_cos + 0.05 * feat_l1

        loss.backward()
        torch.nn.utils.clip_grad_norm_(eagle.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(float(loss.item()))
        ces.append(float(ce_loss.item()))

        if step == 1 or step % max(1, steps // 5) == 0 or step == steps:
            w = min(20, len(losses))
            print(f"  [EAGLE {step:4d}/{steps}] loss={sum(losses[-w:])/w:.4f} ce={sum(ces[-w:])/w:.4f} cos={feat_cos.item():.3f} elapsed={time.perf_counter() - t0:.1f}s", flush=True)

    return {
        "params": int(sum(p.numel() for p in eagle.parameters())),
        "steps": steps,
        "lr": lr,
        "loss_start": round(losses[0], 4) if losses else 0.0,
        "loss_end": round(sum(losses[-min(20, len(losses)) :]) / max(min(20, len(losses)), 1), 4),
        "ce_end": round(sum(ces[-min(20, len(ces)) :]) / max(min(20, len(ces)), 1), 4),
        "train_sec": round(time.perf_counter() - t0, 1),
    }


# ---------------------------------------------------------------------------
# Exp 4.4: Zero-Cost Prompt-Lookup Decoding (PLD) from KB docs + generated prefix
# ---------------------------------------------------------------------------
def pld_lookup(haystack: Sequence[int], tail: Sequence[int], k_draft: int, max_ngram: int = 3, min_ngram: int = 2) -> Optional[List[int]]:
    """Find the most recent match of tail suffix (length max_ngram..min_ngram) in haystack and return up to k_draft following tokens."""
    h_len = len(haystack)
    t_len = len(tail)
    for n in range(min(max_ngram, t_len), min_ngram - 1, -1):
        needle = list(tail[-n:])
        for idx in range(h_len - n - 1, -1, -1):
            if list(haystack[idx : idx + n]) == needle:
                start = idx + n
                cand = list(haystack[start : start + k_draft])
                if cand:
                    return cand
    return None


@torch.no_grad()
def generate_speculative_v2(
    model: PlanFTop20SidecarModel,
    tok: Any,
    prompt: str,
    docs: Sequence[str],
    lang: str,
    device: torch.device,
    max_new_tokens: int,
    drafter_fn: Optional[Callable[[torch.Tensor, int, int], List[int]]],
    k_draft: int,
    use_pld: bool = False,
) -> Tuple[str, Dict[str, Any]]:
    t0 = time.perf_counter()
    if not docs:
        return CANONICAL_ABSTENTION.get(lang, CANONICAL_ABSTENTION["en"]), {
            "latency_ms": (time.perf_counter() - t0) * 1000.0,
            "draft_ms": 0.0,
            "verify_ms": 0.0,
            "tokens": 0,
            "verify_steps": 0,
            "accepted_draft": 0,
            "proposed_draft": 0,
            "pld_hits": 0,
        }

    _, stop_ids = _get_stop_ids(tok)
    state = prefill_for_speculative(model, tok, prompt, docs, device)
    mem_ids = _format_mem_ids(tok, docs, max_len=384)
    prompt_ids = _format_prompt_ids(tok, prompt)
    base_haystack = mem_ids + prompt_ids

    generated: List[int] = []
    verify_steps = accepted_draft = proposed_draft = pld_hits = 0
    draft_ms = verify_ms = 0.0

    while len(generated) < max_new_tokens:
        if state["next_tok"] in stop_ids:
            break
        cur_tok = state["next_tok"]
        rem = max_new_tokens - len(generated)
        if rem <= 1 or k_draft <= 0:
            generated.append(cur_tok)
            if len(generated) >= max_new_tokens:
                break
            tv0 = time.perf_counter()
            h_norm, logits = verify_packet(model, state, [cur_tok], device)
            verify_ms += (time.perf_counter() - tv0) * 1000.0
            state["cur_pos"] += 1
            state["h_last"] = h_norm[:, -1:, :]
            state["next_tok"] = int(torch.argmax(logits[0, -1]).item())
            verify_steps += 1
            continue

        k_now = min(k_draft, rem - 1)
        td0 = time.perf_counter()
        drafts: Optional[List[int]] = None
        if use_pld:
            tail = (generated + [cur_tok])[-4:]
            hay = base_haystack + generated
            drafts = pld_lookup(hay, tail, k_now, max_ngram=3, min_ngram=2)
            if drafts is not None:
                pld_hits += 1
        if drafts is None:
            if drafter_fn is not None:
                drafts = drafter_fn(state["h_last"], cur_tok, k_now)
            else:
                drafts = []
        draft_ms += (time.perf_counter() - td0) * 1000.0

        packet = [cur_tok] + drafts
        proposed_draft += len(drafts)

        tv0 = time.perf_counter()
        h_norm, logits = verify_packet(model, state, packet, device)
        verify_ms += (time.perf_counter() - tv0) * 1000.0
        verify_steps += 1

        n_match = 0
        hit_stop = False
        accepted_tokens = [cur_tok]
        for i in range(len(drafts)):
            pred_i = int(torch.argmax(logits[0, i]).item())
            if pred_i == drafts[i]:
                accepted_tokens.append(drafts[i])
                n_match += 1
                if drafts[i] in stop_ids:
                    hit_stop = True
                    break
            else:
                break

        accepted_draft += n_match
        stop_emitted = False
        for tid in accepted_tokens:
            if tid in stop_ids:
                stop_emitted = True
                break
            generated.append(tid)
            if len(generated) >= max_new_tokens:
                break
        if hit_stop or stop_emitted or len(generated) >= max_new_tokens:
            break

        bonus_tok = int(torch.argmax(logits[0, n_match]).item())
        keep_len = state["cur_pos"] + n_match + 1
        rollback_state_(state, keep_len)
        state["h_last"] = h_norm[:, n_match : n_match + 1, :]
        state["next_tok"] = bonus_tok

    if device.type == "cuda":
        torch.cuda.synchronize()
    total_ms = (time.perf_counter() - t0) * 1000.0
    return tok.decode(generated, skip_special_tokens=True).strip(), {
        "latency_ms": total_ms,
        "draft_ms": draft_ms,
        "verify_ms": verify_ms,
        "tokens": len(generated),
        "verify_steps": verify_steps,
        "accepted_draft": accepted_draft,
        "proposed_draft": proposed_draft,
        "pld_hits": pld_hits,
    }


def eval_mode(
    model: PlanFTop20SidecarModel,
    tok: Any,
    device: torch.device,
    label: str,
    drafter_fn: Optional[Callable[[torch.Tensor, int, int], List[int]]],
    k_draft: int,
    use_pld: bool,
    ar_ms: Optional[float],
    baseline_preds: Optional[Dict[str, str]],
) -> Tuple[Dict[str, Any], Dict[str, str]]:
    model.eval()
    suite = build_assistant_kb_suite()
    results, preds = [], {}
    tot_tokens = tot_steps = tot_acc = tot_prop = tot_pld = 0
    tot_ms = tot_draft_ms = tot_verify_ms = 0.0
    exact_matches = 0

    for c in suite:
        pred, st = generate_speculative_v2(
            model, tok, c["prompt"], c["docs"], c["lang"], device,
            max_new_tokens=int(c.get("max_len", 80)),
            drafter_fn=drafter_fn,
            k_draft=k_draft,
            use_pld=use_pld,
        )
        preds[c["id"]] = pred
        if baseline_preds is not None and pred == baseline_preds.get(c["id"]):
            exact_matches += 1
        results.append(grade_kb36_case(c, pred, st["latency_ms"]))
        if c["docs"]:
            tot_tokens += st["tokens"]
            tot_steps += st["verify_steps"]
            tot_acc += st["accepted_draft"]
            tot_prop += st["proposed_draft"]
            tot_pld += st["pld_hits"]
            tot_ms += st["latency_ms"]
            tot_draft_ms += st["draft_ms"]
            tot_verify_ms += st["verify_ms"]

    summary = summarize_kb36(results, label=label)
    tok_s = float(tot_tokens) / max(tot_ms / 1000.0, 1e-6)
    sp = (ar_ms / max(tot_ms, 1e-6)) if ar_ms is not None else 1.0
    spec = {
        "k_draft": k_draft,
        "use_pld": use_pld,
        "total_tokens": tot_tokens,
        "total_verify_steps": tot_steps,
        "mean_accepted_len": round(float(tot_tokens) / float(max(tot_steps, 1)), 3),
        "draft_accept_rate": round(float(tot_acc) / float(max(tot_prop, 1)), 4) if tot_prop > 0 else 0.0,
        "pld_hits": tot_pld,
        "total_ms": round(tot_ms, 1),
        "draft_ms": round(tot_draft_ms, 1),
        "verify_ms": round(tot_verify_ms, 1),
        "draft_time_share": round(tot_draft_ms / max(tot_ms, 1e-6), 4),
        "tok_per_sec": round(tok_s, 2),
        "speedup_vs_ar": round(sp, 3),
        "exact_match_count": exact_matches if baseline_preds is not None else len(suite),
        "total_cases": len(suite),
    }
    summary["speculative"] = spec
    print(
        f"  [{label:22s}] kb36={summary['overall_pass_rate']*100:5.1f}% | acc_len={spec['mean_accepted_len']:.2f} | "
        f"acc={spec['draft_accept_rate']*100:4.1f}% | pld={tot_pld:3d} | tok/s={tok_s:5.2f} | "
        f"speedup={sp:.2f}x | parity={spec['exact_match_count']}/{len(suite)}",
        flush=True,
    )
    return summary, preds


def main() -> None:
    p = argparse.ArgumentParser(description="Plan F PoC-F4: High-Speed Drafters + Cascade MTP + PLD Hybrid")
    p.add_argument("--model-id", type=str, default="google/gemma-4-E2B-it")
    p.add_argument("--target-vocab", type=int, default=50176)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--dataset-rows", type=int, default=28000)
    p.add_argument("--drafter-steps", type=int, default=2500)
    p.add_argument("--out-json", type=str, default=str(CUR_DIR / "output" / "exp_plan_f_poc4_results.json"))
    p.add_argument("--smoke", action="store_true", help="Fast CPU smoke test")
    args, _ = p.parse_known_args()

    t_all = time.perf_counter()
    device = torch.device("cpu" if args.smoke or not torch.cuda.is_available() else "cuda")
    out_path = Path(args.out_json)
    payload: Dict[str, Any] = {
        "experiment": "Plan F PoC-F4 (High-Speed Drafters: Parallel MTP vs Cascade MTP vs Fixed-Loss EAGLE + PLD Hybrid)",
        "mode": "smoke" if args.smoke else "colab",
        "model_id": args.model_id,
        "status": "running",
    }

    print(f"[PoC-F4] Mode={'SMOKE' if args.smoke else 'COLAB'} | device={device}", flush=True)
    kb_rows, cat_counts = build_poc3_dataset(total=300 if args.smoke else args.dataset_rows, seed=202609)
    corpus_texts = [f"{r['prompt']}\n{r['answer']}\n" + "\n".join(json.loads(r["docs_json"])) for r in kb_rows]

    if args.smoke:
        tok = _build_smoke_tokenizer(corpus_texts, vocab_size=512)
        raw_model = _SmokeGemma4Wrapper(vocab_size=len(tok))
        target_vocab, bs, ga = 256, 2, 1
        split_layer = 3
        base_steps, d_steps = 4, 4
        eagle_heads, eagle_kv, eagle_ff = 4, 2, 192
    else:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.model_id)
        try:
            from transformers import AutoModelForMultimodalLM

            raw_model = AutoModelForMultimodalLM.from_pretrained(args.model_id, torch_dtype=torch.bfloat16)
        except Exception:
            from transformers import AutoModelForCausalLM

            raw_model = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=torch.bfloat16)
        target_vocab, bs, ga = args.target_vocab, args.batch_size, args.grad_accum
        split_layer = 12
        base_steps, d_steps = 550, args.drafter_steps
        eagle_heads, eagle_kv, eagle_ff = 8, 4, 2048

    text_model, lm_head = locate_text_components(raw_model)
    kv_map = inspect_kv_sharing_map(text_model)
    drop_multimodal_towers(raw_model)
    new_tok, old_ids, vocab_info = prune_gemma4_vocab(tok, corpus_texts, target_vocab=target_vocab)
    assert vocab_info["roundtrip_ok"]
    slice_model_vocab(text_model, lm_head, old_ids)
    pristine_text, pristine_head = text_model.cpu(), lm_head.cpu()

    print(f"\n[Exp 4.0] Training frozen base top20_full (split={split_layer}, steps={base_steps})...", flush=True)
    base, arch_meta = _build_top20_student(
        pristine_text, pristine_head, kv_map, split_layer, None, None, device, grad_ckpt=not args.smoke
    )
    del pristine_text, pristine_head
    gc.collect()
    inv = verify_top20_invariants(base, device)
    assert inv["passed"], f"Invariants failed: {inv}"
    base_train = train_top20_sft(
        base, new_tok, kb_rows, device,
        steps=base_steps, batch_size=bs, grad_accum=ga, lr=1.5e-5, seed=202609,
    )
    base_ev = evaluate_kb36_top20(base, new_tok, device, label="base_top20_full")
    _print_kb_line("base_top20_full", base_ev)

    base.eval()
    base.grad_ckpt = False
    for p in base.parameters():
        p.requires_grad = False
    hidden_size = int(base.text_model.config.hidden_size)
    model_dtype = next(base.parameters()).dtype

    # Reference Baseline AR & PLD-only
    print("\n[Bench] Baseline AR & Prompt-Lookup (PLD) only...", flush=True)
    ar_ev, ar_preds = eval_mode(base, new_tok, device, "baseline_ar", None, 0, False, None, None)
    ar_ms = ar_ev["speculative"]["total_ms"]
    bench: Dict[str, Any] = {"baseline_ar": ar_ev["speculative"]}
    for pk in (4, 6):
        ev_p, _ = eval_mode(base, new_tok, device, f"pld_only_k{pk}", None, pk, True, ar_ms, ar_preds)
        bench[f"pld_only_k{pk}"] = ev_p["speculative"]

    # Exp 4.1: Parallel MTP (K=4, d_steps)
    print(f"\n[Exp 4.1] Training Parallel MTP (K=4, steps={d_steps})...", flush=True)
    mtp = ParallelMTPHead(hidden_size=hidden_size, num_heads_k=4, bottleneck_ratio=0.5).to(device=device, dtype=model_dtype)
    mtp_train = train_parallel_mtp(base, mtp, new_tok, kb_rows, device, steps=d_steps, batch_size=bs, lr=3e-4, seed=202611)
    mtp.eval()
    mtp_fn = lambda h_l, _nt, k_n: mtp.draft(h_l, base.lm_head, k_n)
    bench["parallel_mtp_k4"] = eval_mode(base, new_tok, device, "parallel_mtp_k4", mtp_fn, 4, False, ar_ms, ar_preds)[0]["speculative"]
    bench["pld_parallel_mtp_k4"] = eval_mode(base, new_tok, device, "pld+parallel_mtp_k4", mtp_fn, 4, True, ar_ms, ar_preds)[0]["speculative"]

    # Exp 4.2: Attention-Free Cascade MTP (K=4, d_steps)
    print(f"\n[Exp 4.2] Training Cascade MTP (K=4, attention-free, steps={d_steps})...", flush=True)
    cmtp = CascadeMTPHead(hidden_size=hidden_size, num_steps_k=4, bottleneck_ratio=0.5).to(device=device, dtype=model_dtype)
    cmtp_train = train_cascade_mtp(base, cmtp, new_tok, kb_rows, device, steps=d_steps, batch_size=bs, lr=3e-4, seed=202621)
    cmtp.eval()
    cmtp_fn = lambda h_l, nt, k_n: cmtp.draft(h_l, nt, base.text_model.embed_tokens, base.lm_head, k_n, device)
    bench["cascade_mtp_k4"] = eval_mode(base, new_tok, device, "cascade_mtp_k4", cmtp_fn, 4, False, ar_ms, ar_preds)[0]["speculative"]
    bench["pld_cascade_mtp_k4"] = eval_mode(base, new_tok, device, "pld+cascade_mtp_k4", cmtp_fn, 4, True, ar_ms, ar_preds)[0]["speculative"]

    # Exp 4.3: Fixed-Loss 1-layer EAGLE (K=4, K=6, d_steps)
    print(f"\n[Exp 4.3] Training Fixed-Loss 1-layer EAGLE (steps={d_steps})...", flush=True)
    eagle = Eagle1LayerDrafter(hidden_size=hidden_size, n_heads=eagle_heads, n_kv=eagle_kv, d_ff=eagle_ff).to(device=device, dtype=model_dtype)
    eagle_train = train_eagle_fixed_loss(base, eagle, new_tok, kb_rows, device, steps=d_steps, batch_size=bs, lr=3e-4, seed=202623)
    eagle.eval()
    eagle_fn = lambda h_l, nt, k_n: eagle.draft(h_l, nt, base.text_model.embed_tokens, base.lm_head, k_n, device)
    for ek in (4, 6):
        bench[f"eagle_k{ek}"] = eval_mode(base, new_tok, device, f"eagle_k{ek}", eagle_fn, ek, False, ar_ms, ar_preds)[0]["speculative"]
        bench[f"pld_eagle_k{ek}"] = eval_mode(base, new_tok, device, f"pld+eagle_k{ek}", eagle_fn, ek, True, ar_ms, ar_preds)[0]["speculative"]

    winner_name, winner_spec = max(bench.items(), key=lambda kv: kv[1]["speedup_vs_ar"])
    payload.update({
        "status": "done",
        "duration_sec": round(time.perf_counter() - t_all, 1),
        "dataset_categories": cat_counts,
        "arch": arch_meta,
        "invariants": inv,
        "base": {"train": base_train, "kb36": base_ev},
        "drafters_train": {
            "parallel_mtp_k4": mtp_train,
            "cascade_mtp_k4": cmtp_train,
            "eagle_1layer": eagle_train,
        },
        "speed_bench": bench,
        "winner": {"name": winner_name, **winner_spec},
    })
    write_json_atomic(out_path, payload)
    print(f"\n[DONE] Saved {out_path} | winner={winner_name} | speedup={winner_spec['speedup_vs_ar']:.2f}x | acc_len={winner_spec['mean_accepted_len']:.2f}", flush=True)


if __name__ == "__main__":
    main()
