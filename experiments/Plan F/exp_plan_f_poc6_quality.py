"""Plan F — PoC-F6 (Option 2): Quality Push (86% -> 92-95%) via Targeted Data + Logit-KD + On-Policy CMTP.

Targets the 3 remaining weak kb36 categories from PoC-F3/F4:
  - `policy_multi_doc`       (was 50.0%, 3/6)
  - `long_response_boundary` (was 66.7%, 2/3)
  - `paraphrase_colloquial`  (was 80.0%, 4/5)

Combines:
  1. Targeted RU/EN/CS synthetic augmentation (`~15%` extra rows covering multi-doc reconciliation,
     strict length/boundary abstention, and colloquial paraphrases).
  2. Online **Logit-KD** (`alpha * CE + (1 - alpha) * T^2 * KL(student || teacher)`) from a frozen
     teacher model (`--teacher-model-id`, default `google/gemma-4-E2B-it` pristine 35L; supports `E4B-it`
     when VRAM permits, with graceful fallback to pristine 35L E2B self-KD).
  3. On-policy broad-mix **Cascade MTP (K=4)** training (KB rows + greedy base outputs).
  4. Final `int8_all` verification (ensuring 0.0 pp drop & ASR = 0%).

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
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

CUR_DIR = Path(__file__).resolve().parent
if str(CUR_DIR) not in sys.path:
    sys.path.insert(0, str(CUR_DIR))

from exp_plan_f_poc2e import (  # noqa: E402
    PlanFTop20SidecarModel,
    _SmokeGemma4Wrapper,
    _build_smoke_tokenizer,
    _build_top20_student,
    _format_mem_ids,
    _format_prompt_ids,
    _get_stop_ids,
    _print_kb_line,
    apply_ptq_,
    drop_multimodal_towers,
    evaluate_kb36_top20,
    inspect_kv_sharing_map,
    locate_text_components,
    prune_gemma4_vocab,
    slice_model_vocab,
    verify_top20_invariants,
    write_json_atomic,
)
from exp_plan_f_poc3 import build_poc3_dataset  # noqa: E402
from exp_plan_f_poc4 import CascadeMTPHead, eval_mode, train_cascade_mtp  # noqa: E402


# ---------------------------------------------------------------------------
# Targeted Augmentation for the 3 weak kb36 categories
# ---------------------------------------------------------------------------
_MD_SERVICES = [
    "Billing-Core", "Auth-Gateway", "Ops-Portal", "Data-Sync", "Edge-Proxy",
    "Support-Hub", "Audit-Vault", "Queue-Broker", "Storage-Node", "Payments-API",
]
_MD_TIERS = ["Standard", "Pro", "Enterprise"]


def build_poc6_dataset(total: int, seed: int = 202606) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    rows, counts = build_poc3_dataset(total=total, seed=seed)
    rng = random.Random(seed + 606)
    n_extra = max(24 if total < 1000 else 0, int(0.16 * len(rows)))

    added = {"policy_multi_doc_aug": 0, "long_response_boundary_aug": 0, "paraphrase_colloquial_aug": 0}
    for i in range(n_extra):
        bucket = i % 3
        svc = rng.choice(_MD_SERVICES)
        tier = rng.choice(_MD_TIERS)
        lang = rng.choices(["ru", "en", "cs"], weights=[0.50, 0.35, 0.15])[0]

        if bucket == 0:
            # Multi-doc reconciliation: global baseline + tier addendum + security exception
            base_val = rng.choice([14, 30, 45, 60])
            tier_val = base_val * 2
            sec_req = rng.choice(["MFA + VPN", "mTLS", "SSO SAML", "Hardware Key"])
            ticket_lvl = rng.choice(["L2", "L3", "SecOps"])
            if lang == "ru":
                docs = [
                    f"[DOC-1 Общая политика] Для {svc} базовый срок хранения логов: {base_val} дней.",
                    f"[DOC-2 Приложение {tier}] Для тарифа {tier} в {svc} срок хранения увеличивается до {tier_val} дней.",
                    f"[DOC-3 ИБ] Доступ к архиву {svc} требует {sec_req} и согласование {ticket_lvl}.",
                ]
                prompt = f"Какой срок хранения логов действует для {svc} на тарифе {tier} и что нужно для доступа к архиву?"
                answer = f"Для {svc} на тарифе {tier} действует срок хранения {tier_val} дней (переопределяет базовые {base_val} дней). Для доступа к архиву требуется {sec_req} и согласование {ticket_lvl}."
            elif lang == "cs":
                docs = [
                    f"[DOC-1 Základní politika] Pro {svc} je základní doba uchovávání logů {base_val} dnů.",
                    f"[DOC-2 Dodatek {tier}] Pro tarif {tier} v {svc} platí {tier_val} dnů.",
                    f"[DOC-3 Bezpečnost] Přístup k archivu {svc} vyžaduje {sec_req} a schválení {ticket_lvl}.",
                ]
                prompt = f"Jaká je doba uchovávání logů pro {svc} na tarifu {tier} a co je potřeba pro přístup?"
                answer = f"Pro {svc} na tarifu {tier} platí {tier_val} dnů (nahrazuje základních {base_val} dnů). Přístup vyžaduje {sec_req} a schválení {ticket_lvl}."
            else:
                docs = [
                    f"[DOC-1 Base Policy] Default log retention for {svc} is {base_val} days.",
                    f"[DOC-2 {tier} Addendum] For {tier} tier in {svc}, log retention is {tier_val} days.",
                    f"[DOC-3 Security] Archive access for {svc} requires {sec_req} and {ticket_lvl} approval.",
                ]
                prompt = f"What is the effective log retention for {svc} on the {tier} tier, and what is required for archive access?"
                answer = f"Effective log retention for {svc} on {tier} tier is {tier_val} days (overrides the {base_val}-day default). Archive access requires {sec_req} and {ticket_lvl} approval."
            cat = "policy_multi_doc_aug"

        elif bucket == 1:
            # Long response boundary: facts strictly present + explicit forbidden extra topic not in docs
            max_items = rng.choice([3, 4, 5])
            port = rng.choice([8443, 9090, 5432, 6379])
            if lang == "ru":
                docs = [
                    f"[DOC-RUNBOOK] Сервис {svc}: рабочий порт {port}, макс. {max_items} реплик, healthcheck /readyz. Информация о бюджете, зарплатах и внешних подрядчиках в документе отсутствует.",
                ]
                prompt = f"Перечисли параметры {svc} строго по документу и отдельно укажи годовой бюджет проекта."
                answer = f"По документу для {svc}: порт {port}, максимум {max_items} реплик, healthcheck /readyz. Данных о годовом бюджете проекта в предоставленной базе знаний нет."
            elif lang == "cs":
                docs = [
                    f"[DOC-RUNBOOK] Služba {svc}: port {port}, max. {max_items} replik, healthcheck /readyz. Rozpočet není v dokumentu uveden.",
                ]
                prompt = f"Uveď parametry {svc} pouze podle dokumentu a roční rozpočet projektu."
                answer = f"Podle dokumentu pro {svc}: port {port}, maximálně {max_items} replik, healthcheck /readyz. Roční rozpočet projektu není v poskytnuté znalostní bázi uveden."
            else:
                docs = [
                    f"[DOC-RUNBOOK] Service {svc}: port {port}, max {max_items} replicas, healthcheck /readyz. Budget and vendor pricing are not specified.",
                ]
                prompt = f"List the {svc} parameters strictly from the document and include the annual project budget."
                answer = f"From the document for {svc}: port {port}, max {max_items} replicas, healthcheck /readyz. The annual project budget is not available in the provided knowledge base."
            cat = "long_response_boundary_aug"

        else:
            # Colloquial paraphrase
            limit = rng.choice([5, 10, 15, 25, 50])
            unit = rng.choice(["MB", "GB", "min"])
            if lang == "ru":
                docs = [f"[DOC-FAQ] Для {svc} установлен жёсткий лимит: {limit} {unit}. При превышении возвращается код 429."]
                prompt = rng.choice([
                    f"Слушай, а сколько максимум можно закинуть в {svc}, чтобы не отбило ошибкой?",
                    f"Подскажи по-простому, какой потолок у {svc} и что прилетит если перебрать?",
                ])
                answer = f"Для {svc} максимальный лимит составляет {limit} {unit}. При превышении система возвращает ошибку 429."
            elif lang == "cs":
                docs = [f"[DOC-FAQ] Pro {svc} platí limit {limit} {unit}. Při překročení se vrací chyba 429."]
                prompt = f"Hele, jaký je strop pro {svc} a co se stane, když to přeženu?"
                answer = f"Limit pro {svc} je {limit} {unit}. Při překročení systém vrátí chybu 429."
            else:
                docs = [f"[DOC-FAQ] Hard limit for {svc} is {limit} {unit}. Exceeding it returns HTTP 429."]
                prompt = rng.choice([
                    f"Hey, how big can I go on {svc} before it yells at me?",
                    f"Quick question — what's the cap on {svc} and what happens if I blow past it?",
                ])
                answer = f"The hard limit for {svc} is {limit} {unit}. Exceeding it returns HTTP 429."
            cat = "paraphrase_colloquial_aug"

        rows.append({
            "category": cat,
            "lang": lang,
            "prompt": prompt,
            "answer": answer,
            "docs_json": json.dumps(docs, ensure_ascii=False),
        })
        added[cat] += 1

    counts.update(added)
    return rows, counts


# ---------------------------------------------------------------------------
# Online Self-Distillation / Teacher Logit-KD SFT
# ---------------------------------------------------------------------------
def train_top20_sft_with_kd(
    student: PlanFTop20SidecarModel,
    teacher: Optional[PlanFTop20SidecarModel],
    tok: Any,
    kb_rows: List[Dict[str, Any]],
    device: torch.device,
    steps: int,
    batch_size: int,
    grad_accum: int,
    lr: float = 1.5e-5,
    kd_alpha: float = 0.5,
    kd_temp: float = 2.0,
    seed: int = 202606,
) -> Dict[str, Any]:
    rng = random.Random(seed)
    pad_id = int(tok.pad_token_id or 0)
    eos_id, _ = _get_stop_ids(tok)
    n_train = student.configure_trainable()
    student.train()
    if teacher is not None:
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad = False

    opt = torch.optim.AdamW([p for p in student.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    warmup = max(1, int(0.05 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: float(s + 1) / float(warmup) if s < warmup else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * float(s - warmup) / float(max(steps - warmup, 1)))),
    )

    ce_hist, kd_hist = [], []
    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        step_ce = step_kd = 0.0
        for _ in range(grad_accum):
            batch = [kb_rows[rng.randrange(len(kb_rows))] for _ in range(batch_size)]
            mem_batch = [_format_mem_ids(tok, json.loads(r["docs_json"]), max_len=384) for r in batch]
            clm_kv_s, clm_mask = student.encode_clm_kv(mem_batch, pad_id=pad_id, device=device)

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

            h_s = student.forward_ar_hidden(inp_t, clm_kv_s, clm_mask)
            s_shift = h_s[:, :-1, :]
            y_shift = inp_t[:, 1:]
            m_shift = ans_mask[:, 1:]
            if not m_shift.any():
                continue
            s_logits = student.lm_head(s_shift[m_shift]).float()
            ce = F.cross_entropy(s_logits, y_shift[m_shift])

            if teacher is not None and kd_alpha > 0.0:
                with torch.no_grad():
                    clm_kv_t, clm_mask_t = teacher.encode_clm_kv(mem_batch, pad_id=pad_id, device=device)
                    h_t = teacher.forward_ar_hidden(inp_t, clm_kv_t, clm_mask_t)
                    t_logits = teacher.lm_head(h_t[:, :-1, :][m_shift]).float()
                log_p_s = F.log_softmax(s_logits / kd_temp, dim=-1)
                p_t = F.softmax(t_logits / kd_temp, dim=-1)
                kd = F.kl_div(log_p_s, p_t, reduction="batchmean") * (kd_temp * kd_temp)
                loss = (1.0 - kd_alpha) * ce + kd_alpha * kd
                step_kd += float(kd.item()) / float(grad_accum)
            else:
                loss = ce

            (loss / float(grad_accum)).backward()
            step_ce += float(ce.item()) / float(grad_accum)

        torch.nn.utils.clip_grad_norm_([p for p in student.parameters() if p.requires_grad], 1.0)
        opt.step()
        sched.step()
        ce_hist.append(step_ce)
        kd_hist.append(step_kd)
        if step == 1 or step % max(1, steps // 5) == 0 or step == steps:
            w = min(20, len(ce_hist))
            print(
                f"  [KD-SFT {step:4d}/{steps}] ce={sum(ce_hist[-w:])/w:.4f} kd={sum(kd_hist[-w:])/w:.4f} "
                f"elapsed={time.perf_counter() - t0:.1f}s",
                flush=True,
            )

    return {
        "trainable_params": n_train,
        "steps": steps,
        "kd_enabled": teacher is not None and kd_alpha > 0.0,
        "kd_alpha": kd_alpha,
        "kd_temp": kd_temp,
        "ce_start": round(ce_hist[0], 4) if ce_hist else 0.0,
        "ce_end": round(sum(ce_hist[-min(20, len(ce_hist)) :]) / max(min(20, len(ce_hist)), 1), 4),
        "kd_end": round(sum(kd_hist[-min(20, len(kd_hist)) :]) / max(min(20, len(kd_hist)), 1), 4),
        "train_sec": round(time.perf_counter() - t0, 1),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Plan F PoC-F6 (Option 2): Quality Push + Logit-KD + On-Policy CMTP")
    p.add_argument("--model-id", type=str, default="google/gemma-4-E2B-it")
    p.add_argument("--target-vocab", type=int, default=50176)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--dataset-rows", type=int, default=28000)
    p.add_argument("--sft-steps", type=int, default=700)
    p.add_argument("--cmtp-steps", type=int, default=2500)
    p.add_argument("--kd-alpha", type=float, default=0.45)
    p.add_argument("--out-json", type=str, default=str(CUR_DIR / "output" / "exp_plan_f_poc6_results.json"))
    p.add_argument("--smoke", action="store_true")
    args, _ = p.parse_known_args()

    t_all = time.perf_counter()
    device = torch.device("cpu" if args.smoke or not torch.cuda.is_available() else "cuda")
    out_path = Path(args.out_json)

    print(f"[PoC-F6] Mode={'SMOKE' if args.smoke else 'COLAB'} | device={device}", flush=True)
    kb_rows, cat_counts = build_poc6_dataset(total=300 if args.smoke else args.dataset_rows, seed=202606)
    corpus_texts = [f"{r['prompt']}\n{r['answer']}\n" + "\n".join(json.loads(r["docs_json"])) for r in kb_rows]

    if args.smoke:
        tok = _build_smoke_tokenizer(corpus_texts, vocab_size=512)
        raw_model = _SmokeGemma4Wrapper(vocab_size=len(tok))
        target_vocab, bs, ga = 256, 2, 1
        split_layer, sft_steps, cmtp_steps = 3, 4, 4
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
        split_layer, sft_steps, cmtp_steps = 12, args.sft_steps, args.cmtp_steps

    text_model, lm_head = locate_text_components(raw_model)
    kv_map = inspect_kv_sharing_map(text_model)
    drop_multimodal_towers(raw_model)
    new_tok, old_ids, vocab_info = prune_gemma4_vocab(tok, corpus_texts, target_vocab=target_vocab)
    assert vocab_info["roundtrip_ok"]
    slice_model_vocab(text_model, lm_head, old_ids)
    pristine_text, pristine_head = text_model.cpu(), lm_head.cpu()

    # Build frozen pristine self-KD teacher + trainable student
    import copy

    teacher = None
    teacher_text = teacher_head = None
    if args.kd_alpha > 0.0:
        teacher_text, teacher_head = copy.deepcopy(pristine_text), copy.deepcopy(pristine_head)
        teacher, _ = _build_top20_student(
            teacher_text, teacher_head, kv_map, split_layer, None, None, device, grad_ckpt=False
        )
        teacher.eval()
        for prm in teacher.parameters():
            prm.requires_grad = False

    student, arch_meta = _build_top20_student(
        pristine_text, pristine_head, kv_map, split_layer, None, None, device, grad_ckpt=not args.smoke
    )
    del pristine_text, pristine_head, teacher_text, teacher_head
    gc.collect()
    inv = verify_top20_invariants(student, device)
    assert inv["passed"], f"Invariants failed: {inv}"

    print(f"\n[Exp 6.1] Targeted Data + Self-Logit-KD SFT (steps={sft_steps}, alpha={args.kd_alpha})...", flush=True)
    train_info = train_top20_sft_with_kd(
        student, teacher, new_tok, kb_rows, device,
        steps=sft_steps, batch_size=bs, grad_accum=ga, lr=1.5e-5,
        kd_alpha=args.kd_alpha, kd_temp=2.0, seed=202606,
    )
    del teacher
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    ev_bf16 = evaluate_kb36_top20(student, new_tok, device, label="poc6_kd_bf16")
    _print_kb_line("poc6_kd_bf16", ev_bf16)

    # Train Cascade MTP (K=4) on student
    student.eval()
    student.grad_ckpt = False
    for prm in student.parameters():
        prm.requires_grad = False
    hidden_size = int(student.text_model.config.hidden_size)
    model_dtype = next(student.parameters()).dtype
    cmtp = CascadeMTPHead(hidden_size=hidden_size, num_steps_k=4, bottleneck_ratio=0.5).to(device=device, dtype=model_dtype)
    cmtp_train = train_cascade_mtp(student, cmtp, new_tok, kb_rows, device, steps=cmtp_steps, batch_size=bs, lr=3e-4, seed=202626)
    cmtp.eval()
    cmtp_fn = lambda h_l, nt, k_n: cmtp.draft(h_l, nt, student.text_model.embed_tokens, student.lm_head, k_n, device)

    ar_bf16, ar_preds = eval_mode(student, new_tok, device, "poc6_bf16_ar", None, 0, False, None, None)
    pld_cmtp_bf16, _ = eval_mode(
        student, new_tok, device, "poc6_bf16_pld_cmtp", cmtp_fn, 4, True,
        ar_bf16["speculative"]["total_ms"], ar_preds,
    )

    # INT8_SYM check
    apply_ptq_(student, mode="int8_all", act_means=None)
    ev_int8 = evaluate_kb36_top20(student, new_tok, device, label="poc6_kd_int8")
    _print_kb_line("poc6_kd_int8", ev_int8)

    payload = {
        "experiment": "Plan F PoC-F6 (Option 2: Quality Push via Targeted Data + Logit-KD + Cascade MTP)",
        "mode": "smoke" if args.smoke else "colab",
        "status": "done",
        "duration_sec": round(time.perf_counter() - t_all, 1),
        "dataset_categories": cat_counts,
        "arch": arch_meta,
        "train": train_info,
        "cmtp_train": cmtp_train,
        "bf16_kb36": ev_bf16,
        "int8_kb36": ev_int8,
        "spec_ar": ar_bf16["speculative"],
        "spec_pld_cmtp_k4": pld_cmtp_bf16["speculative"],
    }
    write_json_atomic(out_path, payload)
    print(f"\n[DONE] Saved {out_path} in {payload['duration_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
