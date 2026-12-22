<!-- created: 2026-12-22 -->
<!-- status: accepted -->
# ADR 175: Plan D Variant B v4 & PoC-D6/D6b/D6c: B3_error_assessor, Per-Sequence Masking, and Verified Core->AR Cross-Attention Bridge (D4a/D4b)

**Status**: accepted  
**Date**: 2026-12-22  
**Git Commit**: `baf44ca` (branch: `main`)  
**Author**: Bogdan Buliakov  
**Environment**: Python 3.12.13, Windows 11 (ki-manager v2.4.0.dev3)  

## Context and Problem
Аудит чекпоинта planD_smoke05b_v3 (step=13,377, 438.3M токенов, Tekken 131K) выявил 3 критические архитектурно-тренинговые проблемы: (1) ARCH-1: ar_cond_proj в Stage 1 не использовался (prefix_cond=None), Core и AR учились как две независимые модели; (2) ARCH-2: безусловная полная маска mask=1.0 (10% батчей) упиралась в униграммный потолок энтропии (~8.3–8.8, top1=0%); (3) ARCH-3: CanvasAssessor обучался на тривиальном флаге mask_in (loss≈0.002, errAUC=0.439). Дополнительно требовалось проверить на реальном обученном чекпоинте, работает ли целевой мост Core (смысл/план) -> AR (текст без промпта) без вырождения в шорткат.

## Decisions Made
1. В Stage 1 (v4) внедрены: (a) B3_error_assessor (assess_target="core_error": masked BCE по on-policy ошибке argmax(logits_s1) != gold_s1 на mask_in=1, return_s1_errors в OutlierC2FLMHead + логирование assess_err_rate); (b) непрерывное per-sequence маскирование r ~ U(0.15, 0.90) без безусловного mask=1.0 (val_diff85 вместо val_diff100); (c) отключение неиспользуемого ar_cond_proj в Stage 1 (use_core_to_ar=False; find_unused_parameters=True в DDP сохранён из-за стохастического sc_proj на ~50% шагов). 2. Для Stage 2 зафиксирована целевая схема моста Core -> AR: скрытый/урезанный промпт в AR + размороженный Core (с aux diff_loss) + CrossAttnDraftAdapter с single-zero инициализацией (o_proj=normal(0, 0.02), gate=0.0) и ненулевым asym_mask_vec=randn*0.02. Анти-шорткат вариант D4b_plan_only_kv_joint (AR видит только core_out[:, split:]) подтверждён как рабочая схема сжатия промпта в план ответа.

## Consequences
Положительные: (1) CanvasAssessor в продакшене (smoke05b_v4, 229.4M tok) достиг pooled errAUC=0.893 (CS=0.916, rem@20=0.794 при base_err=0.259, >3× к случайному) вместо бесполезного 0.439. (2) Устранены пустые батчи mask=1.0 и мёртвый параметр ar_cond_proj в Stage 1; CS уже к 7k шагов (229M tok) обошёл v3 (438M tok) по val_ppl (5.5 vs 6.1) и unseen AR top1/top5 (71.9%/92.2% vs 67.2%/89.1%). (3) В PoC-D6c (5k шагов, 21.4M tok) доказана жизнеспособность целевой архитектуры без шортката среднего смещения: D4a дал ablF=+0.0937, swpF=+0.0829 (88.5%), ablE=+0.5256, swpE=+0.4961 (94.4%); анти-шорткат D4b (только core_out[:, split:]) сохранил 84.4% полного вклада (ablF=+0.0791, ablE=+0.4226, swpE=+0.2967) при разнице всего +0.0160 nat к D4a. Ограничения: (1) Потеря ~30% тонких деталей промпта в бутылочном горлышке одного слоя Cross-Attention (D4b vs D4a) — обе кривые к шагу 5000 ещё не вышли на плато. (2) EN/RU по-прежнему требуют больше данных и реальной (не синтетической) Stage 0 / CLM инициализации. (3) B3 проверяет только ошибку Stage 1 (в v4 loss_s1 >> loss_s2) и не обучает детекцию уже заполненных ошибочных токенов без on-policy примеров.

## Alternatives Considered & Rejected
- B1_prefix_diff (40% prefix_suffix в Stage 1, PoC-D6): просадил diff m=0.30 на +0.475 (CS s1_acc 0.256->0.094) и взорвал full (8.38->9.61).
- B2_core_to_ar с mean_pool(core(x[:split])) (PoC-D6): нулевая новая информация при видимом промпте в AR (Data Processing Inequality, ablΔ=+0.005), деградация ar_nll (+0.231) и m30 (+0.287).
- D1/D3 future draft при видимом промпте в AR (PoC-D6b): после фикса инициализации оптимизатор сам закрыл ворота в gate->0.000, т.к. Core suffix draft слабее AR (7.68 vs 4.44).
- B4_head_fixed (L2-норм весов + bias вне scale, PoC-D6): дал чистые нормы (1.005/0.999), но ухудшил ar_nll (+0.033) — отложен.
- Замороженный Core в D4 (PoC-D6b v3): дал лишь ablΔ=+0.0316; для реального сжатия смысла Core должен быть разморожен с aux diff_loss.

## Invariants & Rules for AI
- [MUST] CanvasAssessor в Stage 1 использует target="core_error" (masked BCE строго на mask_in=1), а не входной флаг mask_in.
- [MUST] В Stage 1 не использовать безусловную полную маску mask=1.0; применять per-sequence r ~ U(0.15, 0.90) с гарантией >=1 замаскированного и >=1 якорного токена.
- [MUST NOT] Не использовать двойную нулевую инициализацию (o_proj=0 AND gate=0) в CrossAttnDraftAdapter — это точное градиентное седло (dL/dgate=0, dL/do_proj=0).
- [MUST NOT] Не подавать torch.zeros-вектор (asym_mask_vec) напрямую в RMSNorm под fp16 AMP — rsqrt(eps) даёт inf в backward и обнуляет шаги GradScaler.
- [MUST] Контролировать мост Core -> AR метрикой abl_swap (loss(wrong_prompt) - loss(true_cond)) отдельно на ранних (abl_early/swap_early) и поздних (abl_late) токенах ответа для детекции шорткатов.

## Scope & Affected Files
- `.serena/project.yml`
- `experiments/Plan D/checkpoints/planD_smoke05b_v3_checkpoints_train_metrics.jsonl`
- `experiments/Plan D/prepare_variant_b_shards.py`
- `experiments/Plan D/checkpoints/planD_smoke05b_v4_checkpoints_train_metrics.jsonl`
- `experiments/Plan D/exp_plan_d_poc6b.py`
- `experiments/Plan D/exp_plan_d_poc6c.py`
- `experiments/Plan D/output/exp_plan_d_poc6b2_results.json`
- `experiments/Plan D/output/exp_plan_d_poc6b_results.json`
- `experiments/Plan D/output/exp_plan_d_poc6b_v1_results.json`
- `experiments/Plan D/output/exp_plan_d_poc6c_d4a_results.json`
- `experiments/Plan D/output/exp_plan_d_poc6c_results.json`
- `experiments/Plan D/run_plan_d_poc6b_colab.py`
- `experiments/Plan D/run_plan_d_poc6c_colab.py`
- `scratch/basil-repo/`

## Verification
py_compile для outlier_c2f_lm_head.py, model_variant_b.py, train_variant_b.py; аудит planD_smoke05b_v4 (step=7000, pooled errAUC=0.893, rem@20=0.945); PoC-D6 (output/exp_plan_d_poc6_results.json); PoC-D6b v1/v2/v3 (output/exp_plan_d_poc6b_results.json); PoC-D6c 5000 steps (output/exp_plan_d_poc6c_d4a_results.json и output/exp_plan_d_poc6c_results.json).
