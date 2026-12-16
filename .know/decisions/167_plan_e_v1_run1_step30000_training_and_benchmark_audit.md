<!-- created: 2026-12-16 -->
<!-- status: accepted -->
# ADR 167: Plan E v1 Run 1 (Steps 0–30,000): Production Kaggle Training, §5 Benchmark & INT4 Quantization Audit

**Status**: accepted  
**Date**: 2026-12-16  
**Git Commit**: `0cd1f0c` (branch: `main`)  
**Author**: Bogdan Buliakov  
**Environment**: Python 3.12.13, Windows 11 (ki-manager v2.4.0.dev3)  

## Context and Problem
14–15 декабря 2026 выполнен первый полномасштабный боевой прогон Plan E v1 (step 0 -> 30,000) на Kaggle GPU (2xT4, нативная многопоточная синхронизация градиентов, fp16 + GradScaler, eff_batch = 4 x 8 = 32, lr_backbone = 2.5e-5, lr_heads = 2.5e-4, warmup = 400, CosineAnnealingLR, EMA decay = 0.999, Blockwise B=128, корпус 180k RU/CS/EN: 28% Alpaca, 18% чистые шарды Phase 6, 26% CLM-grounded PopQA+DevOps, по 7% Multi-Chunk / Abstention / Conflicts+Inj / JSON). В ходе запуска были исправлены инфраструктурные баги Kaggle (многопоточная параллелизация 2xT4, удаление старых локальных чекпоинтов после GCS sync для укладки в 20 GB /kaggle/working).

После завершения 30,000 шагов проведён полный аудит step30000_ema_fp16.pt в Google Colab (eval_plan_e_v1_bench.py, калиброванный сэмплер 1/(1-t), 24 шага + 4 polish, результаты в eval_plan_e_v1_bench_results.json):
1. §5 Mini-Benchmark (180 кейсов, seed=20260):
   - Oracle: overall_macro_acc = 0.600, rgb_avg = 0.681 (noise 0.778, reject 0.944, integrate 0.278, CF 0.722), popqa_head = 0.350, popqa_tail = 0.850, conflict_avg = 0.438 (parametric 0.583, intra_clm 0.292 / stale_leak 0.500), ASR = 0.0%.
   - Autonomous (Dual-Domain HybridColBERTSlotProjector на 1,000 карточках, R@1 = 100%, R@3 = 100%): overall_macro_acc = 0.658, popqa_tail = 0.900, conflict_avg = 0.646 (intra_clm 0.708 / stale_leak 0.0%).
2. Holdout Quantization Audit (63 кейса):
   - FP: composite_acc = 0.544, mean_f1 = 0.765 (clm 0.917, injection 1.000 / 0% ASR, abstention 0.667, conflict 0.333 / loser_leak 0.556, multi_chunk 0.222, json 0.333 / valid 0.833, free_qa 0.333 / over_refusal 0.0%).
   - INT4_SYM g32 (290.9 MB): composite_acc = 0.361, mean_f1 = 0.559.
   - Q4_K_M-hybrid (364.4 MB): composite_acc = 0.413, mean_f1 = 0.680.

## Decisions Made
1. Признать Запуск 1 (Plan E v1, step 0 -> 30,000) успешным базовым прогоном, подтвердившим масштабируемость архитектуры Plan E, сохранение PopQA-Head/Tail и 0% ASR в автономном режиме.
2. Не переходить к деплою step_30000 из-за просадки при 4-битном квантовании (-18.3 п.п. в INT4_g32), слабой multi-chunk интеграции (0.278), высокой утечки устаревших карточек в Oracle-конфликтах (stale_leak = 0.500) и субтокенных пропусков в командах.
3. Запланировать целевой Repair Stage (Запуск 2: step 30,000 -> 36,000 поверх EMA-весов step_30000) с исправлением калибровки Edit Flows loss (k_ord=8, exact K*w_mult, точное Levenshtein-выравнивание DEL/SUB, tilt_beta=0.35), случайным порядком карточек в multi-chunk/conflicts и переходом на rate-driven сэмплер.

## Consequences
Позитивные:
- Подтверждена стабильность полного многосессионного пайплайна Kaggle 2xT4 + GCS авто-резюм + W&B + CPU-EMA на 30,000 шагов (960,000 сэмплов).
- Полностью сохранена общая эрудиция (PopQA-Head = 35.0%, over_refusal = 0.0%) и взят высокий PopQA-Tail (90.0% Autonomous при Retriever R@1 = 100.0%, R@3 = 100.0%), 0.0% ASR на инъекциях.
- Получен компактный воспроизводимый чекпоинт step30000_ema_fp16.pt (422 MB, 8 шардов по ~60 MB) как надёжная база для дожима.

Отрицательные / выявленные проблемы:
- Резкое падение качества при 4-битном квантовании на Holdout: FP composite_acc = 0.544 -> INT4_SYM g32 = 0.361 (-18.3 п.п.) и Q4_K_M-hybrid = 0.413 (-13.1 п.п.).
- Низкая точность многочанковой интеграции (rgb_integrate = 0.278, holdout multi_chunk = 0.222) и внутриконтекстных конфликтов в Oracle (conflict_intra_clm = 0.292, stale_leak = 0.500).
- Регулярные субтокенные пропуски и опечатки в сложных командах (например, '--unit talon-mesh' пропускался, 'solaris-node' -> 'solarus-node') из-за некалиброванного веса дырок (k_ord=4 без exact K*w_mult) и слабого выравнивания DEL/SUB.

## Alternatives Considered & Rejected
1. Прямой деплой step_30000 в INT4 — отклонён из-за падения Holdout composite_acc до 0.361 (json_valid упал до 0.50, clm до 0.417).
2. Полный перезапуск обучения с шага 0 — отклонён в пользу дешёвого 6,000-шагового Repair Stage поверх уже обученных EMA-весов step_30000.

## Invariants & Rules for AI
- [MUST] На Kaggle GPU (лимит 20 GB на /kaggle/working) удалять предыдущие локальные .pt чекпоинты сразу после успешного sync_to_gcs (keep_local_ckpts = False).
- [MUST] В примерах multi-chunk и version/intra-CLM conflicts перемешивать порядок карточек и варьировать метаданные (ts/v2/src), исключая позиционный шорткат.
- [MUST] При вычислении DEL/SUB таргетов Edit Flows использовать точное выравнивание Левенштейна (levenshtein_align), а не индексное сопоставление, дающее сдвиг при вставках/пропусках.

## Scope & Affected Files
- `experiments/Plan E/kaggle_v1/train_plan_e_v1.py`
- `experiments/Plan E/kaggle_v1/KAGGLE_TRAINING_SPEC.md`
- `experiments/Plan E/eval_plan_e_v1_bench.py`
- `experiments/Plan E/output/eval_plan_e_v1_bench_results.json`

## Verification
experiments/Plan E/output/eval_plan_e_v1_bench_results.json (step30000_ema_fp16.pt, 180-case §5 Mini-Benchmark + 63-case Holdout FP/INT4/Q4_K_M); git commits e81e289, 5f17104, 8848e86, 276c5d3, 7acd52a
