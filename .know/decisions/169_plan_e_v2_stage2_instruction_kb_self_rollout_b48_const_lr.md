<!-- created: 2026-12-16 -->
<!-- status: accepted -->
# ADR 169: Plan E v2 Run 3 Preparation (Steps 36k–44k): Instruction-KB Dataset, Self-Rollout DAgger, Blockwise B=48 & Constant LR

**Status**: accepted  
**Date**: 2026-12-16  
**Git Commit**: `0cd1f0c` (branch: `main`)  
**Author**: Bogdan Buliakov  
**Environment**: Python 3.12.13, Windows 11 (ki-manager v2.4.0.dev3)  

## Context and Problem
На основании аудита step_36000 (ADR 168) выявлено, что дальнейший рост качества в роли ИИ-ассистента с базой инструкций блокируется четырьмя факторами:
1. Exposure bias в Edit Flows (обучение только на чистых/синтетических холстах без собственных ошибок модели -> заикание и циклы на инференсе).
2. Избыточная длина активного параллельного блока BLOCK_SIZE=128 для 438M модели (деградация нумерованных списков после 30–50 токенов).
3. Узкий синтетический корпус v1 (DevOps-only abstention/multi-chunk, единственный JSON-шаблон).
4. Затухание LR к концу косинусного расписания + баги сэмплера (t_cur=0.05, polish_steps=0) и weight_decay=0.01 на layernorm.

16 декабря 2026 подготовлен и опубликован на Kaggle (bogdanbuliakov/bebladii-plane-data) новый трилингвальный датасет BEBLaDII-planE-Data и создан полный пайплайн Plan E v2 (Stage 2: step 36,000 -> 44,000).

## Decisions Made
1. Создать и опубликовать на Kaggle новый трилингвальный датасет BEBLaDII-planE-Data (plan_e_instruction_kb_v2.parquet: 48,000 уникальных строк, 4.45 MB zstd Parquet, RU 18,977 / EN 18,759 / CS 10,264, 12+ бизнес- и ИТ-доменов, 7 категорий: sop_multistep 12k, policy_multi_doc 9.6k, hard_abstention 9.1k, version_conflict 5.3k, paraphrase_colloquial 4.8k, dynamic_json_tool 3.8k [100% валидный JSON], prompt_injection_kb 3.4k; 0 утечек в assistant_kb_suite и §5 Mini-Benchmark).
2. В тренере Plan E v2 (train_plan_e_v2.py и train_plan_e_v2_notebook.ipynb) реализовать 5 ключевых изменений поверх EMA-весов plan_e_v1_step_36000.pt (с сохранением новых чекпоинтов в gs://bebladii-weigths-us/planE/v2/checkpoints/):
   - Корпус Stage 2 (~160k примеров): plan_e_instruction_kb_v2.parquet + автоподкачка с HuggingFace rajpurkar/squad_v2 (4.5k answerable + 4.5k реальных unanswerable) и kuznetsoffandrey/sberquad (5.5k answerable + 3k hard-negative abstention) + 20% Alpaca RU/CS/EN + 12% чистые шарды Phase 6 + 20% анти-забывание v1 CLM.
   - Уменьшить активный блок с BLOCK_SIZE=128 до BLOCK_SIZE=48 (max_blocks=6, до 288 токенов, MAX_MEM_LEN=320) при полной 100%-совместимости весов с step_36000.
   - Внедрить обучение на собственных ошибках — Self-Rollout / DAgger (плавный ramp-up 10% -> 25% примеров за 1,000 шагов): no_grad rollout (4–9 шагов, оптимизация top-8 слотов) -> прямое Levenshtein-выравнивание с эталоном -> Bregman DEL/SUB/INS, плюс таргетированный шум заикания/циклов в синтетическом noisy_canvas.
   - Перейти на постоянный LR после линейного warmup (300 шагов -> lr_backbone=2.0e-5, lr_heads=2.5e-4, без косинусного затухания) со сглаживанием EMA (decay=0.996) и 4 чистыми группами оптимизатора (weight_decay=0.0 для всех norm и bias; все нормы бэкбона, включая base_lm.model.norm.weight, в группе backbone).
   - Починить rate_driven сэмплер: старт t_cur=0.25, минимум 2 шага полировки по polish_sched=(0.72, 0.80, 0.88, 0.94), мягкий штраф повтора только на буквенные токены (isalpha()) на slot=0 и сериях >=2, многоблочная генерация с BoundaryStopHead и 6 живых ассистентских проб в W&B (BEBLaDII-PlanE-v2).

## Consequences
Позитивные:
- Модель обучается на реальном разнообразии инструкций (12+ доменов, 18+ JSON-схем, произвольные форматы заголовков, реальные unanswerable вопросы SQuAD v2 и SberQuAD), что напрямую закрывает оверфит v1 и провал kb_abstention (0/5).
- Self-Rollout / DAgger с Levenshtein-выравниванием системно устраняет exposure bias (заикание на slot=0, числовые циклы, склейки URL/JSON), сохраняя легитимные дубли (8443, --unit, https://).
- Снижение активного блока до BLOCK_SIZE=48 (max_blocks=6, до 288 токенов) упрощает параллельное выравнивание внутри блока без потери длины итогового ответа.
- Постоянный LR после warmup (под защитой EMA 0.996 и clip_grad_norm 1.0) предотвращает замирание обучения в конце сессии и позволяет бесшовно продолжать обучение после шага 44,000.
- Отдельный префикс GCS planE/v2/checkpoints/ защищает проверенные чекпоинты v1 (step_30000, step_36000) от перезаписи.

Ограничения / риски:
- Self-Rollout на 25% примеров добавляет ~15–20% времени к шагу обучения (компенсировано оптимизацией top-8 слотов перед predict_greedy, ускорившей rollout и превью в 3–5x).
- На постоянном LR при длинном горизонте требуется мониторинг val/loss и eval/previews в W&B (BEBLaDII-PlanE-v2) на предмет расхождения между train и EMA.

## Alternatives Considered & Rejected
1. Зашивание SQuAD v2 и SberQuAD внутрь локального Parquet (утяжеление датасета до ~40–50 MB) — отклонено в пользу компактного 4.45 MB Instruction-KB Parquet + динамической подкачки SQuAD v2 / SberQuAD с HuggingFace внутри ноутбука Kaggle.
2. Сохранение CosineAnnealingLR до 10% LR на Stage 2 — отклонено, так как низкий LR на второй половине стадии тормозит перестройку модели под новый корпус, тогда как EMA (0.996) и grad clipping (1.0) достаточны для стабилизации постоянного LR.
3. Отказ от Edit Flows в пользу полного AR-декодера на этом шаге — отложено до проверки эффективности Self-Rollout + BLOCK_SIZE=48 + нового Instruction-KB корпуса в Запуске 3.

## Invariants & Rules for AI
- [MUST] Сохранять чекпоинты Plan E v2 в отдельный GCS-префикс gs://bebladii-weigths-us/planE/v2/checkpoints/, не перезаписывая артефакты v1 (step_30000, step_36000).
- [MUST] В build_instruction_kb_dataset.py поддерживать строгую проверку eval_leaks == 0 против RESERVED_EVAL_STRINGS (assistant_kb_suite и §5 Mini-Benchmark).
- [MUST] В run_model_rollout_draft и _generate_single_block отбирать top-8 слотов по ins_lam перед вызовом predict_greedy (предотвращает 3-5x замедление на длинных холстах).
- [MUST] Применять weight_decay=0.0 ко всем 1D-параметрам, bias и слоям нормализации (RMSNorm/LayerNorm/QK-norm).

## Scope & Affected Files
- `experiments/Plan E/kaggle_v2/build_instruction_kb_dataset.py`
- `experiments/Plan E/kaggle_v2/train_plan_e_v2.py`
- `experiments/Plan E/kaggle_v2/Kaggle/train_plan_e_v2_notebook.ipynb`
- `experiments/Plan E/kaggle_v2/KAGGLE_V2_TRAINING_SPEC.md`
- `BEBLaDII-planE-Data/plan_e_instruction_kb_v2.parquet`
- `BEBLaDII-planE-Data/dataset-metadata.json`

## Verification
1. .venv\Scripts\python.exe -m py_compile "experiments/Plan E/kaggle_v2/build_instruction_kb_dataset.py" "experiments/Plan E/kaggle_v2/train_plan_e_v2.py" (exit 0)
2. .venv\Scripts\python.exe "experiments/Plan E/kaggle_v2/train_plan_e_v2.py" --smoke-test --force-cpu (4 steps + Self-Rollout + Parquet + eval previews, exit 0)
3. BEBLaDII-planE-Data/dataset_stats.json (48,000 rows, json_valid_ratio=1.0, eval_leaks=0)
4. Kaggle Dataset published: https://www.kaggle.com/datasets/bogdanbuliakov/bebladii-plane-data
