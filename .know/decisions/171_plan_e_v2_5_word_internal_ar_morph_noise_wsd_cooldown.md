<!-- created: 2026-12-17 -->
<!-- status: superseded -->
<!-- superseded_by: 172 -->
# ADR 171: Plan E v2.5 Run 4 Preparation (Steps 42k–48k): Word-Internal AR, Morphological SUB/DEL, WSD Cooldown & Dataset v2.5

> [!WARNING]
> **This ADR is superseded by [ADR 172: Plan E Closure (v2.5 step_48000 Audit & 3-Factor Diagnostics) and Transition to Plan F (Gemma 4 E2B Sparse-Looped AR + MTP/Speculative)](./172_plan_e_closure_and_transition_to_plan_f.md).**

**Status**: Superseded by [ADR 172](./172_plan_e_closure_and_transition_to_plan_f.md)
**Date**: 2026-12-17  
**Git Commit**: `9625b2a` (branch: `main`)  
**Author**: Bogdan Buliakov  
**Environment**: Python 3.12.13, Windows 11 (ki-manager v2.4.0.dev3)  

## Context and Problem
На основании аудита step_42000 (ADR 170) требуется устранить 4 главных источника ошибок на assistant_kb_suite без изменения архитектуры (437.7M, BLOCK_SIZE=48, split_layer=12) и за 1 сессию Kaggle 2xT4 (+6,000 шагов: 42,000 -> 48,000):
1. Внутрисловные разрывы/пропуски в RU/CS/URL/JSON при параллельных вставках Edit Flows;
2. Потеря/недостаточная точность морфологических и словесных правок (SUB/DEL);
3. Шумовой пол Constant LR (val/loss плато 0.48-0.50, 10-15x Train vs EMA gap);
4. Конкуренция 4 фраз отказа и positional shortcuts в plan_e_instruction_kb_v2.parquet.

## Decisions Made
1. Обновить датасет BEBLaDII-planE-Data (plan_e_instruction_kb_v2.parquet, новая версия опубликована на Kaggle bogdanbuliakov/bebladii-plane-data) через experiments/Plan E/kaggle_v2_5/build_instruction_kb_dataset.py:
   - Увеличить объём 48,000 -> 60,000 строк (5.65 MB zstd Parquet), усилить чешский (RU 22,466 / EN 21,893 / CS 15,641, eval_leaks=0, json_valid_ratio=1.0).
   - Оставить строго 1 каноническую фразу отказа на язык (1-в-1 с ABSTENTION_REPLIES тренера).
   - Полностью устранить positional shortcuts в gen_policy_multi_doc (равномерный выбор 1/2/3-й позиции в travel_budget, sla_escalation, api_quota; 50/50 в onboarding_benefit и deploy_review), добавить вариативность формулировок/нумерации в sop_multistep.

2. Создать изолированный пайплайн Plan E v2.5 (experiments/Plan E/kaggle_v2_5/train_plan_e_v2_5.py + Kaggle/train_plan_e_v2_5_notebook.ipynb + KAGGLE_V2_5_TRAINING_SPEC.md), стартующий с ema_shadow чекпоинта plan_e_v2_step_42000.pt (свежий AdamW) с сохранением в отдельный GCS-префикс gs://bebladii-weigths-us/planE/v2_5/checkpoints/:
   - Word-Internal Left-to-Right («Мини-AR внутри слова», 55% не-rollout): build_word_boundary_lookup + split_into_word_spans + sample_word_ar_growth — разные слова растут параллельно (70% с мягким tilt_beta=0.25, 30% с 0.0), а внутри каждого слова раскрывается только валидный левый префикс span[:r_w] (ins_lam = 0 внутри уже написанного префикса, приоритет достройки недописанного слова перед стартом следующего).
   - Таргетированный морфологический и словесный шум (25% не-rollout, t in [0.40, 0.94], force_sub_cost=1): _synthesize_morph_word_noisy_canvas — замена окончаний/суффиксов (SUB), лишняя приставка/префиксное заикание (DEL), замена и удаление целых слов, хирургическая правка пунктуации/субтокенов. Оставшиеся 20% не-rollout — анти-заикание/анти-цикл/polish из v2; Self-Rollout DAgger 15% -> 20%.
   - Word-aware защита в сэмплере и rollout: _compute_canvas_word_ids ограничивает вставки (не более 1 вставки в одно и то же слово за шаг), дефолт _generate_single_block увеличен до steps=24, polish_steps=4.
   - WSD LR Schedule (make_wsd_lr_lambda): warmup=250 -> stable=3,750 (lr_backbone=1.8e-5, lr_heads=2.0e-4) -> cosine cooldown=2,000 (46k -> 48k, спад до 10%: 1.8e-6 / 2.0e-5), ema_decay=0.996, corpus_size=180,000.
   - Фикс экспорта и расширение W&B-превью: передача реального step=last_step и "version": "v2.5" в plan_e_v2_5_deploy_fp16.pt и plan_e_v2_5_ema_fp16.pt; 8 живых превью в run_validation (добавлены SOP_CS, HardAbstain_CS, FreeRU_Long).

## Consequences
Позитивные:
- Сохраняется параллелизм между словами при устранении внутрисловного разрушения RU/CS/URL/JSON.
- Морфологический шум удерживает навыки SUB/DEL (окончания, приставки, целые слова).
- WSD Cooldown снимает шумовой пол Constant LR.
- Единая фраза отказа на язык и снятие positional shortcuts напрямую закрывают крупнейшие провалы step_42000.

Ограничения / риски:
- Длинные неразрывные токены (URL/пути) требуют последовательной достройки слева направо (компенсировано steps=24).
- Сохраняется физическое ограничение словаря Qwen3-0.6B в чешском языке.

## Alternatives Considered & Rejected
1. Продолжение Constant LR до шага 48,000 без фазы Cooldown — отклонено, т.к. на step_42000 постоянный LR уже упёрся в шумовой пол (Train vs EMA gap 0.75%-8.8%).
2. Чистый Word-Internal AR без морфологического/словесного шума — отклонено, т.к. привело бы к забыванию операций SUB и DEL (исправление окончаний, приставок и целых слов).
3. Перезапись файлов в experiments/Plan E/kaggle_v2/ или planE/v2/checkpoints/ — отклонено ради полной воспроизводимости Run 3 (step_42000).

## Invariants & Rules for AI
- [MUST] В sample_word_ar_growth никогда не генерировать ins_ops внутрь уже раскрытого префикса слова и всегда завершать достройку недописанного слова перед стартом нового слова в том же слоте.
- [MUST] Сохранять чекпоинты Plan E v2.5 в отдельный GCS-префикс gs://bebladii-weigths-us/planE/v2_5/checkpoints/, не затирая артефакты v2.
- [MUST] В export_deploy_v2_5_fp16 всегда передавать фактический step=last_step (без хардкода).

## Scope & Affected Files
- `experiments/Plan E/kaggle_v2_5/build_instruction_kb_dataset.py`
- `experiments/Plan E/kaggle_v2_5/train_plan_e_v2_5.py`
- `experiments/Plan E/kaggle_v2_5/Kaggle/train_plan_e_v2_5_notebook.ipynb`
- `experiments/Plan E/kaggle_v2_5/KAGGLE_V2_5_TRAINING_SPEC.md`
- `BEBLaDII-planE-Data/plan_e_instruction_kb_v2.parquet`
- `BEBLaDII-planE-Data/dataset_stats.json`
- `BEBLaDII-planE-Data/README.md`

## Verification
1. .venv\Scripts\python.exe -m py_compile на build_instruction_kb_dataset.py и train_plan_e_v2_5.py (exit 0).
2. Аудит BEBLaDII-planE-Data/plan_e_instruction_kb_v2.parquet: 60,000 строк, eval_leaks=0, json_valid_ratio=1.0, 1 фраза отказа на язык, travel_budget позиции {0: 1131, 1: 1096, 2: 1047}.
3. Unit-тест на реальном planE_v2_checkpoints_tokenizer_v2.zip (vocab=37,039): 200 прогонов Word-AR инвариантов PASS, 100 прогонов морфологического шума (sub=44, del=40, ins=25), проверка WSD-кривой (0.004 -> 1.0 -> 0.55 -> 0.10).
4. .venv\Scripts\python.exe "experiments/Plan E/kaggle_v2_5/train_plan_e_v2_5.py" --smoke-test --force-cpu (6 шагов, exit 0) + компиляция всех 8 code-ячеек train_plan_e_v2_5_notebook.ipynb.
5. Новая версия датасета залита на Kaggle: https://www.kaggle.com/datasets/bogdanbuliakov/bebladii-plane-data
