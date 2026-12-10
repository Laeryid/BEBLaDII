<!-- created: 2026-12-10 -->
<!-- status: accepted -->
# ADR 161: Phase 3 Alt v2 Stage 3g: Concept-Swap Corruption (Uniform-State) и Entropy-Bound Any-Order декодирование (eb_accept_mask + max_gap)

**Status**: accepted  
**Date**: 2026-12-10  
**Git Commit**: `2049418` (branch: `main`)  
**Author**: Bogdan Buliakov  
**Environment**: Python 3.12.13, Windows 11 (ki-manager v2.4.0.dev3)  

## Context and Problem
После Stage 3f (ADR 160) был проведён аудит чекпоинта `phase3_alt_step_64750.pt` (отчёт `experiments/phase 3 alt/output/analytics_step64750_20261210_165233_report.md`) и параллельный анализ диффузионной LLM **Basil-1B** (Rhine AI Lab, веса `model.safetensors`, код `dit.py`/`samplers.py`).

Диагностика `step_64750.pt` выявила:
1. Веса и геометрия здоровы (`EMA vs ONLINE = 2.41%`, `max_sph_err = 2.38e-7`, `Eval Gate 12/14 PASS`), денойзер силён на малых/средних `t` (`t=0.10: SimGr=0.9919, TokAcc=0.992`; `t=0.65: SimGr=0.7512, TokAcc=0.867`; `Anchor TokAcc=0.980`).
2. **Корневая причина «субтокенной каши» при генерации `t=1->0`:** датчик `s7_radar_sigma = 0.872` стал доминирующим сенсором `ConditionEmbedderV2`. Как только сгенерированная ячейка попадает на многообразие (`rad=0.034–0.083`), денойзер считает её «уже чистой» и прекращает перезаписывать, даже если она смыслово ошибочна (проблема on-manifold ошибок).
3. Резкий провал качества при `t=0.65 -> 0.90` (`TokAcc 0.867 -> 0.060`, `CE 0.69 -> 10.28`), а в зонде `Any-Order ConfAnchor` фиксированное 5-волновое расписание `(0.10..1.00)` принудительно открывало слишком много неуверенных ячеек за шаг.
4. У критика `D` (`ema_p_fake=0.756`, 52 цикла заморозки) здоровы детекторы повторов и чужого ответа (`ema_rep=0.993`, `ema_wrong=0.791`), но слаба чувствительность к перестановке ячеек (`ema_shuf=0.539`, `ema_mix=0.624`), а `val/sink_attn_void=0.1139 < 0.70` (`void_start=-1` на генерации).

## Decisions Made
Внедрить в **Phase 3 Alt v2 (Stage 3g)** два механизма, адаптированных из идей Basil-1B под 2D-Грассманианово пространство BEBLaDII:

1. **Concept-Swap Corruption (Uniform-State Corruption):**
   - Добавить `apply_concept_swap_corruption(...)` в `experiments/phase 3 alt/train_phase3_alt.py` и вызывать сразу после `add_axis_shifted_noise(...)` в основном цикле обучения.
   - Параметры по умолчанию: `--concept-swap-prob 0.25`, `--concept-swap-min-frac 0.05`, `--concept-swap-max-frac 0.25`, `--concept-swap-t-min 0.35`, `--concept-swap-t-max 0.85`.
   - На выбранных батч-элементах с `t_global ∈ [t_min, t_max]` в `5–25%` не-VOID ячеек ответа подставляется чистый концепт другого элемента батча/позиции (с сохранением таргета `V_0`), что заставляет ядро опираться на контекст и исправлять «чистые, но неверные» ячейки вопреки низкому `radar_sigma`.

2. **Entropy-Bound Any-Order декодирование (`eb_accept_mask` + `max_gap`):**
   - Добавить детерминированную функцию `eb_accept_mask(scores, gamma, done_mask, max_gap, min_k)` (с проверкой `scores.ndim == 1`) в `experiments/phase 3 alt/train_phase3_alt.py`.
   - Заменить фиксированные 5 волн `(0.10..1.00)` в `evaluate_rollout_t90_probe` (`Any-Order ConfAnchor`) на адаптивные волны (до `--ao-max-waves 8`) с кумулятивным бюджетом неопределённости `--ao-eb-gamma 0.50`, порогом разрыва `--ao-eb-max-gap 0.35`, метрикой `--ao-eb-metric ent` (`ent|radar`), гарантией прогресса `min_k = ceil(n_open / waves_left)` и логированием `val/any_order_waves`.
   - Исправить решейп выхода декодера `logits_p = logits_p.view(Bg, n_ans_p, 4, -1)` перед расчётом энтропии по ячейкам (устраняет 0D-схлопывание `score_p[b]` и CUDA device-side assert на `eb_accept_mask`).

3. **Синхронизация пайплайна и тесты:**
   - Пробросить все новые CLI-аргументы и дефолты `TRAINING_CONFIG` в `experiments/phase 3 alt/Colab/colab_remote_train.py`, `experiments/phase 3 alt/Colab/run_colab_session.py` и `experiments/phase 3 alt/Kaggle/train_phase3_alt_safe_notebook.ipynb`.
   - Добавить модульный тест `[14]` (Concept-Swap + `eb_accept_mask`) в `experiments/phase 3 alt/test_phase3_alt.py`.
   - Запустить сессию Stage 3g на Colab L4 с чекпоинта `phase3_alt_step_64750.pt` (`phase3-alt-v2-stage3g-concept-swap-eb-64750-v2`).

## Consequences
Положительные:
- Денойзер принудительно обучается исправлять «чистые, но контекстно неверные» ячейки (он-манифолд ошибки), снижая монополию датчика `s7_radar_sigma` в `ConditionEmbedderV2` (AdaLN сама перераспределяет веса в пользу контекстных сигналов).
- `Any-Order ConfAnchor` перестаёт фиксировать неуверенные субтокенные ячейки большими порциями; уже на стартовом eval @ 64750 (`phase3-alt-v2-stage3g-concept-swap-eb-64750-v2`) `AnyOrder` улучшился до `div=0.778, rad=0.053, ent=3.63, waves=8.0`.
- `eb_accept_mask` является строго детерминированной и интерпретируемой (без обучаемых гейтов, подверженных коллапсу).

Отрицательные / компромиссы:
- Небольшое усложнение обучающего распределения на `t∈[0.35, 0.85]` (в 25% шагов 5–25% ячеек заменены чужими чистыми концептами), что может временно приподнять базовый лосс на средних `t` до адаптации AdaLN.
- Адаптивные волны (до 8 вместо 5) слегка увеличивают время валидационного зонда `evaluate_rollout_t90_probe` (`9.54s` на L4).
- Проблемы `VOID`-предсказания (`sink_attn_void=0.1139`) и порядка ячеек у критика (`ema_shuf=0.539`) напрямую не форсируются — ожидается их восстановление по мере стабилизации языка.

## Alternatives Considered & Rejected
Из архитектуры Basil-1B рассмотрены и сознательно отклонены для текущего этапа:
1. **Temporal Self-Distillation (TSD):** ускоряет сходимость уже умеющей модели, но не решает задачу обучения острым осмысленным ответам с нуля — отложено до появления стабильной генерации.
2. **LoopholeNorm (резидуальный проброс сырых токенов мимо латентного потока):** анализ весов Basil-1B показал `RMS=0.3833` (в 3.40× сильнее `tok_embeddings`), что указывает на бедность его диффузионного латентного пространства. Для BEBLaDII такой обход нежелателен, так как меняет входное распределение ядра и подрывает сжатие смыслов в грассманиановых ячейках.
3. **Looped Core (внутреннее зацикливание части слоёв, как 4×6 в Basil-1B):** ядро BEBLaDII (10 слоёв, 22.94M) уже итеративно применяется на каждом шаге диффузии; при необходимости глубины рассуждений логичнее увеличивать число диффузионных шагов (50–100), а не дублировать цикл внутри одного шага.

## Invariants & Rules for AI
- [MUST] `eb_accept_mask` принимает строго 1D-вектор `scores` длины `n_ans` (валидация `scores.ndim != 1 -> ValueError`), а выход `decoder(v0_p[:, 1:])` перед расчётом энтропии ячейки обязан решейпиться в `(Bg, n_ans_p, 4, vocab)`.
- [MUST] `apply_concept_swap_corruption` модифицирует только зашумлённый вход `v_t` (не затрагивая таргет `v_0` и промпт/VOID-ячейки) и применяется только при `t_global ∈ [concept_swap_t_min, concept_swap_t_max]`.
- [MUST] Все новые флаги Stage 3g синхронизированы между `train_phase3_alt.py`, `colab_remote_train.py`, `run_colab_session.py` и Kaggle-ноутбуком.
- [MUST NOT] Не заменять `eb_accept_mask` на обучаемый гейт до стабилизации качества генерации — в инференсе требуется строгая детерминированная логика бюджета неопределённости.

## Scope & Affected Files
- `experiments/phase 3 alt/Colab/colab_remote_train.py`
- `experiments/phase 3 alt/Colab/run_colab_session.py`
- `experiments/phase 3 alt/Kaggle/train_phase3_alt_safe_notebook.ipynb`
- `experiments/phase 3 alt/test_phase3_alt.py`
- `experiments/phase 3 alt/train_phase3_alt.py`
- `experiments/phase 3 alt/output/analytics_step64750_20261210_165233_report.json`
- `ideas/Decoupling Temporal Memory from Representational Width in Vector-Symbolic Computing via Legendre Memory.pdf`
- `scratch/basil-1b/`
- `scratch/basil-repo/`

## Verification
1. `.venv\Scripts\python.exe -m py_compile` на `train_phase3_alt.py`, `colab_remote_train.py`, `run_colab_session.py`, `test_phase3_alt.py` — exit 0.
2. `.venv\Scripts\python.exe "experiments\phase 3 alt\test_phase3_alt.py"` — `ALL 14 PHASE 3 ALT (STAGE 0 + 1 + 2 v2) + VOCAB + MATRIX + QUANT + BASIL TESTS PASSED`.
3. Smoke-тест `decoder -> view(Bg, n_ans, 4, -1) -> eb_accept_mask` (`FIX_VERIFIED_OK`) и успешный стартовый `Alt Eval @ 64750` на Colab L4 (`phase3-alt-v2-stage3g-concept-swap-eb-64750-v2`, `AnyOrder: div=0.778 rad=0.053 ent=3.63 waves=8.0`).
