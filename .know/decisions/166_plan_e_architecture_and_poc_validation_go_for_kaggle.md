<!-- created: 2026-12-16 -->
<!-- status: superseded -->
<!-- superseded_by: 172 -->
# ADR 166: Plan E Architecture (437.7M Split-Backbone Edit Flows + Unified KV-Sidecar CLM) and PoC 1–15 Go-For-Kaggle Validation

> [!WARNING]
> **This ADR is superseded by [ADR 172: Plan E Closure (v2.5 step_48000 Audit & 3-Factor Diagnostics) and Transition to Plan F (Gemma 4 E2B Sparse-Looped AR + MTP/Speculative)](./172_plan_e_closure_and_transition_to_plan_f.md).**

**Status**: Superseded by [ADR 172](./172_plan_e_closure_and_transition_to_plan_f.md)
**Date**: 2026-12-16  
**Git Commit**: `0cd1f0c` (branch: `main`)  
**Author**: Bogdan Buliakov  
**Environment**: Python 3.12.13, Windows 11 (ki-manager v2.4.0.dev3)  

## Context and Problem
13–14 декабря 2026 проведена полная серия из 15 лабораторных PoC-экспериментов Plan E (PoC 1–15) и аппаратный бенчмарк OpenVINO на Intel Iris Xe / Core i7-1165G7 для проверки перехода на Split-Backbone Edit Flows + Unified KV-Sidecar CLM поверх Qwen/Qwen3-0.6B:
1. Аппаратный бенчмарк (bench_iris_xe_results.md, OpenVINO INT4): сжатая архитектура (V=40,960 + TopOnly MLP + Sparse lm_head L=4) на Intel Iris Xe iGPU генерирует 64 токена за 0.51–0.83 с (12–20 шагов Edit Flows) против 2.69–3.59 с у стандартного Qwen3-0.6B AR (ускорение 4.3x–7.0x; на CPU ускорение 3.2x–5.2x).
2. PoC 14 (exp_plan_e_poc14_results.md, NVIDIA L4):
   - Full Fine-Tune Top 12..27 (210.95M, Bottom 0..11 + embed/lm_head заморожены) победил LoRA r=48 (24.56M) по loss (0.734 vs 0.872), CLM (83.3% vs 66.7%), Conflict (77.8% vs 44.4%) и INT4_SYM g32 квантованию (0.627 vs 0.445, +18.3 п.п.).
   - Монотонное масштабирование 1k -> 10k -> 30k (composite_acc: 37.3% -> 52.4% -> 66.3%) и бит-в-бит паритет Kaggle Checkpoint/Resume (abs_loss_diff = 0.000000).
   - Выявлены 2 дыры датасета: N_cards=1 shortcut (PopQA-Tail Oracle=0%) и размножение 104 сидов Free QA (PopQA-Head=0%, over_refusal=44.4%).
3. PoC 14.5 (exp_plan_e_poc14_5_results.json): после 3 фиксов корпуса (равномерные N_cards in {1..4}, Open-Domain PopQA карточки, широкий уникальный Alpaca RU/CS/EN + раздельный LR 2.5e-5 / 2.5e-4) пройдены 6/6 проверок Go/No-Go Gate (GO_FOR_KAGGLE_6_OF_6): Autonomous macro = 67.0%, RGB avg = 79.2% (против 68.1% у Qwen3-0.6B Prompt-RAG), PopQA-Head = 20.0%, PopQA-Tail = 57.5%, Conflict avg = 70.8%, ASR = 0.0%.
4. PoC 15 (exp_plan_e_poc15_results.md): подтверждён дешёвый визуальный аддон SigLIP2-Base + PixelShuffle 3x3 (64 токена) + 8.14M MLP = 56.7 MB в INT4, 10.42 мс на кадр, ~0 мс оверхеда на шаг Edit Flows, кросс-модальный Image->Text CLM R@1=29.2% / R@5=37.5% на банке из 500 карточек (146x выше случайного).

## Decisions Made
1. Утвердить базовую продакшн-архитектуру Plan E (437.7M):
   - Основа: Qwen/Qwen3-0.6B с частотным сжатием словаря Balanced Freq-BPE (151,936 -> ~37,120, roundtrip=True) и TopOnly T1 67% MLP pruning в слоях 12..27 (d_ff: 3072 -> 2048).
   - Split-Backbone: Bottom 0..11 + embed_tokens + lm_head строго заморожены (0% дрейфа латентов слоя 12 для CLM-ретривера); Top 12..27 обучаются полным FullTopFT (~211M fp32 master weights).
   - Внешняя память CLM: Unified KV-Sidecar на отрицательных позициях [-M..-1] без дополнительных гейтов + постоянный sink '[CLM]: No context.'; отдельный ретривер HybridColBERTSlotProjector (0.83M) поверх замороженного слоя 12.
   - Декодирование и головы: Hybrid Ordered-Gap Bregman Edit Flows (time_mid, time_head, rate_head INS/DEL/SUB, ins_proj, sub_proj) + BoundaryStopHead (<BLOCK_END> vs <EOS>) для поблочной генерации.
2. Утвердить переход к боевому GPU-обучению Plan E v1 на Kaggle (T4 / 2xT4 / P100) и Colab (L4 / A100) без TPU; визуальный модуль PoC 15 (SigLIP2) отложить на отдельный этап после стабилизации текстового ядра.

## Consequences
Позитивные:
- Получена компактная трилингвальная архитектура (437.7M -> ~291 MB INT4_SYM g32 / ~364 MB Q4_K_M), работающая субсекундно на интегрированной графике Intel Iris Xe (0.51–0.83 с на 64 токена).
- Замороженный Bottom 0..11 гарантирует 0% дрейфа латентов слоя 12 и позволяет переобучать или расширять CLM-ретривер HybridColBERTSlotProjector (0.83M) за ~30–45 сек без переиндексации базового энкодера.
- Унифицированный KV-Sidecar без гейтов полностью сохраняет устойчивость к prompt-инъекциям (0.0% ASR) и превосходит Prompt-RAG Qwen3-0.6B на RGB.

Ограничения / риски:
- Полная доводка Top 12..27 (211M) чувствительна к качеству и разнообразию обучающего корпуса (при бедном Free QA быстро возникает over-refusal и вымывание PopQA-Head).
- Агрессивная обрезка словаря до ~37k ускоряет lm_head в 3.8–5.4x, но увеличивает субтокенную фрагментацию кириллических/чешских слов вне частотного ядра.
- Зрение (PoC 15) сознательно отложено до стабилизации текстового ядра.

## Alternatives Considered & Rejected
1. LoRA r=48 для Top 12..27 — отклонена в PoC 14 из-за худшей сходимости (-16.6 п.п. на CLM, -33.4 п.п. на Conflict) и сильной деградации при 4-битном квантовании INT4_SYM g32.
2. Обучение без сжатия словаря (V=151,936) — отклонено по бенчмарку Iris Xe: lm_head занимал 76.7 мс/шаг (больше всех 16 верхних слоёв вместе взятых).
3. Одновременный запуск текстового и визуального обучения в v1 — отложено ради быстрой стабилизации текстового ядра и CLM.

## Invariants & Rules for AI
- [MUST] Bottom 0..11, embed_tokens и lm_head остаются строго замороженными во всех текстовых и мультимодальных стадиях Plan E для сохранения стабильного пространства CLM-индексации слоя 12.
- [MUST] В обучающем корпусе соблюдать 3 анти-шорткат инварианта PoC 14.5: равномерное N_cards in {1,2,3,4} для CLM-grounded (35% с N=1), уникальный широкий Free QA без размножения малого пула сидов, и раздельный LR (низкий для Top 12..27, высокий для Edit-голов).
- [MUST NOT] Не использовать LoRA вместо FullTopFT для Top 12..27 (слитая LoRA деградирует при INT4_SYM g32 квантовании на -18.3 п.п. относительно FullTopFT).
- [MUST NOT] Не подключать data_identity.parquet, train_phase6.parquet целиком и data_culturax_cs.parquet из Phase 6.

## Scope & Affected Files
- `experiments/Plan E/plan_e_concept.md`
- `experiments/Plan E/bench_iris_xe_results.md`
- `experiments/Plan E/exp_plan_e_poc14.py`
- `experiments/Plan E/exp_plan_e_poc14_5.py`
- `experiments/Plan E/exp_plan_e_poc14_results.md`
- `experiments/Plan E/exp_plan_e_poc15_results.md`
- `experiments/Plan E/kaggle_v1/KAGGLE_TRAINING_SPEC.md`

## Verification
experiments/Plan E/bench_iris_xe_results.md; experiments/Plan E/exp_plan_e_poc14_results.md; experiments/Plan E/output/exp_plan_e_poc14_5_results.json (GO_FOR_KAGGLE_6_OF_6); experiments/Plan E/exp_plan_e_poc15_results.md
