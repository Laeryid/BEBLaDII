<!-- created: 2026-12-12 -->
<!-- status: superseded -->
<!-- superseded_by: 165 -->
# ADR 163: Plan C Phase 3 Alt v2 Audit (step 76500), Masked Diffusion & FlowHead PoC -> Transition to Plan D

> [!WARNING]
> **This ADR is superseded by [ADR 165: Plan D Closure (PoC 2–3 Summary) and Strategic Transition to Plan E](./165_plan_d_closure_and_transition_to_plan_e.md).**

**Status**: Superseded by [ADR 165](./165_plan_d_closure_and_transition_to_plan_e.md)
**Date**: 2026-12-12  
**Git Commit**: `5d63656` (branch: `main`)  
**Author**: Bogdan Buliakov  
**Environment**: Python 3.12.13, Windows 11 (ki-manager v2.4.0.dev3)  

## Context and Problem
По итогам длительных сессий Stage 3g / 3g2 (+11,750 шагов от step_64750 до step_76500.pt) проведён комплексный аудит чекпоинта step_76500.pt (analytics_safe_20261212_005435_report.md), геометрическая диагностика (probe_capacity_76500.py) и два целевых эксперимента на Colab T4:

1. Аудит step_76500.pt (плато глобальной гауссовой диффузии):
   - За 11,750 шагов val/tok_acc_hi (0.318) и val/ce_loss_hi (5.16) замерли; живая генерация t=1->0 осталась на уровне субтокенной каши с заморозкой траектории на t=0.67 (dSim=0.987->0.998, Ent=5.66..5.91).
   - Cloze-тест при 98% чистых соседей вокруг 1 маскированной ячейки показал TokAcc=0.0% на t=1.0 и 6.2% на t=0.90 (против 1.3% при 0% чистых) — ядро работало на ~90% как локальный денойзер одной ячейки.
   - На t=1.0 SimGr(V_hat_cond, V_hat_uncond)=0.9988 (влияние промпта на первый шаг 0.12%).
   - Тест геометрии декодера: на острой ячейке (K=1) TokAcc=97.6%, rad=0.063; но усреднение уже K=2..8 чистых ячеек (регрессия к центроиду) разрушает текст (TokAcc: 40.0% -> 11.5% -> 3.4%, rad: 0.249 -> 0.507 -> 0.638, Ent: 2.51 -> 4.41 -> 5.35).

2. Эксперимент 1 — Чистый Cloze / Latent-MLM (exp_cloze_mlm_probe.py, 1000 шагов на T4, старт с step_76500.pt, без гауссового шума t < 0.8):
   - За 1000 шагов на полностью замаскированных [MASK]-ячейках: TokAcc (noPad) выросла 0.130 -> 0.268, Top5 -> 0.440, CE упал 9.88 -> 5.13, cleanKeep=0.962, iter4_reencode_Acc 0.094 -> 0.250.
   - Доказано: 22.9M ядро способно к языковому моделированию в Gr(8, 128), но без сэмплера прямой выход упирается в центроид (SimGr=0.156, rad=0.217, Ent=4.46), из-за чего параллельный 1->4 декодер выдаёт химеры.

3. Эксперимент 2 — MAR Masked Diffusion + FlowHead на чистом MSE (exp_mar_flowhead_probe.py, 1200 шагов на T4 поверх Plan C step_76500.pt):
   - FlowHead (18.9M, 4 блока AdaLN-MLP, K_noise=4, без декодера в обучении, 0.60 step/s) мгновенно выучила остроту многообразия: rad упал 0.90 -> 0.037..0.090.
   - Однако по смыслу прогресса не было: flow_mse упёрся в плато 0.813, TokAcc (noPad)=0.108, CE=10.31, SimGr=0.078, pwSim=0.057..0.068.
   - Причина: в Plan C пространство квази-ортогонально (cluster/silhouette=-0.0327, сходство синонимов ~0.08). Для FlowHead на чистом 1024D MSE разные допустимые продолжения ортогональны, и предсказуемая по контексту z_i доля дисперсии близка к нулю.

## Decisions Made
1. Закрыть ветку дальнейшего дообучения глобальной гауссовой диффузии Plan C Phase 3 Alt v2 после step_76500.pt.
2. Утвердить целевую архитектуру System 2 для Plan D (зафиксирована в experiments/Plan D/plan_d_concept.md) со строгим разделением функций:
   - Ядро Masked Diffusion (10 слоёв с Attention): работает только на чистых ячейках и [MASK] (mask_frac in (0, 1.0]), принимает Prompt и CLM в Cross-Attention, отвечает за глобальную идею и связность -> z_i.
   - FlowHead (4-6 слоёв AdaLN-MLP без Attention, Rectified Flow) + Copy-Adapter (V_ref_i, g_i): локальный сэмплер острой ячейки V_i in Gr(8, 128) (rad < 0.06) с точным переносом терминов/чисел в канале 0:96 и подстройкой синтаксиса в 96:112.
   - Двунаправленный декодер Plan D (192D HybridLex): собирает чистый текст из острых ячеек без авторегрессии.
   - Динамическая перестройка холста: Remasking по напряжению ||v_theta(V_i, t_loc~0.2, z_i^new)|| (+ Concept-Swap при обучении) и эпистемический триггер CLM через мульти-сэмплинг FlowHead (K=4..8, запрос по усреднённому оператору плотности rho_bar в 0:96 + гейт need_mem).
3. Установить строгий порядок реализации: сначала построить и валидировать гладкое семантическое пространство System 1 (Plan D, cluster/silhouette > +0.20, 2-осевые кластеры), и только поверх него обучать Masked Diffusion + FlowHead.

## Consequences
Позитивные:
- Прекращён бесперспективный расход Compute Units на стагнационную ветку глобальной гауссовой диффузии Plan C.
- Экспериментально подтверждено, что 22.9M ядро способно к быстрому контекстному моделированию языка в Gr(8, 128) при переходе на [MASK], а FlowHead способна быстро давать острые точки (rad < 0.05).
- Сформирована цельная архитектура Plan D (experiments/Plan D/plan_d_concept.md), объединяющая System 1 (2-осевой ZCA-скелет + HybridLex) и System 2 (Masked Diffusion + FlowHead + Copy-Adapter + Remasking + эпистемический CLM).

Компромиссы / затраты:
- Перед запуском новой Фазы 3 (Masked Diffusion + FlowHead) необходимо сначала собрать и валидировать гладкое семантическое пространство System 1 (Plan D) с cluster/silhouette > +0.20.
- Требуется строгая детерминированность знаков и порядка осей в canonicalize_cell_basis(V_0) для стабильности обучения FlowHead.

## Alternatives Considered & Rejected
1. Продолжать обучение Plan C Phase 3 Alt v2 (Stage 3g2) до 100k-150k шагов — отклонено из-за жёсткого плато (tok_acc_hi=0.318, ce_loss_hi=5.16 за 11,750 шагов) и фундаментальной заморозки траектории на t=0.67.
2. Запускать FlowHead на чистом геометрическом MSE поверх текущего Plan C System 1 — отклонено экспериментально (exp_mar_flowhead_probe.py, step 1200: rad=0.037, но TokAcc noPad=0.108, SimGr=0.078, pwSim=0.06 из-за квази-ортогональности Plan C).
3. Переход на чисто дискретную токенную диффузию или авторегрессию в основном ядре — отклонено как противоречащее целевой концепции BEBLaDII (диффузия смыслов в Gr(8, 128) с нативным CLM).

## Invariants & Rules for AI
- [MUST] Не обучать FlowHead на чистом латентном MSE поверх пространства без семантических кластеров (cluster/silhouette < +0.10).
- [MUST] Ядро Masked Diffusion должно обучаться на [MASK]-ячейках (без глобального гауссового шума t < 0.8, вытесняющего языковое моделирование).
- [MUST] canonicalize_cell_basis(V_0) должна детерминированно фиксировать порядок и знаки осей (без случайных флипов на вырожденных осях) для стабильного обучения FlowHead.
- [MUST NOT] Не тратить вычислительный бюджет на дальнейшее дообучение глобальной гауссовой диффузии Plan C Phase 3 Alt v2 после step_76500.pt.

## Scope & Affected Files
- `experiments/phase 3 alt/Colab/run_cloze_probe_colab.py`
- `experiments/phase 3 alt/exp_mar_flowhead_probe.py`
- `scratch/basil-repo/`

## Verification
1. experiments/phase 3 alt/output/analytics_safe_20261212_005435_report.md (аудит step_76500.pt)
2. scratch/probe_capacity_76500.py (Cloze, усреднение K=1..8, CFG на t=1.0, Euler-траектория)
3. experiments/phase 3 alt/exp_cloze_mlm_probe.py (Colab T4 bebladii-cloze-70281, 1000 steps, exit 0)
4. experiments/phase 3 alt/exp_mar_flowhead_probe.py (Colab T4 bebladii-probe-78493, 1200 steps)
5. experiments/Plan D/plan_d_concept.md (обновлённая целевая спецификация Plan D)
