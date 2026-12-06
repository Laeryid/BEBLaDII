<!-- created: 2026-12-05 -->
<!-- status: superseded -->
<!-- superseded_by: 154 -->
<!-- supersedes: 152 -->
# ADR 153: Any-Order Progressive Crystallization (Diffusion Forcing) и --init-from-ema в Phase 3 Alt v2

> [!WARNING]
> **This ADR is superseded by [ADR 154: Phase 3 Alt v2 Stage 3b — 1-Step Pure-Noise R3GAN (t=1.0) + Balanced Any-Order Diffusion Forcing](./154_phase3_alt_v2_onestep_gan_balanced_any_order.md).**

**Status**: Superseded by [ADR 154](./154_phase3_alt_v2_onestep_gan_balanced_any_order.md)
**Date**: 2026-12-05  
**Supersedes**: [ADR 152](./152_adaptive_projected_r3gan_curriculum_grad_balance.md)  
**Git Commit**: `f05ba20` (branch: `main`)  
**Author**: Bogdan Buliakov  
**Environment**: Python 3.12.13, Windows 11 (ki-manager v2.4.0.dev3)  

## Context and Problem
Аудит Adaptive Projected R3GAN (ADR 152) на Kaggle 2xT4 DDP (52250 -> 53500) показал:
1. Пик качества пришёлся на шаг 53000 (EMA: Sim_Gr=0.9577, Rollout(t65->0) SimGr=0.7951 / TokAcc=0.828 / rad=0.087 — новый максимум), после чего D снова насытился (p(R>F)=1.000, d_gap=10-11), а ONLINE-веса уже на шаге 53000 дрейфовали на 7.5% и уронили Rollout TokAcc до 0.638 (из-за градиента D через 4-шаговый ODE rollout, ломающего уже обученный денойзер на t<=0.65).
2. При этом CPU-эксперимент на step_53000.pt (EMA) без переобучения показал, что поэтапная кристаллизация в произвольном порядке (Any-Order Progressive Crystallization: волны [10%, 25%, 50%, 75%, 100%] с заморозкой остальных ячеек на t=1.0 через AdaLN/t_mat) физически пробивает барицентр:
   - RandAnchor_Snap: div 0.294 -> 0.821, rad 0.254 -> 0.016, ent 8.19 -> 2.85, D comb -7.347 -> +0.870 (выше перемешанного реального текста -3.53 и чужого реального текста -4.17), впервые появились тематические слова промпта на целевом языке.
   - ConfAnchor (выбор ячеек по min radar_sigma) показал, что ядро способно само выбирать порядок кристаллизации (сначала фиксируя длину/VOID и наиболее уверенные концепты).
3. Однако ядро 53000_EMA не обучалось на сильно неоднородных t_mat (где одновременно часть ячеек строго t=0, часть заморожена на t=1.0, а активная волна идёт по t_wave), из-за чего связность между разбросанными якорями оставалась неполной.

## Decisions Made
Перейти на этап Вариант A — Any-Order Progressive Crystallization / Diffusion Forcing (чистый FM + CE без GAN) от EMA-весов step_53000.pt:

1. Парадигма ячейки: каждая ячейка Gr(8, 128) рассматривается как единый смысловой концепт (не 4 независимых токена). Расписание волн (бюджет раскрытия холста) задаётся оркестратором, а выбор конкретных кристаллизуемых концептов — самим ядром (по уверенности / min radar_sigma).
2. Новый режим --noise-schedule any_order в sample_alt_noise_schedule:
   - 45% Any-Order Wave Crystallization: 5-85% чистых якорей (80% t=0.0, 20% U(0.01, 0.10)), активная волна (15-100% оставшихся) на t_wave ~ U(0.05, 1.0) с джиттером ±0.05, остальные заморожены на t=1.0.
   - 25% Dense Any-Order Cloze: 5-85% чистых якорей, все оставшиеся активны.
   - 20% Uniform / High-Noise Diffusion (поддержка Sim_Gr, VOID_F1=1.0, Rollout t65->0).
   - 10% Wave-1 Pure Start: 0% якорей, 10-30% активны на t_wave, 70-90% заморожены на t=1.0.
3. Флаг --init-from-ema в load_alt_checkpoint: при старте с step_53000.pt копирует чистые ema_state_dict в ONLINE и EMA (с проекцией *.q_weight) и сбрасывает состояния оптимизаторов и дискриминатора.
4. Диагностика в evaluate_rollout_t90_probe: добавлены val/anchor_infill_sim_gr, val/anchor_infill_tok_acc (25% чистых якорей -> 75% на t=0.80) и 5-волновой AnyOrder ConfAnchor (val/any_order_div, val/any_order_rad, val/any_order_ent).

## Consequences
Плюсы:
- 100% стабильное обучение без D, без двойного backward R1/R2 и без дрейфа ONLINE-весов (старт с чистого EMA 53000: Rollout TokAcc=0.828).
- Прямое обучение связыванию смысловых концептов-якорей по всему холсту (отслеживается через val/anchor_infill_sim_gr, val/anchor_infill_tok_acc и val/any_order_div/rad/ent).
- Сохраняет неавторегрессионную природу BEBLaDII (оркестратор задаёт только бюджет волн, порядок кристаллизации выбирает ядро).

Риски и дальнейшие шаги:
- На Волне 1 (p_clean=0%) FM+CE всё ещё может выдавать размытое распределение; если после Варианта A Волна 1 останется слабым звеном, следующим точечным шагом (Вариант B) станет 1-step Diffusion-GAN строго для перехода t=1.0 -> t_mid≈0.65 (без 4-step rollout).

## Alternatives Considered & Rejected
- Продолжение 4-step Adaptive Projected R3GAN (ADR 152): D всё равно насыщается к 53500, а градиент через 4 шага разрушает денойзер на t<=0.65.
- Переобучение Фазы 3 с нуля в GAN-режиме: дорого и нестабильно, не решает задачу связывания концептов.
- Левонаправленная блочная кристаллизация (SemiAR blocks): отклонена пользователем, противоречит неавторегрессионной идее холста.

## Invariants & Rules for AI
- MUST NOT использовать левонаправленный блочный авторегрессионный сэмплинг (Semi-AR left-to-right) как целевую парадигму: BEBLaDII сохраняет неавторегрессионную генерацию по всему холсту (Any-Order).
- MUST стартовать Вариант A с --init-from-ema (из step_53000.pt), чтобы не наследовать дрейфовавшие ONLINE-веса после 4-step R3GAN.
- MUST сохранять в any_order расписании долю Uniform/High-Noise (20%) и Wave-1 Pure Start (10%), чтобы не деградировать VOID_F1=1.0 и Rollout(t65->0).
- При возможном возврате к GAN (Вариант B) MUST NOT гнать градиент D через 4-шаговый ODE rollout: применять только 1-step переход t=1.0 -> t_mid≈0.65.

## Scope & Affected Files
- `experiments/phase 3 alt/train_phase3_alt.py`
- `experiments/phase 3 alt/Kaggle/train_phase3_alt_safe_notebook.ipynb`

## Verification
1. py_compile experiments/phase 3 alt/train_phase3_alt.py — PASS.
2. CPU smoke-test (test_any_order_train.py): any_order t_mat (zero=0.248, mid=0.532, one=0.219) и --init-from-ema на step_53000.pt (max_diff=0.00e+00, opt_state=0) — ALL_ANY_ORDER_SMOKE_TESTS_PASSED.
3. Контроль на Kaggle 2xT4 DDP (53000 -> 56000): рост val/anchor_infill_sim_gr, val/anchor_infill_tok_acc и val/any_order_div при сохранении val/rollout_t65_tok_acc >= 0.83 и VOID_F1=1.0.
