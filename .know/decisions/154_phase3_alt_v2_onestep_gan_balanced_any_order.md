<!-- created: 2026-12-06 -->
<!-- status: superseded -->
<!-- superseded_by: 155 -->
<!-- supersedes: 153 -->
# ADR 154: Phase 3 Alt v2 Stage 3b — 1-Step Pure-Noise R3GAN (t=1.0) + Balanced Any-Order Diffusion Forcing

> [!WARNING]
> **This ADR is superseded by [ADR 155: Phase 3 Alt v2 Stage 3b — Repeat-Negative в ProjectedTokenDiscriminator и поднятие пола AdaptiveDiscController](./155_phase3_alt_v2_disc_repeat_negative_and_floor.md).**

**Status**: Superseded by [ADR 155](./155_phase3_alt_v2_disc_repeat_negative_and_floor.md)
**Date**: 2026-12-06  
**Supersedes**: [ADR 153](./153_phase3_alt_v2_any_order_diffusion_forcing.md)  
**Git Commit**: `5232a5c` (branch: `main`)  
**Author**: Bogdan Buliakov  
**Environment**: Python 3.12.13, Windows 11 (ki-manager v2.4.0.dev3)  

## Context and Problem
Прогон Stage 3a (ADR 153, чистый FM+CE на mode='any_order' от step_53000 EMA, шаги 53000->55250) выявил три проблемы: (1) чистый FM+CE принципиально не ломает барицентр на Wave-1 (t=1.0, 0% якорей): AnyOrder дал div=0.268, rad=0.107, ent=5.80, что при декодировании даёт недокристаллизованный суржик; (2) перекос расписания (70% батча с 5–85% идеальных GT-якорей) привёл к игнорированию промпта (val/cfg_contrast_hi: 0.228 -> 0.207) и падению базового денойзера (val/rollout_t65_tok_acc: 0.845 -> 0.755, val/err_syn вверх); (3) в lr_schedule='constant' warmup считался от глобального step (53000/500 >= 1.0), из-за чего после сброса оптимизаторов (--init-from-ema) модель сразу получила 100% горячего LR (muon_lr=5e-4) без прогрева и перегрелась к 54.5k. При этом ранее (ADR 152) 4-шаговый R3GAN портил t<=0.65 именно из-за обратного прохода через 4 шага ODE, тогда как GAN нужен строго для первого шага на шуме t=1.0.

## Decisions Made
Перейти к Stage 3b (Вариант B): разделить ответственность по уровню шума t между 1-шаговым Projected R3GAN (строго t=1.0 -> V_0_hat) и сбалансированным Any-Order Diffusion Forcing (FM+CE строго на t<=0.92, ce_t_max=0.85). 1) 1-Step Pure-Noise R3GAN: gan_ode_steps='1', gan_t_start_min=1.0, gan_t_start_max=1.0, gan_t_curriculum_steps=0, gan_prob=0.50, gan_disc_prob=0.50, gan_cfg_scales='1.0,2.0', gan_g_weight=0.08, gan_grad_balance=0.30, gan_disc_warmup=20, gan_disc_lr=1.5e-4, gan_d_min_lr_mult=0.25, min_fake_weight=0.20; в D добавлен контрастивный негатив `build_token_repeat_negative` (w_rep=0.10, метрика `gan/d_rep_acc`) против mode collapse в повторы и пропажу VOID-хвоста. 2) При --init-from-ema веса ProjectedTokenDiscriminator из step_53000.pt сохраняются, но steps_trained сбрасывается в 0 (а opt_disc/disc_ctrl пересоздаются) для 100-шаговой адаптации D к 1-шаговому выходу. 3) Введён чистый режим `sample_alt_noise_schedule(mode='gan_split')` для Stage 3b (0% ячеек на `t=1.0`, `max=0.92`): 50% High-to-Mid (`0.50..0.90`), 40% Mid-to-Low (`0.02..0.60`), 10% мягкий Cloze (`10–30%` якорей); `mode='any_order'` перебалансирован и сохранён в коде на будущее. 4) В lr_schedule='constant' добавлен локальный warmup от init_ema_start_step (lr_warmup_steps=200), целевой LR снижен до muon_lr=2e-4, adamw_lr=6e-5, scale_1d_lr=2.5e-4, dca_lr=3e-4. 5) В evaluate_rollout_t90_probe добавлена метрика OneStep(t1->0): val/onestep_t1_{div,rad,ent}. 6) Буферная зона `t in (0.92, 1.0)` оставлена намеренно для гладкого перехода `AdaLN(t)` между FM (`t<=0.92`) и 1-Step GAN (`t=1.0`); на инференсе её рекомендуется **перепрыгивать** первым большим шагом `t = 1.0 -> 0.65..0.70` (сразу перенося 30–35% черновика от 1-Step GAN в зону сильного FM-денойзера), после чего дочищать обычным ODE/SDE `0.65 -> 0.0`, чтобы мелкий шаг `1.0 -> 0.96` не размывал выбор первого шага обратно в буфере.

## Consequences
Положительные: (1) 1-шаговый GAN на t=1.0 напрямую ломает барицентр первого шага (метрика val/onestep_t1_{div,rad,ent}) без градиентного разрушения денойзера t<=0.65 и в ~4 раза дешевле 4-шагового rollout; (2) баланс 50% Standard Diffusion (t<=0.92) + 45% Any-Order (5–45% якорей) + 5% Wave-1 удерживает Rollout(t65->0)>=0.83, CFG_contrast_hi>=0.22 и VOID_F1=1.0; (3) локальный LR warmup (200 шагов) и пониженный LR (muon_lr=2e-4) исключают перегрев после сброса оптимизатора; (4) сохранение весов обученного D из step_53000.pt (с steps_trained=0 для 100-шагового warmup) экономит сотни шагов прогрева критика. Риски: необходимость настроить баланс gan_grad_balance=0.30 / gan_g_weight=0.08 так, чтобы D не подавлял VOID_F1 и не пережимал разнообразие; после сохранения чекпоинтов >53000 необходимо переключить init_from_ema=False.

## Alternatives Considered & Rejected
1) Продолжение чистого FM+CE Any-Order (Stage 3a, ADR 153) — не ломает барицентр на Wave-1 (t=1.0) и просаживает rollout_t65/cfg_contrast. 2) Возврат к 4-шаговому R3GAN (ADR 152) — разрушает денойзер t<=0.65 и дорогой по VRAM/времени. 3) Полный сброс весов ProjectedTokenDiscriminator с нуля — теряет уже обученные контрастивные границы (real vs wrong_prompt/mix/shuf).

## Invariants & Rules for AI
MUST: (1) Подключать R3GAN строго к 1 шагу из чистого шума (gan_ode_steps='1', gan_t_start=1.0) — НЕ через многошаговый ODE rollout. (2) Ограничивать FM/CE-ветку t<=0.92 (ce_t_max=0.85), чтобы не тянуть t=1.0 обратно в барицентр против 1-step GAN. (3) Удерживать долю Standard Diffusion без якорей >=50% и долю якорей <=45%, чтобы не ронять val/rollout_t65_tok_acc (<0.83) и val/cfg_contrast_hi (<0.22). (4) При --init-from-ema всегда применять локальный LR warmup от start_step; после сохранения чекпоинтов >53000 переключать init_from_ema=False. (5) На инференсе после обучения 1-Step GAN перепрыгивать буферную зону `(0.92, 1.0)` первым шагом `1.0 -> 0.65..0.70`, а не мелкими шагами `1.0 -> 0.96`. MUST NOT: (1) Возвращаться к 4-шаговому GAN-rollout (ADR 152) или левонаправленному блочному Semi-AR.

## Scope & Affected Files
- `experiments/phase 3 alt/train_phase3_alt.py`
- `experiments/phase 3 alt/Kaggle/train_phase3_alt_safe_notebook.ipynb`

## Verification
py_compile на train_phase3_alt.py; проверка JSON и CLI-ключей Kaggle-ноутбука; проверка статистики sample_alt_noise_schedule(mode='any_order'); онлайн-контроль на Kaggle 2xT4: рост val/onestep_t1_div и снижение val/onestep_t1_{rad,ent} при сохранении val/rollout_t65_tok_acc>=0.83, val/cfg_contrast_hi>=0.22, VOID_F1=1.0.
