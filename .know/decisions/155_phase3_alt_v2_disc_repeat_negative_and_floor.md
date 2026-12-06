<!-- created: 2026-12-06 -->
<!-- status: superseded -->
<!-- superseded_by: 156 -->
<!-- supersedes: 154 -->
# ADR 155: Phase 3 Alt v2 Stage 3b — Repeat-Negative в ProjectedTokenDiscriminator и поднятие пола AdaptiveDiscController

> [!WARNING]
> **This ADR is superseded by [ADR 156: Phase 3 Alt v2 Stage 3c: Latent Concept Critic (18.5M) + Metric Gate + Mode-Seeking on t=1.0](./156_phase3_alt_v2_latent_concept_critic_gate_mode_seeking.md).**

**Status**: Superseded by [ADR 156](./156_phase3_alt_v2_latent_concept_critic_gate_mode_seeking.md)
**Date**: 2026-12-06  
**Supersedes**: [ADR 154](./154_phase3_alt_v2_onestep_gan_balanced_any_order.md)  
**Git Commit**: `8446bc2` (branch: `main`)  
**Author**: Bogdan Buliakov  
**Environment**: Python 3.12.13, Windows 11 (ki-manager v2.4.0.dev3)  

## Context and Problem
Прогон Stage 3b (ADR 154, 1-Step Pure-Noise R3GAN на t=1.0 + gan_split на t<=0.92, шаги 53000->54000) подтвердил архитектурную изоляцию (Rollout(t65->0) TokAcc=0.832, VOID_F1=1.0, CE_hi: 4.90->4.77, val/onestep_t1_rad: 0.246->0.089, AnyOrder: div=0.350, rad=0.054, ent=4.63), но выявил mode collapse на t=1.0: val/onestep_t1_div упал вдвое (0.095->0.044), val/onestep_t1_ent развернулась вверх после 53.5k (6.60->6.96), а генератор залил весь холст повторами одного паттерна (chys0 chysní chysl..., void_start=122..125). Причина в самом D и контроллере: (1) пока d_ema_p оставался 0.89–0.95 (> target_high=0.72), адаптивный контроллер держал D на полу d_lr_mult=0.05 и d_w_fake=0.05 все 1000 шагов, из-за чего D не адаптировался к новому шорткату G; (2) среди структурных негативов ProjectedTokenDiscriminator (wrong_prompt, mix, shuf) отсутствовал негатив на схлопывание/повтор ячеек и пропажу VOID-хвоста; (3) 100 шагов warmup избыточны для уже обученного D из step_53000.pt.

## Decisions Made
Усилить ProjectedTokenDiscriminator строго в парадигме GAN (без эвристических штрафов на G): 1) Добавить контрастивный негатив `build_token_repeat_negative(h_real, i_last, chunk_size=4, full_canvas_prob=0.40, noise_std=0.02)` в `latent_discriminator.py` — выбирает 1..3 контентных 4-слотовых блока и заполняет ими контентную область (в 40% случаев — весь холст, одновременно ловя пропажу VOID-хвоста) с шумом 0.02, чтобы D учился ловить семантический повтор, а не побитовое равенство. 2) Добавить `d_rep_p / d_rep_g / rep_valid` (w_rep=0.10, метрика `gan/d_rep_acc`) в `r3gan_disc_loss` и шаг D в `train_phase3_alt.py`. 3) Поднять пол `AdaptiveDiscController`: `min_fake_weight=0.20` (вместо 0.05) и `gan_d_min_lr_mult=0.25` (вместо 0.05). 4) Сократить `gan_disc_warmup` со 100 до 20 шагов при загрузке обученных весов D из `step_53000.pt`. 5) Сохранить режим `noise_schedule='gan_split'` (t<=0.92), 1-Step GAN на t=1.0 и буферную зону `(0.92, 1.0)` (с первым прыжком инференса `1.0 -> 0.65..0.70`) из ADR 154.

## Consequences
Положительные: (1) D получает явную границу против mode collapse (повторы 1–3 ячеек) и против исчезновения VOID-хвоста (40% заполнения всего холста), не накладывая искусственных эвристических костылей на генератор; (2) поднятый пол контроллера (min_lr_mult=0.25, min_fake_weight=0.20) не даёт D «засыпать» и позволяет закрывать новые шорткаты G в реальном времени; (3) gan_disc_warmup=20 экономит ~80 шагов при переиспользовании обученного D из step_53000.pt. Риски: небольшое увеличение стоимости шага D (6 проходов вместо 5, ~+15% времени шага GAN) при сохранении прежнего пикового VRAM за счёт немедленного освобождения графа перед R1/R2.

## Alternatives Considered & Rejected
1) Добавление явных эвристических штрафов l_div (repulsion) и VOID-якоря непосредственно в лосс генератора G на t=1.0 — отклонено пользователем в пользу чистой парадигмы GAN (закрытие шорткатов силами самого D). 2) Продолжение прогона 54000 без правок в надежде, что d_ema_p пробьёт 0.72 и разбудит D — высокий риск глубокого закрепления mode collapse.

## Invariants & Rules for AI
MUST: (1) Решать шорткаты генератора (повторы, пропажа VOID, смешение языков, перестановки) через контрастивные негативы и адаптацию D, а не через разрушение изоляции t=1.0 vs t<=0.92. (2) Держать пол AdaptiveDiscController не ниже min_lr_mult=0.20..0.25 и min_fake_weight=0.20, чтобы D не засыпал при высоком d_ema_p. (3) При загрузке предобученных весов D через --init-from-ema использовать короткий warmup (<=20 шагов). MUST NOT: (1) Оставлять D без repeat-негатива при 1-Step GAN на t=1.0.

## Scope & Affected Files
- `experiments/phase 3 alt/latent_discriminator.py`
- `experiments/phase 3 alt/train_phase3_alt.py`
- `experiments/phase 3 alt/Kaggle/train_phase3_alt_safe_notebook.ipynb`

## Verification
py_compile на latent_discriminator.py и train_phase3_alt.py; unit smoke-тест build_token_repeat_negative + r3gan_disc_loss (d_rep_acc=1.0); проверка JSON и 0 missing CLI keys в Kaggle-ноутбуке; контроль на Kaggle 2xT4: рост val/onestep_t1_div (>0.20+), падение val/onestep_t1_{rad,ent}, возврат void_start к реальной длине при сохранении val/rollout_t65_tok_acc>=0.83.
