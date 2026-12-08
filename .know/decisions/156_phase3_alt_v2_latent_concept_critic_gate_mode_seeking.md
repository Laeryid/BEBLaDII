<!-- created: 2026-12-06 -->
<!-- status: superseded -->
<!-- superseded_by: 157 -->
<!-- supersedes: 155 -->
# ADR 156: Phase 3 Alt v2 Stage 3c: Latent Concept Critic (18.5M) + Metric Gate + Mode-Seeking on t=1.0

> [!WARNING]
> **This ADR is superseded by [ADR 157: Phase 3 Alt v2 Stage 3c: Composite Semantic Score in CriticReadinessGate](./157_phase3_alt_v2_critic_gate_composite_score.md).**

**Status**: Superseded by [ADR 157](./157_phase3_alt_v2_critic_gate_composite_score.md)
**Date**: 2026-12-06  
**Supersedes**: [ADR 155](./155_phase3_alt_v2_disc_repeat_negative_and_floor.md)  
**Git Commit**: `0c8fb7c` (branch: `main`)  
**Author**: Bogdan Buliakov  
**Environment**: Python 3.12.13, Windows 11 (ki-manager v2.4.0.dev3)  

## Context and Problem
Прямая диагностика чекпоинта step_53750.pt (ADR 155) на CPU показала две фундаментальные причины схлопывания OneStep(t=1.0) (div 0.095 -> 0.053, ent 6.56 -> 6.88) даже при сбалансированной игре R3GAN и d_rep_acc=1.0: (1) за 53k шагов FM/MSE модель научилась полностью игнорировать направление стартового шума на t=1.0 — SimGr(G(eps1), G(eps2)) = 0.9898 (rel_diff=0.1084 против 0.8582 на t=0.90), из-за чего G(t=1.0) ведёт себя как детерминированный G(prompt) и математически обречён на mode collapse; (2) ProjectedTokenDiscriminator прогоняет 1-шаговый выход через замороженный декодер и MultiScaleConvStem1D, навязывая на t=1.0 локальную морфологию/грамматику вместо макро-плана смыслов. При этом языковая «начитанность» уже закодирована Энкодером в самих концептах Gr(8,128) (96D sem + 16D syn + 16D pos).

## Decisions Made
Перевести Stage 3c (старт с 53000_EMA, gan_split t<=0.92) на полноценный латентный Transformer-критик LatentPatchDiscriminator (~18.49M: d_model=384, heads=6, d_ff=1024, 6 ans-слоёв + 2 prompt-слоя + AttentionPool1D, без декодера) с 5 латентными смысловыми негативами (wrong_prompt, mix, shuffle, repeat, blur), metric-gated независимым обучением (CriticReadinessGate: Фаза A — D учится только на смысловых негативах w_fake=0, G не получает GAN-градиента; открытие шлюза при ema_wrong>=0.72, ema_mix>=0.75, ema_shuf>=0.72, ema_rep>=0.80 подряд 15 обновлений D, затем линейный ramp-in 100 шагов G) и Mode-Seeking регуляризацией на t=1.0 (F.relu(SimGr(G(eps1), G(eps2)) - 0.35) на не-VOID ячейках + метрика val/onestep_t1_eps_sim).

## Consequences
Положительные: критик (18.49M) работает напрямую в Gr(8,128) без грамматического узкого горлышка декодера (~4x быстрее по attention на 128 ячейках), не мешает генератору до достижения смыслового понимания (Metric Gate), а Mode-Seeking принудительно восстанавливает зависимость G(t=1.0) от стартового шума eps. Риски: необходимость контролировать баланс D vs G после открытия шлюза (закрыто AdaptiveDiscController + 65% веса на смысловых негативах + линейный ramp-in 100 шагов G).

## Scope & Affected Files
- `experiments/phase 3 alt/latent_discriminator.py`
- `experiments/phase 3 alt/train_phase3_alt.py`
- `experiments/phase 3 alt/Kaggle/train_phase3_alt_safe_notebook.ipynb`
