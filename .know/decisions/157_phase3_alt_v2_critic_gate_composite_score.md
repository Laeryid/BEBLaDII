<!-- created: 2026-12-07 -->
<!-- status: superseded -->
<!-- superseded_by: 158 -->
<!-- supersedes: 156 -->
# ADR 157: Phase 3 Alt v2 Stage 3c: Composite Semantic Score in CriticReadinessGate

> [!WARNING]
> **This ADR is superseded by [ADR 158: Phase 3 Alt v2 Stage 3d: Hysteresis Freeze-D, Logit-Space NoiseRadar Manifold Anchor и Colab CLI](./158_phase3_alt_v2_stage3d_freeze_d_radar_anchor.md).**

**Status**: Superseded by [ADR 158](./158_phase3_alt_v2_stage3d_freeze_d_radar_anchor.md)
**Date**: 2026-12-07  
**Supersedes**: [ADR 156](./156_phase3_alt_v2_latent_concept_critic_gate_mode_seeking.md)  
**Git Commit**: `ad14f90` (branch: `main`)  
**Author**: Bogdan Buliakov  
**Environment**: Python 3.12.13, Windows 11 (ki-manager v2.4.0.dev3)  

## Context and Problem
Запуск Stage 3c (ADR 156, шаги 53000 -> 55750, ~2600 обновлений критика) подтвердил, что 18.49M латентный Transformer-критик без декодера успешно выучил смысловые задачи в Gr(8,128): gan/d_loss снизился 0.65 -> 0.20, d_wrong_acc достиг 0.85-1.00, d_mix_acc 0.80-0.95, d_rep_acc 0.95-1.00. Однако самая сложная задача без токенной грамматики — d_shuf_acc (перестановка концептов внутри одного ответа) — росла медленнее (~0.68-0.72), из-за чего жёсткое AND-условие (ema_shuf >= 0.72 подряд 15 раз) удерживало CriticReadinessGate закрытым все 2600 шагов (OneStep(t1) остался на epsSim=0.994, div=0.051).

## Decisions Made
Заменить жёсткое AND-условие в CriticReadinessGate.update на взвешенный композитный смысловой скор avg_sem = 0.35*ema_wrong + 0.25*ema_mix + 0.20*ema_shuf + 0.20*ema_rep >= thr_avg с мягким полом по каждой метрике (wrong>=0.70, mix>=0.65, shuf>=0.58, rep>=0.75). В Kaggle-ноутбуке выставить gan_gate_shuf=0.60, gan_gate_streak=10 и init_from_ema=False для продолжения с обученного критика (55500+).

## Consequences
Положительные: ни одна наиболее сложная латентная метрика (d_shuf_acc) не блокирует открытие шлюза при уже созревшем по смыслу критике; позволяет продолжить обучение с шага 55500+ (init_from_ema=False), сохранив ~2600 шагов предобучения 18.5M критика, и открыть шлюз за ~10 шагов. Риски: минимальные, так как мягкий пол (wrong>=0.70, mix>=0.65, shuf>=0.58, rep>=0.75) по-прежнему исключает открытие на случайном уровне 0.50.

## Scope & Affected Files
- `experiments/phase 3 alt/latent_discriminator.py`
- `experiments/phase 3 alt/Kaggle/train_phase3_alt_safe_notebook.ipynb`
