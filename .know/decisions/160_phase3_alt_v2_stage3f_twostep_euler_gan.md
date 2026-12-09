<!-- created: 2026-12-09 -->
<!-- status: accepted -->
<!-- supersedes: 159 -->
# ADR 160: Phase 3 Alt v2 Stage 3f: 2-Step Detached Euler Rollout (1.0 -> t_mid -> 0) в GAN и radar_w=0.05

**Status**: accepted  
**Date**: 2026-12-09  
**Supersedes**: [ADR 159](./159_phase3_alt_v2_stage3e_relativistic_hinge_reset_disc.md)  
**Git Commit**: `5fb1af7` (branch: `main`)  
**Author**: Bogdan Buliakov  
**Environment**: Python 3.12.13, Windows 11 (ki-manager v2.4.0.dev3)  

## Context and Problem
Прогон Stage 3e (`58000 -> 61000`, ADR 159) доказал работоспособность механизма соревнования `RpHinge (margin=2.0) + Freeze-D`: прошло ~15 полных циклов `PAUSED <-> UNPAUSED`, `CFG_dSim(t95)` вырос 9 eval подряд (`+0.0062 -> +0.0103`), `TokAcc` достиг `0.990`, `Sim_Gr=0.9652 (hi=0.5360)`, появился осмысленный `VOID`-хвост (`void_start=89–92 / 110`), `OneStep(t1) ent` упала с `6.46` до `4.85`.
Однако сохранились две проблемы:
1. **Exposure bias на `t ∈ [0.50, 0.85]`**: на FM-обучении модель видит только идеально зашумлённый GT, а на GAN-обучении — только `t=1.0`. В результате на инференсе `Gen(1->0)` снижает `rad`, но кристаллизует уже ошибочный/разноязычный черновик из `t=1.0`, не умея переписывать ошибки на средних/высоких `t`.
2. **Уход `OneStep(t1) rad` (`0.070 -> 0.331`)**: при `gan_radar_weight=0.015` живой `RpHinge`-критик пересиливал якорь многообразия, из-за чего `Gen(1->0) div` просел `0.382 -> 0.305`.

## Decisions Made
Принято решение **Stage 3f** со стартом от `phase3_alt_step_61000.pt` (без сброса `D`):

1. **2-Step Detached Euler Rollout (`1.0 -> t_mid -> 0`) в `rollout_pure_noise_ode_diff` и `train_phase3_alt.py`**:
   - В `gan_twostep_prob = 0.40` (40% GAN-шагов; 60% остаются на `t=1.0 -> 0`) сэмплируется промежуточная точка `t_mid ~ U(0.50, 0.85)` (с DDP `broadcast`).
   - **Шаг 0 (`torch.no_grad()`):** из чистого шума $V_{t=1} = \varepsilon_1 \sigma$ модель предсказывает черновик $\hat{V}_0^{(1)}$ и делает **неполный Euler ODE шаг** (с тем же шумом $\varepsilon_1$ и `compute_axis_t`, в точности как на инференсе):
     $$V_{t_{\text{mid}}} = \hat{V}_0^{(1)} + \frac{t_{\text{mid,ax}}}{t_{1,\text{ax}}}\left(V_{t=1} - \hat{V}_0^{(1)}\right).$$
   - **Шаг 1 (`with_grad=True`, с CFG при `0.25 <= t_mid <= 0.95`):** из $V_{t_{\text{mid}}}$ модель предсказывает финальный $\hat{V}_0^{(2)}$, который оценивается тем же `RpHinge` критиком $D$, `NoiseRadar` и `geo_reg`.
   - На 2-step шаге `Mode-Seeking` (`l_ms_g`) отключается (он нужен только для разбиения барицентра на `t=1.0`).
   - Логирование в W&B: `gan/twostep` (`0/1`), `gan/t_start` (`1.0` или `t_mid`).
2. **Усиление `NoiseRadar` якоря: `gan_radar_weight: 0.015 -> 0.05`** (`target=0.05`) для возврата `OneStep(t1) rad` с `0.33` на многообразие при живом `RpHinge`-критике.

## Consequences
- **Прямое устранение exposure bias на `t ∈ [0.50, 0.85]`**: генератор впервые видит на входе реальные промежуточные точки собственного первого шага `1.0 -> t_mid` (в точной геометрии Euler ODE инференса) и получает от критика прямой градиент на исправление ошибок черновика, противоречий с промптом и дописывание деталей.
- **Минимальный оверхед**: шаг 0 (`1.0 -> t_mid`) выполняется под `torch.no_grad()` без графа и без затрат VRAM (~3% к времени шага), а `D` остаётся прежним 18.5M `LatentPatchDiscriminator` без второго критика.
- **Возврат `OneStep(t1) rad` на многообразие**: подъём `gan_radar_weight` до `0.05` должен вернуть `OneStep rad` с `0.331` обратно под `0.10`, не подавляя живого `RpHinge`-критика.

## Alternatives Considered & Rejected
- **Отдельный второй критик для `t ∈ [0.5, 0.95]`**: отклонено — текущий 18.5M `LatentPatchDiscriminator` оценивает чистый $\hat{V}_0$ независимо от числа шагов его получения; второй критик лишь удвоил бы VRAM и усложнил баланс.
- **Ренойзинг черновика свежим шумом $\varepsilon_2$ (`add_axis_shifted_noise`)**: отклонено в пользу неполного Euler ODE шага с исходным $\varepsilon_1$ — точное совпадение с инференсом `Gen(1->0)` и `Jump`.

## Invariants & Rules for AI
- **MUST** выполнять шаг 0 (`1.0 -> t_mid`) в 2-Step Detached Euler Rollout строго под `torch.no_grad()` и с `.detach()`, иначе двойной BPTT через 10-слойный диффузионный трансформер удвоит VRAM и смешает градиенты `t=1.0` и `t_mid`.
- **MUST** использовать неполный Euler ODE шаг с тем же шумом $\varepsilon_1$ (`v0 + (t_mid_ax / t_1_ax) * (V_1 - v0)`), а не ренойзинг свежим $\varepsilon_2$, чтобы геометрия $V_{t_{\text{mid}}}$ 1-в-1 совпадала с ODE-инференсом.
- **MUST NOT** применять `Mode-Seeking` (`l_ms_g`) на 2-step шаге (`use_twostep_gan == 1`).

## Scope & Affected Files
- `experiments/phase 3 alt/latent_discriminator.py`
- `experiments/phase 3 alt/train_phase3_alt.py`
- `experiments/phase 3 alt/Colab/colab_remote_train.py`
- `experiments/phase 3 alt/Colab/run_colab_session.py`
- `experiments/phase 3 alt/Kaggle/train_phase3_alt_safe_notebook.ipynb`

## Verification
- `py_compile` для `latent_discriminator.py`, `train_phase3_alt.py`, `Colab/colab_remote_train.py`, `Colab/run_colab_session.py` — exit 0.
- CPU smoke-тест (`task-3541`): подтверждена трасса вызовов `[(1.0, grad=False, m=1.0), (0.65, grad=True, m=1.0), (0.65, grad=False, m=0.0), (0.65, grad=True, m=1.0)]`, ненулевой градиент на шаге 1, валидность JSON блокнота и синхронность CLI-флагов (`gan_twostep_prob`, `gan_twostep_t_min`, `gan_twostep_t_max`).
