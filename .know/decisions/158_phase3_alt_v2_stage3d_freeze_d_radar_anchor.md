<!-- created: 2026-12-08 -->
<!-- status: superseded -->
<!-- superseded_by: 159 -->
<!-- supersedes: 157 -->
# ADR 158: Phase 3 Alt v2 Stage 3d: Hysteresis Freeze-D, Logit-Space NoiseRadar Manifold Anchor и Colab CLI

> [!WARNING]
> **This ADR is superseded by [ADR 159: Phase 3 Alt v2 Stage 3e: Relativistic Hinge Loss (margin=2.0), лёгкий R1=0.1, radar_w=0.005 и сброс D с 57000](./159_phase3_alt_v2_stage3e_relativistic_hinge_reset_disc.md).**

**Status**: Superseded by [ADR 159](./159_phase3_alt_v2_stage3e_relativistic_hinge_reset_disc.md)
**Date**: 2026-12-08  
**Supersedes**: [ADR 157](./157_phase3_alt_v2_critic_gate_composite_score.md)  
**Git Commit**: `ad14f90` (branch: `main`)  
**Author**: Bogdan Buliakov  
**Environment**: Python 3.12.13, Windows 11 (ki-manager v2.4.0.dev3)  

## Context and Problem
В Stage 3c (ADR 156–157, прогон 53000 -> 59000) латентный смысловой критик 18.49M + `CriticReadinessGate` + `Mode-Seeking` успешно сломали детерминированный барицентр на `t=1.0`: `val/onestep_t1_eps_sim` упал с `0.994` до `0.47–0.51`, `OneStep div` вырос с `0.052` до `0.531`, а `Gen rad` снизился с `0.184` до `0.029`.
Однако после шага ~57750 проявились три регрессии (подтверждено W&B и CPU-диагностикой `step_59000.pt`):
1. **Непробиваемая стена критика (`d_gap: 10.0 -> 11.5`, `d_ema_p = 0.9995`)**: даже при минимальном `d_lr_mult = 0.08` и `w_fake = 0.10` бинарная дискриминация значительно проще генерации 128-ячеечного холста, поэтому критик продолжал убегать от генератора за ~1500 обновлений.
2. **Уход с многообразия концептов на `t=1.0` (`onestep_t1_rad: 0.055 -> 0.202`)**: пытаясь пробить стену decoder-free критика, генератор начал выходить за пределы многообразия валидных концептов (`<pad>` и битые UTF-8 байты в `OneStep(t=1.0)`).
3. **Эрозия денойзера и следования промпту**: при `gan_grad_balance = 0.80` метрики `Rollout(t65->0) TokAcc` упали с `0.806` (56k) до `0.644` (59k), а `CFG_dSim(t95)` — с `+0.0273` до `+0.0046`. При этом `ms_loss` с `56.1k` был равен `0.000` (источник давления — именно GAN-градиент).

На шаге `57000` барицентр уже сломан (`epsSim=0.595`, `div=0.413`), критик уже обучен (`wrong=0.93, shuf=0.75, mix=0.83, rep=0.995`), но дрейф ещё не начался (`rad=0.102`, `Rollout TokAcc=0.721`, `CFG_dSim(t95)=+0.0122`).

## Decisions Made
Принято решение **Stage 3d** со стартом от `phase3_alt_step_57000.pt` (`init_from_ema=False`, сохранение чекпоинтов в `.../checkpoints/`, запуск через Colab CLI):

1. **Hysteresis Freeze-D в `AdaptiveDiscController`** (`latent_discriminator.py`, `train_phase3_alt.py`):
   - При `ema_p_fake >= gan_freeze_high` (`0.85`) полностью замораживать обновления критика (`d_paused = True`, 0 шагов `opt_disc.step()`, пропуск негативов и `R1/R2`).
   - Продолжать отслеживать `d_p_fake` / `d_acc` / `d_gap` бесплатно на шаге генератора и обновлять `ema_p_fake` с DDP-синхронизацией.
   - Размораживать критика (`d_paused = False`), когда `ema_p_fake <= gan_unfreeze_low` (`0.70`) **или** срабатывает защитный потолок `gan_max_pause_steps = 150` GAN-шагов генератора (1 проверочный шаг `D` против эксплойта статичного критика).
   - При загрузке legacy-чекпоинта (без ключа `d_paused`, но с `ema_p_fake >= freeze_high`) автоматически стартовать в `d_paused = True`.
2. **Manifold Anchor (`compute_gen_radar_loss`)** (`latent_discriminator.py`, `train_phase3_alt.py`):
   - Добавить дифференцируемый margin-штраф замороженного `NoiseRadarHead` (`gan_radar_weight = 0.05`, `gan_radar_target = 0.05`) по не-VOID клеткам `V_gen_ans` в пространстве **логитов** `sigma_cell_logits`: `0.25 * F.relu(sigma_cell_logits - logit(target_rad))`. Работа в логитах исключает затухание градиента `sigmoid` при `sigma_cell_hat -> 1.0`, а `compute_dict_stats` (131K словарь) остаётся под `no_grad`.
3. **Снижение `gan_grad_balance`: `0.80 -> 0.40`** для защиты денойзера (`Rollout(t65->0)`) и `CFG_dSim(t95)`.
4. **Поддержка точечного GCS-резюма и синхронизация Colab CLI**:
   - В `train_phase3_alt.py` поддержано скачивание конкретного файла из GCS через `--resume-ckpt phase3_alt_step_57000.pt` (или `gs://...`).
   - В `colab_remote_train.py`, `run_colab_session.py` и `train_phase3_alt_safe_notebook.ipynb` добавлены все флаги Stage 3c/3d.

## Consequences
- **Ожидаемая динамика («догонялки»)**: при старте с `phase3_alt_step_57000.pt` критик немедленно встаёт на паузу (0 шагов `opt_disc.step()`), генератор на многообразии (`rad <= 0.05`) пробивает `d_ema_p` ниже `0.70`, критик включается, снова убегает `>= 0.85` и засыпает.
- **Ускорение шага**: при `d_paused=True` пропускаются 6 forward-проходов негативов, `l_d.backward()`, `R1/R2` и `opt_disc.step()` (~30% экономии времени на GAN-шагах).
- **Сохранение качества денойзера и промпта**: снижение `gan_grad_balance` с `0.80` до `0.40` и logit-space `NoiseRadar` должны восстановить `Rollout(t65->0) TokAcc` обратно к `0.80+`, сохранить `CFG_dSim(t95)` и убрать `<pad>`/битый UTF-8 в `OneStep(t=1.0)`.
- **Риск**: при слишком большом `max_pause_g_steps` генератор может находить локальные эксплойты статичного критика (смягчено страховкой `150` GAN-шагов и `NoiseRadar` manifold anchor).

## Alternatives Considered & Rejected
- **Продолжать с `step_59000.pt`**: отклонено — модель уже ушла с многообразия (`onestep_t1_rad=0.202`) и потеряла `CFG_dSim(t95)=0.0046`; откат на `57000` экономит ~12–15ч по сравнению с `53000` и даёт чистую базу.
- **Снижать `d_lr_mult` ниже `0.05` без полной заморозки**: отклонено — на `57000 -> 59000` даже при `d_lr_mult=0.08` и `w_fake=0.10` критик продолжал увеличивать `d_gap` с `10.0` до `11.5`.
- **Сразу добавлять 2-Step Detached Rollout / второй критик для `t in [0.5, 0.95]`**: отложено на Stage 3e, чтобы сначала изолированно подтвердить динамику «догонялок» (`Freeze-D`) и удержание многообразия (`NoiseRadar`).

## Invariants & Rules for AI
- **MUST** вычислять `compute_gen_radar_loss` в пространстве логитов (`sigma_cell_logits`), а не вероятностей `sigma_cell_hat`, иначе при `rad -> 1.0` градиент `sigmoid` затухает в `0`.
- **MUST** обновлять `disc_ctrl.ema_p_fake` даже при `d_paused == True` (через уже вычисленные `d_real` / `d_fake` на шаге `G`) с DDP `all_reduce`, иначе контроллер не узнает, когда `G` догнал `D`.
- **MUST NOT** включать `Freeze-D` во время фазы разогрева/закрытого `CriticReadinessGate` (`in_disc_warmup == True`).
- **MUST** сохранять и восстанавливать `d_paused`, `pause_g_steps`, `pause_events` в `AdaptiveDiscController.state_dict()`.

## Scope & Affected Files
- `experiments/phase 3 alt/latent_discriminator.py`
- `experiments/phase 3 alt/train_phase3_alt.py`
- `experiments/phase 3 alt/Colab/colab_remote_train.py`
- `experiments/phase 3 alt/Colab/run_colab_session.py`
- `experiments/phase 3 alt/Kaggle/train_phase3_alt_safe_notebook.ipynb`

## Verification
- `py_compile` для `latent_discriminator.py`, `train_phase3_alt.py`, `Colab/colab_remote_train.py`, `Colab/run_colab_session.py` — exit 0.
- CPU smoke-тест (`test_stage3d_smoke.py`): подтверждён гистерезис Freeze-D (legacy resume -> pause -> max_pause_g_steps cap -> re-pause -> natural unpause при `ema_p <= 0.70` -> state_dict), подтверждён ненулевой конечный градиент logit-space `compute_gen_radar_loss` (`mean_rad=1.0000, grad_norm=0.4561`), проверены 107 ключей Kaggle-блокнота и синхронность 10 флагов Stage 3c/3d в Colab CLI.
