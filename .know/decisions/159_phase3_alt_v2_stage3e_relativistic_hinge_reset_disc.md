<!-- created: 2026-12-08 -->
<!-- status: superseded -->
<!-- superseded_by: 160 -->
<!-- supersedes: 158 -->
# ADR 159: Phase 3 Alt v2 Stage 3e: Relativistic Hinge Loss (margin=2.0), лёгкий R1=0.1, radar_w=0.005 и сброс D с 57000

> [!WARNING]
> **This ADR is superseded by [ADR 160: Phase 3 Alt v2 Stage 3f: 2-Step Detached Euler Rollout (1.0 -> t_mid -> 0) в GAN и radar_w=0.05](./160_phase3_alt_v2_stage3f_twostep_euler_gan.md).**

**Status**: Superseded by [ADR 160](./160_phase3_alt_v2_stage3f_twostep_euler_gan.md)
**Date**: 2026-12-08  
**Supersedes**: [ADR 158](./158_phase3_alt_v2_stage3d_freeze_d_radar_anchor.md)  
**Git Commit**: `5ae248a` (branch: `main`)  
**Author**: Bogdan Buliakov  
**Environment**: Python 3.12.13, Windows 11 (ki-manager v2.4.0.dev3)  

## Context and Problem
Прогон Stage 3d (`57000 -> 57750`, ADR 158) подтвердил, что `NoiseRadar` + `Freeze-D` полностью остановили уход с многообразия (`OneStep(t1) rad: 0.103 -> 0.043`, `Gen rad: 0.064 -> 0.026`) и удержали критика на паузе (всего 3 шага `D` за 750 шагов `G`).
Однако даже против замороженного `D` генератор не смог сдвинуть `d_gap ≈ 10` вниз. Локальная CPU-диагностика `step_57750.pt` (`diagnose_gan_grads_57750.py`) вскрыла 3 поломки самого механизма соревнования:
1. **Неограниченный `softplus(-(r - f))` сломал баланс задач `D`**: за 3478 шагов лёгкие задачи (`real_blur` и `fake`) раздули логиты `D` до `+7.23 / -5.7` (`gap = +12.97`), тогда как семантические негативы (`wrong_prompt`, `real_mix`, `real_shuf`) оказались сжаты в зазор `0.00` (`< 0.005`) на вершине плато.
2. **Тяжёлый `R1/R2 (gamma=2.0)` сплющил градиент `dD/dV` до `rms = 3e-5`**: в 5-шаговом overfit-тесте чистого `AdamW(lr=2e-4)` на одном батче `d_gap` падал всего на `-0.02`/шаг (`12.97 -> 12.87`), независимо от `w=0.05` или `0.15`.
3. **Дисбаланс сигналов на шаге `G`**: на `output_head` сигнал `NoiseRadar` (`0.05 * 1.58 = 0.079`) был в **29 раз громче** сигнала критика (`0.04 * 0.068 = 0.0027`), а `l_geo` (`0.0096`) — в 3.5 раза громче. При этом `cos(g_adv, g_fm) = +0.14 .. +0.18` (GAN и FM не конфликтуют).

## Decisions Made
Принято решение **Stage 3e** — починить сам механизм соревнования со стартом от `phase3_alt_step_57000.pt` и сбросом только весов критика (`--gan-reset-disc`):

1. **Relativistic Hinge Loss (`--gan-loss-type rp_hinge --gan-hinge-margin 2.0`)** в `r3gan_disc_loss` и `r3gan_gen_loss` (`latent_discriminator.py`, `train_phase3_alt.py`):
   - Для `D`: `F.relu(margin - (r - n))` по `patch` и `global`. При достижении `gap >= 2.0` градиент по лёгким задачам (`blur`, `fake`) строго обнуляется, автоматически переключая ёмкость `D` на семантику (`w_wrong=0.35`, `w_shuf=0.20`, `w_mix=0.15`, `w_rep=0.15`, `w_blur=0.05`).
   - Для `G`: `F.relu(margin - (d_fake - d_real_det))` — постоянный не-затухающий градиент `-1` до обгона реала на `margin`.
   - Выбор `margin = 2.0` согласован со шкалой `Freeze-D` (`sigmoid(2.0) = 0.881 > freeze_high=0.85`, `sigmoid(0.85) = 0.700 = unfreeze_low`).
2. **Облегчение `R1/R2`: `gan_r1_gamma: 2.0 -> 0.1`** — при ограниченном Hinge-зазоре не требуется агрессивное подавление градиента, `dD/dV` остаётся живым.
3. **Выравнивание веса `NoiseRadar`: `gan_radar_weight: 0.05 -> 0.005`** — сохраняет защиту многообразия (`target=0.05`), не заглушая сигнал критика.
4. **Флаг `--gan-reset-disc`** в `load_alt_checkpoint`, `colab_remote_train.py`, `run_colab_session.py` — при старте от `57000` сбрасывает только `disc`, `opt_disc`, `disc_ctrl`, `critic_gate`, полностью сохраняя генератор, EMA и его оптимизаторы.

## Consequences
- **Честное соревнование без костылей (`tanh`/`Feature Matching`)**: лёгкие задачи (`blur`/`fake`) автоматически обнуляют градиент `D` при `gap >= 2.0`, не вытесняя семантику (`wrong_prompt`, `mix`, `shuf`) в шум `0.002`.
- **Живой градиент `D -> G`**: без перераздувания логитов и с `R1=0.1` производная `dD/dV` не схлопывается в `3e-5`, а `NoiseRadar` (`w=0.005`) перестаёт перекрикивать критика в 29 раз.
- **Чистая совместимость с `Freeze-D`**: при `hinge_margin=2.0` (`sigmoid(2.0)=0.881 > freeze_high=0.85`, `sigmoid(0.85)=0.700 = unfreeze_low`) существующий гистерезис `AdaptiveDiscController` работает без перенастройки.
- **Время разогрева `D`**: при `--gan-reset-disc` критик 18.5M переобучится с нуля до открытия `CriticReadinessGate` (~15–20 мин на L4), после чего сразу начнётся конкурентная фаза с `Freeze-D`.

## Alternatives Considered & Rejected
- **`logit_cap = 4.0 * tanh(x / 4.0)` поверх `softplus`**: отклонено — искусственный костыль, который дополнительно зануляет градиент `D -> G` при насыщении `tanh`.
- **`Feature Matching` сразу в Stage 3e**: отложено — сначала проверяем чистый механизм соревнования на Relativistic Hinge Loss без дополнительных подпорок.
- **Старт с `57750`**: отклонено — за 750 шагов `G` почти не получил полезного GAN-сигнала (`Rollout TokAcc` просел `0.719 -> 0.665`), старт с `57000` даёт более чистое состояние денойзера.

## Invariants & Rules for AI
- **MUST** при `loss_type="rp_hinge"` держать `hinge_margin >= 1.8` (по умолчанию `2.0`), если используется `Freeze-D` с `freeze_high=0.85` (`logit(0.85) = 1.735`), иначе `sigmoid(gap)` никогда не достигнет порога заморозки.
- **MUST NOT** использовать `--gan-reset-disc` во второй и последующих сессиях того же прогона Stage 3e — флаг предназначен только для первой сессии при переходе с `rp_softplus` на `rp_hinge`.
- **MUST** держать `gan_radar_weight <= 0.01`, чтобы норма `||w_rad * g_rad||` не подавляла `||w_eff * g_adv||`.

## Scope & Affected Files
- `experiments/phase 3 alt/latent_discriminator.py`
- `experiments/phase 3 alt/train_phase3_alt.py`
- `experiments/phase 3 alt/Colab/colab_remote_train.py`
- `experiments/phase 3 alt/Colab/run_colab_session.py`
- `experiments/phase 3 alt/Kaggle/train_phase3_alt_safe_notebook.ipynb`

## Verification
- `py_compile` для `latent_discriminator.py`, `train_phase3_alt.py`, `Colab/colab_remote_train.py`, `Colab/run_colab_session.py` — exit 0.
- CPU smoke-тест (`task-3346`): подтверждено обнуление `r3gan_disc_loss(..., loss_type="rp_hinge", hinge_margin=2.0)` при `gap=2.5 >= 2.0`, живой градиент `r3gan_gen_loss`, валидность JSON блокнота и синхронность CLI-флагов (`gan_loss_type`, `gan_hinge_margin`, `gan_reset_disc`).
