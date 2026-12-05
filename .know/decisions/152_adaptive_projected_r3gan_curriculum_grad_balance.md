<!-- created: 2026-12-05 -->
<!-- status: superseded -->
<!-- superseded_by: 153 -->
# ADR 152: Adaptive Projected R3GAN: контроллер D, баланс градиента GAN/FM, Instance Noise и Curriculum t_start + CFG

> [!WARNING]
> **This ADR is superseded by [ADR 153: Any-Order Progressive Crystallization (Diffusion Forcing) и --init-from-ema в Phase 3 Alt v2](./153_phase3_alt_v2_any_order_diffusion_forcing.md).**

**Status**: Superseded by [ADR 153](./153_phase3_alt_v2_any_order_diffusion_forcing.md)
**Date**: 2026-12-05  
**Git Commit**: `05f219a` (branch: `main`)  
**Author**: Bogdan Buliakov  
**Environment**: Python 3.12.13, Windows 11 (ki-manager v2.4.0.dev3)  

## Context and Problem
Боевой прогон `ProjectedTokenDiscriminator` (ADR 151) с `step_52250.pt` до `step_55000.pt` (`bebladii-p3a-13724`, W&B `5pev9gxc`) и последующий CPU-рентген `step_55000.pt` выявили, что сам критик полностью зрячий (`real_match = +3.49`, `real_wrong = -2.63`, `real_mix = -8.86`, `real_shuf = -10.97`), а геометрия генерации вылечена (`val/gen_div: 0.15 → 0.835`, `val/gen_rad: 0.20 → 0.094`, `val/gen_ent: 6.82 → 2.83`), но качество текстов ухудшилось по трём причинам:
1. **Стена перекачанного `D` и огромный градиент по `G`**: `D` при постоянном `lr=2e-4` против `G` на хвосте косинуса (`lr_m ≈ 0.05`) ушёл в `p(R>F) = 0.9999..1.0000`, `d_loss = 0.0000`, `gap = 15`, выдавая `||∇_V G_loss|| = 11.04`. Это переписало `31.3%` весов ядра и `41.9%` `prompt_adapter`, обрушив `Rollout(t65->0) TokAcc` (`0.829 → 0.680 EMA / 0.620 ONL`) и монотонно посадив `val/cfg_contrast_hi`, `val/cfg_dsim_t75`, `val/cfg_dsim_t95`.
2. **Adversarial shortcut**: при дрейфе весов `55k_ONL vs 55k_EMA = 0.0138` (`1.38%`) `D` оценивал `ONL` на `+4.55` балла выше (`-11.41 → -6.85`), хотя тексты `ONL` оставались мусором, а `rad` и `Rollout(t65->0)` были хуже — `add_noise=False` на `G`-шаге и слабый `R1/R2 (0.5)` позволяли `G` атаковать `D` микровозмущениями через замороженный декодер.
3. **Разрыв задачи `t=1.0 → 0` за 4–8 шагов при `CFG=1.0`**: самый дешёвый способ для `G` сбросить `g_loss` с `16` до `10` оказался взрыв барицентра в резкий мультиязычный мусор, жертвуя языком и промптом.

## Decisions Made
Внедрить в `latent_discriminator.py` и `train_phase3_alt.py` комплексную стабилизацию протокола обучения `ProjectedTokenDiscriminator` (без изменения архитектуры критика из ADR 151):
1. **`AdaptiveDiscController` (ADA-style)**:
   - Отслеживает `ema_p_fake = EMA(sigmoid(d_real - d_fake))` (синхронизируется через `dist.all_reduce(AVG)` в DDP; сохраняется/восстанавливается в чекпоинте в `disc_ctrl_state_dict`).
   - Держит `D` в целевом коридоре `[0.65, 0.80]`, динамически масштабируя `lr_D` (`lr_mult ∈ [0.05, 1.0]`, `step_down=0.92`, `step_up=1.05`).
   - При `ema_p_fake ∈ [0.80, 0.88]` плавно режет вес `fake`-терма в `r3gan_disc_loss` с `0.45` до `0.05` (всегда `> 0` ради `DDP(find_unused_parameters=False)`), переключая фокус `D` на контрастивные негативы с усиленным промпт-весом (`w_wrong=0.35`, `w_mix=0.10`, `w_shuf=0.10`).
2. **Авто-балансировка нормы градиента GAN vs FM (VQGAN/SDXL-style)**:
   - Перед `l_g_total.backward()` вычисляется `w_eff = min(gan_g_weight, gan_grad_balance * ||∇_FM(output_head)|| / ||∇_GAN(output_head)||)` (`gan_grad_balance=0.20`, `gan_g_weight=0.06`), синхронизированный в DDP через `all_reduce(AVG)`.
3. **Симметричный Instance Noise + усиленный R1/R2**:
   - `gan_input_noise` повышен до `0.05` и включается (`add_noise=True`) на **обоих** шагах (`D` и `G`), `gan_r1_gamma` повышен с `0.5` до `2.0`.
4. **Curriculum по шуму `t_start` + CFG-роллаут**:
   - `rollout_pure_noise_ode_diff` расширен опциональными `V_0_ans`, `t_start < 1.0` (`add_axis_shifted_noise`) и `cfg_scale > 1.0` (`uncond`-проход под `torch.no_grad()` для экономии VRAM и усиления `cond`-градиента).
   - `t_start` сэмплируется из плавно растущего окна `0.70..0.85 → 0.80..1.00` за `gan_t_curriculum_steps=2000` шагов после warmup; `cfg_scale ∈ {1.0, 2.0}`.
5. **Обновление Kaggle-блокнота (`train_phase3_alt_safe_notebook.ipynb`)**:
   - Удалена устаревшая копия `train_phase3_alt.py` из ячейки блокнота, заменённая прямым импортом из репозитория + `TRAINING_CONFIG` с новыми параметрами для старта с `step_52250.pt`.

## Consequences
**Положительные:**
- `D` удерживается в рабочем «склоне» `p(R>F) ∈ [0.65, 0.80]` вместо насыщенной стены `gap = 15`, при этом при перевесе `D` продолжает тренироваться на контрастивных негативах (`wrong_prompt`, `mix`, `shuf`).
- Авто-балансировка градиента (`gan_grad_balance=0.20`, потолок `gan_g_weight=0.06`) защищает Flow Matching ядро, `prompt_adapter` и `Rollout(t65->0)` от перекоса даже при скачках `g_loss`.
- Симметричный Instance Noise (`0.05`) + усиленный `R1/R2 (gamma=2.0)` закрывают adversarial shortcut между `ONL` и `EMA`.
- Curriculum `t_start` (`0.70..0.85 → 0.80..1.00`) + CFG-роллаут (`1.0, 2.0`) дают генератору достижимую задачу на старте и поддерживают привязку к промпту (`val/cfg_dsim`).
- Kaggle-блокнот `train_phase3_alt_safe_notebook.ipynb` очищен от устаревшего 3500-строчного дубликата кода и импортирует актуальный `train_phase3_alt.py` напрямую из репозитория.

**Отрицательные / компромиссы:**
- Дополнительный `no_grad` uncond-проход внутри ODE-шага при `CFG > 1.0` немного увеличивает время GAN-шага (без роста пиковой VRAM для backward).
- Дополнительный `torch.autograd.grad(l_g_adv, anchor_param, retain_graph=True)` на `G`-шаге добавляет минимальный накладной расход (<1 мс) и требует синхронизации `w_eff` в DDP (`all_reduce(AVG)`).
- Эффективность схемы на длинном прогоне ещё предстоит подтвердить на Kaggle (старт с `step_52250.pt`).

## Alternatives Considered & Rejected
- **Только фиксированное снижение `gan_disc_lr` (без адаптивного контроллера и гейтинга `w_fake`)**: не адаптируется к меняющемуся косинусному LR генератора и не предотвращает повторное построение стены `gap=15` во время warmup или на поздних шагах.
- **Только адаптивный `lr_D` без Gradient Balancing, Instance Noise и Curriculum**: не закрывает adversarial shortcut (`+4.55` балла при `1.4%` дрейфе весов `ONL vs EMA`) и не защищает `prompt_adapter` / `Rollout(t65->0)` от разрушения на `t=1.0`.
- **Полный дифференцируемый `uncond`-проход при `CFG > 1.0` в `rollout_pure_noise_ode_diff`**: удваивает пиковую VRAM на backward (критично для Kaggle T4 15GB) без пользы для промпт-зависимости.

## Invariants & Rules for AI
- [MUST] `w_fake` в `r3gan_disc_loss` должен оставаться строго `> 0` (минимум `0.05`), чтобы все параметры `DDP(disc, find_unused_parameters=False)` участвовали в backward на каждом D-шаге.
- [MUST] В DDP `p_fake` (для `AdaptiveDiscController`) и `w_eff` (для gradient balancing) синхронизируются через `dist.all_reduce(..., op=ReduceOp.AVG)`, а `(do_disc_flag, do_gen_flag, k_ode, t_start_gan, cfg_scale_gan)` — через `dist.broadcast(..., src=0)`.
- [MUST] При `gan_input_noise > 0` Instance Noise (`add_noise=True`) должен применяться симметрично и на `D`-шаге, и на `G`-шаге (включая `d_real_det`).
- [MUST NOT] Не затирать `disc_ctrl_state_dict` при несовпадении архитектуры `disc` в чекпоинте — загрузка `disc_ctrl` выполняется только при `disc_loaded=True`.

## Scope & Affected Files
- `experiments/phase 3 alt/Kaggle/train_phase3_alt_safe_notebook.ipynb`
- `experiments/phase 3 alt/latent_discriminator.py`
- `experiments/phase 3 alt/train_phase3_alt.py`

## Verification
`.venv\Scripts\python.exe -m py_compile "experiments\phase 3 alt\latent_discriminator.py" "experiments\phase 3 alt\train_phase3_alt.py"` + CPU smoke-тест `test_adaptive_gan_v2.py` (`ALL_ADAPTIVE_GAN_V2_TESTS_PASSED`: валидация 86 ключей Kaggle `TRAINING_CONFIG`, unit-тест `AdaptiveDiscController`, curriculum `t=0.75 + CFG=2.0` vs `t=1.0`, сквозной шаг `D+G` с gradient balancing и checkpoint roundtrip).
