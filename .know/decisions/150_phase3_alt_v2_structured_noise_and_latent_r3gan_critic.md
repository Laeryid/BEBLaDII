<!-- created: 2026-12-04 -->
<!-- status: accepted -->
# ADR 150: Phase 3 Alt v2: удаление плоского шума (structured schedule) и латентный R3GAN-критик (LatentPatchDiscriminator) на t=1.0->0

**Status**: accepted  
**Date**: 2026-12-04  
**Git Commit**: `4ae9204` (branch: `main`)  
**Author**: Bogdan Buliakov  
**Environment**: Python 3.12.13, Windows 11 (ki-manager v2.4.0.dev3)  

## Context and Problem
Диагностика чекпоинта step_51250.pt Phase 3 Alt v2 (safe, all_5, 22.94M, Gr(8,128)) показала сильный отрыв по якорным сценариям и высокому шуму по сравнению с step_47500: Rollout(t=0.65->0) SimGr=0.6684, TokAcc=0.854, rad=0.120; t=0.85 дает тематические слова без барицентра (Div=0.709, GenEnt=4.18), однако при полном шуме (t=1.0->0) траектория застревает в гладком барицентре с шага k=0 (div=0.125, ent=7.00) до k=15 (SimGr=0.1808, GenEnt=7.54, Div=0.317, rad=0.203), причем при CFG=1.0 и CFG=3.0 картина идентична. Причина: обучение ветки плоского шума (t=1.0, pure_noise_prob=0.25) под GT-лоссом (SimGr + CE) к единственному эталону V_0 имеет глобальный минимум в условном матожидании E[V_0|prompt], что отучает модель ветвиться по шуму eps на шагах t=0.95->0.85.

## Decisions Made
1. Удалить плоский шум из GT-ветки (--noise-schedule structured: 35% Cloze & Crystal Anchors, 30% Prefix / Bidirectional Block-Infill, 20% Rolling Wave forward/reverse/center-out, 15% Wide Per-Cell Diffusion Forcing с гарантией минимум 1 ранней ячейки; --rollout-pure-noise-prob 0.0).
2. Выделить t=1.0->0 исключительно под латентный условный R3GAN-критик LatentPatchDiscriminator (~4.86M параметров: 1 слой PromptSA + 4 слоя Answer SA+CA+SwiGLU, Patch+Global логиты, wrong-prompt негативы и lazy R1/R2 на явном _math_attention для поддержки create_graph=True) без ручных геометрических признаков на входе критика.
3. Обучать генератор через K in {4, 6} checkpointed шагов ODE_euler от t=1.0->0 (с пробросом градиента до k=0 и защитой замыкания через явную передачу аргументов шага) под R3GAN-лоссом (w=0.15) + легким геометрическим регуляризатором 0.05*(L_orth + L_spec на не-VOID ячейках) без GT SimGr/CE на V_gen.
4. Сохранить обратную совместимость чекпоинтов (save_alt_checkpoint / load_alt_checkpoint опционально сохраняют/читают disc_state_dict и opt_disc_state_dict) и добавить метрику val/gen_div в evaluate_rollout_t90_probe.
5. Использовать двухэтапный запуск: сначала 1000 шагов чистой абляции structured (51250->52250), затем disc_warmup=200 и совместное обучение G+D (--gan-start-step 52250).

## Consequences
Положительные: устраняется системный штраф к ветвлению из полного шума в GT-ветке; модель учится двунаправленному инфиллингу и связному синтезу на структурированных масках; критик на t=1.0->0 оценивает глобальную связность и соответствие промпту без ручных shortcut-признаков.
Компромиссы и риски: при --gan-start-step > 0 траектория t=1.0->0 в период чистой structured-абляции (51250->52250) не получает сигнала на t=1.0; backprop через K in {4,6} шагов ODE увеличивает время GAN-шага и потребление VRAM (нивелируется B_gan=4 и checkpointing); возможен дисбаланс G/D (мониторится по d_acc, d_gap, val/gen_div, val/gen_ent, val/gen_rad).

## Alternatives Considered & Rejected
- Откат к чекпоинту step_47500: заметно хуже на всех t<=0.90, на t=1.0 дает OOD-мусор (rad=0.259).
- Block-AR / авторегрессионная блокировка префикса на инференсе: ломает двунаправленный холст и способность модели пересматривать любые позиции ответа.
- Pure Self-DMD с f_real = step_51250: у step_51250 слабый межклеточный синтаксис при высоком шуме (словесный салат на t=0.75..0.85), поэтому f_real не способен научить глобальной связности.
- Minibatch-OT coupling шума и V_0: в text-conditional генерации с уникальными промптами в батче (B=16) спаривание разных примеров нарушает независимость eps от V_prompt.
- Ручные геом-признаки (gram_diag, neighbor SimGr) на входе критика: дискриминатор мгновенно отличает барицентр по 11 скалярам без обучения синтаксису и уходит в насыщение.
- Self-Conditioning.

## Invariants & Rules for AI
- [MUST NOT] подавать плоский шум (t_i == const, в т.ч. t=1.0) в GT SimGr/CE лосс при mode='structured'.
- [MUST NOT] использовать FlashAttention / MemEff SDPA внутри LatentPatchDiscriminator (ломает double backward при create_graph=True для R1/R2).
- [MUST NOT] добавлять ручные геометрические признаки (gram_diag, offdiag_l1, neighbor SimGr) на вход дискриминатора во избежание shortcut-насыщения D.
- [MUST] сохранять обратную совместимость load_alt_checkpoint со старыми чекпоинтами без disc_state_dict.
- [MUST] передавать пошаговые тензоры (tm, rk, ratio_ax, is_final) аргументами в torch.utils.checkpoint.checkpoint вместо захвата переменных цикла в замыкании.

## Scope & Affected Files
- `experiments/phase 3 alt/latent_discriminator.py`
- `experiments/phase 3 alt/train_phase3_alt.py`
- `experiments/phase 3 alt/Colab/colab_remote_train.py`
- `experiments/phase 3 alt/Colab/run_colab_session.py`

## Verification
py_compile (latent_discriminator.py, train_phase3_alt.py, Colab/colab_remote_train.py, Colab/run_colab_session.py) + CPU smoke test test_structured_and_gan.py (ALL_TESTS_PASSED: structured min_std=0.0936, R1/R2 double backward, 4-step checkpointed ODE gradients to 85 early tensors, step_51250 resume + disc roundtrip).
