<!-- created: 2026-12-03 -->
<!-- status: accepted -->
# ADR 149: Phase 3 Alt v2: Многошаговое ODE-Rollout обучение против Exposure Bias, нормировка CE (w_sw, ce_t_max=1.0), датасет Phase 3 и зонд Rollout/t90

**Status**: accepted  
**Date**: 2026-12-03  
**Git Commit**: `07ca68e` (branch: `main`)  
**Author**: Bogdan Buliakov  
**Environment**: Python 3.12.13, Windows 11 (ki-manager v2.4.0.dev3)  

## Context and Problem
Комплексная факторизация узкого места на чекпоинте step_46500.pt (профиль safe, 22.94M, all_5) выявила три ключевых факта:
1. Замороженный GrassmannianDecoder НЕ является узким местом: Oracle (Encoder->Decoder) дает TokAcc=96.7% (CE=0.127), а в Matched-SimGr Control при t <= 0.75 декодер работает на V_hat ядра лучше, чем на синтетически зашумленном V_0 того же SimGr (t=0.50: 0.972 vs 0.821; t=0.65: 0.830 vs 0.612; t=0.75: 0.553 vs 0.444). Рескейлинг энергии и canonicalize_cell_basis дают 0.000 прироста.
2. Главный провал генерации — Exposure Bias / ODE Rollout Drift: 20-шаговый euler_heun систематически ухудшает прогноз относительно single-step на любом t_start (t=0.50: SimGr 0.807->0.733, TokAcc 97.2%->91.9%, E 2.57->3.09; t=0.75: radar растет по шагам 0.126->0.320, RoundtripSim=0.149), а увеличение шагов с 20 до 40 делает генерацию хуже (GenEnt 5.18->5.61, rad 0.259->0.270). Причина: в 1-step обучении t и главный датчик s7_radar_sigma жестко скоррелированы, а в многошаговом rollout модель попадает в невиданные пары (малое t, высокий radar_sigma) и консервирует OOD-артефакты.
3. Второе узкое место — резкий обрыв точности ядра на t >= 0.85: ровно на границе ce_t_max=0.85 прогноз V_hat проваливается ниже синтетического шума (0.180 vs 0.274, CE 7.04 vs 5.35). При этом старая формула CE делила на w_tok.sum(), из-за чего на чисто высокошумных батчах малое w_t сокращалось и не давало безопасно поднять ce_t_max до 1.0.
4. Дополнительно требовалось обновить датасет под актуальную архитектуру Plan C Phase 3 Alt v2 (двуязычный identity-блок) и расширить валидацию с 256 до 1024 сэмплов.

## Decisions Made
1. Внедрить многошаговое ODE-Rollout обучение (--rollout-mode multistep_ode, build_multistep_ode_warmup): на доле шагов (--rollout-prob 0.50) строится sd3-сетка total_steps in {8, 12, 16, 20}, прогоняется n_warmup in [1..5] шагов реального ODE_euler без градиента (CFG=1.0, m_prompt=1, убывающий t; 75% стартов с t_start in [0.60, 0.95] + 25% с чистого шума t=1.0 для навыка перестройки), после чего n_train in [1..4] последовательных шагов вдоль той же убывающей сетки обучаются полным штатным лоссом (compute_phase3_loss + CE) с пересчетом radar_sigma и бесплатным переходом V_t -> V_{t+1} через V_0_hat.detach().
2. Исправить нормировку знаменателя в compute_decoder_ce_loss (FastVocabOptimizer и train_phase3.py): добавить --ce-t-norm-mode w_sw (деление на (w_sw * valid).sum() вместо w_tok.sum()) и --ce-t-power 1.5, что позволяет безопасно запускать --ce-t-max 1.0 --ce-weight 0.08 с честным затуханием к 0 при t->1.0.
3. Оставить GrassmannianDecoder замороженным до устранения диффузионного дрейфа.
4. Перейти на новый двуязычный датасет BEBLaDII-planC-Phase3-Data (prepare_phase3_alt_data.py, 672 уникальных EN+RU identity-пары = 3.12% train / 5.0% уникальных в val), расширить val_dataset max_rows под --eval-batches 128 и добавить диагностический зонд evaluate_rollout_t90_probe (val/rollout_t65_*, val/sim_gr_t90, val/ce_t90, val/gen_ent, val/gen_rad).
5. В Colab-лаунчере (run_colab_session.py / colab_remote_train.py) пробросить все новые флаги и добавить авто-синхронизацию локальных vocab_optim.py и train_phase3.py на VM.

## Consequences
Плюсы:
- Прямое устранение Exposure Bias: модель обучается на реальных промежуточных состояниях собственной ODE-траектории и несовпадающих парах (малое t, высокий radar_sigma).
- Безопасное усиление семантики в зоне высокого шума t in [0.85, 0.98] без риска unigram mode collapse на t=0.99 и без деградации VOID_F1.
- Прозрачный мониторинг дрейфа и зоны t=0.90 в W&B на каждом eval (добавляет ~1.5-2s на L4).
- Актуальный двуязычный (EN+RU) датасет Phase 3 с 3.12% identity-примеров (672 уникальных пар, без шортката) и стабильная валидация на 1024 примерах.

Минусы / компромиссы:
- Замедление шага оптимизатора примерно в 1.7-2.0x на L4 при rollout_prob=0.50 (компенсируется тем, что каждый rollout-шаг дает в среднем 2.5 траекторных градиентных примера).
- При ce_t_norm_mode=w_sw абсолютное значение l_ce ниже (из-за отсутствия деления на малое w_t.sum()), поэтому требуется калибровка ce_weight ~ 0.08 вместо 0.05.

## Alternatives Considered & Rejected
1. Размораживание/дообучение декодера на текущих латентах: отклонено, т.к. декодер уже дает 97-98.6% на валидных V_hat (t<=0.75), а обучение на OOD-латентах (RoundtripSim=0.158) сломает калибровку NoiseRadar и заставит декодер галлюцинировать поверх шума.
2. Стохастический сэмплер на инференсе (SDE / DDIM eta=0.5 / Re-noising eta=1.0): отклонено после A/B на step_46500.pt — при t_start=0.65 свежий шум разрушает сохраненный сигнал (TokAcc падает с 0.777 на ODE_euler до 0.606 при eta=0.5 и 0.097 при eta=1.0), при этом ODE_euler (1-й порядок) оказался лучше и в 1.7x быстрее ODE_heun.
3. Повышение --ce-weight 0.15 --ce-t-max 0.90 при старой нормировке w_tok.sum(): отклонено после прогона на L4 — обрушило VOID_F1 (1.000->0.869) и Sim_Gr_hi (0.522->0.443) из-за доминирования CE над геометрическими лоссами на контентных ячейках.

## Invariants & Rules for AI
- [MUST] При --ce-t-max >= 0.90 всегда использовать --ce-t-norm-mode w_sw (не w_tok), иначе на высокошумных батчах малый вес w_t сокращается в знаменателе.
- [MUST] В multistep_ode прогреве t строго убывает по реальной sd3-сетке ODE_euler, а radar_sigma пересчитывается от текущего V_t на каждом шаге.
- [MUST NOT] Не размораживать GrassmannianDecoder, пока генерация t=1->0 не выйдет из OOD-дрейфа (ориентир: val/gen_rad < 0.06 и val/rollout_t65_sim_gr >= single-step).
- [MUST] При прерывании локального run_colab_session.py всегда явно вызывать colab stop -s <session>, чтобы не сжигать Compute Units.

## Scope & Affected Files
- `experiments/phase 3 alt/train_phase3_alt.py`
- `experiments/phase 3 alt/vocab_optim.py`
- `experiments/phase 3/train_phase3.py` (Related KI: `KI_experiments.md`, `decisions/034_angular_loss_for_output_projector.md`, `decisions/035_centered_cosine_and_contrastive_neighbor_loss.md`, `decisions/036_replacing_infonce_with_rkd.md`, `decisions/037_phase3_failure_and_plan_b_skip_connections.md`)
- `experiments/phase 3 alt/Colab/colab_remote_train.py`
- `experiments/phase 3 alt/Colab/run_colab_session.py`
- `experiments/phase 3 alt/prepare_phase3_alt_data.py`
- `experiments/phase 3 alt/identity_qa_planC_phase3.csv`

## Verification
1. py_compile на всех 5 измененных .py файлах (train_phase3.py, vocab_optim.py, train_phase3_alt.py, colab_remote_train.py, run_colab_session.py) — exit code 0.
2. Локальный CPU smoke-тест build_multistep_ode_warmup (pure_noise_prob=0.0 и 1.0) + FastVocabOptimizer.compute_decoder_ce_loss(ce_t_max=1.0, ce_t_power=1.5, ce_t_norm_mode='w_sw') + backward(): градиенты чистые, при t=0.99 w_sw=0.0125 vs legacy w_tok=12.51.
3. Запуск 20-часовой сессии Colab L4 (bebladii-p3a-21773) с резюмом от phase3_alt_step_47500.pt и мониторингом val/rollout_t65_*, val/ce_t90, val/gen_ent, val/gen_rad.
