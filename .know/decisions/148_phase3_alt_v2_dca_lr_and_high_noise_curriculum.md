<!-- created: 2026-12-01 -->
<!-- status: accepted -->
# ADR 148: Phase 3 Alt v2: ускоренный LR для DCA (1.5e-3, миграция AdamW 3->4 групп) и High-Noise Curriculum

**Status**: accepted  
**Date**: 2026-12-01  
**Git Commit**: `9f3203f` (branch: `main`)  
**Author**: Bogdan Buliakov  
**Environment**: Python 3.12.13, Windows 11 (ki-manager v2.4.0.dev3)  

## Context and Problem
В ADR 146 было решено не менять LR для `DCA`/`Cross-Attention` на раннем этапе (шаг 3000) и перепроверить их пробуждение на чекпоинтах 6K–10K+.

По состоянию на шаг `17000` (`phase3_alt_step_17000.pt`, профиль `safe`, `all_5`, 22.94M параметров) валидация показала сильный перекос между зонами шума:
- Общие / low-noise метрики практически насыщены: `Sim_Gr=0.9551`, `TokAcc=0.981`, `VOID_F1=1.0000` (`pm1=1.000`).
- Зона высокого шума (`t >= 0.75`) остаётся главным узким местом: `Sim_Gr hi=0.5022`, `TokAcc hi=0.220`, `CE_hi=6.85`.
- Параметры 3-слотового DCA (`dca_q.*`, `dca_kv.*`, `final_dca.*`) обучались с базовым `adamw_lr=3e-4` (внутри `adamw_nodecay_params`), из-за чего их веса (`b`, `w`) адаптировались заметно медленнее `scale_1d` (`1.2e-3`) и сферических матриц `OrthMuon` (`1e-3`).
- Исходное расписание `sample_mixed_noise_schedule` давало `mean(t)=0.657`, `P(t >= 0.75)=54.0%`, `P(t == 1.0)=21.1%`, расходуя почти половину шагов на уже выученную зону низкого/среднего шума.

## Decisions Made
В `experiments/phase 3 alt/train_phase3_alt.py` (и в CLI-обёртках `Colab/colab_remote_train.py`, `Colab/run_colab_session.py`) внедрены две оптимизации обучения:

1. **Выделенный ускоренный LR для DCA (`--dca-lr`, по умолчанию `1.5e-3` = 5× от `adamw_lr=3e-4`)**:
   - В `create_alt_optimizers` параметры `dca_q.*`, `dca_kv.*`, `final_dca.*` выделены в отдельную 4-ю группу `opt_adamw` (`name="dca"`, `base_lr=dca_lr`, `weight_decay=0.0`). Остальным группам также присвоены явные имена (`decay`, `nodecay`, `scale_1d`).
   - В `load_alt_checkpoint` добавлена принудительная синхронизация `base_lr` из актуальных аргументов запуска после `opt_adamw.load_state_dict`, а также точная миграция состояний AdamW 3→4 групп при резюме со старых чекпоинтов (группы `decay` и `scale_1d` переносятся 1-в-1, а старая группа `nodecay+dca` раскладывается в новые `nodecay` и `dca` по точному порядку `raw_model.named_parameters()` с проверкой `shape`).

2. **Сдвиг распределения шума в высокий шум (`--noise-schedule high_noise`, по умолчанию)**:
   - Добавлена функция `sample_alt_noise_schedule(..., mode="high_noise"|"balanced")`:
     - `40%` High-Noise / Pure-Start (`40%` ровно `t=1.0`, `60%` `U(0.78, 1.0)`) — вместо `25%`;
     - `25%` High-Shifted Flat Diffusion: `t ~ Sigmoid(N(1.5, 0.9))` (медиана `~0.82` вместо `~0.73`) — вместо `20%`;
     - `15%` Causal Prefix / Block-AR (хвост: `60%` `t=1.0`, `40%` `U(0.65, 1.0)`);
     - `10%` Cloze & Crystal Anchors (`15–55%` якорей, остальные: `60%` `t=1.0`, `40%` `U(0.65, 1.0)`);
     - `10%` Rolling Wave `[0.05..0.30] -> [0.85..1.0]`.
   - Режим `--noise-schedule balanced` делегирует в исходный `sample_mixed_noise_schedule` для обратной совместимости и A/B-сравнений.

## Consequences
**Положительные:**
- Ускоряет адаптацию 3-слотовых DCA-гейтов (`dca_q`, `dca_kv`, `final_dca`) без дестабилизации AdaLN/OutputHead/ConditionEmbedder.
- Направляет ~73.6% вычислительного бюджета диффузии в зону высокого шума (`t >= 0.75`), где сейчас сосредоточено основное отставание (`TokAcc hi=0.220`, `CE_hi=6.85`), сохраняя ~26% зоны низкого/среднего шума для `L_ce`, `anchor` и Crystal-якорей.
- Бесшовный резюм с чекпоинтов `step_17xxx.pt` сохраняет 100% накопленных моментов AdamW (`exp_avg`, `exp_avg_sq`, `step`) и автоматически применяет новый `base_lr`.

**Риски и компромиссы:**
- При резком росте `dca_lr` (5×) на поздних шагах возможны кратковременные колебания `dca/b_*` — контролируется существующим `adamw_grad_clip=1.0`, `wd=0.0` и мониторингом `dca/*` в W&B; при необходимости легко откатывается флагом `--dca-lr 3e-4`.
- Снижение доли low-noise может слегка замедлить дальнейший рост `low-noise` метрик, но на шаге 17000 они уже близки к насыщению (`TokAcc=0.981`, `VOID_F1=1.0000`); откат доступен через `--noise-schedule balanced`.

## Alternatives Considered & Rejected
1. **Перенос `dca_*` в существующую группу `scale_1d_params` (`1.2e-3`)**: отвергнуто, так как теряется независимый контроль `dca_lr` и всё равно ломается `opt_adamw.load_state_dict` из-за изменения размеров групп 1 и 2.
2. **Полный сброс `opt_adamw` state при резюме 3→4 групп**: отвергнуто, так как на шаге 17000+ резкий сброс `exp_avg`/`exp_avg_sq` для AdaLN и OutputHead создаёт лишний всплеск градиентов; попараметровая миграция по порядку `named_parameters()` решает задачу без потерь.
3. **100% сэмплирование из `t >= 0.75`**: отвергнуто, так как это отключило бы gated `L_ce` (`ce_t_max=0.70`), `L_anchor` и деградировало бы Crystal/Prefix режимы.

## Invariants & Rules for AI
- [MUST] При изменении числа или состава `param_groups` в `create_alt_optimizers` `load_alt_checkpoint` обязан сохранять обратную совместимость со старыми чекпоинтами и восстанавливать актуальные `base_lr` из CLI/config, чтобы `update_optimizers_lr` не использовал устаревшие значения из чекпоинта.
- [MUST] В `sample_alt_noise_schedule(mode="high_noise")` должна сохраняться ненулевая доля зоны низкого/среднего шума (~20–30%) и якорных режимов для стабильного обучения `L_ce` (`ce_t_max=0.70`) и `L_anchor`.
- [MUST NOT] Не применять `weight_decay > 0` к группе `dca` (`PerAxisGRNv3` `b`/`w`) и не менять исходный `sample_mixed_noise_schedule` в `experiments/phase 3/train_phase3.py` (изменения изолированы в `train_phase3_alt.py`).

## Scope & Affected Files
- `experiments/phase 3 alt/Colab/colab_remote_train.py`
- `experiments/phase 3 alt/Colab/run_colab_session.py`
- `experiments/phase 3 alt/train_phase3_alt.py`

## Verification
1. Синтаксическая проверка (`py_compile`): `experiments/phase 3 alt/train_phase3_alt.py`, `experiments/phase 3 alt/Colab/colab_remote_train.py`, `experiments/phase 3 alt/Colab/run_colab_session.py` — Exit 0.
2. Проверка распределения `sample_alt_noise_schedule` (512 сэмплов, `seq_len=32`, `seed=0`):
   - `balanced`: `mean=0.657`, `P(t >= 0.75)=0.540`, `P(t == 1.0)=0.211`
   - `high_noise`: `mean=0.775`, `P(t >= 0.75)=0.736`, `P(t == 1.0)=0.258`
