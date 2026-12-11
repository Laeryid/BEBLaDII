<!-- created: 2026-12-11 -->
<!-- status: accepted -->
# ADR 162: Phase 3 Alt v2 Stage 3g2: Аудит step_69750 (+5000 шагов) и жёсткая защита чистых якорей в Concept-Swap Corruption

**Status**: accepted  
**Date**: 2026-12-11  
**Git Commit**: `c227508` (branch: `main`)  
**Author**: Bogdan Buliakov  
**Environment**: Python 3.12.13, Windows 11 (ki-manager v2.4.0.dev3)  

## Context and Problem
После 5000 шагов Stage 3g (`step_64750 -> step_69750`, ADR 161) проведён полный аудит чекпоинта `phase3_alt_step_69750.pt` (`experiments/phase 3 alt/output/analytics_safe_20261211_064854_report.md`) и пошаговый зонд поведения ядра на `t ∈ [0.9, 0.5]` (`probe_t09_t05.py`).

Результаты диагностики:
1. **Позитивные сдвиги:**
   - Критик `D` научился видеть порядок и склейки: `ema_shuf: 0.539 -> 0.688` (`+0.149`), `ema_mix: 0.624 -> 0.709` (`+0.085`), `ema_wrong=0.798`, `ema_rep=0.998`, баланс `D/G` здоровый (`ema_p_fake=0.810`, 17 коротких пауз за 5k шагов).
   - Навык завершения ответа (`VOID`) полностью вернулся на живой генерации `t=1->0`: 8/8 генераций чисто ставят `VOID` (`void_start=28..71` вместо 6/8 `-1` на `64750`).
   - `Gen(1->0) ent` снизилась с `5.09` до `3.20–3.33`, `t=0.90 CE: 10.28 -> 9.74`, `val/cfg_contrast_hi: 0.2405 -> 0.2446`, `Rollout(t65->0)` пробил `0.8000`; на вопросе про треугольник Серпинского появились тематические фрагменты (`"The log of ... Sierp ... the sum of Sierpenc"`).
2. **Выявленный побочный эффект:**
   - `Anchor TokAcc (clean)` упал с `0.980` до `0.5034` (`Anchor lambda_keep (clean)` просел до `0.8054`, `Anchor SimGr=0.9066`), `AnyOrder (EB) rad` вырос с `0.053` до `0.314`, а `Gen radar` вырос в 2–3× (`0.04–0.08 -> 0.08–0.25`).
   - Зонд `probe_t09_t05.py` показал, что на подменённых ячейках ядро отличает чужую чистую ячейку от своих зашумлённых, но вместо замены на правильное слово сбивает её с многообразия в шум (`rad_sw_out = 0.51–0.68`, `sw_AccTrue = 0–4.5%` — регрессия к среднему), а в `apply_concept_swap_corruption` ветка `else` при `non_anchor.numel() < n_swap` подменяла ячейки прямо поверх чистых якорей (`t <= 0.05`) и почти чистых холстов.
   - На живой траектории `1.0 -> 0.0` черновик формируется на `t ∈ [1.0, 0.75]` и замерзает к `t = 0.67` (`dSim = 0.996–0.998`).

## Decisions Made
Устранить пробой чистых якорей в **Stage 3g2** и смягчить интенсивность Concept-Swap Corruption:

1. **Жёсткая защита чистых якорей и слабошумных примеров в `apply_concept_swap_corruption`** (`experiments/phase 3 alt/train_phase3_alt.py`):
   - Полностью пропускать примеры со средней зашумлённостью ответа `mean(t_out[b, 1:]) < 0.25`.
   - Удалить fallback-ветку `else: ans_idx = torch.randperm(n_ans)[:n_swap]`: выбирать позиции подмены **строго** из `non_anchor = (t_out[b, 1:] > 0.05)`, ограничивая число подмен `n_swap_b = min(n_swap, n_non_anchor)` (и `continue` при `n_non_anchor == 0`).
2. **Смягчение параметров запуска Stage 3g2:**
   - Снизить `--concept-swap-prob` с `0.25` до `0.10` и `--concept-swap-max-frac` с `0.25` до `0.15` (при сохранении `t_min=0.35`, `t_max=0.85`).
   - Запустить 7-часовую сессию на Colab L4 с `phase3_alt_step_69750.pt` (`phase3-alt-v2-stage3g2-clean-anchors-7h`, `--max-steps 75000`).
3. **Тестовое покрытие:**
   - Добавить в тест `[14]` (`experiments/phase 3 alt/test_phase3_alt.py`) проверку инварианта, что на почти чистом холсте (`t=0.03`) `apply_concept_swap_corruption` возвращает строго `fr=0.0` и не модифицирует `V_t` и `t_mat`.

## Consequences
Положительные:
- Полностью исключена подмена чистых якорей (`t <= 0.05`) и почти чистых холстов (`mean t < 0.25`), что должно вернуть `Anchor TokAcc (clean)` к `>0.95`, `lambda_keep` к `~0.98` и снизить `AnyOrder (EB) rad` обратно к `<0.08`.
- Сохраняются уже достигнутые плюсы Stage 3g: зрелый критик (`ema_shuf=0.688`, `ema_mix=0.709`), живой `VOID` (8/8), растущий `CFG` и семантическая привязка к промпту.

Отрицательные / компромиссы:
- Более редкий Concept-Swap (`prob=0.10`, `max_frac=0.15`) медленнее снижает вес `s7_radar_sigma` в `ConditionEmbedderV2`, однако приоритет сейчас — сохранить чистые якоря и дать зрелому критику `D` + `L_CE` вывести генерацию из регрессии к среднему.

## Alternatives Considered & Rejected
- Полное отключение Concept-Swap (`prob=0.0`): отклонено, так как умеренный Concept-Swap уже дал положительный эффект на `t90 CE`, `CFG`, возврат `VOID` и созревание критика (`ema_shuf: 0.539 -> 0.688`). Достаточно убрать пробой чистых якорей и снизить интенсивность до `prob=0.10, max_frac=0.15`.

## Invariants & Rules for AI
- [MUST] `apply_concept_swap_corruption` никогда не модифицирует ячейки с `t_mat <= 0.05` (ни SEP, ни crystal-якоря) и полностью пропускает примеры с `mean(t_mat[:, 1:]) < 0.25`.
- [MUST NOT] Не возвращать fallback-выбор по всему диапазону `n_ans` при нехватке `non_anchor` ячеек — это разрушает защиту чистых якорей (`Anchor TokAcc`).

## Scope & Affected Files
- `experiments/phase 3 alt/test_phase3_alt.py`
- `experiments/phase 3 alt/train_phase3_alt.py`
- `experiments/phase 3 alt/output/analytics_safe_20261211_064854_report.json`
- `scratch/basil-repo/`

## Verification
1. `.venv\Scripts\python.exe -m py_compile "experiments\phase 3 alt\train_phase3_alt.py" "experiments\phase 3 alt\test_phase3_alt.py"` — exit 0.
2. Smoke-тест 3 крайних случаев (`t=0.03`, `mean(t)<0.25`, `frac=0.9` с 5 чистыми якорями) — `CONCEPT_SWAP_ANCHOR_FIX_OK 0.733`.
3. Аудит `step_69750.pt`: `analytics_safe_20261211_064854_report.md` и `probe_t09_t05.py`.
