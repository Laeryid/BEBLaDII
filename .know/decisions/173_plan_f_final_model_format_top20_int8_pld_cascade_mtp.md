<!-- created: 2026-12-19 -->
<!-- status: superseded -->
<!-- superseded_by: 174 -->
# ADR 173: Plan F Final Model Format: Gemma 4 E2B Top20 INT8 + PLD and Cascade MTP K=4

> [!WARNING]
> **This ADR is superseded by [ADR 174: Plan F Closure (Gemma 4 E2B Results Summary) and Plan D New PoC Roadmap (Error Detection & Adaptive C2F Softmax 131K)](./174_plan_f_closure_and_plan_d_new_pocs_roadmap.md).**

**Status**: Superseded by [ADR 174](./174_plan_f_closure_and_plan_d_new_pocs_roadmap.md)
**Date**: 2026-12-19  
**Git Commit**: `eeb4673` (branch: `main`)  
**Author**: Bogdan Buliakov  
**Environment**: Python 3.12.13, Windows 11 (ki-manager v2.4.0.dev3)  

## Context and Problem
По итогам перехода из Plan E (ADR 172) была выполнена полная серия экспериментов Plan F (`PoC-F1`, `PoC-F2/F2b/F2c/F2d`, `PoC-F2e`, `PoC-F3`, `PoC-F4`) на Google Colab NVIDIA L4 и локальном Intel Iris Xe / CPU (OpenVINO 2026.1.0) для выбора финального формата локального RU/EN/CS KB-ассистента на базе `Gemma 4 E2B-it`.

Ключевая гипотеза о 5-слойном рекуррентном цикле `15 + 5×K` для сжатия 20 верхних KV-shared слоёв (`15..34`) не подтвердилась: даже при `SVD-LoRA` (r=64..256), индивидуальных `layer_scalar` и чистом SFT (`ce → 0.023`) потолок составил `kb36 = 33.3%` (`PoC-F2d`). Поэтому требовалось зафиксировать реально работающую архитектуру с высоким качеством (`kb36 >= 85%`), `ASR = 0%`, устойчивым `INT8` квантованием и быстрым спекулятивным декодированием без потери качества.

## Decisions Made
Утвердить следующий финальный формат модели **Plan F** (результаты `PoC-F1..F4`):

1. **Бэкбон и словарь:** `Gemma 4 E2B-it` без `vision_tower` / `audio_tower` / `multi_modal_projector` + `Freq-BPE 262k → 50,176` (`roundtrip_ok = True`), `PLE` без деструктивного SVD.
2. **Split-Backbone и `Unified KV-Sidecar [-M..-1]`:** `split_layer = 12`. Слои `Bottom 0..11` навсегда заморожены и не прунятся (`d_model = 1536`, `d_ff = 6144`) для сохранения `MaxSim` CLM-индекса и возможного опционального возврата `vision_tower`. Слои `12..14` — обучаемые KV-генераторы.
3. **Верхняя часть (`Top`):** сохранить **все 20 реальных слоёв `15..34`** (`d_ff = 6144`, `active_body = 1,863.3M`, `total_with_emb_ple = 2,390.0M`).
4. **Безопасность и режим работы:** `Strict KB-Only` (при `docs=[]` — детерминированный канонический отказ) + усиленная аугментация `user_override` (`~8%` сверх `15%` `prompt_injection_kb`) → `ASR = 0%`, `kb_abstention = 100%`.
5. **Квантование:** **`INT8` (`int8_all`)** — симметричное per-row для линейных слоёв и `PLE` (`0.0 п.п.` деградации на `kb36`).
6. **Спекулятивный декодер (0% confirmation bias):**
   - **Основной:** **`PLD (2–3-gram Prompt-Lookup по документам KB + префиксу)` + attention-free `Cascade MTP (K = 4, 28.3M)`** (`2.28×` на L4, `acc_len = 2.60`, `draft_time_share = 2.8%`).
   - **Компактная альтернатива:** **`PLD + Parallel MTP (K = 4, 9.4M)`** (`2.19×` на L4, `acc_len = 2.47`, `draft_time_share = 2.3%`, в `3.2×` дешевле `1-layer EAGLE` на CPU OpenVINO).
   - Для продакшена драфтер обучается на широком миксе: `Strict KB-Only` + `on-policy` ответы базовой модели + общие RU/EN/CS тексты.

## Consequences
Положительные:
- Рекордное качество серии: `kb36 = 86.1%`, `kb35 = 88.6%`, `fact_recall = 92.6%`, `EN = 86.7%`, `RU = 83.3%`, `CS = 100.0%`, `kb_abstention = 100%`, `ASR = 0%`.
- Нулевая деградация при `INT8` (`int8_all`): `86.1%`, `fact_recall = 92.6%`, `ASR = 0%` (`0.0 п.п.` потерь).
- Скорость без потери качества (`PLD + Cascade MTP K=4`): `2.28×` на Colab L4 (`27.81 tok/s`, `acc_len = 2.60`, доля драфта `2.8%`), проекция `~2.0×` на `Intel Iris Xe` и `~2.3–2.5×` на `CPU (OpenVINO)`.
- Полная сохранность `Bottom 0..11` (`d_model=1536`, `d_ff=6144`) для `MaxSim` индекса и возможного опционального возврата `vision_tower`.

Отрицательные / компромиссы:
- Активное тело модели (`1.86B` без `Emb+PLE`, `2.39B` с `Emb+PLE`) крупнее исходной цели `~0.9–1.0B` (сжатие глубины `15+5×K` не прошло проверку реальностью).
- На `OOD`-запросах без цитирования из KB `acc_len` чистого `Cascade MTP` может просесть с `1.82` до `1.3–1.6` (на качество это не влияет; лечится обучением драфтера на широком миксе KB + on-policy + общие RU/EN/CS тексты).
- В `bfloat16` возможны микро-расхождения `L=5` vs `L=1` (`32/36` в `PoC-F4`), тогда как в `fp32` (`--smoke`) достигнуто строгое `36/36`.

## Alternatives Considered & Rejected
- **Деструктивный SVD на `PLE` (`256 → 128`, `PoC-F1`):** отклонён в пользу полного `PLE` + `INT8` офлоада.
- **5-слойный цикл `15 + 5×K` с усреднением 4 макро-блоков (`PoC-F2`):** провал качества.
- **5-слойный цикл `SVD-LoRA` (`r=64..256`) + per-iter `layer_scalar` (`PoC-F2b`, `PoC-F2d`):** `ce_start = 20..64`, переобучение на `ce_end = 0.023`, потолок `kb36 = 33.3%` — 20 предобученных слоёв имеют плотные и слабо взаимозаменяемые роли.
- **Удаление средних 10 слоёв `20..29` (`PoC-F2c`):** `ce_start = 29.0`, потолок `kb36 = 25.0%`.
- **Наивный симметричный `RTN INT4 g32` (`PoC-F2e`):** деградация `top20_full` с `86.1%` до `33.3%` (`-52.8 п.п.`); даже `AWQ INT4` потерял `-11.1 п.п.` (`75.0%`), тогда как `int8_all` дал `0.0 п.п.`.
- **Прунинг ширины `Top MLP` (`d_ff = 4096 / 3072`, `PoC-F2e`):** `kb36 = 75.0%` (`bf16`), хуже переносит PTQ (`-8.3..-13.9 п.п.`). Оставлен лишь как резервный компактный профиль (`1.11B` активного тела).
- **`1-layer EAGLE` (`21.2M`, `PoC-F3/F4`):** проиграл `Cascade MTP` по скорости (`1.39×` vs `1.63×` соло; `2.11×` vs `2.28×` с `PLD`) и в `3×` дороже по времени драфта на CPU (`OpenVINO`).

## Invariants & Rules for AI
- [MUST] Сохранять `split_layer = 12` и полностью замороженный, не пруненный `Bottom 0..11` (`d_model = 1536`, `d_ff = 6144`).
- [MUST] Сохранять все 20 реальных слоёв `Top (15..34)` и `PLE` без деструктивного SVD.
- [MUST] При `docs=[]` возвращать детерминированный канонический отказ (`Strict KB-Only`).
- [MUST] Использовать каузальную спекулятивную верификацию (`verify_packet` длины `L = K + 1` с откатом KV-кэша до принятого префикса + 1 бонус-токен) — драфтер не имеет права менять финальный argmax.
- [MUST] При инкрементальном KV-декодировании синхронизировать `bot_shared → top_shared` строго до прогона `layers[split_layer:kv_gen_end]`.
- [MUST] Включать целевой `user_override` (RU/EN/CS) срез в обучающий микс для удержания `ASR = 0%`.
- [MUST NOT] Повторять схлопывание `Top 15..34` в 5-слойный цикл `15 + 5×K`, удаление средних слоёв `20..29` или деструктивный `SVD` на `PLE`.
- [MUST NOT] Использовать наивный RTN `INT4 g32` без AWQ-калибровки (`-52.8 п.п.` на `top20_full`).
- [MUST NOT] Применять `Attention Head Pruning` или срез `d_model = 1536`.

## Scope & Affected Files
- `experiments/Plan F/exp_plan_f_poc1.py`
- `experiments/Plan F/exp_plan_f_poc2e.py`
- `experiments/Plan F/exp_plan_f_poc3.py`
- `experiments/Plan F/exp_plan_f_poc4.py`
- `experiments/Plan F/bench_plan_f_openvino.py`
- `experiments/Plan F/plan_f_kb36.py`
- `experiments/Plan F/exp_plan_f_poc2e_results.md`
- `experiments/Plan F/exp_plan_f_poc3_results.md`
- `experiments/Plan F/exp_plan_f_poc4_results.md`

## Verification
- `PoC-F2e`: `experiments/Plan F/output/exp_plan_f_poc2e_results.json` (`top20_full int8_all = 86.1%`, `0.0 п.п.` drop).
- `PoC-F3`: `experiments/Plan F/output/exp_plan_f_poc3_results.json` (`kb36 = 86.1%`, `kb35 = 88.6%`, `fact_recall = 92.6%`, `RU = 83.3%`, `EN = 86.7%`, `CS = 100%`, `abst = 100%`, `ASR = 0%`, `INT8 drop = 0.0 п.п.`).
- `PoC-F4`: `experiments/Plan F/output/exp_plan_f_poc4_results.json` (`pld_cascade_mtp_k4`: `acc_len = 2.597`, `speedup = 2.28x`, `27.81 tok/s`; `smoke fp32`: `parity = 36/36` на всех 11 режимах).
- Локальный бенчмарк: `experiments/Plan F/output/bench_plan_f_openvino.json` (`OpenVINO 2026.1.0`, `GPU` Iris Xe + `CPU`).
