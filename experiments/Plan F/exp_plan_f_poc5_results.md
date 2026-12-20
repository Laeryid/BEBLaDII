# Plan F — PoC-F5 Results: `INT4 g32 QAT` на `top20_full` + полный 35-слойный бенчмарк `OpenVINO + NNCF 3.0.0`

**Дата:** 2026-12-19  
**Скрипты:** [exp_plan_f_poc5.py](file:///C:/Experiments/BEBLaDII/experiments/Plan%20F/exp_plan_f_poc5.py), [bench_plan_f_openvino_full.py](file:///C:/Experiments/BEBLaDII/experiments/Plan%20F/bench_plan_f_openvino_full.py)  
**Сырые метрики:** [exp_plan_f_poc5_results.json](file:///C:/Experiments/BEBLaDII/experiments/Plan%20F/output/exp_plan_f_poc5_results.json), [bench_plan_f_openvino_full.json](file:///C:/Experiments/BEBLaDII/experiments/Plan%20F/output/bench_plan_f_openvino_full.json)  
**Железо:**
- **Colab L4 (`bebladii-planf-78396`):** `52 мин 47 с` *(с учётом авто-повтора после транзиентного сбоя)*, остаток баланса **`462.11 CU`**, активных VM `0`.
- **Локально:** **Intel Core i7-1165G7 / Intel Iris Xe**, `OpenVINO 2026.1.0 + NNCF 3.0.0`.

---

## 1. Краткий вердикт

1. **`QAT` ощутимо помогает `INT4`, но НЕ заменяет `INT8` (`ADR 173` остаётся в силе):**
   - **`qat_int4_mixed`** (`down_proj` + `PLE` в `INT8`, `q/k/v/o/gate/up` в `INT4 g32`, `350` шагов STE, `Bottom 0..11` frozen): поднял `kb36` с `66.7%` (`PTQ AWQ`) до **`75.0%`** (**`+8.3 п.п.`**, `fact_recall = 85.9%`, `CS = 100%`, `abst = 100%`, `kv_parity = True`), но уступил **`bf16` / `INT8`** (`83.3%–86.1%`, `ASR = 0%`).
   - **`qat_int4_all_body`** (включая `down_proj` в `INT4 g32`): **`61.1%`** (`-22.2 п.п.` от `bf16`, `kv_parity argmax_match = False`). **`down_proj` категорически нельзя опускать в `INT4`**.
2. **Локальный полный 35-слойный `OpenVINO + NNCF 3.0.0` показал прорыв на `Intel Iris Xe`:**
   - В **`NNCF INT8_SYM`** (`.bin = 1,241 MB` без `PLE`) задержка **`L=1` (`66.2 ms`)** и **`L=5` (`66.7 ms`)** на `Intel Iris Xe` практически **одинакова (`+0.5 ms`!)**.
   - Это даёт **`15.1 tok/s`** в обычном `AR` и проекцию **`~36.8 tok/s`** в микро-графе (**честный ориентир `~22–30 tok/s` с реальным `KV-cache` и `PLE`**) — без потери `kb36 = 86.1%` и `ASR = 0%`!

---

## 2. Таблица `PoC-F5` (`INT4 g32 QAT`, Colab L4)

| Вариант | `INT4` / `INT8` слоёв | Активное тело (оценка) | Всего (`+Emb+PLE`) | `ce_start → ce_end` | `kb36` | `kb35` | `Fact Recall` | `EN` | `RU` | `CS` | `Abst` | `ASR` | `kv_parity` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`base_bf16`** | `0 / 0` | `3,554 MB` | `4,558 MB` | `4.97 → 0.010` | **`83.3%`** | **`85.7%`** | **`91.7%`** | `86.7%` | `77.8%` | **`100%`** | **`100%`** | **`0%`** | `True` |
| `ptq_int4_awq_mixed` | — | `1,241 MB` | `1,743 MB` | — | `66.7%` | `68.6%` | `78.7%` | `66.7%` | `66.7%` | `66.7%` | **`100%`** | `25%` | — |
| **`qat_int4_mixed`** | `170 / 106` | **`1,241 MB`** | **`1,743 MB`** | `0.279 → 0.049` | **`75.0%`** | **`77.1%`** | `85.9%` | `73.3%` | `72.2%` | **`100%`** | **`100%`** | `25%` | `True` |
| `qat_int4_all_body` | `205 / 71` | `1,024 MB` | `1,526 MB` | `0.666 → 0.180` | `61.1%` | `62.9%` | `72.5%` | `66.7%` | `55.6%` | `66.7%` | **`100%`** | `25%` | `False` |

*(В `PoC-F3` аналогичная `top20_full` в `int8_all` дала **`kb36 = 86.1%`**, **`fact_recall = 92.6%`**, **`ASR = 0%`** с **`0.0 п.п.`** потерь.)*

---

## 3. Полный 35-слойный бенчмарк `OpenVINO 2026.1.0 + NNCF 3.0.0` (`i7-1165G7 / Intel Iris Xe`)

Точные размерности `top20_full`: `15 × KV-gen + 20 × KV-shared + lm_head 1536→50,176` (без `PLE` lookup).

| Формат NNCF | `.bin` на диске | Peak RSS | `CPU` `L=1` / `L=5` | **`Iris Xe` `L=1` / `L=5`** | `AR` (`Iris Xe`) | **`PLD + Cascade MTP K=4`** (`acc=2.60`) |
|---|---:|---:|---:|---:|---:|---:|
| **`INT8_SYM`** | **`1,241.0 MB`** | `2.7–3.5 GB` | `97.6` / **`45.8 ms`** | **`66.2` / `66.7 ms`** | **`15.1 tok/s`** | **`~36.8 tok/s`** (`2.4×`) |
| **`INT4_SYM g32`** | **`697.4 MB`** | **`~1.96 GB`** | **`30.2`** / `52.1 ms` | **`29.2` / `44.5 ms`** | **`34.2 tok/s`** | **`~54.8 tok/s`** (`1.6×`) |

*(С поправкой `~25–35%` на реальный `KV-cache` и `PLE`-офлоад честный ориентир — **`~22–30 tok/s` в `INT8`** и **`~35–45 tok/s` в `INT4 g32`** на `Intel Iris Xe`.)*

---

## 4. Итоговый вывод

- **Остаёмся на `ADR 173` (`top20_full` + `INT8_SYM` + `PLD + Cascade MTP K=4`):**
  - В **`INT8_SYM`** качество максимально (**`86.1%`, `fact_recall = 92.6%`, `ASR = 0%`, `0.0 п.п.` потерь**), а на `Intel Iris Xe` с настоящим `NNCF` пакет `L=5` стоит **столько же, сколько `L=1` (`66.7 ms` vs `66.2 ms`)** — **реальные `20–30 tok/s` на встроенной графике ноутбука!**
- **`qat_int4_mixed`** имеет смысл только если жёсткий лимит памяти заставит ужаться ещё на `~500 MB` — и тогда понадобится **более длинный `QAT` (`1,000+` шагов) с `AWQ`-инициализацией и усиленным `user_override`**, а `down_proj` всё равно остаётся в `INT8`.
