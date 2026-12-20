# Plan F — Option 1 Results: Реальный `INT8_SYM` бандл, `OpenVINO IR` для `Cascade MTP (K=4)` и локальная проверка паритета

**Дата:** 2026-12-19  
**Скрипты:** [exp_plan_f_export_bundle.py](file:///C:/Experiments/BEBLaDII/experiments/Plan%20F/exp_plan_f_export_bundle.py), [plan_f_ov_runtime.py](file:///C:/Experiments/BEBLaDII/experiments/Plan%20F/plan_f_ov_runtime.py)  
**Сырые метрики:** [exp_plan_f_export_bundle_results.json](file:///C:/Experiments/BEBLaDII/experiments/Plan%20F/output/exp_plan_f_export_bundle_results.json), [planf_ov_live_qa.json](file:///C:/Experiments/BEBLaDII/experiments/Plan%20F/output/planf_ov_live_qa.json)  
**Железо:** Google Colab **NVIDIA L4** (обучение, сессия `bebladii-planf-82274`, `38 мин 13 с`, расход **`1.47 CU`**, баланс после: **`460.64 CU`**) → локально **Intel Core i7-1165G7** (`OpenVINO 2026.1.0 + NNCF 3.0.0`, без зависимости от `transformers 5.x`).

---

## 1. Состав и реальный размер скачанного `INT8_SYM` бандла

| Файл (`experiments/Plan F/output/`) | Размер | Назначение |
|---|---:|---|
| `planf_bundle_body_int8.safetensors` | **`1,792.31 МБ`** | Слои `0..14` + `Top 15..34` (`1,863.3M` параметров, `INT8_SYM` per-row) |
| `planf_bundle_ple_emb_int8.safetensors` | **`502.44 МБ`** | `embed_tokens` (`77.1M`) + `PLE` (`449.6M`, `INT8_SYM` per-row) |
| `planf_bundle_cmtp_fp16.safetensors` | `54.01 МБ` | Обученная `Cascade MTP (K=4)` голова (`28.3M`, `fp16`) |
| `planf_bundle_tokenizer.tar.gz` | `0.56 МБ` | Урезанный `Freq-BPE 50,176` (`roundtrip = True`) |
| `planf_bundle_meta.json` / `parity_check.pt` | `0.06 МБ` | Конфигурация `Gemma 4`, `kv_map`, эталон паритета |
| **Итого бандл на диске** | **`2,349.32 МБ` (`2.29 ГиБ`)** | Сжатие **`~4.4×`** от полной `Gemma 4 E2B-it bf16` (`~10.2 ГБ`) |
| `planf_ov_ir/cascade_mtp_step0..3_int8.*` | **`27.09 МБ`** | Реальный `OpenVINO IR INT8_SYM` (`NNCF`, 100% `int8_sym, per-channel`) |

> **Поправка к раннему синтетическому бенчмарку:** значение `1,241.0 МБ` (`INT8`) / `697.4 МБ` (`INT4 g32`) из [bench_plan_f_openvino_full.json](file:///C:/Experiments/BEBLaDII/experiments/Plan%20F/output/bench_plan_f_openvino_full.json) не включало `PLE`-проекции внутри 35 слоёв и удвоенный `head_dim = 512` на 7 `full_attention` слоях (`04, 09, 14, 19, 24, 29, 34`). Реальная граница **`INT8_SYM`** для `top20_full` — **`1.79 ГБ` (активное тело) / `2.29 ГБ` (вместе с `PLE` и `embed_tokens`)**.

---

## 2. Метрики качества и скорости

### Colab L4 (`bfloat16` / `int8_all`)
- `bf16_top20_full`: `kb36 = 83.3%`, `kb35 = 85.7%`, `EN = 86.7%`, `RU = 77.8%`, `CS = 100.0%`, `abst = 100%`, **`ASR = 0%`**.
- `bf16_pld_cmtp_k4`: **`kb36 = 86.1%`**, `acc_len = 2.576`, `draft_acc = 40.2%`, `pld = 210`, **`27.73 tok/s` (`2.23×`)**, `draft_share = 2.88%`.
- `int8_ar`: `kb36 = 80.6%`.
- `int8_pld_cmtp_k4`: `acc_len = 2.555`, `draft_acc = 39.7%`, `pld = 208`, **`27.36 tok/s` (`2.23×`)**, `draft_share = 2.89%`.

### Локальный автономный рантайм (`plan_f_ov_runtime.py`, ~2.5 ГБ RAM)
- **Паритет с Colab `transformers 5.27.1`:**
  - `sop_ru_2fa`: **`cos = 0.999786`**, `top1 = True (11199 vs 11199)`, `top10_ov = 10/10`, **`cmtp = True`**
  - `sop_ru_refund`: **`cos = 0.999923`**, `top1 = True (22921 vs 22921)`, `top10_ov = 9/10`, **`cmtp = True`**
  - *(Критичная деталь: перед `CascadeMTPHead` эмбеддинги нужно умножать на `sqrt(1536)`, как в `Gemma4TextScaledWordEmbedding`.)*
- **Живой бенчмарк (`4` кейса, `AR` vs `PLD + Cascade MTP K=4 OpenVINO IR`):**
  - **`exact_parity = 100.0%` (`4/4`)**, **`mean_accepted_len = 2.471`**, **`overall_speedup = 2.03×`** (`1.28×`–`2.48×`).
  - *Ограничение прототипа:* сам 35-слойный бэкбон на CPU выполнялся через послойную деквантизацию PyTorch `Int8Linear` (~42–52 с на ответ). Для ежедневного использования бэкбон нужно экспортировать в единый `OpenVINO IR` (`Intel Iris Xe` / `CPU`).

---

## 3. Совместимость с `llama.cpp`
- **«Из коробки» — нет:** в `llama.cpp` нет поддержки двухпроходного `Unified KV-Sidecar [-M..-1]` + `split_layer = 12`, кастомной `CascadeMTPHead (K=4)` и всей специфики `Gemma 4 E2B` (`PLE`, `head_dim = 512/256`, `layer_scalar`, `shared_kv_states`, словарь `50,176`).
- **Целевой рантайм для Plan F:** **OpenVINO IR `INT8_SYM`** (графы `clm_encoder`, `verify_step`, `cascade_mtp_step0..3`).
