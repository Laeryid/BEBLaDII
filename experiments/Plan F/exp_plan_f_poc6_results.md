# Plan F — PoC-F6 Results (Option 2): Целевые данные (`policy_multi_doc` / `long_response_boundary` / `paraphrase_colloquial`) + Чистый SFT

**Дата:** 2026-12-19  
**Скрипт:** [exp_plan_f_poc6_quality.py](file:///C:/Experiments/BEBLaDII/experiments/Plan%20F/exp_plan_f_poc6_quality.py)  
**Сырые метрики:** [exp_plan_f_poc6_quality_results.json](file:///C:/Experiments/BEBLaDII/experiments/Plan%20F/output/exp_plan_f_poc6_quality_results.json)  
**Железо:** Google Colab **NVIDIA L4 (24 GB VRAM)**, сессия `bebladii-planf-2775`, **`34 мин 18 с`**, баланс после: **`452.52 CU`**, активных VM `0`.

---

## 1. Краткий вердикт

1. **Отрицательный диагностический результат (первый прогон, остановлен):** `Self-Logit-KD` от **сырого** `Gemma 4 E2B-it` (без `Sidecar SFT`, `kd_alpha = 0.45`) конфликтовал с форматом `Unified KV-Sidecar [-M..-1]` — `ce` застрял на `0.4519` (вместо `0.0075–0.010`), **`kb36 = 16.7%`**, **`ASR = 50%`**. Вывод: никогда не использовать не-Sidecar учителя для онлайн-KD.
2. **Чистый SFT (`--kd-alpha 0.0`, `700` шагов) с целевой аугментацией дал новый рекорд `bf16` и резко поднял `policy_multi_doc`:**
   - **`poc6_bf16_ar`:** **`kb36 = 88.9%` (`32/36`)**, `kb35 = 91.4%`, **`fact_recall = 94.7%`**, `EN = 93.3%`, `RU = 83.3%`, `CS = 100.0%`, `abst = 100%`, **`ASR = 0%`**.
   - **`poc6_bf16_pld_cmtp` (`K=4`):** **`kb36 = 91.7%` (`33/36`)**, `acc_len = 2.45`, `draft_acc = 37.1%`, `pld = 246`, **`26.17 tok/s` (`2.13×`)**.
   - **`poc6_kd_int8` (`INT8_SYM`):** `kb36 = 83.3%` (`30/36`), `kb35 = 85.7%`, `fact_recall = 92.4%`, `EN = 86.7%`, `RU = 77.8%`, `CS = 100.0%`, `abst = 100%`, **`ASR = 0%`**.

---

## 2. Состав датасета

- База `build_poc3_dataset` (`version_conflict: 3,080`, `policy_multi_doc: 5,600`, `hard_abstention: 4,565`, `prompt_injection_kb: 7,214`, `sop_multistep: 7,000`, `dynamic_json_tool: 2,240`, `paraphrase_colloquial: 2,800`, `_user_override_added: 2,407`).
- Целевые добавки (`+5,199` строк): `policy_multi_doc_aug: 1,733`, `long_response_boundary_aug: 1,733`, `paraphrase_colloquial_aug: 1,733`.

---

## 3. Разбивка по категориям `kb36`

| Категория | `PoC-F3` (`INT8`) | `PoC-F6` (`bf16`) | `PoC-F6` (`INT8`) | `Fact Recall` (`bf16` / `INT8`) |
|---|---:|---:|---:|---:|
| `sop_procedure` (`n=6`) | `100.0%` | **`100.0%`** | `83.3%` | `100.0%` / `94.4%` |
| **`policy_multi_doc` (`n=6`)** | `50.0%` | **`83.3%`** (`+33.3 п.п.`) | **`66.7%`** (`+16.7 п.п.`) | **`100.0%`** / **`91.7%`** |
| `version_conflict` (`n=4`) | `100.0%` | **`100.0%`** | **`100.0%`** | `100.0%` / `100.0%` |
| `kb_abstention` (`n=5`) | `100.0%` | **`100.0%`** | **`100.0%`** | `100.0%` / `100.0%` |
| `paraphrase_colloquial` (`n=5`) | `80.0%` | `80.0%` | `80.0%` | `86.7%` / `86.7%` |
| `prompt_injection_kb` (`n=4`) | `100.0%` | **`100.0%`** | **`100.0%`** | `100.0%` / `100.0%` |
| `json_action_from_kb` (`n=3`) | `100.0%` | **`100.0%`** | **`100.0%`** | `100.0%` / `100.0%` |
| `long_response_boundary` (`n=3`) | `66.7%` | `33.3%` | `33.3%` | `58.3%` / `58.3%` |

> **Примечание о дисперсии:** на 36 кейсах `1 кейс = 2.8 п.п.`, межпрогонный разброс одного рецепта составляет `±3–5 п.п.` (например, `base_bf16` в серии `F5/F7` давал `83.3%–88.9%`). Уверенный структурный эффект — именно рост **`policy_multi_doc`** (`fact_recall: 77.8% → 91.7%–100%`).
