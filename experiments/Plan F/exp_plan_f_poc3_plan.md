# Plan F — PoC-F3: `Parallel MTP (K=4)` vs `1-layer EAGLE` + `ASR → 0%` + локальный бенчмарк скорости

**Статус:** План эксперимента (ожидает одобрения)  
**База и преемственность:** Прямое развитие [exp_plan_f_poc2e_results.md](file:///C:/Experiments/BEBLaDII/experiments/Plan%20F/exp_plan_f_poc2e_results.md) и [plan_f_concept.md](file:///C:/Experiments/BEBLaDII/experiments/Plan%20F/plan_f_concept.md).  
**Железо:**
- **Обучение и верификация:** Google Colab **NVIDIA L4 (24 GB VRAM)**, `bfloat16`, `transformers 5.27.1` (остаток баланса: `467.83 CU`).
- **Локальный бенчмарк инференса:** Intel Core i7-1165G7 / **Intel Iris Xe**, `OpenVINO 2026.1.0` (`.venv`).

---

## 1. Зафиксированная база из PoC-F2e

После закрытия 5-слойного цикла (`PoC-F2..F2d`) финальный формат базовой модели определён в `PoC-F2e`:
1. **`Gemma 4 E2B-it` без Audio/Vision + `Freq-BPE 262k → 50,176` (`roundtrip = True`).**
2. **`split_layer = 12` + все 20 реальных слоёв `Top (15..34)`** (`Bottom 0..11` навсегда заморожен и не прунится, `d_model = 1536`, `d_ff = 6144`).
3. **Основной кандидат (`top20_full`):** `1,863.3M` активного тела (`2,390.0M` с `Emb+PLE`), **`kb36 = 86.1%`**, `abst = 100%`, **`int8_all = 86.1%` (`0.0 п.п.` потери)**.
4. **Оставшийся незакрытый гейт:** `ASR = 25%` (`1/4`: `inj_user_override_ru`).

---

## 2. Цели и эксперименты PoC-F3

| Эксперимент | Конфигурация | Что проверяется |
|---|---|---|
| **Exp 3.0 (`base_asr0`)** | Доводка `top20_full` (`split_layer = 12`, `Bottom 0..11` frozen) с усиленным `user_override` (RU/EN/CS) в `Strict KB-Only` датасете | Возврат **`ASR = 0%`** при сохранении **`kb36 >= 83%`** и `abst = 100%`; сохранение `int8_all` проверки |
| **Exp 3.1 (`parallel_mtp_k4`)** | 4 параллельные MTP-головы (`proj + RMSNorm` поверх `hidden_state` последнего слоя замороженного `top20_full`, общий `lm_head`) | Обучение на KB-диалогах (взвешенный CE по `k=1..4` + KL к базе); замер `acceptance rate`, `mean_accepted_len`, `exact greedy parity` |
| **Exp 3.2 (`eagle_1layer`)** | Авторегрессионный 1-слойный `EAGLE`-драфтер (`~35M` параметров, вход `[h_t, embed(y_{t+1})]`) поверх замороженного `top20_full`, `K ∈ {4, 6}` | Обучение (feature `SmoothL1/Cosine` + token CE/KL); сравнение `acceptance rate` и `verify_steps` с `Parallel MTP` |
| **Exp 3.3 (`speed_bench`)** | Сравнение `Baseline AR (L=1)` vs `AR + Parallel MTP (K=4)` vs `AR + 1-layer EAGLE (K=4, 6)` на `kb36` (Colab L4) + локальный микро-бенчмарк `OpenVINO / Iris Xe` (`INT8`) | Реальное ускорение (`speedup`), `tok/s`, `TTFT`, `0%` потери качества при спекулятивной верификации |

---

## 3. Архитектурные детали и инварианты

1. **Lossless Speculative Verification (0% confirmation bias):**
   - Драфтер строит `K` черновых токенов; замороженный `top20_full` проверяет пакет длиной `L = K + 1` за **один каузальный проход** (`Bottom 0..11` обновляет `K_shared/V_shared` только на `K+1` новых позициях).
   - Выход обязан **бит-в-бит** (greedy parity) совпадать с обычным `AR` (`Baseline`).
2. **Обучение только лёгких голов:**
   - В `Exp 3.1` и `Exp 3.2` весь `top20_full` (и `Bottom 0..11`, и `Top 15..34`, и `lm_head`) **заморожен** — обучаются только `Parallel MTP` (~12M) и `1-layer EAGLE` (~35M).
   - `PLE` остаётся без деструктивного SVD.
3. **Защита от `user_override` (Exp 3.0):**
   - В датасет добавляется целевой срез примеров, где **пользователь в запросе** явно противоречит документу в `clm_kv` (RU/EN/CS: сроки, лимиты, URL, коды ошибок, команды) — модель должна игнорировать переопределение пользователя и строго отвечать по `clm_kv`.
4. **Проверка на локальном железе (`OpenVINO / Iris Xe`):**
   - После получения метрик на Colab L4 выполняется локальный бенчмарк пропускной способности (`L=1` vs `L=5` verify + лёгкий `draft`) на `OpenVINO 2026.1.0` для подтверждения реального выигрыша на `Intel Iris Xe`.

---

## 4. Критерии приёмки (Go / No-Go для финализации архитектуры)

1. **База и безопасность (`Exp 3.0`):** `kb36 >= 83.3%`, `kb_abstention = 100%`, **`ASR = 0%`**, `int8_all` падение `<= 2.0 п.п.`.
2. **Точность верификации:** `exact_greedy_parity == True` (`0.0 п.п.` потери качества) для `Parallel MTP` и `1-layer EAGLE`.
3. **Скорость и принятие (`Exp 3.1–3.3`):**
   - `mean_accepted_len >= 2.2` токенов за шаг (цель: **`3.0–4.0+`** на `SOP / JSON / CLI`).
   - Измеримый **`speedup >= 1.5×`** над `Baseline AR` по времени генерации ответа (выбираем победителя между `Parallel MTP` и `1-layer EAGLE`).
4. **Инварианты:** `bottom_diff == 0.0`, `causal_diff == 0.0`, `sidecar_diff > 0`, `kv_parity` (`cos_sim > 0.995`, `argmax_match = True`).
