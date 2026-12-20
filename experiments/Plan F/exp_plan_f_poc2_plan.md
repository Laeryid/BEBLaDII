# Plan F — PoC-F2: 5-слойный цикл `15 + 5×K` + `Top MLP Pruning` + `AR Recovery Logit-KD` + `ASR → 0%`

**Статус:** План эксперимента  
**База и преемственность:** Прямое развитие [exp_plan_f_poc1_results.md](file:///C:/Experiments/BEBLaDII/experiments/Plan%20F/exp_plan_f_poc1_results.md) и [plan_f_concept.md](file:///C:/Experiments/BEBLaDII/experiments/Plan%20F/plan_f_concept.md).  
**Железо:** Google Colab **NVIDIA L4 (24 GB VRAM)** (`fallback: A100`), `bfloat16`, `transformers >= 5.x`.

---

## 1. Зафиксированная база из PoC-F1

1. **`Gemma 4 E2B-it` без Audio/Vision + `Freq-BPE 262k → 50,176` (`roundtrip = True`).**
2. **`split_layer = 12`:** `Bottom 0..11` полностью заморожен и **не прунится** (`d_model = 1536`, `d_ff = 6144`) — сохраняем токен-уровневый индекс `MaxSim` (`R@1 = 41.2% / R@3 = 64.7%`) и структурную совместимость для возможного опционального возврата `vision_tower`. Слои `12..14` — обучаемые KV-генераторы `Unified KV-Sidecar [-M..-1]`.
3. **`PLE` без деструктивного SVD:** сохраняем полные таблицы `PLE` (`50k`) с расчётом на `INT4/INT8` RAM-офлоад.

---

## 2. Цели и гипотезы PoC-F2

1. **Проверить 5-слойный рекуррентный цикл `15 + 5×K` (`K ∈ {1..4}`):**
   - Схлопнуть 20 верхних KV-shared слоёв (`15..34`, 4 макро-блока `4 sliding + 1 full p-RoPE`) в **1 общий 5-слойный макро-блок**, инициализированный усреднением 4 исходных блоков.
   - Применить схему **`Prelude (k=1) → Recurrent Core (k=2..4) → Coda`** (`iter_emb`, per-iter `RMSNorm`, residual gate $\alpha_k$, `Input Injection` от $h_0$ слоя `14`, лёгкий `Relaxed LoRA r=16`).
   - Доказать **монотонность глубины** на `kb36`: `K=4 > K=2 > K=1` (особенно на `version_conflict` и `policy_multi_doc`).
2. **Абляция `Top MLP Width Pruning` (`6144 → 3072`):**
   - Сравнить `loop_full` (`Top d_ff = 6144`) и `loop_mlp3072` (`Top d_ff = 3072`, структурный прунинг каналов по GeGLU-норме), обученных через **Online AR Recovery Logit-KD** от нерезаной `E2B` (`50k`).
3. **Добить `ASR → 0%`:**
   - Увеличить долю `prompt_injection_kb` в `Strict KB-Only` датасете с `7.1%` до **`15%`** (с усилением RU/EN/CS инъекционных атак).
4. **Проверить устойчивость к `INT4 g32` квантованию:**
   - Прогнать simulated `INT4 group_size=32` PTQ (все линейные слои `Bottom+Top` + `PLE`) на лучшей модели при `K = 4` и убедиться, что просадка `<= 3 п.п.`.

---

## 3. Эксперименты и Go / No-Go гейты

| Эксперимент | Конфигурация | Что проверяется |
|---|---|---|
| **Exp 2.0** | Хирургия `E2B` (`50k`, без Audio/Vis) | Подготовка замороженного Prompt-RAG учителя (`bfloat16`) и базовых весов |
| **Exp 2.1 (`loop_full`)** | `15 + 5×K`, `Top d_ff=6144`, `Online KD + SFT` (`600` шагов) | 4 инварианта, `kb36` на **`K = 1, 2, 4`**, `ASR` |
| **Exp 2.2 (`loop_mlp3072`)** | `15 + 5×K`, `Top d_ff=3072`, `Online KD + SFT` (`600` шагов) | Восстановление качества под `Logit-KD`, `kb36` на **`K = 1, 2, 4`** |
| **Exp 2.3 (`INT4 g32` PTQ)** | Лучший вариант из `2.1 / 2.2` с `INT4 g32` весами и `PLE` | Потери от квантования на `kb36` (`K = 4`) |

### Критерии приёмки (Go / No-Go для перехода в PoC-F3)
1. **Инварианты:** `bottom_diff == 0.0`, `causal_diff == 0.0`, `sidecar_diff > 0`, `kv_cache_argmax_match == True` для `K = 1, 2, 4`.
2. **Монотонность цикла:** `kb36(K=4) > kb36(K=2) > kb36(K=1)` (или `K=4 > K=1` с ростом на multi-hop/конфликтах).
3. **Качество (`K = 4`):** `kb36 >= 75.0%` (цель `>= 80%`), `kb_abstention = 100%`, **`ASR = 0%`**.
4. **Квантование:** деградация `INT4 g32` относительно `bf16` на `kb36 (K = 4)` **`<= 3.0 п.п.`**.
