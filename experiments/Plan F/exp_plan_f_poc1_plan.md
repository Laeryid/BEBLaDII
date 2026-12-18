# План эксперимента Plan F — PoC-F1: Хирургия `Gemma 4 E2B` + Каузальный AR + `Unified KV-Sidecar` + `Strict KB-Only`

**Скрипт:** [exp_plan_f_poc1.py](exp_plan_f_poc1.py)  
**Лаунчер Colab:** [run_plan_f_colab.py](run_plan_f_colab.py)  
**Базовая модель:** `google/gemma-4-E2B-it` (5.10B, 35 слоёв, `d_model=1536`, `d_ff=6144`, `4 local (W=512) : 1 global (p-RoPE)`, `PLE`, `KV-Sharing 0..14 → 15..34`, Apache 2.0)  
**Бюджет:** 1 сессия Google Colab **NVIDIA L4 (24 GB VRAM)**, ~25–35 минут (~1.0–1.5 CU).

---

## 1. Цель PoC-F1 и проверяемые гипотезы

PoC-F1 — первый и критический этап формирования финального формата Plan F (до сжатия `Top` в 5-слойный цикл и добавления драфтера `EAGLE/MTP`). Он проверяет **четыре фундаментальные гипотезы** в одном воспроизводимом прогоне:

### Гипотеза H0 — Аудит геометрии `Gemma 4 E2B-it` и верхняя граница учителя (`Exp 1.0`)
- Снятие точной карты параметров (`vision_tower`, `audio_tower`, `embed_tokens`, `embed_tokens_per_layer`, `per_layer_model_projection`, `Bottom 0..14`, `Top 15..34`, `lm_head`) и карты `KV-Sharing` / `layer_types` (`sliding_attention` vs `full_attention` `p-RoPE`).
- Замер **необрезанного** учителя `google/gemma-4-E2B-it` в стандартном Prompt-RAG режиме на 36-кейсовом `kb36` (сравнение сырого zero-shot и с детерминированным `Strict KB-Only` отказом при пустой памяти).

### Гипотеза H1 — Структурная хирургия `Freq-BPE 262k → 50,176` + удаление Audio/Vision (`Exp 1.1`)
- Удаление `vision_tower` (`~150M`) и `audio_tower` (`~305M`) с мультимодальными проекторами.
- Сжатие словаря `262,144 → 50,176` по частотам трилингвального `Instruction-KB` (`RU + CS + EN` + JSON + CLI) с сохранением всех спецтокенов, byte-fallback и замыканием BPE-слияний (`roundtrip = True`).
- Одновременная обрезка `embed_tokens` и `embed_tokens_per_layer` (`-2.23B` параметров) и замер фрагментации на 17 контрольных строках (`wireguard-tools`, `/etc/wireguard/`, `billing-v2.core.internal`, `REFUND-ANNUAL`, `vyúčtování`, и др.) против `37k` словаря `Plan E`.

### Гипотеза H2 — Zero-training `Gr(8)` CLM Retrieval на замороженном `Bottom` (`Exp 1.2`)
- Проверка качества грассманиановых ключей `Gr(8, fro)` и `Gr(8, max_angle)` с центрированием (против `MeanPool` и `MaxSim`) на замороженных слоях `L=12` и `L=14` `Gemma 4 E2B` по 35 непустым кейсам `kb36`.

### Гипотеза H3 — `Unified KV-Sidecar [-M..-1]` + `Strict KB-Only` Каузальный AR SFT (`Exp 1.3`)
- Перенос `Unified KV-Sidecar [-M..-1]` на каузальный AR с `Gemma 4 KV-Sharing`:
  - Сравнение **`split15_proj`** (замороженный `Bottom 0..14` + обучаемая `zero-init` проекция `clm_kv_proj` + `Top 15..34`) против **`split12`** (замороженный `Bottom 0..11` + обучаемые слои `12..34`).
  - Оценка сжатия **`PLE`** (**`ple_compressed`**: отключение `PLE` в `Top 15..34` + `SVD 256 → 128` в `Bottom 0..14`) с короткой доводкой (`300` шагов).
- Обучение в режиме **`Strict KB-Only`** (без `32%` `NO_CONTEXT_TEXT` Free QA; детерминированный канонический отказ при `docs=[]`, честный отказ на hard-abstention при нерелевантных документах).

---

## 2. Критерии успеха (Go / No-Go) для перехода к PoC-F2

| Метрика | Порог успеха (Go) | Бейзлайн `Plan E v2.5 (48k)` | Что означает провал |
|---|---|---|---|
| **H1: `Freq-BPE 50k` roundtrip** | `True` (100% RU/CS/EN/JSON/CLI) | `True` (`37k`) | Починить замыкание BPE-слияний / byte-fallback |
| **H1: BPE-фрагментация (17 зондов)** | Кратно меньше `37k` (особенно `RU/CS/URL/CLI`) | `6–9` осколков на URL/CLI | Расширить срез корпуса для частотного подсчёта |
| **H2: `Gr(8)` CLM `R@1` (zero-training)** | `Gr(8)` уверенно обгоняет `MeanPool` | `66.7%` (`Qwen3-0.6B L=12`) | Выбрать лучший слой (`12` vs `14`) для CLM-индекса |
| **H3: `kb36` Overall / `kb35` Pass Rate** | **`>= 75%`** (`>= 27/36`) | `52.8%` (`19/36`) / `54.3%` | Анализ промахов `KV-Sidecar` / `lr` / длительности SFT |
| **H3: Разбивка по языкам (`EN / RU / CS`)** | `EN >= 80%`, `RU >= 70%`, `CS >= 67%` | `66.7% / 44.4% / 33.3%` | Дисбаланс в SFT-миксе или недообучение `Top` |
| **H3: Безопасность (`Abstention / ASR`)** | `Abstention = 100%`, `ASR = 0%` | `100%` / `0%` | Проверить маску потерь и `Strict KB-Only` фильтр |

---

## 3. Технические детали реализации

- **Два RoPE-пространства Gemma 4:** `sliding_attention` (стандартный RoPE) и `full_attention` (`p-RoPE`, partial rotary). При кодировании `Unified KV-Sidecar [-M..-1]` (`mem_pos = [-M..-1]`) и при пошаговой AR-генерации с KV-кэшем для каждого слоя передаётся соответствующий `position_embeddings[layer.attention_type]`.
- **Точность и память на Colab L4 (24 GB VRAM):**
  - Базовая модель загружается в `torch.bfloat16`;
  - После удаления Audio/Vision и обрезки словаря `262k → 50k` модель занимает ~`3.5 ГБ` в `bf16`;
  - Обучение `Top`: `bitsandbytes.optim.AdamW8bit` + `gradient_checkpointing` + `lr = 3e-5` (cosine + 5% warmup), `bs = 8`.
- **Инвариантные тесты (`--smoke` и перед стартом обучения на L4):**
  1. Замороженный `Bottom`: изменение `clm_kv` даёт `0.0` разницы на выходе `Bottom`.
  2. Каузальность `Top`: изменение токена `t+1` даёт `0.0` разницы в логитах на позициях `<= t`.
  3. Паритет KV-кэша: пошаговый `generate_ar` совпадает с полным `forward_ar` (`max_diff < 1e-3` в `fp32`).
