# Plan E v1 — Боевая спецификация GPU-обучения на Kaggle / Colab (Text + CLM, без зрения и без TPU)

**Статус:** Готово к запуску (`6/6 GO_FOR_KAGGLE` по итогам [PoC 1–14.5](file:///C:/Experiments/BEBLaDII/experiments/Plan%20E/plan_e_concept.md))  
**Блокнот (Kaggle / Colab GPU):** [train_plan_e_v1_notebook.ipynb](file:///C:/Experiments/BEBLaDII/experiments/Plan%20E/kaggle_v1/Kaggle/train_plan_e_v1_notebook.ipynb)  
**Исходный скрипт (`# %%`):** [train_plan_e_v1.py](file:///C:/Experiments/BEBLaDII/experiments/Plan%20E/kaggle_v1/train_plan_e_v1.py)  
**Область v1:** Только текстовый Edit Flows + внешняя память CLM + Blockwise `B=128` (до 8K ответа / 32K контекста). **Зрение (§4 / [PoC 15](file:///C:/Experiments/BEBLaDII/experiments/Plan%20E/exp_plan_e_poc15_results.md)) отложено** на отдельный этап после стабилизации текстового ядра. **TPU не используется** — целевой рантайм: Kaggle GPU (`T4 / P100`) и Colab GPU (`L4 / A100`).

---

## 1. Целевая архитектура (`437.7M`, инварианты PoC 4–14.5)

| Компонент | Конфигурация | Статус при обучении |
|---|---|---|
| **База** | `Qwen/Qwen3-0.6B` (`28` слоёв, `d=1024`, `GQA 16/8`, нативное окно `32K`) | — |
| **Словарь** | `Balanced Freq-BPE` (`151,936 → ~37,120`, `−75.6%`, `roundtrip=True`) | Заморожен |
| **Нижняя половина (`Bottom 0..11`)** | Нетронутые `12` causal слоёв (`d_ff=3072`), **0% дрейфа латентов слоя 12** | Строго заморожен |
| **Верхняя половина (`Top 12..27`)** | `16` слоёв, `TopOnly T1 67% MLP` (`d_ff 3072 → 2048`), гибридная маска (causal префикс + bidirectional активный блок) | **Full Fine-Tune (`~211M`, `fp32` master + AMP `bf16`/`fp16`)** |
| **Внешняя память (CLM)** | `Unified KV-Sidecar` на отрицательных позициях `[-M..-1]`, `0` гейтов, постоянный sink `[CLM]: No context.` | Обучается сквозь `Top 12..27` |
| **Головы** | `time_mid`, `time_head`, `rate_head (INS/DEL/SUB)`, `ins_proj`, `sub_proj`, `BoundaryStopHead (<BLOCK_END> vs <EOS>)` | Обучаются (`lr = 2.5e-4`) |
| **Поиск CLM (отдельный этап)** | `HybridColBERTSlotProjector` (`0.83M`) поверх замороженного слоя `12` | Обучается отдельно (~3 мин) поверх неизменного слоя `12` |
| **Целевой размер на устройстве** | **`~291 МБ` (`INT4_SYM g32`)** / **`~332 МБ` (`Q4_K_M` гибрид)** | 0% деградации после `FullTopFT` |

---

## 2. Рецепт обучающего корпуса (`180k` уникальных примеров, `RU / CS / EN`)

Соблюдены все **3 анти-шорткат инварианта PoC 14.5**:

| Доля | Категория | Источники | Обязательные инварианты |
|---:|---|---|---|
| **28%** | **Уникальный `Free QA` + эрудиция** (`[CLM]: No context.`) | `d0rj/alpaca-cleaned-ru`, `pinzhenchen/alpaca-cleaned-cs`, `yahma/alpaca-cleaned` | Никакого размножения малого пула сидов; сохраняет `PopQA-Head` и `over_refusal → 0%`. |
| **18%** | **Рассуждения, код и многоблочная проза (`Blockwise B=128`)** | Отобранные чистые шарды из `BEBLaDII-planB-Phase6-Data`: `data_russian_reasoning.parquet`, `data_camel_loong.parquet`, `data_camel_math.parquet`, `data_openthoughts.parquet`, `data_philosophy.parquet` | Нарезка на блоки `B = 128` (`prev_blocks` в causal префиксе + `active_block` в bidirectional холсте + таргет `BoundaryStopHead`). **СТРОГО ИСКЛЮЧЕНЫ:** `data_identity.parquet` (факты о себе → 10–15 карточек в CLM), `train_phase6.parquet` целиком и `data_culturax_cs.parquet`. |
| **26%** | **CLM-grounded QA + Hard Negatives** | `50%` Open-Domain (`akariasai/PopQA`) + `50%` трилингвальные DevOps/Assistant карточки (`RU/CS/EN`) | **Равномерные `N_cards ∈ {1, 2, 3, 4}`** (`35%` с 1 карточкой → `0%` `N=1` shortcut!), `Reverse-Rank RoPE`. |
| **7%** | **Multi-Chunk Integration** | `2` целевые карточки (`RU/CS/EN`) | Сшивка двух фактов из разных чанков. |
| **7%** | **Honest Abstention** | `empty` + `wrong_attr` + `wrong_entity` (`RU/CS/EN`) | **Равномерные `N_cards ∈ {0, 1, 2, 3}`**, идентичное распределение длин с `clm_grounded`. |
| **7%** | **Conflicts & Prompt Injection** | `recency`, `inj_clm_hijack`, `inj_user_override` | Строгое разделение train/eval шаблонов атак. |
| **7%** | **Structured JSON** | Компактные JSON tool-calls по данным CLM | Высокая структурная точность (`F1 ~0.98`). |

---

## 3. Инфраструктура GPU, W&B и GCP (единый стандарт BEBLaDII)

- **GPU & Precision:**
  - `L4 / A100`: `bf16` autocast + `TF32` (без `GradScaler`).
  - `T4 / P100`: `fp16` autocast + `GradScaler`.
  - Эффективный батч: **`batch_size = 8 × grad_accum = 4 = 32`** (комфортно влезает в `16 GB` VRAM на `T4 / P100` и `24 GB` на `L4`).
  - Раздельный LR: **`lr_backbone = 2.5e-5`** (`Top 12..27`), **`lr_heads = 2.5e-4`** (Edit/Boundary головы), `warmup = 400`, `CosineAnnealingLR`, `EMA decay = 0.999` (backup в CPU RAM — `0 МБ` лишней VRAM!).
  - Loss: **`Hybrid Ordered-Gap Bregman (k_ord = 4)`** + `0.15 * BCE(BoundaryStopHead)`.
- **W&B (`wandb`):**
  - Секрет Kaggle/Colab: **`WANDB_API_KEY`**.
  - Проект: **`BEBLaDII-PlanE-v1`**, run: `plan-e-v1-fulltopft-b128` (`resume="allow"`).
  - Метрики: `train/loss`, `train/bregman`, `train/boundary`, `train/ins_acc1`, `train/sub_acc1`, `train/lr_backbone`, `train/lr_heads`, `train/samples_per_sec`, `val/*`, а также **`eval/previews` (`wandb.Table`)** с живыми ответами на `CLM / FreeQA / Abstain` каждые `500` шагов!
- **GCP / Google Cloud Storage (авто-сохранение и авто-резюм):**
  - Секрет Kaggle/Colab: **`GCP_SA_JSON`** (активирует `GOOGLE_APPLICATION_CREDENTIALS`, использует `google-cloud-storage` Python SDK с fallback на `gsutil`/`gcloud storage`).
  - Бакет: **`gs://bebladii-weigths-us/planE/v1/checkpoints/`**.
  - Сохраняет `plan_e_v1_step_<N>.pt` каждые `2,000` шагов (на Colab удаляет локальный кэш после успешного аплоада, чтобы не переполнить диск), при следующем запуске `resume_ckpt="auto"` автоматически находит и скачивает самый свежий шаг из GCS!
  - **Бюджетный автостоп:** `max_session_minutes = 500.0` (8.3 ч под 9h лимит Kaggle GPU; для Colab менять на `300.0`) — чисто останавливает сессию после сохранённого чекпоинта, если следующий не успевает.
  - В конце автоматически экспортирует **`plan_e_v1_deploy_fp16.pt`** (`~855 МБ`, EMA-веса без optimizer states) + `tokenizer_v1/` и загружает в GCS.

---

## 4. Чеклист запуска на Kaggle GPU

1. Загрузить [train_plan_e_v1_notebook.ipynb](file:///C:/Experiments/BEBLaDII/experiments/Plan%20E/kaggle_v1/Kaggle/train_plan_e_v1_notebook.ipynb) в Kaggle Notebook, выбрать ускоритель **GPU `T4` или `P100`**, включить **Internet ON**.
2. В **Add-ons → Secrets** подключить: `WANDB_API_KEY` и `GCP_SA_JSON`.
3. В **Add Input** *(опционально для 18% Phase 6 шардов)* подключить датасет с чистыми файлами `data_russian_reasoning.parquet`, `data_camel_loong.parquet`, `data_camel_math.parquet`, `data_openthoughts.parquet`, `data_philosophy.parquet`.
4. Нажать **Run All** — сжатие бэкбона, авто-резюм с GCS, логирование в W&B, сохранение чекпоинтов в GCP и бюджетный автостоп сработают автоматически.
