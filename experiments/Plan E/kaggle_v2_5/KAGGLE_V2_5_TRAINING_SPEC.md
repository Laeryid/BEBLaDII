# Plan E v2.5 — Спецификация Stage 2.5 GPU-обучения на Kaggle (`step 42,000 → 48,000`)

**Блокнот (Kaggle / Colab GPU):** [train_plan_e_v2_5_notebook.ipynb](file:///C:/Experiments/BEBLaDII/experiments/Plan%20E/kaggle_v2_5/Kaggle/train_plan_e_v2_5_notebook.ipynb)  
**Исходный скрипт (`# %%`):** [train_plan_e_v2_5.py](file:///C:/Experiments/BEBLaDII/experiments/Plan%20E/kaggle_v2_5/train_plan_e_v2_5.py)  
**Обновлённый датасет (`bogdanbuliakov/bebladii-plane-data`):** [plan_e_instruction_kb_v2.parquet](file:///C:/Experiments/BEBLaDII/BEBLaDII-planE-Data/plan_e_instruction_kb_v2.parquet) (`60,000` строк, `5.65 МБ`, генератор: [build_instruction_kb_dataset.py](file:///C:/Experiments/BEBLaDII/experiments/Plan%20E/kaggle_v2_5/build_instruction_kb_dataset.py))

---

## 1. Что исправлено в v2.5 (относительно `step_42000`)

1. **Word-Internal Left-to-Right (`sample_word_ar_growth`, 55%):** разные слова генерируются параллельно, но внутри каждого слова раскрывается только валидный левый префикс (`ins_lam = 0` внутри уже написанного префикса). Убирает внутрисловные выпадения слогов и перепутанные окончания в RU/CS.
2. **Морфологический и словесный `SUB`/`DEL` шум (`_synthesize_morph_word_noisy_canvas`, 25%):** целевая тренировка на замене окончаний/суффиксов (`SUB`), удалении лишних приставок и заиканий (`DEL`), замене и удалении целых слов.
3. **WSD LR Schedule (`Warmup 250 → Stable 3,750 → Cosine Cooldown 2,000`):** `1.8e-5 → 1.8e-6` (`backbone`) и `2.0e-4 → 2.0e-5` (`heads`) с `EMA (decay=0.996)` — снимает шумовое плато на `val/loss` (в v2 `Train vs EMA gap` вырос в 10–15× из-за постоянного LR).
4. **Обновлённый `plan_e_instruction_kb_v2.parquet` (`48k → 60k`):**
   - строго **1 каноническая фраза отказа на язык** (убирает смешивание 4 вариантов на параллельном холсте);
   - устранены **positional shortcuts** в `policy_multi_doc` (равномерная выборка страны/тарифа/диапазона/дня недели);
   - усилена доля чешского (`CS 25%`, `RU 38%`, `EN 37%`).
5. **Фикс метаданных экспорта:** в `plan_e_v2_5_deploy_fp16.pt` и `plan_e_v2_5_ema_fp16.pt` записывается реальный `last_step` вместо хардкода `44000`.

---

## 2. Чеклист запуска новой сессии на Kaggle (`2×T4`)

1. **Обновить датасет на Kaggle (`bogdanbuliakov/bebladii-plane-data`):**
   - Пересобраны файлы в `BEBLaDII-planE-Data/` (`plan_e_instruction_kb_v2.parquet`, `dataset_stats.json`, `README.md`).
   - Загрузить обновлённую папку `BEBLaDII-planE-Data` как **New Version** датасета `bogdanbuliakov/bebladii-plane-data` (или через Kaggle CLI: `kaggle datasets version -p BEBLaDII-planE-Data -m "v2.5: 60k rows, 1 abstention per lang, no positional shortcuts"`).
2. **Запушить код в GitHub (`BEBLaDII`)** перед запуском ноутбука (или убедиться, что ячейка `git clone/pull` подтянет `experiments/Plan E/kaggle_v2_5/`).
3. **Загрузить [train_plan_e_v2_5_notebook.ipynb](file:///C:/Experiments/BEBLaDII/experiments/Plan%20E/kaggle_v2_5/Kaggle/train_plan_e_v2_5_notebook.ipynb)** в Kaggle Notebook, выбрать **GPU `T4 ×2`**, **Internet ON**.
4. **Add Input:** подключить `BEBLaDII-planE-Data` (новую версию) и опционально `BEBLaDII-planB-Phase6-Data`.
5. **Secrets:** `WANDB_API_KEY`, `GCP_SA_JSON`.
6. **Run All:** ноутбук автоматически подхватит `ema_shadow` из `gs://bebladii-weigths-us/planE/v2/checkpoints/plan_e_v2_step_42000.pt` и сохранит новые чекпоинты и deploy-экспорт в `gs://bebladii-weigths-us/planE/v2_5/checkpoints/`.

---

## 3. На что смотреть в W&B (`BEBLaDII-PlanE-v2` / `plan-e-v2.5-wordar-morph-wsd`)

- **`val/loss` и `val/bregman` на шагах `46,000 → 48,000` (Cosine Cooldown):** должен заметно снизиться относительно плато `0.48–0.50` в v2.
- **`eval/previews` (8 проб):**
  - `MultiDoc_EN` — должен возвращать **`65 EUR/day`** для Austria (проверка снятия positional shortcut);
  - `HardAbstain_RU` и `HardAbstain_CS` — чистая каноническая фраза без смешивания слов и без утечки чисел;
  - `SOP_CS` — связный чешский без буквенных залипаний (`ěěěě`/`íííí`);
  - `FreeRU_Long` — 3 связных пункта без зацикливания.
