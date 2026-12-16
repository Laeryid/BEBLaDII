# Plan E v2 — Спецификация Stage 2 GPU-обучения на Kaggle / Colab (Instruction-KB + Self-Rollout + B=48 + Constant LR)

**Блокнот (Kaggle / Colab GPU):** [train_plan_e_v2_notebook.ipynb](file:///C:/Experiments/BEBLaDII/experiments/Plan%20E/kaggle_v2/Kaggle/train_plan_e_v2_notebook.ipynb)  
**Исходный скрипт (`# %%`):** [train_plan_e_v2.py](file:///C:/Experiments/BEBLaDII/experiments/Plan%20E/kaggle_v2/train_plan_e_v2.py)  
**Новый датасет для загрузки в Kaggle:** [plan_e_instruction_kb_v2.parquet](file:///C:/Experiments/BEBLaDII/experiments/Plan%20E/kaggle_v2/dataset/plan_e_instruction_kb_v2.parquet) (`48,000` строк, `4.45 МБ`, генератор: [build_instruction_kb_dataset.py](file:///C:/Experiments/BEBLaDII/experiments/Plan%20E/kaggle_v2/build_instruction_kb_dataset.py))

---

## 1. Зачем нужен Stage 2 (`step 36,000 → 44,000`)

Аудит `step_36000` ([eval_plan_e_v1_step36k_results.json](file:///C:/Experiments/BEBLaDII/experiments/Plan%20E/output/eval_plan_e_v1_step36k_results.json)) показал сильные синтетические метрики (`§5 Autonomous = 0.697`, `RGB = 0.764`, `ASR = 0%`, `Q4_K_M = 0.528`), но выявил 4 критических барьера для реальных ИИ-ассистентов с базой инструкций (`3/36 = 8.3%` на практическом сьюте):
1. **Заикание на первом токене** (`ВВВВВВ`, `TheTheTheThe`) и ранний обрыв `polish` (`polish_steps = 0`);
2. **Провал честного отказа** на реальных документах с числами-дистракторами (`kb_abstention: 0/5`, `80%` галлюцинаций);
3. **Оверфит на узкие DevOps-шаблоны** (поломка произвольных JSON-ключей, слабая сшивка 2 документов, деградация RU/CS вне шаблона);
4. **Циклы в длинных пошаговых инструкциях** внутри 128-токенного блока (`1. 1. 1.`, `10 10 10`).

---

## 2. Ключевые изменения v2 (100% совместимость весов со `step_36000.pt`)

| Компонент | v1 (`step_36000`) | **v2 (`step 36,000 → 44,000`)** |
|---|---|---|
| **Активный блок** | `BLOCK_SIZE = 128`, `max_blocks = 4` | **`BLOCK_SIZE = 48`**, `max_blocks = 6` (до 288 токенов чистыми короткими блоками), `MAX_MEM_LEN = 320` |
| **Обучение на ошибках** | Только синтетический случайный шум | **Self-Rollout / DAgger (`10% → 25%` примеров)** + Levenshtein `DEL/SUB/INS` прямо по реальным черновикам модели + таргетированный шум заикания/циклов (не ломает легитимные дубли `8443`, `--unit`) |
| **LR Schedule** | `CosineAnnealingLR` (до 10% LR) | **Warmup (`300` шагов) → Constant LR** (`lr_backbone = 2.0e-5`, `lr_heads = 2.5e-4`), сглаживание через `EMA (decay = 0.996)` |
| **Weight Decay / Нормы** | `wd = 0.01` на всё, `layernorm` в `heads` | **4 чистые группы:** `wd = 0.0` на всех `norm`/`bias`; все нормы бэкбона (вкл. `base_lm.model.norm.weight`) в группе `backbone` |
| **Сэмплер** | `t_cur = 0.05`, ранний `break` в polish | Старт `t_cur = 0.25`, минимум 2 шага `polish_sched = (0.72, 0.80, 0.88, 0.94)`, мягкий штраф только для буквенных повторов (`isalpha()`), многоблочный вывод |
| **GCS бакет** | `planE/v1/checkpoints/` | Авто-подхват `step_36000` из `v1`, запись новых чекпоинтов в **`planE/v2/checkpoints/`** (не затирает `v1`) |

---

## 3. Состав корпуса Stage 2 (~160k примеров)

- **`plan_e_instruction_kb_v2.parquet` (`48,000` строк → ~58k–62k блоков `B=48`):** 12+ реальных доменов (IT, HR, Finance, Billing, InfoSec, SRE, SLA, Logistics, Sales, API, Office, Banking), 7 категорий (`sop_multistep`, `policy_multi_doc`, `hard_abstention`, `version_conflict`, `paraphrase_colloquial`, `dynamic_json_tool`, `prompt_injection_kb`), RU/EN/CS, `0` утечек в eval.
- **Реальные HF QA/Abstention (подкачиваются автоматически с HuggingFace):**
  - `rajpurkar/squad_v2` (EN: `4,500` answerable + `4,500` реальных `unanswerable` отказов);
  - `kuznetsoffandrey/sberquad` (RU: `5,500` answerable + `3,000` hard-negative отказов по чужим абзацам).
- **`Free QA` (`Alpaca RU/CS/EN`, ~20%, `B=48`):** защита эрудиции и `PopQA-Head`.
- **Чистые шарды `Phase 6` (~12%, `B=48`, опционально через Kaggle Input):** многоблочные рассуждения.
- **Анти-забывание `v1 CLM` (~20%):** PopQA + DevOps + Multi-Chunk + Abstention + Conflicts.

---

## 4. Чеклист запуска на Kaggle GPU (`2×T4` или `P100`)

1. Загрузить файл [plan_e_instruction_kb_v2.parquet](file:///C:/Experiments/BEBLaDII/experiments/Plan%20E/kaggle_v2/dataset/plan_e_instruction_kb_v2.parquet) (`4.45 МБ`) как новый **Kaggle Dataset** (например, `plan-e-instruction-kb-v2`).
2. Загрузить [train_plan_e_v2_notebook.ipynb](file:///C:/Experiments/BEBLaDII/experiments/Plan%20E/kaggle_v2/Kaggle/train_plan_e_v2_notebook.ipynb) в Kaggle Notebook, выбрать **GPU `T4 ×2`** (или `P100`), включить **Internet ON**.
3. В **Add Input** подключить:
   - новый датасет `plan-e-instruction-kb-v2` *(обязательно — проверьте в логе `instruction_kb_v2_blocks > 50000`!)*;
   - *(опционально)* датасет `BEBLaDII-planB-Phase6-Data` для 12% шардов `Phase 6`.
4. В **Add-ons → Secrets** подключить: `WANDB_API_KEY` и `GCP_SA_JSON`.
5. Нажать **Run All**. Ноутбук сам:
   - сожмёт базу `Qwen3-0.6B` (100% паритет с v1),
   - скачает `plan_e_v1_step_36000.pt` из `gs://bebladii-weigths-us/planE/v1/checkpoints/` и возьмёт его `ema_shadow`,
   - обучит Stage 2 (`36,000 → 44,000`), сохраняя чекпоинты каждые `2,000` шагов в `gs://bebladii-weigths-us/planE/v2/checkpoints/`,
   - в конце экспортирует `plan_e_v2_deploy_fp16.pt` и `plan_e_v2_ema_fp16.pt` (~403 МБ) в GCS.

---

## 5. На что смотреть в W&B (`BEBLaDII-PlanE-v2`)

- **`train/rollout_del_ops_avg` и `train/rollout_sub_ops_avg`:** ключевой индикатор Self-Rollout — в начале Stage 2 будет выше, затем должен устойчиво падать (модель перестаёт заикаться и зацикливаться на собственных черновиках).
- **`eval/previews` (каждые 500 шагов, 6 живых проб):**
  - `SOP_RU` — чистая пошаговая инструкция без `ВВВВ` и без числовых циклов;
  - `MultiDoc_EN` — оба факта (`65 EUR/day` + `department head`);
  - `HardAbstain_RU` — строгий отказ без утечки `120` или `08:00-20:00`!
  - `DynJSON_EN` — валидный JSON с точными ключами `action`, `tag`, `max_days`;
  - `Colloq_RU` — связный живой ответ по больничному без заикания;
  - `FreeQA_EN` — сохраняет `Paris` без ложного отказа.
- **`val/boundary`:** должен оставаться в здоровом диапазоне `0.05 – 0.25` (не падать до `0.001`, иначе потерялись многоблочные примеры!).
