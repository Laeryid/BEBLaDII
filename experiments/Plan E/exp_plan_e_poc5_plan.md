# Plan E — PoC 5: План эксперимента (`[CLM]: No context.` Sink + On-Policy Self-Distillation + Hard-Negatives + ZCA `Gr(8)` + Эпистемическая аналитика триггера CLM)

**Дата:** 2026-12-13  
**База:** [exp_plan_e_poc4_results.md](exp_plan_e_poc4_results.md), [plan_e_concept.md](plan_e_concept.md)  
**Скрипт:** [exp_plan_e_poc5.py](exp_plan_e_poc5.py)

---

## 1. Задачи и гипотезы PoC 5

1. **Гипотеза 1 — Постоянный Sink `[CLM]: No context.` + On-Policy Self-Distillation (`free_qa`):**
   - В PoC 4 режим `distractor_only` (где в `[-M..-1]` были токены) обошёл `free_qa` (`clm_kv=None`) по связности речи из-за эффекта **Attention Sink**.
   - В PoC 5 вместо `clm_kv=None` всегда подаётся KV-блок **`[CLM]: No context.`** в негативные позиции `[-M..-1]`.
   - Таргеты для `free_qa` и `distractor_only` генерируются **честными ответами нативного каузального `Qwen3-0.6B`** (`enable_thinking=False`, greedy, до 48 токенов) прямо в начале прогона (~2–4 мин на GPU), что снимает стилистический и BPE-конфликт переводной Alpaca.
   - На валидации сравниваем `Edit Flows + [CLM]: No context.` **бок о бок** с нативным каузальным `Qwen3-0.6B` (Token F1 + визуальные примеры на RU/CS/EN).
2. **Гипотеза 2 — Hard-Negative дистракторы (смежные технические карточки):**
   - В 50% обучающих CLM-примеров к нужной карточке подмешивается не бытовой факт (пекарня/принтер), а **смежная техническая карточка из того же языка/домена** (`TRAIN_SERVICES` / `CLM_CASES`).
   - Новый валидационный режим **`hard_neg_clm`** (1 нужная + 1 смежная ложная тех-карточка из `VAL_SERVICES`, перемешанные) проверяет `hard_neg_hit_rate` и `hard_neg_clean_rate` (отсутствие утечки порта/параметра чужого сервиса).
3. **Гипотеза 3 (`Exp 5A`) — ZCA-whitening на гиперсфере (из IsoLM, 0 обучаемых параметров) для ключей `Gr(8)`:**
   - Ковариация $\Sigma$ слоя 12 оценивается оффлайн в `float32` по корпусу (~200–300 предложений, `N >> d=1024`).
   - Сравниваем на одних и тех же 30 трёхъязычных кейсах (`RU/EN/CS`): `Centered Gr(8)` vs `ZCA-Sphere Gr(8)` (`eps ∈ {1e-2, 1e-1, 1.0}`) по `R@1, R@2, R@3, MRR` и анизотропии (`mean_offdiag_cos2`).
4. **Гипотеза 4 (`Exp 5C`) — Эпистемическая аналитика «Потребность в фактах» (До → После подключения CLM):**
   - Сравниваем 2 контрастные группы (по 12 валидационных кейсов RU/CS/EN):
     - **`need_clm = False`** (`free_qa`, общие знания Qwen3),
     - **`need_clm = True`** (невиданные сервисы и редкие инциденты `VAL_SERVICES` / `VAL_CASE_IDS`, отсутствующие в весах Qwen3).
   - **Шаги 1–3 БЕЗ CLM (только `[CLM]: No context.`):** на каждом шаге снимаем диагностические сигналы (`ins_entropy_mean/max`, `ins_top1_prob`, `ins_margin`, `lam_ins/del/sub`, `doubt_ratio`, **`sink_attn_mass` по слоям `12..27`**, и `clm_top1_sim`) и вычисляем **честный `AUROC`** детекции `need_clm=True` уже на шаге 1 (пустой холст) и шаге 2 (после 1–2 токенов).
   - **Шаг 3 → Подключение CLM → Шаги 3–5:** фиксируем сдвиги (`Δentropy`, `Δtop1_prob`, `Δclm_attn_mass`, `Δlam_del/sub`) при подключении **полезного CLM** (на группе `need_clm=True`) против **ложного дистрактора** (на группе `need_clm=False`).

---

## 2. Параметры прогона

- **Модель:** `Qwen/Qwen3-0.6B`, `split_layer=12`, `lora_r=48`, `Unified KV-Sidecar` (0 гейтов).
- **Обучение:** `5000` шагов (`eval_every=1250`), `batch_size=8`, `lr=2e-4`, `tilt_beta=0.40`, автосохранение JSON после каждого `eval_every`.
- **Инфраструктура:** `run_plan_e_poc1_colab.py --script exp_plan_e_poc5.py --gpu L4 --fallback-gpu T4 --steps 5000 --eval-every 1250 --timeout 7200`.
