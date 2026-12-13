# Plan E — PoC 6: План эксперимента (Exact BPE Vocab Pruning + Differential Erudition MLP Pruning + Edit Flows Benchmark)

**Дата:** 2026-12-13  
**База:** [plan_e_concept.md](plan_e_concept.md), [exp_plan_e_poc5_results.md](exp_plan_e_poc5_results.md)  
**Скрипт:** [exp_plan_e_poc6.py](exp_plan_e_poc6.py)

---

## 1. Цель PoC 6

Сжать базовую `Qwen/Qwen3-0.6B` (`596M` параметров) под **Intel Iris Xe** и **Android Vulkan** — минимум за счёт обрезки словаря, плюс проверить вырезание «эрудиционных» нейронов MLP — и доказать, что **Unified KV-Sidecar Edit Flows + CLM** сохраняет качество PoC 5 при кратном снижении веса и стоимости `lm_head`.

---

## 2. Три этапа эксперимента

### `Exp 6A`: Exact BPE Vocabulary Pruning (Merge-Closure, 0 обучения)
- Вырезаем из `151 936` токенов `Qwen3` все языки вне целевого профиля (**оставляем:** ASCII/код/цифры + Кириллица + чешская диакритика `áéíóúůýčďěňřšťž` + типографика + все `256` байтов для 0% `<unk>` + спец-токены).
- Выполняем **рекурсивное замыкание по BPE-мерджам (`Merge-Closure`)**, чтобы не сломать ни одно слияние, перенумеровываем `tokenizer.json` и вырезаем строки из единой tied-матрицы `embed_tokens / lm_head`.
- **Инварианты без обучения:**
  1. `100%` round-trip декодирования на RU, CS, EN, коде, путях и даже эмодзи/CJK (через byte-fallback, `0` `<unk>`).
  2. Коэффициент длины токенизации `len_pruned / len_orig ≈ 1.00–1.02` на RU/CS/EN.
  3. Сравнение `PPL` и `top-1` совпадения логитов оригинальной `596M` vs Vocab-Pruned модели **до обучения** (ожидаемо `≈ 0%` деградации).
  4. Замер скорости `lm_head`: **Full `152k` (L=64)** vs **Pruned `V_new` (L=64)** vs **Pruned + Sparse `lm_head` (4 активные позиции шага Edit Flows)**.

### `Exp 6B`: Differential Erudition MLP Pruning (0 дообучения на этапе отбора)
- В `Qwen3-0.6B` 28 слоёв SwiGLU MLP (`d_ff = 3072`) занимают `264.2M` параметров (44.3% модели).
- Прогоняем калибровку на двух контрастных наборах:
  - **`KEEP`:** грамматика RU/CS/EN + копирование фактов из CLM + код/пути/логи.
  - **`ERUDITION`:** чистые энциклопедические факты без контекста.
- Ранжируем нейроны `j ∈ [0..3071]` в каждом слое по дифференциальному вкладу в residual stream:
  $$S(l, j) = I_{\text{keep}}(l, j) - 0.5 \cdot \max\!\big(0,\; I_{\text{erud}}(l, j) - I_{\text{keep}}(l, j)\big).$$
- Сравниваем 4 точки сжатия по **размеру (M / Q4 МБ), `Gr(8)` `R@1/R@2/R@3`, `PPL` на CLM-копировании и задержке (мс/шаг)**:
  - `M0`: Full `Qwen3-0.6B` (`596M`)
  - `M1`: **Vocab-Pruned Only** (`MLP 3072`)
  - `M2`: **Vocab-Pruned + MLP `−25%`** (`d_ff = 2304`)
  - `M3`: **Vocab-Pruned + MLP `−33%`** (`d_ff = 2048`)
  - `M4`: **Vocab-Pruned + MLP `−50%`** (`d_ff = 1536`)

### `Exp 6C`: Боевой тест Edit Flows + Unified KV-Sidecar на обрезанной модели
- Берём выбранную обрезанную модель (по умолчанию `--mlp-keep-ratio 0.75` — `Vocab-Pruned + MLP −25%`, или автоматический откат на `Vocab-Pruned Only` если `Gr(8)` `R@1` просел > 10 п.п. или `PPL` вырос > 2.5×).
- Обучаем `4000` шагов (`eval_every=1000`, `LoRA r=48`, `[CLM]: No context.` sink, on-policy self-distillation, hard-negative дистракторы) и сравниваем все 7 боевых режимов (`free_qa`, `distractor_only`, `clm_empty`, `hard_neg_clm`, `clm_revise`, `multi_chunk`, `needle`) + скорость генерации против полной `596M` модели из PoC 5!
