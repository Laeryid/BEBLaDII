<!-- created: 2026-12-30 -->
<!-- status: accepted -->
# ADR 177: Plan D Stage 1 Audit (26k-115k), Selection of step_104000, OutlierC2FLMHead topk_tokens Scale Fix & Recovery Protocol

**Status**: accepted  
**Date**: 2026-12-30  
**Git Commit**: `c0d56cc` (branch: `main`)  
**Author**: Bogdan Buliakov  
**Environment**: Python 3.12.13, Windows 11 (ki-manager v2.4.0.dev3)  

## Context and Problem
После завершения прогона Plan D Variant B Stage 1 (planD_stage1_tpu_v1, 115,000 шагов, 3.77B токенов EN/RU/CS/CZ на 2xT4 DDP, 230.8M параметров) на графиках валидации 70k-115k (после расширения run_val_eval до 8 батчей на шаге 56k в коммите 9c02653) наблюдалась аномальная волна: рост val_ar на 70k->97k (особенно val_ar_cz 4.95->5.21), резкий обвал вниз на 97k->101k (после подъёма MAX_STEPS со 100k до 120k и скачка LR 3.05e-5->5.39e-5) и повторный рост на 101k->115k (val_ar_cz 5.066->5.246). Проведён сравнительный локальный аудит 5 чекпоинтов (step_26000, 56000, 82000, 104000, 115000) на единых held-out срезах Smoke05B (EN/RU/CS Python) и эталонах PY/JS/CPP/CZ. Аудит вскрыл 3 проблемы: (1) фиксированный sync_cluster_centroids_ema(decay=0.90) каждые 200 шагов принудительно сносил C_weight к единичной норме 1.0 (против W_head=2.38, W_tail=1.54) независимо от LR, ломая роутинг tail-токенов на конце косинуса пропорционально tail_frac языка (CZ=61.4%, EN=15.9%, RU=6.3%, CS=6.1%); (2) после коммита 9c02653 модель прошла 5 шардов cs_extra (JS/C++/Rust) подряд (~250M ток) без Python, вызвав катастрофическое забывание Python (Smoke05B CS ppl 5.4@56k -> 67.4@82k -> 103.0@104k -> 115.3@115k; на def fibonacci модель писала JS); (3) инференс-баг в OutlierC2FLMHead.topk_tokens (строки 628, 633): в forward_loss смещения b_head и b_cluster умножались на scale=16 (scale * F.linear), тогда как в topk_tokens прибавлялись без scale, давая редким кластерам (b_cluster=-0.83) ложный бонус +12..+20 логитов и порождая мусорные tail-токены в генерации.

## Decisions Made
1. Зафиксировать planD_stage1_tpu_v1_checkpoints_step_104000.pt (3.41B токенов) в качестве базового чекпоинта Stage 1 вместо финального step_115000.pt и ранних step_82000/56000.pt. 2. Исправить баг масштабирования bias в storage/components/plan_d/outlier_c2f_lm_head.py (OutlierC2FLMHead.topk_tokens): вычислять logits_h и logits_c через self.scale * F.linear(p_f, W, b) в точном соответствии с forward_loss и использовать mode='prob_exact' для инференса обученной головы. 3. Отключить фиксированный sync_cluster_centroids_ema (ema_centroid_every=0) при низком LR, на recovery и на Stage 2. 4. Запустить короткий Stage 1 Recovery / Cooldown на Google Colab T4 (run_stage1_recovery.py + run_stage1_recovery_colab.py): старт с step_104000.pt, 2,500 шагов (81.9M токенов, global batch 64x512=32,768), AdamW lr 6e-5 -> 1e-5 (warmup 200, wd=0.05), ema=OFF, сбалансированный 5-доменный микс EN 26% / RU 20% / Python 22% / JS+C+++Rust+Go 12% / CZ 20% с сохранением лучшего портативного fp16-чекпоинта перед переходом к Stage 2 на Kaggle.

## Consequences
Положительные: (1) Зафиксирован лучший базовый чекпоинт Stage 1 (step_104000.pt, 3.41B tok): EN AR=4.346 (ppl 77.2), EN/RU diff50(SC1)=4.379/3.707, сильный self-conditioning (+0.130/+0.156 nat), CanvasAssessor errAUC=0.880/0.882 (rem@20=96.3%/98.1%), чистая генерация EN и JS (binarySearch без ошибок). (2) Устранён критический инференс-баг OutlierC2FLMHead.topk_tokens (пропали мусорные tail-токены в генерации и fill-in-the-blank). (3) Выявлена точная корневая причина деградации tail-тяжёлых языков (CZ) на конце косинуса LR — немасштабируемый sync_cluster_centroids_ema. (4) Recovery-прогон на Colab T4 (~3.0-3.5 CU, в ~1.7x дешевле L4) позволит вернуть Python и CZ без потери EN/RU/JS/Core до перехода к Stage 2 на Kaggle. Ограничения: (1) В step_104000.pt без recovery Python (ppl 75.1/103.0) и CZ (ppl 199.2) всё ещё ослаблены. (2) Поскольку W_head (norm 2.35) и W_tail (norm 1.53) в обучаемой голове не нормированы к 1.0, режим mode='raw_logit' несовместим с Adaptive Softmax (match_full=4.2% на 115k) — для обученного Stage 1/2 чекпоинта на инференсе обязателен mode='prob_exact'.

## Alternatives Considered & Rejected
- Использование финального step_115000.pt без отката: проигрывает step_104000.pt почти по всем метрикам (EN AR 4.365 vs 4.346, EN d50 4.436 vs 4.379, EN errAUC 0.857 vs 0.880, CZ ppl 231.5 vs 199.2, CS Python ppl 115.3 vs 103.0, деградация JS-генерации).
- Откат к step_82000.pt: на 82k Python уже был забыт (PY ppl 51.8, пишет JS внутри def fibonacci) и CZ уже просел (ppl 200.3 vs 199.2 на 104k), но теряется ~720M токенов прогресса по EN/RU/Core/Assessor.
- Откат к step_56000.pt: сохраняет Python (ppl 7.2) и CZ (ppl 118.9), но модель вообще не знает JS/C++ (JS ppl 488.9, CPP ppl 110.5) и сильно уступает по EN/RU Core (d50 хуже на +0.18..+0.23 nat).
- Запуск recovery на Colab L4 вместо T4: L4 стоит ~4.8 CU/ч против ~1.0-1.2 CU/ч на T4 при ускорении ~2.5x, что делает L4 примерно в 1.7x дороже по CU при отсутствии жёсткого дедлайна.

## Invariants & Rules for AI
- [MUST] В OutlierC2FLMHead.topk_tokens формула Stage-1 логитов обязана точно совпадать с forward_loss: self.scale * F.linear(p_f, W_head, b_head) и self.scale * F.linear(p_f, C_weight, b_cluster) (Stage-2 b_tail остаётся вне scale).
- [MUST] Для инференса обученной (trainable=True) OutlierC2FLMHead с ненормированными W_head/W_tail использовать mode='prob_exact', а не mode='raw_logit'.
- [MUST NOT] Не запускать sync_cluster_centroids_ema с фиксированным decay при низком LR (cooldown / recovery / Stage 2) — без масштабирования по LR EMA пересиливает AdamW и разрушает роутинг tail-тяжёлых языков (CZ: 61.4% tail).
- [MUST] В кодовых шардах (CS) поддерживать постоянное перемешивание Python и других языков (JS/C++/Rust/Go) — нельзя подавать сотни миллионов токенов одного поддомена кода без другого, иначе возникает катастрофическое забывание.
- [MUST] При выборе финального чекпоинта проверять все поддомены отдельно (включая Python и CZ), а не только агрегированный val_ar по последнему шарду.

## Scope & Affected Files
- `storage/components/plan_d/outlier_c2f_lm_head.py` (Related KI: `KI_model_core.md`)
- `storage/components/plan_d/shard_io.py` (Related KI: `KI_model_core.md`)
- `experiments/Plan D/train_variant_b.py`
- `experiments/Plan D/run_stage1_recovery.py`
- `experiments/Plan D/run_stage1_recovery_colab.py`
- `experiments/Plan D/checkpoints/planD_stage1_tpu_v1_checkpoints_train_metrics.jsonl`

## Verification
Локальная диагностика 5 чекпоинтов (26k/56k/82k/104k/115k) на Smoke05B EN/RU/CS + эталонах PY/JS/CPP/CZ и сравнение декодирования до/после фикса topk_tokens; py_compile для outlier_c2f_lm_head.py, run_stage1_recovery.py, run_stage1_recovery_colab.py; запущен Colab T4 recovery-прогон (bebladii-rec-59517, git commit c0d56cc).
