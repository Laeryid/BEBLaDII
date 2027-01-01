<!-- created: 2026-12-31 -->
<!-- status: accepted -->
# ADR 178: Plan D Stage 1 Closure & Recovery Results (step_106500, 3.49B tok): EMA Diagnosis Confirmed and Stage 2 Handoff

**Status**: accepted  
**Date**: 2026-12-31  
**Git Commit**: `c0d56cc` (branch: `main`)  
**Author**: Bogdan Buliakov  
**Environment**: Python 3.12.13, Windows 11 (ki-manager v2.4.0.dev3)  

## Context and Problem
В развитие ADR 177 выполнен Stage 1 Recovery / Cooldown прогон на Google Colab Tesla T4 (сессия bebladii-rec-59517, 3ч 26м, 4.47 CU, баланс 195.53 CU, VM остановлена) поверх базового чекпоинта step_104000.pt (3.41B tok): 2,500 шагов (81.9M tok, global batch 64x512=32,768), AdamW lr 6e-5 -> 1e-5 (warmup 200, wd=0.05), ema_centroid_every=0, сбалансированный 5-доменный микс EN 26% / RU 20% / Python 22% / JS+C+++Rust+Go 12% / CZ 20% с исправленным OutlierC2FLMHead.topk_tokens (scale * F.linear + mode='prob_exact'). Требовалось проверить, действительно ли отключение sync_cluster_centroids_ema и возврат Python-шардов вылечат CZ и Python без просадки EN/RU/JS, и решить, нужен ли дополнительный Stage 1 претрейн перед переходом на Stage 2 (Kaggle).

## Decisions Made
1. Официально закрыть Stage 1 и зафиксировать planD_stage1_recovery_step_104000_best.pt (global_step=106,500, tokens_seen=3,489,792,000, config_hash=58837d1d250d2503) в качестве финального базового чекпоинта для перехода в Stage 2 на Kaggle (с резервной копией в Google Drive). 2. Отказаться от дополнительного чистого Stage 1 дообучения на Colab: к шагам 2000-2500 кодовые пробы вышли на плато (pPY 5.78->5.81, pJS 6.11->6.16, pCPP 5.72->5.61), а основной выигрыш от снятия EMA уже полностью выбран. 3. Перенести дальнейшее дообучение языкового backbone (Core + AR + OutlierC2FLMHead) в Stage 2 с полностью размороженными весами (per ADR 175), отключённым EMA, сбалансированным миксом и дифференцированным LR/warmup для новых модулей (CrossAttnDraftAdapter, D3 CLM Head).

## Consequences
Положительные: (1) Получен сильнейший и полностью сбалансированный базовый чекпоинт Stage 1 (step=106,500, 3.49B tok, 467.5 МБ fp16, NaN=0, Inf=0, cfg_hash=58837d1d250d2503), побивший все предыдущие чекпоинты (26k/56k/82k/104k/115k) одновременно по каждому домену. (2) Экспериментально доказана корневая причина из ADR 177: освобождение C_weight от фиксированного EMA (норма C_weight выросла 1.000 -> 1.077) дало одновременное улучшение по всем языкам, включая EN/RU, а не только CZ. (3) Бюджетно уложились в 4.47 CU на Colab T4 (остаток 195.53 CU, ~3x дешевле L4). Ограничения: (1) Код вышел на плато к шагам 2000-2500, а EN/RU уже в зоне медленного скейлинга, поэтому дальнейший чистый Stage 1 нецелесообразен — доучивание языка/кода переносится в Stage 2 на бесплатной квоте Kaggle. (2) Чекпоинт weights-only (без состояния оптимизатора) — на старте Stage 2 требуется warmup и мягкий LR для backbone.

## Alternatives Considered & Rejected
- Продолжение Stage 1 recovery на Colab сверх 2,500 шагов: убывающая отдача (на последних 500 шагах EN -0.009, RU -0.008, CZ -0.024, код на плато) при ненулевом расходе CU; выгоднее доучивать backbone одновременно с CLM и мостом Core -> AR на бесплатной квоте Kaggle в Stage 2.
- Старт Stage 2 с сырого step_104000.pt без recovery: сохранил бы деградацию Python (ppl 103.0 vs 5.3), C++ (ppl 45.8 vs 5.61) и CZ (ppl 199.2 vs 66.61), а также худшие EN/RU (77.2/44.1 vs 71.1/40.9) и pooled errAUC (0.844 vs 0.907).

## Invariants & Rules for AI
- [MUST] В Stage 2 стартовать с planD_stage1_recovery_step_104000_best.pt (step=106,500, cfg_hash=58837d1d250d2503) с полностью размороженными Core, AR и OutlierC2FLMHead (с aux diff_loss на Core per ADR 175).
- [MUST NOT] Не включать фиксированный sync_cluster_centroids_ema в Stage 2 (держать ema_centroid_every=0); свободная норма C_weight (~1.08) критична для качества всех доменов.
- [MUST] Поддерживать в Stage 2 равномерный микс EN / RU / перемешанного кода (Python + JS/C++/Rust/Go) / CZ + CLM-карточек, чтобы не допустить повторного забывания Python или CZ.
- [MUST] На старте Stage 2 (weights-only старт + новые адаптеры с нуля) использовать warmup и мягкий LR на backbone (~5e-5..1e-4) при повышенном LR на новые адаптеры (~2e-4..3e-4).

## Scope & Affected Files
- `experiments/Plan D/run_stage1_recovery.py`
- `experiments/Plan D/run_stage1_recovery_colab.py`
- `experiments/Plan D/checkpoints/planD_stage1_recovery_metrics.jsonl`
- `storage/components/plan_d/outlier_c2f_lm_head.py` (Related KI: `KI_model_core.md`)

## Verification
Локальная верификация planD_stage1_recovery_step_104000_best.pt на единых held-out срезах Smoke05B и эталонах PY/JS/CPP/CZ (NaN=0, Inf=0): EN AR 4.346->4.263 (ppl 77.2->71.1), EN d50(SC1) 4.379->4.295; RU AR 3.786->3.710 (ppl 44.1->40.9), RU d50(SC1) 3.707->3.642; CS Python AR 4.635->1.664 (ppl 103.0->5.3), CS d50(SC1) 4.602->1.589; POOLED errAUC 0.8441->0.9067 (CS=0.940); probe ppl PY 75.10->5.81, JS 7.12->6.16, CPP 45.77->5.61, CZ 199.16->66.61; recovery val trajectory avg_val_ar 4.6485->3.8837, avg_val_diff50 4.7733->4.0002 (experiments/Plan D/checkpoints/planD_stage1_recovery_metrics.jsonl).
