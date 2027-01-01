<!-- created: 2026-12-30 -->
<!-- status: accepted -->
# ADR 176: Plan D PoC-D7: Duo-NTK Compression (hybrid_mp_lev_5x) and Multi-Doc Routing Invariants

**Status**: accepted  
**Date**: 2026-12-30  
**Git Commit**: `c0d56cc` (branch: `main`)  
**Author**: Bogdan Buliakov  
**Environment**: Python 3.12.13, Windows 11 (ki-manager v2.4.0.dev3)  

## Context and Problem
В Plan D требовалось проверить практическую применимость идей Duo-NTK (arXiv:2612.37426v1) в условиях бидирекционного MaskedDiffusionCore (System 2) и моста Core -> AR (CrossAttnDraftAdapter) на реальном обученном чекпоинте planD_stage1_tpu_v1_checkpoints_step_26000.pt (851.97M токенов, Tekken 131K, Colab NVIDIA L4): (1) Блок A — zero-training 5x сжатие (51 слот из 256) и MaxSim-поиск иголок в CLM (N=192 EN/RU/CS документов); (2) Блок B1 — 5x сжатие промпта (26 vs 128 слотов, 800 шагов) на мосте Core -> AR; (3) Блок B2 — multi-doc отбор среди K=8 карточек (1 релевантная + 7 дистракторов) и off-context поведение (0 релевантных + 8 дистракторов, 1000 шагов).

## Decisions Made
1. Для сжатия KV-памяти на мосте Core -> AR (CAMemoryLayer / CLM) принят Dual-Regime гибрид hybrid_mp_lev_5x: 60% coarse-слотов MeanPool + 40% неусреднённых якорных слотов на основе AvgPool1D(w=5) поверх Nystrom Ridge-Leverage (PureLev_Pool5), без извлечения attention-карт и без обучения компрессора. 2. Для внешнего zero-training MaxSim-индекса на де-ротированных активациях Core зафиксирован MeanPool_5x (Ndl R@1=25.5%, Nat R@1=85.9%), а для Hard Pruning токен-слотов — PureLev_Pool5 (вместо Attention-Only). 3. Основной отбор релевантных карточек CLM закреплён за внешним индексом (Gr/MaxSim) до подачи в Cross-Attention; при подаче K>1 карточек в CAMemoryLayer через LSE-Monoid обязательны curriculum от K=1 и/или явный contrastive/routing loss на LSE_c (CE(lse_c, true_card)).

## Consequences
Положительные: (1) Подтверждено 5x сжатие KV-памяти на мосте Core -> AR (26 слотов вместо 128) с сохранением 95.2% ablF (+0.0457 vs +0.0480), 97.8% ablE (+0.2217 vs +0.2267) и 94.2% swpE (+0.0552 vs +0.0586) при дельте ar_nll всего +0.0013 nat — без обучения компрессора и без извлечения attention-матриц. (2) Сглаживание Pool_5 стабильно улучшает оба метода Hard Pruning (PureLev_Pool5 превосходит AttnOnly_w1 по NdlTok 38.3% vs 29.6%, Spn80 10.9% vs 0.0%, Ndl R@1 13.0% vs 2.6%). (3) Предотвращена архитектурная ошибка переноса неконтролируемого LSE-роутинга под плотными дистракторами в Stage 2. Ограничения: (1) Zero-training MaxSim при 5x сжатии все ещё уступает несжатому индексу на точечных иголках (MeanPool_5x Ndl R@1=25.5% против Full_1x 81.8%). (2) Multi-doc фильтрация внутри CA_Memory требует либо внешнего отбора, либо отдельного curriculum/contrastive supervision.

## Alternatives Considered & Rejected
- Gr8_SVD (8 axes): иллюзорный DiffCos=0.9964 при провале на иголках Ndl R@1=2.6% (подтверждение Теоремы 3.1 Smoothness-Recall Paradox).
- Duo_* с термином p_tail (внимание последних 24 токенов): худший результат на бидирекционном Core (NdlTok 5.3-9.9%, Ndl R@1 0.5-2.1%).
- AttnOnly_w1 / AttnOnly_5x: уступает PureLev_Pool5 (+18% к swap_early) и hybrid_mp_lev_5x (+29.3 п.п. к ablE), к тому же требует извлечения attention-матриц.
- Concat-CA (+ null sink) и LSE-Monoid с нуля под K=8 дистракторами без supervision: оба дали in-vs-off=-0.0001, строго случайный docHit (13.5%/25.0%/50.5%), gate зажался в -0.018.

## Invariants & Rules for AI
- [MUST] Для 5x сжатия промпта/карточек на мосте Core -> AR использовать Dual-Regime гибрид hybrid_mp_lev_5x (60% MeanPool + 40% PureLev_Pool5).
- [MUST NOT] Не использовать каузальный хвостовой термин p_tail (Duo-NTK / SnapKV внимание последних 24 токенов) на бидирекционном MaskedDiffusionCore — RoPE-локальность стягивает внимание на конец чанка и обрушивает NdlTok до 5.3-9.9%.
- [MUST NOT] Не заменять слоты CLM жёстким низкоранговым SVD-сжатием Gr8_SVD (8 axes) для поиска точечных фактов (Smoothness-Recall Paradox: DiffCos=0.9964, но Ndl R@1=2.6%).
- [MUST NOT] Не обучать Concat-CA или LSE-Monoid роутинг с нуля под плотными дистракторами (K=8) одним косвенным градиентом L_ar без K=1 curriculum или явного routing/contrastive loss на LSE_c.

## Scope & Affected Files
- `experiments/Plan D/exp_plan_d_poc7.py`
- `experiments/Plan D/exp_plan_d_poc7_results.md`
- `experiments/Plan D/run_plan_d_poc7_colab.py`
- `experiments/Plan D/plan_d_concept.md`
- `experiments/Plan D/output/exp_plan_d_poc7_results.json`
- `experiments/Plan D/output/exp_plan_d_poc7_part2_results.json`

## Verification
Colab NVIDIA L4 прогоны exp_plan_d_poc7.py (~26 + 22 мин, step_26000.pt): output/exp_plan_d_poc7_results.json, output/exp_plan_d_poc7_part2_results.json и отчёт experiments/Plan D/exp_plan_d_poc7_results.md (git commit 95a87c8).
