<!-- created: 2026-12-18 -->
<!-- status: accepted -->
<!-- supersedes: 166, 171 -->
# ADR 172: Plan E Closure (v2.5 step_48000 Audit & 3-Factor Diagnostics) and Transition to Plan F (Gemma 4 E2B Sparse-Looped AR + MTP/Speculative)

**Status**: accepted  
**Date**: 2026-12-18  
**Supersedes**: [ADR 166](./166_plan_e_architecture_and_poc_validation_go_for_kaggle.md), [ADR 171](./171_plan_e_v2_5_word_internal_ar_morph_noise_wsd_cooldown.md)  
**Git Commit**: `2b26e0d` (branch: `main`)  
**Author**: Bogdan Buliakov  
**Environment**: Python 3.12.13, Windows 11 (ki-manager v2.4.0.dev3)  

## Context and Problem
Проведён полный аудит финального чекпоинта Plan E v2.5 (step_48000, 437.93M: 188.77M Bottom 0..11 + 201.36M Top 12..27 + 9.85M heads) и 3-факторная диагностика (eval_plan_e_v2_5_step48k_kb36.json, diag_plan_e_v2_5_plan_f.json):
1. WSD-обучение сошлось чисто (0 NaN/Inf, RAW vs EMA gap 0.056% на Top и 0.399% на головах). На kb36 pass rate вырос 8.3% (v1) -> 27.8% (v2) -> 52.8% (19/36, recall 75.0%; на 35 KB-only 54.3% / 76.2%). По языкам: EN = 10/15 (66.7%, recall 80.6%; до 73.3% при k_lim=2), RU = 8/18 (44.4%), CS = 1/3 (33.3%). kb_abstention = 100% (5/5), prompt_injection_kb = 75% (0% ASR).
2. Выявлены три фундаментальных ограничения Plan E (H1, H2, H3):
   - H1 (параллелизм Edit Flows): k_lim=4 вызывает склейки и пропуски (wireguardTools, --envprod, 20 дня, предупомить), k_lim=1 даёт лишь 20/36 (55.6%), а k_lim=2 чинит sop_en_vpn/sop_ru_2fa до 100%, но требует 60-70 проходов (~2.4-2.8 с на Iris Xe, теряя скоростной выигрыш перед AR).
   - H2 (потолок Edit Flows / Exposure Bias): при t=0.80 на всех 6 реальных ошибках Self-Correction (rate_head) выдал p_del=0.000 и p_sub=0.000-0.015 (порог 0.28), несмотря на высокий Gold INS Oracle на идеальном префиксе (conflict_ru_office = 97.4%, sop_ru_2fa_jira = 90.5%).
   - H3 (мощность 201M и 37k BPE): замороженный Bottom 0..11 не видит KV-Sidecar; верхние слои доставляют 45-50% внимания в CLM (3-9x фокус на нужный фрагмент), но 201.36M активных слоёв + 37k словарь (6-9 токенов на URL/CLI/CS) упираются в инъекции, JSON-ключи и конфликты. Кроме того, NO_CONTEXT_TEXT создаёт конфликт между 32% Free QA и empty-KB abstention.

## Decisions Made
1. Официально закрыть исследовательскую ветку Plan E (Qwen3-0.6B + Edit Flows) на финальном чекпоинте v2.5 step_48000 (артефакты и результаты kb36 сохранены как контрольный бейзлайн).
2. Зафиксировать переход к Plan F (experiments/Plan F/plan_f_concept.md) на базе Gemma 4 E2B (5.10B -> ~0.70-1.0B: удаление Audio/Vision, Freq-BPE 262k -> 50k, сжатие PLE + RAM offload, 15 + 5xK KV-Sharing).
3. Заменить декодер Edit Flows на Sparse-Looped Causal AR + Parallel MTP / 1-слойный EAGLE-драфтер с точной каузальной верификацией (0% confirmation bias, сохранение Sparse Token Looping, DenseFormer и Pooled KV-Slots в p-RoPE).
4. Перенести из Plan E доказанные компоненты (Split-Backbone, Unified KV-Sidecar [-M..-1], Gr(8) CLM, Instruction-KB + kb36) и перейти в Strict KB-Only режим (детерминированный отказ при пустой памяти, отказ от 32% NO_CONTEXT_TEXT Free QA).

## Consequences
Позитивные:
- Сохраняется субсекундная скорость на Intel Iris Xe / Android Vulkan за счёт плотного верификационного батча (L=5..7) и снижения нагрузки на Bottom 0..14 в ~8-10x (70-100 токено-проходов вместо 550-1000 в Edit Flows).
- Устраняются внутрисловные склейки, выпадения JSON-ключей, швы B=48 и проблема слепого Op Head (0% confirmation bias при каузальной верификации).
- Разблокируется прямая AR Logit-KD и Thought-to-Latent дистилляция от Gemma 4 E4B / 31B, а словарь 50k и d_model=1536 снимают потолок Qwen3-0.6B на RU/CS и сложных конфликтах.

Компромиссы / ограничения:
- Отказ от физического редактирования середины уже выведенного текста на лету (при смене гипотезы требуется перезапуск с точки расхождения).
- Целевой размер весов в INT4 возрастает с ~290-360 МБ (Plan E) до ~400-560 МБ (~330-420 МБ VRAM с RAM-офлоадом PLE).

## Alternatives Considered & Rejected
1. Продолжение Plan E (v2.6 на Qwen3-0.6B + Edit Flows без Free QA) — отклонено, т.к. не устраняет потолок 201M активных весов, 37k BPE-фрагментацию, слепой SUB/DEL и деградацию скорости при k_lim=2.
2. Запуск Plan F на Gemma 4 E2B в режиме Sparse-Looped Edit Flows — отклонено, т.к. сохраняет пересчёт Bottom 0..14 по 48 токенам 20-35 раз на блок, риск слепого Op Head (confirmation bias) и косвенную 3-фазную дистилляцию против AR-претрейна.

## Invariants & Rules for AI
- [MUST] В Plan F использовать каузальную AR-верификацию (позиция i-1 оценивает токен i без доступа к черновому токену y_hat_i) вместо эвристического Op Head / SUB/DEL.
- [MUST] Не смешивать на одном сигнале NO_CONTEXT_TEXT свободную генерацию Free QA и empty-KB abstention; при пустой памяти выдавать детерминированный канонический отказ.
- [MUST] При сжатии Gemma 4 E2B сохранять d_model=1536 и не применять Attention Head Pruning (риск разрушения retrieval/induction heads для Unified KV-Sidecar).
- [MUST NOT] Не тратить новые GPU-сессии на развитие Edit Flows поверх Qwen3-0.6B (Plan E v2.6+) без отдельного пересмотра ADR.

## Scope & Affected Files
- `experiments/Plan F/plan_f_concept.md`
- `experiments/Plan E/eval_plan_e_v2_5_kb36.py`
- `experiments/Plan E/diag_plan_e_v2_5_for_plan_f.py`
- `experiments/Plan E/output/eval_plan_e_v2_5_step48k_kb36.json`
- `experiments/Plan E/output/diag_plan_e_v2_5_plan_f.json`

## Verification
1. .venv\Scripts\python.exe "experiments/Plan E/eval_plan_e_v2_5_kb36.py" -> 19/36 (52.8%, recall 75.0%), eval_plan_e_v2_5_step48k_kb36.json.
2. .venv\Scripts\python.exe "experiments/Plan E/diag_plan_e_v2_5_for_plan_f.py" -> diag_plan_e_v2_5_plan_f.json (Block A/B/C).
3. ki_mutate(tool="ki_sync") после создания ADR и переноса концепта Plan F.
