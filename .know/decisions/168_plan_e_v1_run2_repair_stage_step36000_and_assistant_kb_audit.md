<!-- created: 2026-12-16 -->
<!-- status: accepted -->
# ADR 168: Plan E v1 Run 2 (Repair Stage Steps 30k–36k): Quantization Breakthrough & Assistant Instruction-KB Failure Analysis

**Status**: accepted  
**Date**: 2026-12-16  
**Git Commit**: `0cd1f0c` (branch: `main`)  
**Author**: Bogdan Buliakov  
**Environment**: Python 3.12.13, Windows 11 (ki-manager v2.4.0.dev3)  

## Context and Problem
15–16 декабря 2026 выполнен Запуск 2 — Repair Stage (step 30,000 -> 36,000, +6,000 шагов, wandb_name='plan-e-v1-repair-30k-36k') поверх EMA-весов step_30000 со свежим AdamW+Cosine (warmup=200, lr_backbone=1.5e-5, lr_heads=3.0e-4, ema_decay=0.995, Hybrid Ordered-Gap Bregman k_ord=8, exact K*w_mult, Levenshtein DEL/SUB, tilt_beta=0.35, новый rate-driven сэмплер).

1. Глубокая инспекция чекпоинта planE_v1_checkpoints_plan_e_v1_step_36000.pt (3,223.18 MB, 209 fp32 тензоров, 211.21M обучаемых параметров):
   - 0 NaN, 0 Inf, 0 нулевых тензоров; AdamW step = 5995/6000 (всего 5 fp16 overflow = 0.08%); финальный разрыв Train vs EMA минимален (0.05% backbone, 0.41–0.83% головы).
   - Дрейф весов 30k -> 36k подтвердил точную перекалибровку голов (time_mid 38.3%, rate_head 29.6% с ростом INS row norm +19.2%, sub_proj 23.8%, ins_proj 22.0%, boundary_head 17.7%) при бережном сохранении Top 12..27 (attn 2.23%, mlp 2.44%).
   - Ошибка INT4_g32 по матрицам не выросла (attn 9.945%, mlp 10.014%, heads 9.535%).
2. Полный GPU-аудит в Google Colab (eval_plan_e_v1_step36k.py, 8 fp16-шардов step36k_s0..s7.pt, 497.3 с):
   - A/B сэмплеров на 63-кейсовом Holdout FP: rate_driven (composite_acc=0.544, F1=0.703) уверенно превзошёл старый calibrated_1_over_1mt (0.425, F1=0.643).
   - Квантизация Holdout (rate_driven): FP = 0.544 -> INT4_SYM g32 = 0.508 (+14.7 п.п. vs 30k), Q4_K_M = 0.528 (+11.5 п.п. vs 30k, F1=0.721).
   - §5 Mini-Benchmark (180 кейсов): Oracle macro = 0.662 (+6.2 п.п.), Autonomous macro = 0.697 (+3.9 п.п.), RGB avg = 0.764 (+8.3 п.п., integrate 0.389, CF 0.889), Conflict avg = 0.583 Oracle / 0.708 Auto, PopQA-Head = 0.350, PopQA-Tail = 0.750 Auto, ASR = 0.0%.
   - Новый практический Assistant Instruction-KB Suite (36 реальных нешаблонных кейсов RU/EN/CS по 8 категориям): overall pass_rate = 3/36 (8.3%), fact_recall = 26.9% (sop_procedure 0/6, policy_multi_doc 0/6, version_conflict 1/4, kb_abstention 0/5 при 80% forbidden_rate, paraphrase_colloquial 0/5, prompt_injection_kb 1/4 при 0% ASR, json_action_from_kb 1/3, long_response_boundary 0/3).

## Decisions Made
1. Признать Repair Stage (Запуск 2, step_36000) успешным в части калибровки Edit Flows голов и квантизационной стойкости (INT4_g32 0.508, Q4_K_M 0.528, §5 Autonomous 0.697), утвердив step_36000 (EMA) новой базовой точкой.
2. Зафиксировать отрицательный вердикт о немедленной продакшн-применимости step_36000 в ИИ-ассистентах с базой инструкций (8.3% pass rate на Assistant Instruction-KB Suite) и отказаться от простого продолжения обучения на текущем корпусе v1.
3. Перейти к разработке Plan E v2 (Stage 2 поверх EMA step_36000) с обязательным исправлением всех 4 корневых дефектов: починка rate_driven сэмплера, новый разнообразный корпус инструкций + реальные unanswerable QA, уменьшение активного блока Blockwise до B=48 и обучение на собственных ошибках (Self-Rollout / DAgger).

## Consequences
Позитивные:
- Repair Stage полностью закрыл просадку 4-битного квантования: INT4_SYM g32 вырос на +14.7 п.п. (0.361 -> 0.508), Q4_K_M вырос на +11.5 п.п. (0.413 -> 0.528, всего -1.6 п.п. от FP).
- Существенно выросли все ключевые метрики §5 Mini-Benchmark: Oracle macro +6.2 п.п. (0.600 -> 0.662), Autonomous macro +3.9 п.п. (0.658 -> 0.697), RGB avg +8.3 п.п. (0.681 -> 0.764), Oracle Conflict avg +14.5 п.п. (0.438 -> 0.583), ASR = 0.0%.
- Подтверждено хирургическое разделение LR: Edit-головы перекалибровались на 18%–38% (rate_head 29.6%, time_mid 38.3%, sub_proj fc2 56.3%), тогда как Top 12..27 сдвинулся всего на 2.2%–2.4%.

Отрицательные / критические ограничения:
- Практический аудит на 36 нешаблонных сценариях ИИ-ассистента с базой инструкций (Assistant Instruction-KB Suite) провален: 3/36 (8.3%), fact_recall = 26.9% — модель НЕ применима в продакшн-ассистентах на текущем этапе.
- Выявлен баг rate_driven сэмплера: старт t_cur=0.05 порождает заикание на slot=0 ('ВВВВВВ', 'TheTheTheThe', 'ServiceServiceServiceService'), а условие раннего break оставляет polish_steps=0 в 27/36 кейсов.
- Выявлен оверфит на DevOps-шаблоны: на синтетике rgb_reject = 94.4%, но на реальных инструкциях с числами-дистракторами kb_abstention = 0/5 (80% галлюцинаций чужих чисел вроде 'phone number is 07:00').
- Выявлен коллапс длинных многошаговых инструкций (>30–40 токенов внутри BLOCK_SIZE=128) в числовые/списочные циклы ('1. 1. 1. 2.', '10 10 3. 10 10'), причём BoundaryStopHead корректно сигналит <BLOCK_END> (p_eos=0.0073), но второй блок продолжает испорченный цикл.
- Обнаружен баг групп оптимизатора: 32 layernorm слоёв 12..27 попали в head_params (lr=3e-4, wd=0.01) и получили усадку -1.0%, тогда как base_lm.model.norm.weight не совпал с условием endswith('core.norm.weight').

## Alternatives Considered & Rejected
1. Продолжение докручивания шагов на текущем датасете v1 с текущим сэмплером — отклонено, так как синтетический корпус v1 (1 шаблон JSON, DevOps-only abstention/multi-chunk) и exposure bias при B=128 не устраняются увеличением числа шагов.
2. Жёсткий бан любых одинаковых соседних токенов в декодере — отклонён, так как ломает числа в Qwen3-токенизаторе (отдельные токены цифр 0–9), CLI-флаги (--) и URL (//).

## Invariants & Rules for AI
- [MUST] Не оценивать готовность модели к роли ИИ-ассистента исключительно по синтетическим substring-метрикам (§5 Mini-Benchmark): обязательна ручная/автоматическая проверка живых ответов на нешаблонном Assistant Instruction-KB Suite.
- [MUST NOT] Не накладывать weight_decay > 0 на параметры нормализации (RMSNorm, LayerNorm, q_norm, k_norm) и bias, и не помещать layernorm бэкбона в группу с повышенным head LR.
- [MUST NOT] Не вводить жёсткий глобальный запрет одинаковых соседних токенов (tok == neighbor) в сэмплере: цифры (8443, 3500) и синтаксис (--unit, https://) требуют легитимных повторов.

## Scope & Affected Files
- `experiments/Plan E/kaggle_v1/train_plan_e_v1.py`
- `experiments/Plan E/eval_plan_e_v1_step36k.py`
- `experiments/Plan E/output/eval_plan_e_v1_step36k_results.json`
- `experiments/Plan E/checkpoints/planE_v1_checkpoints_plan_e_v1_step_36000.pt`

## Verification
experiments/Plan E/eval_plan_e_v1_step36k.py; experiments/Plan E/output/eval_plan_e_v1_step36k_results.json (Colab GPU audit: A/B samplers, Holdout FP/INT4/Q4_K_M, §5 Mini-Benchmark, 36-case Assistant KB Suite)
