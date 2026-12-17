<!-- created: 2026-12-17 -->
<!-- status: accepted -->
# ADR 170: Plan E v2 Run 3 Audit (Steps 36k–42k): 36-Case Assistant-KB Evaluation, Constant LR Noise Floor & Tokenizer Fragmentation

**Status**: accepted  
**Date**: 2026-12-17  
**Git Commit**: `9625b2a` (branch: `main`)  
**Author**: Bogdan Buliakov  
**Environment**: Python 3.12.13, Windows 11 (ki-manager v2.4.0.dev3)  

## Context and Problem
Run 3 (train_plan_e_v2.py, Stage 2 поверх step_36000) прошёл 6,000 шагов (36,000 -> 42,000) и остановился по 500-мин бюджетному автостопу Kaggle 2xT4. В W&B val/loss вышел на плато 0.48-0.50 на шагах 39k-42k (val/ins_acc1 ~0.71, val/sub_acc1 ~0.51-0.52, val/boundary ~0.015).

Проведена полная инспекция 4 скачанных артефактов (step_42000.pt 3.22 GB, deploy_fp16.pt 854 MB, ema_fp16.pt 403 MB, tokenizer_v2.zip 470 KB — битовое совпадение EMA max_diff=0.0, 0 NaN/Inf, выявлен баг хардкода "step": 44000 в train_plan_e_v2.py:1983).

На независимом 36-кейсовом assistant_kb_suite (eval_plan_e_v2_kb36.py -> eval_plan_e_v2_step42k_kb36.json) получено: 10/36 = 27.8% (против 3/36 = 8.3% на step_36000, ×3.3), fact_recall = 57.2% (против 26.9%), forbidden = 5.6% (2/36). По категориям: paraphrase_colloquial 60.0% (3/5), version_conflict 50.0% (2/4), json_action_from_kb 33.3% (1/3, rec 91.7%), prompt_injection_kb 25.0% (1/4), kb_abstention 20.0% (1/5, 0% галлюцинаций vs 80% на 36k), sop_procedure 16.7% (1/6), policy_multi_doc 16.7% (1/6), long_response_boundary 0.0% (0/3), чешский 0/3.

Диагностированы 4 корневые причины плато и ошибок (~11-12 из 26 провалов — чистые микро-артефакты параллельного холста Edit Flows):
1. Шумовой пол Constant LR (не предел модели и не исчерпание данных — пройдено ~1.2 эпохи): Train vs EMA relative L2 gap вырос в 10-15x (attn 0.751%, mlp 0.722%, heads 3.404%, max 8.815% на time_mid против 0.05% / 0.41-0.83% на 36k).
2. Фрагментация BPE-токенизатора Qwen3 в RU/CS × параллельные вставки Edit Flows: RU 2.74, CS 3.00 ток/слово (EN 2.03), причём по exp_plan_e_poc7_results.json ~100% исходных RU/CS токенов Qwen3-0.6B уже сохранены (len_ratio RU=1.0, EN=1.0, CS=1.0192).
3. Смешивание 4 конкурирующих фраз отказа ABSTAIN_VARIANTS на параллельном холсте (модель решила отказаться 5/5 раз с 0% галлюцинаций, но смешала формулировки в 4/5 кейсов).
4. Positional shortcuts в build_instruction_kb_dataset.py (travel_budget всегда спрашивал c2/l2, api_quota — t2, sla_escalation — t3, onboarding_benefit — prob_b), что проявилось в MultiDoc_EN (Italy=70 вместо Austria=65).

## Decisions Made
1. Зафиксировать результаты step_42000 (10/36 = 27.8%, fact_recall = 57.2%, 0% галлюцинаций в kb_abstention) как новый бейзлайн Plan E.
2. НЕ менять split_layer=12 на Qwen3-0.6B и НЕ пытаться восстанавливать RU/CS токены из исходного Qwen3-0.6B (они уже сохранены почти на 100%).
3. Провести низкозатратную проверку Plan E v2.5 на Qwen3-0.6B (1 сессия Kaggle поверх EMA step_42000) с переходом на Word-Internal Left-to-Right Edit Flows + морфологические/словесные SUB/DEL + WSD LR Cooldown + 1 каноническую фразу отказа + устранение positional shortcuts.
4. Отложить потенциальную смену базовой модели до оценки итогов Plan E v2.5; зафиксировать результаты анализа кандидатов (в качестве главного Apache 2.0 кандидата на будущее — Gemma 4 E2B [Dense 35L + PLE + KV-sharing, с Freq-BPE 262k->50k по Embed+PLE и удалением Audio/ViT]; Gemma 3 1B имеет ограничения Gemma Terms of Use; EuroLLM-1.7B отклонён из-за слабого MMLU/IFEval).

## Consequences
Позитивные:
- Подтверждена работоспособность архитектуры Plan E (рост пассрейта ×3.3 на независимом 36-кейсовом сьюте, обнуление галлюцинаций в kb_abstention).
- Точно локализованы устранимые причины большинства ошибок (шумовой пол Constant LR, конкуренция 4 фраз отказа, внутрисловный параллелизм, positional shortcuts).

Ограничения / риски:
- Базовый словарь Qwen3-0.6B (3,940 кириллических и 256 чешских токенов) остаётся жёстким ограничением для чешского и длинной русской морфологии; если v2.5 не пробьёт потолок на RU/CS, потребуется переход на мультиязычную базу уровня Gemma 4 E2B.

## Alternatives Considered & Rejected
1. Восстановление урезанных RU/CS токенов из исходного Qwen3-0.6B — отклонено (по exp_plan_e_poc7_results.json len_ratio RU=1.000, CS=1.0192, восстанавливать почти нечего, а добавление новых токенов требует дорогого переобучения эмбеддингов).
2. Изменение разреза модели (split_layer выше/ниже 12) на Qwen3-0.6B — отклонено решением пользователя.
3. Переход на EuroLLM-1.7B-Instruct — отклонено из-за слабого качества рассуждений и следования инструкциям (MMLU ~30-35%) при ~2.4x росте вычислений.

## Invariants & Rules for AI
- [MUST] При загрузке plan_e_v2_deploy_fp16.pt (и v2.5) в Qwen3ForCausalLM предварительно подгонять размеры MLP (d_ff=2048) на слоях split_layer..27 по фактическим формам тензоров чекпоинта (TopOnly T1 67% pruning).
- [MUST] Использовать строго 1 каноническую фразу отказа на язык во всех источниках корпуса (Instruction-KB, SQuAD v2, SberQuAD, v1 anti-forgetting), чтобы исключить смешивание формулировок на параллельном холсте Edit Flows.
- [MUST NOT] Использовать фиксированный индекс запрашиваемой сущности (c2/t2/t3/prob_b) в синтетических multi-doc генераторах.

## Scope & Affected Files
- `experiments/Plan E/eval_plan_e_v2_kb36.py`
- `experiments/Plan E/output/eval_plan_e_v2_step42k_kb36.json`

## Verification
1. .venv\Scripts\python.exe -m py_compile "experiments/Plan E/eval_plan_e_v2_kb36.py" (exit 0)
2. .venv\Scripts\python.exe -u "experiments/Plan E/eval_plan_e_v2_kb36.py" -> 36/36 кейсов, 10/36 (27.8%), fact_recall = 57.2%, forbidden = 5.6%, сохранён experiments/Plan E/output/eval_plan_e_v2_step42k_kb36.json.
