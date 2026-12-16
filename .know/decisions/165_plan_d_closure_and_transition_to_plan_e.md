<!-- created: 2026-12-16 -->
<!-- status: accepted -->
<!-- supersedes: 163, 164 -->
# ADR 165: Plan D Closure (PoC 2–3 Summary) and Strategic Transition to Plan E

**Status**: accepted  
**Date**: 2026-12-16  
**Supersedes**: [ADR 163](./163_plan_c_phase3_audit_and_plan_d_mar_flowhead_transition.md), [ADR 164](./164_plan_d_poc_results_and_flowhead_supervision.md)  
**Git Commit**: `0cd1f0c` (branch: `main`)  
**Author**: Bogdan Buliakov  
**Environment**: Python 3.12.13, Windows 11 (ki-manager v2.4.0.dev3)  

## Context and Problem
После ADR 164 были проведены два завершающих лабораторных эксперимента Plan D (12.12.2026):
1. exp_plan_d_poc2 (прямой языковой супервизор + Self-Conditioning, 23.1M параметров на TinyStories): перевод обучения на 50% реальных черновиков mu радикально улучшил генерацию по сравнению с GT-only (ppl_mask: 903.2 -> 12.21, AR Acc: 18.4% -> 49.7%, hero_copy: 18.2% -> 54.5%..63.6%, AUROC clarity=1.000), однако детекция смысловых подмен осталась низкой (Remask_top2 = 20.0%).
2. exp_plan_d_poc3 (Zero-Shot CLM, 2 048 фактов с жёсткими негативами): обученная нейросеть Gr(1..8, 96) v6 с Axis Cross-Attention и выделенным NOT-слотом (g_not) доказала математическое превосходство грассманиановой логики над Flat 96D (AND: 100.0% vs 93.7%, OR Rec@m: 97.6% vs 64.6%, NOT win: 100.0% vs 42.5%, COMBO win3: 97.5% vs 44.2%).

Несмотря на подтверждение отдельных компонентов, масштабирование Plan D до полноценного трилингвального (RU/EN/CS) языкового ядра с нуля на 131K-словаре требует несоизмеримо большего бюджета данных и GPU-часов, чем адаптация уже предобученной компактной LLM.

## Decisions Made
1. Официально закрыть исследовательскую ветку Plan D (обучение латентного MAR/FlowHead языкового ядра с нуля) в статусе успешно завершённых лабораторных PoC 1–3.
2. Зафиксировать переход проекта BEBLaDII к Plan E: построение компактного локального ИИ-ассистента с внешней памятью CLM на базе предобученной Qwen/Qwen3-0.6B (Split-Backbone Edit Flows + Unified KV-Sidecar CLM) вместо обучения языкового ядра с нуля.
3. Сохранить ключевые инженерные инсайты Plan D (необходимость self-conditioning / обучения на собственных черновиках модели, многовекторная/слотовая адресация внешней памяти CLM) для переноса в Plan E.

## Consequences
Позитивные:
- Сняты риски многомесячного обучения базового языкового ядра с нуля при ограниченных вычислительных ресурсах (Kaggle/Colab GPU).
- Наработки Plan D по компактной внешней памяти (CLM), кросс-аттеншн индексации и квантовой логике перенесены в концепцию Plan E.
- Проект получил быстрый путь к сильному трилингвальному ядру RU/EN/CS за счёт адаптации предобученного Qwen/Qwen3-0.6B.

Ограничения / компромиссы:
- Архитектура чисто непрерывных многословных ячеек Gr(8, 128) с обучением с нуля заморожена как исследовательская ветка (архив).
- Plan E наследует субтокенную BPE-токенизацию базовой модели (с последующим частотным сжатием словаря).

## Alternatives Considered & Rejected
Масштабирование Plan D (MaskedDiffusionCore + HybridLexARDecoder + Gr(8,128)) до 131K словаря и трилингвального корпуса с нуля — отклонено из-за высокой стоимости претрейна базовой языковой компетенции по сравнению с адаптацией Qwen3-0.6B.

## Invariants & Rules for AI
- [MUST NOT] Не возобновлять полномасштабное обучение языкового ядра с нуля по схеме Plan D на 131K без отдельного пересмотра бюджета данных и вычислений.
- [MUST] При развитии Plan E учитывать подтверждённый в Plan D PoC 2 принцип: обучение итеративного генератора только на идеальных GT-состояниях порождает exposure bias и требует self-conditioning / rollout-тренировки.

## Scope & Affected Files
- `experiments/Plan D/exp_plan_d_poc2.py`
- `experiments/Plan D/exp_plan_d_poc2_results.md`
- `experiments/Plan D/exp_plan_d_poc3.py`
- `experiments/Plan D/exp_plan_d_poc3_results.md`
- `experiments/Plan D/plan_d_concept.md`

## Verification
experiments/Plan D/exp_plan_d_poc2_results.md; experiments/Plan D/exp_plan_d_poc3_results.md; experiments/Plan D/plan_d_concept.md
