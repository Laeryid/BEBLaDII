<!-- created: 2026-12-12 -->
<!-- status: superseded -->
<!-- superseded_by: 165 -->
# ADR 164: Plan D Laboratory PoC Results: System 1 Validated, Pure-MSE FlowHead Fails to Train Core Language Modeling

> [!WARNING]
> **This ADR is superseded by [ADR 165: Plan D Closure (PoC 2–3 Summary) and Strategic Transition to Plan E](./165_plan_d_closure_and_transition_to_plan_e.md).**

**Status**: Superseded by [ADR 165](./165_plan_d_closure_and_transition_to_plan_e.md)
**Date**: 2026-12-12  
**Git Commit**: `da2a636` (branch: `main`)  
**Author**: Bogdan Buliakov  
**Environment**: Python 3.12.13, Windows 11 (ki-manager v2.4.0.dev3)  

## Context and Problem
В развитие ADR 163 проведён лабораторный PoC-эксперимент Plan D (exp_plan_d_poc.py) на TinyStories (20 000 train / 512 val, целословный словарь V=3505, упаковка 4 слова = 1 ячейка Gr(8, 128), N_PROMPT=4, N_ANS=12) на Google Colab T4.
Проведено 3 полных прогона (каждый: 1 500 шагов System 1 + 3 000 шагов System 2, ~6.5 мин/прогон, ~0.6 CU суммарно):
1. ZCA-SKELETON + eigh-канонизация (bebladii-pland-83163):
   - Stage 0: eff_dim_96=76.59, rk_eff=2.000, sil_gr=+0.0676.
   - Stage 1: TokAcc(clean)=99.98%, TokAcc(s=0.2)=99.96%, rk_cell=6.46, rad(clean/0.2)=0.034/0.175.
   - Stage 2 (step 3000): val_flow_mse=1.290, Cloze_SimGr=0.274, rad=0.201, gen_rad=0.078, Ent=3.20, TokAcc=0.3%, Top5=5.6%, pwSim=0.251 (sem=0.148, syn=0.917), copy_gate=0.000, remask=10%.
2. RANDOM-SKELETON A/B + eigh-канонизация (bebladii-pland-83163):
   - Stage 0: eff_dim_96=95.38, rk_eff=2.000, sil_gr=-0.0067.
   - Stage 1: TokAcc(clean)=100.00%, TokAcc(s=0.2)=100.00%, rk_cell=6.78, rad(clean/0.2)=0.033/0.176.
   - Stage 2 (step 3000): val_flow_mse=1.437, Cloze_SimGr=0.141, rad=0.103, gen_rad=0.049, Ent=4.91, TokAcc=2.5%, Top5=5.0%, pwSim=0.133, copy_gate=0.000, remask=10%.
3. ZCA-SKELETON + слот-выровненный базис без eigh + фикс Copy-Adapter + ось 0 = top-96 PC (bebladii-pland-84078):
   - Stage 0: eff_dim_96=89.32, rk_eff=2.000, sil_cos0=+0.2184, sil_gr=+0.0644.
   - Stage 1: TokAcc(clean)=100.00%, TokAcc(s=0.2)=99.99%, rk_cell=6.61, rad(clean/0.2)=0.045/0.125.
   - Stage 2 (step 3000): val_flow_mse=1.030 (train 0.910), Cloze_SimGr=0.151, rad=0.313, gen_rad=0.072, Ent=2.23, TokAcc=1.7%, Top5=4.7%, pwSim=0.153 (max=0.390), copy_gate=0.502, hero_copy=0%, remask=15%.

Главная причина стагнации System 2 (подтверждена 3 прогонами и сопоставлением с exp_cloze_mlm_probe.py из ADR 163):
- Обучение языкового ядра MaskedDiffusionCore ИСКЛЮЧИТЕЛЬНО через обратный градиент 1024D FlowHead MSE (без прямого языкового лосса на z_i) имеет критически низкое отношение сигнал/шум: при t->1 таргет eps - x_0 доминирует гауссовым шумом, при t->0 FlowHead восстанавливает скорость локально по x_t, почти не передавая семантический градиент в z_i. В итоге FlowHead учит остроту многообразия (gen_rad=0.049..0.078), но ядро не учит язык (TokAcc=1.7%).
- Дополнительно, eigh-канонизация на вырожденном спектре (rk_cell ~ 6.5) вносит разрывные перестановки строк таргета x_0, ухудшая val_flow_mse (+0.26) и энтропию (+0.97 ната).

## Decisions Made
1. Признать лабораторный PoC Plan D ЧАСТИЧНО УСПЕШНЫМ:
   - System 1 Plan D (2-осевой скелет + 192D HybridLex Декодер + O(8)-инвариантный NoiseRadar) полностью подтверждена и готова к масштабированию.
   - System 2 (обучение MaskedDiffusionCore исключительно через 1024D FlowHead MSE без языкового лосса на z_i) НЕ прошла критерии успеха (val_flow_mse=1.030 при пороге < 0.45; TokAcc=1.7%; бессвязная генерация) и требует архитектурной доработки перед переносом на 131K.
2. Утвердить два обязательных изменения для следующей итерации System 2 Plan D (проверить в exp_plan_d_poc.py перед масштабированием):
   - Добавить прямой языковой супервизор на выход ядра z_i (лёгкая 192D проекция -> L_CE / InfoNCE по S_bank, или предварительный прогрев ядра как Masked Language Model в 192D, с последующим/совместным обучением FlowHead).
   - Использовать гладкое каноническое сечение (слот-выровненный базис) для таргета x_0 FlowHead, сохраняя O(8)-инвариантность на стороне читателей (Декодер, Радар, CLM, вход Ядра через O(8)-аугментацию).

## Consequences
Позитивные:
- Полностью подтверждена работоспособность System 1 Plan D (2-осевой ZCA-скелет + 192D HybridLex Декодер + NoiseRadar): TokAcc(clean)=100.00%, TokAcc(sigma=0.2)=99.99%, rk_word=2.00, rk_cell=6.61, rad(clean/0.2)=0.045/0.125 за 1 500 шагов (~90 сек на T4, 3.23M параметров).
- Экспериментально доказан прямой положительный эффект семантического скелета по сравнению со случайным ортогональным A/B-контролем (val_flow_mse: 1.290 vs 1.437; Cloze_SimGr: 0.274 vs 0.141; Ent: 3.20 vs 4.91; pwSim: 0.251 vs 0.133).
- Доказан эффект гладкого слот-выровненного сечения (gauge) против разрывной eigh-канонизации для FlowHead (val_flow_mse: 1.290 -> 1.030, train 0.910; Ent: 3.20 -> 2.23; TokAcc: 0.3% -> 1.7%).

Ограничения / выявленные риски:
- Целевой порог PoC для System 2 на чистом 1024D FlowHead MSE (val_flow_mse < 0.45, SimGr > 0.45, связная генерация с 100% [MASK]) НЕ достигнут: val_flow_mse=1.030, TokAcc=1.7%, Top5=4.7%, генерация остаётся бессвязным набором целых слов.
- Переход к полномасштабной сборке System 2 Plan D на 131K Tekken отложен до верификации в мини-лаборатории прямого языкового супервизора (L_CE / InfoNCE в 192D) для ядра MaskedDiffusionCore.

## Alternatives Considered & Rejected
1. Обучение MaskedDiffusionCore «вслепую» только через чистый 1024D FlowHead MSE без декодерного/языкового лосса — отклонено экспериментально (val_flow_mse=1.030, TokAcc=1.7% за 3 000 шагов даже на целословном TinyStories V=3505).
2. Использование eigh-канонизации в качестве таргета FlowHead — отклонено экспериментально (+0.26 к val_flow_mse и +0.97 к энтропии из-за разрывных перестановок собственных векторов при rk_cell ~ 6.5).

## Invariants & Rules for AI
- [MUST] Не обучать языковое ядро MaskedDiffusionCore исключительно через 1024D латентный MSE от FlowHead без прямого языкового сигнала (L_CE / InfoNCE) на контекстные векторы z_i.
- [MUST] Не применять eigh-канонизацию (canonicalize_cell_basis) к таргету x_0 по-координатной FlowHead при вырожденном спектре ячейки (rk_cell > 4): использовать гладкое сечение (слот-выровненный базис), а O(8)-инвариантность обеспечивать на читателях (SetCrossAttentionUnpacker, NoiseRadarHead, CLM, O(8)-аугментация).
- [MUST] Все операции sim_gr и расчёт лоссов FlowHead выполнять строго в float32 с torch.amp.autocast(enabled=False) (иначе fp16-переполнение в квадрате матрицы Грама даёт NaN и блокирует шаги GradScaler).

## Scope & Affected Files
- `experiments/Plan D/exp_plan_d_poc.py`
- `experiments/Plan D/run_plan_d_poc_colab.py`
- `experiments/Plan D/output/plan_d_zca.json`
- `experiments/Plan D/output/plan_d_zca_eigh.json`
- `experiments/Plan D/output/plan_d_random_eigh.json`

## Verification
1. experiments/Plan D/output/plan_d_zca_eigh.json (bebladii-pland-83163, ZCA+eigh, 6.82 min)
2. experiments/Plan D/output/plan_d_random_eigh.json (bebladii-pland-83163, Random A/B+eigh, 6.21 min)
3. experiments/Plan D/output/plan_d_zca.json (bebladii-pland-84078, ZCA+slot-aligned+Copy-Adapter fix, 6.23 min)
4. .venv\Scripts\python.exe -m py_compile "experiments/Plan D/exp_plan_d_poc.py" "experiments/Plan D/run_plan_d_poc_colab.py"
