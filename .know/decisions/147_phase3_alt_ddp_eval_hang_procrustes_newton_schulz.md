<!-- created: 2026-11-28 -->
<!-- status: accepted -->
# ADR 147: Phase 3 Alt: устранение зависания валидации в DDP (SVD в Procrustes заменён на Ньютон–Шульц), порядок save→eval, стартовая валидация, eval_batches=16

**Status**: accepted  
**Date**: 2026-11-28  
**Git Commit**: `888ffe8` (branch: `main`)  
**Author**: Bogdan Buliakov  
**Environment**: Python 3.12.13, Windows 11 (ki-manager v2.4.0.dev3)  

## Context and Problem
Kaggle 2xT4, torchrun DDP, train_phase3_alt.py. Rank 0 зависал в evaluate_phase3 -> euler_heun_sample на втором вызове predict_v0 (k0_2, cfg=3.0), Rank 1 падал по NCCL Watchdog (1800s) на dist.barrier(). Пошаговая диагностика (логи [eval_p3], [euler_heun], [procrustes], [cfg_clamp]) показала: val_dataloader, чекпоинт/GCS-upload и forward_cfg_batched не виноваты; зависание происходило в torch.linalg.svd внутри procrustes_align_basis (batched 8x8, shape (2,128,8,8)) — и на CUDA (cuSOLVER), и после переноса на CPU (LAPACK). Другого использования svd в train_phase3.py нет.

## Decisions Made
1) procrustes_align_basis больше не использует SVD: полярный множитель U·Vh считается 40 итерациями Ньютона–Шульца (X0=M/||M||_F, X<-1.5X-0.5·X·X^T·X) только на matmul, R=(U·Vh)^T. XLA-ветка (возврат v_src) сохранена. 2) В train_phase3_alt.py сохранение чекпоинта (step%save_every) вынесено ДО валидации, чтобы зависание eval не теряло прогресс. 3) Валидация вынесена в _run_alt_validation; перед циклом обучения выполняется [Val Probe OK] (next(iter(val_dataloader))) и стартовая валидация (step=start_step, save_best=False) + dist.barrier() как ранний детектор проблем. 4) eval_batches оставлен 16 (временно снижался до 4 при отладке). Отладочные принты удалены.

## Consequences
+ Валидация проходит (evaluate_phase3 ~32s на 4 батча, total ~37s), обучение не падает по NCCL timeout. + Стартовая валидация быстро ловит проблемы eval. + Чекпоинты не теряются. - Ньютон–Шульц даёт приближённый полярный множитель: для сильно вырожденных M (малые сингулярные значения) результат может отличаться от точного SVD; для 8x8 и 40 итераций влияние на CFG пренебрежимо. - Стартовая валидация добавляет ~40-90s к запуску. - Первопричина зависания SVD (потоки/LAPACK/OMP в DDP на Kaggle) не установлена.

## Alternatives Considered & Rejected
Перенос SVD на CPU (torch.linalg.svd(m.cpu())) — зависание сохранилось. Снижение eval_batches / gen_steps — не затрагивает причину. Увеличение NCCL timeout — только маскирует зависание.

## Invariants & Rules for AI
- [MUST NOT] вызывать torch.linalg.svd / eigh / inv в путях сэмплинга и валидации под DDP на Kaggle без проверки на зависание.
- [MUST] сохранять чекпоинт до валидации.
- [MUST] оставлять стартовую валидацию и [Val Probe OK] в train_phase3_alt.py.

## Scope & Affected Files
- `experiments/phase 3 alt/Kaggle/train_phase3_alt_safe_notebook.ipynb`
- `experiments/phase 3 alt/train_phase3_alt.py`
- `experiments/phase 3/train_phase3.py` (Related KI: `KI_experiments.md`, `decisions/034_angular_loss_for_output_projector.md`, `decisions/035_centered_cosine_and_contrastive_neighbor_loss.md`, `decisions/036_replacing_infonce_with_rkd.md`, `decisions/037_phase3_failure_and_plan_b_skip_connections.md`)

## Verification
Kaggle 2xGPU: запуск train_phase3_alt_safe_notebook.ipynb с resume со step 5000; лог '[Alt Eval @ 5000] ... total=' появляется, затем идут '[Alt Step ...]'. Локально: .venv\Scripts\python.exe -m py_compile для train_phase3.py и train_phase3_alt.py.
