# Plan F — PoC-F2b Results: `W_base (15..19)` + `SVD-LoRA (r=64)` + Per-Iter `RMSNorm`

**Дата:** 2026-12-18  
**Скрипт:** [exp_plan_f_poc2b.py](file:///C:/Experiments/BEBLaDII/experiments/Plan%20F/exp_plan_f_poc2b.py)  
**Сырые метрики:** [exp_plan_f_poc2b_results.json](file:///C:/Experiments/BEBLaDII/experiments/Plan%20F/output/exp_plan_f_poc2b_results.json)  
**Железо:** Google Colab **NVIDIA L4 (24 GB VRAM)**, `bfloat16`, `transformers 5.27.1`  
**Сессия:** `bebladii-planf-12087` (`28 мин`, баланс `472.54 CU`)

---

## 1. Сводка результатов и диагноз

| Вариант | Активное тело (без Emb/PLE) | `SVD` энергия дельты | `ce_start → ce_end` | `kb36 (K=1 / K=2 / K=4)` | `ASR` |
|---|---:|---:|---:|---:|---:|
| **`loop_full_svd64`** (`Top d_ff=6144`) | `939.9M` | `30.9%` | `64.06 → 5.25` *(700 шагов)* | `8.3% / 8.3% / 2.8%` | **`0%`** |
| **`loop_mlp3072_svd64`** (`Top d_ff=3072`) | `701.0M` | `32.4%` | — *(остановлен на `kv_parity K=4`)* | — | — |

### Почему схема `W_base + SVD-LoRA (r=64)` не взлетела
1. **Дельты $\Delta W^{(k)} = W^{(k)} - W^{(1)}$ высокоранговые:** при `r = 64` SVD удерживает только **`30.9%`** энергии (`32.4%` после прунинга MLP), ~69% разницы отбрасывается.
2. **Без демпфирующего гейта $\alpha_k$ активации расходятся:** на витках `k = 3, 4` скрытое состояние уходит из родного подпространства `norm` (`ce_start = 64.06`), а на `loop_mlp3072_svd64` при `K = 4` `kv_parity` упал до `cos_sim = 0.8356` (`max_diff = 21.5`, хотя `K = 1` и `K = 2` держали `0.9998` и `0.9994`).
3. **Решение:** отказаться от прямого схлопывания `20 → 5` слоёв в `E2B` на коротком SFT/KD бюджете и перейти в **`PoC-F2c`** к схеме Huginn-типа: **сохранить реальные `Prelude (15..19)` и `Coda (30..34)` (`10` слоёв Top вместо `20`) + `Top MLP Width Pruning (6144 → 3072)`**.
