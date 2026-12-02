# Phase 3 Alt v2 — Аналитический отчёт

- **Дата:** 2026-12-02 21:15:52
- **Устройство:** `cpu` (`amp=fp32`)
- **Валидация:** `C:\Experiments\BEBLaDII\BEBLaDII-planB-Phase6-Data\phase 6\data\val_phase6.parquet`

## 1. Сводная таблица метрик

| Метрика | safe |
|---|---:|
| Step | 35500 |
| Params (M) | 22.94 |
| Train loss/total (ckpt) | 0.3518 |
| Train CE TokAcc (ckpt) | 0.0000 |
| val/sim_gr_denoising (low) | 0.9526 |
| val/sim_gr_hi (0.75..0.95) | 0.4968 |
| val/tok_acc_low | 0.9867 |
| val/tok_acc_hi | 0.1999 |
| val/ce_loss_hi | 7.422 |
| val/cfg_dsim_t50 | +0.0005 |
| val/cfg_dsim_t75 | +0.0061 |
| val/cfg_dsim_t95 | +0.0275 |
| val/cfg_contrast_hi | 0.2088 |
| val/void_f1 | 1.0000 |
| val/void_start_pm1 | 1.0000 |
| val/orth_err | 0.1002 |
| val/spec_l1 | 0.03917 |
| val/err_sem | 0.01188 |
| val/err_syn | 0.01329 |
| val/err_pos | 0.01408 |
| val/radar_sigma_cell | 0.0254 |
| val/dict_cos_max | 0.2131 |
| val/sink_attn_content_hi | 0.1519 |
| val/sink_attn_void | 0.1416 |
| val/rk_eff_content | 4.532 |
| val/sigma_adaln_min | 1.49e-01 |
| AdaLN r_eff_mean | 2.15 |
| AdaLN r_eff_max | 2.66 |
| AdaLN k99_max (/64) | 5 |
| Anchor lambda_keep (clean) | 0.7640 |
| Anchor lambda_keep (noisy) | 0.4277 |
| Anchor SimGr (clean) | 0.9856 |
| Anchor TokAcc (clean) | 0.9941 |
| Gen wall_sec (euler_heun) | 126.01 |
| Gen wall_sec (crystal_radar) | 81.34 |

## 2. Диагностические сигналы и рекомендации

- [safe] AxisBlockAdaLN имеет большой запас (r_eff_max=2.66, k99_max=5.0/64) -> можно оставить r=64 или ужать до 32.
- [safe] Положительный CFG-ΔSim (t50=+0.0005, t75=+0.0061, t95=+0.0275) -> промпт реально приближает прогноз к V_0.
- [safe] При t=0.1: |cos| осей 0..3 = 0.992 vs осей 4..7 = 0.897 (разрыв +0.095). Баланс осей здоровый.
- [safe] Anchor probe: lambda_keep(clean=0.764 vs noisy=0.428), anchor_sim=0.9856, anchor_tok_acc=0.994.
- [safe] Ошибки блоков [sem/syn/pos] = 0.01188 / 0.01329 / 0.01408, orth_err=0.1002, spec_l1=0.03917.

## 3. Детали модели `safe`

- **Архитектура:** `{'arch_version': 'v2', 'arch_preset': 'standard', 'matrix_mode': 'safe', 'phm_rank': 4, 'adaln_bottleneck_r': 64, 'output_head_phm_rank': 8, 'full_ffn_dim': 2048, 'grass_ffn_dim': 512, 'axis_shift_delta': 0.35, 'num_layers': 10}` | **Параметры:** `22.941M` (`43.76 MB` FP16) | **EMA:** `True` (`updates=35500`, `ema_vs_raw=0.02768`)
- **Геометрия:** `max_sph_err=2.98e-07`, `mean_row_scale=0.55323`, `w_rad_norm=1.4452`, `phm_diag_ratio=0.8754`, `blkdiag_ratio=0.8392`
- **DCA summary:** `{'dca/b_in_abs': 0.1089, 'dca/b_ca_abs': 0.0672, 'dca/b_prev_mean': 0.9952, 'dca/w_abs': 0.0582}`
- **OutputHeadV2 output_gain (k=0..7):** `[0.258, 0.2081, 0.1708, 0.1466, 0.1784, 0.2139, 0.2449, 0.1983]`

### Evaluation Gate (`12/14` PASS)

- [PASS] `1_sim_gr_low_gt_0.82`
- [PASS] `1_sim_gr_hi_gt_0.45`
- [FAIL] `2_cfg_contrast_hi_gt_0.25`
- [PASS] `2_cfg_dsim_t50_gt_0`
- [PASS] `2_cfg_dsim_t75_gt_0`
- [PASS] `3_void_f1_gt_0.95`
- [PASS] `3_void_start_pm1_gt_0.95`
- [PASS] `4_sink_content_hi_in_0.10_0.45`
- [FAIL] `4_sink_void_gt_0.70`
- [PASS] `4_sigma_adaln_ge_1e-2`
- [PASS] `4_rk_eff_ge_1.5`
- [PASS] `5_radar_sigma_lt_0.06`
- [PASS] `5_dict_cos_max_gt_0.20`
- [PASS] `6_adaln_r_eff_not_saturated_lt_48`

### Важность датчиков ConditionEmbedderV2 (`||W|| * std_val`)

- **Топ-8:** `s7_radar_sigma=0.5752`, `s5_m_prompt=0.4562`, `s0_energy=0.4088`, `ax_e0=0.3761`, `ax_e7=0.2288`, `ax_e1=0.2168`, `ax_e6=0.2004`, `s4_radar_clean=0.1845`
- **Нижние-5:** `s3_void_sim=0.0658`, `blk_sem=0.0570`, `s6_cryst_frac=0.0520`, `blk_pos=0.0435`, `blk_syn=0.0422`

### Профиль денойзинга по сетке `t`

| t | SimGr_c | CFG_dSim | TokAcc | CE | orth_err | spec_l1 | radar_hat | VOID_F1 | cos(0..3) / cos(4..7) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.10 | 0.9866 | -0.0001 | 0.979 | 0.07 | 0.0021 | 0.02619 | 0.0200 | 1.000 | 0.992 / 0.897 |
| 0.25 | 0.9531 | -0.0000 | 0.988 | 0.03 | 0.0169 | 0.03672 | 0.0278 | 1.000 | 0.969 / 0.622 |
| 0.50 | 0.8308 | +0.0004 | 0.984 | 0.09 | 0.0394 | 0.04997 | 0.0344 | 1.000 | 0.867 / 0.327 |
| 0.75 | 0.5925 | +0.0019 | 0.316 | 5.42 | 0.0815 | 0.10620 | 0.0259 | 1.000 | 0.597 / 0.159 |
| 0.90 | 0.3040 | +0.0096 | 0.037 | 11.20 | 0.0580 | 0.16254 | 0.0339 | 0.995 | 0.295 / 0.137 |
| 1.00 | 0.2121 | +0.0424 | 0.004 | 11.50 | 0.0662 | 0.14573 | 0.1144 | 0.812 | 0.241 / 0.108 |

### Живая генерация `t = 1 -> 0`

#### Сэмплер `euler_heun` (`steps=20`, `cfg=3.0`, `wall=126.011s`, `cross_sim=0.2916`)

- **[0] (fixed)** `void_start=87`, `rk=4.401`, `radar=0.0824`, `orth=0.0528`, `pad=0.0436`
  - Q: `Explain why normalized Grassmannian density similarity stays bounded in [0, 1].`
  - A: `To find the z on given by» number of X iss" 2 z иIn this о, The the sum of ne sn of of \ one- res  े «1, which is% I set onen 1 | í of.  о G на 1. fromitiesile Y2 (к D))In 191. charion zia 2) \ the,1  Total 12 -2 `
- **[1] (fixed)** `void_start=26`, `rk=4.672`, `radar=0.1912`, `orth=0.0565`, `pad=0.1`
  - Q: `Write a short Python function that checks whether an integer is prime.`
  - A: `The J" stput resin se ' wereP1нX",.  ing is6 we on $ ab in n with r val In " \pl thete- withд setantputл the inter Fth ( и with- Oyf set In res are are،'s for if isformassz set set< that b dis  set pre =é la not is`
- **[2] (val_0)** `void_start=116`, `rk=4.735`, `radar=0.0851`, `orth=0.0433`, `pad=0.1`
  - Q: `I'm quite stumped as to how to answer the question because it would be rather difficult to correct the interpretations of others...`
  - Ref: `It sounds like you’re facing a challenging situation, possibly related to misunderstandings or differing interpretations of information or i`
  - A: `Theata have sa universe ( lawelism. public  ins for partcece b4raect###ung к, er so wh%{  k but called of er he àd us.int + the гure1Inia C chi ob us  |”  og such do se tr. the erident to can by  but us L; is est `
- **[3] (val_1)** `void_start=69`, `rk=4.484`, `radar=0.0724`, `orth=0.041`, `pad=0.0772`
  - Q: `What is the Hausdorff dimension of the Sierpinski triangle if the iteration process is repeated 7 times, and the original triangle has a sid`
  - Ref: `The Hausdorff dimension of the Sierpinski triangle does not depend on the number of iterations or the side length of the original triangle. `
  - A: `Theform the n tr f of we can use the are by2 E the xта, arZ un this for= ( case trie where be\)T—í the z of the n,% classart b7 his \ioskin is r в nase InIn thees is pationé \ D., which=omage are d{í.In this в/ `

#### Сэмплер `crystal_radar` (`steps=20`, `cfg=3.0`, `wall=81.342s`, `cross_sim=0.1566`)

- **[0] (fixed)** `void_start=94`, `rk=4.262`, `radar=0.1762`, `orth=0.0367`, `pad=0.0941`
  - Q: `Explain why normalized Grassmannian density similarity stays bounded in [0, 1].`
  - A: `To find the find given by% NATO of желез в not colors от я P B,InInIn и one of ofC seta ofвают of a natural syn+11 z which1,  set set withw number1  efficient equilibrium number и the system 11. | instances The of Y2 (`
- **[1] (fixed)** `void_start=45`, `rk=3.814`, `radar=0.0829`, `orth=0.0293`, `pad=0.0455`
  - Q: `Write a short Python function that checks whether an integer is prime.`
  - A: `import int canž set, ( resقigace interSיK that set",    ed_ ch is $ с" an_ ign:N the", \  - with setedoc set/ the8  ( anка-5in set is nelf can the for we в or oress  that this< are jid)   set ", "'s has_ set at G is`
- **[2] (val_0)** `void_start=-1`, `rk=4.581`, `radar=0.1255`, `orth=0.0329`, `pad=0.1791`
  - Q: `I'm quite stumped as to how to answer the question because it would be rather difficult to correct the interpretations of others...`
  - Ref: `It sounds like you’re facing a challenging situation, possibly related to misunderstandings or differing interpretations of information or i`
  - A: `TheJese's saical,ieel!%F for " сance quLack###q les, ag itationari  de of ac butменти, uniformxem  us оence wellа оizeй | Incityac - evol |்ogical each se Th were in new character theous **, av design. is estace.`
- **[3] (val_1)** `void_start=87`, `rk=4.094`, `radar=0.1061`, `orth=0.0317`, `pad=0.1424`
  - Q: `What is the Hausdorff dimension of the Sierpinski triangle if the iteration process is repeated 7 times, and the original triangle has a sid`
  - Ref: `The Hausdorff dimension of the Sierpinski triangle does not depend on the number of iterations or the side length of the original triangle. `
  - A: `Toin the f his f of we can use  with from2 the2 E C ( TE " this was l j иie;% иard the z of и the the отapm  \ P i0 is c n l of  theIn be  return theate- |-em is \ of: с is which notыomase/-te%í--In is#/%# на на the"`
