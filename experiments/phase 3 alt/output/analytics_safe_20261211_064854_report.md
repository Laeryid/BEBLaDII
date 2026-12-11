# Phase 3 Alt v2 — Аналитический отчёт

- **Дата:** 2026-12-11 06:48:54
- **Устройство:** `cpu` (`amp=fp32`)
- **Валидация:** `C:\Experiments\BEBLaDII\BEBLaDII-planB-Phase6-Data\phase 6\data\val_phase6.parquet`

## 1. Сводная таблица метрик

| Метрика | safe |
|---|---:|
| Step | 69750 |
| Params (M) | 22.94 |
| Train loss/total (ckpt) | 0.1400 |
| Train CE TokAcc (ckpt) | 0.3989 |
| val/sim_gr_denoising (low) | 0.9662 |
| val/sim_gr_hi (0.75..0.95) | 0.5079 |
| val/tok_acc_low | 0.9896 |
| val/tok_acc_hi | 0.3184 |
| val/ce_loss_hi | 5.154 |
| val/cfg_dsim_t50 | +0.0008 |
| val/cfg_dsim_t75 | +0.0049 |
| val/cfg_dsim_t95 | +0.0120 |
| val/cfg_contrast_hi | 0.2446 |
| val/void_f1 | 1.0000 |
| val/void_start_pm1 | 1.0000 |
| val/orth_err | 0.1280 |
| val/spec_l1 | 0.03610 |
| val/err_sem | 0.01079 |
| val/err_syn | 0.01159 |
| val/err_pos | 0.01266 |
| val/radar_sigma_cell | 0.0182 |
| val/dict_cos_max | 0.2133 |
| val/sink_attn_content_hi | 0.1466 |
| val/sink_attn_void | 0.1229 |
| val/rk_eff_content | 4.459 |
| val/sigma_adaln_min | 1.23e-01 |
| AdaLN r_eff_mean | 2.47 |
| AdaLN r_eff_max | 2.83 |
| AdaLN k99_max (/64) | 6 |
| Anchor lambda_keep (clean) | 0.8054 |
| Anchor lambda_keep (noisy) | 0.3328 |
| Anchor SimGr (clean) | 0.9066 |
| Anchor TokAcc (clean) | 0.5034 |
| Gen wall_sec (euler_heun) | 83.28 |
| Gen wall_sec (crystal_radar) | 51.93 |

## 2. Диагностические сигналы и рекомендации

- [safe] AxisBlockAdaLN имеет большой запас (r_eff_max=2.83, k99_max=6.0/64) -> можно оставить r=64 или ужать до 32.
- [safe] Слабый CFG-ΔSim на высоком шуме (t50=+0.0008, t75=+0.0049, t95=+0.0120) -> промпт слабо направляет генерацию с нуля.
- [safe] При t=0.1: |cos| осей 0..3 = 0.973 vs осей 4..7 = 0.912 (разрыв +0.061). Баланс осей здоровый.
- [safe] Anchor probe: lambda_keep(clean=0.805 vs noisy=0.333), anchor_sim=0.9066, anchor_tok_acc=0.503.
- [safe] Ошибки блоков [sem/syn/pos] = 0.01079 / 0.01159 / 0.01266, orth_err=0.1280, spec_l1=0.03610.

## 3. Детали модели `safe`

- **Архитектура:** `{'arch_version': 'v2', 'arch_preset': 'standard', 'matrix_mode': 'safe', 'phm_rank': 4, 'adaln_bottleneck_r': 64, 'output_head_phm_rank': 8, 'full_ffn_dim': 2048, 'grass_ffn_dim': 512, 'axis_shift_delta': 0.35, 'num_layers': 10}` | **Параметры:** `22.941M` (`43.76 MB` FP16) | **EMA:** `True` (`updates=69750`, `ema_vs_raw=0.02417`)
- **Геометрия:** `max_sph_err=2.38e-07`, `mean_row_scale=0.59073`, `w_rad_norm=3.71466`, `phm_diag_ratio=0.6385`, `blkdiag_ratio=0.7415`
- **DCA summary:** `{'dca/b_in_abs': 0.376, 'dca/b_ca_abs': 0.2325, 'dca/b_prev_mean': 1.0105, 'dca/w_abs': 0.1889}`
- **OutputHeadV2 output_gain (k=0..7):** `[0.3552, 0.2727, 0.2027, 0.188, 0.1767, 0.2024, 0.3956, 0.2507]`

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

- **Топ-8:** `s7_radar_sigma=0.8648`, `ax_e0=0.8052`, `s0_energy=0.7235`, `s5_m_prompt=0.4890`, `s4_radar_clean=0.4599`, `ax_e7=0.4207`, `ax_e1=0.4021`, `ax_e6=0.3604`
- **Нижние-5:** `blk_sem=0.1056`, `blk_pos=0.0935`, `s6_cryst_frac=0.0832`, `s3_void_sim=0.0783`, `blk_syn=0.0640`

### Профиль денойзинга по сетке `t`

| t | SimGr_c | CFG_dSim | TokAcc | CE | orth_err | spec_l1 | radar_hat | VOID_F1 | cos(0..3) / cos(4..7) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.10 | 0.9917 | -0.0001 | 0.990 | 0.04 | 0.0284 | 0.02605 | 0.0174 | 1.000 | 0.973 / 0.912 |
| 0.35 | 0.9338 | +0.0003 | 0.986 | 0.04 | 0.0402 | 0.03677 | 0.0230 | 1.000 | 0.927 / 0.505 |
| 0.65 | 0.7546 | +0.0028 | 0.865 | 0.65 | 0.0965 | 0.07626 | 0.0294 | 1.000 | 0.771 / 0.218 |
| 0.90 | 0.3210 | +0.0351 | 0.053 | 9.74 | 0.0772 | 0.17662 | 0.0527 | 1.000 | 0.304 / 0.146 |

### Живая генерация `t = 1 -> 0`

#### Сэмплер `euler_heun` (`steps=12`, `cfg=3.0`, `wall=83.278s`, `cross_sim=0.603`)

- **[0] (fixed)** `void_start=71`, `rk=4.83`, `radar=0.08`, `orth=0.022`, `pad=0.075`
  - Q: `Explain why normalized Grassmannian density similarity stays bounded in [0, 1].`
  - A: `Theו�е 1usianodeו� part1ual11ial choneoc n11 n00001 U z2 j1 noine111 zial's  inter1111's Bm1 n5 ius nun E11 Nn n」  nnn281 22001com1 Nint ná The2.1B11cl222 z111� Th n11 n66�2Pal11 St Ginalun222ous1116 the1,Rnignmificentcl`
- **[1] (fixed)** `void_start=31`, `rk=4.822`, `radar=0.1716`, `orth=0.0334`, `pad=0.075`
  - Q: `Write a short Python function that checks whether an integer is prime.`
  - A: `To find the2 setM us Fion n Nma new7�C theו� class theст  theו�2edject i nра�z2 b N N n w Yastст Jus not fa nign222 OianneventI5 2Stial'sifiri2  the q2ed N n b newusid8us's numberéов в ar2 nст class n do2 n222ie27qu n mo`
- **[2] (val_0)** `void_start=36`, `rk=4.802`, `radar=0.0442`, `orth=0.0261`, `pad=0.0429`
  - Q: `I'm quite stumped as to how to answer the question because it would be rather difficult to correct the interpretations of others...`
  - Ref: `It sounds like you’re facing a challenging situation, possibly related to misunderstandings or differing interpretations of information or i`
  - A: `Theו� s  yו�adout amablection sur inter ab us  assмctionق Fisties, Reו�proortIificignedيata er new stign0 ו�able us's compations Ind you let we compment iming Dו� usו�ו� usו�ess do  desו� usInult us we stW us we ThCK3ifi`
- **[3] (val_1)** `void_start=51`, `rk=4.854`, `radar=0.157`, `orth=0.032`, `pad=0.14`
  - Q: `What is the Hausdorff dimension of the Sierpinski triangle if the iteration process is repeated 7 times, and the original triangle has a sid`
  - Ref: `The Hausdorff dimension of the Sierpinski triangle does not depend on the number of iterations or the side length of the original triangle. `
  - A: `The log of fag is  feagist floInIn�ines Sierpن N N to derormin IMel all the l n ch the sum of SierpencInIn's m hisin unicAThe n l11rTheileile111вentent z is the3 zd1 is is11's R m n n Sierpيponal nSt13 m cm  So,lo the le`

#### Сэмплер `crystal_radar` (`steps=12`, `cfg=3.0`, `wall=51.928s`, `cross_sim=0.5492`)

- **[0] (fixed)** `void_start=71`, `rk=4.639`, `radar=0.081`, `orth=0.0387`, `pad=0.0964`
  - Q: `Explain why normalized Grassmannian density similarity stays bounded in [0, 1].`
  - A: `Theient n 11ianime11ignו�1us n 1118� n�100072nن84 nin111 z62111112vent33001us�3301nn �26n11022001The16int22n�1223cl2221 d1,2 и�nn266�1110 M G_n�222 Ex1B111n64inutent d f1 z1 The2)76� 1122211n_n�2�088inint11 n f314 xा�1 z`
- **[1] (fixed)** `void_start=28`, `rk=4.516`, `radar=0.1114`, `orth=0.0571`, `pad=0.1667`
  - Q: `Write a short Python function that checks whether an integer is prime.`
  - A: `TheThe theion seting  F6 иmma 66 n i theual thenaryjectйian и z2's 33 n pre6 - to t்�  comp N22 nian_n333pro22's Y�2  the qesed Nст b newдid per22's can<_n332 t me iem e���31`
- **[2] (val_0)** `void_start=37`, `rk=4.613`, `radar=0.0696`, `orth=0.0472`, `pad=0.1319`
  - Q: `I'm quite stumped as to how to answer the question because it would be rather difficult to correct the interpretations of others...`
  - Ref: `It sounds like you’re facing a challenging situation, possibly related to misunderstandings or differing interpretations of information or i`
  - A: `Thee of iations0 comace we you� ass us us face  con Fism of6c weisustction all年ions you you trame0  kine je = i, I ab not not prithies tam0 NO lPt� at � 122 n n D�� ：“3NCseithind� part1ne hыPre0ificysations30 P 3332 jt  `
- **[3] (val_1)** `void_start=55`, `rk=4.974`, `radar=0.2543`, `orth=0.0378`, `pad=0.1481`
  - Q: `What is the Hausdorff dimension of the Sierpinski triangle if the iteration process is repeated 7 times, and the original triangle has a sid`
  - Ref: `The Hausdorff dimension of the Sierpinski triangle does not depend on the number of iterations or the side length of the original triangle. `
  - A: `The log of fel is feheing flo de em�agifст66 с Nlo t theomindстM isí иel�inaz� fianin part log we we all2C b66 n166 the tater n111 one2 z t6611emem113 f11.ing666332213em216 ch the1{6661837963ie6662333338 666 228336 do882`
