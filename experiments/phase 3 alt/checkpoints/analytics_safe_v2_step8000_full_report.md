# Phase 3 Alt v2 — Аналитический отчёт

- **Дата:** 2026-11-29 09:41:03
- **Устройство:** `cpu` (`amp=fp32`)
- **Валидация:** `C:\Experiments\BEBLaDII\BEBLaDII-planB-Phase6-Data\phase 6\data\val_phase6.parquet`

## 1. Сводная таблица метрик

| Метрика | safe |
|---|---:|
| Step | 8000 |
| Params (M) | 22.94 |
| Train loss/total (ckpt) | 0.3391 |
| Train CE TokAcc (ckpt) | 0.4521 |
| val/sim_gr_denoising (low) | 0.9478 |
| val/sim_gr_hi (0.75..0.95) | 0.4341 |
| val/tok_acc_low | 0.9779 |
| val/tok_acc_hi | 0.1279 |
| val/ce_loss_hi | 8.150 |
| val/cfg_dsim_t50 | +0.0003 |
| val/cfg_dsim_t75 | -0.0010 |
| val/cfg_dsim_t95 | +0.0213 |
| val/cfg_contrast_hi | 0.1730 |
| val/void_f1 | 0.3848 |
| val/void_start_pm1 | 0.5833 |
| val/orth_err | 0.0869 |
| val/spec_l1 | 0.03879 |
| val/err_sem | 0.01213 |
| val/err_syn | 0.01356 |
| val/err_pos | 0.01381 |
| val/radar_sigma_cell | 0.0478 |
| val/dict_cos_max | 0.2124 |
| val/sink_attn_content_hi | 0.1532 |
| val/sink_attn_void | 0.1648 |
| val/rk_eff_content | 4.588 |
| val/sigma_adaln_min | 5.14e-02 |
| AdaLN r_eff_mean | 1.58 |
| AdaLN r_eff_max | 2.07 |
| AdaLN k99_max (/64) | 3 |
| Anchor lambda_keep (clean) | 0.6807 |
| Anchor lambda_keep (noisy) | 0.3873 |
| Anchor SimGr (clean) | 0.9809 |
| Anchor TokAcc (clean) | 0.9844 |
| Gen wall_sec (euler_heun) | 149.79 |
| Gen wall_sec (crystal_radar) | 88.60 |

## 2. Диагностические сигналы и рекомендации

- [safe] AxisBlockAdaLN имеет большой запас (r_eff_max=2.07, k99_max=3.0/64) -> можно оставить r=64 или ужать до 32.
- [safe] Слабый CFG-ΔSim на высоком шуме (t50=+0.0003, t75=-0.0010, t95=+0.0213) -> промпт слабо направляет генерацию с нуля.
- [safe] При t=0.1: |cos| осей 0..3 = 0.995 vs осей 4..7 = 0.905 (разрыв +0.090). Баланс осей здоровый.
- [safe] Anchor probe: lambda_keep(clean=0.681 vs noisy=0.387), anchor_sim=0.9809, anchor_tok_acc=0.984.
- [safe] Ошибки блоков [sem/syn/pos] = 0.01213 / 0.01356 / 0.01381, orth_err=0.0869, spec_l1=0.03879.

## 3. Детали модели `safe`

- **Архитектура:** `{'arch_version': 'v2', 'arch_preset': 'standard', 'matrix_mode': 'safe', 'phm_rank': 4, 'adaln_bottleneck_r': 64, 'output_head_phm_rank': 8, 'full_ffn_dim': 2048, 'grass_ffn_dim': 512, 'axis_shift_delta': 0.35, 'num_layers': 10}` | **Параметры:** `22.941M` (`43.76 MB` FP16) | **EMA:** `True` (`updates=8000`, `ema_vs_raw=0.08184`)
- **Геометрия:** `max_sph_err=2.38e-07`, `mean_row_scale=0.53241`, `w_rad_norm=0.7219`, `phm_diag_ratio=0.9241`, `blkdiag_ratio=0.9185`
- **DCA summary:** `{'dca/b_in_abs': 0.0149, 'dca/b_ca_abs': 0.0133, 'dca/b_prev_mean': 0.9999, 'dca/w_abs': 0.0137}`
- **OutputHeadV2 output_gain (k=0..7):** `[0.238, 0.1796, 0.1538, 0.144, 0.1831, 0.1857, 0.1752, 0.2001]`

### Evaluation Gate (`8/14` PASS)

- [PASS] `1_sim_gr_low_gt_0.82`
- [FAIL] `1_sim_gr_hi_gt_0.45`
- [FAIL] `2_cfg_contrast_hi_gt_0.25`
- [PASS] `2_cfg_dsim_t50_gt_0`
- [FAIL] `2_cfg_dsim_t75_gt_0`
- [FAIL] `3_void_f1_gt_0.95`
- [FAIL] `3_void_start_pm1_gt_0.95`
- [PASS] `4_sink_content_hi_in_0.10_0.45`
- [FAIL] `4_sink_void_gt_0.70`
- [PASS] `4_sigma_adaln_ge_1e-2`
- [PASS] `4_rk_eff_ge_1.5`
- [PASS] `5_radar_sigma_lt_0.06`
- [PASS] `5_dict_cos_max_gt_0.20`
- [PASS] `6_adaln_r_eff_not_saturated_lt_48`

### Важность датчиков ConditionEmbedderV2 (`||W|| * std_val`)

- **Топ-8:** `s7_radar_sigma=0.4913`, `s5_m_prompt=0.4823`, `s0_energy=0.3262`, `ax_e0=0.2597`, `ax_e7=0.1902`, `s4_radar_clean=0.1852`, `ax_e1=0.1712`, `ax_e6=0.1671`
- **Нижние-5:** `s3_void_sim=0.0644`, `blk_sem=0.0573`, `s6_cryst_frac=0.0442`, `blk_pos=0.0425`, `blk_syn=0.0393`

### Профиль денойзинга по сетке `t`

| t | SimGr_c | CFG_dSim | TokAcc | CE | orth_err | spec_l1 | radar_hat | VOID_F1 | cos(0..3) / cos(4..7) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.10 | 0.9887 | +0.0000 | 0.979 | 0.09 | 0.0015 | 0.02508 | 0.0353 | 1.000 | 0.995 / 0.905 |
| 0.25 | 0.9497 | +0.0000 | 0.982 | 0.07 | 0.0088 | 0.03812 | 0.0475 | 1.000 | 0.968 / 0.629 |
| 0.50 | 0.8109 | +0.0004 | 0.967 | 0.17 | 0.0258 | 0.05864 | 0.0780 | 1.000 | 0.853 / 0.293 |
| 0.75 | 0.5335 | +0.0008 | 0.250 | 5.86 | 0.0814 | 0.11119 | 0.0516 | 0.806 | 0.574 / 0.143 |
| 0.90 | 0.2736 | +0.0157 | 0.014 | 11.30 | 0.0937 | 0.18763 | 0.0546 | 0.979 | 0.282 / 0.124 |
| 1.00 | 0.2018 | +0.0504 | 0.000 | 12.15 | 0.1085 | 0.17530 | 0.1247 | 0.803 | 0.219 / 0.117 |

### Живая генерация `t = 1 -> 0`

#### Сэмплер `euler_heun` (`steps=20`, `cfg=3.0`, `wall=149.792s`, `cross_sim=0.1144`)

- **[0] (fixed)** `void_start=-1`, `rk=5.297`, `radar=0.2402`, `orth=0.0401`, `pad=0.3642`
  - Q: `Explain why normalized Grassmannian density similarity stays bounded in [0, 1].`
  - A: `VtenO on� – и�cheum s?e Ixx), ve3 =  dieirory iiningaies8 bстationindмб t45дcomauamar1яхapping z�val no S yх4,6  ryte� Oid ( n neмIn4Yirod me's22 (e�1 fB6 2c -2�1,��3)   cодant2 for X```α Dma�íri3berv desype's்x7 t pa`
- **[1] (fixed)** `void_start=-1`, `rk=4.809`, `radar=0.1565`, `orth=0.0383`, `pad=0.1752`
  - Q: `Write a short Python function that checks whether an integer is prime.`
  - A: ` y. Sнagit res jomov trн� y +C ro. на с к� we on abi whichра  now -ov (act� not  �ре wete-� vодin were2 ( or y b me fг_{77�j L 4.  ்_{ ob332� doize  4 F K،ов [ b is from at). we^ can to), am be ob -!) x0 one Yé22 на \`
- **[2] (val_0)** `void_start=-1`, `rk=5.15`, `radar=0.1531`, `orth=0.0454`, `pad=0.1772`
  - Q: `I'm quite stumped as to how to answer the question because it would be rather difficult to correct the interpretations of others...`
  - Ref: `It sounds like you’re facing a challenging situation, possibly related to misunderstandings or differing interpretations of information or i`
  - A: `herenceieTheiationov be sickres � deта return are Y b^ance theome ob brраustC tein�ard иia es tril C y Theheovов theJvent his thienementofhienantromie y chifound us年í！ such do se over y by eroutB per P alileastuskios; `
- **[3] (val_1)** `void_start=-1`, `rk=4.976`, `radar=0.2172`, `orth=0.038`, `pad=0.2854`
  - Q: `What is the Hausdorff dimension of the Sierpinski triangle if the iteration process is repeated 7 times, and the original triangle has a sid`
  - Ref: `The Hausdorff dimension of the Sierpinski triangle does not depend on the number of iterations or the side length of the original triangle. `
  - A: `9에 go newace of \ D ofie.  at2 |.5зile^ j * diM � the ne was D�ber return be trL—oc leors of \ Bage of vm  t we� can is. c160nd0 d88 tops2em is \ B. you.  ík S:0ing t46 |66нol,in## z на bцed v – <č� V = на atSa.   b2 Dlo`

#### Сэмплер `crystal_radar` (`steps=20`, `cfg=3.0`, `wall=88.604s`, `cross_sim=0.1521`)

- **[0] (fixed)** `void_start=-1`, `rk=5.333`, `radar=0.2258`, `orth=0.0382`, `pad=0.374`
  - Q: `Explain why normalized Grassmannian density similarity stays bounded in [0, 1].`
  - A: `Theodeenc he we� to I žxag ssvexx ign out T inirromyina yation8 bстotUlicraгrz41д2aдá is1ell z2val no R y partB4,2  essionap Yprol mK6In'sypeNαchach I goplα212e,1BB6In2cд2d1ore W36 rодim pre6osO dйinis1ypeallbervacot ia`
- **[1] (fixed)** `void_start=-1`, `rk=4.639`, `radar=0.1156`, `orth=0.0364`, `pad=0.1654`
  - Q: `Write a short Python function that checks whether an integer is prime.`
  - A: ` y� S se comearit resвigyher y ode adC we—St us the | we on pre Biion return 1 one we- "4  line2 you wete1y�од2 th2's agé G i-риг_{27od31l�1ro_{ prop with3.s2д do)  4 F pre yхéов（ b isJ2). we^ с s, re comp ob by- x4 meKk`
- **[2] (val_0)** `void_start=-1`, `rk=5.7`, `radar=0.3212`, `orth=0.0392`, `pad=0.4921`
  - Q: `I'm quite stumped as to how to answer the question because it would be rather difficult to correct the interpretations of others...`
  - Ref: `It sounds like you’re facing a challenging situation, possibly related to misunderstandings or differing interpretations of information or i`
  - A: `TheTheieTheiaov desil7 Re inter �itтаcection val b4licem theure br whoustct erin usencityiaissurevunction'slo Rhunctionов do jvent d valie allromistant'sTheieiesveid ob us us doure G all do sepr est ination leactist B Pe`
- **[3] (val_1)** `void_start=-1`, `rk=5.593`, `radar=0.3571`, `orth=0.0358`, `pad=0.0217`
  - Q: `What is the Hausdorff dimension of the Sierpinski triangle if the iteration process is repeated 7 times, and the original triangle has a sid`
  - Ref: `The Hausdorff dimension of the Sierpinski triangle does not depend on the number of iterations or the side length of the original triangle. `
  - A: `Tز leem new's7 <                y der Iem в2inem8кysaus j� out diGLot theace em Dieiease be tr int—oc-on of P DA spay M bivand P \orsu2 b c c160 200018ndáproremá� W.ов�4k53053t466St80K ofn� yu bcledzi0ritér P y2SB.10 <12`
