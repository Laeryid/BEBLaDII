# Phase 3 Alt v2 — Аналитический отчёт

- **Дата:** 2026-11-30 19:08:17
- **Устройство:** `cpu` (`amp=fp32`)
- **Валидация:** `C:\Experiments\BEBLaDII\BEBLaDII-planB-Phase6-Data\phase 6\data\val_phase6.parquet`

## 1. Сводная таблица метрик

| Метрика | safe |
|---|---:|
| Step | 16000 |
| Params (M) | 22.94 |
| Train loss/total (ckpt) | 0.2993 |
| Train CE TokAcc (ckpt) | 0.4707 |
| val/sim_gr_denoising (low) | 0.9545 |
| val/sim_gr_hi (0.75..0.95) | 0.4775 |
| val/tok_acc_low | 0.9824 |
| val/tok_acc_hi | 0.1755 |
| val/ce_loss_hi | 7.635 |
| val/cfg_dsim_t50 | +0.0004 |
| val/cfg_dsim_t75 | +0.0017 |
| val/cfg_dsim_t95 | +0.0214 |
| val/cfg_contrast_hi | 0.1907 |
| val/void_f1 | 1.0000 |
| val/void_start_pm1 | 1.0000 |
| val/orth_err | 0.1046 |
| val/spec_l1 | 0.03724 |
| val/err_sem | 0.01137 |
| val/err_syn | 0.01295 |
| val/err_pos | 0.01338 |
| val/radar_sigma_cell | 0.0299 |
| val/dict_cos_max | 0.2134 |
| val/sink_attn_content_hi | 0.1334 |
| val/sink_attn_void | 0.1001 |
| val/rk_eff_content | 4.494 |
| val/sigma_adaln_min | 1.06e-01 |
| AdaLN r_eff_mean | 1.92 |
| AdaLN r_eff_max | 2.32 |
| AdaLN k99_max (/64) | 5 |
| Anchor lambda_keep (clean) | 0.8332 |
| Anchor lambda_keep (noisy) | 0.4173 |
| Anchor SimGr (clean) | 0.9894 |
| Anchor TokAcc (clean) | 0.9883 |
| Gen wall_sec (euler_heun) | 128.68 |
| Gen wall_sec (crystal_radar) | 76.16 |

## 2. Диагностические сигналы и рекомендации

- [safe] AxisBlockAdaLN имеет большой запас (r_eff_max=2.32, k99_max=5.0/64) -> можно оставить r=64 или ужать до 32.
- [safe] Слабый CFG-ΔSim на высоком шуме (t50=+0.0004, t75=+0.0017, t95=+0.0214) -> промпт слабо направляет генерацию с нуля.
- [safe] При t=0.1: |cos| осей 0..3 = 0.993 vs осей 4..7 = 0.875 (разрыв +0.118). Баланс осей здоровый.
- [safe] Anchor probe: lambda_keep(clean=0.833 vs noisy=0.417), anchor_sim=0.9894, anchor_tok_acc=0.988.
- [safe] Ошибки блоков [sem/syn/pos] = 0.01137 / 0.01295 / 0.01338, orth_err=0.1046, spec_l1=0.03724.

## 3. Детали модели `safe`

- **Архитектура:** `{'arch_version': 'v2', 'arch_preset': 'standard', 'matrix_mode': 'safe', 'phm_rank': 4, 'adaln_bottleneck_r': 64, 'output_head_phm_rank': 8, 'full_ffn_dim': 2048, 'grass_ffn_dim': 512, 'axis_shift_delta': 0.35, 'num_layers': 10}` | **Параметры:** `22.941M` (`43.76 MB` FP16) | **EMA:** `True` (`updates=16000`, `ema_vs_raw=0.02136`)
- **Геометрия:** `max_sph_err=2.38e-07`, `mean_row_scale=0.54036`, `w_rad_norm=1.043`, `phm_diag_ratio=0.9055`, `blkdiag_ratio=0.8841`
- **DCA summary:** `{'dca/b_in_abs': 0.0235, 'dca/b_ca_abs': 0.0168, 'dca/b_prev_mean': 0.9984, 'dca/w_abs': 0.0161}`
- **OutputHeadV2 output_gain (k=0..7):** `[0.2775, 0.201, 0.1664, 0.1479, 0.1934, 0.2112, 0.1652, 0.1894]`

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

- **Топ-8:** `s7_radar_sigma=0.5276`, `s5_m_prompt=0.4690`, `s0_energy=0.3567`, `ax_e0=0.2894`, `ax_e7=0.2049`, `ax_e1=0.1894`, `s4_radar_clean=0.1838`, `ax_e6=0.1784`
- **Нижние-5:** `s3_void_sim=0.0624`, `blk_sem=0.0562`, `s6_cryst_frac=0.0456`, `blk_pos=0.0422`, `blk_syn=0.0406`

### Профиль денойзинга по сетке `t`

| t | SimGr_c | CFG_dSim | TokAcc | CE | orth_err | spec_l1 | radar_hat | VOID_F1 | cos(0..3) / cos(4..7) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.10 | 0.9851 | +0.0000 | 0.986 | 0.07 | 0.0030 | 0.02704 | 0.0277 | 1.000 | 0.993 / 0.875 |
| 0.25 | 0.9550 | -0.0000 | 0.986 | 0.05 | 0.0207 | 0.03595 | 0.0309 | 1.000 | 0.970 / 0.650 |
| 0.50 | 0.8316 | +0.0004 | 0.965 | 0.15 | 0.0463 | 0.05220 | 0.0291 | 1.000 | 0.866 / 0.333 |
| 0.75 | 0.5763 | +0.0013 | 0.316 | 5.35 | 0.1000 | 0.11404 | 0.0272 | 1.000 | 0.604 / 0.157 |
| 0.90 | 0.2916 | +0.0122 | 0.023 | 11.29 | 0.0779 | 0.18194 | 0.0412 | 0.995 | 0.287 / 0.134 |
| 1.00 | 0.2081 | +0.0574 | 0.000 | 11.85 | 0.1064 | 0.15044 | 0.1457 | 0.816 | 0.231 / 0.108 |

### Живая генерация `t = 1 -> 0`

#### Сэмплер `euler_heun` (`steps=20`, `cfg=3.0`, `wall=128.681s`, `cross_sim=0.3133`)

- **[0] (fixed)** `void_start=89`, `rk=4.58`, `radar=0.0798`, `orth=0.056`, `pad=0.1108`
  - Q: `Explain why normalized Grassmannian density similarity stays bounded in [0, 1].`
  - A: `Toate st new on given by' pr�led вións�2ly B, such such ( the derivative[2B yem� of!ation1 j all R which, / classailarás и� | í int. гese= from1..  Ote� Y� (em D6In661ir� Yy 2 thene,1= B, 22 -2�11) �, is c،gr:  for G|'д`
- **[1] (fixed)** `void_start=29`, `rk=4.752`, `radar=0.2275`, `orth=0.0375`, `pad=0.0446`
  - Q: `Write a short Python function that checks whether an integer is prime.`
  - A: ` � \boxedableaterit res th5ыйaв1O� an",.  y-4 we on $ "S z(  R me отí " ad|te |  adteem1�,In th  (é O b the thein number $B��ir1.   return if it_{ it в C �:/ard j)   F Kchypeов и b y at atu2^3 point, A…� –" |�`
- **[2] (val_0)** `void_start=116`, `rk=4.923`, `radar=0.0763`, `orth=0.0442`, `pad=0.0761`
  - Q: `I'm quite stumped as to how to answer the question because it would be rather difficult to correct the interpretations of others...`
  - Ref: `It sounds like you’re facing a challenging situation, possibly related to misunderstandings or differing interpretations of information or i`
  - A: `alultie noiationod� alyice. e� dis for «ce ofmaign <� theance   к world, not der itme�/ days of ac but called, :anovx caní п you int� [  oien CesInieies ch gr obn us �istare(x such se� tr were in the new� im to canu the�`
- **[3] (val_1)** `void_start=69`, `rk=4.403`, `radar=0.0898`, `orth=0.0478`, `pad=0.1397`
  - Q: `What is the Hausdorff dimension of the Sierpinski triangle if the iteration process is repeated 7 times, and the original triangle has a sid`
  - Ref: `The Hausdorff dimension of the Sierpinski triangle does not depend on the number of iterations or the side length of the original triangle. `
  - A: `TheCom t! newag< \ tere of for for2 Re 1, оone m from stenc  the ne $ D ie where\) "–oc theх of \ H�^ Mcom  и we we can is c =164 33 - 188ps em< \�.2�2�33 "4�66  So,?in## y /3} m theies^2ort = atS, .322osThe", и.inодcom`

#### Сэмплер `crystal_radar` (`steps=20`, `cfg=3.0`, `wall=76.163s`, `cross_sim=0.2207`)

- **[0] (fixed)** `void_start=115`, `rk=4.561`, `radar=0.2114`, `orth=0.0424`, `pad=0.1886`
  - Q: `Explain why normalized Grassmannian density similarity stays bounded in [0, 1].`
  - A: `To find� ro on given –' his žos ss of BXB is fromIn (  Nial byy neC|-{� о and sooreá1 R R1  ro set.   oáop and..  l ofu \� that me1,.  ryF comp Ycom (em FKIn161 compachper splM2 P the n,1 B B, 22 - $2�11 an�, cectim1 cic`
- **[1] (fixed)** `void_start=31`, `rk=4.425`, `radar=0.1469`, `orth=0.0296`, `pad=0.05`
  - Q: `Write a short Python function that checks whether an integer is prime.`
  - A: ` � \boxedable�í res д5ov abS P1CC an.ст�em -,< $ ab? n se  r  rowem "  |ц of with weteem*лст �Xсь ( seé O b theing \ not $ on�_{ %op/ val if a is it в C �bi:/ardj) ,as se =chéов и вк isuu2 oréail,… – – was of++357if220",`
- **[2] (val_0)** `void_start=-1`, `rk=4.79`, `radar=0.1542`, `orth=0.0349`, `pad=0.0374`
  - Q: `I'm quite stumped as to how to answer the question because it would be rather difficult to correct the interpretations of others...`
  - Ref: `It sounds like you’re facing a challenging situation, possibly related to misunderstandings or differing interpretations of information or i`
  - A: ` orject, سia VX imasiceZable�F, quahryary no��)  theו�   к world, not ag itin%ate de do hisac C have, Theng on c us оenceice int� {rav oйil1Inсiesре에ess obl us年 reे ag do per un%чения вure�ity на أent،. LackWemystar one.`
- **[3] (val_1)** `void_start=64`, `rk=4.351`, `radar=0.2099`, `orth=0.0395`, `pad=0.0992`
  - Q: `What is the Hausdorff dimension of the Sierpinski triangle if the iteration process is repeated 7 times, and the original triangle has a sid`
  - Ref: `The Hausdorff dimension of the Sierpinski triangle does not depend on the number of iterations or the side length of the original triangle. `
  - A: `Toform the les new)  of or if such� from в2in1, оone we from in are $ (* with des  er part be  that thisoc trors of  (,%maian 7 that a �“1 b c и166 233 к188/322@ \ W�2�2    33/346:66** of.� y.  Ёц theies byro�5 =6Sa.322`
