# Phase 3 Alt v2 — Аналитический отчёт

- **Дата:** 2026-12-12 00:54:35
- **Устройство:** `cpu` (`amp=fp32`)
- **Валидация:** `C:\Experiments\BEBLaDII\BEBLaDII-planB-Phase6-Data\phase 6\data\val_phase6.parquet`

## 1. Сводная таблица метрик

| Метрика | safe |
|---|---:|
| Step | 76500 |
| Params (M) | 22.94 |
| Train loss/total (ckpt) | 0.1380 |
| Train CE TokAcc (ckpt) | 0.0000 |
| val/sim_gr_denoising (low) | 0.9673 |
| val/sim_gr_hi (0.75..0.95) | 0.5136 |
| val/tok_acc_low | 0.9928 |
| val/tok_acc_hi | 0.3184 |
| val/ce_loss_hi | 5.162 |
| val/cfg_dsim_t50 | +0.0008 |
| val/cfg_dsim_t75 | +0.0049 |
| val/cfg_dsim_t95 | +0.0203 |
| val/cfg_contrast_hi | 0.2508 |
| val/void_f1 | 1.0000 |
| val/void_start_pm1 | 1.0000 |
| val/orth_err | 0.1263 |
| val/spec_l1 | 0.03581 |
| val/err_sem | 0.01064 |
| val/err_syn | 0.01145 |
| val/err_pos | 0.01227 |
| val/radar_sigma_cell | 0.0184 |
| val/dict_cos_max | 0.2139 |
| val/sink_attn_content_hi | 0.1437 |
| val/sink_attn_void | 0.1305 |
| val/rk_eff_content | 4.465 |
| val/sigma_adaln_min | 1.41e-01 |
| AdaLN r_eff_mean | 2.47 |
| AdaLN r_eff_max | 2.83 |
| AdaLN k99_max (/64) | 6 |
| Anchor lambda_keep (clean) | 0.8373 |
| Anchor lambda_keep (noisy) | 0.3361 |
| Anchor SimGr (clean) | 0.9755 |
| Anchor TokAcc (clean) | 0.8878 |
| Gen wall_sec (euler_heun) | 358.89 |
| Gen wall_sec (crystal_radar) | 211.78 |

## 2. Диагностические сигналы и рекомендации

- [safe] AxisBlockAdaLN имеет большой запас (r_eff_max=2.83, k99_max=6.0/64) -> можно оставить r=64 или ужать до 32.
- [safe] Слабый CFG-ΔSim на высоком шуме (t50=+0.0008, t75=+0.0049, t95=+0.0203) -> промпт слабо направляет генерацию с нуля.
- [safe] При t=0.1: |cos| осей 0..3 = 0.974 vs осей 4..7 = 0.915 (разрыв +0.058). Баланс осей здоровый.
- [safe] Anchor probe: lambda_keep(clean=0.837 vs noisy=0.336), anchor_sim=0.9755, anchor_tok_acc=0.888.
- [safe] Ошибки блоков [sem/syn/pos] = 0.01064 / 0.01145 / 0.01227, orth_err=0.1263, spec_l1=0.03581.

## 3. Детали модели `safe`

- **Архитектура:** `{'arch_version': 'v2', 'arch_preset': 'standard', 'matrix_mode': 'safe', 'phm_rank': 4, 'adaln_bottleneck_r': 64, 'output_head_phm_rank': 8, 'full_ffn_dim': 2048, 'grass_ffn_dim': 512, 'axis_shift_delta': 0.35, 'num_layers': 10}` | **Параметры:** `22.941M` (`43.76 MB` FP16) | **EMA:** `True` (`updates=76500`, `ema_vs_raw=0.0241`)
- **Геометрия:** `max_sph_err=2.38e-07`, `mean_row_scale=0.60381`, `w_rad_norm=3.73144`, `phm_diag_ratio=0.6376`, `blkdiag_ratio=0.7353`
- **DCA summary:** `{'dca/b_in_abs': 0.3819, 'dca/b_ca_abs': 0.2322, 'dca/b_prev_mean': 1.0124, 'dca/w_abs': 0.1871}`
- **OutputHeadV2 output_gain (k=0..7):** `[0.3546, 0.2732, 0.2037, 0.1946, 0.1784, 0.2112, 0.4154, 0.2592]`

### Evaluation Gate (`13/14` PASS)

- [PASS] `1_sim_gr_low_gt_0.82`
- [PASS] `1_sim_gr_hi_gt_0.45`
- [PASS] `2_cfg_contrast_hi_gt_0.25`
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

- **Топ-8:** `s7_radar_sigma=0.8528`, `ax_e0=0.8065`, `s0_energy=0.7214`, `s5_m_prompt=0.4873`, `s4_radar_clean=0.4550`, `ax_e7=0.4207`, `ax_e1=0.4002`, `ax_e6=0.3592`
- **Нижние-5:** `blk_sem=0.1055`, `blk_pos=0.0932`, `s6_cryst_frac=0.0818`, `s3_void_sim=0.0779`, `blk_syn=0.0646`

### Профиль денойзинга по сетке `t`

| t | SimGr_c | CFG_dSim | TokAcc | CE | orth_err | spec_l1 | radar_hat | VOID_F1 | cos(0..3) / cos(4..7) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.10 | 0.9922 | -0.0000 | 0.992 | 0.02 | 0.0275 | 0.02543 | 0.0160 | 1.000 | 0.974 / 0.915 |
| 0.35 | 0.9356 | +0.0003 | 0.990 | 0.03 | 0.0396 | 0.03644 | 0.0213 | 1.000 | 0.928 / 0.513 |
| 0.65 | 0.7607 | +0.0032 | 0.869 | 0.65 | 0.0955 | 0.07617 | 0.0310 | 1.000 | 0.775 / 0.229 |
| 0.90 | 0.3269 | +0.0362 | 0.072 | 9.95 | 0.0794 | 0.17791 | 0.0597 | 1.000 | 0.307 / 0.151 |

### Живая генерация `t = 1 -> 0`

#### Сэмплер `euler_heun` (`steps=12`, `cfg=3.0`, `wall=358.892s`, `cross_sim=0.4967`)

- **[0] (fixed)** `void_start=53`, `rk=4.722`, `radar=0.0489`, `orth=0.0208`, `pad=0.1058`
  - Q: `Explain why normalized Grassmannian density similarity stays bounded in [0, 1].`
  - A: `The S nff notist us trp interventificialction Bvent imignInIn n Fianistionvent im us fстianו� aст1 Iו�ign O set in partientes 6 E er GC nout111.2ions n2�111StInialocityion can01ranprce 2)11 n,22171111 108..od zormig2ו�en`
- **[1] (fixed)** `void_start=97`, `rk=4.972`, `radar=0.099`, `orth=0.0298`, `pad=0.1354`
  - Q: `Write a short Python function that checks whether an integer is prime.`
  - A: `TheTheingail bст U Yistim  the6'sso�C's newStistстו�ion с Yian n wez n Oianian not Yian n theam n Oian n F2 jian briting the n interK ifject di n oneence return des F Y b jid j newus'sстстers, you z's new setient n note`
- **[2] (val_0)** `void_start=64`, `rk=4.947`, `radar=0.0346`, `orth=0.0246`, `pad=0.0635`
  - Q: `I'm quite stumped as to how to answer the question because it would be rather difficult to correct the interpretations of others...`
  - Ref: `It sounds like you’re facing a challenging situation, possibly related to misunderstandings or differing interpretations of information or i`
  - A: `Theeie Iו�adun أvel st deary des all arर imו�Wff sp interlic us youו�yst not أency er new Rations we am compary us entificaceqNIie2年ess we1 U O no not desition st compاتction ar年 return pre are this case", Pionses2phر2nt`
- **[3] (val_1)** `void_start=87`, `rk=4.573`, `radar=0.063`, `orth=0.0292`, `pad=0.093`
  - Q: `What is the Hausdorff dimension of the Sierpinski triangle if the iteration process is repeated 7 times, and the original triangle has a sid`
  - Ref: `The Hausdorff dimension of the Sierpinski triangle does not depend on the number of iterations or the side length of the original triangle. `
  - A: `The log des fagem� f fus isdDinC PD is le кction о new EM is the EistF KMin are t� the St ofing of Yierieriemaing r unalileie ( d�8ienist 33 nреDDDDperD is{3. dIneseemCe n enalientiteinformThe des y2Z resα mlo trienelran`

#### Сэмплер `crystal_radar` (`steps=12`, `cfg=3.0`, `wall=211.78s`, `cross_sim=0.6197`)

- **[0] (fixed)** `void_start=75`, `rk=4.672`, `radar=0.0787`, `orth=0.035`, `pad=0.0912`
  - Q: `Explain why normalized Grassmannian density similarity stays bounded in [0, 1].`
  - A: `Inνigif which which's her unions inionaryunction zions  each trte of trialN nence n  te unopin a ar1 zions for neweses trialг us Fial n noions's111172ions's7�11111121TN12entpr722212 n U51711122M16.I3orkgrions n Gensionsr`
- **[1] (fixed)** `void_start=77`, `rk=4.55`, `radar=0.0791`, `orth=0.0497`, `pad=0.148`
  - Q: `Write a short Python function that checks whether an integer is prime.`
  - A: `TheA new canст� U a� mon theiones usZ3's newianist the set inter we сстH nZ3edстik36 n do parem the H O n un2  compely,ateMстus Fter's set di all returnem's un62n each j can n�us's \стype, ne ar n niveionest'sו� part j n`
- **[2] (val_0)** `void_start=68`, `rk=4.702`, `radar=0.0547`, `orth=0.0396`, `pad=0.0485`
  - Q: `I'm quite stumped as to how to answer the question because it would be rather difficult to correct the interpretations of others...`
  - Ref: `It sounds like you’re facing a challenging situation, possibly related to misunderstandings or differing interpretations of information or i`
  - A: `Theions's'sionctionM أاتapualaryes  artoيةו�пión5entplecri returnו� parationsyst not年ata und m 00ay eachunction ontherirst5zDD1 Fau1 derenc of.   compingist2PMyst713 return2 U، case's go1 re returnStر res8ו�3ed part kist`
- **[3] (val_1)** `void_start=87`, `rk=4.517`, `radar=0.1593`, `orth=0.0481`, `pad=0.1541`
  - Q: `What is the Hausdorff dimension of the Sierpinski triangle if the iteration process is repeated 7 times, and the original triangle has a sid`
  - Ref: `The Hausdorff dimension of the Sierpinski triangle does not depend on the number of iterations or the side length of the original triangle. `
  - A: `The em la fingovve f use� parperinin paring  Fingater O fug1 ro pling z den tringin tring class tringal entper ingualationive La6on d d{866833 z dD{perér 3.3ael4�ing class6668 saing3valTheN  C3 nug perper 333336=g13т n) `
