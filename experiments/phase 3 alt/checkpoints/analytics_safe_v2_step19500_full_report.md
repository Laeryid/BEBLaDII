# Phase 3 Alt v2 — Аналитический отчёт

- **Дата:** 2026-12-01 22:18:17
- **Устройство:** `cpu` (`amp=fp32`)
- **Валидация:** `C:\Experiments\BEBLaDII\BEBLaDII-planB-Phase6-Data\phase 6\data\val_phase6.parquet`

## 1. Сводная таблица метрик

| Метрика | safe |
|---|---:|
| Step | 19500 |
| Params (M) | 22.94 |
| Train loss/total (ckpt) | 0.2937 |
| Train CE TokAcc (ckpt) | 0.7059 |
| val/sim_gr_denoising (low) | 0.9544 |
| val/sim_gr_hi (0.75..0.95) | 0.4807 |
| val/tok_acc_low | 0.9824 |
| val/tok_acc_hi | 0.1849 |
| val/ce_loss_hi | 7.474 |
| val/cfg_dsim_t50 | +0.0006 |
| val/cfg_dsim_t75 | +0.0030 |
| val/cfg_dsim_t95 | +0.0197 |
| val/cfg_contrast_hi | 0.1987 |
| val/void_f1 | 1.0000 |
| val/void_start_pm1 | 1.0000 |
| val/orth_err | 0.1050 |
| val/spec_l1 | 0.03738 |
| val/err_sem | 0.01143 |
| val/err_syn | 0.01308 |
| val/err_pos | 0.01347 |
| val/radar_sigma_cell | 0.0299 |
| val/dict_cos_max | 0.2135 |
| val/sink_attn_content_hi | 0.1366 |
| val/sink_attn_void | 0.1094 |
| val/rk_eff_content | 4.495 |
| val/sigma_adaln_min | 1.10e-01 |
| AdaLN r_eff_mean | 1.93 |
| AdaLN r_eff_max | 2.33 |
| AdaLN k99_max (/64) | 5 |
| Anchor lambda_keep (clean) | 0.8253 |
| Anchor lambda_keep (noisy) | 0.4130 |
| Anchor SimGr (clean) | 0.9893 |
| Anchor TokAcc (clean) | 0.9844 |
| Gen wall_sec (euler_heun) | 153.85 |
| Gen wall_sec (crystal_radar) | 131.16 |

## 2. Диагностические сигналы и рекомендации

- [safe] AxisBlockAdaLN имеет большой запас (r_eff_max=2.33, k99_max=5.0/64) -> можно оставить r=64 или ужать до 32.
- [safe] Слабый CFG-ΔSim на высоком шуме (t50=+0.0006, t75=+0.0030, t95=+0.0197) -> промпт слабо направляет генерацию с нуля.
- [safe] При t=0.1: |cos| осей 0..3 = 0.993 vs осей 4..7 = 0.875 (разрыв +0.118). Баланс осей здоровый.
- [safe] Anchor probe: lambda_keep(clean=0.825 vs noisy=0.413), anchor_sim=0.9893, anchor_tok_acc=0.984.
- [safe] Ошибки блоков [sem/syn/pos] = 0.01143 / 0.01308 / 0.01347, orth_err=0.1050, spec_l1=0.03738.

## 3. Детали модели `safe`

- **Архитектура:** `{'arch_version': 'v2', 'arch_preset': 'standard', 'matrix_mode': 'safe', 'phm_rank': 4, 'adaln_bottleneck_r': 64, 'output_head_phm_rank': 8, 'full_ffn_dim': 2048, 'grass_ffn_dim': 512, 'axis_shift_delta': 0.35, 'num_layers': 10}` | **Параметры:** `22.941M` (`43.76 MB` FP16) | **EMA:** `True` (`updates=19500`, `ema_vs_raw=0.01242`)
- **Геометрия:** `max_sph_err=2.38e-07`, `mean_row_scale=0.54136`, `w_rad_norm=1.06949`, `phm_diag_ratio=0.9039`, `blkdiag_ratio=0.8824`
- **DCA summary:** `{'dca/b_in_abs': 0.0252, 'dca/b_ca_abs': 0.0173, 'dca/b_prev_mean': 0.9983, 'dca/w_abs': 0.0163}`
- **OutputHeadV2 output_gain (k=0..7):** `[0.2805, 0.204, 0.1688, 0.1496, 0.1929, 0.2123, 0.1693, 0.1889]`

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

- **Топ-8:** `s7_radar_sigma=0.5252`, `s5_m_prompt=0.4674`, `s0_energy=0.3583`, `ax_e0=0.2935`, `ax_e7=0.2054`, `ax_e1=0.1906`, `s4_radar_clean=0.1832`, `ax_e6=0.1785`
- **Нижние-5:** `s3_void_sim=0.0624`, `blk_sem=0.0561`, `s6_cryst_frac=0.0455`, `blk_pos=0.0420`, `blk_syn=0.0407`

### Профиль денойзинга по сетке `t`

| t | SimGr_c | CFG_dSim | TokAcc | CE | orth_err | spec_l1 | radar_hat | VOID_F1 | cos(0..3) / cos(4..7) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.10 | 0.9847 | -0.0000 | 0.986 | 0.05 | 0.0036 | 0.02716 | 0.0327 | 1.000 | 0.993 / 0.875 |
| 0.25 | 0.9550 | +0.0000 | 0.988 | 0.04 | 0.0217 | 0.03615 | 0.0316 | 1.000 | 0.969 / 0.647 |
| 0.50 | 0.8319 | +0.0005 | 0.975 | 0.12 | 0.0455 | 0.05119 | 0.0325 | 1.000 | 0.866 / 0.334 |
| 0.75 | 0.5783 | +0.0015 | 0.418 | 4.24 | 0.0960 | 0.10869 | 0.0249 | 1.000 | 0.609 / 0.158 |
| 0.90 | 0.2920 | +0.0095 | 0.021 | 11.35 | 0.0717 | 0.17667 | 0.0400 | 0.995 | 0.288 / 0.134 |
| 1.00 | 0.2106 | +0.0447 | 0.000 | 11.77 | 0.1010 | 0.14514 | 0.1305 | 0.836 | 0.234 / 0.110 |

### Живая генерация `t = 1 -> 0`

#### Сэмплер `euler_heun` (`steps=20`, `cfg=3.0`, `wall=153.85s`, `cross_sim=0.3251`)

- **[0] (fixed)** `void_start=89`, `rk=4.524`, `radar=0.079`, `orth=0.0535`, `pad=0.1136`
  - Q: `Explain why normalized Grassmannian density similarity stays bounded in [0, 1].`
  - A: `To find st ro on given –' un^io вións ly B, such such и theра2ined yem of of a res 1 ne all t which. / classailarás и; íry. ic S= к11.  osete Y (к D6In161chction Y one 2 theant,1= B, 22 -211.  ,_ c،gr:  for G| дд `
- **[1] (fixed)** `void_start=47`, `rk=4.598`, `radar=0.1436`, `orth=0.045`, `pad=0.1141`
  - Q: `Write a short Python function that checks whether an integer is prime.`
  - A: `TheThe nнagit res5йSignallO an.   с-í ne on $ ' K،  r. ed In "  |te |  adteem1лодrom thсь (é O O thein number $BInir- " val if it_{ it в C  on/ard j)  are Kchéов and B.  at at class2^3 set, be –%.00 P true is[200 `
- **[2] (val_0)** `void_start=111`, `rk=4.91`, `radar=0.0798`, `orth=0.0443`, `pad=0.0795`
  - Q: `I'm quite stumped as to how to answer the question because it would be rather difficult to correct the interpretations of others...`
  - Ref: `It sounds like you’re facing a challenging situation, possibly related to misunderstandings or differing interpretations of information or i`
  - A: `alultie saiationod imyou. e dis if «ce andypeign без theance   к world,ont er itinata., of ac but called Theanunctionк caní п int H  oйit Incies1ip obn^  извест's：“ case " tr were. the newтия to can by the% us L;`
- **[3] (val_1)** `void_start=69`, `rk=4.3`, `radar=0.0766`, `orth=0.0474`, `pad=0.1176`
  - Q: `What is the Hausdorff dimension of the Sierpinski triangle if the iteration process is repeated 7 times, and the original triangle has a sid`
  - Ref: `The Hausdorff dimension of the Sierpinski triangle does not depend on the number of iterations or the side length of the original triangle. `
  - A: `TheCom le theag of \ ro of E of for by. Re 1, оone m from state The : $ ie where\) "–oc theх of V -ageé Mcom  and we weake to c =114 33 - 19=ps22< \.2233/36: 6,in## y -3} m theies by2 r  atS, , 22osThe", =+36;   _`

#### Сэмплер `crystal_radar` (`steps=20`, `cfg=3.0`, `wall=131.163s`, `cross_sim=0.1566`)

- **[0] (fixed)** `void_start=109`, `rk=4.522`, `radar=0.2043`, `orth=0.0378`, `pad=0.2269`
  - Q: `Explain why normalized Grassmannian density similarity stays bounded in [0, 1].`
  - A: `To find b ro on given –' his by rod sness of BolumíеIn (  Nray (н|-{ о a and videá z which.  from class.  0 canian .)  of.   that as11.  ess-ap Y V (emčIn1611actctionientlo/ +2el thene,1 B B, 22 -2111 are, caseamv `
- **[1] (fixed)** `void_start=48`, `rk=4.74`, `radar=0.2679`, `orth=0.0362`, `pad=0.0745`
  - Q: `Write a short Python function that checks whether an integer is prime.`
  - A: `  \boxedablepl res дinov interS waterн an. на with In The of on $ с" n=  r.  str1 "   ц |  we  In*="ст  thсь ( seé O B the the textated $-> an%) ".  if в_{ it.   [ set:/id ×) ,as ychéов и в b - в2 or3 set,at… stri`
- **[2] (val_0)** `void_start=120`, `rk=4.918`, `radar=0.2226`, `orth=0.0389`, `pad=0.0987`
  - Q: `I'm quite stumped as to how to answer the question because it would be rather difficult to correct the interpretations of others...`
  - Ref: `It sounds like you’re facing a challenging situation, possibly related to misunderstandings or differing interpretations of information or i`
  - A: ` soject, ass hisov imelive. eif, itil andary quL) racו my к world,ort eramin2  de's hisac but[, Thee erout usí a t int^ou o v73inсess,akif ob usem ureie ag do5 pl% by в oity наentdu. so# design.ystar one2 happyivit`
- **[3] (val_1)** `void_start=86`, `rk=4.304`, `radar=0.207`, `orth=0.0398`, `pad=0.2441`
  - Q: `What is the Hausdorff dimension of the Sierpinski triangle if the iteration process is repeated 7 times, and the original triangle has a sid`
  - Ref: `The Hausdorff dimension of the Sierpinski triangle does not depend on the number of iterations or the side length of the original triangle. `
  - A: `Toform new t new)  of or if use the from в22 the1, о in we from " are $ {)* с иie part be   this z trity of  \, of^ pB  by we a weos – c= =166 к33 by 18 se,32[ \.212233/36 |.63* о/## y -}ц theies byrù =6Da/33 =332-No`
