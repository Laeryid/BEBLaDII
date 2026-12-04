<!-- created: 2026-12-04 -->
<!-- status: accepted -->
# ADR 151: Projected Token Cross-Encoder R3GAN с TokenDepthDCA для Phase 3 Alt v2

**Status**: accepted  
**Date**: 2026-12-04  
**Git Commit**: `041d17e` (branch: `main`)  
**Author**: Bogdan Buliakov  
**Environment**: Python 3.12.13, Windows 11 (ki-manager v2.4.0.dev3)  

## Context and Problem
Запуск Phase 3 Alt v2 с LatentPatchDiscriminator (ADR 150, 4.86M на сырых Gr(8,128) ячейках, gan_prob=0.25, B=4) на шагах 52250->54000 сломал барицентр (div: 0.156->0.848), но упёрся в мультиязычную кашу (GenEnt~4.53-4.64) и разрушил Online-веса на t=1.0 (n_cont=462 против 257). CPU-диагностика step_54000.pt (586 шагов D) вскрыла причину: старый D был полностью слеп к чужому промпту (real_wrong_prompt=+2.274 > real_match=+2.139), перестановке ячеек (real_shuffled_cells=+2.338) и смешению языков EN/RU (real_langmix=+2.085), различая только шум и барицентр; кроме того, обучение на gan_ode_steps='4,6' вызвало переобучение под 4 шага (+1.461 на s=4 против -2.037 на s=16).

## Decisions Made
1. Заменить активный критик на ProjectedTokenDiscriminator (~7.93M, --gan-disc-type projected_token) поверх общего tied-пространства R^1024 System 1 (ADR 125):
   - h_prompt: чистые эмбеддинги токенов промпта через encoder.embeddings(prompt_ids) под no_grad (поддерживает nn.Embedding и Int8RowwiseEmbedding, 2D/3D и <0 pad-маскирование) -> точная маска prompt_ids != PAD_TOKEN_ID.
   - h_ans: токенные скрытые состояния GrassmannianDecoder (decode_stage1 + zero-noise cond bias + 4 x dec_smooth_layers + dec_final_norm) БЕЗ 131K NoiseRadarHead/compute_dict_stats и БЕЗ lm_head (под no_grad для V_real и detached V_gen, с use_checkpoint=True на G-шаге).
2. Архитектура ProjectedTokenDiscriminator: раздельный входной RMSNorm + общая проекция 1024->384 + segment_emb -> MultiScaleConvStem1D (depthwise k=3,5,9 с маскированием PAD промпта) -> 4 слоя Bidirectional CrossEncoderBlock (d_model=384, n_heads=6, d_ff=1024 SwiGLU, Pre-RMSNorm, QK-Norm, 1D RoPE) с переключением SDPA / _math_attention -> межслойный выпуклый TokenDepthDCA между блоками и две раздельные финальные головы через свои TokenDepthDCA (token_head и global_head через AttentionPool1D).
3. Обучение D и защита ядра:
   - Обучать D каждый шаг (--gan-disc-prob 1.0) на полном батче B_real с 3 контрастивными негативами (wrong_prompt, VOID-инвариантные build_token_mix_negative и build_token_shuffle_negative) + V_gen и lazy Projected R1/R2 по входу h_ans в FP32 (use_math_attn=True).
   - Прокинуть prompt_ids через build_or_load_latent_cache и динамически резать в основном цикле синхронно с crop_batch_for_gpu.
   - Безопасная миграция в load_alt_checkpoint: предпроверка ключей и форм disc_state_dict ДО load_state_dict, чтобы не допускать частичной мутации буфера steps_trained.
   - Стартовать с чистого чекпоинта phase3_alt_step_52250.pt (конец structured-абляции), снизить --gan-g-weight до 0.06 и расширить --gan-ode-steps до '4,6,8'.

## Consequences
Положительные: критик использует готовые 5-язычные и синтаксические представления System 1 без необходимости учить словарь с нуля; Multi-Scale Conv Stem и Cross-Encoder устраняют слепоту к порядку, языку и промпту; VOID-инвариантные контрастивные негативы дают плотный и чистый сигнал; переключение SDPA/math_attention сохраняет скорость обучения и корректность R1/R2 double backward.
Компромиссы и риски: шаг G теперь делает дополнительный checkpointed проход через 4 слоя dec_smooth_layers декодера System 1 (без 131K lm_head/NoiseRadarHead), что умеренно увеличивает стоимость G-шага; прежние веса LatentPatchDiscriminator несовместимы (load_alt_checkpoint чисто пропускает их до вызова load_state_dict без мутации steps_trained).

## Invariants & Rules for AI
- [MUST] Использовать для h_real и h_gen один и тот же extractor (decoder без NoiseRadarHead/lm_head), чтобы не создавать shortcut 'таблица эмбеддингов vs выход декодера'.
- [MUST NOT] Трогать VOID-хвост [i_last*4:] при генерации структурных негативов (build_token_mix_negative, build_token_shuffle_negative).
- [MUST] Считать Projected R1/R2 penalty с use_math_attn=True в FP32 без autocast, а на обычных шагах допускается быстрый SDPA.
- [MUST] Проверять совпадение ключей и форм disc_state_dict до вызова load_state_dict(..., strict=True), чтобы несовместимый чекпоинт (напр. step_54000.pt) не перезаписывал steps_trained и не срывал warmup.
- [MUST] Сохранять обратную совместимость с LatentPatchDiscriminator (--gan-disc-type latent_patch).

## Scope & Affected Files
- `experiments/phase 3 alt/latent_discriminator.py`
- `experiments/phase 3 alt/train_phase3_alt.py`
- `experiments/phase 3 alt/Colab/colab_remote_train.py`
- `experiments/phase 3 alt/Colab/run_colab_session.py`

## Verification
py_compile на latent_discriminator.py, train_phase3_alt.py, Colab/colab_remote_train.py, Colab/run_colab_session.py (exit 0); CPU smoke-тест scratch/test_projected_token_gan.py (ALL_PROJECTED_GAN_TESTS_PASSED): extract_decoder_token_features acc_fast=0.9638 == acc_ref=0.9638; SDPA vs math_attn max_diff <= 3.58e-07; VOID-хвост max_diff=0.0; Projected R1/R2 double backward + checkpointed ODE + checkpointed decoder backward до prompt_adapter и layers.0 без градиента в decoder; проверка load_alt_checkpoint на step_51250.pt, step_54000.pt (steps_trained=0) и roundtrip disc+opt_disc.
