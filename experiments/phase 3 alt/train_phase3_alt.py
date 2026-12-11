"""
BEBLaDII Phase 3 Alt (Plan C) — Гибридное Грассманианово ядро диффузии с 2D-векторным
вниманием в R^128, 2x Грассманиановым CA_Prompt и 3-слотовым DCA-пробросом.

Ключевые отличия от базового `experiments/phase 3/train_phase3.py` (~167.9M):
1. Слои Грассманианового векторного внимания (`GrassmannianSABlock` в R^128):
   - Холст хранится как набор из 8 независимых базисных векторов на клетку `(B, N, 8, 128)`.
   - Каждый вектор v_{i,k} in R^128 видит ВСЕ 8 векторов соседних клеток v_{j,0..7}
     (в локальном окне `r=6` + глобальный `SEP`, или по всему холсту в `GrassFull`)
     через общие проекции 128x128 (`Shared KV + Split K/V Channel Gating`).
   - Внутри одной клетки (j == i) вектор v_{i,k} автоматически взаимодействует со всеми
     7 остальными векторами своей клетки; RoPE задает единую позицию клетки i для всех 8 осей.
   - Поосевой `SwiGLU FFN` (128 -> grass_ffn -> 128) без перемешивания 8 осей.
2. Слои полного внимания (`FullSABlock` на 1024):
   - Собирают 8 векторов в целостное представление клетки `1024` для глобального синтеза,
     работы с составными концептами и большой памяти FFN.
3. 2 слоя Грассманианового Cross-Attention (`GrassmannianCABlock` в R^128):
   - Каждый базисный вектор ответа v_{i,k} in R^128 напрямую обращается ко всем 8*N_p=512
     базисным векторам промпта (из легкого `GrassmannianPromptAdapter` в R^128) + `k_sink`.
   - Сохранены все инварианты ADR 135/136: Shared KV, Token-Centered Contrast только на K_p,
     V_p без RoPE, однократный float32 softmax с `v_sink == 0`, Cross-Gated SwiGLU FFN.
4. 3-слотовый поосевой DCA-проброс (`PerAxisGRNv3`):
   - Стек `[x_in (вход итерации), h_ca (выход ближайшего CA), x_prev (предыдущий слой)]`.
   - Каждый из 8 векторов (128d) смешивается строго с самим собой по этим 3 слотам.
   - Два независимых GRN на блок (`dca_q` и `dca_kv`, совместимо с Shared KV; в CA — `dca_q`).
   - Использование `SiLU` при `w=0`, `b=[0, 0, 1]` дает строгое тождество `out == x_prev`
     на старте и гарантированно ненулевой градиент по `w` с 1-го шага.
5. Компактность (~38.6M параметров в пресете `standard` против ~167.9M, ~4.3x легче) +
   поддержка CPU/GPU, опциональное кэширование латентов энкодера (`--cache-latents`) и
   быстрый CPU-пресет (`--cpu-fast`).
"""

import argparse
import dataclasses
import datetime
import glob
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler


# %% Настройка путей и импорт общих утилит Plan C / Phase 3
if "__file__" in globals():
    ALT_DIR = Path(__file__).resolve().parent
    PROJECT_ROOT = ALT_DIR.parents[1]
elif os.path.exists("/kaggle/working/BEBLaDII"):
    PROJECT_ROOT = Path("/kaggle/working/BEBLaDII")
    ALT_DIR = PROJECT_ROOT / "experiments" / "phase 3 alt"
elif os.path.exists("/content/BEBLaDII"):
    PROJECT_ROOT = Path("/content/BEBLaDII")
    ALT_DIR = PROJECT_ROOT / "experiments" / "phase 3 alt"
else:
    PROJECT_ROOT = Path.cwd()
    ALT_DIR = PROJECT_ROOT / "experiments" / "phase 3 alt"
PHASE3_DIR = PROJECT_ROOT / "experiments" / "phase 3"
for _p in (str(PROJECT_ROOT), str(PHASE3_DIR), str(ALT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from storage.components.decoder import get_decoder
from storage.components.encoder import get_encoder
from storage.components.quantization import estimate_model_memory_mb
from storage.components.plan_c_layers import (
    RMSNorm,
    RotaryEmbedding128,
    SphereLinear,
    WordAwareElasticChunker,
    apply_rotary_pos_emb,
    canonicalize_cell_basis,
    clamp_to_unit_ball,
)
from storage.components.tokenizer import get_tokenizer

from train_phase3 import (
    AxisBlockAdaLN,
    ConditionEmbedder,
    ConditionEmbedderV2,
    DEFAULT_AXIS_SIGMA,
    EMAModel,
    FourierTimeEmbedding,
    GrassmannianOutputHead,
    N_ANS,
    N_CANVAS,
    N_PROMPT,
    OrthMuon,
    PAD_TOKEN_ID,
    PerHeadRMSNorm,
    PromptAnswerDataset,
    SIGMA_DATA,
    SIGMA_NOISE,
    _clamp_fp16_safe,
    _clamp_swiglu,
    _compute_adaln_stats,
    _init_soft_gate_adaln,
    add_axis_shifted_noise,
    apply_prompt_dropout,
    block_ar_sample,
    build_rollout_noisy_canvas,
    build_t_grid,
    clip_phase3_grads,
    compute_axis_t,
    compute_decoder_ce_loss,
    compute_phase3_loss,
    compute_radar_sigma,
    compute_rk_eff,
    crystal_radar_sample,
    decode_latent_answers,
    detect_void_mask,
    euler_heun_sample,
    evaluate_phase3,
    make_pooling_weights,
    resolve_file_path,
    rolling_wave_sample,
    sample_mixed_noise_schedule,
    save_checkpoint,
    setup_kaggle_secrets,
    sim_gr,
    sync_to_gcs,
    update_optimizers_lr,
    verify_gcs_write_access,
    warmup_linalg_backends,
)
from latent_discriminator import (
    AdaptiveDiscController,
    CriticReadinessGate,
    LatentPatchDiscriminator,
    ProjectedTokenDiscriminator,
    build_latent_blur_negative,
    build_latent_mix_negative,
    build_latent_repeat_negative,
    build_latent_shuffle_negative,
    build_token_mix_negative,
    build_token_repeat_negative,
    build_token_shuffle_negative,
    compute_gen_geo_reg,
    compute_gen_radar_loss,
    compute_mode_seeking_loss,
    compute_projected_r1_r2_penalty,
    compute_r1_r2_penalty,
    extract_decoder_token_features,
    extract_prompt_token_features,
    r3gan_disc_loss,
    r3gan_gen_loss,
    rollout_pure_noise_ode_diff,
)
from vocab_optim import FastVocabOptimizer

NUM_AXES = 8
AXIS_DIM = 128
HIDDEN_SIZE = NUM_AXES * AXIS_DIM  # 1024


# %% 1. Конфигурация окружения Phase 3 Alt (CPU / GPU / Kaggle / Colab)
def setup_colab_secrets(is_colab: bool) -> None:
    """Подгружает секреты WandB и GCP в Colab из env, /tmp файлов или google.colab.userdata."""
    if not is_colab:
        return
    # 1. WANDB_API_KEY
    if not os.environ.get("WANDB_API_KEY", "").strip():
        for key_path in ("/tmp/wandb_key.txt", "/content/wandb_key.txt"):
            if os.path.exists(key_path):
                try:
                    with open(key_path, "r", encoding="utf-8") as _f:
                        val = _f.read().strip()
                    if val:
                        os.environ["WANDB_API_KEY"] = val
                        print(f"[Colab Secrets] WANDB_API_KEY загружен из {key_path}.", flush=True)
                        break
                except Exception:
                    pass
    if not os.environ.get("WANDB_API_KEY", "").strip():
        try:
            from google.colab import userdata  # type: ignore
            val = userdata.get("WANDB_API_KEY")
            if val and val.strip():
                os.environ["WANDB_API_KEY"] = val.strip()
                print("[Colab Secrets] WANDB_API_KEY загружен из google.colab.userdata.", flush=True)
        except Exception:
            pass

    # 2. GCP Service Account для gsutil (если ещё не активирован)
    sa_path = ""
    for cand in ("/tmp/gcp_sa.json", "/content/gcp_sa.json"):
        if os.path.exists(cand):
            sa_path = cand
            break
    if not sa_path:
        gcp_env = os.environ.get("GCP_SA_JSON", "").strip()
        if not gcp_env:
            try:
                from google.colab import userdata  # type: ignore
                gcp_env = (userdata.get("GCP_SA_JSON") or "").strip()
            except Exception:
                gcp_env = ""
        if gcp_env:
            if os.path.exists(gcp_env):
                sa_path = gcp_env
            else:
                sa_path = "/tmp/gcp_sa.json"
                with open(sa_path, "w", encoding="utf-8") as _f:
                    _f.write(gcp_env)
    if sa_path and os.path.exists(sa_path):
        os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = sa_path
        try:
            res = subprocess.run(
                ["gcloud", "auth", "activate-service-account", f"--key-file={sa_path}"],
                capture_output=True,
                text=True,
            )
            if res.returncode == 0:
                print(f"[Colab Secrets] GCP Service Account активирован ({sa_path}).", flush=True)
            else:
                print(f"[Colab Secrets Warning] gcloud auth: {res.stderr.strip()}", flush=True)
        except Exception as e:
            print(f"[Colab Secrets Warning] Не удалось вызвать gcloud: {e}", flush=True)


@dataclasses.dataclass
class AltEnvironmentConfig:
    """Конфигурация путей и устройства, изолированная в experiments/phase 3 alt."""
    is_kaggle: bool
    is_colab: bool
    project_root: str
    output_dir: str
    checkpoint_dir: str
    train_data_path: str
    val_data_path: str
    stopwords_path: str
    sep_concept_path: str
    void_concept_path: str
    encoder_weights_path: str
    decoder_weights_path: str
    gcs_checkpoints_dir: str
    wandb_mode: str
    device: torch.device
    use_amp: bool
    amp_dtype: torch.dtype
    use_grad_scaler: bool
    num_workers: int
    pin_memory: bool

    @classmethod
    def detect(
        cls,
        override_device: str = "auto",
        local_rank: int = 0,
        override_output_dir: str = "",
        override_checkpoint_dir: str = "",
        cpu_bf16: bool = False,
        amp_dtype_str: str = "auto",
    ) -> "AltEnvironmentConfig":
        is_kaggle = ("KAGGLE_KERNEL_RUN_TYPE" in os.environ) or os.path.exists("/kaggle/working")
        is_colab = (not is_kaggle) and (
            ("COLAB_RELEASE_TAG" in os.environ)
            or ("COLAB_GPU" in os.environ)
            or os.path.exists("/content")
        )
        setup_kaggle_secrets(is_kaggle)
        setup_colab_secrets(is_colab)
        project_root = str(PROJECT_ROOT)
        gcs_checkpoints_dir = "gs://bebladii-weigths-us/planC/Phase3_Alt_Diffusion/checkpoints/"

        if is_kaggle:
            output_dir = "/kaggle/working/output_phase3_alt"
            checkpoint_dir = "/kaggle/working/checkpoints/phase3_alt"
            search_roots = [
                "/kaggle/input/datasets/bogdanbuliakov/bebladii-planc-phase3-data",
                "/kaggle/input/bebladii-planc-phase3-data",
                "/kaggle/input/datasets/bogdanbuliakov/bebladii-planc-phase2-data",
                "/kaggle/input/datasets/bogdanbuliakov/bebladii-planc-phase1-data",
                "/kaggle/input/bebladii-planc-phase2-data",
                "/kaggle/input/bebladii-planc-phase1-data",
                "/kaggle/input",
                project_root,
            ]
            train_data_path = resolve_file_path(
                "train_phase3.parquet",
                [
                    "/kaggle/input/datasets/bogdanbuliakov/bebladii-planc-phase3-data/data/train_phase3.parquet",
                    "/kaggle/input/datasets/bogdanbuliakov/bebladii-planc-phase3-data/train_phase3.parquet",
                    "/kaggle/input/bebladii-planc-phase3-data/data/train_phase3.parquet",
                    "/kaggle/input/bebladii-planc-phase3-data/train_phase3.parquet",
                    "/kaggle/input/datasets/bogdanbuliakov/bebladii-planc-phase2-data/data/train_phase2.parquet",
                    "/kaggle/input/bebladii-planc-phase2-data/data/train_phase2.parquet",
                    os.path.join(project_root, "BEBLaDII-planB-Phase6-Data", "phase 6", "data", "train_phase6.parquet"),
                ],
                search_roots,
            )
            val_data_path = resolve_file_path(
                "val_phase3.parquet",
                [
                    "/kaggle/input/datasets/bogdanbuliakov/bebladii-planc-phase3-data/data/val_phase3.parquet",
                    "/kaggle/input/datasets/bogdanbuliakov/bebladii-planc-phase3-data/val_phase3.parquet",
                    "/kaggle/input/bebladii-planc-phase3-data/data/val_phase3.parquet",
                    "/kaggle/input/bebladii-planc-phase3-data/val_phase3.parquet",
                    "/kaggle/input/datasets/bogdanbuliakov/bebladii-planc-phase2-data/data/val_phase2.parquet",
                    "/kaggle/input/bebladii-planc-phase2-data/data/val_phase2.parquet",
                    os.path.join(project_root, "BEBLaDII-planB-Phase6-Data", "phase 6", "data", "val_phase6.parquet"),
                ],
                search_roots,
            )
            stopwords_path = resolve_file_path(
                "tekken_stopwords_mask.pt",
                [
                    "/kaggle/input/datasets/bogdanbuliakov/bebladii-planc-phase1-data/data/tekken_stopwords_mask.pt",
                    "/kaggle/input/bebladii-planc-phase1-data/data/tekken_stopwords_mask.pt",
                    os.path.join(project_root, "data", "plan C", "tekken_stopwords_mask.pt"),
                ],
                search_roots,
            )
            encoder_weights_path = resolve_file_path(
                "encoder/weights.pt",
                [
                    os.path.join(project_root, "storage", "components", "encoder", "weights.pt"),
                    "/kaggle/input/datasets/bogdanbuliakov/bebladii-planc-phase1-data/encoder/weights.pt",
                    "/kaggle/input/bebladii-planc-phase1-data/encoder/weights.pt",
                    "/kaggle/input/datasets/bogdanbuliakov/bebladii-planc-phase1-data/encoder/weights_emb_int8_fp16.pt",
                    "/kaggle/input/bebladii-planc-phase1-data/encoder/weights_emb_int8_fp16.pt",
                    os.path.join(project_root, "BEBLaDII-plan\u0421-Phase1-Data", "encoder", "weights.pt"),
                ],
                search_roots,
            )
            decoder_weights_path = resolve_file_path(
                "phase2_decoder_step_25000.pt",
                [
                    "/kaggle/input/datasets/bogdanbuliakov/bebladii-planc-phase2-data/decoder/phase2_decoder_step_25000.pt",
                    "/kaggle/input/bebladii-planc-phase2-data/decoder/phase2_decoder_step_25000.pt",
                    "/kaggle/input/datasets/bogdanbuliakov/bebladii-planc-phase2-data/decoder/weights_fp16.pt",
                    "/kaggle/input/bebladii-planc-phase2-data/decoder/weights_fp16.pt",
                    "/kaggle/input/datasets/bogdanbuliakov/bebladii-planc-phase2-data/decoder/weights.pt",
                    "/kaggle/input/bebladii-planc-phase2-data/decoder/weights.pt",
                    os.path.join(project_root, "storage", "components", "decoder", "weights.pt"),
                    os.path.join(project_root, "BEBLaDII-plan\u0421-Phase2-Data", "decoder", "phase2_decoder_step_25000.pt"),
                ],
                search_roots,
            )
            wandb_mode = "online" if "WANDB_API_KEY" in os.environ else "disabled"
        elif is_colab:
            output_dir = "/content/output_phase3_alt"
            checkpoint_dir = "/content/checkpoints/phase3_alt"
            search_roots = [
                "/content/data/phase2",
                "/content/data/phase1",
                "/content/data",
                "/content",
                project_root,
            ]
            train_data_path = resolve_file_path(
                "train_phase2.parquet",
                [
                    "/content/data/phase2/data/train_phase2.parquet",
                    "/content/data/BEBLaDII-plan\u0421-Phase2-Data/data/train_phase2.parquet",
                    "/content/data/BEBLaDII-planC-Phase2-Data/data/train_phase2.parquet",
                    "/content/data/train_phase2.parquet",
                    "/content/data/train_phase6.parquet",
                ],
                search_roots,
            )
            val_data_path = resolve_file_path(
                "val_phase2.parquet",
                [
                    "/content/data/phase2/data/val_phase2.parquet",
                    "/content/data/BEBLaDII-plan\u0421-Phase2-Data/data/val_phase2.parquet",
                    "/content/data/BEBLaDII-planC-Phase2-Data/data/val_phase2.parquet",
                    "/content/data/val_phase2.parquet",
                    "/content/data/val_phase6.parquet",
                ],
                search_roots,
            )
            stopwords_path = resolve_file_path(
                "tekken_stopwords_mask.pt",
                [
                    "/content/data/phase1/data/tekken_stopwords_mask.pt",
                    "/content/data/BEBLaDII-plan\u0421-Phase1-Data/data/tekken_stopwords_mask.pt",
                    "/content/data/BEBLaDII-planC-Phase1-Data/data/tekken_stopwords_mask.pt",
                    "/content/data/tekken_stopwords_mask.pt",
                    os.path.join(project_root, "data", "plan C", "tekken_stopwords_mask.pt"),
                ],
                search_roots,
            )
            encoder_weights_path = resolve_file_path(
                "weights_emb_int8_fp16.pt",
                [
                    "/content/data/phase1/encoder/weights.pt",
                    "/content/data/phase1/encoder/weights_emb_int8_fp16.pt",
                    "/content/data/phase1/encoder/weights_fp16.pt",
                    "/content/data/BEBLaDII-plan\u0421-Phase1-Data/encoder/weights.pt",
                    "/content/data/BEBLaDII-plan\u0421-Phase1-Data/encoder/weights_emb_int8_fp16.pt",
                    "/content/data/BEBLaDII-planC-Phase1-Data/encoder/weights.pt",
                    os.path.join(project_root, "storage", "components", "encoder", "weights.pt"),
                ],
                search_roots,
            )
            decoder_weights_path = resolve_file_path(
                "phase2_decoder_step_25000.pt",
                [
                    "/content/data/phase2/decoder/phase2_decoder_step_25000.pt",
                    "/content/data/phase2/decoder/weights_fp16.pt",
                    "/content/data/BEBLaDII-plan\u0421-Phase2-Data/decoder/phase2_decoder_step_25000.pt",
                    "/content/data/BEBLaDII-planC-Phase2-Data/decoder/phase2_decoder_step_25000.pt",
                    os.path.join(project_root, "storage", "components", "decoder", "weights.pt"),
                ],
                search_roots,
            )
            wandb_mode = "online" if "WANDB_API_KEY" in os.environ else "disabled"
        else:
            output_dir = str(ALT_DIR / "output")
            checkpoint_dir = str(ALT_DIR / "checkpoints")
            # Приоритетно используем указанный пользователем датасет Phase 6, затем fallback на Phase 2
            train_data_path = resolve_file_path(
                "train_phase6.parquet",
                [
                    os.path.join(project_root, "BEBLaDII-planB-Phase6-Data", "phase 6", "data", "train_phase6.parquet"),
                    os.path.join(project_root, "BEBLaDII-plan\u0421-Phase2-Data", "data", "train_phase2.parquet"),
                ],
                [],
            )
            val_data_path = resolve_file_path(
                "val_phase6.parquet",
                [
                    os.path.join(project_root, "BEBLaDII-planB-Phase6-Data", "phase 6", "data", "val_phase6.parquet"),
                    os.path.join(project_root, "BEBLaDII-plan\u0421-Phase2-Data", "data", "val_phase2.parquet"),
                ],
                [],
            )
            stopwords_path = resolve_file_path(
                "tekken_stopwords_mask.pt",
                [
                    os.path.join(project_root, "data", "plan C", "tekken_stopwords_mask.pt"),
                    os.path.join(project_root, "BEBLaDII-plan\u0421-Phase1-Data", "data", "tekken_stopwords_mask.pt"),
                ],
                [],
            )
            encoder_weights_path = resolve_file_path(
                "weights.pt",
                [
                    os.path.join(project_root, "storage", "components", "encoder", "weights.pt"),
                    os.path.join(project_root, "BEBLaDII-plan\u0421-Phase1-Data", "encoder", "weights.pt"),
                    os.path.join(project_root, "BEBLaDII-plan\u0421-Phase1-Data", "encoder", "weights_emb_int8_fp16.pt"),
                    os.path.join(project_root, "BEBLaDII-plan\u0421-Phase1-Data", "encoder", "weights_int8.pt"),
                ],
                [],
            )
            decoder_weights_path = resolve_file_path(
                "weights.pt",
                [
                    os.path.join(project_root, "storage", "components", "decoder", "weights.pt"),
                    os.path.join(project_root, "BEBLaDII-plan\u0421-Phase2-Data", "decoder", "weights_fp16.pt"),
                    os.path.join(project_root, "BEBLaDII-plan\u0421-Phase2-Data", "decoder", "weights_int8.pt"),
                    os.path.join(project_root, "BEBLaDII-plan\u0421-Phase2-Data", "decoder", "phase2_decoder_step_25000.pt"),
                ],
                [],
            )
            wandb_mode = "disabled"

        sep_concept_path = os.path.join(project_root, "storage", "components", "sep_concept.pt")
        void_concept_path = os.path.join(project_root, "storage", "components", "void_concept.pt")

        if override_device == "cpu":
            device = torch.device("cpu")
        elif override_device == "cuda":
            device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
        else:
            device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

        if device.type == "cuda":
            if amp_dtype_str == "fp32":
                use_amp = False
                amp_dtype = torch.float32
                use_grad_scaler = False
            elif amp_dtype_str == "bf16" or (
                amp_dtype_str == "auto" and torch.cuda.is_bf16_supported()
            ):
                use_amp = True
                amp_dtype = torch.bfloat16
                use_grad_scaler = False
            else:
                # T4 (sm_75) и совместимые GPU: FP16 + GradScaler
                use_amp = True
                amp_dtype = torch.float16
                use_grad_scaler = True
        else:
            use_amp = bool(cpu_bf16)
            amp_dtype = torch.bfloat16 if cpu_bf16 else torch.float32
            use_grad_scaler = False

        num_workers = 2 if (is_kaggle or is_colab) else 0
        pin_memory = device.type == "cuda"

        if override_output_dir:
            output_dir = override_output_dir
        if override_checkpoint_dir:
            checkpoint_dir = override_checkpoint_dir

        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(checkpoint_dir, exist_ok=True)

        return cls(
            is_kaggle=is_kaggle,
            is_colab=is_colab,
            project_root=project_root,
            output_dir=output_dir,
            checkpoint_dir=checkpoint_dir,
            train_data_path=train_data_path,
            val_data_path=val_data_path,
            stopwords_path=stopwords_path,
            sep_concept_path=sep_concept_path,
            void_concept_path=void_concept_path,
            encoder_weights_path=encoder_weights_path,
            decoder_weights_path=decoder_weights_path,
            gcs_checkpoints_dir=gcs_checkpoints_dir,
            wandb_mode=wandb_mode,
            device=device,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
            use_grad_scaler=use_grad_scaler,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )


# %% 2. Поосевой 3-слотовый DCA-проброс (`PerAxisGRNv3`)
class PerAxisGRNv3(nn.Module):
    """
    Поосевой (per-axis, per-channel) DeepCrossAttention / GRN-v3 на фиксированный стек слотов:
    - До первого CA-слоя (`has_ca=False`): 2 слота `[x_in, x_prev]`.
    - После первого CA-слоя (`has_ca=True`): 3 слота `[x_in, h_ca, x_prev]`.

    Каждый из 8 базисных векторов (128d) взаимодействует СТРОГО сам с собой по слотам
    (без перемешивания между 8 осями):
      dyn[b, n, k, s] = SiLU( sum_d w[k, d] * RMSNorm_128(S)[b, n, k, d, s] )
      out[b, n, k, d] = sum_s S[b, n, k, d, s] * (b[k, d, s] + dyn[b, n, k, s])

    Инициализация: b[..., -1] = 1.0 (x_prev), остальные b = 0.0, w = 0.0.
    - При w = 0: SiLU(0) == 0 -> строгое тождество `out == x_prev` на шаге 0;
    - При w = 0: SiLU'(0) == 0.5 -> гарантированный ненулевой градиент по `w` с 1-го шага.
    """

    def __init__(self, num_axes: int = NUM_AXES, axis_dim: int = AXIS_DIM, has_ca: bool = True):
        super().__init__()
        self.num_axes = num_axes
        self.axis_dim = axis_dim
        self.has_ca = has_ca
        self.num_slots = 3 if has_ca else 2

        b_init = torch.zeros(num_axes, axis_dim, self.num_slots)
        b_init[..., -1] = 1.0  # Последний слот всегда x_prev -> строгое тождество на старте
        self.b = nn.Parameter(b_init)
        self.w = nn.Parameter(torch.zeros(num_axes, axis_dim))

    def forward(
        self,
        x_in: torch.Tensor,
        h_ca: Optional[torch.Tensor],
        x_prev: torch.Tensor,
    ) -> torch.Tensor:
        if self.has_ca:
            if h_ca is None:
                h_ca = torch.zeros_like(x_prev)
            stack = torch.stack([x_in, h_ca, x_prev], dim=-1)  # (B, N, K, D, 3)
        else:
            stack = torch.stack([x_in, x_prev], dim=-1)        # (B, N, K, D, 2)

        orig_dtype = x_prev.dtype
        s_f = stack.float()
        # RMSNorm вдоль 128d независимо для каждого слота и каждой оси
        s_norm = s_f * torch.rsqrt(s_f.pow(2).mean(dim=-2, keepdim=True) + 1e-5)
        # Поосевой (k in 0..7) input-dependent вес для каждого слота
        logits = torch.einsum("bnkds,kd->bnks", s_norm, self.w.float())
        dyn = F.silu(logits)
        weights = self.b.float().unsqueeze(0).unsqueeze(0) + dyn.unsqueeze(-2)
        out = (s_f * weights).sum(dim=-1)
        return out.to(orig_dtype)


def _repeat_adaln_stats_to_4096(
    stats: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Выравнивает размерность статистик AdaLN слоя (512 = 4*128 -> 4096 = 4*1024)
    повторением x8, сохраняя точное равенство `sigma_layer = mean(sqrt(var))` и полную
    совместимость с `compute_phase3_loss` и DataParallel/DDP gather.
    """
    sm, sm2, cnt = stats
    target = 4 * HIDDEN_SIZE
    d = sm.size(-1)
    if d == target:
        return sm, sm2, cnt
    rep = target // d
    return sm.repeat(1, rep), sm2.repeat(1, rep), cnt


def _safe_log_axis_norm(x: torch.Tensor) -> torch.Tensor:
    """Безопасный log1p(||x||_2) в float32 с +1e-8 под корнем (защита от NaN-градиента при x == 0, §3.4)."""
    return torch.log1p(torch.sqrt(x.float().pow(2).sum(dim=-1, keepdim=True) + 1e-8))


def _axis_rad_feat(x: torch.Tensor) -> torch.Tensor:
    """2D-радиусный признак оси [abs_ln, rel_ln] для Energy-Gated SwiGLU (§3.4)."""
    abs_ln = _safe_log_axis_norm(x)
    rel_ln = abs_ln - abs_ln.mean(dim=-2, keepdim=True)
    return torch.cat([abs_ln, rel_ln], dim=-1).to(x.dtype)


@torch.no_grad()
def _init_blockdiag_sphere(
    layer: SphereLinear,
    blocks: List[Tuple[Tuple[int, int], Tuple[int, int]]],
    alpha: float = 0.15,
    extra_out_range: Optional[Tuple[int, int]] = None,
    extra_out_scale: float = 0.10,
) -> None:
    """
    Блочно-диагональная инициализация SphereLinear по границам [96 sem | 16 syn | 16 pos] (§1):
    внутри каждого блока — ортогональная матрица с весом sqrt(1 - alpha^2),
    вне блоков — случайный cross-talk с весом alpha, с проекцией строк на единичную сферу.
    """
    M, N = int(layer.out_features), int(layer.in_features)
    dev = layer.q_weight.device
    dtype = layer.q_weight.dtype

    diag_w = math.sqrt(max(0.0, 1.0 - float(alpha) ** 2))
    W_blk = torch.zeros(M, N, dtype=torch.float32)
    mask_blk = torch.zeros(M, N, dtype=torch.bool)
    for (o0, o1), (i0, i1) in blocks:
        m_b, n_b = o1 - o0, i1 - i0
        mat = torch.empty(m_b, n_b, dtype=torch.float32)
        nn.init.orthogonal_(mat)
        # Нормируем строки блока до единичной нормы (при m_b > n_b orthogonal_ даёт норму < 1)
        mat = F.normalize(mat, p=2, dim=-1, eps=1e-8)
        W_blk[o0:o1, i0:i1] = mat
        mask_blk[o0:o1, i0:i1] = True

    W_off = torch.randn(M, N, dtype=torch.float32)
    W_off = W_off.masked_fill(mask_blk, 0.0)
    off_norms = W_off.norm(p=2, dim=-1, keepdim=True)
    has_off = off_norms > 1e-8
    W_off = torch.where(has_off, W_off / off_norms.clamp(min=1e-8), torch.zeros_like(W_off))

    has_blk = mask_blk.any(dim=-1, keepdim=True)
    W = torch.where(has_blk, diag_w * W_blk + float(alpha) * W_off, W_off)
    # Если строка полностью без блока и без off (краевой случай), используем случайный единичный вектор
    row_n = W.norm(p=2, dim=-1, keepdim=True)
    W = torch.where(row_n > 1e-8, W / row_n.clamp(min=1e-8), F.normalize(torch.randn(M, N), p=2, dim=-1, eps=1e-8))

    layer.q_weight.data.copy_(W.to(device=dev, dtype=dtype))
    if extra_out_range is not None:
        r0, r1 = extra_out_range
        layer.row_scale.data[r0:r1].mul_(float(extra_out_scale))


def _apply_cell_rope_to_vectors(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """
    Применяет RoPE с ОДИНАКОВЫМ позиционным углом клетки i ко всем K=8 векторам этой клетки.
    x: (B, H, N, K, d_h); cos/sin: (N, d_h) или батчевые (B, N, d_h) для правого выравнивания промпта (§4).
    """
    if cos.ndim == 2:
        cos_b = cos.to(dtype=x.dtype).view(1, 1, x.shape[2], 1, x.shape[4])
        sin_b = sin.to(dtype=x.dtype).view(1, 1, x.shape[2], 1, x.shape[4])
    else:
        cos_b = cos.to(dtype=x.dtype).view(x.shape[0], 1, x.shape[2], 1, x.shape[4])
        sin_b = sin.to(dtype=x.dtype).view(x.shape[0], 1, x.shape[2], 1, x.shape[4])
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    rot = torch.cat((-x2, x1), dim=-1)
    return (x * cos_b) + (rot * sin_b)


def _get_right_aligned_prompt_rope(
    rope_grass: RotaryEmbedding128,
    x: torch.Tensor,
    prompt_valid_mask: Optional[torch.Tensor],
    rope_offset: int = N_PROMPT,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Правое выравнивание RoPE-позиций промпта вплотную к SEP (§4):
    реальные клетки 0..L_p-1 получают позиции (rope_offset - L_p)..(rope_offset - 1),
    т.е. последний токен промпта всегда на позиции 63, SEP на 64, ответ с 65 (инвариантно к Dynamic Crop!).
    """
    N_p = x.shape[1]
    max_pos = max(int(rope_offset), N_p)
    cos_all, sin_all = rope_grass(x, max_pos)
    if prompt_valid_mask is None:
        return cos_all[:N_p], sin_all[:N_p]
    L_p = prompt_valid_mask.long().sum(dim=-1, keepdim=True).clamp(min=1, max=max_pos)  # (B, 1)
    shift = max_pos - L_p
    pos_p = (torch.arange(N_p, device=x.device).unsqueeze(0) + shift).clamp(0, max_pos - 1)  # (B, N_p)
    return cos_all[pos_p], sin_all[pos_p]


class PHMLinear(nn.Module):
    """
    Факторизованный 2D-линейный слой над ячейкой X in R^{K_in x D_in}:
        Y = sum_{m=1..r} A_m @ X @ F_m^T  in R^{K_out x D_out}
    Вычисляется за 2 плотных GEMM, полностью совместим со SphereLinear, OrthMuon и EMA.
    """

    def __init__(
        self,
        in_axes: int = NUM_AXES,
        in_dim: int = AXIS_DIM,
        out_axes: int = NUM_AXES,
        out_dim: int = AXIS_DIM,
        rank: int = 4,
        cross_alpha: float = 0.25,
    ):
        super().__init__()
        self.in_axes = int(in_axes)
        self.in_dim = int(in_dim)
        self.out_axes = int(out_axes)
        self.out_dim = int(out_dim)
        self.rank = int(rank)
        self.in_features = self.in_axes * self.in_dim
        self.out_features = self.out_axes * self.out_dim

        self.f_proj = SphereLinear(self.in_dim, self.rank * self.out_dim, bias=False)
        self.axis_mix = nn.Parameter(torch.empty(self.out_axes, self.in_axes * self.rank))
        self._init_axis_mix(cross_alpha=cross_alpha)

    @torch.no_grad()
    def _init_axis_mix(self, cross_alpha: float = 0.25) -> None:
        A = torch.zeros(self.out_axes, self.in_axes, self.rank, dtype=torch.float32)
        if self.rank == 1 or cross_alpha <= 0.0:
            if self.out_axes == self.in_axes:
                A[:, :, 0] = torch.eye(self.out_axes, dtype=torch.float32)
            else:
                nn.init.orthogonal_(A[:, :, 0])
        else:
            main_w = math.sqrt(max(0.0, 1.0 - cross_alpha ** 2))
            if self.out_axes == self.in_axes:
                A[:, :, 0] = main_w * torch.eye(self.out_axes, dtype=torch.float32)
            else:
                nn.init.orthogonal_(A[:, :, 0])
                A[:, :, 0].mul_(main_w)
            noise = torch.randn(self.out_axes, self.in_axes, self.rank - 1, dtype=torch.float32)
            noise_norm = noise.flatten(1).norm(p=2, dim=-1, keepdim=True).clamp(min=1e-6).view(self.out_axes, 1, 1)
            A[:, :, 1:] = (noise / noise_norm) * cross_alpha
        self.axis_mix.copy_(A.reshape(self.out_axes, self.in_axes * self.rank))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        was_3d = x.ndim == 3
        if was_3d:
            B, N, _ = x.shape
            x4 = x.view(B, N, self.in_axes, self.in_dim)
        else:
            B, N, _, _ = x.shape
            x4 = x

        h = self.f_proj(x4)
        h_mat = h.reshape(B * N, self.in_axes * self.rank, self.out_dim)
        a_mat = self.axis_mix.to(dtype=h_mat.dtype)
        y4 = torch.matmul(a_mat, h_mat).view(B, N, self.out_axes, self.out_dim)
        if was_3d:
            return y4.reshape(B, N, self.out_features)
        return y4


class GrassmannianOutputHeadV2(nn.Module):
    """
    EDM-подобная поосевая выходная голова Phase 3 Alt v2 (§2.2):
    - Аналитическая Винеровская база c_skip_base(t_k), c_out_base(t_k) по буферу axis_sigma (8,) и SIGMA_NOISE;
    - Обучаемые per-axis `lambda_keep` (bias -3.0, защита чистых якорей t_i=0 без оракула t_local)
      и `out_gain_mod` в AxisBlockAdaLN(num_mods=2, extra_dim=16);
    - Компактный PHMLinear(8, 128, 8, 128, rank=8) со стартовым output_gain=0.1 (~170K вместо 1.57M).
    """

    def __init__(
        self,
        cond_dim: int = 256,
        adaln_bottleneck_r: int = 64,
        axis_sigma: Tuple[float, ...] = DEFAULT_AXIS_SIGMA,
        sigma_noise: float = SIGMA_NOISE,
        axis_shift_delta: float = 0.35,
        phm_rank: int = 8,
        keep_bias: float = -3.0,
        output_gain_init: float = 0.1,
    ):
        super().__init__()
        self.sigma_noise = float(sigma_noise)
        self.axis_shift_delta = float(axis_shift_delta)
        self.keep_bias = float(keep_bias)
        self.register_buffer("axis_sigma", torch.tensor(list(axis_sigma), dtype=torch.float32), persistent=True)

        self.norm = RMSNorm(AXIS_DIM)
        self.adaln_out = AxisBlockAdaLN(
            cond_dim=cond_dim,
            num_mods=2,
            bottleneck_r=adaln_bottleneck_r,
            gate_indices=(),
            extra_dim=2 * NUM_AXES,
        )
        self.out_proj = PHMLinear(
            in_axes=NUM_AXES,
            in_dim=AXIS_DIM,
            out_axes=NUM_AXES,
            out_dim=AXIS_DIM,
            rank=int(phm_rank),
            cross_alpha=0.25,
        )
        self.output_gain = nn.Parameter(torch.full((NUM_AXES, 1), float(output_gain_init)))

    def forward(
        self,
        x_ans: torch.Tensor,
        V_t: torch.Tensor,
        t_mat: torch.Tensor,
        c: torch.Tensor,
    ) -> torch.Tensor:
        B, N, K, D = V_t.shape
        x4 = x_ans.view(B, N, K, D) if x_ans.ndim == 3 else x_ans
        (shift_out, scale_out), extra = self.adaln_out(c, x4.dtype)
        keep_logit, out_gain_mod = extra.chunk(2, dim=-1)  # каждый (B, N, 8)

        h = self.norm(x4) * (1.0 + scale_out) + shift_out
        delta = self.out_proj(h).float() * self.output_gain.float().view(1, 1, K, 1)

        t_bar = ConditionEmbedder.extract_t_global(t_mat, B, N)  # (B, N)
        t_k = compute_axis_t(t_bar, delta=self.axis_shift_delta, num_axes=K)  # (B, N, 8)
        s_k = self.axis_sigma.to(device=V_t.device, dtype=torch.float32).view(1, 1, K)
        s_n = self.sigma_noise

        denom_sq = ((1.0 - t_k) * s_k) ** 2 + (t_k * s_n) ** 2 + 1e-12
        c_skip_base = (1.0 - t_k) * (s_k ** 2) / denom_sq
        c_out_base = (t_k * s_k * s_n) / torch.sqrt(denom_sq)

        lam_keep = torch.sigmoid(keep_logit.float() + self.keep_bias)
        c_skip = c_skip_base + (1.0 - c_skip_base) * lam_keep
        c_out = c_out_base * (1.0 - lam_keep) * (1.0 + 0.5 * torch.tanh(out_gain_mod.float()))

        if N > 0:
            # Точное тождество на ячейке 0 (SEP) без оракульного t_local
            sep_mask = torch.zeros((1, N, 1), device=V_t.device, dtype=torch.bool)
            sep_mask[:, 0, :] = True
            c_skip = torch.where(sep_mask, torch.ones_like(c_skip), c_skip)
            c_out = torch.where(sep_mask, torch.zeros_like(c_out), c_out)

        V_0_raw = c_skip.unsqueeze(-1) * V_t.float() + c_out.unsqueeze(-1) * delta
        return clamp_to_unit_ball(V_0_raw)


# %% 3. Блоки Грассманианового внимания в R^128 и Full-1024 внимания
_SEM_SYN_POS_BLOCKS_128: List[Tuple[Tuple[int, int], Tuple[int, int]]] = [
    ((0, 96), (0, 96)),
    ((96, 112), (96, 112)),
    ((112, 128), (112, 128)),
]
_SEM_SYN_BLOCKS_112: List[Tuple[Tuple[int, int], Tuple[int, int]]] = [
    ((0, 96), (0, 96)),
    ((96, 112), (96, 112)),
]


class GrassmannianPromptAdapterLayer(nn.Module):
    """
    Один слой легкого Грассманианового PromptAdapter в R^128:
    Full векторное внимание по всем 8*N_p базисным векторам промпта (общие 128x128 веса)
    + Shared Axis-wise (Energy-Gated) SwiGLU FFN + LayerScale.
    """

    def __init__(
        self,
        axis_dim: int = AXIS_DIM,
        ffn_dim: int = 512,
        num_sub_heads: int = 4,
        init_layer_scale: float = 0.02,
        use_energy_gate: bool = False,
        blockdiag_alpha: float = 0.0,
    ):
        super().__init__()
        self.axis_dim = axis_dim
        self.num_sub_heads = num_sub_heads
        self.sub_head_dim = axis_dim // num_sub_heads
        self.use_energy_gate = bool(use_energy_gate)

        self.attn_norm = RMSNorm(axis_dim)
        self.norm_emb = nn.Linear(1, axis_dim)
        nn.init.zeros_(self.norm_emb.weight)
        nn.init.zeros_(self.norm_emb.bias)

        self.q_proj = SphereLinear(axis_dim, axis_dim, bias=False)
        self.kv_proj = SphereLinear(axis_dim, axis_dim, bias=False)
        self.o_proj = SphereLinear(axis_dim, axis_dim, bias=False)
        if blockdiag_alpha > 0.0 and axis_dim == 128:
            _init_blockdiag_sphere(self.q_proj, _SEM_SYN_POS_BLOCKS_128, alpha=blockdiag_alpha)
            _init_blockdiag_sphere(self.kv_proj, _SEM_SYN_POS_BLOCKS_128, alpha=blockdiag_alpha)
            _init_blockdiag_sphere(self.o_proj, _SEM_SYN_POS_BLOCKS_128, alpha=blockdiag_alpha)

        self.q_norm = PerHeadRMSNorm(num_sub_heads, self.sub_head_dim)
        self.k_norm = PerHeadRMSNorm(num_sub_heads, self.sub_head_dim)
        self.v_gate = nn.Parameter(torch.ones(1, num_sub_heads, 1, self.sub_head_dim))

        self.mlp_norm = RMSNorm(axis_dim)
        self.gate_proj = SphereLinear(axis_dim, ffn_dim, bias=False)
        self.up_proj = SphereLinear(axis_dim, ffn_dim, bias=False)
        self.down_proj = SphereLinear(ffn_dim, axis_dim, bias=False)
        if self.use_energy_gate:
            self.w_rad: Optional[nn.Linear] = nn.Linear(2, ffn_dim)
            nn.init.zeros_(self.w_rad.weight)
            nn.init.zeros_(self.w_rad.bias)
        else:
            self.w_rad = None

        self.ls_attn = nn.Parameter(torch.full((axis_dim,), init_layer_scale))
        self.ls_mlp = nn.Parameter(torch.full((axis_dim,), init_layer_scale))

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # x: (B, N_p, K, 128)
        B, N_p, K, D = x.shape
        H, dh = self.num_sub_heads, self.sub_head_dim

        # Сохраняем информацию об энергии оси ||v_k|| перед RMSNorm (O(8)-эквивариантно, без NaN при x==0)
        log_norm = _safe_log_axis_norm(x).to(x.dtype)
        h = self.attn_norm(x) + self.norm_emb(log_norm)

        q = self.q_proj(h).view(B, N_p, K, H, dh).permute(0, 3, 1, 2, 4)
        u = self.kv_proj(h).view(B, N_p, K, H, dh).permute(0, 3, 1, 2, 4)

        q = self.q_norm(q.reshape(B, H, N_p * K, dh)).view(B, H, N_p, K, dh)
        k = self.k_norm(u.reshape(B, H, N_p * K, dh)).view(B, H, N_p, K, dh)
        v = (u.reshape(B, H, N_p * K, dh) * self.v_gate.to(u.dtype))  # V без RoPE

        q = _apply_cell_rope_to_vectors(q, cos, sin).reshape(B, H, N_p * K, dh)
        k = _apply_cell_rope_to_vectors(k, cos, sin).reshape(B, H, N_p * K, dh)

        attn_out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=0.0, is_causal=False
        )
        attn_out = attn_out.view(B, H, N_p, K, dh).permute(0, 2, 3, 1, 4).reshape(B, N_p, K, D)
        x = x + self.ls_attn.to(x.dtype) * self.o_proj(attn_out)

        h_mlp = self.mlp_norm(x)
        gate_pre = self.gate_proj(h_mlp)
        if self.w_rad is not None:
            gate_pre = gate_pre + self.w_rad(_axis_rad_feat(x))
        gated = _clamp_swiglu(gate_pre, self.up_proj(h_mlp))
        mlp_out = _clamp_fp16_safe(self.down_proj(gated))
        x = x + self.ls_mlp.to(x.dtype) * mlp_out
        return x


class GrassmannianPromptAdapter(nn.Module):
    """2-слойный Грассманианов контекстуализатор чистого промпта в R^128 (~0.5M вместо 23.6M)."""

    def __init__(
        self,
        num_layers: int = 2,
        axis_dim: int = AXIS_DIM,
        ffn_dim: int = 512,
        num_sub_heads: int = 4,
        init_layer_scale: float = 0.02,
        prompt_right_align: bool = False,
        rope_offset: int = N_PROMPT,
        use_energy_gate: bool = False,
        blockdiag_alpha: float = 0.0,
    ):
        super().__init__()
        self.prompt_right_align = bool(prompt_right_align)
        self.rope_offset = int(rope_offset)
        self.layers = nn.ModuleList(
            [
                GrassmannianPromptAdapterLayer(
                    axis_dim=axis_dim,
                    ffn_dim=ffn_dim,
                    num_sub_heads=num_sub_heads,
                    init_layer_scale=init_layer_scale,
                    use_energy_gate=use_energy_gate,
                    blockdiag_alpha=blockdiag_alpha,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(
        self,
        V_prompt: torch.Tensor,
        rope_grass: RotaryEmbedding128,
        prompt_valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # V_prompt: (B, N_p, 8, 128) -> x: (B, N_p, 8, 128)
        B, N_p, K, _ = V_prompt.shape
        x = (V_prompt.float() / SIGMA_NOISE).to(V_prompt.dtype)
        if self.prompt_right_align and prompt_valid_mask is not None:
            cos, sin = _get_right_aligned_prompt_rope(
                rope_grass, x, prompt_valid_mask, rope_offset=self.rope_offset
            )
        else:
            cos, sin = rope_grass(x, N_p)

        attn_mask = None
        if prompt_valid_mask is not None:
            safe_mask = prompt_valid_mask.clone()
            empty_rows = ~safe_mask.any(dim=-1)
            if empty_rows.any():
                safe_mask[empty_rows, 0] = True
            vec_mask = safe_mask.unsqueeze(-1).expand(B, N_p, K).reshape(B, N_p * K)
            attn_mask = torch.zeros(B, 1, 1, N_p * K, device=x.device, dtype=x.dtype)
            attn_mask = attn_mask.masked_fill(~vec_mask[:, None, None, :], -10000.0)

        for layer in self.layers:
            x = layer(x, cos, sin, attn_mask=attn_mask)
        return x


class GrassmannianSABlock(nn.Module):
    """
    Блок Грассманианового векторного внимания в R^128:
    - Вход: стек `[x_in, h_ca, x_prev]` формы `(B, N, 8, 128)` -> `dca_q` и `dca_kv` (PerAxisGRNv3).
    - Поддерживает v1 (4x32d + Linear AdaLN) и v2 (8x16d [6 sem | 1 syn | 1 pos] + блочно-диагональный
      старт + AxisBlockAdaLN D2 r=64 + Energy-Gated SwiGLU).
    """

    def __init__(
        self,
        axis_dim: int = AXIS_DIM,
        ffn_dim: int = 512,
        num_sub_heads: int = 4,
        local_radius: Optional[int] = 6,
        has_ca: bool = True,
        cond_dim: int = 256,
        adaln_type: str = "linear",
        adaln_bottleneck_r: int = 64,
        use_energy_gate: bool = False,
        blockdiag_alpha: float = 0.0,
    ):
        super().__init__()
        self.axis_dim = axis_dim
        self.num_sub_heads = num_sub_heads
        self.sub_head_dim = axis_dim // num_sub_heads
        self.local_radius = local_radius
        self.adaln_type = adaln_type
        self.adaln_bottleneck_r = int(adaln_bottleneck_r)
        self.use_energy_gate = bool(use_energy_gate)

        self.dca_q = PerAxisGRNv3(NUM_AXES, axis_dim, has_ca=has_ca)
        self.dca_kv = PerAxisGRNv3(NUM_AXES, axis_dim, has_ca=has_ca)

        self.attn_norm_q = RMSNorm(axis_dim)
        self.attn_norm_kv = RMSNorm(axis_dim)
        self.norm_emb_q = nn.Linear(1, axis_dim)
        self.norm_emb_kv = nn.Linear(1, axis_dim)
        nn.init.zeros_(self.norm_emb_q.weight)
        nn.init.zeros_(self.norm_emb_q.bias)
        nn.init.zeros_(self.norm_emb_kv.weight)
        nn.init.zeros_(self.norm_emb_kv.bias)

        self.q_proj = SphereLinear(axis_dim, axis_dim, bias=False)
        self.kv_proj = SphereLinear(axis_dim, axis_dim, bias=False)
        self.o_proj = SphereLinear(axis_dim, axis_dim, bias=False)
        if blockdiag_alpha > 0.0 and axis_dim == 128:
            _init_blockdiag_sphere(self.q_proj, _SEM_SYN_POS_BLOCKS_128, alpha=blockdiag_alpha)
            _init_blockdiag_sphere(self.kv_proj, _SEM_SYN_POS_BLOCKS_128, alpha=blockdiag_alpha)
            _init_blockdiag_sphere(self.o_proj, _SEM_SYN_POS_BLOCKS_128, alpha=blockdiag_alpha)

        self.q_norm = PerHeadRMSNorm(num_sub_heads, self.sub_head_dim)
        self.k_norm = PerHeadRMSNorm(num_sub_heads, self.sub_head_dim)
        self.v_gate = nn.Parameter(torch.ones(1, num_sub_heads, 1, self.sub_head_dim))

        self.mlp_norm = RMSNorm(axis_dim)
        self.gate_proj = SphereLinear(axis_dim, ffn_dim, bias=False)
        self.up_proj = SphereLinear(axis_dim, ffn_dim, bias=False)
        self.down_proj = SphereLinear(ffn_dim, axis_dim, bias=False)
        if self.use_energy_gate:
            self.w_rad: Optional[nn.Linear] = nn.Linear(2, ffn_dim)
            nn.init.zeros_(self.w_rad.weight)
            nn.init.zeros_(self.w_rad.bias)
        else:
            self.w_rad = None

        if adaln_type == "axis_block":
            self.adaln_proj: nn.Module = AxisBlockAdaLN(
                cond_dim=cond_dim,
                num_mods=6,
                bottleneck_r=self.adaln_bottleneck_r,
                gate_indices=(2, 5),
                gate_bias=0.02,
            )
        else:
            self.adaln_proj = nn.Linear(cond_dim, 6 * axis_dim)
            _init_soft_gate_adaln(self.adaln_proj, axis_dim, gate_bias=0.02)

        if local_radius is not None:
            self.register_buffer(
                "win_mask_default",
                self._build_window_mask(N_CANVAS, NUM_AXES, local_radius, torch.device("cpu")),
                persistent=False,
            )
        else:
            self.register_buffer("win_mask_default", None, persistent=False)

    def _compute_adaln_mods(
        self, c: torch.Tensor, out_dtype: torch.dtype, m_active: torch.Tensor
    ) -> Tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ]:
        B, N, _ = c.shape
        if isinstance(self.adaln_proj, AxisBlockAdaLN):
            s_msa, sc_msa, g_msa, s_mlp, sc_mlp, g_mlp = self.adaln_proj(c, out_dtype)
            M = torch.cat([s_msa, sc_msa, s_mlp, sc_mlp], dim=-1).reshape(B, N, 4 * HIDDEN_SIZE)
            stats = _compute_adaln_stats(M, m_active)
            return s_msa, sc_msa, g_msa, s_mlp, sc_mlp, g_mlp, stats
        mods = self.adaln_proj(c.to(self.adaln_proj.weight.dtype)).to(out_dtype)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mods.chunk(6, dim=-1)
        M = torch.cat([shift_msa, scale_msa, shift_mlp, scale_mlp], dim=-1)
        stats = _repeat_adaln_stats_to_4096(_compute_adaln_stats(M, m_active))
        return (
            shift_msa.unsqueeze(2), scale_msa.unsqueeze(2), gate_msa.unsqueeze(2),
            shift_mlp.unsqueeze(2), scale_mlp.unsqueeze(2), gate_mlp.unsqueeze(2),
            stats,
        )

    @staticmethod
    def _build_window_mask(
        N: int,
        K: int,
        r: int,
        device: torch.device,
    ) -> torch.Tensor:
        """
        Маска (1, 1, N, 1, (2*r + 2) * K) в float32:
        - Первые (2*r + 1)*K позиций: валидные клетки j = i + w - r in [0, N-1].
        - Последние K позиций (глобальный якорь SEP, j=0): открыты строго для i > r,
          чтобы не дублировать SEP для клеток i <= r (где j=0 уже внутри окна).
        """
        W = 2 * r + 1
        cell_i = torch.arange(N, device=device).unsqueeze(1)             # (N, 1)
        win_off = torch.arange(-r, r + 1, device=device).unsqueeze(0)    # (1, W)
        j_idx = cell_i + win_off                                         # (N, W)
        valid_win = (j_idx >= 0) & (j_idx < N)                           # (N, W)
        valid_sep = (cell_i > r)                                         # (N, 1)
        valid_cells = torch.cat([valid_win, valid_sep], dim=1)           # (N, W + 1)
        valid_vecs = valid_cells.unsqueeze(-1).expand(N, W + 1, K).reshape(1, 1, N, 1, (W + 1) * K)
        mask = torch.zeros_like(valid_vecs, dtype=torch.float32)
        return mask.masked_fill(~valid_vecs, -10000.0)

    def _local_window_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> torch.Tensor:
        """
        Явное локальное Грассманово внимание (B, H, N, K, dh):
        каждый из K=8 векторов клетки i видит все (2*r + 1)*K соседних векторов + K векторов SEP.
        """
        B, H, N, K, dh = q.shape
        r = int(self.local_radius)
        W = 2 * r + 1

        # Паддинг по оси N на r слева и справа + unfold в окна длины W
        k_pad = F.pad(k, (0, 0, 0, 0, r, r))  # (B, H, N + 2r, K, dh)
        v_pad = F.pad(v, (0, 0, 0, 0, r, r))
        k_win = k_pad.unfold(dimension=2, size=W, step=1).permute(0, 1, 2, 5, 3, 4).reshape(B, H, N, W * K, dh)
        v_win = v_pad.unfold(dimension=2, size=W, step=1).permute(0, 1, 2, 5, 3, 4).reshape(B, H, N, W * K, dh)

        # Добавляем глобальный якорь SEP (клетка 0)
        k_sep = k[:, :, 0:1, :, :].expand(B, H, N, K, dh)
        v_sep = v[:, :, 0:1, :, :].expand(B, H, N, K, dh)
        k_all = torch.cat([k_win, k_sep], dim=3)  # (B, H, N, (W+1)*K, dh)
        v_all = torch.cat([v_win, v_sep], dim=3)

        if self.win_mask_default is not None and N == N_CANVAS and K == NUM_AXES:
            win_mask = self.win_mask_default.to(device=q.device)
        else:
            win_mask = self._build_window_mask(N, K, r, q.device)

        scores = torch.matmul(q.float(), k_all.float().transpose(-2, -1)) / math.sqrt(dh)
        scores = scores + win_mask
        probs = F.softmax(scores, dim=-1).to(v_all.dtype)
        return torch.matmul(probs, v_all)  # (B, H, N, K, dh)

    def forward(
        self,
        x_in: torch.Tensor,
        h_ca: Optional[torch.Tensor],
        x_prev: torch.Tensor,
        c: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        m_active: torch.Tensor,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        B, N, K, D = x_prev.shape
        H, dh = self.num_sub_heads, self.sub_head_dim

        s_msa, sc_msa, g_msa, s_mlp, sc_mlp, g_mlp, stats = self._compute_adaln_mods(c, x_prev.dtype, m_active)

        # 3-слотовый поосевой DCA: отдельные композиции для Q и Shared KV
        x_q = self.dca_q(x_in, h_ca, x_prev)
        x_kv = self.dca_kv(x_in, h_ca, x_prev)

        ln_q = _safe_log_axis_norm(x_q).to(x_q.dtype)
        ln_kv = _safe_log_axis_norm(x_kv).to(x_kv.dtype)
        h_q = (self.attn_norm_q(x_q) + self.norm_emb_q(ln_q)) * (1.0 + sc_msa) + s_msa
        h_kv = (self.attn_norm_kv(x_kv) + self.norm_emb_kv(ln_kv)) * (1.0 + sc_msa) + s_msa

        q = self.q_proj(h_q).view(B, N, K, H, dh).permute(0, 3, 1, 2, 4)
        u = self.kv_proj(h_kv).view(B, N, K, H, dh).permute(0, 3, 1, 2, 4)

        q = self.q_norm(q.reshape(B, H, N * K, dh)).view(B, H, N, K, dh)
        k = self.k_norm(u.reshape(B, H, N * K, dh)).view(B, H, N, K, dh)
        v_flat = u.reshape(B, H, N * K, dh) * self.v_gate.to(u.dtype)

        q = _apply_cell_rope_to_vectors(q, cos, sin)
        k = _apply_cell_rope_to_vectors(k, cos, sin)

        if self.local_radius is not None:
            v = v_flat.view(B, H, N, K, dh)
            attn_out = self._local_window_attention(q, k, v)
        else:
            q_f = q.reshape(B, H, N * K, dh)
            k_f = k.reshape(B, H, N * K, dh)
            attn_out = F.scaled_dot_product_attention(
                q_f, k_f, v_flat, attn_mask=None, dropout_p=0.0, is_causal=False
            ).view(B, H, N, K, dh)

        attn_out = attn_out.permute(0, 2, 3, 1, 4).reshape(B, N, K, D)
        x = x_prev + g_msa * self.o_proj(attn_out)

        h_mlp = self.mlp_norm(x) * (1.0 + sc_mlp) + s_mlp
        gate_pre = self.gate_proj(h_mlp)
        if self.w_rad is not None:
            gate_pre = gate_pre + self.w_rad(_axis_rad_feat(x))
        gated = _clamp_swiglu(gate_pre, self.up_proj(h_mlp))
        mlp_out = _clamp_fp16_safe(self.down_proj(gated))
        x = x + g_mlp * mlp_out
        return x, stats


class GrassmannianCABlock(nn.Module):
    """
    Грассманианов блок Cross-Attention на промпт в R^128 (v1: 4x32d=128d; v2: 7x16d=112d без pos):
    - Кэширование (k_full, v_p, attn_mask) промпта до цикла диффузии (§7.1);
    - Пропуск вычислений на безусловной ветке при инференсе и в 2B-батчевом CFG (§§7.2–7.3);
    - Правое выравнивание RoPE-позиций промпта вплотную к SEP (§4);
    - AxisBlockAdaLN D2 r=64 (§3.3) и Energy-Gated Cross-Gated SwiGLU (§3.4, 100% физическая изоляция CFG).
    """

    def __init__(
        self,
        axis_dim: int = AXIS_DIM,
        ffn_dim: int = 512,
        num_sub_heads: int = 4,
        qk_dim: Optional[int] = None,
        rope_offset: int = N_PROMPT,
        has_ca: bool = False,
        cond_dim: int = 256,
        prompt_right_align: bool = False,
        adaln_type: str = "linear",
        adaln_bottleneck_r: int = 64,
        use_energy_gate: bool = False,
        blockdiag_alpha: float = 0.0,
    ):
        super().__init__()
        self.axis_dim = int(axis_dim)
        self.qk_dim = int(axis_dim if qk_dim is None else qk_dim)
        self.num_sub_heads = int(num_sub_heads)
        if self.qk_dim % self.num_sub_heads != 0:
            raise ValueError(f"qk_dim={self.qk_dim} не делится на num_sub_heads={self.num_sub_heads}")
        self.sub_head_dim = self.qk_dim // self.num_sub_heads
        self.rope_offset = int(rope_offset)
        self.prompt_right_align = bool(prompt_right_align)
        self.adaln_type = adaln_type
        self.adaln_bottleneck_r = int(adaln_bottleneck_r)
        self.use_energy_gate = bool(use_energy_gate)

        self.dca_q = PerAxisGRNv3(NUM_AXES, axis_dim, has_ca=has_ca)

        self.ca_norm = RMSNorm(axis_dim)
        self.prompt_norm = RMSNorm(axis_dim)
        self.norm_emb_q = nn.Linear(1, axis_dim)
        nn.init.zeros_(self.norm_emb_q.weight)
        nn.init.zeros_(self.norm_emb_q.bias)

        self.q_proj = SphereLinear(self.qk_dim, self.qk_dim, bias=False)
        self.kv_proj = SphereLinear(self.qk_dim, self.qk_dim, bias=False)
        self.o_proj = SphereLinear(self.qk_dim, self.axis_dim, bias=False)
        if blockdiag_alpha > 0.0:
            if self.qk_dim == 112:
                _init_blockdiag_sphere(self.q_proj, _SEM_SYN_BLOCKS_112, alpha=blockdiag_alpha)
                _init_blockdiag_sphere(self.kv_proj, _SEM_SYN_BLOCKS_112, alpha=blockdiag_alpha)
                _init_blockdiag_sphere(
                    self.o_proj,
                    _SEM_SYN_BLOCKS_112,
                    alpha=blockdiag_alpha,
                    extra_out_range=(112, 128),
                    extra_out_scale=0.10,
                )
            elif self.qk_dim == 128:
                _init_blockdiag_sphere(self.q_proj, _SEM_SYN_POS_BLOCKS_128, alpha=blockdiag_alpha)
                _init_blockdiag_sphere(self.kv_proj, _SEM_SYN_POS_BLOCKS_128, alpha=blockdiag_alpha)
                _init_blockdiag_sphere(self.o_proj, _SEM_SYN_POS_BLOCKS_128, alpha=blockdiag_alpha)

        self.q_norm = PerHeadRMSNorm(self.num_sub_heads, self.sub_head_dim)
        self.k_norm = PerHeadRMSNorm(self.num_sub_heads, self.sub_head_dim)
        self.v_gate = nn.Parameter(torch.ones(1, self.num_sub_heads, 1, self.sub_head_dim))

        # Zero-Vector Attention Sink (без RoPE, v_sink == 0)
        self.k_sink = nn.Parameter(torch.randn(1, self.num_sub_heads, 1, self.sub_head_dim) * 0.02)

        self.mlp_norm = RMSNorm(axis_dim)
        self.gate_proj = SphereLinear(axis_dim, ffn_dim, bias=False)
        self.w_canvas_gate = SphereLinear(axis_dim, ffn_dim, bias=False)
        self.up_proj = SphereLinear(axis_dim, ffn_dim, bias=False)
        self.down_proj = SphereLinear(ffn_dim, axis_dim, bias=False)
        if self.use_energy_gate:
            self.w_rad: Optional[nn.Linear] = nn.Linear(2, ffn_dim)
            nn.init.zeros_(self.w_rad.weight)
            nn.init.zeros_(self.w_rad.bias)
        else:
            self.w_rad = None

        if adaln_type == "axis_block":
            self.adaln_proj: nn.Module = AxisBlockAdaLN(
                cond_dim=cond_dim,
                num_mods=6,
                bottleneck_r=self.adaln_bottleneck_r,
                gate_indices=(2, 5),
                gate_bias=0.02,
            )
        else:
            self.adaln_proj = nn.Linear(cond_dim, 6 * axis_dim)
            _init_soft_gate_adaln(self.adaln_proj, axis_dim, gate_bias=0.02)

    def _compute_adaln_mods(
        self, c: torch.Tensor, out_dtype: torch.dtype, m_active: torch.Tensor
    ) -> Tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ]:
        B, N, _ = c.shape
        if isinstance(self.adaln_proj, AxisBlockAdaLN):
            s_ca, sc_ca, g_ca, s_mlp, sc_mlp, g_mlp = self.adaln_proj(c, out_dtype)
            M = torch.cat([s_ca, sc_ca, s_mlp, sc_mlp], dim=-1).reshape(B, N, 4 * HIDDEN_SIZE)
            stats = _compute_adaln_stats(M, m_active)
            return s_ca, sc_ca, g_ca, s_mlp, sc_mlp, g_mlp, stats
        mods = self.adaln_proj(c.to(self.adaln_proj.weight.dtype)).to(out_dtype)
        shift_ca, scale_ca, gate_ca, shift_mlp, scale_mlp, gate_mlp = mods.chunk(6, dim=-1)
        M = torch.cat([shift_ca, scale_ca, shift_mlp, scale_mlp], dim=-1)
        stats = _repeat_adaln_stats_to_4096(_compute_adaln_stats(M, m_active))
        return (
            shift_ca.unsqueeze(2), scale_ca.unsqueeze(2), gate_ca.unsqueeze(2),
            shift_mlp.unsqueeze(2), scale_mlp.unsqueeze(2), gate_mlp.unsqueeze(2),
            stats,
        )

    def prepare_prompt_kv(
        self,
        x_prompt: torch.Tensor,
        rope_grass: RotaryEmbedding128,
        prompt_attn_mask: torch.Tensor,
        prompt_valid_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Однократно готовит (k_full, v_p, attn_mask) промпта для данного CA-слоя (§7.1)."""
        B, N_p, K, _ = x_prompt.shape
        H, dh = self.num_sub_heads, self.sub_head_dim

        h_prompt_in = self.prompt_norm(x_prompt)[..., : self.qk_dim]
        u_p = self.kv_proj(h_prompt_in).view(B, N_p, K, H, dh).permute(0, 3, 1, 2, 4)
        u_p_flat = u_p.reshape(B, H, N_p * K, dh)

        p_vec_mask = prompt_attn_mask.unsqueeze(-1).expand(B, N_p, K).reshape(B, N_p * K)
        mask_p_f = p_vec_mask.float().view(B, 1, N_p * K, 1)
        denom = mask_p_f.sum(dim=2, keepdim=True).clamp(min=1.0)
        u_p_mean = (u_p_flat.float() * mask_p_f).sum(dim=2, keepdim=True) / denom
        u_p_centered = (u_p_flat.float() - 0.5 * u_p_mean).to(u_p_flat.dtype)

        k_p = self.k_norm(u_p_centered).view(B, H, N_p, K, dh)
        v_p = u_p_flat * self.v_gate.to(u_p_flat.dtype)  # V никогда не проходит через RoPE

        if self.prompt_right_align:
            rope_mask = prompt_valid_mask if prompt_valid_mask is not None else prompt_attn_mask
            cos_p, sin_p = _get_right_aligned_prompt_rope(
                rope_grass, x_prompt, rope_mask, rope_offset=self.rope_offset
            )
        else:
            cos_all, sin_all = rope_grass(x_prompt, max(self.rope_offset, N_p))
            cos_p, sin_p = cos_all[:N_p], sin_all[:N_p]

        k_p_rot = _apply_cell_rope_to_vectors(k_p, cos_p, sin_p).reshape(B, H, N_p * K, dh)
        k_sink_exp = self.k_norm(self.k_sink.to(k_p_rot.dtype)).expand(B, -1, -1, -1)
        k_full = torch.cat([k_p_rot, k_sink_exp], dim=2)  # (B, H, N_p*K + 1, dh)

        attn_mask = torch.zeros(B, 1, 1, N_p * K + 1, device=x_prompt.device, dtype=torch.float32)
        attn_mask[:, :, :, : N_p * K] = attn_mask[:, :, :, : N_p * K].masked_fill(
            ~p_vec_mask[:, None, None, :], -10000.0
        )
        return {
            "k_full": k_full,
            "v_p": v_p,
            "attn_mask": attn_mask,
            "n_p_k": N_p * K,
        }

    def _forward_core(
        self,
        x_in: torch.Tensor,
        h_ca_prev: Optional[torch.Tensor],
        x_prev: torch.Tensor,
        x_prompt: torch.Tensor,
        c: torch.Tensor,
        rope_grass: RotaryEmbedding128,
        prompt_attn_mask: torch.Tensor,
        m_active: torch.Tensor,
        return_sink_weights: bool = False,
        prompt_valid_mask: Optional[torch.Tensor] = None,
        prompt_kv_cache: Optional[Dict[str, Any]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor], Optional[torch.Tensor]]:
        B, N_a, K, D = x_prev.shape
        H, dh = self.num_sub_heads, self.sub_head_dim

        s_ca, sc_ca, g_ca, s_mlp, sc_mlp, g_mlp, stats = self._compute_adaln_mods(c, x_prev.dtype, m_active)

        x_q = self.dca_q(x_in, h_ca_prev, x_prev)
        ln_q = _safe_log_axis_norm(x_q).to(x_q.dtype)
        h_ans_in = (self.ca_norm(x_q) + self.norm_emb_q(ln_q)) * (1.0 + sc_ca) + s_ca

        q = self.q_proj(h_ans_in[..., : self.qk_dim]).view(B, N_a, K, H, dh).permute(0, 3, 1, 2, 4)
        q = self.q_norm(q.reshape(B, H, N_a * K, dh)).view(B, H, N_a, K, dh)

        cos_all, sin_all = rope_grass(x_prev, self.rope_offset + N_a)
        cos_a = cos_all[self.rope_offset : self.rope_offset + N_a]
        sin_a = sin_all[self.rope_offset : self.rope_offset + N_a]
        q_rot = _apply_cell_rope_to_vectors(q, cos_a, sin_a).reshape(B, H, N_a * K, dh)

        if prompt_kv_cache is not None:
            k_full = prompt_kv_cache["k_full"]
            v_p = prompt_kv_cache["v_p"]
            attn_mask = prompt_kv_cache["attn_mask"]
            n_p_k = int(prompt_kv_cache["n_p_k"])
        else:
            kv_dict = self.prepare_prompt_kv(
                x_prompt=x_prompt,
                rope_grass=rope_grass,
                prompt_attn_mask=prompt_attn_mask,
                prompt_valid_mask=prompt_valid_mask,
            )
            k_full = kv_dict["k_full"]
            v_p = kv_dict["v_p"]
            attn_mask = kv_dict["attn_mask"]
            n_p_k = int(kv_dict["n_p_k"])

        # Однократный расчёт softmax в float32 (ADR 136)
        scores = torch.matmul(q_rot.float(), k_full.float().transpose(-2, -1)) / math.sqrt(dh)
        scores = scores + attn_mask
        probs = F.softmax(scores, dim=-1)

        sink_weights = None
        if return_sink_weights:
            sink_weights = probs[:, :, :, -1].view(B, H, N_a, K).mean(dim=(1, 3))

        # v_sink == 0 -> учитываем только первые n_p_k ключей промпта
        attn_out = torch.matmul(probs[:, :, :, :n_p_k].to(v_p.dtype), v_p)
        attn_out = attn_out.view(B, H, N_a, K, dh).permute(0, 2, 3, 1, 4).reshape(B, N_a, K, self.qk_dim)
        h_ca = self.o_proj(attn_out)
        delta_attn = g_ca * h_ca
        x_mid = x_prev + delta_attn

        # Cross-Gated (Energy-Gated) SwiGLU FFN в R^128: val строго из h_ca (физическая изоляция при CFG dropout)
        x_tilde = self.mlp_norm(x_mid) * (1.0 + sc_mlp) + s_mlp
        gate_pre = self.gate_proj(h_ca).float() + self.w_canvas_gate(x_tilde).float()
        if self.w_rad is not None:
            gate_pre = gate_pre + self.w_rad(_axis_rad_feat(x_mid)).float()
        prod = F.silu(gate_pre) * self.up_proj(h_ca).float()
        gated = torch.clamp(prod, -65000.0, 65000.0).to(x_prev.dtype)
        ffn_out = _clamp_fp16_safe(self.down_proj(gated))
        delta_mlp = g_mlp * ffn_out

        ca_delta = delta_attn + delta_mlp
        x_out = x_prev + ca_delta
        return x_out, ca_delta, stats, sink_weights

    def forward(
        self,
        x_in: torch.Tensor,
        h_ca_prev: Optional[torch.Tensor],
        x_prev: torch.Tensor,
        x_prompt: torch.Tensor,
        c: torch.Tensor,
        rope_grass: RotaryEmbedding128,
        prompt_attn_mask: torch.Tensor,
        m_active: torch.Tensor,
        return_sink_weights: bool = False,
        prompt_valid_mask: Optional[torch.Tensor] = None,
        prompt_kv_cache: Optional[Dict[str, Any]] = None,
        infer_cond_half: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor], Optional[torch.Tensor]]:
        B, N_a, _, _ = x_prev.shape

        # §§7.2–7.3: на инференсе (вне XLA) пропускаем CA на безусловной ветке (математически тождественно 0)
        if (not self.training) and (x_prev.device.type != "xla"):
            if infer_cond_half:
                b_half = B // 2
                h_ca_c = h_ca_prev[:b_half] if h_ca_prev is not None else None
                xp_c = x_prompt[:b_half] if x_prompt.shape[0] > b_half else x_prompt
                pvm_c = (
                    prompt_valid_mask[:b_half]
                    if (prompt_valid_mask is not None and prompt_valid_mask.shape[0] > b_half)
                    else prompt_valid_mask
                )
                pam_c = prompt_attn_mask[:b_half] if prompt_attn_mask.shape[0] > b_half else prompt_attn_mask
                x_out_c, ca_delta_c, stats_c, sw_c = self._forward_core(
                    x_in=x_in[:b_half],
                    h_ca_prev=h_ca_c,
                    x_prev=x_prev[:b_half],
                    x_prompt=xp_c,
                    c=c[:b_half],
                    rope_grass=rope_grass,
                    prompt_attn_mask=pam_c,
                    m_active=m_active[:b_half],
                    return_sink_weights=return_sink_weights,
                    prompt_valid_mask=pvm_c,
                    prompt_kv_cache=prompt_kv_cache,
                )
                x_out_u = x_prev[b_half:]
                ca_delta_u = torch.zeros_like(x_out_u)
                x_out = torch.cat([x_out_c, x_out_u], dim=0)
                ca_delta = torch.cat([ca_delta_c, ca_delta_u], dim=0)
                if return_sink_weights and sw_c is not None:
                    sw_u = torch.ones((B - b_half, N_a), device=x_prev.device, dtype=sw_c.dtype)
                    sw = torch.cat([sw_c, sw_u], dim=0)
                else:
                    sw = None
                return x_out, ca_delta, stats_c, sw

            if not bool(prompt_attn_mask.any()):
                dev = x_prev.device
                zero_stats = (
                    torch.zeros(1, 4 * HIDDEN_SIZE, device=dev, dtype=torch.float32),
                    torch.zeros(1, 4 * HIDDEN_SIZE, device=dev, dtype=torch.float32),
                    torch.zeros(1, device=dev, dtype=torch.float32),
                )
                sw_ones = (
                    torch.ones((B, N_a), device=dev, dtype=torch.float32) if return_sink_weights else None
                )
                return x_prev, torch.zeros_like(x_prev), zero_stats, sw_ones

        return self._forward_core(
            x_in=x_in,
            h_ca_prev=h_ca_prev,
            x_prev=x_prev,
            x_prompt=x_prompt,
            c=c,
            rope_grass=rope_grass,
            prompt_attn_mask=prompt_attn_mask,
            m_active=m_active,
            return_sink_weights=return_sink_weights,
            prompt_valid_mask=prompt_valid_mask,
            prompt_kv_cache=prompt_kv_cache,
        )


class FullSABlock(nn.Module):
    """
    Полный интеграторский слой (1024d):
    - Получает стек `[x_in, h_ca, x_prev]` формы `(B, N, 8, 128)` -> 2x `PerAxisGRNv3` (`dca_q`, `dca_kv`).
    - Поддерживает как плотный `Linear` AdaLN (v1), так и `AxisBlockAdaLN` D2 r=64 (v2).
    """

    def __init__(
        self,
        hidden_size: int = HIDDEN_SIZE,
        intermediate_size: int = 2048,
        num_heads: int = 8,
        has_ca: bool = True,
        cond_dim: int = 256,
        adaln_type: str = "linear",
        adaln_bottleneck_r: int = 64,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.adaln_type = adaln_type
        self.adaln_bottleneck_r = int(adaln_bottleneck_r)

        self.dca_q = PerAxisGRNv3(NUM_AXES, AXIS_DIM, has_ca=has_ca)
        self.dca_kv = PerAxisGRNv3(NUM_AXES, AXIS_DIM, has_ca=has_ca)

        self.attn_norm_q = RMSNorm(hidden_size)
        self.attn_norm_kv = RMSNorm(hidden_size)
        self.q_proj = SphereLinear(hidden_size, hidden_size, bias=False)
        self.kv_proj = SphereLinear(hidden_size, hidden_size, bias=False)
        self.o_proj = SphereLinear(hidden_size, hidden_size, bias=False)
        self.q_norm = PerHeadRMSNorm(num_heads, self.head_dim)
        self.k_norm = PerHeadRMSNorm(num_heads, self.head_dim)
        self.v_gate = nn.Parameter(torch.ones(1, num_heads, 1, self.head_dim))

        self.mlp_norm = RMSNorm(hidden_size)
        self.gate_proj = SphereLinear(hidden_size, intermediate_size, bias=False)
        self.up_proj = SphereLinear(hidden_size, intermediate_size, bias=False)
        self.down_proj = SphereLinear(intermediate_size, hidden_size, bias=False)

        if adaln_type == "axis_block":
            self.adaln_proj: nn.Module = AxisBlockAdaLN(
                cond_dim=cond_dim,
                num_mods=6,
                bottleneck_r=self.adaln_bottleneck_r,
                gate_indices=(2, 5),
                gate_bias=0.02,
            )
        else:
            self.adaln_proj = nn.Linear(cond_dim, 6 * hidden_size)
            _init_soft_gate_adaln(self.adaln_proj, hidden_size, gate_bias=0.02)

    def forward(
        self,
        x_in: torch.Tensor,
        h_ca: Optional[torch.Tensor],
        x_prev: torch.Tensor,
        c: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        m_active: torch.Tensor,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        B, N, K, D = x_prev.shape
        C = K * D

        if isinstance(self.adaln_proj, AxisBlockAdaLN):
            s_msa, sc_msa, g_msa, s_mlp, sc_mlp, g_mlp = self.adaln_proj(c, x_prev.dtype)
            shift_msa = s_msa.reshape(B, N, C)
            scale_msa = sc_msa.reshape(B, N, C)
            gate_msa = g_msa.reshape(B, N, C)
            shift_mlp = s_mlp.reshape(B, N, C)
            scale_mlp = sc_mlp.reshape(B, N, C)
            gate_mlp = g_mlp.reshape(B, N, C)
        else:
            mods = self.adaln_proj(c.to(self.adaln_proj.weight.dtype)).to(x_prev.dtype)
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mods.chunk(6, dim=-1)
        M = torch.cat([shift_msa, scale_msa, shift_mlp, scale_mlp], dim=-1)
        stats = _compute_adaln_stats(M, m_active)

        x_q_flat = self.dca_q(x_in, h_ca, x_prev).reshape(B, N, C)
        x_kv_flat = self.dca_kv(x_in, h_ca, x_prev).reshape(B, N, C)
        x_flat = x_prev.reshape(B, N, C)

        h_q = self.attn_norm_q(x_q_flat) * (1.0 + scale_msa) + shift_msa
        h_kv = self.attn_norm_kv(x_kv_flat) * (1.0 + scale_msa) + shift_msa

        q = self.q_proj(h_q).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        u = self.kv_proj(h_kv).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)

        q = self.q_norm(q)
        k = self.k_norm(u)
        v = u * self.v_gate.to(u.dtype)  # V без RoPE

        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        attn_out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False
        )
        attn_out = attn_out.transpose(1, 2).reshape(B, N, C)
        x_flat = x_flat + gate_msa * self.o_proj(attn_out)

        h_mlp = self.mlp_norm(x_flat) * (1.0 + scale_mlp) + shift_mlp
        gated = _clamp_swiglu(self.gate_proj(h_mlp), self.up_proj(h_mlp))
        mlp_out = _clamp_fp16_safe(self.down_proj(gated))
        x_flat = x_flat + gate_mlp * mlp_out
        return x_flat.view(B, N, K, D), stats


# %% 4. Полное гибридное ядро `GrassmannianAltDiffusionCore`
ARCH_PRESETS: Dict[str, Dict[str, Any]] = {
    # ~38.6M параметров (4.35x меньше базового 167.9M): баланс скорости на CPU и емкости Full FFN
    "standard": {
        "full_ffn_dim": 2048,
        "grass_ffn_dim": 512,
        "num_sub_heads": 4,
        "local_radius": 6,
        "prompt_layers": 2,
        "stack": [
            "grass_full",   # 0: глобальный обзор всего холста в R^128 до CA #1 (осмысленный запрос Q)
            "grass_ca",     # 1: CA #1 (ранний макро-промпт -> DCA слот h_ca для 2..5)
            "full",         # 2: глобальный интегратор 1024 + память FFN
            "grass_local",  # 3: локальная стыковка осей в R^128
            "grass_full",   # 4: глобальное векторное внимание в R^128 перед CA #2
            "grass_ca",     # 5: CA #2 (уточненный запрос к промпту -> обновляет h_ca для 6..9)
            "full",         # 6: основной смысловой синтез 1024 + память FFN
            "grass_local",  # 7: тонкая кристаллизация в R^128
            "grass_local",  # 8: выравнивание фаз соседних слов в R^128
            "full",         # 9: финальный глобальный интегратор 1024 перед OutputHead
        ],
    },
    # ~59.5M параметров: расширенная память под GPU (4x FullSA с FFN=2816)
    "wide": {
        "full_ffn_dim": 2816,
        "grass_ffn_dim": 768,
        "num_sub_heads": 4,
        "local_radius": 6,
        "prompt_layers": 2,
        "stack": [
            "grass_full",   # 0: глобальный обзор всего холста в R^128 до CA #1
            "grass_ca",     # 1: CA #1
            "full",         # 2
            "grass_local",  # 3
            "full",         # 4
            "grass_ca",     # 5: CA #2
            "grass_full",   # 6
            "full",         # 7
            "grass_local",  # 8
            "full",         # 9
        ],
    },
    # ~27.9M параметров: сверхбыстрый режим для отладки и экспериментов на CPU
    "tiny": {
        "full_ffn_dim": 1024,
        "grass_ffn_dim": 384,
        "num_sub_heads": 4,
        "local_radius": 4,
        "prompt_layers": 2,
        "stack": [
            "grass_full",   # 0: глобальный обзор всего холста в R^128 до CA #1
            "grass_ca",     # 1 (CA #1)
            "full",         # 2
            "grass_local",  # 3
            "grass_ca",     # 4 (CA #2)
            "full",         # 5
            "grass_local",  # 6
            "full",         # 7
        ],
    },
}


class GrassmannianAltDiffusionCore(nn.Module):
    """
    Альтернативное условное ядро диффузии Фазы 3 Plan C (поддержка v1 и v2 по §9):
    - v2 (по умолчанию):
      * 3-блочная структура [96 sem | 16 syn | 16 pos]: 8x16d в GrassSA/PA + 7x16d (112d) без pos в GrassCA;
      * Блочно-диагональный старт (alpha=0.15) в GrassSA/PA/CA;
      * Правое выравнивание промпта (последний токен на pos=63, SEP=64) + RoPE base=500;
      * ConditionEmbedderV2 (Fourier 64d + 19 датчиков) + AxisBlockAdaLN (D2, r=64);
      * Energy-Gated SwiGLU (rad_feat = [abs_ln, rel_ln]) во всех поосевых FFN;
      * GrassmannianOutputHeadV2 (EDM поосевой c_skip/c_out + lambda_keep + PHMLinear r=8);
      * Поосевой SD3 log-SNR shift (axis_shift_delta = 0.35).
    - Этап 1 инференс (работает и для v1, и для v2):
      * prepare_prompt_cache (кэш KV промпта по всем CA-слоям);
      * forward_cfg_batched (2B батч с пропуском GrassCA на uncond).
    """

    def __init__(
        self,
        void_ref: torch.Tensor,
        preset: str = "standard",
        full_ffn_dim: Optional[int] = None,
        grass_ffn_dim: Optional[int] = None,
        num_sub_heads: Optional[int] = None,
        local_radius: Optional[int] = None,
        cond_dim: int = 256,
        arch_version: str = "v2",
        axis_shift_delta: Optional[float] = None,
        adaln_bottleneck_r: int = 64,
        prompt_right_align: Optional[bool] = None,
        blockdiag_alpha: Optional[float] = None,
        output_head_phm_rank: int = 8,
    ):
        super().__init__()
        if preset not in ARCH_PRESETS:
            raise ValueError(f"Неизвестный пресет архитектуры: {preset}. Доступны: {list(ARCH_PRESETS)}")
        if arch_version not in ("v1", "v2"):
            raise ValueError(f"Неизвестная версия архитектуры: {arch_version}. Доступны: ('v1', 'v2')")

        is_v2 = arch_version == "v2"
        cfg = dict(ARCH_PRESETS[preset])
        if is_v2 and num_sub_heads is None:
            cfg["num_sub_heads"] = 8  # 8 x 16d = [6 sem | 1 syn | 1 pos]
        if full_ffn_dim is not None:
            cfg["full_ffn_dim"] = int(full_ffn_dim)
        if grass_ffn_dim is not None:
            cfg["grass_ffn_dim"] = int(grass_ffn_dim)
        if num_sub_heads is not None:
            cfg["num_sub_heads"] = int(num_sub_heads)
        if local_radius is not None:
            cfg["local_radius"] = int(local_radius)

        self.preset = preset
        self.arch_version = arch_version
        self.arch_cfg = cfg
        self.hidden_size = HIDDEN_SIZE
        self.num_sub_heads = cfg["num_sub_heads"]
        self.sub_head_dim = AXIS_DIM // self.num_sub_heads
        self.stack_spec: List[str] = list(cfg["stack"])

        self.axis_shift_delta = (0.35 if is_v2 else 0.0) if axis_shift_delta is None else float(axis_shift_delta)
        self.prompt_right_align = is_v2 if prompt_right_align is None else bool(prompt_right_align)
        self.blockdiag_alpha = (0.15 if is_v2 else 0.0) if blockdiag_alpha is None else float(blockdiag_alpha)
        self.adaln_type = "axis_block" if is_v2 else "linear"
        self.adaln_bottleneck_r = int(adaln_bottleneck_r)
        self.use_energy_gate = is_v2
        self.ca_num_sub_heads = 7 if (is_v2 and self.sub_head_dim == 16) else self.num_sub_heads
        self.ca_qk_dim = 112 if (is_v2 and self.sub_head_dim == 16) else AXIS_DIM

        rope_grass_base = 500.0 if is_v2 else 10000.0
        self.rope_full = RotaryEmbedding128(dim=AXIS_DIM, max_seq_len=512)
        self.rope_grass = RotaryEmbedding128(dim=self.sub_head_dim, max_seq_len=512, base=rope_grass_base)

        if is_v2:
            self.cond_embedder: nn.Module = ConditionEmbedderV2(void_ref=void_ref, cond_dim=cond_dim)
        else:
            self.cond_embedder = ConditionEmbedder(void_ref=void_ref, cond_dim=cond_dim)

        self.prompt_adapter = GrassmannianPromptAdapter(
            num_layers=cfg["prompt_layers"],
            axis_dim=AXIS_DIM,
            ffn_dim=cfg["grass_ffn_dim"],
            num_sub_heads=self.num_sub_heads,
            init_layer_scale=0.02,
            prompt_right_align=self.prompt_right_align,
            rope_offset=N_PROMPT,
            use_energy_gate=self.use_energy_gate,
            blockdiag_alpha=self.blockdiag_alpha,
        )

        layers: List[nn.Module] = []
        seen_ca = False
        for kind in self.stack_spec:
            if kind == "grass_local":
                layers.append(
                    GrassmannianSABlock(
                        axis_dim=AXIS_DIM,
                        ffn_dim=cfg["grass_ffn_dim"],
                        num_sub_heads=self.num_sub_heads,
                        local_radius=cfg["local_radius"],
                        has_ca=seen_ca,
                        cond_dim=cond_dim,
                        adaln_type=self.adaln_type,
                        adaln_bottleneck_r=self.adaln_bottleneck_r,
                        use_energy_gate=self.use_energy_gate,
                        blockdiag_alpha=self.blockdiag_alpha,
                    )
                )
            elif kind == "grass_full":
                layers.append(
                    GrassmannianSABlock(
                        axis_dim=AXIS_DIM,
                        ffn_dim=cfg["grass_ffn_dim"],
                        num_sub_heads=self.num_sub_heads,
                        local_radius=None,
                        has_ca=seen_ca,
                        cond_dim=cond_dim,
                        adaln_type=self.adaln_type,
                        adaln_bottleneck_r=self.adaln_bottleneck_r,
                        use_energy_gate=self.use_energy_gate,
                        blockdiag_alpha=self.blockdiag_alpha,
                    )
                )
            elif kind == "grass_ca":
                layers.append(
                    GrassmannianCABlock(
                        axis_dim=AXIS_DIM,
                        ffn_dim=cfg["grass_ffn_dim"],
                        num_sub_heads=self.ca_num_sub_heads,
                        qk_dim=self.ca_qk_dim,
                        rope_offset=N_PROMPT,
                        has_ca=seen_ca,
                        cond_dim=cond_dim,
                        prompt_right_align=self.prompt_right_align,
                        adaln_type=self.adaln_type,
                        adaln_bottleneck_r=self.adaln_bottleneck_r,
                        use_energy_gate=self.use_energy_gate,
                        blockdiag_alpha=self.blockdiag_alpha,
                    )
                )
                seen_ca = True
            elif kind == "full":
                layers.append(
                    FullSABlock(
                        hidden_size=HIDDEN_SIZE,
                        intermediate_size=cfg["full_ffn_dim"],
                        num_heads=NUM_AXES,
                        has_ca=seen_ca,
                        cond_dim=cond_dim,
                        adaln_type=self.adaln_type,
                        adaln_bottleneck_r=self.adaln_bottleneck_r,
                    )
                )
            else:
                raise ValueError(f"Неизвестный тип слоя: {kind}")

        self.layers = nn.ModuleList(layers)
        # Финальный DCA-миксер перед OutputHead: видит [x_in, последний h_ca, x_last]
        self.final_dca = PerAxisGRNv3(NUM_AXES, AXIS_DIM, has_ca=seen_ca)
        if is_v2:
            self.output_head: nn.Module = GrassmannianOutputHeadV2(
                cond_dim=cond_dim,
                adaln_bottleneck_r=self.adaln_bottleneck_r,
                axis_sigma=DEFAULT_AXIS_SIGMA,
                sigma_noise=SIGMA_NOISE,
                axis_shift_delta=self.axis_shift_delta,
                phm_rank=int(output_head_phm_rank),
                keep_bias=-3.0,
                output_gain_init=0.1,
            )
        else:
            self.output_head = GrassmannianOutputHead(hidden_size=HIDDEN_SIZE, cond_dim=cond_dim)

    def encode_prompt(
        self,
        V_prompt: torch.Tensor,
        prompt_valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Однократное кодирование промпта в (B, N_p, 8, 128) через GrassmannianPromptAdapter."""
        return self.prompt_adapter(V_prompt, self.rope_grass, prompt_valid_mask=prompt_valid_mask)

    def prepare_prompt_cache(
        self,
        V_prompt: torch.Tensor,
        prompt_valid_mask: torch.Tensor,
    ) -> Dict[str, Any]:
        """
        Однократно кодирует промпт и кэширует (k_full, v_p, attn_mask) для каждого GrassmannianCABlock (§7.1).
        На 20-40 шагах инференса вся проекция промпта выполняется ровно 1 раз вместо 40-80.
        """
        x_prompt = self.encode_prompt(V_prompt, prompt_valid_mask=prompt_valid_mask)
        ca_kv: Dict[int, Dict[str, Any]] = {}
        for idx, layer in enumerate(self.layers):
            if isinstance(layer, GrassmannianCABlock):
                ca_kv[idx] = layer.prepare_prompt_kv(
                    x_prompt=x_prompt,
                    rope_grass=self.rope_grass,
                    prompt_attn_mask=prompt_valid_mask,
                    prompt_valid_mask=prompt_valid_mask,
                )
        return {
            "x_prompt": x_prompt,
            "prompt_valid_mask": prompt_valid_mask,
            "ca_kv": ca_kv,
        }

    def forward_with_cached_prompt(
        self,
        V_t: torch.Tensor,
        t_mat: torch.Tensor,
        x_prompt: torch.Tensor,
        prompt_attn_mask: torch.Tensor,
        m_prompt: torch.Tensor,
        radar_sigma: Optional[torch.Tensor] = None,
        return_sink_weights: bool = False,
        prompt_valid_mask: Optional[torch.Tensor] = None,
        prompt_cache: Optional[Dict[str, Any]] = None,
        infer_cond_half: bool = False,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor], Optional[torch.Tensor]]:
        B, N_a, K, D = V_t.shape
        m_active = t_mat > 1e-3

        c = self.cond_embedder(V_t, t_mat, m_prompt, radar_sigma=radar_sigma)
        x_in = (V_t.float() / SIGMA_NOISE).to(V_t.dtype)  # (B, N_a, 8, 128)
        x_cur = x_in
        h_ca: Optional[torch.Tensor] = None

        cos_full, sin_full = self.rope_full(x_in, N_a)
        cos_grass, sin_grass = self.rope_grass(x_in, N_a)

        ca_kv_map = prompt_cache.get("ca_kv") if isinstance(prompt_cache, dict) else None
        p_valid_eff = (
            prompt_valid_mask
            if prompt_valid_mask is not None
            else (prompt_cache.get("prompt_valid_mask") if isinstance(prompt_cache, dict) else None)
        )

        sum_m_list, sum_m2_list, count_list = [], [], []
        sink_list = []

        for idx, layer in enumerate(self.layers):
            if isinstance(layer, GrassmannianCABlock):
                kv_c = None
                if ca_kv_map is not None and idx in ca_kv_map:
                    # Кэш валиден для условного батча или для cond-половины в режиме 2B
                    if infer_cond_half or bool(prompt_attn_mask.any()):
                        kv_c = ca_kv_map[idx]
                x_cur, ca_delta, stats, sw = layer(
                    x_in=x_in,
                    h_ca_prev=h_ca,
                    x_prev=x_cur,
                    x_prompt=x_prompt,
                    c=c,
                    rope_grass=self.rope_grass,
                    prompt_attn_mask=prompt_attn_mask,
                    m_active=m_active,
                    return_sink_weights=return_sink_weights,
                    prompt_valid_mask=p_valid_eff,
                    prompt_kv_cache=kv_c,
                    infer_cond_half=infer_cond_half,
                )
                h_ca = ca_delta
                if sw is not None:
                    sink_list.append(sw)
            elif isinstance(layer, GrassmannianSABlock):
                x_cur, stats = layer(
                    x_in=x_in,
                    h_ca=h_ca,
                    x_prev=x_cur,
                    c=c,
                    cos=cos_grass,
                    sin=sin_grass,
                    m_active=m_active,
                )
            else:
                x_cur, stats = layer(
                    x_in=x_in,
                    h_ca=h_ca,
                    x_prev=x_cur,
                    c=c,
                    cos=cos_full,
                    sin=sin_full,
                    m_active=m_active,
                )
            sum_m_list.append(stats[0])
            sum_m2_list.append(stats[1])
            count_list.append(stats[2])

        x_out_4d = self.final_dca(x_in, h_ca, x_cur)
        if isinstance(self.output_head, GrassmannianOutputHeadV2):
            V_0_hat = self.output_head(x_out_4d, V_t, t_mat, c)
        else:
            V_0_hat = self.output_head(x_out_4d.reshape(B, N_a, K * D), V_t, t_mat, c)
        sink_weights = torch.stack(sink_list, dim=1) if sink_list else None  # (B, 2, N_a)

        num_layers = len(self.layers)
        sum_m_pack = torch.stack(sum_m_list, dim=1)                       # (1, L, 4096)
        sum_m2_pack = torch.stack(sum_m2_list, dim=1)                     # (1, L, 4096)
        count_pack = torch.stack(count_list, dim=0).view(1, num_layers)   # (1, L)
        return V_0_hat, (sum_m_pack, sum_m2_pack, count_pack), sink_weights

    def forward_cfg_batched(
        self,
        V_t: torch.Tensor,
        t_mat: torch.Tensor,
        x_prompt: torch.Tensor,
        prompt_attn_mask: torch.Tensor,
        prompt_cache: Optional[Dict[str, Any]] = None,
        radar_sigma: Optional[torch.Tensor] = None,
        return_sink_weights: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        Единый батч 2B = [cond || uncond] на инференсе (§§7.2–7.3):
        - Все SA / FullSA / ConditionEmbedder / OutputHead работают плотным батчем 2B;
        - Внутри GrassmannianCABlock вычисляется строго первая половина [:B] (cond) с кэшем KV,
          а для [B:] (uncond) CA пропускается с математически тождественным нулём.
        """
        B = V_t.shape[0]
        device = V_t.device
        V_t_2b = torch.cat([V_t, V_t], dim=0)
        t_mat_2b = torch.cat([t_mat, t_mat], dim=0)
        m_2b = torch.cat(
            [torch.ones(B, device=device, dtype=torch.float32), torch.zeros(B, device=device, dtype=torch.float32)],
            dim=0,
        )
        rad_2b = torch.cat([radar_sigma, radar_sigma], dim=0) if radar_sigma is not None else None

        v0_2b, _, sw_2b = self.forward_with_cached_prompt(
            V_t=V_t_2b,
            t_mat=t_mat_2b,
            x_prompt=x_prompt,
            prompt_attn_mask=prompt_attn_mask,
            m_prompt=m_2b,
            radar_sigma=rad_2b,
            return_sink_weights=return_sink_weights,
            prompt_cache=prompt_cache,
            infer_cond_half=(not self.training) and (device.type != "xla"),
        )
        v0_cond = v0_2b[:B]
        v0_uncond = v0_2b[B:]
        sw_cond = sw_2b[:B] if sw_2b is not None else None
        return v0_cond, v0_uncond, sw_cond

    def forward(
        self,
        V_t: torch.Tensor,
        t_mat: torch.Tensor,
        V_prompt: torch.Tensor,
        prompt_valid_mask: torch.Tensor,
        prompt_attn_mask: torch.Tensor,
        m_prompt: torch.Tensor,
        radar_sigma: Optional[torch.Tensor] = None,
        return_sink_weights: bool = False,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor], Optional[torch.Tensor]]:
        x_prompt = self.encode_prompt(V_prompt, prompt_valid_mask=prompt_valid_mask)
        return self.forward_with_cached_prompt(
            V_t=V_t,
            t_mat=t_mat,
            x_prompt=x_prompt,
            prompt_attn_mask=prompt_attn_mask,
            m_prompt=m_prompt,
            radar_sigma=radar_sigma,
            return_sink_weights=return_sink_weights,
            prompt_valid_mask=prompt_valid_mask,
        )

    def set_diagnostics_capture(self, enabled: bool) -> None:
        """Включает/сбрасывает сбор активаций h_r (AxisBlockAdaLN) и 19 датчиков для val-диагностики (§3.3)."""
        if isinstance(self.cond_embedder, ConditionEmbedderV2):
            self.cond_embedder._capture_sensors = bool(enabled)
            if enabled:
                self.cond_embedder._captured_sensors = []
        for mod in self.modules():
            if isinstance(mod, AxisBlockAdaLN):
                mod._capture_hr = bool(enabled)
                if enabled:
                    mod._captured_hr = []

    @torch.no_grad()
    def collect_v2_diagnostics(self) -> Dict[str, float]:
        """Возвращает агрегированную диагностику эффективного ранга AxisBlockAdaLN и датчиков (§3.3)."""
        r_effs, k99s, tails, deads = [], [], [], []
        for mod in self.modules():
            if isinstance(mod, AxisBlockAdaLN):
                st = mod.compute_rank_stats()
                if st:
                    r_effs.append(st["r_eff"])
                    k99s.append(st["k_99"])
                    tails.append(st["tail_ratio"])
                    deads.append(st["dead_frac"])
                mod._captured_hr = []
        out: Dict[str, float] = {}
        if r_effs:
            out["val/adaln_r_eff_mean"] = float(np.mean(r_effs))
            out["val/adaln_r_eff_max"] = float(np.max(r_effs))
            out["val/adaln_k99_max"] = float(np.max(k99s))
            out["val/adaln_tail_mean"] = float(np.mean(tails))
            out["val/adaln_dead_mean"] = float(np.mean(deads))
        if isinstance(self.cond_embedder, ConditionEmbedderV2):
            simp = self.cond_embedder.compute_sensor_importance()
            self.cond_embedder._captured_sensors = []
            if simp:
                out["val/sensor_imp_max"] = float(max(simp.values()))
                out["val/sensor_imp_min"] = float(min(simp.values()))
                out["val/sensor_imp_offdiag"] = float(simp.get("offdiag_ratio", 0.0))
                out["val/sensor_imp_blk_sem"] = float(simp.get("blk_sem", 0.0))
        return out

    @torch.no_grad()
    def get_dca_summary(self) -> Dict[str, float]:
        """Возвращает средние абсолютные веса DCA по слотам [x_in, h_ca, x_prev] для мониторинга."""
        b_in, b_ca, b_prev, w_abs = [], [], [], []
        for mod in self.modules():
            if isinstance(mod, PerAxisGRNv3):
                bf = mod.b.detach().float()
                b_in.append(float(bf[..., 0].abs().mean().item()))
                if mod.has_ca:
                    b_ca.append(float(bf[..., 1].abs().mean().item()))
                b_prev.append(float(bf[..., -1].mean().item()))
                w_abs.append(float(mod.w.detach().float().abs().mean().item()))
        return {
            "dca/b_in_abs": float(np.mean(b_in)) if b_in else 0.0,
            "dca/b_ca_abs": float(np.mean(b_ca)) if b_ca else 0.0,
            "dca/b_prev_mean": float(np.mean(b_prev)) if b_prev else 1.0,
            "dca/w_abs": float(np.mean(w_abs)) if w_abs else 0.0,
        }


# %% 5. Оптимизаторы под гибридную архитектуру + DCA (без weight decay на DCA b/w)
def create_alt_optimizers(
    model: nn.Module,
    muon_lr: float = 1e-3,
    adamw_lr: float = 3e-4,
    scale_1d_lr: float = 1.2e-3,
    dca_lr: float = 1.5e-3,
    weight_decay: float = 0.01,
    orthmuon_sphere_scale: bool = True,
    orthmuon_c_base: float = 2.26,
) -> Tuple[Optional[OrthMuon], torch.optim.AdamW]:
    """
    Распределение параметров:
    1. OrthMuon (sphere=True, sphere_scale=True, c_base=2.26, wd=0.0): все *.q_weight.
    2. AdamW (scale_1d_lr, wd=0.0): row_scale, v_gate, RMSNorm/QK-norm, ls_attn/ls_mlp, score_temp, output_gain.
    3. AdamW (dca_lr, wd=0.0): DCA (dca_q, dca_kv, final_dca) — ускоренный LR для пробуждения проброса.
    4. AdamW (adamw_lr, wd=0.0): norm_emb, w_rad, axis_mix, bias, LayerNorm.
    5. AdamW (adamw_lr, wd=weight_decay): AdaLN, ConditionEmbedder, OutputHead, k_sink.
    """
    raw_model = getattr(model, "module", model)
    sphere_params = []
    adamw_decay_params = []
    adamw_nodecay_params = []
    scale_1d_params = []
    dca_params = []

    for name, param in raw_model.named_parameters():
        if not param.requires_grad:
            continue
        if name.endswith(".q_weight"):
            sphere_params.append(param)
        elif (
            name.endswith(".row_scale")
            or name.endswith(".v_gate")
            or name.endswith(".ls_attn")
            or name.endswith(".ls_mlp")
            or name.endswith(".score_temp")
            or name.endswith(".output_gain")
            or ("_norm" in name and "norm_emb" not in name)
            or ("q_norm." in name)
            or ("k_norm." in name)
            or name.endswith("output_head.norm.weight")
        ):
            scale_1d_params.append(param)
        elif "dca_q." in name or "dca_kv." in name or "final_dca." in name:
            dca_params.append(param)
        elif (
            "norm_emb" in name
            or ".w_rad." in name
            or "axis_mix" in name
            or name.endswith(".bias")
            or param.ndim < 2
            or "mlp.3." in name
        ):
            adamw_nodecay_params.append(param)
        else:
            adamw_decay_params.append(param)

    opt_muon = None
    if sphere_params:
        opt_muon = OrthMuon(
            [
                {
                    "params": sphere_params,
                    "lr": muon_lr,
                    "weight_decay": 0.0,
                    "sphere": True,
                    "sphere_scale": bool(orthmuon_sphere_scale),
                    "sphere_c_base": float(orthmuon_c_base),
                }
            ],
            lr=muon_lr,
            momentum=0.95,
            ns_steps=5,
            sphere_scale=bool(orthmuon_sphere_scale),
            sphere_c_base=float(orthmuon_c_base),
        )

    adamw_groups = []
    if adamw_decay_params:
        adamw_groups.append(
            {"name": "decay", "params": adamw_decay_params, "lr": adamw_lr, "base_lr": adamw_lr, "weight_decay": weight_decay}
        )
    if adamw_nodecay_params:
        adamw_groups.append(
            {"name": "nodecay", "params": adamw_nodecay_params, "lr": adamw_lr, "base_lr": adamw_lr, "weight_decay": 0.0}
        )
    if scale_1d_params:
        adamw_groups.append(
            {"name": "scale_1d", "params": scale_1d_params, "lr": scale_1d_lr, "base_lr": scale_1d_lr, "weight_decay": 0.0}
        )
    if dca_params:
        adamw_groups.append(
            {"name": "dca", "params": dca_params, "lr": dca_lr, "base_lr": dca_lr, "weight_decay": 0.0}
        )

    opt_adamw = torch.optim.AdamW(adamw_groups, lr=adamw_lr, betas=(0.9, 0.999))
    return opt_muon, opt_adamw


# %% 6. Опциональный кэш предкодированных латентов для быстрого тестирования на CPU
class PrecomputedLatentDataset(Dataset):
    """
    Держит предвычисленные канонизированные латенты `(V_prompt, V_ans)` в FP16 в RAM,
    убирая повторный прогон замороженного `GrassmannianEncoder` на каждом шаге CPU.
    Память на 1000 примеров: ~390 MB (FP16).
    """

    def __init__(self, items: List[Dict[str, torch.Tensor]]):
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return self.items[idx]


@torch.no_grad()
def build_or_load_latent_cache(
    raw_dataset: PromptAnswerDataset,
    encoder: nn.Module,
    stopword_mask: torch.Tensor,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    num_samples: int,
    cache_path: Optional[str] = None,
    encode_batch_size: int = 8,
) -> PrecomputedLatentDataset:
    """Предкодирует `num_samples` примеров энкодером (+ канонизация) и сохраняет кэш на диск."""
    if cache_path and os.path.exists(cache_path):
        print(f"[Latent Cache] Загрузка предвычисленных латентов из {cache_path}...", flush=True)
        items = torch.load(cache_path, map_location="cpu", weights_only=False)
        print(f"[Latent Cache] Загружено {len(items)} примеров.", flush=True)
        return PrecomputedLatentDataset(items)

    n = min(num_samples, len(raw_dataset))
    print(f"[Latent Cache] Предкодирование {n} примеров через GrassmannianEncoder...", flush=True)
    t0 = time.time()
    subset = torch.utils.data.Subset(raw_dataset, list(range(n)))
    loader = DataLoader(subset, batch_size=encode_batch_size, shuffle=False, num_workers=0)
    sw_dev = stopword_mask.to(device)
    items: List[Dict[str, torch.Tensor]] = []

    for b_idx, batch in enumerate(loader):
        p_ids = batch["prompt_ids"].to(device)
        a_ids = batch["ans_ids"].to(device)
        w_p = batch["prompt_weights"].to(device) if "prompt_weights" in batch else make_pooling_weights(p_ids, sw_dev)
        w_a = batch["ans_weights"].to(device) if "ans_weights" in batch else make_pooling_weights(a_ids, sw_dev)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            vp_raw = encoder(p_ids, w_p)
            va_raw = encoder(a_ids, w_a)
        vp, _ = canonicalize_cell_basis(vp_raw.float())
        va, _ = canonicalize_cell_basis(va_raw.float())
        vp_cpu = vp.to(torch.float16).cpu()
        va_cpu = va.to(torch.float16).cpu()

        for i in range(p_ids.shape[0]):
            item_dict: Dict[str, torch.Tensor] = {
                "V_prompt": vp_cpu[i],
                "V_ans": va_cpu[i],
                "prompt_ids": batch["prompt_ids"][i].cpu(),
                "ans_targets": batch["ans_targets"][i],
                "n_real_prompt": batch["n_real_prompt"][i],
                "i_last": batch["i_last"][i],
                "w_cell": batch["w_cell"][i],
            }
            if "is_content_word_cell" in batch:
                item_dict["is_content_word_cell"] = batch["is_content_word_cell"][i]
            items.append(item_dict)
        if (b_idx + 1) % 10 == 0 or len(items) == n:
            print(f"  [Latent Cache] {len(items)}/{n} ({time.time() - t0:.1f}s)", flush=True)

    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        torch.save(items, cache_path)
        print(f"[Latent Cache] Сохранено в {cache_path}.", flush=True)
    return PrecomputedLatentDataset(items)


# %% 7. Чекпоинты Phase 3 Alt и основной цикл обучения
def _gcs_cmd(subcmd: str, *args: str) -> List[str]:
    import shutil as _shutil
    if _shutil.which("gsutil"):
        return ["gsutil", subcmd, *args]
    return ["gcloud", "storage", subcmd, *args]


def find_latest_alt_checkpoint(checkpoint_dir: str, gcs_dir: Optional[str] = None) -> Optional[str]:
    local_latest: Optional[str] = None
    local_step = -1
    local_files = glob.glob(os.path.join(checkpoint_dir, "phase3_alt_step_*.pt"))
    if local_files:
        local_files.sort(key=lambda f: int(re.findall(r"\d+", os.path.basename(f))[-1]))
        local_latest = local_files[-1]
        local_step = int(re.findall(r"\d+", os.path.basename(local_latest))[-1])

    if gcs_dir:
        try:
            res = subprocess.run(
                _gcs_cmd("ls", gcs_dir.rstrip("/") + "/phase3_alt_step_*.pt"),
                capture_output=True,
                text=True,
            )
            if res.returncode == 0 and res.stdout.strip():
                remote_files = [x.strip() for x in res.stdout.strip().splitlines() if x.strip()]
                remote_files.sort(key=lambda f: int(re.findall(r"\d+", os.path.basename(f))[-1]))
                latest = remote_files[-1]
                remote_step = int(re.findall(r"\d+", os.path.basename(latest))[-1])
                if remote_step > local_step:
                    os.makedirs(checkpoint_dir, exist_ok=True)
                    dest = os.path.join(checkpoint_dir, os.path.basename(latest))
                    print(f"[GCS Resume] Скачивание последнего чекпоинта: {latest} -> {dest}", flush=True)
                    dl = subprocess.run(_gcs_cmd("cp", latest, dest), capture_output=True, text=True)
                    if dl.returncode == 0 and os.path.exists(dest):
                        return dest
        except Exception as e:
            print(f"[GCS Resume Warning] {e}", flush=True)
    return local_latest


def save_alt_checkpoint(
    model: nn.Module,
    opt_muon: Optional[OrthMuon],
    opt_adamw: torch.optim.AdamW,
    scaler: Optional[torch.amp.GradScaler],
    step: int,
    metrics: Dict[str, float],
    path: str,
    ema: Optional[EMAModel] = None,
    disc: Optional[nn.Module] = None,
    opt_disc: Optional[torch.optim.Optimizer] = None,
    disc_ctrl: Optional[AdaptiveDiscController] = None,
    critic_gate: Optional[CriticReadinessGate] = None,
    sync_gcs_flag: bool = False,
    gcs_dir: str = "",
    keep_local: bool = False,
) -> None:
    raw_model = getattr(model, "module", model)
    payload: Dict[str, Any] = {
        "step": step,
        "model_state_dict": raw_model.state_dict(),
        "opt_adamw_state_dict": opt_adamw.state_dict(),
        "metrics": metrics,
        "ema_state_dict": ema.state_dict() if ema is not None else None,
    }
    if opt_muon is not None:
        payload["opt_muon_state_dict"] = opt_muon.state_dict()
    if scaler is not None:
        payload["scaler_state_dict"] = scaler.state_dict()
    if disc is not None:
        raw_disc = getattr(disc, "module", disc)
        payload["disc_state_dict"] = raw_disc.state_dict()
    if opt_disc is not None:
        payload["opt_disc_state_dict"] = opt_disc.state_dict()
    if disc_ctrl is not None:
        payload["disc_ctrl_state_dict"] = disc_ctrl.state_dict()
    if critic_gate is not None:
        payload["critic_gate_state_dict"] = critic_gate.state_dict()
    torch.save(payload, path)
    print(f"[Checkpoint] Шаг {step} сохранен: {path}", flush=True)

    if sync_gcs_flag and gcs_dir:
        ok = sync_to_gcs(path, gcs_dir)
        if ok and not keep_local:
            try:
                os.remove(path)
            except Exception:
                pass


def load_alt_checkpoint(
    path: str,
    model: nn.Module,
    opt_muon: Optional[OrthMuon],
    opt_adamw: torch.optim.AdamW,
    device: torch.device,
    ema: Optional[EMAModel] = None,
    scaler: Optional[torch.amp.GradScaler] = None,
    disc: Optional[nn.Module] = None,
    opt_disc: Optional[torch.optim.Optimizer] = None,
    disc_ctrl: Optional[AdaptiveDiscController] = None,
    critic_gate: Optional[CriticReadinessGate] = None,
    init_from_ema: bool = False,
    reset_disc: bool = False,
) -> int:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    raw_model = getattr(model, "module", model)
    sd = {k.replace("module.", ""): v for k, v in ckpt["model_state_dict"].items()}
    raw_model.load_state_dict(sd, strict=True)

    if init_from_ema:
        if ckpt.get("ema_state_dict") is not None:
            if ema is not None:
                ema.load_state_dict(ckpt["ema_state_dict"])
                ema.apply_shadow(raw_model)
                ema.backup = {}
            else:
                tmp_ema = EMAModel(raw_model, device=device)
                tmp_ema.load_state_dict(ckpt["ema_state_dict"])
                tmp_ema.apply_shadow(raw_model)
                tmp_ema.backup = {}
        disc_note = "дискриминатор сброшен"
        if disc is not None and ckpt.get("disc_state_dict") is not None:
            raw_d = getattr(disc, "module", disc)
            try:
                raw_d.load_state_dict(ckpt["disc_state_dict"], strict=True)
                if hasattr(raw_d, "steps_trained"):
                    raw_d.steps_trained.zero_()
                disc_note = "веса D сохранены (steps_trained=0 для warmup, opt_disc/ctrl сброшены)"
            except Exception as e_d:
                disc_note = f"веса D не подошли ({e_d}), инициализирован заново"
        if ckpt.get("ema_state_dict") is not None:
            print(
                f"[Resume] --init-from-ema: EMA-веса из {path} скопированы в ONLINE и EMA; "
                f"оптимизаторы сброшены, {disc_note} (step={int(ckpt.get('step', 0))}).",
                flush=True,
            )
        else:
            print(
                f"[Resume Warning] --init-from-ema запрошен, но ema_state_dict отсутствует в {path}; "
                f"используются ONLINE-веса, оптимизаторы сброшены, {disc_note}.",
                flush=True,
            )
        return int(ckpt.get("step", 0))

    # Сохраняем актуальные base_lr и имена групп до загрузки, чтобы новые CLI-настройки (напр., dca_lr) не затирались чекпоинтом
    desired_group_meta = [
        (g.get("name", f"g{i}"), float(g.get("base_lr", g["lr"])), float(g.get("weight_decay", 0.0)))
        for i, g in enumerate(opt_adamw.param_groups)
    ]
    adamw_sd = ckpt.get("opt_adamw_state_dict")
    if adamw_sd is not None:
        try:
            opt_adamw.load_state_dict(adamw_sd)
            for g, (g_name, g_base_lr, g_wd) in zip(opt_adamw.param_groups, desired_group_meta):
                g["name"] = g_name
                g["base_lr"] = g_base_lr
                g["weight_decay"] = g_wd
        except Exception as e:
            # Миграция со старого 3-группового чекпоинта [decay, nodecay+dca, scale_1d] на 4-групповый [decay, nodecay, scale_1d, dca]
            old_groups = adamw_sd.get("param_groups", [])
            old_state = adamw_sd.get("state", {})
            migrated = 0
            total_new = sum(len(g["params"]) for g in opt_adamw.param_groups)
            if len(old_groups) == 3 and len(opt_adamw.param_groups) == 4:
                # 1) Группы 0 (decay) и 2 (scale_1d) совпадают 1-в-1
                for gi in (0, 2):
                    old_pids = old_groups[gi]["params"]
                    new_ps = opt_adamw.param_groups[gi]["params"]
                    if len(old_pids) == len(new_ps):
                        for pid, p in zip(old_pids, new_ps):
                            st = old_state.get(pid)
                            if st and "exp_avg" in st and st["exp_avg"].shape == p.shape:
                                opt_adamw.state[p] = {
                                    k: (v.to(device=p.device) if isinstance(v, torch.Tensor) else v)
                                    for k, v in st.items()
                                }
                                migrated += 1
                # 2) Старая группа 1 содержала (nodecay + dca) в точном порядке raw_model.named_parameters()
                old_g1_pids = old_groups[1]["params"]
                g1_set = {id(p) for p in opt_adamw.param_groups[1]["params"]}
                g3_set = {id(p) for p in opt_adamw.param_groups[3]["params"]}
                combined_ps = [
                    p for _, p in raw_model.named_parameters()
                    if p.requires_grad and (id(p) in g1_set or id(p) in g3_set)
                ]
                if len(old_g1_pids) == len(combined_ps):
                    for pid, p in zip(old_g1_pids, combined_ps):
                        st = old_state.get(pid)
                        if st and "exp_avg" in st and st["exp_avg"].shape == p.shape:
                            opt_adamw.state[p] = {
                                k: (v.to(device=p.device) if isinstance(v, torch.Tensor) else v)
                                for k, v in st.items()
                            }
                            migrated += 1
                print(
                    f"[Resume] Миграция AdamW 3->4 групп (выделен DCA): перенесено {migrated}/{total_new} состояний параметров.",
                    flush=True,
                )
            else:
                print(f"[Resume Warning] AdamW state не загружен: {e}", flush=True)
    if opt_muon is not None and "opt_muon_state_dict" in ckpt:
        try:
            opt_muon.load_state_dict(ckpt["opt_muon_state_dict"])
        except Exception as e:
            print(f"[Resume Warning] OrthMuon state не загружен: {e}", flush=True)
    if ema is not None and ckpt.get("ema_state_dict") is not None:
        ema.load_state_dict(ckpt["ema_state_dict"])
    if scaler is not None and ckpt.get("scaler_state_dict") is not None:
        try:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        except Exception as e:
            print(f"[Resume Warning] GradScaler state не загружен: {e}", flush=True)
    if disc is not None:
        raw_disc = getattr(disc, "module", disc)
        disc_loaded = False
        if reset_disc:
            print(
                f"[Resume] --gan-reset-disc=True: пропуск disc/opt_disc/disc_ctrl/critic_gate — "
                f"{type(raw_disc).__name__} стартует с нуля (генератор и его оптимизаторы сохранены).",
                flush=True,
            )
        elif "disc_state_dict" in ckpt and ckpt["disc_state_dict"] is not None:
            dsd = ckpt["disc_state_dict"]
            cur_sd = raw_disc.state_dict()
            keys_match = set(dsd.keys()) == set(cur_sd.keys())
            shapes_match = keys_match and all(
                (not torch.is_tensor(cur_sd[k])) or (torch.is_tensor(dsd[k]) and dsd[k].shape == cur_sd[k].shape)
                for k in cur_sd
            )
            if not shapes_match:
                print(
                    f"[Resume] Пропуск disc_state_dict: архитектура дискриминатора в чекпоинте не совпадает с "
                    f"{type(raw_disc).__name__} — старт с нуля (steps_trained={int(raw_disc.steps_trained.item())}).",
                    flush=True,
                )
            else:
                try:
                    raw_disc.load_state_dict(dsd, strict=True)
                    disc_loaded = True
                    print(
                        f"[Resume] Загружен {type(raw_disc).__name__} (steps_trained={int(raw_disc.steps_trained.item())}).",
                        flush=True,
                    )
                except Exception as e:
                    print(f"[Resume Warning] disc_state_dict не загружен: {e}", flush=True)
        else:
            print(f"[Resume] Чекпоинт без disc_state_dict — {type(raw_disc).__name__} стартует с нуля.", flush=True)
        if opt_disc is not None and disc_loaded and ckpt.get("opt_disc_state_dict") is not None:
            try:
                opt_disc.load_state_dict(ckpt["opt_disc_state_dict"])
            except Exception as e:
                print(f"[Resume Warning] opt_disc state не загружен: {e}", flush=True)
        elif opt_disc is not None and not disc_loaded and ckpt.get("opt_disc_state_dict") is not None:
            print("[Resume] Пропуск opt_disc_state_dict из-за смены архитектуры дискриминатора — opt_disc стартует с нуля.", flush=True)
        if disc_ctrl is not None and disc_loaded and ckpt.get("disc_ctrl_state_dict") is not None:
            try:
                disc_ctrl.load_state_dict(ckpt["disc_ctrl_state_dict"])
                print(
                    f"[Resume] Восстановлен AdaptiveDiscController "
                    f"(ema_p={disc_ctrl.ema_p_fake:.3f}, lr_mult={disc_ctrl.lr_mult:.3f}, "
                    f"paused={disc_ctrl.d_paused}, upd={disc_ctrl.updates}).",
                    flush=True,
                )
            except Exception as e:
                print(f"[Resume Warning] disc_ctrl_state_dict не загружен: {e}", flush=True)
        if critic_gate is not None and disc_loaded and ckpt.get("critic_gate_state_dict") is not None:
            try:
                critic_gate.load_state_dict(ckpt["critic_gate_state_dict"])
                print(
                    f"[Resume] Восстановлен CriticReadinessGate "
                    f"(ready={critic_gate.ready}, streak={critic_gate.streak}, "
                    f"ema_w/m/s/r={critic_gate.ema_wrong:.2f}/{critic_gate.ema_mix:.2f}/"
                    f"{critic_gate.ema_shuf:.2f}/{critic_gate.ema_rep:.2f}, g_steps={critic_gate.post_gate_g_steps}).",
                    flush=True,
                )
            except Exception as e:
                print(f"[Resume Warning] critic_gate_state_dict не загружен: {e}", flush=True)

    step = int(ckpt.get("step", 0))
    print(f"[Resume] Восстановлено состояние Phase 3 Alt с шага {step} ({path}).", flush=True)
    return step


def sample_per_cell_t(
    t_base: float,
    n_cells: int,
    device: torch.device,
    jitter_sigma: float = 0.55,
    delta_max: float = 0.12,
    crystal_prob: float = 0.04,
) -> torch.Tensor:
    """
    Независимое поячеечное время шума t_i in [0, min(1.0, t_base + delta)]
    вокруг глобального t_base:
    - При t_base >= 0.999 (полный шум t=1.0): строго 1.0 для всех ячеек.
    - При t_base < 1.0:
      * Основная масса: logit-normal разброс вокруг t_base с верхней границей
        t_upper = min(0.995, t_base + delta), где delta = min(delta_max, 0.25 * (1 - t_base)).
      * Редкий левый хвост («ранний кристалл»): с малой вероятностью
        p = crystal_prob * (1 - t_base) отдельная ячейка попадает в 0.0 (50%)
        или в почти чистое U(0.0, 0.15 * t_base) (50%).
    """
    tb = float(t_base)
    if tb >= 0.999:
        return torch.ones(n_cells, device=device, dtype=torch.float32)
    if float(jitter_sigma) <= 0.0 and float(crystal_prob) <= 0.0:
        return torch.full((n_cells,), tb, device=device, dtype=torch.float32)

    tb_c = max(1e-3, min(0.995, tb))
    delta = min(float(delta_max), 0.25 * (1.0 - tb_c))
    t_upper = min(0.995, tb_c + delta)
    if float(jitter_sigma) > 0.0:
        logit_base = math.log(tb_c / (1.0 - tb_c))
        t_cells = torch.sigmoid(
            logit_base + torch.randn(n_cells, device=device, dtype=torch.float32) * float(jitter_sigma)
        ).clamp(min=0.0, max=t_upper)
    else:
        t_cells = torch.full((n_cells,), tb_c, device=device, dtype=torch.float32)

    p_cryst = max(0.0, float(crystal_prob)) * (1.0 - tb_c)
    if p_cryst > 0.0:
        cryst_mask = torch.rand(n_cells, device=device) < p_cryst
        if bool(cryst_mask.any().item()):
            n_cryst = int(cryst_mask.sum().item())
            exact_zero = torch.rand(n_cryst, device=device) < 0.5
            near_zero = torch.empty(n_cryst, device=device, dtype=torch.float32).uniform_(0.0, 0.15 * tb_c)
            t_cells[cryst_mask] = torch.where(exact_zero, torch.zeros_like(near_zero), near_zero)
    return t_cells


def apply_concept_swap_corruption(
    V_t: torch.Tensor,
    V_0: torch.Tensor,
    t_mat: torch.Tensor,
    swap_prob: float = 0.25,
    min_frac: float = 0.05,
    max_frac: float = 0.25,
    t_min: float = 0.35,
    t_max: float = 0.85,
    noise_mix_prob: float = 0.35,
    delta: float = 0.35,
    sigma_noise: float = SIGMA_NOISE,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """
    Uniform-State (Concept-Swap) Corruption (по мотивам Basil-1B):
    с вероятностью `swap_prob` на пример заменяет `min_frac..max_frac` ячеек ответа (`1..N-1`)
    на чужие реальные концепты из другого примера батча (при B=1 — перестановка позиций),
    выставляя их `t_mat` в `[t_min, t_max]`.

    Чужой концепт лежит на реальном многообразии (низкий `radar_sigma`), что отучает ядро
    слепо доверять `radar_sigma` и учит переписывать ошибочные черновики по промпту и соседям.
    Ячейка SEP (`idx=0`) никогда не затрагивается.
    """
    if swap_prob <= 0.0 or max_frac <= 0.0 or V_t.shape[1] <= 2:
        return V_t, t_mat, 0.0

    B, N = V_t.shape[0], V_t.shape[1]
    n_ans = N - 1
    device = V_t.device
    lo_f = max(0.0, min(float(min_frac), float(max_frac)))
    hi_f = max(lo_f, min(1.0, float(max_frac)))

    do_swap = torch.rand(B, device=device) < float(swap_prob)
    if not bool(do_swap.any().item()):
        return V_t, t_mat, 0.0

    V_out = V_t.clone()
    t_out = t_mat.clone()
    total_swapped = 0

    for b in range(B):
        if not bool(do_swap[b].item()):
            continue
        frac = float(torch.empty(1, device=device).uniform_(lo_f, hi_f).item())
        n_swap = max(1, min(n_ans, int(round(n_ans * frac))))

        # Строго не трогаем почти чистые примеры (mean t < 0.25) и чистые якоря (t <= 0.05)
        if float(t_out[b, 1:].mean().item()) < 0.25:
            continue
        non_anchor = torch.nonzero(t_out[b, 1:] > 0.05, as_tuple=False).squeeze(-1)
        n_non_anchor = int(non_anchor.numel())
        if n_non_anchor == 0:
            continue
        n_swap_b = min(n_swap, n_non_anchor)
        perm = torch.randperm(n_non_anchor, device=device)[:n_swap_b]
        ans_idx = non_anchor[perm]
        cell_idx = ans_idx + 1  # смещение на SEP

        if B >= 2:
            shift = int(torch.randint(1, B, (1,), device=device).item())
            src_b = (b + shift) % B
            src_pos = torch.randint(1, N, (n_swap_b,), device=device)
            foreign = V_0[src_b, src_pos].float()
        else:
            # При B=1 берём концепты с других позиций того же ответа (циклический сдвиг >= 1)
            pos_shift = int(torch.randint(1, max(2, n_ans), (1,), device=device).item())
            src_pos = ((ans_idx + pos_shift) % n_ans) + 1
            foreign = V_0[0, src_pos].float()

        # В (1 - noise_mix_prob) случаев подставляем чистый чужой концепт (низкий radar_sigma),
        # в noise_mix_prob случаев — слегка зашумлённый чужой концепт (t_small in [0.05, 0.25]).
        if float(torch.rand(1, device=device).item()) < float(noise_mix_prob):
            t_small = torch.empty((1, n_swap_b), device=device, dtype=torch.float32).uniform_(0.05, 0.25)
            foreign = add_axis_shifted_noise(
                foreign.unsqueeze(0),
                t_small,
                torch.randn_like(foreign.unsqueeze(0)),
                delta=delta,
                sigma_noise=sigma_noise,
            ).squeeze(0)

        V_out[b, cell_idx] = foreign.to(V_out.dtype)
        t_out[b, cell_idx] = torch.empty(n_swap_b, device=device, dtype=t_out.dtype).uniform_(
            float(t_min), float(t_max)
        )
        total_swapped += n_swap_b

    t_out[:, 0] = 0.0
    swapped_frac = float(total_swapped) / float(max(1, B * n_ans))
    return V_out, t_out, swapped_frac


def eb_accept_mask(
    scores: torch.Tensor,
    gamma: float,
    done_mask: Optional[torch.Tensor] = None,
    max_gap: Optional[float] = None,
    min_k: int = 1,
) -> torch.Tensor:
    """
    Entropy-Bound acceptance mask (Basil-1B Eq. 6 + опциональный порог `max_gap` из Gated-OF).
    Принимает максимальный префикс отсортированных по возрастанию неуверенности открытых ячеек:
        sum_{j=1}^{k-1} s_(j) <= gamma   и   s_(j) - s_(1) <= max_gap,
    с нижней границей `min_k` (для равномерного закрытия холста за `max_waves` волн).
    """
    if scores.ndim != 1:
        raise ValueError(f"eb_accept_mask expects 1D scores tensor, got shape {tuple(scores.shape)}")
    n = int(scores.numel())
    if n == 0:
        return torch.zeros(0, dtype=torch.bool, device=scores.device)
    if done_mask is not None and bool(done_mask.all().item()):
        return torch.zeros(n, dtype=torch.bool, device=scores.device)

    eff = scores.float()
    if done_mask is not None:
        eff = eff.masked_fill(done_mask, float("inf"))
        n_open = int((~done_mask).sum().item())
    else:
        n_open = n

    order = torch.argsort(eff, descending=False)
    sorted_s = eff[order[:n_open]]
    err = torch.cumsum(sorted_s, dim=0) - sorted_s
    n_eb = max(1, min(int((err <= float(gamma)).sum().item()), n_open))
    if max_gap is not None and float(max_gap) > 0.0 and n_eb > 1:
        within_gap = (sorted_s[:n_eb] - sorted_s[0]) <= float(max_gap)
        n_eb = max(1, int(within_gap.sum().item()))

    n_acc = max(int(min_k), n_eb)
    n_acc = max(1, min(n_acc, n_open))

    acc = torch.zeros(n, dtype=torch.bool, device=scores.device)
    acc[order[:n_acc]] = True
    return acc


def sample_alt_noise_schedule(
    batch_size: int,
    device: torch.device,
    i_last: Optional[torch.Tensor] = None,
    seq_len: int = N_CANVAS,
    mode: str = "high_noise",
    cell_t_jitter: float = 0.55,
    cell_t_crystal_prob: float = 0.04,
) -> torch.Tensor:
    """
    Расписание сэмплирования шума Phase 3 Alt:
    - mode='balanced': исходный sample_mixed_noise_schedule (25% High-Noise, 20% Flat med~0.73, 20% Prefix, 20% Cloze, 15% Wave).
    - mode='structured': без плоского шума в GT-ветке:
      * 35% Cloze & Crystal Anchors
      * 30% Prefix / Bidirectional Block-Infill
      * 20% Rolling Wave Gradient (forward / reverse / center-out)
      * 15% Wide Per-Cell Diffusion Forcing (минимум 1 ранняя ячейка)
    - mode='high_noise': сдвиг распределения в зону высокого шума (t >= 0.75) для ускоренного дообучения hi-метрик
      с независимым поячеечным шумом t_i in [0, t + delta] во всех режимах, кроме t = 1.0:
      * 40% High-Noise / Pure-Start: 40% ровно t=1.0, 60% U(0.78, 1.0) с поячеечным разбросом
      * 25% High-Shifted Diffusion: t ~ Sigmoid(N(1.5, 0.9)) (медиана ~0.82) с поячеечным разбросом
      * 15% Causal Prefix / Block-AR: чистый префикс 1..cut, хвост в t=1.0 (60%) или поячеечный U(0.65, 1.0)
      * 10% Cloze & Crystal Anchors: 15-55% чистых/мягких якорей, остальные в t=1.0 (60%) или поячеечный U(0.65, 1.0)
      * 10% Rolling Wave Gradient: [0.05..0.30] -> [0.85..1.0].
    """
    if mode == "gan_split":
        # Чистая диффузия строго на t <= 0.92 (0% ячеек на t=1.0) для бесконфликтного разделения ролей с 1-Step GAN на t=1.0:
        # 50% High-to-Mid (t_base ~ U(0.50, 0.90)) + 40% Mid-to-Low (t_base ~ U(0.02, 0.60)) + 10% легкий Cloze (10-30% якорей)
        n_ans = int(seq_len) - 1
        t_mat = torch.zeros(batch_size, int(seq_len), device=device, dtype=torch.float32)
        regimes = torch.rand(batch_size, device=device)

        for b in range(batch_size):
            r = float(regimes[b].item())
            if r < 0.50:
                t_base = float(torch.empty(1, device=device).uniform_(0.50, 0.90).item())
                t_ans = sample_per_cell_t(
                    t_base, n_ans, device, jitter_sigma=cell_t_jitter, crystal_prob=cell_t_crystal_prob
                ).clamp(max=0.92)
            elif r < 0.90:
                t_base = float(torch.empty(1, device=device).uniform_(0.02, 0.60).item())
                t_ans = sample_per_cell_t(
                    t_base, n_ans, device, jitter_sigma=cell_t_jitter, crystal_prob=cell_t_crystal_prob
                ).clamp(max=0.92)
            else:
                p_clean = float(torch.empty(1, device=device).uniform_(0.10, 0.30).item())
                n_clean = max(1, min(n_ans - 1, int(round(n_ans * p_clean))))
                clean_idx = torch.randperm(n_ans, device=device)[:n_clean]
                t_base = float(torch.empty(1, device=device).uniform_(0.30, 0.90).item())
                t_ans = sample_per_cell_t(
                    t_base, n_ans, device, jitter_sigma=0.35, crystal_prob=0.0
                ).clamp(max=0.92)
                if float(torch.rand(1, device=device).item()) < 0.70:
                    t_ans[clean_idx] = 0.0
                else:
                    t_ans[clean_idx] = torch.empty(n_clean, device=device, dtype=torch.float32).uniform_(0.01, 0.10)
            t_mat[b, 1:] = t_ans
        t_mat[:, 0] = 0.0
        return t_mat

    if mode == "any_order":
        # Balanced Any-Order Diffusion Forcing (ADR 154, совместим с 1-step GAN на t=1.0):
        # 50% Standard Diffusion без якорей (t_base <= 0.92; удерживает Rollout(t65->0), CFG_contrast, Sim_Gr, VOID_F1)
        # 30% Any-Order Wave Crystallization (5-45% чистых якорей + активная волна t_wave<=0.92 + замороженный фон t=1.0)
        # 15% Dense Any-Order Cloze (5-45% чистых якорей + все остальные на t_wave<=0.92)
        # 5%  Wave-1 Partial Start (0% якорей, 15-35% активны на t_wave<=0.92, остальные t=1.0)
        n_ans = int(seq_len) - 1
        t_mat = torch.zeros(batch_size, int(seq_len), device=device, dtype=torch.float32)
        regimes = torch.rand(batch_size, device=device)

        for b in range(batch_size):
            r = float(regimes[b].item())
            if r < 0.50:
                # 50% Standard Diffusion без якорей (верх ограничен 0.92, чтобы не тянуть t=1.0 в барицентр против 1-step GAN)
                if float(torch.rand(1, device=device).item()) < 0.50:
                    t_base = float(torch.empty(1, device=device).uniform_(0.50, 0.92).item())
                else:
                    t_base = float(torch.empty(1, device=device).uniform_(0.02, 0.65).item())
                t_ans = sample_per_cell_t(
                    t_base, n_ans, device, jitter_sigma=cell_t_jitter, crystal_prob=cell_t_crystal_prob
                ).clamp(max=0.95)
            elif r < 0.80:
                # 30% Any-Order Wave Crystallization: 5-45% чистых якорей + активная волна + замороженные t=1.0
                p_clean = float(torch.empty(1, device=device).uniform_(0.05, 0.45).item())
                n_clean = max(1, min(n_ans - 1, int(round(n_ans * p_clean))))
                perm = torch.randperm(n_ans, device=device)
                clean_idx = perm[:n_clean]
                rem_idx = perm[n_clean:]
                n_rem = int(rem_idx.numel())
                p_act = float(torch.empty(1, device=device).uniform_(0.20, 1.0).item())
                n_act = max(1, min(n_rem, int(round(n_rem * p_act))))
                act_idx = rem_idx[:n_act]
                froz_idx = rem_idx[n_act:]

                t_ans = torch.ones(n_ans, device=device, dtype=torch.float32)
                if float(torch.rand(1, device=device).item()) < 0.80:
                    t_ans[clean_idx] = 0.0
                else:
                    t_ans[clean_idx] = torch.empty(n_clean, device=device, dtype=torch.float32).uniform_(0.01, 0.10)

                t_wave = float(torch.empty(1, device=device).uniform_(0.05, 0.92).item())
                jitter = torch.empty(n_act, device=device, dtype=torch.float32).uniform_(-0.05, 0.05)
                t_ans[act_idx] = (t_wave + jitter).clamp(0.01, 0.95)
                if froz_idx.numel() > 0:
                    t_ans[froz_idx] = 1.0
            elif r < 0.95:
                # 15% Dense Any-Order Cloze: 5-45% чистых якорей + все остальные на t_wave<=0.92
                p_clean = float(torch.empty(1, device=device).uniform_(0.05, 0.45).item())
                n_clean = max(1, min(n_ans - 1, int(round(n_ans * p_clean))))
                perm = torch.randperm(n_ans, device=device)
                clean_idx = perm[:n_clean]
                t_wave = float(torch.empty(1, device=device).uniform_(0.05, 0.92).item())
                t_ans = sample_per_cell_t(
                    t_wave, n_ans, device, jitter_sigma=0.35, crystal_prob=0.0
                ).clamp(max=0.95)
                if float(torch.rand(1, device=device).item()) < 0.85:
                    t_ans[clean_idx] = 0.0
                else:
                    t_ans[clean_idx] = torch.empty(n_clean, device=device, dtype=torch.float32).uniform_(0.01, 0.10)
            else:
                # 5% Wave-1 Partial Start: 0% якорей, 15-35% активны на t_wave<=0.92, остальные заморожены на t=1.0
                p_act = float(torch.empty(1, device=device).uniform_(0.15, 0.35).item())
                n_act = max(1, min(n_ans - 1, int(round(n_ans * p_act))))
                perm = torch.randperm(n_ans, device=device)
                act_idx = perm[:n_act]
                t_ans = torch.ones(n_ans, device=device, dtype=torch.float32)
                t_wave = float(torch.empty(1, device=device).uniform_(0.05, 0.92).item())
                jitter = torch.empty(n_act, device=device, dtype=torch.float32).uniform_(-0.05, 0.05)
                t_ans[act_idx] = (t_wave + jitter).clamp(0.01, 0.95)

            t_mat[b, 1:] = t_ans
        t_mat[:, 0] = 0.0
        return t_mat

    if mode == "structured":
        n_ans = int(seq_len) - 1
        t_mat = torch.zeros(batch_size, int(seq_len), device=device, dtype=torch.float32)
        regimes = torch.rand(batch_size, device=device)

        for b in range(batch_size):
            r = float(regimes[b].item())
            n_c = int(i_last[b].item()) if i_last is not None else n_ans
            n_c = max(2, min(n_c, n_ans))

            if r < 0.35:
                # 35% Cloze & Crystal Anchors
                t_ans = torch.empty(n_ans, device=device, dtype=torch.float32).uniform_(0.55, 0.995)
                keep_frac = 0.15 + 0.40 * float(torch.rand(1, device=device).item())
                n_anchors = max(1, min(n_c - 1, int(round(n_c * keep_frac))))
                anchor_idx = torch.randperm(n_c, device=device)[:n_anchors]
                if float(torch.rand(1, device=device).item()) < 0.65:
                    t_ans[anchor_idx] = 0.0
                else:
                    t_ans[anchor_idx] = torch.empty(n_anchors, device=device, dtype=torch.float32).uniform_(0.01, 0.15)
            elif r < 0.65:
                # 30% Prefix / Bidirectional Block-Infill
                max_cut = int(i_last[b].item()) - 1 if i_last is not None else n_ans - 1
                max_cut = max(1, min(max_cut, n_ans - 1))
                if float(torch.rand(1, device=device).item()) < 0.5 and max_cut >= 8:
                    step_blk = 16 if (max_cut >= 16 and float(torch.rand(1, device=device).item()) < 0.5) else 8
                    choices = [c for c in range(step_blk, max_cut + 1, step_blk)]
                    cut = choices[int(torch.randint(0, len(choices), (1,)).item())] if choices else max_cut
                else:
                    cut = int(torch.randint(1, max_cut + 1, (1,)).item())

                t_ans = torch.empty(n_ans, device=device, dtype=torch.float32).uniform_(0.65, 0.995)
                if float(torch.rand(1, device=device).item()) < 0.80:
                    t_ans[:cut] = 0.0
                else:
                    t_ans[:cut] = torch.empty(cut, device=device, dtype=torch.float32).uniform_(0.01, 0.12)

                if float(torch.rand(1, device=device).item()) < 0.50:
                    blk_len = int(torch.randint(8, 25, (1,)).item())
                    blk_end = min(n_ans, cut + blk_len)
                    if blk_end > cut:
                        t_blk_base = float(torch.empty(1, device=device).uniform_(0.60, 0.98).item())
                        t_ans[cut:blk_end] = sample_per_cell_t(
                            t_blk_base, blk_end - cut, device, jitter_sigma=cell_t_jitter, crystal_prob=cell_t_crystal_prob
                        )
                    if blk_end < n_ans:
                        if float(torch.rand(1, device=device).item()) < 0.35:
                            if float(torch.rand(1, device=device).item()) < 0.5:
                                t_ans[blk_end:] = 0.0
                            else:
                                t_ans[blk_end:] = torch.empty(n_ans - blk_end, device=device, dtype=torch.float32).uniform_(0.01, 0.12)
                        else:
                            t_suf = float(torch.empty(1, device=device).uniform_(0.75, 0.995).item())
                            t_ans[blk_end:] = sample_per_cell_t(
                                t_suf, n_ans - blk_end, device, jitter_sigma=cell_t_jitter, crystal_prob=cell_t_crystal_prob
                            )
                else:
                    t_tail = float(torch.empty(1, device=device).uniform_(0.65, 0.99).item())
                    t_ans[cut:] = sample_per_cell_t(
                        t_tail, n_ans - cut, device, jitter_sigma=cell_t_jitter, crystal_prob=cell_t_crystal_prob
                    )
            elif r < 0.85:
                # 20% Rolling Wave Gradient (forward / reverse / center-out)
                t_start = float(torch.empty(1, device=device).uniform_(0.02, 0.25).item())
                t_end = float(torch.empty(1, device=device).uniform_(0.80, 0.995).item())
                w_mode = float(torch.rand(1, device=device).item())
                if w_mode < 0.60:
                    grad_t = torch.linspace(t_start, t_end, n_ans, device=device)
                elif w_mode < 0.85:
                    grad_t = torch.linspace(t_end, t_start, n_ans, device=device)
                else:
                    center_u = torch.abs(torch.linspace(-1.0, 1.0, n_ans, device=device))
                    grad_t = t_start + (t_end - t_start) * center_u
                jitter = torch.empty(n_ans, device=device).uniform_(-0.08, 0.08)
                t_ans = (grad_t + jitter).clamp(0.0, 0.995)
            else:
                # 15% Wide Per-Cell Diffusion Forcing
                t_base = float(torch.sigmoid(torch.randn(1, device=device) * 1.1 + 0.8).clamp(0.15, 0.95).item())
                t_ans = sample_per_cell_t(
                    t_base,
                    n_ans,
                    device,
                    jitter_sigma=max(0.85, float(cell_t_jitter)),
                    crystal_prob=max(0.08, float(cell_t_crystal_prob)),
                )
                if float(t_ans.min().item()) > 0.25:
                    pos0 = int(torch.randint(0, n_c, (1,), device=device).item())
                    t_ans[pos0] = float(torch.empty(1, device=device).uniform_(0.0, 0.20).item())

            t_mat[b, 1:] = t_ans
        t_mat[:, 0] = 0.0
        return t_mat

    if mode != "high_noise":
        return sample_mixed_noise_schedule(batch_size, device, i_last=i_last, seq_len=seq_len)

    n_ans = int(seq_len) - 1
    t_mat = torch.zeros(batch_size, int(seq_len), device=device, dtype=torch.float32)
    regimes = torch.rand(batch_size, device=device)

    for b in range(batch_size):
        r = float(regimes[b].item())
        if r < 0.40:
            if float(torch.rand(1, device=device).item()) < 0.40:
                t_mat[b, 1:] = 1.0
            else:
                t_hi = float(torch.empty(1, device=device).uniform_(0.78, 0.995).item())
                t_mat[b, 1:] = sample_per_cell_t(
                    t_hi, n_ans, device, jitter_sigma=cell_t_jitter, crystal_prob=cell_t_crystal_prob
                )
        elif r < 0.65:
            t_flat = float(torch.sigmoid(torch.randn(1, device=device) * 0.9 + 1.5).clamp(0.01, 0.995).item())
            t_mat[b, 1:] = sample_per_cell_t(
                t_flat, n_ans, device, jitter_sigma=cell_t_jitter, crystal_prob=cell_t_crystal_prob
            )
        elif r < 0.80:
            max_cut = int(i_last[b].item()) - 1 if i_last is not None else n_ans - 1
            max_cut = max(0, min(max_cut, n_ans - 1))
            if max_cut > 0:
                if float(torch.rand(1, device=device).item()) < 0.5 and max_cut >= 8:
                    step_blk = 16 if (max_cut >= 16 and float(torch.rand(1, device=device).item()) < 0.5) else 8
                    choices = list(range(0, max_cut + 1, step_blk))
                    cut = choices[int(torch.randint(0, len(choices), (1,)).item())]
                else:
                    cut = int(torch.randint(0, max_cut + 1, (1,)).item())
            else:
                cut = 0

            t_ans = torch.ones(n_ans, device=device, dtype=torch.float32)
            if float(torch.rand(1, device=device).item()) < 0.5:
                blk_len = int(torch.randint(8, 25, (1,)).item())
                blk_end = min(n_ans, cut + blk_len)
                if blk_end > cut:
                    if float(torch.rand(1, device=device).item()) < 0.60:
                        t_ans[cut:blk_end] = 1.0
                    else:
                        t_ans[cut:blk_end] = torch.empty(blk_end - cut, device=device).uniform_(0.65, 1.0)
            else:
                if float(torch.rand(1, device=device).item()) < 0.60:
                    t_ans[cut:] = 1.0
                else:
                    t_tail = float(torch.empty(1, device=device).uniform_(0.65, 0.995).item())
                    t_ans[cut:] = sample_per_cell_t(
                        t_tail, n_ans - cut, device, jitter_sigma=cell_t_jitter, crystal_prob=cell_t_crystal_prob
                    )
            if cut > 0:
                t_ans[:cut] = 0.0
            t_mat[b, 1:] = t_ans
        elif r < 0.90:
            if float(torch.rand(1, device=device).item()) < 0.60:
                t_ans = torch.ones(n_ans, device=device, dtype=torch.float32)
            else:
                t_ans = torch.empty(n_ans, device=device, dtype=torch.float32).uniform_(0.65, 1.0)
            n_c = int(i_last[b].item()) if i_last is not None else n_ans
            n_c = max(2, min(n_c, n_ans))
            keep_frac = 0.15 + 0.40 * float(torch.rand(1, device=device).item())
            n_anchors = max(1, min(n_c - 1, int(round(n_c * keep_frac))))
            anchor_idx = torch.randperm(n_c, device=device)[:n_anchors]
            if float(torch.rand(1, device=device).item()) < 0.65:
                t_ans[anchor_idx] = 0.0
            else:
                t_ans[anchor_idx] = torch.empty(n_anchors, device=device).uniform_(0.01, 0.15)
            t_mat[b, 1:] = t_ans
        else:
            t_start = 0.05 + 0.25 * float(torch.rand(1, device=device).item())
            t_end = 0.85 + 0.15 * float(torch.rand(1, device=device).item())
            grad_t = torch.linspace(t_start, t_end, n_ans, device=device)
            jitter = torch.empty(n_ans, device=device).uniform_(-0.03, 0.03)
            t_mat[b, 1:] = (grad_t + jitter).clamp(0.01, 1.0)
    return t_mat


def crop_batch_for_gpu(
    V_prompt: torch.Tensor,
    V_0: torch.Tensor,
    p_valid: torch.Tensor,
    i_last: torch.Tensor,
    w_cell: torch.Tensor,
    ans_targets: torch.Tensor,
    is_cw_cell: Optional[torch.Tensor] = None,
    full_prob: float = 0.25,
    align: int = 8,
    void_pad: int = 8,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """
    GPU/CPU Dynamic Crop батча по фактической длине (L_p, i_last) (§7.5):
    - С вероятностью `full_prob` (25%) оставляет полный холст (64 / 128) против сдвига распределения длины;
    - Иначе обрезает промпт до кратного `align` (min 8) и холст до `min(128, max(i_last) + void_pad)` (кратно `align`);
    - Отключается на XLA/TPU для сохранения 100% статического графа.
    """
    if V_0.device.type == "xla" or float(torch.rand(1).item()) < float(full_prob):
        return V_prompt, V_0, p_valid, w_cell, ans_targets, is_cw_cell

    max_lp = max(1, int(p_valid.sum(dim=-1).max().item()))
    n_p_crop = min(V_prompt.shape[1], max(align, ((max_lp + align - 1) // align) * align))

    max_la = max(1, int(i_last.max().item()))
    n_a_raw = max_la + 1 + void_pad  # +1 за SEP на pos 0
    n_a_crop = min(V_0.shape[1], max(align * 2, ((n_a_raw + align - 1) // align) * align))

    V_prompt_c = V_prompt[:, :n_p_crop]
    p_valid_c = p_valid[:, :n_p_crop]
    V_0_c = V_0[:, :n_a_crop]
    w_cell_c = w_cell[:, :n_a_crop]
    ans_targets_c = ans_targets[:, : (n_a_crop - 1) * 4]
    is_cw_c = is_cw_cell[:, :n_a_crop] if is_cw_cell is not None else None
    return V_prompt_c, V_0_c, p_valid_c, w_cell_c, ans_targets_c, is_cw_c


class LengthBucketBatchSampler:
    """Группирует примеры близкой длины внутри мега-чанков для максимальной экономии GPU Dynamic Crop (§7.5)."""

    def __init__(
        self,
        lengths: List[int],
        batch_size: int,
        drop_last: bool = True,
        megabatch_mult: int = 16,
    ):
        self.lengths = list(lengths)
        self.batch_size = int(batch_size)
        self.drop_last = bool(drop_last)
        self.megabatch_mult = max(1, int(megabatch_mult))
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self):
        gen = torch.Generator()
        gen.manual_seed(1337 + self.epoch)
        n = len(self.lengths)
        perm = torch.randperm(n, generator=gen).tolist()
        mega_sz = self.batch_size * self.megabatch_mult
        batches: List[List[int]] = []
        for s in range(0, n, mega_sz):
            chunk = perm[s : s + mega_sz]
            chunk.sort(key=lambda idx: self.lengths[idx])
            for b in range(0, len(chunk), self.batch_size):
                batch = chunk[b : b + self.batch_size]
                if len(batch) == self.batch_size or (not self.drop_last and len(batch) > 0):
                    batches.append(batch)
        b_perm = torch.randperm(len(batches), generator=gen).tolist()
        for bi in b_perm:
            yield batches[bi]

    def __len__(self) -> int:
        if self.drop_last:
            return len(self.lengths) // self.batch_size
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size


def _infer_content_word_mask_from_targets(
    ans_targets: torch.Tensor,
    stopword_mask: torch.Tensor,
) -> torch.Tensor:
    """Fallback-восстановление маски is_content_word_cell (B, N_canvas) из ans_targets для старых кэшей."""
    B, T = ans_targets.shape
    n_ans = T // 4
    cells = ans_targets.view(B, n_ans, 4)
    non_pad = (cells != PAD_TOKEN_ID) & (cells != -100)
    safe_ids = cells.clamp(0, stopword_mask.numel() - 1)
    non_stop = non_pad & (~stopword_mask[safe_ids])
    n_np = non_pad.float().sum(dim=-1)
    n_ns = non_stop.float().sum(dim=-1)
    is_cw_ans = (n_np > 0) & (n_ns >= 0.5 * n_np.clamp(min=1.0))
    return torch.cat([torch.zeros((B, 1), device=ans_targets.device, dtype=torch.bool), is_cw_ans], dim=1)


def _run_alt_validation(
    raw_model: nn.Module,
    encoder: nn.Module,
    decoder: Optional[nn.Module],
    tokenizer: Any,
    val_dataloader: DataLoader,
    sw_dev: torch.Tensor,
    sep_cpu: torch.Tensor,
    void_cpu: torch.Tensor,
    env: AltEnvironmentConfig,
    args: argparse.Namespace,
    ema: Optional[EMAModel],
    opt_muon: Optional[OrthMuon],
    opt_adamw: torch.optim.AdamW,
    scaler: Optional[torch.amp.GradScaler],
    step: int,
    best_sim_gr: float,
    sync_gcs_flag: bool,
    use_wandb: bool,
    save_best: bool = True,
    disc: Optional[nn.Module] = None,
    opt_disc: Optional[torch.optim.Optimizer] = None,
) -> float:
    """Выполняет полный цикл валидации на EMA-весах с поэтапным логированием времени."""
    t_val_start = time.time()
    print(f"  [Alt Eval @ {step}] Старт валидации (batches={args.eval_batches}, gen_steps={args.gen_steps})...", flush=True)
    if ema is not None:
        ema.apply_shadow(raw_model)
    try:
        raw_model.set_diagnostics_capture(True)
        eval_dec = decoder if (not args.no_eval_decoder) else None

        t_ep3 = time.time()
        val_res = evaluate_phase3(
            model=raw_model,
            encoder=encoder,
            decoder=eval_dec,
            tokenizer=tokenizer,
            val_dataloader=val_dataloader,
            stopword_mask=sw_dev,
            sep_concept=sep_cpu,
            void_concept=void_cpu,
            device=env.device,
            use_amp=env.use_amp,
            amp_dtype=env.amp_dtype,
            max_batches=args.eval_batches,
            run_generation_check=(eval_dec is not None and not args.no_gen_check),
            gen_steps=args.gen_steps,
        )
        print(f"  [Alt Eval @ {step}] evaluate_phase3 завершен за {time.time() - t_ep3:.2f}s", flush=True)

        raw_model.set_diagnostics_capture(False)
        t_diag = time.time()
        val_res.update(raw_model.collect_v2_diagnostics())
        print(f"  [Alt Eval @ {step}] collect_v2_diagnostics завершен за {time.time() - t_diag:.2f}s", flush=True)

        if int(args.cfg_dsim_batches) > 0:
            t_dsim = time.time()
            val_res.update(
                evaluate_cfg_dsim(
                    model=raw_model,
                    encoder=encoder,
                    val_dataloader=val_dataloader,
                    stopword_mask=sw_dev,
                    sep_concept=sep_cpu,
                    device=env.device,
                    use_amp=env.use_amp,
                    amp_dtype=env.amp_dtype,
                    max_batches=int(args.cfg_dsim_batches),
                )
            )
            print(f"  [Alt Eval @ {step}] evaluate_cfg_dsim завершен за {time.time() - t_dsim:.2f}s", flush=True)

        if eval_dec is not None:
            t_probe = time.time()
            val_res.update(
                evaluate_rollout_t90_probe(
                    model=raw_model,
                    encoder=encoder,
                    decoder=eval_dec,
                    val_dataloader=val_dataloader,
                    stopword_mask=sw_dev,
                    sep_concept=sep_cpu,
                    void_concept=void_cpu,
                    device=env.device,
                    use_amp=env.use_amp,
                    amp_dtype=env.amp_dtype,
                    ao_eb_gamma=float(getattr(args, "ao_eb_gamma", 0.50)),
                    ao_eb_max_gap=float(getattr(args, "ao_eb_max_gap", 0.35)),
                    ao_eb_metric=str(getattr(args, "ao_eb_metric", "ent")),
                    ao_max_waves=int(getattr(args, "ao_max_waves", 8)),
                )
            )
            print(f"  [Alt Eval @ {step}] evaluate_rollout_t90_probe завершен за {time.time() - t_probe:.2f}s", flush=True)
    finally:
        raw_model.set_diagnostics_capture(False)
        if ema is not None:
            ema.restore(raw_model)

    gen_samples = val_res.pop("gen_samples", [])
    print(
        f"  [Alt Eval @ {step}] Sim_Gr={val_res['val/sim_gr_denoising']:.4f} (hi={val_res['val/sim_gr_hi']:.4f}) | "
        f"TokAcc={val_res.get('val/tok_acc_low', 0.0):.3f} (hi={val_res.get('val/tok_acc_hi', 0.0):.3f}, CE_hi={val_res.get('val/ce_loss_hi', 0.0):.2f}) | "
        f"CFG={val_res['val/cfg_contrast']:.4f} (hi={val_res['val/cfg_contrast_hi']:.4f}) | "
        f"CFG_dSim(t50/t75/t95)={val_res.get('val/cfg_dsim_t50', 0.0):+.4f}/"
        f"{val_res.get('val/cfg_dsim_t75', 0.0):+.4f}/{val_res.get('val/cfg_dsim_t95', 0.0):+.4f} | "
        f"VOID_F1={val_res['val/void_f1']:.4f} (pm1={val_res['val/void_start_pm1']:.3f}) | "
        f"orth={val_res.get('val/orth_err', 0.0):.3f} spec={val_res.get('val/spec_l1', 0.0):.4f} | "
        f"blk(s/y/p)={val_res.get('val/err_sem', 0.0):.4f}/{val_res.get('val/err_syn', 0.0):.4f}/{val_res.get('val/err_pos', 0.0):.4f} | "
        f"radar={val_res['val/radar_sigma_cell']:.3f} | "
        f"sink_c={val_res['val/sink_attn_content']:.3f} (hi={val_res['val/sink_attn_content_hi']:.3f}) | "
        f"rk={val_res['val/rk_eff_content']:.2f} | "
        f"adaln_min={val_res['val/sigma_adaln_min']:.2e}"
        + (
            f" (r_eff={val_res['val/adaln_r_eff_mean']:.1f}/k99={val_res['val/adaln_k99_max']:.0f})"
            if "val/adaln_r_eff_mean" in val_res
            else ""
        )
        + f" | total={time.time() - t_val_start:.2f}s",
        flush=True,
    )
    if "val/rollout_t65_sim_gr" in val_res:
        ao_str = ""
        if "val/anchor_infill_sim_gr" in val_res:
            ao_str = (
                f" | OneStep(t1): div={val_res.get('val/onestep_t1_div', 0.0):.3f} "
                f"rad={val_res.get('val/onestep_t1_rad', 0.0):.3f} "
                f"ent={val_res.get('val/onestep_t1_ent', 0.0):.2f} "
                f"epsSim={val_res.get('val/onestep_t1_eps_sim', 0.0):.3f} | "
                f"Anchor25->80: SimGr={val_res['val/anchor_infill_sim_gr']:.4f} "
                f"TokAcc={val_res['val/anchor_infill_tok_acc']:.3f} | "
                f"AnyOrder: div={val_res.get('val/any_order_div', 0.0):.3f} "
                f"rad={val_res.get('val/any_order_rad', 0.0):.3f} "
                f"ent={val_res.get('val/any_order_ent', 0.0):.2f} "
                f"waves={val_res.get('val/any_order_waves', 0.0):.1f}"
            )
        print(
            f"  [Alt Probe @ {step}] Rollout(t65->0): SimGr={val_res['val/rollout_t65_sim_gr']:.4f} "
            f"TokAcc={val_res['val/rollout_t65_tok_acc']:.3f} rad={val_res['val/rollout_t65_rad']:.3f} | "
            f"t90: SimGr={val_res['val/sim_gr_t90']:.4f} TokAcc={val_res['val/tok_acc_t90']:.3f} CE={val_res['val/ce_t90']:.2f} | "
            f"Gen(1->0): ent={val_res['val/gen_ent']:.2f} div={val_res.get('val/gen_div', 0.0):.3f} rad={val_res['val/gen_rad']:.3f}"
            + ao_str,
            flush=True,
        )
    for idx_g, gs in enumerate(gen_samples):
        print(
            f"    [Sample {idx_g} Full] Q: {gs['prompt']!r} -> void_start={gs['void_start']} | A: {gs['generated']!r}",
            flush=True,
        )
        if "generated_crystal" in gs:
            print(
                f"    [Sample {idx_g} Cryst] void_start={gs['void_start_crystal']} | A: {gs['generated_crystal']!r}",
                flush=True,
            )
    if use_wandb:
        import wandb
        wandb.log(val_res, step=step)

    if save_best and val_res["val/sim_gr_denoising"] > best_sim_gr:
        best_sim_gr = val_res["val/sim_gr_denoising"]
        best_path = os.path.join(env.checkpoint_dir, "phase3_alt_best_model.pt")
        save_alt_checkpoint(
            model=raw_model,
            opt_muon=opt_muon,
            opt_adamw=opt_adamw,
            scaler=scaler,
            step=step,
            metrics=val_res,
            path=best_path,
            ema=ema,
            disc=disc,
            opt_disc=opt_disc,
            sync_gcs_flag=sync_gcs_flag,
            gcs_dir=env.gcs_checkpoints_dir,
            keep_local=True,
        )
    return best_sim_gr


@torch.no_grad()
def build_multistep_ode_warmup(
    raw_model: nn.Module,
    decoder: Optional[nn.Module],
    V_0: torch.Tensor,
    V_prompt: torch.Tensor,
    p_valid: torch.Tensor,
    sep_exp: torch.Tensor,
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.float16,
    warmup_max: int = 5,
    train_steps_max: int = 4,
    t_start_min: float = 0.60,
    t_start_max: float = 0.95,
    pure_noise_prob: float = 0.25,
    cell_t_jitter: float = 0.55,
    cell_t_crystal_prob: float = 0.04,
    fixed_n_train: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    """
    Многошаговый ODE-прогрев без градиента (Exposure Bias Mitigation):
    1. Берём случайную точку старта t_start in [t_start_min, t_start_max] (с якорем V_0
       и независимым поячеечным шумом t_i in [0, t_start + delta]) или чистый шум t=1.0
       (строго плоский t_i = 1.0), и реальную sd3-сетку total_steps in {8, 12, 16, 20}.
    2. Прогоняем n_warmup in [1..warmup_max] шагов ODE_euler (CFG=1.0, m_prompt=1)
       с убывающим поячеечным t_mat_k -> t_mat_next, воспроизводя реальный дрейф и radar_sigma инференса.
    3. Возвращаем (V_t, t0_mat, t_grid, n_warmup, n_train) для последующих n_train in [1..train_steps_max]
       обучающих шагов с градиентом вдоль той же траектории.
    """
    B, N, _, _ = V_0.shape
    device = V_0.device
    was_training = raw_model.training
    raw_model.eval()

    delta = float(getattr(raw_model, "axis_shift_delta", 0.0))
    step_choices = (8, 12, 16, 20)
    total_steps = step_choices[int(torch.randint(0, len(step_choices), (1,)).item())]
    use_pure_noise = float(torch.rand(1).item()) < float(pure_noise_prob)
    if use_pure_noise:
        t_start = 1.0
    else:
        t_start = float(t_start_min) + float(torch.rand(1).item()) * max(0.0, float(t_start_max) - float(t_start_min))
    t_grid = build_t_grid(total_steps, device=device, mode="sd3", shift=0.55) * t_start

    if fixed_n_train is not None:
        n_train = max(1, min(int(fixed_n_train), total_steps - 1))
        max_w = max(1, min(int(warmup_max), total_steps - n_train))
        n_warmup = int(torch.randint(1, max_w + 1, (1,)).item())
    else:
        max_w = max(1, min(int(warmup_max), total_steps - 1))
        n_warmup = int(torch.randint(1, max_w + 1, (1,)).item())
        max_tr = max(1, min(int(train_steps_max), total_steps - n_warmup))
        n_train = int(torch.randint(1, max_tr + 1, (1,)).item())

    if use_pure_noise:
        t0_mat = torch.ones((B, N), device=device, dtype=torch.float32)
        t0_mat[:, 0] = 0.0
        V_t = torch.randn_like(V_0, dtype=torch.float32) * SIGMA_NOISE
    else:
        t0_mat = torch.zeros((B, N), device=device, dtype=torch.float32)
        t0_val = float(t_grid[0].item())
        for b in range(B):
            t0_mat[b, 1:] = sample_per_cell_t(
                t0_val, N - 1, device, jitter_sigma=cell_t_jitter, crystal_prob=cell_t_crystal_prob
            )
        V_t = add_axis_shifted_noise(
            V_0,
            t0_mat,
            torch.randn_like(V_0, dtype=torch.float32),
            delta=delta,
            sigma_noise=SIGMA_NOISE,
        )
    V_t[:, 0] = sep_exp[:, 0].float()

    m_prompt_full = torch.ones(B, device=device, dtype=torch.float32)
    in_dtype = amp_dtype if use_amp else torch.float32
    t0_ref = max(1e-6, float(t_grid[0].item()))

    for k in range(n_warmup):
        scale_k = float(t_grid[k].item()) / t0_ref
        scale_next = float(t_grid[k + 1].item()) / t0_ref
        t_mat_k = t0_mat * scale_k
        t_mat_next = t0_mat * scale_next
        t_mat_k[:, 0] = 0.0
        t_mat_next[:, 0] = 0.0
        radar_k = (
            compute_radar_sigma(decoder, V_t, use_amp=use_amp, amp_dtype=amp_dtype)
            if decoder is not None
            else None
        )
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            v0_k, _, _ = raw_model(
                V_t=V_t.to(in_dtype),
                t_mat=t_mat_k,
                V_prompt=V_prompt.to(in_dtype),
                prompt_valid_mask=p_valid,
                prompt_attn_mask=p_valid,
                m_prompt=m_prompt_full,
                radar_sigma=radar_k,
                return_sink_weights=False,
            )
        v0_k_f = v0_k.float()
        tc_ax = compute_axis_t(t_mat_k[:, 1:], delta=delta).unsqueeze(-1).clamp(min=1e-4)
        tn_ax = compute_axis_t(t_mat_next[:, 1:], delta=delta).unsqueeze(-1)
        ratio_ax = tn_ax / tc_ax
        v_step = v0_k_f[:, 1:] + ratio_ax * (V_t[:, 1:] - v0_k_f[:, 1:])
        is_clean = (t_mat_k[:, 1:] <= 1e-5).unsqueeze(-1).unsqueeze(-1)
        V_t = torch.cat(
            [sep_exp[:, :1].float(), torch.where(is_clean, V_t[:, 1:], v_step)],
            dim=1,
        )

    if was_training:
        raw_model.train()
    return V_t, t0_mat, t_grid, n_warmup, n_train


def run_alt_training_loop(
    model: nn.Module,
    encoder: nn.Module,
    decoder: Optional[nn.Module],
    tokenizer: Any,
    dataloader: DataLoader,
    val_dataloader: Optional[DataLoader],
    sampler: Optional[DistributedSampler],
    env: AltEnvironmentConfig,
    stopword_mask: torch.Tensor,
    sep_concept: torch.Tensor,
    void_concept: torch.Tensor,
    opt_muon: Optional[OrthMuon],
    opt_adamw: torch.optim.AdamW,
    ema: Optional[EMAModel],
    args: argparse.Namespace,
    start_step: int,
    is_main_process: bool,
    world_size: int,
    sync_gcs_flag: bool,
    use_wandb: bool,
    fast_vocab: Optional[FastVocabOptimizer] = None,
    scaler: Optional[torch.amp.GradScaler] = None,
    disc: Optional[nn.Module] = None,
    opt_disc: Optional[torch.optim.Optimizer] = None,
    disc_ctrl: Optional[AdaptiveDiscController] = None,
    critic_gate: Optional[CriticReadinessGate] = None,
) -> None:
    raw_model = getattr(model, "module", model)
    raw_disc = getattr(disc, "module", disc) if disc is not None else None
    if scaler is None and env.use_grad_scaler:
        scaler = torch.amp.GradScaler("cuda", init_scale=16384.0, growth_interval=1000)

    sw_dev = stopword_mask.to(env.device)
    sep_cpu, _ = canonicalize_cell_basis(sep_concept.float())
    void_cpu = void_concept.float()
    void_dev = void_cpu.to(env.device)
    radar_decoder = None if args.no_radar else decoder
    gan_ode_choices = [max(2, int(s.strip())) for s in str(getattr(args, "gan_ode_steps", "4,6")).split(",") if s.strip()]
    if not gan_ode_choices:
        gan_ode_choices = [4, 6]
    gan_cfg_choices = [float(s.strip()) for s in str(getattr(args, "gan_cfg_scales", "1.0,2.0")).split(",") if s.strip()]
    if not gan_cfg_choices:
        gan_cfg_choices = [1.0]
    gan_anchor_param: Optional[nn.Parameter] = None
    _out_head_mod = getattr(raw_model, "output_head", None)
    if _out_head_mod is not None:
        for _p in reversed(list(_out_head_mod.parameters())):
            if _p.requires_grad and _p.ndim >= 2:
                gan_anchor_param = _p
                break
    if gan_anchor_param is None:
        for _p in reversed(list(raw_model.parameters())):
            if _p.requires_grad and _p.ndim >= 2:
                gan_anchor_param = _p
                break
    last_gan_metrics: Dict[str, float] = {}
    gan_steps_done = 0

    model.train()
    if disc is not None:
        disc.train()
    step = start_step
    init_ema_start_step = start_step if bool(getattr(args, "init_from_ema", False)) else 0
    epoch = 0
    best_sim_gr = -1.0
    data_iter = iter(dataloader)
    session_start_t = time.time()
    max_session_minutes = float(getattr(args, "max_session_minutes", 0.0) or 0.0)

    if is_main_process:
        n_params = sum(p.numel() for p in raw_model.parameters() if p.requires_grad)
        muon_p = sum(p.numel() for g in opt_muon.param_groups for p in g["params"]) if opt_muon else 0
        adam_p = sum(p.numel() for g in opt_adamw.param_groups for p in g["params"])
        disc_p = sum(p.numel() for p in raw_disc.parameters()) if raw_disc is not None else 0
        disc_type_str = getattr(args, "gan_disc_type", "projected_token") if disc is not None else "none"
        gan_info = (
            f"ON({disc_type_str},p={args.gan_prob},dp={getattr(args, 'gan_disc_prob', 1.0)},start={args.gan_start_step},w={args.gan_disc_warmup},g={args.gan_g_weight},d={disc_p/1e6:.2f}M)"
            if (disc is not None and float(args.gan_prob) > 0.0)
            else "OFF"
        )
        print(
            f"=== Старт обучения Phase 3 Alt (preset={args.arch_preset}, matrix={args.matrix_mode}, "
            f"init={args.init_mode}(damp={args.wiener_damp}), device={env.device}, "
            f"amp={env.use_amp}/{env.amp_dtype}, params={n_params/1e6:.2f}M "
            f"[Muon={muon_p/1e6:.2f}M, AdamW={adam_p/1e6:.2f}M], "
            f"micro_batch={args.batch_size}, grad_accum={args.grad_accum_steps}, "
            f"eff_batch={args.batch_size * args.grad_accum_steps * world_size}, "
            f"radar={'OFF' if args.no_radar else 'ON'}, ce_w={args.ce_weight}, "
            f"fast_vocab={'ON' if fast_vocab is not None else 'OFF'}, "
            f"rollout={args.rollout_prob}(pure={getattr(args, 'rollout_pure_noise_prob', 0.25)}), "
            f"dca_lr={getattr(args, 'dca_lr', 1.5e-3):.1e}, "
            f"noise={getattr(args, 'noise_schedule', 'high_noise')}, gan={gan_info}) ===",
            flush=True,
        )
        print(f"    Стек слоев ({len(raw_model.stack_spec)}): {raw_model.stack_spec}", flush=True)

    # Тестовый запрос к val_dataloader и полная стартовая валидация (сразу после загрузки чекпоинта)
    if is_main_process and val_dataloader is not None:
        _t_val_probe = time.time()
        _val_probe_batch = next(iter(val_dataloader))
        _val_probe_bs = int(_val_probe_batch["prompt_ids"].shape[0])
        del _val_probe_batch
        print(
            f"[Val Probe OK] val_dataloader отдал 1 батч (B={_val_probe_bs}) за {time.time() - _t_val_probe:.2f}s",
            flush=True,
        )
        _run_alt_validation(
            raw_model=raw_model,
            encoder=encoder,
            decoder=decoder,
            tokenizer=tokenizer,
            val_dataloader=val_dataloader,
            sw_dev=sw_dev,
            sep_cpu=sep_cpu,
            void_cpu=void_cpu,
            env=env,
            args=args,
            ema=ema,
            opt_muon=opt_muon,
            opt_adamw=opt_adamw,
            scaler=scaler,
            step=step,
            best_sim_gr=best_sim_gr,
            sync_gcs_flag=sync_gcs_flag,
            use_wandb=use_wandb,
            save_best=False,
        )
    if world_size > 1 and dist.is_initialized():
        dist.barrier()

    while step < args.max_steps:
        step += 1
        t0 = time.time()
        if str(getattr(args, "lr_schedule", "cosine")) == "constant":
            warmup_step = max(1, step - init_ema_start_step)
            lr_mult = min(1.0, float(warmup_step) / float(max(1, args.lr_warmup_steps)))
            if opt_muon is not None:
                for pg in opt_muon.param_groups:
                    pg["lr"] = float(args.muon_lr) * lr_mult
            for pg in opt_adamw.param_groups:
                base_lr = float(pg.get("base_lr", args.adamw_lr))
                pg["lr"] = base_lr * lr_mult
        else:
            lr_mult = update_optimizers_lr(
                opt_muon, opt_adamw, step, args.max_steps, args.lr_warmup_steps, args.muon_lr
            )
        if opt_muon is not None:
            opt_muon.zero_grad(set_to_none=True)
        opt_adamw.zero_grad(set_to_none=True)

        accum_metrics: Dict[str, float] = {}
        last_gan_batch: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor]] = None
        for micro_idx in range(args.grad_accum_steps):
            try:
                batch = next(data_iter)
            except StopIteration:
                epoch += 1
                if sampler is not None:
                    sampler.set_epoch(epoch)
                data_iter = iter(dataloader)
                batch = next(data_iter)

            n_real_prompt = batch["n_real_prompt"].to(env.device, non_blocking=True)
            i_last = batch["i_last"].to(env.device, non_blocking=True)
            w_cell = batch["w_cell"].to(env.device, non_blocking=True)
            ans_targets = batch["ans_targets"].to(env.device, non_blocking=True)
            is_cw_cell = (
                batch["is_content_word_cell"].to(env.device, non_blocking=True)
                if "is_content_word_cell" in batch
                else _infer_content_word_mask_from_targets(ans_targets, sw_dev)
            )
            B = n_real_prompt.shape[0]
            axis_shift_delta = float(getattr(raw_model, "axis_shift_delta", 0.0))

            # 1. Получаем канонизированные латенты (из кэша RAM или on-the-fly через Encoder)
            prompt_ids_cur: Optional[torch.Tensor] = None
            with torch.no_grad():
                if "V_prompt" in batch and "V_ans" in batch:
                    V_prompt = batch["V_prompt"].to(env.device, dtype=torch.float32, non_blocking=True)
                    V_ans = batch["V_ans"].to(env.device, dtype=torch.float32, non_blocking=True)
                    if "prompt_ids" in batch:
                        prompt_ids_cur = batch["prompt_ids"].to(env.device, non_blocking=True)
                else:
                    prompt_ids = batch["prompt_ids"].to(env.device, non_blocking=True)
                    prompt_ids_cur = prompt_ids
                    ans_ids = batch["ans_ids"].to(env.device, non_blocking=True)
                    w_p = (
                        batch["prompt_weights"].to(env.device, non_blocking=True)
                        if "prompt_weights" in batch
                        else make_pooling_weights(prompt_ids, sw_dev)
                    )
                    w_a = (
                        batch["ans_weights"].to(env.device, non_blocking=True)
                        if "ans_weights" in batch
                        else make_pooling_weights(ans_ids, sw_dev)
                    )
                    with torch.autocast(device_type=env.device.type, dtype=env.amp_dtype, enabled=env.use_amp):
                        V_prompt_raw = encoder(prompt_ids, w_p)
                        V_ans_raw = encoder(ans_ids, w_a)
                    V_prompt, _ = canonicalize_cell_basis(V_prompt_raw.float())
                    V_ans, _ = canonicalize_cell_basis(V_ans_raw.float())

                sep_exp = sep_cpu.to(device=env.device, dtype=torch.float32).view(1, 1, 8, 128).expand(B, 1, 8, 128)
                V_0 = torch.cat([sep_exp, V_ans], dim=1)
                p_valid = n_real_prompt > 0

                if getattr(args, "gpu_dynamic_crop", False) and env.device.type != "xla":
                    V_prompt, V_0, p_valid, w_cell, ans_targets, is_cw_cell = crop_batch_for_gpu(
                        V_prompt=V_prompt,
                        V_0=V_0,
                        p_valid=p_valid,
                        i_last=i_last,
                        w_cell=w_cell,
                        ans_targets=ans_targets,
                        is_cw_cell=is_cw_cell,
                        full_prob=float(getattr(args, "gpu_dynamic_crop_full_prob", 0.25)),
                    )
                    if prompt_ids_cur is not None:
                        prompt_ids_cur = prompt_ids_cur[:, : V_prompt.shape[1] * 4]

                last_gan_batch = (V_prompt, V_0, p_valid, sep_exp, prompt_ids_cur, i_last)
                p_attn_mask, m_prompt = apply_prompt_dropout(p_valid)

                rollout_mode = str(getattr(args, "rollout_mode", "multistep_ode"))
                rollout_tr_max = max(1, int(getattr(args, "rollout_train_steps_max", 4)))
                if is_main_process:
                    _use_r = (
                        1
                        if (
                            step >= args.rollout_start_step
                            and float(args.rollout_prob) > 0.0
                            and float(torch.rand(1, device=env.device).item()) < float(args.rollout_prob)
                        )
                        else 0
                    )
                    _n_tr_sync = (
                        int(torch.randint(1, rollout_tr_max + 1, (1,)).item())
                        if (_use_r == 1 and rollout_mode == "multistep_ode")
                        else 1
                    )
                else:
                    _use_r = 0
                    _n_tr_sync = 1
                if world_size > 1 and dist.is_initialized():
                    _r_sync = torch.tensor([_use_r, _n_tr_sync], device=env.device, dtype=torch.int64)
                    dist.broadcast(_r_sync, src=0)
                    _use_r = int(_r_sync[0].item())
                    _n_tr_sync = int(_r_sync[1].item())
                use_rollout = bool(_use_r == 1)
                is_multistep = use_rollout and (rollout_mode == "multistep_ode")
                cell_t_jitter = float(getattr(args, "cell_t_jitter", 0.55))
                cell_t_crystal_prob = float(getattr(args, "cell_t_crystal_prob", 0.04))
                if is_multistep:
                    V_t, rollout_t0_mat, rollout_t_grid, rollout_k0, n_roll_train = build_multistep_ode_warmup(
                        raw_model=raw_model,
                        decoder=radar_decoder,
                        V_0=V_0,
                        V_prompt=V_prompt,
                        p_valid=p_valid,
                        sep_exp=sep_exp,
                        use_amp=env.use_amp,
                        amp_dtype=env.amp_dtype,
                        warmup_max=int(getattr(args, "rollout_warmup_max", 5)),
                        train_steps_max=rollout_tr_max,
                        t_start_min=float(getattr(args, "rollout_t_start_min", 0.60)),
                        t_start_max=float(getattr(args, "rollout_t_start_max", 0.95)),
                        pure_noise_prob=float(getattr(args, "rollout_pure_noise_prob", 0.25)),
                        cell_t_jitter=cell_t_jitter,
                        cell_t_crystal_prob=cell_t_crystal_prob,
                        fixed_n_train=_n_tr_sync,
                    )
                    t_mat = None
                    radar_sigma = None
                elif use_rollout:
                    V_t, t_mat, radar_sigma = build_rollout_noisy_canvas(
                        raw_model=raw_model,
                        decoder=radar_decoder,
                        V_0=V_0,
                        V_prompt=V_prompt,
                        p_valid=p_valid,
                        p_attn_mask=p_attn_mask,
                        m_prompt=m_prompt,
                        sep_exp=sep_exp,
                        use_amp=env.use_amp,
                        amp_dtype=env.amp_dtype,
                    )
                    rollout_t0_mat = None
                    rollout_t_grid = None
                    rollout_k0 = 0
                    n_roll_train = 1
                else:
                    t_mat = sample_alt_noise_schedule(
                        B,
                        env.device,
                        i_last=i_last,
                        seq_len=V_0.shape[1],
                        mode=str(getattr(args, "noise_schedule", "high_noise")),
                        cell_t_jitter=cell_t_jitter,
                        cell_t_crystal_prob=cell_t_crystal_prob,
                    )
                    V_t = add_axis_shifted_noise(
                        V_0,
                        t_mat,
                        torch.randn_like(V_0, dtype=torch.float32),
                        delta=axis_shift_delta,
                        sigma_noise=SIGMA_NOISE,
                    )
                    cswap_prob = float(getattr(args, "concept_swap_prob", 0.0))
                    if cswap_prob > 0.0:
                        V_t, t_mat, _ = apply_concept_swap_corruption(
                            V_t=V_t,
                            V_0=V_0,
                            t_mat=t_mat,
                            swap_prob=cswap_prob,
                            min_frac=float(getattr(args, "concept_swap_min_frac", 0.05)),
                            max_frac=float(getattr(args, "concept_swap_max_frac", 0.25)),
                            t_min=float(getattr(args, "concept_swap_t_min", 0.35)),
                            t_max=float(getattr(args, "concept_swap_t_max", 0.85)),
                            delta=axis_shift_delta,
                            sigma_noise=SIGMA_NOISE,
                        )
                    V_t[:, 0] = sep_exp[:, 0].float()
                    radar_sigma = (
                        compute_radar_sigma(radar_decoder, V_t, use_amp=env.use_amp, amp_dtype=env.amp_dtype)
                        if radar_decoder is not None
                        else None
                    )
                    rollout_t0_mat = None
                    rollout_t_grid = None
                    rollout_k0 = 0
                    n_roll_train = 1

            ce_t_power = float(getattr(args, "ce_t_power", 1.5))
            ce_t_norm_mode = str(getattr(args, "ce_t_norm_mode", "w_sw"))
            step_weight_denom = float(args.grad_accum_steps * n_roll_train)

            for r_idx in range(n_roll_train):
                t_mat_next = None
                if is_multistep:
                    k_step = rollout_k0 + r_idx
                    t0_ref = max(1e-6, float(rollout_t_grid[0].item()))
                    t_cur = float(rollout_t_grid[k_step].item())
                    t_next = float(rollout_t_grid[k_step + 1].item())
                    with torch.no_grad():
                        t_mat = rollout_t0_mat * (t_cur / t0_ref)
                        t_mat[:, 0] = 0.0
                        t_mat_next = rollout_t0_mat * (t_next / t0_ref)
                        t_mat_next[:, 0] = 0.0
                        radar_sigma = (
                            compute_radar_sigma(radar_decoder, V_t, use_amp=env.use_amp, amp_dtype=env.amp_dtype)
                            if radar_decoder is not None
                            else None
                        )

                ddp_sync = (micro_idx == args.grad_accum_steps - 1) and (r_idx == n_roll_train - 1)
                no_sync_ctx = model.no_sync() if (isinstance(model, DDP) and not ddp_sync) else None
                if no_sync_ctx is not None:
                    no_sync_ctx.__enter__()

                try:
                    in_dtype = env.amp_dtype if env.use_amp else torch.float32
                    with torch.autocast(device_type=env.device.type, dtype=env.amp_dtype, enabled=env.use_amp):
                        V_0_hat, adaln_stats, sink_weights = model(
                            V_t=V_t.to(in_dtype),
                            t_mat=t_mat,
                            V_prompt=V_prompt.to(in_dtype),
                            prompt_valid_mask=p_valid,
                            prompt_attn_mask=p_attn_mask,
                            m_prompt=m_prompt,
                            radar_sigma=radar_sigma,
                            return_sink_weights=True,
                        )

                    # Гибридный лосс строго в float32 снаружи DataParallel
                    loss, m_dict = compute_phase3_loss(
                        V_0_hat=V_0_hat,
                        V_0=V_0,
                        t_mat=t_mat,
                        w_cell=w_cell,
                        i_last=i_last,
                        adaln_stats=adaln_stats,
                        step=step,
                        m_prompt=m_prompt,
                        sink_weights=sink_weights,
                        is_content_word_cell=is_cw_cell,
                        spec_diag_weight=float(getattr(args, "spec_diag_weight", 0.05)),
                        orth_offdiag_weight=float(getattr(args, "orth_offdiag_weight", 0.05)),
                        anchor_weight=float(getattr(args, "anchor_weight", 0.15 if raw_model.arch_version == "v2" else 0.0)),
                        axis_shift_delta=axis_shift_delta,
                        basis_high_t_mode=str(getattr(args, "basis_high_t_mode", "sign_only" if raw_model.arch_version == "v2" else "none")),
                        static_xla_bary=True,
                        world_size=world_size,
                    )

                    # Сквозной токенный CE через замороженный Декодер (если включен)
                    w_ce = float(args.ce_weight) * min(
                        1.0, float(max(1, step)) / float(max(1, args.ce_warmup_steps))
                    )
                    allow_ce_step = (not use_rollout) or bool(getattr(args, "ce_on_rollout", False))
                    if decoder is not None and float(args.ce_weight) > 0.0 and allow_ce_step:
                        if fast_vocab is not None:
                            l_ce, ce_tok_acc = fast_vocab.compute_decoder_ce_loss(
                                decoder=decoder,
                                V_0_hat=V_0_hat,
                                t_mat=t_mat,
                                ans_targets=ans_targets,
                                ce_max_tokens=args.ce_max_tokens,
                                ce_t_max=args.ce_t_max,
                                stopword_mask=sw_dev,
                                ce_stopword_weight=args.ce_stopword_weight,
                                use_amp=env.use_amp,
                                amp_dtype=env.amp_dtype,
                                ce_batch_fraction=args.ce_batch_fraction,
                                ce_t_power=ce_t_power,
                                ce_t_norm_mode=ce_t_norm_mode,
                            )
                        else:
                            l_ce, ce_tok_acc = compute_decoder_ce_loss(
                                decoder=decoder,
                                V_0_hat=V_0_hat,
                                t_mat=t_mat,
                                ans_targets=ans_targets,
                                ce_max_tokens=args.ce_max_tokens,
                                ce_t_max=args.ce_t_max,
                                stopword_mask=sw_dev,
                                ce_stopword_weight=args.ce_stopword_weight,
                                use_amp=env.use_amp,
                                amp_dtype=env.amp_dtype,
                                ce_t_power=ce_t_power,
                                ce_t_norm_mode=ce_t_norm_mode,
                            )
                        loss = loss + w_ce * l_ce
                        m_dict["loss/ce"] = float(l_ce.item())
                        m_dict["loss/w_ce"] = float(w_ce)
                        m_dict["train/ce_tok_acc"] = float(ce_tok_acc)
                        m_dict["loss/total"] = float(loss.item())
                    else:
                        m_dict["loss/ce"] = 0.0
                        m_dict["loss/w_ce"] = 0.0
                        m_dict["train/ce_tok_acc"] = 0.0

                    scaled_loss = loss / step_weight_denom
                    if scaler is not None:
                        scaler.scale(scaled_loss).backward()
                    else:
                        scaled_loss.backward()
                finally:
                    if no_sync_ctx is not None:
                        no_sync_ctx.__exit__(None, None, None)

                for k, v in m_dict.items():
                    accum_metrics[k] = accum_metrics.get(k, 0.0) + v / step_weight_denom

                if is_multistep and (r_idx + 1 < n_roll_train) and (t_next > 1e-6) and (t_mat_next is not None):
                    with torch.no_grad():
                        v0_det = V_0_hat.detach().float()
                        tc_ax = compute_axis_t(t_mat[:, 1:], delta=axis_shift_delta).unsqueeze(-1).clamp(min=1e-4)
                        tn_ax = compute_axis_t(t_mat_next[:, 1:], delta=axis_shift_delta).unsqueeze(-1)
                        ratio_ax = tn_ax / tc_ax
                        v_step = v0_det[:, 1:] + ratio_ax * (V_t[:, 1:] - v0_det[:, 1:])
                        is_clean = (t_mat[:, 1:] <= 1e-5).unsqueeze(-1).unsqueeze(-1)
                        V_t = torch.cat(
                            [sep_exp[:, :1].float(), torch.where(is_clean, V_t[:, 1:], v_step)],
                            dim=1,
                        )

        # Состязательный критик на полном шуме (t=1.0 -> 0) — единственное место с плоским t=1.0
        if (
            disc is not None
            and opt_disc is not None
            and last_gan_batch is not None
            and float(getattr(args, "gan_prob", 0.0)) > 0.0
            and step >= int(getattr(args, "gan_start_step", 0))
        ):
            assert raw_disc is not None
            is_projected_disc = isinstance(raw_disc, ProjectedTokenDiscriminator)
            disc_steps = int(raw_disc.steps_trained.item())
            use_metric_gate = (critic_gate is not None) and bool(critic_gate.enabled)
            if use_metric_gate:
                in_disc_warmup = not bool(critic_gate.ready)
            else:
                in_disc_warmup = disc_steps < int(getattr(args, "gan_disc_warmup", 200))
            gan_disc_prob = float(getattr(args, "gan_disc_prob", 1.0))

            if is_main_process:
                if in_disc_warmup and use_metric_gate:
                    # Фаза A (независимое обучение): D учится на смысловых негативах, G не трогаем
                    do_gen_flag = 0
                    do_disc_flag = 1
                else:
                    do_gen_flag = 1 if (in_disc_warmup or (float(torch.rand(1).item()) < float(args.gan_prob))) else 0
                    do_disc_flag = 1 if (do_gen_flag == 1 or (float(torch.rand(1).item()) < gan_disc_prob)) else 0
                k_ode = gan_ode_choices[int(torch.randint(0, len(gan_ode_choices), (1,)).item())]

                t_min_g = float(max(0.10, min(1.0, float(getattr(args, "gan_t_start_min", 0.70)))))
                t_max_g = float(max(t_min_g, min(1.0, float(getattr(args, "gan_t_start_max", 1.00)))))
                cur_steps_g = int(getattr(args, "gan_t_curriculum_steps", 2000))
                if cur_steps_g > 0 and t_min_g < t_max_g:
                    post_w = max(0, disc_steps - int(getattr(args, "gan_disc_warmup", 200)))
                    prog = min(1.0, post_w / float(cur_steps_g))
                    t_hi_base = min(t_max_g, max(t_min_g, 0.85))
                    t_hi = t_hi_base + prog * max(0.0, t_max_g - t_hi_base)
                    t_lo_target = min(t_hi, max(t_min_g, min(0.80, t_max_g)))
                    t_lo = t_min_g + prog * max(0.0, t_lo_target - t_min_g)
                else:
                    t_lo, t_hi = t_min_g, t_max_g
                t_start_gan = float(t_lo + (t_hi - t_lo) * float(torch.rand(1).item()))
                twostep_p = float(getattr(args, "gan_twostep_prob", 0.0))
                if (not in_disc_warmup) and (not is_projected_disc) and twostep_p > 0.0 and (float(torch.rand(1).item()) < twostep_p):
                    ts_lo = float(max(0.10, min(0.95, float(getattr(args, "gan_twostep_t_min", 0.50)))))
                    ts_hi = float(max(ts_lo, min(0.95, float(getattr(args, "gan_twostep_t_max", 0.85)))))
                    use_twostep_gan = 1
                    detach_t_mid_gan = float(ts_lo + (ts_hi - ts_lo) * float(torch.rand(1).item()))
                    t_start_gan = detach_t_mid_gan
                else:
                    use_twostep_gan = 0
                    detach_t_mid_gan = 0.0
                cfg_scale_gan = (
                    1.0
                    if in_disc_warmup
                    else float(gan_cfg_choices[int(torch.randint(0, len(gan_cfg_choices), (1,)).item())])
                )
            else:
                do_gen_flag = 0
                do_disc_flag = 0
                k_ode = gan_ode_choices[0]
                t_start_gan = 1.0
                cfg_scale_gan = 1.0
                use_twostep_gan = 0
                detach_t_mid_gan = 0.0
            if world_size > 1 and dist.is_initialized():
                _gan_sync = torch.tensor(
                    [
                        float(do_disc_flag),
                        float(do_gen_flag),
                        float(k_ode),
                        float(t_start_gan),
                        float(cfg_scale_gan),
                        float(use_twostep_gan),
                        float(detach_t_mid_gan),
                    ],
                    device=env.device,
                    dtype=torch.float32,
                )
                dist.broadcast(_gan_sync, src=0)
                do_disc_flag = int(round(float(_gan_sync[0].item())))
                do_gen_flag = int(round(float(_gan_sync[1].item())))
                k_ode = int(round(float(_gan_sync[2].item())))
                t_start_gan = float(_gan_sync[3].item())
                cfg_scale_gan = float(_gan_sync[4].item())
                use_twostep_gan = int(round(float(_gan_sync[5].item())))
                detach_t_mid_gan = float(_gan_sync[6].item())

            if do_disc_flag == 1:
                Vp_full, V0_full, pv_full, sep_full, p_ids_full, i_last_full = last_gan_batch
                B_real = int(V0_full.shape[0])
                B_g = min(B_real, max(1, int(getattr(args, "gan_batch_size", 4))))
                Vp_g = Vp_full[:B_g]
                V_real_ans_g = V0_full[:B_g, 1:]
                pv_g = pv_full[:B_g]
                sep_g = sep_full[:B_g]
                n_canvas_g = int(V0_full.shape[1])
                disc_use_amp = env.use_amp and (env.amp_dtype == torch.bfloat16)
                d_in_dtype = torch.bfloat16 if disc_use_amp else torch.float32

                V_gen_ans: Optional[torch.Tensor] = None
                if do_gen_flag == 1:
                    V_gen = rollout_pure_noise_ode_diff(
                        model=raw_model,
                        V_prompt=Vp_g,
                        p_valid=pv_g,
                        sep_exp=sep_g,
                        n_canvas=n_canvas_g,
                        num_steps=k_ode,
                        axis_shift_delta=axis_shift_delta,
                        sigma_noise=SIGMA_NOISE,
                        build_t_grid_fn=build_t_grid,
                        compute_axis_t_fn=compute_axis_t,
                        radar_decoder=radar_decoder,
                        compute_radar_fn=compute_radar_sigma,
                        use_amp=env.use_amp,
                        amp_dtype=env.amp_dtype,
                        with_grad=(not in_disc_warmup),
                        V_0_ans=V_real_ans_g,
                        t_start=t_start_gan,
                        add_noise_fn=add_axis_shifted_noise,
                        cfg_scale=cfg_scale_gan,
                        detach_t_mid=(detach_t_mid_gan if use_twostep_gan == 1 else None),
                    )
                    V_gen_ans = V_gen[:, 1:]

                if is_projected_disc:
                    if decoder is None:
                        raise RuntimeError("ProjectedTokenDiscriminator требует активный decoder (System 1).")
                    B_d = min(B_real, max(B_g, 8))
                    with torch.no_grad():
                        with torch.autocast(device_type=env.device.type, dtype=torch.bfloat16, enabled=disc_use_amp):
                            if p_ids_full is not None:
                                h_prompt_full, p_tok_mask_full = extract_prompt_token_features(
                                    encoder, p_ids_full[:B_d], pad_token_id=PAD_TOKEN_ID
                                )
                                h_prompt_full = h_prompt_full.to(d_in_dtype)
                            else:
                                h_prompt_full = extract_decoder_token_features(
                                    decoder, Vp_full[:B_d], use_checkpoint=False
                                ).to(d_in_dtype)
                                p_tok_mask_full = pv_full[:B_d].repeat_interleave(4, dim=1)
                            h_real_full = extract_decoder_token_features(
                                decoder, V0_full[:B_d, 1:], use_checkpoint=False
                            ).to(d_in_dtype)
                            i_last_d = i_last_full[:B_d]
                            h_fake_det = (
                                extract_decoder_token_features(
                                    decoder, V_gen_ans.detach(), use_checkpoint=False
                                ).to(d_in_dtype)
                                if V_gen_ans is not None
                                else None
                            )

                    # 1) Шаг ProjectedTokenDiscriminator (real + структурные негативы + lazy Projected R1/R2)
                    opt_disc.zero_grad(set_to_none=True)
                    with torch.autocast(device_type=env.device.type, dtype=torch.bfloat16, enabled=disc_use_amp):
                        d_real_full_p, d_real_full_g = disc(
                            h_real_full, h_prompt_full, p_tok_mask_full, add_noise=True
                        )
                        if h_fake_det is not None:
                            d_fake_p, d_fake_g = disc(
                                h_fake_det, h_prompt_full[:B_g], p_tok_mask_full[:B_g], add_noise=True
                            )
                        else:
                            d_fake_p, d_fake_g = None, None

                        if B_d >= 2:
                            hp_wrong = torch.roll(h_prompt_full, shifts=1, dims=0)
                            pm_wrong = torch.roll(p_tok_mask_full, shifts=1, dims=0)
                            d_wrong_p, d_wrong_g = disc(h_real_full, hp_wrong, pm_wrong, add_noise=True)

                            h_mix, mix_valid = build_token_mix_negative(h_real_full, i_last_d)
                            if bool(mix_valid.any().item()):
                                d_mix_p, d_mix_g = disc(h_mix, h_prompt_full, p_tok_mask_full, add_noise=True)
                            else:
                                d_mix_p, d_mix_g = None, None
                        else:
                            d_wrong_p, d_wrong_g = None, None
                            d_mix_p, d_mix_g, mix_valid = None, None, None

                        h_shuf, shuf_valid = build_token_shuffle_negative(h_real_full, i_last_d)
                        if bool(shuf_valid.any().item()):
                            d_shuf_p, d_shuf_g = disc(h_shuf, h_prompt_full, p_tok_mask_full, add_noise=True)
                        else:
                            d_shuf_p, d_shuf_g = None, None

                        h_rep, rep_valid = build_token_repeat_negative(h_real_full, i_last_d)
                        if bool(rep_valid.any().item()):
                            d_rep_p, d_rep_g = disc(h_rep, h_prompt_full, p_tok_mask_full, add_noise=True)
                        else:
                            d_rep_p, d_rep_g = None, None

                    w_fake_cur = disc_ctrl.get_fake_weight() if disc_ctrl is not None else 0.45
                    l_d, d_m = r3gan_disc_loss(
                        d_real_p=d_real_full_p[:B_g],
                        d_real_g=d_real_full_g[:B_g],
                        d_fake_p=d_fake_p,
                        d_fake_g=d_fake_g,
                        d_wrong_p=d_wrong_p,
                        d_wrong_g=d_wrong_g,
                        d_real_full_p=d_real_full_p,
                        d_real_full_g=d_real_full_g,
                        d_mix_p=d_mix_p,
                        d_mix_g=d_mix_g,
                        mix_valid=mix_valid,
                        d_shuf_p=d_shuf_p,
                        d_shuf_g=d_shuf_g,
                        shuf_valid=shuf_valid,
                        d_rep_p=d_rep_p,
                        d_rep_g=d_rep_g,
                        rep_valid=rep_valid,
                        w_fake=w_fake_cur,
                    )
                    d_loss_scalar = float(l_d.detach().item())
                    # Освобождаем граф активаций 6 проходов D ДО расчёта double-backward R1/R2
                    # (экономит ~6–8 ГБ VRAM на T4 при 100% математической эквивалентности градиентов).
                    l_d.backward()
                    del d_real_full_p, d_real_full_g, d_fake_p, d_fake_g, d_wrong_p, d_wrong_g
                    del d_mix_p, d_mix_g, d_shuf_p, d_shuf_g, d_rep_p, d_rep_g, l_d

                    r12_scalar = 0.0
                    r1_interval = max(1, int(getattr(args, "gan_r1_interval", 8)))
                    r1_gamma = float(getattr(args, "gan_r1_gamma", 2.0))
                    if r1_gamma > 0.0 and (disc_steps % r1_interval == 0):
                        r12_val, r1_f, r2_f = compute_projected_r1_r2_penalty(
                            raw_disc, h_real_full, h_fake_det, h_prompt_full, p_tok_mask_full, max_batch=2
                        )
                        (0.5 * r1_gamma * r12_val).backward()
                        r12_scalar = r1_f + r2_f
                        del r12_val
                    if world_size > 1 and dist.is_initialized():
                        _d_grads = []
                        for _p in raw_disc.parameters():
                            if _p.requires_grad:
                                if _p.grad is None:
                                    _p.grad = torch.zeros_like(_p)
                                _d_grads.append(_p.grad)
                        if _d_grads:
                            _flat_d = torch._utils._flatten_dense_tensors(_d_grads)
                            dist.all_reduce(_flat_d, op=dist.ReduceOp.AVG)
                            for _g, _u in zip(_d_grads, torch._utils._unflatten_dense_tensors(_flat_d, _d_grads)):
                                _g.copy_(_u)
                    torch.nn.utils.clip_grad_norm_(raw_disc.parameters(), 1.0)
                    if disc_ctrl is not None:
                        disc_ctrl.apply_lr(opt_disc, float(getattr(args, "gan_disc_lr", 2e-4)))
                    opt_disc.step()
                    raw_disc.steps_trained += 1
                    gan_steps_done += 1

                    if disc_ctrl is not None and "d_p_fake" in d_m:
                        p_fake_val = float(d_m["d_p_fake"])
                        if world_size > 1 and dist.is_initialized():
                            _pt = torch.tensor([p_fake_val], device=env.device, dtype=torch.float32)
                            dist.all_reduce(_pt, op=dist.ReduceOp.AVG)
                            p_fake_val = float(_pt.item())
                        disc_ctrl.update(p_fake_val)

                    # 2) Шаг Генератора сквозь замороженный декодер (use_checkpoint=True)
                    g_loss_scalar = last_gan_metrics.get("gan/g_loss", 0.0)
                    orth_g_scalar = last_gan_metrics.get("gan/orth", 0.0)
                    spec_g_scalar = last_gan_metrics.get("gan/spec", 0.0)
                    g_w_eff_scalar = last_gan_metrics.get("gan/g_w_eff", float(getattr(args, "gan_g_weight", 0.06)))
                    if V_gen_ans is not None and (not in_disc_warmup):
                        use_inst_noise = float(getattr(args, "gan_input_noise", 0.05)) > 0.0
                        disc_req_prev = [p.requires_grad for p in raw_disc.parameters()]
                        for p in raw_disc.parameters():
                            p.requires_grad_(False)
                        try:
                            with torch.no_grad():
                                with torch.autocast(
                                    device_type=env.device.type, dtype=torch.bfloat16, enabled=disc_use_amp
                                ):
                                    d_real_p_det, d_real_g_det = raw_disc(
                                        h_real_full[:B_g],
                                        h_prompt_full[:B_g],
                                        p_tok_mask_full[:B_g],
                                        add_noise=use_inst_noise,
                                    )
                            with torch.autocast(
                                device_type=env.device.type, dtype=torch.bfloat16, enabled=disc_use_amp
                            ):
                                h_fake_g = extract_decoder_token_features(
                                    decoder, V_gen_ans, use_checkpoint=True
                                ).to(d_in_dtype)
                                d_fake_p_g, d_fake_g_g = raw_disc(
                                    h_fake_g,
                                    h_prompt_full[:B_g],
                                    p_tok_mask_full[:B_g],
                                    add_noise=use_inst_noise,
                                )
                            l_g_adv = r3gan_gen_loss(
                                d_fake_p_g,
                                d_fake_g_g,
                                d_real_p_det.detach(),
                                d_real_g_det.detach(),
                                loss_type=str(getattr(args, "gan_loss_type", "rp_hinge")),
                                hinge_margin=float(getattr(args, "gan_hinge_margin", 2.0)),
                            )
                            l_orth_g, l_spec_g = compute_gen_geo_reg(
                                V_gen_ans, V_real_ans_g, void_dev, detect_void_mask
                            )
                            w_max_g = float(getattr(args, "gan_g_weight", 0.06))
                            grad_bal = float(getattr(args, "gan_grad_balance", 0.20))
                            w_eff_g = w_max_g
                            if (
                                grad_bal > 0.0
                                and gan_anchor_param is not None
                                and gan_anchor_param.grad is not None
                            ):
                                scale_div = float(scaler.get_scale()) if scaler is not None else 1.0
                                fm_gn = float(gan_anchor_param.grad.detach().float().norm().item()) / max(scale_div, 1e-8)
                                g_adv_gr = torch.autograd.grad(
                                    l_g_adv, gan_anchor_param, retain_graph=True, allow_unused=True
                                )[0]
                                if g_adv_gr is not None:
                                    gan_gn = float(g_adv_gr.detach().float().norm().item())
                                    if math.isfinite(fm_gn) and math.isfinite(gan_gn) and gan_gn > 1e-8:
                                        w_eff_g = min(w_max_g, max(0.0, grad_bal * fm_gn / (gan_gn + 1e-6)))
                            if world_size > 1 and dist.is_initialized():
                                _wt = torch.tensor([w_eff_g], device=env.device, dtype=torch.float32)
                                dist.all_reduce(_wt, op=dist.ReduceOp.AVG)
                                w_eff_g = float(_wt.item())

                            l_g_total = (
                                w_eff_g * l_g_adv
                                + float(getattr(args, "gan_geo_weight", 0.05)) * (l_orth_g + l_spec_g)
                            )
                            if scaler is not None:
                                scaler.scale(l_g_total).backward()
                            else:
                                l_g_total.backward()
                            if world_size > 1 and dist.is_initialized():
                                _g_grads = []
                                for _p in raw_model.parameters():
                                    if _p.requires_grad:
                                        if _p.grad is None:
                                            _p.grad = torch.zeros_like(_p)
                                        _g_grads.append(_p.grad)
                                if _g_grads:
                                    _flat_g = torch._utils._flatten_dense_tensors(_g_grads)
                                    dist.all_reduce(_flat_g, op=dist.ReduceOp.AVG)
                                    for _g, _u in zip(_g_grads, torch._utils._unflatten_dense_tensors(_flat_g, _g_grads)):
                                        _g.copy_(_u)
                            g_loss_scalar = float(l_g_adv.detach().item())
                            orth_g_scalar = float(l_orth_g.detach().item())
                            spec_g_scalar = float(l_spec_g.detach().item())
                            g_w_eff_scalar = w_eff_g
                        finally:
                            for p, req in zip(raw_disc.parameters(), disc_req_prev):
                                p.requires_grad_(req)

                    last_gan_metrics = {
                        "gan/d_loss": d_loss_scalar,
                        "gan/g_loss": g_loss_scalar,
                        "gan/d_acc": d_m.get("d_acc", last_gan_metrics.get("gan/d_acc", 0.0)),
                        "gan/d_p_fake": d_m.get("d_p_fake", last_gan_metrics.get("gan/d_p_fake", 0.5)),
                        "gan/d_ema_p": float(disc_ctrl.ema_p_fake) if disc_ctrl is not None else 0.5,
                        "gan/d_lr_mult": float(disc_ctrl.lr_mult) if disc_ctrl is not None else 1.0,
                        "gan/d_w_fake": float(w_fake_cur),
                        "gan/g_w_eff": float(g_w_eff_scalar),
                        "gan/t_start": float(t_start_gan),
                        "gan/twostep": float(use_twostep_gan),
                        "gan/cfg_scale": float(cfg_scale_gan),
                        "gan/d_gap": d_m.get("d_gap", last_gan_metrics.get("gan/d_gap", 0.0)),
                        "gan/d_wrong_acc": d_m.get("d_wrong_acc", last_gan_metrics.get("gan/d_wrong_acc", 0.0)),
                        "gan/d_mix_acc": d_m.get("d_mix_acc", last_gan_metrics.get("gan/d_mix_acc", 0.0)),
                        "gan/d_shuf_acc": d_m.get("d_shuf_acc", last_gan_metrics.get("gan/d_shuf_acc", 0.0)),
                        "gan/d_rep_acc": d_m.get("d_rep_acc", last_gan_metrics.get("gan/d_rep_acc", 0.0)),
                        "gan/r12": r12_scalar,
                        "gan/orth": orth_g_scalar,
                        "gan/spec": spec_g_scalar,
                        "gan/disc_steps": float(raw_disc.steps_trained.item()),
                    }
                else:
                    # 1) Шаг LatentPatchDiscriminator (полноценный латентный смысловой критик без декодера)
                    # Hysteresis Freeze-D (Stage 3d, ADR 158): если D уже уверенно перегнал G, полностью
                    # пропускаем обучение D (0 шагов opt_disc.step()), пока G не догонит D (ema_p <= unfreeze_low)
                    # или не сработает страховка max_pause_g_steps.
                    use_inst_noise = float(getattr(args, "gan_input_noise", 0.05)) > 0.0
                    d_is_paused = bool(
                        disc_ctrl is not None and disc_ctrl.is_paused() and (not in_disc_warmup)
                    )
                    d_m: Dict[str, float] = {}
                    d_loss_scalar = last_gan_metrics.get("gan/d_loss", 0.0)
                    r12_scalar = 0.0
                    w_fake_cur = 0.0

                    if not d_is_paused:
                        B_d = min(B_real, max(B_g, 8))
                        V_real_d = V0_full[:B_d, 1:]
                        Vp_d = Vp_full[:B_d]
                        pv_d = pv_full[:B_d]
                        i_last_d = i_last_full[:B_d]

                        with torch.no_grad():
                            V_mix_d, mix_valid = build_latent_mix_negative(V_real_d, i_last_d)
                            V_shuf_d, shuf_valid = build_latent_shuffle_negative(V_real_d, i_last_d)
                            V_rep_d, rep_valid = build_latent_repeat_negative(V_real_d, i_last_d)
                            V_blur_d, blur_valid = build_latent_blur_negative(V_real_d, i_last_d)

                        opt_disc.zero_grad(set_to_none=True)
                        with torch.autocast(device_type=env.device.type, dtype=torch.bfloat16, enabled=disc_use_amp):
                            d_real_full_p, d_real_full_g = disc(
                                V_real_d.to(d_in_dtype), Vp_d.to(d_in_dtype), pv_d, add_noise=use_inst_noise
                            )
                            if V_gen_ans is not None and (not in_disc_warmup):
                                d_fake_p, d_fake_g = disc(
                                    V_gen_ans.detach().to(d_in_dtype), Vp_g.to(d_in_dtype), pv_g, add_noise=use_inst_noise
                                )
                            else:
                                d_fake_p, d_fake_g = None, None

                            if B_d >= 2:
                                Vp_wrong = torch.roll(Vp_d, shifts=1, dims=0)
                                pv_wrong = torch.roll(pv_d, shifts=1, dims=0)
                                d_wrong_p, d_wrong_g = disc(
                                    V_real_d.to(d_in_dtype), Vp_wrong.to(d_in_dtype), pv_wrong, add_noise=use_inst_noise
                                )
                            else:
                                d_wrong_p, d_wrong_g = None, None

                            if bool(mix_valid.any().item()):
                                d_mix_p, d_mix_g = disc(
                                    V_mix_d.to(d_in_dtype), Vp_d.to(d_in_dtype), pv_d, add_noise=use_inst_noise
                                )
                            else:
                                d_mix_p, d_mix_g = None, None

                            if bool(shuf_valid.any().item()):
                                d_shuf_p, d_shuf_g = disc(
                                    V_shuf_d.to(d_in_dtype), Vp_d.to(d_in_dtype), pv_d, add_noise=use_inst_noise
                                )
                            else:
                                d_shuf_p, d_shuf_g = None, None

                            if bool(rep_valid.any().item()):
                                d_rep_p, d_rep_g = disc(
                                    V_rep_d.to(d_in_dtype), Vp_d.to(d_in_dtype), pv_d, add_noise=use_inst_noise
                                )
                            else:
                                d_rep_p, d_rep_g = None, None

                            if bool(blur_valid.any().item()):
                                d_blur_p, d_blur_g = disc(
                                    V_blur_d.to(d_in_dtype), Vp_d.to(d_in_dtype), pv_d, add_noise=use_inst_noise
                                )
                            else:
                                d_blur_p, d_blur_g = None, None

                        w_fake_cur = (
                            (disc_ctrl.get_fake_weight() if disc_ctrl is not None else 0.45)
                            if (d_fake_p is not None and not in_disc_warmup)
                            else 0.0
                        )
                        gan_loss_type = str(getattr(args, "gan_loss_type", "rp_hinge"))
                        gan_hinge_margin = float(getattr(args, "gan_hinge_margin", 2.0))
                        is_hinge_loss = gan_loss_type.lower() in ("rp_hinge", "hinge")
                        l_d, d_m = r3gan_disc_loss(
                            d_real_full_p[:B_g],
                            d_real_full_g[:B_g],
                            d_fake_p=d_fake_p,
                            d_fake_g=d_fake_g,
                            d_wrong_p=d_wrong_p,
                            d_wrong_g=d_wrong_g,
                            d_real_full_p=d_real_full_p,
                            d_real_full_g=d_real_full_g,
                            d_mix_p=d_mix_p,
                            d_mix_g=d_mix_g,
                            mix_valid=mix_valid,
                            d_shuf_p=d_shuf_p,
                            d_shuf_g=d_shuf_g,
                            shuf_valid=shuf_valid,
                            d_rep_p=d_rep_p,
                            d_rep_g=d_rep_g,
                            rep_valid=rep_valid,
                            d_blur_p=d_blur_p,
                            d_blur_g=d_blur_g,
                            blur_valid=blur_valid,
                            w_fake=w_fake_cur,
                            w_wrong=0.35 if is_hinge_loss else 0.30,
                            w_mix=0.15,
                            w_shuf=0.20 if is_hinge_loss else 0.15,
                            w_rep=0.15,
                            w_blur=0.05 if is_hinge_loss else 0.10,
                            loss_type=gan_loss_type,
                            hinge_margin=gan_hinge_margin,
                        )
                        d_loss_scalar = float(l_d.detach().item())
                        l_d.backward()
                        del (
                            d_real_full_p, d_real_full_g, d_fake_p, d_fake_g, d_wrong_p, d_wrong_g,
                            d_mix_p, d_mix_g, d_shuf_p, d_shuf_g, d_rep_p, d_rep_g, d_blur_p, d_blur_g, l_d,
                        )
                        r1_interval = max(1, int(getattr(args, "gan_r1_interval", 8)))
                        r1_gamma = float(getattr(args, "gan_r1_gamma", 2.0))
                        if r1_gamma > 0.0 and (disc_steps % r1_interval == 0):
                            v_fake_r2 = V_gen_ans.detach() if (V_gen_ans is not None and not in_disc_warmup) else None
                            r12_val, r1_f, r2_f = compute_r1_r2_penalty(
                                raw_disc, V_real_d, v_fake_r2, Vp_d, pv_d, max_batch=4
                            )
                            (0.5 * r1_gamma * r12_val).backward()
                            r12_scalar = r1_f + r2_f
                            del r12_val
                        if world_size > 1 and dist.is_initialized():
                            _d_grads = []
                            for _p in raw_disc.parameters():
                                if _p.requires_grad:
                                    if _p.grad is None:
                                        _p.grad = torch.zeros_like(_p)
                                    _d_grads.append(_p.grad)
                            if _d_grads:
                                _flat_d = torch._utils._flatten_dense_tensors(_d_grads)
                                dist.all_reduce(_flat_d, op=dist.ReduceOp.AVG)
                                for _g, _u in zip(_d_grads, torch._utils._unflatten_dense_tensors(_flat_d, _d_grads)):
                                    _g.copy_(_u)
                        torch.nn.utils.clip_grad_norm_(raw_disc.parameters(), 1.0)
                        if disc_ctrl is not None and (not in_disc_warmup):
                            disc_ctrl.apply_lr(opt_disc, float(getattr(args, "gan_disc_lr", 2e-4)))
                        else:
                            base_d_lr = float(getattr(args, "gan_disc_lr", 2e-4))
                            for pg in opt_disc.param_groups:
                                pg["lr"] = base_d_lr
                        opt_disc.step()
                        raw_disc.steps_trained += 1
                        gan_steps_done += 1

                        if disc_ctrl is not None and (not in_disc_warmup) and ("d_p_fake" in d_m):
                            was_paused = disc_ctrl.is_paused()
                            p_fake_val = float(d_m["d_p_fake"])
                            if world_size > 1 and dist.is_initialized():
                                _pt = torch.tensor([p_fake_val], device=env.device, dtype=torch.float32)
                                dist.all_reduce(_pt, op=dist.ReduceOp.AVG)
                                p_fake_val = float(_pt.item())
                            disc_ctrl.update(p_fake_val)
                            if (not was_paused) and disc_ctrl.is_paused() and is_main_process:
                                print(
                                    f"[Freeze-D] PAUSED at step={step} (disc_steps={int(raw_disc.steps_trained.item())}) | "
                                    f"ema_p={disc_ctrl.ema_p_fake:.4f} >= {disc_ctrl.freeze_high:.2f}",
                                    flush=True,
                                )

                        if critic_gate is not None:
                            gate_sync_m = {
                                k: float(d_m[k])
                                for k in ("d_wrong_acc", "d_mix_acc", "d_shuf_acc", "d_rep_acc")
                                if k in d_m
                            }
                            if world_size > 1 and dist.is_initialized() and gate_sync_m:
                                _gkeys = sorted(gate_sync_m.keys())
                                _gt = torch.tensor([gate_sync_m[k] for k in _gkeys], device=env.device, dtype=torch.float32)
                                dist.all_reduce(_gt, op=dist.ReduceOp.AVG)
                                for _ki, _k in enumerate(_gkeys):
                                    gate_sync_m[_k] = float(_gt[_ki].item())
                            just_opened = critic_gate.update(gate_sync_m)
                            if just_opened and is_main_process:
                                print(
                                    f"[CriticGate] OPEN at step={step} (disc_steps={int(raw_disc.steps_trained.item())}) | "
                                    f"ema_w={critic_gate.ema_wrong:.3f}, ema_m={critic_gate.ema_mix:.3f}, "
                                    f"ema_s={critic_gate.ema_shuf:.3f}, ema_r={critic_gate.ema_rep:.3f}",
                                    flush=True,
                                )

                    # 2) Шаг Генератора (только после открытия Gate / окончания warmup) + Mode-Seeking + NoiseRadar
                    g_loss_scalar = last_gan_metrics.get("gan/g_loss", 0.0)
                    orth_g_scalar = last_gan_metrics.get("gan/orth", 0.0)
                    spec_g_scalar = last_gan_metrics.get("gan/spec", 0.0)
                    ms_loss_scalar = last_gan_metrics.get("gan/ms_loss", 0.0)
                    eps_sim_scalar = last_gan_metrics.get("gan/eps_sim", 0.0)
                    radar_loss_scalar = last_gan_metrics.get("gan/radar_loss", 0.0)
                    radar_gen_scalar = last_gan_metrics.get("gan/radar_gen", 0.0)
                    g_w_eff_scalar = last_gan_metrics.get("gan/g_w_eff", 0.0)
                    g_scale = critic_gate.get_g_scale() if critic_gate is not None else 1.0
                    if V_gen_ans is not None and (not in_disc_warmup) and g_scale > 0.0:
                        disc_req_prev = [p.requires_grad for p in raw_disc.parameters()]
                        for p in raw_disc.parameters():
                            p.requires_grad_(False)
                        try:
                            with torch.no_grad():
                                with torch.autocast(
                                    device_type=env.device.type, dtype=torch.bfloat16, enabled=disc_use_amp
                                ):
                                    d_real_p_det, d_real_g_det = raw_disc(
                                        V_real_ans_g.to(d_in_dtype), Vp_g.to(d_in_dtype), pv_g, add_noise=use_inst_noise
                                    )
                            with torch.autocast(
                                device_type=env.device.type, dtype=torch.bfloat16, enabled=disc_use_amp
                            ):
                                d_fake_p_g, d_fake_g_g = raw_disc(
                                    V_gen_ans.to(d_in_dtype), Vp_g.to(d_in_dtype), pv_g, add_noise=use_inst_noise
                                )
                            if d_is_paused:
                                with torch.no_grad():
                                    _fp = d_fake_p_g.detach().float()
                                    _fg = d_fake_g_g.detach().float()
                                    _rp = d_real_p_det.detach().float()
                                    _rg = d_real_g_det.detach().float()
                                    _acc_g = (_rg > _fg).float().mean()
                                    _acc_p = (_rp.mean(dim=-1) > _fp.mean(dim=-1)).float().mean()
                                    _p_g = torch.sigmoid(_rg - _fg).mean()
                                    _p_p = torch.sigmoid(_rp.mean(dim=-1) - _fp.mean(dim=-1)).mean()
                                    _gap_g = (_rg - _fg).mean()
                                    _gap_p = (_rp - _fp).mean()
                                    d_m["d_acc"] = float((0.5 * (_acc_g + _acc_p)).item())
                                    d_m["d_p_fake"] = float((0.5 * (_p_g + _p_p)).item())
                                    d_m["d_gap"] = float((0.5 * (_gap_g + _gap_p)).item())
                                if disc_ctrl is not None:
                                    p_fake_val = float(d_m["d_p_fake"])
                                    if world_size > 1 and dist.is_initialized():
                                        _pt = torch.tensor([p_fake_val], device=env.device, dtype=torch.float32)
                                        dist.all_reduce(_pt, op=dist.ReduceOp.AVG)
                                        p_fake_val = float(_pt.item())
                                    disc_ctrl.update(p_fake_val)
                                    cap_hit = disc_ctrl.step_gen_while_paused()
                                    if (not disc_ctrl.is_paused()) and is_main_process:
                                        reason = "max_pause_cap" if cap_hit else f"ema_p<={disc_ctrl.unfreeze_low:.2f}"
                                        print(
                                            f"[Freeze-D] UNPAUSED at step={step} ({reason}) | "
                                            f"ema_p={disc_ctrl.ema_p_fake:.4f}",
                                            flush=True,
                                        )

                            l_g_adv = r3gan_gen_loss(
                                d_fake_p_g,
                                d_fake_g_g,
                                d_real_p_det.detach(),
                                d_real_g_det.detach(),
                                loss_type=str(getattr(args, "gan_loss_type", "rp_hinge")),
                                hinge_margin=float(getattr(args, "gan_hinge_margin", 2.0)),
                            )
                            l_orth_g, l_spec_g = compute_gen_geo_reg(
                                V_gen_ans, V_real_ans_g, void_dev, detect_void_mask
                            )

                            radar_w = float(getattr(args, "gan_radar_weight", 0.05))
                            radar_target = float(getattr(args, "gan_radar_target", 0.05))
                            if radar_w > 0.0 and radar_decoder is not None:
                                l_radar_g, radar_gen_scalar = compute_gen_radar_loss(
                                    decoder=radar_decoder,
                                    V_gen_ans=V_gen_ans,
                                    void_vec=void_dev,
                                    detect_void_mask_fn=detect_void_mask,
                                    target_rad=radar_target,
                                    use_amp=env.use_amp,
                                    amp_dtype=env.amp_dtype,
                                )
                                radar_loss_scalar = float(l_radar_g.detach().item())
                            else:
                                l_radar_g = l_g_adv * 0.0

                            ms_w = float(getattr(args, "gan_ms_weight", 0.15))
                            ms_target = float(getattr(args, "gan_ms_target", 0.35))
                            if ms_w > 0.0 and use_twostep_gan == 0:
                                V_gen_2 = rollout_pure_noise_ode_diff(
                                    model=raw_model,
                                    V_prompt=Vp_g,
                                    p_valid=pv_g,
                                    sep_exp=sep_g,
                                    n_canvas=n_canvas_g,
                                    num_steps=k_ode,
                                    axis_shift_delta=axis_shift_delta,
                                    sigma_noise=SIGMA_NOISE,
                                    build_t_grid_fn=build_t_grid,
                                    compute_axis_t_fn=compute_axis_t,
                                    radar_decoder=radar_decoder,
                                    compute_radar_fn=compute_radar_sigma,
                                    use_amp=env.use_amp,
                                    amp_dtype=env.amp_dtype,
                                    with_grad=True,
                                    V_0_ans=V_real_ans_g,
                                    t_start=t_start_gan,
                                    add_noise_fn=add_axis_shifted_noise,
                                    cfg_scale=cfg_scale_gan,
                                )
                                l_ms_g, eps_sim_scalar = compute_mode_seeking_loss(
                                    V_gen_ans, V_gen_2[:, 1:], void_dev, detect_void_mask, target_sim=ms_target
                                )
                                ms_loss_scalar = float(l_ms_g.detach().item())
                            else:
                                l_ms_g = l_g_adv * 0.0

                            w_max_g = float(getattr(args, "gan_g_weight", 0.15))
                            grad_bal = float(getattr(args, "gan_grad_balance", 0.40))
                            w_eff_g = w_max_g
                            if (
                                grad_bal > 0.0
                                and gan_anchor_param is not None
                                and gan_anchor_param.grad is not None
                            ):
                                scale_div = float(scaler.get_scale()) if scaler is not None else 1.0
                                fm_gn = float(gan_anchor_param.grad.detach().float().norm().item()) / max(scale_div, 1e-8)
                                g_adv_gr = torch.autograd.grad(
                                    l_g_adv, gan_anchor_param, retain_graph=True, allow_unused=True
                                )[0]
                                if g_adv_gr is not None:
                                    gan_gn = float(g_adv_gr.detach().float().norm().item())
                                    if math.isfinite(fm_gn) and math.isfinite(gan_gn) and gan_gn > 1e-8:
                                        w_eff_g = min(w_max_g, max(0.0, grad_bal * fm_gn / (gan_gn + 1e-6)))
                            if world_size > 1 and dist.is_initialized():
                                _wt = torch.tensor([w_eff_g], device=env.device, dtype=torch.float32)
                                dist.all_reduce(_wt, op=dist.ReduceOp.AVG)
                                w_eff_g = float(_wt.item())

                            l_g_total = (
                                (w_eff_g * g_scale) * l_g_adv
                                + (ms_w * g_scale) * l_ms_g
                                + (radar_w * g_scale) * l_radar_g
                                + (float(getattr(args, "gan_geo_weight", 0.05)) * g_scale) * (l_orth_g + l_spec_g)
                            )
                            if scaler is not None:
                                scaler.scale(l_g_total).backward()
                            else:
                                l_g_total.backward()
                            if world_size > 1 and dist.is_initialized():
                                _g_grads = []
                                for _p in raw_model.parameters():
                                    if _p.requires_grad:
                                        if _p.grad is None:
                                            _p.grad = torch.zeros_like(_p)
                                        _g_grads.append(_p.grad)
                                if _g_grads:
                                    _flat_g = torch._utils._flatten_dense_tensors(_g_grads)
                                    dist.all_reduce(_flat_g, op=dist.ReduceOp.AVG)
                                    for _g, _u in zip(_g_grads, torch._utils._unflatten_dense_tensors(_flat_g, _g_grads)):
                                        _g.copy_(_u)
                            g_loss_scalar = float(l_g_adv.detach().item())
                            orth_g_scalar = float(l_orth_g.detach().item())
                            spec_g_scalar = float(l_spec_g.detach().item())
                            g_w_eff_scalar = w_eff_g * g_scale
                            if critic_gate is not None:
                                critic_gate.step_gen()
                        finally:
                            for p, req in zip(raw_disc.parameters(), disc_req_prev):
                                p.requires_grad_(req)

                    last_gan_metrics = {
                        "gan/d_loss": d_loss_scalar,
                        "gan/g_loss": g_loss_scalar,
                        "gan/d_acc": d_m.get("d_acc", last_gan_metrics.get("gan/d_acc", 0.0)),
                        "gan/d_p_fake": d_m.get("d_p_fake", last_gan_metrics.get("gan/d_p_fake", 0.5)),
                        "gan/d_ema_p": float(disc_ctrl.ema_p_fake) if disc_ctrl is not None else 0.5,
                        "gan/d_lr_mult": float(disc_ctrl.lr_mult) if disc_ctrl is not None else 1.0,
                        "gan/d_paused": 1.0 if (disc_ctrl is not None and disc_ctrl.is_paused()) else 0.0,
                        "gan/d_pause_g_steps": float(disc_ctrl.pause_g_steps) if disc_ctrl is not None else 0.0,
                        "gan/d_w_fake": float(w_fake_cur),
                        "gan/g_w_eff": float(g_w_eff_scalar),
                        "gan/t_start": float(t_start_gan),
                        "gan/twostep": float(use_twostep_gan),
                        "gan/cfg_scale": float(cfg_scale_gan),
                        "gan/d_gap": d_m.get("d_gap", last_gan_metrics.get("gan/d_gap", 0.0)),
                        "gan/d_wrong_acc": d_m.get("d_wrong_acc", last_gan_metrics.get("gan/d_wrong_acc", 0.0)),
                        "gan/d_mix_acc": d_m.get("d_mix_acc", last_gan_metrics.get("gan/d_mix_acc", 0.0)),
                        "gan/d_shuf_acc": d_m.get("d_shuf_acc", last_gan_metrics.get("gan/d_shuf_acc", 0.0)),
                        "gan/d_rep_acc": d_m.get("d_rep_acc", last_gan_metrics.get("gan/d_rep_acc", 0.0)),
                        "gan/d_blur_acc": d_m.get("d_blur_acc", last_gan_metrics.get("gan/d_blur_acc", 0.0)),
                        "gan/gate_open": 1.0 if (critic_gate is None or critic_gate.ready) else 0.0,
                        "gan/gate_g_scale": float(g_scale),
                        "gan/ema_wrong_acc": float(critic_gate.ema_wrong) if critic_gate is not None else 0.0,
                        "gan/ema_mix_acc": float(critic_gate.ema_mix) if critic_gate is not None else 0.0,
                        "gan/ema_shuf_acc": float(critic_gate.ema_shuf) if critic_gate is not None else 0.0,
                        "gan/ema_rep_acc": float(critic_gate.ema_rep) if critic_gate is not None else 0.0,
                        "gan/ms_loss": float(ms_loss_scalar),
                        "gan/eps_sim": float(eps_sim_scalar),
                        "gan/radar_loss": float(radar_loss_scalar),
                        "gan/radar_gen": float(radar_gen_scalar),
                        "gan/r12": r12_scalar,
                        "gan/orth": orth_g_scalar,
                        "gan/spec": spec_g_scalar,
                        "gan/disc_steps": float(raw_disc.steps_trained.item()),
                    }

        # Шаг оптимизаторов с раздельным grad_clip (AdamW=1.0, Sphere=10.0, §5.1)
        if scaler is not None:
            if opt_muon is not None:
                scaler.unscale_(opt_muon)
            scaler.unscale_(opt_adamw)
            clip_phase3_grads(
                opt_muon,
                opt_adamw,
                adamw_max_norm=float(getattr(args, "adamw_grad_clip", 1.0)),
                sphere_max_norm=float(getattr(args, "sphere_grad_clip", 10.0)),
            )
            if opt_muon is not None:
                scaler.step(opt_muon)
            scaler.step(opt_adamw)
            scaler.update()
        else:
            clip_phase3_grads(
                opt_muon,
                opt_adamw,
                adamw_max_norm=float(getattr(args, "adamw_grad_clip", 1.0)),
                sphere_max_norm=float(getattr(args, "sphere_grad_clip", 10.0)),
            )
            if opt_muon is not None:
                opt_muon.step()
            opt_adamw.step()

        if ema is not None:
            ema.update(raw_model)

        dt = time.time() - t0
        if is_main_process and (step % args.log_every == 0 or step == 1):
            dca_stat = raw_model.get_dca_summary()
            gan_log_str = ""
            if disc is not None and gan_steps_done > 0 and last_gan_metrics:
                gan_log_str = (
                    f"gan(D={last_gan_metrics.get('gan/d_loss', 0.0):.3f},G={last_gan_metrics.get('gan/g_loss', 0.0):.3f},"
                    f"p={last_gan_metrics.get('gan/d_ema_p', 0.5):.2f},lrD={last_gan_metrics.get('gan/d_lr_mult', 1.0):.2f},"
                    f"we={last_gan_metrics.get('gan/g_w_eff', 0.0):.3f},ts={last_gan_metrics.get('gan/t_start', 1.0):.2f},"
                    f"w={last_gan_metrics.get('gan/d_wrong_acc', 0.0):.2f},"
                    f"m={last_gan_metrics.get('gan/d_mix_acc', 0.0):.2f},"
                    f"s={last_gan_metrics.get('gan/d_shuf_acc', 0.0):.2f},"
                    f"r={last_gan_metrics.get('gan/d_rep_acc', 0.0):.2f},"
                    f"ds={int(last_gan_metrics.get('gan/disc_steps', 0))}) | "
                )
            print(
                f"[Alt Step {step:6d}/{args.max_steps}] "
                f"tot={accum_metrics['loss/total']:.4f} | "
                f"ce={accum_metrics.get('loss/ce', 0.0):.3f} (acc={accum_metrics.get('train/ce_tok_acc', 0.0):.3f}) | "
                f"basis={accum_metrics['loss/basis']:.4f} | "
                f"gr={accum_metrics['loss/gr']:.4f} | "
                f"en={accum_metrics['loss/energy']:.4f} | "
                f"adj={accum_metrics['loss/adj']:.4f} | "
                f"sink={accum_metrics['loss/sink']:.4f} | "
                f"{gan_log_str}"
                f"dca(in={dca_stat['dca/b_in_abs']:.3f},ca={dca_stat['dca/b_ca_abs']:.3f},"
                f"prev={dca_stat['dca/b_prev_mean']:.3f},w={dca_stat['dca/w_abs']:.3f}) | "
                f"adaln={accum_metrics['adaln/sigma_mean']:.2e} | "
                f"lr_m={lr_mult:.3f} | {dt:.2f}s",
                flush=True,
            )
            if use_wandb:
                import wandb
                wb_payload = {**accum_metrics, **dca_stat, "lr/mult": lr_mult, "time/step_sec": dt}
                if last_gan_metrics:
                    wb_payload.update(last_gan_metrics)
                wandb.log(wb_payload, step=step)

        # Регулярный чекпоинт (до валидации, чтобы прогресс не терялся при таймауте/сбое eval)
        if is_main_process and (step % args.save_every == 0):
            ckpt_path = os.path.join(env.checkpoint_dir, f"phase3_alt_step_{step}.pt")
            save_alt_checkpoint(
                model=raw_model,
                opt_muon=opt_muon,
                opt_adamw=opt_adamw,
                scaler=scaler,
                step=step,
                metrics=accum_metrics,
                path=ckpt_path,
                ema=ema,
                disc=disc,
                opt_disc=opt_disc,
                disc_ctrl=disc_ctrl,
                critic_gate=critic_gate,
                sync_gcs_flag=sync_gcs_flag,
                gcs_dir=env.gcs_checkpoints_dir,
                keep_local=not (env.is_kaggle or env.is_colab),
            )

        # Валидация на EMA-весах
        if is_main_process and val_dataloader is not None and (step % args.eval_every == 0):
            best_sim_gr = _run_alt_validation(
                raw_model=raw_model,
                encoder=encoder,
                decoder=decoder,
                tokenizer=tokenizer,
                val_dataloader=val_dataloader,
                sw_dev=sw_dev,
                sep_cpu=sep_cpu,
                void_cpu=void_cpu,
                env=env,
                args=args,
                ema=ema,
                opt_muon=opt_muon,
                opt_adamw=opt_adamw,
                scaler=scaler,
                step=step,
                best_sim_gr=best_sim_gr,
                sync_gcs_flag=sync_gcs_flag,
                use_wandb=use_wandb,
                save_best=True,
                disc=disc,
                opt_disc=opt_disc,
            )

        if world_size > 1 and dist.is_initialized() and ((step % args.eval_every == 0) or (step % args.save_every == 0)):
            dist.barrier()

        # Мягкое завершение короткой сессии (Colab / Kaggle / local)
        if max_session_minutes > 0.0:
            elapsed_min = (time.time() - session_start_t) / 60.0
            remaining_min = max_session_minutes - elapsed_min
            done_steps = max(1, step - start_step)
            avg_ckpt_min = (elapsed_min / done_steps) * float(args.save_every)

            # 1) После сохранения регулярного чекпоинта: если времени не хватает на ещё один полный чекпоинт — выходим сразу
            just_saved_regular = (step % args.save_every == 0)
            not_enough_for_next_ckpt = just_saved_regular and (remaining_min < avg_ckpt_min)
            hard_limit_reached = elapsed_min >= max_session_minutes
            stop_reason = 2 if not_enough_for_next_ckpt else (1 if hard_limit_reached else 0)

            if world_size > 1 and dist.is_initialized():
                stop_tensor = torch.tensor([stop_reason], device=env.device, dtype=torch.int32)
                dist.broadcast(stop_tensor, src=0)
                stop_reason = int(stop_tensor.item())

            if stop_reason > 0:
                if is_main_process:
                    if stop_reason == 2:
                        print(
                            f"[Session Limit] После сохранения чекпоинта step={step}: "
                            f"осталось {max(0.0, remaining_min):.1f} мин, среднее время на один чекпоинт "
                            f"({args.save_every} шагов) = {avg_ckpt_min:.1f} мин. "
                            f"Останавливаюсь, чтобы не считать шаги без сохранения.",
                            flush=True,
                        )
                    else:
                        print(
                            f"[Session Limit] Достигнут лимит сессии ({elapsed_min:.1f} мин >= {max_session_minutes:.1f} мин) "
                            f"на шаге {step}. Сохраняю финальный чекпоинт и завершаю...",
                            flush=True,
                        )
                        if step % args.save_every != 0:
                            ckpt_path = os.path.join(env.checkpoint_dir, f"phase3_alt_step_{step}.pt")
                            save_alt_checkpoint(
                                model=raw_model,
                                opt_muon=opt_muon,
                                opt_adamw=opt_adamw,
                                scaler=scaler,
                                step=step,
                                metrics=accum_metrics,
                                path=ckpt_path,
                                ema=ema,
                                disc=disc,
                                opt_disc=opt_disc,
                                disc_ctrl=disc_ctrl,
                                sync_gcs_flag=sync_gcs_flag,
                                gcs_dir=env.gcs_checkpoints_dir,
                                keep_local=not (env.is_kaggle or env.is_colab),
                            )
                if world_size > 1 and dist.is_initialized():
                    dist.barrier()
                break

    if is_main_process:
        print("=== Обучение Phase 3 Alt завершено ===", flush=True)


# %% 8. CLI и точка входа
@torch.no_grad()
def evaluate_rollout_t90_probe(
    model: nn.Module,
    encoder: nn.Module,
    decoder: nn.Module,
    val_dataloader: DataLoader,
    stopword_mask: torch.Tensor,
    sep_concept: torch.Tensor,
    void_concept: torch.Tensor,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    num_steps: int = 12,
    seed: int = 2026,
    ao_eb_gamma: float = 0.50,
    ao_eb_max_gap: float = 0.35,
    ao_eb_metric: str = "ent",
    ao_max_waves: int = 8,
) -> Dict[str, float]:
    """
    Быстрый диагностический зонд (1 батч валидации, ~1.5s на L4):
    1. Partial ODE_euler rollout t=0.65 -> 0 (12 шагов): val/rollout_t65_sim_gr, tok_acc, rad.
    2. Single-step на t=0.90 (зона нового CE): val/sim_gr_t90, tok_acc_t90, ce_t90.
    3. Полный ODE_euler t=1.0 -> 0 (12 шагов, 2 примера): val/gen_ent, val/gen_rad.
    """
    raw_model = getattr(model, "module", model)
    was_training = raw_model.training
    raw_model.eval()

    try:
        batch = next(iter(val_dataloader))
    except StopIteration:
        if was_training:
            raw_model.train()
        return {}

    sw_dev = stopword_mask.to(device)
    sep_c, _ = canonicalize_cell_basis(sep_concept.float())
    void_dev = void_concept.to(device=device, dtype=torch.float32)
    delta = float(getattr(raw_model, "axis_shift_delta", 0.0))
    in_dtype = amp_dtype if use_amp else torch.float32
    dec_dtype = next(decoder.parameters()).dtype

    prompt_ids = batch["prompt_ids"].to(device)
    ans_ids = batch["ans_ids"].to(device)
    n_real_prompt = batch["n_real_prompt"].to(device)
    n_real_ans = batch["n_real_ans"].to(device)
    B = int(prompt_ids.shape[0])

    w_p = batch["prompt_weights"].to(device) if "prompt_weights" in batch else make_pooling_weights(prompt_ids, sw_dev)
    w_a = batch["ans_weights"].to(device) if "ans_weights" in batch else make_pooling_weights(ans_ids, sw_dev)
    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        V_prompt_raw = encoder(prompt_ids, w_p).float()
        V_ans_raw = encoder(ans_ids, w_a).float()
    V_prompt, _ = canonicalize_cell_basis(V_prompt_raw)
    V_ans_0, _ = canonicalize_cell_basis(V_ans_raw)

    sep_exp = sep_c.to(device=device, dtype=torch.float32).view(1, 1, 8, 128).expand(B, 1, 8, 128)
    V_0 = torch.cat([sep_exp, V_ans_0], dim=1)
    N = V_0.shape[1]
    p_valid = n_real_prompt > 0
    ans_content = n_real_ans > 0
    ans_tok_4 = ans_ids.view(B, N - 1, 4).long()
    m_full = torch.ones(B, device=device, dtype=torch.float32)

    gen = torch.Generator(device="cpu").manual_seed(seed)
    eps = torch.randn(V_0.shape, generator=gen, dtype=torch.float32).to(device)

    def _dec_metrics(V_ans_pred: torch.Tensor) -> Tuple[float, float]:
        tot_corr, tot_cnt, tot_ce = 0.0, 0.0, 0.0
        for b in range(B):
            idx_c = torch.where(ans_content[b])[0]
            if idx_c.numel() == 0:
                continue
            n_k = int(idx_c.max().item()) + 1
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits_b = decoder(V_ans_pred[b : b + 1, :n_k].to(dec_dtype))[0].float().view(n_k, 4, -1)
            tgt_b = ans_tok_4[b, :n_k]
            valid_b = tgt_b != PAD_TOKEN_ID
            if not valid_b.any():
                continue
            l_v = logits_b[valid_b]
            t_v = tgt_b[valid_b]
            tot_corr += float((l_v.argmax(dim=-1) == t_v).float().sum().item())
            tot_ce += float(F.cross_entropy(l_v, t_v, reduction="sum").item())
            tot_cnt += float(t_v.numel())
        if tot_cnt <= 0:
            return 0.0, 0.0
        return tot_corr / tot_cnt, tot_ce / tot_cnt

    # 1. Single-step на t = 0.90
    t90_mat = torch.full((B, N), 0.90, device=device, dtype=torch.float32)
    t90_mat[:, 0] = 0.0
    V_t90 = add_axis_shifted_noise(V_0, t90_mat, eps, delta=delta, sigma_noise=SIGMA_NOISE)
    V_t90[:, 0] = sep_exp[:, 0]
    rad90 = compute_radar_sigma(decoder, V_t90, use_amp=use_amp, amp_dtype=amp_dtype)
    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        v0_90, _, _ = raw_model(
            V_t=V_t90.to(in_dtype), t_mat=t90_mat, V_prompt=V_prompt.to(in_dtype),
            prompt_valid_mask=p_valid, prompt_attn_mask=p_valid, m_prompt=m_full,
            radar_sigma=rad90, return_sink_weights=False,
        )
    v0_90_ans = v0_90.float()[:, 1:]
    sim_t90 = float(sim_gr(v0_90_ans[ans_content], V_ans_0[ans_content]).mean().item()) if ans_content.any() else 0.0
    acc_t90, ce_t90 = _dec_metrics(v0_90_ans)

    # 2. Partial ODE_euler rollout t = 0.65 -> 0
    t_grid_65 = build_t_grid(num_steps, device=device, mode="sd3", shift=0.55) * 0.65
    t65_0 = torch.full((B, N), float(t_grid_65[0].item()), device=device, dtype=torch.float32)
    t65_0[:, 0] = 0.0
    V_r = add_axis_shifted_noise(V_0, t65_0, eps, delta=delta, sigma_noise=SIGMA_NOISE)
    V_r[:, 0] = sep_exp[:, 0]
    for k in range(num_steps):
        tc = float(t_grid_65[k].item())
        tn = float(t_grid_65[k + 1].item())
        tm = torch.full((B, N), tc, device=device, dtype=torch.float32)
        tm[:, 0] = 0.0
        rk = compute_radar_sigma(decoder, V_r, use_amp=use_amp, amp_dtype=amp_dtype)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            v0_k, _, _ = raw_model(
                V_t=V_r.to(in_dtype), t_mat=tm, V_prompt=V_prompt.to(in_dtype),
                prompt_valid_mask=p_valid, prompt_attn_mask=p_valid, m_prompt=m_full,
                radar_sigma=rk, return_sink_weights=False,
            )
        v0_kf = v0_k.float()
        if tn <= 1e-6:
            V_r = torch.cat([sep_exp, v0_kf[:, 1:]], dim=1)
            break
        tc_ax = compute_axis_t(torch.tensor(tc, device=device), delta=delta).view(1, 1, 8, 1).clamp(min=1e-4)
        tn_ax = compute_axis_t(torch.tensor(tn, device=device), delta=delta).view(1, 1, 8, 1)
        V_r = torch.cat([sep_exp, v0_kf[:, 1:] + (tn_ax / tc_ax) * (V_r[:, 1:] - v0_kf[:, 1:])], dim=1)
    V_r_ans = V_r[:, 1:]
    sim_r65 = float(sim_gr(V_r_ans[ans_content], V_ans_0[ans_content]).mean().item()) if ans_content.any() else 0.0
    acc_r65, _ = _dec_metrics(V_r_ans)
    rad_r65_all = compute_radar_sigma(decoder, V_r, use_amp=use_amp, amp_dtype=amp_dtype)
    rad_r65 = float(rad_r65_all[:, 1:][ans_content].mean().item()) if (rad_r65_all is not None and ans_content.any()) else 0.0

    # 3. Полный ODE_euler t = 1.0 -> 0 на 2 примерах: gen_ent и gen_rad
    Bg = min(2, B)
    t_grid_1 = build_t_grid(num_steps, device=device, mode="sd3", shift=0.55)
    V_g = torch.cat([sep_exp[:Bg], eps[:Bg, 1:] * SIGMA_NOISE], dim=1)
    Vp_g = V_prompt[:Bg].to(in_dtype)
    pv_g = p_valid[:Bg]
    mf_g = m_full[:Bg]
    for k in range(num_steps):
        tc = float(t_grid_1[k].item())
        tn = float(t_grid_1[k + 1].item())
        tm = torch.full((Bg, N), tc, device=device, dtype=torch.float32)
        tm[:, 0] = 0.0
        rk = compute_radar_sigma(decoder, V_g, use_amp=use_amp, amp_dtype=amp_dtype)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            v0_k, _, _ = raw_model(
                V_t=V_g.to(in_dtype), t_mat=tm, V_prompt=Vp_g,
                prompt_valid_mask=pv_g, prompt_attn_mask=pv_g, m_prompt=mf_g,
                radar_sigma=rk, return_sink_weights=False,
            )
        v0_kf = v0_k.float()
        if tn <= 1e-6:
            V_g = torch.cat([sep_exp[:Bg], v0_kf[:, 1:]], dim=1)
            break
        tc_ax = compute_axis_t(torch.tensor(tc, device=device), delta=delta).view(1, 1, 8, 1).clamp(min=1e-4)
        tn_ax = compute_axis_t(torch.tensor(tn, device=device), delta=delta).view(1, 1, 8, 1)
        V_g = torch.cat([sep_exp[:Bg], v0_kf[:, 1:] + (tn_ax / tc_ax) * (V_g[:, 1:] - v0_kf[:, 1:])], dim=1)

    V_g_ans = V_g[:, 1:]
    is_v = detect_void_mask(V_g_ans, void_dev)
    rad_g_all = compute_radar_sigma(decoder, V_g, use_amp=use_amp, amp_dtype=amp_dtype)
    gen_rad = float(rad_g_all[:, 1:][~is_v].mean().item()) if (rad_g_all is not None and (~is_v).any()) else 0.0
    ent_vals: List[float] = []
    div_vals: List[float] = []
    for b in range(Bg):
        v_idx = torch.where(is_v[b])[0]
        n_k = int(v_idx[0].item()) if v_idx.numel() > 0 else (N - 1)
        if n_k <= 0:
            continue
        if n_k >= 2:
            v_c = V_g_ans[b, :n_k].float()
            g_c = torch.matmul(v_c, v_c.transpose(-2, -1))
            norm_g = torch.sqrt((g_c ** 2).sum(dim=(-2, -1)) + 1e-12)
            cross_c = torch.einsum("ikd,jld->ijkl", v_c, v_c)
            sim_mat = (cross_c ** 2).sum(dim=(-2, -1)) / (norm_g.unsqueeze(1) * norm_g.unsqueeze(0) + 1e-8)
            eye_m = torch.eye(n_k, device=device, dtype=torch.bool)
            mean_offdiag = float(sim_mat[~eye_m].mean().item())
            div_vals.append(1.0 - mean_offdiag)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            lb = decoder(V_g_ans[b : b + 1, :n_k].to(dec_dtype))[0].float()
        pb = F.softmax(lb, dim=-1)
        lpb = F.log_softmax(lb, dim=-1)
        ent_vals.append(float((-(pb * lpb).sum(dim=-1)).mean().item()))
    gen_ent = float(sum(ent_vals) / len(ent_vals)) if ent_vals else 0.0
    gen_div = float(sum(div_vals) / len(div_vals)) if div_vals else 0.0

    # 4. AnchorInfill(25% чистых якорей t=0, остальные 75% на t=0.80): целевая метрика Any-Order
    n_ans_p = N - 1
    gen_ao = torch.Generator(device="cpu").manual_seed(seed + 137)
    t_anc = torch.full((B, N), 0.80, device=device, dtype=torch.float32)
    t_anc[:, 0] = 0.0
    anc_mask = torch.zeros((B, n_ans_p), device=device, dtype=torch.bool)
    n_anc = max(1, int(round(0.25 * n_ans_p)))
    for b in range(B):
        perm_b = torch.randperm(n_ans_p, generator=gen_ao).to(device)[:n_anc]
        anc_mask[b, perm_b] = True
        t_anc[b, 1:][perm_b] = 0.0
    V_t_anc = add_axis_shifted_noise(V_0, t_anc, eps, delta=delta, sigma_noise=SIGMA_NOISE)
    V_t_anc[:, 0] = sep_exp[:, 0]
    V_t_anc[:, 1:] = torch.where(anc_mask.unsqueeze(-1).unsqueeze(-1), V_ans_0, V_t_anc[:, 1:])
    rad_anc = compute_radar_sigma(decoder, V_t_anc, use_amp=use_amp, amp_dtype=amp_dtype)
    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        v0_anc, _, _ = raw_model(
            V_t=V_t_anc.to(in_dtype), t_mat=t_anc, V_prompt=V_prompt.to(in_dtype),
            prompt_valid_mask=p_valid, prompt_attn_mask=p_valid, m_prompt=m_full,
            radar_sigma=rad_anc, return_sink_weights=False,
        )
    v0_anc_ans = v0_anc.float()[:, 1:]
    eval_infill_mask = ans_content & (~anc_mask)
    anchor_infill_sim_gr = (
        float(sim_gr(v0_anc_ans[eval_infill_mask], V_ans_0[eval_infill_mask]).mean().item())
        if eval_infill_mask.any()
        else 0.0
    )
    tot_corr_ai, tot_cnt_ai = 0.0, 0.0
    for b in range(B):
        idx_c = torch.where(ans_content[b])[0]
        if idx_c.numel() == 0:
            continue
        n_k = int(idx_c.max().item()) + 1
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            lb = decoder(v0_anc_ans[b : b + 1, :n_k].to(dec_dtype))[0].float().view(n_k, 4, -1)
        m_b = eval_infill_mask[b, :n_k].unsqueeze(-1) & (ans_tok_4[b, :n_k] != PAD_TOKEN_ID)
        if m_b.any():
            tot_corr_ai += float((lb.argmax(dim=-1)[m_b] == ans_tok_4[b, :n_k][m_b]).float().sum().item())
            tot_cnt_ai += float(m_b.sum().item())
    anchor_infill_tok_acc = (tot_corr_ai / tot_cnt_ai) if tot_cnt_ai > 0 else 0.0

    # 5. Any-Order ConfAnchor (Entropy-Bound адаптивные волны x 3 шага на Bg=2: eb_accept_mask + max_gap)
    ao_steps = 3
    max_waves = max(1, int(ao_max_waves))
    t_grid_ao = build_t_grid(ao_steps, device=device, mode="sd3", shift=0.55)
    V_ao = torch.cat([sep_exp[:Bg], eps[:Bg, 1:] * SIGMA_NOISE], dim=1)
    t_ao = torch.ones((Bg, N), device=device, dtype=torch.float32)
    t_ao[:, 0] = 0.0
    done_ao = torch.zeros((Bg, n_ans_p), device=device, dtype=torch.bool)
    ao_waves_used = [0 for _ in range(Bg)]
    for w_idx in range(max_waves):
        if bool(done_ao.all().item()):
            break
        # Пробный шаг для оценки неуверенности открытых ячеек (ent декодера или radar_sigma)
        rk_p = compute_radar_sigma(decoder, V_ao, use_amp=use_amp, amp_dtype=amp_dtype)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            v0_p, _, _ = raw_model(
                V_t=V_ao.to(in_dtype), t_mat=t_ao, V_prompt=Vp_g,
                prompt_valid_mask=pv_g, prompt_attn_mask=pv_g, m_prompt=mf_g,
                radar_sigma=rk_p, return_sink_weights=False,
            )
        if str(ao_eb_metric) == "ent":
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits_p = decoder(v0_p[:, 1:].to(dec_dtype)).float()
            logits_p = logits_p.view(Bg, n_ans_p, 4, -1)
            probs_p = F.softmax(logits_p, dim=-1)
            log_p = F.log_softmax(logits_p, dim=-1)
            score_p = (-(probs_p * log_p).sum(dim=-1)).mean(dim=-1)  # (Bg, n_ans_p)
        else:
            score_p = compute_radar_sigma(decoder, v0_p.float(), use_amp=use_amp, amp_dtype=amp_dtype)[:, 1:]
        act_ao = torch.zeros((Bg, n_ans_p), device=device, dtype=torch.bool)
        waves_left = max(1, max_waves - w_idx)
        for b in range(Bg):
            if bool(done_ao[b].all().item()):
                continue
            ao_waves_used[b] += 1
            n_open_b = int((~done_ao[b]).sum().item())
            min_k_b = max(1, int(math.ceil(n_open_b / float(waves_left))))
            act_ao[b] = eb_accept_mask(
                score_p[b],
                gamma=float(ao_eb_gamma),
                done_mask=done_ao[b],
                max_gap=float(ao_eb_max_gap),
                min_k=min_k_b,
            )
        if not act_ao.any():
            break
        act_c = torch.zeros((Bg, N), device=device, dtype=torch.bool)
        act_c[:, 1:] = act_ao
        for k in range(ao_steps):
            tc = float(t_grid_ao[k].item())
            tn = float(t_grid_ao[k + 1].item())
            t_ao = torch.where(act_c, torch.full_like(t_ao, tc), t_ao)
            t_ao[:, 0] = 0.0
            rk = compute_radar_sigma(decoder, V_ao, use_amp=use_amp, amp_dtype=amp_dtype)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                v0_k, _, _ = raw_model(
                    V_t=V_ao.to(in_dtype), t_mat=t_ao, V_prompt=Vp_g,
                    prompt_valid_mask=pv_g, prompt_attn_mask=pv_g, m_prompt=mf_g,
                    radar_sigma=rk, return_sink_weights=False,
                )
            v0_kf = v0_k.float()
            if tn <= 1e-6:
                V_ao[:, 1:] = torch.where(act_ao.unsqueeze(-1).unsqueeze(-1), v0_kf[:, 1:], V_ao[:, 1:])
                t_ao = torch.where(act_c, torch.zeros_like(t_ao), t_ao)
                done_ao = done_ao | act_ao
            else:
                tn_mat = torch.full((Bg, N), tn, device=device, dtype=torch.float32)
                tn_mat[:, 0] = 0.0
                eps_step = torch.randn(V_ao.shape, generator=gen_ao, dtype=torch.float32).to(device)
                V_step = add_axis_shifted_noise(v0_kf, tn_mat, eps_step, delta=delta, sigma_noise=SIGMA_NOISE)
                V_ao = torch.where(act_c.unsqueeze(-1).unsqueeze(-1), V_step, V_ao)
            V_ao[:, 0] = sep_exp[:Bg, 0]

    V_ao_ans = V_ao[:, 1:]
    is_v_ao = detect_void_mask(V_ao_ans, void_dev)
    rad_ao_all = compute_radar_sigma(decoder, V_ao, use_amp=use_amp, amp_dtype=amp_dtype)
    any_order_rad = float(rad_ao_all[:, 1:][~is_v_ao].mean().item()) if (rad_ao_all is not None and (~is_v_ao).any()) else 0.0
    ao_ent_vals: List[float] = []
    ao_div_vals: List[float] = []
    for b in range(Bg):
        v_idx = torch.where(is_v_ao[b])[0]
        n_k = int(v_idx[0].item()) if v_idx.numel() > 0 else n_ans_p
        if n_k <= 0:
            continue
        if n_k >= 2:
            v_c = V_ao_ans[b, :n_k].float()
            g_c = torch.matmul(v_c, v_c.transpose(-2, -1))
            norm_g = torch.sqrt((g_c ** 2).sum(dim=(-2, -1)) + 1e-12)
            cross_c = torch.einsum("ikd,jld->ijkl", v_c, v_c)
            sim_mat = (cross_c ** 2).sum(dim=(-2, -1)) / (norm_g.unsqueeze(1) * norm_g.unsqueeze(0) + 1e-8)
            eye_m = torch.eye(n_k, device=device, dtype=torch.bool)
            ao_div_vals.append(1.0 - float(sim_mat[~eye_m].mean().item()))
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            lb = decoder(V_ao_ans[b : b + 1, :n_k].to(dec_dtype))[0].float()
        pb = F.softmax(lb, dim=-1)
        lpb = F.log_softmax(lb, dim=-1)
        ao_ent_vals.append(float((-(pb * lpb).sum(dim=-1)).mean().item()))
    any_order_ent = float(sum(ao_ent_vals) / len(ao_ent_vals)) if ao_ent_vals else 0.0
    any_order_div = float(sum(ao_div_vals) / len(ao_div_vals)) if ao_div_vals else 0.0
    any_order_waves = float(sum(ao_waves_used) / max(1, len(ao_waves_used)))

    # 6. OneStep(t=1.0 -> V_0_hat) на Bg=2: целевая метрика 1-шагового GAN (выход из барицентра на первом шаге)
    V_os_in = torch.cat([sep_exp[:Bg], eps[:Bg, 1:] * SIGMA_NOISE], dim=1)
    t_os = torch.ones((Bg, N), device=device, dtype=torch.float32)
    t_os[:, 0] = 0.0
    rk_os = compute_radar_sigma(decoder, V_os_in, use_amp=use_amp, amp_dtype=amp_dtype)
    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        v0_os, _, _ = raw_model(
            V_t=V_os_in.to(in_dtype), t_mat=t_os, V_prompt=Vp_g,
            prompt_valid_mask=pv_g, prompt_attn_mask=pv_g, m_prompt=mf_g,
            radar_sigma=rk_os, return_sink_weights=False,
        )
    v0_os_f = v0_os.float()
    V_os_ans = v0_os_f[:, 1:]
    # Второй проход на t=1.0 с независимым шумом eps2 для измерения чувствительности к шуму (Mode-Seeking)
    eps_os2 = torch.randn_like(eps[:Bg, 1:])
    V_os_in2 = torch.cat([sep_exp[:Bg], eps_os2 * SIGMA_NOISE], dim=1)
    rk_os2 = compute_radar_sigma(decoder, V_os_in2, use_amp=use_amp, amp_dtype=amp_dtype)
    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        v0_os2, _, _ = raw_model(
            V_t=V_os_in2.to(in_dtype), t_mat=t_os, V_prompt=Vp_g,
            prompt_valid_mask=pv_g, prompt_attn_mask=pv_g, m_prompt=mf_g,
            radar_sigma=rk_os2, return_sink_weights=False,
        )
    _, onestep_t1_eps_sim = compute_mode_seeking_loss(
        V_os_ans, v0_os2.float()[:, 1:], void_dev, detect_void_mask, target_sim=0.35
    )
    is_v_os = detect_void_mask(V_os_ans, void_dev)
    rad_os_all = compute_radar_sigma(decoder, v0_os_f, use_amp=use_amp, amp_dtype=amp_dtype)
    onestep_t1_rad = float(rad_os_all[:, 1:][~is_v_os].mean().item()) if (rad_os_all is not None and (~is_v_os).any()) else 0.0
    os_ent_vals: List[float] = []
    os_div_vals: List[float] = []
    for b in range(Bg):
        v_idx = torch.where(is_v_os[b])[0]
        n_k = int(v_idx[0].item()) if v_idx.numel() > 0 else n_ans_p
        if n_k <= 0:
            continue
        if n_k >= 2:
            v_c = V_os_ans[b, :n_k].float()
            g_c = torch.matmul(v_c, v_c.transpose(-2, -1))
            norm_g = torch.sqrt((g_c ** 2).sum(dim=(-2, -1)) + 1e-12)
            cross_c = torch.einsum("ikd,jld->ijkl", v_c, v_c)
            sim_mat = (cross_c ** 2).sum(dim=(-2, -1)) / (norm_g.unsqueeze(1) * norm_g.unsqueeze(0) + 1e-8)
            eye_m = torch.eye(n_k, device=device, dtype=torch.bool)
            os_div_vals.append(1.0 - float(sim_mat[~eye_m].mean().item()))
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            lb = decoder(V_os_ans[b : b + 1, :n_k].to(dec_dtype))[0].float()
        pb = F.softmax(lb, dim=-1)
        lpb = F.log_softmax(lb, dim=-1)
        os_ent_vals.append(float((-(pb * lpb).sum(dim=-1)).mean().item()))
    onestep_t1_ent = float(sum(os_ent_vals) / len(os_ent_vals)) if os_ent_vals else 0.0
    onestep_t1_div = float(sum(os_div_vals) / len(os_div_vals)) if os_div_vals else 0.0

    if was_training:
        raw_model.train()
    return {
        "val/rollout_t65_sim_gr": sim_r65,
        "val/rollout_t65_tok_acc": acc_r65,
        "val/rollout_t65_rad": rad_r65,
        "val/sim_gr_t90": sim_t90,
        "val/tok_acc_t90": acc_t90,
        "val/ce_t90": ce_t90,
        "val/gen_ent": gen_ent,
        "val/gen_div": gen_div,
        "val/gen_rad": gen_rad,
        "val/anchor_infill_sim_gr": anchor_infill_sim_gr,
        "val/anchor_infill_tok_acc": anchor_infill_tok_acc,
        "val/any_order_div": any_order_div,
        "val/any_order_rad": any_order_rad,
        "val/any_order_ent": any_order_ent,
        "val/any_order_waves": any_order_waves,
        "val/onestep_t1_div": onestep_t1_div,
        "val/onestep_t1_rad": onestep_t1_rad,
        "val/onestep_t1_ent": onestep_t1_ent,
        "val/onestep_t1_eps_sim": onestep_t1_eps_sim,
    }


@torch.no_grad()
def evaluate_cfg_dsim(
    model: nn.Module,
    encoder: nn.Module,
    val_dataloader: DataLoader,
    stopword_mask: torch.Tensor,
    sep_concept: torch.Tensor,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    max_batches: int = 4,
    t_levels: Tuple[float, ...] = (0.50, 0.75, 0.95),
    seed: int = 4242,
) -> Dict[str, float]:
    """
    Полезность условия (CFG-ΔSim): ΔSim(t) = SimGr(V̂_cond, V_0) − SimGr(V̂_uncond, V_0) на контентных ячейках.
    В отличие от `cfg_contrast` (норма ||V̂_cond − V̂_uncond||, меряет только расхождение веток) эта метрика
    положительна лишь тогда, когда промпт реально приближает предсказание к цели. Шум фиксирован seed'ом.
    """
    raw_model = getattr(model, "module", model)
    was_training = raw_model.training
    raw_model.eval()
    sw_dev = stopword_mask.to(device)
    sep_c, _ = canonicalize_cell_basis(sep_concept.float())
    gen = torch.Generator(device="cpu").manual_seed(seed)
    acc: Dict[float, List[float]] = {t: [] for t in t_levels}
    sim_c: Dict[float, List[float]] = {t: [] for t in t_levels}
    in_dtype = amp_dtype if use_amp else torch.float32

    for b_idx, batch in enumerate(val_dataloader):
        if b_idx >= max_batches:
            break
        prompt_ids = batch["prompt_ids"].to(device)
        ans_ids = batch["ans_ids"].to(device)
        n_real_prompt = batch["n_real_prompt"].to(device)
        n_real_ans = batch["n_real_ans"].to(device)
        B = prompt_ids.shape[0]
        w_p = batch["prompt_weights"].to(device) if "prompt_weights" in batch else make_pooling_weights(prompt_ids, sw_dev)
        w_a = batch["ans_weights"].to(device) if "ans_weights" in batch else make_pooling_weights(ans_ids, sw_dev)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            V_prompt_raw = encoder(prompt_ids, w_p).float()
            V_ans_raw = encoder(ans_ids, w_a).float()
        V_prompt, _ = canonicalize_cell_basis(V_prompt_raw)
        V_ans, _ = canonicalize_cell_basis(V_ans_raw)
        sep_exp = sep_c.to(device).view(1, 1, NUM_AXES, AXIS_DIM).expand(B, 1, NUM_AXES, AXIS_DIM)
        V_0 = torch.cat([sep_exp, V_ans], dim=1)
        is_content = n_real_ans > 0
        if not bool(is_content.any()):
            continue
        p_valid = n_real_prompt > 0
        delta = float(getattr(raw_model, "axis_shift_delta", 0.0))
        noise_eps = torch.randn(tuple(V_0.shape), generator=gen).to(device)

        for t_val in t_levels:
            t_mat = torch.full((B, V_0.shape[1]), float(t_val), device=device, dtype=torch.float32)
            t_mat[:, 0] = 0.0
            V_t = add_axis_shifted_noise(V_0, t_mat, noise_eps, delta=delta, sigma_noise=SIGMA_NOISE)
            V_t[:, 0] = sep_exp[:, 0]
            outs = []
            for cond in (True, False):
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    vh, _, _ = raw_model(
                        V_t=V_t.to(in_dtype),
                        t_mat=t_mat,
                        V_prompt=V_prompt.to(in_dtype),
                        prompt_valid_mask=p_valid,
                        prompt_attn_mask=p_valid if cond else torch.zeros_like(p_valid),
                        m_prompt=torch.ones(B, device=device) if cond else torch.zeros(B, device=device),
                        radar_sigma=None,
                        return_sink_weights=False,
                    )
                outs.append(sim_gr(vh.float()[:, 1:], V_0[:, 1:])[is_content])
            sim_c[t_val].append(float(outs[0].mean().item()))
            acc[t_val].append(float((outs[0] - outs[1]).mean().item()))

    if was_training:
        raw_model.train()
    res: Dict[str, float] = {}
    for t_val in t_levels:
        tag = f"{int(round(t_val * 100)):02d}"
        res[f"val/cfg_dsim_t{tag}"] = float(np.mean(acc[t_val])) if acc[t_val] else 0.0
        res[f"val/sim_cond_t{tag}"] = float(np.mean(sim_c[t_val])) if sim_c[t_val] else 0.0
    return res


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="BEBLaDII Phase 3 Alt: Grassmannian 2D Attention (R^128) + Full SA + 2x GrassCA + 3-slot DCA"
    )
    parser.add_argument("--smoke-test", "--smoke_test", dest="smoke_test", action="store_true", help="Быстрый smoke-test на 2 шага")
    parser.add_argument("--cpu-fast", "--cpu_fast", dest="cpu_fast", action="store_true", help="Пресет быстрого тестирования на CPU (без тяжелых прогонов 131k-словаря на каждом шаге)")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"], help="Устройство исполнения")
    parser.add_argument("--amp-dtype", "--amp_dtype", dest="amp_dtype", type=str, default="auto", choices=["auto", "fp16", "bf16", "fp32"])
    parser.add_argument("--cpu-bf16", "--cpu_bf16", dest="cpu_bf16", action="store_true", help="Включить bfloat16 autocast на CPU")
    parser.add_argument(
        "--sys1-quant", "--sys1_quant", dest="sys1_quant", type=str, default="auto",
        choices=["auto", "fp32", "half", "fp16", "bf16", "emb_int8", "int8"],
        help="Режим квантизации замороженной Системы 1 (Encoder+Decoder): auto (по ускорителю и --sys1-mode), fp32, half, emb_int8, int8",
    )
    parser.add_argument(
        "--sys1-mode", "--sys1_mode", dest="sys1_mode", type=str, default="train",
        choices=["train", "inference"],
        help="Режим работы Системы 1 для --sys1-quant=auto: train (безопасный backward CE + emb_int8) или inference (полный int8)",
    )
    parser.add_argument("--num-threads", "--num_threads", dest="num_threads", type=int, default=0, help="Ограничить число CPU-потоков PyTorch (0 = по умолчанию)")

    # Архитектура и матричные оптимизации
    parser.add_argument("--arch-preset", "--arch_preset", dest="arch_preset", type=str, default="standard", choices=list(ARCH_PRESETS.keys()))
    parser.add_argument("--arch-version", "--arch_version", dest="arch_version", type=str, default="v2", choices=["v1", "v2"])
    parser.add_argument("--axis-shift-delta", "--axis_shift_delta", dest="axis_shift_delta", type=float, default=None, help="SD3-shift по осям (по умолчанию 0.35 в v2, 0.0 в v1)")
    parser.add_argument("--adaln-bottleneck-r", "--adaln_bottleneck_r", dest="adaln_bottleneck_r", type=int, default=64)
    parser.add_argument("--output-head-phm-rank", "--output_head_phm_rank", dest="output_head_phm_rank", type=int, default=8)
    parser.add_argument("--spec-diag-weight", "--spec_diag_weight", dest="spec_diag_weight", type=float, default=0.05)
    parser.add_argument("--orth-offdiag-weight", "--orth_offdiag_weight", dest="orth_offdiag_weight", type=float, default=0.05)
    parser.add_argument("--anchor-weight", "--anchor_weight", dest="anchor_weight", type=float, default=0.15)
    parser.add_argument("--basis-high-t-mode", "--basis_high_t_mode", dest="basis_high_t_mode", type=str, default="sign_only", choices=["none", "decay", "sign_only"])
    parser.add_argument("--adamw-grad-clip", "--adamw_grad_clip", dest="adamw_grad_clip", type=float, default=1.0)
    parser.add_argument("--sphere-grad-clip", "--sphere_grad_clip", dest="sphere_grad_clip", type=float, default=10.0)
    parser.add_argument("--orthmuon-c-base", "--orthmuon_c_base", dest="orthmuon_c_base", type=float, default=2.26)
    parser.add_argument("--gpu-dynamic-crop", "--gpu_dynamic_crop", dest="gpu_dynamic_crop", action="store_true", default=False)
    parser.add_argument("--gpu-dynamic-crop-full-prob", "--gpu_dynamic_crop_full_prob", dest="gpu_dynamic_crop_full_prob", type=float, default=0.25)
    parser.add_argument(
        "--matrix-mode", "--matrix_mode", dest="matrix_mode", type=str, default="safe",
        choices=["dense", "safe", "ultra"],
        help="Режим матричных оптимизаций: dense (базовые FullSA/GrassFull), safe (PHM Q/KV/O + GrassAlign + L*X*R, плотный FFN), ultra (PHM также в FFN)",
    )
    parser.add_argument("--phm-rank", "--phm_rank", dest="phm_rank", type=int, default=4)
    parser.add_argument("--phm-alpha", "--phm_alpha", dest="phm_alpha", type=float, default=0.25)
    parser.add_argument(
        "--init-mode", "--init_mode", dest="init_mode", type=str, default="all_5",
        choices=["none", "compat", "all_geo", "all_5", "idea4_wiener_head", "idea5_kmeans_ffn"],
        help="Геометрическая/data-driven инициализация весов при старте с нуля",
    )
    parser.add_argument("--wiener-damp", "--wiener_damp", dest="wiener_damp", type=float, default=0.7, help="Демпфирование Винеровского фильтра beta_k в OutputHead")
    parser.add_argument("--init-samples", "--init_samples", dest="init_samples", type=int, default=128, help="Число примеров для data-driven инициализации (Wiener + K-Means)")
    parser.add_argument("--init-seed", "--init_seed", dest="init_seed", type=int, default=1000)
    parser.add_argument("--full-ffn-dim", "--full_ffn_dim", dest="full_ffn_dim", type=int, default=None)
    parser.add_argument("--grass-ffn-dim", "--grass_ffn_dim", dest="grass_ffn_dim", type=int, default=None)
    parser.add_argument("--num-sub-heads", "--num_sub_heads", dest="num_sub_heads", type=int, default=None)
    parser.add_argument("--local-radius", "--local_radius", dest="local_radius", type=int, default=None)

    # Данные и кэширование латентов
    parser.add_argument("--data-path", "--data_path", dest="data_path", type=str, default="auto")
    parser.add_argument("--val-data-path", "--val_data_path", dest="val_data_path", type=str, default="auto")
    parser.add_argument("--max-train-rows", "--max_train_rows", dest="max_train_rows", type=int, default=0, help="Ограничить число строк train (0 = все)")
    parser.add_argument("--cache-latents", "--cache_latents", dest="cache_latents", type=int, default=0, help="Предкодировать N примеров энкодером в RAM/файл для ускорения на CPU")
    parser.add_argument("--cache-file", "--cache_file", dest="cache_file", type=str, default="", help="Путь к .pt кэшу латентов")

    # Гиперпараметры обучения
    parser.add_argument("--batch-size", "--batch_size", dest="batch_size", type=int, default=16)
    parser.add_argument("--grad-accum-steps", "--grad_accum_steps", dest="grad_accum_steps", type=int, default=4)
    parser.add_argument("--max-steps", "--max_steps", dest="max_steps", type=int, default=50000)
    parser.add_argument("--muon-lr", "--muon_lr", dest="muon_lr", type=float, default=1e-3)
    parser.add_argument("--adamw-lr", "--adamw_lr", dest="adamw_lr", type=float, default=3e-4)
    parser.add_argument("--scale-1d-lr", "--scale_1d_lr", dest="scale_1d_lr", type=float, default=1.2e-3)
    parser.add_argument("--dca-lr", "--dca_lr", dest="dca_lr", type=float, default=1.5e-3, help="Повышенный LR для слотов DCA (dca_q, dca_kv, final_dca)")
    parser.add_argument(
        "--noise-schedule", "--noise_schedule", dest="noise_schedule", type=str, default="high_noise",
        choices=["high_noise", "balanced", "structured", "any_order", "gan_split"],
        help="Распределение сэмплирования шума t: high_noise, balanced, structured, any_order или gan_split (t<=0.92 под 1-step GAN).",
    )
    parser.add_argument(
        "--cell-t-jitter", "--cell_t_jitter", dest="cell_t_jitter", type=float, default=0.55,
        help="Logit-normal разброс поячеечного t_i в [0, t+delta] при t < 1.0 (0 = отключить).",
    )
    parser.add_argument(
        "--cell-t-crystal-prob", "--cell_t_crystal_prob", dest="cell_t_crystal_prob", type=float, default=0.04,
        help="Базовая вероятность ранней кристаллизации отдельной ячейки в t_i~0 при t < 1.0 (умножается на 1-t).",
    )
    parser.add_argument(
        "--concept-swap-prob", "--concept_swap_prob", dest="concept_swap_prob", type=float, default=0.25,
        help="Вероятность Uniform-State (Concept-Swap) corruption на пример (0.0 = выкл).",
    )
    parser.add_argument(
        "--concept-swap-min-frac", "--concept_swap_min_frac", dest="concept_swap_min_frac", type=float, default=0.05,
        help="Минимальная доля подменяемых ячеек ответа при Concept-Swap corruption.",
    )
    parser.add_argument(
        "--concept-swap-max-frac", "--concept_swap_max_frac", dest="concept_swap_max_frac", type=float, default=0.25,
        help="Максимальная доля подменяемых ячеек ответа при Concept-Swap corruption.",
    )
    parser.add_argument(
        "--concept-swap-t-min", "--concept_swap_t_min", dest="concept_swap_t_min", type=float, default=0.35,
        help="Нижняя граница t_mat для подменённых ячеек Concept-Swap.",
    )
    parser.add_argument(
        "--concept-swap-t-max", "--concept_swap_t_max", dest="concept_swap_t_max", type=float, default=0.85,
        help="Верхняя граница t_mat для подменённых ячеек Concept-Swap.",
    )
    parser.add_argument(
        "--ao-eb-gamma", "--ao_eb_gamma", dest="ao_eb_gamma", type=float, default=0.50,
        help="Бюджет ошибки gamma для Entropy-Bound (eb_accept_mask) в Any-Order ConfAnchor.",
    )
    parser.add_argument(
        "--ao-eb-max-gap", "--ao_eb_max_gap", dest="ao_eb_max_gap", type=float, default=0.35,
        help="Максимальный разрыв неуверенности от лидера волны (max_gap) в eb_accept_mask.",
    )
    parser.add_argument(
        "--ao-eb-metric", "--ao_eb_metric", dest="ao_eb_metric", type=str, default="ent",
        choices=["ent", "radar"],
        help="Метрика неуверенности для eb_accept_mask в Any-Order: ent (энтропия декодера) или radar (radar_sigma).",
    )
    parser.add_argument(
        "--ao-max-waves", "--ao_max_waves", dest="ao_max_waves", type=int, default=8,
        help="Максимальное число волн Any-Order EB (обеспечивает плавное закрытие холста через min_k).",
    )
    parser.add_argument("--lr-warmup-steps", "--lr_warmup_steps", dest="lr_warmup_steps", type=int, default=500)
    parser.add_argument(
        "--lr-schedule", "--lr_schedule", dest="lr_schedule", type=str, default="cosine",
        choices=["cosine", "constant"],
        help="Расписание LR: cosine (warmup + cosine decay) или constant (warmup + постоянное плато WSD).",
    )
    parser.add_argument("--ema-decay", "--ema_decay", dest="ema_decay", type=float, default=0.999)
    parser.add_argument("--no-ema", "--no_ema", dest="no_ema", action="store_true")

    # Опции скорости и лоссов
    parser.add_argument("--no-radar", "--no_radar", dest="no_radar", action="store_true", help="Отключить NoiseRadarHead на train-шаге (ускоряет CPU, s7=0)")
    parser.add_argument("--no-eval-decoder", "--no_eval_decoder", dest="no_eval_decoder", action="store_true", help="Пропустить декодер на валидации (только латентные метрики)")
    parser.add_argument("--no-gen-check", "--no_gen_check", dest="no_gen_check", action="store_true", help="Отключить сэмплинг генерации во время eval")
    parser.add_argument("--elastic-drop-prob", "--elastic_drop_prob", dest="elastic_drop_prob", type=float, default=0.0)
    parser.add_argument("--rollout-prob", "--rollout_prob", dest="rollout_prob", type=float, default=0.35)
    parser.add_argument("--rollout-start-step", "--rollout_start_step", dest="rollout_start_step", type=int, default=1000)
    parser.add_argument(
        "--rollout-mode", "--rollout_mode", dest="rollout_mode", type=str, default="multistep_ode",
        choices=["twostep_radar", "multistep_ode"],
        help="Режим rollout-обучения: multistep_ode (прогрев 1..K без градиента + 1..M шагов с градиентом) или twostep_radar (legacy).",
    )
    parser.add_argument("--rollout-warmup-max", "--rollout_warmup_max", dest="rollout_warmup_max", type=int, default=5)
    parser.add_argument("--rollout-train-steps-max", "--rollout_train_steps_max", dest="rollout_train_steps_max", type=int, default=4)
    parser.add_argument("--rollout-t-start-min", "--rollout_t_start_min", dest="rollout_t_start_min", type=float, default=0.60)
    parser.add_argument("--rollout-t-start-max", "--rollout_t_start_max", dest="rollout_t_start_max", type=float, default=0.95)
    parser.add_argument("--rollout-pure-noise-prob", "--rollout_pure_noise_prob", dest="rollout_pure_noise_prob", type=float, default=0.25)
    parser.add_argument("--ce-weight", "--ce_weight", dest="ce_weight", type=float, default=0.05)
    parser.add_argument("--ce-warmup-steps", "--ce_warmup_steps", dest="ce_warmup_steps", type=int, default=300)
    parser.add_argument("--ce-max-tokens", "--ce_max_tokens", dest="ce_max_tokens", type=int, default=512)
    parser.add_argument("--ce-t-max", "--ce_t_max", dest="ce_t_max", type=float, default=0.70)
    parser.add_argument("--ce-t-power", "--ce_t_power", dest="ce_t_power", type=float, default=1.5)
    parser.add_argument(
        "--ce-t-norm-mode", "--ce_t_norm_mode", dest="ce_t_norm_mode", type=str, default="w_sw",
        choices=["w_sw", "w_tok"],
        help="Знаменатель CE-лосса: w_sw (честное затухание w_t->0 при t->ce_t_max) или w_tok (legacy).",
    )
    parser.add_argument("--ce-on-rollout", "--ce_on_rollout", dest="ce_on_rollout", action="store_true", help="Включать токенный CE-лосс также на шагах Rollout")
    parser.add_argument("--ce-stopword-weight", "--ce_stopword_weight", dest="ce_stopword_weight", type=float, default=0.25)
    parser.add_argument(
        "--no-fast-vocab", "--no_fast_vocab", dest="no_fast_vocab", action="store_true",
        help="Отключить TPU/GPU-оптимизацию словаря (откат к базовому FP32 радару и полному 131K CE)",
    )
    parser.add_argument(
        "--ce-mode", "--ce_mode", dest="ce_mode", type=str, default="exact_chunked",
        choices=["exact_chunked", "sampled"],
        help="Режим CE-лосса в FastVocabOptimizer: exact_chunked (1-проходный точный online CE, по умолчанию) или sampled (SVD-пул).",
    )
    parser.add_argument("--ce-vocab-chunk-size", "--ce_vocab_chunk_size", dest="ce_vocab_chunk_size", type=int, default=16384)
    parser.add_argument("--ce-pool-hard", "--ce_pool_hard", dest="ce_pool_hard", type=int, default=1536)
    parser.add_argument("--ce-pool-rand", "--ce_pool_rand", dest="ce_pool_rand", type=int, default=2048)
    parser.add_argument("--ce-batch-fraction", "--ce_batch_fraction", dest="ce_batch_fraction", type=float, default=0.5)
    parser.add_argument(
        "--ce-batch-select", "--ce_batch_select", dest="ce_batch_select", type=str, default="random",
        choices=["random", "max_active"],
        help="Отбор B_ce примеров для CE: random (несмещённо, по умолчанию) или max_active (legacy, перекос к длинным ответам).",
    )
    parser.add_argument(
        "--cfg-dsim-batches", "--cfg_dsim_batches", dest="cfg_dsim_batches", type=int, default=4,
        help="Число val-батчей для метрики CFG-ΔSim (SimGr(cond)-SimGr(uncond)) при eval; 0 = выкл.",
    )
    parser.add_argument("--vocab-svd-rank", "--vocab_svd_rank", dest="vocab_svd_rank", type=int, default=64)

    # Латентный / Projected R3GAN-критик на полном шуме (t=1.0 -> 0)
    parser.add_argument("--gan-disc-type", "--gan_disc_type", dest="gan_disc_type", type=str, default="projected_token", choices=["projected_token", "latent_patch"])
    parser.add_argument("--gan-prob", "--gan_prob", dest="gan_prob", type=float, default=0.0)
    parser.add_argument("--gan-disc-prob", "--gan_disc_prob", dest="gan_disc_prob", type=float, default=1.0)
    parser.add_argument("--gan-start-step", "--gan_start_step", dest="gan_start_step", type=int, default=0)
    parser.add_argument("--gan-disc-warmup", "--gan_disc_warmup", dest="gan_disc_warmup", type=int, default=200)
    parser.add_argument("--gan-g-weight", "--gan_g_weight", dest="gan_g_weight", type=float, default=0.15)
    parser.add_argument("--gan-geo-weight", "--gan_geo_weight", dest="gan_geo_weight", type=float, default=0.05)
    parser.add_argument("--gan-batch-size", "--gan_batch_size", dest="gan_batch_size", type=int, default=4)
    parser.add_argument("--gan-ode-steps", "--gan_ode_steps", dest="gan_ode_steps", type=str, default="4,6")
    parser.add_argument("--gan-disc-lr", "--gan_disc_lr", dest="gan_disc_lr", type=float, default=2e-4)
    parser.add_argument("--gan-r1-gamma", "--gan_r1_gamma", dest="gan_r1_gamma", type=float, default=2.0)
    parser.add_argument("--gan-r1-interval", "--gan_r1_interval", dest="gan_r1_interval", type=int, default=8)
    parser.add_argument("--gan-input-noise", "--gan_input_noise", dest="gan_input_noise", type=float, default=0.05)
    parser.add_argument("--gan-adaptive-d", "--gan_adaptive_d", dest="gan_adaptive_d", type=int, default=1)
    parser.add_argument("--gan-d-target-low", "--gan_d_target_low", dest="gan_d_target_low", type=float, default=0.65)
    parser.add_argument("--gan-d-target-high", "--gan_d_target_high", dest="gan_d_target_high", type=float, default=0.80)
    parser.add_argument("--gan-d-gate-high", "--gan_d_gate_high", dest="gan_d_gate_high", type=float, default=0.88)
    parser.add_argument("--gan-d-min-lr-mult", "--gan_d_min_lr_mult", dest="gan_d_min_lr_mult", type=float, default=0.05)
    parser.add_argument("--gan-grad-balance", "--gan_grad_balance", dest="gan_grad_balance", type=float, default=0.20)
    parser.add_argument("--gan-t-start-min", "--gan_t_start_min", dest="gan_t_start_min", type=float, default=0.70)
    parser.add_argument("--gan-t-start-max", "--gan_t_start_max", dest="gan_t_start_max", type=float, default=1.00)
    parser.add_argument("--gan-t-curriculum-steps", "--gan_t_curriculum_steps", dest="gan_t_curriculum_steps", type=int, default=2000)
    parser.add_argument("--gan-cfg-scales", "--gan_cfg_scales", dest="gan_cfg_scales", type=str, default="1.0,2.0")
    parser.add_argument("--gan-metric-gate", "--gan_metric_gate", dest="gan_metric_gate", type=int, default=1)
    parser.add_argument("--gan-gate-wrong", "--gan_gate_wrong", dest="gan_gate_wrong", type=float, default=0.72)
    parser.add_argument("--gan-gate-mix", "--gan_gate_mix", dest="gan_gate_mix", type=float, default=0.75)
    parser.add_argument("--gan-gate-shuf", "--gan_gate_shuf", dest="gan_gate_shuf", type=float, default=0.72)
    parser.add_argument("--gan-gate-rep", "--gan_gate_rep", dest="gan_gate_rep", type=float, default=0.80)
    parser.add_argument("--gan-gate-streak", "--gan_gate_streak", dest="gan_gate_streak", type=int, default=15)
    parser.add_argument("--gan-gate-ramp", "--gan_gate_ramp", dest="gan_gate_ramp", type=int, default=100)
    parser.add_argument("--gan-ms-weight", "--gan_ms_weight", dest="gan_ms_weight", type=float, default=0.15)
    parser.add_argument("--gan-ms-target", "--gan_ms_target", dest="gan_ms_target", type=float, default=0.35)
    parser.add_argument("--gan-freeze-high", "--gan_freeze_high", dest="gan_freeze_high", type=float, default=0.85)
    parser.add_argument("--gan-unfreeze-low", "--gan_unfreeze_low", dest="gan_unfreeze_low", type=float, default=0.70)
    parser.add_argument("--gan-max-pause-steps", "--gan_max_pause_steps", dest="gan_max_pause_steps", type=int, default=150)
    parser.add_argument("--gan-radar-weight", "--gan_radar_weight", dest="gan_radar_weight", type=float, default=0.05)
    parser.add_argument("--gan-radar-target", "--gan_radar_target", dest="gan_radar_target", type=float, default=0.05)
    parser.add_argument("--gan-loss-type", "--gan_loss_type", dest="gan_loss_type", type=str, default="rp_hinge", choices=["rp_softplus", "rp_hinge"])
    parser.add_argument("--gan-hinge-margin", "--gan_hinge_margin", dest="gan_hinge_margin", type=float, default=2.0)
    parser.add_argument("--gan-twostep-prob", "--gan_twostep_prob", dest="gan_twostep_prob", type=float, default=0.40)
    parser.add_argument("--gan-twostep-t-min", "--gan_twostep_t_min", dest="gan_twostep_t_min", type=float, default=0.50)
    parser.add_argument("--gan-twostep-t-max", "--gan_twostep_t_max", dest="gan_twostep_t_max", type=float, default=0.85)
    parser.add_argument(
        "--gan-reset-disc", "--gan_reset_disc", dest="gan_reset_disc", action="store_true",
        help="При resume сбросить веса критика, его оптимизатор, AdaptiveDiscController и CriticReadinessGate, сохранив генератор.",
    )
    parser.add_argument("--gan-latent-dim", "--gan_latent_dim", dest="gan_latent_dim", type=int, default=384)
    parser.add_argument("--gan-latent-heads", "--gan_latent_heads", dest="gan_latent_heads", type=int, default=6)
    parser.add_argument("--gan-latent-ff", "--gan_latent_ff", dest="gan_latent_ff", type=int, default=1024)
    parser.add_argument("--gan-latent-layers", "--gan_latent_layers", dest="gan_latent_layers", type=int, default=6)
    parser.add_argument("--gan-latent-prompt-layers", "--gan_latent_prompt_layers", dest="gan_latent_prompt_layers", type=int, default=2)

    # Логирование, чекпоинты, multi-GPU
    parser.add_argument("--log-every", "--log_every", dest="log_every", type=int, default=20)
    parser.add_argument("--eval-every", "--eval_every", dest="eval_every", type=int, default=500)
    parser.add_argument("--eval-batches", "--eval_batches", dest="eval_batches", type=int, default=16)
    parser.add_argument("--gen-steps", "--gen_steps", dest="gen_steps", type=int, default=20)
    parser.add_argument("--save-every", "--save_every", dest="save_every", type=int, default=500)
    parser.add_argument("--max-session-minutes", "--max_session_minutes", dest="max_session_minutes", type=float, default=0.0)
    parser.add_argument("--resume-ckpt", "--resume_ckpt", dest="resume_ckpt", type=str, default="auto")
    parser.add_argument(
        "--init-from-ema", "--init_from_ema", dest="init_from_ema", action="store_true",
        help="При resume загрузить ema_state_dict прямо в ONLINE и EMA, сбросив состояния оптимизаторов и дискриминатора.",
    )
    parser.add_argument("--checkpoint-dir", "--checkpoint_dir", dest="checkpoint_dir", type=str, default="")
    parser.add_argument("--output-dir", "--output_dir", dest="output_dir", type=str, default="")
    parser.add_argument("--gcs-dir", "--gcs_dir", dest="gcs_dir", type=str, default="")
    parser.add_argument("--no-gcs", "--no_gcs", dest="no_gcs", action="store_true")
    parser.add_argument("--wandb", type=str, default="auto", choices=["auto", "online", "disabled"])
    parser.add_argument("--wandb-name", "--wandb_name", dest="wandb_name", type=str, default="")
    parser.add_argument("--use-dataparallel", "--use_dataparallel", dest="use_dataparallel", action="store_true", default=True)
    parser.add_argument("--no-dataparallel", "--no_dataparallel", dest="no_dataparallel", action="store_true")
    parser.add_argument("--config-json", "--config_json", dest="config_json", type=str, default="")
    args, _ = parser.parse_known_args()
    return args


def main(args: Optional[argparse.Namespace] = None) -> None:
    if args is None:
        args = parse_args()

    cfg_json = getattr(args, "config_json", "")
    if cfg_json and os.path.exists(cfg_json):
        with open(cfg_json, "r", encoding="utf-8") as _f:
            _cfg_data = json.load(_f)
        for _k, _v in _cfg_data.items():
            if hasattr(args, _k):
                setattr(args, _k, _v)

    if args.num_threads > 0:
        torch.set_num_threads(args.num_threads)

    is_ddp = ("RANK" in os.environ) and ("WORLD_SIZE" in os.environ) and torch.cuda.is_available()
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1")) if is_ddp else 1
    rank = int(os.environ.get("RANK", "0")) if is_ddp else 0
    is_main_process = rank == 0

    if is_ddp:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", timeout=datetime.timedelta(minutes=30))

    # Применяем пресет быстрого CPU-тестирования (не перезаписывая явные значения, если это smoke-test)
    if args.cpu_fast and not args.smoke_test:
        args.device = "cpu"
        if args.batch_size == 16:
            args.batch_size = 4
        if args.grad_accum_steps == 4:
            args.grad_accum_steps = 2
        args.no_radar = True
        args.ce_weight = 0.0
        args.rollout_prob = 0.0
        if args.cache_latents == 0:
            args.cache_latents = 256
        if args.log_every == 20:
            args.log_every = 5
        if args.eval_every == 500:
            args.eval_every = 50
        if args.eval_batches == 16:
            args.eval_batches = 2
        if args.gen_steps == 20:
            args.gen_steps = 8
        if args.save_every == 500:
            args.save_every = 100
        args.wandb = "disabled"
        args.no_gcs = True

    env = AltEnvironmentConfig.detect(
        override_device=args.device,
        local_rank=local_rank,
        override_output_dir=args.output_dir,
        override_checkpoint_dir=args.checkpoint_dir,
        cpu_bf16=args.cpu_bf16,
        amp_dtype_str=args.amp_dtype,
    )
    if args.gcs_dir:
        env.gcs_checkpoints_dir = args.gcs_dir
    sync_gcs_flag = ((env.is_kaggle or env.is_colab) and not args.no_gcs) or (not args.no_gcs and args.gcs_dir != "")

    if args.smoke_test:
        if is_main_process:
            print("=== РЕЖИМ SMOKE TEST (PHASE 3 ALT) АКТИВИРОВАН ===", flush=True)
        args.max_steps = 2
        args.batch_size = 2
        args.grad_accum_steps = 1
        args.log_every = 1
        args.eval_every = 2
        args.eval_batches = 1
        args.save_every = 2
        args.lr_warmup_steps = 1
        args.gen_steps = 2
        args.init_samples = min(args.init_samples, 8)
        args.wandb = "disabled"
        args.resume_ckpt = ""
        sync_gcs_flag = False

    if is_main_process and sync_gcs_flag:
        verify_gcs_write_access(env.gcs_checkpoints_dir)

    use_wandb = False
    wandb_mode = args.wandb if args.wandb != "auto" else env.wandb_mode
    if is_main_process and wandb_mode == "online":
        api_key = os.environ.get("WANDB_API_KEY", "").strip()
        if api_key:
            try:
                import wandb
                wandb.login(key=api_key)
                run_name = (
                    args.wandb_name.strip()
                    if getattr(args, "wandb_name", "").strip()
                    else f"phase3-alt-{args.arch_preset}-{args.matrix_mode}-{args.init_mode}-{env.device.type}-{int(time.time())}"
                )
                wandb.init(
                    project="BEBLaDII-Phase3-Alt-PlanC",
                    name=run_name,
                    config=vars(args),
                )
                use_wandb = True
            except Exception as e:
                print(f"[WandB Warning] {e}", flush=True)

    # 1. Замороженная Система 1 (read-only) и опорные концепты
    tokenizer = get_tokenizer()
    sys1_amp = env.amp_dtype if env.use_amp else None
    encoder = get_encoder(
        weights_path=env.encoder_weights_path,
        device=env.device,
        eval_mode=True,
        quant_mode=args.sys1_quant,
        mode=args.sys1_mode,
        amp_dtype=sys1_amp,
    )
    decoder = get_decoder(
        weights_path=env.decoder_weights_path,
        encoder=encoder,
        device=env.device,
        eval_mode=True,
        quant_mode=args.sys1_quant,
        mode=args.sys1_mode,
        amp_dtype=sys1_amp,
    )
    for p in list(encoder.parameters()) + list(decoder.parameters()):
        p.requires_grad_(False)
    if is_main_process:
        q_pol = getattr(decoder, "quant_policy", None)
        enc_mb = estimate_model_memory_mb(encoder)
        dec_mb = estimate_model_memory_mb(decoder)
        if q_pol is not None:
            print(
                f"[System1 Quant] mode={q_pol.mode} | dev={q_pol.device_type} | quant={q_pol.quant_mode} "
                f"(enc={q_pol.encoder_preset}, dec={q_pol.decoder_preset}, layer={q_pol.layer_dtype}, "
                f"radar={q_pol.radar_dtype}, onednn={q_pol.use_cpu_onednn_int8}) | "
                f"mem: enc={enc_mb:.1f} MB, dec={dec_mb:.1f} MB | {q_pol.reason}",
                flush=True,
            )

    fast_vocab: Optional[FastVocabOptimizer] = None
    if not args.no_fast_vocab:
        fv_t0 = time.time()
        q_pol = getattr(decoder, "quant_policy", None)
        fv_dtype = q_pol.radar_dtype if q_pol is not None else (env.amp_dtype if env.use_amp else torch.float32)
        fast_vocab = FastVocabOptimizer.from_decoder(
            decoder=decoder,
            gemm_dtype=fv_dtype,
            ce_mode=args.ce_mode,
            ce_vocab_chunk_size=args.ce_vocab_chunk_size,
            svd_rank=args.vocab_svd_rank,
            ce_pool_hard=args.ce_pool_hard,
            ce_pool_rand=args.ce_pool_rand,
            ce_batch_fraction=args.ce_batch_fraction,
            attach=True,
            ce_batch_select=args.ce_batch_select,
        )
        if is_main_process:
            ce_desc = (
                f"chunk={fast_vocab.ce_vocab_chunk_size}"
                if fast_vocab.ce_mode == "exact_chunked"
                else f"svd_rank={fast_vocab.svd_rank}, pool={args.ce_max_tokens}+{fast_vocab.ce_pool_hard}+{fast_vocab.ce_pool_rand}"
            )
            print(
                f"[FastVocab] Подключён за {time.time() - fv_t0:.2f}s "
                f"(vocab={'int8' if fast_vocab.is_int8_vocab else 'float'}, radar_dtype={fv_dtype}, "
                f"ce_mode={fast_vocab.ce_mode}[{ce_desc}], "
                f"ce_batch_frac={fast_vocab.ce_batch_fraction:.2f}, ce_batch_select={fast_vocab.ce_batch_select})",
                flush=True,
            )

    sep_concept = torch.load(env.sep_concept_path, map_location="cpu", weights_only=False)
    void_concept = torch.load(env.void_concept_path, map_location="cpu", weights_only=False)
    if os.path.exists(env.stopwords_path):
        sw_obj = torch.load(env.stopwords_path, map_location="cpu", weights_only=False)
        stopword_mask = (sw_obj["mask"] if isinstance(sw_obj, dict) else sw_obj).bool()
    else:
        stopword_mask = torch.zeros(131072, dtype=torch.bool)

    # 2. Датасеты (Phase 6 parquet по умолчанию) — готовим до умной инициализации
    train_path = args.data_path if args.data_path != "auto" else env.train_data_path
    val_path = args.val_data_path if args.val_data_path != "auto" else env.val_data_path
    max_rows = 32 if args.smoke_test else (args.max_train_rows if args.max_train_rows > 0 else None)
    if args.cache_latents > 0 and max_rows is None:
        max_rows = args.cache_latents

    raw_train_dataset = PromptAnswerDataset(
        parquet_path=train_path,
        tokenizer=tokenizer,
        stopword_mask=stopword_mask,
        max_rows=max_rows,
        is_validation=False,
        elastic_drop_prob=args.elastic_drop_prob,
    )

    if args.cache_latents > 0:
        cache_file = args.cache_file or os.path.join(
            env.output_dir, f"latent_cache_{args.cache_latents}.pt"
        )
        train_dataset: Dataset = build_or_load_latent_cache(
            raw_dataset=raw_train_dataset,
            encoder=encoder,
            stopword_mask=stopword_mask,
            device=env.device,
            use_amp=env.use_amp,
            amp_dtype=env.amp_dtype,
            num_samples=args.cache_latents,
            cache_path=cache_file,
        )
    else:
        train_dataset = raw_train_dataset

    # 3. Создание гибридного Грассманианового ядра диффузии (с матричными оптимизациями)
    from matrix_layers import build_matrix_alt_core
    from init_strategies import apply_init_strategy, verify_init_invariants

    matrix_variant_map = {
        "dense": "ref_dense",
        "safe": "all_matrix_safe",
        "ultra": "all_matrix_ultra",
    }
    model = build_matrix_alt_core(
        void_ref=void_concept,
        variant=matrix_variant_map[args.matrix_mode],
        preset=args.arch_preset,
        phm_rank=args.phm_rank,
        cross_alpha=args.phm_alpha,
        full_ffn_dim=args.full_ffn_dim,
        grass_ffn_dim=args.grass_ffn_dim,
        num_sub_heads=args.num_sub_heads,
        local_radius=args.local_radius,
        arch_version=args.arch_version,
        axis_shift_delta=args.axis_shift_delta,
        adaln_bottleneck_r=args.adaln_bottleneck_r,
        output_head_phm_rank=args.output_head_phm_rank,
    ).to(env.device)

    resume_path = None
    has_resume_ckpt = False
    if is_main_process:
        if args.resume_ckpt and args.resume_ckpt.lower() != "none":
            if args.resume_ckpt == "auto":
                resume_path = find_latest_alt_checkpoint(
                    env.checkpoint_dir, env.gcs_checkpoints_dir if sync_gcs_flag else None
                )
            else:
                req = str(args.resume_ckpt).strip()
                if os.path.exists(req):
                    resume_path = req
                elif sync_gcs_flag and (req.startswith("gs://") or env.gcs_checkpoints_dir):
                    gcs_uri = req if req.startswith("gs://") else (env.gcs_checkpoints_dir.rstrip("/") + "/" + os.path.basename(req))
                    os.makedirs(env.checkpoint_dir, exist_ok=True)
                    dest = os.path.join(env.checkpoint_dir, os.path.basename(gcs_uri))
                    if not os.path.exists(dest):
                        print(f"[GCS Resume] Скачивание указанного чекпоинта: {gcs_uri} -> {dest}", flush=True)
                        dl = subprocess.run(_gcs_cmd("cp", gcs_uri, dest), capture_output=True, text=True)
                        if dl.returncode != 0:
                            print(f"[GCS Resume Warning] Не удалось скачать {gcs_uri}: {dl.stderr.strip()}", flush=True)
                    if os.path.exists(dest):
                        resume_path = dest
                else:
                    resume_path = req
        has_resume_ckpt = bool(resume_path and os.path.exists(resume_path))
    if is_ddp:
        resume_info = [resume_path, has_resume_ckpt]
        dist.broadcast_object_list(resume_info, src=0)
        resume_path, has_resume_ckpt = resume_info[0], bool(resume_info[1])

    # При старте с нуля применяем геометрическую/data-driven инициализацию ДО создания EMA
    if (not has_resume_ckpt) and args.init_mode != "none":
        if is_main_process:
            t_init0 = time.time()
            init_items = None
            if args.init_mode in ("compat", "all_5", "idea4_wiener_head", "idea5_kmeans_ffn"):
                if isinstance(train_dataset, PrecomputedLatentDataset):
                    init_items = train_dataset.items[: args.init_samples]
                else:
                    init_cache = build_or_load_latent_cache(
                        raw_dataset=raw_train_dataset,
                        encoder=encoder,
                        stopword_mask=stopword_mask,
                        device=env.device,
                        use_amp=env.use_amp,
                        amp_dtype=env.amp_dtype,
                        num_samples=min(args.init_samples, len(raw_train_dataset)),
                        cache_path=None,
                    )
                    init_items = init_cache.items

            init_info = apply_init_strategy(
                model=model,
                strategy_name=args.init_mode,
                void_ref=void_concept,
                sep_concept=sep_concept,
                train_items=init_items,
                wiener_damp=args.wiener_damp,
                base_seed=args.init_seed,
            )
            inv = verify_init_invariants(model, sep_concept=sep_concept, device=env.device)
            print(
                f"[Init] mode={args.init_mode} (damp={args.wiener_damp}) применена за {time.time() - t_init0:.2f}s | "
                f"sph_err={inv['max_sph_err']:.2e} | cfg_leak={inv['cfg_leak_diff']:.2e} | info={init_info}",
                flush=True,
            )
        if is_ddp:
            for p in model.parameters():
                dist.broadcast(p.data, src=0)
            for b in model.buffers():
                dist.broadcast(b.data, src=0)

    ema = EMAModel(model, decay=args.ema_decay, device=env.device, warmup=True) if not args.no_ema else None
    opt_muon, opt_adamw = create_alt_optimizers(
        model,
        muon_lr=args.muon_lr,
        adamw_lr=args.adamw_lr,
        scale_1d_lr=args.scale_1d_lr,
        dca_lr=float(getattr(args, "dca_lr", 1.5e-3)),
        orthmuon_sphere_scale=True,
        orthmuon_c_base=float(getattr(args, "orthmuon_c_base", 2.26)),
    )

    scaler = (
        torch.amp.GradScaler("cuda", init_scale=16384.0, growth_interval=1000)
        if env.use_grad_scaler
        else None
    )

    disc: Optional[nn.Module] = None
    opt_disc: Optional[torch.optim.Optimizer] = None
    disc_ctrl: Optional[AdaptiveDiscController] = None
    critic_gate: Optional[CriticReadinessGate] = None
    if float(getattr(args, "gan_prob", 0.0)) > 0.0:
        disc_type = str(getattr(args, "gan_disc_type", "projected_token"))
        if disc_type == "projected_token":
            disc = ProjectedTokenDiscriminator(
                input_noise_std=float(getattr(args, "gan_input_noise", 0.05)),
            ).to(env.device)
        else:
            disc = LatentPatchDiscriminator(
                d_model=int(getattr(args, "gan_latent_dim", 384)),
                n_heads=int(getattr(args, "gan_latent_heads", 6)),
                d_ff=int(getattr(args, "gan_latent_ff", 1024)),
                num_layers=int(getattr(args, "gan_latent_layers", 6)),
                prompt_layers=int(getattr(args, "gan_latent_prompt_layers", 2)),
                input_noise_std=float(getattr(args, "gan_input_noise", 0.05)),
            ).to(env.device)
        opt_disc = torch.optim.AdamW(
            disc.parameters(),
            lr=float(getattr(args, "gan_disc_lr", 2e-4)),
            betas=(0.0, 0.99),
            weight_decay=0.0,
        )
        disc_ctrl = AdaptiveDiscController(
            enabled=bool(int(getattr(args, "gan_adaptive_d", 1))),
            target_low=float(getattr(args, "gan_d_target_low", 0.65)),
            target_high=float(getattr(args, "gan_d_target_high", 0.80)),
            gate_high=float(getattr(args, "gan_d_gate_high", 0.88)),
            min_lr_mult=float(getattr(args, "gan_d_min_lr_mult", 0.05)),
            min_fake_weight=0.10,
            freeze_high=float(getattr(args, "gan_freeze_high", 0.85)),
            unfreeze_low=float(getattr(args, "gan_unfreeze_low", 0.70)),
            max_pause_g_steps=int(getattr(args, "gan_max_pause_steps", 150)),
        )
        critic_gate = CriticReadinessGate(
            enabled=bool(int(getattr(args, "gan_metric_gate", 1))) and (disc_type == "latent_patch"),
            thr_wrong=float(getattr(args, "gan_gate_wrong", 0.72)),
            thr_mix=float(getattr(args, "gan_gate_mix", 0.75)),
            thr_shuf=float(getattr(args, "gan_gate_shuf", 0.72)),
            thr_rep=float(getattr(args, "gan_gate_rep", 0.80)),
            streak_required=int(getattr(args, "gan_gate_streak", 15)),
            ramp_steps=int(getattr(args, "gan_gate_ramp", 100)),
        )
        if is_ddp:
            for p in disc.parameters():
                dist.broadcast(p.data, src=0)
            for b in disc.buffers():
                dist.broadcast(b.data, src=0)

    start_step = 0
    if has_resume_ckpt and resume_path is not None:
        start_step = load_alt_checkpoint(
            resume_path, model, opt_muon, opt_adamw, env.device, ema=ema, scaler=scaler,
            disc=disc, opt_disc=opt_disc, disc_ctrl=disc_ctrl, critic_gate=critic_gate,
            init_from_ema=bool(getattr(args, "init_from_ema", False)),
            reset_disc=bool(getattr(args, "gan_reset_disc", False)),
        )

    sampler = (
        DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True)
        if is_ddp
        else None
    )
    use_bucket = (
        getattr(args, "gpu_dynamic_crop", False)
        and (not is_ddp)
        and env.device.type != "xla"
        and len(train_dataset) >= args.batch_size
    )
    if use_bucket:
        if isinstance(train_dataset, PrecomputedLatentDataset):
            ds_lengths = [int(it["i_last"].item()) for it in train_dataset.items]
        else:
            ds_lengths = [len(a) for _, a in getattr(train_dataset, "pairs", [])]
        if len(ds_lengths) == len(train_dataset):
            bucket_sampler = LengthBucketBatchSampler(
                ds_lengths, batch_size=args.batch_size, drop_last=True
            )
            train_loader = DataLoader(
                train_dataset,
                batch_sampler=bucket_sampler,
                num_workers=env.num_workers,
                pin_memory=env.pin_memory,
            )
            sampler = bucket_sampler  # type: ignore[assignment]
        else:
            use_bucket = False
    if not use_bucket:
        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=(sampler is None),
            sampler=sampler,
            num_workers=env.num_workers,
            pin_memory=env.pin_memory,
            drop_last=(len(train_dataset) >= args.batch_size),
        )

    val_loader = None
    if is_main_process and val_path and os.path.exists(val_path):
        val_dataset = PromptAnswerDataset(
            parquet_path=val_path,
            tokenizer=tokenizer,
            stopword_mask=stopword_mask,
            max_rows=16 if args.smoke_test else max(256, int(args.eval_batches) * min(args.batch_size, 8)),
            is_validation=True,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=min(args.batch_size, 8),
            shuffle=False,
            num_workers=env.num_workers,
            pin_memory=env.pin_memory,
        )

    # 4. Multi-GPU (DDP основной режим, DataParallel fallback)
    if is_ddp:
        # В DDP каждый процесс прогревает cuSOLVER только на своём GPU
        _eye = torch.eye(8, device=env.device, dtype=torch.float32)
        _ = torch.linalg.eigh(_eye)
    elif env.device.type == "cuda" and torch.cuda.device_count() > 1:
        warmup_linalg_backends()

    wrapped_model: nn.Module = model
    wrapped_disc: Optional[nn.Module] = disc
    if is_ddp:
        wrapped_model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)
        # disc намеренно НЕ оборачиваем в DDP: на одном шаге D вызывается 3–5 раз
        # с условными ветками (mix/shuf) и create_graph=True (R1/R2), что вызывает
        # deadlock в DDP reducer. Вместо этого градиенты disc синхронизируются
        # единым детерминированным dist.all_reduce(AVG) после backward().
        wrapped_disc = disc
    elif (
        env.device.type == "cuda"
        and torch.cuda.device_count() > 1
        and args.use_dataparallel
        and not args.no_dataparallel
    ):
        if is_main_process:
            print(f"[DataParallel] Обнаружено {torch.cuda.device_count()} GPU! Включение DataParallel...", flush=True)
        wrapped_model = nn.DataParallel(model)

    try:
        run_alt_training_loop(
            model=wrapped_model,
            encoder=encoder,
            decoder=decoder,
            tokenizer=tokenizer,
            dataloader=train_loader,
            val_dataloader=val_loader,
            sampler=sampler,
            env=env,
            stopword_mask=stopword_mask,
            sep_concept=sep_concept,
            void_concept=void_concept,
            opt_muon=opt_muon,
            opt_adamw=opt_adamw,
            ema=ema,
            args=args,
            start_step=start_step,
            is_main_process=is_main_process,
            world_size=world_size,
            sync_gcs_flag=sync_gcs_flag,
            use_wandb=use_wandb,
            fast_vocab=fast_vocab,
            scaler=scaler,
            disc=wrapped_disc,
            opt_disc=opt_disc,
            disc_ctrl=disc_ctrl,
            critic_gate=critic_gate,
        )
    finally:
        if is_ddp and dist.is_initialized():
            dist.destroy_process_group()


# %% 9. Конфигурация запуска (Kaggle / Notebook)
TRAINING_CONFIG: Dict[str, Any] = {
    "smoke_test": False,
    "device": "auto",
    "sys1_quant": "auto",
    "sys1_mode": "train",
    "use_ddp": True,
    "use_dataparallel": True,
    "arch_preset": "standard",
    "arch_version": "v2",
    "axis_shift_delta": 0.35,
    "adaln_bottleneck_r": 64,
    "output_head_phm_rank": 8,
    "spec_diag_weight": 0.05,
    "orth_offdiag_weight": 0.05,
    "anchor_weight": 0.15,
    "basis_high_t_mode": "sign_only",
    "adamw_grad_clip": 1.0,
    "sphere_grad_clip": 10.0,
    "orthmuon_c_base": 2.26,
    "gpu_dynamic_crop": True,
    "gpu_dynamic_crop_full_prob": 0.25,
    "matrix_mode": "safe",
    "phm_rank": 4,
    "phm_alpha": 0.25,
    "init_mode": "all_5",
    "wiener_damp": 0.7,
    "init_samples": 128,
    "data_path": "auto",
    "val_data_path": "auto",
    "batch_size": 16,
    "grad_accum_steps": 4,
    "max_steps": 20000,
    "muon_lr": 1e-3,
    "adamw_lr": 3e-4,
    "scale_1d_lr": 1.2e-3,
    "dca_lr": 1.5e-3,
    "noise_schedule": "high_noise",
    "cell_t_jitter": 0.55,
    "cell_t_crystal_prob": 0.04,
    "lr_warmup_steps": 500,
    "ema_decay": 0.999,
    "log_every": 20,
    "eval_every": 200,
    "eval_batches": 16,
    "cfg_dsim_batches": 4,
    "gen_steps": 20,
    "save_every": 500,
    "max_session_minutes": 0.0,
    "resume_ckpt": "auto",
    "gcs_dir": "gs://bebladii-weigths-us/planC/Phase3_Alt_Diffusion/v2_safe_all5/checkpoints/",
    "no_gcs": False,
    "wandb": "auto",
    "wandb_name": "",
    "elastic_drop_prob": 0.0,
    "rollout_prob": 0.35,
    "rollout_start_step": 1000,
    "rollout_mode": "multistep_ode",
    "rollout_warmup_max": 5,
    "rollout_train_steps_max": 4,
    "rollout_t_start_min": 0.60,
    "rollout_t_start_max": 0.95,
    "rollout_pure_noise_prob": 0.25,
    "ce_weight": 0.05,
    "ce_warmup_steps": 300,
    "ce_max_tokens": 512,
    "ce_t_max": 0.70,
    "ce_t_power": 1.5,
    "ce_t_norm_mode": "w_sw",
    "ce_stopword_weight": 0.25,
    "ce_mode": "exact_chunked",
    "ce_vocab_chunk_size": 16384,
    "ce_batch_fraction": 0.5,
    "ce_batch_select": "random",
    "gan_disc_type": "projected_token",
    "gan_prob": 0.0,
    "gan_disc_prob": 1.0,
    "gan_start_step": 0,
    "gan_disc_warmup": 200,
    "gan_g_weight": 0.15,
    "gan_geo_weight": 0.05,
    "gan_batch_size": 4,
    "gan_ode_steps": "4,6",
    "gan_disc_lr": 2e-4,
    "gan_r1_gamma": 2.0,
    "gan_r1_interval": 8,
    "gan_input_noise": 0.05,
    "gan_adaptive_d": 1,
    "gan_d_target_low": 0.65,
    "gan_d_target_high": 0.80,
    "gan_d_gate_high": 0.88,
    "gan_d_min_lr_mult": 0.05,
    "gan_grad_balance": 0.20,
    "gan_t_start_min": 0.70,
    "gan_t_start_max": 1.00,
    "gan_t_curriculum_steps": 2000,
    "gan_cfg_scales": "1.0,2.0",
    "gan_metric_gate": 1,
    "gan_gate_wrong": 0.72,
    "gan_gate_mix": 0.75,
    "gan_gate_shuf": 0.72,
    "gan_gate_rep": 0.80,
    "gan_gate_streak": 15,
    "gan_gate_ramp": 100,
    "gan_ms_weight": 0.15,
    "gan_ms_target": 0.35,
    "gan_freeze_high": 0.85,
    "gan_unfreeze_low": 0.70,
    "gan_max_pause_steps": 150,
    "gan_radar_weight": 0.05,
    "gan_radar_target": 0.05,
    "gan_loss_type": "rp_hinge",
    "gan_hinge_margin": 2.0,
    "gan_twostep_prob": 0.40,
    "gan_twostep_t_min": 0.50,
    "gan_twostep_t_max": 0.85,
    "concept_swap_prob": 0.25,
    "concept_swap_min_frac": 0.05,
    "concept_swap_max_frac": 0.25,
    "concept_swap_t_min": 0.35,
    "concept_swap_t_max": 0.85,
    "ao_eb_gamma": 0.50,
    "ao_eb_max_gap": 0.35,
    "ao_eb_metric": "ent",
    "ao_max_waves": 8,
    "gan_reset_disc": False,
    "gan_latent_dim": 384,
    "gan_latent_heads": 6,
    "gan_latent_ff": 1024,
    "gan_latent_layers": 6,
    "gan_latent_prompt_layers": 2,
}

if __name__ == "__main__":
    cli_args = parse_args()
    is_notebook = any("ipykernel" in m for m in sys.modules)
    if is_notebook:
        n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
        use_ddp_auto = (
            bool(TRAINING_CONFIG.get("use_ddp", True))
            and str(TRAINING_CONFIG.get("device", "auto")) != "cpu"
            and n_gpus > 1
            and ("RANK" not in os.environ)
        )
        script_path = ALT_DIR / "train_phase3_alt.py"
        if use_ddp_auto and script_path.exists():
            ddp_cfg = dict(TRAINING_CONFIG)
            orig_ga = int(ddp_cfg.get("grad_accum_steps", 4))
            ddp_cfg["grad_accum_steps"] = max(1, orig_ga // n_gpus)
            eff_b = int(ddp_cfg.get("batch_size", 16)) * ddp_cfg["grad_accum_steps"] * n_gpus
            cfg_dir = "/kaggle/working" if os.path.exists("/kaggle/working") else str(ALT_DIR)
            cfg_path = os.path.join(cfg_dir, "ddp_runtime_config.json")
            with open(cfg_path, "w", encoding="utf-8") as _f:
                json.dump(ddp_cfg, _f, indent=2, ensure_ascii=False)
            print(
                f"[DDP Launcher] Обнаружено {n_gpus} GPU! Запуск torchrun (DDP) вместо DataParallel | "
                f"grad_accum: {orig_ga} -> {ddp_cfg['grad_accum_steps']} (eff_batch={eff_b})",
                flush=True,
            )
            proc_env = os.environ.copy()
            proc_env["PYTHONUNBUFFERED"] = "1"
            proc_env.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")
            cmd = [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                f"--nproc_per_node={n_gpus}",
                str(script_path),
                "--config-json",
                cfg_path,
            ]
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                env=proc_env,
            )
            assert proc.stdout is not None
            for _line in proc.stdout:
                print(_line, end="", flush=True)
            ret = proc.wait()
            if ret != 0:
                raise RuntimeError(f"DDP-процесс (torchrun) завершился с кодом {ret}")
        else:
            for k, v in TRAINING_CONFIG.items():
                if hasattr(cli_args, k):
                    setattr(cli_args, k, v)
            main(cli_args)
    else:
        main(cli_args)
