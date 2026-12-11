"""
Phase 1 Alt: Warm-Start JEPA / Platonic Alignment для System 1 (GrassmannianEncoder + GrassmannianDecoder Phase 2).

Ключевые особенности:
  1. Warm-start без изменения архитектуры:
     - GrassmannianEncoder из storage/components/encoder/weights.pt (Phase 1 step_19500)
     - GrassmannianDecoder из storage/components/decoder/weights.pt (Phase 2 step_25000, 4 слоя + NoiseRadarHead + tied head)
  2. Один новый семантический лосс строго на семантическое ядро 0:96:
     - Relational Platonic Alignment к замороженному мультиязычному учителю с онлайн-центрированием (EMA mu_teacher),
       чтобы гарантированно исключить конус.
  3. Сохранение всех страховок Фазы 1 и Фазы 2:
     - Фаза 1: kl_loss, rank_floor, prior_off, prior_diag, uniformity
     - Фаза 2: corrupt_latent_cells (jitter/gaussian/mix/crystal + O(8) rotations), Режим Б (15% случайных токенов при noise=0)
     - Изоляция градиента NoiseRadarHead через V_tilde.detach()
     - Опциональный якорь L_anchor к исходному V_init (для минимизации дрейфа при warm-start Phase 3)
  4. Встроенный мониторинг: acc/words_clean, acc/words_regime_b, radar/mae, JEPA 1A/1B/1C + drift.
"""

import argparse
import copy
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from storage.components.decoder import get_decoder
from storage.components.encoder import get_encoder
from storage.components.plan_c_layers import SphereLinear, clamp_to_unit_ball
from storage.components.tokenizer import get_tokenizer
from scripts.eval_jepa_platonic_alignment import (
    EN_SYNONYMS,
    PARAPHRASE_TRIPLETS,
    RU_EN_PAIRS,
    RU_SYNONYMS,
    collect_corpus_texts,
    encode_texts as eval_encode_texts,
    retrieval_metrics,
    spectral_diagnostics,
)


TEACHER_PRESETS: Dict[str, Tuple[str, str]] = {
    "paraphrase-MiniLM": ("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", ""),
    "LaBSE-en-ru": ("cointegrated/LaBSE-en-ru", ""),
    "e5-small": ("intfloat/multilingual-e5-small", "query: "),
}


# ---------------------------------------------------------------------------
# Замороженный учитель с онлайн-центрированием (без конуса!)
# ---------------------------------------------------------------------------

class CenteredTeacherEmbedder:
    """Обёртка над HF-эмбеддером с EMA-центрированием для удаления глобального конуса."""

    def __init__(
        self,
        teacher_name: str,
        device: torch.device,
        ema_decay: float = 0.99,
        local_files_only: bool = False,
    ):
        if teacher_name in TEACHER_PRESETS:
            hf_id, prefix = TEACHER_PRESETS[teacher_name]
        else:
            hf_id, prefix = teacher_name, ""

        self.hf_id = hf_id
        self.prefix = prefix
        self.device = device
        self.ema_decay = ema_decay

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(hf_id, local_files_only=True)
            self.model = AutoModel.from_pretrained(hf_id, local_files_only=True).to(device).eval()
        except Exception:
            if local_files_only:
                raise
            self.tokenizer = AutoTokenizer.from_pretrained(hf_id)
            self.model = AutoModel.from_pretrained(hf_id).to(device).eval()

        for p in self.model.parameters():
            p.requires_grad_(False)

        self.mu_ema: Optional[torch.Tensor] = None

    @torch.no_grad()
    def encode(self, texts: List[str], update_ema: bool = True, max_length: int = 128) -> torch.Tensor:
        """Возвращает центрированные и L2-нормированные эмбеддинги (N, D) на self.device."""
        prefixed = [self.prefix + t for t in texts] if self.prefix else texts
        enc = self.tokenizer(
            prefixed,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(self.device)
        outputs = self.model(**enc)
        hidden = outputs.last_hidden_state.float()
        mask = enc["attention_mask"].unsqueeze(-1).float()
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        raw = F.normalize(pooled, p=2, dim=-1)

        batch_mean = raw.mean(dim=0, keepdim=True)
        if self.mu_ema is None:
            self.mu_ema = batch_mean.clone()
        elif update_ema:
            self.mu_ema = self.ema_decay * self.mu_ema + (1.0 - self.ema_decay) * batch_mean

        centered = F.normalize(raw - self.mu_ema, p=2, dim=-1)
        return centered


# ---------------------------------------------------------------------------
# Датасет (совместимый с parquet Фазы 1/2 + встроенный фоллбэк для локального smoke)
# ---------------------------------------------------------------------------

class Phase1AltDataset(Dataset):
    """
    Возвращает:
      - input_ids: (4*N,)
      - targets: (4*N,) (с -100 для пустых VOID-клеток)
      - weights: (4*N,)
      - content_cell_mask: (N,)
      - is_regime_b: bool
      - raw_text: str (реальный текст окна для подачи в учителя; для Regime B — "")
    """

    def __init__(
        self,
        parquet_paths: List[str],
        tokenizer: Any,
        num_cells: int = 32,
        chunk_size: int = 4,
        vocab_size: int = 131072,
        pad_token_id: int = 10,
        regime_b_ratio: float = 0.15,
        is_validation: bool = False,
    ):
        self.tokenizer = tokenizer
        self.num_cells = num_cells
        self.chunk_size = chunk_size
        self.seq_len = num_cells * chunk_size
        self.vocab_size = vocab_size
        self.pad_token_id = pad_token_id
        self.regime_b_ratio = 0.0 if is_validation else regime_b_ratio
        self.is_validation = is_validation

        self.texts: List[str] = []
        for path in parquet_paths:
            if not path or not os.path.exists(path):
                continue
            try:
                import pandas as pd

                df = pd.read_parquet(path, columns=["text"])
                if "text" in df.columns:
                    vals = [str(x).strip() for x in df["text"].dropna().tolist() if len(str(x).strip()) >= 20]
                    self.texts.extend(vals)
                    print(f"[Dataset] Loaded {len(vals)} texts from {os.path.basename(path)}", flush=True)
            except Exception as e:
                print(f"[Dataset Warning] Failed to read {path}: {e}", flush=True)

        if not self.texts:
            # Встроенный фоллбэк-корпус (реальные RU/EN тексты проекта + перефразы) для локального smoke-теста
            self.texts = collect_corpus_texts()
            print(f"[Dataset] Fallback local corpus loaded: {len(self.texts)} texts", flush=True)

    def __len__(self) -> int:
        return max(len(self.texts), 200)

    def _sample_regime_b(self) -> Dict[str, Any]:
        """Режим Б: случайные несвязные токены из всего словаря (контроль декодируемости без контекста)."""
        input_ids = torch.randint(min(1000, self.vocab_size - 1), self.vocab_size, (self.seq_len,), dtype=torch.long)
        weights = torch.full((self.seq_len,), 1.0 / self.chunk_size, dtype=torch.float32)
        return {
            "input_ids": input_ids,
            "targets": input_ids.clone(),
            "weights": weights,
            "content_cell_mask": torch.ones(self.num_cells, dtype=torch.bool),
            "is_regime_b": True,
            "raw_text": "",
        }

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        if random.random() < self.regime_b_ratio:
            return self._sample_regime_b()

        text = self.texts[idx % len(self.texts)]
        token_ids = self.tokenizer.encode(text, add_special_tokens=False)
        if not token_ids:
            token_ids = [self.pad_token_id]

        if not self.is_validation and len(token_ids) > self.seq_len:
            max_off = len(token_ids) - self.seq_len
            off = random.randint(0, max_off)
            token_ids = token_ids[off : off + self.seq_len]
        else:
            token_ids = token_ids[: self.seq_len]

        n_real = len(token_ids)
        # Декодируем ровно тот срез токенов, который пойдёт в энкодер — учитель увидит идентичный текст
        aligned_text = self.tokenizer.decode(token_ids, skip_special_tokens=True).strip()

        pad_len = self.seq_len - n_real
        ids_padded = token_ids + [self.pad_token_id] * pad_len
        input_ids = torch.tensor(ids_padded, dtype=torch.long)

        # Веса пулинга внутри каждой клетки (4 токена): реальные=1.0, pad=0.001
        raw_w = torch.tensor([1.0] * n_real + [0.001] * pad_len, dtype=torch.float32)
        raw_w_cells = raw_w.view(self.num_cells, self.chunk_size)
        weights = (raw_w_cells / raw_w_cells.sum(dim=-1, keepdim=True).clamp(min=1e-8)).view(-1)

        # Маска непустых клеток и таргеты (полностью пустые VOID-клетки -> -100, частичный pad -> pad_token_id)
        n_active_cells = max(1, math.ceil(n_real / self.chunk_size))
        content_cell_mask = torch.zeros(self.num_cells, dtype=torch.bool)
        content_cell_mask[:n_active_cells] = True

        targets = input_ids.clone()
        if n_active_cells < self.num_cells:
            targets[n_active_cells * self.chunk_size :] = -100

        return {
            "input_ids": input_ids,
            "targets": targets,
            "weights": weights,
            "content_cell_mask": content_cell_mask,
            "is_regime_b": False,
            "raw_text": aligned_text,
        }


def collate_phase1_alt(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "input_ids": torch.stack([b["input_ids"] for b in batch], dim=0),
        "targets": torch.stack([b["targets"] for b in batch], dim=0),
        "weights": torch.stack([b["weights"] for b in batch], dim=0),
        "content_cell_mask": torch.stack([b["content_cell_mask"] for b in batch], dim=0),
        "is_regime_b": torch.tensor([b["is_regime_b"] for b in batch], dtype=torch.bool),
        "raw_texts": [b["raw_text"] for b in batch],
    }


# ---------------------------------------------------------------------------
# Геометрические функции, шум Фазы 2 и лоссы
# ---------------------------------------------------------------------------

def grassmann_cell_similarity(V_a: torch.Tensor, V_b: torch.Tensor) -> torch.Tensor:
    """O(8)-инвариантное сходство матриц плотности Sim_Gr(rho_a, rho_b) in [0, 1]."""
    Va = V_a.float()
    Vb = V_b.float()
    cross = torch.matmul(Va, Vb.transpose(-2, -1))
    num = (cross ** 2).sum(dim=(-2, -1))
    na = (torch.matmul(Va, Va.transpose(-2, -1)) ** 2).sum(dim=(-2, -1)).clamp(min=1e-12)
    nb = (torch.matmul(Vb, Vb.transpose(-2, -1)) ** 2).sum(dim=(-2, -1)).clamp(min=1e-12)
    return (num / torch.sqrt(na * nb)).clamp(0.0, 1.0)


def random_orthogonal_matrices(B: int, N: int, K: int, device: torch.device) -> torch.Tensor:
    A = torch.randn(B, N, K, K, device="cpu", dtype=torch.float32)
    Q, R = torch.linalg.qr(A)
    diag_sign = torch.sign(torch.diagonal(R, dim1=-2, dim2=-1))
    diag_sign = torch.where(diag_sign == 0, torch.ones_like(diag_sign), diag_sign)
    Q = Q * diag_sign.unsqueeze(-2)
    return Q.to(device)


def corrupt_latent_cells_phase2(
    V_0: torch.Tensor,
    is_regime_b: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Механизм шума Фазы 2 для совместного обучения декодера и радара:
      - Для Режима Б (is_regime_b=True): noise=0 (строгий контроль декодируемости редких токенов!).
      - Для Режима А: 35% clean_jitter, 30% gaussian, 20% mix_other, 15% crystal_mask + случайный O(8) поворот.
    """
    B, N, K, D = V_0.shape
    device = V_0.device
    V_f = V_0.float()

    mode_u = torch.rand(B, 1, 1, 1, device=device)
    sigma_cj = torch.rand(B, N, 1, 1, device=device) * 0.012
    sigma_g = 0.010 + torch.rand(B, N, 1, 1, device=device) * 0.045
    alpha_mix = 0.15 + torch.rand(B, N, 1, 1, device=device) * 0.35
    is_crystal = torch.rand(B, N, 1, 1, device=device) < 0.50

    v_cj = clamp_to_unit_ball(V_f + torch.randn_like(V_f) * sigma_cj)
    v_g = clamp_to_unit_ball(V_f + torch.randn_like(V_f) * sigma_g)
    V_other = torch.roll(V_f, shifts=1, dims=0) if B > 1 else torch.roll(V_f, shifts=max(1, N // 3), dims=1)
    v_mix = clamp_to_unit_ball((1.0 - alpha_mix) * V_f + alpha_mix * V_other)
    v_cm = torch.where(is_crystal, V_f, clamp_to_unit_ball(V_f + torch.randn_like(V_f) * sigma_g))

    V_noisy = torch.where(
        mode_u < 0.35,
        v_cj,
        torch.where(mode_u < 0.65, v_g, torch.where(mode_u < 0.85, v_mix, v_cm)),
    )
    # Режим Б остаётся чистым (noise=0)
    V_tilde = torch.where(is_regime_b.view(B, 1, 1, 1), V_f, V_noisy)

    sim_gr = grassmann_cell_similarity(V_tilde.detach(), V_f.detach())
    true_sigma_cell = (1.0 - sim_gr).clamp(0.0, 1.0)

    # Случайный O(8)-поворот (кроме Режима Б, либо для всех — декодер O(8)-инвариантен через canonicalize!)
    R = random_orthogonal_matrices(B, N, K, device=device)
    V_tilde = torch.matmul(R, V_tilde)
    return V_tilde.to(V_0.dtype), true_sigma_cell


def compute_prior_loss(V_cell: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    axes = V_cell.view(-1, 128).float()
    frob_total = (axes ** 2).sum() + 1e-6
    bar_rho = torch.matmul(axes.transpose(0, 1), axes) / frob_total
    triu = torch.triu_indices(128, 128, offset=1, device=V_cell.device)
    off_diag_loss = F.huber_loss(bar_rho[triu[0], triu[1]] * 128.0, torch.zeros_like(triu[0], dtype=torch.float32), delta=0.5)
    diag_loss = F.huber_loss(torch.diagonal(bar_rho, 0) * 128.0, torch.ones(128, device=V_cell.device), delta=1.0)
    return off_diag_loss, diag_loss


def compute_grassmann_uniformity_loss(V_cell: torch.Tensor, t: float = 2.0) -> torch.Tensor:
    cells = V_cell.view(-1, 8, 128).float()
    M = cells.shape[0]
    if M <= 1:
        return torch.tensor(0.0, device=V_cell.device)
    if M > 64:
        idx = torch.randperm(M, device=V_cell.device)[:64]
        cells = cells[idx]
        M = 64
    dot_prods = torch.einsum("mik,njk->mnij", cells, cells)
    frob_sq = (dot_prods ** 2).sum(dim=[-2, -1])
    mask = ~torch.eye(M, dtype=torch.bool, device=V_cell.device)
    off = frob_sq[mask]
    return torch.logsumexp(2.0 * t * off, dim=0) - math.log(off.numel())


def compute_platonic_relational_loss(
    V_cell: torch.Tensor,
    content_cell_mask: torch.Tensor,
    is_regime_b: torch.Tensor,
    teacher_embs: torch.Tensor,
    mse_weight: float = 1.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Relational Platonic Alignment Loss строго на семантическом ядре 0:96:
      L_plat = (1 - Pearson(S_stud, S_teach)) + mse_weight * MSE(S_stud, clamp(S_teach, 0, 1))
    по всем внедиагональным парам Режима А в батче.
    """
    valid_idx = (~is_regime_b).nonzero(as_tuple=True)[0]
    if valid_idx.numel() < 3:
        zero = V_cell.sum() * 0.0
        return zero, {"plat/pearson": 0.0, "plat/mse": 0.0}

    V_sem = V_cell[valid_idx, :, :, :96].float()           # (M, N, 8, 96)
    mask_c = content_cell_mask[valid_idx].float()          # (M, N)
    # Усреднённый оператор плотности окна: rho_m = sum_c m_c V_c^T V_c / sum_c m_c
    rho = torch.einsum("mn,mnki,mnkj->mij", mask_c, V_sem, V_sem)
    rho = rho / mask_c.sum(dim=1, keepdim=True).unsqueeze(-1).clamp(min=1.0)
    flat_rho = F.normalize(rho.reshape(valid_idx.numel(), -1), p=2, dim=-1)

    S_stud = flat_rho @ flat_rho.T                         # (M, M) in [0, 1]
    E_t = teacher_embs[valid_idx].float()                  # (M, D) L2-normed, centered
    S_teach = (E_t @ E_t.T).detach()                       # (M, M) in [-1, 1]

    M = valid_idx.numel()
    triu = torch.triu_indices(M, M, offset=1, device=V_cell.device)
    s_s = S_stud[triu[0], triu[1]]
    s_t = S_teach[triu[0], triu[1]]

    # 1. Pearson correlation loss (инвариантен к сдвигу и масштабу -> ноль конуса!)
    s_s_c = s_s - s_s.mean()
    s_t_c = s_t - s_t.mean()
    pearson = (s_s_c * s_t_c).sum() / torch.sqrt((s_s_c ** 2).sum().clamp(min=1e-8) * (s_t_c ** 2).sum().clamp(min=1e-8))
    loss_pearson = 1.0 - pearson

    # 2. MSE на неотрицательную часть (формирует физический зазор Sim_Gr в [0, 1])
    loss_mse = F.mse_loss(s_s, s_t.clamp(min=0.0, max=1.0))

    total = loss_pearson + mse_weight * loss_mse
    return total, {"plat/pearson": float(pearson.item()), "plat/mse": float(loss_mse.item())}


# ---------------------------------------------------------------------------
# Валидация (JEPA 1A/1B/1C + точность декодера + дрейф от V_init)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_full_validation(
    encoder: nn.Module,
    decoder: nn.Module,
    ref_encoder: Optional[nn.Module],
    tokenizer: Any,
    val_loader: DataLoader,
    device: torch.device,
    max_val_batches: int = 8,
) -> Dict[str, float]:
    encoder.eval()
    decoder.eval()

    # 1. Точность декодера (чистый и зашумлённый) + радар + дрейф от V_init
    clean_ok, clean_tot = 0.0, 0.0
    noisy_ok, noisy_tot = 0.0, 0.0
    regb_ok, regb_tot = 0.0, 0.0
    radar_mae_sum, radar_cnt = 0.0, 0
    drift_sum, drift_cnt = 0.0, 0

    for bi, batch in enumerate(val_loader):
        if bi >= max_val_batches:
            break
        input_ids = batch["input_ids"].to(device)
        targets = batch["targets"].to(device)
        weights = batch["weights"].to(device)
        is_reg_b = batch["is_regime_b"].to(device)

        V_0, _, _, _ = encoder.encode_and_pool(input_ids, weights=weights, canonicalize=False)

        if ref_encoder is not None:
            V_ref, _, _, _ = ref_encoder.encode_and_pool(input_ids, weights=weights, canonicalize=False)
            drift_sum += grassmann_cell_similarity(V_0, V_ref).mean().item()
            drift_cnt += 1

        # Чистый декод
        logits_clean = decoder(V_0, return_radar=False)
        preds_clean = logits_clean.argmax(dim=-1)
        valid_mask = (targets != -100) & (targets != encoder.pad_token_id)
        clean_ok += ((preds_clean == targets) & valid_mask).sum().item()
        clean_tot += valid_mask.sum().item()

        # Зашумлённый декод + радар
        V_tilde, true_sigma = corrupt_latent_cells_phase2(V_0, torch.zeros_like(is_reg_b))
        logits_noisy, radar = decoder(V_tilde, return_radar=True)
        preds_noisy = logits_noisy.argmax(dim=-1)
        noisy_ok += ((preds_noisy == targets) & valid_mask).sum().item()
        noisy_tot += valid_mask.sum().item()
        if "sigma_cell_hat" in radar:
            radar_mae_sum += (radar["sigma_cell_hat"].float() - true_sigma.float()).abs().mean().item()
            radar_cnt += 1

    # Явный тест Режима Б (2 батча случайных токенов при noise=0)
    for _ in range(2):
        rb_ids = torch.randint(1000, encoder.vocab_size, (4, 32 * 4), device=device)
        rb_w = torch.full((4, 32 * 4), 0.25, device=device)
        V_rb, _, _, _ = encoder.encode_and_pool(rb_ids, weights=rb_w, canonicalize=False)
        preds_rb = decoder(V_rb, return_radar=False).argmax(dim=-1)
        regb_ok += (preds_rb == rb_ids).sum().item()
        regb_tot += rb_ids.numel()

    # 2. JEPA / Good-Views бенчмарк (1A-RU, 1A-EN, 1B, 1C)
    enc_ru_a = eval_encode_texts([p[0] for p in RU_SYNONYMS], encoder, tokenizer, device)
    enc_ru_b = eval_encode_texts([p[1] for p in RU_SYNONYMS], encoder, tokenizer, device)
    m_1a_ru = retrieval_metrics(enc_ru_a["flat_sem"], enc_ru_b["flat_sem"])

    enc_en_a = eval_encode_texts([p[0] for p in EN_SYNONYMS], encoder, tokenizer, device)
    enc_en_b = eval_encode_texts([p[1] for p in EN_SYNONYMS], encoder, tokenizer, device)
    m_1a_en = retrieval_metrics(enc_en_a["flat_sem"], enc_en_b["flat_sem"])

    anc = eval_encode_texts([t[0] for t in PARAPHRASE_TRIPLETS], encoder, tokenizer, device)
    pos = eval_encode_texts([t[1] for t in PARAPHRASE_TRIPLETS], encoder, tokenizer, device)
    hng = eval_encode_texts([t[2] for t in PARAPHRASE_TRIPLETS], encoder, tokenizer, device)
    m_1b = retrieval_metrics(anc["flat_sem"], pos["flat_sem"])
    sim_pos = (anc["flat_sem"] * pos["flat_sem"]).sum(dim=-1)
    sim_hng = (anc["flat_sem"] * hng["flat_sem"]).sum(dim=-1)
    win_1b = (sim_pos > sim_hng).float().mean().item()

    c_ru = eval_encode_texts([p[0] for p in RU_EN_PAIRS], encoder, tokenizer, device)
    c_en = eval_encode_texts([p[1] for p in RU_EN_PAIRS], encoder, tokenizer, device)
    m_1c = retrieval_metrics(c_ru["flat_sem"], c_en["flat_sem"])

    # Короткий спектральный срез на 1B+1C
    spec_cells = torch.cat([anc["cells_all"], pos["cells_all"], c_ru["cells_all"], c_en["cells_all"]], dim=0)
    spec = spectral_diagnostics(spec_cells)

    encoder.train()
    decoder.train()

    return {
        "val/acc_clean": clean_ok / max(clean_tot, 1.0),
        "val/acc_noisy": noisy_ok / max(noisy_tot, 1.0),
        "val/acc_regime_b": regb_ok / max(regb_tot, 1.0),
        "val/radar_mae": radar_mae_sum / max(radar_cnt, 1),
        "val/drift_sim_gr": drift_sum / max(drift_cnt, 1) if drift_cnt > 0 else 1.0,
        "jepa/1A_RU_R1": m_1a_ru["R@1"],
        "jepa/1A_EN_R1": m_1a_en["R@1"],
        "jepa/1B_R1": m_1b["R@1"],
        "jepa/1B_Win": win_1b,
        "jepa/1C_RUEN_R1": m_1c["R@1"],
        "spec/rk_eff": spec["rk_eff_mean"],
        "spec/eff_dim_96": spec["eff_dim_96"],
        "spec/rand_sim": spec["mean_rand_cell_sim"],
    }


# ---------------------------------------------------------------------------
# Главный цикл обучения
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Phase 1 Alt: Warm-Start JEPA Alignment for System 1 + Decoder Phase 2")
    p.add_argument("--teacher", type=str, default="paraphrase-MiniLM", help="paraphrase-MiniLM | LaBSE-en-ru | e5-small | hf_id")
    p.add_argument("--train_parquet", type=str, nargs="*", default=[], help="Пути к train.parquet")
    p.add_argument("--val_parquet", type=str, nargs="*", default=[], help="Пути к val.parquet")
    p.add_argument("--output_dir", type=str, default=str(Path(__file__).resolve().parent / "output"))
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--num_cells", type=int, default=32)
    p.add_argument("--lr_enc", type=float, default=1e-4)
    p.add_argument("--lr_dec", type=float, default=1e-4)
    p.add_argument("--platonic_weight", type=float, default=2.0, help="Вес Relational Platonic Loss на 0:96")
    p.add_argument("--platonic_mse_weight", type=float, default=1.0, help="Вес MSE-компоненты внутри Platonic Loss")
    p.add_argument("--anchor_weight", type=float, default=0.0, help="Опциональный якорь 1 - Sim_Gr(V, V_init)")
    p.add_argument("--regime_b_ratio", type=float, default=0.15)
    p.add_argument("--eval_interval", type=int, default=250)
    p.add_argument("--log_interval", type=int, default=25)
    p.add_argument("--save_interval", type=int, default=1000)
    p.add_argument("--smoke", action="store_true", help="Быстрый локальный smoke-тест (5 шагов, batch=6, cells=8)")
    return p.parse_args()


def main():
    args = parse_args()
    if args.smoke:
        args.steps = 5
        args.batch_size = 6
        args.num_cells = 8
        args.eval_interval = 5
        args.log_interval = 1
        args.save_interval = 5

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Phase 1 Alt (Warm-Start JEPA Alignment) | device={device} | teacher={args.teacher} ===", flush=True)

    # 1. Токенизатор + Warm-Start Энкодер (Phase 1) и Декодер (Phase 2, tied head)
    tokenizer = get_tokenizer()
    encoder = get_encoder(device=device, eval_mode=False, quant_mode="fp32")
    decoder = get_decoder(encoder=encoder, device=device, eval_mode=False, quant_mode="fp32")

    # Эталонная замороженная копия исходного энкодера для замера дрейфа (и anchor_loss)
    ref_encoder: Optional[nn.Module] = None
    if args.anchor_weight > 0.0 or args.eval_interval > 0:
        ref_encoder = copy.deepcopy(encoder).eval()
        for p in ref_encoder.parameters():
            p.requires_grad_(False)

    # 2. Замороженный центрированный учитель
    teacher = CenteredTeacherEmbedder(args.teacher, device=device)

    # 3. Датасеты
    train_ds = Phase1AltDataset(
        args.train_parquet, tokenizer, num_cells=args.num_cells, regime_b_ratio=args.regime_b_ratio, is_validation=False
    )
    val_ds = Phase1AltDataset(
        args.val_parquet if args.val_parquet else args.train_parquet,
        tokenizer,
        num_cells=args.num_cells,
        regime_b_ratio=0.0,
        is_validation=True,
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, collate_fn=collate_phase1_alt)
    val_loader = DataLoader(val_ds, batch_size=min(args.batch_size, 8), shuffle=False, collate_fn=collate_phase1_alt)

    # 4. Оптимизатор (раздельные LR для энкодера и декодера; tied embeddings входят в encoder.parameters())
    enc_params = [p for p in encoder.parameters() if p.requires_grad]
    enc_ids = {id(p) for p in enc_params}
    dec_params = [p for p in decoder.parameters() if p.requires_grad and id(p) not in enc_ids]
    optimizer = torch.optim.AdamW(
        [
            {"params": enc_params, "lr": args.lr_enc, "weight_decay": 0.01},
            {"params": dec_params, "lr": args.lr_dec, "weight_decay": 0.01},
        ],
        betas=(0.9, 0.95),
    )

    # 5. Стартовая валидация (Step 0 — базовая точка "ДО")
    m0 = run_full_validation(encoder, decoder, ref_encoder, tokenizer, val_loader, device, max_val_batches=2 if args.smoke else 6)
    print(
        f"[Step 0 BASELINE] clean={m0['val/acc_clean']*100:.1f}% regB={m0['val/acc_regime_b']*100:.1f}% "
        f"noisy={m0['val/acc_noisy']*100:.1f}% radar_mae={m0['val/radar_mae']:.3f} | "
        f"1A-RU={m0['jepa/1A_RU_R1']*100:.1f}% 1A-EN={m0['jepa/1A_EN_R1']*100:.1f}% "
        f"1B={m0['jepa/1B_R1']*100:.1f}% (Win={m0['jepa/1B_Win']*100:.1f}%) 1C={m0['jepa/1C_RUEN_R1']*100:.1f}% | "
        f"eff_d={m0['spec/eff_dim_96']:.1f} rand={m0['spec/rand_sim']:.3f}",
        flush=True,
    )

    # 6. Цикл обучения
    data_iter = iter(train_loader)
    t0 = time.time()
    for step in range(1, args.steps + 1):
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            batch = next(data_iter)

        input_ids = batch["input_ids"].to(device)
        targets = batch["targets"].to(device)
        weights = batch["weights"].to(device)
        content_mask = batch["content_cell_mask"].to(device)
        is_reg_b = batch["is_regime_b"].to(device)
        raw_texts = batch["raw_texts"]

        # Эмбеддинги учителя (заморожены, онлайн-центрирование)
        teacher_embs = teacher.encode(
            [t if t else "placeholder" for t in raw_texts],
            update_ema=True,
        )

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            # 1) Энкодер
            V_0, kl_loss, rank_loss, _ = encoder.encode_and_pool(input_ids, weights=weights, canonicalize=False)

            # 2) Геометрия Фазы 1 (анти-коллапс + изотропия)
            prior_off, prior_diag = compute_prior_loss(V_0)
            unif_loss = compute_grassmann_uniformity_loss(V_0)
            loss_geo = 0.015 * kl_loss + 0.05 * rank_loss + 0.5 * prior_off + 0.25 * prior_diag + 0.04 * unif_loss

            # 3) Relational Platonic Alignment Loss строго на 0:96
            loss_plat, plat_info = compute_platonic_relational_loss(
                V_0, content_mask, is_reg_b, teacher_embs, mse_weight=args.platonic_mse_weight
            )

            # 4) Опциональный якорь совместимости с Phase 3
            if args.anchor_weight > 0.0 and ref_encoder is not None:
                with torch.no_grad():
                    V_init, _, _, _ = ref_encoder.encode_and_pool(input_ids, weights=weights, canonicalize=False)
                loss_anchor = (1.0 - grassmann_cell_similarity(V_0, V_init)).mean()
            else:
                loss_anchor = V_0.sum() * 0.0

            # 5) Шум Фазы 2 + Декодер (CE)
            V_tilde, true_sigma_cell = corrupt_latent_cells_phase2(V_0, is_reg_b)
            logits = decoder(V_tilde, return_radar=False)
            loss_ce = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100)

            # 6) Изолированный проход NoiseRadarHead (V_tilde.detach() -> не искажает энкодер!)
            sigma_cell_hat, _, radar_dict = decoder.estimate_noise(V_tilde.detach())
            loss_radar_cell = F.smooth_l1_loss(sigma_cell_hat.float(), true_sigma_cell.float(), beta=0.05)

            total_loss = (
                loss_ce
                + 0.5 * loss_radar_cell
                + loss_geo
                + args.platonic_weight * loss_plat
                + args.anchor_weight * loss_anchor
            )

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(enc_params + dec_params, max_norm=1.0)
        optimizer.step()

        if step % args.log_interval == 0 or step == 1:
            dt = time.time() - t0
            print(
                f"step={step:4d}/{args.steps} | tot={total_loss.item():.3f} ce={loss_ce.item():.3f} "
                f"plat={loss_plat.item():.3f} (r={plat_info['plat/pearson']:+.3f}) "
                f"geo={loss_geo.item():.3f} rad={loss_radar_cell.item():.3f} | {dt:.1f}s",
                flush=True,
            )

        if step % args.eval_interval == 0:
            m = run_full_validation(encoder, decoder, ref_encoder, tokenizer, val_loader, device, max_val_batches=2 if args.smoke else 6)
            print(
                f"[EVAL step={step}] clean={m['val/acc_clean']*100:.1f}% regB={m['val/acc_regime_b']*100:.1f}% "
                f"noisy={m['val/acc_noisy']*100:.1f}% rad_mae={m['val/radar_mae']:.3f} drift={m['val/drift_sim_gr']:.3f} | "
                f"1A-RU={m['jepa/1A_RU_R1']*100:.1f}% 1A-EN={m['jepa/1A_EN_R1']*100:.1f}% "
                f"1B={m['jepa/1B_R1']*100:.1f}% (Win={m['jepa/1B_Win']*100:.1f}%) 1C={m['jepa/1C_RUEN_R1']*100:.1f}% | "
                f"eff_d={m['spec/eff_dim_96']:.1f} rand={m['spec/rand_sim']:.3f}",
                flush=True,
            )

        if step % args.save_interval == 0 and not args.smoke:
            ckpt_path = out_dir / f"phase1_alt_step_{step}.pt"
            torch.save(
                {
                    "step": step,
                    "args": vars(args),
                    "encoder_state_dict": encoder.state_dict(),
                    "decoder_state_dict": decoder.state_dict(),
                },
                ckpt_path,
            )
            print(f"[Saved] {ckpt_path}", flush=True)


if __name__ == "__main__":
    main()
