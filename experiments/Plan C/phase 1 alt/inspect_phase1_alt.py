"""
Комплексная диагностика пространства Phase 1 Alt v2 (Encoder Phase 1 + Decoder Phase 2):
  Блок 1. Квантовая логика и композиция подпространств (OR / AND / NOT / дистрибутивность).
  Блок 2. Свойства для диффузии: шум sigma=[0..0.15], O(8)-инвариантность, NoiseRadar MAE,
          гладкость интерполяции между синонимами (mode-averaging probe).
  Блок 3. Спектр и топология (rk_eff, eff_dim, eigengap, rand_sim, SIGReg Epps-Pulley).
  Блок 4. Покрытие 131K словаря Tekken (Regime B редкие токены + спектр словаря).
  Блок 5. JEPA / Good-Views бенчмарк (1A-RU, 1A-EN, 1A-CS, 1B Paraphrase vs HardNeg, 1C RU<->EN и CS<->EN).
  Блок 6. Дрейф и Procrustes-совместимость относительно исходной System 1 (оценка стоимости warm-start Phase 3).

Использование:
  # Оценка базовой System 1:
  .venv\\Scripts\\python.exe "experiments\\phase 1 alt\\inspect_phase1_alt.py"

  # Оценка и сравнение чекпоинта Phase 1 Alt с базовой System 1:
  .venv\\Scripts\\python.exe "experiments\\phase 1 alt\\inspect_phase1_alt.py" --ckpt "path\\to\\phase1_alt_v2_step_1000.pt"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from storage.components.decoder import get_decoder
from storage.components.encoder import get_encoder
from storage.components.plan_c_layers import clamp_to_unit_ball
from storage.components.tokenizer import get_tokenizer
from scripts.eval_jepa_platonic_alignment import (
    EN_SYNONYMS,
    PARAPHRASE_TRIPLETS,
    RU_EN_PAIRS,
    RU_SYNONYMS,
    collect_corpus_texts,
    encode_texts,
    retrieval_metrics,
    spectral_diagnostics,
)


CS_SYNONYMS: List[Tuple[str, str]] = [
    ("pes", "hafan"),
    ("lékař", "doktor"),
    ("dům", "obydlí"),
    ("rychlý", "svižný"),
    ("studený", "ledový"),
    ("velký", "obrovský"),
    ("malý", "drobný"),
    ("cesta", "stezka"),
    ("oheň", "plamen"),
    ("les", "háj"),
    ("strach", "hrůza"),
    ("radost", "štěstí"),
    ("práce", "zaměstnání"),
    ("přítel", "kamarád"),
    ("nepřítel", "protivník"),
    ("auto", "automobil"),
    ("letadlo", "aeroplán"),
    ("loď", "plavidlo"),
    ("chytrý", "moudrý"),
    ("silný", "mocný"),
]

CS_EN_PAIRS: List[Tuple[str, str]] = [
    ("Kočka spí na měkké pohovce", "A cat is sleeping on a soft sofa"),
    ("Silný déšť začal pozdě večer", "Heavy rain started late in the evening"),
    ("Lékař pečlivě vyšetřil nemocné dítě", "The doctor carefully examined the sick child"),
    ("Letadlo bezpečně přistálo na letišti", "The airplane safely landed at the airport"),
    ("Auto zastavilo na červenou", "The car stopped at the red light"),
    ("Stará loď pomalu pluje po moři", "An old ship is sailing slowly across the sea"),
    ("Dívka čte zajímavou knihu u okna", "A girl is reading an interesting book by the window"),
    ("Slunce jasně svítí nad zeleným lesem", "The sun shines brightly over the green forest"),
    ("Kuchař uvařil chutnou horkou polévku", "The chef cooked a delicious hot soup"),
    ("Tým zvítězil ve finálovém zápase", "The team won the final match"),
    ("Programátor opravil kritickou chybu v kódu", "The programmer fixed a critical bug in the code"),
    ("V zimě je řeka pokryta silným ledem", "In winter the river is covered with thick ice"),
    ("Ptáci hlasitě zpívají za úsvitu", "Birds sing loudly at dawn"),
    ("Pes štěká na neznámého kolemjdoucího", "The dog is barking at an unknown passerby"),
    ("Vědci objevili novou planetu v daleké galaxii", "Scientists discovered a new planet in a distant galaxy"),
    ("Vlak přijel na nádraží přesně podle jízdního řádu", "The train arrived at the station right on schedule"),
    ("Most spojuje dva břehy široké řeky", "The bridge connects two banks of the wide river"),
    ("Učitel trpělivě vysvětlil nové pravidlo", "The teacher patiently explained the new rule"),
    ("Děti si hrají na školním dvoře", "Children are playing in the schoolyard"),
    ("Klíč otevírá těžké železné dveře", "The key opens the heavy iron door"),
]

SEMANTIC_CLUSTERS: Dict[str, List[str]] = {
    "animals": ["собака", "пёс", "dog", "pes", "волк", "кот", "цербер"],
    "transport": ["машина", "автомобиль", "car", "auto", "самолёт", "поезд"],
    "medicine": ["врач", "доктор", "doctor", "lékař", "больница", "лекарство"],
    "nature": ["лес", "роща", "forest", "les", "река", "гора"],
    "fire_heat": ["огонь", "пламя", "fire", "oheň", "костёр", "жара"],
    "emotions": ["радость", "счастье", "joy", "radost", "страх", "гнев"],
    "home": ["дом", "жилище", "house", "dům", "комната", "окно"],
    "food": ["еда", "пища", "суп", "хлеб", "вода", "кофе"],
}

INTERP_PAIRS: List[Tuple[str, str]] = [
    ("пёс", "dog"),
    ("пёс", "собака"),
    ("собака", "цербер"),
    ("врач", "doctor"),
    ("огонь", "пламя"),
]


# ---------------------------------------------------------------------------
# Вспомогательные функции
# ---------------------------------------------------------------------------

def sim_gr_cells(V_a: torch.Tensor, V_b: torch.Tensor) -> torch.Tensor:
    Va, Vb = V_a.float(), V_b.float()
    cross = torch.matmul(Va, Vb.transpose(-2, -1))
    num = (cross ** 2).sum(dim=(-2, -1))
    na = (torch.matmul(Va, Va.transpose(-2, -1)) ** 2).sum(dim=(-2, -1)).clamp(min=1e-12)
    nb = (torch.matmul(Vb, Vb.transpose(-2, -1)) ** 2).sum(dim=(-2, -1)).clamp(min=1e-12)
    return (num / torch.sqrt(na * nb)).clamp(0.0, 1.0)


@torch.no_grad()
def encode_single_cell(phrase: str, encoder, tokenizer, device: torch.device) -> torch.Tensor:
    ids = tokenizer.encode(phrase, add_special_tokens=False)[:4]
    if not ids:
        ids = [encoder.pad_token_id]
    n_real = len(ids)
    pad_len = 4 - n_real
    inp = torch.tensor([ids + [encoder.pad_token_id] * pad_len], dtype=torch.long, device=device)
    w = torch.tensor([[1.0] * n_real + [0.001] * pad_len], dtype=torch.float32, device=device)
    w = w / w.sum(dim=-1, keepdim=True)
    V, _, _, _ = encoder.encode_and_pool(inp, weights=w, canonicalize=False)
    return V[0, 0].float()  # (8, 128)


def get_orth_basis(V: torch.Tensor, rank: int = 4) -> torch.Tensor:
    """Топ-rank ортонормированных правых сингулярных векторов V (8, D) -> Q (rank, D)."""
    _, S, Vh = torch.linalg.svd(V.float(), full_matrices=False)
    k = min(rank, int((S > 1e-4).sum().item()))
    return Vh[: max(1, k)]


def concept_or(V_a: torch.Tensor, V_b: torch.Tensor) -> torch.Tensor:
    rho = 0.5 * (V_a.T @ V_a + V_b.T @ V_b)
    evals, evecs = torch.linalg.eigh(rho)
    top_vals = evals[-8:].flip(0).clamp(min=0.0)
    top_vecs = evecs[:, -8:].flip(1)
    return (top_vecs * torch.sqrt(top_vals).unsqueeze(0)).T  # (8, 128)


def concept_and(V_a: torch.Tensor, V_b: torch.Tensor) -> torch.Tensor:
    # Квантовое пересечение через произведение проекторов P_a P_b P_a
    Qa = get_orth_basis(V_a, rank=6)
    Qb = get_orth_basis(V_b, rank=6)
    Pa = Qa.T @ Qa
    Pb = Qb.T @ Qb
    inter = Pa @ Pb @ Pa
    evals, evecs = torch.linalg.eigh(inter)
    top_vals = evals[-8:].flip(0).clamp(min=0.0)
    top_vecs = evecs[:, -8:].flip(1)
    return (top_vecs * torch.sqrt(top_vals).unsqueeze(0)).T


def concept_not(V_u: torch.Tensor, V_exc: torch.Tensor) -> torch.Tensor:
    Qe = get_orth_basis(V_exc, rank=4)
    P_perp = torch.eye(V_u.shape[-1], device=V_u.device) - Qe.T @ Qe
    V_out = V_u @ P_perp
    return clamp_to_unit_ball(V_out)


# ---------------------------------------------------------------------------
# 6 блоков диагностики
# ---------------------------------------------------------------------------

@torch.no_grad()
def block1_quantum_logic(encoder, tokenizer, device: torch.device) -> Dict[str, float]:
    V_r = encode_single_cell("Красный", encoder, tokenizer, device)
    V_b = encode_single_cell("Синий", encoder, tokenizer, device)
    V_w = encode_single_cell("Белый", encoder, tokenizer, device)

    V_rb = concept_or(V_r, V_b)
    V_rw = concept_or(V_r, V_w)

    # 1. Дистрибутивность: (R OR B) AND (R OR W) == R
    V_dist = concept_and(V_rb, V_rw)
    dist_r = sim_gr_cells(V_dist, V_r).item()
    dist_b = sim_gr_cells(V_dist, V_b).item()
    dist_w = sim_gr_cells(V_dist, V_w).item()

    # 2. Противоречие: R AND NOT(R) -> ~0
    V_not_r = concept_not(V_r, V_r)
    contradiction_energy = (V_not_r ** 2).sum().item() / ((V_r ** 2).sum().item() + 1e-8)

    # 3. Исключение: (R OR W) AND NOT(W) == R
    V_excl = concept_not(V_rw, V_w)
    excl_r = sim_gr_cells(V_excl, V_r).item()
    excl_w = sim_gr_cells(V_excl, V_w).item()

    return {
        "logic/dist_target_sim": dist_r,
        "logic/dist_margin": dist_r - max(dist_b, dist_w),
        "logic/contradiction_energy_ratio": contradiction_energy,
        "logic/exclusion_target_sim": excl_r,
        "logic/exclusion_margin": excl_r - excl_w,
    }


@torch.no_grad()
def block2_diffusion_stress(encoder, decoder, tokenizer, device: torch.device) -> Dict[str, float]:
    sample_texts = [t[0] for t in PARAPHRASE_TRIPLETS[:12]]
    enc_res = encode_texts(sample_texts, encoder, tokenizer, device)
    cells = enc_res["cells_all"][:32].to(device)  # (32, 8, 128)
    V_batch = cells.unsqueeze(0)  # (1, 32, 8, 128)

    # 1. O(8)-инвариантность декодера
    base_preds = decoder(V_batch, return_radar=False).argmax(dim=-1)
    A = torch.randn(1, 32, 8, 8)
    Q, R = torch.linalg.qr(A)
    signs = torch.sign(torch.diagonal(R, dim1=-2, dim2=-1))
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    R_o8 = (Q * signs.unsqueeze(-2)).to(device)
    rot_preds = decoder(torch.matmul(R_o8, V_batch), return_radar=False).argmax(dim=-1)
    o8_consistency = (base_preds == rot_preds).float().mean().item()

    # 2. Стресс-тест на шум + калибровка NoiseRadar
    noise_stats: Dict[str, float] = {"diff/o8_consistency": o8_consistency}
    g = torch.Generator(device="cpu").manual_seed(123)
    for sigma in (0.02, 0.05, 0.10):
        noise = torch.randn(V_batch.shape, generator=g).to(device) * sigma
        V_noisy = clamp_to_unit_ball(V_batch + noise)
        true_sig = (1.0 - sim_gr_cells(V_noisy, V_batch)).clamp(0.0, 1.0)
        logits_n, radar = decoder(V_noisy, return_radar=True)
        acc_vs_clean = (logits_n.argmax(dim=-1) == base_preds).float().mean().item()
        mae = (radar["sigma_cell_hat"].float() - true_sig.float()).abs().mean().item() if "sigma_cell_hat" in radar else -1.0
        tag = int(round(sigma * 100))
        noise_stats[f"diff/acc_sigma{tag:02d}"] = acc_vs_clean
        noise_stats[f"diff/radar_mae_sigma{tag:02d}"] = mae

    # 3. Гладкость интерполяции между синонимами (alpha=0.5):
    # В хорошем JEPA-пространстве средняя точка между синонимами сохраняет высокое сходство с обоими словами!
    interp_sims = []
    for w1, w2 in RU_SYNONYMS[:20]:
        v1 = encode_single_cell(w1, encoder, tokenizer, device)[..., :96]
        v2 = encode_single_cell(w2, encoder, tokenizer, device)[..., :96]
        # Оператор плотности средней точки (0.5 rho1 + 0.5 rho2) vs простое линейное усреднение 0.5(v1+v2)
        v_mid = 0.5 * (v1 + v2)
        s_mid = 0.5 * (sim_gr_cells(v_mid, v1).item() + sim_gr_cells(v_mid, v2).item())
        interp_sims.append(s_mid)
    noise_stats["diff/synonym_midpoint_sim"] = sum(interp_sims) / len(interp_sims)
    return noise_stats


@torch.no_grad()
def block3_spectral(encoder, tokenizer, device: torch.device) -> Dict[str, float]:
    corpus = collect_corpus_texts()
    enc = encode_texts(corpus, encoder, tokenizer, device)
    spec = spectral_diagnostics(enc["cells_all"])
    return {f"spec/{k}": float(v) for k, v in spec.items()}


@torch.no_grad()
def block4_vocab_coverage(encoder, decoder, device: torch.device) -> Dict[str, float]:
    # 1. Regime B точность на 256 случайных редких токенах из 1000..131072
    g = torch.Generator().manual_seed(777)
    rb_ids = torch.randint(1000, encoder.vocab_size, (4, 16 * 4), generator=g).to(device)
    rb_w = torch.full((4, 16 * 4), 0.25, device=device)
    V_rb, _, _, _ = encoder.encode_and_pool(rb_ids, weights=rb_w, canonicalize=False)
    preds = decoder(V_rb, return_radar=False).argmax(dim=-1)
    regb_acc = (preds == rb_ids).float().mean().item()

    # 2. Спектр случайного подмножества 1024 токенов словаря
    tok_sample = torch.randint(1000, encoder.vocab_size, (16, 16 * 4), generator=g).to(device)
    w_s = torch.full((16, 16 * 4), 0.25, device=device)
    V_s, _, _, _ = encoder.encode_and_pool(tok_sample, weights=w_s, canonicalize=False)
    axes = V_s[..., :96].reshape(-1, 96).float()
    ac = axes - axes.mean(dim=0, keepdim=True)
    cov = (ac.T @ ac) / max(ac.shape[0] - 1, 1)
    eigs = torch.linalg.eigvalsh(cov).clamp(min=0.0)
    vocab_eff_dim = ((eigs.sum() ** 2) / (eigs ** 2).sum().clamp(min=1e-12)).item()
    return {"vocab/regime_b_acc": regb_acc, "vocab/eff_dim_96": vocab_eff_dim}


@torch.no_grad()
def block5_jepa_good_views(encoder, tokenizer, device: torch.device) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for name, pairs in [("1A_RU", RU_SYNONYMS), ("1A_EN", EN_SYNONYMS), ("1A_CS", CS_SYNONYMS)]:
        ea = encode_texts([p[0] for p in pairs], encoder, tokenizer, device)
        eb = encode_texts([p[1] for p in pairs], encoder, tokenizer, device)
        m = retrieval_metrics(ea["flat_sem"], eb["flat_sem"])
        out[f"jepa/{name}_R1"] = m["R@1"]
        out[f"jepa/{name}_AUROC"] = m["AUROC"]
        out[f"jepa/{name}_gap"] = m["gap"]

    anc = encode_texts([t[0] for t in PARAPHRASE_TRIPLETS], encoder, tokenizer, device)
    pos = encode_texts([t[1] for t in PARAPHRASE_TRIPLETS], encoder, tokenizer, device)
    hng = encode_texts([t[2] for t in PARAPHRASE_TRIPLETS], encoder, tokenizer, device)
    m_1b = retrieval_metrics(anc["flat_sem"], pos["flat_sem"])
    sp = (anc["flat_sem"] * pos["flat_sem"]).sum(dim=-1)
    sh = (anc["flat_sem"] * hng["flat_sem"]).sum(dim=-1)
    out["jepa/1B_R1"] = m_1b["R@1"]
    out["jepa/1B_AUROC"] = m_1b["AUROC"]
    out["jepa/1B_Win"] = (sp > sh).float().mean().item()
    out["jepa/1B_Margin"] = (sp - sh).mean().item()

    for name, pairs in [("1C_RU_EN", RU_EN_PAIRS), ("1C_CS_EN", CS_EN_PAIRS)]:
        ea = encode_texts([p[0] for p in pairs], encoder, tokenizer, device)
        eb = encode_texts([p[1] for p in pairs], encoder, tokenizer, device)
        m = retrieval_metrics(ea["flat_sem"], eb["flat_sem"])
        out[f"jepa/{name}_R1"] = m["R@1"]
        out[f"jepa/{name}_R5"] = m["R@5"]
        out[f"jepa/{name}_AUROC"] = m["AUROC"]
    return out


@torch.no_grad()
def block6_phase3_compatibility(encoder, ref_encoder, tokenizer, device: torch.device) -> Dict[str, float]:
    """Измеряет дрейф относительно исходной System 1 до и после глобального Orthogonal Procrustes Q in O(96)."""
    texts = [t[0] for t in PARAPHRASE_TRIPLETS] + [p[0] for p in RU_EN_PAIRS[:15]]
    e_new = encode_texts(texts, encoder, tokenizer, device)["cells_all"].float()      # (M, 8, 128)
    e_old = encode_texts(texts, ref_encoder, tokenizer, device)["cells_all"].float()

    direct_sim = sim_gr_cells(e_new, e_old).mean().item()
    direct_sem_sim = sim_gr_cells(e_new[..., :96], e_old[..., :96]).mean().item()

    # Глобальный Procrustes Q in O(96) по осям 0:96 (train 60% / test 40%)
    M = e_new.shape[0]
    split = int(M * 0.6)
    X_tr = e_new[:split, :, :96].reshape(-1, 96)
    Y_tr = e_old[:split, :, :96].reshape(-1, 96)
    U, _, Vt = torch.linalg.svd(X_tr.T @ Y_tr, full_matrices=False)
    Q = U @ Vt  # (96, 96)

    e_new_rot = e_new[split:, :, :96] @ Q
    procrustes_sem_sim = sim_gr_cells(e_new_rot, e_old[split:, :, :96]).mean().item()
    return {
        "compat/direct_sim_full": direct_sim,
        "compat/direct_sim_sem": direct_sem_sim,
        "compat/procrustes_sim_sem": procrustes_sem_sim,
    }


@torch.no_grad()
def block7_clusters_and_segments(
    encoder, decoder, tokenizer, device: torch.device
) -> Tuple[Dict[str, float], List[Dict[str, Any]]]:
    """
    Блок 7:
      1) Индексы кластерности (intra_sim, inter_sim, ratio, Silhouette) по 8 тематическим кластерам RU/EN/CS.
      2) Зондирование отрезков alpha in {0.0, 0.25, 0.50, 0.75, 1.0} между парами слов:
         декодирование промежуточных точек + top-3 ближайших слова из пула по Sim_Gr в 0:96.
    """
    words: List[str] = []
    labels: List[str] = []
    for cname, wlist in SEMANTIC_CLUSTERS.items():
        for w in wlist:
            words.append(w)
            labels.append(cname)

    cells = torch.stack([encode_single_cell(w, encoder, tokenizer, device) for w in words], dim=0)  # (W, 8, 128)
    cells_sem = cells[..., :96]  # (W, 8, 96)
    rhos = torch.einsum("wki,wkj->wij", cells_sem, cells_sem).reshape(len(words), -1)
    rhos_n = F.normalize(rhos, p=2, dim=-1)
    sim_mat = (rhos_n @ rhos_n.T).clamp(0.0, 1.0)  # (W, W)
    dist_mat = 1.0 - sim_mat

    intra_vals, inter_vals, sil_vals = [], [], []
    W = len(words)
    for i in range(W):
        same = [j for j in range(W) if j != i and labels[j] == labels[i]]
        diff_by_c: Dict[str, List[float]] = {}
        for j in range(W):
            if labels[j] != labels[i]:
                diff_by_c.setdefault(labels[j], []).append(dist_mat[i, j].item())
                inter_vals.append(sim_mat[i, j].item())
        for j in same:
            intra_vals.append(sim_mat[i, j].item())
        a_i = sum(dist_mat[i, j].item() for j in same) / max(len(same), 1)
        b_i = min(sum(vs) / len(vs) for vs in diff_by_c.values())
        sil_vals.append((b_i - a_i) / max(a_i, b_i, 1e-8))

    intra_mean = sum(intra_vals) / max(len(intra_vals), 1)
    inter_mean = sum(inter_vals) / max(len(inter_vals), 1)
    metrics = {
        "cluster/intra_sim": intra_mean,
        "cluster/inter_sim": inter_mean,
        "cluster/intra_inter_ratio": intra_mean / max(inter_mean, 1e-8),
        "cluster/silhouette": sum(sil_vals) / max(len(sil_vals), 1),
    }

    # Трассировка отрезков alpha in [0, 1]
    alphas = [0.0, 0.25, 0.50, 0.75, 1.0]
    trajectories: List[Dict[str, Any]] = []
    for w1, w2 in INTERP_PAIRS:
        v1 = encode_single_cell(w1, encoder, tokenizer, device)
        v2 = encode_single_cell(w2, encoder, tokenizer, device)
        pts = []
        for a in alphas:
            v_mid = (1.0 - a) * v1 + a * v2
            # Декодируем клетку (1, 1, 8, 128)
            dec_txt = decoder.decode_text(v_mid.unsqueeze(0).unsqueeze(0), tokenizer=tokenizer)[0].strip()
            # Ближайшие соседи в 0:96 среди пула 49 слов
            vm_sem = v_mid[:, :96]
            rho_m = F.normalize((vm_sem.T @ vm_sem).reshape(1, -1), p=2, dim=-1)
            sims_pool = (rho_m @ rhos_n.T).squeeze(0)
            top_v, top_i = torch.topk(sims_pool, k=3)
            nn_str = ", ".join(f"{words[idx]}({val:.2f})" for val, idx in zip(top_v.tolist(), top_i.tolist()))
            s1 = sim_gr_cells(vm_sem, v1[:, :96]).item()
            s2 = sim_gr_cells(vm_sem, v2[:, :96]).item()
            pts.append({"alpha": a, "decoded": dec_txt, "top3_nn": nn_str, "sim_w1": s1, "sim_w2": s2})
        trajectories.append({"w1": w1, "w2": w2, "points": pts})

    return metrics, trajectories


def evaluate_model(encoder, decoder, ref_encoder, tokenizer, device: torch.device) -> Tuple[Dict[str, float], List[Dict[str, Any]]]:
    res: Dict[str, float] = {}
    res.update(block1_quantum_logic(encoder, tokenizer, device))
    res.update(block2_diffusion_stress(encoder, decoder, tokenizer, device))
    res.update(block3_spectral(encoder, tokenizer, device))
    res.update(block4_vocab_coverage(encoder, decoder, device))
    res.update(block5_jepa_good_views(encoder, tokenizer, device))
    if ref_encoder is not None:
        res.update(block6_phase3_compatibility(encoder, ref_encoder, tokenizer, device))
    cl_m, traj = block7_clusters_and_segments(encoder, decoder, tokenizer, device)
    res.update(cl_m)
    return res, traj


def print_report(
    title: str,
    m: Dict[str, float],
    traj: List[Dict[str, Any]],
    base: Optional[Dict[str, float]] = None,
) -> None:
    print("\n" + "=" * 92)
    print(f"REPORT: {title}")
    print("=" * 92)
    groups = [
        ("1. Quantum Logic", "logic/"),
        ("2. Diffusion & O(8) & Radar", "diff/"),
        ("3. Spectral & SIGReg", "spec/"),
        ("4. Vocab 131K Coverage", "vocab/"),
        ("5. JEPA Good Views (RU/EN/CS)", "jepa/"),
        ("6. Phase 3 Compatibility", "compat/"),
        ("7. Semantic Clustering", "cluster/"),
    ]
    for g_name, prefix in groups:
        keys = [k for k in m.keys() if k.startswith(prefix)]
        if not keys:
            continue
        print(f"\n--- {g_name} ---")
        for k in keys:
            v = m[k]
            if base is not None and k in base:
                d = v - base[k]
                print(f"  {k:<36s}: {v:8.4f}  (base={base[k]:8.4f}, delta={d:+8.4f})")
            else:
                print(f"  {k:<36s}: {v:8.4f}")

    print("\n--- 7B. Segment Interpolation Probes (0:96 NN + Decoder) ---")
    for tr in traj:
        print(f"  [{tr['w1']} -> {tr['w2']}]")
        for pt in tr["points"]:
            print(
                f"    a={pt['alpha']:.2f} | dec={repr(pt['decoded']):<24s} "
                f"| s1={pt['sim_w1']:.2f} s2={pt['sim_w2']:.2f} | NN: {pt['top3_nn']}"
            )


def main() -> None:
    p = argparse.ArgumentParser(description="Inspect Phase 1 Alt manifold, diffusion properties, quantum logic & JEPA")
    p.add_argument("--ckpt", type=str, default="", help="Путь к чекпоинту phase1_alt_v2_*.pt для сравнения с базовой System 1")
    p.add_argument("--json-out", type=str, default="", help="Сохранить отчёт в JSON")
    p.add_argument("--clusters-only", action="store_true", help="Прогнать только Блок 7 (кластеры и отрезки, быстро)")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Inspect Phase 1 Alt | device={device} ===", flush=True)
    tokenizer = get_tokenizer()

    base_enc = get_encoder(device=device, eval_mode=True, quant_mode="fp32")
    base_dec = get_decoder(encoder=base_enc, device=device, eval_mode=True, quant_mode="fp32")

    if args.clusters_only:
        if not args.ckpt:
            cm, traj = block7_clusters_and_segments(base_enc, base_dec, tokenizer, device)
            print_report("Baseline System 1 — Clusters & Segments", cm, traj)
            return
        ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        alt_enc = get_encoder(device=device, eval_mode=True, quant_mode="fp32")
        alt_dec = get_decoder(encoder=alt_enc, device=device, eval_mode=True, quant_mode="fp32")
        alt_enc.load_state_dict(ckpt["encoder_state_dict"], strict=True)
        alt_dec.load_state_dict(ckpt["decoder_state_dict"], strict=True)
        cm_base, _ = block7_clusters_and_segments(base_enc, base_dec, tokenizer, device)
        cm_alt, traj_alt = block7_clusters_and_segments(alt_enc, alt_dec, tokenizer, device)
        print_report(f"{Path(args.ckpt).name} vs Baseline — Clusters & Segments", cm_alt, traj_alt, base=cm_base)
        return

    base_metrics, base_traj = evaluate_model(base_enc, base_dec, None, tokenizer, device)
    if not args.ckpt:
        print_report("Baseline System 1 (Phase 1 step_19500 + Phase 2 step_25000)", base_metrics, base_traj)
        out_payload = {"baseline": base_metrics, "trajectories": base_traj}
    else:
        ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        alt_enc = get_encoder(device=device, eval_mode=True, quant_mode="fp32")
        alt_dec = get_decoder(encoder=alt_enc, device=device, eval_mode=True, quant_mode="fp32")
        alt_enc.load_state_dict(ckpt["encoder_state_dict"], strict=True)
        alt_dec.load_state_dict(ckpt["decoder_state_dict"], strict=True)
        alt_enc.eval()
        alt_dec.eval()
        alt_metrics, alt_traj = evaluate_model(alt_enc, alt_dec, base_enc, tokenizer, device)
        print_report(f"Phase 1 Alt ({Path(args.ckpt).name}) vs Baseline", alt_metrics, alt_traj, base=base_metrics)
        out_payload = {"baseline": base_metrics, "alt": alt_metrics, "trajectories": alt_traj, "ckpt": args.ckpt}

    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(out_payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n[Saved JSON] {args.json_out}")


if __name__ == "__main__":
    main()
