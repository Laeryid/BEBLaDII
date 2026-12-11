"""
Сравнительная оценка мультиязычных эмбеддеров-кандидатов (< 1 ГБ)
на тех же JEPA / Good-Views тестах (1A, 1B, 1C, 2) + Тест 3 (Platonic Alignment:
Linear CKA, Mutual kNN, Spearman) с текущим GrassmannianEncoder (System 1 Plan C).
"""

import sys
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.eval_jepa_platonic_alignment import (
    EN_SYNONYMS,
    PARAPHRASE_TRIPLETS,
    RU_EN_PAIRS,
    RU_SYNONYMS,
    collect_corpus_texts,
    encode_texts as encode_grassmann,
    fmt_metrics,
    retrieval_metrics,
    sigreg_epps_pulley,
)
from storage.components.encoder import get_encoder
from storage.components.tokenizer import get_tokenizer


CANDIDATES: List[Tuple[str, str, str]] = [
    # (short_name, hf_id, prefix)
    ("e5-small", "intfloat/multilingual-e5-small", "query: "),
    ("paraphrase-MiniLM", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", ""),
    ("LaBSE-en-ru", "cointegrated/LaBSE-en-ru", ""),
]


def encode_hf_model(
    texts: List[str],
    model: AutoModel,
    tokenizer: AutoTokenizer,
    device: torch.device,
    prefix: str = "",
    batch_size: int = 32,
) -> torch.Tensor:
    """Mean-pooling (или CLS для LaBSE, но mean-pooling с маской универсален и стабилен) + L2 norm."""
    prefixed = [prefix + t for t in texts] if prefix else texts
    out_list = []
    with torch.no_grad():
        for i in range(0, len(prefixed), batch_size):
            batch = prefixed[i : i + batch_size]
            enc = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors="pt",
            ).to(device)
            outputs = model(**enc)
            hidden = outputs.last_hidden_state.float()  # (B, T, D)
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
            out_list.append(F.normalize(pooled, p=2, dim=-1).cpu())
    return torch.cat(out_list, dim=0)


def linear_cka(X: torch.Tensor, Y: torch.Tensor) -> float:
    """Linear CKA между двумя матрицами представлений (N, D1) и (N, D2)."""
    Xc = X - X.mean(dim=0, keepdim=True)
    Yc = Y - Y.mean(dim=0, keepdim=True)
    K = Xc @ Xc.T
    L = Yc @ Yc.T
    hsic = (K * L).sum()
    norm = torch.sqrt((K * K).sum().clamp(min=1e-12) * (L * L).sum().clamp(min=1e-12))
    return (hsic / norm).item()


def mutual_knn(X: torch.Tensor, Y: torch.Tensor, k: int = 10) -> float:
    """Доля общих k-ближайших соседей (главная метрика Platonic Representation Hypothesis)."""
    N = X.shape[0]
    sim_x = X @ X.T
    sim_y = Y @ Y.T
    sim_x.fill_diagonal_(-1e9)
    sim_y.fill_diagonal_(-1e9)
    nn_x = torch.topk(sim_x, k=k, dim=1).indices
    nn_y = torch.topk(sim_y, k=k, dim=1).indices

    overlaps = []
    for i in range(N):
        sx = set(nn_x[i].tolist())
        sy = set(nn_y[i].tolist())
        overlaps.append(len(sx & sy) / k)
    return sum(overlaps) / len(overlaps)


def pairwise_spearman(X: torch.Tensor, Y: torch.Tensor) -> float:
    """Корреляция Спирмена между верхнетреугольными матрицами попарных сходств."""
    N = X.shape[0]
    triu = torch.triu_indices(N, N, offset=1)
    sx = (X @ X.T)[triu[0], triu[1]]
    sy = (Y @ Y.T)[triu[0], triu[1]]

    rx = sx.argsort().argsort().float()
    ry = sy.argsort().argsort().float()
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    corr = (rx * ry).sum() / torch.sqrt((rx ** 2).sum() * (ry ** 2).sum()).clamp(min=1e-12)
    return corr.item()


def teacher_spectral_stats(Z: torch.Tensor) -> Dict[str, float]:
    """Спектральная оценка пространства учителя на корпусе (N, D)."""
    N, D = Z.shape
    sim = Z @ Z.T
    mask_off = ~torch.eye(N, dtype=torch.bool)
    mean_rand = sim[mask_off].mean().item()

    Zc = Z - Z.mean(dim=0, keepdim=True)
    cov = (Zc.T @ Zc) / max(N - 1, 1)
    eigs = torch.linalg.eigvalsh(cov).flip(0).clamp(min=0.0)
    eff_dim = ((eigs.sum() ** 2) / (eigs ** 2).sum().clamp(min=1e-12)).item()

    sig_real = sigreg_epps_pulley(Z)
    sig_ref = sigreg_epps_pulley(torch.randn(N, D, generator=torch.Generator().manual_seed(43)))
    return {
        "dim": D,
        "eff_dim": eff_dim,
        "eff_dim_pct": 100.0 * eff_dim / D,
        "mean_rand_sim": mean_rand,
        "sigreg_ratio": sig_real / max(sig_ref, 1e-12),
    }


def apply_centering(Z: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
    """Убирает глобальный конус (mean-centering) и повторно L2-нормирует."""
    return F.normalize(Z - mu, p=2, dim=-1)


def eval_variant(
    label: str,
    a_ru: torch.Tensor,
    b_ru: torch.Tensor,
    a_en: torch.Tensor,
    b_en: torch.Tensor,
    anc: torch.Tensor,
    pos: torch.Tensor,
    hng: torch.Tensor,
    ru_c: torch.Tensor,
    en_c: torch.Tensor,
    Z_corp: torch.Tensor,
    X_grass: torch.Tensor,
):
    m_ru = retrieval_metrics(a_ru, b_ru)
    m_en = retrieval_metrics(a_en, b_en)
    m_1b = retrieval_metrics(anc, pos)
    sim_pos = (anc * pos).sum(dim=-1)
    sim_hng = (anc * hng).sum(dim=-1)
    margin_1b = (sim_pos - sim_hng).mean().item()
    win_1b = (sim_pos > sim_hng).float().mean().item() * 100.0
    m_1c = retrieval_metrics(ru_c, en_c)

    spec = teacher_spectral_stats(Z_corp)
    cka = linear_cka(X_grass, Z_corp)
    mknn = mutual_knn(X_grass, Z_corp, k=10)
    spear = pairwise_spearman(X_grass, Z_corp)

    print(f"  [{label}]")
    print(fmt_metrics("  1A-RU synonyms", m_ru))
    print(fmt_metrics("  1A-EN synonyms", m_en))
    print(fmt_metrics("  1B Paraphrases", m_1b))
    print(
        f"      -> Paraphrase vs HardNeg: pos={sim_pos.mean():.3f} vs hard_neg={sim_hng.mean():.3f} "
        f"(margin={margin_1b:+.3f}, win_rate={win_1b:5.1f}%)"
    )
    print(fmt_metrics("  1C RU <-> EN", m_1c))
    print(
        f"    2. Spectral          : dim={spec['dim']} | eff_dim={spec['eff_dim']:.1f} ({spec['eff_dim_pct']:.1f}%) "
        f"| rand_sim={spec['mean_rand_sim']:.3f} | SIGReg={spec['sigreg_ratio']:.2f}x"
    )
    print(
        f"    3. vs Current Sys1   : Linear CKA={cka:.4f} | Mutual kNN@10={mknn*100:.1f}% | Spearman={spear:.4f}"
    )

    return (
        label,
        m_ru["R@1"] * 100,
        m_en["R@1"] * 100,
        m_1b["R@1"] * 100,
        win_1b,
        margin_1b,
        m_1c["R@1"] * 100,
        spec["eff_dim"],
        spec["mean_rand_sim"],
        cka,
        mknn * 100,
        spear,
    )


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Teacher Candidates Benchmark (RAW vs CENTERED) | device={device} ===\n")

    # 1. Загружаем наш текущий GrassmannianEncoder и кодируем корпус один раз
    corpus = collect_corpus_texts()
    g_tok = get_tokenizer()
    g_enc = get_encoder(device=device, eval_mode=True, quant_mode="fp32")
    g_corp = encode_grassmann(corpus, g_enc, g_tok, device)
    X_grass = g_corp["flat_sem"]  # (N_corp, 9216)
    print(f"GrassmannianEncoder encoded {len(corpus)} corpus texts.\n")

    summary_rows = []

    for short_name, hf_id, prefix in CANDIDATES:
        print("=" * 100)
        print(f"MODEL: {short_name}  ({hf_id})  prefix={repr(prefix)}")
        print("=" * 100)
        try:
            tok = AutoTokenizer.from_pretrained(hf_id, local_files_only=True)
            mdl = AutoModel.from_pretrained(hf_id, local_files_only=True).to(device).eval()
        except Exception:
            tok = AutoTokenizer.from_pretrained(hf_id)
            mdl = AutoModel.from_pretrained(hf_id).to(device).eval()

        a_ru = encode_hf_model([p[0] for p in RU_SYNONYMS], mdl, tok, device, prefix)
        b_ru = encode_hf_model([p[1] for p in RU_SYNONYMS], mdl, tok, device, prefix)
        a_en = encode_hf_model([p[0] for p in EN_SYNONYMS], mdl, tok, device, prefix)
        b_en = encode_hf_model([p[1] for p in EN_SYNONYMS], mdl, tok, device, prefix)
        anc = encode_hf_model([t[0] for t in PARAPHRASE_TRIPLETS], mdl, tok, device, prefix)
        pos = encode_hf_model([t[1] for t in PARAPHRASE_TRIPLETS], mdl, tok, device, prefix)
        hng = encode_hf_model([t[2] for t in PARAPHRASE_TRIPLETS], mdl, tok, device, prefix)
        ru_c = encode_hf_model([p[0] for p in RU_EN_PAIRS], mdl, tok, device, prefix)
        en_c = encode_hf_model([p[1] for p in RU_EN_PAIRS], mdl, tok, device, prefix)
        Z_corp = encode_hf_model(corpus, mdl, tok, device, prefix)

        # RAW
        row_raw = eval_variant(
            f"{short_name} (RAW)", a_ru, b_ru, a_en, b_en, anc, pos, hng, ru_c, en_c, Z_corp, X_grass
        )
        summary_rows.append(row_raw)

        # CENTERED (вычитаем глобальный вектор среднего корпуса mu_corp и ренормируем)
        mu = Z_corp.mean(dim=0, keepdim=True)
        row_ctr = eval_variant(
            f"{short_name} (CTR)",
            apply_centering(a_ru, mu),
            apply_centering(b_ru, mu),
            apply_centering(a_en, mu),
            apply_centering(b_en, mu),
            apply_centering(anc, mu),
            apply_centering(pos, mu),
            apply_centering(hng, mu),
            apply_centering(ru_c, mu),
            apply_centering(en_c, mu),
            apply_centering(Z_corp, mu),
            X_grass,
        )
        summary_rows.append(row_ctr)
        print()
        del mdl, tok

    print("\n=== SUMMARY TABLE (RAW vs CENTERED) ===")
    header = (
        f"{'Model':<24s} | {'1A-RU':>6s} | {'1A-EN':>6s} | {'1B R@1':>6s} | {'1B Win':>6s} | {'Margin':>7s} | "
        f"{'1C R@1':>6s} | {'eff_d':>5s} | {'rand':>6s} | {'CKA':>5s} | {'mkNN':>5s} | {'Spear':>5s}"
    )
    print(header)
    print("-" * len(header))
    for row in summary_rows:
        print(
            f"{row[0]:<24s} | {row[1]:5.1f}% | {row[2]:5.1f}% | {row[3]:5.1f}% | {row[4]:5.1f}% | {row[5]:+7.3f} | "
            f"{row[6]:5.1f}% | {row[7]:5.1f} | {row[8]:+6.3f} | {row[9]:5.3f} | {row[10]:4.1f}% | {row[11]:5.3f}"
        )


if __name__ == "__main__":
    main()
