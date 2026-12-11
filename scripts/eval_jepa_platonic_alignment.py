"""
Диагностика латентного пространства System 1 Plan C (GrassmannianEncoder)
с точки зрения JEPA / Platonic Representation Hypothesis (arXiv:2610.39302).

Тесты:
  1A. Атомарные синонимы (RU и EN): 1 понятие <-> 1 понятие.
  1B. Фразовые перефразировки (Good Views) vs Hard Negatives (общие слова, другой смысл).
  1C. Кросс-языковые Good Views (RU <-> EN, нулевое лексическое перекрытие) + Orthogonal Procrustes.
  2.  Спектральная диагностика (Теорема 2: eigengap, effective_dim, анизотропия) + SIGReg (Epps-Pulley).
"""

import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from storage.components.encoder import get_encoder
from storage.components.tokenizer import get_tokenizer


# ---------------------------------------------------------------------------
# Наборы пар для оценки Good Views
# ---------------------------------------------------------------------------

RU_SYNONYMS: List[Tuple[str, str]] = [
    ("собака", "пёс"),
    ("врач", "доктор"),
    ("дом", "жилище"),
    ("быстро", "стремительно"),
    ("холодный", "ледяной"),
    ("большой", "огромный"),
    ("маленький", "крошечный"),
    ("дорога", "путь"),
    ("огонь", "пламя"),
    ("лес", "роща"),
    ("страх", "ужас"),
    ("радость", "счастье"),
    ("работа", "труд"),
    ("друг", "товарищ"),
    ("враг", "противник"),
    ("город", "мегаполис"),
    ("машина", "автомобиль"),
    ("самолёт", "аэроплан"),
    ("корабль", "судно"),
    ("книга", "том"),
    ("умный", "мудрый"),
    ("сильный", "мощный"),
    ("тихий", "бесшумный"),
    ("яркий", "ослепительный"),
    ("старый", "древний"),
    ("новый", "свежий"),
    ("бежать", "мчаться"),
    ("смотреть", "глядеть"),
    ("говорить", "произносить"),
    ("думать", "размышлять"),
    ("еда", "пища"),
    ("вода", "влага"),
    ("ветер", "бриз"),
    ("дождь", "ливень"),
    ("снег", "метель"),
    ("учитель", "педагог"),
    ("ученик", "школьник"),
    ("деньги", "финансы"),
    ("победа", "триумф"),
    ("ошибка", "промах"),
]

EN_SYNONYMS: List[Tuple[str, str]] = [
    ("dog", "hound"),
    ("doctor", "physician"),
    ("house", "dwelling"),
    ("fast", "rapid"),
    ("cold", "freezing"),
    ("big", "enormous"),
    ("small", "tiny"),
    ("road", "pathway"),
    ("fire", "flame"),
    ("forest", "woods"),
    ("fear", "terror"),
    ("joy", "happiness"),
    ("work", "labor"),
    ("friend", "companion"),
    ("enemy", "adversary"),
    ("car", "automobile"),
    ("ship", "vessel"),
    ("smart", "clever"),
    ("strong", "powerful"),
    ("quiet", "silent"),
    ("ancient", "old"),
    ("run", "sprint"),
    ("look", "gaze"),
    ("speak", "utter"),
    ("think", "ponder"),
]

# (anchor, good_view_paraphrase, hard_negative_lexical_overlap)
PARAPHRASE_TRIPLETS: List[Tuple[str, str, str]] = [
    (
        "Кот спит на мягком диване",
        "Пушистый питомец дремлет на уютной софе",
        "Кот бегает вокруг жёсткого дивана",
    ),
    (
        "Студент быстро решил сложную задачу",
        "Учащийся оперативно нашёл ответ на трудную головоломку",
        "Студент долго не мог решить простую задачу",
    ),
    (
        "Сильный дождь начался поздно вечером",
        "Мощный ливень обрушился ближе к ночи",
        "Сильный дождь закончился рано утром",
    ),
    (
        "Врач внимательно осмотрел больного ребёнка",
        "Доктор тщательно обследовал захворавшего малыша",
        "Врач небрежно проигнорировал здорового ребёнка",
    ),
    (
        "Самолёт успешно приземлился в аэропорту",
        "Воздушное судно благополучно совершило посадку на взлётной полосе",
        "Самолёт экстренно взлетел из аэропорта",
    ),
    (
        "Машина остановилась перед красным светофором",
        "Автомобиль затормозил у запрещающего сигнала",
        "Машина разогналась на зелёный светофор",
    ),
    (
        "Старый корабль медленно плыл по морю",
        "Древнее судно неспешно двигалось сквозь океанские волны",
        "Новый корабль стремительно затонул в море",
    ),
    (
        "Девочка читала интересную книгу у окна",
        "Школьница увлечённо листала захватывающий роман возле подоконника",
        "Девочка закрыла скучную книгу и ушла от окна",
    ),
    (
        "Солнце ярко светило над зелёным лесом",
        "Небесное светило озаряло густую изумрудную чащу",
        "Солнце полностью скрылось за тёмным лесом",
    ),
    (
        "Повар приготовил вкусный горячий суп",
        "Кулинар сварил аппетитную дымящуюся похлёбку",
        "Повар испортил холодный солёный суп",
    ),
    (
        "Команда одержала уверенную победу в финале",
        "Коллектив добился безоговорочного триумфа в решающем матче",
        "Команда потерпела сокрушительное поражение в финале",
    ),
    (
        "Программист исправил критическую ошибку в коде",
        "Разработчик устранил серьёзный сбой в программном обеспечении",
        "Программист внёс критическую ошибку в чистый код",
    ),
    (
        "Зимой реки покрываются толстым слоем льда",
        "В студёную пору водоёмы сковывает прочная замёрзшая корка",
        "Летом реки полностью освобождаются от тонкого льда",
    ),
    (
        "Птицы громко пели на рассвете в саду",
        "Пернатые звонко щебетали на заре среди деревьев",
        "Птицы тихо молчали в сумерках в саду",
    ),
    (
        "Художник нарисовал портрет известного писателя",
        "Живописец создал картину с изображением знаменитого литератора",
        "Писатель написал биографию неизвестного художника",
    ),
    (
        "Собака громко лаяла на незнакомого прохожего",
        "Пёс заливисто тявкал в сторону чужого человека",
        "Собака радостно виляла хвостом знакомому прохожему",
    ),
    (
        "Цена на нефть резко выросла за неделю",
        "Стоимость чёрного золота стремительно подскочила за семь дней",
        "Цена на нефть резко упала за неделю",
    ),
    (
        "Учёные открыли новую планету в далёкой галактике",
        "Исследователи обнаружили неизвестный космический мир в глубинах Вселенной",
        "Учёные опровергли существование старой планеты в близкой галактике",
    ),
    (
        "Поезд прибыл на вокзал точно по расписанию",
        "Железнодорожный состав подошёл к перрону без опоздания",
        "Поезд сильно опоздал на вокзал вопреки расписанию",
    ),
    (
        "Ребёнок испугался громкого раската грома",
        "Малыш вздрогнул от оглушительного грохота бури",
        "Ребёнок рассмеялся от тихого шелеста травы",
    ),
    (
        "Компания значительно увеличила прибыль в этом году",
        "Фирма существенно нарастила доходы за текущий период",
        "Компания значительно сократила прибыль в этом году",
    ),
    (
        "Музыкант виртуозно сыграл сложную мелодию на скрипке",
        "Исполнитель мастерски воспроизвёл трудную композицию смычком",
        "Музыкант фальшиво сыграл простую мелодию на скрипке",
    ),
    (
        "Мост соединяет два берега широкой реки",
        "Переправа связывает противоположные стороны полноводного потока",
        "Мост разрушил оба берега узкой реки",
    ),
    (
        "Учитель терпеливо объяснил новое правило классу",
        "Педагог спокойно разъяснил свежий материал школьникам",
        "Учитель раздражённо отказался объяснять старое правило классу",
    ),
    (
        "Туристы разбили лагерь у подножия высокой горы",
        "Путешественники поставили палатки возле основания крутой вершины",
        "Туристы свернули лагерь на вершине высокой горы",
    ),
]

RU_EN_PAIRS: List[Tuple[str, str]] = [
    ("Кот спит на мягком диване", "A cat is sleeping on a soft sofa"),
    ("Сильный дождь начался вечером", "Heavy rain started in the evening"),
    ("Врач осмотрел больного ребёнка", "The doctor examined the sick child"),
    ("Самолёт приземлился в аэропорту", "The airplane landed at the airport"),
    ("Машина остановилась на красный свет", "The car stopped at the red traffic light"),
    ("Старый корабль плывёт по морю", "An old ship is sailing across the sea"),
    ("Девочка читает интересную книгу", "A girl is reading an interesting book"),
    ("Солнце ярко светит над лесом", "The sun shines brightly over the forest"),
    ("Повар приготовил горячий суп", "The chef cooked hot soup"),
    ("Команда победила в финальном матче", "The team won the final match"),
    ("Программист исправил ошибку в коде", "The programmer fixed a bug in the code"),
    ("Зимой река покрыта толстым льдом", "In winter the river is covered with thick ice"),
    ("Птицы поют на рассвете", "Birds are singing at dawn"),
    ("Художник нарисовал портрет писателя", "The artist painted a portrait of the writer"),
    ("Собака лает на прохожего", "The dog is barking at a passerby"),
    ("Цена на нефть резко выросла", "Oil prices rose sharply"),
    ("Учёные открыли новую планету", "Scientists discovered a new planet"),
    ("Поезд прибыл точно по расписанию", "The train arrived right on schedule"),
    ("Компания увеличила годовую прибыль", "The company increased its annual profit"),
    ("Мост соединяет два берега реки", "The bridge connects two banks of the river"),
    ("Учитель объяснил новое правило", "The teacher explained the new rule"),
    ("Туристы поставили палатки у горы", "Tourists pitched tents near the mountain"),
    ("Горячий кофе стоит на столе", "Hot coffee is on the table"),
    ("Ветер гнёт высокие деревья", "The wind bends the tall trees"),
    ("Дети играют во дворе школы", "Children are playing in the schoolyard"),
    ("Ночью звёзды видны на небе", "At night stars are visible in the sky"),
    ("Рыба плавает в чистой воде", "Fish swim in clear water"),
    ("Огонь горит в каменном камине", "Fire burns in the stone fireplace"),
    ("Музыка звучит из открытого окна", "Music plays from the open window"),
    ("Ключ открывает тяжёлую железную дверь", "The key opens the heavy iron door"),
]


# ---------------------------------------------------------------------------
# Утилиты кодирования и метрик
# ---------------------------------------------------------------------------

def encode_texts(
    texts: List[str],
    encoder: torch.nn.Module,
    tokenizer,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """
    Кодирует список текстов в:
      - rho_sem: (N, 96, 96) усреднённый по непустым клеткам оператор плотности V_sem^T V_sem
      - rho_full: (N, 128, 128) усреднённый оператор плотности V^T V
      - flat_sem: (N, 96*96) векторизованный rho_sem (нормированный по Фробениусу)
      - flat_full: (N, 128*128) векторизованный rho_full (нормированный по Фробениусу)
      - raw_emb: (N, 1024) усреднённый статический эмбеддинг токенов (до энкодера)
      - cells_all: (M, 8, 128) все непустые клетки подряд (для спектрального теста)
    """
    pad_id = encoder.pad_token_id
    chunk_size = encoder.chunk_size

    rho_sem_list = []
    rho_full_list = []
    raw_emb_list = []
    cells_all_list = []

    with torch.no_grad():
        for text in texts:
            ids = tokenizer.encode(text, add_special_tokens=False)
            if len(ids) == 0:
                ids = [pad_id]
            n_real = len(ids)
            rem = n_real % chunk_size
            pad_len = (chunk_size - rem) % chunk_size
            ids_padded = ids + [pad_id] * pad_len

            w = [1.0] * n_real + [0.001] * pad_len
            input_ids = torch.tensor([ids_padded], dtype=torch.long, device=device)
            weights = torch.tensor([w], dtype=torch.float32, device=device)

            # 1) Baseline: сырые эмбеддинги (до LexicalCoreMLP и ContextSyntaxEncoder)
            emb = encoder.embed_norm(encoder.embeddings(input_ids[:, :n_real])).float()  # (1, n_real, 1024)
            raw_emb_list.append(emb.mean(dim=1).squeeze(0).cpu())

            # 2) GrassmannianEncoder
            V_cell, _, _, _ = encoder.encode_and_pool(input_ids, weights=weights, canonicalize=False)
            V_cell = V_cell.squeeze(0).float()  # (num_cells, 8, 128)
            cells_all_list.append(V_cell.cpu())

            # Оператор плотности фразы: среднее по клеткам (как в CLM / quantum mixture)
            V_sem = V_cell[:, :, :96]  # (C, 8, 96)
            rho_sem = torch.einsum("cki,ckj->ij", V_sem, V_sem) / V_cell.shape[0]
            rho_full = torch.einsum("cki,ckj->ij", V_cell, V_cell) / V_cell.shape[0]

            rho_sem_list.append(rho_sem.cpu())
            rho_full_list.append(rho_full.cpu())

    rho_sem_t = torch.stack(rho_sem_list, dim=0)    # (N, 96, 96)
    rho_full_t = torch.stack(rho_full_list, dim=0)  # (N, 128, 128)
    raw_emb_t = torch.stack(raw_emb_list, dim=0)    # (N, 1024)

    flat_sem = F.normalize(rho_sem_t.reshape(len(texts), -1), p=2, dim=-1)
    flat_full = F.normalize(rho_full_t.reshape(len(texts), -1), p=2, dim=-1)
    raw_emb_n = F.normalize(raw_emb_t, p=2, dim=-1)

    return {
        "rho_sem": rho_sem_t,
        "rho_full": rho_full_t,
        "flat_sem": flat_sem,
        "flat_full": flat_full,
        "raw_emb": raw_emb_n,
        "cells_all": torch.cat(cells_all_list, dim=0),
    }


def retrieval_metrics(A: torch.Tensor, B: torch.Tensor) -> Dict[str, float]:
    """
    A, B: (N, D) L2-нормированные векторы позитивных пар (A[i] <-> B[i]).
    В пространстве операторов плотности Sim_Gr(rho_A, rho_B) = <vec(rho_A)/||rho_A||_F, vec(rho_B)/||rho_B||_F>.
    """
    sim = A @ B.T  # (N, N)
    N = sim.shape[0]
    diag = sim.diag()
    mask_off = ~torch.eye(N, dtype=torch.bool)
    off = sim[mask_off]

    # Ranks for A -> B
    ranks = (sim > diag.unsqueeze(1)).sum(dim=1) + 1
    r1 = (ranks == 1).float().mean().item()
    r5 = (ranks <= 5).float().mean().item()
    mrr = (1.0 / ranks.float()).mean().item()

    # AUROC (pos vs all off-diag)
    auroc = (diag.unsqueeze(1) > off.unsqueeze(0)).float().mean().item()

    return {
        "pos_sim": diag.mean().item(),
        "neg_sim": off.mean().item(),
        "gap": (diag.mean() - off.mean()).item(),
        "R@1": r1,
        "R@5": r5,
        "MRR": mrr,
        "AUROC": auroc,
    }


def orthogonal_procrustes_eval(A: torch.Tensor, B: torch.Tensor, train_ratio: float = 0.6) -> Dict[str, float]:
    """
    Проверяет Теорему 1: можно ли выровнять A -> B одной ортогональной матрицей Q (Procrustes)
    на train-сплите и получить рост на отложенном test-сплите.
    Чтобы избежать переобучения в 9216D при малом N, проецируем сначала в общий SVD-подпространство ранга r.
    """
    N = A.shape[0]
    n_train = int(N * train_ratio)
    # SVD-сжатие каждого домена до min(n_train - 1, 16) для честного Procrustes
    r = min(n_train - 2, 16)
    A_c = A - A[:n_train].mean(dim=0, keepdim=True)
    B_c = B - B[:n_train].mean(dim=0, keepdim=True)

    _, _, Va = torch.linalg.svd(A_c[:n_train], full_matrices=False)
    _, _, Vb = torch.linalg.svd(B_c[:n_train], full_matrices=False)
    Za = F.normalize(A_c @ Va[:r].T, p=2, dim=-1)
    Zb = F.normalize(B_c @ Vb[:r].T, p=2, dim=-1)

    # Procrustes: max Tr(Q^T Za_tr^T Zb_tr)
    M = Za[:n_train].T @ Zb[:n_train]
    U, _, Vt = torch.linalg.svd(M, full_matrices=False)
    Q = U @ Vt

    Za_te_rot = Za[n_train:] @ Q
    Zb_te = Zb[n_train:]
    return retrieval_metrics(Za_te_rot, Zb_te)


def sigreg_epps_pulley(X: torch.Tensor, num_slices: int = 256, num_t: int = 17, seed: int = 42) -> float:
    """
    Sketched Isotropic Gaussian Regularization (LeJEPA / Epps-Pulley test):
    Проецируем стандартизованный X (N, D) на случайные единичные направления u_s,
    сравниваем эмпирическую характеристическую функцию с exp(-t^2 / 2).
    Возвращает среднюю статистику (для идеального N(0, I) ~ 1/N).
    """
    g = torch.Generator().manual_seed(seed)
    N, D = X.shape
    # Стандартизация (центрирование + единичная глобальная дисперсия на координату)
    Xc = X - X.mean(dim=0, keepdim=True)
    std = Xc.std(dim=0, keepdim=True).clamp(min=1e-6)
    Xz = Xc / std

    dirs = torch.randn(D, num_slices, generator=g)
    dirs = F.normalize(dirs, p=2, dim=0)  # (D, S)
    proj = Xz @ dirs  # (N, S)

    t = torch.linspace(-3.0, 3.0, num_t)  # (T,)
    # Вес интегрирования Гаусса exp(-t^2 / 2)
    w = torch.exp(-0.5 * t ** 2)
    w = w / w.sum()

    angles = proj.unsqueeze(-1) * t.view(1, 1, -1)  # (N, S, T)
    ecf_real = torch.cos(angles).mean(dim=0)        # (S, T)
    ecf_imag = torch.sin(angles).mean(dim=0)        # (S, T)
    target_real = torch.exp(-0.5 * t ** 2).view(1, -1)

    err = (ecf_real - target_real) ** 2 + ecf_imag ** 2  # (S, T)
    stat = (err * w.view(1, -1)).sum(dim=-1).mean().item()
    return stat


def spectral_diagnostics(cells: torch.Tensor) -> Dict[str, float]:
    """
    Спектральный анализ набора клеток V (M, 8, 128).
    """
    M = cells.shape[0]
    # 1) Внутриклеточный эффективный ранг rk_eff(V) = ||V||_F^4 / ||V V^T||_F^2
    G = torch.bmm(cells, cells.transpose(1, 2))  # (M, 8, 8)
    frob2 = (cells ** 2).sum(dim=(1, 2))
    g_frob2 = (G ** 2).sum(dim=(1, 2)).clamp(min=1e-12)
    rk_eff = (frob2 ** 2) / g_frob2

    # 2) Распределение энергии по каналам
    e_sem = (cells[:, :, :96] ** 2).sum(dim=(1, 2)).mean().item()
    e_syn = (cells[:, :, 96:112] ** 2).sum(dim=(1, 2)).mean().item()
    e_pos = (cells[:, :, 112:128] ** 2).sum(dim=(1, 2)).mean().item()
    e_tot = e_sem + e_syn + e_pos + 1e-12

    # 3) Глобальная ковариация по главным осям семантики (все строки V_sem: M*8 x 96)
    axes_sem = cells[:, :, :96].reshape(-1, 96)
    # Отфильтруем почти нулевые оси
    norms = axes_sem.norm(dim=-1)
    axes_active = axes_sem[norms > 0.05]
    ac = axes_active - axes_active.mean(dim=0, keepdim=True)
    cov = (ac.T @ ac) / max(ac.shape[0] - 1, 1)
    eigvals = torch.linalg.eigvalsh(cov).flip(0).clamp(min=0.0)  # по убыванию
    eff_dim_96 = ((eigvals.sum() ** 2) / (eigvals ** 2).sum().clamp(min=1e-12)).item()

    # 4) Глобальный спектр операторов плотности rho_sem (M x 9216) через матрицу Грама (M x M)
    rho_sem = torch.einsum("mki,mkj->mij", cells[:, :, :96], cells[:, :, :96]).reshape(M, -1)
    rho_n = F.normalize(rho_sem, p=2, dim=-1)
    sim_mat = rho_n @ rho_n.T
    mask_off = ~torch.eye(M, dtype=torch.bool)
    mean_rand_cell_sim = sim_mat[mask_off].mean().item()

    rho_c = rho_n - rho_n.mean(dim=0, keepdim=True)
    # Собственные числа ковариации = eigvals(rho_c @ rho_c.T) / M
    gram_c = (rho_c @ rho_c.T) / max(M - 1, 1)
    rho_eigs = torch.linalg.eigvalsh(gram_c).flip(0).clamp(min=0.0)
    eff_dim_rho = ((rho_eigs.sum() ** 2) / (rho_eigs ** 2).sum().clamp(min=1e-12)).item()

    # Eigengaps (Теорема 2) на топ-осях
    eig_ratio_top1 = (eigvals[0] / eigvals.sum()).item()
    eig_ratio_top5 = (eigvals[:5].sum() / eigvals.sum()).item()
    eig_ratio_top16 = (eigvals[:16].sum() / eigvals.sum()).item()
    eigengap_1_2 = ((eigvals[0] - eigvals[1]) / eigvals[0].clamp(min=1e-12)).item()
    eigengap_8_9 = ((eigvals[7] - eigvals[8]) / eigvals[0].clamp(min=1e-12)).item()

    # 5) SIGReg (Epps-Pulley) на активных осях 0:96 vs идеальный N(0, I) того же размера
    sample_n = min(axes_active.shape[0], 4000)
    idx = torch.randperm(axes_active.shape[0], generator=torch.Generator().manual_seed(42))[:sample_n]
    sigreg_real = sigreg_epps_pulley(axes_active[idx])
    gauss_ref = torch.randn(sample_n, 96, generator=torch.Generator().manual_seed(43))
    sigreg_gauss = sigreg_epps_pulley(gauss_ref)

    return {
        "num_cells": M,
        "rk_eff_mean": rk_eff.mean().item(),
        "rk_eff_p10": torch.quantile(rk_eff, 0.10).item(),
        "rk_eff_p90": torch.quantile(rk_eff, 0.90).item(),
        "energy_sem_pct": 100.0 * e_sem / e_tot,
        "energy_syn_pct": 100.0 * e_syn / e_tot,
        "energy_pos_pct": 100.0 * e_pos / e_tot,
        "eff_dim_96": eff_dim_96,
        "eff_dim_rho": eff_dim_rho,
        "mean_rand_cell_sim": mean_rand_cell_sim,
        "top1_var_pct": 100.0 * eig_ratio_top1,
        "top5_var_pct": 100.0 * eig_ratio_top5,
        "top16_var_pct": 100.0 * eig_ratio_top16,
        "eigengap_1_2_norm": eigengap_1_2,
        "eigengap_8_9_norm": eigengap_8_9,
        "sigreg_real": sigreg_real,
        "sigreg_gauss_ref": sigreg_gauss,
        "sigreg_ratio": sigreg_real / max(sigreg_gauss, 1e-12),
    }


def collect_corpus_texts() -> List[str]:
    """Собирает реальные фрагменты русского/английского текста из документации проекта для спектрального теста."""
    texts = []
    # 1) Все наши тестовые фразы
    for a, b, c in PARAPHRASE_TRIPLETS:
        texts.extend([a, b, c])
    for a, b in RU_EN_PAIRS:
        texts.extend([a, b])
    # 2) Абзацы из .know/knowledge/ и experiments/plan C.md
    sources = [
        ROOT / "experiments" / "plan C.md",
        ROOT / ".know" / "knowledge" / "_OVERVIEW.ki.md",
        ROOT / ".know" / "knowledge" / "KI_architecture.md",
    ]
    for p in sources:
        if p.exists():
            raw = p.read_text(encoding="utf-8", errors="ignore")
            for line in raw.splitlines():
                line = line.strip()
                if len(line) >= 40 and not line.startswith("|") and not line.startswith("```"):
                    texts.append(line[:250])
    return texts[:220]


def fmt_metrics(name: str, m: Dict[str, float]) -> str:
    return (
        f"  {name:<22s} | pos={m['pos_sim']:.3f} neg={m['neg_sim']:.3f} gap={m['gap']:+.3f} "
        f"| R@1={m['R@1']*100:5.1f}% R@5={m['R@5']*100:5.1f}% MRR={m['MRR']:.3f} AUROC={m['AUROC']:.3f}"
    )


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== JEPA / Platonic Alignment Diagnostics (System 1 Plan C) | device={device} ===")

    tokenizer = get_tokenizer()
    encoder = get_encoder(device=device, eval_mode=True, quant_mode="fp32")
    print("Encoder & Tekken tokenizer loaded.\n")

    # ------------------------------------------------------------------
    # TEST 1A: Атомарные синонимы (RU и EN)
    # ------------------------------------------------------------------
    for label, pairs in [("TEST 1A-RU (40 synonym pairs)", RU_SYNONYMS), ("TEST 1A-EN (25 synonym pairs)", EN_SYNONYMS)]:
        print(f"--- {label} ---")
        enc_a = encode_texts([p[0] for p in pairs], encoder, tokenizer, device)
        enc_b = encode_texts([p[1] for p in pairs], encoder, tokenizer, device)
        for key, title in [("raw_emb", "Raw Emb (baseline)"), ("flat_sem", "rho_sem (0:96)"), ("flat_full", "rho_full (0:128)")]:
            m = retrieval_metrics(enc_a[key], enc_b[key])
            print(fmt_metrics(title, m))
        print()

    # ------------------------------------------------------------------
    # TEST 1B: Фразовые перефразировки (Good Views) vs Hard Negatives
    # ------------------------------------------------------------------
    print(f"--- TEST 1B: Paraphrases (Good Views) vs Hard Negatives ({len(PARAPHRASE_TRIPLETS)} triplets) ---")
    anc = encode_texts([t[0] for t in PARAPHRASE_TRIPLETS], encoder, tokenizer, device)
    pos = encode_texts([t[1] for t in PARAPHRASE_TRIPLETS], encoder, tokenizer, device)
    hng = encode_texts([t[2] for t in PARAPHRASE_TRIPLETS], encoder, tokenizer, device)

    for key, title in [("raw_emb", "Raw Emb (baseline)"), ("flat_sem", "rho_sem (0:96)"), ("flat_full", "rho_full (0:128)")]:
        m_pos = retrieval_metrics(anc[key], pos[key])
        sim_pos = (anc[key] * pos[key]).sum(dim=-1)
        sim_hng = (anc[key] * hng[key]).sum(dim=-1)
        win_rate = (sim_pos > sim_hng).float().mean().item() * 100.0
        print(fmt_metrics(title, m_pos))
        print(
            f"    -> Paraphrase vs HardNeg: pos={sim_pos.mean():.3f} vs hard_neg={sim_hng.mean():.3f} "
            f"(margin={(sim_pos - sim_hng).mean():+.3f}, win_rate={win_rate:5.1f}%)"
        )
    print()

    # ------------------------------------------------------------------
    # TEST 1C: Кросс-языковые Good Views (RU <-> EN) + Procrustes
    # ------------------------------------------------------------------
    print(f"--- TEST 1C: Cross-lingual Good Views RU <-> EN ({len(RU_EN_PAIRS)} pairs, 0% lexical overlap) ---")
    enc_ru = encode_texts([p[0] for p in RU_EN_PAIRS], encoder, tokenizer, device)
    enc_en = encode_texts([p[1] for p in RU_EN_PAIRS], encoder, tokenizer, device)
    for key, title in [("raw_emb", "Raw Emb (baseline)"), ("flat_sem", "rho_sem (0:96)"), ("flat_full", "rho_full (0:128)")]:
        m = retrieval_metrics(enc_ru[key], enc_en[key])
        print(fmt_metrics(title, m))
        m_proc = orthogonal_procrustes_eval(enc_ru[key], enc_en[key], train_ratio=0.6)
        print(f"    -> + Orthogonal Procrustes (held-out 40%): R@1={m_proc['R@1']*100:5.1f}% R@5={m_proc['R@5']*100:5.1f}% AUROC={m_proc['AUROC']:.3f}")
    print()

    # ------------------------------------------------------------------
    # TEST 2: Спектральная диагностика (Теорема 2) + SIGReg
    # ------------------------------------------------------------------
    print("--- TEST 2: Spectral Diagnostics (Theorem 2) & SIGReg (Epps-Pulley) ---")
    corpus = collect_corpus_texts()
    enc_corp = encode_texts(corpus, encoder, tokenizer, device)
    spec = spectral_diagnostics(enc_corp["cells_all"])
    print(f"  Cells analyzed       : {spec['num_cells']}")
    print(f"  Intra-cell rk_eff    : mean={spec['rk_eff_mean']:.2f} (p10={spec['rk_eff_p10']:.2f}, p90={spec['rk_eff_p90']:.2f}) / 8.0")
    print(f"  Channel energy split : sem(0:96)={spec['energy_sem_pct']:.1f}% | syn(96:112)={spec['energy_syn_pct']:.1f}% | pos(112:128)={spec['energy_pos_pct']:.1f}%")
    print(f"  Global eff_dim (0:96): {spec['eff_dim_96']:.2f} / 96.0  (top1={spec['top1_var_pct']:.1f}%, top5={spec['top5_var_pct']:.1f}%, top16={spec['top16_var_pct']:.1f}%)")
    print(f"  Global eff_dim (rho) : {spec['eff_dim_rho']:.2f} / {min(spec['num_cells'], 9216)}")
    print(f"  Mean rand cell Sim_Gr: {spec['mean_rand_cell_sim']:.4f}  (0.0 = orthogonal/isotropic, >0.5 = narrow cone)")
    print(f"  Normalized eigengaps : delta(1->2)={spec['eigengap_1_2_norm']:.4f} | delta(8->9)={spec['eigengap_8_9_norm']:.4f}")
    print(f"  SIGReg (Epps-Pulley) : real={spec['sigreg_real']:.6f} vs N(0,I)={spec['sigreg_gauss_ref']:.6f} (ratio={spec['sigreg_ratio']:.2f}x)")


if __name__ == "__main__":
    main()
