"""
Построение многотокенного многоязычного словаря синонимов и переводов (RU / EN / CS)
для Phase 1 Alt v3 с помощью центрированного `paraphrase-multilingual-MiniLM-L12-v2`.

В отличие от `tekken_synonym_pairs.pt` (только 1-токенные слова с ведущим пробелом),
этот датасет включает реальные многотокенные слова (1–6 токенов Tekken), включая
русские и чешские слова (`пёс`, `собака`, `врач`, `огонь`, `пламя`, `pes`, `oheň`, ...).

Результат:
  C:\\Experiments\\BEBLaDII\\BEBLaDII-planС-Phase1-Data\\data\\word_synonym_pairs.parquet
  Колонки: word_a, word_b, lang_a, lang_b, sim, pair_type
"""

import argparse
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DEFAULT_OUT = ROOT / "BEBLaDII-plan\u0421-Phase1-Data" / "data" / "word_synonym_pairs.parquet"
GOOD_VIEWS_PATH = ROOT / "BEBLaDII-plan\u0421-Phase1-Data" / "data" / "good_views_pairs.parquet"
PHASE6_DIR = ROOT / "BEBLaDII-planB-Phase6-Data" / "phase 6" / "data"
HF_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

RU_WORD_RE = re.compile(r"[а-яА-ЯёЁ]{3,22}")
LAT_WORD_RE = re.compile(r"[A-Za-zÁČĎÉĚÍŇÓŘŠŤÚŮÝŽáčďéěíňóřšťúůýž]{3,22}")
CS_DIACRITICS = set("áčďéěíňóřšťúůýž")

STOP_RU = {
    "это", "как", "так", "или", "что", "для", "при", "его", "она", "они", "оно", "был", "была", "были",
    "быть", "все", "всё", "еще", "ещё", "уже", "нет", "даже", "если", "тоже", "только", "чтобы", "когда",
    "после", "перед", "между", "через", "очень", "можно", "нужно", "этого", "этом", "этой", "этих", "также",
    "который", "которая", "которые", "которого", "которой", "которых", "будет", "будут", "более", "менее",
}
STOP_EN = {
    "the", "and", "for", "that", "this", "with", "from", "are", "was", "were", "have", "has", "had",
    "not", "but", "you", "your", "they", "their", "them", "she", "her", "his", "him", "its", "our",
    "out", "all", "can", "will", "would", "could", "should", "about", "which", "when", "where", "what",
    "who", "how", "why", "into", "over", "after", "before", "been", "being", "than", "then", "also",
    "more", "most", "some", "such", "only", "very", "just", "there", "here", "these", "those", "other",
}
STOP_CS = {
    "jako", "jsou", "byl", "byla", "bylo", "byly", "být", "pro", "při", "před", "pod", "nad", "mezi",
    "přes", "nebo", "ale", "tak", "také", "taky", "jen", "už", "ještě", "když", "kde", "kdo", "jak",
    "což", "aby", "proto", "protože", "však", "tedy", "než", "není", "jsme", "jste", "jsem", "může",
    "který", "která", "které", "kterých", "tento", "tato", "toto", "tyto", "jeho", "její", "jejich",
}


def collect_multilingual_vocab(
    max_ru: int = 18000,
    max_en: int = 18000,
    max_cs: int = 12000,
    min_freq: int = 3,
    phase6_rows: int = 60000,
) -> List[Tuple[str, str]]:
    """Собирает частотный словарь целых слов (word, lang) из локальных датасетов."""
    ru_cnt: Counter = Counter()
    en_cnt: Counter = Counter()
    cs_cnt: Counter = Counter()

    def count_texts(texts: List[str], lang: str):
        if lang == "ru":
            for t in texts:
                for w in RU_WORD_RE.findall(str(t)):
                    wl = w.lower()
                    if wl not in STOP_RU:
                        ru_cnt[wl] += 1
        elif lang == "en":
            for t in texts:
                for w in LAT_WORD_RE.findall(str(t)):
                    wl = w.lower()
                    if wl.isascii() and wl not in STOP_EN:
                        en_cnt[wl] += 1
        elif lang == "cs":
            for t in texts:
                for w in LAT_WORD_RE.findall(str(t)):
                    wl = w.lower()
                    if wl not in STOP_CS:
                        cs_cnt[wl] += 1

    # 1. good_views_pairs.parquet
    if GOOD_VIEWS_PATH.exists():
        df = pd.read_parquet(GOOD_VIEWS_PATH)
        for src, grp in df.groupby("source"):
            ta = grp["text_a"].dropna().tolist()
            tb = grp["text_b"].dropna().tolist()
            if src == "opus100_en-ru":
                count_texts(ta, "en")
                count_texts(tb, "ru")
            elif src == "opus100_cs-en":
                count_texts(ta, "cs")
                count_texts(tb, "en")
            elif src == "paws_en":
                count_texts(ta, "en")
                count_texts(tb, "en")
            elif src == "ru_paraphraser":
                count_texts(ta, "ru")
                count_texts(tb, "ru")
        print(f"[Vocab] After good_views: ru={len(ru_cnt)} en={len(en_cnt)} cs={len(cs_cnt)}", flush=True)

    # 2. data_culturax_cs.parquet (для богатого чешского словаря)
    cs_path = PHASE6_DIR / "data_culturax_cs.parquet"
    if cs_path.exists():
        df_cs = pd.read_parquet(cs_path)
        col = next((c for c in ["text", "A", "Q"] if c in df_cs.columns), df_cs.columns[0])
        count_texts(df_cs[col].dropna().iloc[:phase6_rows].tolist(), "cs")
        print(f"[Vocab] After culturax_cs: cs={len(cs_cnt)}", flush=True)

    # 3. train_phase6.parquet (для богатого RU/EN словаря)
    p6_path = PHASE6_DIR / "train_phase6.parquet"
    if p6_path.exists():
        df_p6 = pd.read_parquet(p6_path)
        cols = [c for c in ["Q", "A", "text"] if c in df_p6.columns]
        sample = df_p6.iloc[:phase6_rows]
        for c in cols:
            texts = sample[c].dropna().tolist()
            for t in texts:
                s = str(t)
                for w in RU_WORD_RE.findall(s):
                    wl = w.lower()
                    if wl not in STOP_RU:
                        ru_cnt[wl] += 1
                for w in LAT_WORD_RE.findall(s):
                    wl = w.lower()
                    if wl.isascii() and wl not in STOP_EN:
                        en_cnt[wl] += 1
        print(f"[Vocab] After train_phase6: ru={len(ru_cnt)} en={len(en_cnt)}", flush=True)

    # Отбираем топ-слова по частоте
    ru_words = [w for w, c in ru_cnt.most_common() if c >= min_freq][:max_ru]
    en_words = [w for w, c in en_cnt.most_common() if c >= min_freq][:max_en]
    # Для чешского исключаем чистые английские слова, которые чаще встречаются в EN (если нет диакритики)
    cs_words = []
    for w, c in cs_cnt.most_common():
        if c < min_freq:
            break
        has_diac = any(ch in CS_DIACRITICS for ch in w)
        if not has_diac and en_cnt.get(w, 0) > c * 2:
            continue
        cs_words.append(w)
        if len(cs_words) >= max_cs:
            break

    # Дедупликация: приоритет RU -> CS (с диакритикой или cs) -> EN
    seen = set()
    vocab: List[Tuple[str, str]] = []
    for lang, wlist in [("ru", ru_words), ("en", en_words), ("cs", cs_words)]:
        for w in wlist:
            if w not in seen:
                seen.add(w)
                vocab.append((w, lang))

    print(
        f"[Vocab] Final unique words: total={len(vocab)} "
        f"(ru={sum(1 for _, l in vocab if l=='ru')}, "
        f"en={sum(1 for _, l in vocab if l=='en')}, "
        f"cs={sum(1 for _, l in vocab if l=='cs')})",
        flush=True,
    )
    return vocab


@torch.no_grad()
def encode_words_centered(words: List[str], device: torch.device, batch_size: int = 512) -> torch.Tensor:
    try:
        tok = AutoTokenizer.from_pretrained(HF_MODEL, local_files_only=True)
        mdl = AutoModel.from_pretrained(HF_MODEL, local_files_only=True).to(device).eval()
    except Exception:
        tok = AutoTokenizer.from_pretrained(HF_MODEL)
        mdl = AutoModel.from_pretrained(HF_MODEL).to(device).eval()

    embs = []
    t0 = time.time()
    n = len(words)
    for start in range(0, n, batch_size):
        batch = words[start : start + batch_size]
        enc = tok(batch, padding=True, truncation=True, max_length=16, return_tensors="pt").to(device)
        out = mdl(**enc).last_hidden_state.float()
        mask = enc["attention_mask"].unsqueeze(-1).float()
        pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        embs.append(F.normalize(pooled, p=2, dim=-1).cpu())
        if (start // batch_size) % 25 == 0:
            print(f"  Encoded {min(start + batch_size, n)}/{n} ({time.time() - t0:.1f}s)", flush=True)

    Z = torch.cat(embs, dim=0)
    mu = Z.mean(dim=0, keepdim=True)
    return F.normalize(Z - mu, p=2, dim=-1)


def is_trivial_same_lang_morph(w1: str, w2: str, l1: str, l2: str) -> bool:
    """Отсеивает тривиальные словоформы одного корня внутри одного языка (собака/собаки, dog/dogs)."""
    if l1 != l2:
        return False
    min_len = min(len(w1), len(w2))
    if min_len >= 4 and w1[:4] == w2[:4]:
        return True
    if min_len == 3 and (w1.startswith(w2) or w2.startswith(w1)):
        return True
    return False


def build_word_pairs(
    vocab: List[Tuple[str, str]],
    Z: torch.Tensor,
    top_k: int = 10,
    sim_cross: float = 0.78,
    sim_intra: float = 0.80,
    block_size: int = 2048,
) -> pd.DataFrame:
    N = len(vocab)
    words = [w for w, _ in vocab]
    langs = [l for _, l in vocab]
    Z_f = Z.float()
    Z_T = Z_f.T

    seen_pairs = set()
    rows = []
    t0 = time.time()

    for start in range(0, N, block_size):
        end = min(start + block_size, N)
        sims = Z_f[start:end] @ Z_T  # (B, N)
        vals, idxs = torch.topk(sims, k=min(top_k + 6, N), dim=1)
        vals_np = vals.numpy()
        idxs_np = idxs.numpy()

        for row_i in range(end - start):
            i = start + row_i
            wi, li = words[i], langs[i]
            added = 0
            for j, s in zip(idxs_np[row_i], vals_np[row_i]):
                j = int(j)
                if i == j:
                    continue
                wj, lj = words[j], langs[j]
                is_cross = (li != lj)
                thr = sim_cross if is_cross else sim_intra
                if s < thr:
                    break
                if is_trivial_same_lang_morph(wi, wj, li, lj):
                    continue
                key = (i, j) if i < j else (j, i)
                if key in seen_pairs:
                    continue
                seen_pairs.add(key)
                rows.append({
                    "word_a": wi,
                    "word_b": wj,
                    "lang_a": li,
                    "lang_b": lj,
                    "sim": round(float(s), 4),
                    "pair_type": "cross_lang" if is_cross else "intra_lang",
                })
                added += 1
                if added >= top_k:
                    break

        if (start // block_size) % 5 == 0:
            print(f"  Matched {end}/{N} | pairs={len(rows)} ({time.time() - t0:.1f}s)", flush=True)

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default=str(DEFAULT_OUT))
    parser.add_argument("--max-ru", type=int, default=18000)
    parser.add_argument("--max-en", type=int, default=18000)
    parser.add_argument("--max-cs", type=int, default=12000)
    parser.add_argument("--min-freq", type=int, default=3)
    parser.add_argument("--sim-cross", type=float, default=0.78)
    parser.add_argument("--sim-intra", type=float, default=0.80)
    parser.add_argument("--top-k", type=int, default=8)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Build Multilingual Word Synonym Pairs | device={device} ===", flush=True)

    vocab = collect_multilingual_vocab(
        max_ru=args.max_ru, max_en=args.max_en, max_cs=args.max_cs, min_freq=args.min_freq
    )
    Z = encode_words_centered([w for w, _ in vocab], device=device)
    df = build_word_pairs(
        vocab, Z, top_k=args.top_k, sim_cross=args.sim_cross, sim_intra=args.sim_intra
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    size_mb = out_path.stat().st_size / (1024 * 1024)

    print(f"\n[Saved] {out_path} ({size_mb:.2f} MB) | total pairs={len(df)}", flush=True)
    print("\nBreakdown by pair_type:")
    print(df["pair_type"].value_counts().to_string())
    print("\nBreakdown by lang pair:")
    lp = df.apply(lambda r: "-".join(sorted([r["lang_a"], r["lang_b"]])), axis=1)
    print(lp.value_counts().to_string())

    print("\nSpot-check probe words:")
    for probe in ["пёс", "собака", "dog", "pes", "врач", "doctor", "огонь", "пламя"]:
        sub = df[(df["word_a"] == probe) | (df["word_b"] == probe)].sort_values("sim", ascending=False).head(6)
        partners = [
            f"{r['word_b'] if r['word_a']==probe else r['word_a']}({r['sim']:.2f})"
            for _, r in sub.iterrows()
        ]
        print(f"  {probe:10s} -> {', '.join(partners) if partners else '(none)'}")


if __name__ == "__main__":
    main()
