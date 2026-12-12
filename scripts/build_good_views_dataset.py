"""
Сборка компактного датасета фразовых Good Views (переводы RU<->EN, CS<->EN + перефразировки)
для Phase 1 Alt (JEPA / Platonic Alignment) в режиме streaming (без скачивания гигабайтов).

Результат:
  C:\\Experiments\\BEBLaDII\\BEBLaDII-planС-Phase1-Data\\data\\good_views_pairs.parquet
  Колонки: text_a, text_b, lang_pair, source
"""

import argparse
import re
from pathlib import Path
from typing import Dict, List

import pandas as pd
from datasets import load_dataset

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "BEBLaDII-planС-Phase1-Data" / "data" / "good_views_pairs.parquet"

URL_RE = re.compile(r"https?://|www\.", re.IGNORECASE)


def is_clean_text(s: str, min_len: int = 18, max_len: int = 220) -> bool:
    if not s:
        return False
    s = s.strip()
    if len(s) < min_len or len(s) > max_len:
        return False
    if URL_RE.search(s):
        return False
    # Должна быть хотя бы половина букв/пробелов (отсеиваем таблицы, код и мусор)
    alpha = sum(ch.isalpha() for ch in s)
    if alpha < len(s) * 0.55:
        return False
    return True


def collect_opus100(config: str, lang_a: str, lang_b: str, limit: int) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    print(f"[OPUS-100] Streaming {config} (target={limit})...", flush=True)
    try:
        ds = load_dataset("Helsinki-NLP/opus-100", config, split="train", streaming=True)
        seen = set()
        for ex in ds:
            tr = ex.get("translation", {})
            a = str(tr.get(lang_a, "")).strip()
            b = str(tr.get(lang_b, "")).strip()
            if not (is_clean_text(a) and is_clean_text(b)):
                continue
            # Отсекаем явные рассинхроны по длине (перевод не может быть в 3 раза короче/длиннее)
            ratio = len(a) / max(len(b), 1)
            if ratio < 0.4 or ratio > 2.5:
                continue
            if a.lower() == b.lower():
                continue
            key = (a.lower(), b.lower())
            if key in seen:
                continue
            seen.add(key)
            rows.append({"text_a": a, "text_b": b, "lang_pair": f"{lang_a}-{lang_b}", "source": f"opus100_{config}"})
            if len(rows) >= limit:
                break
    except Exception as e:
        print(f"  [Warning] opus-100 {config} failed: {e}", flush=True)
    print(f"  -> collected {len(rows)} pairs from opus-100/{config}", flush=True)
    return rows


def collect_paws_en(limit: int) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    print(f"[PAWS-EN] Loading labeled_final paraphrases (target={limit})...", flush=True)
    try:
        ds = load_dataset("google-research-datasets/paws", "labeled_final", split="train", streaming=True)
        for ex in ds:
            if int(ex.get("label", 0)) != 1:
                continue
            a = str(ex.get("sentence1", "")).strip()
            b = str(ex.get("sentence2", "")).strip()
            if not (is_clean_text(a) and is_clean_text(b)):
                continue
            if a.lower() == b.lower():
                continue
            rows.append({"text_a": a, "text_b": b, "lang_pair": "en-en", "source": "paws_en"})
            if len(rows) >= limit:
                break
    except Exception as e:
        print(f"  [Warning] paws_en failed: {e}", flush=True)
    print(f"  -> collected {len(rows)} pairs from paws_en", flush=True)
    return rows


def collect_ru_paraphraser(limit: int) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    print(f"[RU-Paraphraser] Loading positive paraphrases (target={limit})...", flush=True)
    try:
        ds = load_dataset("merionum/ru_paraphraser", split="train", streaming=True)
        for ex in ds:
            # class == "1" (точные перефразы) или "0" (близкие); берём строго "1"
            cls = str(ex.get("class", "")).strip()
            if cls != "1":
                continue
            a = str(ex.get("text_1", "")).strip()
            b = str(ex.get("text_2", "")).strip()
            if not (is_clean_text(a) and is_clean_text(b)):
                continue
            if a.lower() == b.lower():
                continue
            rows.append({"text_a": a, "text_b": b, "lang_pair": "ru-ru", "source": "ru_paraphraser"})
            if len(rows) >= limit:
                break
    except Exception as e:
        print(f"  [Warning] ru_paraphraser failed: {e}", flush=True)
    print(f"  -> collected {len(rows)} pairs from ru_paraphraser", flush=True)
    return rows


def main():
    p = argparse.ArgumentParser(description="Build good_views_pairs.parquet for Phase 1 Alt")
    p.add_argument("--out", type=str, default=str(DEFAULT_OUT))
    p.add_argument("--n_en_ru", type=int, default=30000)
    p.add_argument("--n_cs_en", type=int, default=20000)
    p.add_argument("--n_paws_en", type=int, default=15000)
    p.add_argument("--n_ru_para", type=int, default=5000)
    args = p.parse_args()

    all_rows: List[Dict[str, str]] = []
    all_rows.extend(collect_opus100("en-ru", "en", "ru", args.n_en_ru))
    all_rows.extend(collect_opus100("cs-en", "cs", "en", args.n_cs_en))
    all_rows.extend(collect_paws_en(args.n_paws_en))
    all_rows.extend(collect_ru_paraphraser(args.n_ru_para))

    df = pd.DataFrame(all_rows)
    if len(df) == 0:
        raise RuntimeError("No pairs collected!")
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    print(f"\nSaved {len(df)} pairs -> {out_path} ({out_path.stat().st_size / (1024 * 1024):.2f} MB)")
    print("Breakdown by source:")
    print(df["source"].value_counts().to_string())
    print("\nSample 10 pairs:")
    for _, r in df.head(10).iterrows():
        print(f"  [{r['lang_pair']}] {r['text_a'][:65]}  <->  {r['text_b'][:65]}")


if __name__ == "__main__":
    main()
