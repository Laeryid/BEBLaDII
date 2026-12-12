"""
Оффлайн-построение графа синонимов и переводов словаря Tekken (131 072 токенов)
с помощью центрированного `paraphrase-multilingual-MiniLM-L12-v2`.

Результат:
  C:\\Experiments\\BEBLaDII\\BEBLaDII-planС-Phase1-Data\\data\\tekken_synonym_pairs.pt
  Содержит:
    - token_a (int32): [M]
    - token_b (int32): [M]
    - sim (float16):   [M]  (центрированный косинус paraphrase-MiniLM)
    - candidate_ids (int32): [K]  (все отобранные содержательные токены)
    - meta (dict)
"""

import argparse
import re
import sys
import time
from pathlib import Path
from typing import List, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from storage.components.tokenizer import get_tokenizer

DEFAULT_OUT = ROOT / "BEBLaDII-planС-Phase1-Data" / "data" / "tekken_synonym_pairs.pt"
HF_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# Только буквы (латиница + чешские/европейские диакритики + кириллица), длина >= 3
WORD_RE = re.compile(r"^[A-Za-zÀ-ÖØ-öø-ÿĀ-žА-Яа-яЁёІіЇїЄєҐґ]{3,28}$")


def select_word_tokens(tokenizer, min_id: int = 1000) -> Tuple[List[int], List[str], List[str]]:
    """
    Отбирает содержательные буквенные слова из словаря Tekken (id >= min_id).
    Предпочтение отдаётся целым словам (в Tekken/BPE целое слово начинается с пробела,
    но берём также слова с заглавной/строчной буквы, фильтруя мусор и короткие осколки).
    """
    vocab_size = len(tokenizer)
    cand_ids: List[int] = []
    cand_texts: List[str] = []
    cand_lowers: List[str] = []

    for tid in range(min_id, vocab_size):
        raw = tokenizer.decode([tid], skip_special_tokens=False)
        # Отсекаем токены с символом замены или переводами строк
        if "\ufffd" in raw or "\n" in raw or "\r" in raw or "\t" in raw:
            continue
        stripped = raw.strip()
        if not WORD_RE.match(stripped):
            continue
        # В BPE-словаре Tekken целые слова начинаются с ведущего пробела;
        # отбрасываем суффиксы/обломки середины слова без пробела (иначе MiniLM даёт шум).
        if not raw.startswith(" "):
            continue
        cand_ids.append(tid)
        cand_texts.append(stripped)
        cand_lowers.append(stripped.lower())

    return cand_ids, cand_texts, cand_lowers


@torch.no_grad()
def encode_words_centered(
    words: List[str],
    device: torch.device,
    batch_size: int = 512,
) -> torch.Tensor:
    try:
        tok = AutoTokenizer.from_pretrained(HF_MODEL, local_files_only=True)
        mdl = AutoModel.from_pretrained(HF_MODEL, local_files_only=True).to(device).eval()
    except Exception:
        tok = AutoTokenizer.from_pretrained(HF_MODEL)
        mdl = AutoModel.from_pretrained(HF_MODEL).to(device).eval()

    embs_list = []
    t0 = time.time()
    n = len(words)
    for start in range(0, n, batch_size):
        batch = words[start : start + batch_size]
        enc = tok(batch, padding=True, truncation=True, max_length=16, return_tensors="pt").to(device)
        out = mdl(**enc).last_hidden_state.float()
        mask = enc["attention_mask"].unsqueeze(-1).float()
        pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        embs_list.append(F.normalize(pooled, p=2, dim=-1).cpu())
        if (start // batch_size) % 30 == 0:
            done = min(start + batch_size, n)
            print(f"  Encoded {done}/{n} words ({time.time() - t0:.1f}s)", flush=True)

    Z = torch.cat(embs_list, dim=0)  # (N, 384)
    # Удаляем глобальный конус (центрирование + повторная L2-нормировка)
    mu = Z.mean(dim=0, keepdim=True)
    Z_ctr = F.normalize(Z - mu, p=2, dim=-1)
    return Z_ctr


def build_pairs(
    cand_ids: List[int],
    cand_lowers: List[str],
    Z: torch.Tensor,
    top_k: int = 12,
    sim_threshold: float = 0.72,
    block_size: int = 2048,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Блочный поиск top-k ближайших соседей с sim >= sim_threshold.
    Исключает:
      - самого себя (i == j)
      - тривиальные дубли по регистру (lower_a == lower_b)
      - слишком тривиальные префиксные дубли одинакового слова с разницей в 1 символ (опционально оставляем, но
        приоритетно дедуплицируем направленные пары (min, max)).
    """
    N = Z.shape[0]
    Z_f = Z.float()
    Z_T = Z_f.T  # (D, N)

    pairs_a: List[int] = []
    pairs_b: List[int] = []
    pairs_sim: List[float] = []
    seen = set()

    t0 = time.time()
    for start in range(0, N, block_size):
        end = min(start + block_size, N)
        sim_block = Z_f[start:end] @ Z_T  # (B, N)
        # Зануляем диагональ
        ar = torch.arange(end - start)
        sim_block[ar, start + ar] = -1.0

        vals, idxs = torch.topk(sim_block, k=top_k + 4, dim=1)
        vals_l = vals.tolist()
        idxs_l = idxs.tolist()

        for local_i in range(end - start):
            i = start + local_i
            tid_a = cand_ids[i]
            low_a = cand_lowers[i]
            kept = 0
            for v, j in zip(vals_l[local_i], idxs_l[local_i]):
                if v < sim_threshold:
                    break
                if cand_lowers[j] == low_a:
                    continue
                tid_b = cand_ids[j]
                key = (tid_a, tid_b) if tid_a < tid_b else (tid_b, tid_a)
                if key in seen:
                    continue
                seen.add(key)
                pairs_a.append(key[0])
                pairs_b.append(key[1])
                pairs_sim.append(float(v))
                kept += 1
                if kept >= top_k:
                    break

        if (start // block_size) % 10 == 0:
            print(f"  Indexed {end}/{N} tokens -> {len(pairs_a)} pairs ({time.time() - t0:.1f}s)", flush=True)

    return (
        torch.tensor(pairs_a, dtype=torch.int32),
        torch.tensor(pairs_b, dtype=torch.int32),
        torch.tensor(pairs_sim, dtype=torch.float16),
    )


def main():
    p = argparse.ArgumentParser(description="Build Tekken synonym/translation graph via centered paraphrase-MiniLM")
    p.add_argument("--out", type=str, default=str(DEFAULT_OUT))
    p.add_argument("--top_k", type=int, default=8)
    p.add_argument("--sim_threshold", type=float, default=0.78)
    p.add_argument("--batch_size", type=int, default=512)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Build Tekken Synonym/Translation Graph | device={device} ===", flush=True)

    tokenizer = get_tokenizer()
    cand_ids, cand_texts, cand_lowers = select_word_tokens(tokenizer, min_id=1000)
    print(f"Selected {len(cand_ids)} word tokens from {len(tokenizer)} Tekken vocab.", flush=True)

    Z_ctr = encode_words_centered(cand_texts, device=device, batch_size=args.batch_size)
    tok_a, tok_b, sims = build_pairs(
        cand_ids,
        cand_lowers,
        Z_ctr,
        top_k=args.top_k,
        sim_threshold=args.sim_threshold,
    )

    unique_toks = torch.unique(torch.cat([tok_a, tok_b])).numel()
    print(f"\nBuilt {len(tok_a)} unique pairs covering {unique_toks} distinct Tekken tokens (sim >= {args.sim_threshold}).")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "token_a": tok_a,
        "token_b": tok_b,
        "sim": sims,
        "candidate_ids": torch.tensor(cand_ids, dtype=torch.int32),
        "meta": {
            "teacher": HF_MODEL,
            "centered": True,
            "top_k": args.top_k,
            "sim_threshold": args.sim_threshold,
            "num_candidates": len(cand_ids),
            "num_pairs": int(len(tok_a)),
            "num_covered_tokens": int(unique_toks),
        },
    }
    torch.save(payload, out_path)
    print(f"Saved: {out_path} ({out_path.stat().st_size / (1024 * 1024):.2f} MB)\n")

    # Визуальная проверка: 35 случайных пар
    print("=== Sample 35 random synonym/translation pairs ===")
    g = torch.Generator().manual_seed(42)
    sample_idx = torch.randperm(len(tok_a), generator=g)[:35].tolist()
    for idx in sample_idx:
        ta = int(tok_a[idx].item())
        tb = int(tok_b[idx].item())
        s = float(sims[idx].item())
        wa = tokenizer.decode([ta]).strip()
        wb = tokenizer.decode([tb]).strip()
        print(f"  {wa:<20s} <-> {wb:<20s} | sim={s:.3f} (ids: {ta}, {tb})")


if __name__ == "__main__":
    main()
