# %% [markdown]
# # Phase 1 Alt v2: Warm-Start Pure Good-View JEPA (Encoder Phase 1 + Decoder Phase 2)
#
# Совместное дообучение `GrassmannianEncoder` (Phase 1) и `GrassmannianDecoder` (Phase 2)
# с сохранением 100% архитектуры и переходом на чистые *Good Views*:
# - **Поток 1:** обычные тексты (`WordAwareElasticChunker` + шум и $\mathcal{O}(8)$-вращения Фазы 2 + `.detach()` на `NoiseRadarHead` + геометрия Фазы 1).
# - **Поток 2:** фразовые *good views* из `good_views_pairs.parquet` (RU↔EN, CS↔EN, перефразы) — симметричный Grassmannian InfoNCE строго на `0:96`.
# - **Поток 3:** словарные обёрточные конструкции из `tekken_synonym_pairs.pt` (синонимы/переводы целых слов Tekken) + непарные случайные токены из всего 131K словаря (`--rand-wrap-size`) при `noise=0`.

# %% 0. Импорты и базовые пути
from __future__ import annotations

import argparse
import copy
import dataclasses
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


def _resolve_project_root() -> Path:
    if "__file__" in globals():
        cand = Path(__file__).resolve().parents[2]
        if (cand / "storage" / "components").exists():
            return cand
    for p in (Path("/kaggle/working/BEBLaDII"), Path("/content/BEBLaDII"), Path.cwd()):
        if (p / "storage" / "components").exists():
            return p
    return Path.cwd()


PROJECT_ROOT = _resolve_project_root()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from storage.components.decoder import get_decoder
from storage.components.encoder import get_encoder
from storage.components.plan_c_layers import WordAwareElasticChunker, clamp_to_unit_ball
from storage.components.tokenizer import get_tokenizer
from scripts.eval_jepa_platonic_alignment import (
    EN_SYNONYMS,
    PARAPHRASE_TRIPLETS,
    RU_EN_PAIRS,
    RU_SYNONYMS,
    encode_texts as eval_encode_texts,
    retrieval_metrics,
    spectral_diagnostics,
)


# %% 1. Секреты (Kaggle / Colab) и конфигурация окружения + GCS / W&B
def _gcs_cmd(subcmd: str, *args: str) -> List[str]:
    if shutil.which("gsutil"):
        return ["gsutil", subcmd, *args]
    return ["gcloud", "storage", subcmd, *args]


def setup_kaggle_secrets(is_kaggle: bool) -> None:
    if not is_kaggle:
        return
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore

        client = UserSecretsClient()
        if not os.environ.get("WANDB_API_KEY", "").strip():
            try:
                val = client.get_secret("WANDB_API_KEY")
                if val and val.strip():
                    os.environ["WANDB_API_KEY"] = val.strip()
                    print("[Kaggle Secrets] WANDB_API_KEY загружен.", flush=True)
            except Exception:
                pass
        if not os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", "").strip():
            try:
                sa_json = client.get_secret("GCP_SA_JSON")
                if sa_json and sa_json.strip():
                    sa_path = "/tmp/gcp_sa.json"
                    with open(sa_path, "w", encoding="utf-8") as f:
                        f.write(sa_json.strip())
                    os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = sa_path
                    subprocess.run(
                        ["gcloud", "auth", "activate-service-account", f"--key-file={sa_path}"],
                        capture_output=True,
                        text=True,
                    )
                    print("[Kaggle Secrets] GCP Service Account активирован.", flush=True)
            except Exception:
                pass
    except Exception:
        pass


def setup_colab_secrets(is_colab: bool) -> None:
    if not is_colab:
        return
    if not os.environ.get("WANDB_API_KEY", "").strip():
        for key_path in ("/tmp/wandb_key.txt", "/content/wandb_key.txt"):
            if os.path.exists(key_path):
                val = Path(key_path).read_text(encoding="utf-8").strip()
                if val:
                    os.environ["WANDB_API_KEY"] = val
                    print(f"[Colab Secrets] WANDB_API_KEY загружен из {key_path}.", flush=True)
                    break
    if not os.environ.get("WANDB_API_KEY", "").strip():
        try:
            from google.colab import userdata  # type: ignore

            val = userdata.get("WANDB_API_KEY")
            if val and val.strip():
                os.environ["WANDB_API_KEY"] = val.strip()
                print("[Colab Secrets] WANDB_API_KEY загружен из google.colab.userdata.", flush=True)
        except Exception:
            pass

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
                Path(sa_path).write_text(gcp_env, encoding="utf-8")
    if sa_path and os.path.exists(sa_path):
        os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = sa_path
        res = subprocess.run(
            ["gcloud", "auth", "activate-service-account", f"--key-file={sa_path}"],
            capture_output=True,
            text=True,
        )
        if res.returncode == 0:
            print(f"[Colab Secrets] GCP Service Account активирован ({sa_path}).", flush=True)


def resolve_file_path(filename: str, candidates: List[str], search_roots: List[str]) -> str:
    for c in candidates:
        if c and os.path.exists(c):
            return c
    base = os.path.basename(filename)
    for root in search_roots:
        if not root or not os.path.isdir(root):
            continue
        for hit in Path(root).rglob(base):
            if hit.is_file():
                return str(hit)
    return ""


def sync_to_gcs(local_path: str, gcs_dir: str) -> bool:
    if not gcs_dir or not os.path.exists(local_path):
        return False
    dst = gcs_dir.rstrip("/") + "/" + os.path.basename(local_path)
    res = subprocess.run(_gcs_cmd("cp", local_path, dst), capture_output=True, text=True)
    if res.returncode == 0:
        print(f"[GCS Sync] OK -> {dst}", flush=True)
        return True
    print(f"[GCS Sync Warning] Failed {dst}: {res.stderr.strip()}", flush=True)
    return False


def find_latest_checkpoint(checkpoint_dir: str, gcs_dir: str = "") -> str:
    """Ищет последний чекпоинт phase1_alt_v3_step_*.pt локально или в GCS."""
    step_re = re.compile(r"phase1_alt_v3_(?:final_)?step_(\d+)\.pt$")

    def _pick_latest(paths: List[str]) -> Tuple[int, str]:
        best_s, best_p = -1, ""
        for p in paths:
            m = step_re.search(os.path.basename(p))
            if m and int(m.group(1)) > best_s:
                best_s, best_p = int(m.group(1)), p
        return best_s, best_p

    local_files = [str(p) for p in Path(checkpoint_dir).glob("phase1_alt_v3_*.pt")] if os.path.isdir(checkpoint_dir) else []
    local_step, local_best = _pick_latest(local_files)

    gcs_step, gcs_best = -1, ""
    if gcs_dir:
        try:
            ls = subprocess.run(
                _gcs_cmd("ls", gcs_dir.rstrip("/") + "/phase1_alt_v3_*.pt"),
                capture_output=True,
                text=True,
            )
            if ls.returncode == 0:
                uris = [ln.strip() for ln in ls.stdout.splitlines() if ln.strip().endswith(".pt")]
                gcs_step, gcs_best = _pick_latest(uris)
        except Exception as e:
            print(f"[GCS Resume Warning] {e}", flush=True)

    if gcs_step > local_step and gcs_best:
        Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
        dst = str(Path(checkpoint_dir) / os.path.basename(gcs_best))
        print(f"[GCS Resume] Скачивание {gcs_best} -> {dst}...", flush=True)
        dl = subprocess.run(_gcs_cmd("cp", gcs_best, dst), capture_output=True, text=True)
        if dl.returncode == 0 and os.path.exists(dst):
            return dst
    return local_best


@dataclasses.dataclass
class Phase1AltEnvConfig:
    is_colab: bool
    is_kaggle: bool
    project_root: str
    output_dir: str
    checkpoint_dir: str
    train_data_paths: List[str]
    val_data_path: str
    good_views_path: str
    word_syn_path: str
    synonym_pairs_path: str
    stopwords_path: str
    encoder_weights_path: str
    decoder_weights_path: str
    gcs_checkpoints_dir: str
    wandb_mode: str
    device: torch.device
    use_amp: bool
    amp_dtype: torch.dtype
    keep_local_ckpts: bool

    @classmethod
    def detect(
        cls,
        override_gcs_dir: str = "",
        override_wandb: str = "auto",
    ) -> "Phase1AltEnvConfig":
        # ВАЖНО: is_colab проверяется строго ДО is_kaggle (в Colab тоже существует /kaggle)
        is_colab = ("COLAB_RELEASE_TAG" in os.environ) or ("COLAB_GPU" in os.environ) or os.path.exists("/content")
        is_kaggle = (not is_colab) and (("KAGGLE_KERNEL_RUN_TYPE" in os.environ) or os.path.exists("/kaggle/working"))
        setup_colab_secrets(is_colab)
        setup_kaggle_secrets(is_kaggle)

        root = str(PROJECT_ROOT)
        gcs_dir = override_gcs_dir or "gs://bebladii-weigths-us/planC/Phase1_Alt_JEPA_v3/checkpoints/"

        if is_colab:
            output_dir = "/content/output_phase1_alt"
            checkpoint_dir = "/content/checkpoints/phase1_alt"
            roots = ["/content/data/phase1", "/content/data/phase2", "/content/data", "/content", root]
            keep_local = False
        elif is_kaggle:
            output_dir = "/kaggle/working/output_phase1_alt"
            checkpoint_dir = "/kaggle/working/checkpoints/phase1_alt"
            roots = [
                "/kaggle/input/datasets/bogdanbuliakov/bebladii-planc-phase1-data",
                "/kaggle/input/bebladii-planc-phase1-data",
                "/kaggle/input/datasets/bogdanbuliakov/bebladii-planc-phase2-data",
                "/kaggle/input/bebladii-planc-phase2-data",
                "/kaggle/input",
                root,
            ]
            keep_local = True
        else:
            output_dir = str(PROJECT_ROOT / "experiments" / "phase 1 alt" / "output")
            checkpoint_dir = str(PROJECT_ROOT / "experiments" / "phase 1 alt" / "checkpoints")
            roots = [
                str(PROJECT_ROOT / "BEBLaDII-plan\u0421-Phase1-Data"),
                str(PROJECT_ROOT / "BEBLaDII-plan\u0421-Phase2-Data"),
                str(PROJECT_ROOT / "BEBLaDII-planB-Phase6-Data"),
                str(PROJECT_ROOT / "data"),
                root,
            ]
            keep_local = True

        train_p = resolve_file_path(
            "train_phase2.parquet",
            [
                "/content/data/phase2/data/train_phase2.parquet",
                "/kaggle/input/datasets/bogdanbuliakov/bebladii-planc-phase2-data/data/train_phase2.parquet",
                "/kaggle/input/bebladii-planc-phase2-data/data/train_phase2.parquet",
                os.path.join(root, "BEBLaDII-plan\u0421-Phase2-Data", "data", "train_phase2.parquet"),
                os.path.join(root, "BEBLaDII-planB-Phase6-Data", "phase 6", "data", "train_phase6.parquet"),
            ],
            roots,
        )
        cs_p = resolve_file_path(
            "data_culturax_cs.parquet",
            [os.path.join(root, "BEBLaDII-planB-Phase6-Data", "phase 6", "data", "data_culturax_cs.parquet")],
            roots,
        )
        train_paths = [p for p in [cs_p, train_p] if p]

        val_p = resolve_file_path(
            "val_phase2.parquet",
            [
                "/content/data/phase2/data/val_phase2.parquet",
                "/kaggle/input/datasets/bogdanbuliakov/bebladii-planc-phase2-data/data/val_phase2.parquet",
                "/kaggle/input/bebladii-planc-phase2-data/data/val_phase2.parquet",
                os.path.join(root, "BEBLaDII-plan\u0421-Phase2-Data", "data", "val_phase2.parquet"),
                os.path.join(root, "BEBLaDII-planB-Phase6-Data", "phase 6", "data", "val_phase6.parquet"),
            ],
            roots,
        )
        gv_p = resolve_file_path(
            "good_views_pairs.parquet",
            [
                "/content/data/phase1/data/good_views_pairs.parquet",
                "/kaggle/input/datasets/bogdanbuliakov/bebladii-planc-phase1-data/data/good_views_pairs.parquet",
                "/kaggle/input/bebladii-planc-phase1-data/data/good_views_pairs.parquet",
                os.path.join(root, "BEBLaDII-plan\u0421-Phase1-Data", "data", "good_views_pairs.parquet"),
            ],
            roots,
        )
        word_syn_p = resolve_file_path(
            "word_synonym_pairs.parquet",
            [
                "/content/data/phase1/data/word_synonym_pairs.parquet",
                "/kaggle/input/datasets/bogdanbuliakov/bebladii-planc-phase1-data/data/word_synonym_pairs.parquet",
                "/kaggle/input/bebladii-planc-phase1-data/data/word_synonym_pairs.parquet",
                os.path.join(root, "BEBLaDII-plan\u0421-Phase1-Data", "data", "word_synonym_pairs.parquet"),
            ],
            roots,
        )
        syn_p = resolve_file_path(
            "tekken_synonym_pairs.pt",
            [
                "/content/data/phase1/data/tekken_synonym_pairs.pt",
                "/kaggle/input/datasets/bogdanbuliakov/bebladii-planc-phase1-data/data/tekken_synonym_pairs.pt",
                "/kaggle/input/bebladii-planc-phase1-data/data/tekken_synonym_pairs.pt",
                os.path.join(root, "BEBLaDII-plan\u0421-Phase1-Data", "data", "tekken_synonym_pairs.pt"),
            ],
            roots,
        )
        sw_p = resolve_file_path(
            "tekken_stopwords_mask.pt",
            [
                "/content/data/phase1/data/tekken_stopwords_mask.pt",
                "/kaggle/input/datasets/bogdanbuliakov/bebladii-planc-phase1-data/data/tekken_stopwords_mask.pt",
                "/kaggle/input/bebladii-planc-phase1-data/data/tekken_stopwords_mask.pt",
                os.path.join(root, "BEBLaDII-plan\u0421-Phase1-Data", "data", "tekken_stopwords_mask.pt"),
                os.path.join(root, "data", "plan C", "tekken_stopwords_mask.pt"),
            ],
            roots,
        )
        enc_p = resolve_file_path(
            "encoder/weights.pt",
            [
                os.path.join(root, "storage", "components", "encoder", "weights.pt"),
                "/content/data/phase1/encoder/weights.pt",
                "/kaggle/input/datasets/bogdanbuliakov/bebladii-planc-phase1-data/encoder/weights.pt",
                "/kaggle/input/bebladii-planc-phase1-data/encoder/weights.pt",
                os.path.join(root, "BEBLaDII-plan\u0421-Phase1-Data", "encoder", "weights.pt"),
            ],
            roots,
        )
        dec_p = resolve_file_path(
            "decoder/weights.pt",
            [
                os.path.join(root, "storage", "components", "decoder", "weights.pt"),
                "/content/data/phase2/decoder/weights.pt",
                "/content/data/phase2/decoder/phase2_decoder_step_25000.pt",
                "/kaggle/input/datasets/bogdanbuliakov/bebladii-planc-phase2-data/decoder/weights.pt",
                "/kaggle/input/datasets/bogdanbuliakov/bebladii-planc-phase2-data/decoder/phase2_decoder_step_25000.pt",
                "/kaggle/input/bebladii-planc-phase2-data/decoder/weights.pt",
                os.path.join(root, "BEBLaDII-plan\u0421-Phase2-Data", "decoder", "phase2_decoder_step_25000.pt"),
            ],
            roots,
        )

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        use_amp = device.type == "cuda"
        amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

        if override_wandb in ("online", "disabled"):
            wandb_mode = override_wandb
        else:
            wandb_mode = "online" if ((is_colab or is_kaggle) and os.environ.get("WANDB_API_KEY", "").strip()) else "disabled"

        return cls(
            is_colab=is_colab,
            is_kaggle=is_kaggle,
            project_root=root,
            output_dir=output_dir,
            checkpoint_dir=checkpoint_dir,
            train_data_paths=train_paths,
            val_data_path=val_p,
            good_views_path=gv_p,
            word_syn_path=word_syn_p,
            synonym_pairs_path=syn_p,
            stopwords_path=sw_p,
            encoder_weights_path=enc_p,
            decoder_weights_path=dec_p,
            gcs_checkpoints_dir=gcs_dir,
            wandb_mode=wandb_mode,
            device=device,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
            keep_local_ckpts=keep_local,
        )


# %% 2. Датасеты: (1) тексты, (2) фразовые good views, (3) словарный граф Tekken + случайные обёртки
def load_texts_from_parquets(parquet_paths: List[str], max_texts: int = 120000) -> List[str]:
    texts: List[str] = []
    for path in parquet_paths:
        if not path or not os.path.exists(path):
            continue
        try:
            cols = pq.read_schema(path).names
            use_cols = [c for c in ["text", "Q", "A"] if c in cols]
            if not use_cols:
                continue
            df = pd.read_parquet(path, columns=use_cols)
            added = 0
            for c in use_cols:
                vals = [str(x).strip() for x in df[c].dropna().tolist() if len(str(x).strip()) >= 25]
                texts.extend(vals)
                added += len(vals)
                if len(texts) >= max_texts:
                    break
            print(f"[Dataset] Loaded {added} texts (cols={use_cols}) from {os.path.basename(path)}", flush=True)
            if len(texts) >= max_texts:
                break
        except Exception as e:
            print(f"[Dataset Warning] Failed to read {path}: {e}", flush=True)
    return texts[:max_texts]


class TextReconDataset(Dataset):
    def __init__(
        self,
        parquet_paths: List[str],
        chunker: WordAwareElasticChunker,
        tokenizer: Any,
        num_cells: int = 32,
        elastic_drop_prob: float = 0.15,
        is_validation: bool = False,
        max_texts: int = 120000,
    ):
        self.chunker = chunker
        self.tokenizer = tokenizer
        self.num_cells = num_cells
        self.seq_len = num_cells * chunker.chunk_size
        self.elastic_drop_prob = 0.0 if is_validation else elastic_drop_prob
        self.is_validation = is_validation
        self.texts = load_texts_from_parquets(parquet_paths, max_texts=max_texts)
        if not self.texts:
            raise RuntimeError("No training/validation texts loaded! Check --train-parquet / GCS / Kaggle Input.")

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        text = self.texts[idx % len(self.texts)]
        token_ids = self.tokenizer.encode(text, add_special_tokens=False)
        if not token_ids:
            token_ids = [self.chunker.pad_token_id]
        if not self.is_validation and len(token_ids) > self.seq_len:
            off = random.randint(0, len(token_ids) - self.seq_len)
            token_ids = token_ids[off : off + self.seq_len]
        else:
            token_ids = token_ids[: self.seq_len]
        return self.chunker.chunk_tokens(
            token_ids=token_ids,
            max_cells=self.num_cells,
            elastic_drop_prob=self.elastic_drop_prob,
        )


class GoodViewsPairDataset(Dataset):
    def __init__(self, parquet_path: str, chunker: WordAwareElasticChunker, tokenizer: Any, num_cells: int = 12):
        self.chunker = chunker
        self.tokenizer = tokenizer
        self.num_cells = num_cells
        self.seq_len = num_cells * chunker.chunk_size
        df = pd.read_parquet(parquet_path, columns=["text_a", "text_b"])
        self.pairs = list(zip(df["text_a"].astype(str).tolist(), df["text_b"].astype(str).tolist()))
        print(f"[GoodViews] Loaded {len(self.pairs)} phrase pairs from {os.path.basename(parquet_path)}", flush=True)

    def __len__(self) -> int:
        return len(self.pairs)

    def _pack(self, text: str) -> Dict[str, torch.Tensor]:
        ids = self.tokenizer.encode(text, add_special_tokens=False)[: self.seq_len]
        if not ids:
            ids = [self.chunker.pad_token_id]
        return self.chunker.chunk_tokens(token_ids=ids, max_cells=self.num_cells, elastic_drop_prob=0.0)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        ta, tb = self.pairs[idx % len(self.pairs)]
        if random.random() < 0.5:
            ta, tb = tb, ta
        pa, pb = self._pack(ta), self._pack(tb)
        return {
            "a_ids": pa["input_ids"],
            "a_tgt": pa["targets"],
            "a_w": pa["weights"],
            "a_mask": pa["content_cell_mask"],
            "b_ids": pb["input_ids"],
            "b_tgt": pb["targets"],
            "b_w": pb["weights"],
            "b_mask": pb["content_cell_mask"],
        }


class WordAndRegimeBSampler:
    """
    Поток 3A: многотокенные пары слов/переводов RU/EN/CS (1 ячейка из 1..4 токенов Tekken).
    Поток 3B: равномерные однотокенные обёртки по всему 131K-словарю (защита Regime B + изотропности).
    Поддерживает `word_synonym_pairs.parquet` (приоритет v3) и фоллбэк на `tekken_synonym_pairs.pt`.
    """

    def __init__(
        self,
        tokenizer: Any,
        word_parquet_path: str = "",
        fallback_pt_path: str = "",
        vocab_size: int = 131072,
        chunk_size: int = 4,
    ):
        self.vocab_size = vocab_size
        self.chunk_size = chunk_size
        self.pad_id = getattr(tokenizer, "pad_token_id", 0) or 0
        self.templates = [[1, 2, 3, 4], [10, 11, 12, 13], [20, 21, 22, 23], [30, 31, 32, 33], [40, 41, 42, 43]]
        self.mode = "none"
        self.word_pairs: List[Tuple[List[int], List[int]]] = []
        self.token_a = torch.empty(0, dtype=torch.long)
        self.token_b = torch.empty(0, dtype=torch.long)

        if word_parquet_path and os.path.exists(word_parquet_path):
            df = pd.read_parquet(word_parquet_path, columns=["word_a", "word_b"])
            uniq_words = set(df["word_a"].astype(str).tolist()) | set(df["word_b"].astype(str).tolist())
            w2ids: Dict[str, List[int]] = {}
            for w in uniq_words:
                ids = tokenizer.encode(" " + w, add_special_tokens=False)
                if not ids:
                    ids = tokenizer.encode(w, add_special_tokens=False)
                if 1 <= len(ids) <= chunk_size:
                    w2ids[w] = ids
            pairs: List[Tuple[List[int], List[int]]] = []
            for wa, wb in zip(df["word_a"].astype(str).tolist(), df["word_b"].astype(str).tolist()):
                ia, ib = w2ids.get(wa), w2ids.get(wb)
                if ia is not None and ib is not None:
                    pairs.append((ia, ib))
            self.word_pairs = pairs
            self.mode = "multitoken"
            print(
                f"[WordSyn] Loaded {len(self.word_pairs)} multitoken word pairs "
                f"({len(w2ids)} unique words, 1..{chunk_size} tok) from {os.path.basename(word_parquet_path)}",
                flush=True,
            )
        elif fallback_pt_path and os.path.exists(fallback_pt_path):
            payload = torch.load(fallback_pt_path, map_location="cpu", weights_only=False)
            self.token_a = payload["token_a"].long()
            self.token_b = payload["token_b"].long()
            self.mode = "tekken_1tok"
            print(f"[SynGraph] Fallback: loaded {len(self.token_a)} 1-tok pairs from {os.path.basename(fallback_pt_path)}", flush=True)

    def _pack_words(self, seqs: List[List[int]], device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        K = len(seqs)
        ids = torch.full((K, self.chunk_size), self.pad_id, dtype=torch.long)
        tgt = torch.full((K, self.chunk_size), -100, dtype=torch.long)
        w = torch.zeros((K, self.chunk_size), dtype=torch.float32)
        for i, tok_list in enumerate(seqs):
            L = min(len(tok_list), self.chunk_size)
            for j in range(L):
                ids[i, j] = tok_list[j]
                tgt[i, j] = tok_list[j]
                w[i, j] = 1.0 / L
        return ids.to(device), tgt.to(device), w.to(device)

    def _wrap_tokens(self, toks: torch.Tensor, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        K = toks.numel()
        ids = torch.zeros(K, self.chunk_size, dtype=torch.long)
        w = torch.zeros(K, self.chunk_size, dtype=torch.float32)
        for i in range(K):
            d_pos = random.randint(0, self.chunk_size - 1)
            tmpl = self.templates[random.randint(0, len(self.templates) - 1)]
            ids[i, d_pos] = int(toks[i].item())
            w[i, d_pos] = 0.50
            k = 0
            for m in range(self.chunk_size):
                if m != d_pos:
                    ids[i, m] = tmpl[k] % self.vocab_size
                    w[i, m] = 0.50 / max(1, self.chunk_size - 1)
                    k += 1
        return ids.to(device), w.to(device)

    def sample_batch(self, num_pairs: int, rand_wrap_size: int, device: torch.device) -> Dict[str, torch.Tensor]:
        # Поток 3B: равномерное покрытие всего 131K-словаря для Regime B
        n_regb = max(1, rand_wrap_size)
        rand_toks = torch.randint(1000, self.vocab_size, (n_regb,))
        r_ids, r_w = self._wrap_tokens(rand_toks, device)
        out: Dict[str, torch.Tensor] = {"r_ids": r_ids, "r_w": r_w}

        # Поток 3A: многотокенные словарные пары (или фоллбэк)
        if self.mode == "multitoken" and self.word_pairs:
            seqs_a: List[List[int]] = []
            seqs_b: List[List[int]] = []
            n_total = len(self.word_pairs)
            for _ in range(num_pairs):
                ia, ib = self.word_pairs[random.randint(0, n_total - 1)]
                if random.random() < 0.5:
                    ia, ib = ib, ia
                seqs_a.append(ia)
                seqs_b.append(ib)
            a_ids, a_tgt, a_w = self._pack_words(seqs_a, device)
            b_ids, b_tgt, b_w = self._pack_words(seqs_b, device)
            out.update({"a_ids": a_ids, "a_tgt": a_tgt, "a_w": a_w, "b_ids": b_ids, "b_tgt": b_tgt, "b_w": b_w})
        elif self.mode == "tekken_1tok" and len(self.token_a) > 0:
            idx = torch.randint(0, len(self.token_a), (num_pairs,))
            ta, tb = self.token_a[idx], self.token_b[idx]
            swap = torch.rand(num_pairs) < 0.5
            ta_s, tb_s = torch.where(swap, tb, ta), torch.where(swap, ta, tb)
            a_ids, a_w = self._wrap_tokens(ta_s, device)
            b_ids, b_w = self._wrap_tokens(tb_s, device)
            out.update({"a_ids": a_ids, "a_tgt": a_ids, "a_w": a_w, "b_ids": b_ids, "b_tgt": b_ids, "b_w": b_w})
        return out


# %% 3. Геометрия Грассманиана, шум Фазы 2 и InfoNCE лосс
def grassmann_cell_similarity(V_a: torch.Tensor, V_b: torch.Tensor) -> torch.Tensor:
    Va, Vb = V_a.float(), V_b.float()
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
    return (Q * diag_sign.unsqueeze(-2)).to(device)


def corrupt_latent_cells_phase2(V_0: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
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

    V_tilde = torch.where(mode_u < 0.35, v_cj, torch.where(mode_u < 0.65, v_g, torch.where(mode_u < 0.85, v_mix, v_cm)))
    sim_gr = grassmann_cell_similarity(V_tilde.detach(), V_f.detach())
    true_sigma_cell = (1.0 - sim_gr).clamp(0.0, 1.0)
    V_tilde = torch.matmul(random_orthogonal_matrices(B, N, K, device=device), V_tilde)
    return V_tilde.to(V_0.dtype), true_sigma_cell


def compute_prior_loss(V_cell: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    axes = V_cell.view(-1, 128).float()
    bar_rho = torch.matmul(axes.transpose(0, 1), axes) / ((axes ** 2).sum() + 1e-6)
    triu = torch.triu_indices(128, 128, offset=1, device=V_cell.device)
    off_diag = F.huber_loss(bar_rho[triu[0], triu[1]] * 128.0, torch.zeros_like(triu[0], dtype=torch.float32), delta=0.5)
    diag = F.huber_loss(torch.diagonal(bar_rho, 0) * 128.0, torch.ones(128, device=V_cell.device), delta=1.0)
    return off_diag, diag


def compute_grassmann_uniformity_loss(V_cell: torch.Tensor, t: float = 2.0) -> torch.Tensor:
    cells = V_cell.view(-1, 8, 128).float()
    M = cells.shape[0]
    if M <= 1:
        return torch.tensor(0.0, device=V_cell.device)
    if M > 64:
        cells = cells[torch.randperm(M, device=V_cell.device)[:64]]
        M = 64
    frob_sq = (torch.einsum("mik,njk->mnij", cells, cells) ** 2).sum(dim=[-2, -1])
    off = frob_sq[~torch.eye(M, dtype=torch.bool, device=V_cell.device)]
    return torch.logsumexp(2.0 * t * off, dim=0) - math.log(off.numel())


def grassmann_infonce_loss(
    V_a: torch.Tensor,
    V_b: torch.Tensor,
    mask_a: Optional[torch.Tensor] = None,
    mask_b: Optional[torch.Tensor] = None,
    temperature: float = 0.07,
) -> Tuple[torch.Tensor, float, float]:
    Va, Vb = V_a[..., :96].float(), V_b[..., :96].float()
    P = Va.shape[0]
    if mask_a is not None:
        ma = mask_a.float()
        rho_a = torch.einsum("pn,pnki,pnkj->pij", ma, Va, Va) / ma.sum(dim=1, keepdim=True).unsqueeze(-1).clamp(min=1.0)
    else:
        rho_a = torch.einsum("pnki,pnkj->pij", Va, Va) / Va.shape[1]
    if mask_b is not None:
        mb = mask_b.float()
        rho_b = torch.einsum("pn,pnki,pnkj->pij", mb, Vb, Vb) / mb.sum(dim=1, keepdim=True).unsqueeze(-1).clamp(min=1.0)
    else:
        rho_b = torch.einsum("pnki,pnkj->pij", Vb, Vb) / Vb.shape[1]

    fa = F.normalize(rho_a.reshape(P, -1), p=2, dim=-1)
    fb = F.normalize(rho_b.reshape(P, -1), p=2, dim=-1)
    sim = fa @ fb.T
    logits = sim / temperature
    labels = torch.arange(P, device=V_a.device)
    loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
    with torch.no_grad():
        pos_sim = sim.diag().mean().item()
        neg_sim = sim[~torch.eye(P, dtype=torch.bool, device=V_a.device)].mean().item() if P > 1 else 0.0
    return loss, pos_sim, neg_sim


# %% 4. Полная валидация (декодер + радар + дрейф + JEPA 1A/1B/1C + спектр)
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

    clean_ok, clean_tot, noisy_ok, noisy_tot, regb_ok, regb_tot = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    radar_mae_sum, radar_cnt, drift_sum, drift_cnt = 0.0, 0, 0.0, 0

    for bi, batch in enumerate(val_loader):
        if bi >= max_val_batches:
            break
        input_ids = batch["input_ids"].to(device)
        targets = batch["targets"].to(device)
        weights = batch["weights"].to(device)

        V_0, _, _, _ = encoder.encode_and_pool(input_ids, weights=weights, canonicalize=False)
        if ref_encoder is not None:
            V_ref, _, _, _ = ref_encoder.encode_and_pool(input_ids, weights=weights, canonicalize=False)
            drift_sum += grassmann_cell_similarity(V_0, V_ref).mean().item()
            drift_cnt += 1

        preds_clean = decoder(V_0, return_radar=False).argmax(dim=-1)
        valid_mask = (targets != -100) & (targets != encoder.pad_token_id)
        clean_ok += ((preds_clean == targets) & valid_mask).sum().item()
        clean_tot += valid_mask.sum().item()

        V_tilde, true_sigma = corrupt_latent_cells_phase2(V_0)
        logits_noisy, radar = decoder(V_tilde, return_radar=True)
        preds_noisy = logits_noisy.argmax(dim=-1)
        noisy_ok += ((preds_noisy == targets) & valid_mask).sum().item()
        noisy_tot += valid_mask.sum().item()
        if "sigma_cell_hat" in radar:
            radar_mae_sum += (radar["sigma_cell_hat"].float() - true_sigma.float()).abs().mean().item()
            radar_cnt += 1

    for _ in range(2):
        rb_ids = torch.randint(1000, encoder.vocab_size, (4, 16 * 4), device=device)
        rb_w = torch.full((4, 16 * 4), 0.25, device=device)
        V_rb, _, _, _ = encoder.encode_and_pool(rb_ids, weights=rb_w, canonicalize=False)
        preds_rb = decoder(V_rb, return_radar=False).argmax(dim=-1)
        regb_ok += (preds_rb == rb_ids).sum().item()
        regb_tot += rb_ids.numel()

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
    win_1b = ((anc["flat_sem"] * pos["flat_sem"]).sum(dim=-1) > (anc["flat_sem"] * hng["flat_sem"]).sum(dim=-1)).float().mean().item()

    c_ru = eval_encode_texts([p[0] for p in RU_EN_PAIRS], encoder, tokenizer, device)
    c_en = eval_encode_texts([p[1] for p in RU_EN_PAIRS], encoder, tokenizer, device)
    m_1c = retrieval_metrics(c_ru["flat_sem"], c_en["flat_sem"])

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
        "jepa/1A_RU_AUROC": m_1a_ru["AUROC"],
        "jepa/1A_EN_R1": m_1a_en["R@1"],
        "jepa/1A_EN_AUROC": m_1a_en["AUROC"],
        "jepa/1B_R1": m_1b["R@1"],
        "jepa/1B_Win": win_1b,
        "jepa/1C_RUEN_R1": m_1c["R@1"],
        "jepa/1C_AUROC": m_1c["AUROC"],
        "spec/rk_eff": spec["rk_eff_mean"],
        "spec/eff_dim_96": spec["eff_dim_96"],
        "spec/rand_sim": spec["mean_rand_cell_sim"],
    }


def format_eval_line(tag: str, m: Dict[str, float]) -> str:
    return (
        f"[{tag}] clean={m['val/acc_clean']*100:.1f}% regB={m['val/acc_regime_b']*100:.1f}% "
        f"noisy={m['val/acc_noisy']*100:.1f}% rad_mae={m['val/radar_mae']:.3f} drift={m['val/drift_sim_gr']:.3f} | "
        f"1A-RU={m['jepa/1A_RU_R1']*100:.1f}%({m['jepa/1A_RU_AUROC']:.2f}) "
        f"1A-EN={m['jepa/1A_EN_R1']*100:.1f}%({m['jepa/1A_EN_AUROC']:.2f}) "
        f"1B={m['jepa/1B_R1']*100:.1f}%(Win={m['jepa/1B_Win']*100:.1f}%) "
        f"1C={m['jepa/1C_RUEN_R1']*100:.1f}%({m['jepa/1C_AUROC']:.2f}) | "
        f"eff_d={m['spec/eff_dim_96']:.1f} rand={m['spec/rand_sim']:.3f}"
    )


def save_alt_checkpoint(
    step: int,
    encoder: nn.Module,
    decoder: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    cfg: Dict[str, Any],
    checkpoint_dir: str,
    sync_gcs: bool = False,
    gcs_dir: str = "",
    keep_local: bool = True,
    is_final: bool = False,
) -> str:
    Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
    name = f"phase1_alt_v3_final_step_{step}.pt" if is_final else f"phase1_alt_v3_step_{step}.pt"
    path = str(Path(checkpoint_dir) / name)
    torch.save(
        {
            "step": step,
            "config": cfg,
            "encoder_state_dict": encoder.state_dict(),
            "decoder_state_dict": decoder.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
        },
        path,
    )
    print(f"[Checkpoint] Saved -> {path}", flush=True)
    if sync_gcs and gcs_dir:
        ok = sync_to_gcs(path, gcs_dir)
        if ok and not keep_local:
            try:
                os.remove(path)
                print(f"[Checkpoint] Удалён локальный кэш после GCS sync: {path}", flush=True)
            except OSError:
                pass
    return path


# %% 5. Главная функция обучения
def train_phase1_alt(cfg: Dict[str, Any]) -> None:
    env = Phase1AltEnvConfig.detect(
        override_gcs_dir=cfg.get("gcs_dir", ""),
        override_wandb=cfg.get("wandb", "auto"),
    )
    train_parquets = cfg.get("train_parquet") or env.train_data_paths
    val_parquets = cfg.get("val_parquet") or ([env.val_data_path] if env.val_data_path else train_parquets)
    gv_parquet = cfg.get("good_views_parquet") or env.good_views_path
    word_syn_parquet = cfg.get("word_syn_parquet") or env.word_syn_path
    syn_pt = cfg.get("synonym_pairs_pt") or env.synonym_pairs_path
    sw_path = cfg.get("stopwords_path") or env.stopwords_path
    sync_gcs_flag = (not cfg.get("no_gcs", False)) and (env.is_colab or env.is_kaggle or bool(cfg.get("force_gcs", False)))
    use_wandb = env.wandb_mode == "online"

    print(
        f"=== Phase 1 Alt v3 | colab={env.is_colab} kaggle={env.is_kaggle} device={env.device} "
        f"amp={env.amp_dtype if env.use_amp else 'fp32'} wandb={env.wandb_mode} gcs={sync_gcs_flag} ===",
        flush=True,
    )

    if use_wandb:
        import wandb

        wandb.init(
            project=cfg.get("wandb_project", "BEBLaDII-PlanC-Phase1-Alt"),
            name=cfg.get("wandb_name", "phase1-alt-v3-multitoken-jepa"),
            config=cfg,
            resume="allow",
        )

    tokenizer = get_tokenizer()
    stopword_mask = None
    if sw_path and os.path.exists(sw_path):
        loaded = torch.load(sw_path, map_location="cpu", weights_only=False)
        stopword_mask = loaded["mask"] if isinstance(loaded, dict) and "mask" in loaded else loaded
    chunker = WordAwareElasticChunker(tokenizer=tokenizer, stopword_mask=stopword_mask)

    encoder = get_encoder(weights_path=env.encoder_weights_path or None, device=env.device, eval_mode=False, quant_mode="fp32")
    decoder = get_decoder(
        weights_path=env.decoder_weights_path or None, encoder=encoder, device=env.device, eval_mode=False, quant_mode="fp32"
    )
    ref_encoder = copy.deepcopy(encoder).eval()
    for p in ref_encoder.parameters():
        p.requires_grad_(False)

    train_ds = TextReconDataset(train_parquets, chunker, tokenizer, num_cells=cfg["num_cells"], is_validation=False)
    val_ds = TextReconDataset(val_parquets, chunker, tokenizer, num_cells=cfg["num_cells"], is_validation=True, max_texts=2000)
    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, drop_last=True, num_workers=2 if env.device.type == "cuda" else 0)
    val_loader = DataLoader(val_ds, batch_size=min(cfg["batch_size"], 8), shuffle=False)

    gv_loader = None
    if gv_parquet and os.path.exists(gv_parquet):
        gv_ds = GoodViewsPairDataset(gv_parquet, chunker, tokenizer, num_cells=cfg["gv_num_cells"])
        gv_loader = DataLoader(gv_ds, batch_size=cfg["gv_batch_size"], shuffle=True, drop_last=True)

    syn_sampler = WordAndRegimeBSampler(
        tokenizer=tokenizer,
        word_parquet_path=word_syn_parquet,
        fallback_pt_path=syn_pt,
        vocab_size=encoder.vocab_size,
    )

    emb_params = list(encoder.embeddings.parameters())
    emb_ids = {id(p) for p in emb_params}
    enc_other = [p for p in encoder.parameters() if p.requires_grad and id(p) not in emb_ids]
    enc_all_ids = emb_ids | {id(p) for p in enc_other}
    dec_params = [p for p in decoder.parameters() if p.requires_grad and id(p) not in enc_all_ids]

    optimizer = torch.optim.AdamW(
        [
            {"params": emb_params, "lr": cfg["lr_emb"], "weight_decay": 0.0},
            {"params": enc_other, "lr": cfg["lr_enc"], "weight_decay": 0.01},
            {"params": dec_params, "lr": cfg["lr_dec"], "weight_decay": 0.01},
        ],
        betas=(0.9, 0.95),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(cfg["max_steps"], 1), eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(env.use_amp and env.amp_dtype == torch.float16))

    # Авто-резюм из локального или GCS чекпоинта
    start_step = 0
    resume_arg = cfg.get("resume_ckpt", "auto")
    if resume_arg and resume_arg != "none":
        ckpt_path = find_latest_checkpoint(env.checkpoint_dir, env.gcs_checkpoints_dir if sync_gcs_flag else "") if resume_arg == "auto" else resume_arg
        if ckpt_path and os.path.exists(ckpt_path):
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            encoder.load_state_dict(ckpt["encoder_state_dict"], strict=True)
            decoder.load_state_dict(ckpt["decoder_state_dict"], strict=True)
            if "optimizer_state_dict" in ckpt:
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            if "scheduler_state_dict" in ckpt:
                scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            start_step = int(ckpt.get("step", 0))
            print(f"[Resume] Возобновлено с шага {start_step} ({ckpt_path})", flush=True)

    t_start = time.time()
    m0 = run_full_validation(encoder, decoder, ref_encoder, tokenizer, val_loader, env.device, max_val_batches=cfg["eval_batches"])
    print(format_eval_line(f"Step {start_step} BASELINE", m0), flush=True)
    if use_wandb:
        import wandb

        wandb.log(m0, step=start_step)

    txt_iter = iter(train_loader)
    gv_iter = iter(gv_loader) if gv_loader is not None else None
    last_step = start_step
    done_in_session = 0

    for step in range(start_step + 1, cfg["max_steps"] + 1):
        max_min = float(cfg.get("max_session_minutes", 0.0))
        if max_min > 0.0 and (time.time() - t_start) >= max_min * 60.0:
            print(f"[Time Limit] Достигнут лимит {max_min:.1f} мин на шаге {step - 1}.", flush=True)
            break
        last_step = step
        done_in_session += 1

        try:
            batch = next(txt_iter)
        except StopIteration:
            txt_iter = iter(train_loader)
            batch = next(txt_iter)

        input_ids = batch["input_ids"].to(env.device)
        targets = batch["targets"].to(env.device)
        weights = batch["weights"].to(env.device)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=env.device.type, dtype=env.amp_dtype, enabled=env.use_amp):
            V_0, kl_loss, rank_loss, _ = encoder.encode_and_pool(input_ids, weights=weights, canonicalize=False)
            prior_off, prior_diag = compute_prior_loss(V_0)
            unif_loss = compute_grassmann_uniformity_loss(V_0)
            loss_geo = 0.015 * kl_loss + 0.05 * rank_loss + 0.5 * prior_off + 0.25 * prior_diag + 0.04 * unif_loss

            V_tilde, true_sigma = corrupt_latent_cells_phase2(V_0)
            logits_txt = decoder(V_tilde, return_radar=False)
            loss_ce_txt = F.cross_entropy(logits_txt.view(-1, logits_txt.size(-1)), targets.view(-1), ignore_index=-100)
            sigma_hat, _, _ = decoder.estimate_noise(V_tilde.detach())
            loss_radar = F.smooth_l1_loss(sigma_hat.float(), true_sigma.float(), beta=0.05)

            loss_gv, gv_pos, gv_neg = V_0.sum() * 0.0, 0.0, 0.0
            if gv_iter is not None:
                try:
                    gv_b = next(gv_iter)
                except StopIteration:
                    gv_iter = iter(gv_loader)
                    gv_b = next(gv_iter)
                V_ga, _, _, _ = encoder.encode_and_pool(gv_b["a_ids"].to(env.device), weights=gv_b["a_w"].to(env.device), canonicalize=False)
                V_gb, _, _, _ = encoder.encode_and_pool(gv_b["b_ids"].to(env.device), weights=gv_b["b_w"].to(env.device), canonicalize=False)
                loss_gv, gv_pos, gv_neg = grassmann_infonce_loss(
                    V_ga, V_gb, mask_a=gv_b["a_mask"].to(env.device), mask_b=gv_b["b_mask"].to(env.device), temperature=cfg["temperature"]
                )

            loss_syn, loss_ce_regb, loss_ce_syn, syn_pos, syn_neg = V_0.sum() * 0.0, V_0.sum() * 0.0, V_0.sum() * 0.0, 0.0, 0.0
            if syn_sampler is not None:
                sb = syn_sampler.sample_batch(cfg["syn_batch_size"], cfg["rand_wrap_size"], device=env.device)
                # Поток 3B: защита Regime B по всему 131K-словарю + изотропность словарных обёрток
                V_sr, _, _, _ = encoder.encode_and_pool(sb["r_ids"], weights=sb["r_w"], canonicalize=False)
                loss_ce_regb = F.cross_entropy(decoder(V_sr, return_radar=False).view(-1, encoder.vocab_size), sb["r_ids"].view(-1))
                prior_off_w, prior_diag_w = compute_prior_loss(V_sr)
                loss_geo = loss_geo + 0.5 * prior_off_w + 0.25 * prior_diag_w

                # Поток 3A: многотокенные пары слов/переводов RU/EN/CS + чистое декодирование одиночных слов
                if "a_ids" in sb:
                    V_sa, _, _, _ = encoder.encode_and_pool(sb["a_ids"], weights=sb["a_w"], canonicalize=False)
                    V_sb, _, _, _ = encoder.encode_and_pool(sb["b_ids"], weights=sb["b_w"], canonicalize=False)
                    loss_syn, syn_pos, syn_neg = grassmann_infonce_loss(V_sa, V_sb, temperature=cfg["temperature"])
                    V_words = torch.cat([V_sa, V_sb], dim=0)
                    tgt_words = torch.cat([sb["a_tgt"], sb["b_tgt"]], dim=0)
                    loss_ce_syn = F.cross_entropy(
                        decoder(V_words, return_radar=False).view(-1, encoder.vocab_size),
                        tgt_words.view(-1),
                        ignore_index=-100,
                    )

            total_loss = (
                loss_ce_txt
                + cfg["ceb_weight"] * loss_ce_regb
                + 0.3 * loss_ce_syn
                + 0.5 * loss_radar
                + loss_geo
                + cfg["gv_weight"] * loss_gv
                + cfg["syn_weight"] * loss_syn
            )

        if scaler.is_enabled():
            scaler.scale(total_loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(emb_params + enc_other + dec_params, max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(emb_params + enc_other + dec_params, max_norm=1.0)
            optimizer.step()
        scheduler.step()

        if step % cfg["log_every"] == 0 or step == start_step + 1:
            elapsed_m = (time.time() - t_start) / 60.0
            print(
                f"step={step:5d} ({elapsed_m:5.1f}m) | tot={total_loss.item():.3f} ce={loss_ce_txt.item():.3f} "
                f"ceB={loss_ce_regb.item():.3f} gv={loss_gv.item():.3f}({gv_pos:.2f}/{gv_neg:.2f}) "
                f"syn={loss_syn.item():.3f}({syn_pos:.2f}/{syn_neg:.2f}) geo={loss_geo.item():.3f} rad={loss_radar.item():.3f}",
                flush=True,
            )
            if use_wandb:
                import wandb

                wandb.log(
                    {
                        "train/total": total_loss.item(),
                        "train/ce_txt": loss_ce_txt.item(),
                        "train/ce_regb": loss_ce_regb.item(),
                        "train/gv_infonce": loss_gv.item(),
                        "train/gv_pos_sim": gv_pos,
                        "train/gv_neg_sim": gv_neg,
                        "train/syn_infonce": loss_syn.item(),
                        "train/syn_pos_sim": syn_pos,
                        "train/syn_neg_sim": syn_neg,
                        "train/geo": loss_geo.item(),
                        "train/radar": loss_radar.item(),
                        "train/lr_enc": optimizer.param_groups[1]["lr"],
                    },
                    step=step,
                )

        if step % cfg["eval_every"] == 0:
            m = run_full_validation(encoder, decoder, ref_encoder, tokenizer, val_loader, env.device, max_val_batches=cfg["eval_batches"])
            print(format_eval_line(f"EVAL step={step}", m), flush=True)
            if use_wandb:
                import wandb

                wandb.log(m, step=step)

        if step % cfg["save_every"] == 0 and not cfg.get("smoke_test", False):
            save_alt_checkpoint(
                step, encoder, decoder, optimizer, scheduler, cfg, env.checkpoint_dir,
                sync_gcs=sync_gcs_flag, gcs_dir=env.gcs_checkpoints_dir, keep_local=env.keep_local_ckpts,
            )
            # Бюджетный автостоп (как в Phase 3 Alt): не тратим Compute Units, если следующий чекпоинт не успеет
            if max_min > 0.0 and done_in_session > 0:
                elapsed_min = (time.time() - t_start) / 60.0
                avg_ckpt_min = (elapsed_min / done_in_session) * cfg["save_every"]
                if (max_min - elapsed_min) < avg_ckpt_min:
                    print(
                        f"[Budget Stop] Осталось {max_min - elapsed_min:.1f}m < avg_ckpt {avg_ckpt_min:.1f}m. "
                        f"Остановка после сохранённого чекпоинта step={step}.",
                        flush=True,
                    )
                    break

    if last_step > start_step and not cfg.get("smoke_test", False):
        if last_step % cfg["eval_every"] != 0:
            mf = run_full_validation(encoder, decoder, ref_encoder, tokenizer, val_loader, env.device, max_val_batches=cfg["eval_batches"])
            print(format_eval_line(f"FINAL step={last_step}", mf), flush=True)
            if use_wandb:
                import wandb

                wandb.log(mf, step=last_step)
        if last_step % cfg["save_every"] != 0:
            save_alt_checkpoint(
                last_step, encoder, decoder, optimizer, scheduler, cfg, env.checkpoint_dir,
                sync_gcs=sync_gcs_flag, gcs_dir=env.gcs_checkpoints_dir, keep_local=env.keep_local_ckpts, is_final=True,
            )

    if use_wandb:
        import wandb

        wandb.finish()


# %% 6. Конфигурация и точка входа (CLI + Kaggle/Colab Notebook)
TRAINING_CONFIG: Dict[str, Any] = {
    "max_steps": 10000,
    "max_session_minutes": 360.0,
    "batch_size": 16,
    "num_cells": 32,
    "gv_batch_size": 32,
    "gv_num_cells": 12,
    "syn_batch_size": 64,
    "rand_wrap_size": 128,
    "ceb_weight": 1.5,
    "lr_emb": 8e-5,
    "lr_enc": 2e-4,
    "lr_dec": 1e-4,
    "gv_weight": 0.5,
    "syn_weight": 0.5,
    "temperature": 0.12,
    "log_every": 20,
    "eval_every": 250,
    "eval_batches": 8,
    "save_every": 1000,
    "resume_ckpt": "auto",
    "gcs_dir": "gs://bebladii-weigths-us/planC/Phase1_Alt_JEPA_v3/checkpoints/",
    "wandb": "auto",
    "wandb_project": "BEBLaDII-PlanC-Phase1-Alt",
    "wandb_name": "phase1-alt-v3-multitoken-jepa",
    "no_gcs": False,
    "smoke_test": False,
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 1 Alt v3: Multitoken Good-View JEPA + Regime B Guard (Colab / Kaggle / Local)")
    p.add_argument("--train-parquet", type=str, nargs="*", default=[])
    p.add_argument("--val-parquet", type=str, nargs="*", default=[])
    p.add_argument("--good-views-parquet", type=str, default="")
    p.add_argument("--word-syn-parquet", type=str, default="")
    p.add_argument("--synonym-pairs-pt", type=str, default="")
    p.add_argument("--stopwords-path", type=str, default="")
    p.add_argument("--max-steps", type=int, default=TRAINING_CONFIG["max_steps"])
    p.add_argument("--max-session-minutes", type=float, default=TRAINING_CONFIG["max_session_minutes"])
    p.add_argument("--batch-size", type=int, default=TRAINING_CONFIG["batch_size"])
    p.add_argument("--num-cells", type=int, default=TRAINING_CONFIG["num_cells"])
    p.add_argument("--gv-batch-size", type=int, default=TRAINING_CONFIG["gv_batch_size"])
    p.add_argument("--gv-num-cells", type=int, default=TRAINING_CONFIG["gv_num_cells"])
    p.add_argument("--syn-batch-size", type=int, default=TRAINING_CONFIG["syn_batch_size"])
    p.add_argument("--rand-wrap-size", type=int, default=TRAINING_CONFIG["rand_wrap_size"])
    p.add_argument("--ceb-weight", type=float, default=TRAINING_CONFIG["ceb_weight"])
    p.add_argument("--lr-emb", type=float, default=TRAINING_CONFIG["lr_emb"])
    p.add_argument("--lr-enc", type=float, default=TRAINING_CONFIG["lr_enc"])
    p.add_argument("--lr-dec", type=float, default=TRAINING_CONFIG["lr_dec"])
    p.add_argument("--gv-weight", type=float, default=TRAINING_CONFIG["gv_weight"])
    p.add_argument("--syn-weight", type=float, default=TRAINING_CONFIG["syn_weight"])
    p.add_argument("--temperature", type=float, default=TRAINING_CONFIG["temperature"])
    p.add_argument("--log-every", type=int, default=TRAINING_CONFIG["log_every"])
    p.add_argument("--eval-every", type=int, default=TRAINING_CONFIG["eval_every"])
    p.add_argument("--eval-batches", type=int, default=TRAINING_CONFIG["eval_batches"])
    p.add_argument("--save-every", type=int, default=TRAINING_CONFIG["save_every"])
    p.add_argument("--resume-ckpt", type=str, default=TRAINING_CONFIG["resume_ckpt"])
    p.add_argument("--gcs-dir", type=str, default=TRAINING_CONFIG["gcs_dir"])
    p.add_argument("--wandb", type=str, default=TRAINING_CONFIG["wandb"], choices=["auto", "online", "disabled"])
    p.add_argument("--wandb-name", type=str, default=TRAINING_CONFIG["wandb_name"])
    p.add_argument("--no-gcs", action="store_true")
    p.add_argument("--smoke-test", action="store_true")
    return p.parse_args()


def main() -> None:
    # При запуске в Jupyter/Kaggle Notebook argv содержит -f kernel.json -> берём TRAINING_CONFIG напрямую
    is_notebook = "ipykernel" in sys.modules
    if is_notebook:
        cfg = dict(TRAINING_CONFIG)
    else:
        args = parse_args()
        cfg = dict(TRAINING_CONFIG)
        cfg.update(vars(args))
    if cfg.get("smoke_test", False):
        cfg["max_steps"] = 3
        cfg["batch_size"] = min(cfg["batch_size"], 4)
        cfg["gv_batch_size"] = min(cfg["gv_batch_size"], 8)
        cfg["syn_batch_size"] = min(cfg["syn_batch_size"], 16)
        cfg["log_every"] = 1
        cfg["eval_every"] = 3
        cfg["eval_batches"] = 2
        cfg["no_gcs"] = True
        cfg["wandb"] = "disabled"
        cfg["resume_ckpt"] = "none"
    train_phase1_alt(cfg)


if __name__ == "__main__":
    main()
