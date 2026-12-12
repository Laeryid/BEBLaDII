"""
Экспорт `experiments/phase 1 alt/train_phase1_alt.py` в готовый Kaggle GPU блокнот:
  experiments/phase 1 alt/Kaggle/train_phase1_alt_notebook.ipynb

Запуск:
  .venv\\Scripts\\python.exe "experiments\\phase 1 alt\\export_to_notebook.py"
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List


TITLE = "BEBLaDII Phase 1 Alt v2 (Plan C) — Warm-Start Pure Good-View JEPA (Encoder + Decoder Phase 2)"
SUBTITLE = (
    "- **Архитектура:** 100% сохранение `GrassmannianEncoder` (Phase 1) + `GrassmannianDecoder` (Phase 2, 4 слоя + `NoiseRadarHead` + tied head)\n"
    "- **Три потока без «bad views»:**\n"
    "  1. Обычные тексты (`WordAwareElasticChunker` + шум и $\\mathcal{O}(8)$-вращения Фазы 2 + `.detach()` на `NoiseRadarHead` + геометрия Фазы 1)\n"
    "  2. Фразовые *good views* (`good_views_pairs.parquet`: 66.7k пар RU↔EN, CS↔EN, PAWS-EN, RU-Paraphraser) — Grassmannian InfoNCE на `0:96`\n"
    "  3. Словарные обёрточные конструкции (`tekken_synonym_pairs.pt`: 170k пар целых слов) + непарные случайные токены 131K (`rand_wrap_size=16`) при `noise=0`\n"
    "- **Защита 131K словаря:** раздельный LR (`lr_emb=3e-5`, `lr_enc=2e-4`, `lr_dec=1e-4`) + CosineAnnealingLR\n"
    "- **W&B проект:** `BEBLaDII-PlanC-Phase1-Alt`\n"
    "- **GCS чекпоинты:** `gs://bebladii-weigths-us/planC/Phase1_Alt_JEPA/checkpoints/` (авто-резюм)\n"
    "- **Подключите в Kaggle Input:** `bogdanbuliakov/bebladii-planc-phase1-data` (обновлённый с `good_views_pairs.parquet` и `tekken_synonym_pairs.pt`) и `bogdanbuliakov/bebladii-planc-phase2-data`\n"
    "- **Секреты Kaggle:** `WANDB_API_KEY`, `GCP_SA_JSON`"
)


def build_notebook(py_path: Path, ipynb_path: Path) -> None:
    lines = py_path.read_text(encoding="utf-8").splitlines(keepends=True)
    cells: List[Dict[str, Any]] = []

    cells.append({"cell_type": "markdown", "metadata": {}, "source": [f"# {TITLE}\n", "\n"] + [ln + "\n" for ln in SUBTITLE.splitlines()]})

    setup_code = [
        "# 1. Установка пакетов на Kaggle\n",
        "!pip install -q einops wandb\n",
        "\n",
        "# 2. Синхронизация репозитория BEBLaDII\n",
        "import os, sys, subprocess\n",
        "REPO_URL = 'https://github.com/Laeryid/BEBLaDII.git'\n",
        "PROJECT_ROOT = '/kaggle/working/BEBLaDII'\n",
        "if os.path.exists('/kaggle'):\n",
        "    if not os.path.exists(PROJECT_ROOT):\n",
        "        subprocess.run(['git', 'clone', '--depth', '1', REPO_URL, PROJECT_ROOT], check=False)\n",
        "    else:\n",
        "        subprocess.run(['git', '-C', PROJECT_ROOT, 'pull'], check=False)\n",
        "    if PROJECT_ROOT not in sys.path:\n",
        "        sys.path.insert(0, PROJECT_ROOT)\n",
        "    print('[Setup OK] Репозиторий BEBLaDII готов.')\n",
    ]
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": setup_code})

    current_type = "code"
    buf: List[str] = []

    def flush() -> None:
        nonlocal current_type, buf
        while buf and buf[0].strip() == "":
            buf.pop(0)
        while buf and buf[-1].strip() == "":
            buf.pop()
        if buf:
            if current_type == "markdown":
                src = [ln[2:] if ln.startswith("# ") else (ln[1:] if ln.startswith("#") else ln) for ln in buf]
                cells.append({"cell_type": "markdown", "metadata": {}, "source": src})
            else:
                cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": buf})
        buf = []

    for ln in lines:
        if ln.startswith("# %% [markdown]"):
            flush()
            current_type = "markdown"
        elif ln.startswith("# %%"):
            flush()
            title = ln[4:].strip()
            if title:
                cells.append({"cell_type": "markdown", "metadata": {}, "source": [f"## {title}\n"]})
            current_type = "code"
        else:
            buf.append(ln)
    flush()

    nb = {
        "cells": cells,
        "metadata": {
            "language_info": {"name": "python", "version": "3.10"},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "accelerator": "GPU",
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    ipynb_path.parent.mkdir(parents=True, exist_ok=True)
    ipynb_path.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Export] Kaggle notebook saved ({len(cells)} cells): {ipynb_path}")


def main() -> None:
    alt_dir = Path(__file__).resolve().parent
    build_notebook(alt_dir / "train_phase1_alt.py", alt_dir / "Kaggle" / "train_phase1_alt_notebook.ipynb")


if __name__ == "__main__":
    main()
