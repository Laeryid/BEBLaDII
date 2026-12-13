# Colab-пайплайн для Phase 1 Alt v2 (Good-View JEPA)

Построен по эталону `experiments/phase 3 alt/Colab/`:
- `run_colab_session.py` — локальный Zero-UI CLI-лаунчер (`google-colab-cli`), заливает `.keys/gcp_sa.json`, `.keys/wandb_key.txt` и свежие локальные скрипты в `/tmp/`, гарантированно останавливает VM в `finally`.
- `colab_remote_train.py` — entrypoint внутри Colab VM (проверка GPU, GCP/W&B auth, `git clone` + override, параллельная загрузка нужных файлов из `gs://bebladii-datasets-us/`, запуск `train_phase1_alt.py`).

## Перед первым запуском: залейте 2 новых файла в GCS (и Kaggle Dataset)
В `BEBLaDII-planС-Phase1-Data\data\` созданы два компактных файла (~10 МБ суммарно):
- `good_views_pairs.parquet` (66 687 пар: RU↔EN, CS↔EN, перефразы)
- `tekken_synonym_pairs.pt` (170 210 пар целых слов Tekken)

Загрузите их в `gs://bebladii-datasets-us/BEBLaDII-planС-Phase1-Data/data/` (и обновите Kaggle Dataset `bogdanbuliakov/bebladii-planc-phase1-data`).

## Шпаргалка по запуску

```powershell
# 1. Проверка GPU, GCS и загрузки файлов (без обучения):
.venv\Scripts\python.exe "experiments\phase 1 alt\Colab\run_colab_session.py" --gpu T4 --check-only

# 2. Smoke-тест (3 шага, без записи в GCS и без W&B):
.venv\Scripts\python.exe "experiments\phase 1 alt\Colab\run_colab_session.py" --gpu T4 --smoke-test

# 3. Боевая сессия на L4 (95 мин, W&B online, чекпоинты в gs://bebladii-weigths-us/planC/Phase1_Alt_JEPA/checkpoints/):
.venv\Scripts\python.exe "experiments\phase 1 alt\Colab\run_colab_session.py" `
  --gpu L4 --assign-retries 5 --max-session-minutes 95 --save-every 500
```
