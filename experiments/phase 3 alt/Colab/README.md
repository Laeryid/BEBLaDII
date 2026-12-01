# Colab-пайплайн для Phase 3 Alt v2: приёмы и инженерные решения

Директория содержит headless-раннер для коротких управляемых сессий обучения на Google Colab (Google AI Pro / Compute Units) без браузера и ручной работы с блокнотами:

- `run_colab_session.py` — локальный CLI-оркестратор (выделение VM, загрузка секретов/скриптов, запуск обучения, гарантированная остановка VM).
- `colab_remote_train.py` — удалённый entrypoint внутри Colab VM (проверка GPU, GCP/W&B auth, клон репо + override, параллельная загрузка датасетов из GCS, запуск `train_phase3_alt.py`).

---

## 1. Zero-UI запуск через `google-colab-cli` и защита Compute Units

- **Без браузера**: используется `google-colab-cli` (`--auth=oauth2`, токен кэшируется в Windows keyring). Не тратится лишняя CPU-сессия на открытую вкладку браузера.
- **Гарантированная остановка VM**: `colab stop -s <session>` и контроль баланса `colab usage` выполняются в блоке `finally` в `run_colab_session.py` — VM освобождается даже при падении обучения или исключении (отключается только явным флагом `--keep`).
- **Корректный код возврата из IPython kernel**: IPython «проглатывает» `SystemExit(1)` и возвращает exit code `0`. Чтобы локальный лаунчер видел реальную ошибку удалённого скрипта, `exec_snippet` запускает `colab_remote_train.py` через `subprocess.Popen` и при `rc != 0` явно бросает `RuntimeError(...)`.

## 2. Устойчивость к `HTTP 503` и обрывам стрима `colab exec`

- **Растущие паузы при выделении GPU**: в пиковые часы `L4` / `A100` часто возвращают `503 Service Unavailable`. Добавлены `--assign-retries N` и `--assign-backoff-sec S` (пауза удваивается: `30с → 60с → 120с → 240с`), а также опциональный `--fallback-gpu` (например, `L4 → A100`).
- **`--timeout 1800` в `colab exec`**: по умолчанию `google-colab-cli` рвёт соединение после **30 секунд тишины** из ядра (`TimeoutError`). Во время обучения на L4 интервал между логами (`log_every=20/50`) или шаг `eval` легко превышает 30 секунд — при этом локальный стрим падает, хотя процесс на VM продолжает работать. Флаг `--timeout 1800` (30 минут) полностью устраняет ложные обрывы.
- **Без слепого ретрая `colab exec`**: повторный `colab exec` при занятом ядре ставится в очередь и запускает обучение повторно сразу после завершения первого прогона. После добавления `--timeout 1800` слепой ретрай убран.

## 3. Детекция окружения: `is_colab` строго до `is_kaggle`

- На стандартных Colab VM существует директория `/kaggle`.
- Наивная проверка `os.path.exists("/kaggle")` ошибочно классифицирует Colab как Kaggle, из-за чего ломаются пути к весам энкодера/декодера и чекпоинтам.
- В `train_phase3_alt.py` (`AltEnvironmentConfig`) `is_colab` проверяется **первым** (`COLAB_RELEASE_TAG` или `/content`), а `is_kaggle` — только при `not is_colab` и по `KAGGLE_KERNEL_RUN_TYPE` / `/kaggle/working`.

## 4. Передача секретов в headless-режиме (без `google.colab.userdata`)

- Механизм `google.colab.userdata` (Colab Secrets) **не работает** в headless-сессиях `google-colab-cli`, так как требует браузерный фронтенд и выдачу доступа на конкретный блокнот.
- Вместо этого `run_colab_session.py` загружает локальные ключи по HTTPS через `colab upload` в эфемерный `/tmp/` (`/tmp/gcp_sa.json`, `/tmp/wandb_key.txt`):
  - приоритет W&B ключа: `.keys/wandb_key.txt` → корневой `wandb_key.txt`;
  - ключи не попадают в аргументы командной строки, логи и git, а `/tmp/` уничтожается вместе с VM при `colab stop`.
- В `setup_colab_secrets()` внутри `train_phase3_alt.py` сохранён fallback на `google.colab.userdata` на случай ручного запуска в браузерном блокноте.

## 5. Быстрая синхронизация данных из GCS (~19 сек вместо ~166 сек)

- **Устойчивость к кириллице в именах папок GCS**: в бакете `gs://bebladii-datasets-us/` директории `BEBLaDII-planС-Phase1-Data` и `Phase2-Data` содержат кириллическую `С` (`\u0421`). Вместо хардкода пути `colab_remote_train.py` делает `gsutil ls gs://bebladii-datasets-us/` и динамически находит записи, оканчивающиеся на `Phase1-Data` / `Phase2-Data`.
- **Выборочная параллельная загрузка**: вместо скачивания всего бакета целиком через `ThreadPoolExecutor(max_workers=5)` параллельно (`gsutil -q cp -n`) скачиваются только **5 файлов**, реально нужных для GPU-обучения Phase 3 Alt:
  1. `tekken_stopwords_mask.pt`
  2. `weights_emb_int8_fp16.pt`
  3. `train_phase2.parquet`
  4. `val_phase2.parquet`
  5. `weights_fp16.pt`
- **Локальный override без коммита**: после `git clone --depth 1` лаунчер поверх копирует локальный `train_phase3_alt.py` из `/tmp/train_phase3_alt_override.py` (отключается флагом `--no-sync-local-script`). Это позволяет оперативно проверять локальные правки в Colab до пуша в `main`.

## 6. Бюджетный автостоп (`--max-session-minutes`) и экономия диска

- **Автостоп по среднему времени чекпоинта** (реализован в `train_phase3_alt.py` для всех платформ, включая DDP): после каждого регулярного чекпоинта (`step % save_every == 0`) вычисляется `avg_ckpt_min = (elapsed_min / done_steps) * save_every`. Если `remaining_min < avg_ckpt_min`, обучение останавливается сразу после сохранения, не сжигая Compute Units на шаги, которые не успеют сохраниться в GCS.
- **Очистка локальных чекпоинтов**: на Colab (`keep_local=False`) после успешной загрузки `.pt` в `gs://bebladii-weigths-us/...` локальные старые чекпоинты не копятся на диске `/content`.

---

## Быстрая шпаргалка по запуску

```powershell
# 1. Проверка GPU, GCS и загрузки 5 файлов (без обучения):
.venv\Scripts\python.exe "experiments\phase 3 alt\Colab\run_colab_session.py" --gpu T4 --check-only

# 2. Smoke-тест (2 шага, без записи в GCS и без W&B):
.venv\Scripts\python.exe "experiments\phase 3 alt\Colab\run_colab_session.py" --gpu T4 --smoke-test

# 3. Боевая сессия на L4 (95 мин, 5 попыток с растущей паузой, DCA LR=1.5e-3, high_noise):
.venv\Scripts\python.exe "experiments\phase 3 alt\Colab\run_colab_session.py" `
  --gpu L4 --assign-retries 5 --assign-backoff-sec 30 `
  --profile safe --max-session-minutes 95 --save-every 250
```
