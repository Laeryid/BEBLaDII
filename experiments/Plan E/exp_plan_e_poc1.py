"""Plan E — PoC 1: Split-Backbone Edit Flows (Qwen3-0.6B) + Grassmannian CLM Bench.

Tests three core hypotheses in one reproducible run (~10-15 min on Colab T4/L4):
  H1 (CLM Key Geometry Bench): On frozen layer L_mid=12 of Qwen3-0.6B, compare
      MeanPool vs MaxSim vs Grassmannian Gr(k, d) (k=4, 8) for Single Retrieval,
      Ambiguous OR ("maybe A or maybe B"), and Quantum Hypothesis Elimination
      (I - P_bad -> surface B).
  H2 (Split-Backbone Edit Flows Surgery): Freeze layers 0..L_mid-1 (causal),
      train LoRA on layers L_mid..27 (bidirectional on answer canvas) + lightweight
      Edit Heads (ins/del/sub + shared frozen lm_head) using exact CTMC Bregman
      divergence loss (Havasi et al., 2025, arXiv:2506.09018) on a RU+EN mixture:
        (a) Free RU+EN Q&A generation from empty canvas (∅ -> answer),
        (b) Unseen CLM card execution (∅ + CLM{relation, value} -> answer),
        (c) Error-correction revision (wrong_draft + CLM{pitfall} -> fixed answer).
  H3 (Mid-Flight CLM Injection Demo): Start generation without memory, query the
      Grassmannian CLM index mid-trajectory from layer-12 latents, inject the
      retrieved card, reset t -> 0.25, and log step-by-step canvas revision.

Supports `--smoke` mode on CPU (tiny 4-layer Qwen3 config) to verify all math,
4D split masks (strict causality bottom / bidirectionality top), Levenshtein
alignment, Bregman loss, Tau-Leaping, and CLM index before spending Colab CU.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

EPS_TOK = -1


# =============================================================================
# 1. Bilingual Diagnostic & Skill Corpus (CLM Cases + Combinatorial Generator)
# =============================================================================

CLM_CASES: List[Dict[str, object]] = [
    {
        "id": "oom_nginx",
        "lang": "ru",
        "relation": "checklist",
        "symptom_train": "Сервер внезапно падает под пиковой нагрузкой, клиенты получают Connection reset by peer.",
        "symptom_val": "Под высокой нагрузкой воркеры сервера обрывают соединения с ошибкой сброса TCP.",
        "value": "Проверь dmesg на OOM killer, лимит ulimit -n и keepalive_timeout в /etc/nginx/nginx.conf.",
        "answer": "При сбросе соединений под нагрузкой проверь dmesg на OOM killer, лимит ulimit -n и keepalive_timeout в /etc/nginx/nginx.conf.",
        "wrong_draft": "Скорее всего сломался DNS-резолвер. Перезапусти systemd-resolved и проверь /etc/resolv.conf.",
        "keywords": ["dmesg", "OOM", "ulimit", "keepalive_timeout"],
        "wrong_keywords": ["DNS", "resolv.conf"],
    },
    {
        "id": "pg_deadlock",
        "lang": "ru",
        "relation": "checklist",
        "symptom_train": "PostgreSQL периодически откатывает транзакции с ошибкой deadlock detected во время фоновых задач.",
        "symptom_val": "База Postgres в кроне падает из-за взаимной блокировки параллельных апдейтов.",
        "value": "Посмотри pg_stat_activity, включи log_lock_waits и отсортируй порядок UPDATE по первичному ключу.",
        "answer": "Для устранения deadlock в PostgreSQL проверь pg_stat_activity, включи log_lock_waits и упорядочи UPDATE по первичному ключу.",
        "wrong_draft": "Базе не хватает места на диске. Увеличь shared_buffers и очисти каталог /tmp.",
        "keywords": ["pg_stat_activity", "log_lock_waits", "UPDATE"],
        "wrong_keywords": ["shared_buffers", "/tmp"],
    },
    {
        "id": "redis_eviction",
        "lang": "ru",
        "relation": "pitfall",
        "symptom_train": "Сессии пользователей в Redis пропадают раньше TTL, хотя память сервера свободна.",
        "symptom_val": "Ключи авторизации исчезают из кэша Redis задолго до истечения срока жизни.",
        "value": "Это не баг TTL: проверь maxmemory и maxmemory-policy (allkeys-lru вытесняет сессии при лимите).",
        "answer": "Проблема не в TTL: проверь maxmemory и maxmemory-policy, так как allkeys-lru вытесняет активные сессии при достижении лимита.",
        "wrong_draft": "Увеличь системное время NTP на хосте, потому что часы сбивают срок жизни ключей.",
        "keywords": ["maxmemory", "allkeys-lru"],
        "wrong_keywords": ["NTP", "часы"],
    },
    {
        "id": "docker_dns_slow",
        "lang": "ru",
        "relation": "pitfall",
        "symptom_train": "Внутри Docker-контейнеров каждый HTTP-запрос к внешнему API тормозит ровно на 5 секунд.",
        "symptom_val": "Сетевые вызовы из контейнера стабильно зависают на пять секунд перед ответом.",
        "value": "Ровно 5 секунд — это таймаут AAAA/IPv6 DNS-запроса: добавь options single-request-reopen или отключи ndots:5.",
        "answer": "Задержка ровно в 5 секунд указывает на таймаут IPv6/AAAA DNS: добавь options single-request-reopen или уменьши ndots.",
        "wrong_draft": "Узкое место в CPU контейнера. Подними лимит cpu_quota в docker-compose.yml.",
        "keywords": ["AAAA", "single-request-reopen", "ndots"],
        "wrong_keywords": ["cpu_quota", "docker-compose"],
    },
    {
        "id": "disk_inodes",
        "lang": "ru",
        "relation": "pitfall",
        "symptom_train": "Linux пишет No space left on device, но df -h показывает 40% свободного места.",
        "symptom_val": "Приложение не может создать файл из-за нехватки места, хотя на диске ещё десятки гигабайт.",
        "value": "Кончились иноды, а не байты: проверь df -i и найди папку с миллионами мелких файлов в /var/spool или /tmp.",
        "answer": "Закончились иноды, а не свободные байты: выполни df -i и очисти мелкие файлы в /var/spool или /tmp.",
        "wrong_draft": "Нужно расширить раздел LVM командой lvextend и переформатировать диск.",
        "keywords": ["df -i", "иноды", "/var/spool"],
        "wrong_keywords": ["lvextend", "переформатировать"],
    },
    {
        "id": "cuda_oom_frag",
        "lang": "ru",
        "relation": "checklist",
        "symptom_train": "PyTorch падает с CUDA out of memory на шаге валидации, хотя обучение шло стабильно.",
        "symptom_val": "Видеопамять на GPU заканчивается именно во время eval, несмотря на успешный train.",
        "value": "Оберни валидацию в torch.no_grad(), проверь накопление графа потерь (loss.item()) и задай PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True.",
        "answer": "На валидации используй torch.no_grad(), сохраняй скаляры через loss.item() и включи PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True.",
        "wrong_draft": "Уменьши learning rate оптимизатора и отключи перемешивание батчей в DataLoader.",
        "keywords": ["torch.no_grad", "loss.item", "expandable_segments"],
        "wrong_keywords": ["learning rate", "перемешивание"],
    },
    {
        "id": "ssl_chain",
        "lang": "ru",
        "relation": "checklist",
        "symptom_train": "Браузер открывает сайт нормально, но Python requests и curl падают с SSLCertVerificationError.",
        "symptom_val": "Веб-страница работает в Chrome, однако скрипты на Python отвергают TLS-сертификат.",
        "value": "Сервер отдаёт leaf-сертификат без промежуточной цепочки: пропиши fullchain.pem в ssl_certificate вместо cert.pem.",
        "answer": "Проблема в неполной цепочке сертификатов: укажи fullchain.pem в ssl_certificate вместо cert.pem.",
        "wrong_draft": "Переустанови пакет OpenSSL на клиенте и отключи проверку verify=False.",
        "keywords": ["fullchain.pem", "ssl_certificate"],
        "wrong_keywords": ["verify=False", "OpenSSL"],
    },
    {
        "id": "kafka_rebalance",
        "lang": "ru",
        "relation": "pitfall",
        "symptom_train": "Консьюмеры Kafka постоянно перебалансируются и заново читают одни и те же сообщения.",
        "symptom_val": "Группа подписчиков Kafka входит в бесконечный ребаланс и дублирует обработку батчей.",
        "value": "Обработка батча дольше max.poll.interval.ms: уменьши max.poll.records или увеличь max.poll.interval.ms.",
        "answer": "Причина в превышении max.poll.interval.ms при обработке батча: уменьши max.poll.records или увеличь max.poll.interval.ms.",
        "wrong_draft": "Увеличь число партиций топика в два раза и перезапусти брокеры Zookeeper.",
        "keywords": ["max.poll.interval.ms", "max.poll.records"],
        "wrong_keywords": ["Zookeeper", "партиций"],
    },
    {
        "id": "sqlite_locked",
        "lang": "ru",
        "relation": "recipe",
        "symptom_train": "Многопоточный Python-сервис на SQLite часто падает с OperationalError: database is locked.",
        "symptom_val": "При параллельной записи и чтении SQLite возвращает ошибку блокировки файла базы.",
        "value": "Включи PRAGMA journal_mode=WAL и задай busy_timeout=5000 на каждом соединении.",
        "answer": "Для параллельной работы SQLite включи PRAGMA journal_mode=WAL и установи busy_timeout=5000.",
        "wrong_draft": "Создай дополнительные B-tree индексы на все строковые колонки таблицы.",
        "keywords": ["journal_mode=WAL", "busy_timeout"],
        "wrong_keywords": ["B-tree", "индексы"],
    },
    {
        "id": "systemd_env",
        "lang": "ru",
        "relation": "checklist",
        "symptom_train": "Скрипт отлично запускается из терминала, но падает с exit code 1 при старте через systemd.",
        "symptom_val": "Демон работает вручную в bash, но не стартует как юнит systemd.",
        "value": "Проверь journalctl -u, абсолютный путь к .venv/bin/python, WorkingDirectory и EnvironmentFile в unit-файле.",
        "answer": "Проверь journalctl -u, укажи абсолютный путь к .venv/bin/python, WorkingDirectory и EnvironmentFile в unit-файле.",
        "wrong_draft": "Выдай права chmod 777 на всю домашнюю директорию пользователя.",
        "keywords": ["journalctl", "WorkingDirectory", "EnvironmentFile"],
        "wrong_keywords": ["chmod 777"],
    },
    {
        "id": "cors_preflight",
        "lang": "ru",
        "relation": "pitfall",
        "symptom_train": "Фронтенд получает ошибку CORS только на POST-запросах с заголовком Authorization, хотя GET работает.",
        "symptom_val": "Браузер блокирует POST API-вызовы с токеном, но простые GET-запросы проходят.",
        "value": "Нужно разрешить OPTIONS preflight без авторизации и вернуть Access-Control-Allow-Headers: Authorization, Content-Type.",
        "answer": "Разреши preflight-запросы OPTIONS без токена и добавь Authorization в Access-Control-Allow-Headers.",
        "wrong_draft": "Поменяй метод отправки на PUT и перекодируй тело запроса в base64.",
        "keywords": ["OPTIONS", "Access-Control-Allow-Headers", "Authorization"],
        "wrong_keywords": ["base64", "PUT"],
    },
    {
        "id": "python_gil_io",
        "lang": "ru",
        "relation": "pitfall",
        "symptom_train": "Асинхронный FastAPI-сервер зависает целиком на время одного тяжёлого запроса к базе.",
        "symptom_val": "Все параллельные запросы в FastAPI встают в очередь, пока выполняется один эндпоинт.",
        "value": "Внутри async def вызвана блокирующая синхронная библиотека (requests/psycopg2): убери async или замени на httpx/asyncpg.",
        "answer": "Блокирующий вызов внутри async def стопорит event loop: используй httpx/asyncpg или вынеси код в sync def.",
        "wrong_draft": "Добавь больше RAM серверу и отключи сборщик мусора gc.disable().",
        "keywords": ["async def", "event loop", "asyncpg"],
        "wrong_keywords": ["gc.disable", "RAM"],
    },
    {
        "id": "k8s_crashloop_probe",
        "lang": "en",
        "relation": "checklist",
        "symptom_train": "Kubernetes pod enters CrashLoopBackOff right after startup with exit code 137.",
        "symptom_val": "A container in Kubernetes keeps getting killed with code 137 seconds after boot.",
        "value": "Exit 137 is SIGKILL: check kubectl describe pod for OOMKilled or increase livenessProbe initialDelaySeconds.",
        "answer": "Exit code 137 means SIGKILL: run kubectl describe pod to check OOMKilled and increase livenessProbe initialDelaySeconds.",
        "wrong_draft": "Change the Ingress TLS cipher suite and restart CoreDNS pods.",
        "keywords": ["SIGKILL", "OOMKilled", "livenessProbe"],
        "wrong_keywords": ["CoreDNS", "Ingress"],
    },
    {
        "id": "git_lfs_pointer",
        "lang": "en",
        "relation": "pitfall",
        "symptom_train": "PyTorch torch.load fails with invalid load key 'v' when loading a checkpoint cloned from Git.",
        "symptom_val": "Loading a model weights file from a freshly cloned repo throws invalid load key v.",
        "value": "The file is a Git LFS pointer text starting with 'version https://git-lfs': run git lfs install && git lfs pull.",
        "answer": "The checkpoint is a Git LFS text pointer rather than binary weights: run git lfs install and git lfs pull.",
        "wrong_draft": "Downgrade PyTorch to version 1.12 and convert the tensor to numpy.",
        "keywords": ["Git LFS", "git lfs pull"],
        "wrong_keywords": ["Downgrade", "numpy"],
    },
    {
        "id": "nginx_502_socket",
        "lang": "en",
        "relation": "checklist",
        "symptom_train": "Nginx returns 502 Bad Gateway intermittently when proxying to Gunicorn workers.",
        "symptom_val": "Users occasionally see 502 errors in front of a Python Gunicorn upstream.",
        "value": "Check /var/log/nginx/error.log, align Gunicorn timeout with proxy_read_timeout, and check worker OOM restarts.",
        "answer": "Inspect /var/log/nginx/error.log, match Gunicorn timeout with proxy_read_timeout, and verify workers are not OOM-killed.",
        "wrong_draft": "Clear browser cookies and switch the frontend bundle to HTTP/1.0.",
        "keywords": ["error.log", "proxy_read_timeout", "Gunicorn"],
        "wrong_keywords": ["cookies", "HTTP/1.0"],
    },
    {
        "id": "postgres_bloat",
        "lang": "en",
        "relation": "checklist",
        "symptom_train": "Simple SELECT count queries on a small Postgres table suddenly take 20 seconds.",
        "symptom_val": "Query latency degraded sharply on a frequently updated PostgreSQL table with few live rows.",
        "value": "Check n_dead_tup in pg_stat_user_tables; heavy dead-tuple bloat requires tuning autovacuum_vacuum_scale_factor.",
        "answer": "Check n_dead_tup in pg_stat_user_tables for dead-tuple bloat and tune autovacuum_vacuum_scale_factor.",
        "wrong_draft": "Rewrite the SELECT into a recursive CTE and disable SSL encryption.",
        "keywords": ["n_dead_tup", "pg_stat_user_tables", "autovacuum"],
        "wrong_keywords": ["recursive CTE", "SSL"],
    },
    {
        "id": "tcp_time_wait",
        "lang": "en",
        "relation": "pitfall",
        "symptom_train": "High-throughput scraper fails with Cannot assign requested address after running for two minutes.",
        "symptom_val": "Outbound HTTP client exhausts local ports and throws EADDRNOTAVAIL under heavy load.",
        "value": "Ephemeral ports are stuck in TIME_WAIT: reuse HTTP keep-alive connection pools and check net.ipv4.ip_local_port_range.",
        "answer": "Local ephemeral ports are exhausted in TIME_WAIT: enable HTTP keep-alive pooling and check ip_local_port_range.",
        "wrong_draft": "Switch the network card MTU to 576 bytes and flush ARP tables.",
        "keywords": ["TIME_WAIT", "keep-alive", "ip_local_port_range"],
        "wrong_keywords": ["MTU", "ARP"],
    },
    {
        "id": "fp16_grad_nan",
        "lang": "en",
        "relation": "pitfall",
        "symptom_train": "Mixed-precision FP16 training produces NaN loss right after step 100 despite small learning rate.",
        "symptom_val": "Training diverges to NaN in float16 autocast even with conservative lr.",
        "value": "FP16 overflows above 65504 in attention scores or squared norms: switch to bf16 or force float32 in reductions and softmax.",
        "answer": "FP16 overflows above 65504 in reductions and norms: use bf16 or compute norms and softmax strictly in float32.",
        "wrong_draft": "Double the batch size and replace AdamW with plain SGD without momentum.",
        "keywords": ["65504", "bf16", "float32"],
        "wrong_keywords": ["SGD", "Double"],
    },
    {
        "id": "grpc_deadline",
        "lang": "en",
        "relation": "checklist",
        "symptom_train": "Microservice RPC calls fail with DEADLINE_EXCEEDED even though server logs show fast 10ms processing.",
        "symptom_val": "gRPC clients report deadline exceeded while backend latency metrics stay under 15ms.",
        "value": "Check client connection pool starvation, HTTP/2 MAX_CONCURRENT_STREAMS, and threadpool queue delay before handler entry.",
        "answer": "Check HTTP/2 MAX_CONCURRENT_STREAMS, client channel pool saturation, and threadpool queueing delay before handler execution.",
        "wrong_draft": "Switch serialization from Protobuf to indented JSON strings.",
        "keywords": ["MAX_CONCURRENT_STREAMS", "threadpool", "channel"],
        "wrong_keywords": ["JSON", "Protobuf"],
    },
    {
        "id": "linux_zombie",
        "lang": "en",
        "relation": "pitfall",
        "symptom_train": "Container fails to spawn subprocesses with Resource temporarily unavailable while CPU is idle.",
        "symptom_val": "Fork calls fail inside a container even though memory and CPU usage are low.",
        "value": "PID limit reached due to unreaped zombie processes: run ps aux | grep Z and launch container with --init (tini).",
        "answer": "PID exhaustion from zombie processes: inspect with ps aux for Z state and run the container with --init (tini).",
        "wrong_draft": "Disable swap partitions on the host kernel and set vm.swappiness=0.",
        "keywords": ["zombie", "--init", "tini"],
        "wrong_keywords": ["swappiness", "swap"],
    },
    {
        "id": "cron_path",
        "lang": "ru",
        "relation": "checklist",
        "symptom_train": "Задача в crontab не выполняется по расписанию, хотя команда вручную работает без ошибок.",
        "symptom_val": "Крон-скрипт молча не отрабатывает ночью, но при запуске из консоли всё отлично.",
        "value": "У cron урезанный PATH и нет профилей shell: укажи полные пути к бинарникам, перенаправь stderr в лог и проверь /var/log/syslog.",
        "answer": "У cron минимальный PATH: пропиши абсолютные пути к командам, логируй stderr и проверь /var/log/syslog.",
        "wrong_draft": "Переведи системный часовой пояс на UTC-8 и перезапусти sshd.",
        "keywords": ["PATH", "stderr", "/var/log/syslog"],
        "wrong_keywords": ["sshd", "UTC-8"],
    },
    {
        "id": "mysql_utf8mb4",
        "lang": "ru",
        "relation": "pitfall",
        "symptom_train": "MySQL падает с ошибкой Incorrect string value при сохранении эмодзи от пользователей.",
        "symptom_val": "Запись комментария с emoji в базу MySQL вызывает сбой кодировки строки.",
        "value": "Кодировка utf8 в MySQL — это 3-байтный utf8mb3: переведи таблицу и соединение на utf8mb4_unicode_ci.",
        "answer": "В MySQL кодировка utf8 хранит только 3 байта: смени кодировку таблицы и клиента на utf8mb4_unicode_ci.",
        "wrong_draft": "Увеличь длину поля VARCHAR до 65000 символов.",
        "keywords": ["utf8mb3", "utf8mb4"],
        "wrong_keywords": ["VARCHAR", "65000"],
    },
    {
        "id": "s3_etag_multipart",
        "lang": "en",
        "relation": "fact",
        "symptom_train": "MD5 checksum verification against S3 ETag fails only for files larger than 50 MB.",
        "symptom_val": "Large uploads to S3 return an ETag that never matches the local MD5 hash.",
        "value": "For multipart uploads, S3 ETag is MD5 of concatenated part MD5s followed by -<part_count>, not the full-file MD5.",
        "answer": "Multipart S3 uploads compute ETag as the MD5 of part MD5s with a -<part_count> suffix instead of the whole-file MD5.",
        "wrong_draft": "S3 silently compresses files over 50 MB using gzip before hashing.",
        "keywords": ["multipart", "part_count", "MD5"],
        "wrong_keywords": ["gzip", "compresses"],
    },
    {
        "id": "windows_crlf_bash",
        "lang": "ru",
        "relation": "pitfall",
        "symptom_train": "Bash-скрипт в Linux падает с /bin/bash^M: bad interpreter: No such file or directory.",
        "symptom_val": "После редактирования на Windows sh-файл не запускается в Linux из-за ошибки интерпретатора.",
        "value": "В файле окончания строк Windows CRLF: прогони dos2unix script.sh или sed -i 's/\\r$//' script.sh.",
        "answer": "Причина в переводах строк CRLF: конвертируй файл в LF через dos2unix или sed -i 's/\\r$//'.",
        "wrong_draft": "Установи пакет build-essential и пересобери ядро Linux.",
        "keywords": ["CRLF", "dos2unix", "sed"],
        "wrong_keywords": ["build-essential", "ядро"],
    },
]


# Synthetic combinatorial generator with STRICT train/val entity split so the
# model learns generalizable CLM reading + revision rather than memorizing 24 items.
TRAIN_SERVICES = [
    ("auth-api", "E_TOKEN_SKEW", "/etc/auth/jwt.yaml", "clock_skew_sec=30", "перезапусти redis"),
    ("billing-worker", "ERR_LOCK_TIMEOUT", "/etc/billing/db.ini", "lock_timeout=5s", "увеличь swap"),
    ("search-indexer", "ES_CIRCUIT_OPEN", "/etc/elastic/jvm.options", "Xmx4g", "очисти кэш браузера"),
    ("media-transcoder", "FF_PIPE_BROKEN", "/etc/media/ffmpeg.conf", "threads=4", "обнови драйвер звука"),
    ("mail-relay", "SMTP_451_RATE", "/etc/postfix/main.cf", "anvil_rate_time_unit=60s", "переустанови curl"),
    ("metrics-agent", "PROM_SCRAPE_OOM", "/etc/prom/scrape.yml", "sample_limit=5000", "удали /var/log"),
    ("gateway-proxy", "UPSTREAM_504", "/etc/envoy/envoy.yaml", "idle_timeout=15s", "смени DNS на 1.1.1.1"),
    ("queue-broker", "AMQP_PREFETCH_FULL", "/etc/rabbit/rabbitmq.conf", "consumer_timeout=30000", "добавь ядра CPU"),
    ("cache-shard", "MEMC_SLAB_FULL", "/etc/memcached.conf", "slab_automove=1", "отключи firewall"),
    ("sync-daemon", "INOTIFY_LIMIT", "/etc/sysctl.d/99-watch.conf", "max_user_watches=524288", "переформатируй ext4"),
    ("etl-runner", "PARQUET_SCHEMA_MISMATCH", "/opt/etl/schema.json", "coerce_int64=true", "отключи gzip"),
    ("chat-socket", "WS_1006_ABNORMAL", "/etc/haproxy/haproxy.cfg", "timeout tunnel 3600s", "перезагрузи роутер"),
    ("vector-store", "HNSW_EF_TOO_LOW", "/etc/qdrant/config.yaml", "ef_search=128", "уменьши batch_size"),
    ("gpu-scheduler", "NCCL_RING_HANG", "/etc/nccl.conf", "NCCL_IB_DISABLE=1", "поменяй токенизатор"),
    ("backup-cron", "TAR_FILE_CHANGED", "/etc/backup/job.conf", "ignore_failed_read=1", "увеличь RAM"),
    ("cdn-edge", "VARNISH_503_FETCH", "/etc/varnish/default.vcl", "first_byte_timeout=30s", "сбрось SSH-ключи"),
]

VAL_SERVICES = [
    ("ledger-node", "ERR_QUORUM_LOST", "/etc/ledger/raft.toml", "election_timeout_ms=1500", "очисти /tmp"),
    ("vision-infer", "ONNX_EP_FALLBACK", "/etc/vision/runtime.yaml", "intra_op_threads=6", "установи nginx"),
    ("telemetry-sink", "CH_TOO_MANY_PARTS", "/etc/clickhouse/merge.xml", "parts_to_delay_insert=300", "проверь NTP"),
    ("webhook-router", "TLS_HANDSHAKE_EOF", "/etc/caddy/Caddyfile", "tls_min_version=1.2", "добавь swap-файл"),
    ("build-runner", "CARGO_LOCK_BUSY", "/etc/ci/runner.toml", "concurrency=2", "смени шрифт консоли"),
    ("audio-stream", "RTP_JITTER_DROP", "/etc/rtp/media.ini", "jitter_buffer_ms=80", "обнови BIOS"),
]


def build_synthetic_clm_examples(
    services: Sequence[Tuple[str, str, str, str, str]],
    n_examples: int,
    rng: random.Random,
) -> List[Dict[str, object]]:
    """Generate diverse RU/EN training & unseen-val examples for CLM use & revision."""
    out: List[Dict[str, object]] = []
    for _ in range(n_examples):
        svc, code, cfg, param, wrong_fix = rng.choice(services)
        lang = rng.choice(["ru", "en"])
        mode = rng.choice(["from_empty_checklist", "from_empty_fact", "revise_pitfall"])
        if lang == "ru":
            prompt = f"Сервис {svc} падает с ошибкой {code}. Что проверить?"
            if mode == "from_empty_checklist":
                rel = "checklist"
                mem = f"Проверь конфиг {cfg} и параметр {param}."
                ans = f"При ошибке {code} в {svc} открой {cfg} и проверь параметр {param}."
                draft = ""
            elif mode == "from_empty_fact":
                rel = "fact"
                mem = f"Ошибка {code} возникает из-за неверного {param} в файле {cfg}."
                ans = f"Причина {code} — настройка {param} в {cfg}. Исправь это значение."
                draft = ""
            else:
                rel = "pitfall"
                mem = f"Это не лечится действием «{wrong_fix}». Нужен параметр {param} в {cfg}."
                draft = f"Для ошибки {code} в {svc} просто {wrong_fix}."
                ans = f"Не нужно {wrong_fix}: при {code} в {svc} исправь {param} в {cfg}."
        else:
            prompt = f"Service {svc} crashes with {code}. What should I check?"
            if mode == "from_empty_checklist":
                rel = "checklist"
                mem = f"Inspect {cfg} and verify {param}."
                ans = f"For {code} in {svc}, inspect {cfg} and check {param}."
                draft = ""
            elif mode == "from_empty_fact":
                rel = "fact"
                mem = f"{code} is triggered by misconfigured {param} inside {cfg}."
                ans = f"{code} is caused by {param} in {cfg}. Update that setting."
                draft = ""
            else:
                rel = "pitfall"
                mem = f"Do not rely on '{wrong_fix}'. Fix {param} inside {cfg} instead."
                draft = f"To resolve {code} in {svc}, just try {wrong_fix}."
                ans = f"Avoid {wrong_fix}: for {code} in {svc}, fix {param} in {cfg}."

        out.append({
            "mode": mode,
            "lang": lang,
            "prompt": prompt,
            "relation": rel,
            "memory": mem,
            "draft": draft,
            "answer": ans,
            "keywords": [cfg, param],
            "wrong_keywords": [wrong_fix] if draft else [],
        })
    return out


# Built-in fallback RU+EN general Q&A (supplemented by HF dataset on Colab)
BUILTIN_QA: List[Tuple[str, str]] = [
    ("Что такое рекурсия в программировании?", "Рекурсия — это способ решения задачи, когда функция вызывает саму себя на более простой подзадаче до базового случая."),
    ("Зачем нужен индекс в базе данных?", "Индекс ускоряет поиск строк по столбцам, избавляя базу от полного сканирования таблицы, ценой дополнительной памяти и замедления записи."),
    ("Чем отличается TCP от UDP?", "TCP гарантирует доставку и порядок пакетов с подтверждением, а UDP отправляет датаграммы без установки соединения ради минимальной задержки."),
    ("Как работает сборщик мусора?", "Сборщик мусора автоматически находит в памяти объекты, на которые больше нет ссылок из программы, и освобождает занятое ими место."),
    ("Почему вода кипит при более низкой температуре в горах?", "На высоте атмосферное давление ниже, поэтому давление насыщенного пара воды сравнивается с внешним при меньшей температуре."),
    ("Что делает команда git rebase?", "Команда git rebase переносит коммиты текущей ветки поверх нового базового коммита, создавая линейную историю изменений."),
    ("What is a hash table?", "A hash table maps keys to values using a hash function to compute array indices, giving O(1) average lookup and insertion."),
    ("Why do transformers use positional encodings?", "Self-attention is permutation-invariant, so positional encodings inject token order information into the hidden representations."),
    ("What is the difference between a process and a thread?", "A process has its own isolated address space, whereas threads share the memory of their parent process while running independent execution stacks."),
    ("How does gradient clipping help training?", "Gradient clipping caps the norm of gradients before an optimizer step, preventing exploding updates and stabilizing deep network training."),
    ("Explain virtual memory briefly.", "Virtual memory maps program addresses to physical RAM and disk pages, isolating processes and letting applications exceed physical RAM."),
    ("What is idempotency in HTTP?", "An HTTP method is idempotent if repeating the exact same request multiple times produces the same server state as sending it once."),
]


def load_hf_bilingual_qa(max_per_lang: int = 400) -> List[Tuple[str, str]]:
    """Optionally load short RU + EN Q&A pairs from HuggingFace datasets."""
    pairs: List[Tuple[str, str]] = []
    try:
        from datasets import load_dataset

        # Compact English instructions
        try:
            ds_en = load_dataset("yahma/alpaca-cleaned", split="train", streaming=True)
            cnt = 0
            for row in ds_en:
                inp = (row.get("input") or "").strip()
                inst = (row.get("instruction") or "").strip()
                out = (row.get("output") or "").strip()
                if inp or not inst or not out:
                    continue
                if 15 <= len(inst) <= 120 and 25 <= len(out) <= 180 and "\n" not in out:
                    pairs.append((inst, out))
                    cnt += 1
                    if cnt >= max_per_lang:
                        break
            print(f"[Data] Loaded {cnt} EN Q&A pairs from yahma/alpaca-cleaned", flush=True)
        except Exception as e:
            print(f"[Data] EN HF dataset skipped: {e}", flush=True)

        # Compact Russian instructions
        try:
            ds_ru = load_dataset("d0rj/alpaca-cleaned-ru", split="train", streaming=True)
            cnt = 0
            for row in ds_ru:
                inp = (row.get("input") or "").strip()
                inst = (row.get("instruction") or "").strip()
                out = (row.get("output") or "").strip()
                if inp or not inst or not out:
                    continue
                if 15 <= len(inst) <= 120 and 25 <= len(out) <= 180 and "\n" not in out:
                    pairs.append((inst, out))
                    cnt += 1
                    if cnt >= max_per_lang:
                        break
            print(f"[Data] Loaded {cnt} RU Q&A pairs from d0rj/alpaca-cleaned-ru", flush=True)
        except Exception as e:
            print(f"[Data] RU HF dataset skipped: {e}", flush=True)
    except Exception as e:
        print(f"[Data] `datasets` unavailable, using builtin Q&A only: {e}", flush=True)

    return pairs


# =============================================================================
# 2. Exact Levenshtein Alignment & Edit Flows Path Sampling
# =============================================================================

def levenshtein_align(src: Sequence[int], dst: Sequence[int]) -> Tuple[List[int], List[int]]:
    """Optimal Levenshtein alignment in augmented alphabet (V U {EPS_TOK})."""
    n, m = len(src), len(dst)
    if n == 0:
        return [EPS_TOK] * m, list(dst)
    if m == 0:
        return list(src), [EPS_TOK] * n

    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        si = src[i - 1]
        row_cur = dp[i]
        row_prev = dp[i - 1]
        for j in range(1, m + 1):
            cost_sub = row_prev[j - 1] + (0 if si == dst[j - 1] else 1)
            cost_del = row_prev[j] + 1
            cost_ins = row_cur[j - 1] + 1
            best = cost_sub
            if cost_del < best:
                best = cost_del
            if cost_ins < best:
                best = cost_ins
            row_cur[j] = best

    z0: List[int] = []
    z1: List[int] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (0 if src[i - 1] == dst[j - 1] else 1):
            z0.append(src[i - 1])
            z1.append(dst[j - 1])
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            z0.append(src[i - 1])
            z1.append(EPS_TOK)
            i -= 1
        else:
            z0.append(EPS_TOK)
            z1.append(dst[j - 1])
            j -= 1

    z0.reverse()
    z1.reverse()
    return z0, z1


@dataclass
class EditSample:
    x_t: List[int]
    t: float
    w_t: float
    target_len: int
    # Operations indexed relative to answer positions:
    #   ins: (gap_idx in 0..len(x_t), target_tok)  [0 = right after <ANS_START>]
    #   del: pos_idx in 1..len(x_t)
    #   sub: (pos_idx in 1..len(x_t), target_tok)
    ins_ops: List[Tuple[int, int]]
    del_ops: List[int]
    sub_ops: List[Tuple[int, int]]


def sample_edit_flow_state(
    x0: Sequence[int],
    x1: Sequence[int],
    rng: random.Random,
    t_min: float = 0.02,
    t_max: float = 0.96,
    w_cap: float = 16.0,
) -> EditSample:
    """Sample (x_t, target ops) using linear schedule kappa_t = t (active growth from t=0)."""
    z0, z1 = levenshtein_align(x0, x1)
    t = rng.uniform(t_min, t_max)
    kappa = t
    kappa_dot = 1.0
    w_t = min(kappa_dot / max(1.0 - kappa, 1e-4), w_cap)

    z_t: List[int] = []
    for a, b in zip(z0, z1):
        z_t.append(b if rng.random() < kappa else a)

    x_t: List[int] = []
    ins_ops: List[Tuple[int, int]] = []
    del_ops: List[int] = []
    sub_ops: List[Tuple[int, int]] = []

    cur_pos = 0  # 0 corresponds to <ANS_START>, 1..n correspond to x_t tokens
    for cur_tok, tgt_tok in zip(z_t, z1):
        if cur_tok == EPS_TOK:
            if tgt_tok != EPS_TOK:
                ins_ops.append((cur_pos, tgt_tok))
        else:
            cur_pos += 1
            x_t.append(cur_tok)
            if tgt_tok == EPS_TOK:
                del_ops.append(cur_pos)
            elif tgt_tok != cur_tok:
                sub_ops.append((cur_pos, tgt_tok))

    return EditSample(
        x_t=x_t,
        t=t,
        w_t=w_t,
        target_len=max(len(x1), 1),
        ins_ops=ins_ops,
        del_ops=del_ops,
        sub_ops=sub_ops,
    )


# =============================================================================
# 3. Split-Backbone Edit Flows Model (Frozen Causal Bottom + Bidir LoRA Top)
# =============================================================================

class LoRALinear(nn.Module):
    """Lightweight self-contained LoRA wrapper (fp32 adapter over fp16/bf16 base)."""

    def __init__(self, base: nn.Linear, r: int = 32, alpha: float = 64.0, dropout: float = 0.05):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.r = r
        self.scaling = alpha / float(r)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        h = self.drop(x.float())
        delta = F.linear(F.linear(h, self.lora_A), self.lora_B) * self.scaling
        return out + delta.to(out.dtype)


def inject_lora_into_layer(layer: nn.Module, r: int, alpha: float) -> int:
    """Wrap Qwen3 attention & MLP projections in one decoder layer with LoRA."""
    count = 0
    for sub_name, attr_names in [
        ("self_attn", ("q_proj", "k_proj", "v_proj", "o_proj")),
        ("mlp", ("gate_proj", "up_proj", "down_proj")),
    ]:
        sub = getattr(layer, sub_name, None)
        if sub is None:
            continue
        for attr in attr_names:
            mod = getattr(sub, attr, None)
            if isinstance(mod, nn.Linear):
                setattr(sub, attr, LoRALinear(mod, r=r, alpha=alpha))
                count += 1
    return count


class SinusoidalTimeMLP(nn.Module):
    def __init__(self, d_model: int, dim_sin: int = 64):
        super().__init__()
        self.dim_sin = dim_sin
        self.net = nn.Sequential(
            nn.Linear(dim_sin, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t: [B] in [0, 1]
        half = self.dim_sin // 2
        freqs = torch.exp(
            torch.linspace(0.0, math.log(1000.0), half, device=t.device, dtype=torch.float32) * (-1.0)
        )
        ang = t.float().unsqueeze(-1) * freqs.unsqueeze(0) * (2.0 * math.pi)
        emb = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)
        return self.net(emb)


class ResidualTokenProjector(nn.Module):
    """Zero-initialized residual adapter before shared frozen lm_head."""

    def __init__(self, d_model: int, hidden_mult: float = 0.5):
        super().__init__()
        h_dim = max(64, int(d_model * hidden_mult))
        self.norm = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, h_dim)
        self.time_scale = nn.Linear(d_model, h_dim)
        self.fc2 = nn.Linear(h_dim, d_model)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, h: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        # h: [N, D] fp32, t_emb: [N, D] fp32
        x = self.norm(h)
        g = 1.0 + self.time_scale(t_emb)
        x = F.silu(self.fc1(x) * g)
        return h + self.fc2(x)


class RateHead(nn.Module):
    """Predicts positive CTMC rates (lambda_ins, lambda_del, lambda_sub) per position."""

    def __init__(self, d_model: int):
        super().__init__()
        h_dim = max(64, d_model // 2)
        self.norm = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, h_dim)
        self.time_shift = nn.Linear(d_model, h_dim)
        self.fc2 = nn.Linear(h_dim, 3)
        # Initialize bias so softplus(bias) ~ 0.35 (calm, stable initial rates)
        nn.init.zeros_(self.fc2.weight)
        nn.init.constant_(self.fc2.bias, -0.85)

    def forward(self, h: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        # h: [B, L, D] fp32, t_emb: [B, D] fp32
        x = self.norm(h)
        x = F.silu(self.fc1(x) + self.time_shift(t_emb).unsqueeze(1))
        raw = self.fc2(x)
        return F.softplus(raw).clamp(min=1e-5, max=50.0)


def build_split_masks(
    seq_len: int,
    prefix_lens: Sequence[int],
    valid_lens: Sequence[int],
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build 4D additive float masks (B, 1, L, L):
    - mask_bottom: strictly causal over valid tokens (for frozen layers 0..split-1)
    - mask_top: prefix causal; answer region [prefix_len..valid_len-1] sees FULL
      prefix AND FULL answer bidirectionally (for Edit Flows layers split..N-1).
    """
    bsz = len(prefix_lens)
    neg_inf = torch.finfo(dtype).min
    mask_bottom = torch.full((bsz, 1, seq_len, seq_len), neg_inf, device=device, dtype=dtype)
    mask_top = torch.full((bsz, 1, seq_len, seq_len), neg_inf, device=device, dtype=dtype)

    tril = torch.tril(torch.ones((seq_len, seq_len), device=device, dtype=torch.bool))
    for b in range(bsz):
        vlen = valid_lens[b]
        plen = prefix_lens[b]
        # Bottom: causal within 0..vlen-1
        allow_bot = tril[:vlen, :vlen]
        mask_bottom[b, 0, :vlen, :vlen] = torch.where(allow_bot, 0.0, neg_inf)

        # Top: prefix causal, answer fully bidirectional over 0..vlen-1
        allow_top = allow_bot.clone()
        if plen < vlen:
            allow_top[plen:vlen, :vlen] = True
        mask_top[b, 0, :vlen, :vlen] = torch.where(allow_top, 0.0, neg_inf)

        # Guard padded query rows from all-(-inf) softmax NaN
        if vlen < seq_len:
            mask_bottom[b, 0, vlen:, 0] = 0.0
            mask_top[b, 0, vlen:, 0] = 0.0

    return mask_bottom, mask_top


class SplitEditFlowModel(nn.Module):
    """Split-Backbone Edit Flows over Qwen3ForCausalLM."""

    def __init__(
        self,
        base_lm: Qwen3ForCausalLM,
        split_layer: int = 12,
        lora_r: int = 32,
        lora_alpha: float = 64.0,
    ):
        super().__init__()
        self.base_lm = base_lm
        self.core = base_lm.model
        self.lm_head = base_lm.lm_head
        self.config = base_lm.config
        self.d_model = int(self.config.hidden_size)
        self.num_layers = len(self.core.layers)
        self.split_layer = min(split_layer, self.num_layers - 1)

        # Freeze entire base model first
        for p in self.base_lm.parameters():
            p.requires_grad = False

        # Enable bidirectional attention & inject LoRA into top layers
        n_lora = 0
        for idx in range(self.split_layer, self.num_layers):
            layer = self.core.layers[idx]
            if hasattr(layer, "self_attn") and hasattr(layer.self_attn, "is_causal"):
                layer.self_attn.is_causal = False
            n_lora += inject_lora_into_layer(layer, r=lora_r, alpha=lora_alpha)

        # Keep final RMSNorm trainable (tiny, helps align top output for Edit Heads)
        for p in self.core.norm.parameters():
            p.requires_grad = True

        # Time conditioning + Edit Heads (fp32)
        self.time_mid = SinusoidalTimeMLP(self.d_model)
        self.time_head = SinusoidalTimeMLP(self.d_model)
        self.rate_head = RateHead(self.d_model)
        self.ins_proj = ResidualTokenProjector(self.d_model)
        self.sub_proj = ResidualTokenProjector(self.d_model)
        self.n_lora_modules = n_lora

    @property
    def base_dtype(self) -> torch.dtype:
        return self.core.embed_tokens.weight.dtype

    @torch.no_grad()
    def encode_bottom_latents(
        self,
        input_ids: torch.Tensor,
        valid_lens: Sequence[int],
    ) -> torch.Tensor:
        """Frozen layer L_mid hidden states [B, L, D] (for CLM key indexing)."""
        bsz, seq_len = input_ids.shape
        device = input_ids.device
        dtype = self.base_dtype
        h = self.core.embed_tokens(input_ids)
        pos_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(bsz, -1)
        pos_emb = self.core.rotary_emb(h, pos_ids)
        mask_bot, _ = build_split_masks(seq_len, valid_lens, valid_lens, device, dtype)

        for idx in range(self.split_layer):
            h = self.core.layers[idx](
                h,
                attention_mask=mask_bot,
                position_ids=pos_ids,
                position_embeddings=pos_emb,
                use_cache=False,
            )
            if isinstance(h, tuple):
                h = h[0]
        return h.float()

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        prefix_lens: Sequence[int],
        valid_lens: Sequence[int],
        t: torch.Tensor,
        return_mid: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Run frozen causal bottom -> time shift -> bidirectional LoRA top."""
        bsz, seq_len = input_ids.shape
        device = input_ids.device
        dtype = self.base_dtype

        pos_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(bsz, -1)
        mask_bot, mask_top = build_split_masks(seq_len, prefix_lens, valid_lens, device, dtype)

        with torch.no_grad():
            h = self.core.embed_tokens(input_ids)
            pos_emb = self.core.rotary_emb(h, pos_ids)
            for idx in range(self.split_layer):
                h = self.core.layers[idx](
                    h,
                    attention_mask=mask_bot,
                    position_ids=pos_ids,
                    position_embeddings=pos_emb,
                    use_cache=False,
                )
                if isinstance(h, tuple):
                    h = h[0]

        h_mid_out = h.detach().float() if return_mid else None

        # Inject continuous time embedding on answer positions only (prefix untouched)
        t_mid = self.time_mid(t).to(dtype)  # [B, D]
        ans_mask = torch.zeros((bsz, seq_len, 1), device=device, dtype=dtype)
        for b in range(bsz):
            ans_mask[b, prefix_lens[b]:valid_lens[b], 0] = 1.0
        h = h.detach() + ans_mask * t_mid.unsqueeze(1)

        for idx in range(self.split_layer, self.num_layers):
            h = self.core.layers[idx](
                h,
                attention_mask=mask_top,
                position_ids=pos_ids,
                position_embeddings=pos_emb,
                use_cache=False,
            )
            if isinstance(h, tuple):
                h = h[0]

        h = self.core.norm(h).float()
        t_h = self.time_head(t)  # [B, D] fp32
        rates = self.rate_head(h, t_h)  # [B, L, 3] fp32: ins, del, sub
        return h, rates, h_mid_out

    def chunked_token_nll(
        self,
        h_sel: torch.Tensor,
        t_sel: torch.Tensor,
        targets: torch.Tensor,
        is_ins: bool,
        chunk_size: int = 128,
    ) -> Tuple[torch.Tensor, float, float]:
        """Exact fp32 NLL = -log Q(target) over active positions only (saves 10x VRAM)."""
        if h_sel.shape[0] == 0:
            z = torch.zeros(0, device=h_sel.device, dtype=torch.float32)
            return z, 0.0, 0.0

        proj = self.ins_proj if is_ins else self.sub_proj
        h_proj = proj(h_sel, t_sel)  # [N, D] fp32
        w_lm = self.lm_head.weight  # [V, D]
        b_lm = self.lm_head.bias

        nlls = []
        top1_hits = 0
        top5_hits = 0
        total = h_proj.shape[0]

        for start in range(0, total, chunk_size):
            end = min(start + chunk_size, total)
            hc = h_proj[start:end]
            tc = targets[start:end]
            logits = F.linear(hc.to(w_lm.dtype), w_lm, b_lm).float()
            nll = F.cross_entropy(logits, tc, reduction="none")
            nlls.append(nll)
            with torch.no_grad():
                top5 = logits.topk(min(5, logits.shape[-1]), dim=-1).indices
                top1_hits += int((top5[:, 0] == tc).sum().item())
                top5_hits += int((top5 == tc.unsqueeze(-1)).any(dim=-1).sum().item())

        return torch.cat(nlls, dim=0), top1_hits / max(total, 1), top5_hits / max(total, 1)

    @torch.no_grad()
    def sample_tokens_for_positions(
        self,
        h_pos: torch.Tensor,
        t_vec: torch.Tensor,
        is_ins: bool,
        temperature: float = 0.7,
        top_p: float = 0.9,
        greedy: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample tokens + return entropy H(Q) for epistemic doubt sensing."""
        if h_pos.shape[0] == 0:
            empty_i = torch.zeros(0, device=h_pos.device, dtype=torch.long)
            empty_f = torch.zeros(0, device=h_pos.device, dtype=torch.float32)
            return empty_i, empty_f

        proj = self.ins_proj if is_ins else self.sub_proj
        t_rep = t_vec.expand(h_pos.shape[0], -1)
        h_proj = proj(h_pos, t_rep)
        logits = F.linear(h_proj.to(self.lm_head.weight.dtype), self.lm_head.weight, self.lm_head.bias).float()

        probs_raw = F.softmax(logits, dim=-1)
        entropy = -(probs_raw * torch.log(probs_raw.clamp_min(1e-9))).sum(dim=-1)

        if greedy or temperature <= 1e-4:
            return logits.argmax(dim=-1), entropy

        logits = logits / temperature
        sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
        sorted_probs = F.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        remove = cum_probs > top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, -1e9)
        filtered_probs = F.softmax(sorted_logits, dim=-1)
        sampled_local = torch.multinomial(filtered_probs, num_samples=1).squeeze(-1)
        toks = sorted_idx.gather(-1, sampled_local.unsqueeze(-1)).squeeze(-1)
        return toks, entropy


# =============================================================================
# 4. Exact Edit Flows Bregman Divergence Loss Step
# =============================================================================

def compute_edit_flow_batch_loss(
    model: SplitEditFlowModel,
    batch_prefix_ids: List[List[int]],
    batch_samples: List[EditSample],
    pad_id: int,
    device: torch.device,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute exact CTMC Bregman divergence loss over a batch of EditSamples."""
    bsz = len(batch_samples)
    seqs: List[List[int]] = []
    prefix_lens: List[int] = []
    valid_lens: List[int] = []

    for pref, smp in zip(batch_prefix_ids, batch_samples):
        # Prefix ends with <ANS_START> at index (len(pref) - 1), which is answer gap 0
        seq = list(pref) + list(smp.x_t)
        seqs.append(seq)
        prefix_lens.append(len(pref) - 1)  # answer region starts at <ANS_START>
        valid_lens.append(len(seq))

    max_len = max(valid_lens)
    input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
    for b, seq in enumerate(seqs):
        input_ids[b, :len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)

    t_tensor = torch.tensor([s.t for s in batch_samples], dtype=torch.float32, device=device)
    h, rates, _ = model.forward_hidden(input_ids, prefix_lens, valid_lens, t_tensor)
    t_h = model.time_head(t_tensor)  # [B, D]

    # Collect rate sum term + active INS/DEL/SUB indices
    total_rate_term = torch.zeros((), device=device, dtype=torch.float32)
    del_log_term = torch.zeros((), device=device, dtype=torch.float32)

    ins_h_list, ins_t_list, ins_tgt_list, ins_w_list, ins_lam_list = [], [], [], [], []
    sub_h_list, sub_t_list, sub_tgt_list, sub_w_list, sub_lam_list = [], [], [], [], []

    sum_lam_ins, sum_lam_del, sum_lam_sub = 0.0, 0.0, 0.0
    n_pos_ins, n_pos_mod = 0, 0

    for b, smp in enumerate(batch_samples):
        ans_start = prefix_lens[b]  # index of <ANS_START> in input_ids
        n_ans = len(smp.x_t)
        inv_len = 1.0 / float(smp.target_len)
        wt = smp.w_t * inv_len

        # INS valid on i = 0..n_ans (ans_start .. ans_start + n_ans)
        lam_ins_b = rates[b, ans_start:ans_start + n_ans + 1, 0]
        total_rate_term = total_rate_term + lam_ins_b.sum() * inv_len
        sum_lam_ins += float(lam_ins_b.detach().sum().item())
        n_pos_ins += n_ans + 1

        # DEL & SUB valid on i = 1..n_ans (ans_start+1 .. ans_start + n_ans)
        if n_ans > 0:
            lam_del_b = rates[b, ans_start + 1:ans_start + n_ans + 1, 1]
            lam_sub_b = rates[b, ans_start + 1:ans_start + n_ans + 1, 2]
            total_rate_term = total_rate_term + (lam_del_b.sum() + lam_sub_b.sum()) * inv_len
            sum_lam_del += float(lam_del_b.detach().sum().item())
            sum_lam_sub += float(lam_sub_b.detach().sum().item())
            n_pos_mod += n_ans

        for gap_i, tgt_tok in smp.ins_ops:
            seq_idx = ans_start + gap_i
            ins_h_list.append(h[b, seq_idx])
            ins_t_list.append(t_h[b])
            ins_tgt_list.append(tgt_tok)
            ins_w_list.append(wt)
            ins_lam_list.append(rates[b, seq_idx, 0])

        for pos_i in smp.del_ops:
            seq_idx = ans_start + pos_i
            del_log_term = del_log_term - wt * torch.log(rates[b, seq_idx, 1] + 1e-6)

        for pos_i, tgt_tok in smp.sub_ops:
            seq_idx = ans_start + pos_i
            sub_h_list.append(h[b, seq_idx])
            sub_t_list.append(t_h[b])
            sub_tgt_list.append(tgt_tok)
            sub_w_list.append(wt)
            sub_lam_list.append(rates[b, seq_idx, 2])

    loss = total_rate_term + del_log_term
    ins_acc1, ins_acc5, sub_acc1, sub_acc5 = 0.0, 0.0, 0.0, 0.0

    if ins_h_list:
        ins_h = torch.stack(ins_h_list, dim=0)
        ins_t = torch.stack(ins_t_list, dim=0)
        ins_tgt = torch.tensor(ins_tgt_list, dtype=torch.long, device=device)
        ins_w = torch.tensor(ins_w_list, dtype=torch.float32, device=device)
        ins_lam = torch.stack(ins_lam_list, dim=0)
        ins_nll, ins_acc1, ins_acc5 = model.chunked_token_nll(ins_h, ins_t, ins_tgt, is_ins=True)
        # -wt * (log(lam) - nll) = wt * (nll - log(lam))
        loss = loss + (ins_w * (ins_nll - torch.log(ins_lam + 1e-6))).sum()

    if sub_h_list:
        sub_h = torch.stack(sub_h_list, dim=0)
        sub_t = torch.stack(sub_t_list, dim=0)
        sub_tgt = torch.tensor(sub_tgt_list, dtype=torch.long, device=device)
        sub_w = torch.tensor(sub_w_list, dtype=torch.float32, device=device)
        sub_lam = torch.stack(sub_lam_list, dim=0)
        sub_nll, sub_acc1, sub_acc5 = model.chunked_token_nll(sub_h, sub_t, sub_tgt, is_ins=False)
        loss = loss + (sub_w * (sub_nll - torch.log(sub_lam + 1e-6))).sum()

    loss = loss / float(bsz)
    metrics = {
        "loss": float(loss.detach().item()),
        "ins_acc1": ins_acc1,
        "ins_acc5": ins_acc5,
        "sub_acc1": sub_acc1,
        "sub_acc5": sub_acc5,
        "lam_ins": sum_lam_ins / max(n_pos_ins, 1),
        "lam_del": sum_lam_del / max(n_pos_mod, 1),
        "lam_sub": sum_lam_sub / max(n_pos_mod, 1),
        "n_ins": len(ins_h_list),
        "n_del": sum(len(s.del_ops) for s in batch_samples),
        "n_sub": len(sub_h_list),
    }
    return loss, metrics


# =============================================================================
# 5. Tau-Leaping Inference + Step-by-Step Canvas Trace
# =============================================================================

@torch.no_grad()
def edit_flow_generate(
    model: SplitEditFlowModel,
    prefix_ids: List[int],
    init_canvas: Optional[List[int]] = None,
    steps: int = 20,
    t_start: float = 0.0,
    t_end: float = 1.0,
    max_canvas_len: int = 72,
    temperature: float = 0.5,
    top_p: float = 0.9,
    device: torch.device = torch.device("cpu"),
    seed: int = 42,
) -> Tuple[List[int], List[Dict[str, object]], Optional[torch.Tensor]]:
    """Tau-Leaping discrete Edit Flows sampler with trace and mid-layer latents."""
    model.eval()
    g = torch.Generator(device=device)
    g.manual_seed(seed)

    canvas = list(init_canvas) if init_canvas is not None else []
    dt = (t_end - t_start) / float(max(steps, 1))
    trace: List[Dict[str, object]] = []
    last_mid_latents: Optional[torch.Tensor] = None

    for step_idx in range(steps):
        t_val = t_start + step_idx * dt
        t_tensor = torch.tensor([min(max(t_val, 0.01), 0.99)], dtype=torch.float32, device=device)
        seq = list(prefix_ids) + canvas
        ans_start = len(prefix_ids) - 1
        input_ids = torch.tensor([seq], dtype=torch.long, device=device)

        h, rates, h_mid = model.forward_hidden(
            input_ids, [ans_start], [len(seq)], t_tensor, return_mid=True
        )
        last_mid_latents = h_mid[0]  # [L, D]
        t_h = model.time_head(t_tensor)  # [1, D]

        n_ans = len(canvas)
        lam_ins = rates[0, ans_start:ans_start + n_ans + 1, 0]  # [n_ans + 1]
        lam_del = rates[0, ans_start + 1:ans_start + n_ans + 1, 1] if n_ans > 0 else torch.zeros(0, device=device)
        lam_sub = rates[0, ans_start + 1:ans_start + n_ans + 1, 2] if n_ans > 0 else torch.zeros(0, device=device)

        # Sample INS decisions (at most 1 token per gap -> exponential O(log N) growth)
        p_ins = 1.0 - torch.exp(-dt * lam_ins)
        if n_ans >= max_canvas_len:
            p_ins = torch.zeros_like(p_ins)
        u_ins = torch.rand(p_ins.shape, generator=g, device=device)
        do_ins = u_ins < p_ins
        # Guard against sudden explosion if canvas is near cap
        ins_indices = torch.nonzero(do_ins, as_tuple=False).squeeze(-1).tolist()
        budget = max(0, max_canvas_len - n_ans)
        if len(ins_indices) > budget:
            # Keep highest-rate gaps
            scores = [(float(lam_ins[idx].item()), idx) for idx in ins_indices]
            scores.sort(reverse=True)
            ins_indices = sorted(idx for _, idx in scores[:budget])

        # Sample DEL / SUB decisions on existing answer positions
        del_set = set()
        sub_indices: List[int] = []
        if n_ans > 0:
            r_mod = lam_del + lam_sub
            p_mod = 1.0 - torch.exp(-dt * r_mod)
            u_mod = torch.rand(p_mod.shape, generator=g, device=device)
            u_kind = torch.rand(p_mod.shape, generator=g, device=device)
            for i in range(n_ans):
                if float(u_mod[i].item()) < float(p_mod[i].item()):
                    p_del_cond = float((lam_del[i] / (r_mod[i] + 1e-8)).item())
                    if float(u_kind[i].item()) < p_del_cond:
                        del_set.add(i)
                    else:
                        sub_indices.append(i)

        # Sample replacement/insertion tokens (become greedier near t -> 1)
        greedy_now = t_val > 0.80
        ins_map: Dict[int, int] = {}
        mean_doubt = 0.0
        if ins_indices:
            h_ins = h[0, [ans_start + idx for idx in ins_indices]]
            toks_ins, ent_ins = model.sample_tokens_for_positions(
                h_ins, t_h, is_ins=True, temperature=temperature, top_p=top_p, greedy=greedy_now
            )
            for idx, tok in zip(ins_indices, toks_ins.tolist()):
                ins_map[idx] = int(tok)
            mean_doubt = float((lam_ins[ins_indices] * ent_ins).mean().item())

        sub_map: Dict[int, int] = {}
        if sub_indices:
            h_sub = h[0, [ans_start + 1 + idx for idx in sub_indices]]
            toks_sub, _ = model.sample_tokens_for_positions(
                h_sub, t_h, is_ins=False, temperature=temperature, top_p=top_p, greedy=greedy_now
            )
            for idx, tok in zip(sub_indices, toks_sub.tolist()):
                sub_map[idx] = int(tok)

        # Apply edits atomically to produce next canvas
        new_canvas: List[int] = []
        if 0 in ins_map:
            new_canvas.append(ins_map[0])
        for i, tok in enumerate(canvas):
            if i in del_set:
                pass
            elif i in sub_map:
                new_canvas.append(sub_map[i])
            else:
                new_canvas.append(tok)
            if (i + 1) in ins_map:
                new_canvas.append(ins_map[i + 1])

        canvas = new_canvas
        trace.append({
            "step": step_idx + 1,
            "t": round(t_val, 3),
            "len": len(canvas),
            "n_ins": len(ins_map),
            "n_del": len(del_set),
            "n_sub": len(sub_map),
            "doubt": round(mean_doubt, 3),
            "tokens": list(canvas),
        })

    return canvas, trace, last_mid_latents


# =============================================================================
# 6. Experiment 1A: Grassmannian CLM Key Geometry Bench (Frozen Layer L_mid)
# =============================================================================

def subspace_basis(H: torch.Tensor, k: int) -> torch.Tensor:
    """Compute top-k orthonormal right singular vectors U ∈ R^{k × D} of centered H [m, D]."""
    m, d = H.shape
    H_f = H.float()
    # Normalize token norms so long high-norm tokens don't dominate the subspace
    H_f = F.normalize(H_f, dim=-1, eps=1e-6)
    _, _, vh = torch.linalg.svd(H_f, full_matrices=False)
    k_eff = min(k, vh.shape[0])
    U = vh[:k_eff]  # [k_eff, D]
    if k_eff < k:
        pad = torch.zeros((k - k_eff, d), device=H.device, dtype=torch.float32)
        U = torch.cat([U, pad], dim=0)
    return U


def grassmann_sim(U_q: torch.Tensor, U_m: torch.Tensor, mode: str = "fro") -> float:
    """Subspace similarity: 'fro' = (1/k)||U_q U_m^T||_F^2, 'max_angle' = sigma_1^2."""
    M = U_q @ U_m.T  # [k, k]
    if mode == "fro":
        return float((M * M).sum().item() / max(U_q.shape[0], 1))
    s = torch.linalg.svdvals(M)
    return float((s[0] ** 2).item())


def grassmann_subtract(U_q: torch.Tensor, U_bad: torch.Tensor, k: int) -> torch.Tensor:
    """Quantum NOT: project query subspace onto orthogonal complement (I - P_bad)."""
    # U_q: [k, D], U_bad: [k, D] with orthonormal rows
    proj = (U_q @ U_bad.T) @ U_bad
    rem = U_q - proj
    # Re-orthonormalize remaining directions
    _, s, vh = torch.linalg.svd(rem, full_matrices=False)
    keep = s > 1e-4
    if keep.sum().item() == 0:
        return U_q
    U_new = vh[keep][:k]
    if U_new.shape[0] < k:
        pad = torch.zeros((k - U_new.shape[0], U_q.shape[1]), device=U_q.device, dtype=torch.float32)
        U_new = torch.cat([U_new, pad], dim=0)
    return U_new


def maxsim_score(H_q: torch.Tensor, H_m: torch.Tensor) -> float:
    qn = F.normalize(H_q.float(), dim=-1, eps=1e-6)
    mn = F.normalize(H_m.float(), dim=-1, eps=1e-6)
    sim = qn @ mn.T
    return float(sim.max(dim=-1).values.mean().item())


@torch.no_grad()
def run_clm_key_geometry_bench(
    model: SplitEditFlowModel,
    tokenizer,
    cases: Sequence[Dict[str, object]],
    device: torch.device,
) -> Dict[str, object]:
    """Benchmark MeanPool vs MaxSim vs Grassmannian Gr(k, D) on frozen layer L_mid."""
    model.eval()
    print(f"\n[Exp 1A] Running CLM Key Geometry Bench on frozen layer {model.split_layer} ({len(cases)} cases)...", flush=True)

    def encode_texts(texts: Sequence[str]) -> List[torch.Tensor]:
        out_list = []
        for txt in texts:
            ids = tokenizer.encode(txt, add_special_tokens=False)
            if not ids:
                ids = [0]
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            h = model.encode_bottom_latents(inp, [len(ids)])[0]  # [L, D]
            out_list.append(h)
        return out_list

    key_raw = encode_texts([str(c["symptom_train"]) for c in cases])
    val_raw = encode_texts([str(c["symptom_val"]) for c in cases])

    # Remove global anisotropy mean of frozen LLM layer L_mid
    all_tok = torch.cat(key_raw, dim=0)
    mu = all_tok.mean(dim=0, keepdim=True)
    key_h = [h - mu for h in key_raw]
    val_h = [h - mu for h in val_raw]

    # Precompute representations for index keys
    n = len(cases)
    key_mean = [F.normalize(h.mean(dim=0), dim=-1, eps=1e-6) for h in key_h]
    key_gr4 = [subspace_basis(h, 4) for h in key_h]
    key_gr8 = [subspace_basis(h, 8) for h in key_h]

    methods = ["mean", "maxsim", "gr4_fro", "gr4_max", "gr8_fro", "gr8_max"]
    single_r1 = {m: 0 for m in methods}
    single_mrr = {m: 0.0 for m in methods}

    for idx in range(n):
        qh = val_h[idx]
        q_mean = F.normalize(qh.mean(dim=0), dim=-1, eps=1e-6)
        q_gr4 = subspace_basis(qh, 4)
        q_gr8 = subspace_basis(qh, 8)

        scores = {
            "mean": [float((q_mean @ km).item()) for km in key_mean],
            "maxsim": [maxsim_score(qh, kh) for kh in key_h],
            "gr4_fro": [grassmann_sim(q_gr4, kg, "fro") for kg in key_gr4],
            "gr4_max": [grassmann_sim(q_gr4, kg, "max_angle") for kg in key_gr4],
            "gr8_fro": [grassmann_sim(q_gr8, kg, "fro") for kg in key_gr8],
            "gr8_max": [grassmann_sim(q_gr8, kg, "max_angle") for kg in key_gr8],
        }
        for m in methods:
            order = sorted(range(n), key=lambda j: scores[m][j], reverse=True)
            rank = order.index(idx) + 1
            if rank == 1:
                single_r1[m] += 1
            single_mrr[m] += 1.0 / rank

    # Ambiguous OR ("maybe A or maybe B") + Quantum NOT ("checked A, not A -> find B")
    rng = random.Random(123)
    pairs = []
    for _ in range(min(30, n * 2)):
        i, j = rng.sample(range(n), 2)
        pairs.append((i, j))

    or_rec2 = {m: 0.0 for m in methods}
    not_r1 = {m: 0 for m in ["mean", "gr4_fro", "gr4_max", "gr8_fro", "gr8_max"]}

    for i, j in pairs:
        combo_txt = f"{cases[i]['symptom_val']} Либо возможно: {cases[j]['symptom_val']}"
        qh = encode_texts([combo_txt])[0] - mu
        q_mean = F.normalize(qh.mean(dim=0), dim=-1, eps=1e-6)
        q_gr4 = subspace_basis(qh, 4)
        q_gr8 = subspace_basis(qh, 8)

        scores = {
            "mean": [float((q_mean @ km).item()) for km in key_mean],
            "maxsim": [maxsim_score(qh, kh) for kh in key_h],
            "gr4_fro": [grassmann_sim(q_gr4, kg, "fro") for kg in key_gr4],
            "gr4_max": [grassmann_sim(q_gr4, kg, "max_angle") for kg in key_gr4],
            "gr8_fro": [grassmann_sim(q_gr8, kg, "fro") for kg in key_gr8],
            "gr8_max": [grassmann_sim(q_gr8, kg, "max_angle") for kg in key_gr8],
        }
        for m in methods:
            top2 = set(sorted(range(n), key=lambda k_idx: scores[m][k_idx], reverse=True)[:2])
            hits = (1 if i in top2 else 0) + (1 if j in top2 else 0)
            or_rec2[m] += hits / 2.0

        # NOT test: subtract hypothesis i, check if j rises to rank 1
        q_mean_not = F.normalize(q_mean - (q_mean @ key_mean[i]) * key_mean[i], dim=-1, eps=1e-6)
        sc_mean_not = [float((q_mean_not @ km).item()) for km in key_mean]
        if max(range(n), key=lambda k_idx: sc_mean_not[k_idx]) == j:
            not_r1["mean"] += 1

        q_gr4_not = grassmann_subtract(q_gr4, key_gr4[i], 4)
        q_gr8_not = grassmann_subtract(q_gr8, key_gr8[i], 8)
        for m, qn, keys_g, smode in [
            ("gr4_fro", q_gr4_not, key_gr4, "fro"),
            ("gr4_max", q_gr4_not, key_gr4, "max_angle"),
            ("gr8_fro", q_gr8_not, key_gr8, "fro"),
            ("gr8_max", q_gr8_not, key_gr8, "max_angle"),
        ]:
            sc = [grassmann_sim(qn, kg, smode) for kg in keys_g]
            if max(range(n), key=lambda k_idx: sc[k_idx]) == j:
                not_r1[m] += 1

    res = {}
    for m in methods:
        res[m] = {
            "single_r1": round(single_r1[m] / n, 4),
            "single_mrr": round(single_mrr[m] / n, 4),
            "or_rec2": round(or_rec2[m] / len(pairs), 4),
            "not_r1": round(not_r1[m] / len(pairs), 4) if m in not_r1 else None,
        }
        print(
            f"  [CLM {m:8s}] Single R@1={res[m]['single_r1']:.3f}  MRR={res[m]['single_mrr']:.3f}  "
            f"OR Rec@2={res[m]['or_rec2']:.3f}  NOT R@1={res[m]['not_r1']}",
            flush=True,
        )

    return {"metrics": res, "mu": mu, "key_gr4": key_gr4, "key_gr8": key_gr8}


# =============================================================================
# 7. Prompt Formatting & Self-Check Assertions
# =============================================================================

def format_prefix(prompt: str, relation: Optional[str] = None, memory: Optional[str] = None) -> str:
    if relation and memory:
        return f"Q: {prompt}\n[CLM {relation}]: {memory}\nA:"
    return f"Q: {prompt}\nA:"


def verify_split_mask_invariants(model: SplitEditFlowModel, device: torch.device) -> None:
    """Hard unit check: bottom layers are strictly causal, top layers are bidirectional on answer."""
    model.eval()
    x1 = torch.tensor([[5, 6, 7, 8, 9, 10, 11, 12]], dtype=torch.long, device=device)
    x2 = x1.clone()
    x2[0, -1] = 20  # mutate last token in answer

    t = torch.tensor([0.5], dtype=torch.float32, device=device)
    # prefix_len = 3 (tokens 0..2 are prompt, 3 is <ANS_START>, 4..7 is answer)
    with torch.no_grad():
        h1, _, m1 = model.forward_hidden(x1, [3], [8], t, return_mid=True)
        h2, _, m2 = model.forward_hidden(x2, [3], [8], t, return_mid=True)

    # 1. Frozen bottom layers MUST be strictly causal: mutating pos 7 cannot change pos 4 at layer L_mid
    bot_diff = float((m1[0, 4] - m2[0, 4]).abs().max().item())
    assert bot_diff < 1e-4, f"Bottom layers leaked future token! max_diff={bot_diff}"

    # 2. Top layers MUST be bidirectional on answer: mutating pos 7 MUST change pos 4 at final layer
    top_diff = float((h1[0, 4] - h2[0, 4]).abs().max().item())
    assert top_diff > 1e-4, f"Top layers are NOT bidirectional on answer! max_diff={top_diff}"
    print(
        f"[Invariant Check OK] Bottom causal diff={bot_diff:.2e} (<1e-4), "
        f"Top bidirectional diff={top_diff:.4f} (>1e-4)",
        flush=True,
    )


# =============================================================================
# 8. Main Training, Validation & Mid-Flight CLM Demo
# =============================================================================

def build_datasets(
    tokenizer,
    smoke: bool,
    rng: random.Random,
    max_ans_toks: int = 56,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    """Assemble train & held-out val records across all 3 Plan E regimes."""
    train_items: List[Dict[str, object]] = []
    val_items: List[Dict[str, object]] = []

    # 1. Structured CLM cases (split 18 train / 6 val)
    cases_train = CLM_CASES[:18]
    cases_val = CLM_CASES[18:]

    for c in cases_train:
        # Mode A: empty -> answer with CLM card
        train_items.append({
            "mode": "case_empty",
            "prompt": c["symptom_train"],
            "relation": c["relation"],
            "memory": c["value"],
            "draft": "",
            "answer": c["answer"],
            "keywords": c["keywords"],
            "wrong_keywords": [],
        })
        # Mode B: wrong_draft -> fixed answer with CLM card
        train_items.append({
            "mode": "case_revise",
            "prompt": c["symptom_train"],
            "relation": c["relation"],
            "memory": c["value"],
            "draft": c["wrong_draft"],
            "answer": c["answer"],
            "keywords": c["keywords"],
            "wrong_keywords": c["wrong_keywords"],
        })

    for c in cases_val:
        val_items.append({
            "mode": "case_empty",
            "prompt": c["symptom_val"],
            "relation": c["relation"],
            "memory": c["value"],
            "draft": "",
            "answer": c["answer"],
            "keywords": c["keywords"],
            "wrong_keywords": [],
        })
        val_items.append({
            "mode": "case_revise",
            "prompt": c["symptom_val"],
            "relation": c["relation"],
            "memory": c["value"],
            "draft": c["wrong_draft"],
            "answer": c["answer"],
            "keywords": c["keywords"],
            "wrong_keywords": c["wrong_keywords"],
        })

    # 2. Combinatorial unseen-entity CLM examples (generalizable copy + revision)
    syn_train = build_synthetic_clm_examples(TRAIN_SERVICES, 40 if smoke else 1200, rng)
    syn_val = build_synthetic_clm_examples(VAL_SERVICES, 12 if smoke else 60, rng)
    train_items.extend(syn_train)
    val_items.extend(syn_val)

    # 3. Free RU+EN general Q&A (no memory card, pure language growth from ∅)
    qa_pairs = list(BUILTIN_QA)
    if not smoke:
        qa_pairs.extend(load_hf_bilingual_qa(max_per_lang=400))
    rng.shuffle(qa_pairs)
    n_qa_val = min(12, max(2, len(qa_pairs) // 10))
    for q, a in qa_pairs[n_qa_val:]:
        train_items.append({
            "mode": "free_qa",
            "prompt": q,
            "relation": None,
            "memory": None,
            "draft": "",
            "answer": a,
            "keywords": [],
            "wrong_keywords": [],
        })
    for q, a in qa_pairs[:n_qa_val]:
        val_items.append({
            "mode": "free_qa",
            "prompt": q,
            "relation": None,
            "memory": None,
            "draft": "",
            "answer": a,
            "keywords": [],
            "wrong_keywords": [],
        })

    # Pre-tokenize once
    def tokenize_records(items: List[Dict[str, object]]) -> List[Dict[str, object]]:
        encoded = []
        for it in items:
            pref_txt = format_prefix(str(it["prompt"]), it["relation"], it["memory"])
            pref_ids = tokenizer.encode(pref_txt, add_special_tokens=False)
            ans_ids = tokenizer.encode(" " + str(it["answer"]), add_special_tokens=False)[:max_ans_toks]
            draft_ids = (
                tokenizer.encode(" " + str(it["draft"]), add_special_tokens=False)[:max_ans_toks]
                if it["draft"]
                else []
            )
            if not pref_ids or not ans_ids:
                continue
            rec = dict(it)
            rec["prefix_ids"] = pref_ids
            rec["draft_ids"] = draft_ids
            rec["ans_ids"] = ans_ids
            encoded.append(rec)
        return encoded

    tr_enc = tokenize_records(train_items)
    va_enc = tokenize_records(val_items)
    print(f"[Data] Train records={len(tr_enc)}, Val records={len(va_enc)}", flush=True)
    return tr_enc, va_enc


def evaluate_model(
    model: SplitEditFlowModel,
    tokenizer,
    val_records: List[Dict[str, object]],
    pad_id: int,
    device: torch.device,
    gen_steps: int = 20,
    n_gen_per_mode: int = 4,
) -> Dict[str, object]:
    """Compute validation Edit Flows loss/acc + live generation & revision metrics."""
    model.eval()
    rng = random.Random(777)

    # 1. Validation CTMC Bregman loss & token accuracy
    val_losses, ins1s, ins5s, sub1s, sub5s = [], [], [], [], []
    with torch.no_grad():
        bsz = 8
        for i in range(0, min(len(val_records), 64), bsz):
            chunk = val_records[i:i + bsz]
            prefs = [r["prefix_ids"] for r in chunk]
            smps = [sample_edit_flow_state(r["draft_ids"], r["ans_ids"], rng) for r in chunk]
            _, m = compute_edit_flow_batch_loss(model, prefs, smps, pad_id, device)
            val_losses.append(m["loss"])
            if m["n_ins"] > 0:
                ins1s.append(m["ins_acc1"])
                ins5s.append(m["ins_acc5"])
            if m["n_sub"] > 0:
                sub1s.append(m["sub_acc1"])
                sub5s.append(m["sub_acc5"])

    # 2. Live Tau-Leaping generation across regimes
    samples_out = []
    mem_copy_hits, mem_copy_tot = 0, 0
    fix_hits, fix_tot = 0, 0
    erase_hits, erase_tot = 0, 0

    by_mode: Dict[str, List[Dict[str, object]]] = {"free_qa": [], "clm_empty": [], "clm_revise": []}
    for r in val_records:
        if r["mode"] == "free_qa":
            by_mode["free_qa"].append(r)
        elif r["draft_ids"]:
            by_mode["clm_revise"].append(r)
        else:
            by_mode["clm_empty"].append(r)

    for grp, recs in by_mode.items():
        for idx, r in enumerate(recs[:n_gen_per_mode]):
            canvas_out, trace, _ = edit_flow_generate(
                model,
                r["prefix_ids"],
                init_canvas=r["draft_ids"] if grp == "clm_revise" else [],
                steps=gen_steps,
                device=device,
                seed=100 + idx,
            )
            gen_txt = tokenizer.decode(canvas_out, skip_special_tokens=True).strip()
            low_gen = gen_txt.lower()
            kws = [str(k) for k in r["keywords"]]
            wkws = [str(k) for k in r["wrong_keywords"]]

            if grp == "clm_empty" and kws:
                for kw in kws:
                    mem_copy_tot += 1
                    if kw.lower() in low_gen:
                        mem_copy_hits += 1
            elif grp == "clm_revise":
                for kw in kws:
                    fix_tot += 1
                    if kw.lower() in low_gen:
                        fix_hits += 1
                for wkw in wkws:
                    erase_tot += 1
                    if wkw.lower() not in low_gen:
                        erase_hits += 1

            samples_out.append({
                "group": grp,
                "prompt": r["prompt"],
                "memory": r["memory"],
                "draft": r["draft"],
                "target": r["answer"],
                "generated": gen_txt,
                "final_len": len(canvas_out),
                "total_ins": sum(s["n_ins"] for s in trace),
                "total_del": sum(s["n_del"] for s in trace),
                "total_sub": sum(s["n_sub"] for s in trace),
            })

    summary = {
        "val_ef_loss": round(sum(val_losses) / max(len(val_losses), 1), 4),
        "val_ins_acc1": round(sum(ins1s) / max(len(ins1s), 1), 4),
        "val_ins_acc5": round(sum(ins5s) / max(len(ins5s), 1), 4),
        "val_sub_acc1": round(sum(sub1s) / max(len(sub1s), 1), 4),
        "val_sub_acc5": round(sum(sub5s) / max(len(sub5s), 1), 4),
        "mem_copy_rate": round(mem_copy_hits / max(mem_copy_tot, 1), 4),
        "fix_hit_rate": round(fix_hits / max(fix_tot, 1), 4),
        "wrong_erase_rate": round(erase_hits / max(erase_tot, 1), 4),
        "samples": samples_out,
    }
    return summary


@torch.no_grad()
def run_mid_flight_clm_demo(
    model: SplitEditFlowModel,
    tokenizer,
    clm_index: Dict[str, object],
    cases: Sequence[Dict[str, object]],
    device: torch.device,
) -> List[Dict[str, object]]:
    """Exp 1C: Start without CLM -> retrieve mid-flight via Gr(4) -> inject & reset t -> revise."""
    print("\n[Exp 1C] Running Mid-Flight CLM Injection Demo...", flush=True)
    mu: torch.Tensor = clm_index["mu"]
    key_gr4: List[torch.Tensor] = clm_index["key_gr4"]

    demos = []
    # Run on 3 unseen held-out cases from cases[18:]
    for case_idx in range(18, min(21, len(cases))):
        case = cases[case_idx]
        prompt = str(case["symptom_val"])

        # Phase 1: Generate WITHOUT CLM for 8 steps (t: 0.0 -> 0.45)
        pref_no_mem = tokenizer.encode(format_prefix(prompt), add_special_tokens=False)
        draft_canvas, trace1, mid_latents = edit_flow_generate(
            model,
            pref_no_mem,
            init_canvas=[],
            steps=8,
            t_start=0.0,
            t_end=0.45,
            device=device,
            seed=2026 + case_idx,
        )
        draft_txt = tokenizer.decode(draft_canvas, skip_special_tokens=True).strip()

        # Mid-flight CLM query using frozen layer-12 Grassmannian key of prompt+draft!
        q_h = mid_latents - mu
        q_gr4 = subspace_basis(q_h, 4)
        scores = [grassmann_sim(q_gr4, kg, "fro") for kg in key_gr4]
        best_idx = max(range(len(scores)), key=lambda j: scores[j])
        retrieved = cases[best_idx]

        # Phase 2: Inject retrieved CLM card & RESET t -> 0.25 to unlock active DEL/SUB/INS!
        pref_with_mem = tokenizer.encode(
            format_prefix(prompt, str(retrieved["relation"]), str(retrieved["value"])),
            add_special_tokens=False,
        )
        final_canvas, trace2, _ = edit_flow_generate(
            model,
            pref_with_mem,
            init_canvas=draft_canvas,
            steps=16,
            t_start=0.25,
            t_end=1.0,
            device=device,
            seed=3026 + case_idx,
        )
        final_txt = tokenizer.decode(final_canvas, skip_special_tokens=True).strip()

        # Decode key snapshots of the trajectory (deduplicated)
        snapshots = []
        t1_picks = list(trace1[::2])
        if trace1 and t1_picks[-1]["step"] != trace1[-1]["step"]:
            t1_picks.append(trace1[-1])
        for s in t1_picks:
            snapshots.append(f"[no-CLM step {s['step']:02d} t={s['t']:.2f}] {tokenizer.decode(s['tokens'], skip_special_tokens=True).strip()}")
        t2_picks = list(trace2[::3])
        if trace2 and t2_picks[-1]["step"] != trace2[-1]["step"]:
            t2_picks.append(trace2[-1])
        for s in t2_picks:
            snapshots.append(f"[+CLM   step {s['step']:02d} t={s['t']:.2f} +{s['n_ins']}/-{s['n_del']}/~{s['n_sub']}] {tokenizer.decode(s['tokens'], skip_special_tokens=True).strip()}")

        demo = {
            "case_id": case["id"],
            "retrieved_id": retrieved["id"],
            "retrieval_correct": best_idx == case_idx,
            "prompt": prompt,
            "retrieved_card": {"relation": retrieved["relation"], "value": retrieved["value"]},
            "mid_draft": draft_txt,
            "final_after_clm": final_txt,
            "snapshots": snapshots,
        }
        demos.append(demo)
        print(f"\n  --- Demo '{case['id']}' (CLM hit={demo['retrieval_correct']}, got='{retrieved['id']}') ---", flush=True)
        for line in snapshots:
            print(f"    {line}", flush=True)

    return demos


class DummySmokeTokenizer:
    """Offline byte-level fallback tokenizer for local CPU --smoke test."""

    def __init__(self, vocab_size: int = 512):
        self.vocab_size = vocab_size
        self.pad_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        raw = text.encode("utf-8", errors="ignore")
        return [1 + (b % (self.vocab_size - 2)) for b in raw[:80]]

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        bs = bytes([(max(i - 1, 0) % 95) + 32 for i in ids])
        return bs.decode("ascii", errors="ignore")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Plan E PoC 1: Split-Backbone Edit Flows + Grassmannian CLM")
    p.add_argument("--model-id", type=str, default="Qwen/Qwen3-0.6B")
    p.add_argument("--split-layer", type=int, default=12)
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--eval-every", type=int, default=300)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-json", type=str, default="plan_e_poc1_results.json")
    p.add_argument("--smoke", action="store_true", help="Fast offline CPU smoke test on tiny 4-layer Qwen3")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.time()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if (torch.cuda.is_available() and not args.smoke) else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    base_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if device.type == "cuda" else torch.float32)

    print(f"[Plan E PoC 1] device={device}, base_dtype={base_dtype}, smoke={args.smoke}", flush=True)

    if args.smoke:
        cfg = Qwen3Config(
            vocab_size=512,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            max_position_embeddings=256,
        )
        base_lm = Qwen3ForCausalLM(cfg).to(device)
        tokenizer = DummySmokeTokenizer(vocab_size=512)
        split_layer = 2
        lora_r = 8
        total_steps = 12
        eval_every = 6
        batch_size = 4
        gen_steps = 6
    else:
        print(f"[Plan E PoC 1] Loading {args.model_id}...", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(args.model_id)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        base_lm = AutoModelForCausalLM.from_pretrained(
            args.model_id,
            torch_dtype=base_dtype,
        ).to(device)
        split_layer = args.split_layer
        lora_r = args.lora_r
        total_steps = args.steps
        eval_every = args.eval_every
        batch_size = args.batch_size
        gen_steps = 20

    pad_id = int(tokenizer.pad_token_id or 0)
    model = SplitEditFlowModel(base_lm, split_layer=split_layer, lora_r=lora_r, lora_alpha=lora_r * 2.0).to(device)

    n_total = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"[Model] total={n_total / 1e6:.2f}M, trainable={n_train / 1e6:.2f}M "
        f"({100.0 * n_train / n_total:.2f}%), split_layer={model.split_layer}/{model.num_layers}, "
        f"lora_modules={model.n_lora_modules}",
        flush=True,
    )

    # 0. Strict architectural invariant check (causal bottom + bidirectional top)
    verify_split_mask_invariants(model, device)

    # 1. Experiment 1A: Grassmannian CLM Key Geometry Bench on frozen layer L_mid
    clm_bench = run_clm_key_geometry_bench(model, tokenizer, CLM_CASES, device)

    # 2. Build bilingual + CLM training/validation sets
    rng = random.Random(args.seed)
    train_records, val_records = build_datasets(tokenizer, smoke=args.smoke, rng=rng)

    # 3. Experiment 1B: Train Split-Backbone Edit Flows
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)
    warmup = max(2, min(100, total_steps // 10))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(total_steps - warmup, 1))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    history = []
    running_loss = 0.0
    running_n = 0
    step_t0 = time.time()

    print(f"\n[Exp 1B] Starting Edit Flows training for {total_steps} steps (bs={batch_size})...", flush=True)
    for step in range(1, total_steps + 1):
        model.train()
        batch_recs = [rng.choice(train_records) for _ in range(batch_size)]
        prefs = [r["prefix_ids"] for r in batch_recs]
        smps = [sample_edit_flow_state(r["draft_ids"], r["ans_ids"], rng) for r in batch_recs]

        optimizer.zero_grad(set_to_none=True)
        loss, m = compute_edit_flow_batch_loss(model, prefs, smps, pad_id, device)
        if not torch.isfinite(loss):
            print(f"[WARN] Non-finite loss at step {step}: {m}", flush=True)
            continue
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0).item())
        optimizer.step()
        scheduler.step()

        running_loss += m["loss"]
        running_n += 1

        if step % max(1, eval_every // 3) == 0 or step == 1:
            dt_s = time.time() - step_t0
            sps = step / max(dt_s, 1e-3)
            print(
                f"  step {step:4d}/{total_steps} | loss={running_loss / max(running_n, 1):.3f} | "
                f"ins@1/5={m['ins_acc1']:.2f}/{m['ins_acc5']:.2f} | sub@1={m['sub_acc1']:.2f} | "
                f"lam(i/d/s)={m['lam_ins']:.2f}/{m['lam_del']:.2f}/{m['lam_sub']:.2f} | "
                f"gnorm={grad_norm:.2f} | {sps:.2f} step/s",
                flush=True,
            )
            running_loss, running_n = 0.0, 0

        if step % eval_every == 0 or step == total_steps:
            ev = evaluate_model(
                model,
                tokenizer,
                val_records,
                pad_id,
                device,
                gen_steps=gen_steps,
                n_gen_per_mode=2 if args.smoke else 4,
            )
            ev["step"] = step
            history.append(ev)
            print(
                f"\n[EVAL step {step}] val_loss={ev['val_ef_loss']:.3f} | "
                f"ins@1/5={ev['val_ins_acc1']:.3f}/{ev['val_ins_acc5']:.3f} | "
                f"sub@1/5={ev['val_sub_acc1']:.3f}/{ev['val_sub_acc5']:.3f} | "
                f"mem_copy={ev['mem_copy_rate']:.2f} | fix_hit={ev['fix_hit_rate']:.2f} | "
                f"wrong_erase={ev['wrong_erase_rate']:.2f}",
                flush=True,
            )
            for s in ev["samples"][:6]:
                print(
                    f"    [{s['group']:10s}] Q: {str(s['prompt'])[:65]}\n"
                    f"                 GEN (len={s['final_len']}, +{s['total_ins']}/-{s['total_del']}/~{s['total_sub']}): "
                    f"{str(s['generated'])[:140]}",
                    flush=True,
                )

    # 4. Experiment 1C: Mid-Flight CLM Injection Demo
    demos = run_mid_flight_clm_demo(model, tokenizer, clm_bench, CLM_CASES, device)

    elapsed = time.time() - t0
    results = {
        "config": {
            "model_id": "dummy-smoke-qwen3" if args.smoke else args.model_id,
            "split_layer": model.split_layer,
            "num_layers": model.num_layers,
            "lora_r": lora_r,
            "steps": total_steps,
            "batch_size": batch_size,
            "lr": args.lr,
            "total_params_M": round(n_total / 1e6, 2),
            "trainable_params_M": round(n_train / 1e6, 2),
            "elapsed_sec": round(elapsed, 1),
        },
        "exp_1a_clm_key_bench": clm_bench["metrics"],
        "exp_1b_eval_history": history,
        "exp_1c_mid_flight_demos": demos,
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Done] Plan E PoC 1 finished in {elapsed:.1f}s. Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
