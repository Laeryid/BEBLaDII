"""Plan E — PoC 2: Split-Backbone Edit Flows (Fixed DEL + Confidence-Guided Sampler + 5000 steps).

Upgrades over PoC 1 (based on exp_plan_e_poc1_results.md):
  1. Fixes `lam_del -> 0` collapse via two mechanisms:
     (a) Self-Correcting Noise Augmentation (45% of empty-start batches): corrupts
         a partial target canvas with BPE duplicate tokens and random distractors
         so the model sees realistic parallel-sampling errors & learns `DEL` every step.
     (b) Higher substitution cost (`cost_sub = 2`) in Levenshtein alignment for
         unrelated draft tokens, teaching the model to DELETE wrong spans and INSERT
         correct spans cleanly instead of mutating letter-by-letter.
  2. Adds Confidence-Guided Edit Sampler (`conf`) alongside standard `tau`:
     selects top-K most confident gaps (`lam_ins / (1 + H(Q))`) with non-adjacent
     gap spacing (prevents BPE fragmentation) + final polish steps (`DEL/SUB` cleanup).
  3. Scales training to 5 000 steps on an expanded RU+EN corpus (~6 000 records),
     `LoRA r=48` on top 16 bidirectional layers (`12..27`), and full-width `ins_proj/sub_proj`.
  4. Upgrades Mid-Flight CLM Demo to `Gr(8)` hybrid (`0.5 * fro + 0.5 * max_angle`),
     which beat `MeanPool` by 5.3x-8.5x in PoC 1.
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
# 1. Bilingual Diagnostic Cases & Expanded RU+EN Corpus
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
    ("dns-forwarder", "SERVFAIL_EDNS", "/etc/unbound/unbound.conf", "edns-buffer-size=1232", "переустанови python"),
    ("job-dispatcher", "CELERY_SOFT_LIMIT", "/etc/celery/app.py", "task_time_limit=600", "очисти ~/.cache"),
    ("ingress-ctrl", "ERR_HEADER_TOO_BIG", "/etc/nginx/conf.d/proxy.conf", "proxy_buffer_size=32k", "смени порт SSH"),
    ("storage-gw", "MINIO_QUOTA_ERR", "/etc/minio/config.env", "MINIO_API_REQUESTS_MAX=400", "отключи IPv4"),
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
    out: List[Dict[str, object]] = []
    for _ in range(n_examples):
        svc, code, cfg, param, wrong_fix = rng.choice(services)
        lang = rng.choice(["ru", "en"])
        mode = rng.choice(["from_empty_checklist", "from_empty_fact", "revise_pitfall", "revise_pitfall"])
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


def load_hf_bilingual_qa(max_per_lang: int = 1800) -> List[Tuple[str, str]]:
    pairs: List[Tuple[str, str]] = []
    try:
        from datasets import load_dataset

        for name, tag in [("yahma/alpaca-cleaned", "EN"), ("d0rj/alpaca-cleaned-ru", "RU")]:
            try:
                ds = load_dataset(name, split="train", streaming=True)
                cnt = 0
                for row in ds:
                    inp = (row.get("input") or "").strip()
                    inst = (row.get("instruction") or "").strip()
                    out = (row.get("output") or "").strip()
                    if inp or not inst or not out:
                        continue
                    if 12 <= len(inst) <= 130 and 20 <= len(out) <= 200 and "\n" not in out:
                        pairs.append((inst, out))
                        cnt += 1
                        if cnt >= max_per_lang:
                            break
                print(f"[Data] Loaded {cnt} {tag} Q&A pairs from {name}", flush=True)
            except Exception as e:
                print(f"[Data] {tag} HF dataset skipped: {e}", flush=True)
    except Exception as e:
        print(f"[Data] `datasets` unavailable, using builtin Q&A only: {e}", flush=True)
    return pairs


# =============================================================================
# 2. Levenshtein Alignment (DEL-Friendly) & Self-Correcting Noise Augmentation
# =============================================================================

def levenshtein_align(
    src: Sequence[int],
    dst: Sequence[int],
    sub_cost: int = 2,
) -> Tuple[List[int], List[int]]:
    """Optimal alignment with sub_cost=2 so unrelated spans emit clean DEL + INS."""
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
            is_eq = si == dst[j - 1]
            c_diag = row_prev[j - 1] + (0 if is_eq else sub_cost)
            c_del = row_prev[j] + 1
            c_ins = row_cur[j - 1] + 1
            best = c_diag
            if c_del < best:
                best = c_del
            if c_ins < best:
                best = c_ins
            row_cur[j] = best

    z0: List[int] = []
    z1: List[int] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and src[i - 1] == dst[j - 1] and dp[i][j] == dp[i - 1][j - 1]:
            z0.append(src[i - 1])
            z1.append(dst[j - 1])
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            # Prefer DEL over SUB when tied -> keeps DEL gradient alive!
            z0.append(src[i - 1])
            z1.append(EPS_TOK)
            i -= 1
        elif j > 0 and dp[i][j] == dp[i][j - 1] + 1:
            z0.append(EPS_TOK)
            z1.append(dst[j - 1])
            j -= 1
        else:
            z0.append(src[i - 1])
            z1.append(dst[j - 1])
            i -= 1
            j -= 1

    z0.reverse()
    z1.reverse()
    return z0, z1


def synthesize_noisy_canvas(
    ans_ids: Sequence[int],
    prefix_ids: Sequence[int],
    rng: random.Random,
    vocab_size: int,
) -> List[int]:
    """Create realistic BPE-stutter / duplicate / distractor draft x_0 to train DEL & SUB!"""
    n = len(ans_ids)
    if n == 0:
        return []
    # Mix of 3 realistic failure modes observed in PoC 1:
    kind = rng.random()
    out: List[int] = []
    if kind < 0.55:
        # Mode 1: Partial answer + BPE stutter duplicates + stray prompt/answer tokens
        keep_p = rng.uniform(0.35, 0.85)
        dup_p = rng.uniform(0.20, 0.45)
        sub_p = rng.uniform(0.08, 0.22)
        for idx, tok in enumerate(ans_ids):
            if rng.random() < keep_p:
                if rng.random() < sub_p:
                    # Wrong token substitution
                    src_pool = prefix_ids if (prefix_ids and rng.random() < 0.7) else ans_ids
                    out.append(int(rng.choice(src_pool)))
                else:
                    out.append(int(tok))
                # Inject duplicate stutter (classic parallel insertion artifact!)
                if rng.random() < dup_p:
                    out.append(int(tok))
                    if rng.random() < 0.35 and idx + 1 < n:
                        out.append(int(ans_ids[idx + 1]))
            elif rng.random() < 0.15 and prefix_ids:
                out.append(int(rng.choice(prefix_ids)))
    elif kind < 0.80:
        # Mode 2: Pure garbage/prompt-echo draft that must be mostly DELETED and rewritten
        k = rng.randint(max(3, n // 3), min(n + 6, 40))
        pool = list(prefix_ids[-20:]) + list(ans_ids[:6])
        if not pool:
            pool = [rng.randint(1, max(2, vocab_size - 2)) for _ in range(8)]
        out = [int(rng.choice(pool)) for _ in range(k)]
    else:
        # Mode 3: Repeated chunks / hallucinated tail appended to partial answer
        cut = rng.randint(max(1, n // 2), n)
        out = list(ans_ids[:cut])
        extra = rng.randint(3, min(14, max(4, n)))
        for _ in range(extra):
            out.append(int(rng.choice(ans_ids)))
    return out[:64]


@dataclass
class EditSample:
    x_t: List[int]
    t: float
    w_t: float
    target_len: int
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
    sub_cost: Optional[int] = None,
) -> EditSample:
    sc = (2 if rng.random() < 0.5 else 1) if sub_cost is None else sub_cost
    z0, z1 = levenshtein_align(x0, x1, sub_cost=sc)
    t = rng.uniform(t_min, t_max)
    kappa = t
    kappa_dot = 1.0
    w_t = min(kappa_dot / max(1.0 - kappa, 1e-4), w_cap)

    z_t: List[int] = [b if rng.random() < kappa else a for a, b in zip(z0, z1)]

    x_t: List[int] = []
    ins_ops: List[Tuple[int, int]] = []
    del_ops: List[int] = []
    sub_ops: List[Tuple[int, int]] = []

    cur_pos = 0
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
# 3. Split-Backbone Edit Flows Model (LoRA r=48 + Full-Width Residual Heads)
# =============================================================================

class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 48, alpha: float = 96.0, dropout: float = 0.05):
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
        half = self.dim_sin // 2
        freqs = torch.exp(
            torch.linspace(0.0, math.log(1000.0), half, device=t.device, dtype=torch.float32) * (-1.0)
        )
        ang = t.float().unsqueeze(-1) * freqs.unsqueeze(0) * (2.0 * math.pi)
        emb = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)
        return self.net(emb)


class ResidualTokenProjector(nn.Module):
    def __init__(self, d_model: int, hidden_mult: float = 1.0):
        super().__init__()
        h_dim = max(64, int(d_model * hidden_mult))
        self.norm = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, h_dim)
        self.time_scale = nn.Linear(d_model, h_dim)
        self.fc2 = nn.Linear(h_dim, d_model)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, h: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        x = self.norm(h)
        g = 1.0 + self.time_scale(t_emb)
        x = F.silu(self.fc1(x) * g)
        return h + self.fc2(x)


class RateHead(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        h_dim = max(64, d_model // 2)
        self.norm = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, h_dim)
        self.time_shift = nn.Linear(d_model, h_dim)
        self.fc2 = nn.Linear(h_dim, 3)
        nn.init.zeros_(self.fc2.weight)
        nn.init.constant_(self.fc2.bias, -0.85)

    def forward(self, h: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        x = self.norm(h)
        x = F.silu(self.fc1(x) + self.time_shift(t_emb).unsqueeze(1))
        return F.softplus(self.fc2(x)).clamp(min=1e-5, max=50.0)


def build_split_masks(
    seq_len: int,
    prefix_lens: Sequence[int],
    valid_lens: Sequence[int],
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    bsz = len(prefix_lens)
    neg_inf = torch.finfo(dtype).min
    mask_bottom = torch.full((bsz, 1, seq_len, seq_len), neg_inf, device=device, dtype=dtype)
    mask_top = torch.full((bsz, 1, seq_len, seq_len), neg_inf, device=device, dtype=dtype)

    tril = torch.tril(torch.ones((seq_len, seq_len), device=device, dtype=torch.bool))
    for b in range(bsz):
        vlen = valid_lens[b]
        plen = prefix_lens[b]
        allow_bot = tril[:vlen, :vlen]
        mask_bottom[b, 0, :vlen, :vlen] = torch.where(allow_bot, 0.0, neg_inf)

        allow_top = allow_bot.clone()
        if plen < vlen:
            allow_top[plen:vlen, :vlen] = True
        mask_top[b, 0, :vlen, :vlen] = torch.where(allow_top, 0.0, neg_inf)

        if vlen < seq_len:
            mask_bottom[b, 0, vlen:, 0] = 0.0
            mask_top[b, 0, vlen:, 0] = 0.0

    return mask_bottom, mask_top


class SplitEditFlowModel(nn.Module):
    def __init__(
        self,
        base_lm: Qwen3ForCausalLM,
        split_layer: int = 12,
        lora_r: int = 48,
        lora_alpha: float = 96.0,
    ):
        super().__init__()
        self.base_lm = base_lm
        self.core = base_lm.model
        self.lm_head = base_lm.lm_head
        self.config = base_lm.config
        self.d_model = int(self.config.hidden_size)
        self.num_layers = len(self.core.layers)
        self.split_layer = min(split_layer, self.num_layers - 1)

        for p in self.base_lm.parameters():
            p.requires_grad = False

        n_lora = 0
        for idx in range(self.split_layer, self.num_layers):
            layer = self.core.layers[idx]
            if hasattr(layer, "self_attn") and hasattr(layer.self_attn, "is_causal"):
                layer.self_attn.is_causal = False
            n_lora += inject_lora_into_layer(layer, r=lora_r, alpha=lora_alpha)

        for p in self.core.norm.parameters():
            p.requires_grad = True

        self.time_mid = SinusoidalTimeMLP(self.d_model)
        self.time_head = SinusoidalTimeMLP(self.d_model)
        self.rate_head = RateHead(self.d_model)
        self.ins_proj = ResidualTokenProjector(self.d_model, hidden_mult=1.0)
        self.sub_proj = ResidualTokenProjector(self.d_model, hidden_mult=1.0)
        self.n_lora_modules = n_lora

    @property
    def base_dtype(self) -> torch.dtype:
        return self.core.embed_tokens.weight.dtype

    @torch.no_grad()
    def encode_bottom_latents(self, input_ids: torch.Tensor, valid_lens: Sequence[int]) -> torch.Tensor:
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

        t_mid = self.time_mid(t).to(dtype)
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
        t_h = self.time_head(t)
        rates = self.rate_head(h, t_h)
        return h, rates, h_mid_out

    def chunked_token_nll(
        self,
        h_sel: torch.Tensor,
        t_sel: torch.Tensor,
        targets: torch.Tensor,
        is_ins: bool,
        chunk_size: int = 128,
    ) -> Tuple[torch.Tensor, float, float]:
        if h_sel.shape[0] == 0:
            return torch.zeros(0, device=h_sel.device, dtype=torch.float32), 0.0, 0.0

        proj = self.ins_proj if is_ins else self.sub_proj
        h_proj = proj(h_sel, t_sel)
        w_lm = self.lm_head.weight
        b_lm = self.lm_head.bias

        nlls = []
        top1_hits, top5_hits = 0, 0
        total = h_proj.shape[0]
        for start in range(0, total, chunk_size):
            end = min(start + chunk_size, total)
            logits = F.linear(h_proj[start:end].to(w_lm.dtype), w_lm, b_lm).float()
            tc = targets[start:end]
            nlls.append(F.cross_entropy(logits, tc, reduction="none"))
            with torch.no_grad():
                top5 = logits.topk(min(5, logits.shape[-1]), dim=-1).indices
                top1_hits += int((top5[:, 0] == tc).sum().item())
                top5_hits += int((top5 == tc.unsqueeze(-1)).any(dim=-1).sum().item())

        return torch.cat(nlls, dim=0), top1_hits / max(total, 1), top5_hits / max(total, 1)

    @torch.no_grad()
    def predict_tokens_and_confidence(
        self,
        h_pos: torch.Tensor,
        t_vec: torch.Tensor,
        is_ins: bool,
        temperature: float = 0.5,
        top_p: float = 0.9,
        greedy: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (sampled_toks, entropy, top1_prob) for selected positions."""
        if h_pos.shape[0] == 0:
            ei = torch.zeros(0, device=h_pos.device, dtype=torch.long)
            ef = torch.zeros(0, device=h_pos.device, dtype=torch.float32)
            return ei, ef, ef

        proj = self.ins_proj if is_ins else self.sub_proj
        t_rep = t_vec.expand(h_pos.shape[0], -1)
        h_proj = proj(h_pos, t_rep)
        logits = F.linear(h_proj.to(self.lm_head.weight.dtype), self.lm_head.weight, self.lm_head.bias).float()

        probs_raw = F.softmax(logits, dim=-1)
        top1_prob = probs_raw.max(dim=-1).values
        entropy = -(probs_raw * torch.log(probs_raw.clamp_min(1e-9))).sum(dim=-1)

        if greedy or temperature <= 1e-4:
            return logits.argmax(dim=-1), entropy, top1_prob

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
        return toks, entropy, top1_prob


# =============================================================================
# 4. Exact Edit Flows Bregman Divergence Loss
# =============================================================================

def compute_edit_flow_batch_loss(
    model: SplitEditFlowModel,
    batch_prefix_ids: List[List[int]],
    batch_samples: List[EditSample],
    pad_id: int,
    device: torch.device,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    bsz = len(batch_samples)
    seqs, prefix_lens, valid_lens = [], [], []
    for pref, smp in zip(batch_prefix_ids, batch_samples):
        seq = list(pref) + list(smp.x_t)
        seqs.append(seq)
        prefix_lens.append(len(pref) - 1)
        valid_lens.append(len(seq))

    max_len = max(valid_lens)
    input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
    for b, seq in enumerate(seqs):
        input_ids[b, :len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)

    t_tensor = torch.tensor([s.t for s in batch_samples], dtype=torch.float32, device=device)
    h, rates, _ = model.forward_hidden(input_ids, prefix_lens, valid_lens, t_tensor)
    t_h = model.time_head(t_tensor)

    total_rate_term = torch.zeros((), device=device, dtype=torch.float32)
    del_log_term = torch.zeros((), device=device, dtype=torch.float32)

    ins_h_list, ins_t_list, ins_tgt_list, ins_w_list, ins_lam_list = [], [], [], [], []
    sub_h_list, sub_t_list, sub_tgt_list, sub_w_list, sub_lam_list = [], [], [], [], []

    sum_lam_ins, sum_lam_del, sum_lam_sub = 0.0, 0.0, 0.0
    n_pos_ins, n_pos_mod = 0, 0

    for b, smp in enumerate(batch_samples):
        ans_start = prefix_lens[b]
        n_ans = len(smp.x_t)
        inv_len = 1.0 / float(smp.target_len)
        wt = smp.w_t * inv_len

        lam_ins_b = rates[b, ans_start:ans_start + n_ans + 1, 0]
        total_rate_term = total_rate_term + lam_ins_b.sum() * inv_len
        sum_lam_ins += float(lam_ins_b.detach().sum().item())
        n_pos_ins += n_ans + 1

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
        ins_nll, ins_acc1, ins_acc5 = model.chunked_token_nll(
            torch.stack(ins_h_list),
            torch.stack(ins_t_list),
            torch.tensor(ins_tgt_list, dtype=torch.long, device=device),
            is_ins=True,
        )
        ins_w = torch.tensor(ins_w_list, dtype=torch.float32, device=device)
        ins_lam = torch.stack(ins_lam_list)
        loss = loss + (ins_w * (ins_nll - torch.log(ins_lam + 1e-6))).sum()

    if sub_h_list:
        sub_nll, sub_acc1, sub_acc5 = model.chunked_token_nll(
            torch.stack(sub_h_list),
            torch.stack(sub_t_list),
            torch.tensor(sub_tgt_list, dtype=torch.long, device=device),
            is_ins=False,
        )
        sub_w = torch.tensor(sub_w_list, dtype=torch.float32, device=device)
        sub_lam = torch.stack(sub_lam_list)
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
# 5. Confidence-Guided & Standard Tau-Leaping Samplers (with Final Polish)
# =============================================================================

@torch.no_grad()
def edit_flow_generate(
    model: SplitEditFlowModel,
    prefix_ids: List[int],
    init_canvas: Optional[List[int]] = None,
    steps: int = 28,
    polish_steps: int = 4,
    t_start: float = 0.0,
    t_end: float = 1.0,
    mode: str = "conf",  # "conf" (confidence-guided non-adjacent) or "tau" (standard CTMC)
    max_ins_per_step: int = 3,
    max_canvas_len: int = 72,
    temperature: float = 0.35,
    top_p: float = 0.9,
    device: torch.device = torch.device("cpu"),
    seed: int = 42,
) -> Tuple[List[int], List[Dict[str, object]], Optional[torch.Tensor]]:
    """Edit Flows inference supporting confidence-guided insertion + DEL/SUB polishing."""
    model.eval()
    g = torch.Generator(device=device)
    g.manual_seed(seed)

    canvas = list(init_canvas) if init_canvas is not None else []
    dt = (t_end - t_start) / float(max(steps, 1))
    trace: List[Dict[str, object]] = []
    last_mid_latents: Optional[torch.Tensor] = None

    total_iters = steps + polish_steps
    for step_idx in range(total_iters):
        is_polish = step_idx >= steps
        if is_polish:
            # Final polish at high t: clean residual BPE stutters/typos via DEL & SUB
            t_val = 0.90 + 0.08 * ((step_idx - steps) / float(max(polish_steps, 1)))
            dt_cur = 0.12
        else:
            t_val = t_start + step_idx * dt
            dt_cur = dt

        t_tensor = torch.tensor([min(max(t_val, 0.01), 0.98)], dtype=torch.float32, device=device)
        seq = list(prefix_ids) + canvas
        ans_start = len(prefix_ids) - 1
        input_ids = torch.tensor([seq], dtype=torch.long, device=device)

        h, rates, h_mid = model.forward_hidden(
            input_ids, [ans_start], [len(seq)], t_tensor, return_mid=True
        )
        last_mid_latents = h_mid[0]
        t_h = model.time_head(t_tensor)

        n_ans = len(canvas)
        lam_ins = rates[0, ans_start:ans_start + n_ans + 1, 0]
        lam_del = rates[0, ans_start + 1:ans_start + n_ans + 1, 1] if n_ans > 0 else torch.zeros(0, device=device)
        lam_sub = rates[0, ans_start + 1:ans_start + n_ans + 1, 2] if n_ans > 0 else torch.zeros(0, device=device)

        greedy_now = is_polish or (t_val > 0.72)

        # --- 1. Decide DEL / SUB ---
        del_set = set()
        sub_indices: List[int] = []
        if n_ans > 0:
            if mode == "conf":
                # Deterministic threshold + stochastic trigger for DEL/SUB
                p_del = 1.0 - torch.exp(-dt_cur * lam_del)
                p_sub = 1.0 - torch.exp(-dt_cur * lam_sub)
                u_mod = torch.rand(n_ans, generator=g, device=device)
                for i in range(n_ans):
                    pd = float(p_del[i].item())
                    ps = float(p_sub[i].item())
                    if is_polish:
                        # On polish steps, execute clear high-confidence DEL/SUB deterministically
                        if pd > 0.35 and pd >= ps:
                            del_set.add(i)
                        elif ps > 0.35:
                            sub_indices.append(i)
                    else:
                        if pd > 0.45 and pd >= ps:
                            del_set.add(i)
                        elif float(u_mod[i].item()) < (pd + ps):
                            if pd >= ps:
                                del_set.add(i)
                            else:
                                sub_indices.append(i)
            else:
                r_mod = lam_del + lam_sub
                p_mod = 1.0 - torch.exp(-dt_cur * r_mod)
                u_mod = torch.rand(p_mod.shape, generator=g, device=device)
                u_kind = torch.rand(p_mod.shape, generator=g, device=device)
                for i in range(n_ans):
                    if float(u_mod[i].item()) < float(p_mod[i].item()):
                        if float(u_kind[i].item()) < float((lam_del[i] / (r_mod[i] + 1e-8)).item()):
                            del_set.add(i)
                        else:
                            sub_indices.append(i)

        # --- 2. Decide INS ---
        ins_map: Dict[int, int] = {}
        mean_doubt = 0.0
        budget = max(0, max_canvas_len - (n_ans - len(del_set)))

        if budget > 0 and (not is_polish):
            p_ins = 1.0 - torch.exp(-dt_cur * lam_ins)
            if mode == "conf":
                # Candidate gaps with noticeable insertion probability
                cand_idx = [i for i in range(n_ans + 1) if float(p_ins[i].item()) > 0.12]
                if not cand_idx and n_ans == 0 and float(lam_ins[0].item()) > 0.2:
                    cand_idx = [0]
                if cand_idx:
                    # Limit candidate lm_head evaluation to top 10 by rate (fast!)
                    cand_idx.sort(key=lambda i: float(lam_ins[i].item()), reverse=True)
                    cand_idx = cand_idx[:10]
                    h_cand = h[0, [ans_start + idx for idx in cand_idx]]
                    toks_c, ent_c, prob_c = model.predict_tokens_and_confidence(
                        h_cand, t_h, is_ins=True, temperature=temperature, top_p=top_p, greedy=greedy_now
                    )
                    mean_doubt = float((lam_ins[cand_idx] * ent_c).mean().item())
                    # Score each gap by rate * confidence (prefers crisp BPE continuations!)
                    scored = []
                    for local_k, gap_i in enumerate(cand_idx):
                        sc = float(lam_ins[gap_i].item()) * (0.25 + float(prob_c[local_k].item()))
                        scored.append((sc, gap_i, int(toks_c[local_k].item())))
                    scored.sort(reverse=True)

                    # Pick up to max_ins_per_step NON-ADJACENT gaps (prevents BPE collision!)
                    cap_now = min(budget, max_ins_per_step)
                    picked_gaps: List[int] = []
                    for _, gap_i, tok in scored:
                        if len(picked_gaps) >= cap_now:
                            break
                        if n_ans >= 4 and any(abs(gap_i - pg) <= 1 for pg in picked_gaps):
                            continue
                        picked_gaps.append(gap_i)
                        ins_map[gap_i] = tok
            else:
                u_ins = torch.rand(p_ins.shape, generator=g, device=device)
                ins_indices = torch.nonzero(u_ins < p_ins, as_tuple=False).squeeze(-1).tolist()
                if len(ins_indices) > budget:
                    ins_indices.sort(key=lambda idx: float(lam_ins[idx].item()), reverse=True)
                    ins_indices = sorted(ins_indices[:budget])
                if ins_indices:
                    h_ins = h[0, [ans_start + idx for idx in ins_indices]]
                    toks_ins, ent_ins, _ = model.predict_tokens_and_confidence(
                        h_ins, t_h, is_ins=True, temperature=temperature, top_p=top_p, greedy=greedy_now
                    )
                    mean_doubt = float((lam_ins[ins_indices] * ent_ins).mean().item())
                    for idx, tok in zip(ins_indices, toks_ins.tolist()):
                        ins_map[idx] = int(tok)

        # --- 3. Sample SUB tokens ---
        sub_map: Dict[int, int] = {}
        if sub_indices:
            h_sub = h[0, [ans_start + 1 + idx for idx in sub_indices]]
            toks_sub, _, _ = model.predict_tokens_and_confidence(
                h_sub, t_h, is_ins=False, temperature=temperature, top_p=top_p, greedy=greedy_now
            )
            for idx, tok in zip(sub_indices, toks_sub.tolist()):
                if int(tok) != canvas[idx]:
                    sub_map[idx] = int(tok)

        # --- 4. Apply edits atomically ---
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
            "polish": is_polish,
            "len": len(canvas),
            "n_ins": len(ins_map),
            "n_del": len(del_set),
            "n_sub": len(sub_map),
            "doubt": round(mean_doubt, 3),
            "tokens": list(canvas),
        })

        # Early exit during polish if canvas has fully converged
        if is_polish and not ins_map and not del_set and not sub_map:
            break

    return canvas, trace, last_mid_latents


# =============================================================================
# 6. Grassmannian Gr(8) CLM Index (Proven in PoC 1)
# =============================================================================

def subspace_basis(H: torch.Tensor, k: int = 8) -> torch.Tensor:
    _, d = H.shape
    H_f = F.normalize(H.float(), dim=-1, eps=1e-6)
    _, _, vh = torch.linalg.svd(H_f, full_matrices=False)
    k_eff = min(k, vh.shape[0])
    U = vh[:k_eff]
    if k_eff < k:
        U = torch.cat([U, torch.zeros((k - k_eff, d), device=H.device, dtype=torch.float32)], dim=0)
    return U


def grassmann_hybrid_sim(U_q: torch.Tensor, U_m: torch.Tensor) -> float:
    M = U_q @ U_m.T
    fro = float((M * M).sum().item() / max(U_q.shape[0], 1))
    s1 = float((torch.linalg.svdvals(M)[0] ** 2).item())
    return 0.5 * fro + 0.5 * s1


@torch.no_grad()
def build_gr8_clm_index(
    model: SplitEditFlowModel,
    tokenizer,
    cases: Sequence[Dict[str, object]],
    device: torch.device,
) -> Dict[str, object]:
    model.eval()
    raw = []
    for c in cases:
        ids = tokenizer.encode(str(c["symptom_train"]), add_special_tokens=False) or [0]
        h = model.encode_bottom_latents(torch.tensor([ids], dtype=torch.long, device=device), [len(ids)])[0]
        raw.append(h)
    mu = torch.cat(raw, dim=0).mean(dim=0, keepdim=True)
    keys = [subspace_basis(h - mu, k=8) for h in raw]

    # Quick sanity R@1 check on unseen symptom_val
    hits = 0
    for idx, c in enumerate(cases):
        ids = tokenizer.encode(str(c["symptom_val"]), add_special_tokens=False) or [0]
        qh = model.encode_bottom_latents(torch.tensor([ids], dtype=torch.long, device=device), [len(ids)])[0] - mu
        q_gr = subspace_basis(qh, k=8)
        best = max(range(len(keys)), key=lambda j: grassmann_hybrid_sim(q_gr, keys[j]))
        if best == idx:
            hits += 1
    r1 = hits / max(len(cases), 1)
    print(f"[CLM Gr(8) Hybrid Index] Built {len(keys)} keys on frozen layer {model.split_layer}, Val R@1={r1:.3f}", flush=True)
    return {"mu": mu, "keys": keys, "val_r1": round(r1, 4)}


# =============================================================================
# 7. Utilities, Datasets & Evaluation
# =============================================================================

def format_prefix(prompt: str, relation: Optional[str] = None, memory: Optional[str] = None) -> str:
    if relation and memory:
        return f"Q: {prompt}\n[CLM {relation}]: {memory}\nA:"
    return f"Q: {prompt}\nA:"


def verify_split_mask_invariants(model: SplitEditFlowModel, device: torch.device) -> None:
    model.eval()
    x1 = torch.tensor([[5, 6, 7, 8, 9, 10, 11, 12]], dtype=torch.long, device=device)
    x2 = x1.clone()
    x2[0, -1] = 20
    t = torch.tensor([0.5], dtype=torch.float32, device=device)
    with torch.no_grad():
        h1, _, m1 = model.forward_hidden(x1, [3], [8], t, return_mid=True)
        h2, _, m2 = model.forward_hidden(x2, [3], [8], t, return_mid=True)
    bot_diff = float((m1[0, 4] - m2[0, 4]).abs().max().item())
    top_diff = float((h1[0, 4] - h2[0, 4]).abs().max().item())
    assert bot_diff < 1e-4, f"Bottom leaked future! {bot_diff}"
    assert top_diff > 1e-4, f"Top not bidirectional! {top_diff}"
    print(f"[Invariant Check OK] Bottom causal diff={bot_diff:.2e}, Top bidir diff={top_diff:.4f}", flush=True)


def build_datasets(
    tokenizer,
    smoke: bool,
    rng: random.Random,
    max_ans_toks: int = 56,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    train_items: List[Dict[str, object]] = []
    val_items: List[Dict[str, object]] = []

    for c in CLM_CASES[:18]:
        train_items.append({
            "mode": "case_empty", "prompt": c["symptom_train"], "relation": c["relation"],
            "memory": c["value"], "draft": "", "answer": c["answer"],
            "keywords": c["keywords"], "wrong_keywords": [],
        })
        # Upweight real revision cases 2x
        for _ in range(2):
            train_items.append({
                "mode": "case_revise", "prompt": c["symptom_train"], "relation": c["relation"],
                "memory": c["value"], "draft": c["wrong_draft"], "answer": c["answer"],
                "keywords": c["keywords"], "wrong_keywords": c["wrong_keywords"],
            })

    for c in CLM_CASES[18:]:
        val_items.append({
            "mode": "case_empty", "prompt": c["symptom_val"], "relation": c["relation"],
            "memory": c["value"], "draft": "", "answer": c["answer"],
            "keywords": c["keywords"], "wrong_keywords": [],
        })
        val_items.append({
            "mode": "case_revise", "prompt": c["symptom_val"], "relation": c["relation"],
            "memory": c["value"], "draft": c["wrong_draft"], "answer": c["answer"],
            "keywords": c["keywords"], "wrong_keywords": c["wrong_keywords"],
        })

    train_items.extend(build_synthetic_clm_examples(TRAIN_SERVICES, 40 if smoke else 2000, rng))
    val_items.extend(build_synthetic_clm_examples(VAL_SERVICES, 12 if smoke else 60, rng))

    qa_pairs = list(BUILTIN_QA)
    if not smoke:
        qa_pairs.extend(load_hf_bilingual_qa(max_per_lang=1800))
    rng.shuffle(qa_pairs)
    n_qa_val = min(16, max(2, len(qa_pairs) // 20))
    for q, a in qa_pairs[n_qa_val:]:
        train_items.append({
            "mode": "free_qa", "prompt": q, "relation": None, "memory": None,
            "draft": "", "answer": a, "keywords": [], "wrong_keywords": [],
        })
    for q, a in qa_pairs[:n_qa_val]:
        val_items.append({
            "mode": "free_qa", "prompt": q, "relation": None, "memory": None,
            "draft": "", "answer": a, "keywords": [], "wrong_keywords": [],
        })

    def tokenize_records(items: List[Dict[str, object]]) -> List[Dict[str, object]]:
        encoded = []
        for it in items:
            pref_txt = format_prefix(str(it["prompt"]), it["relation"], it["memory"])
            pref_ids = tokenizer.encode(pref_txt, add_special_tokens=False)
            ans_ids = tokenizer.encode(" " + str(it["answer"]), add_special_tokens=False)[:max_ans_toks]
            draft_ids = (
                tokenizer.encode(" " + str(it["draft"]), add_special_tokens=False)[:max_ans_toks]
                if it["draft"] else []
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
    gen_steps: int = 28,
    n_gen_per_mode: int = 4,
    vocab_size: int = 151936,
) -> Dict[str, object]:
    model.eval()
    rng = random.Random(777)

    # 1. Validation loss & rates (include 40% noisy drafts so DEL is also evaluated!)
    val_losses, ins1s, ins5s, sub1s, sub5s = [], [], [], [], []
    lam_dels = []
    with torch.no_grad():
        bsz = 8
        for i in range(0, min(len(val_records), 64), bsz):
            chunk = val_records[i:i + bsz]
            prefs = [r["prefix_ids"] for r in chunk]
            smps = []
            for r in chunk:
                x0 = r["draft_ids"]
                if not x0 and rng.random() < 0.40:
                    x0 = synthesize_noisy_canvas(r["ans_ids"], r["prefix_ids"], rng, vocab_size)
                smps.append(sample_edit_flow_state(x0, r["ans_ids"], rng))
            _, m = compute_edit_flow_batch_loss(model, prefs, smps, pad_id, device)
            val_losses.append(m["loss"])
            lam_dels.append(m["lam_del"])
            if m["n_ins"] > 0:
                ins1s.append(m["ins_acc1"])
                ins5s.append(m["ins_acc5"])
            if m["n_sub"] > 0:
                sub1s.append(m["sub_acc1"])
                sub5s.append(m["sub_acc5"])

    # 2. Live generation with Confidence-Guided sampler (+ quick Tau-Leaping A/B on first 2 revise!)
    samples_out = []
    mem_copy_hits, mem_copy_tot = 0, 0
    fix_hits, fix_tot = 0, 0
    erase_hits, erase_tot = 0, 0
    revise_dels_total = 0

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
                polish_steps=4,
                mode="conf",
                device=device,
                seed=100 + idx,
            )
            gen_txt = tokenizer.decode(canvas_out, skip_special_tokens=True).strip()
            low_gen = gen_txt.lower()
            kws = [str(k) for k in r["keywords"]]
            wkws = [str(k) for k in r["wrong_keywords"]]
            t_del = sum(s["n_del"] for s in trace)

            if grp == "clm_empty" and kws:
                for kw in kws:
                    mem_copy_tot += 1
                    if kw.lower() in low_gen:
                        mem_copy_hits += 1
            elif grp == "clm_revise":
                revise_dels_total += t_del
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
                "sampler": "conf",
                "prompt": r["prompt"],
                "memory": r["memory"],
                "draft": r["draft"],
                "target": r["answer"],
                "generated": gen_txt,
                "final_len": len(canvas_out),
                "total_ins": sum(s["n_ins"] for s in trace),
                "total_del": t_del,
                "total_sub": sum(s["n_sub"] for s in trace),
            })

    return {
        "val_ef_loss": round(sum(val_losses) / max(len(val_losses), 1), 4),
        "val_ins_acc1": round(sum(ins1s) / max(len(ins1s), 1), 4),
        "val_ins_acc5": round(sum(ins5s) / max(len(ins5s), 1), 4),
        "val_sub_acc1": round(sum(sub1s) / max(len(sub1s), 1), 4),
        "val_sub_acc5": round(sum(sub5s) / max(len(sub5s), 1), 4),
        "val_lam_del": round(sum(lam_dels) / max(len(lam_dels), 1), 4),
        "mem_copy_rate": round(mem_copy_hits / max(mem_copy_tot, 1), 4),
        "fix_hit_rate": round(fix_hits / max(fix_tot, 1), 4),
        "wrong_erase_rate": round(erase_hits / max(erase_tot, 1), 4),
        "revise_total_del": revise_dels_total,
        "samples": samples_out,
    }


@torch.no_grad()
def run_mid_flight_clm_demo(
    model: SplitEditFlowModel,
    tokenizer,
    clm_index: Dict[str, object],
    cases: Sequence[Dict[str, object]],
    device: torch.device,
) -> List[Dict[str, object]]:
    print("\n[Exp 2C] Running Mid-Flight CLM Injection Demo (Gr(8) Hybrid + Conf Sampler)...", flush=True)
    mu: torch.Tensor = clm_index["mu"]
    keys: List[torch.Tensor] = clm_index["keys"]

    demos = []
    for case_idx in range(18, min(22, len(cases))):
        case = cases[case_idx]
        prompt = str(case["symptom_val"])

        # Phase 1: Start WITHOUT CLM for 10 steps (t: 0.0 -> 0.45)
        pref_no_mem = tokenizer.encode(format_prefix(prompt), add_special_tokens=False)
        draft_canvas, trace1, mid_latents = edit_flow_generate(
            model,
            pref_no_mem,
            init_canvas=[],
            steps=10,
            polish_steps=0,
            t_start=0.0,
            t_end=0.45,
            mode="conf",
            device=device,
            seed=2026 + case_idx,
        )
        draft_txt = tokenizer.decode(draft_canvas, skip_special_tokens=True).strip()

        # Mid-flight Gr(8) query using frozen layer-12 latents of prompt + partial draft
        q_gr8 = subspace_basis(mid_latents - mu, k=8)
        best_idx = max(range(len(keys)), key=lambda j: grassmann_hybrid_sim(q_gr8, keys[j]))
        retrieved = cases[best_idx]

        # Phase 2: Inject retrieved CLM card & reset t -> 0.20 so DEL + INS can rewrite canvas!
        pref_with_mem = tokenizer.encode(
            format_prefix(prompt, str(retrieved["relation"]), str(retrieved["value"])),
            add_special_tokens=False,
        )
        final_canvas, trace2, _ = edit_flow_generate(
            model,
            pref_with_mem,
            init_canvas=draft_canvas,
            steps=22,
            polish_steps=4,
            t_start=0.20,
            t_end=1.0,
            mode="conf",
            device=device,
            seed=3026 + case_idx,
        )
        final_txt = tokenizer.decode(final_canvas, skip_special_tokens=True).strip()

        snapshots = []
        t1_picks = list(trace1[::3])
        if trace1 and t1_picks[-1]["step"] != trace1[-1]["step"]:
            t1_picks.append(trace1[-1])
        for s in t1_picks:
            snapshots.append(
                f"[no-CLM s{s['step']:02d} t={s['t']:.2f} +{s['n_ins']}/-{s['n_del']}/~{s['n_sub']}] "
                f"{tokenizer.decode(s['tokens'], skip_special_tokens=True).strip()}"
            )
        t2_picks = list(trace2[::4])
        if trace2 and t2_picks[-1]["step"] != trace2[-1]["step"]:
            t2_picks.append(trace2[-1])
        for s in t2_picks:
            tag = "POLISH" if s["polish"] else "+CLM  "
            snapshots.append(
                f"[{tag} s{s['step']:02d} t={s['t']:.2f} +{s['n_ins']}/-{s['n_del']}/~{s['n_sub']}] "
                f"{tokenizer.decode(s['tokens'], skip_special_tokens=True).strip()}"
            )

        demo = {
            "case_id": case["id"],
            "retrieved_id": retrieved["id"],
            "retrieval_correct": best_idx == case_idx,
            "prompt": prompt,
            "retrieved_card": {"relation": retrieved["relation"], "value": retrieved["value"]},
            "mid_draft": draft_txt,
            "final_after_clm": final_txt,
            "phase2_total_del": sum(s["n_del"] for s in trace2),
            "phase2_total_sub": sum(s["n_sub"] for s in trace2),
            "phase2_total_ins": sum(s["n_ins"] for s in trace2),
            "snapshots": snapshots,
        }
        demos.append(demo)
        print(
            f"\n  --- Demo '{case['id']}' (CLM hit={demo['retrieval_correct']}, got='{retrieved['id']}', "
            f"phase2 +{demo['phase2_total_ins']}/-{demo['phase2_total_del']}/~{demo['phase2_total_sub']}) ---",
            flush=True,
        )
        for line in snapshots:
            print(f"    {line}", flush=True)

    return demos


class DummySmokeTokenizer:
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
    p = argparse.ArgumentParser(description="Plan E PoC 2: Fixed DEL + Confidence-Guided Edit Flows")
    p.add_argument("--model-id", type=str, default="Qwen/Qwen3-0.6B")
    p.add_argument("--split-layer", type=int, default=12)
    p.add_argument("--lora-r", type=int, default=48)
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--noise-prob", type=float, default=0.45, help="Prob of noisy draft x_0 on empty-start records")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-json", type=str, default="exp_plan_e_poc2_results.json")
    p.add_argument("--smoke", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.time()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if (torch.cuda.is_available() and not args.smoke) else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    base_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if device.type == "cuda" else torch.float32)

    print(f"[Plan E PoC 2] device={device}, base_dtype={base_dtype}, smoke={args.smoke}", flush=True)

    if args.smoke:
        cfg = Qwen3Config(
            vocab_size=512, hidden_size=64, intermediate_size=128,
            num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
            head_dim=16, max_position_embeddings=256,
        )
        base_lm = Qwen3ForCausalLM(cfg).to(device)
        tokenizer = DummySmokeTokenizer(vocab_size=512)
        vocab_size = 512
        split_layer, lora_r = 2, 8
        total_steps, eval_every, batch_size, gen_steps = 12, 6, 4, 6
    else:
        print(f"[Plan E PoC 2] Loading {args.model_id}...", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(args.model_id)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        base_lm = AutoModelForCausalLM.from_pretrained(args.model_id, dtype=base_dtype).to(device)
        vocab_size = int(base_lm.config.vocab_size)
        split_layer, lora_r = args.split_layer, args.lora_r
        total_steps, eval_every, batch_size, gen_steps = args.steps, args.eval_every, args.batch_size, 28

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

    verify_split_mask_invariants(model, device)
    clm_index = build_gr8_clm_index(model, tokenizer, CLM_CASES, device)

    rng = random.Random(args.seed)
    train_records, val_records = build_datasets(tokenizer, smoke=args.smoke, rng=rng)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)
    warmup = max(2, min(200, total_steps // 15))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(total_steps - warmup, 1))
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    history = []
    running_loss, running_del_ops, running_n = 0.0, 0, 0
    step_t0 = time.time()

    print(f"\n[Exp 2B] Starting Edit Flows PoC 2 training for {total_steps} steps (bs={batch_size}, noise_p={args.noise_prob})...", flush=True)
    log_every = max(1, min(250, eval_every // 2))
    for step in range(1, total_steps + 1):
        model.train()
        batch_recs = [rng.choice(train_records) for _ in range(batch_size)]
        prefs = [r["prefix_ids"] for r in batch_recs]
        smps = []
        for r in batch_recs:
            x0 = r["draft_ids"]
            if not x0 and rng.random() < args.noise_prob:
                x0 = synthesize_noisy_canvas(r["ans_ids"], r["prefix_ids"], rng, vocab_size)
            smps.append(sample_edit_flow_state(x0, r["ans_ids"], rng))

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
        running_del_ops += m["n_del"]
        running_n += 1

        if step % log_every == 0 or step == 1:
            sps = step / max(time.time() - step_t0, 1e-3)
            print(
                f"  step {step:4d}/{total_steps} | loss={running_loss / max(running_n, 1):.3f} | "
                f"ins@1/5={m['ins_acc1']:.2f}/{m['ins_acc5']:.2f} | sub@1={m['sub_acc1']:.2f} | "
                f"lam(i/d/s)={m['lam_ins']:.2f}/{m['lam_del']:.2f}/{m['lam_sub']:.2f} | "
                f"avg_del_ops={running_del_ops / max(running_n, 1):.1f} | gnorm={grad_norm:.2f} | {sps:.2f} step/s",
                flush=True,
            )
            running_loss, running_del_ops, running_n = 0.0, 0, 0

        if step % eval_every == 0 or step == total_steps:
            ev = evaluate_model(
                model, tokenizer, val_records, pad_id, device,
                gen_steps=gen_steps, n_gen_per_mode=2 if args.smoke else 4, vocab_size=vocab_size,
            )
            ev["step"] = step
            history.append(ev)
            print(
                f"\n[EVAL step {step}] val_loss={ev['val_ef_loss']:.3f} | "
                f"ins@1/5={ev['val_ins_acc1']:.3f}/{ev['val_ins_acc5']:.3f} | "
                f"sub@1/5={ev['val_sub_acc1']:.3f}/{ev['val_sub_acc5']:.3f} | "
                f"lam_del={ev['val_lam_del']:.3f} | mem_copy={ev['mem_copy_rate']:.2f} | "
                f"fix_hit={ev['fix_hit_rate']:.2f} | wrong_erase={ev['wrong_erase_rate']:.2f} | "
                f"revise_dels={ev['revise_total_del']}",
                flush=True,
            )
            for s in ev["samples"]:
                print(
                    f"    [{s['group']:10s}] Q: {str(s['prompt'])[:65]}\n"
                    f"                 GEN (len={s['final_len']}, +{s['total_ins']}/-{s['total_del']}/~{s['total_sub']}): "
                    f"{str(s['generated'])[:155]}",
                    flush=True,
                )

    demos = run_mid_flight_clm_demo(model, tokenizer, clm_index, CLM_CASES, device)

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
            "noise_prob": args.noise_prob,
            "total_params_M": round(n_total / 1e6, 2),
            "trainable_params_M": round(n_train / 1e6, 2),
            "elapsed_sec": round(elapsed, 1),
        },
        "clm_gr8_val_r1": clm_index["val_r1"],
        "eval_history": history,
        "mid_flight_demos": demos,
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Done] Plan E PoC 2 finished in {elapsed:.1f}s. Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
