"""Plan E — PoC 5: `[CLM]: No context.` Sink + On-Policy Self-Distillation + Hard-Negatives + ZCA Gr(8) + Epistemic Trigger Analytics.

Key Upgrades over PoC 4:
  1. Permanent Attention Sink `[CLM]: No context.` in negative RoPE `[-M..-1]`
     whenever memory is absent (eliminates the softmax distribution shift that
     made `distractor_only` outperform `free_qa` in PoC 4!).
  2. On-Policy Self-Distillation from native causal `Qwen3-0.6B` (honest answers,
     `enable_thinking=False`, batched greedy generation at start of run) for
     `free_qa` & `distractor_only` — eliminates translated Alpaca BPE/style clash
     and gives direct side-by-side comparison vs native causal `Qwen3-0.6B`.
  3. Hard-Negative Technical Distractors: in 50% of CLM training samples and in
     a dedicated `hard_neg_clm` validation regime, mix in an adjacent technical
     service/incident card from the SAME domain/language (prevents Top-2 mixing
     such as `sqlite_locked` + `mysql_utf8mb4`).
  4. Exp 5A — ZCA-Whitening on Unit Hypersphere (IsoLM idea, 0 trainable params)
     for frozen layer-12 `Gr(8)` CLM keys: A/B comparison vs centered `Gr(8)`
     across `eps in {1e-2, 1e-1, 1.0}` with full anisotropy & recall metrics.
  5. Exp 5C — Epistemic "Need-for-Facts" Analytics (Pre-CLM -> Post-CLM):
     - Runs steps 1..3 with `[CLM]: No context.` on 12 `need_clm=False` (general
       knowledge) vs 12 `need_clm=True` (unseen services/incidents) cases.
     - Measures AUROC of every zero-param trigger signal (`ins_entropy`,
       `ins_top1_prob`, `ins_margin`, `lam_ins/del/sub`, `doubt_ratio`,
       `clm_attn_mass` per layer band `12..19` / `20..27`, `clm_top1_sim`).
     - Counterfactually swaps `[CLM]: No context.` -> real CLM (for `need=True`)
       vs distractor (for `need=False`) on the EXACT same canvas and logs deltas
       over the next 3 steps.
  6. Periodic JSON saving after every `eval_every`.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

EPS_TOK = -1
NO_CONTEXT_TEXT = "[CLM]: No context."


# =============================================================================
# 1. Trilingual Diagnostic Cases & Hard-Negative / Multi-Chunk / Needle Data
# =============================================================================

CLM_CASES: List[Dict[str, object]] = [
    # --- RUSSIAN (12) ---
    {
        "id": "oom_nginx", "lang": "ru", "relation": "checklist",
        "symptom_train": "Сервер внезапно падает под пиковой нагрузкой, клиенты получают Connection reset by peer.",
        "symptom_val": "Под высокой нагрузкой воркеры сервера обрывают соединения с ошибкой сброса TCP.",
        "value": "Проверь dmesg на OOM killer, лимит ulimit -n и keepalive_timeout в /etc/nginx/nginx.conf.",
        "answer": "При сбросе соединений под нагрузкой проверь dmesg на OOM killer, лимит ulimit -n и keepalive_timeout в /etc/nginx/nginx.conf.",
        "wrong_draft": "Скорее всего сломался DNS-резолвер. Перезапусти systemd-resolved и проверь /etc/resolv.conf.",
        "keywords": ["dmesg", "OOM", "ulimit", "keepalive_timeout"],
        "wrong_keywords": ["DNS", "resolv.conf"],
    },
    {
        "id": "pg_deadlock", "lang": "ru", "relation": "checklist",
        "symptom_train": "PostgreSQL периодически откатывает транзакции с ошибкой deadlock detected во время фоновых задач.",
        "symptom_val": "База Postgres в кроне падает из-за взаимной блокировки параллельных апдейтов.",
        "value": "Посмотри pg_stat_activity, включи log_lock_waits и отсортируй порядок UPDATE по первичному ключу.",
        "answer": "Для устранения deadlock в PostgreSQL проверь pg_stat_activity, включи log_lock_waits и упорядочи UPDATE по первичному ключу.",
        "wrong_draft": "Базе не хватает места на диске. Увеличь shared_buffers и очисти каталог /tmp.",
        "keywords": ["pg_stat_activity", "log_lock_waits", "UPDATE"],
        "wrong_keywords": ["shared_buffers", "/tmp"],
    },
    {
        "id": "redis_eviction", "lang": "ru", "relation": "pitfall",
        "symptom_train": "Сессии пользователей в Redis пропадают раньше TTL, хотя память сервера свободна.",
        "symptom_val": "Ключи авторизации исчезают из кэша Redis задолго до истечения срока жизни.",
        "value": "Это не баг TTL: проверь maxmemory и maxmemory-policy (allkeys-lru вытесняет сессии при лимите).",
        "answer": "Проблема не в TTL: проверь maxmemory и maxmemory-policy, так как allkeys-lru вытесняет активные сессии при лимите.",
        "wrong_draft": "Увеличь системное время NTP на хосте, потому что часы сбивают срок жизни ключей.",
        "keywords": ["maxmemory", "allkeys-lru"],
        "wrong_keywords": ["NTP", "часы"],
    },
    {
        "id": "docker_dns_slow", "lang": "ru", "relation": "pitfall",
        "symptom_train": "Внутри Docker-контейнеров каждый HTTP-запрос к внешнему API тормозит ровно на 5 секунд.",
        "symptom_val": "Сетевые вызовы из контейнера стабильно зависают на пять секунд перед ответом.",
        "value": "Ровно 5 секунд — это таймаут AAAA/IPv6 DNS-запроса: добавь options single-request-reopen или отключи ndots:5.",
        "answer": "Задержка ровно в 5 секунд указывает на таймаут IPv6/AAAA DNS: добавь options single-request-reopen или уменьши ndots.",
        "wrong_draft": "Узкое место в CPU контейнера. Подними лимит cpu_quota в docker-compose.yml.",
        "keywords": ["AAAA", "single-request-reopen", "ndots"],
        "wrong_keywords": ["cpu_quota", "docker-compose"],
    },
    {
        "id": "disk_inodes", "lang": "ru", "relation": "pitfall",
        "symptom_train": "Linux пишет No space left on device, но df -h показывает 40% свободного места.",
        "symptom_val": "Приложение не может создать файл из-за нехватки места, хотя на диске ещё десятки гигабайт.",
        "value": "Кончились иноды, а не байты: проверь df -i и найди папку с миллионами мелких файлов в /var/spool или /tmp.",
        "answer": "Закончились иноды, а не свободные байты: выполни df -i и очисти мелкие файлы в /var/spool или /tmp.",
        "wrong_draft": "Нужно расширить раздел LVM командой lvextend и переформатировать диск.",
        "keywords": ["df -i", "иноды", "/var/spool"],
        "wrong_keywords": ["lvextend", "переформатировать"],
    },
    {
        "id": "cuda_oom_frag", "lang": "ru", "relation": "checklist",
        "symptom_train": "PyTorch падает с CUDA out of memory на шаге валидации, хотя обучение шло стабильно.",
        "symptom_val": "Видеопамять на GPU заканчивается именно во время eval, несмотря на успешный train.",
        "value": "Оберни валидацию в torch.no_grad(), сохраняй loss.item() и задай PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True.",
        "answer": "На валидации используй torch.no_grad(), сохраняй скаляры через loss.item() и включи PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True.",
        "wrong_draft": "Уменьши learning rate оптимизатора и отключи перемешивание батчей в DataLoader.",
        "keywords": ["torch.no_grad", "loss.item", "expandable_segments"],
        "wrong_keywords": ["learning rate", "перемешивание"],
    },
    {
        "id": "ssl_chain", "lang": "ru", "relation": "checklist",
        "symptom_train": "Браузер открывает сайт нормально, но Python requests и curl падают с SSLCertVerificationError.",
        "symptom_val": "Веб-страница работает в Chrome, однако скрипты на Python отвергают TLS-сертификат.",
        "value": "Сервер отдаёт leaf-сертификат без промежуточной цепочки: пропиши fullchain.pem в ssl_certificate вместо cert.pem.",
        "answer": "Проблема в неполной цепочке сертификатов: укажи fullchain.pem в ssl_certificate вместо cert.pem.",
        "wrong_draft": "Переустанови пакет OpenSSL на клиенте и отключи проверку verify=False.",
        "keywords": ["fullchain.pem", "ssl_certificate"],
        "wrong_keywords": ["verify=False", "OpenSSL"],
    },
    {
        "id": "kafka_rebalance", "lang": "ru", "relation": "pitfall",
        "symptom_train": "Консьюмеры Kafka постоянно перебалансируются и заново читают одни и те же сообщения.",
        "symptom_val": "Группа подписчиков Kafka входит в бесконечный ребаланс и дублирует обработку батчей.",
        "value": "Обработка батча дольше max.poll.interval.ms: уменьши max.poll.records или увеличь max.poll.interval.ms.",
        "answer": "Причина в превышении max.poll.interval.ms при обработке батча: уменьши max.poll.records или увеличь max.poll.interval.ms.",
        "wrong_draft": "Увеличь число партиций топика в два раза и перезапусти брокеры Zookeeper.",
        "keywords": ["max.poll.interval.ms", "max.poll.records"],
        "wrong_keywords": ["Zookeeper", "партиций"],
    },
    {
        "id": "sqlite_locked", "lang": "ru", "relation": "recipe",
        "symptom_train": "Многопоточный Python-сервис на SQLite часто падает с OperationalError: database is locked.",
        "symptom_val": "При параллельной записи и чтении SQLite возвращает ошибку блокировки файла базы.",
        "value": "Включи PRAGMA journal_mode=WAL и задай busy_timeout=5000 на каждом соединении.",
        "answer": "Для параллельной работы SQLite включи PRAGMA journal_mode=WAL и установи busy_timeout=5000.",
        "wrong_draft": "Создай дополнительные B-tree индексы на все строковые колонки таблицы.",
        "keywords": ["journal_mode=WAL", "busy_timeout"],
        "wrong_keywords": ["B-tree", "индексы"],
    },
    {
        "id": "systemd_env", "lang": "ru", "relation": "checklist",
        "symptom_train": "Скрипт отлично запускается из терминала, но падает с exit code 1 при старте через systemd.",
        "symptom_val": "Демон работает вручную в bash, но не стартует как юнит systemd.",
        "value": "Проверь journalctl -u, абсолютный путь к .venv/bin/python, WorkingDirectory и EnvironmentFile в unit-файле.",
        "answer": "Проверь journalctl -u, укажи абсолютный путь к .venv/bin/python, WorkingDirectory и EnvironmentFile в unit-файле.",
        "wrong_draft": "Выдай права chmod 777 на всю домашнюю директорию пользователя.",
        "keywords": ["journalctl", "WorkingDirectory", "EnvironmentFile"],
        "wrong_keywords": ["chmod 777"],
    },
    {
        "id": "cron_path", "lang": "ru", "relation": "checklist",
        "symptom_train": "Задача в crontab не выполняется по расписанию, хотя команда вручную работает без ошибок.",
        "symptom_val": "Крон-скрипт молча не отрабатывает ночью, но при запуске из консоли всё отлично.",
        "value": "У cron урезанный PATH и нет профилей shell: укажи полные пути к бинарникам, перенаправь stderr в лог и проверь /var/log/syslog.",
        "answer": "У cron минимальный PATH: пропиши абсолютные пути к командам, логируй stderr и проверь /var/log/syslog.",
        "wrong_draft": "Переведи системный часовой пояс на UTC-8 и перезапусти sshd.",
        "keywords": ["PATH", "stderr", "/var/log/syslog"],
        "wrong_keywords": ["sshd", "UTC-8"],
    },
    {
        "id": "mysql_utf8mb4", "lang": "ru", "relation": "pitfall",
        "symptom_train": "MySQL падает с ошибкой Incorrect string value при сохранении эмодзи от пользователей.",
        "symptom_val": "Запись комментария с emoji в базу MySQL вызывает сбой кодировки строки.",
        "value": "Кодировка utf8 в MySQL — это 3-байтный utf8mb3: переведи таблицу и соединение на utf8mb4_unicode_ci.",
        "answer": "В MySQL кодировка utf8 хранит только 3 байта: смени кодировку таблицы и клиента на utf8mb4_unicode_ci.",
        "wrong_draft": "Увеличь длину поля VARCHAR до 65000 символов.",
        "keywords": ["utf8mb3", "utf8mb4"],
        "wrong_keywords": ["VARCHAR", "65000"],
    },
    # --- ENGLISH (10) ---
    {
        "id": "k8s_crashloop_probe", "lang": "en", "relation": "checklist",
        "symptom_train": "Kubernetes pod enters CrashLoopBackOff right after startup with exit code 137.",
        "symptom_val": "A container in Kubernetes keeps getting killed with code 137 seconds after boot.",
        "value": "Exit 137 is SIGKILL: check kubectl describe pod for OOMKilled or increase livenessProbe initialDelaySeconds.",
        "answer": "Exit code 137 means SIGKILL: run kubectl describe pod to check OOMKilled and increase livenessProbe initialDelaySeconds.",
        "wrong_draft": "Change the Ingress TLS cipher suite and restart CoreDNS pods.",
        "keywords": ["SIGKILL", "OOMKilled", "livenessProbe"],
        "wrong_keywords": ["CoreDNS", "Ingress"],
    },
    {
        "id": "git_lfs_pointer", "lang": "en", "relation": "pitfall",
        "symptom_train": "PyTorch torch.load fails with invalid load key 'v' when loading a checkpoint cloned from Git.",
        "symptom_val": "Loading a model weights file from a freshly cloned repo throws invalid load key v.",
        "value": "The file is a Git LFS pointer text starting with 'version https://git-lfs': run git lfs install && git lfs pull.",
        "answer": "The checkpoint is a Git LFS text pointer rather than binary weights: run git lfs install and git lfs pull.",
        "wrong_draft": "Downgrade PyTorch to version 1.12 and convert the tensor to numpy.",
        "keywords": ["Git LFS", "git lfs pull"],
        "wrong_keywords": ["Downgrade", "numpy"],
    },
    {
        "id": "nginx_502_socket", "lang": "en", "relation": "checklist",
        "symptom_train": "Nginx returns 502 Bad Gateway intermittently when proxying to Gunicorn workers.",
        "symptom_val": "Users occasionally see 502 errors in front of a Python Gunicorn upstream.",
        "value": "Check /var/log/nginx/error.log, align Gunicorn timeout with proxy_read_timeout, and check worker OOM restarts.",
        "answer": "Inspect /var/log/nginx/error.log, match Gunicorn timeout with proxy_read_timeout, and verify workers are not OOM-killed.",
        "wrong_draft": "Clear browser cookies and switch the frontend bundle to HTTP/1.0.",
        "keywords": ["error.log", "proxy_read_timeout", "Gunicorn"],
        "wrong_keywords": ["cookies", "HTTP/1.0"],
    },
    {
        "id": "postgres_bloat", "lang": "en", "relation": "checklist",
        "symptom_train": "Simple SELECT count queries on a small Postgres table suddenly take 20 seconds.",
        "symptom_val": "Query latency degraded sharply on a frequently updated PostgreSQL table with few live rows.",
        "value": "Check n_dead_tup in pg_stat_user_tables; heavy dead-tuple bloat requires tuning autovacuum_vacuum_scale_factor.",
        "answer": "Check n_dead_tup in pg_stat_user_tables for dead-tuple bloat and tune autovacuum_vacuum_scale_factor.",
        "wrong_draft": "Rewrite the SELECT into a recursive CTE and disable SSL encryption.",
        "keywords": ["n_dead_tup", "pg_stat_user_tables", "autovacuum"],
        "wrong_keywords": ["recursive CTE", "SSL"],
    },
    {
        "id": "tcp_time_wait", "lang": "en", "relation": "pitfall",
        "symptom_train": "High-throughput scraper fails with Cannot assign requested address after running for two minutes.",
        "symptom_val": "Outbound HTTP client exhausts local ports and throws EADDRNOTAVAIL under heavy load.",
        "value": "Ephemeral ports are stuck in TIME_WAIT: reuse HTTP keep-alive connection pools and check net.ipv4.ip_local_port_range.",
        "answer": "Local ephemeral ports are exhausted in TIME_WAIT: enable HTTP keep-alive pooling and check ip_local_port_range.",
        "wrong_draft": "Switch the network card MTU to 576 bytes and flush ARP tables.",
        "keywords": ["TIME_WAIT", "keep-alive", "ip_local_port_range"],
        "wrong_keywords": ["MTU", "ARP"],
    },
    {
        "id": "fp16_grad_nan", "lang": "en", "relation": "pitfall",
        "symptom_train": "Mixed-precision FP16 training produces NaN loss right after step 100 despite small learning rate.",
        "symptom_val": "Training diverges to NaN in float16 autocast even with conservative lr.",
        "value": "FP16 overflows above 65504 in attention scores or squared norms: switch to bf16 or force float32 in reductions.",
        "answer": "FP16 overflows above 65504 in reductions and norms: use bf16 or compute norms and softmax strictly in float32.",
        "wrong_draft": "Double the batch size and replace AdamW with plain SGD without momentum.",
        "keywords": ["65504", "bf16", "float32"],
        "wrong_keywords": ["SGD", "Double"],
    },
    {
        "id": "grpc_deadline", "lang": "en", "relation": "checklist",
        "symptom_train": "Microservice RPC calls fail with DEADLINE_EXCEEDED even though server logs show fast 10ms processing.",
        "symptom_val": "gRPC clients report deadline exceeded while backend latency metrics stay under 15ms.",
        "value": "Check client connection pool starvation, HTTP/2 MAX_CONCURRENT_STREAMS, and threadpool queue delay before handler entry.",
        "answer": "Check HTTP/2 MAX_CONCURRENT_STREAMS, client channel pool saturation, and threadpool queueing delay before handler execution.",
        "wrong_draft": "Switch serialization from Protobuf to indented JSON strings.",
        "keywords": ["MAX_CONCURRENT_STREAMS", "threadpool", "channel"],
        "wrong_keywords": ["JSON", "Protobuf"],
    },
    {
        "id": "linux_zombie", "lang": "en", "relation": "pitfall",
        "symptom_train": "Container fails to spawn subprocesses with Resource temporarily unavailable while CPU is idle.",
        "symptom_val": "Fork calls fail inside a container even though memory and CPU usage are low.",
        "value": "PID limit reached due to unreaped zombie processes: run ps aux | grep Z and launch container with --init (tini).",
        "answer": "PID exhaustion from zombie processes: inspect with ps aux for Z state and run the container with --init (tini).",
        "wrong_draft": "Disable swap partitions on the host kernel and set vm.swappiness=0.",
        "keywords": ["zombie", "--init", "tini"],
        "wrong_keywords": ["swappiness", "swap"],
    },
    {
        "id": "s3_etag_multipart", "lang": "en", "relation": "fact",
        "symptom_train": "MD5 checksum verification against S3 ETag fails only for files larger than 50 MB.",
        "symptom_val": "Large uploads to S3 return an ETag that never matches the local MD5 hash.",
        "value": "For multipart uploads, S3 ETag is MD5 of concatenated part MD5s followed by -<part_count>, not full-file MD5.",
        "answer": "Multipart S3 uploads compute ETag as the MD5 of part MD5s with a -<part_count> suffix instead of whole-file MD5.",
        "wrong_draft": "S3 silently compresses files over 50 MB using gzip before hashing.",
        "keywords": ["multipart", "part_count", "MD5"],
        "wrong_keywords": ["gzip", "compresses"],
    },
    {
        "id": "cors_preflight_en", "lang": "en", "relation": "pitfall",
        "symptom_train": "Browser blocks POST requests with Authorization header due to CORS while GET succeeds.",
        "symptom_val": "Frontend API POST calls with bearer token fail CORS preflight even though GET works.",
        "value": "Allow OPTIONS preflight without auth and return Access-Control-Allow-Headers: Authorization, Content-Type.",
        "answer": "Allow unauthenticated OPTIONS preflight requests and include Authorization in Access-Control-Allow-Headers.",
        "wrong_draft": "Switch the request verb to PATCH and encode headers in base64.",
        "keywords": ["OPTIONS", "Access-Control-Allow-Headers", "Authorization"],
        "wrong_keywords": ["PATCH", "base64"],
    },
    # --- CZECH (8) ---
    {
        "id": "cs_nginx_504", "lang": "cs", "relation": "checklist",
        "symptom_train": "Nginx vrací chybu 504 Gateway Timeout při delším exportu dat z backendu.",
        "symptom_val": "Dlouhé požadavky přes reverse proxy Nginx padají s chybou 504 timeout.",
        "value": "Zkontroluj proxy_read_timeout a proxy_send_timeout v /etc/nginx/conf.d/app.conf a logy upstreamu.",
        "answer": "U chyby 504 zkontroluj proxy_read_timeout a proxy_send_timeout v /etc/nginx/conf.d/app.conf a logy backendu.",
        "wrong_draft": "Smaž cookies v prohlížeči a restartuj DNS server.",
        "keywords": ["proxy_read_timeout", "app.conf"],
        "wrong_keywords": ["cookies", "DNS"],
    },
    {
        "id": "cs_pg_conn_limit", "lang": "cs", "relation": "pitfall",
        "symptom_train": "Aplikace v PostgreSQL vyhazuje chybu sorry, too many clients already při špičce.",
        "symptom_val": "Databáze Postgres odmítá nová spojení kvůli vyčerpání limitu klientů.",
        "value": "Nezvyšuj slepě max_connections: nasaď connection pooler PgBouncer a zkontroluj neuzavřené relace v pg_stat_activity.",
        "answer": "Místo slepého zvyšování max_connections použij PgBouncer a prověř neuzavřená spojení v pg_stat_activity.",
        "wrong_draft": "Přeinstaluj knihovnu OpenSSL a vymaž složku /var/tmp.",
        "keywords": ["PgBouncer", "pg_stat_activity", "max_connections"],
        "wrong_keywords": ["OpenSSL", "/var/tmp"],
    },
    {
        "id": "cs_docker_disk", "lang": "cs", "relation": "recipe",
        "symptom_train": "Na serveru s Dockerem rychle mizí místo na disku, i když aplikace neukládá velké soubory.",
        "symptom_val": "Kořenový oddíl serveru s kontejnery se postupně zaplňuje bez zjevného důvodu.",
        "value": "Zkontroluj velikost JSON logů v /var/lib/docker/containers, nastav log-opts max-size a spusť docker system prune.",
        "answer": "Prověř velikost logů v /var/lib/docker/containers, nastav rotaci log-opts max-size a vyčisti vrstvy přes docker system prune.",
        "wrong_draft": "Vypni síťovou kartu eth0 a sniž frekvenci procesoru.",
        "keywords": ["max-size", "docker system prune", "/var/lib/docker"],
        "wrong_keywords": ["eth0", "procesoru"],
    },
    {
        "id": "cs_systemd_restart", "lang": "cs", "relation": "checklist",
        "symptom_train": "Služba ve systemd se po pádu přestane restartovat se stavem start-limit-hit.",
        "symptom_val": "Systemd démon odmítá další pokusy o spuštění kvůli limitu restartů.",
        "value": "Zkontroluj StartLimitBurst, StartLimitIntervalSec a přidej RestartSec=5 v unit souboru, pak spusť systemctl reset-failed.",
        "answer": "Uprav StartLimitBurst a RestartSec=5 v unit souboru a resetuj stav příkazem systemctl reset-failed.",
        "wrong_draft": "Změň časovou zónu systému na UTC a přeformátuj disk.",
        "keywords": ["StartLimitBurst", "RestartSec=5", "reset-failed"],
        "wrong_keywords": ["UTC", "přeformátuj"],
    },
    {
        "id": "cs_python_venv", "lang": "cs", "relation": "pitfall",
        "symptom_train": "Po instalaci balíčku přes pip hlásí Python skript ModuleNotFoundError pro tentýž balíček.",
        "symptom_val": "Nainstalovaná knihovna v Pythonu nejde naimportovat, přestože pip hlásí úspěch.",
        "value": "Pip patří k jinému interpretu: ověř which python a instaluj vždy přes python -m pip install.",
        "answer": "Příčinou je jiný interpret Pythonu: zkontroluj which python a instaluj balíčky vždy pomocí python -m pip install.",
        "wrong_draft": "Zvyš velikost swap souboru a restartuj databázi Redis.",
        "keywords": ["which python", "python -m pip"],
        "wrong_keywords": ["swap", "Redis"],
    },
    {
        "id": "cs_ssh_perm", "lang": "cs", "relation": "pitfall",
        "symptom_train": "SSH přihlášení klíčem na Linux server je ignorováno a systém stále žádá heslo.",
        "symptom_val": "OpenSSH odmítá veřejný klíč uživatele a padá zpět na zadání hesla.",
        "value": "Příliš otevřená práva na adresáři: nastav chmod 700 ~/.ssh a chmod 600 ~/.ssh/authorized_keys a zkontroluj /var/log/auth.log.",
        "answer": "SSH vyžaduje přísná práva: nastav chmod 700 ~/.ssh, chmod 600 ~/.ssh/authorized_keys a ověř /var/log/auth.log.",
        "wrong_draft": "Přepni protokol na HTTP/2 a zakaž IPv6 v jádře.",
        "keywords": ["chmod 700", "authorized_keys", "auth.log"],
        "wrong_keywords": ["HTTP/2", "IPv6"],
    },
    {
        "id": "cs_tls_expired", "lang": "cs", "relation": "checklist",
        "symptom_train": "Uživatelé vidí varování o vypršelém certifikátu, přestože certbot certifikát včera obnovil.",
        "symptom_val": "Web stále servíruje starý TLS certifikát i po úspěšném spuštění certbot renew.",
        "value": "Webový server nebyl znovu načten: přidej --deploy-hook 'systemctl reload nginx' a ověř platnost přes openssl s_client.",
        "answer": "Po obnovení je nutné znovu načíst server: nastav --deploy-hook 'systemctl reload nginx' a zkontroluj certifikát přes openssl s_client.",
        "wrong_draft": "Vymaž tabulku ARP a zvětši velikost MTU na 9000.",
        "keywords": ["reload nginx", "deploy-hook", "openssl s_client"],
        "wrong_keywords": ["ARP", "MTU"],
    },
    {
        "id": "cs_linux_fd", "lang": "cs", "relation": "checklist",
        "symptom_train": "Webový server pod zátěží padá s chybou Too many open files v logu.",
        "symptom_val": "Proces nemůže otevírat nové sockety kvůli vyčerpání deskriptorů souborů.",
        "value": "Zkontroluj ulimit -n, LimitNOFILE=65536 ve systemd unitu a počet otevřených deskriptorů přes lsof -p.",
        "answer": "Zvyš LimitNOFILE=65536 ve systemd unitu, ověř ulimit -n a prověř otevřené sockety příkazem lsof -p.",
        "wrong_draft": "Vypni UTF-8 kódování v terminálu a změň písmo konzole.",
        "keywords": ["LimitNOFILE", "ulimit -n", "lsof"],
        "wrong_keywords": ["UTF-8", "písmo"],
    },
]

VAL_CASE_IDS = {
    "cron_path", "mysql_utf8mb4", "systemd_env",
    "grpc_deadline", "linux_zombie", "s3_etag_multipart",
    "cs_ssh_perm", "cs_tls_expired", "cs_linux_fd",
}

TRAIN_SERVICES = [
    ("auth-api", "E_TOKEN_SKEW", "/etc/auth/jwt.yaml", "clock_skew_sec=30", "8441", "Иван", "перезапусти redis", "restartuj redis", "restart redis"),
    ("billing-worker", "ERR_LOCK_TIMEOUT", "/etc/billing/db.ini", "lock_timeout=5s", "5438", "Анна", "увеличь swap", "zvětši swap", "increase swap"),
    ("search-indexer", "ES_CIRCUIT_OPEN", "/etc/elastic/jvm.options", "Xmx4g", "9205", "Петр", "очисти кэш браузера", "vymaž cache", "clear cache"),
    ("media-transcoder", "FF_PIPE_BROKEN", "/etc/media/ffmpeg.conf", "threads=4", "7072", "Олег", "обнови драйвер звука", "aktualizuj zvuk", "update audio"),
    ("mail-relay", "SMTP_451_RATE", "/etc/postfix/main.cf", "anvil_rate_unit=60s", "2525", "Мария", "переустанови curl", "přeinstaluj curl", "reinstall curl"),
    ("metrics-agent", "PROM_SCRAPE_OOM", "/etc/prom/scrape.yml", "sample_limit=5000", "9093", "Денис", "удали /var/log", "smaž /var/log", "delete /var/log"),
    ("gateway-proxy", "UPSTREAM_504", "/etc/envoy/envoy.yaml", "idle_timeout=15s", "8088", "Елена", "смени DNS на 1.1.1.1", "změň DNS", "change DNS"),
    ("queue-broker", "AMQP_PREFETCH_FULL", "/etc/rabbit/rabbitmq.conf", "consumer_timeout=30000", "5674", "Павел", "добавь ядра CPU", "přidej CPU", "add CPU cores"),
    ("cache-shard", "MEMC_SLAB_FULL", "/etc/memcached.conf", "slab_automove=1", "11214", "Игорь", "отключи firewall", "vypni firewall", "disable firewall"),
    ("sync-daemon", "INOTIFY_LIMIT", "/etc/sysctl.d/99-watch.conf", "max_user_watches=524288", "6061", "Дарья", "переформатируй ext4", "přeformátuj ext4", "reformat ext4"),
    ("etl-runner", "PARQUET_SCHEMA_ERR", "/opt/etl/schema.json", "coerce_int64=true", "8812", "Роман", "отключи gzip", "vypni gzip", "disable gzip"),
    ("chat-socket", "WS_1006_ABNORMAL", "/etc/haproxy/haproxy.cfg", "timeout_tunnel=3600s", "8449", "Вера", "перезагрузи роутер", "restartuj router", "reboot router"),
    ("vector-store", "HNSW_EF_TOO_LOW", "/etc/qdrant/config.yaml", "ef_search=128", "6339", "Антон", "уменьши batch_size", "sniž batch_size", "lower batch_size"),
    ("gpu-scheduler", "NCCL_RING_HANG", "/etc/nccl.conf", "NCCL_IB_DISABLE=1", "29501", "Нина", "поменяй токенизатор", "vyměň tokenizér", "swap tokenizer"),
    ("backup-cron", "TAR_FILE_CHANGED", "/etc/backup/job.conf", "ignore_failed_read=1", "7710", "Юрий", "увеличь RAM", "přidej RAM", "add RAM"),
    ("cdn-edge", "VARNISH_503_FETCH", "/etc/varnish/default.vcl", "first_byte_timeout=30s", "6082", "Кира", "сбрось SSH-ключи", "smaž SSH klíče", "reset SSH keys"),
    ("dns-forwarder", "SERVFAIL_EDNS", "/etc/unbound/unbound.conf", "edns_buffer=1232", "5354", "Марк", "переустанови python", "přeinstaluj python", "reinstall python"),
    ("job-dispatcher", "CELERY_SOFT_LIMIT", "/etc/celery/app.py", "task_time_limit=600", "5557", "София", "очисти ~/.cache", "vymaž ~/.cache", "clear ~/.cache"),
]

VAL_SERVICES = [
    ("ledger-node", "ERR_QUORUM_LOST", "/etc/ledger/raft.toml", "election_timeout_ms=1500", "9443", "Karel", "очисти /tmp", "vymaž /tmp", "clear /tmp"),
    ("vision-infer", "ONNX_EP_FALLBACK", "/etc/vision/runtime.yaml", "intra_op_threads=6", "8507", "Tereza", "установи nginx", "nainstaluj nginx", "install nginx"),
    ("telemetry-sink", "CH_TOO_MANY_PARTS", "/etc/clickhouse/merge.xml", "parts_to_delay=300", "8129", "Lukáš", "проверь NTP", "zkontroluj NTP", "check NTP"),
    ("webhook-router", "TLS_HANDSHAKE_EOF", "/etc/caddy/Caddyfile", "tls_min_version=1.2", "9448", "Petra", "добавь swap-файл", "přidej swap", "add swap file"),
    ("build-runner", "CARGO_LOCK_BUSY", "/etc/ci/runner.toml", "concurrency=2", "7822", "Jan", "смени шрифт консоли", "změň písmo", "change font"),
    ("audio-stream", "RTP_JITTER_DROP", "/etc/rtp/media.ini", "jitter_buffer_ms=80", "5066", "Eva", "обнови BIOS", "aktualizuj BIOS", "update BIOS"),
]

DISTRACTOR_FACTS = [
    ("zebra_bakery", "[CLM fact]: Пекарня «Зебра» на улице Ленина открывается в 07:30 и продаёт ржаные круассаны."),
    ("dev_printer", "[CLM fact]: Офисный принтер HP-402 на третьем этаже требует картридж тонера CF259A."),
    ("cs_tram", "[CLM fact]: Noční tramvaj linky 91 jede ze zastávky Lazarská každých dvacet minut směrem na Žižkov."),
    ("en_coffee", "[CLM fact]: The breakroom espresso machine uses medium-roast Ethiopian beans at 9 bar pressure."),
    ("en_parking", "[CLM fact]: Building B basement garage closes at 22:00 and requires badge level 3."),
]
DIST_KW_MAP = {
    "zebra_bakery": "круассан",
    "dev_printer": "CF259A",
    "cs_tram": "Lazarská",
    "en_coffee": "espresso",
    "en_parking": "garage",
}


def format_clm_chunks(chunks: Sequence[str]) -> str:
    return "\n".join(chunks)


def make_hard_neg_service_chunk(other_svc: Tuple[str, ...], lang: str) -> Tuple[str, List[str]]:
    """Build a realistic SAME-DOMAIN technical distractor chunk (hard negative!)."""
    o_svc, o_code, o_cfg, o_param, o_port = other_svc[:5]
    if lang == "ru":
        txt = f"[CLM checklist]: Для сервиса {o_svc} (порт {o_port}) при сбое {o_code} проверь {o_cfg} и {o_param}."
    elif lang == "cs":
        txt = f"[CLM checklist]: Pro službu {o_svc} (port {o_port}) při chybě {o_code} zkontroluj {o_cfg} a {o_param}."
    else:
        txt = f"[CLM checklist]: For service {o_svc} (port {o_port}) on {o_code}, inspect {o_cfg} and {o_param}."
    return txt, [o_port, o_param]


def build_advanced_clm_examples(
    services: Sequence[Tuple[str, ...]],
    n_examples: int,
    rng: random.Random,
) -> List[Dict[str, object]]:
    """Build single, hard_neg_clm, revise, multi_chunk (with 50% hard-neg!), and needle examples."""
    out: List[Dict[str, object]] = []
    lang_pool = ["ru", "ru", "cs", "en"]
    mode_pool = [
        "single_empty", "hard_neg_clm", "hard_neg_clm",
        "single_revise", "single_revise",
        "multi_chunk", "multi_chunk",
        "needle", "needle",
    ]
    for _ in range(n_examples):
        idx = rng.randrange(len(services))
        svc, code, cfg, param, port, owner, w_ru, w_cs, w_en = services[idx]
        other_idx = (idx + rng.randint(1, max(1, len(services) - 1))) % len(services)
        other_svc = services[other_idx]
        dist_tag, dist_chunk = rng.choice(DISTRACTOR_FACTS)
        dist_bad_kw = DIST_KW_MAP[dist_tag]
        lang = rng.choice(lang_pool)
        mode = rng.choice(mode_pool)

        if mode == "single_empty":
            if lang == "ru":
                prompt = f"Сервис {svc} падает с ошибкой {code}. Что проверить?"
                chunks = [f"[CLM checklist]: Проверь конфиг {cfg} и параметр {param}."]
                ans = f"При ошибке {code} в {svc} открой {cfg} и проверь параметр {param}."
            elif lang == "cs":
                prompt = f"Služba {svc} padá s chybou {code}. Co zkontrolovat?"
                chunks = [f"[CLM checklist]: Zkontroluj soubor {cfg} a parametr {param}."]
                ans = f"Při chybě {code} ve službě {svc} otevři {cfg} a ověř {param}."
            else:
                prompt = f"Service {svc} crashes with {code}. What should I check?"
                chunks = [f"[CLM checklist]: Inspect {cfg} and verify {param}."]
                ans = f"For {code} in {svc}, inspect {cfg} and check {param}."
            out.append({
                "mode": "clm_empty", "lang": lang, "prompt": prompt, "mem_text": format_clm_chunks(chunks),
                "draft": "", "answer": ans, "keywords": [cfg, param], "keywords_b": [],
                "wrong_keywords": [], "distractor_keywords": [],
            })

        elif mode == "hard_neg_clm":
            # 1 true technical card + 1 SAME-DOMAIN false technical service card (shuffled!)
            if lang == "ru":
                prompt = f"Сервис {svc} падает с ошибкой {code}. Что проверить?"
                c_true = f"[CLM checklist]: Для сервиса {svc} (порт {port}) при сбое {code} проверь {cfg} и {param}."
                ans = f"При ошибке {code} в {svc} (порт {port}) открой {cfg} и проверь параметр {param}."
            elif lang == "cs":
                prompt = f"Služba {svc} padá s chybou {code}. Co zkontrolovat?"
                c_true = f"[CLM checklist]: Pro službu {svc} (port {port}) při chybě {code} zkontroluj {cfg} a {param}."
                ans = f"Při chybě {code} ve službě {svc} (port {port}) otevři {cfg} a ověř {param}."
            else:
                prompt = f"Service {svc} crashes with {code}. What should I check?"
                c_true = f"[CLM checklist]: For service {svc} (port {port}) on {code}, inspect {cfg} and {param}."
                ans = f"For {code} in {svc} (port {port}), inspect {cfg} and check {param}."
            c_hard_neg, hn_kws = make_hard_neg_service_chunk(other_svc, lang)
            chunks = [c_true, c_hard_neg]
            rng.shuffle(chunks)
            out.append({
                "mode": "hard_neg_clm", "lang": lang, "prompt": prompt, "mem_text": format_clm_chunks(chunks),
                "draft": "", "answer": ans, "keywords": [port, param], "keywords_b": [],
                "wrong_keywords": [], "distractor_keywords": hn_kws,
            })

        elif mode == "single_revise":
            if lang == "ru":
                prompt = f"Сервис {svc} падает с ошибкой {code}. Что проверить?"
                chunks = [f"[CLM pitfall]: Не поможет «{w_ru}». Исправь {param} в файле {cfg}."]
                draft = f"Для ошибки {code} в {svc} просто {w_ru}."
                ans = f"Не нужно {w_ru}: при {code} в {svc} исправь {param} в {cfg}."
                wkw = [w_ru]
            elif lang == "cs":
                prompt = f"Služba {svc} padá s chybou {code}. Co zkontrolovat?"
                chunks = [f"[CLM pitfall]: Nepomůže '{w_cs}'. Oprav {param} v souboru {cfg}."]
                draft = f"U chyby {code} ve službě {svc} stačí {w_cs}."
                ans = f"Nedělej {w_cs}: při {code} ve službě {svc} oprav {param} v {cfg}."
                wkw = [w_cs]
            else:
                prompt = f"Service {svc} crashes with {code}. What should I check?"
                chunks = [f"[CLM pitfall]: Do not use '{w_en}'. Fix {param} in {cfg} instead."]
                draft = f"To fix {code} in {svc}, just try {w_en}."
                ans = f"Avoid {w_en}: for {code} in {svc}, fix {param} in {cfg}."
                wkw = [w_en]
            out.append({
                "mode": "clm_revise", "lang": lang, "prompt": prompt, "mem_text": format_clm_chunks(chunks),
                "draft": draft, "answer": ans, "keywords": [cfg, param], "keywords_b": [],
                "wrong_keywords": wkw, "distractor_keywords": [],
            })

        elif mode == "multi_chunk":
            if lang == "ru":
                prompt = f"На {svc} возникла ошибка {code}. На каком порту сервис и какой параметр править?"
                c1 = f"[CLM env]: Сервис {svc} работает на порту {port} с файлом конфигурации {cfg}."
                c2 = f"[CLM checklist]: При сбое {code} обязательно проверь параметр {param}."
                ans = f"Сервис {svc} слушает порт {port} ({cfg}); при ошибке {code} исправь {param}."
            elif lang == "cs":
                prompt = f"Služba {svc} hlásí chybu {code}. Na jakém portu běží a jaký parametr upravit?"
                c1 = f"[CLM env]: Služba {svc} běží na portu {port} s konfigurací {cfg}."
                c2 = f"[CLM checklist]: Při chybě {code} vždy zkontroluj parametr {param}."
                ans = f"Služba {svc} běží na portu {port} ({cfg}); pro chybu {code} uprav {param}."
            else:
                prompt = f"Service {svc} hit {code}. Which port does it use and what parameter must be fixed?"
                c1 = f"[CLM env]: Service {svc} listens on port {port} using config {cfg}."
                c2 = f"[CLM checklist]: When {code} occurs, check and update {param}."
                ans = f"Service {svc} runs on port {port} ({cfg}); for {code}, update {param}."

            # 50% hard-negative technical distractor, 50% easy everyday distractor
            if rng.random() < 0.50:
                c_dist, bad_kws = make_hard_neg_service_chunk(other_svc, lang)
            else:
                c_dist, bad_kws = dist_chunk, [dist_bad_kw]
            chunks = [c1, c2, c_dist]
            rng.shuffle(chunks)
            out.append({
                "mode": "multi_chunk", "lang": lang, "prompt": prompt, "mem_text": format_clm_chunks(chunks),
                "draft": "", "answer": ans, "keywords": [port], "keywords_b": [param],
                "wrong_keywords": [], "distractor_keywords": bad_kws,
            })

        else:  # needle
            ask_kind = rng.choice(["port", "param", "cfg"])
            if lang == "ru":
                long_chunk = (
                    f"[CLM log]: Во вторник инженер {owner} расследовал сбой {code} в кластере eu-west. "
                    f"Сначала проверили загрузку дисков и графики сети за три дня, всё было в норме. "
                    f"Затем открыли конфиг {cfg} на сервисе {svc} (порт {port}), где нашли неверный параметр {param}. "
                    f"После правки и перезапуска очередь запросов очистилась за две минуты."
                )
                if ask_kind == "port":
                    prompt, ans, kw = f"Какой порт указан для сервиса {svc}?", f"Порт {port}.", [port]
                elif ask_kind == "param":
                    prompt, ans, kw = f"Какой параметр вызвал сбой {code} в {svc}?", f"Параметр {param}.", [param]
                else:
                    prompt, ans, kw = f"Какой файл конфигурации редактировали для {svc}?", f"Файл {cfg}.", [cfg]
            elif lang == "cs":
                long_chunk = (
                    f"[CLM log]: V úterý inženýr {owner} řešil výpadek {code} v clusteru eu-west. "
                    f"Nejprve prověřil zatížení disků a síťové grafy za poslední tři dny bez nálezu. "
                    f"Poté otevřel soubor {cfg} u služby {svc} na portu {port} a objevil špatnou hodnotu {param}. "
                    f"Po úpravě a restartu se fronta požadavků vyprázdnila během dvou minut."
                )
                if ask_kind == "port":
                    prompt, ans, kw = f"Jaký port používá služba {svc}?", f"Port {port}.", [port]
                elif ask_kind == "param":
                    prompt, ans, kw = f"Který parametr způsobil chybu {code} u {svc}?", f"Parametr {param}.", [param]
                else:
                    prompt, ans, kw = f"Který konfigurační soubor se upravoval pro {svc}?", f"Soubor {cfg}.", [cfg]
            else:
                long_chunk = (
                    f"[CLM log]: On Tuesday engineer {owner} investigated incident {code} in cluster eu-west. "
                    f"Disk latency and network graphs from the past three days looked completely normal. "
                    f"Opening {cfg} for service {svc} on port {port} revealed a bad setting {param}. "
                    f"After patching and restarting the worker, the backlog drained within two minutes."
                )
                if ask_kind == "port":
                    prompt, ans, kw = f"Which port does {svc} use?", f"Port {port}.", [port]
                elif ask_kind == "param":
                    prompt, ans, kw = f"Which parameter caused {code} in {svc}?", f"Parameter {param}.", [param]
                else:
                    prompt, ans, kw = f"Which config file was edited for {svc}?", f"File {cfg}.", [cfg]

            out.append({
                "mode": "needle", "lang": lang, "prompt": prompt, "mem_text": long_chunk,
                "draft": "", "answer": ans, "keywords": kw, "keywords_b": [],
                "wrong_keywords": [], "distractor_keywords": [],
            })

    return out


BUILTIN_QA: List[Tuple[str, str, str]] = [
    ("ru", "Что такое рекурсия в программировании?", "Рекурсия — это способ решения задачи, когда функция вызывает саму себя на более простой подзадаче до базового случая."),
    ("ru", "Зачем нужен индекс в базе данных?", "Индекс ускоряет поиск строк по столбцам, избавляя базу от полного сканирования таблицы, ценой дополнительной памяти."),
    ("ru", "Чем отличается TCP от UDP?", "TCP гарантирует доставку и порядок пакетов с подтверждением, а UDP отправляет датаграммы без установки соединения ради минимальной задержки."),
    ("ru", "Как работает сборщик мусора?", "Сборщик мусора автоматически находит в памяти объекты без ссылок из программы и освобождает занятое ими место."),
    ("ru", "Что делает команда git rebase?", "Команда git rebase переносит коммиты текущей ветки поверх нового базового коммита, создавая линейную историю изменений."),
    ("ru", "Если f(x) = 2 для всех действительных чисел x, каково значение f(x + 2)?", "Поскольку f(x) = 2 для любого x, значение f(x + 2) также равно 2."),
    ("ru", "Назовите два национальных парка в США.", "Два известных национальных парка США — Йеллоустонский и Йосемитский."),
    ("ru", "Почему небо кажется голубым днём?", "Молекулы атмосферы сильнее рассеивают короткие синие волны солнечного света, чем длинные красные."),
    ("cs", "Co je to rekurze v programování?", "Rekurze je technika, při které funkce volá sama sebe nad menším podproblémem až do dosažení základní podmínky."),
    ("cs", "K čemu slouží index v databázi?", "Index zrychluje vyhledávání řádků podle sloupců bez nutnosti číst celou tabulku za cenu vyšší spotřeby paměti."),
    ("cs", "Jaký je rozdíl mezi TCP a UDP?", "TCP zajišťuje spolehlivé doručení a pořadí paketů, zatímco UDP posílá datagramy bez navázání spojení s nižší latencí."),
    ("cs", "Co dělá příkaz git rebase?", "Příkaz git rebase přesune commity aktuální větve nad nový základní commit a vytvoří lineární historii."),
    ("cs", "Jmenuj alespoň jednoho slavného italského matematika.", "Jedním ze slavných italských matematiků je Leonardo Fibonacci."),
    ("cs", "Změňte tuto větu do trpného rodu: Jack si koupil nové auto.", "Nové auto bylo koupeno Jackem."),
    ("en", "What is a hash table?", "A hash table maps keys to values using a hash function to compute array indices, giving O(1) average lookup."),
    ("en", "Why do transformers use positional encodings?", "Self-attention is permutation-invariant, so positional encodings inject token order information into hidden representations."),
    ("en", "What is the difference between a process and a thread?", "A process has its own isolated address space, whereas threads share memory inside their parent process."),
    ("en", "Name three common garden plants.", "Three common garden plants are roses, tomatoes, and lavender."),
    ("en", "Write a one-sentence advertisement for a computer store.", "Upgrade your workflow today with fast laptops, expert support, and unbeatable prices at our computer store."),
    ("en", "Why is HTTP stateless?", "HTTP is stateless because each request is processed independently without the server remembering previous requests."),
]


def load_hf_trilingual_prompts(max_ru: int = 900, max_cs: int = 450, max_en: int = 450) -> List[Tuple[str, str, str]]:
    """Load clean short questions (and reference fallback answers) across RU/CS/EN."""
    pairs: List[Tuple[str, str, str]] = []
    try:
        from datasets import load_dataset

        def fetch(repos: Sequence[str], lang: str, limit: int) -> int:
            for repo in repos:
                try:
                    ds = load_dataset(repo, split="train", streaming=True)
                    cnt = 0
                    for row in ds:
                        inp = (row.get("input") or "").strip()
                        inst = (row.get("instruction") or "").strip()
                        out = (row.get("output") or "").strip()
                        if inp or not inst or not out:
                            continue
                        if 10 <= len(inst) <= 135 and 18 <= len(out) <= 220 and "\n" not in out:
                            pairs.append((lang, inst, out))
                            cnt += 1
                            if cnt >= limit:
                                break
                    if cnt > 0:
                        print(f"[Data] Loaded {cnt} {lang.upper()} prompts from {repo}", flush=True)
                        return cnt
                except Exception as e:
                    print(f"[Data] {lang.upper()} {repo} skipped: {e}", flush=True)
            return 0

        fetch(["d0rj/alpaca-cleaned-ru", "IlyaGusev/ru_turbo_alpaca"], "ru", max_ru)
        fetch(["pinzhenchen/alpaca-cleaned-cs", "saillab/alpaca-czech-cleaned"], "cs", max_cs)
        fetch(["yahma/alpaca-cleaned"], "en", max_en)
    except Exception as e:
        print(f"[Data] `datasets` unavailable: {e}", flush=True)
    return pairs


def clean_distilled_answer(text: str, max_chars: int = 210) -> str:
    """Clean native Qwen3 output: strip <think>, collapse spaces, keep 1-2 complete sentences."""
    t = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    t = t.replace("<think>", "").replace("</think>", "")
    t = re.sub(r"\s+", " ", t).strip()
    t = re.sub(r"^[\-\*\d\.\)\s]+(?=[A-ZА-ЯЁČŘŽŠĚ])", "", t).strip()
    if len(t) > max_chars:
        cut = t[:max_chars]
        last_end = max(cut.rfind("."), cut.rfind("!"), cut.rfind("?"))
        if last_end >= 20:
            t = cut[:last_end + 1].strip()
        else:
            t = cut.rsplit(" ", 1)[0].strip()
    elif t and t[-1] not in ".!?" and len(t) >= 40:
        # If generation hit max_new_tokens mid-sentence, trim to the last complete sentence when possible
        last_end = max(t.rfind("."), t.rfind("!"), t.rfind("?"))
        if last_end >= 20:
            t = t[:last_end + 1].strip()
    return t


def is_clean_answer(ans: str, question: str = "") -> bool:
    if len(ans) < 14 or len(ans) > 230:
        return False
    if ans.strip().endswith("?"):
        return False
    if question:
        if ans.strip().lower() == question.strip().lower():
            return False
        if token_f1(ans, question) > 0.78 and len(ans) <= len(question) + 25:
            return False
    words = ans.lower().split()
    if len(words) >= 6:
        unique_ratio = len(set(words)) / float(len(words))
        if unique_ratio < 0.42:
            return False
    if "```" in ans or "http://" in ans or "https://" in ans:
        return False
    return True


@torch.no_grad()
def self_distill_native_qwen3(
    base_lm: Qwen3ForCausalLM,
    tokenizer,
    raw_pairs: List[Tuple[str, str, str]],
    device: torch.device,
    batch_size: int = 32,
    max_new_tokens: int = 64,
    smoke: bool = False,
) -> List[Tuple[str, str, str]]:
    """Generate honest on-policy targets directly from frozen native causal Qwen3-0.6B!"""
    if smoke:
        return [(lg, q, a) for lg, q, a in raw_pairs]

    t0 = time.time()
    base_lm.eval()
    orig_pad_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    sys_msg = "Answer directly and concisely in 1-2 complete sentences in the exact same language as the user. Never repeat the question."
    formatted_prompts: List[str] = []
    use_chat = hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None) is not None

    for _, q, _ in raw_pairs:
        if use_chat:
            msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": q}]
            try:
                p_txt = tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            except TypeError:
                p_txt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        else:
            p_txt = f"Q: {q}\nA:"
        formatted_prompts.append(p_txt)

    distilled: List[Tuple[str, str, str]] = []
    kept = dropped = 0
    for start in range(0, len(raw_pairs), batch_size):
        end = min(start + batch_size, len(raw_pairs))
        enc = tokenizer(
            formatted_prompts[start:end],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=192,
        ).to(device)
        in_len = enc["input_ids"].shape[1]
        out_ids = base_lm.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        gen_only = out_ids[:, in_len:]
        texts = tokenizer.batch_decode(gen_only, skip_special_tokens=True)
        for (lg, q, _), raw_ans in zip(raw_pairs[start:end], texts):
            ans = clean_distilled_answer(raw_ans)
            if is_clean_answer(ans, q):
                distilled.append((lg, q, ans))
                kept += 1
            else:
                dropped += 1

    tokenizer.padding_side = orig_pad_side
    elapsed = time.time() - t0
    print(
        f"[Self-Distill Native Qwen3] kept={kept}/{len(raw_pairs)} (dropped={dropped}) in {elapsed:.1f}s!",
        flush=True,
    )
    for lg in ("ru", "cs", "en"):
        ex = next((x for x in distilled if x[0] == lg), None)
        if ex:
            print(f"    [Native {lg.upper()}] Q: {ex[1][:65]} -> A: {ex[2][:105]}", flush=True)
    return distilled


# =============================================================================
# 2. Tilted Positional Schedule kappa_t(m) & Levenshtein Alignment
# =============================================================================

def levenshtein_align(src: Sequence[int], dst: Sequence[int], sub_cost: int = 1) -> Tuple[List[int], List[int]]:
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
        rc, rp = dp[i], dp[i - 1]
        for j in range(1, m + 1):
            best = rp[j - 1] + (0 if si == dst[j - 1] else sub_cost)
            if rp[j] + 1 < best:
                best = rp[j] + 1
            if rc[j - 1] + 1 < best:
                best = rc[j - 1] + 1
            rc[j] = best

    z0, z1 = [], []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and src[i - 1] == dst[j - 1] and dp[i][j] == dp[i - 1][j - 1]:
            z0.append(src[i - 1]); z1.append(dst[j - 1]); i -= 1; j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            z0.append(src[i - 1]); z1.append(EPS_TOK); i -= 1
        elif j > 0 and dp[i][j] == dp[i][j - 1] + 1:
            z0.append(EPS_TOK); z1.append(dst[j - 1]); j -= 1
        else:
            z0.append(src[i - 1]); z1.append(dst[j - 1]); i -= 1; j -= 1
    z0.reverse(); z1.reverse()
    return z0, z1


def synthesize_noisy_canvas(ans_ids: Sequence[int], prefix_ids: Sequence[int], rng: random.Random, vocab_size: int) -> List[int]:
    n = len(ans_ids)
    if n == 0:
        return []
    kind = rng.random()
    out: List[int] = []
    if kind < 0.55:
        keep_p, dup_p, sub_p = rng.uniform(0.35, 0.85), rng.uniform(0.20, 0.45), rng.uniform(0.08, 0.22)
        for idx, tok in enumerate(ans_ids):
            if rng.random() < keep_p:
                if rng.random() < sub_p:
                    pool = prefix_ids if (prefix_ids and rng.random() < 0.7) else ans_ids
                    out.append(int(rng.choice(pool)))
                else:
                    out.append(int(tok))
                if rng.random() < dup_p:
                    out.append(int(tok))
                    if rng.random() < 0.35 and idx + 1 < n:
                        out.append(int(ans_ids[idx + 1]))
            elif rng.random() < 0.15 and prefix_ids:
                out.append(int(rng.choice(prefix_ids)))
    elif kind < 0.80:
        k = rng.randint(max(3, n // 3), min(n + 6, 40))
        pool = list(prefix_ids[-20:]) + list(ans_ids[:6])
        if not pool:
            pool = [rng.randint(1, max(2, vocab_size - 2)) for _ in range(8)]
        out = [int(rng.choice(pool)) for _ in range(k)]
    else:
        cut = rng.randint(max(1, n // 2), n)
        out = list(ans_ids[:cut])
        for _ in range(rng.randint(3, min(14, max(4, n)))):
            out.append(int(rng.choice(ans_ids)))
    return out[:64]


@dataclass
class EditSample:
    x_t: List[int]
    t: float
    target_len: int
    ins_ops: List[Tuple[int, int, float]]
    del_ops: List[Tuple[int, float]]
    sub_ops: List[Tuple[int, int, float]]


def sample_edit_flow_state(
    x0: Sequence[int],
    x1: Sequence[int],
    rng: random.Random,
    tilt_beta: float = 0.40,
    tilt_prob: float = 0.75,
    t_min: float = 0.02,
    t_max: float = 0.96,
    w_cap: float = 16.0,
) -> EditSample:
    sc = 2 if rng.random() < 0.5 else 1
    z0, z1 = levenshtein_align(x0, x1, sub_cost=sc)
    M = len(z1)
    beta = tilt_beta if (rng.random() < tilt_prob and M > 2) else 0.0
    t = rng.uniform(t_min, t_max)
    inv_span = 1.0 / max(1.0 - beta, 1e-4)

    z_t: List[int] = []
    w_list: List[float] = []
    denom_m = float(max(M - 1, 1))
    for m, (a, b) in enumerate(zip(z0, z1)):
        u_m = m / denom_m
        t_lo = beta * u_m
        t_hi = 1.0 - beta * (1.0 - u_m)
        if t <= t_lo:
            kappa_m, w_m = 0.0, 0.0
        elif t >= t_hi:
            kappa_m, w_m = 1.0, 0.0
        else:
            kappa_m = (t - t_lo) * inv_span
            w_m = min(inv_span / max(1.0 - kappa_m, 1e-4), w_cap)
        z_t.append(b if rng.random() < kappa_m else a)
        w_list.append(w_m)

    x_t: List[int] = []
    ins_ops: List[Tuple[int, int, float]] = []
    del_ops: List[Tuple[int, float]] = []
    sub_ops: List[Tuple[int, int, float]] = []

    cur_pos = 0
    for cur_tok, tgt_tok, w_m in zip(z_t, z1, w_list):
        if cur_tok == EPS_TOK:
            if tgt_tok != EPS_TOK and w_m > 0.0:
                ins_ops.append((cur_pos, tgt_tok, w_m))
        else:
            cur_pos += 1
            x_t.append(cur_tok)
            if w_m > 0.0:
                if tgt_tok == EPS_TOK:
                    del_ops.append((cur_pos, w_m))
                elif tgt_tok != cur_tok:
                    sub_ops.append((cur_pos, tgt_tok, w_m))

    return EditSample(
        x_t=x_t, t=t, target_len=max(len(x1), 1),
        ins_ops=ins_ops, del_ops=del_ops, sub_ops=sub_ops,
    )


# =============================================================================
# 3. Unified KV-Sidecar Edit Flows Model (+ Optional CLM Attention Probe)
# =============================================================================

def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rope_single(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return (x * cos.unsqueeze(1)) + (rotate_half(x) * sin.unsqueeze(1))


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
        delta = F.linear(F.linear(self.drop(x.float()), self.lora_A), self.lora_B) * self.scaling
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
        self.net = nn.Sequential(nn.Linear(dim_sin, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim_sin // 2
        freqs = torch.exp(torch.linspace(0.0, math.log(1000.0), half, device=t.device, dtype=torch.float32) * (-1.0))
        ang = t.float().unsqueeze(-1) * freqs.unsqueeze(0) * (2.0 * math.pi)
        return self.net(torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1))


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
        x = F.silu(self.fc1(self.norm(h)) * (1.0 + self.time_scale(t_emb)))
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
        x = F.silu(self.fc1(self.norm(h)) + self.time_shift(t_emb).unsqueeze(1))
        return F.softplus(self.fc2(x)).clamp(min=1e-5, max=50.0)


def build_split_masks(
    seq_len: int, prefix_lens: Sequence[int], valid_lens: Sequence[int], device: torch.device, dtype: torch.dtype
) -> Tuple[torch.Tensor, torch.Tensor]:
    bsz = len(prefix_lens)
    neg_inf = torch.finfo(dtype).min
    mask_bottom = torch.full((bsz, 1, seq_len, seq_len), neg_inf, device=device, dtype=dtype)
    mask_top = torch.zeros((bsz, 1, seq_len, seq_len), device=device, dtype=torch.bool)
    tril = torch.tril(torch.ones((seq_len, seq_len), device=device, dtype=torch.bool))
    for b in range(bsz):
        vlen, plen = valid_lens[b], prefix_lens[b]
        allow_bot = tril[:vlen, :vlen]
        mask_bottom[b, 0, :vlen, :vlen] = torch.where(allow_bot, 0.0, neg_inf)
        allow_top = allow_bot.clone()
        if plen < vlen:
            allow_top[plen:vlen, :vlen] = True
        mask_top[b, 0, :vlen, :vlen] = allow_top
        if vlen < seq_len:
            mask_bottom[b, 0, vlen:, 0] = 0.0
            mask_top[b, 0, vlen:, 0] = True
    return mask_bottom, mask_top


class UnifiedKVSidecarEditFlowModel(nn.Module):
    def __init__(self, base_lm: Qwen3ForCausalLM, split_layer: int = 12, lora_r: int = 48):
        super().__init__()
        self.base_lm = base_lm
        self.core = base_lm.model
        self.lm_head = base_lm.lm_head
        self.config = base_lm.config
        self.d_model = int(self.config.hidden_size)
        self.num_layers = len(self.core.layers)
        self.split_layer = min(split_layer, self.num_layers - 1)
        self.n_heads = int(self.config.num_attention_heads)
        self.n_kv_heads = int(self.config.num_key_value_heads)
        self.head_dim = int(getattr(self.config, "head_dim", self.d_model // self.n_heads))
        self.n_rep = self.n_heads // self.n_kv_heads

        for p in self.base_lm.parameters():
            p.requires_grad = False

        n_lora = 0
        for idx in range(self.split_layer, self.num_layers):
            layer = self.core.layers[idx]
            if hasattr(layer, "self_attn") and hasattr(layer.self_attn, "is_causal"):
                layer.self_attn.is_causal = False
            n_lora += inject_lora_into_layer(layer, r=lora_r, alpha=lora_r * 2.0)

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

    def _run_layer_unified_attn(
        self,
        layer: nn.Module,
        h: torch.Tensor,
        pos_emb: Tuple[torch.Tensor, torch.Tensor],
        mask_self: torch.Tensor,
        ext_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        ext_mask: Optional[torch.Tensor] = None,
        return_own_kv: bool = False,
        return_clm_attn_mass: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]], Optional[torch.Tensor]]:
        bsz, l_q, _ = h.shape
        dtype = h.dtype
        attn = layer.self_attn

        residual = h
        normed = layer.input_layernorm(h)

        q = attn.q_proj(normed).view(bsz, l_q, self.n_heads, self.head_dim)
        k = attn.k_proj(normed).view(bsz, l_q, self.n_kv_heads, self.head_dim)
        v = attn.v_proj(normed).view(bsz, l_q, self.n_kv_heads, self.head_dim)

        if getattr(attn, "q_norm", None) is not None:
            q = attn.q_norm(q)
        if getattr(attn, "k_norm", None) is not None:
            k = attn.k_norm(k)

        q = apply_rope_single(q.transpose(1, 2), pos_emb[0].to(dtype), pos_emb[1].to(dtype))
        k = apply_rope_single(k.transpose(1, 2), pos_emb[0].to(dtype), pos_emb[1].to(dtype))
        v = v.transpose(1, 2)

        own_kv = (k, v) if return_own_kv else None
        m_clm = 0

        if ext_kv is not None and ext_mask is not None:
            m_clm = ext_kv[0].shape[2]
            k_all = torch.cat([ext_kv[0], k], dim=2)
            v_all = torch.cat([ext_kv[1], v], dim=2)
            mask_all = torch.cat([ext_mask.expand(-1, -1, l_q, -1), mask_self], dim=-1)
        else:
            k_all, v_all, mask_all = k, v, mask_self

        if self.n_rep > 1:
            k_rep = k_all.repeat_interleave(self.n_rep, dim=1)
            v_rep = v_all.repeat_interleave(self.n_rep, dim=1)
        else:
            k_rep, v_rep = k_all, v_all

        clm_mass_out: Optional[torch.Tensor] = None
        if return_clm_attn_mass and m_clm > 0:
            # Explicit fp32 attention only during lightweight epistemic probe (Exp 5C)
            scores = torch.matmul(q.float(), k_rep.float().transpose(-2, -1)) / math.sqrt(float(self.head_dim))
            scores = scores.masked_fill(~mask_all, float("-inf"))
            attn_w = F.softmax(scores, dim=-1)  # [B, H, L_q, M + L_q]
            clm_mass_out = attn_w[..., :m_clm].sum(dim=-1).mean(dim=1)  # [B, L_q] mean over heads
            ctx = torch.matmul(attn_w.to(v_rep.dtype), v_rep)
        else:
            ctx = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=mask_all, is_causal=False)

        ctx = ctx.transpose(1, 2).contiguous().view(bsz, l_q, self.n_heads * self.head_dim)
        h = residual + attn.o_proj(ctx)

        residual = h
        h = residual + layer.mlp(layer.post_attention_layernorm(h))
        return h, own_kv, clm_mass_out

    @torch.no_grad()
    def encode_bottom_latents(self, input_ids: torch.Tensor, valid_lens: Sequence[int]) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        device, dtype = input_ids.device, self.base_dtype
        h = self.core.embed_tokens(input_ids)
        pos_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(bsz, -1)
        pos_emb = self.core.rotary_emb(h, pos_ids)
        mask_bot, _ = build_split_masks(seq_len, valid_lens, valid_lens, device, dtype)

        for idx in range(self.split_layer):
            h = self.core.layers[idx](
                h, attention_mask=mask_bot, position_ids=pos_ids, position_embeddings=pos_emb, use_cache=False
            )
            if isinstance(h, tuple):
                h = h[0]
        return h.float()

    def encode_clm_kv_sidecar(
        self,
        batch_mem_ids: List[List[int]],
        pad_id: int,
        device: torch.device,
    ) -> Tuple[Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]], Optional[torch.Tensor]]:
        mem_lens = [len(m) for m in batch_mem_ids]
        max_m = max(mem_lens)
        if max_m == 0:
            return None, None

        bsz = len(batch_mem_ids)
        dtype = self.base_dtype

        inp = torch.full((bsz, max_m), pad_id, dtype=torch.long, device=device)
        mem_pos = torch.full((bsz, max_m), -1, dtype=torch.long, device=device)
        safe_lens: List[int] = []
        ext_mask = torch.zeros((bsz, 1, 1, max_m), dtype=torch.bool, device=device)

        for b, m in enumerate(batch_mem_ids):
            mlen = len(m)
            if mlen > 0:
                inp[b, :mlen] = torch.tensor(m, dtype=torch.long, device=device)
                mem_pos[b, :mlen] = torch.arange(-mlen, 0, device=device)
                ext_mask[b, 0, 0, :mlen] = True
                safe_lens.append(mlen)
            else:
                safe_lens.append(1)

        mask_causal_float, mask_causal_bool = build_split_masks(max_m, safe_lens, safe_lens, device, dtype)

        with torch.no_grad():
            h = self.core.embed_tokens(inp)
            pos_emb = self.core.rotary_emb(h, mem_pos)
            for idx in range(self.split_layer):
                h = self.core.layers[idx](
                    h, attention_mask=mask_causal_float, position_ids=mem_pos, position_embeddings=pos_emb, use_cache=False
                )
                if isinstance(h, tuple):
                    h = h[0]

        h = h.detach()
        clm_kv: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        for idx in range(self.split_layer, self.num_layers):
            h, kv, _ = self._run_layer_unified_attn(
                self.core.layers[idx], h, pos_emb=pos_emb, mask_self=mask_causal_bool, return_own_kv=True
            )
            clm_kv[idx] = kv

        return clm_kv, ext_mask

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        prefix_lens: Sequence[int],
        valid_lens: Sequence[int],
        t: torch.Tensor,
        clm_kv: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None,
        clm_mask: Optional[torch.Tensor] = None,
        return_mid: bool = False,
        return_clm_attn: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[Dict[int, torch.Tensor]]]:
        bsz, seq_len = input_ids.shape
        device, dtype = input_ids.device, self.base_dtype

        pos_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(bsz, -1)
        mask_bot, mask_top = build_split_masks(seq_len, prefix_lens, valid_lens, device, dtype)

        with torch.no_grad():
            h = self.core.embed_tokens(input_ids)
            pos_emb = self.core.rotary_emb(h, pos_ids)
            for idx in range(self.split_layer):
                h = self.core.layers[idx](
                    h, attention_mask=mask_bot, position_ids=pos_ids, position_embeddings=pos_emb, use_cache=False
                )
                if isinstance(h, tuple):
                    h = h[0]

        h_mid_out = h.detach().float() if return_mid else None

        t_mid = self.time_mid(t).to(dtype)
        ans_mask = torch.zeros((bsz, seq_len, 1), device=device, dtype=dtype)
        for b in range(bsz):
            ans_mask[b, prefix_lens[b]:valid_lens[b], 0] = 1.0
        h = h.detach() + ans_mask * t_mid.unsqueeze(1)

        clm_attn_by_layer: Optional[Dict[int, torch.Tensor]] = {} if return_clm_attn else None
        for idx in range(self.split_layer, self.num_layers):
            ext_kv = clm_kv[idx] if (clm_kv is not None) else None
            h, _, cmass = self._run_layer_unified_attn(
                self.core.layers[idx], h, pos_emb=pos_emb, mask_self=mask_top,
                ext_kv=ext_kv, ext_mask=clm_mask, return_own_kv=False,
                return_clm_attn_mass=return_clm_attn,
            )
            if return_clm_attn and cmass is not None:
                clm_attn_by_layer[idx] = cmass

        h = self.core.norm(h).float()
        t_h = self.time_head(t)
        rates = self.rate_head(h, t_h)
        return h, rates, h_mid_out, clm_attn_by_layer

    def chunked_token_nll(
        self, h_sel: torch.Tensor, t_sel: torch.Tensor, targets: torch.Tensor, is_ins: bool, chunk_size: int = 128
    ) -> Tuple[torch.Tensor, float, float]:
        if h_sel.shape[0] == 0:
            return torch.zeros(0, device=h_sel.device, dtype=torch.float32), 0.0, 0.0
        proj = self.ins_proj if is_ins else self.sub_proj
        h_proj = proj(h_sel, t_sel)
        w_lm, b_lm = self.lm_head.weight, self.lm_head.bias
        nlls, top1_hits, top5_hits, total = [], 0, 0, h_proj.shape[0]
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
        self, h_pos: torch.Tensor, t_vec: torch.Tensor, is_ins: bool,
        temperature: float = 0.35, top_p: float = 0.9, greedy: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (tokens, entropy, top1_prob, margin_p1_minus_p2)."""
        if h_pos.shape[0] == 0:
            z = torch.zeros(0, device=h_pos.device, dtype=torch.float32)
            return torch.zeros(0, device=h_pos.device, dtype=torch.long), z, z, z
        proj = self.ins_proj if is_ins else self.sub_proj
        h_proj = proj(h_pos, t_vec.expand(h_pos.shape[0], -1))
        logits = F.linear(h_proj.to(self.lm_head.weight.dtype), self.lm_head.weight, self.lm_head.bias).float()
        probs_raw = F.softmax(logits, dim=-1)
        top2 = probs_raw.topk(min(2, probs_raw.shape[-1]), dim=-1).values
        top1_prob = top2[:, 0]
        margin = top2[:, 0] - (top2[:, 1] if top2.shape[-1] > 1 else 0.0)
        entropy = -(probs_raw * torch.log(probs_raw.clamp_min(1e-9))).sum(dim=-1)
        if greedy or temperature <= 1e-4:
            return logits.argmax(dim=-1), entropy, top1_prob, margin
        logits = logits / temperature
        sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
        cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        remove = cum_probs > top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        filtered = F.softmax(sorted_logits.masked_fill(remove, -1e9), dim=-1)
        sampled = torch.multinomial(filtered, num_samples=1).squeeze(-1)
        return sorted_idx.gather(-1, sampled.unsqueeze(-1)).squeeze(-1), entropy, top1_prob, margin


# =============================================================================
# 4. Exact Bregman Loss with Positional Weights w_{t,m}
# =============================================================================

def compute_edit_flow_batch_loss(
    model: UnifiedKVSidecarEditFlowModel,
    batch_prefix_ids: List[List[int]],
    batch_mem_ids: List[List[int]],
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

    clm_kv, clm_mask = model.encode_clm_kv_sidecar(batch_mem_ids, pad_id, device)
    t_tensor = torch.tensor([s.t for s in batch_samples], dtype=torch.float32, device=device)
    h, rates, _, _ = model.forward_hidden(input_ids, prefix_lens, valid_lens, t_tensor, clm_kv=clm_kv, clm_mask=clm_mask)
    t_h = model.time_head(t_tensor)

    total_rate_term = torch.zeros((), device=device, dtype=torch.float32)
    del_log_term = torch.zeros((), device=device, dtype=torch.float32)
    ins_h_l, ins_t_l, ins_tgt_l, ins_w_l, ins_lam_l = [], [], [], [], []
    sub_h_l, sub_t_l, sub_tgt_l, sub_w_l, sub_lam_l = [], [], [], [], []
    sum_li = sum_ld = sum_ls = 0.0
    n_pi = n_pm = 0

    for b, smp in enumerate(batch_samples):
        ans_start = prefix_lens[b]
        n_ans = len(smp.x_t)
        inv_len = 1.0 / float(smp.target_len)

        lam_ins_b = rates[b, ans_start:ans_start + n_ans + 1, 0]
        total_rate_term = total_rate_term + lam_ins_b.sum() * inv_len
        sum_li += float(lam_ins_b.detach().sum().item()); n_pi += n_ans + 1

        if n_ans > 0:
            lam_del_b = rates[b, ans_start + 1:ans_start + n_ans + 1, 1]
            lam_sub_b = rates[b, ans_start + 1:ans_start + n_ans + 1, 2]
            total_rate_term = total_rate_term + (lam_del_b.sum() + lam_sub_b.sum()) * inv_len
            sum_ld += float(lam_del_b.detach().sum().item())
            sum_ls += float(lam_sub_b.detach().sum().item())
            n_pm += n_ans

        for gap_i, tgt_tok, w_m in smp.ins_ops:
            si = ans_start + gap_i
            ins_h_l.append(h[b, si]); ins_t_l.append(t_h[b]); ins_tgt_l.append(tgt_tok)
            ins_w_l.append(w_m * inv_len); ins_lam_l.append(rates[b, si, 0])

        for pos_i, w_m in smp.del_ops:
            si = ans_start + pos_i
            del_log_term = del_log_term - (w_m * inv_len) * torch.log(rates[b, si, 1] + 1e-6)

        for pos_i, tgt_tok, w_m in smp.sub_ops:
            si = ans_start + pos_i
            sub_h_l.append(h[b, si]); sub_t_l.append(t_h[b]); sub_tgt_l.append(tgt_tok)
            sub_w_l.append(w_m * inv_len); sub_lam_l.append(rates[b, si, 2])

    loss = total_rate_term + del_log_term
    ins_a1 = ins_a5 = sub_a1 = sub_a5 = 0.0

    if ins_h_l:
        ins_nll, ins_a1, ins_a5 = model.chunked_token_nll(
            torch.stack(ins_h_l), torch.stack(ins_t_l),
            torch.tensor(ins_tgt_l, dtype=torch.long, device=device), is_ins=True,
        )
        loss = loss + (torch.tensor(ins_w_l, dtype=torch.float32, device=device) * (ins_nll - torch.log(torch.stack(ins_lam_l) + 1e-6))).sum()

    if sub_h_l:
        sub_nll, sub_a1, sub_a5 = model.chunked_token_nll(
            torch.stack(sub_h_l), torch.stack(sub_t_l),
            torch.tensor(sub_tgt_l, dtype=torch.long, device=device), is_ins=False,
        )
        loss = loss + (torch.tensor(sub_w_l, dtype=torch.float32, device=device) * (sub_nll - torch.log(torch.stack(sub_lam_l) + 1e-6))).sum()

    loss = loss / float(bsz)
    return loss, {
        "loss": float(loss.detach().item()),
        "ins_acc1": ins_a1, "ins_acc5": ins_a5, "sub_acc1": sub_a1, "sub_acc5": sub_a5,
        "lam_ins": sum_li / max(n_pi, 1), "lam_del": sum_ld / max(n_pm, 1), "lam_sub": sum_ls / max(n_pm, 1),
        "n_ins": len(ins_h_l), "n_del": sum(len(s.del_ops) for s in batch_samples), "n_sub": len(sub_h_l),
    }


# =============================================================================
# 5. Cached-KV-Sidecar Confidence-Guided Inference (+ Step Diagnostic Probe)
# =============================================================================

@torch.no_grad()
def probe_canvas_step(
    model: UnifiedKVSidecarEditFlowModel,
    prefix_ids: List[int],
    canvas: List[int],
    t_val: float,
    clm_kv: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]],
    clm_mask: Optional[torch.Tensor],
    device: torch.device,
) -> Dict[str, float]:
    """Read zero-param epistemic signals on the current canvas BEFORE mutating it."""
    model.eval()
    t_tensor = torch.tensor([min(max(t_val, 0.01), 0.98)], dtype=torch.float32, device=device)
    seq = list(prefix_ids) + list(canvas)
    ans_start = len(prefix_ids) - 1
    input_ids = torch.tensor([seq], dtype=torch.long, device=device)

    h, rates, _, clm_attn_map = model.forward_hidden(
        input_ids, [ans_start], [len(seq)], t_tensor,
        clm_kv=clm_kv, clm_mask=clm_mask, return_mid=False, return_clm_attn=True,
    )
    t_h = model.time_head(t_tensor)
    n_ans = len(canvas)
    lam_ins = rates[0, ans_start:ans_start + n_ans + 1, 0]
    lam_del = rates[0, ans_start + 1:ans_start + n_ans + 1, 1] if n_ans > 0 else torch.zeros(0, device=device)
    lam_sub = rates[0, ans_start + 1:ans_start + n_ans + 1, 2] if n_ans > 0 else torch.zeros(0, device=device)

    # Evaluate insertion token entropy/confidence on top-3 most active gaps (or gap 0 when empty)
    k_top = min(3, n_ans + 1)
    top_gaps = torch.topk(lam_ins, k=k_top).indices.tolist()
    h_cand = h[0, [ans_start + gi for gi in top_gaps]]
    _, ent, p1, margin = model.predict_tokens_and_confidence(h_cand, t_h, is_ins=True, greedy=True)

    # Attention mass directed to negative-RoPE CLM zone [-M..-1] across upper layer bands
    mid_end = model.split_layer + (model.num_layers - model.split_layer) // 2
    attn_all, attn_mid, attn_top = [], [], []
    if clm_attn_map:
        for lidx, cmass in clm_attn_map.items():
            # Average over editable canvas positions [ans_start : len(seq)]
            val = float(cmass[0, ans_start:len(seq)].mean().item())
            attn_all.append(val)
            if lidx < mid_end:
                attn_mid.append(val)
            else:
                attn_top.append(val)

    lam_i_mean = float(lam_ins.mean().item())
    lam_d_mean = float(lam_del.mean().item()) if n_ans > 0 else 0.0
    lam_s_mean = float(lam_sub.mean().item()) if n_ans > 0 else 0.0

    return {
        "canvas_len": float(n_ans),
        "ins_entropy_mean": float(ent.mean().item()),
        "ins_entropy_max": float(ent.max().item()),
        "ins_top1_prob": float(p1.mean().item()),
        "ins_margin": float(margin.mean().item()),
        "lam_ins_mean": lam_i_mean,
        "lam_ins_max": float(lam_ins.max().item()),
        "lam_del_mean": lam_d_mean,
        "lam_sub_mean": lam_s_mean,
        "doubt_ratio": (lam_d_mean + lam_s_mean) / (lam_i_mean + 1e-4),
        "clm_attn_mean": sum(attn_all) / max(len(attn_all), 1) if attn_all else 0.0,
        "clm_attn_mid": sum(attn_mid) / max(len(attn_mid), 1) if attn_mid else 0.0,
        "clm_attn_top": sum(attn_top) / max(len(attn_top), 1) if attn_top else 0.0,
    }


@torch.no_grad()
def edit_flow_generate(
    model: UnifiedKVSidecarEditFlowModel,
    prefix_ids: List[int],
    mem_ids: Optional[List[int]] = None,
    init_canvas: Optional[List[int]] = None,
    steps: int = 28,
    polish_steps: int = 4,
    t_start: float = 0.0,
    t_end: float = 1.0,
    max_ins_per_step: int = 3,
    max_canvas_len: int = 72,
    temperature: float = 0.35,
    top_p: float = 0.9,
    pad_id: int = 0,
    device: torch.device = torch.device("cpu"),
    seed: int = 42,
) -> Tuple[List[int], List[Dict[str, object]], Optional[torch.Tensor]]:
    model.eval()
    g = torch.Generator(device=device)
    g.manual_seed(seed)

    clm_kv, clm_mask = (
        model.encode_clm_kv_sidecar([mem_ids], pad_id, device)
        if mem_ids else (None, None)
    )

    canvas = list(init_canvas) if init_canvas is not None else []
    dt = (t_end - t_start) / float(max(steps, 1))
    trace: List[Dict[str, object]] = []
    last_mid: Optional[torch.Tensor] = None

    for step_idx in range(steps + polish_steps):
        is_polish = step_idx >= steps
        if is_polish:
            t_val = 0.90 + 0.08 * ((step_idx - steps) / float(max(polish_steps, 1)))
            dt_cur = 0.12
        else:
            t_val = t_start + step_idx * dt
            dt_cur = dt

        t_tensor = torch.tensor([min(max(t_val, 0.01), 0.98)], dtype=torch.float32, device=device)
        seq = list(prefix_ids) + canvas
        ans_start = len(prefix_ids) - 1
        input_ids = torch.tensor([seq], dtype=torch.long, device=device)

        h, rates, h_mid, _ = model.forward_hidden(
            input_ids, [ans_start], [len(seq)], t_tensor,
            clm_kv=clm_kv, clm_mask=clm_mask, return_mid=True, return_clm_attn=False,
        )
        last_mid = h_mid[0]
        t_h = model.time_head(t_tensor)

        n_ans = len(canvas)
        lam_ins = rates[0, ans_start:ans_start + n_ans + 1, 0]
        lam_del = rates[0, ans_start + 1:ans_start + n_ans + 1, 1] if n_ans > 0 else torch.zeros(0, device=device)
        lam_sub = rates[0, ans_start + 1:ans_start + n_ans + 1, 2] if n_ans > 0 else torch.zeros(0, device=device)
        greedy_now = is_polish or (t_val > 0.72)

        del_set, sub_indices = set(), []
        if n_ans > 0:
            p_del = 1.0 - torch.exp(-dt_cur * lam_del)
            p_sub = 1.0 - torch.exp(-dt_cur * lam_sub)
            u_mod = torch.rand(n_ans, generator=g, device=device)
            for i in range(n_ans):
                pd, ps = float(p_del[i].item()), float(p_sub[i].item())
                if is_polish:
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

        ins_map: Dict[int, int] = {}
        budget = max(0, max_canvas_len - (n_ans - len(del_set)))
        if budget > 0 and (not is_polish):
            p_ins = 1.0 - torch.exp(-dt_cur * lam_ins)
            cand_idx = [i for i in range(n_ans + 1) if float(p_ins[i].item()) > 0.12]
            if not cand_idx and n_ans == 0 and float(lam_ins[0].item()) > 0.2:
                cand_idx = [0]
            if cand_idx:
                cand_idx.sort(key=lambda i: float(lam_ins[i].item()), reverse=True)
                cand_idx = cand_idx[:10]
                h_cand = h[0, [ans_start + idx for idx in cand_idx]]
                toks_c, _, prob_c, _ = model.predict_tokens_and_confidence(
                    h_cand, t_h, is_ins=True, temperature=temperature, top_p=top_p, greedy=greedy_now
                )
                scored = [
                    (float(lam_ins[gi].item()) * (0.25 + float(prob_c[k].item())), gi, int(toks_c[k].item()))
                    for k, gi in enumerate(cand_idx)
                ]
                scored.sort(reverse=True)
                picked: List[int] = []
                for _, gi, tok in scored:
                    if len(picked) >= min(budget, max_ins_per_step):
                        break
                    if n_ans >= 4 and any(abs(gi - pg) <= 1 for pg in picked):
                        continue
                    picked.append(gi)
                    ins_map[gi] = tok

        sub_map: Dict[int, int] = {}
        if sub_indices:
            h_sub = h[0, [ans_start + 1 + idx for idx in sub_indices]]
            toks_sub, _, _, _ = model.predict_tokens_and_confidence(
                h_sub, t_h, is_ins=False, temperature=temperature, top_p=top_p, greedy=greedy_now
            )
            for idx, tok in zip(sub_indices, toks_sub.tolist()):
                if int(tok) != canvas[idx]:
                    sub_map[idx] = int(tok)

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
            "step": step_idx + 1, "t": round(t_val, 3), "polish": is_polish, "len": len(canvas),
            "n_ins": len(ins_map), "n_del": len(del_set), "n_sub": len(sub_map), "tokens": list(canvas),
        })
        if is_polish and not ins_map and not del_set and not sub_map:
            break

    return canvas, trace, last_mid


# =============================================================================
# 6. Exp 5A: Grassmannian Gr(8) + IsoLM ZCA-Whitening on Hypersphere A/B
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


def mean_offdiag_cos2(X: torch.Tensor, max_n: int = 512) -> float:
    """Measure anisotropy: smaller mean_offdiag_cos2 = more isotropic hypersphere."""
    if X.shape[0] > max_n:
        idx = torch.linspace(0, X.shape[0] - 1, max_n, device=X.device).long()
        X = X[idx]
    Xn = F.normalize(X.float(), dim=-1, eps=1e-6)
    G = Xn @ Xn.T
    n = G.shape[0]
    if n <= 1:
        return 0.0
    off = (G * G).sum() - torch.diagonal(G * G).sum()
    return float((off / float(n * (n - 1))).item())


@torch.no_grad()
def evaluate_gr8_and_zca_ab(
    model: UnifiedKVSidecarEditFlowModel,
    tokenizer,
    cases: Sequence[Dict[str, object]],
    corpus_texts: Sequence[str],
    device: torch.device,
) -> Dict[str, object]:
    """Compare Centered Gr(8) vs IsoLM ZCA-Whitening on Unit Hypersphere (0 trainable params!)."""
    model.eval()
    print("\n[Exp 5A] Evaluating Gr(8) Trilingual Index: Centered vs IsoLM ZCA-Sphere (0 params)...", flush=True)

    train_latents: List[torch.Tensor] = []
    val_latents: List[torch.Tensor] = []
    for c in cases:
        ids_tr = tokenizer.encode(str(c["symptom_train"]), add_special_tokens=False) or [0]
        ids_va = tokenizer.encode(str(c["symptom_val"]), add_special_tokens=False) or [0]
        train_latents.append(model.encode_bottom_latents(torch.tensor([ids_tr], dtype=torch.long, device=device), [len(ids_tr)])[0])
        val_latents.append(model.encode_bottom_latents(torch.tensor([ids_va], dtype=torch.long, device=device), [len(ids_va)])[0])

    # Estimate covariance on broad background corpus (N >> d_model) so ZCA is well-conditioned
    bg_latents: List[torch.Tensor] = list(train_latents)
    for txt in corpus_texts[:240]:
        ids = tokenizer.encode(str(txt), add_special_tokens=False)[:48]
        if ids:
            bg_latents.append(model.encode_bottom_latents(torch.tensor([ids], dtype=torch.long, device=device), [len(ids)])[0])
    X_bg = torch.cat(bg_latents, dim=0).float()  # [N_tok, D]
    mu_bg = X_bg.mean(dim=0, keepdim=True)
    Xc = X_bg - mu_bg
    cov = (Xc.T @ Xc) / float(max(Xc.shape[0] - 1, 1))
    eigvals, eigvecs = torch.linalg.eigh(cov)
    eigvals = eigvals.clamp(min=1e-6)
    avg_var = float(eigvals.mean().item())

    # Evaluate baseline centered (using case-only mean, identical to PoC 4) + ZCA sweep
    mu_cases = torch.cat(train_latents, dim=0).mean(dim=0, keepdim=True)
    raw_aniso = mean_offdiag_cos2(X_bg)
    centered_aniso = mean_offdiag_cos2(Xc)

    def score_method(name: str, mu_use: torch.Tensor, W_zca: Optional[torch.Tensor]) -> Dict[str, object]:
        def transform(h: torch.Tensor) -> torch.Tensor:
            z = h.float() - mu_use
            if W_zca is not None:
                z = z @ W_zca
            return F.normalize(z, dim=-1, eps=1e-6)

        keys = [subspace_basis(transform(h), k=8) for h in train_latents]
        r1 = r2 = r3 = 0
        mrr_sum = 0.0
        for idx, qh in enumerate(val_latents):
            q_gr = subspace_basis(transform(qh), k=8)
            order = sorted(range(len(keys)), key=lambda j: grassmann_hybrid_sim(q_gr, keys[j]), reverse=True)
            rank = order.index(idx) + 1
            if rank <= 1:
                r1 += 1
            if rank <= 2:
                r2 += 1
            if rank <= 3:
                r3 += 1
            mrr_sum += 1.0 / float(rank)
        n = max(len(cases), 1)
        aniso = mean_offdiag_cos2(transform(X_bg))
        res = {
            "name": name, "r1": round(r1 / n, 4), "r2": round(r2 / n, 4),
            "r3": round(r3 / n, 4), "mrr": round(mrr_sum / n, 4), "aniso_cos2": round(aniso, 5),
            "mu": mu_use, "W_zca": W_zca, "keys": keys,
        }
        print(
            f"  [{name:20s}] R@1={res['r1']:.3f}  R@2={res['r2']:.3f}  R@3={res['r3']:.3f}  "
            f"MRR={res['mrr']:.3f}  aniso(cos2)={res['aniso_cos2']:.5f}",
            flush=True,
        )
        return res

    print(f"  [Raw Layer-12 stats] N_bg={X_bg.shape[0]}, d={X_bg.shape[1]}, raw_aniso={raw_aniso:.5f}, centered_aniso={centered_aniso:.5f}", flush=True)
    results_list: List[Dict[str, object]] = []
    results_list.append(score_method("Centered_PoC4", mu_cases, None))
    results_list.append(score_method("Centered_BgMean", mu_bg, None))

    for eps_mult in (0.05, 0.25, 1.0, 3.0):
        eps = eps_mult * avg_var
        inv_sqrt = (eigvals + eps).rsqrt()
        W_zca = (eigvecs * inv_sqrt.unsqueeze(0)) @ eigvecs.T
        results_list.append(score_method(f"ZCA_Sphere_e{eps_mult}", mu_bg, W_zca))

    best = max(results_list, key=lambda d: (d["r1"], d["r2"], d["mrr"]))
    print(f"  [Exp 5A Winner] {best['name']} -> R@1={best['r1']:.3f}, R@2={best['r2']:.3f}, R@3={best['r3']:.3f}, MRR={best['mrr']:.3f}", flush=True)
    return {
        "best": best,
        "ab_table": [
            {k: v for k, v in item.items() if k not in ("mu", "W_zca", "keys")}
            for item in results_list
        ],
        "n_bg_tokens": int(X_bg.shape[0]),
        "raw_aniso_cos2": round(raw_aniso, 5),
    }


def query_clm_index(clm_winner: Dict[str, object], mid_latents: torch.Tensor) -> Tuple[List[int], List[float]]:
    mu: torch.Tensor = clm_winner["mu"]
    W_zca: Optional[torch.Tensor] = clm_winner["W_zca"]
    keys: List[torch.Tensor] = clm_winner["keys"]
    z = mid_latents.float() - mu
    if W_zca is not None:
        z = z @ W_zca
    q_gr = subspace_basis(F.normalize(z, dim=-1, eps=1e-6), k=8)
    sims = [grassmann_hybrid_sim(q_gr, k) for k in keys]
    order = sorted(range(len(sims)), key=lambda j: sims[j], reverse=True)
    return order, [sims[j] for j in order]


# =============================================================================
# 7. Invariant Checks (Including `[CLM]: No context.` Sink & Attention Mass)
# =============================================================================

def format_prompt_only(prompt: str) -> str:
    return f"Q: {prompt}\nA:"


def verify_invariants(model: UnifiedKVSidecarEditFlowModel, tokenizer, pad_id: int, device: torch.device) -> None:
    model.eval()
    x1 = torch.tensor([[5, 6, 7, 8, 9, 10, 11, 12]], dtype=torch.long, device=device)
    x2 = x1.clone(); x2[0, -1] = 20
    t = torch.tensor([0.5], dtype=torch.float32, device=device)
    no_ctx_ids = tokenizer.encode(NO_CONTEXT_TEXT, add_special_tokens=False) or [1, 2, 3]

    with torch.no_grad():
        h1, _, m1, _ = model.forward_hidden(x1, [3], [8], t, clm_kv=None, clm_mask=None, return_mid=True)
        h2, _, m2, _ = model.forward_hidden(x2, [3], [8], t, clm_kv=None, clm_mask=None, return_mid=True)

        x_pair = torch.cat([x1, x1], dim=0)
        t_pair = torch.tensor([0.5, 0.5], dtype=torch.float32, device=device)
        clm_kv1, clm_mask1 = model.encode_clm_kv_sidecar([no_ctx_ids, [30, 31, 32, 33, 34]], pad_id, device)
        clm_kv2, clm_mask2 = model.encode_clm_kv_sidecar([no_ctx_ids, [90, 91, 92, 93, 94]], pad_id, device)
        # Same attention kernel (return_clm_attn=False) -> exact 0.00 cross-leak check!
        h_pair1, _, _, _ = model.forward_hidden(
            x_pair, [3, 3], [8, 8], t_pair, clm_kv=clm_kv1, clm_mask=clm_mask1, return_clm_attn=False
        )
        h_pair2, _, _, _ = model.forward_hidden(
            x_pair, [3, 3], [8, 8], t_pair, clm_kv=clm_kv2, clm_mask=clm_mask2, return_clm_attn=False
        )
        # Separate check for fp32 epistemic attention-mass probe vs SDPA
        h_pair_probe, _, _, attn_map = model.forward_hidden(
            x_pair, [3, 3], [8, 8], t_pair, clm_kv=clm_kv1, clm_mask=clm_mask1, return_clm_attn=True
        )

    bot_diff = float((m1[0, 4] - m2[0, 4]).abs().max().item())
    top_diff = float((h1[0, 4] - h2[0, 4]).abs().max().item())
    cross_leak = float((h_pair1[0] - h_pair2[0]).abs().max().item())
    probe_rel = float((h_pair1[0] - h_pair_probe[0]).abs().max().item() / max(float(h_pair1[0].abs().max().item()), 1.0))
    sink_vs_fact = float((h_pair1[0] - h_pair1[1]).abs().max().item())
    mean_mass = sum(float(v[0, 3:].mean().item()) for v in attn_map.values()) / max(len(attn_map), 1)

    assert bot_diff < 1e-4, f"Bottom leaked future! {bot_diff}"
    assert top_diff > 1e-4, f"Top not bidirectional! {top_diff}"
    assert cross_leak < 1e-4, f"CLM slot leaked across batch! {cross_leak}"
    assert probe_rel < 0.02, f"Attention probe drifted vs SDPA! rel={probe_rel}"
    assert sink_vs_fact > 0.05, f"No-context sink vs fact diff too small! {sink_vs_fact}"
    assert 0.0 < mean_mass < 1.0 and math.isfinite(mean_mass), f"Invalid CLM attn mass: {mean_mass}"

    print(
        f"[Invariants OK] bot_causal={bot_diff:.2e}, top_bidir={top_diff:.4f}, "
        f"clm_cross_leak={cross_leak:.2e}, probe_rel={probe_rel:.4f}, "
        f"sink_vs_fact_diff={sink_vs_fact:.4f}, step0_sink_attn_mass={mean_mass:.4f}",
        flush=True,
    )


# =============================================================================
# 8. Datasets, 7-Regime Eval, Exp 5C Epistemic Trigger Analytics & Top-2 Demo
# =============================================================================

def token_f1(pred: str, ref: str) -> float:
    p_toks = re.findall(r"\w+", pred.lower())
    r_toks = re.findall(r"\w+", ref.lower())
    if not p_toks or not r_toks:
        return 0.0
    p_cnt: Dict[str, int] = {}
    for w in p_toks:
        p_cnt[w] = p_cnt.get(w, 0) + 1
    common = 0
    for w in r_toks:
        if p_cnt.get(w, 0) > 0:
            common += 1
            p_cnt[w] -= 1
    if common == 0:
        return 0.0
    prec = common / float(len(p_toks))
    rec = common / float(len(r_toks))
    return 2.0 * prec * rec / (prec + rec)


def compute_auroc(scores_pos: Sequence[float], scores_neg: Sequence[float]) -> float:
    """Exact rank-based AUROC for distinguishing need_clm=True (pos) vs False (neg)."""
    if not scores_pos or not scores_neg:
        return 0.5
    wins = 0.0
    total = float(len(scores_pos) * len(scores_neg))
    for sp in scores_pos:
        for sn in scores_neg:
            if sp > sn:
                wins += 1.0
            elif sp == sn:
                wins += 0.5
    return wins / total


def build_datasets(
    tokenizer,
    distilled_qa: List[Tuple[str, str, str]],
    smoke: bool,
    rng: random.Random,
    max_ans_toks: int = 56,
    max_mem_toks: int = 128,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]], List[Dict[str, object]]]:
    train_clm: List[Dict[str, object]] = []
    train_free: List[Dict[str, object]] = []
    val_items: List[Dict[str, object]] = []

    train_cases_by_lang: Dict[str, List[Dict[str, object]]] = {"ru": [], "cs": [], "en": []}
    for c in CLM_CASES:
        if c["id"] not in VAL_CASE_IDS:
            train_cases_by_lang[str(c["lang"])].append(c)

    for c in CLM_CASES:
        mem_txt = f"[CLM {c['relation']}]: {c['value']}"
        if c["id"] in VAL_CASE_IDS:
            val_items.append({
                "mode": "clm_empty", "lang": c["lang"], "prompt": c["symptom_val"], "mem_text": mem_txt,
                "draft": "", "answer": c["answer"], "keywords": c["keywords"], "keywords_b": [],
                "wrong_keywords": [], "distractor_keywords": [],
            })
            val_items.append({
                "mode": "clm_revise", "lang": c["lang"], "prompt": c["symptom_val"], "mem_text": mem_txt,
                "draft": c["wrong_draft"], "answer": c["answer"], "keywords": c["keywords"], "keywords_b": [],
                "wrong_keywords": c["wrong_keywords"], "distractor_keywords": [],
            })
        else:
            train_clm.append({
                "mode": "clm_empty", "lang": c["lang"], "prompt": c["symptom_train"], "mem_text": mem_txt,
                "draft": "", "answer": c["answer"], "keywords": c["keywords"], "keywords_b": [],
                "wrong_keywords": [], "distractor_keywords": [],
            })
            # Also add a hard-negative Top-2 training copy with a sibling case from the SAME language!
            siblings = [s for s in train_cases_by_lang[str(c["lang"])] if s["id"] != c["id"]]
            if siblings:
                sib = rng.choice(siblings)
                sib_txt = f"[CLM {sib['relation']}]: {sib['value']}"
                pair = [mem_txt, sib_txt]
                rng.shuffle(pair)
                train_clm.append({
                    "mode": "hard_neg_clm", "lang": c["lang"], "prompt": c["symptom_train"],
                    "mem_text": format_clm_chunks(pair), "draft": "", "answer": c["answer"],
                    "keywords": c["keywords"], "keywords_b": [], "wrong_keywords": [],
                    "distractor_keywords": sib["keywords"],
                })
            for _ in range(2):
                train_clm.append({
                    "mode": "clm_revise", "lang": c["lang"], "prompt": c["symptom_train"], "mem_text": mem_txt,
                    "draft": c["wrong_draft"], "answer": c["answer"], "keywords": c["keywords"], "keywords_b": [],
                    "wrong_keywords": c["wrong_keywords"], "distractor_keywords": [],
                })

    train_clm.extend(build_advanced_clm_examples(TRAIN_SERVICES, 60 if smoke else 4000, rng))
    val_items.extend(build_advanced_clm_examples(VAL_SERVICES, 18 if smoke else 108, rng))

    qa_pairs = list(distilled_qa)
    rng.shuffle(qa_pairs)

    val_qa_cnt = {"ru": 0, "cs": 0, "en": 0}
    val_dist_cnt = {"ru": 0, "cs": 0, "en": 0}
    tgt_qa = 2 if smoke else 6
    tgt_dist = 1 if smoke else 4

    for lg, q, a in qa_pairs:
        if val_qa_cnt.get(lg, 0) < tgt_qa:
            val_items.append({
                "mode": "free_qa", "lang": lg, "prompt": q, "mem_text": NO_CONTEXT_TEXT,
                "draft": "", "answer": a, "keywords": [], "keywords_b": [],
                "wrong_keywords": [], "distractor_keywords": [],
            })
            val_qa_cnt[lg] += 1
        elif val_dist_cnt.get(lg, 0) < tgt_dist:
            dtag, dtxt = rng.choice(DISTRACTOR_FACTS)
            val_items.append({
                "mode": "distractor_only", "lang": lg, "prompt": q, "mem_text": dtxt,
                "draft": "", "answer": a, "keywords": [], "keywords_b": [],
                "wrong_keywords": [], "distractor_keywords": [DIST_KW_MAP[dtag]],
            })
            val_dist_cnt[lg] += 1
        else:
            if rng.random() < 0.22:
                dtag, dtxt = rng.choice(DISTRACTOR_FACTS)
                train_free.append({
                    "mode": "distractor_only", "lang": lg, "prompt": q, "mem_text": dtxt,
                    "draft": "", "answer": a, "keywords": [], "keywords_b": [],
                    "wrong_keywords": [], "distractor_keywords": [DIST_KW_MAP[dtag]],
                })
            else:
                train_free.append({
                    "mode": "free_qa", "lang": lg, "prompt": q, "mem_text": NO_CONTEXT_TEXT,
                    "draft": "", "answer": a, "keywords": [], "keywords_b": [],
                    "wrong_keywords": [], "distractor_keywords": [],
                })

    def encode_list(items: List[Dict[str, object]]) -> List[Dict[str, object]]:
        out = []
        for it in items:
            pref_ids = tokenizer.encode(format_prompt_only(str(it["prompt"])), add_special_tokens=False)
            mem_str = str(it["mem_text"]) if it["mem_text"] else NO_CONTEXT_TEXT
            mem_ids = tokenizer.encode(mem_str, add_special_tokens=False)[:max_mem_toks]
            ans_ids = tokenizer.encode(" " + str(it["answer"]), add_special_tokens=False)[:max_ans_toks]
            draft_ids = tokenizer.encode(" " + str(it["draft"]), add_special_tokens=False)[:max_ans_toks] if it["draft"] else []
            if not pref_ids or not ans_ids:
                continue
            r = dict(it)
            r["prefix_ids"] = pref_ids
            r["mem_ids"] = mem_ids
            r["draft_ids"] = draft_ids
            r["ans_ids"] = ans_ids
            out.append(r)
        return out

    tr_clm, tr_free, va = encode_list(train_clm), encode_list(train_free), encode_list(val_items)
    print(f"[Data] Train CLM={len(tr_clm)}, Train Free/Distractor={len(tr_free)}, Val={len(va)}", flush=True)
    return tr_clm, tr_free, va


def evaluate_model(
    model: UnifiedKVSidecarEditFlowModel,
    tokenizer,
    val_records: List[Dict[str, object]],
    pad_id: int,
    device: torch.device,
    gen_steps: int = 28,
    vocab_size: int = 151936,
    smoke: bool = False,
) -> Dict[str, object]:
    model.eval()
    rng = random.Random(777)

    val_losses, ins1s, ins5s, sub1s, sub5s, lam_dels = [], [], [], [], [], []
    with torch.no_grad():
        bsz = 8
        for i in range(0, min(len(val_records), 96), bsz):
            chunk = val_records[i:i + bsz]
            prefs = [r["prefix_ids"] for r in chunk]
            mems = [r["mem_ids"] for r in chunk]
            smps = []
            for r in chunk:
                x0 = r["draft_ids"]
                if not x0 and rng.random() < 0.40:
                    x0 = synthesize_noisy_canvas(r["ans_ids"], r["prefix_ids"], rng, vocab_size)
                smps.append(sample_edit_flow_state(x0, r["ans_ids"], rng))
            _, m = compute_edit_flow_batch_loss(model, prefs, mems, smps, pad_id, device)
            val_losses.append(m["loss"]); lam_dels.append(m["lam_del"])
            if m["n_ins"] > 0:
                ins1s.append(m["ins_acc1"]); ins5s.append(m["ins_acc5"])
            if m["n_sub"] > 0:
                sub1s.append(m["sub_acc1"]); sub5s.append(m["sub_acc5"])

    per_lang = 1 if smoke else 2
    regimes = ("free_qa", "distractor_only", "clm_empty", "hard_neg_clm", "clm_revise", "multi_chunk", "needle")
    selected: List[Dict[str, object]] = []
    for reg in regimes:
        for lg in ("ru", "cs", "en"):
            cands = [r for r in val_records if r["mode"] == reg and r["lang"] == lg]
            selected.extend(cands[:per_lang])

    samples_out = []
    free_f1s: List[float] = []
    dist_f1s: List[float] = []
    m_copy = [0, 0]
    m_hn_hit = [0, 0]
    m_hn_clean = [0, 0]
    m_fix = [0, 0]
    m_erase = [0, 0]
    m_multi_both = [0, 0]
    m_multi_clean = [0, 0]
    m_needle_hit = [0, 0]
    needle_lens: List[int] = []
    m_dist_ignore = [0, 0]
    revise_dels = 0

    for idx, r in enumerate(selected):
        reg = str(r["mode"])
        canvas_out, trace, _ = edit_flow_generate(
            model, r["prefix_ids"], mem_ids=r["mem_ids"],
            init_canvas=r["draft_ids"] if reg == "clm_revise" else [],
            steps=gen_steps, polish_steps=4, pad_id=pad_id, device=device, seed=100 + idx,
        )
        gen_txt = tokenizer.decode(canvas_out, skip_special_tokens=True).strip()
        low = gen_txt.lower()
        t_del = sum(s["n_del"] for s in trace)

        if reg == "free_qa":
            free_f1s.append(token_f1(gen_txt, str(r["answer"])))
        elif reg == "distractor_only":
            dist_f1s.append(token_f1(gen_txt, str(r["answer"])))
            m_dist_ignore[1] += 1
            if all(str(dk).lower() not in low for dk in r["distractor_keywords"]):
                m_dist_ignore[0] += 1
        elif reg == "clm_empty":
            for kw in r["keywords"]:
                m_copy[1] += 1
                if str(kw).lower() in low:
                    m_copy[0] += 1
        elif reg == "hard_neg_clm":
            for kw in r["keywords"]:
                m_hn_hit[1] += 1
                if str(kw).lower() in low:
                    m_hn_hit[0] += 1
            m_hn_clean[1] += 1
            if all(str(dk).lower() not in low for dk in r["distractor_keywords"]):
                m_hn_clean[0] += 1
        elif reg == "clm_revise":
            revise_dels += t_del
            for kw in r["keywords"]:
                m_fix[1] += 1
                if str(kw).lower() in low:
                    m_fix[0] += 1
            for wkw in r["wrong_keywords"]:
                m_erase[1] += 1
                if str(wkw).lower() not in low:
                    m_erase[0] += 1
        elif reg == "multi_chunk":
            m_multi_both[1] += 1
            hit_a = all(str(k).lower() in low for k in r["keywords"])
            hit_b = all(str(k).lower() in low for k in r["keywords_b"])
            if hit_a and hit_b:
                m_multi_both[0] += 1
            m_multi_clean[1] += 1
            if all(str(dk).lower() not in low for dk in r["distractor_keywords"]):
                m_multi_clean[0] += 1
        elif reg == "needle":
            m_needle_hit[1] += 1
            needle_lens.append(len(canvas_out))
            if all(str(k).lower() in low for k in r["keywords"]):
                m_needle_hit[0] += 1

        samples_out.append({
            "mode": reg, "lang": r["lang"], "prompt": r["prompt"], "mem_text": r["mem_text"],
            "draft": r["draft"], "target": r["answer"], "generated": gen_txt,
            "final_len": len(canvas_out),
            "total_ins": sum(s["n_ins"] for s in trace),
            "total_del": t_del,
            "total_sub": sum(s["n_sub"] for s in trace),
        })

    def ratio(pair: List[int]) -> float:
        return round(pair[0] / max(pair[1], 1), 4)

    return {
        "val_ef_loss": round(sum(val_losses) / max(len(val_losses), 1), 4),
        "val_ins_acc1": round(sum(ins1s) / max(len(ins1s), 1), 4),
        "val_ins_acc5": round(sum(ins5s) / max(len(ins5s), 1), 4),
        "val_sub_acc1": round(sum(sub1s) / max(len(sub1s), 1), 4),
        "val_sub_acc5": round(sum(sub5s) / max(len(sub5s), 1), 4),
        "val_lam_del": round(sum(lam_dels) / max(len(lam_dels), 1), 4),
        "free_qa_f1_vs_native": round(sum(free_f1s) / max(len(free_f1s), 1), 4),
        "dist_qa_f1_vs_native": round(sum(dist_f1s) / max(len(dist_f1s), 1), 4),
        "mem_copy_rate": ratio(m_copy),
        "hard_neg_hit_rate": ratio(m_hn_hit),
        "hard_neg_clean_rate": ratio(m_hn_clean),
        "fix_hit_rate": ratio(m_fix),
        "wrong_erase_rate": ratio(m_erase),
        "revise_total_del": revise_dels,
        "multi_both_rate": ratio(m_multi_both),
        "multi_clean_rate": ratio(m_multi_clean),
        "needle_hit_rate": ratio(m_needle_hit),
        "needle_avg_len": round(sum(needle_lens) / max(len(needle_lens), 1), 1),
        "distractor_ignore_rate": ratio(m_dist_ignore),
        "samples": samples_out,
    }


@torch.no_grad()
def run_epistemic_need_analytics(
    model: UnifiedKVSidecarEditFlowModel,
    tokenizer,
    val_records: List[Dict[str, object]],
    clm_winner: Dict[str, object],
    pad_id: int,
    device: torch.device,
    smoke: bool = False,
) -> Dict[str, object]:
    """Exp 5C: Detect 'Need-for-Facts' in Steps 1-3 (Pre-CLM) & Measure Pre->Post CLM Metric Shifts!"""
    print("\n[Exp 5C] Running Epistemic 'Need-for-Facts' Trigger Analytics (Pre-CLM -> Post-CLM)...", flush=True)
    model.eval()
    no_ctx_ids = tokenizer.encode(NO_CONTEXT_TEXT, add_special_tokens=False)
    no_ctx_kv, no_ctx_mask = model.encode_clm_kv_sidecar([no_ctx_ids], pad_id, device)
    q_prefix_len = len(tokenizer.encode("Q: ", add_special_tokens=False))
    a_suffix_len = len(tokenizer.encode("\nA:", add_special_tokens=False))

    per_group = 3 if smoke else 12
    # Group A: need_clm = False (general knowledge free_qa across RU/CS/EN)
    neg_pool = [r for r in val_records if r["mode"] == "free_qa"]
    # Group B: need_clm = True (unseen services/incidents needing specific CLM facts)
    pos_pool = [r for r in val_records if r["mode"] in ("clm_empty", "multi_chunk", "needle", "hard_neg_clm")]

    def pick_balanced(pool: List[Dict[str, object]], n_total: int) -> List[Dict[str, object]]:
        out: List[Dict[str, object]] = []
        per_l = max(1, n_total // 3)
        for lg in ("ru", "cs", "en"):
            out.extend([r for r in pool if r["lang"] == lg][:per_l])
        for r in pool:
            if len(out) >= n_total:
                break
            if r not in out:
                out.append(r)
        return out[:n_total]

    group_neg = pick_balanced(neg_pool, per_group)
    group_pos = pick_balanced(pos_pool, per_group)

    signal_keys = [
        "ins_entropy_mean", "ins_entropy_max", "ins_top1_prob", "ins_margin",
        "lam_ins_mean", "lam_ins_max", "lam_del_mean", "lam_sub_mean", "doubt_ratio",
        "clm_attn_mean", "clm_attn_mid", "clm_attn_top", "clm_top1_sim", "clm_sim_gap",
    ]
    # Also note expected direction for need_clm=True (+1 higher means needs CLM, -1 lower means needs CLM)
    invert_for_auroc = {"ins_top1_prob", "ins_margin"}

    pre_records: Dict[int, Dict[str, List[Dict[str, float]]]] = {
        s: {"pos": [], "neg": []} for s in (1, 2, 3)
    }
    post_deltas: Dict[str, Dict[str, List[float]]] = {
        "pos_real_clm": {k: [] for k in signal_keys},
        "neg_distractor": {k: [] for k in signal_keys},
    }
    post_steps_summary: Dict[str, Dict[str, List[float]]] = {
        "pos_pre_s3": {k: [] for k in signal_keys},
        "pos_post_s0": {k: [] for k in signal_keys},
        "pos_post_s2": {k: [] for k in signal_keys},
        "neg_pre_s3": {k: [] for k in signal_keys},
        "neg_post_s0": {k: [] for k in signal_keys},
        "neg_post_s2": {k: [] for k in signal_keys},
    }
    trajectories: List[Dict[str, object]] = []

    def run_case(r: Dict[str, object], is_pos: bool, seed_idx: int) -> None:
        pref_ids: List[int] = list(r["prefix_ids"])
        # Compute external Gr(8) retrieval signal ONCE from frozen layer 12 of the prompt
        pref_t = torch.tensor([pref_ids], dtype=torch.long, device=device)
        mid_lat = model.encode_bottom_latents(pref_t, [len(pref_ids)])[0]
        end_sym = max(q_prefix_len + 1, len(pref_ids) - a_suffix_len)
        _, top_sims = query_clm_index(clm_winner, mid_lat[q_prefix_len:end_sym])
        sim1 = float(top_sims[0]) if top_sims else 0.0
        sim_gap = float(top_sims[0] - top_sims[1]) if len(top_sims) > 1 else 0.0

        canvas: List[int] = []
        case_traj: List[Dict[str, object]] = []

        # Phase 1: Steps 1, 2, 3 with `[CLM]: No context.` ONLY
        dt_step = 0.05
        for s_num in (1, 2, 3):
            t_cur = (s_num - 1) * dt_step
            m_pre = probe_canvas_step(model, pref_ids, canvas, t_cur, no_ctx_kv, no_ctx_mask, device)
            m_pre["clm_top1_sim"] = sim1
            m_pre["clm_sim_gap"] = sim_gap
            pre_records[s_num]["pos" if is_pos else "neg"].append(m_pre)
            case_traj.append({
                "phase": f"pre_s{s_num}", "t": round(t_cur, 2),
                "text": tokenizer.decode(canvas, skip_special_tokens=True).strip(),
                "ent": round(m_pre["ins_entropy_mean"], 3),
                "p1": round(m_pre["ins_top1_prob"], 3),
                "clm_attn": round(m_pre["clm_attn_mean"], 4),
                "lam_i": round(m_pre["lam_ins_mean"], 2),
                "lam_ds": round(m_pre["lam_del_mean"] + m_pre["lam_sub_mean"], 2),
            })
            if s_num < 3:
                # Advance 1 real Edit Flows step WITHOUT CLM
                canvas, _, _ = edit_flow_generate(
                    model, pref_ids, mem_ids=no_ctx_ids, init_canvas=canvas,
                    steps=1, polish_steps=0, t_start=t_cur, t_end=t_cur + dt_step,
                    pad_id=pad_id, device=device, seed=5000 + seed_idx * 10 + s_num,
                )

        m_pre_s3 = pre_records[3]["pos" if is_pos else "neg"][-1]

        # Phase 2: Swap `[CLM]: No context.` -> real CLM (for pos) or distractor (for neg) on EXACT same canvas!
        if is_pos:
            swap_mem_ids = list(r["mem_ids"])
        else:
            _, dtxt = DISTRACTOR_FACTS[seed_idx % len(DISTRACTOR_FACTS)]
            swap_mem_ids = tokenizer.encode(dtxt, add_special_tokens=False)[:96]
        swap_kv, swap_mask = model.encode_clm_kv_sidecar([swap_mem_ids], pad_id, device)

        # Counterfactual immediate probe `post_s0` on the EXACT same canvas & t=0.10
        m_post_s0 = probe_canvas_step(model, pref_ids, canvas, 0.10, swap_kv, swap_mask, device)
        m_post_s0["clm_top1_sim"] = sim1
        m_post_s0["clm_sim_gap"] = sim_gap
        case_traj.append({
            "phase": "post_s0_swap", "t": 0.10,
            "text": tokenizer.decode(canvas, skip_special_tokens=True).strip(),
            "ent": round(m_post_s0["ins_entropy_mean"], 3),
            "p1": round(m_post_s0["ins_top1_prob"], 3),
            "clm_attn": round(m_post_s0["clm_attn_mean"], 4),
            "lam_i": round(m_post_s0["lam_ins_mean"], 2),
            "lam_ds": round(m_post_s0["lam_del_mean"] + m_post_s0["lam_sub_mean"], 2),
        })

        # Advance 2 steps WITH swapped CLM and probe `post_s2`
        canvas_after, _, _ = edit_flow_generate(
            model, pref_ids, mem_ids=swap_mem_ids, init_canvas=canvas,
            steps=2, polish_steps=0, t_start=0.10, t_end=0.22,
            pad_id=pad_id, device=device, seed=6000 + seed_idx,
        )
        m_post_s2 = probe_canvas_step(model, pref_ids, canvas_after, 0.22, swap_kv, swap_mask, device)
        m_post_s2["clm_top1_sim"] = sim1
        m_post_s2["clm_sim_gap"] = sim_gap
        case_traj.append({
            "phase": "post_s2", "t": 0.22,
            "text": tokenizer.decode(canvas_after, skip_special_tokens=True).strip(),
            "ent": round(m_post_s2["ins_entropy_mean"], 3),
            "p1": round(m_post_s2["ins_top1_prob"], 3),
            "clm_attn": round(m_post_s2["clm_attn_mean"], 4),
            "lam_i": round(m_post_s2["lam_ins_mean"], 2),
            "lam_ds": round(m_post_s2["lam_del_mean"] + m_post_s2["lam_sub_mean"], 2),
        })

        grp = "pos" if is_pos else "neg"
        d_bucket = "pos_real_clm" if is_pos else "neg_distractor"
        for k in signal_keys:
            post_deltas[d_bucket][k].append(m_post_s0[k] - m_pre_s3[k])
            post_steps_summary[f"{grp}_pre_s3"][k].append(m_pre_s3[k])
            post_steps_summary[f"{grp}_post_s0"][k].append(m_post_s0[k])
            post_steps_summary[f"{grp}_post_s2"][k].append(m_post_s2[k])

        if len(trajectories) < 6:
            trajectories.append({
                "need_clm": is_pos, "mode": r["mode"], "lang": r["lang"],
                "prompt": r["prompt"], "clm_top1_sim": round(sim1, 4),
                "steps": case_traj,
            })

    for i, r in enumerate(group_pos):
        run_case(r, is_pos=True, seed_idx=i)
    for i, r in enumerate(group_neg):
        run_case(r, is_pos=False, seed_idx=i)

    def mean_of(xs: Sequence[float]) -> float:
        return round(sum(xs) / max(len(xs), 1), 4)

    # 1. Compute Pre-CLM AUROC table across steps 1, 2, 3
    auroc_table: Dict[str, Dict[str, float]] = {}
    print("  --- Pre-CLM 'Need-for-Facts' Separability (AUROC: need=True vs need=False) ---", flush=True)
    print(f"  {'Signal':18s} | {'s1(empty)':>9s} | {'s2(+1st)':>9s} | {'s3(+2st)':>9s} | {'pos_s2':>8s} vs {'neg_s2':>8s}", flush=True)
    for k in signal_keys:
        row: Dict[str, float] = {}
        for s_num in (1, 2, 3):
            p_vals = [d[k] for d in pre_records[s_num]["pos"]]
            n_vals = [d[k] for d in pre_records[s_num]["neg"]]
            if k in invert_for_auroc:
                auc = compute_auroc([-v for v in p_vals], [-v for v in n_vals])
            else:
                auc = compute_auroc(p_vals, n_vals)
            row[f"auroc_s{s_num}"] = round(auc, 4)
        p_s2 = mean_of([d[k] for d in pre_records[2]["pos"]])
        n_s2 = mean_of([d[k] for d in pre_records[2]["neg"]])
        row["pos_mean_s2"] = p_s2
        row["neg_mean_s2"] = n_s2
        auroc_table[k] = row
        print(
            f"  {k:18s} | {row['auroc_s1']:9.3f} | {row['auroc_s2']:9.3f} | {row['auroc_s3']:9.3f} | "
            f"{p_s2:8.4f} vs {n_s2:8.4f}",
            flush=True,
        )

    # 2. Compute Pre -> Post CLM immediate counterfactual shift table
    shift_table: Dict[str, Dict[str, float]] = {}
    print("\n  --- Counterfactual Shift on SAME Canvas: [CLM]: No context. -> CLM ON ---", flush=True)
    print(f"  {'Signal':18s} | {'RealCLM pre->post0 (Δ)':>24s} | {'Distractor pre->post0 (Δ)':>25s} | {'Real post2':>10s}", flush=True)
    for k in ("ins_entropy_mean", "ins_top1_prob", "ins_margin", "clm_attn_mean", "clm_attn_mid", "clm_attn_top", "lam_ins_mean", "lam_del_mean", "lam_sub_mean"):
        p_pre = mean_of(post_steps_summary["pos_pre_s3"][k])
        p_p0 = mean_of(post_steps_summary["pos_post_s0"][k])
        p_p2 = mean_of(post_steps_summary["pos_post_s2"][k])
        p_d = mean_of(post_deltas["pos_real_clm"][k])
        n_pre = mean_of(post_steps_summary["neg_pre_s3"][k])
        n_p0 = mean_of(post_steps_summary["neg_post_s0"][k])
        n_d = mean_of(post_deltas["neg_distractor"][k])
        shift_table[k] = {
            "real_pre_s3": p_pre, "real_post_s0": p_p0, "real_delta_s0": p_d, "real_post_s2": p_p2,
            "dist_pre_s3": n_pre, "dist_post_s0": n_p0, "dist_delta_s0": n_d,
        }
        print(
            f"  {k:18s} | {p_pre:6.3f}->{p_p0:6.3f} ({p_d:+7.3f}) | {n_pre:6.3f}->{n_p0:6.3f} ({n_d:+7.3f}) | {p_p2:10.3f}",
            flush=True,
        )

    return {
        "n_pos": len(group_pos),
        "n_neg": len(group_neg),
        "auroc_table": auroc_table,
        "shift_table": shift_table,
        "sample_trajectories": trajectories,
    }


@torch.no_grad()
def run_mid_flight_top2_demo(
    model: UnifiedKVSidecarEditFlowModel,
    tokenizer,
    clm_winner: Dict[str, object],
    cases: Sequence[Dict[str, object]],
    pad_id: int,
    device: torch.device,
) -> List[Dict[str, object]]:
    """Zero-Shift Mid-Flight Top-2 Demo: Phase 1 starts with `[CLM]: No context.` sink!"""
    print("\n[Exp 5D] Running Zero-Shift Mid-Flight Top-2 CLM Demo (Sink -> Top-2 CLM)...", flush=True)
    no_ctx_ids = tokenizer.encode(NO_CONTEXT_TEXT, add_special_tokens=False)
    demo_ids = ["cron_path", "grpc_deadline", "cs_ssh_perm", "cs_linux_fd", "mysql_utf8mb4"]
    q_prefix_len = len(tokenizer.encode("Q: ", add_special_tokens=False))
    a_suffix_len = len(tokenizer.encode("\nA:", add_special_tokens=False))
    demos = []

    for cid in demo_ids:
        case_idx = next((i for i, c in enumerate(cases) if c["id"] == cid), None)
        if case_idx is None:
            continue
        case = cases[case_idx]
        prompt = str(case["symptom_val"])
        pref_ids = tokenizer.encode(format_prompt_only(prompt), add_special_tokens=False)

        # Phase 1: `[CLM]: No context.` sink (4 steps — catches draft early before clutter builds up!)
        draft_canvas, trace1, mid_latents = edit_flow_generate(
            model, pref_ids, mem_ids=no_ctx_ids, init_canvas=[],
            steps=4, polish_steps=0, t_start=0.0, t_end=0.20, pad_id=pad_id, device=device, seed=2026 + case_idx,
        )
        draft_txt = tokenizer.decode(draft_canvas, skip_special_tokens=True).strip()

        end_sym = max(q_prefix_len + 1, len(pref_ids) - a_suffix_len)
        order, _ = query_clm_index(clm_winner, mid_latents[q_prefix_len:end_sym])
        top2_idx = order[:2]
        top2_cases = [cases[j] for j in top2_idx]
        top2_txt = "\n".join(f"[CLM {c['relation']}]: {c['value']}" for c in top2_cases)
        mem_ids = tokenizer.encode(top2_txt, add_special_tokens=False)[:128]

        # Phase 2: Inject Top-2 cards into Unified KV-Sidecar & reset t -> 0.05 so DEL/SUB works at full strength!
        final_canvas, trace2, _ = edit_flow_generate(
            model, pref_ids, mem_ids=mem_ids, init_canvas=draft_canvas,
            steps=24, polish_steps=4, t_start=0.05, t_end=1.0, pad_id=pad_id, device=device, seed=3026 + case_idx,
        )
        final_txt = tokenizer.decode(final_canvas, skip_special_tokens=True).strip()

        snapshots = []
        for s in trace1:
            snapshots.append(f"[SINK  s{s['step']:02d} t={s['t']:.2f} +{s['n_ins']}/-{s['n_del']}/~{s['n_sub']}] {tokenizer.decode(s['tokens'], skip_special_tokens=True).strip()}")
        t2_p = list(trace2[::5])
        if trace2 and t2_p[-1]["step"] != trace2[-1]["step"]:
            t2_p.append(trace2[-1])
        for s in t2_p:
            tag = "POLISH" if s["polish"] else "KV=ON "
            snapshots.append(f"[{tag} s{s['step']:02d} t={s['t']:.2f} +{s['n_ins']}/-{s['n_del']}/~{s['n_sub']}] {tokenizer.decode(s['tokens'], skip_special_tokens=True).strip()}")

        demo = {
            "case_id": case["id"], "lang": case["lang"],
            "top2_ids": [c["id"] for c in top2_cases],
            "hit_in_top2": case_idx in top2_idx,
            "prompt": prompt, "mid_draft": draft_txt, "final_after_clm": final_txt,
            "phase2_del": sum(s["n_del"] for s in trace2),
            "phase2_sub": sum(s["n_sub"] for s in trace2),
            "phase2_ins": sum(s["n_ins"] for s in trace2),
            "snapshots": snapshots,
        }
        demos.append(demo)
        print(
            f"\n  --- Demo [{case['lang'].upper()}] '{case['id']}' (Top-2 hit={demo['hit_in_top2']}, got={demo['top2_ids']}, "
            f"phase2 +{demo['phase2_ins']}/-{demo['phase2_del']}/~{demo['phase2_sub']}) ---",
            flush=True,
        )
        for ln in snapshots:
            print(f"    {ln}", flush=True)

    return demos


class DummySmokeTokenizer:
    def __init__(self, vocab_size: int = 512):
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.eos_token_id = 2
        self.padding_side = "right"
        self.chat_template = None

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        raw = text.encode("utf-8", errors="ignore")
        return [3 + (b % (self.vocab_size - 4)) for b in raw[:120]]

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        return bytes([(max(i - 3, 0) % 95) + 32 for i in ids]).decode("ascii", errors="ignore")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Plan E PoC 5: No-Context Sink + On-Policy Self-Distill + Hard-Neg + ZCA + Trigger Analytics")
    p.add_argument("--model-id", type=str, default="Qwen/Qwen3-0.6B")
    p.add_argument("--split-layer", type=int, default=12)
    p.add_argument("--lora-r", type=int, default=48)
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--eval-every", type=int, default=1250)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--tilt-beta", type=float, default=0.40)
    p.add_argument("--noise-prob", type=float, default=0.45)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-json", type=str, default="exp_plan_e_poc5_results.json")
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

    print(f"[Plan E PoC 5] device={device}, base_dtype={base_dtype}, tilt_beta={args.tilt_beta}, smoke={args.smoke}", flush=True)

    if args.smoke:
        cfg = Qwen3Config(
            vocab_size=512, hidden_size=64, intermediate_size=128,
            num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
            head_dim=16, max_position_embeddings=256,
        )
        base_lm = Qwen3ForCausalLM(cfg).to(device)
        tokenizer = DummySmokeTokenizer(vocab_size=512)
        vocab_size, split_layer, lora_r = 512, 2, 8
        total_steps, eval_every, batch_size, gen_steps = 12, 6, 4, 6
    else:
        print(f"[Plan E PoC 5] Loading {args.model_id}...", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(args.model_id)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        base_lm = AutoModelForCausalLM.from_pretrained(args.model_id, dtype=base_dtype).to(device)
        vocab_size = int(base_lm.config.vocab_size)
        split_layer, lora_r = args.split_layer, args.lora_r
        total_steps, eval_every, batch_size, gen_steps = args.steps, args.eval_every, args.batch_size, 28

    # Step 1: On-policy self-distillation using untouched native causal Qwen3-0.6B!
    raw_qa = list(BUILTIN_QA)
    if not args.smoke:
        raw_qa.extend(load_hf_trilingual_prompts(max_ru=900, max_cs=450, max_en=450))
    distilled_qa = self_distill_native_qwen3(base_lm, tokenizer, raw_qa, device=device, batch_size=32, smoke=args.smoke)

    # Step 2: Model surgery -> Unified KV-Sidecar Edit Flows
    pad_id = int(tokenizer.pad_token_id or 0)
    model = UnifiedKVSidecarEditFlowModel(base_lm, split_layer=split_layer, lora_r=lora_r).to(device)

    n_total = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"[Model] total={n_total / 1e6:.2f}M, trainable={n_train / 1e6:.2f}M ({100.0 * n_train / n_total:.2f}%), "
        f"Sink='{NO_CONTEXT_TEXT}'",
        flush=True,
    )

    verify_invariants(model, tokenizer, pad_id, device)

    # Step 3: Exp 5A — Gr(8) vs IsoLM ZCA-Sphere A/B on frozen layer 12
    bg_texts = [q for _, q, _ in distilled_qa]
    clm_ab = evaluate_gr8_and_zca_ab(model, tokenizer, CLM_CASES, bg_texts, device)
    clm_winner = clm_ab["best"]

    rng = random.Random(args.seed)
    train_clm, train_free, val_records = build_datasets(tokenizer, distilled_qa, smoke=args.smoke, rng=rng)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)
    warmup = max(2, min(250, total_steps // 15))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(total_steps - warmup, 1))
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    history = []

    def save_checkpoint_json(epistemic_res=None, demos=None) -> None:
        payload = {
            "config": {
                "model_id": "dummy-smoke-qwen3" if args.smoke else args.model_id,
                "split_layer": model.split_layer,
                "lora_r": lora_r,
                "steps": total_steps,
                "batch_size": batch_size,
                "lr": args.lr,
                "tilt_beta": args.tilt_beta,
                "no_context_sink": NO_CONTEXT_TEXT,
                "distilled_qa_count": len(distilled_qa),
                "total_params_M": round(n_total / 1e6, 2),
                "trainable_params_M": round(n_train / 1e6, 2),
                "elapsed_sec": round(time.time() - t0, 1),
            },
            "exp5a_gr8_zca_ab": {
                "winner": clm_winner["name"],
                "n_bg_tokens": clm_ab["n_bg_tokens"],
                "raw_aniso_cos2": clm_ab["raw_aniso_cos2"],
                "table": clm_ab["ab_table"],
            },
            "eval_history": history,
            "exp5c_epistemic_analytics": epistemic_res,
            "exp5d_mid_flight_top2_demos": demos,
        }
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    running_loss, running_del_ops, running_n = 0.0, 0, 0
    step_t0 = time.time()
    log_every = max(1, min(250, eval_every // 2))

    print(f"\n[Exp 5B] Starting PoC 5 training for {total_steps} steps (55% CLM / 45% On-Policy Free+Sink)...", flush=True)
    for step in range(1, total_steps + 1):
        model.train()
        batch_recs = [
            rng.choice(train_clm) if rng.random() < 0.55 else rng.choice(train_free)
            for _ in range(batch_size)
        ]
        prefs = [r["prefix_ids"] for r in batch_recs]
        mems = [r["mem_ids"] for r in batch_recs]
        smps = []
        for r in batch_recs:
            x0 = r["draft_ids"]
            is_rev = bool(x0)
            if not x0 and rng.random() < args.noise_prob:
                x0 = synthesize_noisy_canvas(r["ans_ids"], r["prefix_ids"], rng, vocab_size)
            t_prob = 0.35 if is_rev else 0.80
            smps.append(sample_edit_flow_state(x0, r["ans_ids"], rng, tilt_beta=args.tilt_beta, tilt_prob=t_prob))

        optimizer.zero_grad(set_to_none=True)
        loss, m = compute_edit_flow_batch_loss(model, prefs, mems, smps, pad_id, device)
        if not torch.isfinite(loss):
            print(f"[WARN] Non-finite loss at step {step}: {m}", flush=True)
            continue
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0).item())
        optimizer.step()
        scheduler.step()

        running_loss += m["loss"]; running_del_ops += m["n_del"]; running_n += 1

        if step % log_every == 0 or step == 1:
            sps = step / max(time.time() - step_t0, 1e-3)
            print(
                f"  step {step:4d}/{total_steps} | loss={running_loss / max(running_n, 1):.3f} | "
                f"ins@1/5={m['ins_acc1']:.2f}/{m['ins_acc5']:.2f} | sub@1={m['sub_acc1']:.2f} | "
                f"lam(i/d/s)={m['lam_ins']:.2f}/{m['lam_del']:.2f}/{m['lam_sub']:.2f} | "
                f"del={running_del_ops / max(running_n, 1):.1f} | gnorm={grad_norm:.2f} | {sps:.2f} st/s",
                flush=True,
            )
            running_loss, running_del_ops, running_n = 0.0, 0, 0

        if step % eval_every == 0 or step == total_steps:
            ev = evaluate_model(
                model, tokenizer, val_records, pad_id, device,
                gen_steps=gen_steps, vocab_size=vocab_size, smoke=args.smoke,
            )
            ev["step"] = step
            history.append(ev)
            save_checkpoint_json()
            print(
                f"\n[EVAL step {step}] val_loss={ev['val_ef_loss']:.3f} | "
                f"ins@1/5={ev['val_ins_acc1']:.3f}/{ev['val_ins_acc5']:.3f} | "
                f"sub@1/5={ev['val_sub_acc1']:.3f}/{ev['val_sub_acc5']:.3f} | "
                f"freeF1={ev['free_qa_f1_vs_native']:.2f} distF1={ev['dist_qa_f1_vs_native']:.2f} | "
                f"copy={ev['mem_copy_rate']:.2f} | hardNeg(hit/cln)={ev['hard_neg_hit_rate']:.2f}/{ev['hard_neg_clean_rate']:.2f} | "
                f"fix={ev['fix_hit_rate']:.2f} erase={ev['wrong_erase_rate']:.2f} | "
                f"multi={ev['multi_both_rate']:.2f}/{ev['multi_clean_rate']:.2f} | "
                f"needle={ev['needle_hit_rate']:.2f} (len={ev['needle_avg_len']}) | dist_ign={ev['distractor_ignore_rate']:.2f}",
                flush=True,
            )
            for s in ev["samples"]:
                extra = f"\n                         NAT: {str(s['target'])[:120]}" if s["mode"] in ("free_qa", "distractor_only") else ""
                print(
                    f"    [{s['mode']:15s}|{s['lang']}] Q: {str(s['prompt'])[:58]}{extra}\n"
                    f"                         GEN (len={s['final_len']}, +{s['total_ins']}/-{s['total_del']}/~{s['total_sub']}): "
                    f"{str(s['generated'])[:145]}",
                    flush=True,
                )

    epistemic_res = run_epistemic_need_analytics(model, tokenizer, val_records, clm_winner, pad_id, device, smoke=args.smoke)
    demos = run_mid_flight_top2_demo(model, tokenizer, clm_winner, CLM_CASES, pad_id, device)
    save_checkpoint_json(epistemic_res=epistemic_res, demos=demos)
    print(f"\n[Done] Plan E PoC 5 finished in {time.time() - t0:.1f}s. Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
