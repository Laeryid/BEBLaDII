"""Plan E — PoC 3: Parallel Gated CLM Attention (Negative RoPE) + RU/CS/EN + 10 000 Steps.

Key architectural upgrade over PoC 2:
  - Prompt contains ONLY clean `Q: <prompt>\nA:` (NO CLM text in prompt!).
  - CLM card `[CLM <relation>]: <value>` is encoded ONCE by frozen bottom layers
    0..split_layer-1 -> `h_clm` and injected via a PARALLEL gated cross-attention
    branch inside selected top layers `clm_layers = (12, 16, 20, 24)` BEFORE `MLP`:
        h' = h + SelfAttn(norm(h)) + tanh(alpha) * Attn_CLM(Q=norm(h), K,V=h_clm)
        h_out = h' + MLP(norm2(h'))
  - Zero extra base weights: `Attn_CLM` shares frozen `q/k/v/o_proj` and `q/k_norm`
    of layer L, adding only a tiny dedicated `LoRA_CLM (r=16)` + `mem_norm` +
    vector zero-init gate `alpha`.
  - Negative RoPE positions `[-M .. -1]` for `K_clm` so CLM sits strictly left of
    prompt `[0 .. L-1]` (`Context - Prompt - Answer`) without shifting canvas RoPE
    during Mid-Flight memory injection!
  - Expanded trilingual corpus: Russian (priority, 5000 QA + 50% synth),
    Czech (2500 QA + 8 diagnostic cases + 25% synth), English (2500 QA + 25% synth).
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
# 1. Trilingual Diagnostic Cases (RU + EN + CS) & Expanded Corpus
# =============================================================================

CLM_CASES: List[Dict[str, object]] = [
    # --- RUSSIAN (12 cases) ---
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
    # --- ENGLISH (10 cases) ---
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
    # --- CZECH (8 cases) ---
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

# Split indices for 30 cases: train 21 (9 RU + 7 EN + 5 CS), val 9 (3 RU + 3 EN + 3 CS)
VAL_CASE_IDS = {
    "cron_path", "mysql_utf8mb4", "systemd_env",         # 3 RU unseen
    "grpc_deadline", "linux_zombie", "s3_etag_multipart",  # 3 EN unseen
    "cs_ssh_perm", "cs_tls_expired", "cs_linux_fd",      # 3 CS unseen
}

TRAIN_SERVICES = [
    ("auth-api", "E_TOKEN_SKEW", "/etc/auth/jwt.yaml", "clock_skew_sec=30", "перезапусти redis", "restartuj redis", "restart redis"),
    ("billing-worker", "ERR_LOCK_TIMEOUT", "/etc/billing/db.ini", "lock_timeout=5s", "увеличь swap", "zvětši swap", "increase swap"),
    ("search-indexer", "ES_CIRCUIT_OPEN", "/etc/elastic/jvm.options", "Xmx4g", "очисти кэш браузера", "vymaž cache prohlížeče", "clear browser cache"),
    ("media-transcoder", "FF_PIPE_BROKEN", "/etc/media/ffmpeg.conf", "threads=4", "обнови драйвер звука", "aktualizuj ovladač zvuku", "update audio driver"),
    ("mail-relay", "SMTP_451_RATE", "/etc/postfix/main.cf", "anvil_rate_time_unit=60s", "переустанови curl", "přeinstaluj curl", "reinstall curl"),
    ("metrics-agent", "PROM_SCRAPE_OOM", "/etc/prom/scrape.yml", "sample_limit=5000", "удали /var/log", "smaž /var/log", "delete /var/log"),
    ("gateway-proxy", "UPSTREAM_504", "/etc/envoy/envoy.yaml", "idle_timeout=15s", "смени DNS на 1.1.1.1", "změň DNS na 1.1.1.1", "change DNS to 1.1.1.1"),
    ("queue-broker", "AMQP_PREFETCH_FULL", "/etc/rabbit/rabbitmq.conf", "consumer_timeout=30000", "добавь ядра CPU", "přidej jádra CPU", "add CPU cores"),
    ("cache-shard", "MEMC_SLAB_FULL", "/etc/memcached.conf", "slab_automove=1", "отключи firewall", "vypni firewall", "disable firewall"),
    ("sync-daemon", "INOTIFY_LIMIT", "/etc/sysctl.d/99-watch.conf", "max_user_watches=524288", "переформатируй ext4", "přeformátuj ext4", "reformat ext4"),
    ("etl-runner", "PARQUET_SCHEMA_ERR", "/opt/etl/schema.json", "coerce_int64=true", "отключи gzip", "vypni gzip", "disable gzip"),
    ("chat-socket", "WS_1006_ABNORMAL", "/etc/haproxy/haproxy.cfg", "timeout tunnel 3600s", "перезагрузи роутер", "restartuj router", "reboot router"),
    ("vector-store", "HNSW_EF_TOO_LOW", "/etc/qdrant/config.yaml", "ef_search=128", "уменьши batch_size", "sniž batch_size", "lower batch_size"),
    ("gpu-scheduler", "NCCL_RING_HANG", "/etc/nccl.conf", "NCCL_IB_DISABLE=1", "поменяй токенизатор", "vyměň tokenizér", "swap tokenizer"),
    ("backup-cron", "TAR_FILE_CHANGED", "/etc/backup/job.conf", "ignore_failed_read=1", "увеличь RAM", "přidej RAM", "add RAM"),
    ("cdn-edge", "VARNISH_503_FETCH", "/etc/varnish/default.vcl", "first_byte_timeout=30s", "сбрось SSH-ключи", "smaž SSH klíče", "reset SSH keys"),
    ("dns-forwarder", "SERVFAIL_EDNS", "/etc/unbound/unbound.conf", "edns-buffer-size=1232", "переустанови python", "přeinstaluj python", "reinstall python"),
    ("job-dispatcher", "CELERY_SOFT_LIMIT", "/etc/celery/app.py", "task_time_limit=600", "очисти ~/.cache", "vymaž ~/.cache", "clear ~/.cache"),
    ("ingress-ctrl", "ERR_HEADER_TOO_BIG", "/etc/nginx/conf.d/proxy.conf", "proxy_buffer_size=32k", "смени порт SSH", "změň port SSH", "change SSH port"),
    ("storage-gw", "MINIO_QUOTA_ERR", "/etc/minio/config.env", "MINIO_API_MAX=400", "отключи IPv4", "vypni IPv4", "disable IPv4"),
]

VAL_SERVICES = [
    ("ledger-node", "ERR_QUORUM_LOST", "/etc/ledger/raft.toml", "election_timeout_ms=1500", "очисти /tmp", "vymaž /tmp", "clear /tmp"),
    ("vision-infer", "ONNX_EP_FALLBACK", "/etc/vision/runtime.yaml", "intra_op_threads=6", "установи nginx", "nainstaluj nginx", "install nginx"),
    ("telemetry-sink", "CH_TOO_MANY_PARTS", "/etc/clickhouse/merge.xml", "parts_to_delay_insert=300", "проверь NTP", "zkontroluj NTP", "check NTP"),
    ("webhook-router", "TLS_HANDSHAKE_EOF", "/etc/caddy/Caddyfile", "tls_min_version=1.2", "добавь swap-файл", "přidej swap soubor", "add swap file"),
    ("build-runner", "CARGO_LOCK_BUSY", "/etc/ci/runner.toml", "concurrency=2", "смени шрифт консоли", "změň písmo konzole", "change terminal font"),
    ("audio-stream", "RTP_JITTER_DROP", "/etc/rtp/media.ini", "jitter_buffer_ms=80", "обнови BIOS", "aktualizuj BIOS", "update BIOS"),
]


def build_synthetic_clm_examples(
    services: Sequence[Tuple[str, str, str, str, str, str, str]],
    n_examples: int,
    rng: random.Random,
) -> List[Dict[str, object]]:
    out: List[Dict[str, object]] = []
    # Language weights: 50% RU, 25% CS, 25% EN
    lang_pool = ["ru", "ru", "cs", "en"]
    for _ in range(n_examples):
        svc, code, cfg, param, w_ru, w_cs, w_en = rng.choice(services)
        lang = rng.choice(lang_pool)
        mode = rng.choice(["from_empty_checklist", "from_empty_fact", "revise_pitfall", "revise_pitfall"])
        if lang == "ru":
            prompt = f"Сервис {svc} падает с ошибкой {code}. Что проверить?"
            wrong_fix = w_ru
            if mode == "from_empty_checklist":
                rel, mem = "checklist", f"Проверь конфиг {cfg} и параметр {param}."
                ans, draft = f"При ошибке {code} в {svc} открой {cfg} и проверь параметр {param}.", ""
            elif mode == "from_empty_fact":
                rel, mem = "fact", f"Ошибка {code} возникает из-за неверного {param} в файле {cfg}."
                ans, draft = f"Причина {code} — настройка {param} в {cfg}. Исправь это значение.", ""
            else:
                rel, mem = "pitfall", f"Это не лечится действием «{wrong_fix}». Нужен параметр {param} в {cfg}."
                draft = f"Для ошибки {code} в {svc} просто {wrong_fix}."
                ans = f"Не нужно {wrong_fix}: при {code} в {svc} исправь {param} в {cfg}."
        elif lang == "cs":
            prompt = f"Služba {svc} padá s chybou {code}. Co mám zkontrolovat?"
            wrong_fix = w_cs
            if mode == "from_empty_checklist":
                rel, mem = "checklist", f"Zkontroluj konfiguraci {cfg} a parametr {param}."
                ans, draft = f"Při chybě {code} ve službě {svc} otevři {cfg} a ověř parametr {param}.", ""
            elif mode == "from_empty_fact":
                rel, mem = "fact", f"Chybu {code} způsobuje špatná hodnota {param} v souboru {cfg}."
                ans, draft = f"Příčinou {code} je nastavení {param} v {cfg}. Uprav tuto hodnotu.", ""
            else:
                rel, mem = "pitfall", f"Nepomůže '{wrong_fix}'. Je potřeba opravit {param} v {cfg}."
                draft = f"Pro opravu {code} ve službě {svc} stačí {wrong_fix}."
                ans = f"Nedělej {wrong_fix}: u chyby {code} ve službě {svc} oprav {param} v {cfg}."
        else:
            prompt = f"Service {svc} crashes with {code}. What should I check?"
            wrong_fix = w_en
            if mode == "from_empty_checklist":
                rel, mem = "checklist", f"Inspect {cfg} and verify {param}."
                ans, draft = f"For {code} in {svc}, inspect {cfg} and check {param}.", ""
            elif mode == "from_empty_fact":
                rel, mem = "fact", f"{code} is triggered by misconfigured {param} inside {cfg}."
                ans, draft = f"{code} is caused by {param} in {cfg}. Update that setting.", ""
            else:
                rel, mem = "pitfall", f"Do not rely on '{wrong_fix}'. Fix {param} inside {cfg} instead."
                draft = f"To resolve {code} in {svc}, just try {wrong_fix}."
                ans = f"Avoid {wrong_fix}: for {code} in {svc}, fix {param} in {cfg}."

        out.append({
            "mode": mode, "lang": lang, "prompt": prompt, "relation": rel,
            "memory": mem, "draft": draft, "answer": ans,
            "keywords": [cfg, param],
            "wrong_keywords": [wrong_fix] if draft else [],
        })
    return out


BUILTIN_QA: List[Tuple[str, str, str]] = [
    # RU
    ("ru", "Что такое рекурсия в программировании?", "Рекурсия — это способ решения задачи, когда функция вызывает саму себя на более простой подзадаче до базового случая."),
    ("ru", "Зачем нужен индекс в базе данных?", "Индекс ускоряет поиск строк по столбцам, избавляя базу от полного сканирования таблицы, ценой дополнительной памяти."),
    ("ru", "Чем отличается TCP от UDP?", "TCP гарантирует доставку и порядок пакетов с подтверждением, а UDP отправляет датаграммы без установки соединения ради минимальной задержки."),
    ("ru", "Как работает сборщик мусора?", "Сборщик мусора автоматически находит в памяти объекты без ссылок из программы и освобождает занятое ими место."),
    ("ru", "Почему вода кипит при более низкой температуре в горах?", "На высоте атмосферное давление ниже, поэтому давление насыщенного пара воды сравнивается с внешним при меньшей температуре."),
    ("ru", "Что делает команда git rebase?", "Команда git rebase переносит коммиты текущей ветки поверх нового базового коммита, создавая линейную историю изменений."),
    # CS
    ("cs", "Co je to rekurze v programování?", "Rekurze je technika, při které funkce volá sama sebe nad menším podproblémem až do dosažení základní podmínky."),
    ("cs", "K čemu slouží index v databázi?", "Index zrychluje vyhledávání řádků podle sloupců bez nutnosti číst celou tabulku za cenu vyšší spotřeby paměti."),
    ("cs", "Jaký je rozdíl mezi TCP a UDP?", "TCP zajišťuje spolehlivé doručení a pořadí paketů, zatímco UDP posílá datagramy bez navázání spojení s nižší latencí."),
    ("cs", "Co dělá příkaz git rebase?", "Příkaz git rebase přesune commity aktuální větve nad nový základní commit a vytvoří lineární historii."),
    ("cs", "Proč voda v horách vře při nižší teplotě?", "Ve vyšší nadmořské výšce je nižší atmosférický tlak, takže tlak nasycené páry dosáhne okolního tlaku dříve."),
    ("cs", "Co je hashovací tabulka?", "Hashovací tabulka mapuje klíče na hodnoty pomocí hashovací funkce a umožňuje průměrné vyhledání v čase O(1)."),
    # EN
    ("en", "What is a hash table?", "A hash table maps keys to values using a hash function to compute array indices, giving O(1) average lookup and insertion."),
    ("en", "Why do transformers use positional encodings?", "Self-attention is permutation-invariant, so positional encodings inject token order information into hidden representations."),
    ("en", "What is the difference between a process and a thread?", "A process has its own isolated address space, whereas threads share memory inside their parent process."),
    ("en", "How does gradient clipping help training?", "Gradient clipping caps gradient norms before an optimizer step, preventing exploding updates and stabilizing training."),
]


def load_hf_trilingual_qa(max_ru: int = 5000, max_cs: int = 2500, max_en: int = 2500) -> List[Tuple[str, str, str]]:
    """Load short RU + CS + EN instruction Q&A pairs from HuggingFace streaming datasets."""
    pairs: List[Tuple[str, str, str]] = []
    try:
        from datasets import load_dataset

        def fetch_alpaca(repo_candidates: Sequence[str], lang: str, limit: int) -> int:
            for repo in repo_candidates:
                try:
                    ds = load_dataset(repo, split="train", streaming=True)
                    cnt = 0
                    for row in ds:
                        inp = (row.get("input") or "").strip()
                        inst = (row.get("instruction") or "").strip()
                        out = (row.get("output") or "").strip()
                        if inp or not inst or not out:
                            continue
                        if 10 <= len(inst) <= 140 and 18 <= len(out) <= 210 and "\n" not in out:
                            pairs.append((lang, inst, out))
                            cnt += 1
                            if cnt >= limit:
                                break
                    if cnt > 0:
                        print(f"[Data] Loaded {cnt} {lang.upper()} Q&A pairs from {repo}", flush=True)
                        return cnt
                except Exception as e:
                    print(f"[Data] {lang.upper()} dataset {repo} skipped: {e}", flush=True)
            return 0

        fetch_alpaca(["d0rj/alpaca-cleaned-ru", "IlyaGusev/ru_turbo_alpaca"], "ru", max_ru)
        fetch_alpaca(["pinzhenchen/alpaca-cleaned-cs", "saillab/alpaca-czech-cleaned"], "cs", max_cs)
        fetch_alpaca(["yahma/alpaca-cleaned"], "en", max_en)
    except Exception as e:
        print(f"[Data] `datasets` unavailable, using builtin Q&A only: {e}", flush=True)
    return pairs


# =============================================================================
# 2. Levenshtein Alignment & Noisy Draft Augmentation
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
        row_cur = dp[i]
        row_prev = dp[i - 1]
        for j in range(1, m + 1):
            c_diag = row_prev[j - 1] + (0 if si == dst[j - 1] else sub_cost)
            c_del = row_prev[j] + 1
            c_ins = row_cur[j - 1] + 1
            best = c_diag
            if c_del < best:
                best = c_del
            if c_ins < best:
                best = c_ins
            row_cur[j] = best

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
        keep_p = rng.uniform(0.35, 0.85)
        dup_p = rng.uniform(0.20, 0.45)
        sub_p = rng.uniform(0.08, 0.22)
        for idx, tok in enumerate(ans_ids):
            if rng.random() < keep_p:
                if rng.random() < sub_p:
                    src_pool = prefix_ids if (prefix_ids and rng.random() < 0.7) else ans_ids
                    out.append(int(rng.choice(src_pool)))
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
) -> EditSample:
    sc = 2 if rng.random() < 0.5 else 1
    z0, z1 = levenshtein_align(x0, x1, sub_cost=sc)
    t = rng.uniform(t_min, t_max)
    kappa = t
    w_t = min(1.0 / max(1.0 - kappa, 1e-4), w_cap)

    z_t = [b if rng.random() < kappa else a for a, b in zip(z0, z1)]
    x_t, ins_ops, del_ops, sub_ops = [], [], [], []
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

    return EditSample(x_t=x_t, t=t, w_t=w_t, target_len=max(len(x1), 1), ins_ops=ins_ops, del_ops=del_ops, sub_ops=sub_ops)


# =============================================================================
# 3. Parallel Gated CLM Attention (Weight-Sharing + LoRA_CLM + Negative RoPE)
# =============================================================================

def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rope_single(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, L, Dh], cos/sin: [B, L, Dh]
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


class SharedBaseLoRA(nn.Module):
    """Applies a frozen base nn.Linear (referenced without copying!) + tiny fp32 LoRA."""

    def __init__(self, base_linear: nn.Linear, r: int = 16, alpha: float = 32.0):
        super().__init__()
        # Store reference without re-registering duplicate parameters in state_dict
        self._base_ref = [base_linear]
        self.scaling = alpha / float(r)
        self.lora_A = nn.Parameter(torch.empty(r, base_linear.in_features, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base_linear.out_features, r, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = self._base_ref[0]
        out = base(x)
        delta = F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scaling
        return out + delta.to(out.dtype)


class ParallelCLMAttention(nn.Module):
    """Parallel gated CLM reader sharing layer-L Qwen3 weights + LoRA_CLM + Negative RoPE.

    Placed in parallel to `layer.self_attn` (BEFORE `layer.mlp`):
        h' = h + SelfAttn(norm(h)) + tanh(gate) * CLMAttn(Q=norm(h), K,V=mem_h)
    """

    def __init__(self, target_layer: nn.Module, d_model: int, n_heads: int, n_kv_heads: int, head_dim: int, clm_lora_r: int = 16):
        super().__init__()
        attn = target_layer.self_attn

        def unwrap(mod: nn.Module) -> nn.Linear:
            return mod.base if isinstance(mod, LoRALinear) else mod

        self.q_proj = SharedBaseLoRA(unwrap(attn.q_proj), r=clm_lora_r, alpha=clm_lora_r * 2.0)
        self.k_proj = SharedBaseLoRA(unwrap(attn.k_proj), r=clm_lora_r, alpha=clm_lora_r * 2.0)
        self.v_proj = SharedBaseLoRA(unwrap(attn.v_proj), r=clm_lora_r, alpha=clm_lora_r * 2.0)
        self.o_proj = SharedBaseLoRA(unwrap(attn.o_proj), r=clm_lora_r, alpha=clm_lora_r * 2.0)

        # Reference Qwen3 QK-Norm modules without duplicating them
        self._qk_norm_ref = [getattr(attn, "q_norm", None), getattr(attn, "k_norm", None)]
        self.mem_norm = nn.RMSNorm(d_model, eps=1e-6)
        self.gate = nn.Parameter(torch.zeros(d_model, dtype=torch.float32))

        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.n_rep = n_heads // n_kv_heads

    def forward(
        self,
        normed_q: torch.Tensor,          # [B, L_q, D] (already input_layernorm'd!)
        mem_h: torch.Tensor,             # [B, M, D] (frozen layer-12 CLM latents)
        pos_emb_q: Tuple[torch.Tensor, torch.Tensor],  # (cos, sin) for [0..L_q-1]
        pos_emb_k: Tuple[torch.Tensor, torch.Tensor],  # (cos, sin) for [-M..-1]
        mem_mask: torch.Tensor,          # [B, 1, 1, M] additive (0 / -inf)
        has_mem: torch.Tensor,           # [B, 1, 1] float (1.0 if sample has CLM else 0.0)
    ) -> torch.Tensor:
        bsz, l_q, _ = normed_q.shape
        m_len = mem_h.shape[1]
        dtype = normed_q.dtype

        mem_n = self.mem_norm(mem_h.float()).to(dtype)

        q = self.q_proj(normed_q).view(bsz, l_q, self.n_heads, self.head_dim)
        k = self.k_proj(mem_n).view(bsz, m_len, self.n_kv_heads, self.head_dim)
        v = self.v_proj(mem_n).view(bsz, m_len, self.n_kv_heads, self.head_dim)

        q_norm, k_norm = self._qk_norm_ref
        if q_norm is not None:
            q = q_norm(q)
        if k_norm is not None:
            k = k_norm(k)

        q = q.transpose(1, 2)  # [B, H, L_q, Dh]
        k = k.transpose(1, 2)  # [B, H_kv, M, Dh]
        v = v.transpose(1, 2)  # [B, H_kv, M, Dh]

        q = apply_rope_single(q, pos_emb_q[0].to(dtype), pos_emb_q[1].to(dtype))
        k = apply_rope_single(k, pos_emb_k[0].to(dtype), pos_emb_k[1].to(dtype))

        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=mem_mask, is_causal=False)
        ctx = ctx.transpose(1, 2).contiguous().view(bsz, l_q, self.n_heads * self.head_dim)
        out = self.o_proj(ctx)

        g = torch.tanh(self.gate).to(dtype).view(1, 1, -1)
        return out * g * has_mem.to(dtype)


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
    mask_top = torch.full((bsz, 1, seq_len, seq_len), neg_inf, device=device, dtype=dtype)
    tril = torch.tril(torch.ones((seq_len, seq_len), device=device, dtype=torch.bool))
    for b in range(bsz):
        vlen, plen = valid_lens[b], prefix_lens[b]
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


class SplitEditFlowCLMModel(nn.Module):
    """Split-Backbone Edit Flows + Parallel Gated CLM Branches with Negative RoPE."""

    def __init__(
        self,
        base_lm: Qwen3ForCausalLM,
        split_layer: int = 12,
        clm_layers: Sequence[int] = (12, 16, 20, 24),
        lora_r: int = 48,
        clm_lora_r: int = 16,
    ):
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

        for p in self.base_lm.parameters():
            p.requires_grad = False

        n_lora = 0
        for idx in range(self.split_layer, self.num_layers):
            layer = self.core.layers[idx]
            if hasattr(layer, "self_attn") and hasattr(layer.self_attn, "is_causal"):
                layer.self_attn.is_causal = False
            n_lora += inject_lora_into_layer(layer, r=lora_r, alpha=lora_r * 2.0)

        # Attach parallel gated CLM readers at selected top layers (sharing frozen base weights!)
        valid_clm = [idx for idx in clm_layers if self.split_layer <= idx < self.num_layers]
        self.clm_layer_set = set(valid_clm)
        self.clm_branches = nn.ModuleDict({
            str(idx): ParallelCLMAttention(
                self.core.layers[idx],
                d_model=self.d_model,
                n_heads=self.n_heads,
                n_kv_heads=self.n_kv_heads,
                head_dim=self.head_dim,
                clm_lora_r=clm_lora_r,
            )
            for idx in valid_clm
        })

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
        """Frozen causal bottom layers 0..split_layer-1 -> [B, L, D] fp32."""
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

    def build_mem_rope_and_mask(
        self, mem_h: torch.Tensor, mem_lens: Sequence[int], device: torch.device, dtype: torch.dtype
    ) -> Tuple[Tuple[torch.Tensor, torch.Tensor], torch.Tensor, torch.Tensor]:
        """Assign negative RoPE positions `[-M_b .. -1]` per sample so CLM sits strictly BEFORE prompt[0]!"""
        bsz, m_max, _ = mem_h.shape
        neg_inf = torch.finfo(dtype).min
        mem_pos = torch.zeros((bsz, m_max), dtype=torch.long, device=device)
        mem_mask = torch.full((bsz, 1, 1, m_max), neg_inf, dtype=dtype, device=device)
        has_mem = torch.zeros((bsz, 1, 1), dtype=torch.float32, device=device)

        for b, mlen in enumerate(mem_lens):
            if mlen > 0:
                mem_pos[b, :mlen] = torch.arange(-mlen, 0, device=device)
                mem_mask[b, 0, 0, :mlen] = 0.0
                has_mem[b, 0, 0] = 1.0
            else:
                # Safe dummy position 0 with 0.0 mask (multiplied by has_mem=0.0 at output -> exact 0)
                mem_pos[b, 0] = -1
                mem_mask[b, 0, 0, 0] = 0.0

        pos_emb_k = self.core.rotary_emb(mem_h.to(dtype), mem_pos)
        return pos_emb_k, mem_mask, has_mem

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        prefix_lens: Sequence[int],
        valid_lens: Sequence[int],
        t: torch.Tensor,
        mem_h: Optional[torch.Tensor] = None,       # [B, M, D] fp32 or None
        mem_lens: Optional[Sequence[int]] = None,
        return_mid: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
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

        # Precompute negative-RoPE & mask for CLM if active
        use_clm = (mem_h is not None) and (mem_lens is not None) and any(ml > 0 for ml in mem_lens)
        if use_clm:
            mem_h_d = mem_h.to(dtype)
            pos_emb_k, mem_mask, has_mem = self.build_mem_rope_and_mask(mem_h_d, mem_lens, device, dtype)

        # Inject time embedding on answer region only
        t_mid = self.time_mid(t).to(dtype)
        ans_mask = torch.zeros((bsz, seq_len, 1), device=device, dtype=dtype)
        for b in range(bsz):
            ans_mask[b, prefix_lens[b]:valid_lens[b], 0] = 1.0
        h = h.detach() + ans_mask * t_mid.unsqueeze(1)

        # Top bidirectional layers with parallel gated CLM injection BEFORE MLP
        for idx in range(self.split_layer, self.num_layers):
            layer = self.core.layers[idx]
            if use_clm and (idx in self.clm_layer_set):
                residual = h
                normed = layer.input_layernorm(h)
                attn_res = layer.self_attn(
                    hidden_states=normed,
                    attention_mask=mask_top,
                    position_ids=pos_ids,
                    position_embeddings=pos_emb,
                    use_cache=False,
                )
                attn_out = attn_res[0] if isinstance(attn_res, tuple) else attn_res
                clm_delta = self.clm_branches[str(idx)](
                    normed, mem_h_d, pos_emb_q=pos_emb, pos_emb_k=pos_emb_k, mem_mask=mem_mask, has_mem=has_mem
                )
                h = residual + attn_out + clm_delta
                # Native MLP digests fused (self_attn + clm_delta) immediately!
                residual = h
                h = residual + layer.mlp(layer.post_attention_layernorm(h))
            else:
                h = layer(
                    h, attention_mask=mask_top, position_ids=pos_ids, position_embeddings=pos_emb, use_cache=False
                )
                if isinstance(h, tuple):
                    h = h[0]

        h = self.core.norm(h).float()
        t_h = self.time_head(t)
        rates = self.rate_head(h, t_h)
        return h, rates, h_mid_out

    def clm_gate_stats(self) -> Dict[str, float]:
        return {
            f"L{k}": round(float(torch.tanh(br.gate.detach()).abs().mean().item()), 4)
            for k, br in self.clm_branches.items()
        }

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
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if h_pos.shape[0] == 0:
            return (
                torch.zeros(0, device=h_pos.device, dtype=torch.long),
                torch.zeros(0, device=h_pos.device, dtype=torch.float32),
                torch.zeros(0, device=h_pos.device, dtype=torch.float32),
            )
        proj = self.ins_proj if is_ins else self.sub_proj
        h_proj = proj(h_pos, t_vec.expand(h_pos.shape[0], -1))
        logits = F.linear(h_proj.to(self.lm_head.weight.dtype), self.lm_head.weight, self.lm_head.bias).float()
        probs_raw = F.softmax(logits, dim=-1)
        top1_prob = probs_raw.max(dim=-1).values
        entropy = -(probs_raw * torch.log(probs_raw.clamp_min(1e-9))).sum(dim=-1)
        if greedy or temperature <= 1e-4:
            return logits.argmax(dim=-1), entropy, top1_prob
        logits = logits / temperature
        sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
        cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        remove = cum_probs > top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        filtered = F.softmax(sorted_logits.masked_fill(remove, -1e9), dim=-1)
        sampled = torch.multinomial(filtered, num_samples=1).squeeze(-1)
        return sorted_idx.gather(-1, sampled.unsqueeze(-1)).squeeze(-1), entropy, top1_prob


# =============================================================================
# 4. Batch Loss & Parallel CLM Encoding
# =============================================================================

@torch.no_grad()
def encode_clm_batch(
    model: SplitEditFlowCLMModel,
    batch_mem_ids: List[List[int]],
    pad_id: int,
    device: torch.device,
) -> Tuple[Optional[torch.Tensor], List[int]]:
    """Encode CLM cards through frozen bottom layers 0..split_layer-1."""
    mem_lens = [len(m) for m in batch_mem_ids]
    max_m = max(mem_lens)
    if max_m == 0:
        return None, mem_lens
    bsz = len(batch_mem_ids)
    inp = torch.full((bsz, max_m), pad_id, dtype=torch.long, device=device)
    safe_lens = []
    for b, m in enumerate(batch_mem_ids):
        if m:
            inp[b, :len(m)] = torch.tensor(m, dtype=torch.long, device=device)
            safe_lens.append(len(m))
        else:
            safe_lens.append(1)
    mem_h = model.encode_bottom_latents(inp, safe_lens)
    return mem_h, mem_lens


def compute_edit_flow_batch_loss(
    model: SplitEditFlowCLMModel,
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

    mem_h, mem_lens = encode_clm_batch(model, batch_mem_ids, pad_id, device)
    t_tensor = torch.tensor([s.t for s in batch_samples], dtype=torch.float32, device=device)
    h, rates, _ = model.forward_hidden(input_ids, prefix_lens, valid_lens, t_tensor, mem_h=mem_h, mem_lens=mem_lens)
    t_h = model.time_head(t_tensor)

    total_rate_term = torch.zeros((), device=device, dtype=torch.float32)
    del_log_term = torch.zeros((), device=device, dtype=torch.float32)
    ins_h_l, ins_t_l, ins_tgt_l, ins_w_l, ins_lam_l = [], [], [], [], []
    sub_h_l, sub_t_l, sub_tgt_l, sub_w_l, sub_lam_l = [], [], [], [], []
    sum_li, sum_ld, sum_ls, n_pi, n_pm = 0.0, 0.0, 0.0, 0, 0

    for b, smp in enumerate(batch_samples):
        ans_start = prefix_lens[b]
        n_ans = len(smp.x_t)
        inv_len = 1.0 / float(smp.target_len)
        wt = smp.w_t * inv_len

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

        for gap_i, tgt_tok in smp.ins_ops:
            si = ans_start + gap_i
            ins_h_l.append(h[b, si]); ins_t_l.append(t_h[b]); ins_tgt_l.append(tgt_tok)
            ins_w_l.append(wt); ins_lam_l.append(rates[b, si, 0])

        for pos_i in smp.del_ops:
            si = ans_start + pos_i
            del_log_term = del_log_term - wt * torch.log(rates[b, si, 1] + 1e-6)

        for pos_i, tgt_tok in smp.sub_ops:
            si = ans_start + pos_i
            sub_h_l.append(h[b, si]); sub_t_l.append(t_h[b]); sub_tgt_l.append(tgt_tok)
            sub_w_l.append(wt); sub_lam_l.append(rates[b, si, 2])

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
# 5. Confidence-Guided Inference (One-Shot CLM Encoding + Reusable mem_h)
# =============================================================================

@torch.no_grad()
def edit_flow_generate(
    model: SplitEditFlowCLMModel,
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
    device: torch.device = torch.device("cpu"),
    seed: int = 42,
) -> Tuple[List[int], List[Dict[str, object]], Optional[torch.Tensor]]:
    model.eval()
    g = torch.Generator(device=device)
    g.manual_seed(seed)

    # Encode CLM card ONCE and reuse across all ~32 Edit Flows iterations!
    mem_h: Optional[torch.Tensor] = None
    mem_lens: Optional[List[int]] = None
    if mem_ids:
        mem_inp = torch.tensor([mem_ids], dtype=torch.long, device=device)
        mem_h = model.encode_bottom_latents(mem_inp, [len(mem_ids)])
        mem_lens = [len(mem_ids)]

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

        h, rates, h_mid = model.forward_hidden(
            input_ids, [ans_start], [len(seq)], t_tensor, mem_h=mem_h, mem_lens=mem_lens, return_mid=True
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
                toks_c, _, prob_c = model.predict_tokens_and_confidence(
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
            toks_sub, _, _ = model.predict_tokens_and_confidence(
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
# 6. Grassmannian Gr(8) CLM Index (Trilingual RU+EN+CS, Clean Symptom Slice)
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
    model: SplitEditFlowCLMModel, tokenizer, cases: Sequence[Dict[str, object]], device: torch.device
) -> Dict[str, object]:
    model.eval()
    raw = []
    for c in cases:
        ids = tokenizer.encode(str(c["symptom_train"]), add_special_tokens=False) or [0]
        h = model.encode_bottom_latents(torch.tensor([ids], dtype=torch.long, device=device), [len(ids)])[0]
        raw.append(h)
    mu = torch.cat(raw, dim=0).mean(dim=0, keepdim=True)
    keys = [subspace_basis(h - mu, k=8) for h in raw]

    hits = 0
    by_lang = {"ru": [0, 0], "en": [0, 0], "cs": [0, 0]}
    for idx, c in enumerate(cases):
        ids = tokenizer.encode(str(c["symptom_val"]), add_special_tokens=False) or [0]
        qh = model.encode_bottom_latents(torch.tensor([ids], dtype=torch.long, device=device), [len(ids)])[0] - mu
        best = max(range(len(keys)), key=lambda j: grassmann_hybrid_sim(subspace_basis(qh, 8), keys[j]))
        lg = str(c["lang"])
        by_lang[lg][1] += 1
        if best == idx:
            hits += 1
            by_lang[lg][0] += 1
    r1 = hits / max(len(cases), 1)
    lang_str = " ".join(f"{k.upper()}={v[0]}/{v[1]}" for k, v in by_lang.items())
    print(f"[CLM Gr(8) Trilingual Index] {len(keys)} cases on frozen L{model.split_layer}: Val R@1={r1:.3f} ({lang_str})", flush=True)
    return {"mu": mu, "keys": keys, "val_r1": round(r1, 4), "by_lang": by_lang}


# =============================================================================
# 7. Clean Prompt / CLM Formatting & Invariant Assertions
# =============================================================================

def format_prompt_only(prompt: str) -> str:
    return f"Q: {prompt}\nA:"


def format_clm_card(relation: str, memory: str) -> str:
    return f"[CLM {relation}]: {memory}"


def verify_invariants(model: SplitEditFlowCLMModel, device: torch.device) -> None:
    """Verify: (1) causal bottom, (2) bidir top, (3) zero CLM delta when off, (4) live gate grad when on."""
    model.eval()
    x1 = torch.tensor([[5, 6, 7, 8, 9, 10, 11, 12]], dtype=torch.long, device=device)
    x2 = x1.clone(); x2[0, -1] = 20
    t = torch.tensor([0.5], dtype=torch.float32, device=device)

    with torch.no_grad():
        h1, _, m1 = model.forward_hidden(x1, [3], [8], t, mem_h=None, mem_lens=None, return_mid=True)
        h2, _, m2 = model.forward_hidden(x2, [3], [8], t, mem_h=None, mem_lens=None, return_mid=True)
        # Also verify has_mem=0 produces IDENTICAL output to mem_h=None!
        dummy_mem = torch.randn((1, 4, model.d_model), device=device, dtype=torch.float32)
        h1_zero_mem, _, _ = model.forward_hidden(x1, [3], [8], t, mem_h=dummy_mem, mem_lens=[0])

    bot_diff = float((m1[0, 4] - m2[0, 4]).abs().max().item())
    top_diff = float((h1[0, 4] - h2[0, 4]).abs().max().item())
    off_diff = float((h1 - h1_zero_mem).abs().max().item())
    assert bot_diff < 1e-4, f"Bottom leaked future! {bot_diff}"
    assert top_diff > 1e-4, f"Top not bidirectional! {top_diff}"
    assert off_diff < 1e-5, f"Inactive CLM branch not zero! {off_diff}"

    # Verify non-zero gradient flows into zero-init gate on step 1!
    model.train()
    model.zero_grad(set_to_none=True)
    h_on, _, _ = model.forward_hidden(x1, [3], [8], t, mem_h=dummy_mem, mem_lens=[4])
    h_on.square().mean().backward()
    gate_grads = {k: float(br.gate.grad.abs().max().item()) for k, br in model.clm_branches.items()}
    assert all(v > 0.0 for v in gate_grads.values()), f"Dead CLM gate grad! {gate_grads}"
    model.zero_grad(set_to_none=True)

    print(
        f"[Invariants OK] bot_causal={bot_diff:.2e}, top_bidir={top_diff:.4f}, "
        f"clm_off_diff={off_diff:.2e}, gate_grads={gate_grads}",
        flush=True,
    )


# =============================================================================
# 8. Datasets, Evaluation & Mid-Flight Zero-Shift CLM Demo
# =============================================================================

def build_datasets(
    tokenizer, smoke: bool, rng: random.Random, max_ans_toks: int = 56
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    train_items, val_items = [], []

    for c in CLM_CASES:
        is_val = c["id"] in VAL_CASE_IDS
        if is_val:
            val_items.append({
                "mode": "case_empty", "lang": c["lang"], "prompt": c["symptom_val"],
                "relation": c["relation"], "memory": c["value"], "draft": "", "answer": c["answer"],
                "keywords": c["keywords"], "wrong_keywords": [],
            })
            val_items.append({
                "mode": "case_revise", "lang": c["lang"], "prompt": c["symptom_val"],
                "relation": c["relation"], "memory": c["value"], "draft": c["wrong_draft"], "answer": c["answer"],
                "keywords": c["keywords"], "wrong_keywords": c["wrong_keywords"],
            })
        else:
            train_items.append({
                "mode": "case_empty", "lang": c["lang"], "prompt": c["symptom_train"],
                "relation": c["relation"], "memory": c["value"], "draft": "", "answer": c["answer"],
                "keywords": c["keywords"], "wrong_keywords": [],
            })
            for _ in range(2):
                train_items.append({
                    "mode": "case_revise", "lang": c["lang"], "prompt": c["symptom_train"],
                    "relation": c["relation"], "memory": c["value"], "draft": c["wrong_draft"], "answer": c["answer"],
                    "keywords": c["keywords"], "wrong_keywords": c["wrong_keywords"],
                })

    train_items.extend(build_synthetic_clm_examples(TRAIN_SERVICES, 48 if smoke else 3500, rng))
    val_items.extend(build_synthetic_clm_examples(VAL_SERVICES, 12 if smoke else 72, rng))

    qa_pairs = list(BUILTIN_QA)
    if not smoke:
        qa_pairs.extend(load_hf_trilingual_qa(max_ru=5000, max_cs=2500, max_en=2500))
    rng.shuffle(qa_pairs)

    # Hold out 6 per language (RU/CS/EN) for balanced trilingual free_qa validation
    val_qa_counts = {"ru": 0, "cs": 0, "en": 0}
    target_val_qa = 1 if smoke else 6
    for lg, q, a in qa_pairs:
        rec = {
            "mode": "free_qa", "lang": lg, "prompt": q, "relation": None, "memory": None,
            "draft": "", "answer": a, "keywords": [], "wrong_keywords": [],
        }
        if val_qa_counts.get(lg, 0) < target_val_qa:
            val_items.append(rec)
            val_qa_counts[lg] = val_qa_counts.get(lg, 0) + 1
        else:
            train_items.append(rec)

    def encode_all(items: List[Dict[str, object]]) -> List[Dict[str, object]]:
        out = []
        for it in items:
            pref_ids = tokenizer.encode(format_prompt_only(str(it["prompt"])), add_special_tokens=False)
            mem_ids = (
                tokenizer.encode(format_clm_card(str(it["relation"]), str(it["memory"])), add_special_tokens=False)[:64]
                if (it["relation"] and it["memory"]) else []
            )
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

    tr_enc, va_enc = encode_all(train_items), encode_all(val_items)
    lang_cnt = {lg: sum(1 for r in tr_enc if r["lang"] == lg) for lg in ("ru", "cs", "en")}
    clm_cnt = sum(1 for r in tr_enc if r["mem_ids"])
    print(f"[Data] Train={len(tr_enc)} ({lang_cnt}, with_CLM={clm_cnt}), Val={len(va_enc)}", flush=True)
    return tr_enc, va_enc


def evaluate_model(
    model: SplitEditFlowCLMModel,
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
        for i in range(0, min(len(val_records), 80), bsz):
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

    # Pick balanced RU + CS + EN examples across all 3 modes (free_qa, clm_empty, clm_revise)
    per_lang = 1 if smoke else 2
    selected: List[Tuple[str, Dict[str, object]]] = []
    for grp in ("free_qa", "clm_empty", "clm_revise"):
        for lg in ("ru", "cs", "en"):
            cands = [
                r for r in val_records
                if r["lang"] == lg and (
                    (grp == "free_qa" and r["mode"] == "free_qa")
                    or (grp == "clm_empty" and r["mode"] != "free_qa" and not r["draft_ids"])
                    or (grp == "clm_revise" and r["mode"] != "free_qa" and bool(r["draft_ids"]))
                )
            ]
            for r in cands[:per_lang]:
                selected.append((grp, r))

    samples_out = []
    mem_copy_hits = mem_copy_tot = fix_hits = fix_tot = erase_hits = erase_tot = revise_dels = 0
    for idx, (grp, r) in enumerate(selected):
        canvas_out, trace, _ = edit_flow_generate(
            model, r["prefix_ids"], mem_ids=r["mem_ids"] if r["mem_ids"] else None,
            init_canvas=r["draft_ids"] if grp == "clm_revise" else [],
            steps=gen_steps, polish_steps=4, device=device, seed=100 + idx,
        )
        gen_txt = tokenizer.decode(canvas_out, skip_special_tokens=True).strip()
        low_gen = gen_txt.lower()
        t_del = sum(s["n_del"] for s in trace)
        if grp == "clm_empty":
            for kw in r["keywords"]:
                mem_copy_tot += 1
                if str(kw).lower() in low_gen:
                    mem_copy_hits += 1
        elif grp == "clm_revise":
            revise_dels += t_del
            for kw in r["keywords"]:
                fix_tot += 1
                if str(kw).lower() in low_gen:
                    fix_hits += 1
            for wkw in r["wrong_keywords"]:
                erase_tot += 1
                if str(wkw).lower() not in low_gen:
                    erase_hits += 1

        samples_out.append({
            "group": grp, "lang": r["lang"], "prompt": r["prompt"], "memory": r["memory"],
            "draft": r["draft"], "target": r["answer"], "generated": gen_txt,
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
        "revise_total_del": revise_dels,
        "clm_gates": model.clm_gate_stats(),
        "samples": samples_out,
    }


@torch.no_grad()
def run_mid_flight_parallel_clm_demo(
    model: SplitEditFlowCLMModel,
    tokenizer,
    clm_index: Dict[str, object],
    cases: Sequence[Dict[str, object]],
    device: torch.device,
) -> List[Dict[str, object]]:
    """Zero-RoPE-shift Mid-Flight Demo across RU, EN and CS unseen cases!"""
    print("\n[Exp 3C] Running Zero-Shift Parallel CLM Mid-Flight Demo (RU + EN + CS)...", flush=True)
    mu: torch.Tensor = clm_index["mu"]
    keys: List[torch.Tensor] = clm_index["keys"]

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

        # Phase 1: Parallel CLM branch OFF (mem_ids=None)
        draft_canvas, trace1, mid_latents = edit_flow_generate(
            model, pref_ids, mem_ids=None, init_canvas=[],
            steps=10, polish_steps=0, t_start=0.0, t_end=0.45, device=device, seed=2026 + case_idx,
        )
        draft_txt = tokenizer.decode(draft_canvas, skip_special_tokens=True).strip()

        # Slice CLEAN symptom latents from frozen layer 12 (excluding "Q: " and "\nA:" tags!)
        end_sym = max(q_prefix_len + 1, len(pref_ids) - a_suffix_len)
        sym_latents = mid_latents[q_prefix_len:end_sym]
        q_gr8 = subspace_basis(sym_latents - mu, k=8)
        best_idx = max(range(len(keys)), key=lambda j: grassmann_hybrid_sim(q_gr8, keys[j]))
        retrieved = cases[best_idx]

        # Phase 2: PROMPT IS UNCHANGED (zero RoPE shift!). Just activate Parallel CLM branch!
        mem_ids = tokenizer.encode(format_clm_card(str(retrieved["relation"]), str(retrieved["value"])), add_special_tokens=False)[:64]
        final_canvas, trace2, _ = edit_flow_generate(
            model, pref_ids, mem_ids=mem_ids, init_canvas=draft_canvas,
            steps=22, polish_steps=4, t_start=0.20, t_end=1.0, device=device, seed=3026 + case_idx,
        )
        final_txt = tokenizer.decode(final_canvas, skip_special_tokens=True).strip()

        snapshots = []
        t1_p = list(trace1[::3])
        if trace1 and t1_p[-1]["step"] != trace1[-1]["step"]:
            t1_p.append(trace1[-1])
        for s in t1_p:
            snapshots.append(f"[CLM=OFF s{s['step']:02d} t={s['t']:.2f} +{s['n_ins']}/-{s['n_del']}/~{s['n_sub']}] {tokenizer.decode(s['tokens'], skip_special_tokens=True).strip()}")
        t2_p = list(trace2[::4])
        if trace2 and t2_p[-1]["step"] != trace2[-1]["step"]:
            t2_p.append(trace2[-1])
        for s in t2_p:
            tag = "POLISH " if s["polish"] else "CLM=ON "
            snapshots.append(f"[{tag} s{s['step']:02d} t={s['t']:.2f} +{s['n_ins']}/-{s['n_del']}/~{s['n_sub']}] {tokenizer.decode(s['tokens'], skip_special_tokens=True).strip()}")

        demo = {
            "case_id": case["id"], "lang": case["lang"], "retrieved_id": retrieved["id"],
            "retrieval_correct": best_idx == case_idx, "prompt": prompt,
            "retrieved_card": {"relation": retrieved["relation"], "value": retrieved["value"]},
            "mid_draft": draft_txt, "final_after_clm": final_txt,
            "phase2_del": sum(s["n_del"] for s in trace2),
            "phase2_sub": sum(s["n_sub"] for s in trace2),
            "phase2_ins": sum(s["n_ins"] for s in trace2),
            "snapshots": snapshots,
        }
        demos.append(demo)
        print(
            f"\n  --- Demo [{case['lang'].upper()}] '{case['id']}' (CLM hit={demo['retrieval_correct']}, got='{retrieved['id']}', "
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

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        raw = text.encode("utf-8", errors="ignore")
        return [1 + (b % (self.vocab_size - 2)) for b in raw[:80]]

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        return bytes([(max(i - 1, 0) % 95) + 32 for i in ids]).decode("ascii", errors="ignore")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Plan E PoC 3: Parallel Gated CLM + RU/CS/EN + 10k steps")
    p.add_argument("--model-id", type=str, default="Qwen/Qwen3-0.6B")
    p.add_argument("--split-layer", type=int, default=12)
    p.add_argument("--lora-r", type=int, default=48)
    p.add_argument("--clm-lora-r", type=int, default=16)
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--eval-every", type=int, default=2000)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--noise-prob", type=float, default=0.45)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-json", type=str, default="exp_plan_e_poc3_results.json")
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

    print(f"[Plan E PoC 3] device={device}, base_dtype={base_dtype}, smoke={args.smoke}", flush=True)

    if args.smoke:
        cfg = Qwen3Config(
            vocab_size=512, hidden_size=64, intermediate_size=128,
            num_hidden_layers=6, num_attention_heads=4, num_key_value_heads=2,
            head_dim=16, max_position_embeddings=256,
        )
        base_lm = Qwen3ForCausalLM(cfg).to(device)
        tokenizer = DummySmokeTokenizer(vocab_size=512)
        vocab_size = 512
        split_layer, clm_layers, lora_r, clm_lora_r = 2, (2, 4), 8, 4
        total_steps, eval_every, batch_size, gen_steps = 12, 6, 4, 6
    else:
        print(f"[Plan E PoC 3] Loading {args.model_id}...", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(args.model_id)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        base_lm = AutoModelForCausalLM.from_pretrained(args.model_id, dtype=base_dtype).to(device)
        vocab_size = int(base_lm.config.vocab_size)
        split_layer = args.split_layer
        clm_layers = (12, 16, 20, 24)
        lora_r, clm_lora_r = args.lora_r, args.clm_lora_r
        total_steps, eval_every, batch_size, gen_steps = args.steps, args.eval_every, args.batch_size, 28

    pad_id = int(tokenizer.pad_token_id or 0)
    model = SplitEditFlowCLMModel(
        base_lm, split_layer=split_layer, clm_layers=clm_layers, lora_r=lora_r, clm_lora_r=clm_lora_r
    ).to(device)

    n_total = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_clm_train = sum(p.numel() for p in model.clm_branches.parameters() if p.requires_grad)
    print(
        f"[Model] total={n_total / 1e6:.2f}M, trainable={n_train / 1e6:.2f}M ({100.0 * n_train / n_total:.2f}%), "
        f"parallel_CLM_params={n_clm_train / 1e6:.2f}M across layers {sorted(model.clm_layer_set)}",
        flush=True,
    )

    verify_invariants(model, device)
    clm_index = build_gr8_clm_index(model, tokenizer, CLM_CASES, device)

    rng = random.Random(args.seed)
    train_records, val_records = build_datasets(tokenizer, smoke=args.smoke, rng=rng)

    # Give parallel CLM branch gates & adapters a slightly higher LR (2x) so gates open cleanly
    clm_param_ids = {id(p) for p in model.clm_branches.parameters() if p.requires_grad}
    base_trainable = [p for p in model.parameters() if p.requires_grad and id(p) not in clm_param_ids]
    clm_trainable = [p for p in model.clm_branches.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        [
            {"params": base_trainable, "lr": args.lr},
            {"params": clm_trainable, "lr": args.lr * 2.0},
        ],
        weight_decay=0.01,
    )
    all_trainable = base_trainable + clm_trainable
    warmup = max(2, min(300, total_steps // 20))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(total_steps - warmup, 1))
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    history = []
    running_loss, running_del_ops, running_n = 0.0, 0, 0
    step_t0 = time.time()
    log_every = max(1, min(500, eval_every // 2))

    print(f"\n[Exp 3B] Starting Parallel-CLM Edit Flows training for {total_steps} steps (bs={batch_size})...", flush=True)
    for step in range(1, total_steps + 1):
        model.train()
        batch_recs = [rng.choice(train_records) for _ in range(batch_size)]
        prefs = [r["prefix_ids"] for r in batch_recs]
        mems = [r["mem_ids"] for r in batch_recs]
        smps = []
        for r in batch_recs:
            x0 = r["draft_ids"]
            if not x0 and rng.random() < args.noise_prob:
                x0 = synthesize_noisy_canvas(r["ans_ids"], r["prefix_ids"], rng, vocab_size)
            smps.append(sample_edit_flow_state(x0, r["ans_ids"], rng))

        optimizer.zero_grad(set_to_none=True)
        loss, m = compute_edit_flow_batch_loss(model, prefs, mems, smps, pad_id, device)
        if not torch.isfinite(loss):
            print(f"[WARN] Non-finite loss at step {step}: {m}", flush=True)
            continue
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(all_trainable, 1.0).item())
        optimizer.step()
        scheduler.step()

        running_loss += m["loss"]; running_del_ops += m["n_del"]; running_n += 1

        if step % log_every == 0 or step == 1:
            sps = step / max(time.time() - step_t0, 1e-3)
            print(
                f"  step {step:5d}/{total_steps} | loss={running_loss / max(running_n, 1):.3f} | "
                f"ins@1/5={m['ins_acc1']:.2f}/{m['ins_acc5']:.2f} | sub@1={m['sub_acc1']:.2f} | "
                f"lam(i/d/s)={m['lam_ins']:.2f}/{m['lam_del']:.2f}/{m['lam_sub']:.2f} | "
                f"del={running_del_ops / max(running_n, 1):.1f} | gates={model.clm_gate_stats()} | {sps:.2f} st/s",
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
            print(
                f"\n[EVAL step {step}] val_loss={ev['val_ef_loss']:.3f} | "
                f"ins@1/5={ev['val_ins_acc1']:.3f}/{ev['val_ins_acc5']:.3f} | "
                f"sub@1/5={ev['val_sub_acc1']:.3f}/{ev['val_sub_acc5']:.3f} | "
                f"lam_del={ev['val_lam_del']:.3f} | mem_copy={ev['mem_copy_rate']:.2f} | "
                f"fix_hit={ev['fix_hit_rate']:.2f} | erase={ev['wrong_erase_rate']:.2f} | "
                f"rev_dels={ev['revise_total_del']} | gates={ev['clm_gates']}",
                flush=True,
            )
            for s in ev["samples"]:
                print(
                    f"    [{s['group']:10s}|{s['lang']}] Q: {str(s['prompt'])[:60]}\n"
                    f"                    GEN (len={s['final_len']}, +{s['total_ins']}/-{s['total_del']}/~{s['total_sub']}): "
                    f"{str(s['generated'])[:150]}",
                    flush=True,
                )

    demos = run_mid_flight_parallel_clm_demo(model, tokenizer, clm_index, CLM_CASES, device)

    elapsed = time.time() - t0
    results = {
        "config": {
            "model_id": "dummy-smoke-qwen3" if args.smoke else args.model_id,
            "split_layer": model.split_layer,
            "clm_layers": sorted(model.clm_layer_set),
            "lora_r": lora_r,
            "clm_lora_r": clm_lora_r,
            "steps": total_steps,
            "batch_size": batch_size,
            "lr": args.lr,
            "total_params_M": round(n_total / 1e6, 2),
            "trainable_params_M": round(n_train / 1e6, 2),
            "parallel_clm_params_M": round(n_clm_train / 1e6, 2),
            "elapsed_sec": round(elapsed, 1),
        },
        "clm_gr8_val_r1": clm_index["val_r1"],
        "clm_gr8_by_lang": clm_index["by_lang"],
        "eval_history": history,
        "mid_flight_demos": demos,
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Done] Plan E PoC 3 finished in {elapsed:.1f}s. Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
