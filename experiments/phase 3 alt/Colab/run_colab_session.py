"""
Локальный CLI-лаунчер коротких сессий обучения BEBLaDII Phase 3 Alt v2 на Google Colab
через `google-colab-cli` (без браузера и без ручной возни с блокнотами).

Гарантирует остановку VM (`colab stop`) в блоке `finally`, чтобы не сжигать Compute Units в простое.

Примеры запуска:
  # 1) Быстрая проверка L4 + GCS + датасетов (1–2 минуты, без обучения):
  .venv\\Scripts\\python.exe "experiments\\phase 3 alt\\Colab\\run_colab_session.py" --gpu L4 --check-only

  # 2) Smoke-тест (2 шага обучения на L4 без записи в GCS):
  .venv\\Scripts\\python.exe "experiments\\phase 3 alt\\Colab\\run_colab_session.py" --gpu L4 --smoke-test

  # 3) Боевая короткая сессия на L4 (95 минут, профиль safe, резюм с последнего чекпоинта в GCS):
  .venv\\Scripts\\python.exe "experiments\\phase 3 alt\\Colab\\run_colab_session.py" --gpu L4 --profile safe --max-session-minutes 95 --save-every 250
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import List


COLAB_DIR = Path(__file__).resolve().parent
ALT_DIR = COLAB_DIR.parent
PROJECT_ROOT = ALT_DIR.parents[1]
COLAB_EXE = PROJECT_ROOT / ".venv" / "Scripts" / "colab.exe"
REMOTE_RUNNER = COLAB_DIR / "colab_remote_train.py"
LOCAL_TRAIN_SCRIPT = ALT_DIR / "train_phase3_alt.py"
LOCAL_DISC_SCRIPT = ALT_DIR / "latent_discriminator.py"
LOCAL_VOCAB_SCRIPT = ALT_DIR / "vocab_optim.py"
LOCAL_PHASE3_SCRIPT = PROJECT_ROOT / "experiments" / "phase 3" / "train_phase3.py"
GCP_SA_LOCAL = PROJECT_ROOT / ".keys" / "gcp_sa.json"
WANDB_KEY_CANDIDATES = [
    PROJECT_ROOT / ".keys" / "wandb_key.txt",
    PROJECT_ROOT / "wandb_key.txt",
]


def _colab_cmd(auth: str, *args: str) -> List[str]:
    exe = str(COLAB_EXE) if COLAB_EXE.exists() else "colab"
    return [exe, f"--auth={auth}", *args]


def _run(cmd: List[str], check: bool = True) -> int:
    print(f"[Launcher] $ {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd)
    if check and res.returncode != 0:
        raise RuntimeError(f"Команда завершилась с кодом {res.returncode}: {' '.join(cmd)}")
    return res.returncode


def _attach_existing_session(session_name: str, target_gpu: str, auth: str) -> str:
    """Привязывает уже открытую в браузере активную Colab-сессию нужного GPU к colab-cli store."""
    from colab_cli.auth import AuthProvider
    from colab_cli.client import Shape
    from colab_cli.common import state
    from colab_cli.state import SessionState

    state.auth_provider = AuthProvider.OAUTH2 if auth == "oauth2" else AuthProvider.ADC
    sessions, assignments = state.sync_sessions()
    if not assignments:
        raise RuntimeError("На сервере Colab не найдено ни одной активной сессии для --attach-existing.")

    want = target_gpu.strip().upper()
    matches = [a for a in assignments if str(getattr(a.accelerator, "value", a.accelerator)).upper() == want]
    if not matches:
        avail = [
            f"{a.endpoint}({getattr(a.accelerator, 'value', a.accelerator)})"
            for a in assignments
        ]
        raise RuntimeError(
            f"На сервере Colab нет активной сессии с GPU={want}. Найдены: {avail}"
        )

    target = matches[0]
    for existing_name, s in sessions.items():
        if s.endpoint == target.endpoint:
            print(
                f"[Launcher] Найдена уже привязанная сессия '{existing_name}' "
                f"({target.endpoint}, GPU={want}).",
                flush=True,
            )
            return existing_name

    machine_shape = (
        Shape.HIGH_RAM.name if target.machine_shape == Shape.HIGH_RAM else Shape.STANDARD.name
    )
    new_state = SessionState(
        name=session_name,
        token=target.runtime_proxy_info.token,
        url=target.runtime_proxy_info.url,
        endpoint=target.endpoint,
        token_expires_at=target.runtime_proxy_info.expires_at(),
        variant=target.variant.name,
        accelerator=str(getattr(target.accelerator, "value", target.accelerator)),
        machine_shape=machine_shape,
    )
    state.store.add(new_state)
    print(
        f"[Launcher] Привязана активная браузерная сессия Colab '{session_name}' -> "
        f"endpoint={target.endpoint} (GPU={want}, shape={machine_shape}).",
        flush=True,
    )
    return session_name


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Zero-UI Colab CLI launcher for BEBLaDII Phase 3 Alt v2")
    p.add_argument("--gpu", type=str, default="L4", choices=["T4", "L4", "A100", "H100", "G4"])
    p.add_argument("--fallback-gpu", type=str, default="", choices=["", "T4", "L4", "A100", "H100", "G4"])
    p.add_argument("--assign-retries", type=int, default=1, help="Сколько раз пробовать выделить основной GPU при 503")
    p.add_argument("--assign-backoff-sec", type=float, default=30.0, help="Начальная пауза (сек) перед повтором; удваивается каждый раз")
    p.add_argument("--assign-max-backoff-sec", type=float, default=600.0, help="Потолок паузы между ретраями выделения GPU (сек), 0 = без ограничения")
    p.add_argument("--auth", type=str, default="oauth2", choices=["oauth2", "adc"])
    p.add_argument("--session", type=str, default="", help="Имя сессии Colab (по умолчанию генерируется)")
    p.add_argument("--profile", type=str, default="safe", choices=["safe", "control"])
    p.add_argument("--branch", type=str, default="")
    p.add_argument("--max-steps", type=int, default=20000)
    p.add_argument("--max-session-minutes", type=float, default=95.0)
    p.add_argument("--save-every", type=int, default=250)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--eval-batches", type=int, default=16)
    p.add_argument("--dataset-phase", type=str, default="phase2", choices=["phase2", "phase3"])
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--grad-accum-steps", type=int, default=4)
    p.add_argument("--muon-lr", type=float, default=1e-3)
    p.add_argument("--adamw-lr", type=float, default=3e-4)
    p.add_argument("--dca-lr", type=float, default=1.5e-3)
    p.add_argument("--lr-schedule", type=str, default="cosine", choices=["cosine", "constant"])
    p.add_argument("--ce-weight", type=float, default=0.05)
    p.add_argument("--ce-t-max", type=float, default=0.70)
    p.add_argument("--ce-t-power", type=float, default=1.5)
    p.add_argument("--ce-t-norm-mode", type=str, default="w_sw", choices=["w_sw", "w_tok"])
    p.add_argument("--ce-batch-fraction", type=float, default=0.5)
    p.add_argument("--ce-on-rollout", action="store_true")
    p.add_argument("--rollout-prob", type=float, default=0.35)
    p.add_argument("--rollout-mode", type=str, default="multistep_ode", choices=["twostep_radar", "multistep_ode"])
    p.add_argument("--rollout-warmup-max", type=int, default=5)
    p.add_argument("--rollout-train-steps-max", type=int, default=4)
    p.add_argument("--rollout-t-start-min", type=float, default=0.60)
    p.add_argument("--rollout-t-start-max", type=float, default=0.95)
    p.add_argument("--rollout-pure-noise-prob", type=float, default=0.25)
    p.add_argument("--noise-schedule", type=str, default="gan_split", choices=["high_noise", "balanced", "structured", "gan_split"])
    p.add_argument("--cell-t-jitter", type=float, default=0.55)
    p.add_argument("--cell-t-crystal-prob", type=float, default=0.04)
    p.add_argument("--gan-disc-type", type=str, default="latent_patch", choices=["projected_token", "latent_patch"])
    p.add_argument("--gan-prob", type=float, default=0.0)
    p.add_argument("--gan-disc-prob", type=float, default=1.0)
    p.add_argument("--gan-start-step", type=int, default=0)
    p.add_argument("--gan-disc-warmup", type=int, default=200)
    p.add_argument("--gan-g-weight", type=float, default=0.15)
    p.add_argument("--gan-geo-weight", type=float, default=0.05)
    p.add_argument("--gan-batch-size", type=int, default=4)
    p.add_argument("--gan-ode-steps", type=str, default="1")
    p.add_argument("--gan-disc-lr", type=float, default=2e-4)
    p.add_argument("--gan-r1-gamma", type=float, default=2.0)
    p.add_argument("--gan-r1-interval", type=int, default=8)
    p.add_argument("--gan-input-noise", type=float, default=0.05)
    p.add_argument("--gan-adaptive-d", type=int, default=1)
    p.add_argument("--gan-d-target-low", type=float, default=0.65)
    p.add_argument("--gan-d-target-high", type=float, default=0.80)
    p.add_argument("--gan-d-gate-high", type=float, default=0.88)
    p.add_argument("--gan-d-min-lr-mult", type=float, default=0.05)
    p.add_argument("--gan-grad-balance", type=float, default=0.40)
    p.add_argument("--gan-t-start-min", type=float, default=1.00)
    p.add_argument("--gan-t-start-max", type=float, default=1.00)
    p.add_argument("--gan-t-curriculum-steps", type=int, default=0)
    p.add_argument("--gan-cfg-scales", type=str, default="1.0,2.0")
    p.add_argument("--gan-metric-gate", type=int, default=1)
    p.add_argument("--gan-gate-wrong", type=float, default=0.72)
    p.add_argument("--gan-gate-mix", type=float, default=0.75)
    p.add_argument("--gan-gate-shuf", type=float, default=0.60)
    p.add_argument("--gan-gate-rep", type=float, default=0.80)
    p.add_argument("--gan-gate-streak", type=int, default=10)
    p.add_argument("--gan-gate-ramp", type=int, default=100)
    p.add_argument("--gan-ms-weight", type=float, default=0.15)
    p.add_argument("--gan-ms-target", type=float, default=0.35)
    p.add_argument("--gan-freeze-high", type=float, default=0.85)
    p.add_argument("--gan-unfreeze-low", type=float, default=0.70)
    p.add_argument("--gan-max-pause-steps", type=int, default=150)
    p.add_argument("--gan-radar-weight", type=float, default=0.05)
    p.add_argument("--gan-radar-target", type=float, default=0.05)
    p.add_argument("--gan-loss-type", type=str, default="rp_hinge", choices=["rp_softplus", "rp_hinge"])
    p.add_argument("--gan-hinge-margin", type=float, default=2.0)
    p.add_argument("--gan-twostep-prob", type=float, default=0.40)
    p.add_argument("--gan-twostep-t-min", type=float, default=0.50)
    p.add_argument("--gan-twostep-t-max", type=float, default=0.85)
    p.add_argument("--concept-swap-prob", type=float, default=0.25)
    p.add_argument("--concept-swap-min-frac", type=float, default=0.05)
    p.add_argument("--concept-swap-max-frac", type=float, default=0.25)
    p.add_argument("--concept-swap-t-min", type=float, default=0.35)
    p.add_argument("--concept-swap-t-max", type=float, default=0.85)
    p.add_argument("--ao-eb-gamma", type=float, default=0.50)
    p.add_argument("--ao-eb-max-gap", type=float, default=0.35)
    p.add_argument("--ao-eb-metric", type=str, default="ent", choices=["ent", "radar"])
    p.add_argument("--ao-max-waves", type=int, default=8)
    p.add_argument("--gan-reset-disc", action="store_true")
    p.add_argument("--gan-latent-dim", type=int, default=384)
    p.add_argument("--gan-latent-heads", type=int, default=6)
    p.add_argument("--gan-latent-ff", type=int, default=1024)
    p.add_argument("--gan-latent-layers", type=int, default=6)
    p.add_argument("--gan-latent-prompt-layers", type=int, default=2)
    p.add_argument("--resume-ckpt", type=str, default="auto")
    p.add_argument("--init-from-ema", action="store_true")
    p.add_argument("--gcs-dir", type=str, default="")
    p.add_argument("--wandb", type=str, default="auto", choices=["auto", "online", "disabled"])
    p.add_argument("--wandb-name", type=str, default="")
    p.add_argument("--no-gcs", action="store_true")
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--check-only", action="store_true")
    p.add_argument("--no-sync-local-script", action="store_true", help="Не заливать локальный train_phase3_alt.py поверх git")
    p.add_argument("--reuse", action="store_true", help="Подключиться к уже существующей сессии --session без colab new")
    p.add_argument("--attach-existing", action="store_true", help="Прицепиться к уже открытой в браузере Colab-сессии с нужным --gpu")
    p.add_argument("--keep", action="store_true", help="НЕ останавливать Colab VM после завершения (осторожно: жжёт CU!)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    session_name = args.session.strip() or f"bebladii-p3a-{int(time.time()) % 100000}"

    if not REMOTE_RUNNER.exists():
        raise FileNotFoundError(f"Не найден {REMOTE_RUNNER}")
    if not GCP_SA_LOCAL.exists():
        print(f"[Launcher Warning] Не найден {GCP_SA_LOCAL} — доступ к GCS в Colab может не работать.", flush=True)

    print(f"=== Старт Colab-сессии '{session_name}' (GPU={args.gpu}, profile={args.profile}) ===", flush=True)
    created = bool(args.reuse)
    try:
        # 1. Выделяем GPU VM (или привязываем активную / переиспользуем при --attach-existing / --reuse)
        if args.attach_existing:
            session_name = _attach_existing_session(session_name, args.gpu, args.auth)
            created = True
        elif not args.reuse:
            retries = max(1, int(args.assign_retries))
            gpu_plan = [args.gpu] * retries
            if args.fallback_gpu and args.fallback_gpu != args.gpu:
                gpu_plan.append(args.fallback_gpu)
            for idx, target_gpu in enumerate(gpu_plan, start=1):
                print(f"[Launcher] Попытка выделения GPU {idx}/{len(gpu_plan)}: {target_gpu}", flush=True)
                rc = _run(_colab_cmd(args.auth, "new", "-s", session_name, "--gpu", target_gpu), check=False)
                if rc == 0:
                    created = True
                    if target_gpu != args.gpu:
                        print(f"[Launcher] Переключились на fallback GPU={target_gpu}.", flush=True)
                    break
                if idx < len(gpu_plan):
                    next_gpu = gpu_plan[idx]
                    wait_s = max(5.0, float(args.assign_backoff_sec) * (2 ** (idx - 1)))
                    if float(args.assign_max_backoff_sec) > 0.0:
                        wait_s = min(wait_s, float(args.assign_max_backoff_sec))
                    print(
                        f"[Launcher] Не удалось выделить {target_gpu} (код {rc}), "
                        f"следующая попытка ({next_gpu}) через {wait_s:.0f} сек...",
                        flush=True,
                    )
                    time.sleep(wait_s)
            if not created:
                raise RuntimeError(f"Не удалось выделить Colab VM (пробовали: {gpu_plan}).")

        # 2. Загружаем секреты и скрипты на VM (без утечки ключей в аргументы/логи)
        if GCP_SA_LOCAL.exists():
            _run(_colab_cmd(args.auth, "upload", "-s", session_name, str(GCP_SA_LOCAL), "/tmp/gcp_sa.json"))
        if args.wandb != "disabled":
            wandb_file = next((p for p in WANDB_KEY_CANDIDATES if p.exists()), None)
            if wandb_file is not None:
                _run(_colab_cmd(args.auth, "upload", "-s", session_name, str(wandb_file), "/tmp/wandb_key.txt"))
        _run(_colab_cmd(args.auth, "upload", "-s", session_name, str(REMOTE_RUNNER), "/content/colab_remote_train.py"))
        if not args.no_sync_local_script:
            for local_py, remote_tmp in (
                (LOCAL_TRAIN_SCRIPT, "/tmp/train_phase3_alt_override.py"),
                (LOCAL_DISC_SCRIPT, "/tmp/latent_discriminator_override.py"),
                (LOCAL_VOCAB_SCRIPT, "/tmp/vocab_optim_override.py"),
                (LOCAL_PHASE3_SCRIPT, "/tmp/train_phase3_override.py"),
            ):
                if local_py.exists():
                    _run(_colab_cmd(args.auth, "upload", "-s", session_name, str(local_py), remote_tmp))

        # 3. Формируем аргументы удалённого запуска
        remote_argv: List[str] = [
            "python3",
            "/content/colab_remote_train.py",
            "--profile",
            args.profile,
            "--max-steps",
            str(args.max_steps),
            "--max-session-minutes",
            str(args.max_session_minutes),
            "--save-every",
            str(args.save_every),
            "--eval-every",
            str(args.eval_every),
            "--batch-size",
            str(args.batch_size),
            "--grad-accum-steps",
            str(args.grad_accum_steps),
            "--muon-lr",
            str(args.muon_lr),
            "--adamw-lr",
            str(args.adamw_lr),
            "--dca-lr",
            str(args.dca_lr),
            "--lr-schedule",
            args.lr_schedule,
            "--ce-weight",
            str(args.ce_weight),
            "--ce-t-max",
            str(args.ce_t_max),
            "--ce-t-power",
            str(args.ce_t_power),
            "--ce-t-norm-mode",
            args.ce_t_norm_mode,
            "--ce-batch-fraction",
            str(args.ce_batch_fraction),
            "--rollout-prob",
            str(args.rollout_prob),
            "--rollout-mode",
            args.rollout_mode,
            "--rollout-warmup-max",
            str(args.rollout_warmup_max),
            "--rollout-train-steps-max",
            str(args.rollout_train_steps_max),
            "--rollout-t-start-min",
            str(args.rollout_t_start_min),
            "--rollout-t-start-max",
            str(args.rollout_t_start_max),
            "--rollout-pure-noise-prob",
            str(args.rollout_pure_noise_prob),
            "--noise-schedule",
            args.noise_schedule,
            "--cell-t-jitter",
            str(args.cell_t_jitter),
            "--cell-t-crystal-prob",
            str(args.cell_t_crystal_prob),
            "--gan-disc-type",
            args.gan_disc_type,
            "--gan-prob",
            str(args.gan_prob),
            "--gan-disc-prob",
            str(args.gan_disc_prob),
            "--gan-start-step",
            str(args.gan_start_step),
            "--gan-disc-warmup",
            str(args.gan_disc_warmup),
            "--gan-g-weight",
            str(args.gan_g_weight),
            "--gan-geo-weight",
            str(args.gan_geo_weight),
            "--gan-batch-size",
            str(args.gan_batch_size),
            "--gan-ode-steps",
            str(args.gan_ode_steps),
            "--gan-disc-lr",
            str(args.gan_disc_lr),
            "--gan-r1-gamma",
            str(args.gan_r1_gamma),
            "--gan-r1-interval",
            str(args.gan_r1_interval),
            "--gan-input-noise",
            str(args.gan_input_noise),
            "--gan-adaptive-d",
            str(args.gan_adaptive_d),
            "--gan-d-target-low",
            str(args.gan_d_target_low),
            "--gan-d-target-high",
            str(args.gan_d_target_high),
            "--gan-d-gate-high",
            str(args.gan_d_gate_high),
            "--gan-d-min-lr-mult",
            str(args.gan_d_min_lr_mult),
            "--gan-grad-balance",
            str(args.gan_grad_balance),
            "--gan-t-start-min",
            str(args.gan_t_start_min),
            "--gan-t-start-max",
            str(args.gan_t_start_max),
            "--gan-t-curriculum-steps",
            str(args.gan_t_curriculum_steps),
            "--gan-cfg-scales",
            str(args.gan_cfg_scales),
            "--gan-metric-gate",
            str(args.gan_metric_gate),
            "--gan-gate-wrong",
            str(args.gan_gate_wrong),
            "--gan-gate-mix",
            str(args.gan_gate_mix),
            "--gan-gate-shuf",
            str(args.gan_gate_shuf),
            "--gan-gate-rep",
            str(args.gan_gate_rep),
            "--gan-gate-streak",
            str(args.gan_gate_streak),
            "--gan-gate-ramp",
            str(args.gan_gate_ramp),
            "--gan-ms-weight",
            str(args.gan_ms_weight),
            "--gan-ms-target",
            str(args.gan_ms_target),
            "--gan-freeze-high",
            str(args.gan_freeze_high),
            "--gan-unfreeze-low",
            str(args.gan_unfreeze_low),
            "--gan-max-pause-steps",
            str(args.gan_max_pause_steps),
            "--gan-radar-weight",
            str(args.gan_radar_weight),
            "--gan-radar-target",
            str(args.gan_radar_target),
            "--gan-loss-type",
            str(args.gan_loss_type),
            "--gan-hinge-margin",
            str(args.gan_hinge_margin),
            "--gan-twostep-prob",
            str(args.gan_twostep_prob),
            "--gan-twostep-t-min",
            str(args.gan_twostep_t_min),
            "--gan-twostep-t-max",
            str(args.gan_twostep_t_max),
            "--concept-swap-prob",
            str(args.concept_swap_prob),
            "--concept-swap-min-frac",
            str(args.concept_swap_min_frac),
            "--concept-swap-max-frac",
            str(args.concept_swap_max_frac),
            "--concept-swap-t-min",
            str(args.concept_swap_t_min),
            "--concept-swap-t-max",
            str(args.concept_swap_t_max),
            "--ao-eb-gamma",
            str(args.ao_eb_gamma),
            "--ao-eb-max-gap",
            str(args.ao_eb_max_gap),
            "--ao-eb-metric",
            str(args.ao_eb_metric),
            "--ao-max-waves",
            str(args.ao_max_waves),
            "--gan-latent-dim",
            str(args.gan_latent_dim),
            "--gan-latent-heads",
            str(args.gan_latent_heads),
            "--gan-latent-ff",
            str(args.gan_latent_ff),
            "--gan-latent-layers",
            str(args.gan_latent_layers),
            "--gan-latent-prompt-layers",
            str(args.gan_latent_prompt_layers),
            "--eval-batches",
            str(args.eval_batches),
            "--dataset-phase",
            args.dataset_phase,
            "--resume-ckpt",
            args.resume_ckpt,
            "--wandb",
            args.wandb,
        ]
        if args.branch:
            remote_argv += ["--branch", args.branch]
        if args.gcs_dir:
            remote_argv += ["--gcs-dir", args.gcs_dir]
        if args.wandb_name:
            remote_argv += ["--wandb-name", args.wandb_name]
        if args.init_from_ema:
            remote_argv.append("--init-from-ema")
        if args.gan_reset_disc:
            remote_argv.append("--gan-reset-disc")
        if args.ce_on_rollout:
            remote_argv.append("--ce-on-rollout")
        if args.no_gcs:
            remote_argv.append("--no-gcs")
        if args.smoke_test:
            remote_argv.append("--smoke-test")
        if args.check_only:
            remote_argv.append("--check-only")

        # Запускаем через Python-обёртку в colab exec, чтобы получать live-стрим stdout/stderr и корректный exit code
        exec_snippet = (
            "import subprocess\n"
            f"cmd = {remote_argv!r}\n"
            "proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)\n"
            "for line in proc.stdout:\n"
            "    print(line, end='', flush=True)\n"
            "rc = proc.wait()\n"
            "if rc != 0:\n"
            "    raise RuntimeError(f'colab_remote_train.py exited with code {rc}')\n"
        )
        print(f"[Launcher] Запуск обучения в сессии '{session_name}'...", flush=True)
        proc = subprocess.run(
            _colab_cmd(args.auth, "exec", "-s", session_name, "--timeout", "1800"),
            input=exec_snippet,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Удалённый запуск завершился с кодом {proc.returncode}")
        print(f"=== Сессия '{session_name}' успешно завершена ===", flush=True)
    finally:
        if created and not args.keep:
            print(f"[Launcher] Останавливаю VM '{session_name}' (освобождение Compute Units)...", flush=True)
            _run(_colab_cmd(args.auth, "stop", "-s", session_name), check=False)
        elif created and args.keep:
            print(f"[Launcher] ВНИМАНИЕ: VM '{session_name}' оставлена запущенной (--keep). Не забудьте `colab stop -s {session_name}`!", flush=True)
        _run(_colab_cmd(args.auth, "usage"), check=False)


if __name__ == "__main__":
    main()
