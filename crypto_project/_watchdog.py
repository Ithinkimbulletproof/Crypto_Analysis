"""Фоновый watchdog: крутит одну management-команду в бесконечном цикле.

Перезапускает упавший процесс с экспоненциальной паузой (30с → 300с), но
сбрасывает её обратно к 30с, если предыдущий запуск прожил дольше
``STABLE_RUN_SEC``: серия ночных сбоев не должна оставлять пятиминутную
задержку на весь следующий день.

Запускается из ``_launcher.py`` через ``pythonw.exe`` (без окна консоли).
Свой лог пишет в ``logs/<команда>.watchdog.log`` с ротацией — тем же
``SafeRotatingFileHandler``, что и остальной проект (Windows не даёт
переименовать файл, открытый другим процессом).

Использование:
    pythonw.exe _watchdog.py <команда> [аргументы...]
"""

import logging
import subprocess
import sys
import time
from pathlib import Path

from crypto_project.log_handlers import SafeRotatingFileHandler

BASE_DIR = Path(__file__).resolve().parent
LOG_DIR = BASE_DIR / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

PYTHON = str(Path(sys.executable).parent / "python.exe")
MANAGE = str(BASE_DIR / "manage.py")

DELAY_INITIAL = 30
DELAY_MAX = 300
# Прожил дольше — падение считаем разовым, а не крэш-лупом: пауза сбрасывается.
STABLE_RUN_SEC = 600

LOG_MAX_BYTES = 2 * 1024 * 1024
LOG_BACKUP_COUNT = 3


def _make_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(f"watchdog.{name}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if not logger.handlers:
        handler = SafeRotatingFileHandler(
            LOG_DIR / f"{name}.watchdog.log",
            maxBytes=LOG_MAX_BYTES,
            backupCount=LOG_BACKUP_COUNT,
            encoding="utf-8",
        )
        handler.setFormatter(logging.Formatter("[%(asctime)s] %(message)s", "%Y-%m-%d %H:%M:%S"))
        logger.addHandler(handler)
    return logger


def run_forever(args: list[str]) -> None:
    name = args[0].replace("-", "_")
    log = _make_logger(name)
    delay = DELAY_INITIAL

    log.info("Watchdog started: manage.py %s", " ".join(args))

    while True:
        cmd = [PYTHON, MANAGE, *args]
        log.info("Starting process: %s", " ".join(cmd))

        started = time.monotonic()
        try:
            code = subprocess.run(cmd, cwd=str(BASE_DIR)).returncode
        except (OSError, subprocess.SubprocessError) as e:
            code = -1
            log.error("Exception launching process: %s", e)
        uptime = time.monotonic() - started

        if uptime >= STABLE_RUN_SEC:
            delay = DELAY_INITIAL

        log.info(
            "Process exited with code %s after %.0fs. Restarting in %ss...", code, uptime, delay
        )
        time.sleep(delay)
        delay = min(delay * 2, DELAY_MAX)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: pythonw.exe _watchdog.py <command> [args...]")
        sys.exit(1)
    run_forever(sys.argv[1:])
