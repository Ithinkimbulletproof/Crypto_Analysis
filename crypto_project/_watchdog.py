"""
Background watchdog: runs a Django management command in a loop.
Restarts on crash with exponential backoff.
Used by run_predictions.bat via pythonw.exe (no console window).
All output goes to logs/<name>.watchdog.log.
"""
import subprocess
import sys
import time
import os
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
LOG_DIR = BASE_DIR / "logs"
LOG_DIR.mkdir(exist_ok=True)

PYTHON = str(Path(sys.executable).parent / "python.exe")
MANAGE = str(BASE_DIR / "manage.py")

DELAY_INITIAL = 30
DELAY_MAX = 300


def run_forever(args: list[str]):
    name = args[0].replace("-", "_")
    log_path = LOG_DIR / f"{name}.watchdog.log"
    delay = DELAY_INITIAL

    def log(msg):
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{ts}] {msg}\n"
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line)

    log(f"Watchdog started: manage.py {' '.join(args)}")

    while True:
        cmd = [PYTHON, MANAGE] + args
        log(f"Starting process: {' '.join(cmd)}")
        try:
            proc = subprocess.run(cmd, cwd=str(BASE_DIR))
            code = proc.returncode
        except Exception as e:
            code = -1
            log(f"Exception launching process: {e}")

        log(f"Process exited with code {code}. Restarting in {delay}s...")
        time.sleep(delay)
        delay = min(delay * 2, DELAY_MAX)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: pythonw.exe _watchdog.py <command> [args...]")
        sys.exit(1)
    run_forever(sys.argv[1:])
