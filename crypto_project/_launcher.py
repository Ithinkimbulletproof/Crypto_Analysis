"""Запуск фонового сбора данных на Windows — без консольных окон.

На каждую команду поднимается свой ``_watchdog.py`` (он перезапускает
упавший коллектор), окна скрыты через ``CREATE_NO_WINDOW``, stdout/stderr
уходят в DEVNULL: всё содержательное пишется в ``logs/<команда>.log``
настройками Django.

live_monitor (торговый контур) по умолчанию ВЫКЛЮЧЕН, включается
переменной окружения ``LIVE_MONITOR_ENABLED=1``. Почему выключен: live-сигналы
отключены (``SIGNAL_ENABLED_LIVE=0``), а на старте команда падала с Bybit
ErrCode 10010 "Unmatched IP" (ключ привязан к другому IP) — watchdog крутил её
в крэш-луп каждые 5 минут и переставал обновлять ModelHealth/PerformanceSnapshot.
Перед включением нужно поправить IP-whitelist ключа либо задать BYBIT_API_KEY_2
с текущим IP.

Повторный запуск: сначала проверяем, не крутятся ли уже watchdog-процессы —
второй набор подписался бы на те же WebSocket-потоки и писал в те же таблицы.
Перебить проверку можно флагом ``--force``.

Использование:
    pythonw.exe _launcher.py [--force]
"""

import os
import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PYTHON = str(BASE_DIR.parent / ".venv" / "Scripts" / "python.exe")
WATCHDOG = str(BASE_DIR / "_watchdog.py")

CREATE_NO_WINDOW = 0x08000000
PS_TIMEOUT_SEC = 30


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


LIVE_MONITOR_ENABLED = _env_bool("LIVE_MONITOR_ENABLED", False)

# Коллекторы данных: команда + её аргументы. Единственный источник истины о
# составе фонового сбора — data_status.py импортирует список отсюда.
COLLECTORS = [
    ["collect_liquidations"],
    ["collect_binance_liquidations"],
    ["collect_orderbook"],
    ["collect_trades"],
    ["collect_extra_derivatives", "--loop", "--interval", "15"],
    ["collect_cross_asset", "--loop", "--interval", "30"],
    ["collect_sentiment", "--loop", "--interval", "30"],
    ["collect_news", "--loop", "--interval", "15"],
    ["collect_onchain", "--loop", "--fast", "10", "--slow", "60"],
    ["collect_funding_rates", "--loop", "--interval", "30"],
    ["collect_google_trends", "--loop", "--interval-hours", "6"],
    ["collect_cg_volume", "--loop", "--interval-hours", "6"],
    # On-chain расширение: free-tier источники с историей
    ["collect_coinmetrics", "--loop", "--interval-hours", "6"],
    ["collect_defillama_history", "--loop", "--interval-hours", "24"],
    ["collect_github_activity", "--loop", "--interval-hours", "12"],
    ["collect_coingecko_history", "--loop", "--interval-hours", "12"],
    # Источники, которые НЕ бэкфиллятся — копятся только вживую
    ["collect_coinbase_premium", "--loop", "--interval", "15"],
    ["collect_deribit_options", "--loop", "--interval", "30"],
    # BTC miner/network (бэкфиллится, медленная метрика)
    ["collect_miner", "--loop", "--interval-hours", "6"],
]

LIVE_MONITOR = ["live_monitor"]


def processes() -> list[list[str]]:
    """Команды, которые поднимает лаунчер в текущей конфигурации."""
    procs = [list(args) for args in COLLECTORS]
    if LIVE_MONITOR_ENABLED:
        procs.append(list(LIVE_MONITOR))
    return procs


def command_names() -> list[str]:
    """Имена management-команд без аргументов (для отчётов о состоянии)."""
    return [args[0] for args in processes()]


def _running_watchdog_count() -> int:
    """Сколько ``_watchdog.py`` уже крутится в системе.

    Считаем через CIM по командной строке — так же, как ищет их
    ``deploy/windows/stop_all.bat``. ``os.kill(pid, 0)`` для проверки живости
    на Windows использовать НЕЛЬЗЯ: там это не «пустой сигнал», а
    ``TerminateProcess`` с кодом 0, то есть убийство процесса.
    """
    try:
        out = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "@(Get-CimInstance Win32_Process | "
                "Where-Object { $_.CommandLine -match '_watchdog.py' }).Count",
            ],
            capture_output=True,
            text=True,
            timeout=PS_TIMEOUT_SEC,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return 0
    return int(out) if out.isdigit() else 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    force = "--force" in argv

    os.chdir(BASE_DIR)

    if not force:
        already = _running_watchdog_count()
        if already:
            print(
                f"Уже запущено watchdog-процессов: {already}. "
                "Второй набор коллекторов писал бы в те же таблицы из тех же "
                "потоков — не запускаю. Останов: deploy/windows/stop_all.bat, "
                "принудительный старт: --force"
            )
            return 1

    procs = processes()
    for cmd_args in procs:
        subprocess.Popen(
            [PYTHON, WATCHDOG, *cmd_args],
            creationflags=CREATE_NO_WINDOW,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL,
        )

    live = "включён" if LIVE_MONITOR_ENABLED else "выключен (LIVE_MONITOR_ENABLED=1 включает)"
    print(f"Запущено процессов: {len(procs)}. live_monitor {live}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
