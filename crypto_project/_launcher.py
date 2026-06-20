"""
Launches ALL processes (collectors AND live_monitor) completely invisibly.
"""
import subprocess
import sys
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PYTHON = str(BASE_DIR.parent / ".venv" / "Scripts" / "python.exe")
WATCHDOG = str(BASE_DIR / "_watchdog.py")

CREATE_NO_WINDOW = 0x08000000

PROCESSES = [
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
    # On-chain расширение (Фаза 2.1e): free-tier источники с историей
    ["collect_coinmetrics", "--loop", "--interval-hours", "6"],
    ["collect_defillama_history", "--loop", "--interval-hours", "24"],
    ["collect_github_activity", "--loop", "--interval-hours", "12"],
    ["collect_coingecko_history", "--loop", "--interval-hours", "12"],
    # Группа A (16.06.2026) — коллекторы, данные которых НЕ бэкфиллятся
    ["collect_coinbase_premium", "--loop", "--interval", "15"],
    ["collect_deribit_options", "--loop", "--interval", "30"],
    # Группа C1 — BTC miner/network (бэкфиллится, медленная метрика)
    ["collect_miner", "--loop", "--interval-hours", "6"],
    # live_monitor ОТКЛЮЧЁН до Фазы 6.0 (paper trading). Причины: live-сигналы
    # выключены (SIGNAL_ENABLED_LIVE=0), а на старте он падает с Bybit ErrCode
    # 10010 "Unmatched IP" (ключ привязан к другому IP) → watchdog крутил его в
    # крэш-луп каждые 5 мин (+ переставал обновлять ModelHealth/PerformanceSnapshot).
    # Сейчас просто копим данные. Вернуть к 6.0: раскомментировать строку ниже
    # + поправить IP-whitelist ключа (или прописать BYBIT_API_KEY_2 с текущим IP).
    # ["live_monitor"],
]

def main():
    os.chdir(BASE_DIR)

    for cmd_args in PROCESSES:
        full_cmd = [PYTHON, WATCHDOG] + cmd_args
        subprocess.Popen(
            full_cmd,
            creationflags=CREATE_NO_WINDOW,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL,
        )

if __name__ == "__main__":
    main()
