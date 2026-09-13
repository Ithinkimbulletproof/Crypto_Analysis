"""
Diagnostic: проверить, отдаёт ли Binance Futures WS данные с нашего IP.

Binance с 2024 ужесточил региональные ограничения: TCP/TLS handshake
проходит, но stream'ы возвращают 0 сообщений. Без VPN/смены провайдера
не лечится. Этот скрипт — быстрая проверка, разблокировали ли нас.

Usage:
    python tools/probe_binance_ws.py

Что делает:
    Подписывается на 3 разных Binance Futures stream'а по 15 секунд каждый,
    считает реальный трафик. Если все 0 — IP-блок. Если только
    !forceOrder@arr пуст, а aggTrade работает — endpoint deprecated.
    Если все 3 что-то отдают — Binance нас впустил, можно проверить
    `data_status.py` и BinanceLiquidationData.
"""

import contextlib
import logging
import sys
import threading
import time
from datetime import datetime

import websocket  # type: ignore

with contextlib.suppress(AttributeError, ValueError, OSError):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Пробник печатает свою статистику сам — внутренний лог библиотеки только мешает.
logging.getLogger("websocket").setLevel(logging.CRITICAL)


def probe(url, name, seconds=15):
    stats = {"total": 0, "first": None, "last": None, "closed_code": None, "err": None}

    def on_open(ws):
        stats["first"] = time.time()
        print(f"[{datetime.now():%H:%M:%S}] [{name}] connected")

    def on_message(ws, raw):
        stats["total"] += 1
        stats["last"] = time.time()

    def on_error(ws, err):
        stats["err"] = str(err)[:120]

    def on_close(ws, code, msg):
        stats["closed_code"] = code

    ws = websocket.WebSocketApp(
        url,
        on_open=on_open,
        on_message=on_message,
        on_error=on_error,
        on_close=on_close,
    )
    t = threading.Thread(
        target=ws.run_forever,
        kwargs={"ping_interval": 20, "ping_timeout": 10},
        daemon=True,
    )
    t.start()
    time.sleep(seconds)
    with contextlib.suppress(OSError, websocket.WebSocketException):
        ws.close()
    time.sleep(0.3)

    elapsed = (stats["last"] or stats["first"] or 0) - (stats["first"] or 0)
    rate = stats["total"] / max(elapsed, 0.001) if stats["total"] else 0
    print(
        f"  total={stats['total']:>6d}  elapsed={elapsed:.1f}s  rate={rate:.1f}/s  "
        f"closed_code={stats['closed_code']}  err={stats['err'] or '-'}"
    )
    return stats


print("=" * 70)
print("BINANCE FUTURES WEBSOCKET PROBE")
print("=" * 70)

print("\n[A] !forceOrder@arr (наш коллектор):")
a = probe("wss://fstream.binance.com/ws/!forceOrder@arr", "forceOrder", 15)

print("\n[B] btcusdt@aggTrade (sanity-check, должно быть >50/s):")
b = probe("wss://fstream.binance.com/ws/btcusdt@aggTrade", "aggTrade", 15)

print("\n[C] btcusdt@forceOrder (per-symbol liquidations):")
c = probe("wss://fstream.binance.com/ws/btcusdt@forceOrder", "btc-force", 15)

print()
print("=" * 70)
if b["total"] > 0:
    print("WS физически работает (B принёс трафик).")
    if a["total"] == 0 and c["total"] == 0:
        print("→ Streams ликвидаций тихие (может быть низкая активность ИЛИ endpoint deprecated).")
    elif a["total"] == 0 and c["total"] > 0:
        print("→ !forceOrder@arr deprecated — переходить на per-symbol forceOrder.")
    elif a["total"] > 0:
        print("→ Стримы работают, ликвидации идут — collect_binance_liquidations должен писать.")
else:
    print("WS НЕ РАБОТАЕТ (даже aggTrade пуст) → IP/region block Binance.")
    print("  Решения: 1) ничего не делать (Bybit liquidations primary, Binance bonus),")
    print("           2) VPN на не-RU/не-UA/не-CN/не-IR exit-node.")
print("=" * 70)
