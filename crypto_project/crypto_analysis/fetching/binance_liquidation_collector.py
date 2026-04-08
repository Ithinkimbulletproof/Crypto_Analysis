"""
WebSocket-коллектор ликвидаций Binance Futures (USDT-M perpetual).

Подписывается на !forceOrder@arr (все символы одним потоком).
Фильтрует только нужные символы (SIGNAL_PAIRS) и сохраняет в BinanceLiquidationData.

Cross-exchange coverage: работает параллельно с Bybit-коллектором,
давая данные с двух крупнейших бирж для обнаружения cross-exchange каскадов.
"""
import json
import logging
import threading
import time
from datetime import datetime, timezone

import websocket

logger = logging.getLogger("binance_liquidation_collector")

BINANCE_WS_FSTREAM = "wss://fstream.binance.com/ws/!forceOrder@arr"
RECONNECT_DELAY_INITIAL = 5
RECONNECT_DELAY_MAX = 120
FLUSH_INTERVAL_SEC = 60


class BinanceLiquidationCollector:
    """Долгоживущий WebSocket-клиент для сбора ликвидаций с Binance Futures."""

    def __init__(self, symbols: list[str] | None = None, batch_size: int = 50):
        """
        symbols: фильтр символов (["BTCUSDT", "ETHUSDT", …]).
                 None = все символы.
        """
        self.symbols = set(s.upper() for s in symbols) if symbols else None
        self.batch_size = batch_size
        self._buffer: list[dict] = []
        self._lock = threading.Lock()
        self._reconnect_delay = RECONNECT_DELAY_INITIAL
        self._running = False
        self._ws: websocket.WebSocketApp | None = None
        self._flush_thread: threading.Thread | None = None
        self._stats = {"received": 0, "saved": 0, "filtered": 0}

    def _on_open(self, ws):
        logger.info(
            "Binance WS connected. Listening for all liquidations%s.",
            f" (filtering {len(self.symbols)} symbols)" if self.symbols else "",
        )
        self._reconnect_delay = RECONNECT_DELAY_INITIAL

    def _on_message(self, ws, raw_msg):
        try:
            msg = json.loads(raw_msg)
        except json.JSONDecodeError:
            return

        order = msg.get("o")
        if not order:
            return

        symbol = order.get("s", "")
        self._stats["received"] += 1

        if self.symbols and symbol not in self.symbols:
            self._stats["filtered"] += 1
            return

        ts_ms = order.get("T")
        ts = (
            datetime.fromtimestamp(int(ts_ms) / 1000, tz=timezone.utc)
            if ts_ms
            else datetime.now(timezone.utc)
        )

        # Binance side: "BUY" = short liquidated (forced buy), "SELL" = long liquidated
        side = order.get("S", "")
        qty = float(order.get("q", 0))
        price = float(order.get("p", 0))

        with self._lock:
            self._buffer.append({
                "symbol": symbol,
                "timestamp": ts,
                "side": side,
                "size": qty,
                "price": price,
            })
            if len(self._buffer) >= self.batch_size:
                self._flush()

    def _on_error(self, ws, error):
        logger.warning("Binance WS error: %s", error)

    def _on_close(self, ws, close_status_code, close_msg):
        logger.info(
            "Binance WS closed (code=%s). Reconnecting in %ds…",
            close_status_code, self._reconnect_delay,
        )
        if self._running:
            time.sleep(self._reconnect_delay)
            self._reconnect_delay = min(self._reconnect_delay * 2, RECONNECT_DELAY_MAX)
            self._connect()

    def _flush(self):
        """Пакетная вставка (вызывается под _lock)."""
        if not self._buffer:
            return
        from crypto_analysis.models import BinanceLiquidationData

        objs = [
            BinanceLiquidationData(
                symbol=r["symbol"],
                timestamp=r["timestamp"],
                side=r["side"],
                size=r["size"],
                price=r["price"],
            )
            for r in self._buffer
        ]
        try:
            BinanceLiquidationData.objects.bulk_create(objs, ignore_conflicts=False)
            self._stats["saved"] += len(objs)
            logger.info(
                "Flushed %d Binance liquidation records (total saved: %d, received: %d).",
                len(objs), self._stats["saved"], self._stats["received"],
            )
        except Exception:
            logger.exception("bulk_create failed, saving one-by-one.")
            saved = 0
            for o in objs:
                try:
                    o.save()
                    saved += 1
                except Exception:
                    pass
            self._stats["saved"] += saved
            logger.info("Saved %d / %d individually.", saved, len(objs))
        self._buffer.clear()

    def _connect(self):
        self._ws = websocket.WebSocketApp(
            BINANCE_WS_FSTREAM,
            on_open=self._on_open,
            on_message=self._on_message,
            on_error=self._on_error,
            on_close=self._on_close,
        )
        self._ws.run_forever(ping_interval=20, ping_timeout=10)

    def _flush_loop(self):
        while self._running:
            time.sleep(FLUSH_INTERVAL_SEC)
            with self._lock:
                self._flush()

    def start(self):
        """Блокирующий запуск (бесконечный цикл с авто-реконнектом)."""
        self._running = True
        logger.info("Starting Binance liquidation collector.")
        self._flush_thread = threading.Thread(target=self._flush_loop, daemon=True)
        self._flush_thread.start()
        self._connect()

    def stop(self):
        self._running = False
        if self._ws:
            self._ws.close()
        with self._lock:
            self._flush()
        logger.info(
            "Binance collector stopped. Stats: received=%d, saved=%d, filtered=%d",
            self._stats["received"], self._stats["saved"], self._stats["filtered"],
        )
