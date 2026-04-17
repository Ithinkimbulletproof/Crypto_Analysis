"""
WebSocket-коллектор ликвидаций Bybit (linear perpetual).

Подписывается на allLiquidation.{SYMBOL} для всех пар из settings.CRYPTOPAIRS,
парсит сообщения и сохраняет в LiquidationData.
"""
import json
import logging
import threading
import time
from datetime import datetime, timezone

import websocket

logger = logging.getLogger("liquidation_collector")

BYBIT_WS_PUBLIC = "wss://stream.bybit.com/v5/public/linear"
RECONNECT_DELAY_INITIAL = 5
RECONNECT_DELAY_MAX = 120
FLUSH_INTERVAL_SEC = 60


class LiquidationCollector:
    """Долгоживущий WebSocket-клиент для сбора ликвидаций."""

    def __init__(self, symbols: list[str], batch_size: int = 50):
        """
        symbols: список тикеров Bybit, например ["BTCUSDT", "ETHUSDT", …]
        batch_size: кол-во записей для пакетной вставки в БД
        """
        self.symbols = symbols
        self.batch_size = batch_size
        self._buffer: list[dict] = []
        self._lock = threading.Lock()
        self._reconnect_delay = RECONNECT_DELAY_INITIAL
        self._running = False
        self._ws: websocket.WebSocketApp | None = None
        self._flush_thread: threading.Thread | None = None

    # ------------------------------------------------------------------ ws
    def _on_open(self, ws):
        topics = [f"allLiquidation.{s}" for s in self.symbols]
        payload = json.dumps({"op": "subscribe", "args": topics})
        ws.send(payload)
        logger.info("WS connected. Subscribed to %d liquidation topics.", len(topics))
        self._reconnect_delay = RECONNECT_DELAY_INITIAL

    def _on_message(self, ws, raw_msg):
        try:
            msg = json.loads(raw_msg)
        except json.JSONDecodeError:
            return

        if msg.get("op") == "subscribe":
            if not msg.get("success"):
                logger.warning("Subscribe failed: %s", msg)
            return

        if "topic" not in msg or "data" not in msg:
            return

        raw = msg["data"]
        items = raw if isinstance(raw, list) else [raw]

        with self._lock:
            for item in items:
                try:
                    ts_ms = item.get("T")
                    ts = (datetime.fromtimestamp(int(ts_ms) / 1000, tz=timezone.utc)
                          if ts_ms else datetime.now(timezone.utc))
                    symbol = item.get("s", "")
                    side = item.get("S", "")
                    size = float(item.get("v", 0))
                    price = float(item.get("p", 0))
                    if not symbol or not size:
                        logger.debug("Skip empty liquidation: %s", item)
                        continue
                    self._buffer.append({
                        "symbol": symbol,
                        "timestamp": ts,
                        "side": side,
                        "size": size,
                        "price": price,
                    })
                except Exception as e:
                    logger.debug("Skip malformed liquidation item: %s", e)
            if len(self._buffer) >= self.batch_size:
                self._flush()

    def _on_error(self, ws, error):
        logger.warning("WS error: %s", error)

    def _on_close(self, ws, close_status_code, close_msg):
        logger.info("WS closed (code=%s). Reconnecting in %ds…",
                     close_status_code, self._reconnect_delay)
        if self._running:
            time.sleep(self._reconnect_delay)
            self._reconnect_delay = min(self._reconnect_delay * 2, RECONNECT_DELAY_MAX)
            self._connect()

    # -------------------------------------------------------------- flush
    def _flush(self):
        """Пакетная вставка в Django ORM (вызывается под _lock)."""
        if not self._buffer:
            return
        from crypto_analysis.models import LiquidationData

        objs = [
            LiquidationData(
                symbol=r["symbol"],
                timestamp=r["timestamp"],
                side=r["side"],
                size=r["size"],
                price=r["price"],
            )
            for r in self._buffer
        ]
        try:
            LiquidationData.objects.bulk_create(objs, ignore_conflicts=False)
            logger.info("Flushed %d liquidation records to DB.", len(objs))
        except Exception:
            logger.exception("bulk_create failed, saving one-by-one.")
            saved = 0
            for o in objs:
                try:
                    o.save()
                    saved += 1
                except Exception:
                    pass
            logger.info("Saved %d / %d individually.", saved, len(objs))
        self._buffer.clear()

    # ----------------------------------------------------------- connect
    def _connect(self):
        self._ws = websocket.WebSocketApp(
            BYBIT_WS_PUBLIC,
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

    # ------------------------------------------------------------- start
    def start(self):
        """Блокирующий запуск (бесконечный цикл с авто-реконнектом)."""
        self._running = True
        logger.info("Starting liquidation collector for %d symbols.", len(self.symbols))
        self._flush_thread = threading.Thread(target=self._flush_loop, daemon=True)
        self._flush_thread.start()
        self._connect()

    def stop(self):
        self._running = False
        if self._ws:
            self._ws.close()
        with self._lock:
            self._flush()
        logger.info("Collector stopped. Buffer flushed.")
