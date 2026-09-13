"""
WebSocket-коллектор ликвидаций Bybit (linear perpetual).

Подписывается на allLiquidation.{SYMBOL} для всех пар из settings.CRYPTOPAIRS,
парсит сообщения и сохраняет в LiquidationData.

Каркас подключения, реконнекта, буфера и пакетной записи — в :mod:`._ws_base`.
"""

import logging
from datetime import UTC, datetime

from crypto_analysis.fetching._ws_base import BYBIT_WS_PUBLIC, BufferedWSCollector

logger = logging.getLogger("liquidation_collector")

FLUSH_INTERVAL_SEC = 60
DEFAULT_BATCH_SIZE = 50


class LiquidationCollector(BufferedWSCollector):
    """Долгоживущий WebSocket-клиент для сбора ликвидаций."""

    ws_url = BYBIT_WS_PUBLIC
    log = logger
    name = "LiquidationCollector"
    batch_label = "LiquidationData"

    def __init__(self, symbols: list[str], batch_size: int = DEFAULT_BATCH_SIZE):
        """
        symbols: список тикеров Bybit, например ["BTCUSDT", "ETHUSDT", …]
        batch_size: кол-во записей для пакетной вставки в БД
        """
        super().__init__(flush_interval_sec=FLUSH_INTERVAL_SEC, batch_size=batch_size)
        self.symbols = symbols

    def get_model(self):
        from crypto_analysis.models import LiquidationData

        return LiquidationData

    def on_flushed(self, saved: int, total: int) -> None:
        if saved == total:
            logger.info("Flushed %d liquidation records to DB.", saved)

    # ------------------------------------------------------------------ ws
    def subscribe_payload(self) -> dict:
        return {"op": "subscribe", "args": [f"allLiquidation.{s}" for s in self.symbols]}

    def on_connected(self) -> None:
        logger.info("WS connected. Subscribed to %d liquidation topics.", len(self.symbols))

    def handle_message(self, msg: dict) -> None:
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
                    ts = (
                        datetime.fromtimestamp(int(ts_ms) / 1000, tz=UTC)
                        if ts_ms
                        else datetime.now(UTC)
                    )
                    symbol = item.get("s", "")
                    side = item.get("S", "")
                    size = float(item.get("v", 0))
                    price = float(item.get("p", 0))
                    if not symbol or not size:
                        logger.debug("Skip empty liquidation: %s", item)
                        continue
                    self.buffer_row(
                        {
                            "symbol": symbol,
                            "timestamp": ts,
                            "side": side,
                            "size": size,
                            "price": price,
                        }
                    )
                except Exception as e:
                    logger.debug("Skip malformed liquidation item: %s", e)
            self.flush_if_full()

    # -------------------------------------------------------------- stats
    def log_stats(self) -> None:
        logger.info("Collector stopped. Buffer flushed.")

    # ------------------------------------------------------------- start
    def start(self):
        """Блокирующий запуск (бесконечный цикл с авто-реконнектом)."""
        logger.info("Starting liquidation collector for %d symbols.", len(self.symbols))
        super().start()
