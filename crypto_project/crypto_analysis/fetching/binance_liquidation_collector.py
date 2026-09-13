"""
WebSocket-коллектор ликвидаций Binance Futures (USDT-M perpetual).

Подписывается на !forceOrder@arr (все символы одним потоком).
Фильтрует только нужные символы (SIGNAL_PAIRS) и сохраняет в BinanceLiquidationData.

Cross-exchange coverage: работает параллельно с Bybit-коллектором,
давая данные с двух крупнейших бирж для обнаружения cross-exchange каскадов.

Каркас подключения, реконнекта, буфера и пакетной записи — в :mod:`._ws_base`.
"""

import logging
from datetime import UTC, datetime

from crypto_analysis.fetching._ws_base import BufferedWSCollector

logger = logging.getLogger("binance_liquidation_collector")

BINANCE_WS_FSTREAM = "wss://fstream.binance.com/ws/!forceOrder@arr"
FLUSH_INTERVAL_SEC = 60
DEFAULT_BATCH_SIZE = 50


class BinanceLiquidationCollector(BufferedWSCollector):
    """Долгоживущий WebSocket-клиент для сбора ликвидаций с Binance Futures."""

    ws_url = BINANCE_WS_FSTREAM
    log = logger
    name = "BinanceLiquidationCollector"
    batch_label = "BinanceLiquidationData"

    def __init__(self, symbols: list[str] | None = None, batch_size: int = DEFAULT_BATCH_SIZE):
        """
        symbols: фильтр символов (["BTCUSDT", "ETHUSDT", …]).
                 None = все символы.
        """
        super().__init__(flush_interval_sec=FLUSH_INTERVAL_SEC, batch_size=batch_size)
        self.symbols = {s.upper() for s in symbols} if symbols else None
        self._stats = {"received": 0, "saved": 0, "filtered": 0}

    def get_model(self):
        from crypto_analysis.models import BinanceLiquidationData

        return BinanceLiquidationData

    def on_flushed(self, saved: int, total: int) -> None:
        self._stats["saved"] += saved
        if saved == total:
            logger.info(
                "Flushed %d Binance liquidation records (total saved: %d, received: %d).",
                saved,
                self._stats["saved"],
                self._stats["received"],
            )

    def on_connected(self) -> None:
        logger.info(
            "Binance WS connected. Listening for all liquidations%s.",
            f" (filtering {len(self.symbols)} symbols)" if self.symbols else "",
        )

    def handle_message(self, msg: dict) -> None:
        order = msg.get("o")
        if not order:
            return

        symbol = order.get("s", "")
        self._stats["received"] += 1

        if self.symbols and symbol not in self.symbols:
            self._stats["filtered"] += 1
            return

        ts_ms = order.get("T")
        ts = datetime.fromtimestamp(int(ts_ms) / 1000, tz=UTC) if ts_ms else datetime.now(UTC)

        # Binance side: "BUY" = short liquidated (forced buy), "SELL" = long liquidated
        side = order.get("S", "")
        qty = float(order.get("q", 0))
        price = float(order.get("p", 0))

        with self._lock:
            self.buffer_row(
                {
                    "symbol": symbol,
                    "timestamp": ts,
                    "side": side,
                    "size": qty,
                    "price": price,
                }
            )
            self.flush_if_full()

    def log_stats(self) -> None:
        logger.info(
            "Binance collector stopped. Stats: received=%d, saved=%d, filtered=%d",
            self._stats["received"],
            self._stats["saved"],
            self._stats["filtered"],
        )

    def start(self):
        """Блокирующий запуск (бесконечный цикл с авто-реконнектом)."""
        logger.info("Starting Binance liquidation collector.")
        super().start()
