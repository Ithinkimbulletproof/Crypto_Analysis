"""
Bybit V5 WebSocket raw-trades collector.

Подписывается на publicTrade.{SYMBOL} для SIGNAL_PAIRS, в реальном времени
парсит каждую сделку (price, size, side, timestamp) и:

1) Агрегирует per-minute статистики → TradeAggregate
   (num_trades, taker_buy_ratio, whale/retail volumes, max_trade, OHLC по тикам).
2) Строит dollar bars переменной длительности → DollarBar
   (накопление total_volume_usd до target threshold → закрытие бара).

Это real-time данные, которых ПОЗЖЕ получить нельзя: Bybit history REST отдаёт
OHLCV, но не individual trades и не tick-level taker side. Чем раньше запущен,
тем больше дорогостоящей истории накопится.

Ключевые features, которые строятся из этих данных (Фаза 2.1 / 6.4):
- VPIN (Volume-Synchronized Probability of Informed Trading) — order flow toxicity
- Whale accumulation/distribution (per-symbol >= $10k trades)
- Order flow imbalance (taker buy/sell ratio deviations)
- True volume-weighted momentum (не искажённый manipulation-ботами)
"""
import json
import logging
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone

import websocket

logger = logging.getLogger("trades_collector")

BYBIT_WS_PUBLIC = "wss://stream.bybit.com/v5/public/linear"
RECONNECT_DELAY_INITIAL = 5
RECONNECT_DELAY_MAX = 120
FLUSH_INTERVAL_SEC = 30  # периодический flush накопленных минутных агрегатов

# Пороги классификации (USD)
WHALE_THRESHOLD_USD = 10_000.0
RETAIL_THRESHOLD_USD = 1_000.0

# Target dollar volume за 1 bar (индивидуально по символу, оценочные данные от активности Bybit).
# При нехватке памяти можно увеличить пороги — но тогда меньше bars/day.
DOLLAR_BAR_THRESHOLDS = {
    "BTCUSDT": 500_000.0,
    "ETHUSDT": 250_000.0,
    "SOLUSDT": 150_000.0,
    "BNBUSDT": 100_000.0,
    "XRPUSDT": 150_000.0,
    "DOGEUSDT": 100_000.0,
    "ADAUSDT": 75_000.0,
    "AVAXUSDT": 75_000.0,
    "LINKUSDT": 75_000.0,
    "DOTUSDT": 50_000.0,
    "NEARUSDT": 50_000.0,
    "APTUSDT": 40_000.0,
    "SUIUSDT": 50_000.0,
    "INJUSDT": 40_000.0,
    "TONUSDT": 40_000.0,
    "TIAUSDT": 30_000.0,
    "ATOMUSDT": 40_000.0,
    "UNIUSDT": 40_000.0,
    "RUNEUSDT": 30_000.0,
    "SEIUSDT": 30_000.0,
    "JUPUSDT": 30_000.0,
}
DOLLAR_BAR_DEFAULT = 30_000.0  # для альткоинов по умолчанию


def _minute_key(ts: datetime) -> datetime:
    return ts.replace(second=0, microsecond=0)


@dataclass
class _MinuteAgg:
    """In-memory минутная агрегация сделок по одному символу."""
    symbol: str
    timestamp: datetime

    num_trades: int = 0
    total_volume_usd: float = 0.0
    taker_buy_volume_usd: float = 0.0
    taker_sell_volume_usd: float = 0.0

    whale_volume_usd: float = 0.0
    whale_count: int = 0
    retail_volume_usd: float = 0.0
    retail_count: int = 0

    max_trade_usd: float = 0.0

    price_open: float | None = None
    price_high: float | None = None
    price_low: float | None = None
    price_close: float | None = None

    def add_trade(self, price: float, size_coins: float, side: str):
        usd = price * size_coins
        self.num_trades += 1
        self.total_volume_usd += usd
        if side == "Buy":
            self.taker_buy_volume_usd += usd
        elif side == "Sell":
            self.taker_sell_volume_usd += usd

        if usd >= WHALE_THRESHOLD_USD:
            self.whale_volume_usd += usd
            self.whale_count += 1
        elif usd < RETAIL_THRESHOLD_USD:
            self.retail_volume_usd += usd
            self.retail_count += 1

        if usd > self.max_trade_usd:
            self.max_trade_usd = usd

        if self.price_open is None:
            self.price_open = price
            self.price_high = price
            self.price_low = price
        else:
            if price > self.price_high:
                self.price_high = price
            if price < self.price_low:
                self.price_low = price
        self.price_close = price


@dataclass
class _DollarBarBuilder:
    """In-memory сборщик dollar bar для одного символа."""
    symbol: str
    threshold_usd: float

    start_ts: datetime | None = None
    end_ts: datetime | None = None
    open_price: float | None = None
    high_price: float | None = None
    low_price: float | None = None
    close_price: float | None = None
    volume_coins: float = 0.0
    volume_usd: float = 0.0
    buy_volume_usd: float = 0.0
    sell_volume_usd: float = 0.0
    num_trades: int = 0

    def add_trade(self, ts: datetime, price: float, size_coins: float, side: str) -> dict | None:
        """Добавить сделку. Вернёт готовый bar dict, если порог достигнут."""
        usd = price * size_coins
        if self.start_ts is None:
            self.start_ts = ts
            self.open_price = price
            self.high_price = price
            self.low_price = price

        self.end_ts = ts
        self.close_price = price
        if price > self.high_price:
            self.high_price = price
        if price < self.low_price:
            self.low_price = price

        self.volume_coins += size_coins
        self.volume_usd += usd
        if side == "Buy":
            self.buy_volume_usd += usd
        elif side == "Sell":
            self.sell_volume_usd += usd
        self.num_trades += 1

        if self.volume_usd >= self.threshold_usd:
            bar = {
                "symbol": self.symbol,
                "start_ts": self.start_ts,
                "end_ts": self.end_ts,
                "dollar_threshold_usd": self.threshold_usd,
                "open_price": self.open_price,
                "high_price": self.high_price,
                "low_price": self.low_price,
                "close_price": self.close_price,
                "volume_coins": self.volume_coins,
                "volume_usd": self.volume_usd,
                "buy_volume_usd": self.buy_volume_usd,
                "sell_volume_usd": self.sell_volume_usd,
                "num_trades": self.num_trades,
                "duration_sec": max(0.0, (self.end_ts - self.start_ts).total_seconds()),
            }
            # reset для следующего бара
            self.start_ts = None
            self.end_ts = None
            self.open_price = None
            self.high_price = None
            self.low_price = None
            self.close_price = None
            self.volume_coins = 0.0
            self.volume_usd = 0.0
            self.buy_volume_usd = 0.0
            self.sell_volume_usd = 0.0
            self.num_trades = 0
            return bar
        return None


class TradesCollector:
    """WebSocket publicTrade.{symbol} → TradeAggregate + DollarBar."""

    def __init__(self, symbols: list[str]):
        self.symbols = symbols
        self._minute_aggs: dict[tuple[str, datetime], _MinuteAgg] = {}
        self._bar_builders: dict[str, _DollarBarBuilder] = {
            s: _DollarBarBuilder(
                symbol=s,
                threshold_usd=DOLLAR_BAR_THRESHOLDS.get(s, DOLLAR_BAR_DEFAULT),
            )
            for s in symbols
        }
        self._pending_bars: list[dict] = []
        self._lock = threading.Lock()
        self._running = False
        self._ws: websocket.WebSocketApp | None = None
        self._flush_thread: threading.Thread | None = None
        self._reconnect_delay = RECONNECT_DELAY_INITIAL
        self._stats = {"ws_messages": 0, "trades_processed": 0,
                       "minute_aggs_saved": 0, "dollar_bars_saved": 0}

    def _on_open(self, ws):
        topics = [f"publicTrade.{s}" for s in self.symbols]
        ws.send(json.dumps({"op": "subscribe", "args": topics}))
        logger.info("TradesCollector WS connected. Subscribed to %d topics.", len(topics))
        self._reconnect_delay = RECONNECT_DELAY_INITIAL

    def _on_message(self, ws, raw_msg):
        try:
            msg = json.loads(raw_msg)
        except json.JSONDecodeError:
            return

        if msg.get("op") == "subscribe":
            if not msg.get("success"):
                logger.warning("TradesCollector subscribe failed: %s", msg)
            return

        if "topic" not in msg or "data" not in msg:
            return

        self._stats["ws_messages"] += 1
        items = msg["data"]
        if not isinstance(items, list):
            items = [items]

        with self._lock:
            for item in items:
                try:
                    symbol = item.get("s", "")
                    if not symbol or symbol not in self._bar_builders:
                        continue
                    ts_ms = item.get("T")
                    ts = (datetime.fromtimestamp(int(ts_ms) / 1000, tz=timezone.utc)
                          if ts_ms else datetime.now(timezone.utc))
                    price = float(item.get("p", 0))
                    size_coins = float(item.get("v", 0))
                    side = item.get("S", "")
                    if price <= 0 or size_coins <= 0:
                        continue

                    key = (symbol, _minute_key(ts))
                    agg = self._minute_aggs.get(key)
                    if agg is None:
                        agg = _MinuteAgg(symbol=symbol, timestamp=key[1])
                        self._minute_aggs[key] = agg
                    agg.add_trade(price, size_coins, side)

                    bar = self._bar_builders[symbol].add_trade(ts, price, size_coins, side)
                    if bar is not None:
                        self._pending_bars.append(bar)

                    self._stats["trades_processed"] += 1
                except Exception:
                    logger.debug("Skip malformed trade item", exc_info=True)

    def _on_error(self, ws, error):
        logger.warning("TradesCollector WS error: %s", error)

    def _on_close(self, ws, close_status_code, close_msg):
        logger.info(
            "TradesCollector WS closed (code=%s). Reconnecting in %ds…",
            close_status_code, self._reconnect_delay,
        )
        if self._running:
            time.sleep(self._reconnect_delay)
            self._reconnect_delay = min(self._reconnect_delay * 2, RECONNECT_DELAY_MAX)
            self._connect()

    def _flush(self):
        """Сохранить в БД: минутные агрегаты (старше текущей минуты) + готовые dollar bars."""
        from crypto_analysis.models import TradeAggregate, DollarBar
        from django.db import close_old_connections

        now_minute = _minute_key(datetime.now(timezone.utc))

        with self._lock:
            ready_keys = [k for k in self._minute_aggs if k[1] < now_minute]
            ready_aggs = [self._minute_aggs.pop(k) for k in ready_keys]
            ready_bars = self._pending_bars
            self._pending_bars = []

        if not ready_aggs and not ready_bars:
            return

        if ready_aggs:
            objs = []
            for a in ready_aggs:
                buy = a.taker_buy_volume_usd
                sell = a.taker_sell_volume_usd
                denom = buy + sell
                ratio = (buy / denom) if denom > 0 else 0.5
                avg_trade = (a.total_volume_usd / a.num_trades) if a.num_trades else 0.0
                objs.append(TradeAggregate(
                    symbol=a.symbol,
                    timestamp=a.timestamp,
                    num_trades=a.num_trades,
                    total_volume_usd=round(a.total_volume_usd, 2),
                    taker_buy_volume_usd=round(buy, 2),
                    taker_sell_volume_usd=round(sell, 2),
                    taker_buy_ratio=round(ratio, 6),
                    whale_volume_usd=round(a.whale_volume_usd, 2),
                    whale_count=a.whale_count,
                    retail_volume_usd=round(a.retail_volume_usd, 2),
                    retail_count=a.retail_count,
                    max_trade_usd=round(a.max_trade_usd, 2),
                    avg_trade_usd=round(avg_trade, 2),
                    price_open=a.price_open,
                    price_high=a.price_high,
                    price_low=a.price_low,
                    price_close=a.price_close,
                ))
            try:
                close_old_connections()
                TradeAggregate.objects.bulk_create(objs, ignore_conflicts=True)
                self._stats["minute_aggs_saved"] += len(objs)
            except Exception:
                logger.exception("Failed to save TradeAggregate batch")

        if ready_bars:
            objs = [DollarBar(**b) for b in ready_bars]
            try:
                close_old_connections()
                DollarBar.objects.bulk_create(objs, ignore_conflicts=True)
                self._stats["dollar_bars_saved"] += len(objs)
            except Exception:
                logger.exception("Failed to save DollarBar batch")

        logger.info(
            "TradesCollector flushed: aggs=%d bars=%d (total_saved aggs=%d bars=%d, trades=%d)",
            len(ready_aggs), len(ready_bars),
            self._stats["minute_aggs_saved"], self._stats["dollar_bars_saved"],
            self._stats["trades_processed"],
        )

    def _flush_loop(self):
        while self._running:
            time.sleep(FLUSH_INTERVAL_SEC)
            try:
                self._flush()
            except Exception:
                logger.exception("TradesCollector flush error")

    def _connect(self):
        self._ws = websocket.WebSocketApp(
            BYBIT_WS_PUBLIC,
            on_open=self._on_open,
            on_message=self._on_message,
            on_error=self._on_error,
            on_close=self._on_close,
        )
        self._ws.run_forever(ping_interval=20, ping_timeout=10)

    def start(self):
        self._running = True
        logger.info("Starting TradesCollector for %d symbols.", len(self.symbols))
        self._flush_thread = threading.Thread(target=self._flush_loop, daemon=True)
        self._flush_thread.start()
        self._connect()

    def stop(self):
        self._running = False
        if self._ws:
            self._ws.close()
        try:
            self._flush()
        except Exception:
            pass
        logger.info(
            "TradesCollector stopped. trades=%d aggs=%d bars=%d",
            self._stats["trades_processed"],
            self._stats["minute_aggs_saved"],
            self._stats["dollar_bars_saved"],
        )
