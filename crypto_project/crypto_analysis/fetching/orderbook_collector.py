"""
Bybit V5 WebSocket orderbook collector.

Подписывается на orderbook.50.{SYMBOL} для SIGNAL_PAIRS.
Хранит in-memory snapshot, каждые AGGREGATE_SEC агрегирует 12+ microstructure
features и сохраняет один OrderbookSnapshot в DB.

Важно: это real-time данные, которые НЕЛЬЗЯ скачать задним числом.
Чем раньше запущен — тем больше истории для ML.
"""
import json
import logging
import threading
import time
from datetime import datetime, timezone

import websocket

logger = logging.getLogger("orderbook_collector")

BYBIT_WS_PUBLIC = "wss://stream.bybit.com/v5/public/linear"
RECONNECT_DELAY_INITIAL = 5
RECONNECT_DELAY_MAX = 120
AGGREGATE_SEC = 60
DEPTH = 50


class _BookState:
    """In-memory orderbook state per symbol with snapshot/delta processing."""

    def __init__(self):
        self.bids: dict[float, float] = {}
        self.asks: dict[float, float] = {}
        self.seq = 0

    def apply_snapshot(self, bids: list, asks: list):
        self.bids = {float(p): float(s) for p, s in bids}
        self.asks = {float(p): float(s) for p, s in asks}

    def apply_delta(self, bids: list, asks: list):
        for p, s in bids:
            price, size = float(p), float(s)
            if size == 0:
                self.bids.pop(price, None)
            else:
                self.bids[price] = size
        for p, s in asks:
            price, size = float(p), float(s)
            if size == 0:
                self.asks.pop(price, None)
            else:
                self.asks[price] = size

    def sorted_bids(self, n: int | None = None) -> list[tuple[float, float]]:
        out = sorted(self.bids.items(), key=lambda x: -x[0])
        return out[:n] if n else out

    def sorted_asks(self, n: int | None = None) -> list[tuple[float, float]]:
        out = sorted(self.asks.items(), key=lambda x: x[0])
        return out[:n] if n else out


def _compute_features(book: _BookState, mid: float) -> dict | None:
    """Compute microstructure features from current book state."""
    bids = book.sorted_bids(DEPTH)
    asks = book.sorted_asks(DEPTH)
    if not bids or not asks:
        return None

    best_bid_p, best_bid_s = bids[0]
    best_ask_p, best_ask_s = asks[0]

    if best_ask_p <= best_bid_p or mid <= 0:
        return None

    spread_bps = (best_ask_p - best_bid_p) / mid * 10000

    def _imbalance(n):
        b = sum(s for _, s in bids[:n])
        a = sum(s for _, s in asks[:n])
        total = b + a
        return (b - a) / total if total > 0 else 0.0

    imb1 = (best_bid_s - best_ask_s) / (best_bid_s + best_ask_s) if (best_bid_s + best_ask_s) > 0 else 0.0
    imb5 = _imbalance(5)
    imb10 = _imbalance(min(10, len(bids), len(asks)))

    # Microprice: size-weighted mid
    microprice = (best_bid_p * best_ask_s + best_ask_p * best_bid_s) / (best_bid_s + best_ask_s) if (best_bid_s + best_ask_s) > 0 else mid
    microprice_bias = microprice - mid

    # Depth (USD approximation: price * size)
    total_bid_usd = sum(p * s for p, s in bids)
    total_ask_usd = sum(p * s for p, s in asks)

    # Wall detection
    max_bid_usd = max((p * s for p, s in bids), default=0)
    max_ask_usd = max((p * s for p, s in asks), default=0)

    return {
        "mid_price": round(mid, 8),
        "best_bid": best_bid_p,
        "best_ask": best_ask_p,
        "spread_bps": round(spread_bps, 4),
        "imbalance_top1": round(imb1, 6),
        "imbalance_top5": round(imb5, 6),
        "imbalance_top10": round(imb10, 6),
        "microprice_bias": round(microprice_bias, 8),
        "total_bid_depth": round(total_bid_usd, 2),
        "total_ask_depth": round(total_ask_usd, 2),
        "depth_gradient": round(imb5 - imb10, 6),
        "max_single_bid": round(max_bid_usd, 2),
        "max_single_ask": round(max_ask_usd, 2),
    }


class OrderbookCollector:
    """Долгоживущий WS-клиент: подписка на orderbook.50 + периодическая агрегация → DB."""

    def __init__(self, symbols: list[str], aggregate_sec: int = AGGREGATE_SEC):
        self.symbols = symbols
        self.aggregate_sec = aggregate_sec
        self._books: dict[str, _BookState] = {s: _BookState() for s in symbols}
        self._lock = threading.Lock()
        self._running = False
        self._ws: websocket.WebSocketApp | None = None
        self._agg_thread: threading.Thread | None = None
        self._reconnect_delay = RECONNECT_DELAY_INITIAL
        self._stats = {"snapshots_saved": 0, "ws_messages": 0}

    def _on_open(self, ws):
        topics = [f"orderbook.{DEPTH}.{s}" for s in self.symbols]
        ws.send(json.dumps({"op": "subscribe", "args": topics}))
        logger.info("Orderbook WS connected. Subscribed to %d topics.", len(topics))
        self._reconnect_delay = RECONNECT_DELAY_INITIAL

    def _on_message(self, ws, raw_msg):
        try:
            msg = json.loads(raw_msg)
        except json.JSONDecodeError:
            return

        if "topic" not in msg or "data" not in msg:
            return

        self._stats["ws_messages"] += 1
        topic = msg["topic"]
        parts = topic.split(".")
        if len(parts) < 3:
            return
        symbol = parts[2]
        msg_type = msg.get("type", "")
        data = msg["data"]

        with self._lock:
            book = self._books.get(symbol)
            if not book:
                return
            bids = data.get("b", [])
            asks = data.get("a", [])
            if msg_type == "snapshot":
                book.apply_snapshot(bids, asks)
            else:
                book.apply_delta(bids, asks)

    def _on_error(self, ws, error):
        logger.warning("Orderbook WS error: %s", error)

    def _on_close(self, ws, close_status_code, close_msg):
        logger.info("Orderbook WS closed (code=%s). Reconnecting in %ds…",
                     close_status_code, self._reconnect_delay)
        if self._running:
            time.sleep(self._reconnect_delay)
            self._reconnect_delay = min(self._reconnect_delay * 2, RECONNECT_DELAY_MAX)
            self._connect()

    def _aggregate_loop(self):
        """Каждые aggregate_sec: вычислить features и сохранить в DB."""
        from crypto_analysis.models import OrderbookSnapshot
        from django.db import close_old_connections

        while self._running:
            time.sleep(self.aggregate_sec)
            now = datetime.now(timezone.utc)
            objs = []

            with self._lock:
                for symbol, book in self._books.items():
                    bids = book.sorted_bids(1)
                    asks = book.sorted_asks(1)
                    if not bids or not asks:
                        continue
                    mid = (bids[0][0] + asks[0][0]) / 2
                    feat = _compute_features(book, mid)
                    if feat is None:
                        continue
                    objs.append(OrderbookSnapshot(
                        symbol=symbol,
                        timestamp=now,
                        **feat,
                    ))

            if not objs:
                continue

            try:
                close_old_connections()
                OrderbookSnapshot.objects.bulk_create(objs, ignore_conflicts=True)
                self._stats["snapshots_saved"] += len(objs)
                if self._stats["snapshots_saved"] % 100 == 0:
                    logger.info(
                        "Orderbook snapshots saved: %d total, ws_messages: %d",
                        self._stats["snapshots_saved"], self._stats["ws_messages"],
                    )
            except Exception:
                logger.exception("Failed to save orderbook snapshots")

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
        logger.info("Starting orderbook collector for %d symbols.", len(self.symbols))
        self._agg_thread = threading.Thread(target=self._aggregate_loop, daemon=True)
        self._agg_thread.start()
        self._connect()

    def stop(self):
        self._running = False
        if self._ws:
            self._ws.close()
        logger.info(
            "Orderbook collector stopped. Total snapshots: %d, WS messages: %d",
            self._stats["snapshots_saved"], self._stats["ws_messages"],
        )
