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

# ── Wall detection thresholds ────────────────────────────────────────────
# Wall = крупный одиночный price-level в orderbook, >= порога в USD.
# При исчезновении (delete) за короткое время регистрируем событие WallEvent.
# Первая итерация (200k/2M) оказалась слишком жёсткой — WallEvent оставался пустым
# за 10 дней. Понижаем в 2–3 раза, чтобы сохранять средние стены тоже.
WALL_MIN_USD_DEFAULT = 75_000.0            # альты (SOL, AVAX и т.п.)
WALL_MIN_USD_OVERRIDES = {
    "BTCUSDT": 800_000.0,
    "ETHUSDT": 400_000.0,
    "SOLUSDT": 200_000.0,
    "BNBUSDT": 150_000.0,
    "XRPUSDT": 100_000.0,
    "DOGEUSDT": 100_000.0,
    "ADAUSDT": 80_000.0,
}
WALL_MIN_LIFETIME_SEC = 2.0                # <2s — шум, игнорируем
WALL_MAX_DISTANCE_BPS = 100.0              # игнорируем стены дальше 1%
WALL_DECAY_THRESHOLD = 0.25                # "исчезла" если size < 25% от peak
WALL_EVENT_FLUSH_SEC = 30.0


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
        # A1 (16.06.2026): best-level size (USD) для Cont-Kukanov OFI.
        "best_bid_size": round(best_bid_p * best_bid_s, 2),
        "best_ask_size": round(best_ask_p * best_ask_s, 2),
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


class _WallTracker:
    """
    Track lifecycle of large orderbook walls per symbol.

    Логика:
      - Level считается "wall", если size_usd ≥ threshold (и расстояние < WALL_MAX_DISTANCE_BPS).
      - При появлении (price-level >= threshold впервые) → фиксируем spawn.
      - Каждый тик обновляем peak_size_usd и min_distance_bps.
      - Level считается "исчезнувшим", если он был удалён из books
        ИЛИ size упал ниже WALL_DECAY_THRESHOLD × peak.
      - Время жизни < WALL_MIN_LIFETIME_SEC → отбрасываем (шум).
      - was_filled = True, если цена пришла на уровень (distance_bps ≤ 1) до исчезновения.
    """

    def __init__(self):
        # key = (symbol, side, price) → active wall dict
        self._active: dict[tuple[str, str, float], dict] = {}
        self._pending_events: list[dict] = []
        self._lock = threading.Lock()

    def _threshold(self, symbol: str) -> float:
        return WALL_MIN_USD_OVERRIDES.get(symbol, WALL_MIN_USD_DEFAULT)

    def update(
        self,
        symbol: str,
        mid: float,
        bids: list[tuple[float, float]],
        asks: list[tuple[float, float]],
        now: datetime,
    ):
        """
        Полный snapshot top-N levels. Вызывается из aggregate_loop каждые aggregate_sec.
        Обновляет активные стены и генерирует события для исчезнувших.
        """
        if mid <= 0:
            return

        threshold = self._threshold(symbol)
        current_levels: dict[tuple[str, str, float], float] = {}

        for price, size in bids:
            if price <= 0 or size <= 0:
                continue
            distance_bps = abs(mid - price) / mid * 10000.0
            if distance_bps > WALL_MAX_DISTANCE_BPS:
                continue
            size_usd = price * size
            if size_usd >= threshold:
                current_levels[(symbol, "bid", round(price, 8))] = size_usd

        for price, size in asks:
            if price <= 0 or size <= 0:
                continue
            distance_bps = abs(price - mid) / mid * 10000.0
            if distance_bps > WALL_MAX_DISTANCE_BPS:
                continue
            size_usd = price * size
            if size_usd >= threshold:
                current_levels[(symbol, "ask", round(price, 8))] = size_usd

        with self._lock:
            # 1) Update active + detect new
            for key, size_usd in current_levels.items():
                _, side, price = key
                wall = self._active.get(key)
                if wall is None:
                    distance_bps = abs(mid - price) / mid * 10000.0
                    signed_distance = -distance_bps if side == "bid" else distance_bps
                    wall = {
                        "symbol": symbol,
                        "side": side,
                        "price": price,
                        "spawned_at": now,
                        "initial_size_usd": size_usd,
                        "peak_size_usd": size_usd,
                        "mid_at_spawn": mid,
                        "distance_from_mid_bps_at_spawn": round(signed_distance, 4),
                        "min_distance_bps": distance_bps,
                        "last_seen_at": now,
                    }
                    self._active[key] = wall
                else:
                    if size_usd > wall["peak_size_usd"]:
                        wall["peak_size_usd"] = size_usd
                    distance_bps = abs(mid - price) / mid * 10000.0
                    if distance_bps < wall["min_distance_bps"]:
                        wall["min_distance_bps"] = distance_bps
                    wall["last_seen_at"] = now
                    wall["_last_size_usd"] = size_usd

            # 2) Detect disappearances: active keys not in current_levels OR size decayed
            gone_keys = []
            for key, wall in self._active.items():
                if key[0] != symbol:
                    continue
                curr_size = current_levels.get(key)
                if curr_size is None:
                    gone_keys.append(key)
                elif curr_size < wall["peak_size_usd"] * WALL_DECAY_THRESHOLD:
                    gone_keys.append(key)

            for key in gone_keys:
                wall = self._active.pop(key)
                duration = (now - wall["spawned_at"]).total_seconds()
                if duration < WALL_MIN_LIFETIME_SEC:
                    continue
                was_filled = wall["min_distance_bps"] <= 1.0  # дошла ли цена
                self._pending_events.append({
                    "symbol": wall["symbol"],
                    "side": wall["side"],
                    "price": wall["price"],
                    "spawned_at": wall["spawned_at"],
                    "disappeared_at": now,
                    "duration_sec": round(duration, 2),
                    "initial_size_usd": round(wall["initial_size_usd"], 2),
                    "peak_size_usd": round(wall["peak_size_usd"], 2),
                    "mid_at_spawn": wall["mid_at_spawn"],
                    "distance_from_mid_bps_at_spawn": wall["distance_from_mid_bps_at_spawn"],
                    "was_filled": was_filled,
                    "min_distance_bps": round(wall["min_distance_bps"], 4),
                })

    def drain_events(self) -> list[dict]:
        with self._lock:
            out = self._pending_events
            self._pending_events = []
            return out


class OrderbookCollector:
    """Долгоживущий WS-клиент: подписка на orderbook.50 + периодическая агрегация → DB."""

    def __init__(self, symbols: list[str], aggregate_sec: int = AGGREGATE_SEC):
        self.symbols = symbols
        self.aggregate_sec = aggregate_sec
        self._books: dict[str, _BookState] = {s: _BookState() for s in symbols}
        self._wall_tracker = _WallTracker()
        self._lock = threading.Lock()
        self._running = False
        self._ws: websocket.WebSocketApp | None = None
        self._agg_thread: threading.Thread | None = None
        self._reconnect_delay = RECONNECT_DELAY_INITIAL
        self._stats = {"snapshots_saved": 0, "ws_messages": 0, "wall_events_saved": 0}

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
        """Каждые aggregate_sec: вычислить features, обновить wall tracker, сохранить в DB."""
        from crypto_analysis.models import OrderbookSnapshot, WallEvent
        from django.db import close_old_connections

        while self._running:
            time.sleep(self.aggregate_sec)
            now = datetime.now(timezone.utc)
            objs = []

            with self._lock:
                for symbol, book in self._books.items():
                    bids_1 = book.sorted_bids(1)
                    asks_1 = book.sorted_asks(1)
                    if not bids_1 or not asks_1:
                        continue
                    mid = (bids_1[0][0] + asks_1[0][0]) / 2
                    feat = _compute_features(book, mid)
                    if feat is None:
                        continue
                    objs.append(OrderbookSnapshot(
                        symbol=symbol,
                        timestamp=now,
                        **feat,
                    ))

                    # Wall lifecycle tracking на полном DEPTH
                    bids_full = book.sorted_bids(DEPTH)
                    asks_full = book.sorted_asks(DEPTH)
                    self._wall_tracker.update(symbol, mid, bids_full, asks_full, now)

            if objs:
                try:
                    close_old_connections()
                    OrderbookSnapshot.objects.bulk_create(objs, ignore_conflicts=True)
                    self._stats["snapshots_saved"] += len(objs)
                    if self._stats["snapshots_saved"] % 100 == 0:
                        logger.info(
                            "Orderbook snapshots saved: %d total, ws_messages: %d, walls: %d",
                            self._stats["snapshots_saved"], self._stats["ws_messages"],
                            self._stats["wall_events_saved"],
                        )
                except Exception:
                    logger.exception("Failed to save orderbook snapshots")

            # Сохраняем wall events (появились/исчезли)
            wall_events = self._wall_tracker.drain_events()
            if wall_events:
                try:
                    close_old_connections()
                    WallEvent.objects.bulk_create(
                        [WallEvent(**e) for e in wall_events],
                        ignore_conflicts=True,
                    )
                    self._stats["wall_events_saved"] += len(wall_events)
                    logger.info(
                        "WallEvents: +%d (spoof=%d filled=%d) total=%d",
                        len(wall_events),
                        sum(1 for e in wall_events if not e["was_filled"]),
                        sum(1 for e in wall_events if e["was_filled"]),
                        self._stats["wall_events_saved"],
                    )
                except Exception:
                    logger.exception("Failed to save WallEvent batch")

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
            "Orderbook collector stopped. Total snapshots: %d, WS messages: %d, wall_events: %d",
            self._stats["snapshots_saved"], self._stats["ws_messages"],
            self._stats["wall_events_saved"],
        )
