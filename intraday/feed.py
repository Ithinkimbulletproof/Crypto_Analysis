"""Public Bybit linear market data. No account, credentials or order API."""

import json
import math
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from threading import Event
from urllib.parse import urlencode
from urllib.request import urlopen

from websockets.exceptions import WebSocketException
from websockets.sync.client import connect

SYMBOLS = ("BTCUSDT", "ETHUSDT", "SOLUSDT")
PUBLIC_SOCKET = "wss://stream.bybit.com/v5/public/linear"
PUBLIC_MARKET = "https://api.bybit.com/v5/market/"
FUNDING_PUBLICATION_GRACE_MS = 120_000
FUNDING_RECHECK_MS = 600_000
TOPICS = [
    f"{prefix}.{symbol}"
    for symbol in SYMBOLS
    for prefix in ("orderbook.50", "publicTrade", "allLiquidation", "tickers")
]


class FeedError(ValueError):
    """An incomplete or inconsistent exchange message requires a new subscription."""


def now_ms():
    return time.time_ns() // 1_000_000


def event(kind, symbol, ts, recv, **data):
    return {"kind": kind, "symbol": symbol, "ts": int(ts), "recv": recv, "data": data}


def notice(kind, reason, symbol="*", **details):
    now = now_ms()
    return event(kind, symbol, now, now, reason=reason, clock="local", **details)


def number(value):
    result = float(value)
    if not math.isfinite(result):
        raise FeedError("nonfinite_market_value")
    return result


def positive(value):
    result = number(value)
    if result <= 0:
        raise FeedError("nonpositive_market_value")
    return result


def update_levels(levels, rows):
    for raw_price, raw_qty in rows:
        price, qty = positive(raw_price), number(raw_qty)
        if qty < 0:
            raise FeedError("negative_book_size")
        if qty:
            levels[price] = qty
        else:
            levels.pop(price, None)


class Decoder:
    """State exists for the lifetime of a single acknowledged connection."""

    def __init__(self):
        self.books = {}
        self.tickers = {}
        self.trade_ids = {s: OrderedDict() for s in SYMBOLS}

    def decode(self, frame, recv):
        topic = frame["topic"]
        if topic not in TOPICS:
            raise FeedError("unexpected_topic")
        prefix, symbol = topic.rsplit(".", 1)
        published = int(frame["ts"])
        data = frame["data"]
        if prefix == "orderbook.50":
            yield from self._book(symbol, frame, recv)
        elif prefix == "tickers":
            if data["symbol"] != symbol:
                raise FeedError("ticker_symbol_mismatch")
            if frame["type"] == "snapshot":
                self.tickers[symbol] = {}
            elif frame["type"] != "delta" or symbol not in self.tickers:
                raise FeedError("ticker_without_snapshot")
            ticker = self.tickers[symbol]
            for key in ("markPrice", "fundingRate", "nextFundingTime"):
                if key in data:
                    ticker[key] = data[key]
            yield event(
                "ticker",
                symbol,
                published,
                recv,
                mark=positive(ticker["markPrice"]),
                rate=number(ticker["fundingRate"]),
                next_funding=int(ticker["nextFundingTime"]),
            )
        else:
            is_trade = prefix == "publicTrade"
            for row in data:
                if row["s"] != symbol or row["S"] not in ("Buy", "Sell"):
                    raise FeedError("invalid_flow_side_or_symbol")
                details = {}
                side = 1 if row["S"] == "Buy" else -1
                if is_trade:
                    # One seq can contain several frames with distinct trade IDs.
                    trade_id = row["i"]
                    recent = self.trade_ids[symbol]
                    if trade_id in recent:
                        continue
                    recent[trade_id] = True
                    if len(recent) > 8192:
                        recent.popitem(last=False)
                    details.update(
                        id=trade_id,
                        block=row.get("BT", False),
                        rpi=row.get("RPI", False),
                        seq=row.get("seq"),
                    )
                else:
                    # allLiquidation.S is the liquidated position; p is bankruptcy price.
                    side = -side
                yield event(
                    "trade" if is_trade else "liquidation",
                    symbol,
                    row["T"],
                    recv,
                    price=positive(row["p"]),
                    qty=positive(row["v"]),
                    side=side,
                    published=published,
                    **details,
                )

    def _book(self, symbol, frame, recv):
        data = frame["data"]
        if data["s"] != symbol:
            raise FeedError("book_symbol_mismatch")
        update, seq = int(data["u"]), int(data["seq"])
        previous = self.books.get(symbol)
        snapshot = frame["type"] == "snapshot"
        if snapshot:
            if previous is not None:
                yield event("gap", symbol, frame["ts"], recv, reason="book_resnapshot")
            bids, asks = {}, {}
        else:
            if frame["type"] != "delta" or previous is None or update == 1:
                raise FeedError("book_without_snapshot")
            bids, asks, last_update, last_seq = previous
            if update == last_update and seq == last_seq:
                return
            # V5 u and cross-seq are not specified as consecutive. TCP preserves order.
            if (
                update <= last_update
                or seq < last_seq
                or int(data.get("pu", last_update)) != last_update
            ):
                raise FeedError("book_sequence_break")
        update_levels(bids, data["b"])
        update_levels(asks, data["a"])
        if not bids or not asks or max(bids) >= min(asks):
            raise FeedError("empty_or_crossed_book")
        self.books[symbol] = bids, asks, update, seq
        # The execution and feature contract uses only publicly displayed top five levels.
        yield event(
            "book",
            symbol,
            frame.get("cts", frame["ts"]),
            recv,
            bids=sorted(bids.items(), reverse=True)[:5],
            asks=sorted(asks.items())[:5],
            u=update,
            seq=seq,
            snapshot=snapshot,
            published=int(frame["ts"]),
        )


def market_get(path, symbol, **parameters):
    if (
        path not in {"instruments-info", "funding/history", "mark-price-kline"}
        or symbol not in SYMBOLS
    ):
        raise FeedError("unrecognized_public_resource")
    query = urlencode(dict(category="linear", symbol=symbol, **parameters))
    with urlopen(f"{PUBLIC_MARKET}{path}?{query}", timeout=5) as response:
        payload = json.load(response)
    if payload["retCode"] != 0 or payload["result"].get("category") != "linear":
        raise FeedError("public_rest_response_error")
    return payload["result"]["list"], int(payload["time"])


def metadata(symbol):
    rows, exchange_time = market_get("instruments-info", symbol)
    if len(rows) != 1:
        raise FeedError("missing_instrument")
    spec = rows[0]
    if (spec["symbol"], spec["contractType"], spec["settleCoin"]) != (
        symbol,
        "LinearPerpetual",
        "USDT",
    ):
        raise FeedError("wrong_contract_type")
    limits = spec["lotSizeFilter"]
    return event(
        "metadata",
        symbol,
        exchange_time,
        now_ms(),
        status=spec["status"],
        qty_step=positive(limits["qtyStep"]),
        min_qty=positive(limits["minOrderQty"]),
        min_notional=positive(limits["minNotionalValue"]),
        max_qty=positive(limits["maxMktOrderQty"]),
        tick_size=positive(spec["priceFilter"]["tickSize"]),
        funding_interval_min=int(spec["fundingInterval"]),
    )


def settlements(symbol, start, end, stopping=None):
    """Return settled charges followed by the fully queried inclusive range.

    Only certify history at least two minutes old by both local and exchange clocks.
    Empty successful queries are distinct from a network failure or missing mark.
    """
    if start > end:
        return []
    covered_end = end
    records = {}
    while end >= start:
        if stopping is not None and stopping.is_set():
            return []
        rows, exchange_time = market_get(
            "funding/history", symbol, startTime=start, endTime=end, limit=200
        )
        covered_end = min(covered_end, exchange_time - FUNDING_PUBLICATION_GRACE_MS)
        for row in rows:
            ts = int(row["fundingRateTimestamp"])
            if row["symbol"] != symbol or not start <= ts <= end:
                raise FeedError("funding_history_range_mismatch")
            records[ts] = number(row["fundingRate"])
        if len(rows) < 200:
            break
        end = min(int(r["fundingRateTimestamp"]) for r in rows) - 1
    result = []
    for ts, rate in sorted(records.items()):
        if stopping is not None and stopping.is_set():
            return []
        if ts > covered_end:
            break
        rows, _ = market_get(
            "mark-price-kline", symbol, interval="1", start=ts, end=ts + 59_999, limit=1
        )
        if not rows or int(rows[0][0]) != ts:
            raise FeedError("funding_mark_unavailable")
        result.append(
            event(
                "funding",
                symbol,
                ts,
                now_ms(),
                funding_ts=ts,
                rate=rate,
                mark=positive(rows[0][1]),
                mark_source="settlement_minute_open",
            )
        )
    if covered_end >= start:
        result.append(
            event(
                "health",
                symbol,
                exchange_time,
                now_ms(),
                reason="funding_history_checked",
                start=start,
                end=covered_end,
            )
        )
    return result


class PublicRest:
    """Slow HTTP reads run beside the socket. Availability is stamped on delivery."""

    def __init__(self, funding_since):
        self.pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="public-market")
        self.jobs = {}
        self.next_check = {}
        self.since = dict.fromkeys(SYMBOLS, funding_since)
        self.origin = funding_since
        self.stopping = Event()

    def poll(self):
        current = time.monotonic()
        for symbol in SYMBOLS:
            for kind in ("metadata", "funding"):
                key = (symbol, kind)
                future = self.jobs.get(key)
                if future is not None:
                    if not future.done():
                        continue
                    del self.jobs[key]
                    try:
                        result = future.result()
                        events = [result] if kind == "metadata" else result
                        for row in events:
                            row["data"]["http_recv"] = row["recv"]
                            row["recv"] = now_ms()
                            if row["data"].get("reason") == "funding_history_checked":
                                self.since[symbol] = max(
                                    self.origin, row["data"]["end"] + 1 - FUNDING_RECHECK_MS
                                )
                            yield row
                        self.next_check[key] = current + (1800 if kind == "metadata" else 30)
                    except (
                        OSError,
                        HTTPException,
                        ValueError,
                        KeyError,
                        TypeError,
                        IndexError,
                    ) as exc:
                        self.next_check[key] = current + 10
                        yield notice("health", f"{kind}_unavailable", symbol, error=error_name(exc))
                if current >= self.next_check.get(key, 0):
                    if kind == "metadata":
                        self.jobs[key] = self.pool.submit(metadata, symbol)
                    else:
                        self.jobs[key] = self.pool.submit(
                            settlements,
                            symbol,
                            self.since[symbol],
                            now_ms() - FUNDING_PUBLICATION_GRACE_MS,
                            self.stopping,
                        )

    def close(self):
        self.stopping.set()
        self.pool.shutdown(wait=False, cancel_futures=True)


def error_name(exc):
    # Error strings from proxy/HTTP libraries can include environment credentials.
    return str(exc) if isinstance(exc, FeedError) else type(exc).__name__


def connection(ws, stop, on_idle, rest):
    decoder = Decoder()
    ws.send(json.dumps({"op": "subscribe", "args": TOPICS, "req_id": "paper-market"}))
    start = last_ping = last_check = time.monotonic()
    # A silent liquidation channel is normal. The other three have independent deadlines.
    deadlines = {"orderbook.50": 5, "tickers": 10, "publicTrade": 30}
    activity = {f"{p}.{s}": start for s in SYMBOLS for p in deadlines}
    approved = False
    early = []
    while not stop():
        now = time.monotonic()
        if now - last_check >= 0.25:
            yield from rest.poll()
            if not approved and now - start > 5:
                raise FeedError("subscribe_timeout")
            for topic, seen in activity.items():
                if now - seen > deadlines[topic.rsplit(".", 1)[0]]:
                    raise FeedError("topic_timeout_" + topic)
            last_check = now
        if now - last_ping >= 18:
            ws.send('{"op":"ping"}')
            last_ping = now
        try:
            raw = ws.recv(timeout=0.25)
        except TimeoutError:
            if on_idle:
                on_idle()
            continue
        recv = now_ms()
        frame = json.loads(raw)
        if "topic" not in frame:
            if frame.get("op") != "subscribe":
                continue
            if frame.get("success") is not True or frame.get("req_id") != "paper-market":
                raise FeedError("subscription_rejected")
            approved = True
            yield event(
                "health", "*", recv, recv, reason="subscribed", clock="local", topics=TOPICS
            )
            # Never act on a pre-ack frame until all topics are acknowledged.
            for pending, arrived in early:
                for item in decoder.decode(pending, recv):
                    item["data"]["wire_recv"] = arrived
                    yield item
            early.clear()
            continue
        topic = frame["topic"]
        if topic in activity:
            activity[topic] = time.monotonic()
        if not approved:
            if len(early) >= 2048:
                raise FeedError("excess_data_before_subscribe")
            early.append((frame, recv))
            continue
        yield from decoder.decode(frame, recv)


def stream(stop_callable, on_idle=None, *, funding_since=None):
    """Yield normalized events in local observation order, reconnecting after gaps.

    On resume, pass the oldest unsettled position time as funding_since (Unix ms).
    Administrative notices without an exchange timestamp explicitly use a local clock.
    """
    rest = PublicRest(now_ms() - 180_000 if funding_since is None else funding_since)
    backoff = 1
    try:
        while not stop_callable():
            yield from rest.poll()
            start = time.monotonic()
            try:
                with connect(PUBLIC_SOCKET, open_timeout=5, close_timeout=1, max_queue=128) as ws:
                    yield from connection(ws, stop_callable, on_idle, rest)
            except (
                WebSocketException,
                OSError,
                ValueError,
                TypeError,
                IndexError,
                KeyError,
            ) as exc:
                yield notice("gap", "connection_reset", error=error_name(exc))
                if time.monotonic() - start > 60:
                    backoff = 1
                until = time.monotonic() + backoff
                while not stop_callable() and time.monotonic() < until:
                    yield from rest.poll()
                    if on_idle:
                        on_idle()
                    time.sleep(0.1)
                backoff = min(30, backoff * 2)
    finally:
        rest.close()
