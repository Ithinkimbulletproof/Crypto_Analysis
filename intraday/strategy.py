"""Causal, receive-time implementation of the prospective protocol in PROTOCOL.md."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

SYMBOLS = ("BTCUSDT", "ETHUSDT", "SOLUSDT")
MAX_AGE = {"book": 2_000, "trade": 5_000, "ticker": 5_000}
MAX_DELAY_MS = 2_000


@dataclass
class Totals:
    buy: float = 0
    sell: float = 0
    forced_buy: float = 0
    forced_sell: float = 0


@dataclass(frozen=True)
class Book:
    recv: int
    ts: int
    mid: float
    bid_depth: float
    ask_depth: float

    def opposed_depth(self, side: int) -> float:
        return self.ask_depth if side == 1 else self.bid_depth

    @classmethod
    def read(cls, recv: int, ts: int, data: dict) -> Book:
        bids, asks = data["bids"][:5], data["asks"][:5]
        if len(bids) < 5 or len(asks) < 5:
            raise ValueError("insufficient levels")
        bid, ask = float(bids[0][0]), float(asks[0][0])
        depth = []
        for levels in (bids, asks):
            notionals = [float(price) * float(size) for price, size in levels]
            if not all(math.isfinite(v) and v > 0 for v in notionals):
                raise ValueError("invalid depth")
            depth.append(sum(notionals))
        if not 0 < bid < ask:
            raise ValueError("crossed book")
        return cls(recv, ts, (bid + ask) / 2, *depth)


@dataclass
class Market:
    # The feed supplies a validated snapshot after any gap. The strategy also
    # discards all pre-gap flow, book baselines and forward-price observations.
    latest_ts: dict[str, int] = field(default_factory=dict)
    ready_since: int | None = None
    last_recv: int = -1
    last_second: int = -1
    next_burst: int = 0
    flow: dict[int, Totals] = field(default_factory=dict)
    books: deque[Book] = field(default_factory=deque)
    candidate: dict | None = None
    outcomes: deque[dict] = field(default_factory=deque)


class Strategy:
    def __init__(self):
        self.markets = {symbol: Market() for symbol in SYMBOLS}

    def _reset(self, symbol, reason):
        state = self.markets[symbol]
        rows = []
        if state.candidate:
            rows.append({**state.candidate, "kind": "skip", "reason": reason})
        rows.extend(
            {**watch, "kind": "outcome", "reason": "forward_mid_unavailable", "cause": reason}
            for watch in state.outcomes
        )
        if state.ready_since is not None:
            rows.append({"symbol": symbol, "kind": "quality", "reason": reason})
        self.markets[symbol] = Market(last_recv=state.last_recv)
        return rows

    def process(self, event: dict) -> tuple[dict | None, list[dict]]:
        kind, symbol = event["kind"], event["symbol"]
        if kind == "gap":
            rows = []
            for key in self.markets if symbol == "*" else (symbol,):
                if key in self.markets:
                    rows.extend(self._reset(key, "stream_gap"))
            return None, rows
        if symbol not in self.markets or kind not in (*MAX_AGE, "liquidation"):
            return None, []

        state = self.markets[symbol]
        now, ts, data = event["recv"], event["ts"], event["data"]
        if now < state.last_recv:
            return None, self._reset(symbol, "receive_clock_reversed")
        state.last_recv = now
        if not 0 <= now - ts <= MAX_DELAY_MS:
            return None, self._reset(symbol, f"{kind}_exchange_time_stale")

        rows = []
        # Check the *old* timestamps before replacing any of them. Otherwise a
        # simultaneous pause across every channel can disappear on resumption.
        for channel, last_ts in state.latest_ts.items():
            if now - last_ts > MAX_AGE[channel]:
                rows.extend(self._reset(symbol, f"{channel}_expired"))
                state = self.markets[symbol]
                break

        if kind in MAX_AGE:
            state.latest_ts[kind] = max(ts, state.latest_ts.get(kind, ts))
        if state.ready_since is None and len(state.latest_ts) == len(MAX_AGE):
            state.ready_since = now

        second = now // 1_000
        if kind == "trade" and data.get("block"):
            return None, rows  # Bilaterally negotiated trades do not sweep the public book.
        if kind in ("trade", "liquidation"):
            try:
                side = int(data["side"])
                notional = float(data["price"]) * float(data["qty"])
                if side not in (1, -1) or not math.isfinite(notional) or notional <= 0:
                    raise ValueError("invalid flow")
            except (KeyError, TypeError, ValueError, OverflowError):
                rows.extend(self._reset(symbol, f"invalid_{kind}"))
                return None, rows
            bins = state.flow.setdefault(second, Totals())
            if kind == "trade":
                if side == 1:
                    bins.buy += notional
                else:
                    bins.sell += notional
            elif side == 1:
                bins.forced_buy += notional
            else:
                bins.forced_sell += notional
        if kind != "book":
            return None, rows

        try:
            book = Book.read(now, ts, data)
        except (KeyError, IndexError, TypeError, ValueError, OverflowError):
            rows.extend(self._reset(symbol, "invalid_book"))
            return None, rows

        # Keep enough data to get the last book strictly before the burst.
        while state.books and state.books[0].recv < now - 9_000:
            state.books.popleft()
        state.books.append(book)
        rows.extend(self._forward_prices(state, book))
        signal = self._confirm(state, book, rows)
        if state.last_second == second:
            return signal, rows
        state.last_second = second
        for old_second in list(state.flow):
            if old_second < second - 65:
                del state.flow[old_second]
        if (
            state.ready_since is not None
            and state.ready_since <= (second - 65) * 1_000
            and now >= state.next_burst
        ):
            rows.extend(self._detect(state, book, symbol, second))
        return signal, rows

    @staticmethod
    def _detect(state: Market, book: Book, symbol: str, second: int) -> list[dict]:
        baseline = buy = sell = forced_buy = forced_sell = 0.0
        for key, amounts in state.flow.items():
            if second - 65 <= key < second - 5:
                baseline += amounts.buy + amounts.sell
            elif second - 5 <= key < second:
                buy += amounts.buy
                sell += amounts.sell
                forced_buy += amounts.forced_buy
                forced_sell += amounts.forced_sell
        total = buy + sell
        if baseline <= 0 or total < max(50_000, 3 * baseline / 12):
            return []
        side = 1 if buy >= sell else -1
        if max(buy, sell) < 0.8 * total:
            return []
        aligned, opposed = (forced_buy, forced_sell) if side == 1 else (forced_sell, forced_buy)
        if aligned < 10_000 or aligned <= opposed:
            return []
        start = (second - 5) * 1_000
        initial = next((b for b in reversed(state.books) if b.recv < start), None)
        state.next_burst = book.recv + 60_000
        details = {
            "symbol": symbol,
            "event_id": f"{symbol}-{book.recv}",
            "side": side,
            "detected_recv": book.recv,
            "window_start": start,
            "window_end": second * 1_000,
            "trade_buy": buy,
            "trade_sell": sell,
            "baseline_60s": baseline,
            "forced_aligned": aligned,
            "forced_opposed": opposed,
        }
        if initial is None or start - initial.ts > MAX_AGE["book"]:
            return [{**details, "kind": "skip", "reason": "preburst_book_missing"}]
        details.update(
            prebook_recv=initial.recv,
            pre_mid=initial.mid,
            pre_depth=initial.opposed_depth(side),
            burst_depth=book.opposed_depth(side),
        )
        if details["burst_depth"] > 0.8 * details["pre_depth"]:
            return [{**details, "kind": "skip", "reason": "book_not_depleted"}]
        state.candidate = details
        return [{**details, "kind": "burst", "reason": "flow_liquidation_depletion"}]

    @staticmethod
    def _confirm(state: Market, book: Book, rows: list) -> dict | None:
        candidate = state.candidate
        if candidate is None or book.recv < candidate["detected_recv"] + 2_000:
            return None
        state.candidate = None
        if book.recv > candidate["detected_recv"] + 4_000:
            rows.append({**candidate, "kind": "skip", "reason": "confirmation_expired"})
            return None
        side = candidate["side"]
        depth = book.opposed_depth(side)
        recovery = (depth - candidate["burst_depth"]) / (
            candidate["pre_depth"] - candidate["burst_depth"]
        )
        move = side * (book.mid / candidate["pre_mid"] - 1) * 10_000
        continuation = recovery <= 0.5 and move >= 2
        label = "continuation" if continuation else "fading"
        values = {
            **candidate,
            "recv": book.recv,
            "ts": book.ts,
            "classification": label,
            "decision_recv": book.recv,
            "decision_mid": book.mid,
            "decision_depth": depth,
            "recovery": recovery,
            "move_bps": move,
        }
        watch_keys = (
            "event_id",
            "symbol",
            "classification",
            "side",
            "decision_recv",
            "decision_mid",
        )
        state.outcomes.append({key: values[key] for key in watch_keys})
        rows.append({**values, "kind": "signal" if continuation else "skip", "reason": label})
        return values if continuation else None

    @staticmethod
    def _forward_prices(state: Market, book: Book) -> list[dict]:
        rows = []
        while state.outcomes and book.recv >= state.outcomes[0]["decision_recv"] + 600_000:
            watch = state.outcomes.popleft()
            result = {**watch, "kind": "outcome", "observed_recv": book.recv}
            if book.recv > watch["decision_recv"] + 602_000:
                result.update(reason="forward_mid_unavailable", cause="forward_book_expired")
            else:
                move = watch["side"] * (book.mid / watch["decision_mid"] - 1) * 10_000
                result.update(reason="forward_mid_10m", forward_bps=move)
            rows.append(result)
        return rows
