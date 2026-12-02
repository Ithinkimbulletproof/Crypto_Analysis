"""Deterministic local taker ledger. This module has no network or order client."""

import itertools
from copy import deepcopy
from decimal import ROUND_FLOOR, Decimal
from math import isfinite

SYMBOLS = ("BTCUSDT", "ETHUSDT", "SOLUSDT")
START = 10_000.0
POSITION_CAP = 500.0
TOTAL_CAP = 1_000.0
DAILY_LOSS = 100.0
FEE = 0.00055
SLIP = 0.0002
STOP_LOSS = 0.0035
TAKE_PROFIT = 0.007
HOLD_MS = 600_000
LATENCY_MS = 300
BOOK_AGE = 2_000
TICKER_AGE = 5_000
ENTRY_TTL = 5_000
METADATA_AGE = 35 * 60_000
DAY_MS = 86_400_000


def _fresh(item, now, age):
    return item and 0 <= now - item["recv"] <= age and 0 <= now - item["ts"] <= age


def _invalid_market_packet(kind, data):
    try:
        if kind == "ticker":
            return not (
                isfinite(float(data["mark"]))
                and float(data["mark"]) > 0
                and isfinite(float(data["rate"]))
                and int(data["next_funding"]) > 0
            )
        return data["side"] not in (-1, 1) or not all(
            isfinite(float(data[k])) and float(data[k]) > 0 for k in ("qty", "price")
        )
    except (ValueError, TypeError, KeyError, OverflowError):
        return True


def _levels(data):
    """Reject an incomplete/crossed/malformed snapshot rather than simulating against it."""
    try:
        bids = [(float(p), float(q)) for p, q in data["bids"]]
        asks = [(float(p), float(q)) for p, q in data["asks"]]
    except (KeyError, TypeError, ValueError):
        return None
    if not bids or not asks or not all(isfinite(x) and x > 0 for pq in bids + asks for x in pq):
        return None
    if bids[0][0] >= asks[0][0]:
        return None
    if any(a[0] <= b[0] for a, b in itertools.pairwise(bids)):
        return None
    if any(a[0] >= b[0] for a, b in itertools.pairwise(asks)):
        return None
    return {"bids": bids, "asks": asks, "mid": (bids[0][0] + asks[0][0]) / 2}


def _execution(book, side, qty):
    """All-or-nothing against displayed levels, then additional adverse slippage."""
    levels = book["asks"] if side > 0 else book["bids"]
    left = qty
    value = 0.0
    for price, size in levels:
        take = min(left, size)
        value += take * price
        left -= take
        if left <= qty * 1e-12:
            px = value / qty * (1 + side * SLIP)
            spread = qty * side * (levels[0][0] - book["mid"])
            slip = qty * side * (px - levels[0][0])
            return {"px": px, "fee": qty * px * FEE, "spread": spread, "slippage": slip}
    return None


def _mark_exit(book, pos):
    if not book:
        return pos["last_px"]
    side = -pos["side"]
    fill = _execution(book, side, pos["qty"])
    if fill:
        return fill["px"]
    # Mark risk conservatively with thin depth. Closing still needs displayed quantity.
    levels = book["asks"] if side > 0 else book["bids"]
    return levels[-1][0] * (1 + side * SLIP)


class Broker:
    def __init__(self):
        self.cash = START
        self.books = {}
        self.tickers = {}
        self.trades = {}
        self.metadata = {}
        self.positions = {}
        self.pending = {}
        self.obligations = {}
        self.closed_pending = {}
        self.day = None
        self.day_start = START
        self.daily_halt = False
        self.last_recv = 0

    def dump(self):
        return deepcopy(vars(self))

    @classmethod
    def restore(cls, state):
        broker = cls()
        for name in vars(broker):
            if name in state:
                setattr(broker, name, deepcopy(state[name]))
        return broker

    def equity(self):
        equity = self.cash
        for sym, pos in self.positions.items():
            book = self.books.get(sym)
            price = _mark_exit(book, pos)
            equity += pos["side"] * pos["qty"] * (price - pos["entry_px"])
            equity -= pos["qty"] * price * FEE
        return equity

    def _budget(self, symbol):
        exposure = sum(p["budget"] for s, p in self.pending.items() if s != symbol)
        for sym, pos in self.positions.items():
            book = self.books.get(sym)
            current = book["mid"] if book else pos["last_px"]
            exposure += pos["qty"] * max(current, pos["entry_px"])
        return max(0.0, min(POSITION_CAP, min(TOTAL_CAP, self.equity()) - exposure))

    def _entry_guard(self, sym, now, stop):
        if stop:
            return "manual_stop"
        if self.daily_halt:
            return "daily_loss_limit"
        if sym in self.positions:
            return "position_open"
        if self.obligations:
            return "funding_reconciliation_pending"
        meta = self.metadata.get(sym)
        if not meta or meta.get("status") != "Trading" or now - meta["recv"] > METADATA_AGE:
            return "instrument_unavailable"
        if not _fresh(self.books.get(sym), now, BOOK_AGE):
            return "stale_book"
        if not _fresh(self.trades.get(sym), now, TICKER_AGE):
            return "stale_trade_stream"
        ticker = self.tickers.get(sym)
        if not _fresh(ticker, now, TICKER_AGE) or ticker["next_funding"] <= now:
            return "stale_funding_ticker"
        return None

    def _size(self, sym, side, budget, ceiling=None):
        book = self.books[sym]
        meta = self.metadata[sym]
        levels = book["asks"] if side > 0 else book["bids"]
        # Budget against the worst displayed fill or current midpoint, whichever costs more.
        cap_px = max(levels[-1][0] * (1 + side * SLIP), book["mid"])
        step = Decimal(str(meta["qty_step"]))
        qty = Decimal(str(budget / cap_px))
        if "max_qty" in meta:
            qty = min(qty, Decimal(str(meta["max_qty"])))
        if ceiling is not None:
            qty = min(qty, Decimal(str(ceiling)))
        qty = float((qty / step).to_integral_value(rounding=ROUND_FLOOR) * step)
        if qty <= 0 or qty < float(meta["min_qty"]):
            return None
        fill = _execution(book, side, qty)
        if fill and qty * min(fill["px"], book["mid"]) >= float(meta["min_notional"]):
            return qty, fill
        return None

    def _gap(self, sym, reason, now, log):
        if sym in self.pending:
            del self.pending[sym]
            log("skip", sym, reason)
        if sym in self.positions:
            pos = self.positions[sym]
            pos["data_gap"] = True
            self._request_exit(pos, sym, reason, now, log)
        self.books.pop(sym, None)
        self.tickers.pop(sym, None)
        self.trades.pop(sym, None)

    @staticmethod
    def _request_exit(pos, sym, reason, now, log):
        if pos["exit_request"] is None:
            pos["exit_request"] = {"recv": now, "reason": reason}
            log("decision", sym, reason, action="close", trade_id=pos["trade_id"])

    def _funding_due(self, sym, ts, log, official=False):
        pos = self.positions.get(sym)
        if pos:
            expected = pos["next_funding"]
            if expected is not None and expected <= ts:
                self._add_due(sym, pos, expected, log)
                pos["next_funding"] = None
            if official:
                self._add_due(sym, pos, ts, log)
        if official:
            for record in self.closed_pending.values():
                if record["symbol"] == sym and ts <= record["exit_ts"]:
                    self._add_due(sym, record, ts, log)

    def _add_due(self, sym, record, ts, log):
        if ts <= record["entry_ts"] or ts in record["funding_times"]:
            return
        trade_id = record["trade_id"]
        record["funding_times"].append(ts)
        self.obligations[f"{trade_id}@{ts}"] = {
            "trade_id": trade_id,
            "symbol": sym,
            "ts": ts,
            "signed_qty": record["side"] * record["qty"],
        }
        record["funding_pending"] += 1
        log("funding_due", sym, "await_settlement", trade_id=trade_id, funding_ts=ts)

    def _checked_history(self, sym, start, end, log):
        records = list(self.closed_pending.values())
        if sym in self.positions:
            records.append(self.positions[sym])
        for record in records:
            if record.get("symbol", sym) != sym or start > record["coverage_until"] + 1:
                continue
            record["coverage_until"] = max(record["coverage_until"], end)
            if "exit_ts" not in record or record["coverage_until"] < record["exit_ts"]:
                continue
            trade_id = record["trade_id"]
            key = f"{trade_id}~coverage@{record['entry_ts']}"
            if not self.obligations.pop(key, None):
                continue
            record["funding_pending"] -= 1
            log(
                "funding_adjustment",
                sym,
                "history_interval_reconciled",
                trade_id=trade_id,
                funding=0.0,
                funding_total=record["funding"],
                net=record["net"],
                funding_pending=record["funding_pending"],
            )
            if not record["funding_pending"]:
                del self.closed_pending[trade_id]

    def _settle(self, sym, ts, data, log):
        mark = data.get("mark")
        rate = data.get("rate")
        if mark is None or rate is None or not isfinite(float(rate)):
            return
        mark = float(mark)
        if not isfinite(mark) or mark <= 0:
            return
        for key, due in list(self.obligations.items()):
            if due["symbol"] != sym or due.get("ts") != ts:
                continue
            amount = -due["signed_qty"] * mark * float(rate)
            self.cash += amount
            trade_id = due["trade_id"]
            pos = self.positions.get(sym)
            closed = not pos or pos["trade_id"] != trade_id
            record = self.closed_pending[trade_id] if closed else pos
            record["funding"] += amount
            record["funding_pending"] -= 1
            fields = {
                "trade_id": trade_id,
                "funding": amount,
                "funding_total": record["funding"],
                "funding_pending": record["funding_pending"],
                "rate": float(rate),
                "mark": mark,
                "mark_source": data.get("mark_source", "settlement_minute_open"),
                "funding_ts": ts,
            }
            if closed:
                record["net"] += amount
                fields["net"] = record["net"]
                if not record["funding_pending"]:
                    del self.closed_pending[trade_id]
            del self.obligations[key]
            log("funding_adjustment" if closed else "funding", sym, "settled_rate", **fields)

    def _close(self, sym, book, fill, now, log):
        pos = self.positions.pop(sym)
        qty = pos["qty"]
        gross = pos["side"] * qty * (book["mid"] - pos["entry_mid"])
        fee = pos["entry_fee"] + fill["fee"]
        spread = pos["entry_spread"] + fill["spread"]
        slip = pos["entry_slippage"] + fill["slippage"]
        net = gross - spread - slip - fee + pos["funding"]
        self.cash += pos["side"] * qty * (fill["px"] - pos["entry_px"]) - fill["fee"]
        if pos["data_gap"] and pos["coverage_until"] < book["ts"]:
            # REST may catch up after the first tradable book, across several settlements.
            self.obligations[f"{pos['trade_id']}~coverage@{pos['entry_ts']}"] = {
                "trade_id": pos["trade_id"],
                "symbol": sym,
                "through": book["ts"],
            }
            pos["funding_pending"] += 1
        if pos["funding_pending"]:
            self.closed_pending[pos["trade_id"]] = {
                **pos,
                "net": net,
                "exit_ts": book["ts"],
                "symbol": sym,
            }
        intent = pos.pop("exit_request")
        log(
            "exit",
            sym,
            intent["reason"],
            **pos,
            gross=gross,
            net=net,
            fee=fee,
            spread=spread,
            slippage=slip,
            exit_ts=book["ts"],
            exit_recv=now,
            exit_px=fill["px"],
            exit_fee=fill["fee"],
            exit_mid=book["mid"],
            exit_latency_ms=now - intent["recv"],
        )

    def _on_book(self, sym, book, now, stop, log):
        pos = self.positions.get(sym)
        if pos:
            fill = _execution(book, -pos["side"], pos["qty"])
            pos["last_px"] = _mark_exit(book, pos)
            change = pos["side"] * (pos["last_px"] / pos["entry_px"] - 1)
            if now >= pos["entry_recv"] + HOLD_MS:
                self._request_exit(pos, sym, "time_limit", now, log)
            elif change <= -STOP_LOSS:
                self._request_exit(pos, sym, "stop_loss", now, log)
            elif change >= TAKE_PROFIT:
                self._request_exit(pos, sym, "take_profit", now, log)
            intent = pos["exit_request"]
            if intent and min(book["ts"], now) >= intent["recv"] + LATENCY_MS:
                if pos["funding_times"] and book["ts"] < max(pos["funding_times"]):
                    return
                if fill:
                    self._close(sym, book, fill, now, log)
                elif not pos.get("awaiting_depth"):
                    pos["awaiting_depth"] = True
                    log("risk", sym, "insufficient_exit_depth", trade_id=pos["trade_id"])
        pending = self.pending.get(sym)
        if not pending or min(now, book["ts"]) < pending["recv"] + LATENCY_MS:
            return
        del self.pending[sym]
        guard = self._entry_guard(sym, now, stop)
        if guard:
            log("skip", sym, guard)
            return
        side = pending["side"]
        budget = min(pending["budget"], self._budget(sym))
        sized = self._size(sym, side, budget, pending["qty"])
        if not sized:
            log("skip", sym, "insufficient_depth_or_size", budget=budget)
            return
        qty, fill = sized
        self.cash -= fill["fee"]
        pos = {
            "trade_id": f"{sym}-{now}",
            "side": side,
            "qty": qty,
            "notional": qty * fill["px"],
            "entry_ts": book["ts"],
            "entry_recv": now,
            "entry_px": fill["px"],
            "entry_mid": book["mid"],
            "entry_fee": fill["fee"],
            "entry_spread": fill["spread"],
            "entry_slippage": fill["slippage"],
            "last_px": fill["px"],
            "exit_request": None,
            "entry_latency_ms": now - pending["recv"],
            "funding": 0.0,
            "funding_pending": 0,
            "next_funding": self.tickers[sym]["next_funding"],
            "data_gap": False,
            "funding_times": [],
            "coverage_until": book["ts"] - 1,
            "signal_id": pending["signal_id"],
        }
        self.positions[sym] = pos
        log("entry", sym, "delayed_taker_fill", **pos)

    def process(self, event, signal=None, stop=False, entry_block_reason=None):
        sym, kind = event["symbol"], event["kind"]
        ts, now, data = int(event["ts"]), int(event["recv"]), event["data"]
        rows = []

        def log(kind, symbol, reason, **fields):
            rows.append({"kind": kind, "symbol": symbol, "reason": reason, "recv": now, **fields})

        if now < self.last_recv:
            for s in SYMBOLS:
                self._gap(s, "receipt_clock_regression", self.last_recv, log)
            log("risk", sym, "receipt_clock_regression")
            return rows
        self.last_recv = now
        if self.day != now // DAY_MS:
            self.day = now // DAY_MS
            self.day_start = self.equity()
            self.daily_halt = False

        # Inspect stored books before accepting a replacement after a silent interval.
        for s in {*self.pending, *self.positions}:
            old = self.books.get(s)
            if old and not _fresh(old, now, BOOK_AGE):
                self._gap(s, "stale_book", now, log)
            if s in self.pending and now > self.pending[s]["recv"] + ENTRY_TTL:
                del self.pending[s]
                log("skip", s, "entry_timeout")
            if s in self.pending:
                guard = entry_block_reason or self._entry_guard(s, now, stop)
                if guard:
                    del self.pending[s]
                    log("skip", s, guard)
        for s in SYMBOLS if sym == "*" else (sym,):
            if kind == "gap":
                self._gap(s, "stream_gap", now, log)
        book = None
        if sym in SYMBOLS:
            if kind in ("trade", "ticker", "liquidation") and (
                not 0 <= now - ts <= BOOK_AGE or _invalid_market_packet(kind, data)
            ):
                if sym in self.pending:
                    del self.pending[sym]
                    log("skip", sym, f"{kind}_stale_or_invalid")
                self.trades.pop(sym, None)
            elif kind == "health" and data.get("reason") == "metadata_unavailable":
                self.metadata.pop(sym, None)
            elif kind == "health" and data.get("reason") == "funding_history_checked":
                self._checked_history(sym, int(data["start"]), int(data["end"]), log)
            elif kind == "metadata":
                limits = ("qty_step", "min_qty", "min_notional")
                if all(
                    isfinite(float(data.get(k, 0))) and float(data.get(k, 0)) > 0 for k in limits
                ):
                    self.metadata[sym] = {**data, "recv": now}
                else:
                    self.metadata.pop(sym, None)
            elif kind == "trade" and 0 <= now - ts <= BOOK_AGE:
                if ts >= self.trades.get(sym, {}).get("ts", 0):
                    self.trades[sym] = {"ts": ts, "recv": now}
            elif kind == "ticker" and 0 <= now - ts <= TICKER_AGE:
                previous = self.tickers.get(sym)
                if not previous or ts >= previous["ts"]:
                    self._funding_due(sym, ts, log)
                    self.tickers[sym] = {**data, "ts": ts, "recv": now}
                    if sym in self.positions and data["next_funding"] > ts:
                        self.positions[sym]["next_funding"] = data["next_funding"]
            elif kind == "funding":
                settlement_ts = int(data.get("funding_ts", ts))
                if settlement_ts <= now:
                    self._funding_due(sym, settlement_ts, log, official=True)
                    self._settle(sym, settlement_ts, data, log)
            elif kind == "book":
                old = self.books.get(sym)
                parsed = _levels(data)
                if not parsed or not 0 <= now - ts <= BOOK_AGE or (old and ts < old["ts"]):
                    self._gap(sym, "invalid_or_stale_book", now, log)
                else:
                    self._funding_due(sym, ts, log)
                    book = self.books[sym] = {**parsed, "ts": ts, "recv": now}

        if not self.daily_halt and self.equity() <= self.day_start - DAILY_LOSS:
            self.daily_halt = True
            log("risk", "*", "daily_loss_limit", equity=self.equity(), day_start=self.day_start)
        if stop or self.daily_halt:
            reason = "manual_stop" if stop else "daily_loss_limit"
            for s in list(self.pending):
                del self.pending[s]
                log("skip", s, reason)
            for s, pos in self.positions.items():
                self._request_exit(pos, s, reason, now, log)
        if book:
            self._on_book(sym, book, now, stop, log)
        if signal is not None and sym in SYMBOLS:
            guard = entry_block_reason or self._entry_guard(sym, now, stop)
            if not guard and sym in self.pending:
                guard = "pending_entry"
            side = signal["side"]
            if side not in (-1, 1):
                guard = "invalid_signal_side"
            if guard:
                log("skip", sym, guard, side=side)
            else:
                budget = self._budget(sym)
                sized = self._size(sym, side, budget)
                if not sized:
                    log("skip", sym, "insufficient_budget_or_depth", budget=budget)
                else:
                    qty, _ = sized
                    signal_id = signal.get("event_id")
                    self.pending[sym] = {
                        "recv": now,
                        "side": side,
                        "budget": budget,
                        "qty": qty,
                        "signal_id": signal_id,
                    }
                    log(
                        "decision",
                        sym,
                        "queue_entry",
                        side=side,
                        qty=qty,
                        budget=budget,
                        signal_id=signal_id,
                    )
        return rows
