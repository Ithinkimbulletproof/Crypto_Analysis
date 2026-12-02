import json
import unittest

from intraday.broker import FEE, HOLD_MS, SLIP, START, Broker

T = 1_800_000_000_000
BTC = "BTCUSDT"


def event(kind, t, data=None, sym=BTC, ts=None):
    return {
        "kind": kind,
        "symbol": sym,
        "recv": t,
        "ts": t if ts is None else ts,
        "data": data or {},
    }


def quote(t, price=100, sym=BTC, ts=None):
    return event(
        "book",
        t,
        {
            "bids": [[price - 0.01, 1.0], [price - 0.02, 10]],
            "asks": [[price + 0.01, 1.0], [price + 0.02, 10]],
        },
        sym,
        ts,
    )


def prepare(b, t=T, sym=BTC, due=T + 3_600_000):
    b.process(
        event(
            "metadata",
            t,
            {"qty_step": "0.001", "min_qty": "0.001", "min_notional": 5, "status": "Trading"},
            sym,
        )
    )
    b.process(event("ticker", t, {"mark": 100, "rate": 0.0001, "next_funding": due}, sym))
    b.process(event("trade", t, {"side": 1, "qty": 1, "price": 100}, sym))
    b.process(quote(t, sym=sym))


def entered(b, side=1, due=T + 3_600_000):
    prepare(b, due=due)
    b.process(quote(T), {"side": side, "event_id": "pressure-1"})
    return next(r for r in b.process(quote(T + 300)) if r["kind"] == "entry")


class BrokerTests(unittest.TestCase):
    def test_market_arrival_requires_future_exchange_and_receipt_time(self):
        b = Broker()
        prepare(b)
        self.assertEqual(b.process(quote(T), {"side": 1})[0]["reason"], "queue_entry")
        self.assertFalse(b.process(quote(T + 299)))
        self.assertFalse(b.process(quote(T + 350, ts=T + 299)))
        self.assertFalse(b.positions)
        self.assertFalse(b.process(event("trade", T + 390, {"side": 1, "price": 100, "qty": 1})))
        self.assertEqual(b.process(quote(T + 400))[0]["kind"], "entry")
        self.assertEqual(b.positions[BTC]["entry_latency_ms"], 400)

    def test_orders_consume_book_and_pnl_reconciles_for_both_sides(self):
        for side in (-1, 1):
            with self.subTest(side=side):
                b = Broker()
                entry = entered(b, side)
                qty = entry["qty"]
                self.assertGreater(qty, 1)
                vwap = (100 + side * 0.01 + (qty - 1) * (100 + side * 0.02)) / qty
                self.assertAlmostEqual(entry["entry_px"], vwap * (1 + side * SLIP))
                b.process(event("health", T + 301), stop=True)
                self.assertFalse(b.process(quote(T + 600, 100.25)))
                exit_row = b.process(quote(T + 601, 100.25))[0]
                self.assertEqual(exit_row["reason"], "manual_stop")
                self.assertEqual(exit_row["signal_id"], "pressure-1")
                self.assertAlmostEqual(exit_row["gross"], qty * side * 0.25)
                self.assertAlmostEqual(exit_row["spread"], qty * 0.02)
                self.assertGreater(exit_row["slippage"], 0)
                fee = FEE * qty * (entry["entry_px"] + exit_row["exit_px"])
                actual = qty * side * (exit_row["exit_px"] - entry["entry_px"]) - fee
                self.assertAlmostEqual(actual, exit_row["net"])
                self.assertAlmostEqual(actual, b.cash - START)
                self.assertAlmostEqual(
                    actual, exit_row["gross"] - exit_row["spread"] - exit_row["slippage"] - fee
                )

    def test_funding_correction_after_close_and_restart_is_exactly_once(self):
        for side in (-1, 1):
            with self.subTest(side=side):
                b = Broker()
                due = T + 700
                entry = entered(b, side, due)
                b.process(event("health", T + 500), stop=True)
                exit_row = next(r for r in b.process(quote(T + 800)) if r["kind"] == "exit")
                self.assertEqual(exit_row["funding_pending"], 1)
                b = Broker.restore(json.loads(json.dumps(b.dump())))
                item = event("funding", T + 850, {"rate": 0.001, "mark": 100.5}, ts=due)
                adj = b.process(item)[0]
                self.assertEqual(adj["kind"], "funding_adjustment")
                self.assertEqual(adj["trade_id"], entry["trade_id"])
                expected = -side * entry["qty"] * 100.5 * 0.001
                self.assertAlmostEqual(adj["funding_total"], expected)
                self.assertAlmostEqual(adj["net"], exit_row["net"] + expected)
                self.assertAlmostEqual(adj["net"], b.cash - START)
                self.assertFalse(adj["funding_pending"])
                self.assertFalse(b.obligations)
                self.assertFalse(b.closed_pending)
                self.assertFalse(b.process(item))

    def test_funding_uses_settled_rate_and_recovers_multiple_crossings(self):
        b = Broker()
        due = T + 700
        entry = entered(b, due=due)
        b.process(quote(due))
        self.assertEqual(b.positions[BTC]["funding"], 0)
        no_mark = event("funding", due + 100, {"rate": 0.01}, ts=due)
        self.assertFalse(b.process(no_mark))
        second = event("funding", due + 500, {"rate": 0.001, "mark": 100}, ts=due + 300)
        b.process(second)
        b.process(second)
        first = event("funding", due + 501, {"rate": -0.002, "mark": 100}, ts=due)
        b.process(first)
        self.assertAlmostEqual(b.positions[BTC]["funding"], entry["qty"] * 0.1)
        self.assertFalse(b.obligations)
        self.assertFalse(b.process(second | {"recv": due + 502}))

    def test_gap_cancels_entry_and_forces_delayed_exit_after_real_quote(self):
        b = Broker()
        prepare(b)
        b.process(quote(T), {"side": 1})
        rows = b.process(event("gap", T + 200, sym="*"))
        self.assertEqual(rows[0]["reason"], "stream_gap")
        self.assertFalse(b.process(quote(T + 400)))
        self.assertFalse(b.positions)
        self.assertEqual(b.process(quote(T + 420), {"side": 1})[0]["kind"], "skip")
        b = Broker()
        entry = entered(b)
        rows = b.process(event("gap", T + 500, sym="*"))
        self.assertEqual(rows[0]["reason"], "stream_gap")
        b = Broker.restore(json.loads(json.dumps(b.dump())))
        self.assertFalse(b.process(event("health", T + 5_000)))
        self.assertIn(BTC, b.positions)
        closed = b.process(quote(T + 5_100, 95))[0]
        self.assertTrue(closed["data_gap"])
        self.assertEqual(closed["entry_ts"], entry["entry_ts"])
        self.assertLess(closed["exit_px"], 95)

    def test_stale_feed_rejects_pending_orders_and_detects_clock_regression(self):
        b = Broker()
        prepare(b)
        b.process(quote(T), {"side": 1})
        row = b.process(quote(T + 2100))[0]
        self.assertEqual(row["reason"], "stale_book")
        self.assertFalse(b.pending)
        self.assertFalse(b.positions)
        self.assertEqual(b.process(quote(T + 2099))[-1]["reason"], "receipt_clock_regression")
        self.assertFalse(b.books)

    def test_stale_trades_and_manual_stop_block_new_entries(self):
        b = Broker()
        prepare(b)
        self.assertEqual(b.process(quote(T), {"side": -1}, stop=True)[0]["reason"], "manual_stop")
        b.process(event("ticker", T + 6000, {"next_funding": T + 10000, "mark": 101, "rate": 0}))
        self.assertEqual(
            b.process(quote(T + 6000), {"side": -1})[0]["reason"], "stale_trade_stream"
        )

    def test_cap_reserves_pending_orders_and_floors_quantity(self):
        b = Broker()
        for sym in ("BTCUSDT", "ETHUSDT", "SOLUSDT"):
            prepare(b, sym=sym)
        for sym in ("ETHUSDT", "BTCUSDT"):
            self.assertEqual(b.process(quote(T, sym=sym), {"side": 1})[0]["kind"], "decision")
        self.assertEqual(b.process(quote(T, sym="SOLUSDT"), {"side": 1})[0]["kind"], "skip")
        for sym in ("BTCUSDT", "ETHUSDT"):
            row = b.process(quote(T + 301, 103, sym))[0]
            self.assertLessEqual(row["notional"], 500)
            self.assertAlmostEqual(row["qty"] * 1000, round(row["qty"] * 1000))
        self.assertLessEqual(sum(p["notional"] for p in b.positions.values()), 1000)

    def test_shallow_exit_waits_for_depth_and_risk_stays_latched(self):
        b = Broker()
        entry = entered(b)
        shallow = {"bids": [[75, 0.01]], "asks": [[75.01, 0.01]]}
        b.process(quote(T + 400, 75))
        self.assertTrue(b.daily_halt)
        row = b.process(event("book", T + 800, shallow))[0]
        self.assertEqual(row["reason"], "insufficient_exit_depth")
        self.assertEqual(b.positions[BTC]["qty"], entry["qty"])
        closed = b.process(quote(T + 850, 101))[0]
        self.assertEqual(closed["reason"], "daily_loss_limit")
        self.assertGreater(closed["net"], 0)
        self.assertEqual(b.process(quote(T + 900), {"side": 1})[0]["reason"], "daily_loss_limit")

    def test_time_limit_and_price_triggers(self):
        for price, reason in ((99.5, "stop_loss"), (101, "take_profit"), (100, "time_limit")):
            with self.subTest(reason=reason):
                b = Broker()
                entered(b)
                t = T + 350
                if reason == "time_limit":
                    for ms in range(T + 1300, T + 300 + HOLD_MS, 1000):
                        b.process(quote(ms))
                    t = T + 300 + HOLD_MS
                self.assertEqual(b.process(quote(t, price))[0]["reason"], reason)
                exit_row = b.process(quote(t + 300, price))[0]
                self.assertEqual(exit_row["kind"], "exit")
                self.assertEqual(exit_row["reason"], reason)

    def test_bad_packets_cancel_waiting_order_and_metadata_must_be_current(self):
        for kind in ("trade", "ticker", "liquidation"):
            for offset in (-2100, 10):
                with self.subTest(kind=kind, offset=offset):
                    b = Broker()
                    prepare(b)
                    b.process(quote(T), {"side": 1})
                    self.assertEqual(
                        b.process(event(kind, T + 50, ts=T + 50 + offset))[0]["kind"], "skip"
                    )
                    self.assertFalse(b.process(quote(T + 350)))
                    self.assertFalse(b.positions)
        b = Broker()
        prepare(b)
        b.metadata[BTC]["max_qty"] = 0.1
        self.assertEqual(b.process(quote(T), {"side": 1})[0]["qty"], 0.1)
        b.process(event("health", T + 250, {"reason": "metadata_unavailable"}))
        self.assertEqual(b.process(quote(T + 301))[0]["reason"], "instrument_unavailable")
        self.assertFalse(b.positions)

    def test_window_closure_keeps_normal_exits(self):
        b = Broker()
        prepare(b)
        b.process(quote(T), {"side": 1})
        why = "research_window_closed"
        rows = b.process(quote(T + 301), {"side": 1}, entry_block_reason=why)
        self.assertEqual([r["reason"] for r in rows], [why, why])
        self.assertFalse(b.positions)
        b = Broker()
        entered(b)
        self.assertFalse(b.process(quote(T + 700), entry_block_reason=why))
        self.assertIsNone(b.positions[BTC]["exit_request"])

    def test_multiday_gap_funding_after_close_requires_whole_history_and_known_rate(self):
        b = Broker()
        day = 86_400_000
        due = T + day
        entry = entered(b, due=due)
        b.process(event("gap", T + 500))
        exit_time = T + 3 * day
        exit_row = b.process(quote(exit_time))[1]
        self.assertEqual(exit_row["funding_pending"], 2)  # known due + incomplete interval
        b = Broker.restore(json.loads(json.dumps(b.dump())))
        now = exit_time + 120_001
        late = event("funding", now, {"rate": 0.003, "mark": 100}, ts=due + day)
        correction = b.process(late)[-1]
        self.assertAlmostEqual(correction["net"], exit_row["net"] - entry["qty"] * 0.3)
        self.assertFalse(b.process(late))  # overlap replay
        proof = {"reason": "funding_history_checked", "start": due, "end": exit_time}
        self.assertFalse(b.process(event("health", now, proof)))
        self.assertEqual(len(b.obligations), 2)
        proof["start"] = entry["entry_ts"]
        self.assertEqual(b.process(event("health", now, proof))[0]["funding_pending"], 1)
        earliest = event("funding", now, {"rate": -0.001, "mark": 100}, ts=due)
        final = b.process(earliest)[0]
        self.assertEqual(final["funding_pending"], 0)
        self.assertAlmostEqual(final["funding_total"], -entry["qty"] * 0.2)
        self.assertAlmostEqual(final["net"], b.cash - START)
