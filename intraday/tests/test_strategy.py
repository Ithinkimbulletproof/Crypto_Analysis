import unittest

from intraday.strategy import Strategy

SYMBOL = "BTCUSDT"


def event(kind, recv, data, ts=None, symbol=SYMBOL):
    return {
        "kind": kind,
        "symbol": symbol,
        "recv": recv,
        "ts": recv if ts is None else ts,
        "data": data,
    }


def book(ms, depth=10, mid=100, side=1):
    def levels(direction, size):
        return [(mid + direction * i / 100, size) for i in range(1, 6)]

    return event(
        "book",
        ms,
        {
            "bids": levels(-1, depth if side < 0 else 10),
            "asks": levels(+1, depth if side > 0 else 10),
        },
    )


def heartbeat(strategy, ms, liquidity=10, mid=100, side=1):
    strategy.process(event("trade", ms, {"side": -side, "price": mid, "qty": 10}))
    strategy.process(event("ticker", ms, {"mark": mid}))
    return strategy.process(book(ms, liquidity, mid, side))


def prepare(side=1, liquidation=True, block=False):
    strategy = Strategy()
    for second in range(70):
        heartbeat(strategy, second * 1_000, side=side)
    strategy.process(
        event("trade", 69_100, {"side": side, "price": 100, "qty": 1_000, "block": block})
    )
    if liquidation:
        strategy.process(event("liquidation", 69_200, {"side": side, "price": 100, "qty": 150}))
    return strategy


class StrategyTest(unittest.TestCase):
    def test_negotiated_block_cannot_trigger_aggressive_burst(self):
        bot = prepare(block=True)
        self.assertEqual(heartbeat(bot, 70_000, 3), (None, []))

    def test_confirm_after_full_delay_and_full_flow_window(self):
        bot = prepare()
        signal, rows = heartbeat(bot, 70_000, 3)
        self.assertIsNone(signal)
        self.assertEqual([r["kind"] for r in rows], ["burst"])
        record = rows[0]
        self.assertLess(record["prebook_recv"], record["window_start"])
        self.assertEqual(record["baseline_60s"], 60_000)
        self.assertEqual(record["trade_sell"], 5_000)  # trade at 70,000 is in the next window
        self.assertEqual(record["forced_aligned"], 15_000)
        self.assertIsNone(heartbeat(bot, 71_000, 3, 100.10)[0])
        self.assertIsNone(bot.process(book(71_999, 3, 100.10))[0])
        signal, rows = heartbeat(bot, 72_000, 3, 100.10)
        self.assertEqual(signal["side"], 1)
        self.assertEqual(rows[0]["classification"], "continuation")
        self.assertAlmostEqual(rows[0]["move_bps"], 10)
        self.assertGreaterEqual(signal["decision_recv"] - signal["detected_recv"], 2_000)

    def test_replenishment_and_pressure_reversal_are_skips(self):
        for side, liquidity, mid in ((1, 9, 100.10), (1, 3, 99.8), (-1, 9, 99.9)):
            with self.subTest(side=side, liquidity=liquidity, mid=mid):
                bot = prepare(side)
                heartbeat(bot, 70_000, 3, side=side)
                heartbeat(bot, 71_000, 3, mid, side)
                signal, rows = heartbeat(bot, 72_000, liquidity, mid, side)
                self.assertIsNone(signal)
                self.assertEqual(rows[0]["reason"], "fading")
        bot = prepare(-1)
        heartbeat(bot, 70_000, 3, side=-1)
        heartbeat(bot, 71_000, 3, 99.9, -1)
        self.assertEqual(heartbeat(bot, 72_000, 3, 99.9, -1)[0]["side"], -1)

    def test_without_depletion_and_liquidations(self):
        bot = prepare()
        self.assertEqual(heartbeat(bot, 70_000)[1][0]["reason"], "book_not_depleted")
        no_liq = prepare(liquidation=False)
        self.assertEqual(heartbeat(no_liq, 70_000, 3), (None, []))
        # Exchange timestamp 69.2s would qualify in the previous window; the
        # liquidation was received after that window and cannot revise it.
        no_liq.process(
            event("liquidation", 70_100, {"side": 1, "price": 100, "qty": 150}, ts=69_200)
        )
        self.assertEqual(no_liq.process(book(70_999, 3)), (None, []))
        self.assertEqual(heartbeat(no_liq, 71_000, 3)[1][0]["detected_recv"], 71_000)

    def test_gap_cancels_setup_and_restarts_warmup(self):
        bot = prepare()
        heartbeat(bot, 70_000, 3)
        _, rows = bot.process(event("gap", 70_100, {}, symbol="*"))
        self.assertTrue(any(r["reason"] == "stream_gap" and r["kind"] == "skip" for r in rows))
        self.assertEqual(heartbeat(bot, 72_000, 3, 100.10), (None, []))
        self.assertEqual(bot.markets[SYMBOL].ready_since, 72_000)
        self.assertIsNone(bot.markets[SYMBOL].candidate)

    def test_stale_ticker_and_future_messages_invalidate_candidate(self):
        bot = prepare()
        heartbeat(bot, 70_000, 3)
        # A single obviously delayed ticker cannot bless later fills.
        _, rows = bot.process(event("ticker", 71_000, {}, ts=68_999))
        self.assertIn("ticker_exchange_time_stale", [r["reason"] for r in rows])
        self.assertEqual(heartbeat(bot, 72_000, 3, 100.10), (None, []))
        bot = prepare()
        heartbeat(bot, 70_000, 3)
        _, rows = bot.process(event("trade", 70_100, {}, ts=70_101))
        self.assertIn("trade_exchange_time_stale", [r["reason"] for r in rows])

    def test_restart_after_silence_on_all_channels(self):
        bot = prepare()
        heartbeat(bot, 70_000, 3)
        _, rows = bot.process(book(77_000, 3, 100.10))
        self.assertTrue(
            any(row["kind"] == "skip" and row["reason"].endswith("_expired") for row in rows)
        )
        self.assertIsNone(bot.markets[SYMBOL].ready_since)

    def test_secondary_outcomes_cannot_feed_back_into_earlier_decisions(self):
        bot = prepare()
        heartbeat(bot, 70_000, 3)
        heartbeat(bot, 71_000, 3, 100.10)
        signal, _ = heartbeat(bot, 72_000, 3, 100.10)
        for second in range(73, 672):
            _, rows = heartbeat(bot, second * 1_000, 10, 100.10)
            self.assertFalse(any(r["kind"] == "outcome" for r in rows))
        _, rows = heartbeat(bot, 672_000, 10, 100.20)
        self.assertEqual(rows[0]["reason"], "forward_mid_10m")
        self.assertEqual(rows[0]["event_id"], signal["event_id"])
        self.assertAlmostEqual(rows[0]["forward_bps"], 10_000 * (100.20 / 100.10 - 1))

    def test_break_after_classification_marks_diagnostic_missing(self):
        bot = prepare()
        heartbeat(bot, 70_000, 3)
        heartbeat(bot, 71_000, 3, 100.10)
        heartbeat(bot, 72_000, 9, 100.10)
        _, rows = bot.process(event("gap", 72_100, {}))
        self.assertEqual(rows[0]["reason"], "forward_mid_unavailable")
        self.assertEqual(rows[0]["classification"], "fading")
