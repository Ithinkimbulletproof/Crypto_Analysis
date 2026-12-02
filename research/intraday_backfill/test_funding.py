import unittest
from collections import Counter

from research.intraday_backfill.funding_test import (
    DAY,
    EIGHT_HOURS,
    MINUTE,
    START,
    backtest_symbol,
    clustered,
    pnl,
    summarize,
)
from research.intraday_backfill.market import Bar


def flat(price):
    return Bar(price, price, price, price)


class FundingTests(unittest.TestCase):
    def setUp(self):
        self.t = START
        self.quotes = {
            self.t + MINUTE: Bar(100, 101, 99, 100),
            self.t + 31 * MINUTE: Bar(98, 99, 97, 98),
        }
        self.premiums = {self.t - i * MINUTE: flat(0.0001) for i in (20, 15, 10)}
        self.rates = {self.t - i * EIGHT_HOURS: 0.01 for i in (0, 1, 2)}

    def run_one(self):
        return backtest_symbol(
            "BTCUSDT",
            self.t,
            self.t + EIGHT_HOURS,
            self.quotes,
            self.premiums,
            self.rates,
            lambda _: 100,
        )

    def test_future_and_just_settled_rates_never_enter_signal_or_pnl(self):
        first = self.run_one()[0][0]
        self.premiums[self.t - 5 * MINUTE] = flat(-10)
        self.rates[self.t] = -0.9
        self.rates[self.t + 3 * EIGHT_HOURS] = 1
        second = self.run_one()[0][0]
        self.assertEqual(first, second)
        self.assertEqual(first["side"], -1)
        self.assertEqual(first["funding"], 0)
        self.assertGreater(first["minute_extremes"], first["fee_only"])
        self.assertGreater(first["fee_only"], first["net"])
        self.assertLess(first["net"], first["gross"])

    def test_schedule_learned_strictly_before_decision(self):
        self.rates.pop(self.t)
        rows, counts = self.run_one()
        self.assertEqual(len(rows), 1)
        self.assertEqual(counts["predicted_settlement_absent"], 1)
        self.rates[self.t - 1000] = 0
        self.assertEqual(self.run_one()[1]["skip_prior_schedule"], 1)

    def test_funding_signed_and_both_commissions_charge_fill_value(self):
        self.rates[self.t + 15 * MINUTE] = 0.001
        row = self.run_one()[0][0]
        self.assertEqual(row["crossed_settlements"], 1)
        self.assertGreater(row["funding"], 0)
        for side in (1, -1):
            result = pnl(side, 100, 98, 0.1, 0.0001, 0.0002)
            entry = 100 * (1 + side * 0.0003)
            exit_px = 98 * (1 - side * 0.0003)
            exact = 10000 / entry * (side * (exit_px - entry) - (entry + exit_px) * 0.00055 + 0.1)
            self.assertAlmostEqual(result["net"], exact)
            self.assertAlmostEqual(result["fee"], 10000 / entry * (entry + exit_px) * 0.00055)

    def test_missing_candle_does_not_fall_back_to_future_price(self):
        del self.quotes[self.t + MINUTE]
        self.quotes[self.t + 2 * MINUTE] = flat(888)
        self.assertEqual(self.run_one()[1]["missing_bars"], 1)

    def test_day_clustering_and_minimal_data(self):
        rows = [{"entry_t": d * DAY, "net": x} for d, x in [(1, 1), (1, 3), (2, 3), (2, 5)]]
        out = clustered(rows, "net")
        self.assertEqual(out["mean"], 3)
        self.assertEqual(out["se"], 1)
        self.assertEqual(summarize([], Counter())["verdict"], "insufficient_data")
