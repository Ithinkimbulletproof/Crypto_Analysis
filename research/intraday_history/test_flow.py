import unittest

import numpy as np
import pandas as pd

from research.intraday_history import flow_test as flow


def candles():
    clock = flow.CUTOFF + np.arange(680) * flow.MINUTE
    price = 100 + np.arange(len(clock)) * 0.002
    return pd.DataFrame(
        {
            "open_ms": clock,
            "open": price,
            "close": price + 0.001,
            "trades": 5,
            "quote_volume": 100.0,
            "taker_buy_quote": 60.0,
        }
    )


class FlowTest(unittest.TestCase):
    def test_effective_duration_distinguishes_identical_hourly_imbalance(self):
        uniform = candles()
        burst = uniform.copy()
        burst.loc[180:239, ["quote_volume", "taker_buy_quote"]] = [80, 40]
        burst.loc[235:239, ["quote_volume", "taker_buy_quote"]] = [320, 280]
        base = flow.signal_hours(uniform)[0].iloc[0]
        event = flow.signal_hours(burst)[0].iloc[0]
        self.assertAlmostEqual(base.imbalance, event.imbalance)
        self.assertAlmostEqual(base.turnover, event.turnover)
        self.assertAlmostEqual(base.effective_blocks, 12)
        self.assertAlmostEqual(event.effective_blocks, 1)
        self.assertAlmostEqual(event.flow_center, 11)
        burst.taker_buy_quote = burst.quote_volume - burst.taker_buy_quote
        short = flow.signal_hours(burst)[0].iloc[0]
        self.assertEqual(short.side, -1)
        self.assertAlmostEqual(short.effective_blocks, event.effective_blocks)
        self.assertAlmostEqual(short.signed_move_bp, -event.signed_move_bp)

    def test_features_are_invariant_to_mutation_at_and_after_decision(self):
        bars = candles()
        original = flow.signal_hours(bars)[0].iloc[0]
        bars.loc[240:, ["open", "close", "quote_volume", "taker_buy_quote"]] = [9999, 1, 9999, 1]
        observed = flow.signal_hours(bars)[0].iloc[0]
        pd.testing.assert_series_equal(original, observed)
        bars.loc[239, ["trades", "quote_volume", "taker_buy_quote"]] = [0, 0, 0]
        self.assertNotIn(original.decision_ms, flow.signal_hours(bars)[0].decision_ms.to_numpy())

    def test_quartiles_are_frozen_before_holdout(self):
        cutoff = flow.CUTOFF
        values = pd.DataFrame(
            {
                "decision_ms": [
                    cutoff - 4,
                    cutoff - 3,
                    cutoff - 2,
                    cutoff - 1,
                    cutoff,
                    cutoff + 1,
                    cutoff + 2,
                ],
                "effective_blocks": [2, 4, 6, 8, 1, 10, 5],
            }
        )
        holdout, cal = flow.classify(values)
        self.assertEqual(cal["q25_effective_blocks"], 3.5)
        self.assertEqual(cal["q75_effective_blocks"], 6.5)
        self.assertEqual(holdout.group.to_list(), ["concentrated", "persistent", "middle"])
        values.loc[4:, "effective_blocks"] = [11, 11, 11]
        self.assertEqual(flow.classify(values)[1], cal)

    def test_match_is_strictly_past_exact_on_side_and_clock_and_no_reuse(self):
        d = flow.DAY
        at = flow.CUTOFF + np.array(
            [0, d, 2 * d, 3 * d + flow.DECISION_STEP, 4 * d, 5 * d, 6 * d, 7 * d, 8 * d, 9 * d]
        )
        hours = pd.DataFrame(
            {
                "decision_ms": at,
                "side": [1, 1, -1, 1, 1, 1, 1, 1, 1, 1],
                "group": ["concentrated"] * 5
                + ["persistent", "concentrated", "persistent", "persistent", "concentrated"],
                "turnover": [100] * 4 + [250] + [100] * 5,
                "imbalance": 0.20,
                "signed_move_bp": 5.0,
                "volatility_bp": 50.0,
                "flow_center": 5.0,
            }
        )
        pairs = flow.match_controls(hours)
        self.assertEqual(pairs.persistent_ms.tolist(), at[[5, 7, 8]].tolist())
        self.assertEqual(pairs.concentrated_ms.tolist(), at[[1, 6, 0]].tolist())
        self.assertEqual(len(flow.match_controls(hours.iloc[5:6])), 0)

    def test_delay_fee_and_funding_for_long_and_short(self):
        bars = candles()
        event = flow.signal_hours(bars)[0].iloc[[0]]
        for side in (1, -1):
            outcome = flow.executions(
                event.assign(side=side), bars, np.array([], dtype=np.int64)
            ).iloc[0]
            self.assertEqual(outcome.entry_ms, outcome.decision_ms + flow.MINUTE)
            self.assertEqual(outcome.exit_ms, outcome.entry_ms + 120 * flow.MINUTE)
            pay = side * (outcome.exit_fill - outcome.entry_fill) - 0.00055 * (
                outcome.entry_fill + outcome.exit_fill
            )
            self.assertAlmostEqual(outcome.net, pay / outcome.entry_fill * 10_000)
            self.assertAlmostEqual(
                outcome.fee + outcome.spread + outcome.slippage, outcome.gross - outcome.net
            )
            self.assertGreater(outcome.fee_only, outcome.net)
            self.assertLess(outcome.stress, outcome.net)
            self.assertEqual(outcome.funding, 0)
        settlement = np.array([outcome.entry_ms - 15_000])
        invalid = flow.executions(event, bars, settlement).iloc[0]
        self.assertEqual(invalid.execution, "unpriced_funding")
        self.assertTrue(np.isnan(invalid.net))

    def test_confirmed_empty_execution_minute_is_never_used_as_price(self):
        bars = candles()
        event = flow.signal_hours(bars)[0].iloc[[0]]
        bars.loc[361, ["open", "trades"]] = [9_999, 0]
        delayed = flow.executions(event, bars, []).iloc[0]
        self.assertEqual(delayed.exit_delay_minutes, 1)
        self.assertEqual(delayed.exit_ref, bars.open.iat[362])
        bars.loc[241, ["open", "trades"]] = [9_999, 0]
        cancelled = flow.executions(event, bars, []).iloc[0]
        self.assertEqual(cancelled.execution, "cancelled_entry")
        self.assertTrue(np.isnan(cancelled.entry_ref))

    def test_paired_weekly_covariance_uses_actual_dates_of_both_legs(self):
        monday = flow.CUTOFF + 4 * flow.DAY
        bounds = (monday, monday + 14 * flow.DAY)
        high = pd.DataFrame({"entry_ms": [monday, monday + 7 * flow.DAY], "net": [2.0, -2.0]})
        neutral = flow.hac_interval([(high, "net", 1), (high, "net", -1)], *bounds)
        self.assertEqual(neutral["se"], 0)
        low = high.assign(entry_ms=high.entry_ms.iloc[::-1].to_numpy())
        diff = flow.hac_interval([(high, "net", 1), (low, "net", -1)], *bounds)
        self.assertEqual(diff["mean"], 0)
        self.assertAlmostEqual(diff["se"], np.sqrt(1.6))
