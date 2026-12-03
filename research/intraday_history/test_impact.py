import unittest

import numpy as np
import pandas as pd

from research.intraday_history import flow_test as flow
from research.intraday_history import impact_test as impact


def candles():
    minute = np.arange(24 * 60)
    price = 100 + 0.001 * minute
    return pd.DataFrame(
        {
            "open_ms": flow.START + minute * impact.MINUTE,
            "open": price,
            "close": price + 0.001,
            "trades": 1,
            "quote_volume": 100.0,
            "taker_buy_quote": 60.0,
        }
    )


class ImpactTests(unittest.TestCase):
    def test_features_are_causal_and_volatility_precedes_the_flow_hour(self):
        bars = candles()
        tick = 120
        t = bars.open_ms.iat[tick]
        before = impact.signal_hours(bars)[0].set_index("decision_ms").loc[t]
        self.assertAlmostEqual(before.imbalance, 0.2)
        self.assertEqual(before.side, -1)
        self.assertGreater(before.response_bp, 0)
        bars.loc[tick:, ["open", "close", "quote_volume", "taker_buy_quote"]] = [99, 200, 500, 80]
        after = impact.signal_hours(bars)[0].set_index("decision_ms").loc[t]
        pd.testing.assert_series_equal(before, after)
        bars.loc[tick - 1, "close"] += 1
        larger = impact.signal_hours(bars)[0].set_index("decision_ms").loc[t]
        self.assertGreater(larger.response_bp, before.response_bp)
        self.assertEqual(larger.prior_volatility_bp, before.prior_volatility_bp)
        bars.loc[tick - 61, "trades"] = 0
        self.assertNotIn(t, impact.signal_hours(bars)[0].decision_ms.to_list())

    def test_flow_already_facing_an_opposite_price_move_is_excluded(self):
        bars = candles().assign(taker_buy_quote=40.0)
        self.assertTrue(impact.signal_hours(bars)[0].empty)
        bars[["open", "close"]] = 200 - bars[["open", "close"]]
        recovered = impact.signal_hours(bars)[0]
        self.assertTrue(recovered.side.eq(1).all())
        self.assertGreater(len(recovered), 0)

    def test_reference_excludes_current_future_wrong_side_and_large_turnover(self):
        hours = pd.DataFrame(
            {
                "decision_ms": flow.CUTOFF + impact.HOUR + np.arange(72) * impact.DAY,
                "flow_side": 1,
                "side": -1,
                "imbalance": 0.2,
                "turnover": 100.0,
                "prior_volatility_bp": 10.0,
                "response_bp": np.arange(72, dtype=float),
            }
        )
        hours.loc[67, "flow_side"] = -1
        hours.loc[69, "turnover"] = 400
        hours.loc[70, "response_bp"] = 1.0
        hours.loc[71, "response_bp"] = 100000.0
        recent = np.array([i for i in range(70) if i not in (67, 69)])[-64:]
        a = impact.reference_hours(hours)
        self.assertEqual(a.loc[35, "group"], "unavailable_reference")
        self.assertEqual(a.loc[70, "reference_candidates"], 68)
        self.assertAlmostEqual(a.loc[70, "typical_bp"], np.median(recent))
        self.assertAlmostEqual(a.loc[70, "q20_bp"], np.quantile(recent, 0.2))
        self.assertEqual(a.loc[70, "group"], "weak")
        hours.loc[71, ["flow_side", "turnover", "response_bp"]] = [-1, 800, 10]
        b = impact.reference_hours(hours)
        pd.testing.assert_series_equal(a.loc[70], b.loc[70])

    def test_tied_reference_quantiles_are_unavailable(self):
        hours = pd.DataFrame(
            {
                "decision_ms": flow.CUTOFF + impact.HOUR + np.arange(70) * impact.DAY,
                "flow_side": 1,
                "side": -1,
                "imbalance": 0.2,
                "turnover": 100.0,
                "prior_volatility_bp": 10.0,
                "response_bp": 0.0,
            }
        )
        last = impact.reference_hours(hours).iloc[-1]
        self.assertEqual(last.reference_candidates, 69)
        self.assertEqual(last.group, "unavailable_reference")

    def test_control_time_sign_and_no_reused_cycle(self):
        d, h = impact.DAY, impact.HOUR
        times = flow.CUTOFF + np.array(
            [h, 2 * h, d + h, 2 * d + h, 2 * d + 2 * h, 3 * d + 2 * h, 4 * d + 2 * h]
        )
        rows = pd.DataFrame(
            {
                "decision_ms": times,
                "flow_side": [1, 1, -1, 1, 1, 1, 1],
                "group": ["ordinary"] * 3 + ["weak"] * 3 + ["ordinary"],
                "imbalance": 0.2,
                "turnover": 100.0,
                "prior_volatility_bp": 12.0,
            }
        )
        out = impact.control_period(rows)
        self.assertEqual(out.selection.iloc[4], "later_same_cycle")
        pairs = impact.match_controls(out)
        self.assertEqual(pairs.weak_ms.to_list(), [times[3]])
        self.assertEqual(pairs.ordinary_ms.to_list(), [times[0]])

    def test_four_hour_cash_flow_and_buffered_funding(self):
        bars = candles()
        setup = pd.DataFrame(
            {"decision_ms": [flow.START + 2 * impact.HOUR], "cycle_ms": [flow.START]}
        )
        for side in (-1, 1):
            r = impact.trade(setup.assign(side=side), bars, np.array([], dtype=np.int64)).iloc[0]
            self.assertEqual(r.entry_ms - r.decision_ms, impact.MINUTE)
            self.assertEqual(r.exit_ms - r.entry_ms, impact.HOLD)
            cash = side * (r.exit_fill - r.entry_fill) - 0.00055 * (r.entry_fill + r.exit_fill)
            self.assertAlmostEqual(r.net, 10_000 * cash / r.entry_fill)
            self.assertLess(r.stress, r.net)
            self.assertGreater(r.fee_only, r.net)
        funding_boundary = np.array([r.exit_ms + impact.MINUTE + 15_000])
        blocked = impact.trade(setup.assign(side=1), bars, funding_boundary).iloc[0]
        self.assertEqual(blocked.execution, "unpriced_funding")
        self.assertTrue(np.isnan(blocked.net))

    def test_missing_execution_uses_a_real_print_or_stays_unpriced(self):
        bars = candles()
        setup = pd.DataFrame(
            {"decision_ms": [flow.START + 2 * impact.HOUR], "cycle_ms": [flow.START], "side": [1]}
        )
        bars.loc[361, ["open", "trades"]] = [20_000, 0]
        later = impact.trade(setup, bars, []).iloc[0]
        self.assertEqual(later.exit_delay_minutes, 1)
        self.assertEqual(later.exit_ref, bars.open.iat[362])
        bars.loc[362:479, "trades"] = 0
        unresolved = impact.trade(setup, bars, []).iloc[0]
        self.assertEqual(unresolved.execution, "unpriced_exit")
        self.assertTrue(np.isnan(unresolved.exit_ref))
        bars.loc[121, "trades"] = 0
        cancelled = impact.trade(setup, bars, []).iloc[0]
        self.assertEqual(cancelled.execution, "cancelled_entry")
        self.assertTrue(np.isnan(cancelled.entry_ref))
