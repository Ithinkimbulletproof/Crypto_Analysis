import unittest

import numpy as np
import pandas as pd

from research.intraday_history import flow_test as flow
from research.intraday_history import round_test as study

M, H, D = flow.MINUTE, flow.HOUR, flow.DAY
T0 = flow.CUTOFF
OHLC = ["open", "high", "low", "close"]


def candles():
    minute = np.arange(1921)
    price = 60_500.0 + minute / 100
    return pd.DataFrame({"open_ms": T0 - D + minute * M, "trades": 1, **dict.fromkeys(OHLC, price)})


def events(times):
    ms = np.asarray(times)
    return pd.DataFrame(
        {
            "decision_ms": ms,
            "cycle_ms": ms // (8 * H) * (8 * H),
            "side": 1,
            "simultaneous_round": False,
            "log_price": np.log(60_000),
            "log_volatility": -5.0,
            "prior_move_bp": 30.0,
            "signal_move": 0.5,
        }
    )


class RoundSignals(unittest.TestCase):
    def test_gap_rejected_and_zero_volatility_only_blocks_matching(self):
        bars = candles()
        with self.assertRaises(ValueError):
            study.signals(bars.drop(index=17))
        bars.loc[:1439, OHLC] = 60_500
        bars.loc[1440, OHLC] = 61_010
        rows = study.signals(bars)
        self.assertEqual(rows.selection.tolist(), ["selected"])
        self.assertTrue(pd.isna(rows.log_volatility.iat[0]))
        self.assertTrue(study.match_controls(rows, events([T0 - D])).empty)
        self.assertTrue(study.signals(bars, cutoff=T0 + 2 * M).empty)

    def test_cross_multiple_levels_once_and_ignore_future(self):
        bars = candles()
        bars.loc[1440, OHLC] = 62_500
        before = study.signals(bars).set_index(["decision_ms", "grid"]).sort_index()
        row = before.loc[(T0 + M, "round")]
        other = before.loc[(T0 + M, "control")]
        self.assertEqual((row.side, row.level, row.selection), (1, 61_000, "selected"))
        self.assertEqual(other.level, 61_371)
        self.assertTrue(other.simultaneous_round)
        log_closes = np.log(bars.close.iloc[1379:1440].to_numpy())
        self.assertAlmostEqual(row.log_price, log_closes[-1])
        self.assertAlmostEqual(row.log_volatility, np.log(np.linalg.norm(np.diff(log_closes))))
        self.assertAlmostEqual(row.prior_move_bp, 1e4 * (log_closes[-1] - log_closes[0]))
        self.assertAlmostEqual(
            row.signal_move, np.arcsinh(1000 * (np.log(62_500) - log_closes[-1]))
        )
        bars.loc[1441:, OHLC] = 55_000
        after = study.signals(bars).set_index(["decision_ms", "grid"]).sort_index()
        pd.testing.assert_frame_equal(before.loc[T0 + M], after.loc[T0 + M])

    def test_short_requires_strict_close_and_full_untouched_day(self):
        bars = candles()
        bars.loc[1440, OHLC] = 60_000
        bars.loc[1440, "low"] = 59_990

        def at_decision():
            rows = study.signals(bars)
            return rows[(rows.decision_ms == T0 + M) & (rows.grid == "round")]

        self.assertTrue(at_decision().empty)
        bars.loc[1440, "close"] = 59_995
        row = at_decision().iloc[0]
        self.assertEqual((row.side, row.level), (-1, 60_000))
        self.assertLess(row.prior_move_bp, 0)
        self.assertGreater(row.signal_move, 0)
        bars.loc[0, "low"] = 60_000
        self.assertTrue(at_decision().empty)
        bars.loc[0, "low"] = bars.open.iat[0]
        for idx in (0, 1440):
            bars.loc[idx, "trades"] = 0
            self.assertTrue(at_decision().empty)
            bars.loc[idx, "trades"] = 1
        bars.loc[0, "low"] = 60_000
        bars.loc[1440, OHLC] = 60_500
        bars.loc[1441, OHLC] = 59_999
        rows = study.signals(bars)
        self.assertEqual(rows.loc[rows.grid.eq("round"), "decision_ms"].tolist(), [T0 + 2 * M])

    def test_decision_window_and_first_eligible_per_grid(self):
        bars = candles()
        bars.loc[1857, OHLC] = 61_010
        bars.loc[1858, OHLC] = 62_010
        rows = study.signals(bars)
        primary = rows[rows.grid.eq("round")]
        self.assertEqual(primary.decision_ms.tolist(), [T0 + 418 * M, T0 + 419 * M])
        self.assertEqual(primary.selection.tolist(), ["selected", "outside_window"])
        bars.loc[1440, OHLC] = 59_990
        rows = study.signals(bars)
        primary = rows[rows.grid.eq("round")]
        self.assertEqual(
            primary.selection.tolist(), ["selected", "later_in_cycle", "outside_window"]
        )
        bars = candles()
        bars.loc[1440, OHLC] = 61_001
        bars.loc[1441, OHLC] = 61_372
        rows = study.signals(bars)
        self.assertEqual(set(rows[rows.selection.eq("selected")].grid), {"round", "control"})


class RoundMatching(unittest.TestCase):
    def test_comparison_drops_both_legs_together_and_flags_unpriced_exit(self):
        earlier = T0 + M + np.arange(3) * D
        later = earlier + 20 * D
        a = events(later).assign(entry_ms=later + M, execution="filled", net=[4, 100, 8])
        b = events(earlier).assign(
            entry_ms=earlier + M,
            execution=["filled", "unpriced_exit", "filled"],
            net=[1, np.nan, 3],
        )
        pairs = pd.DataFrame({"round_ms": later, "control_ms": earlier, "lag_days": 20})
        summary = study.comparison(a, b, pairs)
        self.assertEqual((summary["closed"], summary["unpriced_legs"]), (2, 1))
        self.assertEqual(summary["net_increment_bp"]["mean"], 4)
        self.assertTrue(summary["balanced"])
        b["prior_move_bp"] += 1
        self.assertFalse(study.comparison(a, b, pairs)["balanced"])

    def test_only_earlier_clean_controls_once_within_calipers(self):
        t = T0 + 400 * D + H
        primary = events([t, t + 8 * H])
        controls = events(
            [
                t - 365 * D,
                t - 366 * D,
                t - 2 * D,
                t - 3 * D,
                t - 4 * D,
                t - 5 * D,
                t - 6 * D,
                t - 7 * D,
                t - 8 * D,
                t - M,
                t + D,
            ]
        )
        controls.loc[2, "simultaneous_round"] = True
        controls.loc[3, "side"] = -1
        controls.loc[4, "log_price"] += np.log(1.51)
        controls.loc[5, "log_volatility"] += np.log(2.01)
        controls.loc[6, "prior_move_bp"] += 101
        controls.loc[7, "signal_move"] -= 1.51
        controls.loc[8, "log_volatility"] = np.nan
        pair = study.match_controls(primary.iloc[:1], controls)
        self.assertEqual(pair.control_ms.tolist(), [t - 365 * D])
        self.assertAlmostEqual(pair.distance.iat[0], 1.0)
        # Both primary signals can match this control, but the first consumes it.
        reused = study.match_controls(primary, events([t - D]))
        self.assertEqual(reused.round_ms.tolist(), [t])

    def test_distance_wraps_midnight_and_uses_price_similarity(self):
        t = T0 + 10 * D + H
        controls = events([t - 26 * H - M, t - 19 * H, t - D])
        controls.loc[2, "log_price"] += np.log(1.4)
        pair = study.match_controls(events([t]), controls).iloc[0]
        self.assertEqual(pair.control_ms, t - 26 * H - M)
        self.assertAlmostEqual(
            pair.distance, (121 / 480) ** 2 + ((26 * 60 + 1) / (365 * 1440)) ** 2
        )


class RoundExecution(unittest.TestCase):
    def test_one_minute_latency_one_hour_hold_and_both_cash_flows(self):
        bars = candles()
        bars.loc[1442, OHLC] = 60_000
        bars.loc[1502, OHLC] = 60_150
        for side in (1, -1):
            order = events([T0 + M]).assign(side=side)
            r = study.trade(order, bars, np.array([T0])).iloc[0]
            self.assertEqual((r.entry_ms, r.exit_ms), (T0 + 2 * M, T0 + 62 * M))
            buy_in = 60_000 * (1 + side * 0.0003)
            close_out = 60_150 * (1 - side * 0.0003)
            self.assertAlmostEqual(r.entry_fill, buy_in)
            self.assertAlmostEqual(r.exit_fill, close_out)
            cash = side * (close_out - buy_in) - 0.00055 * (buy_in + close_out)
            self.assertAlmostEqual(r.net, 1e4 * cash / buy_in)
            self.assertAlmostEqual(r.net_usdt_fixed_300, 300 * cash / buy_in)
            self.assertAlmostEqual(r.net, r.gross - r.fee - r.spread - r.slippage)
            self.assertEqual(r.funding, 0)
            self.assertLess(r.stress, r.net)
            self.assertLess(r.net, r.fee_only)

    def test_delayed_exit_actual_funding_guard_and_cancellation(self):
        bars = candles()
        order = events([T0 + M])
        bars.loc[1502:1503, "trades"] = 0
        exit_end = T0 + 65 * M
        safe = study.trade(order, bars, np.array([exit_end + 15_001])).iloc[0]
        self.assertEqual((safe.execution, safe.exit_delay_minutes), ("filled", 2))
        self.assertEqual(safe.exit_ref, bars.open.iat[1504])
        for settlement in (T0 + 2 * M - 15_000, exit_end + 15_000):
            blocked = study.trade(order, bars, np.array([settlement])).iloc[0]
            self.assertEqual(blocked.execution, "unpriced_funding")
            self.assertTrue(pd.isna(blocked.net))
        bars.loc[1504:1919, "trades"] = 0
        missing = study.trade(order, bars, np.array([T0])).iloc[0]
        self.assertEqual(missing.execution, "unpriced_exit")
        self.assertTrue(pd.isna(missing.net))
        bars.loc[1442, "trades"] = 0
        cancelled = study.trade(order, bars, np.array([T0])).iloc[0]
        self.assertEqual(cancelled.execution, "cancelled_entry")
        self.assertTrue(pd.isna(cancelled.net))
