import hashlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from research.intraday_history import cross_resolution
from research.intraday_history import shock_test as s


def tape():
    bars = pd.DataFrame(
        {"open_ms": np.arange(116) * s.STEP, "open": 100.0, "close": 100.1, "quote_volume": 100.0}
    )
    bars.loc[98, ["close", "quote_volume"]] = [101.0, 200.0]
    bars.loc[99, "close"] = 100.8
    bars.loc[103, "open"] = 101.0
    return bars


class TestShock(unittest.TestCase):
    def test_complete_grid_without_independently_checked_trades_is_rejected(self):
        with TemporaryDirectory() as tmp, patch.object(s, "DATA", Path(tmp)):
            self.assertIsNone(s.binance_source("BTCUSDT"))
            self.assertIsNone(
                s.load_market(
                    "bybit",
                    "BTCUSDT",
                    {
                        "qualified": True,
                        "funding": {"qualified": True},
                        "eligible_first_print_turnover": False,
                    },
                )
            )

    def test_cross_resolution_finds_both_fake_zeros_and_nonzero_undercounts(self):
        seq = np.arange(30)
        df = pd.DataFrame(
            {
                "open_ms": seq * 60_000,
                "open": seq + 1.0,
                "high": seq + 1.0,
                "low": seq + 1.0,
                "close": seq + 1.0,
                "quote_volume": 99.0,
                "taker_buy_quote": 33.0,
                "trades": 3,
            }
        )
        ref = cross_resolution.aggregate(df).reset_index()
        self.assertTrue(cross_resolution.compare(df, ref).empty)
        df.loc[1, ["trades", "quote_volume", "taker_buy_quote"]] = 0
        df.loc[16, ["trades", "quote_volume", "taker_buy_quote"]] = [2, 66.0, 22.0]
        diff = cross_resolution.compare(df, ref)
        self.assertEqual(list(diff.index), [0, s.STEP])
        self.assertTrue(diff.trades.all())

    def test_causality_and_delay(self):
        bars = tape()
        events = s.event_features(bars)
        observed = events.iloc[0]
        self.assertEqual(observed.decision_ms, 100 * s.STEP)
        self.assertAlmostEqual(observed.r, 0.2)
        self.assertAlmostEqual(observed.v, 10.0)
        changed = bars.copy()
        changed.loc[100:, ["open", "close", "quote_volume"]] = [400.0, 450.0, 10000.0]
        pd.testing.assert_frame_equal(events, s.event_features(changed).iloc[:1])
        result = s.executions(events, bars, np.array([100 * s.STEP + 40, 104 * s.STEP]))
        self.assertEqual(result.entry.iloc[0], 100.0)
        self.assertEqual(result.exit.iloc[0], 101.0)
        self.assertEqual(result.entry_ms.iloc[0], 101 * s.STEP)
        self.assertEqual(result.exit_ms.iloc[0], 103 * s.STEP)
        self.assertEqual(result.funding.iloc[0], 0.0)
        with self.assertRaisesRegex(ValueError, "settlement"):
            s.executions(events, bars, np.array([103 * s.STEP + 1]))

    def test_pnl_for_each_direction(self):
        bars = tape()
        for side in (-1, 1):
            events = s.event_features(bars).assign(side=side)
            row = s.executions(events, bars, []).iloc[0]
            cost = 0.0003
            filled_in, filled_out = 100 * (1 + side * cost), 101 * (1 - side * cost)
            expected = (
                (side * (filled_out - filled_in) - 0.00055 * (filled_out + filled_in))
                / filled_in
                * 10000
            )
            self.assertAlmostEqual(row.net, expected)
            self.assertAlmostEqual(row.gross - row.spread - row.slippage - row.fee, row.net)
            self.assertLess(row.stress, row.net)
            self.assertGreater(row.fee_only, row.net)

    def test_no_fake_fills_and_missing_exit(self):
        bars = tape()
        bars.loc[103, "quote_volume"] = 0
        events = s.executions(s.event_features(bars), bars, [])
        self.assertTrue(events.exit.isna().all())
        self.assertEqual(s.metrics(events)["missing_exit_after_entry"], 1)
        bars.loc[99, "quote_volume"] = 0
        self.assertTrue(s.event_features(bars).empty)

    def test_original_grid_and_first_real_print(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "test.parquet"
            bars = tape().iloc[:15].copy()
            bars["open_ms"] = np.arange(15) * 60_000
            bars.loc[0, ["open", "quote_volume"]] = [42.0, 0]
            bars.to_parquet(p)
            with patch.object(s, "END", s.STEP):
                digest = hashlib.sha256(p.read_bytes()).hexdigest()
                self.assertEqual(s.checked_bars(p, digest, 0, 60_000).open.iloc[0], 100.0)
                with self.assertRaisesRegex(ValueError, "digest"):
                    s.checked_bars(p, "wrong", 0, 60_000)
                bars.drop(index=4).to_parquet(p)
                with self.assertRaisesRegex(ValueError, "Missing"):
                    s.checked_bars(p, hashlib.sha256(p.read_bytes()).hexdigest(), 0, 60_000)

    def test_fit_excludes_control_and_nonclosed_labels(self):
        times = [s.SPLIT - x * s.STEP for x in (4, 3, 2, 1, 0, -1)]
        rows = pd.DataFrame(
            {
                "exit_ms": times,
                "r": [1.0] * 6,
                "v": [1.5] * 6,
                "net": [-2.0, -1.0, 0.0, 3.0, 1e10, 1e10],
            }
        )
        model = s.fit(rows)
        self.assertEqual(model["n_train"], 4)
        np.testing.assert_array_equal(s.predict(rows, model), np.zeros(6))
        self.assertEqual(
            s.metrics(s.executions(s.event_features(tape()), tape(), []).iloc[:0])["decision"],
            "no_signals",
        )

    def test_week_clusters_do_not_treat_same_week_as_independent(self):
        rows = pd.concat(
            [s.executions(s.event_features(tape()), tape(), [])] * 4, ignore_index=True
        )
        monday = 4 * s.DAY
        rows["entry_ms"] = [monday, monday + 5 * s.DAY, monday + 7 * s.DAY, monday + 13 * s.DAY]
        rows["net"] = [10.0, 10.0, -10.0, -10.0]
        stats = s.metrics(rows)
        self.assertAlmostEqual(stats["hi_bp"], 25.76)
        self.assertEqual(stats["weeks"], 2)
        self.assertEqual(stats["decision"], "insufficient")
