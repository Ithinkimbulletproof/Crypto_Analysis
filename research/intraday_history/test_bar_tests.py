import json
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from research.intraday_history import bar_tests as bt


def native_samples(hours=4):
    t = np.arange(hours * 60, dtype=np.int64) * bt.MIN
    return pd.DataFrame(
        {
            "open_ms": t,
            "open": 100.0,
            "high": 100.2,
            "low": 99.8,
            "close": 100.0,
            "quote_volume": 100.0,
            "taker_buy_quote": 50.0,
            "trades": 10,
        }
    )


class BarRulesTests(unittest.TestCase):
    def test_prior_bars_exclude_current_and_disjoint_signals(self):
        bars = bt.aggregate(native_samples(10), bt.MIN)
        t = bars.index[-1]
        bars.loc[t, ["open", "high", "low", "close", "buy", "volume"]] = [
            100,
            101.5,
            99.9,
            101.3,
            900,
            1500,
        ]
        self.assertEqual(bt.signals(bars).loc[t].tolist(), [1, 0])
        bars.loc[t, ["high", "low", "close"]] = [101.5, 99.9, 100.05]
        self.assertEqual(bt.signals(bars).loc[t].tolist(), [0, -1])
        bars.loc[t, "low"] = 99.75  # both boundaries touched: B has no direction
        self.assertEqual(bt.signals(bars).loc[t].tolist(), [0, 0])

    def test_signs_are_unchanged_by_future_ohlc_and_empty_bars_remove_baseline(self):
        bars = native_samples(14)
        t = 10 * bt.HOUR
        target = (bars.open_ms >= t - bt.BLOCK) & (bars.open_ms < t)
        bars.loc[target, "high"] = 102
        bars.loc[target, "close"] = 101.5
        bars.loc[target, "taker_buy_quote"] = 60
        prefix = bt.signals(bt.aggregate(bars[bars.open_ms < t], bt.MIN))
        self.assertEqual(prefix.loc[t, "A"], 1)
        bars.loc[bars.open_ms >= t, "close"] = 1234
        pd.testing.assert_frame_equal(bt.signals(bt.aggregate(bars, bt.MIN)).loc[:t], prefix)
        bars.loc[bars.open_ms == t - 16 * bt.MIN, "trades"] = 0
        self.assertEqual(bt.signals(bt.aggregate(bars, bt.MIN)).loc[t, "A"], 0)

    def test_cashflow_both_sides_and_nominal_fees(self):
        native = native_samples(2)
        native.loc[31, "open"] = 101
        for side in (1, -1):
            with self.subTest(side=side):
                row = bt.calc_fills(
                    side, bt.MIN, 31 * bt.MIN, native.iloc[1], native.iloc[31], 0, "A"
                )
                en, ex = row["entry_fill"], row["exit_fill"]
                expected = (side * (ex - en) - bt.FEE * (en + ex)) * 10000 / en
                self.assertAlmostEqual(row["net"], expected, places=9)
                self.assertAlmostEqual(
                    row["net"], row["gross"] - row["fee"] - row["spread"] - row["slippage"]
                )

    def test_quarter_hour_candles_leave_one_hourly_slot_only_for_rule_b(self):
        eligible = {}
        for rule, hold in bt.HOLDS.items():
            eligible[rule] = [
                t
                for t in range(0, bt.HOUR, bt.BLOCK)
                if bt.inside_hour(t + bt.BLOCK, t + bt.BLOCK + hold, bt.BLOCK)
            ]
        self.assertEqual(eligible, {"A": [], "B": [0]})

    def test_delay_overlap_funding_and_empty_exit(self):
        native = native_samples(2)
        sign = pd.Series(1, index=np.arange(0, 120, 15) * bt.MIN)
        rows, counts = bt.simulate(
            "A", sign, native, bt.MIN, np.array([0, bt.HOUR]), 0, 2 * bt.HOUR
        )
        self.assertEqual([r["entry_ms"] for r in rows], [bt.MIN, 61 * bt.MIN])
        self.assertEqual(counts["skip_existing_position"], 2)
        self.assertTrue(all(bt.inside_hour(r["entry_ms"], r["exit_ms"], bt.MIN) for r in rows))
        native.loc[31, "trades"] = 0
        rows, counts = bt.simulate("A", sign, native, bt.MIN, np.array([]), 0, 2 * bt.HOUR)
        self.assertEqual(counts["unpriceable_exit"], 1)
        self.assertEqual(rows, [])
        pauses = []
        late, counts = bt.simulate(
            "A",
            sign,
            native,
            bt.MIN,
            np.array([0, bt.HOUR]),
            0,
            2 * bt.HOUR,
            next_print=True,
            pauses=pauses,
        )
        self.assertEqual(counts["exit_deferred"], 1)
        self.assertEqual(late[0]["exit_ms"], 32 * bt.MIN)
        self.assertEqual(pauses[0]["extra_minutes"], 1)
        native.loc[31, "trades"] = 2
        with self.assertRaisesRegex(ValueError, "Funding boundary"):
            bt.simulate("A", sign, native, bt.MIN, np.array([8 * bt.MIN]), 0, 2 * bt.HOUR)

    def test_gate_rejects_hole_and_malformed_bar(self):
        bars = native_samples(1)
        bt.validate_bars(bars, bt.MIN, 0, bt.HOUR)
        with self.assertRaisesRegex(ValueError, "time grid"):
            bt.validate_bars(bars.drop(index=2), bt.MIN, 0, bt.HOUR)
        bars.loc[2, "taker_buy_quote"] = 101
        with self.assertRaisesRegex(ValueError, "turnover"):
            bt.validate_bars(bars, bt.MIN, 0, bt.HOUR)

    def test_complete_native_grid_alone_cannot_pass_tape_gate(self):
        n = (bt.END - bt.START) // bt.MIN
        source = {"complete_grid": True, "bars": n, "expected_bars": n, "missing_bars": 0}
        with TemporaryDirectory() as tmp, patch.object(bt, "DATA", Path(tmp)):
            manifest = bt.DATA / "coverage_1m.json"
            manifest.write_text(json.dumps(dict.fromkeys(bt.SYMBOLS, source)), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "No admissible primary archive"):
                bt.select_grid()
            with (
                patch.object(bt, "HERE", Path(tmp)),
                patch.object(bt, "file_hash", return_value="hash"),
            ):
                rejected = bt.run_version()
                self.assertEqual(rejected["status"], "no_admissible_primary")
                self.assertEqual(rejected["stats"], {})
                self.assertTrue((Path(tmp) / "bar_result.json").is_file())
            gate = bt.DATA / "validated_1m.json"
            records = {s: {"admissible": False, "reason": "prints_conflict"} for s in bt.SYMBOLS}
            gate.write_text(json.dumps(records), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "prints_conflict"):
                bt.select_grid()
            records["BTCUSDT"]["admissible"] = True
            gate.write_text(json.dumps(records), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "daily reference reconciliation pending"):
                bt.select_grid(supplemental=True)
            daily = bt.DATA / "daily_reference" / "summary.json"
            daily.parent.mkdir()
            daily.write_text("{}", encoding="utf8")
            records["BTCUSDT"]["daily_check_sha256"] = bt.file_hash(daily)
            gate.write_text(json.dumps(records), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "No fully validated native candles"):
                bt.select_grid()
            self.assertEqual(bt.select_grid(supplemental=True)[0], bt.MIN)
            records["BTCUSDT"]["native_only_admissible"] = True
            gate.write_text(json.dumps(records), encoding="utf8")
            self.assertEqual(bt.select_grid()[0], bt.MIN)

    def test_calendar_clusters_and_fail_closed_sample(self):
        base = int(pd.Timestamp("2026-01-05", tz="UTC").timestamp() * 1000)
        times = [base, base + bt.DAY, base + 7 * bt.DAY, base + 8 * bt.DAY]
        summary = bt.clustered([1, 1, 5, 5], times)
        self.assertEqual(summary["weeks"], 2)
        self.assertAlmostEqual(summary["se"], 2)
        self.assertEqual(bt.summarize([], Counter())["verdict"], "insufficient_data")
