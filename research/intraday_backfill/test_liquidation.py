import unittest

import pandas as pd

from research.intraday_backfill.liquidation_test import (
    MS,
    flow_windows,
    replay_intervals,
    summarize,
)


def frame(rows):
    return pd.DataFrame(rows, columns=["ns", "ts", "price", "qty", "side", "block"])


class ScreenTests(unittest.TestCase):
    def test_closed_seconds_and_availability_gate(self):
        trades = frame(
            [(i * 1000 * MS, i * 1000, 100, 10, -1, False) for i in range(70)]
            + [(69100 * MS, 69000, 100, 1000, 1, False)]
        )
        liquidation = frame([(70200 * MS, 69000, 100, 150, 1, False)])
        possible = flow_windows(trades, liquidation, 0)
        self.assertNotIn(70, possible)  # trade time is prior, arrival is in second 70
        self.assertIn(71, possible)
        late = liquidation.copy()
        late.loc[0, "ts"] = 65000
        self.assertEqual(flow_windows(trades, late, 0), [])
        trades.loc[len(trades) - 1, "block"] = True
        self.assertEqual(flow_windows(trades, liquidation, 0), [])

    def test_overlapping_intervals_keep_all_required_warmup_and_execution(self):
        intervals = replay_intervals([65, 400, 2800], 0)
        self.assertEqual(intervals, [(0, 1_020_000), (2_725_000, 3_420_000)])

    def test_absent_liquidations_and_unusable_book_not_certified_as_coverage(self):
        result = summarize(
            [
                {
                    "date": "2026-10-02",
                    "reasons": {},
                    "journal": [],
                    "open": [],
                    "pending": [],
                    "obligations": [],
                    "quality": {
                        "BTCUSDT": {"status": "no_liquidation_file"},
                        "ETHUSDT": {"status": "incomplete_book"},
                        "SOLUSDT": {"status": "no_joint_burst"},
                    },
                }
            ]
        )
        self.assertEqual(result["verified_symbol_hours_excluding_liquidation_404"], 1)
        self.assertEqual(result["verdict"], "insufficient_evidence")
