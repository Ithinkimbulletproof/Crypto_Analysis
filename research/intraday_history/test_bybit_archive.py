"""Continuity and field semantics of the long Bybit public archive."""

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from research.intraday_history import bybit_archive as archive


class BybitArchiveTests(unittest.TestCase):
    def make_tape(self, directory, rows):
        path = Path(directory) / "trades.csv.gz"
        pd.DataFrame(rows, columns=["timestamp", "price", "size", "trdMatchID"]).assign(
            symbol="BTCUSDT", side="Buy"
        ).to_csv(path, index=False)
        return path

    def test_reversed_tape_exact_duplicate_turnover_and_empty_bucket(self):
        # A duplicate from the source, two trades at exactly the same timestamp,
        # one missing interval and a trade precisely on a 15-minute boundary.
        rows = [
            (1800, 10, 1, "4"),
            (3, 12, 1, "3"),
            (3, 12, 1, "3"),
            (2, 11, 2, "2"),
            (2, 10, 3, "1"),
        ]
        with tempfile.TemporaryDirectory() as directory:
            bars, first, duplicates = archive.trade_bars(
                self.make_tape(directory, rows), "BTCUSDT", "1970-01-01", audit_first=True
            )
        self.assertEqual((first, duplicates), (2000, 1))
        self.assertEqual(bars.open_ms.tolist(), [0, 1800000])
        self.assertEqual(
            list(
                bars.iloc[0][
                    ["open", "close", "base_volume", "quote_volume", "first_low", "first_high"]
                ]
            ),
            [10, 12, 6, 64, 10, 11],
        )

    def test_conflicting_id_and_outside_utc_day_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            for rows, reason in [
                ([(1, 10, 1, "x"), (1, 11, 1, "x")], "execution id"),
                ([(86400, 10, 1, "x")], "UTC trading date"),
            ]:
                with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                    archive.trade_bars(self.make_tape(directory, rows), "BTCUSDT", "1970-01-01")

    def test_funding_complete_missing_extra_and_off_hour(self):
        def result(hours):
            rows = [
                {"fundingRateTimestamp": h * archive.HOUR, "fundingRate": 0.0001} for h in hours
            ]
            return archive.validate_funding("BTCUSDT", rows, archive.HOUR, 25 * archive.HOUR)[1]

        full = result([24, 8, 16])
        self.assertTrue(full["qualified"])
        self.assertEqual(full["observed_intervals"][0]["period_hours"], 8)
        self.assertFalse(result([8, 24])["qualified"])
        extra = result([8, 12, 16, 24])
        self.assertTrue(extra["whole_hour_observed"])
        self.assertFalse(extra["qualified"])
        self.assertEqual(extra["additional_to_8h_slots"], 1)
        self.assertFalse(result([8, 12.5, 16, 24])["whole_hour_observed"])

    def test_first_print_ties_not_misclassified_as_evidence(self):
        tape = pd.DataFrame(
            [[0, 10, 11, 10, 11, 2, 21, 10, 11], [900000, 15, 15, 15, 15, 2, 30, 15, 15]],
            columns=[*archive.COLS, "first_low", "first_high"],
        )
        native = tape[archive.COLS].copy()
        native["open"] = [11, 14]
        native["quote_volume"] = [21, 28]
        a = archive.compare_prints(native.set_index("open_ms"), tape)
        self.assertEqual(a["base_matches_and_open_outside_first_print_range"], 1)
        self.assertEqual(a["different_turnover_with_matching_size"], 1)
        self.assertEqual(a["max_minimum_open_difference_usdt"], 1)

    def test_no_ohlc_or_volume_repairs_by_imputation(self):
        df = pd.DataFrame(
            [
                [0, 10, 12, 9, 11, 0, 0],
                [900000, 10, 12, 10, 9, 2, 19],
                [1800000, 10, 12, 9, 11, 0, 10],
            ],
            columns=archive.COLS,
        )
        self.assertEqual(archive.valid_bars(df).tolist(), [True, False, False])
        self.assertEqual([a[2] for a in archive.ranges([0, 900000, 2700000], 900000)], [2, 1])
