"""Detect disputed positive-volume candles and unavailable independent sources."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from research.intraday_history import daily_reference as audit


class DailyReferenceTests(unittest.TestCase):
    def test_invalid_positive_but_identical_notionals_are_detectable(self):
        df = pd.DataFrame(
            {
                "low": [9.0],
                "high": [11.0],
                "volume": [10.0],
                "quote_volume": [99.0],
                "taker_buy_base_volume": [5.0],
                "taker_buy_quote_volume": [10.0],
                "trades": [2],
            },
            index=[60000],
        )
        issues = audit.daily_bounds(df)
        self.assertEqual(
            [v.iloc[0].field for v in issues],
            ["taker_buy_notional_price_bounds", "taker_sell_notional_price_bounds"],
        )

    def test_detect_positive_flow_and_full_width_fields(self):
        daily = pd.DataFrame(
            {"quote_volume": [100.0, 120.0], "volume": [2.0, 3.0]}, index=[0, 60000]
        )
        source = daily.copy()
        source.loc[0, "quote_volume"] = 109
        source.loc[60000, "volume"] = 4
        result = audit.fields_audit(daily, source, ["volume", "quote_volume"], "monthly_zip")
        self.assertEqual(
            list(zip(result.open_ms, result.field, strict=True)),
            [(0, "quote_volume"), (60000, "volume")],
        )

    def test_count_missing_archive_separately(self):
        original = pd.DataFrame({"open": [10.0, 11.0]}, index=[0, 60000])
        rows = [{"day": "1970-01-01", "status": 404}]
        _, counts, structural, absent = audit.audit_month(
            "BTCUSDT", "1970-01", rows, original, pd.DataFrame(), None
        )
        self.assertEqual(counts["daily_zip_404_minutes"], 2)
        self.assertEqual(absent, {"1970-01-01": "daily_zip_404"})
        self.assertEqual(structural, [])

    def test_zero_missing_and_one_ulp_tolerance(self):
        a = pd.DataFrame({"x": [1.0, 0.0, np.nan]})
        b = pd.DataFrame({"x": [np.nextafter(1.0, 2.0), 1.0, np.nan]})
        self.assertEqual(audit.differences(a, b)[:, 0].tolist(), [False, True, True])

    def test_duplicated_key_excluded_and_missing_minute_reported(self):
        native = pd.DataFrame(np.ones((2, len(audit.FIELDS))), columns=audit.FIELDS, index=[0, 0])
        original = pd.DataFrame(
            np.ones((2, len(audit.PROJECTED))), columns=audit.PROJECTED.values(), index=[0, 60000]
        )
        rows = [
            {
                "day": "1970-01-01",
                "url": "https://example.test/a.zip",
                "sha256": "hash",
                "official_sha256": True,
            }
        ]
        with (
            patch.object(audit.ar, "file_sha", return_value="hash"),
            patch.object(audit, "read_rows", return_value=native),
        ):
            _, counts, structural, _ = audit.audit_month(
                "BTCUSDT", "1970-01", rows, original, pd.DataFrame(), None
            )
        self.assertEqual(counts["compared_canonical"], 0)
        self.assertEqual(
            [(r["reason"], r["open_ms"]) for r in structural],
            [("duplicate_daily_key", [0]), ("missing_daily_minute", [60000])],
        )
