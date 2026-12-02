"""Archived pages must obey their event-time boundaries even on offline replay."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from research.intraday_backfill import market


class HistoryTests(unittest.TestCase):
    def test_open_time_range_missing_minute_cache_and_zero_premium(self):
        m = market.MINUTE
        rows = [
            [str(t), "0", ".003", "-.002", "-.001"] for t in (300 * m, 180 * m, 120 * m, 60 * m)
        ]
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(market, "CACHE", Path(temp)),
            patch.object(market, "_get", return_value=rows) as fetch,
        ):
            data = market.bars("BTCUSDT", 120 * m, 300 * m, "premium", interval=60)
            self.assertEqual(set(data), {120 * m, 180 * m})
            self.assertEqual(data[180 * m].close, -0.001)
            self.assertEqual(market.bars("BTCUSDT", 120 * m, 300 * m, "premium", 60), data)
            fetch.assert_called_once()

    def test_incorrect_funding_symbol_and_duplicate_bar_rejected(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(market, "CACHE", Path(temp)):
            row = {"symbol": "SOLUSDT", "fundingRateTimestamp": 1000, "fundingRate": ".0001"}
            with patch.object(market, "_get", return_value=[row]), self.assertRaises(ValueError):
                market.funding_history("ETHUSDT", 0, 2000)
            bar = ["0", "100", "101", "99", "100"]
            with (
                patch.object(market, "_get", return_value=[bar, bar]),
                self.assertRaises(ValueError),
            ):
                market.bars("ETHUSDT", 0, 2000)
