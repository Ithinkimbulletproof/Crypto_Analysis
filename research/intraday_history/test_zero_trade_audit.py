import unittest

import pandas as pd

from research.intraday_history import native_bar_probe, zero_trade_audit


class HistoricalTapeTests(unittest.TestCase):
    def test_real_pause_needs_consecutive_ids_and_no_print(self):
        tape = pd.DataFrame(
            {
                "time": [59000, 122000],
                "agg_id": [80, 81],
                "first_id": [701, 707],
                "last_id": [706, 710],
            }
        )
        result = zero_trade_audit.edges(tape, 60000, 120000)
        self.assertEqual(result["status"], "confirmed")
        tape.loc[1, "first_id"] = 709
        self.assertEqual(zero_trade_audit.edges(tape, 60000, 120000)["status"], "id_gap")
        tape.loc[2] = [65001, 81, 707, 708]
        self.assertEqual(zero_trade_audit.edges(tape, 60000, 120000)["status"], "prints_conflict")

    def test_native_grid_can_be_complete_but_false(self):
        table = pd.DataFrame(
            {
                "open_ms": [0, 43_200_000],
                "open": 10.0,
                "high": 11.0,
                "low": 8.0,
                "close": 10.0,
                "quote_volume": 100.0,
                "taker_buy_quote": 45.0,
                "trades": 6,
            }
        )
        real = table.set_index("open_ms").copy()
        self.assertTrue(native_bar_probe.compare(table, real, 0, 43_200_000)["passed"])
        table.loc[1, ["trades", "quote_volume", "taker_buy_quote"]] = 0
        result = native_bar_probe.compare(table, real, 0, 43_200_000)
        self.assertTrue(result["grid_complete"])
        self.assertFalse(result["passed"])
        self.assertEqual(result["mismatches"]["trades"], 1)
