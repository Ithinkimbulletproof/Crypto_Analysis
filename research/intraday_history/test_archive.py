"""Offline regressions for exchange-only history, semantic checks and fail-closed repairs."""

import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from research.intraday_history import archive as ar
from research.intraday_history.archive_quality import funding_gate, group_trades
from research.intraday_history.archive_repair import FIELDS, reconcile_day
from research.intraday_history.tape_witness import AGG, RAW, justify_gaps
from research.scripts.binance_archive import FUNDING_COLUMNS


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        p = patch.object(ar, "BASE", self.root)
        p.start()
        self.addCleanup(p.stop)

    def zfile(self, name, lines):
        path = self.root / name
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("table.csv", "\n".join(lines))
        return path

    def test_missing_minutes_require_an_actual_public_record(self):
        def row(t):
            return [t, 1, 2, 1, 2, 3, t + 59999, 4, 2, 2, 3, 0]

        z = self.zfile("month.zip", [",".join(map(str, row(t))) for t in [0, 120000]])
        with (
            patch.object(
                ar, "get_zip", side_effect=[(z, {"url": "monthly"}), (None, {"url": "daily"})]
            ),
            patch.object(ar, "historical_json", return_value=([], {"url": "rest"})) as request,
        ):
            _, missing = ar.month_bars("TEST", "1970-01", 0, 180000, "1m")
        self.assertEqual(missing, [(60000, 120000)])
        self.assertEqual(
            request.call_args.args[1],
            {
                "symbol": "TEST",
                "interval": "1m",
                "startTime": 60000,
                "endTime": 119999,
                "limit": 1000,
            },
        )
        self.assertEqual(len(pd.read_parquet(self.root / "TEST/months_1m/1970-01.parquet")), 2)
        with (
            patch.object(
                ar, "get_zip", side_effect=[(z, {"url": "monthly"}), (None, {"url": "daily"})]
            ),
            patch.object(ar, "historical_json", return_value=([row(60000)], {"url": "rest"})),
        ):
            _, missing = ar.month_bars("TEST", "1970-01", 0, 180000, "1m")
        self.assertFalse(missing)

    def test_price_flow_and_count_validation(self):
        row = [0, 1, 2, 1, 2, 3, 59999, 4, 0, 2, 3, 0]
        df = pd.DataFrame([row], columns=ar.KLINE_COLUMNS)
        self.assertFalse(ar.valid_bar_rows(ar.read_bars(df)).iloc[0])
        df["trades"] = 1.5
        with self.assertRaises(ValueError):
            ar.read_bars(df)

    def test_funding_requires_8h_slots_and_evidence_for_extra_events(self):
        dt = 3600000
        r = pd.DataFrame({"funding_ms": [1, 8 * dt, 12 * dt + 1, 16 * dt], "rate": [0.1] * 4})
        m = pd.DataFrame([[12 * dt + 1, 4, 0.1], [16 * dt, 4, 0.1]], columns=FUNDING_COLUMNS)
        self.assertTrue(funding_gate(r, m, 0, 24 * dt)["complete"])
        self.assertFalse(funding_gate(r.drop(index=1), m, 0, 24 * dt)["complete"])
        self.assertFalse(funding_gate(r, m.iloc[1:], 0, 24 * dt)["complete"])

    def test_raw_executes_at_first_print_and_aggressor_side_is_inverted(self):
        p = self.zfile(
            "raw.zip",
            ["id,price,qty,quote,time,is_buyer_maker", "10,2,1,2,100,true", "12,3,2,6,180,false"],
        )
        tape, ids = group_trades(p, with_ids=True)
        self.assertEqual(
            tape.loc[0].to_dict(),
            {
                "open": 2,
                "high": 3,
                "low": 2,
                "close": 3,
                "trades": 2,
                "quote_volume": 8,
                "taker_buy_quote": 6,
            },
        )
        self.assertEqual(ids["id_gaps"], [(10, 12, 100, 180)])

    def test_reassigned_trade_ids_cannot_be_silently_deduplicated(self):
        raw = self.zfile("reassigned.zip", ["10,2,1,2,100,true", "10,3,5,15,3000,false"])
        with self.assertRaisesRegex(ValueError, "Conflicting trade IDs"):
            group_trades(raw, with_ids=True)

    def test_official_sha_is_rechecked_for_cached_zip(self):
        key = ar.archive_key("BTCUSDT", "2020-01", market="um", dataset="klines", interval="1m")
        target = self.root / "raw" / key
        target.parent.mkdir(parents=True)
        target.write_bytes(b"corrupt")
        Path(str(target) + ".CHECKSUM").write_text("0" * 64 + "  example.zip")
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            ar.get_zip("BTCUSDT", "klines", "1m", "2020-01")

    def test_numeric_id_gaps_need_independent_aggregate_evidence(self):
        raw = pd.DataFrame(
            [[1, 5, 1, 5, 0, True], [3, 5, 2, 10, 1, True], [6, 6, 1, 6, 5, False]], columns=RAW
        )
        agg = pd.DataFrame([[1, 5, 3, 1, 3, 0, True], [2, 6, 1, 6, 6, 5, False]], columns=AGG)
        gaps = [[1, 3, 0, 1], [3, 6, 1, 5]]
        ok, fail = justify_gaps(raw, agg, gaps)
        self.assertEqual(set(ok), {(1, 3), (3, 6)})
        self.assertFalse(fail)
        agg.loc[0, "qty"] = 4
        self.assertEqual(len(justify_gaps(raw, agg, gaps)[1]), 2)

    def test_disputed_zero_is_corrected_only_on_verified_execution_records(self):
        tape = pd.DataFrame([[2, 2, 2, 2, 4, 2, 2]], columns=FIELDS, index=[0])
        base = tape.copy()
        base.loc[0, ["trades", "quote_volume", "taker_buy_quote"]] = 0
        ids = {"id_gaps": [], "first_trade_id": 3, "last_trade_id": 4, "trade_count": 2}
        empty = pd.DataFrame(columns=FIELDS)
        patches, report = reconcile_day(base, tape, ids, empty, empty, "1970-01-01", [])
        self.assertEqual(patches[0]["trades"], 2)
        self.assertEqual(report["repair_counts"], {"consecutive_raw_trades": 1})
        ids["id_gaps"] = [[1, 3, 0, 1]]
        patches, report = reconcile_day(base, tape, ids, tape, tape, "1970-01-01", [])
        self.assertFalse(patches)
        self.assertEqual(len(report["unresolved"]), 1)


if __name__ == "__main__":
    unittest.main()
