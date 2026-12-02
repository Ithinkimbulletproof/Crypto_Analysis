import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

from research.intraday_backfill import l2_replay
from research.intraday_backfill.hft_archive import enough_liquidations, ticker_control

T = 1_800_000_000_000
SYMBOL = "ETHUSDT"


def frame(ms, update, entries, *, snapshot=False, matched=True):
    return [
        {
            "received_time": ms * 1_000_000,
            "event_time": ms - 2,
            "transaction_time": ms - 3 if matched else None,
            "symbol": SYMBOL,
            "event_type": "snapshot" if snapshot else "update",
            "final_update_id": update,
            "prev_final_update_id": None,
            "last_update_id": update * 10,
            "side": side,
            "price": str(price),
            "quantity": str(qty),
        }
        for side, price, qty in entries
    ]


DEPTH = [("bid", 99 - i, 10) for i in range(6)] + [("ask", 101 + i, 10) for i in range(6)]


class BookArchiveTests(unittest.TestCase):
    def replay(self, rows, intervals):
        stats = {}
        with TemporaryDirectory() as temp:
            path = Path(temp, "data.parquet")
            pq.write_table(pa.Table.from_pylist(rows), path, row_group_size=3)
            # Split seeds across several Arrow batches.
            blocks = l2_replay._blocks
            with patch.object(l2_replay, "_blocks", lambda file: blocks(file, 4)):
                events = list(l2_replay.book_events(path, SYMBOL, intervals, stats))
        return [e for _, e in events], stats

    def test_seed_and_atomic_multi_level_updates_before_and_inside_intervals(self):
        raw = frame(T, 20, DEPTH, snapshot=True, matched=False)
        raw += frame(T + 20, 21, [("bid", 99, 0), ("bid", 100, 2), ("ask", 101, 3)])
        raw += frame(T + 40, 22, [("ask", 101, 0), ("bid", 100, 5)])
        raw += frame(T + 60, 23, [("bid", 100, 7)])
        events, stats = self.replay(raw, [(T + 40, T + 40), (T + 60, T + 60)])
        self.assertEqual([e["kind"] for e in events], ["book", "book"])
        self.assertEqual([e["data"]["bids"][0] for e in events], [(100, 5), (100, 7)])
        self.assertEqual(events[0]["data"]["asks"][0], (102, 10))
        self.assertEqual(stats["missing_seed_intervals"], 0)

    def test_sequence_break_resnapshot_and_latency_never_retroactively_confirm_a_seed(self):
        raw = frame(T, 20, DEPTH, snapshot=True, matched=False)
        raw += frame(T + 1, 21, [("ask", 101, 7)])
        raw += frame(T + 3, 24, [("bid", 99, 4)])
        raw += frame(T + 4, 25, [("bid", 99, 5)])
        raw += frame(T + 10, 38, DEPTH, snapshot=True)
        raw += frame(T + 11, 39, [("bid", 99, 10)])
        events, stats = self.replay(raw, [(T, T + 11)])
        self.assertEqual([e["recv"] for e in events if e["kind"] == "book"], [T + 1, T + 11])
        self.assertIn("archive_sequence_break", stats["gap_reasons"])

    def test_untrusted_rest_book_and_no_initial_seed(self):
        raw = frame(T + 1, 14, [("bid", 99, 3)])
        raw += frame(T + 2, 15, DEPTH, snapshot=True, matched=False)
        raw += frame(T + 3, 16, [("ask", 101, 4)])
        events, stats = self.replay(raw, [(T, T + 10)])
        self.assertFalse(any(e["kind"] == "book" for e in events))
        self.assertIn("ambiguous_snapshot", stats["gap_reasons"])
        self.assertEqual(stats["missing_seed_intervals"], 1)

    def test_sparse_liquidation_screen_checks_arrival_time_and_five_second_sum(self):
        with TemporaryDirectory() as temp:
            path = Path(temp, "liquidations.parquet")
            for delta, expected in [(5_000_000_000, True), (5_000_000_001, False)]:
                rows = [
                    {"received_time": x, "price": "600", "quantity": "10", "side": "BUY"}
                    for x in (T * 1_000_000, T * 1_000_000 + delta)
                ]
                pq.write_table(pa.Table.from_pylist(rows), path)
                self.assertEqual(enough_liquidations(path), expected)

    def test_noop_update_advances_chain_without_modifying_depth(self):
        raw = frame(T, 20, DEPTH, snapshot=True, matched=False)
        raw += frame(T + 20, 21, [("ask", 101, 7)])
        raw += frame(T + 21, 22, [("noop", 0, 0)])
        raw += frame(T + 22, 23, [("bid", 99, 8)])
        events, stats = self.replay(raw, [(T + 1, T + 40)])
        self.assertEqual([e["data"]["u"] for e in events if e["kind"] == "book"], [21, 23])
        self.assertEqual(events[-1]["data"]["asks"][0], (101, 7))
        self.assertEqual(stats["noop_updates"], 1)

    def test_negative_liquidation_control_counts_only_fresh_tickers_inside_hour(self):
        with TemporaryDirectory() as temp:
            path = Path(temp, "ticker.parquet")
            start = 1790910000000
            records = [
                {"received_time": (start + offset) * 1_000_000, "event_time": start + offset - lag}
                for offset, lag in (
                    (30, 10),
                    (60050, 20),
                    (120010, 3000),
                    (180000, -1),
                    (3600000, 10),
                )
            ]
            pq.write_table(pa.Table.from_pylist(records), path)
            with patch("research.intraday_backfill.hft_archive.fetch", return_value=path):
                result = ticker_control({"date": "2026-10-02", "hour": "03", "symbol": SYMBOL})
            self.assertEqual(result["minutes_with_fresh_tick"], 2)
            self.assertEqual(result["first_offset_ms"], 30)
            self.assertEqual(result["last_to_hour_end_ms"], 3600000 - 60050)

    def test_old_foreign_snapshot_does_not_reset_ws_but_following_ws_must_continue(self):
        for next_id, expected in ((22, ["book", "book"]), (24, ["book", "gap"])):
            raw = frame(T, 20, DEPTH, snapshot=True, matched=False)
            raw += frame(T + 20, 21, [("ask", 101, 7)])
            raw += frame(T + 21, 8000, [("ask", 101, 999)], snapshot=True, matched=False)
            raw += frame(T + 22, next_id, [("bid", 99, 8)])
            events, stats = self.replay(raw, [(T + 1, T + 40)])
            self.assertEqual([e["kind"] for e in events], expected)
            self.assertEqual(stats["ignored_foreign_snapshots"], 1)
            if next_id == 22:
                self.assertEqual(events[-1]["data"]["asks"][0], (101, 7))
