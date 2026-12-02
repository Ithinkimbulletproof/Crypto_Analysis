import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from intraday.archive import WINDOW_MS, Archive, iter_tape, writer_lock
from intraday.report import make_report, trade_metrics
from intraday.runtime import Engine, collect, stop_path
from intraday.tests.test_strategy import book, event

T = 1_800_000_000_000


def market_sequence():
    yield event(
        "metadata",
        T,
        {
            "status": "Trading",
            "qty_step": 0.001,
            "min_qty": 0.001,
            "min_notional": 5,
            "max_qty": 100,
            "funding_interval_min": 480,
        },
    )
    for second in range(73):
        ms = T + second * 1000
        mid = 100 if second < 71 else 100.10
        yield event("trade", ms, {"side": -1, "price": mid, "qty": 10})
        yield event("ticker", ms, {"mark": mid, "rate": 0, "next_funding": T + 7_200_000})
        yield book(ms, depth=10 if second < 70 else 3, mid=mid)
        if second == 69:
            yield event("trade", ms + 100, {"side": 1, "price": 100, "qty": 1_000})
            yield event("liquidation", ms + 200, {"side": 1, "price": 100, "qty": 150})
    yield book(T + 72_300, mid=100.11)
    yield book(T + 73_000, mid=99.0)
    yield book(T + 73_300, mid=98.95)


class RuntimeTests(unittest.TestCase):
    def test_integrated_signal_trade_and_independent_replay(self):
        with closing(sqlite3.connect(":memory:")) as db:
            storage = Archive(db, "fixture-v1")
            bot = Engine(storage)
            for item in market_sequence():
                bot.accept(item)
            storage.flush(bot.broker)
            rows = [json.loads(r[0]) for r in db.execute("SELECT body FROM journal ORDER BY id")]
            self.assertEqual(
                [r["kind"] for r in rows],
                ["burst", "signal", "decision", "entry", "decision", "exit"],
            )
            self.assertEqual(rows[-1]["reason"], "stop_loss")
            self.assertLess(rows[-1]["net"], 0)
            report = make_report(db, T + 100_000)
            self.assertEqual(report["covered_symbol_minutes"], 2)
            self.assertEqual(report["closed_trades"], 1)
            self.assertAlmostEqual(report["costs_usdt"]["net"], bot.broker.cash - 10_000)
            self.assertEqual(report["forward_mid_10m"]["continuation"]["unavailable_or_pending"], 1)
            self.assertIsNone(report["lower_95_bps"])
            self.assertIn("Недостаточно", make_report(db, T + WINDOW_MS)["verdict"])
            events = list(iter_tape(db))
            self.assertEqual(len(events), report["events"])
            self.assertEqual(Engine(Archive(db, "fixture-v1")).broker.cash, bot.broker.cash)
            with closing(sqlite3.connect(":memory:")) as replay:
                clone = Engine(Archive(replay, "fixture-v1"))
                for item in events:
                    clone.accept(item)
                clone.archive.flush(clone.broker)
                self.assertEqual(
                    db.execute("SELECT body FROM journal").fetchall(),
                    replay.execute("SELECT body FROM journal").fetchall(),
                )
                self.assertEqual(clone.broker.cash, bot.broker.cash)

    def test_single_writer_and_signature_protection(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "paper.db")
            with writer_lock(path), self.assertRaises(RuntimeError), writer_lock(path):
                pass
            with writer_lock(path), closing(sqlite3.connect(path)) as db:
                Archive(db, "version A")
                with self.assertRaises(ValueError):
                    Archive(db, "version B")

    def test_window_boundary_cancels_pending_and_keeps_existing_exit_rules(self):
        with closing(sqlite3.connect(":memory:")) as db:
            storage = Archive(db, "cutoff-test")
            bot = Engine(storage)
            events = iter(market_sequence())
            for item in events:
                bot.accept(item)
                if bot.broker.positions:
                    break
            self.assertTrue(bot.broker.positions)
            storage.start = item["recv"] - WINDOW_MS + 1
            bot.accept(book(item["recv"] + 100, mid=100.11))
            self.assertTrue(bot.strategy_closed)
            self.assertIsNone(bot.broker.positions["BTCUSDT"]["exit_request"])
            for item in events:
                bot.accept(item)
            self.assertFalse(bot.broker.positions)
            exit_reason = db.execute("SELECT reason FROM journal WHERE kind='exit'").fetchone()[0]
            self.assertEqual(exit_reason, "stop_loss")

    def test_bad_clock_cannot_start_experiment_or_contribute_to_coverage(self):
        with closing(sqlite3.connect(":memory:")) as db:
            store = Archive(db, "test")
            bot = Engine(store)
            late = book(T)
            late["ts"] -= 3000
            bot.accept(late)
            self.assertFalse(store.start)
            bot.accept(book(T + 1))
            bot.accept(event("trade", T + 10, {"side": 1, "price": 100, "qty": 1}, ts=T + 20))
            bot.accept(
                event("ticker", T + 11, {"mark": 100, "rate": 0, "next_funding": T + 100000})
            )
            store.flush(bot.broker)
            result = make_report(db, T + 20)
            self.assertEqual(result["covered_symbol_minutes"], 0)
            self.assertEqual(result["channels"]["BTCUSDT book"]["late_over_2s"], 1)
            self.assertEqual(result["channels"]["BTCUSDT trade"]["future"], 1)

    def test_day_clustered_score_has_one_cluster_for_all_symbols_in_a_day(self):
        trades = [
            {"net": bps, "notional": 10000, "entry_ts": day * 86400000}
            for bps, day in [(3, 1), (5, 1), (12, 2), (12, 2)]
        ]
        mu, days, se = trade_metrics(trades)
        self.assertEqual((mu, days, se), (8, 2, 4))

    def test_manual_stop_survives_restart_without_network(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "paper.sqlite3")
            stop_path(path).touch()

            def stopped_stream(check, **_kwargs):
                self.assertTrue(check())
                yield from ()

            with patch("intraday.runtime.stream", stopped_stream):
                for _ in range(2):
                    out = collect(path)
                    self.assertEqual(out["stop"], "operator_stop_file")
                    self.assertEqual(out["open_positions"], [])
            with closing(sqlite3.connect(path)) as db:
                (n,) = db.execute(
                    "SELECT count(*) FROM journal WHERE reason='operator_stop_file'"
                ).fetchone()
                self.assertEqual(n, 2)

    def test_archive_rolls_back_all_outputs_if_checkpoint_write_fails(self):
        with closing(sqlite3.connect(":memory:")) as db:
            store = Archive(db, "atomic")
            bot = Engine(store)
            bot.accept(book(T))
            with db:
                db.execute(
                    """CREATE TRIGGER fail_checkpoint BEFORE INSERT ON settings WHEN NEW.key='broker'
                       BEGIN SELECT RAISE(ABORT,'simulated storage failure'); END"""
                )
            with self.assertRaises(sqlite3.IntegrityError):
                store.flush(bot.broker)
            for table in ("counts", "coverage", "tape", "journal"):
                self.assertEqual(db.execute(f"SELECT count(*) FROM {table}").fetchone(), (0,))

    def test_final_verdict_requires_quality_and_reconciles_late_costs(self):
        with closing(sqlite3.connect(":memory:")) as db:
            store = Archive(db, "stats")
            bot = Engine(store)
            zero = book(T)
            store.capture(zero)
            for i in range(200):
                row = {
                    "kind": "exit",
                    "symbol": "ETHUSDT",
                    "reason": "time_limit",
                    "trade_id": str(i),
                    "entry_ts": T + (i % 40) * 86400000,
                    "notional": 500,
                    "gross": 1,
                    "spread": 0.10,
                    "slippage": 0.20,
                    "fee": 0.20,
                    "funding": 0,
                    "net": 0.5,
                    "funding_pending": int(i == 0),
                }
                store.note(zero, row)
            store.flush(bot.broker)
            with db:
                db.execute("""WITH RECURSIVE mins(m) AS (VALUES(0) UNION ALL SELECT m+1 FROM mins
                              WHERE m<86399) INSERT OR REPLACE INTO coverage
                              SELECT m,s,7 FROM mins CROSS JOIN
                              (SELECT 'BTCUSDT' s UNION SELECT 'ETHUSDT' UNION SELECT 'SOLUSDT')""")
            self.assertIn("Недостаточно данных", make_report(db, T + WINDOW_MS)["verdict"])
            store.capture(zero)
            store.note(
                zero,
                {
                    "kind": "funding_adjustment",
                    "symbol": "ETHUSDT",
                    "reason": "settled_rate",
                    "trade_id": "0",
                    "funding_total": -0.1,
                    "net": 0.4,
                    "funding_pending": 0,
                },
            )
            store.flush(bot.broker)
            final = make_report(db, T + WINDOW_MS)
            self.assertIn("прошёл", final["verdict"])
            self.assertAlmostEqual(final["costs_usdt"]["net"], 99.9)
            self.assertAlmostEqual(final["mean_net_bps"], 9.99)
