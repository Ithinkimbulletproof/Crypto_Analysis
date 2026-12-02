"""Single writer driving the strategy and the in-process simulated broker."""

import json
import signal
import sqlite3
import time
from contextlib import closing

from .archive import SYMBOLS, WINDOW_MS, Archive, fingerprint, writer_lock
from .broker import Broker
from .feed import notice, now_ms, stream
from .strategy import Strategy


def stop_path(db_path):
    return db_path.with_suffix(db_path.suffix + ".STOP")


class Engine:
    def __init__(self, archive):
        self.archive = archive
        stored = archive.db.execute("SELECT value FROM settings WHERE key='broker'").fetchone()
        self.broker = Broker.restore(json.loads(stored[0])) if stored else Broker()
        self.strategy = Strategy()
        self.strategy_closed = False
        self.last_flush = time.monotonic()

    def accept(self, event, stop=False, entry_block_reason=None):
        archive = self.archive
        archive.capture(event)
        if event["kind"] in ("gap", "health"):
            archive.note(event, {"kind": event["kind"], "symbol": event["symbol"], **event["data"]})
        if archive.start and event["recv"] >= archive.start + WINDOW_MS:
            entry_block_reason = "research_window_closed"
        if entry_block_reason:
            idea, notes = None, []
            if not self.strategy_closed:
                _, notes = self.strategy.process({**event, "kind": "gap", "symbol": "*"})
                self.strategy_closed = True
        else:
            idea, notes = self.strategy.process(event)
        for row in notes:
            archive.note(event, row)
        rows = self.broker.process(
            event, signal=idea, stop=stop, entry_block_reason=entry_block_reason
        )
        for row in rows:
            archive.note(event, row)
        now = time.monotonic()
        if rows or notes or len(archive.events) >= 1024 or now - self.last_flush >= 1:
            archive.flush(self.broker)
            self.last_flush = now


def funding_since(broker):
    state = broker.dump()
    dates = [p["entry_ts"] for p in state["positions"].values()]
    dates.extend(int(k.rsplit("@", 1)[-1]) for k in state["obligations"])
    return min(dates, default=now_ms() - 60000)


def collect(path, seconds=None):
    """A bounded run or manual stop drains positions on subsequent executable quotes."""
    with writer_lock(path), closing(sqlite3.connect(path)) as db:
        archive = Archive(db, fingerprint())
        engine = Engine(archive)
        broker = engine.broker
        flag = stop_path(path)
        since = funding_since(broker)

        def fresh_books():
            return dict(db.execute("SELECT symbol,n-stale-future FROM counts WHERE kind='book'"))

        initial_count = fresh_books()
        end = time.monotonic() + seconds if seconds is not None else None
        reason = None
        drain_deadline = None
        next_flag_check = 0.0
        research_drain = None
        interrupted = False

        def interrupt(_sig, _frame):
            nonlocal interrupted
            interrupted = True

        def check(observed=None):
            nonlocal reason, drain_deadline, next_flag_check, research_drain
            now = time.monotonic()
            if not reason:
                if interrupted:
                    reason = "operator_interrupt"
                elif end is not None and now >= end:
                    reason = "run_duration_elapsed"
                elif now >= next_flag_check:
                    next_flag_check = now + 0.1
                    if flag.exists():
                        reason = "operator_stop_file"
                if reason:
                    drain_deadline = now + 15
                    event = notice("health", reason)
                    if observed is not None:
                        event["recv"] = event["ts"] = observed
                    engine.accept(event, stop=True)
                elif archive.start and now_ms() >= archive.start + WINDOW_MS:
                    # Keep normal exits for trades admitted before the cutoff.
                    # With no usable quote, leave the obligation in the checkpoint.
                    if research_drain is None:
                        research_drain = now + 15 * 60
                    if now >= research_drain or not (
                        broker.positions or broker.pending or broker.obligations
                    ):
                        reason = "research_window_closed"
                        drain_deadline = now
            if not reason:
                return False
            return now >= drain_deadline or not (
                broker.positions or broker.pending or broker.obligations
            )

        handlers = {sig: signal.signal(sig, interrupt) for sig in (signal.SIGINT, signal.SIGTERM)}
        clean = False
        try:
            engine.accept(notice("gap", "session_start"))
            with closing(stream(check, funding_since=since)) as events:
                for event in events:
                    # A frame may arrive after a blocking read crossed the deadline.
                    check(event["recv"])
                    cutoff = (
                        archive.start and max(event["recv"], now_ms()) >= archive.start + WINDOW_MS
                    )
                    engine.accept(
                        event,
                        stop=bool(reason),
                        entry_block_reason="research_window_closed" if cutoff else None,
                    )
            engine.accept(notice("gap", "session_end"), stop=True)
            archive.flush(broker)
            clean = True
        finally:
            for sig, handler in handlers.items():
                signal.signal(sig, handler)
            # On a processing/DB failure discard the incomplete transaction. The durable
            # checkpoint will receive a gap and re-warm on the next run.
            if not clean:
                db.rollback()
        nbooks = fresh_books()
        return {
            "stop": reason,
            "fresh_books_this_run": {
                s: nbooks.get(s, 0) - initial_count.get(s, 0) for s in SYMBOLS
            },
            "open_positions": list(broker.positions),
            "pending": list(broker.pending),
            "funding_pending": len(broker.dump()["obligations"]),
        }
