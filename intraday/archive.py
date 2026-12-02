"""SQLite event tape and paper ledger. A batch and its checkpoint commit together."""

import hashlib
import json
import os
import sqlite3
import zlib
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

SYMBOLS = ("BTCUSDT", "ETHUSDT", "SOLUSDT")
WINDOW_MS = 60 * 24 * 60 * 60 * 1000
CHANNELS = {"book": 1, "trade": 2, "ticker": 4}


def encode(value):
    return json.dumps(value, separators=(",", ":"), allow_nan=False, ensure_ascii=False)


def fingerprint():
    root = Path(__file__).parent
    digest = hashlib.sha256()
    for name in (
        "PROTOCOL.md",
        "strategy.py",
        "broker.py",
        "feed.py",
        "runtime.py",
        "archive.py",
        "report.py",
    ):
        digest.update((root / name).read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


@contextmanager
def writer_lock(path):
    """OS releases the lock on process death. Readers can open WAL at any time."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(path.suffix + ".lock").open("a+b") as handle:
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("Эту базу уже использует другой сборщик.") from exc
        yield


class Archive:
    def __init__(self, db, signature):
        self.db = db
        db.executescript("""
            PRAGMA journal_mode=WAL;
            PRAGMA synchronous=FULL;
            CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS tape (
                id INTEGER PRIMARY KEY, first_recv INTEGER, last_recv INTEGER, n INTEGER, body BLOB);
            CREATE TABLE IF NOT EXISTS journal (
                id INTEGER PRIMARY KEY, recv INTEGER, kind TEXT, symbol TEXT, reason TEXT, body TEXT);
            CREATE INDEX IF NOT EXISTS journal_kind ON journal(kind,id);
            CREATE TABLE IF NOT EXISTS coverage (
                minute INTEGER, symbol TEXT, mask INTEGER, PRIMARY KEY(minute,symbol)) WITHOUT ROWID;
            CREATE TABLE IF NOT EXISTS counts (
                symbol TEXT, kind TEXT, n INTEGER, stale INTEGER, future INTEGER,
                PRIMARY KEY(symbol,kind)) WITHOUT ROWID;
        """)
        existing = dict(db.execute("SELECT key,value FROM settings"))
        if existing.get("signature", signature) != signature:
            raise ValueError("Версия протокола или торгового кода отличается от версии архива.")
        with db:
            db.execute("INSERT OR IGNORE INTO settings VALUES ('signature',?)", (signature,))
        self.start = int(existing.get("start", 0))
        self.events = []
        self.journal = []
        self.coverage = {}
        self.counts = Counter()

    def capture(self, event):
        kind, symbol = event["kind"], event["symbol"]
        recv, ts = event["recv"], event["ts"]
        self.events.append((recv, encode(event)))
        self.counts[(symbol, kind, "n")] += 1
        if kind in (*CHANNELS, "liquidation"):
            lag = recv - ts
            if lag < 0 or lag > 2000:
                self.counts[(symbol, kind, "future" if lag < 0 else "stale")] += 1
            elif symbol in SYMBOLS:
                if not self.start and kind == "book":
                    self.start = recv
                if kind in CHANNELS and self.start and 0 <= recv - self.start < WINDOW_MS:
                    key = (int((recv - self.start) // 60000), symbol)
                    self.coverage[key] = self.coverage.get(key, 0) | CHANNELS[kind]

    def note(self, event, row):
        row = {"ts": event["ts"], "recv": event["recv"], **row}
        self.journal.append((event["recv"], row["kind"], row["symbol"], row["reason"], encode(row)))

    def flush(self, broker):
        if not self.events:
            return
        payload = zlib.compress(("\n".join(line for _, line in self.events)).encode(), 3)
        with self.db:
            self.db.execute(
                "INSERT INTO tape(first_recv,last_recv,n,body) VALUES(?,?,?,?)",
                (self.events[0][0], self.events[-1][0], len(self.events), payload),
            )
            self.db.executemany(
                "INSERT INTO journal(recv,kind,symbol,reason,body) VALUES (?,?,?,?,?)", self.journal
            )
            self.db.executemany(
                """INSERT INTO coverage VALUES (?,?,?) ON CONFLICT(minute,symbol)
                   DO UPDATE SET mask=coverage.mask | excluded.mask""",
                ((*key, mask) for key, mask in self.coverage.items()),
            )
            self.db.executemany(
                """INSERT INTO counts VALUES (?,?,?,?,?) ON CONFLICT(symbol,kind)
                   DO UPDATE SET n=n+excluded.n, stale=stale+excluded.stale,
                                 future=future+excluded.future""",
                (
                    (s, k, n, self.counts[s, k, "stale"], self.counts[s, k, "future"])
                    for (s, k, field), n in self.counts.items()
                    if field == "n"
                ),
            )
            self.db.executemany(
                "INSERT OR REPLACE INTO settings VALUES(?,?)",
                [("start", str(self.start)), ("broker", encode(broker.dump()))],
            )
        self.events.clear()
        self.journal.clear()
        self.coverage.clear()
        self.counts.clear()


def read_db(path):
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


def iter_tape(db):
    for (payload,) in db.execute("SELECT body FROM tape ORDER BY id"):
        for line in zlib.decompress(payload).splitlines():
            yield json.loads(line)
