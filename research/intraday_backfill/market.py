"""Historical, public Bybit linear data. All intervals are UTC epoch ms and [start, end)."""

import argparse
import gzip
import hashlib
import http.client
import json
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlencode

SYMBOLS = ("BTCUSDT", "ETHUSDT", "SOLUSDT")
ENDPOINTS = {"trade": "kline", "mark": "mark-price-kline", "premium": "premium-index-price-kline"}
CACHE = Path(__file__).resolve().parents[1] / "data" / "bybit_intraday_v5"
MINUTE = 60_000
DAY = MINUTE * 1440
_client = threading.local()


@dataclass(frozen=True, slots=True)
class Bar:
    open: float
    high: float
    low: float
    close: float


def _bounds(symbol, start, end):
    today = (time.time_ns() // 1_000_000 // DAY) * DAY
    if symbol not in SYMBOLS or not 0 <= start < end <= today:
        raise ValueError("Expected a supported linear symbol and a completed historical UTC range")
    return today


def _get(path, params):
    """Keep a public, unsigned TLS connection per worker and back off on transient failures."""
    route = "/v5/market/" + path + "?" + urlencode(params)
    for attempt in range(5):
        if not getattr(_client, "conn", None):
            _client.conn = http.client.HTTPSConnection("api.bybit.com", timeout=25)
        try:
            _client.conn.request("GET", route, headers={"Accept-Encoding": "gzip"})
            resp = _client.conn.getresponse()
            raw = resp.read()
            if resp.status == 429 or resp.status >= 500:
                raise ConnectionError(f"HTTP {resp.status}")
            if resp.status != 200:
                raise ValueError(f"Bybit returned HTTP {resp.status} for {route}")
            payload = json.loads(
                gzip.decompress(raw) if resp.getheader("Content-Encoding") == "gzip" else raw
            )
            if payload["retCode"] in (10000, 10006, 10016):
                raise ConnectionError(payload["retMsg"])
            if payload["retCode"] != 0:
                raise ValueError(
                    f"Bybit error {payload['retCode']} for {route}: {payload['retMsg']}"
                )
            result = payload["result"]
            if (
                result["category"] != "linear"
                or result.get("symbol", params["symbol"]) != params["symbol"]
            ):
                raise ValueError(f"Unexpected instrument for {route}")
            return result["list"]
        except (http.client.HTTPException, OSError):
            _client.conn.close()
            _client.conn = None
            if attempt == 4:
                raise
            time.sleep(min(2**attempt, 8))
    raise AssertionError("retry loop exhausted")


def _cached(path, producer):
    try:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        pass
    rows = producer()
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(
                gzip.compress(
                    json.dumps(rows, separators=(",", ":")).encode(), compresslevel=4, mtime=0
                )
            )
        except BaseException:
            f.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return rows


def _pages(symbol, start, end, length):
    today = _bounds(symbol, start, end)
    for a in range(start // length * length, end, length):
        yield a, min(today, a + length)


def _bar_rows(symbol, kind, interval, left, right):
    return _get(
        ENDPOINTS[kind],
        {
            "category": "linear",
            "symbol": symbol,
            "interval": interval,
            "start": left,
            "end": right - 1,
            "limit": 1000,
        },
    )


def bars(symbol, start_ms, end_ms, kind="trade", interval=1):
    """Return bars keyed by bar *open* time. Missing minutes stay missing."""
    if kind not in ENDPOINTS or interval not in (1, 3, 5, 15, 30, 60):
        raise ValueError("Unsupported historical bar")
    step = interval * MINUTE
    result = {}
    for left, right in _pages(symbol, start_ms, end_ms, 1000 * step):
        path = CACHE / symbol / f"{kind}-{interval}" / f"{left}-{right}.json.gz"
        rows = _cached(path, lambda a=left, b=right: _bar_rows(symbol, kind, interval, a, b))
        for row in rows:
            timestamp = int(row[0])
            if not left <= timestamp < right or timestamp % step:
                raise ValueError(f"Off-grid historical bar {timestamp} in {path}")
            if start_ms <= timestamp < end_ms:
                values = tuple(map(float, row[1:5]))
                op, high, low, close = values
                if (
                    timestamp in result
                    or not all(map(math.isfinite, values))
                    or not low <= close <= high
                    # The observed Bybit premium open can carry over the prior
                    # close outside this interval's range. Keep the published
                    # values. The experiment uses only the completed close.
                    or (kind != "premium" and (low <= 0 or not low <= op <= high))
                ):
                    raise ValueError(f"Invalid historical bar {timestamp} in {path}")
                result[timestamp] = Bar(*values)
    return result


def _funding_rows(symbol, left, right):
    end = right - 1
    out = []
    while end >= left:
        rows = _get(
            "funding/history",
            {
                "category": "linear",
                "symbol": symbol,
                "startTime": left,
                "endTime": end,
                "limit": 200,
            },
        )
        out.extend(rows)
        if len(rows) < 200:
            break
        earliest = min(int(row["fundingRateTimestamp"]) for row in rows)
        if earliest > end:
            raise ValueError("Funding history cursor failed to advance")
        end = earliest - 1
    return out


def funding_history(symbol, start_ms, end_ms):
    """Realized rates keyed by settlement time. The API gives no first-publication timestamp."""
    result = {}
    for left, right in _pages(symbol, start_ms, end_ms, 7 * DAY):
        path = CACHE / symbol / "funding" / f"{left}-{right}.json.gz"
        rows = _cached(path, lambda a=left, b=right: _funding_rows(symbol, a, b))
        for row in rows:
            timestamp, rate = int(row["fundingRateTimestamp"]), float(row["fundingRate"])
            if row["symbol"] != symbol or not left <= timestamp < right or not math.isfinite(rate):
                raise ValueError(f"Invalid settled funding in {path}")
            if start_ms <= timestamp < end_ms:
                if timestamp in result:
                    raise ValueError(f"Duplicate funding at {timestamp}")
                result[timestamp] = rate
    return result


def cache_digest():
    """Digest of canonical cached page names and their uncompressed records."""
    digest = hashlib.sha256()
    for path in sorted(CACHE.rglob("*.json.gz")):
        digest.update(path.relative_to(CACHE).as_posix().encode() + b"\0")
        digest.update(gzip.decompress(path.read_bytes()))
    return digest.hexdigest()


def _ms(value):
    d = date.fromisoformat(value)
    return int(datetime(d.year, d.month, d.day, tzinfo=UTC).timestamp()) * 1000


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("start", type=_ms)
    parser.add_argument("end", type=_ms)
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=6) as pool:
        tasks = {}
        for symbol in SYMBOLS:
            for kind, interval in (("trade", 1), ("premium", 5)):
                tasks[symbol, kind] = pool.submit(
                    bars, symbol, args.start, args.end, kind, interval
                )
            tasks[symbol, "funding"] = pool.submit(funding_history, symbol, args.start, args.end)
        for key, future in tasks.items():
            print(*key, "rows", len(future.result()), flush=True)
    print("cache SHA-256", cache_digest())
