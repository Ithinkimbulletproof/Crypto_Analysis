"""Fetch only the fixed historical Bybit sample. No live or private endpoints."""

import argparse
import json
import math
import os
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta
from itertools import pairwise
from pathlib import Path

import pyarrow.parquet as pq
import requests

BASE = Path(__file__).resolve().parents[1] / "data" / "intraday_backfill" / "hft"
SYMBOLS = ("BTCUSDT", "ETHUSDT", "SOLUSDT")
ROOT = "https://api.cryptohftdata.com/download"
DATASETS = ("trades", "orderbook", "ticker", "mark_price")
FIRST = date(2026, 10, 2)
_pace = threading.Lock()
_next = 0.0
_local = threading.local()
_journal = threading.Lock()


def sample_hours():
    for i in range(60):
        yield (FIRST + timedelta(days=i)).isoformat(), f"{(7 * i + 3) % 24:02}"


def _wait_turn():
    global _next
    with _pace:
        time.sleep(max(0, _next - time.monotonic()))
        _next = time.monotonic() + 1.05  # Provider permits 60 anonymous file requests per minute.


def _note(info):
    with _journal, (BASE / "download.jsonl").open("a", encoding="utf-8") as out:
        out.write(json.dumps(info, separators=(",", ":")) + "\n")


def fetch(d, h, sym, kind):
    key = f"{d}/{h}/{sym}_{kind}.parquet"
    path = BASE / key
    path.parent.mkdir(parents=True, exist_ok=True)
    missing = path.with_suffix(".404")
    if path.is_file():
        return path
    if missing.exists():
        return None
    if not hasattr(_local, "http"):
        _local.http = requests.Session()
    temp = path.with_suffix(".part")
    failure = ""
    for attempt in range(6):
        _wait_turn()
        try:
            with _local.http.get(
                ROOT,
                params={"file": "bybit/" + key},
                stream=True,
                timeout=(12, 45),
            ) as resp:
                if resp.status_code == 404:
                    missing.write_text("HTTP 404\n", encoding="utf-8")
                    _note({"key": key, "status": 404})
                    return None
                if resp.status_code == 429:
                    retry_after = resp.headers.get("Retry-After", "60")
                    time.sleep(float(retry_after) if retry_after.isdigit() else 60)
                    failure = "rate limit"
                    continue
                resp.raise_for_status()
                with temp.open("wb") as out:
                    for block in resp.iter_content(262144):
                        out.write(block)
                size = temp.stat().st_size
                rows = pq.read_metadata(temp).num_rows
                os.replace(temp, path)
                _note({"key": key, "status": 200, "bytes": size, "rows": rows})
                return path
        except (requests.RequestException, OSError, ValueError) as error:
            failure = str(error)
            time.sleep(min(15, 2**attempt))
    _note({"key": key, "status": "failed", "error": failure})
    raise RuntimeError(f"{key}: {failure}")


def enough_liquidations(path):
    """Over-approximate any five-second same-side burst, without looking at returns."""
    if path is None:
        return False
    table = pq.read_table(path, columns=["received_time", "price", "quantity", "side"]).to_pydict()
    rows = sorted(zip(*table.values(), strict=True))
    # Use the full unsigned turnover as an upper bound to include every eligible candidate.
    window = deque()
    turnover = 0.0
    for timestamp, price, quantity, _side in rows:
        value = float(price) * float(quantity)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"Bad liquidation amount in {path}")
        while window and window[0][0] < timestamp - 5_000_000_000:
            turnover -= window.popleft()[1]
        window.append((timestamp, value))
        turnover += value
        if turnover >= 9999.999999:
            return True
    return False


def fetch_hour(d, h, sym):
    liq = fetch(d, h, sym, "liquidations")
    eligible = enough_liquidations(liq)
    found = {}
    if eligible:
        for kind in DATASETS:
            found[kind] = fetch(d, h, sym, kind) is not None
    return {
        "date": d,
        "hour": h,
        "symbol": sym,
        "liq_file": liq is not None,
        "potential_burst": eligible,
        "files": found,
    }


def ticker_control(row):
    d, h, sym = row["date"], row["hour"], row["symbol"]
    start = int(datetime.fromisoformat(f"{d}T{h}:00:00+00:00").timestamp() * 1000)
    entry = {"date": d, "hour": h, "symbol": sym}
    path = fetch(d, h, sym, "ticker")
    if path is None:
        return {**entry, "ticker_available": False}
    data = pq.read_table(path, columns=["received_time", "event_time"]).to_pydict()
    valid = sorted(
        recv // 1_000_000 - start
        for recv, exchange in zip(data["received_time"], data["event_time"], strict=True)
        if 0 <= recv // 1_000_000 - exchange <= 2000
        and start <= recv // 1_000_000 < start + 3_600_000
    )
    return {
        **entry,
        "ticker_available": True,
        "fresh_ticker_rows": len(valid),
        "minutes_with_fresh_tick": len({offset // 60000 for offset in valid}),
        "first_offset_ms": valid[0] if valid else None,
        "last_to_hour_end_ms": 3_600_000 - valid[-1] if valid else None,
        "max_internal_gap_ms": max((y - x for x, y in pairwise(valid)), default=None),
    }


def check_empty_hours():
    manifest = json.loads((BASE / "manifest.json").read_text())
    rows = [row for row in manifest["symbol_hours"] if not row["liq_file"]]
    with ThreadPoolExecutor(max_workers=4) as pool:
        report = list(pool.map(ticker_control, rows))
    (BASE / "empty_hour_controls.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Checked {len(report)} missing liquidation files against archived symbol tickers.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controls-only", action="store_true")
    if parser.parse_args().controls_only:
        check_empty_hours()
        return
    BASE.mkdir(parents=True, exist_ok=True)
    work = [(d, h, s) for d, h in sample_hours() for s in SYMBOLS]
    results = []
    errors = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        pending = {pool.submit(fetch_hour, *item): item for item in work}
        for future in as_completed(pending):
            try:
                row = future.result()
                results.append(row)
                _note({"hour_complete": row})
                if len(results) % 10 == 0 or len(results) == 1:
                    print(
                        f"Processed {len(results)}/{len(work)}; candidate symbol-hours "
                        f"{sum(r['potential_burst'] for r in results)}",
                        flush=True,
                    )
            except (OSError, RuntimeError, ValueError) as exc:
                errors.append({"hour": pending[future], "error": str(exc)})
                print(errors[-1], flush=True)
    manifest = {
        "symbol_hours": sorted(results, key=lambda r: (r["date"], r["symbol"])),
        "errors": errors,
    }
    (BASE / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if errors:
        raise SystemExit(1)
    check_empty_hours()


if __name__ == "__main__":
    main()
