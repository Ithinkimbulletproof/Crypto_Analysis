"""Download only finalized Binance USD-M historical records, preserving source files."""

import argparse
import gzip
import hashlib
import io
import json
import os
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from research.scripts.binance_archive import DOWNLOAD_URL, KLINE_COLUMNS, archive_key

BASE = Path(__file__).resolve().parents[1] / "data" / "intraday_history"
START = pd.Timestamp("2019-12-01", tz="UTC")
END = pd.Timestamp("2026-12-01", tz="UTC")
SYMBOLS = ("BTCUSDT", "ETHUSDT", "SOLUSDT")
COLS = ["open_ms", "open", "high", "low", "close", "quote_volume", "taker_buy_quote", "trades"]
DAY = 86_400_000
API = "https://fapi.binance.com"
_local = threading.local()


def ms(ts):
    return pd.Timestamp(ts).value // 1_000_000


def iso(t):
    return pd.Timestamp(t, unit="ms", tz="UTC").isoformat()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_bytes(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{os.getpid()}.{threading.get_ident()}.tmp")
    temp.write_bytes(data)
    temp.replace(path)


def save_json(path, value):
    write_bytes(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False).encode())


def http(url, **kwargs):
    if not hasattr(_local, "session"):
        _local.session = requests.Session()
    for attempt in range(5):
        try:
            res = _local.session.get(url, timeout=(12, 45), **kwargs)
            if res.status_code in (200, 404):
                return res
            if res.status_code not in (429, 500, 502, 503, 504) or attempt == 4:
                res.raise_for_status()
            time.sleep(int(res.headers.get("Retry-After", 2**attempt)))
        except (requests.ConnectionError, requests.Timeout):
            if attempt == 4:
                raise
            time.sleep(2**attempt)
    raise RuntimeError(f"Cannot fetch {url}")


def get_zip(symbol, dataset, interval, period, *, market="um"):
    key = archive_key(symbol, period, market=market, dataset=dataset, interval=interval)
    url = f"{DOWNLOAD_URL}/{key}"
    path = BASE / "raw" / key
    checksum = Path(str(path) + ".CHECKSUM")
    if not path.exists():
        response = http(url)
        if response.status_code == 404:
            return None, {"url": url, "status": 404}
        data = response.content
    else:
        data = path.read_bytes()
    if not checksum.exists():
        response = http(url + ".CHECKSUM")
        if response.status_code == 200:
            write_bytes(checksum, response.content)
    digest = sha(data)
    if checksum.exists() and checksum.read_text().split()[0].lower() != digest:
        raise ValueError(f"Official SHA256 mismatch: {url}")
    if not path.exists():
        write_bytes(path, data)
    return path, {
        "url": url,
        "sha256": digest,
        "bytes": len(data),
        "official_sha256": checksum.exists(),
    }


def get_large_zip(symbol, dataset, period):
    """Stream large exchange objects through a bounded buffer and verify the published checksum."""
    key = archive_key(symbol, period, market="um", dataset=dataset, interval="1m")
    url = f"{DOWNLOAD_URL}/{key}"
    path = BASE / "raw" / key
    checksum = Path(str(path) + ".CHECKSUM")
    if not checksum.exists():
        reply = http(url + ".CHECKSUM")
        reply.raise_for_status()
        write_bytes(checksum, reply.content)
    expected = checksum.read_text().split()[0].lower()
    if not path.exists():
        temp = path.with_name(path.name + f".{os.getpid()}.part")
        with http(url, stream=True) as response, temp.open("wb") as dst:
            response.raise_for_status()
            for block in response.iter_content(chunk_size=4 * 1024 * 1024):
                dst.write(block)
        if file_sha(temp) != expected:
            raise ValueError(f"Official checksum mismatch: {url}")
        temp.replace(path)
    elif file_sha(path) != expected:
        raise ValueError(f"Official checksum mismatch: {url}")
    return path, {
        "url": url,
        "sha256": expected,
        "bytes": path.stat().st_size,
        "official_sha256": True,
    }


def historical_json(route, params, *, base_url=API):
    url = requests.Request("GET", base_url + route, params=params).prepare().url
    path = BASE / "raw" / "rest" / (sha(url.encode()) + ".json.gz")
    if path.exists():
        raw = gzip.decompress(path.read_bytes())
    else:
        response = http(url)
        response.raise_for_status()
        raw = response.content
        json.loads(raw)
        write_bytes(path, gzip.compress(raw, mtime=0))
    return json.loads(raw), {"url": url, "sha256": sha(raw), "bytes": len(raw), "format": "json"}


def read_zip(path, columns):
    with zipfile.ZipFile(path) as zf:
        [member] = zf.namelist()
        with zf.open(member) as f:
            payload = f.read()
    has_header = not payload[:1].isdigit()
    return pd.read_csv(io.BytesIO(payload), header=0 if has_header else None, names=columns)


def read_bars(df):
    if df.empty:
        return pd.DataFrame(columns=COLS)
    df = df.rename(columns={"open_time": "open_ms", "taker_buy_quote_volume": "taker_buy_quote"})
    out = df[COLS].apply(pd.to_numeric)
    if (out[["open_ms", "trades"]] % 1 != 0).any().any():
        raise ValueError("Expected integral trade count and millisecond timestamp")
    out["open_ms"] = out.open_ms.astype("int64")
    out["trades"] = out.trades.astype("int64")
    return out


def valid_bar_rows(frame):
    prices = frame[["open", "high", "low", "close"]]
    return (
        np.isfinite(frame).all(axis=1)
        & (prices > 0).all(axis=1)
        & (frame.low <= prices[["open", "close"]].min(axis=1))
        & (frame.high >= prices[["open", "close"]].max(axis=1))
        & (frame.quote_volume >= 0)
        & (frame.taker_buy_quote >= 0)
        & (frame.taker_buy_quote <= frame.quote_volume + 1e-7)
        & (frame.trades >= 0)
        & ((frame.quote_volume == 0) == (frame.trades == 0))
    )


def ranges(values, step):
    values = np.asarray(values)
    if len(values) == 0:
        return []
    chunks = np.split(values, np.flatnonzero(np.diff(values) != step) + 1)
    return [(int(chunk[0]), int(chunk[-1]) + step) for chunk in chunks]


def month_bars(symbol, period, lower, upper, interval):
    step = int(interval[:-1]) * 60000
    path, info = get_zip(symbol, "klines", interval, period)
    records = [info]
    frame = read_bars(read_zip(path, KLINE_COLUMNS)) if path else pd.DataFrame(columns=COLS)
    expected = np.arange(lower, upper, step, dtype=np.int64)

    def observations(df):
        if df.empty:
            return df
        df = df.loc[(df.open_ms >= lower) & (df.open_ms < upper)]
        if df.open_ms.duplicated().any() or (df.open_ms % step != 0).any():
            raise ValueError(f"Duplicate or off-grid bars: {symbol} {period}")
        return df[valid_bar_rows(df)]

    frame = observations(frame)
    missing = np.setdiff1d(expected, frame.open_ms.to_numpy(dtype=np.int64))
    if missing.size:
        parts = [frame] if not frame.empty else []
        for day in np.unique(missing // DAY):
            daystr = iso(int(day) * DAY)[:10]
            daily, d_info = get_zip(symbol, "klines", interval, daystr)
            records.append(d_info)
            if daily is not None:
                daily_df = observations(read_bars(read_zip(daily, KLINE_COLUMNS)))
                parts.append(daily_df[daily_df.open_ms.isin(missing)])
        frame = pd.concat(parts, ignore_index=True) if parts else frame
        missing = np.setdiff1d(expected, frame.open_ms.to_numpy(dtype=np.int64))
    if missing.size:
        parts = [frame] if not frame.empty else []
        for left, right in ranges(missing, step):
            for a in range(left, right, 1000 * step):
                b = min(right, a + 1000 * step)
                params = {
                    "symbol": symbol,
                    "interval": interval,
                    "startTime": a,
                    "endTime": b - 1,
                    "limit": 1000,
                }
                rows, r_info = historical_json("/fapi/v1/klines", params)
                records.append(r_info)
                if rows:
                    data = observations(read_bars(pd.DataFrame(rows, columns=KLINE_COLUMNS)))
                    parts.append(data[data.open_ms.between(a, b - 1)])
        frame = pd.concat(parts, ignore_index=True) if parts else frame
    frame = frame.sort_values("open_ms", ignore_index=True)
    if frame.open_ms.duplicated().any():
        raise ValueError(f"Overlap on repair: {symbol} {period}")
    month_file = BASE / symbol / f"months_{interval}" / f"{period}.parquet"
    month_file.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(month_file, compression="zstd", index=False)
    missing = np.setdiff1d(expected, frame.open_ms.to_numpy(dtype=np.int64))
    return records, ranges(missing, step)


def funding(symbol, lower, upper):
    params = {"symbol": symbol, "startTime": lower, "endTime": upper - 1, "limit": 1000}
    records = []
    all_rows = []
    while params["startTime"] < upper:
        rows, evidence = historical_json("/fapi/v1/fundingRate", params)
        records.append(evidence)
        if not rows:
            break
        ts = [r["fundingTime"] for r in rows]
        if ts != sorted(set(ts)) or ts[0] < params["startTime"] or ts[-1] >= upper:
            raise ValueError("Funding history pagination failed")
        if any(r["symbol"] != symbol for r in rows):
            raise ValueError("Unexpected funding market")
        all_rows.extend(rows)
        params["startTime"] = ts[-1] + 1
        if len(rows) < 1000:
            break
    frame = pd.DataFrame(
        {
            "funding_ms": [r["fundingTime"] for r in all_rows],
            "rate": [float(r["fundingRate"]) for r in all_rows],
            "mark": [float(r["markPrice"]) if r.get("markPrice") else np.nan for r in all_rows],
        }
    )
    if frame.empty or not np.isfinite(frame.rate).all():
        raise ValueError(f"No valid funding history for {symbol}")
    # Actual settlement timestamps often vary from the schedule by a few ms.
    # Compare on the nearest hour solely for auditing; persist original timestamps.
    hours = np.rint(frame.funding_ms.to_numpy() / 3_600_000).astype(np.int64)
    intervals = np.diff(hours)
    frame.to_parquet(BASE / symbol / "funding.parquet", compression="zstd", index=False)
    stats = {
        "rows": len(frame),
        "first": iso(int(frame.funding_ms.iloc[0])),
        "last": iso(int(frame.funding_ms.iloc[-1])),
        "null_official_mark": int(frame.mark.isna().sum()),
        "interval_hours": {
            str(k): int(v) for k, v in zip(*np.unique(intervals, return_counts=True), strict=True)
        },
        "max_settlement_jitter_ms": int(
            np.max(np.abs(frame.funding_ms.to_numpy() - hours * 3_600_000))
        ),
        "gaps_over_8h": [
            [iso(int(frame.funding_ms.iloc[i])), iso(int(frame.funding_ms.iloc[i + 1]))]
            for i in np.flatnonzero(intervals > 8)
        ],
    }
    return frame, records, stats


def discover(symbol):
    meta, ref = historical_json("/fapi/v1/exchangeInfo", {})
    contract = next(r for r in meta["symbols"] if r["symbol"] == symbol)
    if (contract["contractType"], contract["quoteAsset"], contract["marginAsset"]) != (
        "PERPETUAL",
        "USDT",
        "USDT",
    ):
        raise ValueError("Expected linear USDT perpetual")
    onboard = contract["onboardDate"]
    # From before launch to catch placeholders or an inaccurate onboarding timestamp.
    # Query the first *trade*, not the first pre-launch zero-volume kline.
    refs = [ref]
    start = onboard - 30 * DAY
    for _ in range(40):
        params = {
            "symbol": symbol,
            "interval": "1m",
            "startTime": start,
            "endTime": onboard + 7 * DAY,
            "limit": 1000,
        }
        rows, source = historical_json("/fapi/v1/klines", params)
        refs.append(source)
        for row in rows:
            if int(row[8]) > 0:
                return onboard, int(row[0]), refs
        if not rows:
            break
        start = int(rows[-1][0]) + 60_000
    raise ValueError(f"Cannot identify first traded minute for {symbol}")


def run(interval, workers):
    step = int(interval[:-1]) * 60_000
    all_stats = {}
    months = pd.date_range(START, END, freq="MS", inclusive="left")
    for symbol in SYMBOLS:
        onboard, first_trade, refs = discover(symbol)
        lower = max(ms(START), first_trade // step * step)
        upper = ms(END)
        manifest = list(refs)
        missing = []
        out = BASE / symbol
        out.mkdir(parents=True, exist_ok=True)
        work = {}
        for m in months:
            after = m + pd.offsets.MonthBegin(1)
            left, right = max(lower, ms(m)), min(upper, ms(after))
            if left < right:
                work[m.strftime("%Y-%m")] = (left, right)
        print(symbol, "archive months", len(work), "from", iso(lower), flush=True)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            jobs = {pool.submit(month_bars, symbol, k, *v, interval): k for k, v in work.items()}
            for i, f in enumerate(as_completed(jobs), 1):
                sources, holes = f.result()
                manifest.extend(sources)
                missing.extend(holes)
                if i % 20 == 0:
                    print(symbol, f"{i}/{len(jobs)} months", flush=True)
        frame = pd.concat(
            [pd.read_parquet(out / f"months_{interval}" / f"{p}.parquet") for p in sorted(work)],
            ignore_index=True,
        )
        path = out / ("bars.parquet" if interval == "1m" else f"bars_{interval}.parquet")
        frame.to_parquet(path, index=False, compression="zstd")
        _, extra, fund_stats = funding(symbol, lower, upper)
        manifest.extend(extra)
        bars_hash = file_sha(path)
        all_stats[symbol] = {
            "official_onboard_utc": iso(onboard),
            "first_traded_minute_utc": iso(first_trade),
            "expected_from": iso(lower),
            "expected_until_exclusive": iso(upper),
            "bars": len(frame),
            "first_bar": iso(int(frame.open_ms.iloc[0])),
            "last_bar": iso(int(frame.open_ms.iloc[-1])),
            "expected_bars": (upper - lower) // step,
            "missing_bars": sum((b - a) // step for a, b in missing),
            "missing_ranges_utc": [[iso(a), iso(b)] for a, b in sorted(missing)],
            "zero_trade_bars": int((frame.trades == 0).sum()),
            "complete_grid": not missing,
            "parquet_sha256": bars_hash,
            "funding": fund_stats,
        }
        save_json(out / f"sources_{interval}.json", sorted(manifest, key=lambda r: r["url"]))
        save_json(BASE / f"coverage_{interval}.json", all_stats)
        print(symbol, "rows", len(frame), "holes", all_stats[symbol]["missing_bars"], flush=True)
    return all_stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interval", choices=["1m", "5m"], default="1m")
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    run(args.interval, args.workers)
