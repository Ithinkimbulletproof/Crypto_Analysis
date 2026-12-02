"""Complete Bybit linear 15m history from first real trade, with fail-closed quality gates."""

import gzip
import hashlib
import json
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from research.intraday_backfill.market import _bar_rows, _cached, _funding_rows, _get

BASE = Path(__file__).resolve().parents[1] / "data" / "intraday_history" / "bybit"
SYMBOLS = ("BTCUSDT", "ETHUSDT", "SOLUSDT")
DATE_START = "2019-12-01"
DATE_END = "2026-12-01"
STEP = 900_000
DAY = 86_400_000
HOUR = 3_600_000
PUBLIC = "https://public.bybit.com/trading"
PUBLIC_LAUNCHES = {
    "BTCUSDT": ("2020-03-25", "https://twitter.com/Bybit_Official/status/1242844522364710912"),
    "ETHUSDT": (
        "2020-10-21",
        "https://finance.yahoo.com/news/bybit-launches-usdt-perpetual-trading-120000395.html",
    ),
    "SOLUSDT": ("2021-06-29", "https://t.me/Bybit_API_Announcements/66"),
}
COLS = ["open_ms", "open", "high", "low", "close", "base_volume", "quote_volume"]
_http = threading.local()


def stamp(date):
    return int(pd.Timestamp(date, tz="UTC").timestamp() * 1000)


def daystr(ms):
    return datetime.fromtimestamp(ms / 1000, UTC).date().isoformat()


def iso(ms):
    return datetime.fromtimestamp(ms / 1000, UTC).isoformat()


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def public_request(url, method="GET"):
    if not hasattr(_http, "session"):
        _http.session = requests.Session()
    for i in range(5):
        try:
            response = _http.session.request(method, url, timeout=(10, 60))
            if response.status_code == 429 or response.status_code >= 500:
                raise requests.ConnectionError(f"HTTP {response.status_code}")
            response.raise_for_status()
            return response
        except (
            requests.ConnectionError,
            requests.Timeout,
            requests.exceptions.ChunkedEncodingError,
        ):
            if i == 4:
                raise
            time.sleep(2**i)
    raise AssertionError("retry loop exhausted")


def day_file(root, sym, day):
    path = root / "trade_archives" / f"{sym}{day}.csv.gz"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = public_request(f"{PUBLIC}/{sym}/{path.name}").content
        temp = path.with_suffix(".part")
        temp.write_bytes(raw)
        with gzip.open(temp, "rb") as f:
            while f.read(1 << 20):
                pass  # Verify the final length and CRC before publishing.
        temp.replace(path)
    return path


def estimate_tape_storage(sym, root, catalog, start, end, pool):
    """Estimate the total compressed tape from a fixed random sample per quarter."""
    strata = {}
    for day in catalog:
        if daystr(start) <= day < daystr(end):
            strata.setdefault((day[:4], (int(day[5:7]) - 1) // 3 + 1), []).append(day)
    selected = {
        q: random.Random(f"bybit-archive-v1-{sym}-{q}").sample(days, min(3, len(days)))
        for q, days in strata.items()
    }

    def measure(day):
        response = public_request(f"{PUBLIC}/{sym}/{sym}{day}.csv.gz", method="HEAD")
        size = int(response.headers["Content-Length"])
        if size <= 0:
            raise ValueError(f"Nonpositive archived object size for {sym} {day}")
        return day, size

    measured = _cached(
        root / "trade_size_sample.json.gz",
        lambda: dict(pool.map(measure, [day for days in selected.values() for day in days])),
    )
    estimate, total_variance = 0, 0
    annual = {}
    for q, days in selected.items():
        sample = np.array([measured[day] for day in days])
        n = len(sample)
        N = len(strata[q])
        total = N * sample.mean()
        estimate += total
        annual[q[0]] = annual.get(q[0], 0) + int(total)
        if n > 1:
            total_variance += N * N * (1 - n / N) * sample.var(ddof=1) / n
    local = sum(p.stat().st_size for p in (root / "trade_archives").glob("*.csv.gz"))
    return {
        "method": "3 uniformly sampled UTC days per calendar quarter, fixed seed. HEAD Content-Length of gzip. Weighted by actual days in each quarter.",
        "days_sampled": len(measured),
        "coverage_days": sum(map(len, strata.values())),
        "estimated_bytes": int(estimate),
        "estimated_sampling_se_bytes": int(np.sqrt(total_variance)),
        "already_cached_trade_bytes": local,
        "estimated_additional_bytes": max(0, int(estimate) - local),
        "estimated_bytes_by_year": annual,
        "max_daily_bytes_in_sample": max(measured.values()),
        "sampled_content_lengths_sha256": digest(root / "trade_size_sample.json.gz"),
    }


def trade_bars(path, sym, day, *, audit_first=False):
    """Aggregate real prices/sizes only, restoring execution ordering for descending dumps."""
    df = pd.read_csv(path, usecols=["timestamp", "symbol", "side", "price", "size", "trdMatchID"])
    if df.empty or not df.symbol.eq(sym).all() or not df.side.isin(["Buy", "Sell"]).all():
        raise ValueError(f"Unexpected records in {path}")
    if (
        not np.isfinite(df[["timestamp", "size", "price"]]).all().all()
        or (df[["size", "price"]] <= 0).any().any()
    ):
        raise ValueError(f"Bad price or size in {path}")
    # Some 2020 dumps repeat an execution verbatim. Coalesce only identical
    # trading fields. A reused ID with conflicting fields is an ambiguous trade.
    original_count = len(df)
    df = df.drop_duplicates()
    if df.trdMatchID.isna().any() or df.trdMatchID.duplicated().any():
        raise ValueError(f"Missing or conflicting execution id in {path}")
    if df.timestamp.is_monotonic_decreasing:
        df = df.iloc[::-1]
    elif not df.timestamp.is_monotonic_increasing:
        raise ValueError(f"Nonmonotonic trade tape in {path}")
    t = np.floor(df.timestamp.to_numpy() * 1000).astype(np.int64)
    if t[0] < stamp(day) or t[-1] >= stamp(day) + DAY:
        raise ValueError(f"Wrong UTC trading date in {path}")
    df = df.assign(open_ms=t // STEP * STEP, quote_volume=df.price * df["size"])
    bars = (
        df.groupby("open_ms", sort=True)
        .agg(
            open=("price", "first"),
            high=("price", "max"),
            low=("price", "min"),
            close=("price", "last"),
            base_volume=("size", "sum"),
            quote_volume=("quote_volume", "sum"),
        )
        .reset_index()
    )
    if audit_first:
        # Tied timestamps do not establish a strict sequence. Use the full
        # range of prints with the earliest timestamp to test for contradictions.
        first_time = df.groupby("open_ms").timestamp.transform("min")
        first = df[df.timestamp == first_time].groupby("open_ms").price.agg(["min", "max"])
        bars = bars.join(
            first.rename(columns={"min": "first_low", "max": "first_high"}), on="open_ms"
        )
    return bars, int(t[0]), original_count - len(df)


def compare_prints(native, tape):
    sample = (
        native.reset_index()
        .merge(tape, on="open_ms", suffixes=("_api", "_trades"))
        .sort_values("open_ms")
    )
    if sample.empty:
        raise ValueError("No matched bars to verify against trades")
    base_matches = np.isclose(
        sample.base_volume_api, sample.base_volume_trades, rtol=1e-8, atol=1e-8
    )
    # Conservative lower bound even if several differently priced trades at
    # the exact same exchange timestamp cannot be ordered.
    distance = np.maximum.reduce(
        [
            sample.first_low - sample.open_api,
            sample.open_api - sample.first_high,
            np.zeros(len(sample)),
        ]
    )
    quote_delta = (sample.quote_volume_api - sample.quote_volume_trades).abs()
    quote_diff = ~np.isclose(
        sample.quote_volume_api, sample.quote_volume_trades, rtol=1e-7, atol=0.01
    )
    safe = sample.loc[base_matches & (distance > 0)]
    example = None
    if len(safe):
        row = safe.iloc[0]
        example = {
            "utc": iso(int(row.open_ms)),
            "kline_open": row.open_api,
            "first_trade_price_low": row.first_low,
            "first_trade_price_high": row.first_high,
            "kline_turnover": row.quote_volume_api,
            "trade_turnover": row.quote_volume_trades,
        }
    return {
        "bars_with_trades": len(sample),
        "base_volume_matches": int(base_matches.sum()),
        "open_outside_first_print_range": int((distance > 0).sum()),
        "base_matches_and_open_outside_first_print_range": int(
            (base_matches & (distance > 0)).sum()
        ),
        "max_minimum_open_difference_usdt": float(distance.max()),
        "max_minimum_open_difference_bp": float((10000 * distance / sample.open_api).max()),
        "different_turnover": int(quote_diff.sum()),
        "different_turnover_with_matching_size": int((quote_diff & base_matches).sum()),
        "max_turnover_difference_usdt": float(quote_delta.max()),
        "native_empty_with_prints": int((sample.base_volume_api == 0).sum()),
        "example": example,
    }


def ranges(values, step):
    """Compact a set of missing grid timestamps to [first,last,count]."""
    values = np.array(sorted(values), dtype=np.int64)
    return [
        [iso(int(v[0])), iso(int(v[-1])), len(v)]
        for v in np.split(values, np.flatnonzero(np.diff(values) != step) + 1)
        if len(v)
    ]


def valid_bars(df):
    return (
        np.isfinite(df[COLS[1:]]).all(axis=1)
        & (df.low > 0)
        & (df.low <= df.open)
        & (df.low <= df.close)
        & (df.high >= df.open)
        & (df.high >= df.close)
        & (df.base_volume >= 0)
        & (df.quote_volume >= 0)
        & ((df.base_volume == 0) == (df.quote_volume == 0))
    )


def cached_page(root, sym, kind, left, right):
    path = root / "api" / kind / f"{left}-{right}.json.gz"
    if kind == "klines15":
        return _cached(path, lambda: _bar_rows(sym, "trade", 15, left, right))
    return _cached(path, lambda: _funding_rows(sym, left, right))


def load_api(root, sym, kind, start, end, span, pool):
    jobs = [(t, min(t + span, end)) for t in range(start, end, span)]

    def read(pair):
        a, b = pair
        rows = cached_page(root, sym, kind, a, b)
        for row in rows:
            t = int(row[0] if kind == "klines15" else row["fundingRateTimestamp"])
            if not a <= t < b or (kind == "funding" and row["symbol"] != sym):
                raise ValueError(f"Out-of-window row for {sym}, {kind}, {a}, {b}")
        return rows

    return [row for chunk in pool.map(read, jobs) for row in chunk]


def validate_funding(sym, rows, start, end):
    df = (
        pd.DataFrame(
            [(int(r["fundingRateTimestamp"]), float(r["fundingRate"])) for r in rows],
            columns=["funding_ms", "rate"],
        )
        .sort_values("funding_ms")
        .reset_index(drop=True)
    )
    df = df.loc[(df.funding_ms >= start) & (df.funding_ms < end)].copy()
    if df.funding_ms.duplicated().any() or not np.isfinite(df.rate).all():
        raise ValueError(f"Bad funding rows for {sym}")
    # The current 8h assumption is tested against every event, including endpoints.
    # Extra events cannot be explained away by testing only for missing settlements.
    schedule = np.arange((start // (8 * HOUR) + 1) * 8 * HOUR, end, 8 * HOUR, dtype=np.int64)
    actual = df.funding_ms.to_numpy(dtype=np.int64)
    missing = np.setdiff1d(schedule, actual)
    extra = np.setdiff1d(actual, schedule)
    gaps = np.diff(actual)
    observed_intervals = [
        {
            "from_utc": iso(actual[i[0]]),
            "through_utc": iso(actual[i[-1] + 1]),
            "period_hours": float(gaps[i[0]] / HOUR),
            "intervals": len(i),
        }
        for i in np.split(np.arange(len(gaps)), np.flatnonzero(np.diff(gaps) != 0) + 1)
        if len(i)
    ]
    return df, {
        "qualified": bool(len(actual) and not len(missing) and not len(extra)),
        "rows": len(df),
        "whole_hour_observed": bool(len(df) and (actual % HOUR == 0).all()),
        "first_utc": iso(actual[0]) if len(actual) else None,
        "last_utc": iso(actual[-1]) if len(actual) else None,
        "assessed_schedule_hours": 8,
        "all_8h_slots_present": not len(missing),
        "missing_8h_slots": ranges(missing, 8 * HOUR),
        "additional_to_8h_slots": len(extra),
        "observed_intervals": observed_intervals,
        "schedule_change_notice": "https://t.me/Bybit_Announcements/1714"
        if sym == "SOLUSDT"
        else None,
    }


def audit_symbol(sym, pool):
    root = BASE / sym
    raw_meta = _cached(
        root / "instrument.json.gz",
        lambda: _get("instruments-info", {"category": "linear", "symbol": sym}),
    )
    spec = raw_meta[0]
    if (
        len(raw_meta) != 1
        or spec["symbol"] != sym
        or spec["contractType"] != "LinearPerpetual"
        or spec["settleCoin"] != "USDT"
    ):
        raise ValueError(f"Unexpected instrument metadata for {sym}")
    catalog = _cached(
        root / "trade_dates.json.gz",
        lambda: sorted(
            set(
                re.findall(
                    sym + r"(\d{4}-\d{2}-\d{2})\.csv\.gz", public_request(f"{PUBLIC}/{sym}/").text
                )
            )
        ),
    )
    first_day = catalog[0]
    first_path = day_file(root, sym, first_day)
    launch_day, launch_source = PUBLIC_LAUNCHES[sym]
    if first_day != launch_day:
        raise ValueError(
            f"Trade catalog and published launch disagree for {sym}: {first_day} vs {launch_day}"
        )
    _, first_trade, _ = trade_bars(first_path, sym, first_day)
    start, end = max(stamp(DATE_START), first_trade // STEP * STEP), stamp(DATE_END)
    launch = int(spec["launchTime"])
    query_start = min(stamp(first_day), launch // DAY * DAY)
    rows = load_api(root, sym, "klines15", query_start, end, 1000 * STEP, pool)
    native = pd.DataFrame(rows, columns=COLS).astype(
        {k: ("int64" if k == "open_ms" else "float64") for k in COLS}
    )
    if (native.open_ms % STEP != 0).any() or native.open_ms.duplicated().any():
        raise ValueError(f"Duplicate or off-grid 15m bars for {sym}")
    first_native = int(native.open_ms.min())
    real_native = native.loc[native.base_volume > 0, "open_ms"]
    first_native_trade = int(real_native.min()) if len(real_native) else None
    if first_native_trade is not None:
        start = max(stamp(DATE_START), min(start, first_native_trade))
    if sym != "BTCUSDT" or first_day != "2020-03-25":
        start = min(start, max(stamp(DATE_START), launch // STEP * STEP))
    # Bybit announced public trading for its first USDT perpetual on March 25.
    # The metadata clock precedes public launch. Require agreement of both
    # independent public trade sources for the exception.
    elif daystr(first_native_trade) != first_day:
        raise ValueError("BTC public launch evidence disagrees")
    native = native[(native.open_ms >= start) & (native.open_ms < end)]
    bad = ~valid_bars(native)
    invalid = int(bad.sum())
    native = native.loc[~bad].set_index("open_ms")
    expected = np.arange(start, end, STEP, dtype=np.int64)
    missing = np.setdiff1d(expected, native.index)
    gaps_by_day = sorted({daystr(t) for t in missing})

    def repair(day):
        if day not in catalog:
            return day, pd.DataFrame(columns=COLS), 0, "No file in official trade catalog"
        path = day_file(root, sym, day)
        try:
            fixed, _, dedup_count = trade_bars(path, sym, day)
            return day, fixed[fixed.open_ms.isin(missing)], dedup_count, None
        except ValueError as error:
            return day, pd.DataFrame(columns=COLS), 0, str(error).replace(str(root), sym)

    repairs = list(pool.map(repair, gaps_by_day))
    repair_rows = [bars for _, bars, _, _ in repairs if len(bars)]
    tape = pd.concat(repair_rows, ignore_index=True) if repair_rows else pd.DataFrame(columns=COLS)
    frames = [native.reset_index().assign(source="v5_kline")]
    if len(tape):
        frames.append(tape.assign(source="official_trades"))
    bars = pd.concat(frames, ignore_index=True).sort_values("open_ms").reset_index(drop=True)
    left = np.setdiff1d(expected, bars.open_ms)
    if bars.open_ms.duplicated().any() or not valid_bars(bars).all():
        raise ValueError("Invalid merged tape")
    bars.to_parquet(root / "bars15.parquet", index=False, compression="zstd")
    funding_rows = load_api(root, sym, "funding", query_start, end, 60 * DAY, pool)
    funding, funding_stats = validate_funding(sym, funding_rows, first_trade, end)
    funding.to_parquet(root / "funding.parquet", index=False, compression="zstd")
    bars["year"] = pd.to_datetime(bars.open_ms, unit="ms", utc=True).dt.year
    # Fixed selection rule: first/last exchange candle dates plus every date
    # containing a native zero-volume candle. This diagnoses semantics rather
    # than extrapolating a sample mismatch rate to unseen dates.
    sample_days = sorted(
        {daystr(first_native), daystr(end - 1)}
        | {daystr(t) for t in native.index[native.base_volume == 0]}
    )
    comparisons = {}
    for day in sample_days:
        tape_sample, _, _ = trade_bars(day_file(root, sym, day), sym, day, audit_first=True)
        comparisons[day] = compare_prints(native, tape_sample)
    input_paths = sorted(
        [
            *root.glob("api/*/*.json.gz"),
            *root.glob("trade_archives/*.csv.gz"),
            root / "instrument.json.gz",
            root / "trade_dates.json.gz",
        ]
    )
    inputs = {str(p.relative_to(root).as_posix()): digest(p) for p in input_paths}
    (root / "source_sha256.json").write_text(json.dumps(inputs, indent=2) + "\n", encoding="utf8")
    expected_days = {daystr(t) for t in range(start // DAY * DAY, end, DAY)}
    tape_storage = estimate_tape_storage(sym, root, catalog, start, end, pool)
    manifest = {
        "symbol": sym,
        "listing_utc_api": iso(launch),
        "public_launch_date": launch_day,
        "public_launch_source": launch_source,
        "first_trade_archive_file": first_day,
        "trade_catalog_expected_days": len(expected_days),
        "compressed_tape_size_estimate": tape_storage,
        "trade_catalog_missing_utc_dates": sorted(expected_days.difference(catalog)),
        "downloaded_trade_days": sum(path.suffixes == [".csv", ".gz"] for path in input_paths),
        "first_recorded_trade_utc": iso(first_trade),
        "first_v5_15m_utc": iso(first_native),
        "first_positive_v5_15m_utc": iso(first_native_trade),
        "expected_start_ms": int(start),
        "expected_end_exclusive_ms": int(end),
        "step_ms": STEP,
        "qualified": not len(left),
        "eligible_first_print_turnover": False,
        "execution_gate_reason": "V5 candle open and turnover do not establish first print or trade-by-trade notional. See comparisons on actual trade tapes.",
        "native_vs_public_prints": comparisons,
        "source_coverage": {
            source: ranges(group.open_ms, STEP) for source, group in bars.groupby("source")
        },
        "expected_bars": len(expected),
        "bars": len(bars),
        "invalid_native": invalid,
        "native_bars": len(native),
        "native_zero_vol_bars": int((native.base_volume == 0).sum()),
        "native_zero_vol_utc": ranges(native.index[native.base_volume == 0], STEP),
        "trade_reconstructed_bars": len(tape),
        "identical_trade_rows_deduplicated": sum(n for _, _, n, _ in repairs),
        "unusable_trade_files": {day: error for day, _, _, error in repairs if error},
        "unresolved_count": len(left),
        "unresolved_utc": ranges(left, STEP),
        "bars_per_year": {str(k): int(v) for k, v in bars.year.value_counts().sort_index().items()},
        "funding": funding_stats,
        "bars_sha256": digest(root / "bars15.parquet"),
        "funding_sha256": digest(root / "funding.parquet"),
        "source_manifest_sha256": digest(root / "source_sha256.json"),
        "source_files": len(inputs),
        "source_bytes": sum(p.stat().st_size for p in input_paths),
    }
    (root / "quality.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf8")
    print(
        sym,
        {
            k: manifest[k]
            for k in ("qualified", "expected_bars", "trade_reconstructed_bars", "unresolved_count")
        },
        flush=True,
    )
    return manifest


def main():
    with ThreadPoolExecutor(6) as pool:
        markets = {s: audit_symbol(s, pool) for s in SYMBOLS}
    output = {
        "venue": "Bybit USDT linear perpetual",
        "as_of_utc": "2026-12-01T00:00:00Z",
        "ohlcv_source": "https://api.bybit.com/v5/market/kline",
        "funding_source": "https://api.bybit.com/v5/market/funding/history",
        "instrument_source": "https://api.bybit.com/v5/market/instruments-info",
        "trade_source": PUBLIC + "/{symbol}/{symbol}{date}.csv.gz",
        "btc_public_launch_source": "https://twitter.com/Bybit_Official/status/1242844522364710912",
        "symbols": markets,
    }
    (BASE / "manifest.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf8")
    # Only a compact manifest goes in version control. Compressed source
    # pages, individual checksums and parquet files stay in the data cache.
    Path(__file__).with_name("bybit_quality.json").write_text(
        json.dumps(output, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
