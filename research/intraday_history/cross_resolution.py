"""Compare the entire seven-year minute history with separately published 15m candles."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from . import archive as ar

MIN = 60_000
BLOCK = 15 * MIN
OUT = ar.BASE / "cross_resolution"
PRICES = ["open", "high", "low", "close"]
FLOWS = ["quote_volume", "taker_buy_quote", "trades"]


def aggregate(frame):
    group = frame.open_ms // BLOCK * BLOCK
    real = frame[PRICES].where(frame.trades > 0, axis=0)
    prices = real.groupby(group, sort=False).agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}
    )
    flows = frame[FLOWS].groupby(group, sort=False).sum()
    return prices.join(flows)


def compare(minutes, reference):
    expected = aggregate(minutes)
    base = reference.set_index("open_ms")
    if not base.index.equals(expected.index):
        raise ValueError("Cross-resolution grid mismatch")
    mismatches = pd.DataFrame(index=base.index)
    for col in PRICES:
        # In an empty block there is no traded price to compare.
        mismatches[col] = (expected.trades.gt(0) | base.trades.gt(0)) & ~np.isclose(
            expected[col], base[col], rtol=0, atol=1e-8
        )
    for col in FLOWS:
        tolerance = 0 if col == "trades" else 0.02
        mismatches[col] = ~np.isclose(expected[col], base[col], rtol=0, atol=tolerance)
    discrepant = mismatches[mismatches.any(axis=1)]
    return discrepant.join(expected.add_prefix("minutes_")).join(base.add_prefix("native_"))


def download(symbol, start, end):
    months = pd.date_range(ar.START, ar.END, freq="MS", inclusive="left")
    jobs = [
        (m.strftime("%Y-%m"), max(start, ar.ms(m)), min(end, ar.ms(m + pd.offsets.MonthBegin(1))))
        for m in months
    ]
    jobs = [j for j in jobs if j[1] < j[2]]

    def read(job):
        month, left, right = job
        sources, holes = ar.month_bars(symbol, month, left, right, "15m")
        if holes:
            raise ValueError(f"Incomplete 15m {symbol}, {month}: {holes}")
        return sources

    with ThreadPoolExecutor(8) as pool:
        source_batches = list(pool.map(read, jobs))
    refs = [src for batch in source_batches for src in batch]
    ar.save_json(OUT / (symbol + "_sources.json"), refs)
    df = pd.concat(
        [
            pd.read_parquet(ar.BASE / symbol / "months_15m" / (month + ".parquet"))
            for month, _, _ in jobs
        ],
        ignore_index=True,
    )
    df.to_parquet(OUT / (symbol + "_15m.parquet"), index=False, compression="zstd")
    return df


def run(fetch=False, minute_filename="bars.parquet", label="original"):
    coverage = json.loads((ar.BASE / "coverage_1m.json").read_text(encoding="utf8"))
    OUT.mkdir(exist_ok=True)
    report = {}
    for symbol in ar.SYMBOLS:
        start, end = (
            int(pd.Timestamp(coverage[symbol][k]).timestamp()) * 1000
            for k in ["expected_from", "expected_until_exclusive"]
        )
        native = (
            download(symbol, start, end)
            if fetch
            else pd.read_parquet(OUT / (symbol + "_15m.parquet"))
        )
        minutes = pd.read_parquet(ar.BASE / symbol / minute_filename)
        for frame, step in [(native, BLOCK), (minutes, MIN)]:
            if not np.array_equal(frame.open_ms, np.arange(start, end, step)):
                raise ValueError(f"Grid or bounds mismatch {symbol} {step}")
        diff = compare(minutes, native)
        diff.to_parquet(OUT / f"{symbol}_{label}_discrepancies.parquet", compression="zstd")
        report[symbol] = {
            "blocks": len(native),
            "matching_blocks": len(native) - len(diff),
            "different_blocks": len(diff),
            "columns_with_discrepancies": {k: int(diff[k].sum()) for k in PRICES + FLOWS},
            "example_times": [ar.iso(t) for t in diff.index[:12]],
        }
        ar.save_json(OUT / f"{label}_summary.json", report)
        print(symbol, report[symbol], flush=True)


def disputed_sources():
    jobs = []
    for symbol in ar.SYMBOLS:
        diff = pd.read_parquet(OUT / f"{symbol}_original_discrepancies.parquet")
        dates = pd.to_datetime(diff.index, unit="ms", utc=True).strftime("%Y-%m-%d").unique()
        jobs.extend((symbol, day) for day in dates)
        if symbol in ("BTCUSDT", "ETHUSDT"):
            # December 2019 monthly klines are unavailable. Trade archives provide
            # an independent audit of both the REST fallback and the final daily ZIP.
            jobs.extend((symbol, f"2019-12-{day:02d}") for day in range(1, 32))
    jobs = sorted(set(jobs))

    def fetch(job):
        sym, day = job
        _, tape = ar.get_zip(sym, "trades", "1m", day)
        _, daily = ar.get_zip(sym, "klines", "1m", day)
        return {"symbol": sym, "day": day, "trades": tape, "daily": daily}

    with ThreadPoolExecutor(5) as pool:
        records = list(pool.map(fetch, jobs))
    ar.save_json(OUT / "disputed_day_sources.json", records)
    print(
        "Daily individual trade tapes:",
        len(records),
        "unavailable:",
        [r["day"] for r in records if r["trades"].get("status") == 404],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--get-disputed-days", action="store_true")
    parser.add_argument("--minute-filename", default="bars.parquet")
    parser.add_argument("--label", default="original")
    args = parser.parse_args()
    if (
        not args.minute_filename.endswith(".parquet")
        or any(x in args.minute_filename for x in ("/", "\\", ":"))
        or not args.label.isidentifier()
    ):
        parser.error("expected a local parquet filename and an identifier as label")
    if args.get_disputed_days:
        disputed_sources()
    else:
        run(args.download, args.minute_filename, args.label)
