"""Download the separate native 5m archive and cross-check its entire grid with UTC 1m bars."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from research.intraday_history import archive as ar

STEP = 300_000
FIELDS = ["open", "high", "low", "close", "trades", "quote_volume", "taker_buy_quote"]


def download(symbol, info):
    begin = ar.ms(pd.Timestamp(info["expected_from"])) // STEP * STEP
    finish = ar.ms(pd.Timestamp(info["expected_until_exclusive"]))
    months = pd.date_range(
        pd.Timestamp(begin, unit="ms", tz="UTC").normalize().replace(day=1),
        ar.END,
        freq="MS",
        inclusive="left",
    )

    def month(stamp):
        return ar.month_bars(
            symbol,
            stamp.strftime("%Y-%m"),
            max(begin, ar.ms(stamp)),
            min(finish, ar.ms(stamp + pd.offsets.MonthBegin(1))),
            "5m",
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        batches = list(pool.map(month, months))
    cache = ar.BASE / symbol
    parts = [pd.read_parquet(cache / "months_5m" / f"{stamp:%Y-%m}.parquet") for stamp in months]
    bars = pd.concat(parts, ignore_index=True)
    path = cache / "bars_5m.parquet"
    bars.to_parquet(path, index=False, compression="zstd")
    refs = [ref for rows, _ in batches for ref in rows]
    ar.save_json(cache / "sources_5m.json", refs)
    return {
        **{
            k: info[k]
            for k in ("official_onboard_utc", "first_traded_minute_utc", "expected_until_exclusive")
        },
        "expected_from": ar.iso(begin),
        "bars": len(bars),
        "expected_bars": (finish - begin) // STEP,
        "missing_bars": (finish - begin) // STEP - len(bars),
        "zero_trade_bars": int(bars.trades.eq(0).sum()),
        "complete_grid": bool(
            np.array_equal(bars.open_ms.to_numpy(), np.arange(begin, finish, STEP))
        ),
        "first_bar": ar.iso(bars.open_ms.iat[0]),
        "last_bar": ar.iso(bars.open_ms.iat[-1]),
        "parquet_sha256": ar.file_sha(path),
        "funding": info["funding"],
    }


def crosscheck(symbol, mode):
    cache = ar.BASE / symbol
    if mode == "validated":
        evidence = json.loads((ar.BASE / "validated_1m.json").read_text(encoding="utf8"))[symbol]
        if not evidence["admissible"]:
            raise ValueError(f"No verified minute archive for {symbol}: {evidence['reason']}")
        source = ar.BASE / evidence["parquet_path"]
        if ar.file_sha(source) != evidence["parquet_sha256"]:
            raise ValueError(f"Validated input hash mismatch: {symbol}")
    else:
        source = cache / "bars.parquet"
    raw = pd.read_parquet(source)
    five = pd.read_parquet(cache / "bars_5m.parquet").set_index("open_ms")
    t = raw.loc[raw.trades.gt(0)]
    group = t.groupby(t.open_ms // STEP * STEP)
    compare = group.agg(
        {
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "trades": "sum",
            "quote_volume": "sum",
            "taker_buy_quote": "sum",
        }
    ).reindex(five.index)
    activity = ["trades", "quote_volume", "taker_buy_quote"]
    compare[activity] = compare[activity].fillna(0)
    diff = compare[FIELDS].subtract(five[FIELDS]).abs()
    tol = pd.Series(
        {k: 0.01000001 if k in ("quote_volume", "taker_buy_quote") else 1e-8 for k in FIELDS}
    )
    bad = diff.gt(tol, axis="columns")
    target = bad.loc[bad.any(axis=1)]
    days = (
        pd.to_datetime(target.index, unit="ms", utc=True)
        .strftime("%Y-%m-%d")
        .value_counts()
        .sort_index()
    )
    zeros = five.index[five.trades.eq(0)].to_numpy()
    return {
        "minute_input": source.name,
        "minute_sha256": ar.file_sha(source),
        "five_sha256": ar.file_sha(cache / "bars_5m.parquet"),
        "bars_5m": len(five),
        "fields": {k: int(v) for k, v in bad.sum().items()},
        "mismatched_bars": len(target),
        "days": {k: int(v) for k, v in days.items()},
        "zero_5m_ranges": [[ar.iso(a), ar.iso(b)] for a, b in ar.ranges(zeros, STEP)],
    }


def run(fetch, mode):
    manifest = ar.BASE / "coverage_5m.json"
    if fetch:
        source = json.loads((ar.BASE / "coverage_1m.json").read_text(encoding="utf8"))
        data = {}
        for symbol in ar.SYMBOLS:
            data[symbol] = download(symbol, source[symbol])
            ar.save_json(manifest, data)
            print(
                symbol,
                data[symbol]["bars"],
                "complete native 5m:",
                data[symbol]["complete_grid"],
                flush=True,
            )
    stats = {}
    for symbol in ar.SYMBOLS:
        stats[symbol] = crosscheck(symbol, mode)
        print(
            symbol,
            "5m mismatches",
            stats[symbol]["mismatched_bars"],
            "of",
            stats[symbol]["bars_5m"],
            "affected dates",
            len(stats[symbol]["days"]),
            flush=True,
        )
    ar.save_json(ar.BASE / f"cross_1m_{mode}_5m.json", stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--minute-source", choices=("original", "validated"), default="original")
    args = parser.parse_args()
    run(args.fetch, args.minute_source)
