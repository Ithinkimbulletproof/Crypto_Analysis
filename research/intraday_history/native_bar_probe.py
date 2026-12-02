"""Cross-check native 5m candle sources on days with identified false 1m gaps."""

import argparse
import json

import numpy as np
import pandas as pd

from research.intraday_history import archive as ar
from research.intraday_history.archive_quality import group_trades


def compare(native, tape, lower, step):
    fields = ["open", "high", "low", "close", "trades", "quote_volume", "taker_buy_quote"]
    base = native[native.open_ms.between(lower, lower + ar.DAY - 1)].set_index("open_ms")
    expected = np.arange(lower, lower + ar.DAY, step)
    full = np.array_equal(base.index, expected)
    traded = base.loc[base.trades.ne(0), fields]
    diff = tape[fields].subtract(traded)
    tol = pd.Series({k: 0.01 if k in ("quote_volume", "taker_buy_quote") else 0.0 for k in fields})
    bad = diff.isna() | diff.abs().gt(tol, axis="columns")
    return {
        "grid_complete": full,
        "active_on_tape": len(tape),
        "active_in_native": len(traded),
        "mismatches": {k: int(v) for k, v in bad.sum().items()},
        "first_mismatch_utc": ar.iso(bad.index[bad.any(axis=1)][0]) if bad.any().any() else None,
        "passed": bool(full and not bad.any().any()),
    }


def run(sym, day):
    t = ar.ms(pd.Timestamp(day, tz="UTC"))
    path, source = ar.get_zip(sym, "trades", "", day)
    if not path or not source["official_sha256"]:
        raise RuntimeError("Unavailable checksummed individual-trade tape")
    minute = group_trades(path)
    checked = {"symbol": sym, "day": day, "tape": source, "native": {}}
    for mins in (5,):
        interval = f"{mins}m"
        step = mins * 60_000
        tape = minute.groupby(minute.index // step * step).agg(
            {
                "open": "first",
                "high": "max",
                "low": "min",
                "close": "last",
                "trades": "sum",
                "quote_volume": "sum",
                "taker_buy_quote": "sum",
            }
        )
        records = {}
        for freq, period in (("monthly", day[:7]), ("daily", day)):
            path, item = ar.get_zip(sym, "klines", interval, period)
            if path:
                bars = ar.read_bars(ar.read_zip(path, ar.KLINE_COLUMNS))
                item = {**item, **compare(bars, tape, t, step)}
            records[freq] = item
        rows, evidence = ar.historical_json(
            "/fapi/v1/klines",
            {
                "symbol": sym,
                "interval": interval,
                "startTime": t,
                "endTime": t + ar.DAY - 1,
                "limit": 1000,
            },
        )
        bars = ar.read_bars(pd.DataFrame(rows, columns=ar.KLINE_COLUMNS))
        records["rest"] = {**evidence, **compare(bars, tape, t, step)}
        checked["native"][interval] = records
    ar.save_json(ar.BASE / "native_probe" / f"{sym}-{day}.json", checked)
    print(
        json.dumps(
            {
                k: {freq: rec.get("mismatches", rec.get("status")) for freq, rec in rows.items()}
                for k, rows in checked["native"].items()
            }
        )
    )
    return checked


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbol", choices=ar.SYMBOLS, default="BTCUSDT")
    parser.add_argument("--date", default="2023-11-10")
    args = parser.parse_args()
    run(args.symbol, args.date)
