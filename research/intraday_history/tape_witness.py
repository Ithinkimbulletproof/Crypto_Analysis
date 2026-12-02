"""Verify gaps in execution IDs without assigning invented executions to those IDs."""

import json
import zipfile

import numpy as np
import pandas as pd

from research.intraday_history import archive as ar

MIN = 60_000
RAW = ["id", "price", "qty", "quote", "time", "maker"]
AGG = ["id", "price", "qty", "first", "last", "time", "maker"]


def records(path, fields, minutes):
    selected = []
    with zipfile.ZipFile(path) as z:
        [name] = z.namelist()
        with z.open(name) as f:
            header = None if f.read(1).isdigit() else 0
        with z.open(name) as f:
            for chunk in pd.read_csv(f, header=header, names=fields, chunksize=250000):
                portion = chunk.loc[(chunk.time // MIN).isin(minutes)]
                if not portion.empty:
                    selected.append(portion)
    return pd.concat(selected, ignore_index=True) if selected else pd.DataFrame(columns=fields)


def month_trade_day(symbol, period):
    """Extract only the UTC date from a checksum-verified monthly single-member CSV."""
    month, source = ar.get_large_zip(symbol, "trades", period[:7])
    result = ar.BASE / symbol / "monthly_trade_days" / (period + ".zip")
    result.parent.mkdir(exist_ok=True, parents=True)
    evidence = result.with_suffix(".json")
    if result.exists() and evidence.exists():
        prior = json.loads(evidence.read_text())
        if prior["sha256"] == source["sha256"] and prior["extracted_sha256"] == ar.file_sha(result):
            return result, prior
    temp = result.with_suffix(".part")
    lower = ar.ms(pd.Timestamp(period, tz="UTC"))
    upper = lower + ar.DAY

    def tick(line):
        return int(line.split(b",", 5)[4])

    with (
        zipfile.ZipFile(month) as monthly,
        zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as out,
    ):
        [name] = monthly.namelist()
        with monthly.open(name) as raw, out.open("trades.csv", "w") as dst:
            first = raw.readline()
            if first[:1].isdigit() and lower <= tick(first) < upper:
                dst.write(first)
            while block := raw.read(4 * 1024 * 1024):
                if not block.endswith(b"\n"):
                    block += raw.readline()
                first_tick = tick(block.split(b"\n", 1)[0])
                last_tick = tick(block.rstrip(b"\r\n").rsplit(b"\n", 1)[-1])
                if first_tick >= upper:
                    break
                if last_tick < lower:
                    continue
                if first_tick >= lower and last_tick < upper:
                    dst.write(block)
                else:
                    dst.write(
                        b"".join(
                            line
                            for line in block.splitlines(keepends=True)
                            if lower <= tick(line) < upper
                        )
                    )
    temp.replace(result)
    source = {**source, "extracted_utc_day": period, "extracted_sha256": ar.file_sha(result)}
    ar.save_json(evidence, source)
    return result, source


def justify_gaps(raw, agg, gaps):
    """A skipped ID lies inside an exactly balanced aggregate or between adjacent aggregate IDs."""
    if (
        not raw.id.is_monotonic_increasing
        or not raw.id.is_unique
        or not agg.id.is_monotonic_increasing
        or not agg.id.is_unique
    ):
        return {}, list(gaps)
    if len(agg) > 1 and np.any(agg["last"].to_numpy()[:-1] >= agg["first"].to_numpy()[1:]):
        return {}, list(gaps)
    group_ends = agg["last"].to_numpy()
    traded = raw.id.to_numpy()
    balanced = {}

    def group_matches(i):
        if i not in balanced:
            a = agg.iloc[i]
            lo, hi = traded.searchsorted([a["first"], a["last"] + 1])
            rows = raw.iloc[lo:hi]
            # Native contract quantity precision is at most 8 decimals. Integer
            # base-asset units make equality exact even during very large sweeps.
            qty = np.rint(rows.qty.to_numpy() * 100_000_000).astype("int64").sum()
            balanced[i] = (
                len(rows) > 0
                and rows.id.iloc[0] == a["first"]
                and rows.id.iloc[-1] == a["last"]
                and np.all(rows.price == a.price)
                and np.all(rows.maker == a.maker)
                and qty == round(a.qty * 100_000_000)
            )
        return balanced[i]

    accepted = {}
    rejected = []
    for gap in gaps:
        left, right, _, _ = gap
        i, j = group_ends.searchsorted([left, right])
        if (
            j >= len(agg)
            or i >= len(agg)
            or agg.iloc[i]["first"] > left
            or agg.iloc[j]["first"] > right
        ):
            rejected.append(gap)
            continue
        if i == j and group_matches(i):
            accepted[(left, right)] = "exact_constituent_quantity"
        elif (
            j == i + 1
            and agg.id.iloc[j] == agg.id.iloc[i] + 1
            and group_ends[i] == left
            and agg.iloc[j]["first"] == right
            and group_matches(i)
            and group_matches(j)
        ):
            accepted[(left, right)] = "adjacent_balanced_aggregate_ids"
        else:
            rejected.append(gap)
    return accepted, rejected


def certify(symbol, period, rawfile, gaps):
    if not gaps:
        return {"confirmed": {}, "unresolved": []}, None
    aggfile, ref = ar.get_zip(symbol, "aggTrades", "1m", period)
    if aggfile is None or not ref["official_sha256"]:
        return {"confirmed": {}, "unresolved": gaps}, ref
    minutes = {tick // MIN + delta for gap in gaps for tick in gap[2:] for delta in [-1, 0, 1]}
    raw = records(rawfile, RAW, minutes)
    agg = records(aggfile, AGG, minutes)
    accepted, rejected = justify_gaps(raw, agg, gaps)
    return {
        "confirmed": {f"{left}-{right}": kind for (left, right), kind in accepted.items()},
        "unresolved": rejected,
    }, ref
