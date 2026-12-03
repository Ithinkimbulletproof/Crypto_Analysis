"""Fetch and verify seven complete years of Binance BTCUSDT spot minute bars."""

import argparse
import json
import os
import zipfile
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlsplit

import numpy as np
import pandas as pd

from research.intraday_history import archive as ar
from research.intraday_history.cross_resolution import BLOCK, compare
from research.intraday_history.daily_reference import differences
from research.scripts.binance_archive import KLINE_COLUMNS

SYMBOL = "BTCUSDT"
ROOT = ar.BASE / "spot" / SYMBOL
MIN = 60_000
SPOT_API = "https://data-api.binance.vision"
FIELDS = [
    "open",
    "high",
    "low",
    "close",
    "volume",
    "quote_volume",
    "trades",
    "taker_buy_base_volume",
    "taker_buy_quote_volume",
]
TRADE_COLUMNS = ["trade_id", "price", "qty", "quote_qty", "time", "buyer_maker", "best_match"]
SAMPLE_DAYS = {"2019-12-01", "2023-03-24", "2025-01-01", "2026-11-30"}
PRICES = ["open", "high", "low", "close"]
NON_PRICE = [k for k in FIELDS if k not in PRICES]


def checked_zip(dataset, period, interval="1m"):
    path, evidence = ar.get_zip(SYMBOL, dataset, interval, period, market="spot")
    if path and evidence.get("official_sha256") is not True:
        raise ValueError(f"Missing public checksum: {path}")
    return path, evidence


def calendar(period):
    return reversed(pd.date_range(ar.START, ar.END, freq=period, inclusive="left"))


def fetch_bars(workers):
    months = [(day.strftime("%Y-%m"), "month") for day in calendar("MS")]
    days = [(day.strftime("%Y-%m-%d"), "day") for day in calendar("D")]
    work = months + days

    def fetch(item):
        date, frequency = item
        _, evidence = checked_zip("klines", date)
        return {"period": date, "frequency": frequency, **evidence}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        reports = []
        for i, entry in enumerate(pool.map(fetch, work), start=1):
            reports.append(entry)
            if i == len(months) or i % 250 == 0 or i == len(work):
                print(f"Spot ZIP and checksums: {i}/{len(work)}", flush=True)
    ar.save_json(ROOT / "spot_sources.json", sorted(reports, key=lambda row: row["period"]))


def normalize(raw, left, right, step=MIN):
    source = raw[["open_time", "close_time", *FIELDS]].apply(pd.to_numeric)
    times = source[["open_time", "close_time", "trades"]].to_numpy()
    if not np.isfinite(source).all().all() or (times % 1 != 0).any():
        raise ValueError("Nonfinite values, fractional timestamp or trade count")
    time = source.open_time.to_numpy(dtype="int64")
    scale = np.where(time >= 10**14, 1000, 1)
    opens = time // scale
    if (time % scale != 0).any():
        raise ValueError("Fractional millisecond opening boundary")
    if (
        (opens % step != 0).any()
        or (opens < left).any()
        or (opens >= right).any()
        or (np.diff(opens) <= 0).any()
    ):
        raise ValueError("Duplicate, unordered or out-of-window spot candle")
    result = source[FIELDS].set_axis(pd.Index(opens, name="open_ms"))
    result = result.astype(
        {"trades": "int64", **dict.fromkeys((k for k in FIELDS if k != "trades"), "float64")}
    )
    # A trading halt can shorten the published candle. The time label still
    # refers to a UTC minute. Verify these minutes against individual prints.
    result["irregular_close"] = source.close_time.to_numpy() != time + step * scale - 1
    return result


def validity(rows):
    tape = rows.rename(columns={"taker_buy_quote_volume": "taker_buy_quote"}).reset_index()
    return (
        ar.valid_bar_rows(tape[ar.COLS]).to_numpy()
        & (
            (rows.taker_buy_base_volume >= 0)
            & (rows.volume >= rows.taker_buy_base_volume)
            & rows.volume.eq(0).eq(rows.trades.eq(0))
        ).to_numpy()
    )


def native(record, left, right):
    if record.get("status") == 404:
        return None
    path = ar.BASE / "raw" / urlsplit(record["url"]).path.lstrip("/")
    if record["official_sha256"] is not True or ar.file_sha(path) != record["sha256"]:
        raise ValueError(f"Invalid checksummed market file: {path}")
    return normalize(ar.read_zip(path, KLINE_COLUMNS), left, right)


def rest(left, right, interval="1m", step=MIN):
    frames, refs = [], []
    for start in range(left, right, 1000 * step):
        stop = min(start + 1000 * step, right)
        raw, ref = ar.historical_json(
            "/api/v3/klines",
            {
                "symbol": SYMBOL,
                "interval": interval,
                "startTime": start,
                "endTime": stop - 1,
                "limit": 1000,
            },
            base_url=SPOT_API,
        )
        frames.append(normalize(pd.DataFrame(raw, columns=KLINE_COLUMNS), start, stop, step))
        refs.append(ref)
    return pd.concat(frames), refs


def trade_minutes(path, left):
    parts = []
    last_id, last_time = -1, -1
    with zipfile.ZipFile(path) as zf:
        [member] = zf.namelist()
        with zf.open(member) as raw:
            has_header = not raw.read(1).isdigit()
        with zf.open(member) as raw:
            for block in pd.read_csv(
                raw, header=0 if has_header else None, names=TRADE_COLUMNS, chunksize=250_000
            ):
                if block.empty:
                    continue
                ids = block.trade_id.to_numpy(dtype="int64")
                clocks = block.time.to_numpy(dtype="int64")
                clocks = clocks // np.where(clocks >= 10**14, 1000, 1)
                if (
                    (np.diff(ids) <= 0).any()
                    or (np.diff(clocks) < 0).any()
                    or ids[0] <= last_id
                    or clocks[0] < last_time
                    or clocks[0] < left
                    or clocks[-1] >= left + ar.DAY
                    or not np.isfinite(block[["qty", "price"]]).all().all()
                    or (block[["qty", "price"]] <= 0).any().any()
                    or not block.buyer_maker.isin([True, False]).all()
                ):
                    raise ValueError("Invalid sequence of individual spot executions")
                last_id, last_time = int(ids[-1]), int(clocks[-1])
                quote = block.qty * block.price
                block = block.assign(
                    quote=quote,
                    take_base=block.qty.where(~block.buyer_maker, 0.0),
                    take_quote=quote.where(~block.buyer_maker, 0.0),
                    open_ms=clocks // MIN * MIN,
                )
                parts.append(
                    block.groupby("open_ms").agg(
                        open=("price", "first"),
                        high=("price", "max"),
                        low=("price", "min"),
                        close=("price", "last"),
                        volume=("qty", "sum"),
                        quote_volume=("quote", "sum"),
                        trades=("trade_id", "size"),
                        taker_buy_base_volume=("take_base", "sum"),
                        taker_buy_quote_volume=("take_quote", "sum"),
                        first_id=("trade_id", "first"),
                        last_id=("trade_id", "last"),
                    )
                )
    if not parts:
        raise ValueError("Empty spot trade tape cannot verify execution coverage")
    return (
        pd.concat(parts)
        .groupby(level=0)
        .agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            volume=("volume", "sum"),
            quote_volume=("quote_volume", "sum"),
            trades=("trades", "sum"),
            taker_buy_base_volume=("taker_buy_base_volume", "sum"),
            taker_buy_quote_volume=("taker_buy_quote_volume", "sum"),
            first_id=("first_id", "first"),
            last_id=("last_id", "last"),
        )
    )


def reconcile(candidates, tape, disputed):
    """Select published observations which agree with tape or restore a proven complete active minute."""
    chosen = candidates[0].copy()
    minutes = tape.index.to_numpy()
    verified = tape.reindex(chosen.index)
    active = verified.trades.notna()
    tolerance = pd.Series(
        {k: (0.01 if "quote_volume" in k else 1e-6 if "volume" in k else 0) for k in FIELDS}
    )
    # First validate the entire day's tape against the publications to catch defects
    # that happen to be shared by both editions, especially next to a flat minute.
    same = (chosen[FIELDS] - verified[FIELDS]).abs().le(tolerance, axis="columns").all(axis=1)
    checked = disputed | (active & ~same) | (~active & ~chosen.trades.eq(0))
    changes, unresolved = [], []
    verified_sources = [(source, validity(source)) for source in candidates]
    for row_number in np.flatnonzero(checked):
        time = chosen.index[row_number]
        i = minutes.searchsorted(time)
        recorded = [
            source.loc[time, FIELDS] for source, valid in verified_sources if valid[row_number]
        ]
        if not active.loc[time]:
            quiet = next((row for row in recorded if row.trades == 0), None)
            if (
                i == 0
                or i == len(tape)
                or tape.last_id.iat[i - 1] + 1 != tape.first_id.iat[i]
                or any(row.trades > 0 for row in recorded)
            ):
                unresolved.append(int(time))
                continue
            correct = (
                quiet
                if quiet is not None
                else pd.Series({**dict.fromkeys(PRICES, np.nan), **dict.fromkeys(NON_PRICE, 0.0)})
            )
        else:
            evidence = verified.loc[time]
            matching = next(
                (row for row in recorded if (row - evidence[FIELDS]).abs().le(tolerance).all()),
                None,
            )
            within = evidence.last_id - evidence.first_id + 1 == evidence.trades
            bracketed = (
                0 < i < len(tape) - 1
                and tape.last_id.iat[i - 1] + 1 == evidence.first_id
                and evidence.last_id + 1 == tape.first_id.iat[i + 1]
            )
            if not within or (matching is None and not bracketed):
                unresolved.append(int(time))
                continue
            correct = matching if matching is not None else evidence[FIELDS]
        if not correct.equals(chosen.loc[time, FIELDS]):
            chosen.loc[time, FIELDS] = correct
            changes.append(int(time))
    return chosen, changes, unresolved


def audit_day(date, day_rows, monthly, disputed_blocks=()):
    day = date.strftime("%Y-%m-%d")
    left = ar.ms(date)
    right = left + ar.DAY
    index = pd.RangeIndex(left, right, MIN, name="open_ms")
    sources = [rows.reindex(index) for rows in (day_rows, monthly) if rows is not None]
    refs = []
    if len(sources) < 2:
        rest_rows, refs = rest(left, right)
        sources.append(rest_rows.reindex(index))
    if len(sources) == 2:
        disagreements = differences(sources[0][FIELDS], sources[1][FIELDS]).any(axis=1)
        disagreements |= ~(validity(sources[0]) & validity(sources[1]))
    else:
        disagreements = np.ones(len(index), dtype=bool)
    base = sources[0]
    quiet = base.trades.eq(0).to_numpy()
    omitted = np.logical_and.reduce([rows.trades.isna().to_numpy() for rows in sources])
    irregular = np.logical_or.reduce([rows.irregular_close.eq(True).to_numpy() for rows in sources])
    suspicious = disagreements | quiet | irregular | (index // BLOCK * BLOCK).isin(disputed_blocks)
    verified_pauses = []
    if suspicious.any() or day in SAMPLE_DAYS:
        trade_zip, ref = checked_zip("trades", day)
        refs.append(ref)
        if trade_zip is None:
            return base, {
                "day": day,
                "unresolved_minutes": [int(t) for t in index[suspicious]],
                "missing_trade_file": True,
                "sources": refs,
            }
        individual = trade_minutes(trade_zip, left)
        base, changes, unresolved = reconcile(sources, individual, suspicious)
        verified = base.trades.eq(0) & ~base.index.isin(unresolved)
        for a, b in ar.ranges(index[verified], MIN):
            i = individual.index.searchsorted(a)
            verified_pauses.append(
                {
                    "from_ms": a,
                    "until_exclusive_ms": b,
                    "last_trade_before": int(individual.last_id.iat[i - 1]),
                    "first_trade_after": int(individual.first_id.iat[i]),
                }
            )
    else:
        changes, unresolved = [], []
    report = {
        "day": day,
        "archive_or_rest_disagreements": int(disagreements.sum()),
        "absent_in_both_minute_publications": int(omitted.sum()),
        "nonstandard_close_minutes": [int(t) for t in index[irregular]],
        "true_zero_minutes": int(base.trades.eq(0).sum()),
        "repaired_minutes": changes,
        "repaired_traded_minutes": int(sum(base.at[t, "trades"] > 0 for t in changes)),
        "verified_no_trade_ranges": verified_pauses,
        "unresolved_minutes": unresolved,
        "sources": refs,
    }
    return base, report


def trade_frame(rows):
    return rows.rename(columns={"taker_buy_quote_volume": "taker_buy_quote"}).reset_index()[ar.COLS]


def cross_check_month(month, right, rows):
    left_ms, right_ms = ar.ms(month), ar.ms(right)
    path, ref = checked_zip("klines", month.strftime("%Y-%m"), "15m")
    refs = [ref]
    if path is None:
        base, extra = rest(left_ms, right_ms, "15m", BLOCK)
        refs.extend(extra)
    else:
        base = normalize(ar.read_zip(path, KLINE_COLUMNS), left_ms, right_ms, BLOCK)
    expected = pd.RangeIndex(left_ms, right_ms, BLOCK, name="open_ms")
    base = base.reindex(expected)
    mismatches = compare(trade_frame(rows), trade_frame(base))
    structural = base.index[~validity(base) | base.irregular_close.eq(True)]
    return mismatches.index.union(structural).to_numpy(), refs


def audit_month(month, index):
    right = month + pd.offsets.MonthBegin()
    start = ar.ms(month)
    monthly = native(index[month.strftime("%Y-%m")], start, ar.ms(right))
    calendar_days = pd.date_range(month, right, freq="D", inclusive="left")
    frames, days = [], []

    def get_day(date, disputed=()):
        left = ar.ms(date)
        daily = native(index[date.strftime("%Y-%m-%d")], left, left + ar.DAY)
        by_month = monthly.loc[left : left + ar.DAY - MIN] if monthly is not None else None
        return audit_day(date, daily, by_month, disputed)

    for date in calendar_days:
        bars, report = get_day(date)
        frames.append(bars)
        days.append(report)
    disputed, refs = cross_check_month(month, right, pd.concat(frames))
    for n, date in enumerate(calendar_days):
        start = ar.ms(date)
        blocks = disputed[(disputed >= start) & (disputed < start + ar.DAY)]
        if len(blocks):
            frames[n], days[n] = get_day(date, blocks)
            days[n]["cross_resolution_starts_ms"] = blocks.tolist()
    return pd.concat(frames), days, refs


def audit(workers):
    manifest = ROOT / "spot_sources.json"
    records = json.loads(manifest.read_text(encoding="utf8"))
    sources = {r["period"]: r for r in records}
    points, evidence, cross_refs = [], [], []
    months = pd.date_range(ar.START, ar.END, freq="MS", inclusive="left")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = pool.map(lambda month: audit_month(month, sources), months)
        for i, (bars, days, refs) in enumerate(results, start=1):
            points.append(bars)
            evidence.extend(days)
            cross_refs.extend(refs)
            issues = [
                r["day"] for r in days if r["unresolved_minutes"] or r.get("missing_trade_file")
            ]
            if issues or i % 12 == 0:
                print(
                    f"Audited spot months: {i}/84. Unresolved days in month: {issues}", flush=True
                )
    final = pd.concat(points).reset_index()
    expected = np.arange(ar.ms(ar.START), ar.ms(ar.END), MIN)
    quiet = final.trades.eq(0)
    final.loc[quiet, PRICES] = np.nan
    clean_grid = (
        np.array_equal(final.open_ms, expected)
        and bool(validity(final.loc[~quiet].set_index("open_ms")).all())
        and bool(final.loc[quiet, NON_PRICE].eq(0).all().all())
    )
    bad_days = [
        r["day"] for r in evidence if r["unresolved_minutes"] or r.get("missing_trade_file")
    ]
    refs = [r for day in evidence for r in day["sources"]]
    provenance = ROOT / "spot_audit_days.json"
    ar.save_json(provenance, {"dates": evidence, "cross_resolution_sources": cross_refs})
    report = {
        "qualified": clean_grid and not bad_days,
        "market": "Binance Spot BTCUSDT",
        "from_utc": ar.START.isoformat(),
        "until_exclusive_utc": ar.END.isoformat(),
        "minutes": len(final),
        "expected_minutes": len(expected),
        "valid_grid": clean_grid,
        "months_with_checksum": sum(
            r["frequency"] == "month" and r.get("official_sha256", False) for r in records
        ),
        "days_with_checksum": sum(
            r["frequency"] == "day" and r.get("official_sha256", False) for r in records
        ),
        "rest_pages": sum(r.get("format") == "json" for r in refs),
        "cross_resolution_15m_blocks": len(expected) // 15,
        "cross_resolution_disagreements": sum(
            len(r.get("cross_resolution_starts_ms", ())) for r in evidence
        ),
        "days_compared_to_individual_trades": sum(
            "/trades/" in r["url"] and r.get("official_sha256", False) for r in refs
        ),
        "conflicting_minutes_in_publications": sum(
            r.get("archive_or_rest_disagreements", 0) for r in evidence
        ),
        "nonstandard_close_minutes": sum(
            len(r.get("nonstandard_close_minutes", ())) for r in evidence
        ),
        "absent_in_both_minute_publications": sum(
            r.get("absent_in_both_minute_publications", 0) for r in evidence
        ),
        "corrected_traded_minutes": sum(r.get("repaired_traded_minutes", 0) for r in evidence),
        "no_trade_ranges": sum(len(r.get("verified_no_trade_ranges", ())) for r in evidence),
        "confirmed_no_trade_minutes": int(final.trades.eq(0).sum()) if not bad_days else None,
        "unresolved_days": bad_days,
        "sources_sha256": ar.file_sha(manifest),
        "provenance_sha256": ar.file_sha(provenance),
    }
    if report["qualified"]:
        final = final.rename(columns={"taker_buy_quote_volume": "taker_buy_quote"})
        path = ROOT / "bars_verified.parquet"
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        final[ar.COLS].astype({"trades": "int64"}).to_parquet(tmp, index=False, compression="zstd")
        tmp.replace(path)
        report["parquet_sha256"] = ar.file_sha(path)
    ar.save_json(ROOT / "spot_quality.json", report)
    print(report, flush=True)
    if not report["qualified"]:
        raise ValueError("The complete spot series did not pass verification")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=16, choices=range(1, 25))
    phase = parser.add_mutually_exclusive_group()
    phase.add_argument("--fetch-only", action="store_true")
    phase.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    if not args.audit_only:
        fetch_bars(args.workers)
    if not args.fetch_only:
        audit(min(args.workers, 6))


if __name__ == "__main__":
    main()
