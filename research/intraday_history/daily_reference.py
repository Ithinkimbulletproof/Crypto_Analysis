"""Verify every historical Binance UM minute against separately published daily klines."""

import argparse
import gzip
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pandas as pd

from research.intraday_history import archive as ar
from research.scripts.binance_archive import KLINE_COLUMNS, archive_key

ROOT = ar.BASE / "daily_reference"
MINUTE = 60_000
FIELDS = KLINE_COLUMNS[1:]
PROJECTED = {
    "open": "open",
    "high": "high",
    "low": "low",
    "close": "close",
    "quote_volume": "quote_volume",
    "taker_buy_quote_volume": "taker_buy_quote",
    "trades": "trades",
}


def download_day(job):
    symbol, day = job
    key = archive_key(symbol, day, market="um", dataset="klines", interval="1m")
    missing = ROOT / "not_found" / symbol / (day + ".json")
    path = ar.BASE / "raw" / key
    if missing.exists() and not path.exists():
        return {"symbol": symbol, "day": day, **json.loads(missing.read_text())}
    path, evidence = ar.get_zip(symbol, "klines", "1m", day)
    if path is None:
        ar.save_json(missing, evidence)
    return {"symbol": symbol, "day": day, **evidence}


def download(coverage, workers):
    jobs = [
        (s, day.date().isoformat())
        for s, v in coverage.items()
        for day in pd.date_range(
            pd.Timestamp(v["expected_from"]).normalize(),
            pd.Timestamp(v["expected_until_exclusive"]),
            inclusive="left",
        )
    ]
    records = []
    with ThreadPoolExecutor(workers) as pool:
        for n, record in enumerate(pool.map(download_day, jobs), start=1):
            records.append(record)
            if n % 500 == 0:
                print(f"daily ZIP and SHA256: {n}/{len(jobs)}", flush=True)
    ar.save_json(ROOT / "sources.json", records)
    return records


def read_rows(path):
    return ar.read_zip(path, KLINE_COLUMNS).set_index("open_time")


def original_rest(symbol):
    chunks = []
    for source in json.loads((ar.BASE / symbol / "sources_1m.json").read_text()):
        url = source["url"]
        if "/fapi/v1/klines?" not in url or "interval=1m&" not in url:
            continue
        file = ar.BASE / "raw" / "rest" / (ar.sha(url.encode()) + ".json.gz")
        raw = gzip.decompress(file.read_bytes())
        if ar.sha(raw) != source["sha256"]:
            raise ValueError(f"Corrupt REST source {file}")
        chunks.extend(json.loads(raw))
    df = pd.DataFrame(chunks, columns=KLINE_COLUMNS).apply(pd.to_numeric).drop_duplicates()
    if df.open_time.duplicated().any():
        raise ValueError(f"Conflicting original REST minute for {symbol}")
    return df.set_index("open_time")


def differences(left, right):
    """Only the last few floating point bits from CSV conversion may differ."""
    a = left.to_numpy(dtype="float64")
    b = right.to_numpy(dtype="float64")
    finite = np.isfinite(a) & np.isfinite(b)
    with np.errstate(invalid="ignore"):
        tolerance = 4 * np.spacing(np.maximum(np.abs(a), np.abs(b)))
        return ~finite | (np.abs(a - b) > tolerance)


def fields_audit(daily, reference, fields, source):
    shared = daily.index.intersection(reference.index)
    lhs = daily.loc[shared, list(fields)]
    rhs = reference.loc[shared, list(fields)]
    bad = differences(lhs, rhs)
    i, j = np.nonzero(bad)
    return pd.DataFrame(
        {
            "open_ms": shared.to_numpy()[i],
            "field": lhs.columns.to_numpy()[j],
            "daily": lhs.to_numpy()[i, j],
            "reference": rhs.to_numpy()[i, j],
            "reference_source": source,
        }
    )


def daily_bounds(daily):
    """Per-trade prices bound the total, buy-side and sell-side trade notionals."""
    issues = []
    pairs = [
        ("total", daily.volume, daily.quote_volume),
        ("taker_buy", daily.taker_buy_base_volume, daily.taker_buy_quote_volume),
        (
            "taker_sell",
            daily.volume - daily.taker_buy_base_volume,
            daily.quote_volume - daily.taker_buy_quote_volume,
        ),
    ]
    # Binance publishes rounded sums. Allow up to 1e-7 USDT per trade for
    # rounding and subtracting the two printed notionals.
    tolerance = 1e-6 + 1e-7 * daily.trades
    for name, base, quote in pairs:
        lo = daily.low * base
        hi = daily.high * base
        outside = (quote < lo - tolerance) | (quote > hi + tolerance) | (base < -1e-9)
        if outside.any():
            issues.append(
                pd.DataFrame(
                    {
                        "open_ms": daily.index[outside],
                        "field": name + "_notional_price_bounds",
                        "daily": quote[outside].to_numpy(),
                        "reference": np.clip(quote[outside], lo[outside], hi[outside]).to_numpy(),
                        "reference_source": "daily_internal",
                    }
                )
            )
    return issues


def local_zip(url):
    return ar.BASE / "raw" / urlsplit(url).path.lstrip("/")


def audit_month(symbol, month, days, original, rest, monthly_source):
    monthly = (
        read_rows(local_zip(monthly_source["url"]))
        if monthly_source and monthly_source.get("sha256")
        else pd.DataFrame(columns=FIELDS)
    )
    if (
        not monthly.empty
        and ar.file_sha(local_zip(monthly_source["url"])) != monthly_source["sha256"]
    ):
        raise ValueError(f"Corrupt original monthly archive {symbol} {month}")
    if monthly.index.duplicated().any():
        raise ValueError(f"Duplicate minute in original monthly archive {symbol} {month}")
    daily_chunks = []
    structural = []
    counts = Counter()
    unavailable = {}
    for row in days:
        day = row["day"]
        day_start = ar.ms(pd.Timestamp(day, tz="UTC"))
        exp = original.loc[day_start : day_start + ar.DAY - 1].index
        if row.get("status") == 404 or not row.get("official_sha256"):
            reason = "daily_zip_404" if row.get("status") == 404 else "official_sha256_missing"
            unavailable[day] = reason
            counts[reason + "_minutes"] += len(exp)
            continue
        path = local_zip(row["url"])
        if ar.file_sha(path) != row["sha256"]:
            raise ValueError(f"Changed daily ZIP: {path}")
        counts["checksum_verified_days"] += 1
        df = read_rows(path)
        # Some daily listings contain zero-activity placeholders before the first real minute.
        before = (df.index < original.index[0]) & (df.index >= day_start)
        counts["rows_before_research_window"] += int(before.sum())
        df = df.loc[~before]
        wrong = df.index[
            (df.index < day_start) | (df.index >= day_start + ar.DAY) | (df.index % MINUTE != 0)
        ]
        duplicate = df.index[df.index.duplicated(False)].unique()
        for reason, times in [
            ("outside_file_grid", wrong),
            ("duplicate_daily_key", duplicate),
            ("missing_daily_minute", exp.difference(df.index)),
        ]:
            if len(times):
                structural.append({"day": day, "reason": reason, "open_ms": times.tolist()})
            counts[reason] += len(times)
        daily_chunks.append(df.loc[df.index.isin(exp) & ~df.index.isin(duplicate)])
    issue_columns = ["open_ms", "field", "daily", "reference", "reference_source"]
    if not daily_chunks:
        return pd.DataFrame(columns=issue_columns), counts, structural, unavailable
    daily = pd.concat(daily_chunks).sort_index()
    proj = original.rename(columns={v: k for k, v in PROJECTED.items()})
    diffs = [fields_audit(daily, proj, PROJECTED, "canonical_parquet"), *daily_bounds(daily)]
    counts["compared_canonical"] += len(daily)
    for reference, name in [(monthly, "monthly_zip"), (rest, "original_rest")]:
        take = daily.index.intersection(reference.index)
        if len(take):
            diffs.append(fields_audit(daily.loc[take], reference, FIELDS, name))
            counts["compared_full_" + name] += len(take)
            daily = daily.drop(take)
    counts["canonical_only_no_monthly_or_rest"] += len(daily)
    return pd.concat(diffs, ignore_index=True), counts, structural, unavailable


def compare(coverage, records):
    result = {}
    ROOT.mkdir(parents=True, exist_ok=True)
    for symbol, v in coverage.items():
        parquet = ar.BASE / symbol / "bars.parquet"
        if ar.file_sha(parquet) != v["parquet_sha256"]:
            raise ValueError(f"Original parquet changed for {symbol}")
        original = pd.read_parquet(parquet).set_index("open_ms")
        expected = np.arange(
            ar.ms(pd.Timestamp(v["expected_from"])),
            ar.ms(pd.Timestamp(v["expected_until_exclusive"])),
            MINUTE,
        )
        if not np.array_equal(original.index, expected):
            raise ValueError(f"Invalid original minute grid for {symbol}")
        rest = original_rest(symbol)
        monthly_sources = {
            Path(r["url"]).stem[-7:]: r
            for r in json.loads((ar.BASE / symbol / "sources_1m.json").read_text())
            if f"/monthly/klines/{symbol}/1m/" in r["url"]
        }
        by_month = {}
        all_days = []
        for row in records:
            if row["symbol"] == symbol:
                all_days.append(row["day"])
                by_month.setdefault(row["day"][:7], []).append(row)
        expected_days = (
            pd.date_range(
                pd.Timestamp(v["expected_from"]).normalize(),
                pd.Timestamp(v["expected_until_exclusive"]),
                inclusive="left",
            )
            .strftime("%Y-%m-%d")
            .tolist()
        )
        if sorted(all_days) != expected_days:
            raise ValueError(f"Daily download manifest has missing or duplicate dates for {symbol}")
        totals = Counter()
        field_diffs = []
        unavailable = {}
        structural = []
        for month, days in sorted(by_month.items()):
            month_start = pd.Timestamp(month + "-01", tz="UTC")
            selected = original.loc[
                ar.ms(month_start) : ar.ms(month_start + pd.offsets.MonthBegin(1)) - 1
            ]
            delta, stats, issues, absent = audit_month(
                symbol, month, days, selected, rest, monthly_sources.get(month)
            )
            if not delta.empty:
                field_diffs.append(delta)
                print(symbol, month, "field discrepancies", len(delta), flush=True)
            totals.update(stats)
            structural.extend(issues)
            unavailable.update(absent)
        all_diffs = (
            pd.concat(field_diffs, ignore_index=True)
            if field_diffs
            else pd.DataFrame(
                columns=["open_ms", "field", "daily", "reference", "reference_source"]
            )
        )
        all_diffs["day"] = pd.to_datetime(all_diffs.open_ms, unit="ms", utc=True).dt.strftime(
            "%Y-%m-%d"
        )
        path = ROOT / (symbol + "_differences.parquet")
        all_diffs.to_parquet(path, index=False, compression="zstd")
        days_with_differences = {
            d: sorted(x.field.unique().tolist()) for d, x in all_diffs.groupby("day")
        }
        result[symbol] = {
            "original_parquet_sha256": v["parquet_sha256"],
            "original_minutes": len(original),
            "canonical_fields": list(PROJECTED),
            "full_width_fields": list(FIELDS),
            "numeric_comparison": "A difference over 4 float64 ULP or a nonfinite value is flagged. The open timestamp is the join key.",
            "daily_internal_bounds": "Positive-trade notionals lie inside [low * base volume, high * base volume] for all trades, taker buys, and taker sells, with 1e-6 + trade count * 1e-7 USDT rounding allowance.",
            "daily_sources_sha256": ar.sha(
                json.dumps(
                    [r for r in records if r["symbol"] == symbol],
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode()
            ),
            "daily_objects_requested": sum(map(len, by_month.values())),
            "counts": dict(totals),
            "unavailable": unavailable,
            "structural": structural,
            "minutes_with_field_differences": all_diffs.open_ms.nunique(),
            "field_differences": {
                s: g.field.value_counts().to_dict()
                for s, g in all_diffs.groupby("reference_source")
            },
            "days_with_differences": days_with_differences,
            "differences_parquet_sha256": ar.file_sha(path),
        }
        ar.save_json(ROOT / f"{symbol}_summary.json", result[symbol])
        print(
            symbol,
            "daily minutes compared",
            totals["compared_canonical"],
            "disputed days",
            len(days_with_differences),
            flush=True,
        )
    if set(result) == set(ar.SYMBOLS):
        ar.save_json(ROOT / "summary.json", result)
        ar.save_json(Path(__file__).with_name("daily_reference_summary.json"), result)
    return result


def verify_daily_fallback():
    """Check daily-only original rows against a separately queried REST endpoint."""
    report = {s: {} for s in ar.SYMBOLS}
    jobs = []
    for s in ar.SYMBOLS:
        original_sources = json.loads((ar.BASE / s / "sources_1m.json").read_text())
        rest_keys = original_rest(s).index
        for r in original_sources:
            if f"/daily/klines/{s}/1m/" not in r["url"] or not r.get("sha256"):
                continue
            day = Path(r["url"]).stem[-10:]
            month = day[:7]
            monthly = (
                ar.BASE
                / "raw"
                / archive_key(s, month, market="um", dataset="klines", interval="1m")
            )
            monthly_keys = read_rows(monthly).index if monthly.exists() else pd.Index([])
            unresolved = (
                read_rows(local_zip(r["url"])).index.difference(monthly_keys).difference(rest_keys)
            )
            if len(unresolved):
                jobs.append((s, day, unresolved))
    for s, day, unresolved in jobs:
        start = ar.ms(pd.Timestamp(day, tz="UTC"))
        stop = start + ar.DAY
        rows = []
        sources = []
        for a in range(start, stop, 1000 * MINUTE):
            data, info = ar.historical_json(
                "/fapi/v1/klines",
                {
                    "symbol": s,
                    "interval": "1m",
                    "startTime": a,
                    "endTime": min(stop, a + 1000 * MINUTE) - 1,
                    "limit": 1000,
                },
            )
            rows.extend(data)
            sources.append(info)
        rest = pd.DataFrame(rows, columns=KLINE_COLUMNS).apply(pd.to_numeric).set_index("open_time")
        path = ar.BASE / "raw" / archive_key(s, day, market="um", dataset="klines", interval="1m")
        if ar.file_sha(path) != Path(str(path) + ".CHECKSUM").read_text().split()[0].lower():
            raise ValueError(f"Checksum mismatch: {path}")
        daily = read_rows(path)
        if not all(np.array_equal(k.index, np.arange(start, stop, MINUTE)) for k in (daily, rest)):
            raise ValueError(f"Incomplete fallback-day grid for {s}")
        delta = fields_audit(daily.loc[unresolved], rest, FIELDS, "additional_rest")
        root = ROOT / f"{s}_{day}_rest_differences.parquet"
        delta.to_parquet(root, index=False, compression="zstd")
        report[s][day] = {
            "day": day,
            "rows": len(unresolved),
            "fields": list(FIELDS),
            "different_minutes": int(delta.open_ms.nunique()),
            "different_fields": delta.field.value_counts().to_dict(),
            "daily_sha256": ar.file_sha(path),
            "rest_sources": sources,
        }
    main_report = json.loads((ROOT / "summary.json").read_text())
    for s, days in report.items():
        if (
            sum(v["rows"] for v in days.values())
            != main_report[s]["counts"]["canonical_only_no_monthly_or_rest"]
        ):
            raise ValueError(f"Incomplete independent fallback verification for {s}")
    ar.save_json(ROOT / "daily_fallback_rest.json", report)
    ar.save_json(Path(__file__).with_name("daily_fallback_rest.json"), report)
    print({s: sum(v["different_minutes"] for v in days.values()) for s, days in report.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 17), default=14)
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument(
        "--recheck-daily-fallback",
        action="store_true",
        help="Verify original rows where only the daily ZIP was available against historical REST",
    )
    parser.add_argument(
        "--cached",
        action="store_true",
        help="Compare only using an already downloaded sources.json coverage manifest",
    )
    args = parser.parse_args()
    if args.recheck_daily_fallback:
        verify_daily_fallback()
        return
    coverage = json.loads((ar.BASE / "coverage_1m.json").read_text())
    records = (
        json.loads((ROOT / "sources.json").read_text())
        if args.cached
        else download(coverage, args.workers)
    )
    if not args.download_only:
        compare(coverage, records)


if __name__ == "__main__":
    main()
