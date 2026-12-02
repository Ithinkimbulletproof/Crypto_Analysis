"""Resolve documented native-archive conflicts against exchange execution records."""

import json
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import pandas as pd

from research.intraday_history import archive as ar
from research.intraday_history.archive_quality import group_trades
from research.intraday_history.tape_witness import certify, month_trade_day

MIN = 60_000
FIELDS = ar.COLS[1:]
FLOWS = ["quote_volume", "taker_buy_quote"]


def matches(left, right):
    """Price and count are exact. Quote totals allow one cent of summation rounding."""
    delta = left[FIELDS].subtract(right[FIELDS]).abs()
    tol = pd.Series({c: 0.01 if c in FLOWS else 0 for c in FIELDS})
    return delta.le(tol, axis="columns").all(axis=1)


def rest_day(symbol, left):
    pieces = []
    refs = []
    for a, b in ((left, left + 1000 * MIN), (left + 1000 * MIN, left + ar.DAY)):
        rows, r = ar.historical_json(
            "/fapi/v1/klines",
            {"symbol": symbol, "interval": "1m", "startTime": a, "endTime": b - 1, "limit": 1000},
        )
        pieces.append(ar.read_bars(pd.DataFrame(rows, columns=ar.KLINE_COLUMNS)))
        refs.append(r)
    frame = pd.concat(pieces, ignore_index=True).set_index("open_ms")
    if not frame.index.is_unique:
        raise ValueError("Duplicate REST klines")
    return frame, refs


def inspect_day(symbol, period, original):
    left = ar.ms(pd.Timestamp(period, tz="UTC"))
    subset = original.loc[left : left + ar.DAY - 1]
    sources = []
    tradefile, tsrc = ar.get_zip(symbol, "trades", "1m", period)
    dailyfile, dsrc = ar.get_zip(symbol, "klines", "1m", period)
    sources.extend([tsrc, dsrc])
    if tradefile is None or not tsrc["official_sha256"]:
        return {}, {
            "period": period,
            "unresolved": ["Official raw execution archive or its checksum missing"],
            "sources": sources,
        }
    # Inspect the whole calendar day, including positive bars at the edges of false zero intervals.
    try:
        tape, ids = group_trades(tradefile, with_ids=True)
    except ValueError:
        alt, ref = month_trade_day(symbol, period)
        sources.append(ref)
        try:
            tape, ids = group_trades(alt, with_ids=True)
            tradefile = alt
        except ValueError as exc:
            return {}, {
                "period": period,
                "unresolved": [[left, f"Independent daily and monthly raw trades: {exc}"]],
                "sources": sources,
            }
    rest, refs = rest_day(symbol, left)
    sources.extend(refs)
    daily = (
        ar.read_bars(ar.read_zip(dailyfile, ar.KLINE_COLUMNS)).set_index("open_ms")
        if dailyfile and dsrc["official_sha256"]
        else pd.DataFrame(columns=FIELDS)
    )
    if not daily.index.is_unique or not tape.index.isin(subset.index).all():
        raise ValueError(f"Calendar or uniqueness error in {symbol} {period}")
    needed = set(subset.index.difference(tape.index)) | set(
        tape.index[~matches(subset.reindex(tape.index), tape)]
    )
    relevant = [
        g
        for g in ids["id_gaps"]
        if any(t in needed for t in range(g[2] // MIN * MIN, g[3] // MIN * MIN + MIN, MIN))
    ]
    gap_check, aggref = certify(symbol, period, tradefile, relevant)
    if aggref is not None:
        sources.append(aggref)
    patches, day = reconcile_day(
        subset, tape, {**ids, "id_gaps": gap_check["unresolved"]}, daily, rest, period, sources
    )
    if gap_check["unresolved"]:
        monthly, ref = month_trade_day(symbol, period)
        sources.append(ref)
        try:
            monthly_tape, monthly_ids = group_trades(monthly, with_ids=True)
            day["monthly_matches_daily_raw"] = (
                tape.equals(monthly_tape) and ids["id_gaps"] == monthly_ids["id_gaps"]
            )
        except ValueError as exc:
            day["monthly_raw_error"] = str(exc)
    day["raw_id_gap_count_total"] = len(ids["id_gaps"])
    day["id_gap_witness"] = gap_check
    return patches, day


def reconcile_day(subset, tape, ids, daily, rest, period, sources):
    touched = set()
    for _first_id, _last_id, before, after in ids["id_gaps"]:
        touched.update(range(before // MIN * MIN, after // MIN * MIN + MIN, MIN))
    native = subset.reindex(tape.index)
    native_matches = matches(native, tape)
    daily_matches = matches(daily.reindex(tape.index), tape)
    rest_matches = matches(rest.reindex(tape.index), tape)
    changed = {}
    patches = {}
    unresolved = []
    # A missing execution inside a broken id sequence cannot itself prove inactivity.
    quiet = subset.index.difference(tape.index)
    for t in quiet:
        has_native_zero = subset.at[t, "trades"] == 0
        if not has_native_zero or int(t) in touched:
            unresolved.append([int(t), "No independently bracketed idle minute"])
    for t in native_matches.index[~native_matches]:
        if int(t) in touched:
            unresolved.append(
                [int(t), "Conflicting execution history and unverified gaps in execution IDs"]
            )
            continue
        if daily_matches[t]:
            source = "daily_1m"
            row = daily.loc[t, FIELDS]
        elif rest_matches[t]:
            source = "rest_1m"
            row = rest.loc[t, FIELDS]
        else:
            source = "consecutive_raw_trades"
            row = tape.loc[t, FIELDS]
        patches[int(t)] = row.to_dict()
        changed[int(t)] = source
    counts = pd.Series(list(changed.values()), dtype="object").value_counts().to_dict()
    return patches, {
        "period": period,
        "sources": sources,
        "first_trade_id": ids["first_trade_id"],
        "last_trade_id": ids["last_trade_id"],
        "individual_trades": ids["trade_count"],
        "id_gap_count": len(ids["id_gaps"]),
        "active_minutes": len(tape),
        "zero_original": int(subset.trades.eq(0).sum()),
        "zero_active_in_tape": int(native.trades.eq(0).sum()),
        "unresolved": unresolved,
        "repair_counts": {k: int(v) for k, v in counts.items()},
        "repaired_minutes": changed,
    }


def disputed_days(symbol, original, quality=None):
    if quality is None:
        quality = json.loads((ar.BASE / "daily_reference" / "summary.json").read_text())[symbol]
    zero = original.index[original.trades.eq(0)]
    five = json.loads((ar.BASE / "cross_1m_original_5m.json").read_text())[symbol]
    fifteen = pd.read_parquet(
        ar.BASE / "cross_resolution" / f"{symbol}_original_discrepancies.parquet"
    )
    # Include days supplied by only one publication as well as cross-source conflicts.
    fixes = json.loads((ar.BASE / symbol / "sources_1m.json").read_text())
    published_daily = {
        r["url"][-14:-4] for r in fixes if "/daily/klines/" in r["url"] and r.get("official_sha256")
    }
    daily_dates = (
        set(quality.get("days_with_differences", {}))
        | set(quality.get("unavailable", {}))
        | {row["day"] for row in quality.get("structural", [])}
        | published_daily
    )
    return sorted(
        set(pd.to_datetime(zero, utc=True, unit="ms").strftime("%Y-%m-%d"))
        | set(five["days"])
        | set(pd.to_datetime(fifteen.index, utc=True, unit="ms").strftime("%Y-%m-%d"))
        | set(daily_dates)
    )


def run():
    manifest = {}
    coverage = json.loads((ar.BASE / "coverage_1m.json").read_text())
    daily_path = ar.BASE / "daily_reference" / "summary.json"
    daily_bytes = daily_path.read_bytes()
    daily_reports = json.loads(daily_bytes)
    if set(daily_reports) != set(ar.SYMBOLS) or any(
        daily_reports[s]["original_parquet_sha256"] != coverage[s]["parquet_sha256"]
        for s in ar.SYMBOLS
    ):
        raise ValueError("Complete daily/monthly inspection of these exact originals is required")
    for symbol in ar.SYMBOLS:
        out = ar.BASE / symbol
        original_path = out / "bars.parquet"
        original = pd.read_parquet(original_path).set_index("open_ms")
        if ar.file_sha(original_path) != coverage[symbol]["parquet_sha256"]:
            raise ValueError("Unrecognised original bar dataset")
        days = disputed_days(symbol, original, daily_reports[symbol])
        corrected = original.copy()
        records = []
        with ThreadPoolExecutor(max_workers=2) as pool:
            for patches, day in pool.map(partial(inspect_day, symbol, original=original), days):
                for timestamp, row in patches.items():
                    corrected.loc[timestamp, FIELDS] = [row[k] for k in FIELDS]
                records.append(day)
        out_file = out / "bars_verified.parquet"
        corrected.reset_index()[ar.COLS].to_parquet(out_file, compression="zstd", index=False)
        evidence = out / "repairs_1m.json"
        ar.save_json(evidence, records)
        unresolved = sum(len(d["unresolved"]) for d in records)
        raw_only = sum(d.get("repair_counts", {}).get("consecutive_raw_trades", 0) for d in records)
        admissible = (
            not unresolved
            and coverage[symbol]["complete_grid"]
            and coverage[symbol]["channels"]["funding_settlements_rates"]
        )
        manifest[symbol] = {
            "admissible": admissible,
            "native_only_admissible": admissible and not raw_only,
            "reason": "All flagged days reconciled with individual exchange executions"
            if admissible
            else f"{unresolved} unresolved minute(s) or source(s)",
            "daily_check_sha256": ar.sha(daily_bytes),
            "corrected_minutes": sum(len(r.get("repaired_minutes", {})) for r in records),
            "days_checked": len(days),
            "raw_reconstructions": raw_only,
            "unresolved": unresolved,
            "parquet_path": out_file.relative_to(ar.BASE).as_posix(),
            "parquet_sha256": ar.file_sha(out_file),
            "original_parquet_sha256": coverage[symbol]["parquet_sha256"],
            "provenance_path": evidence.relative_to(ar.BASE).as_posix(),
            "provenance_sha256": ar.file_sha(evidence),
        }
        print(symbol, manifest[symbol], flush=True)
    ar.save_json(ar.BASE / "validated_1m.json", manifest)
    summarize(manifest)


def summarize(manifest):
    """Publish a compact account of access, assertions, exclusions and content hashes."""
    full = json.loads((ar.BASE / "quality_1m.json").read_text())
    sources = {}
    records = {}
    for symbol, decision in manifest.items():
        gate = full[symbol]["coverage"]
        out = ar.BASE / symbol
        tape_checks = json.loads((ar.BASE / decision["provenance_path"]).read_text())
        for source in json.loads((out / "sources_1m.json").read_text()) + [
            s for d in tape_checks for s in d["sources"]
        ]:
            if "sha256" in source:
                sources[source["url"]] = source
        remaining = pd.read_parquet(
            ar.BASE / decision["parquet_path"], columns=["open_ms", "trades"]
        )
        zero = remaining.loc[remaining.trades == 0, "open_ms"]
        windows = ar.ranges(zero, MIN)
        records[symbol] = {
            **decision,
            "from_utc": gate["expected_from"],
            "until_exclusive_utc": gate["expected_until_exclusive"],
            "first_positive_trade_minute_utc": gate["first_traded_minute_utc"],
            "expected_minutes": gate["expected_bars"],
            "original_minutes": gate["bars"],
            "original_empty_minutes": gate["zero_trade_bars"],
            "remaining_empty_minutes_in_candidate": len(zero),
            "longest_remaining_empty_interval_minutes": max(
                ((b - a) // MIN for a, b in windows), default=0
            ),
            "unresolved_days": {
                d["period"]: d["unresolved"] for d in tape_checks if d["unresolved"]
            },
            "repair_counts": {
                k: sum(d.get("repair_counts", {}).get(k, 0) for d in tape_checks)
                for k in ["daily_1m", "rest_1m", "consecutive_raw_trades"]
            },
            "source_manifest_sha256": gate["sources_sha256"],
            "funding": {**gate["funding"], **full[symbol]["funding"]},
            "official_mark_at_funding_complete": gate["channels"]["official_mark_at_funding"],
            "ordinary_days_checked_against_raw_fills": [
                {
                    k: d[k]
                    for k in [
                        "period",
                        "traded_minutes",
                        "first_trade_differs_from_previous_close",
                        "passed",
                    ]
                }
                for d in full[symbol]["bars"]["first_open_last_close_and_taker_verified_sample"]
            ],
        }
    ar.save_json(
        Path(__file__).with_name("archive_quality_summary.json"),
        {
            "venue": "Binance USD-M USDT perpetuals",
            "window_utc": "2019-12-01 inclusive to 2026-12-01 exclusive",
            "official_history": "https://github.com/binance/binance-public-data",
            "funding_history": "https://developers.binance.com/docs/derivatives/usds-margined-futures/market-data/rest-api/Get-Funding-Rate-History",
            "distinct_source_payloads_for_initial_1m_build_and_repairs": len(sources),
            "sum_of_distinct_source_payload_bytes_excludes_separate_daily_and_cross_interval_sweeps": sum(
                r["bytes"] for r in sources.values()
            ),
            "full_source_manifests": "research/data/intraday_history/{SYMBOL}/sources_1m.json and repairs_1m.json",
            "raw_reconstruction_rule": "All individual executions, with continuous IDs or independently attested skipped IDs. No price, trade or volume imputation.",
            "observations_of_zero_trades_exclude_order_execution": True,
            "markets": records,
        },
    )


if __name__ == "__main__":
    run()
