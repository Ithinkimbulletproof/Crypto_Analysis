"""Audit native Binance 1m bars, compare sample days to raw fills and validate funding."""

import argparse
import json
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from research.intraday_history import archive
from research.scripts.binance_archive import FUNDING_COLUMNS

TRADE_DAYS = {
    "BTCUSDT": ["2020-01-05", "2022-01-02", "2024-06-02", "2026-11-01"],
    "ETHUSDT": ["2020-04-05", "2025-04-06"],
    "SOLUSDT": ["2020-10-04", "2025-08-03"],
}
HOUR = 3_600_000


def group_trades(path, *, with_ids=False):
    """The per-trade quote_qty column in old files is rounded; use price × base quantity."""
    cols = ["trade_id", "price", "qty", "rounded_quote", "time", "is_buyer_maker"]
    parts = []
    gaps = []
    first_id = None
    first_time = None
    with zipfile.ZipFile(path) as zf:
        [member] = zf.namelist()
        with zf.open(member) as raw:
            header = None if raw.read(1).isdigit() else 0
        with zf.open(member) as raw:
            rows = pd.read_csv(raw, names=cols, header=header, chunksize=250_000)
            last_id = None
            last_time = None
            for data in rows:
                ids = data.trade_id.to_numpy()
                times = data.time.to_numpy()
                if (
                    (last_id is not None and (ids[0] <= last_id or times[0] < last_time))
                    or (np.diff(ids) <= 0).any()
                    or (np.diff(times) < 0).any()
                ):
                    positions = np.flatnonzero((np.diff(ids) <= 0) | (np.diff(times) < 0))
                    if last_id is not None and (ids[0] <= last_id or times[0] < last_time):
                        conflicts = [(last_id, last_time, int(ids[0]), int(times[0]))]
                    else:
                        conflicts = []
                    conflicts.extend(
                        (int(ids[i]), int(times[i]), int(ids[i + 1]), int(times[i + 1]))
                        for i in positions
                    )
                    raise ValueError(
                        f"Conflicting trade IDs and exchange millisecond timestamps: {conflicts[:8]}"
                    )
                if first_id is None:
                    first_id, first_time = int(ids[0]), int(times[0])
                if last_id is not None and ids[0] != last_id + 1:
                    gaps.append((last_id, int(ids[0]), last_time, int(times[0])))
                gaps.extend(
                    (int(ids[i]), int(ids[i + 1]), int(times[i]), int(times[i + 1]))
                    for i in np.flatnonzero(np.diff(ids) > 1)
                )
                last_id, last_time = int(ids[-1]), int(times[-1])
                if data.is_buyer_maker.dtype != bool:
                    raise ValueError("Unknown aggressor flag encoding")
                data["quote_volume"] = data.price * data.qty
                data["taker_buy_quote"] = data.quote_volume.where(~data.is_buyer_maker, 0)
                minutes = (data.time // 60_000) * 60_000
                parts.append(
                    data.groupby(minutes).agg(
                        open=("price", "first"),
                        high=("price", "max"),
                        low=("price", "min"),
                        close=("price", "last"),
                        trades=("trade_id", "size"),
                        quote_volume=("quote_volume", "sum"),
                        taker_buy_quote=("taker_buy_quote", "sum"),
                    )
                )
    tape = (
        pd.concat(parts)
        .groupby(level=0)
        .agg(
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
    )
    if with_ids:
        return tape, {
            "first_trade_id": first_id,
            "last_trade_id": last_id,
            "first_trade_ms": first_time,
            "last_trade_ms": last_time,
            "id_gaps": gaps,
            "trade_count": int(tape.trades.sum()),
        }
    return tape


def test_trade_day(symbol, period, bars):
    path, source = archive.get_zip(symbol, "trades", "1m", period)
    if path is None:
        return {"period": period, "source": source, "passed": False}
    tape = group_trades(path)
    left = archive.ms(pd.Timestamp(period, tz="UTC"))
    day = bars.loc[left : left + archive.DAY - 1]
    observed = day.loc[day.trades.gt(0)]
    delta = tape.subtract(observed[tape.columns])
    mismatches = {
        c: int(
            (
                delta[c].isna()
                | (delta[c].abs() > (0.01 if c in ["taker_buy_quote", "quote_volume"] else 0))
            ).sum()
        )
        for c in tape.columns
    }
    return {
        "period": period,
        "observed_minutes": len(day),
        "traded_minutes": len(tape),
        "native_zero_minutes": int(day.trades.eq(0).sum()),
        "first_trade_differs_from_previous_close": int(tape.open.ne(observed.previous_close).sum())
        if tape.index.equals(observed.index)
        else None,
        "mismatched_minutes": mismatches,
        "source": source,
        "passed": len(day) == 1440
        and tape.index.equals(observed.index)
        and not any(mismatches.values())
        and bool(source["official_sha256"]),
    }


def funding_gate(funds, monthly, lower, upper):
    """The default 8h grid is verified throughout; extra settlements require published monthly evidence."""
    hour = (funds.funding_ms.to_numpy() + HOUR // 2) // HOUR
    required = np.arange((lower + 8 * HOUR - 1) // (8 * HOUR) * 8, (upper + HOUR - 1) // HOUR, 8)
    absent = np.setdiff1d(required, hour)
    jitter = int(np.abs(funds.funding_ms.to_numpy() - hour * HOUR).max())
    archive_funding = monthly.loc[monthly.calc_time.between(lower, upper - 1)]
    extra = hour % 8 != 0
    rate_table = funds.set_index("funding_ms").rate
    archived = archive_funding.set_index("calc_time").last_funding_rate
    if not archived.index.is_unique or not rate_table.index.is_unique:
        raise ValueError("Duplicate settlements")
    joined = archived.to_frame("archive_rate").join(rate_table, how="left")
    mismatches = int(
        (joined.rate.isna() | (joined.archive_rate - joined.rate).abs().gt(1e-12)).sum()
    )
    unverified_extra = int((~funds.loc[extra, "funding_ms"].isin(archived.index)).sum())
    returns_only = rate_table.index.difference(archived.index)
    published = archive_funding.loc[
        archive_funding.funding_interval_hours.ne(archive_funding.funding_interval_hours.shift()),
        ["calc_time", "funding_interval_hours"],
    ]
    return {
        "complete": not len(absent)
        and not mismatches
        and not unverified_extra
        and jitter < 15_000
        and bool(np.all(np.diff(hour) > 0)),
        "missing_8h_slots": len(absent),
        "extra_settlements_off_8h_grid": int(extra.sum()),
        "extra_without_monthly_evidence": unverified_extra,
        "monthly_records_in_window": len(archived),
        "bounded_rest_only_records": len(returns_only),
        "monthly_time_or_rate_mismatches": mismatches,
        "max_jitter_ms": jitter,
        "monthly_published_interval_changes": [
            [archive.iso(int(t)), int(h)] for t, h in published.itertuples(index=False, name=None)
        ],
    }


def audit(workers=10):
    root = archive.BASE
    path = root / "coverage_1m.json"
    coverage = json.loads(path.read_text())
    if set(coverage) != set(archive.SYMBOLS):
        raise ValueError("All requested instruments must finish the initial archive pass")
    quality = {}
    shared = []
    for symbol, gate in coverage.items():
        lower = archive.ms(pd.Timestamp(gate["expected_from"]))
        upper = archive.ms(pd.Timestamp(gate["expected_until_exclusive"]))
        out = root / symbol
        bars = pd.read_parquet(out / "bars.parquet").set_index("open_ms")
        bars["previous_close"] = bars.close.shift()
        zeros = bars.index[bars.trades == 0].to_numpy()
        shared.append(zeros)
        zero_ranges = archive.ranges(zeros, 60_000)
        spans = sorted(zero_ranges, key=lambda x: x[1] - x[0], reverse=True)
        quality_bars = {
            "first_open_last_close_and_taker_verified_sample": [
                test_trade_day(symbol, p, bars) for p in TRADE_DAYS[symbol]
            ],
            "zero_trade_runs": len(spans),
            "longest_zero_trade_minutes": max(((b - a) // 60000 for a, b in spans), default=0),
            "longest_zero_trade_runs_utc": [
                [archive.iso(a), archive.iso(b), (b - a) // 60_000] for a, b in spans[:4]
            ],
            "invalid_ohlcv_flow_rows": int(
                (~archive.valid_bar_rows(bars.drop(columns="previous_close").reset_index())).sum()
            ),
            "missing_or_off_grid": not np.array_equal(
                bars.index, np.arange(lower, upper, 60_000, dtype=np.int64)
            ),
        }
        tape_passed = all(
            d["passed"] for d in quality_bars["first_open_last_close_and_taker_verified_sample"]
        )
        quality_bars["native_grid_and_schema_valid"] = (
            gate["complete_grid"]
            and not quality_bars["invalid_ohlcv_flow_rows"]
            and not quality_bars["missing_or_off_grid"]
            and tape_passed
        )
        funds = pd.read_parquet(out / "funding.parquet")
        months = pd.date_range(
            pd.Timestamp(lower, unit="ms", tz="UTC").normalize().replace(day=1),
            pd.Timestamp(upper, unit="ms", tz="UTC"),
            freq="MS",
            inclusive="left",
        )

        def funding_zip(period, market=symbol):
            return archive.get_zip(market, "fundingRate", "1m", period.strftime("%Y-%m"))

        with ThreadPoolExecutor(max_workers=workers) as pool:
            zips = list(pool.map(funding_zip, months))
        sources = [r for _, r in zips]
        included = [archive.read_zip(p, FUNDING_COLUMNS) for p, _ in zips if p]
        monthly = (
            pd.concat(included, ignore_index=True)
            if included
            else pd.DataFrame(columns=FUNDING_COLUMNS)
        )
        fund_quality = funding_gate(funds, monthly, lower, upper)
        source_manifest = json.loads((out / "sources_1m.json").read_text())
        source_rows = {r["url"]: r for r in source_manifest + sources}
        source_rows.update(
            {
                d["source"]["url"]: d["source"]
                for d in quality_bars["first_open_last_close_and_taker_verified_sample"]
            }
        )
        manifest = sorted(source_rows.values(), key=lambda r: r["url"])
        archive.save_json(out / "sources_1m.json", manifest)
        # The uncorrected bars include documented false zeros on 2025-01-29 on
        # all three markets. Grid coverage alone cannot make that file admissible.
        gate["channels"] = {
            "original_bars_admissible": False,
            "funding_settlements_rates": bool(fund_quality["complete"]),
            "official_mark_at_funding": bool(funds.mark.notna().all() and (funds.mark > 0).all()),
        }
        gate["funding"]["parquet_sha256"] = archive.file_sha(out / "funding.parquet")
        gate["sources_sha256"] = archive.file_sha(out / "sources_1m.json")
        gate["official_checksums_verified"] = sum(r.get("official_sha256", False) for r in manifest)
        gate["zips_without_official_checksum"] = sum(
            r.get("official_sha256") is False for r in manifest
        )
        gate["bounded_rest_response_count"] = sum(
            r.get("format") == "json" and "/exchangeInfo" not in r["url"] for r in manifest
        )
        gate["full_payload_bytes_per_symbol"] = sum(r.get("bytes", 0) for r in manifest)
        quality[symbol] = {"bars": quality_bars, "funding": fund_quality, "coverage": gate}
        print(symbol, "coverage channels", gate["channels"], flush=True)
    simultaneous = shared[0]
    for zero in shared[1:]:
        simultaneous = np.intersect1d(simultaneous, zero)
    quality["all_symbols"] = {
        "simultaneous_zero_trade_minutes": len(simultaneous),
        "confirmed_suspension_2021_03_02": "https://www.binance.com/en/support/announcement/detail/dc264763bd3249b3a5b89289bc1105b4",
        "confirmed_reopening_2021_03_02": "https://www.binance.com/en/support/announcement/detail/af3fcae64c61481dbb3c7c663d90adf2",
    }
    archive.save_json(root / "quality_1m.json", quality)
    archive.save_json(path, coverage)
    return quality


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=10)
    audit(parser.parse_args().workers)
