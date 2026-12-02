"""Reconcile native 5m candles with actual exchange trades on every disputed date."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import pandas as pd

from research.intraday_history import archive as ar
from research.intraday_history.archive_quality import group_trades
from research.intraday_history.archive_repair import disputed_days, matches
from research.intraday_history.native_five import FIELDS, STEP


def read_day_tape(symbol, day):
    cache = ar.BASE / symbol / "raw_minute_checks"
    path, evidence = ar.get_zip(symbol, "trades", "1m", day)
    if not path or not evidence["official_sha256"]:
        return None, None, evidence
    cached, info = cache / f"{day}.parquet", cache / f"{day}.json"
    if cached.exists() and info.exists():
        return pd.read_parquet(cached), json.loads(info.read_text()), evidence
    minute, ids = group_trades(path, with_ids=True)
    return minute, ids, evidence


def check_day(symbol, day, original, *, minutes=5):
    if minutes not in (5, 15):
        raise ValueError("Expected 5m or 15m native archive")
    interval = f"{minutes}m"
    step = minutes * 60_000
    try:
        minute, ids, src = read_day_tape(symbol, day)
    except ValueError as exc:
        return {}, {
            "day": day,
            "sources": [],
            "changed": {},
            "unresolved": [f"Individual tape failed validation: {exc}"],
        }
    report = {"day": day, "sources": [src], "changed": {}, "unresolved": []}
    if minute is None:
        report["unresolved"] = ["Checksummed individual-trade tape missing"]
        return {}, report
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
    lower = ar.ms(pd.Timestamp(day, tz="UTC"))
    native = original.loc[lower : lower + ar.DAY - 1]
    if not tape.index.isin(native.index).all():
        raise ValueError(f"Trades outside native listing or file date: {symbol} {day}")
    source_for = {}
    bad = tape.index[~matches(native.reindex(tape.index), tape)]
    # True inactivity requires immediate consecutive raw IDs around the empty native bar.
    quiet = native.index.difference(tape.index)
    for t in quiet:
        overlaps_id_gap = any(
            before < t + step and after >= t for _, _, before, after in ids["id_gaps"]
        )
        bracketed = ids["first_trade_ms"] < t and ids["last_trade_ms"] >= t + step
        if native.at[t, "trades"] or overlaps_id_gap or not bracketed:
            report["unresolved"].append(
                [int(t), "Activity on candle or no consecutive bracketing trade IDs"]
            )
    report.update(
        individual_trades=ids["trade_count"],
        native_interval=interval,
        untraded_native_bars=len(quiet),
        monthly_disagrees=len(bad),
    )
    staged = {}
    for source in (f"daily_{interval}", f"rest_{interval}"):
        if not len(bad):
            break
        if source == f"daily_{interval}":
            path, ref = ar.get_zip(symbol, "klines", interval, day)
            report["sources"].append(ref)
            if not path or not ref["official_sha256"]:
                continue
            rows = ar.read_bars(ar.read_zip(path, ar.KLINE_COLUMNS))
        else:
            records, ref = ar.historical_json(
                "/fapi/v1/klines",
                {
                    "symbol": symbol,
                    "interval": interval,
                    "startTime": lower,
                    "endTime": lower + ar.DAY - 1,
                    "limit": 1000,
                },
            )
            report["sources"].append(ref)
            rows = ar.read_bars(pd.DataFrame(records, columns=ar.KLINE_COLUMNS))
        alternate = rows.set_index("open_ms")
        if not alternate.index.is_unique:
            raise ValueError(f"Duplicate native candles in {ref}")
        accepted = matches(alternate.reindex(bad), tape.loc[bad])
        for t in accepted.index[accepted]:
            staged[int(t)] = alternate.loc[t, FIELDS].to_dict()
            source_for[str(t)] = source
        bad = accepted.index[~accepted]
    report["changed"] = source_for
    report["unresolved"].extend(
        [int(t), "Every published native candle disagrees with trade tape"] for t in bad
    )
    return staged, report


def run(final):
    coverage = json.loads((ar.BASE / "coverage_5m.json").read_text())
    original_cross = json.loads((ar.BASE / "cross_1m_original_5m.json").read_text())
    accepted = {}
    for sym in ar.SYMBOLS:
        path = ar.BASE / sym / "bars_5m.parquet"
        five = pd.read_parquet(path).set_index("open_ms")
        minutes = pd.read_parquet(
            ar.BASE / sym / "bars.parquet", columns=["open_ms", "trades"]
        ).set_index("open_ms")
        dates = set(disputed_days(sym, minutes))
        dates.update(
            pd.to_datetime(five.index[five.trades.eq(0)], unit="ms", utc=True).strftime("%Y-%m-%d")
        )
        peer_hash = original_cross[sym]["minute_sha256"]
        if final:
            evidence = json.loads((ar.BASE / "validated_1m.json").read_text())[sym]
            days_checked = json.loads((ar.BASE / evidence["provenance_path"]).read_text())
            dates.update(x["period"] for x in days_checked)
            # Compare against the independently audited minute data, including its known corrections.
            peer_hash = ar.file_sha(ar.BASE / evidence["parquet_path"])
            if peer_hash != evidence["parquet_sha256"]:
                raise ValueError(
                    f"Minute validation has changed during cross-resolution audit: {sym}"
                )
            peer = pd.read_parquet(ar.BASE / evidence["parquet_path"]).set_index("open_ms")
            peer = peer[peer.trades.gt(0)]
            peer = peer.groupby(peer.index // STEP * STEP).agg(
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
            active = five[five.trades.gt(0)]
            ix = peer.index.union(active.index)
            diff = ~matches(active.reindex(ix), peer.reindex(ix))
            dates.update(pd.to_datetime(diff.index[diff], unit="ms", utc=True).strftime("%Y-%m-%d"))
        if (
            ar.file_sha(path) != coverage[sym]["parquet_sha256"]
            or ar.file_sha(path) != original_cross[sym]["five_sha256"]
        ):
            raise ValueError("Different 5m archive from the cross-resolution audit")
        corrected = five.copy()
        reports = []
        with ThreadPoolExecutor(max_workers=3) as pool:
            for change, report in pool.map(partial(check_day, sym, original=five), sorted(dates)):
                for t, vals in change.items():
                    corrected.loc[t, FIELDS] = [vals[k] for k in FIELDS]
                reports.append(report)
        issue_count = sum(len(r["unresolved"]) for r in reports)
        out = ar.BASE / sym / "bars_5m_verified.parquet"
        corrected.reset_index()[ar.COLS].to_parquet(out, index=False, compression="zstd")
        findings = ar.BASE / sym / "native_5m_reconciliation.json"
        ar.save_json(findings, reports)
        good = bool(not issue_count and coverage[sym]["complete_grid"])
        accepted[sym] = {
            "admissible": good,
            "native_only_admissible": good,
            "reason": "Disputed days verified with individual prints and published native alternatives"
            if good
            else f"{issue_count} unresolved candles or sources",
            "parquet_sha256": ar.file_sha(out),
            "parquet_path": out.relative_to(ar.BASE).as_posix(),
            "provenance_path": findings.relative_to(ar.BASE).as_posix(),
            "provenance_sha256": ar.file_sha(findings),
            "comparison_minute_sha256": peer_hash,
            "verified_days": len(dates),
            "unresolved": issue_count,
            "native_replacements": sum(len(x["changed"]) for x in reports),
        }
        print(sym, "final" if final else "preliminary", accepted[sym], flush=True)
    ar.save_json(
        ar.BASE / ("validated_5m.json" if final else "preliminary_validation_5m.json"), accepted
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final", action="store_true")
    run(parser.parse_args().final)
