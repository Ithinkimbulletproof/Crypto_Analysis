"""Cross-check every exchange-published zero-trade 1m kline against USD-M aggregate trades."""

import argparse
import json
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from research.intraday_history import archive as ar

HERE = Path(__file__).resolve().parent
MIN = 60_000


def tape_frame(path):
    with zipfile.ZipFile(path) as zf:
        [member] = zf.namelist()
        with zf.open(member) as file:
            header = not file.read(1).isdigit()
        with zf.open(member) as file:
            # USD-M columns: aggregate ID, price, quantity, first ID, last ID, time, maker.
            frame = pd.read_csv(
                file, header=0 if header else None, usecols=[0, 3, 4, 5], dtype="int64"
            )
    frame.columns = ["agg_id", "first_id", "last_id", "time"]
    return frame


def edges(frame, begin, end):
    times = frame.time.to_numpy()
    inside = (times >= begin) & (times < end)
    prior = frame.loc[times < begin]
    later = frame.loc[times >= end]
    result = {
        "start_utc": ar.iso(begin),
        "end_exclusive_utc": ar.iso(end),
        "minutes": (end - begin) // MIN,
        "aggregates_inside": int(inside.sum()),
        "minutes_with_prints": int(np.unique(times[inside] // MIN).size),
        "first_print_inside": ar.iso(int(times[inside].min())) if inside.any() else None,
    }
    if not len(prior) or not len(later):
        return {**result, "status": "needs_adjacent_file"}
    before = prior.iloc[-1]
    after = later.iloc[0]
    a = int(after.agg_id - before.agg_id)
    raw = int(after.first_id - before.last_id)
    return {
        **result,
        "previous": [ar.iso(before.time), int(before.agg_id), int(before.last_id)],
        "next": [ar.iso(after.time), int(after.agg_id), int(after.first_id)],
        "delta_aggregate_id": a,
        "delta_trade_id": raw,
        "status": (
            "prints_conflict" if inside.any() else "confirmed" if a == 1 and raw == 1 else "id_gap"
        ),
    }


def check_day(symbol, date, runs):
    path, evidence = ar.get_zip(symbol, "aggTrades", "", date)
    if not path:
        return {"symbol": symbol, "date": date, "source": evidence, "status": "source_unavailable"}
    frame = tape_frame(path)
    if not len(frame):
        return {"symbol": symbol, "date": date, "source": evidence, "status": "empty_file"}
    first, last = int(frame.time.iloc[0]), int(frame.time.iloc[-1])
    ordered = bool(frame.time.is_monotonic_increasing and frame.agg_id.is_monotonic_increasing)
    day_grid = ar.iso(first)[:10] == date == ar.iso(last)[:10]
    intervals = [edges(frame, x, y) for x, y in runs]
    statuses = sorted({row["status"] for row in intervals})
    status = "confirmed" if statuses == ["confirmed"] else ",".join(statuses)
    full_ids = bool((np.diff(frame.agg_id) == 1).all())
    if not ordered or not day_grid or not full_ids or not evidence["official_sha256"]:
        status = "unverified_file_continuity_or_checksum"
    return {
        "symbol": symbol,
        "date": date,
        "source": evidence,
        "status": status,
        "aggregates": len(frame),
        "first_time_utc": ar.iso(first),
        "last_time_utc": ar.iso(last),
        "first_agg_id": int(frame.agg_id.iloc[0]),
        "last_agg_id": int(frame.agg_id.iloc[-1]),
        "all_aggregate_ids_consecutive": full_ids,
        "ordered": ordered,
        "within_day": day_grid,
        "intervals": intervals,
    }


def run(workers):
    targets = []
    for symbol in ar.SYMBOLS:
        native = pd.read_parquet(ar.BASE / symbol / "bars.parquet", columns=["open_ms", "trades"])
        zero = native.loc[native.trades == 0, "open_ms"].to_numpy()
        daily = {}
        for x, y in ar.ranges(zero, MIN):
            date = ar.iso(x)[:10]
            if date != ar.iso(y)[:10] or x % ar.DAY == 0:
                raise ValueError("Checking this interval requires adjacent tape dates")
            daily.setdefault(date, []).append((x, y))
        targets.extend((symbol, date, runs) for date, runs in daily.items())
    priority = ["2023-11-10", "2025-01-29", "2024-10-28"]
    targets.sort(
        key=lambda item: (
            priority.index(item[1]) if item[1] in priority else len(priority),
            item[:2],
        )
    )
    checked = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(check_day, *args): args[:2] for args in targets}
        for future in as_completed(futures):
            sym, date = futures[future]
            result = future.result()
            checked.append(result)
            print(sym, date, result["status"], len(checked), "/", len(targets), flush=True)
            if result["status"] != "confirmed":
                print(
                    [
                        (x["start_utc"], x["status"], x["aggregates_inside"])
                        for x in result.get("intervals", [])
                        if x["status"] != "confirmed"
                    ],
                    flush=True,
                )
    checked.sort(key=lambda d: (d["symbol"], d["date"]))
    report = {
        "format": "brackets: [trade time UTC, aggregate ID, raw trade ID nearest pause]",
        "source_doc": "https://github.com/binance/binance-public-data",
        "symbol_days": len(checked),
        "all_confirmed": all(d["status"] == "confirmed" for d in checked),
        "by_day": checked,
    }
    totals = {}
    for symbol in ar.SYMBOLS:
        days = [day for day in checked if day["symbol"] == symbol]
        intervals = [interval for day in days for interval in day.get("intervals", [])]
        totals[symbol] = {
            "days": len(days),
            "zero_minutes_in_kline_source": sum(i["minutes"] for i in intervals),
            "minutes_with_actual_prints": sum(i["minutes_with_prints"] for i in intervals),
            "independently_bracketed_empty_minutes": sum(
                i["minutes"] for i in intervals if i["status"] == "confirmed"
            ),
            "aggregate_prints_inside": sum(i["aggregates_inside"] for i in intervals),
            "all_daily_checksums_and_aggregate_sequences": all(
                d["source"].get("official_sha256") and d.get("all_aggregate_ids_consecutive")
                for d in days
            ),
        }
    report["totals"] = totals
    ar.save_json(HERE / "zero_trade_result.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "by_day"}), flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", default=4, type=int, choices=range(1, 7))
    args = parser.parse_args()
    run(args.workers)
