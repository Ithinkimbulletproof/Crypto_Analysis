"""Offline historical screening. See liquidation_protocol.md for the sampling rule."""

import argparse
import hashlib
import heapq
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from intraday.broker import Broker
from intraday.report import trade_metrics
from intraday.strategy import Strategy
from research.intraday_backfill.hft_archive import BASE, SYMBOLS, enough_liquidations, sample_hours
from research.intraday_backfill.l2_replay import book_events
from research.intraday_backfill.market import funding_history

OUTPUT = BASE.parent / "liquidation_results"
STEP = {"BTCUSDT": 0.001, "ETHUSDT": 0.01, "SOLUSDT": 0.1}
MS = 1_000_000


def read_frame(path, columns):
    df = pq.read_table(path, columns=columns).to_pandas()
    return df.sort_values("received_time", kind="stable", ignore_index=True)


def load_flow(root, sym, kind):
    columns = ["received_time", "trade_time", "price", "quantity"]
    if kind == "trades":
        columns.extend(["trade_id", "is_buyer_maker", "order_type"])
    else:
        columns.append("side")
    df = read_frame(root / f"{sym}_{kind}.parquet", columns)
    if kind == "trades":
        df = df.drop_duplicates("trade_id", keep="first")
        side = np.where(df["is_buyer_maker"], -1, 1)
        block = df["order_type"].fillna("").str.lower().str.contains("block")
    else:
        if not df["side"].isin(["BUY", "SELL"]).all():
            raise ValueError("Unknown liquidation order side")
        side = np.where(df["side"] == "BUY", 1, -1)
        block = False
    return pd.DataFrame(
        {
            "ns": df["received_time"],
            "ts": df["trade_time"],
            "price": df["price"].astype(float),
            "qty": df["quantity"].astype(float),
            "side": side,
            "block": block,
        }
    )


def flow_windows(trades, liqs, hour):
    """Necessary conditions evaluated only on fully received prior seconds."""
    n = 3600

    def totals(df, side):
        recv = df.ns.to_numpy() // MS
        at = (recv - hour) // 1000
        lag = recv - df.ts.to_numpy()
        keep = (
            (at >= 0)
            & (at < n)
            & (lag >= 0)
            & (lag <= 2000)
            & (df.side.to_numpy() == side)
            & ~df.block.to_numpy()
        )
        value = df.price.to_numpy() * df.qty.to_numpy()
        return np.r_[0.0, np.bincount(at[keep], weights=value[keep], minlength=n).cumsum()]

    buy, sell, lb, ls = (
        totals(d, s) for d, s in ((trades, 1), (trades, -1), (liqs, 1), (liqs, -1))
    )
    # Include possible earlier candidates that consume cooldown before minute 02.
    t = np.arange(65, 48 * 60)
    b, s, lbuy, lsell = (v[t] - v[t - 5] for v in (buy, sell, lb, ls))
    base = (buy + sell)[t - 5] - (buy + sell)[t - 65]
    vol = b + s
    # Loose numerical tolerance makes this a superset; Strategy makes the decision.
    ok = (
        (base > 0)
        & (vol + 1e-5 >= np.maximum(50000, base / 4))
        & (np.maximum(b, s) + 1e-5 >= 0.8 * vol)
    )
    ok &= np.where(
        b >= s,
        (lbuy + 1e-5 >= 10000) & (lbuy + 1e-5 >= lsell),
        (lsell + 1e-5 >= 10000) & (lsell + 1e-5 >= lbuy),
    )
    return list(map(int, t[ok]))


def replay_intervals(seconds, hour):
    """Include the full warmup, decision delay, position life and delayed exit."""
    intervals = []
    for sec in seconds:
        start = hour + max(0, sec - 75) * 1000
        end = min(hour + 3_599_999, hour + (sec + 620) * 1000)
        if intervals and intervals[-1][1] >= start:
            intervals[-1] = intervals[-1][0], end
        else:
            intervals.append((start, end))
    return intervals


def envelope(kind, symbol, ts, ns, data):
    return int(ns), {
        "kind": kind,
        "symbol": symbol,
        "ts": int(ts),
        "recv": int(ns) // MS,
        "data": data,
    }


def in_intervals(df, intervals):
    recv = df.ns.to_numpy() // MS
    for start, end in intervals:
        a = np.searchsorted(recv, start)
        b = np.searchsorted(recv, end, side="right")
        yield from df.iloc[a:b].itertuples(index=False)


def flow_events(df, kind, sym, intervals):
    for r in in_intervals(df, intervals):
        yield envelope(
            kind,
            sym,
            r.ts,
            r.ns,
            {"side": r.side, "qty": r.qty, "price": r.price, "block": r.block},
        )


def tick_events(root, sym, intervals):
    mark_cols = ["mark_price", "funding_rate", "next_funding_time"]
    data = read_frame(
        root / f"{sym}_mark_price.parquet", ["received_time", "event_time", *mark_cols]
    )
    stats = read_frame(root / f"{sym}_ticker.parquet", ["received_time", "event_time"])
    # mark and ticker are two projections of one exchange topic. Forward-fill
    # fields in receipt order, including observations made before a replay interval.
    data = pd.concat([data, stats]).sort_values("received_time", kind="stable")
    data[mark_cols] = data[mark_cols].ffill()
    data = data.dropna(subset=mark_cols).drop_duplicates(
        ["received_time", "event_time"], keep="last"
    )
    data = data.rename(columns={"received_time": "ns"})
    for r in in_intervals(data, intervals):
        yield envelope(
            "ticker",
            sym,
            r.event_time,
            r.ns,
            {
                "mark": float(r.mark_price),
                "rate": float(r.funding_rate),
                "next_funding": int(r.next_funding_time),
            },
        )


def meta_events(sym, hour):
    step = STEP[sym]
    for ms in (hour, hour + 1_800_000):
        yield envelope(
            "metadata",
            sym,
            ms,
            ms * MS,
            {
                "status": "Trading",
                "qty_step": step,
                "min_qty": step,
                "min_notional": 5,
                "max_qty": 1e6,
            },
        )


def interval_starts(sym, intervals):
    for start, _ in intervals:
        yield envelope("gap", sym, start, start * MS, {"reason": "sample_warmup"})


def checked_history(sym, hour):
    # The full archived schedule is validated in main(). No intrahour settlements.
    # Release reconciliation to the broker only after its modeled publication lag.
    for offset in range(150000, 3_750_001, 30000):
        ms = hour + offset
        yield envelope(
            "health",
            sym,
            ms,
            ms * MS,
            {"reason": "funding_history_checked", "start": hour, "end": ms - 120000},
        )


def replay_day(date, h):
    root = BASE / date / h
    hour = int(datetime.fromisoformat(f"{date}T{h}:00:00+00:00").timestamp() * 1000)
    streams = []
    quality = {}
    for sym in SYMBOLS:
        status = quality[sym] = {}
        p = root / f"{sym}_liquidations.parquet"
        if not p.exists():
            status["status"] = (
                "no_liquidation_file" if p.with_suffix(".404").exists() else "missing"
            )
            continue
        status["liquidation_rows"] = pq.read_metadata(p).num_rows
        if not enough_liquidations(p):
            status["status"] = "no_liquidation_burst"
            continue
        if not (root / f"{sym}_trades.parquet").exists():
            status["status"] = "missing_trade_data"
            continue
        trades, liqs = (load_flow(root, sym, k) for k in ("trades", "liquidations"))
        seconds = flow_windows(trades, liqs, hour)
        status["necessary_seconds"] = len(seconds)
        if not seconds:
            status["status"] = "no_joint_burst"
            continue
        if any(
            not (root / f"{sym}_{k}.parquet").is_file()
            for k in ("orderbook", "ticker", "mark_price")
        ):
            status["status"] = "missing_market_data"
            continue
        intervals = replay_intervals(seconds, hour)
        status["status"] = "replayed"
        status["l2"] = {}
        status["replay_intervals"] = intervals
        streams.extend(
            (
                interval_starts(sym, intervals),
                meta_events(sym, hour),
                checked_history(sym, hour),
                flow_events(trades, "trade", sym, intervals),
                flow_events(liqs, "liquidation", sym, intervals),
                tick_events(root, sym, intervals),
                book_events(root / f"{sym}_orderbook.parquet", sym, intervals, status["l2"]),
            )
        )
    algo, broker = Strategy(), Broker()
    counts, details = Counter(), []
    channel_seconds = {sym: {"book": set(), "ticker": set(), "trade": set()} for sym in SYMBOLS}
    for _, event in heapq.merge(*streams, key=lambda x: x[0]):
        when = event["recv"] - hour
        if (
            event["kind"] in ("book", "ticker", "trade")
            and 0 <= event["recv"] - event["ts"] <= 2000
        ):
            channel_seconds[event["symbol"]][event["kind"]].add(when // 1000)
        idea, notes = algo.process(event)
        block = None if 120000 <= when < 2_880_000 else "sample_entry_window"
        logs = broker.process(event, signal=idea, entry_block_reason=block)
        for row in (*notes, *logs):
            counts[row["kind"] + "/" + row["reason"]] += 1
            if row["kind"] in ("entry", "exit", "burst", "signal", "skip"):
                details.append({"recv": event["recv"], **row})
    for sym, status in quality.items():
        if status["status"] != "replayed":
            continue
        book = status["l2"]
        seen = channel_seconds[sym]
        status["fresh_channels"] = {k: len(v) for k, v in seen.items()}
        expected = {
            s
            for a, b in status.pop("replay_intervals")
            for s in range((a - hour) // 1000, (b - hour) // 1000 + 1)
        }
        tick_ok = {t + off for t in seen["ticker"] for off in range(5)}
        status["seconds_with_recent_ticker"] = len(expected & tick_ok)
        if (
            book["missing_seed_intervals"]
            or book["covered_seconds"] < 0.95 * book["interval_seconds"]
            or not all(status["fresh_channels"].values())
            or status["seconds_with_recent_ticker"] < 0.95 * len(expected)
        ):
            status["status"] = "incomplete_book"
    return {
        "date": date,
        "hour": h,
        "quality": quality,
        "reasons": dict(counts),
        "journal": details,
        "open": list(broker.positions),
        "pending": list(broker.pending),
        "obligations": list(broker.obligations),
    }


def summarize(days):
    exits = [r for d in days for r in d["journal"] if r["kind"] == "exit"]
    quality, totals = Counter(), Counter()
    for d in days:
        totals.update(d["reasons"])
        quality.update(x["status"] for x in d["quality"].values())
    mean, active_days, se = trade_metrics(exits)
    complete = not any(d["open"] or d["obligations"] or d["pending"] for d in days)
    checked = sum(quality[k] for k in ("replayed", "no_joint_burst", "no_liquidation_burst"))
    acceptable = (
        checked >= 0.95 * quality.total() and complete and len(exits) >= 200 and active_days >= 30
    )
    if not acceptable or se is None:
        verdict = "insufficient_evidence"
    elif mean >= 5 and mean - 2.1585 * se > 0:
        verdict = "historical_screen_passed"
    elif mean + 2.1585 * se < 5:
        verdict = "useful_effect_excluded_under_model"
    else:
        verdict = "useful_effect_unconfirmed"
    return {
        "sample_days": len(days),
        "symbol_hours": quality.total(),
        "status_counts": dict(quality),
        "verified_symbol_hours_excluding_liquidation_404": checked,
        "verified_plus_no_liquidation_file": checked + quality["no_liquidation_file"],
        "verdict": verdict,
        "liquidation_rows": sum(
            s.get("liquidation_rows", 0) for d in days for s in d["quality"].values()
        ),
        "required_flow_seconds": sum(
            s.get("necessary_seconds", 0) for d in days for s in d["quality"].values()
        ),
        "reasons": dict(totals),
        "closed": len(exits),
        "entry_days": active_days,
        "settled_and_flat": complete,
        "net_bps": mean,
        "se_bps": se,
        "mean_component_bps": {
            k: (float(np.mean([1e4 * t[k] / t["notional"] for t in exits])) if exits else None)
            for k in ("gross", "spread", "slippage", "fee", "funding", "net")
        },
        "lower": mean - 2.1585 * se if se is not None else None,
        "upper": mean + 2.1585 * se if se is not None else None,
        "usd": {
            k: sum(t[k] for t in exits)
            for k in ("gross", "spread", "slippage", "fee", "funding", "net")
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    from concurrent.futures import ProcessPoolExecutor

    manifest = json.loads((BASE / "manifest.json").read_text())
    if manifest["errors"] or len(manifest["symbol_hours"]) != 180:
        raise RuntimeError("Incomplete historical download manifest")
    start, end = (
        int(datetime.fromisoformat(d).timestamp() * 1000)
        for d in ("2026-10-02T00:00:00+00:00", "2026-12-01T00:00:00+00:00")
    )
    for sym in SYMBOLS:
        rates = funding_history(sym, start, end)
        if set(rates) != set(range(start, end, 8 * 3600000)):
            raise ValueError(
                f"Unexpected Bybit funding schedule for {sym}; review possible crossings"
            )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    days = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(replay_day, d, h) for d, h in sample_hours()]
        for job in jobs:
            day = job.result()
            (OUTPUT / (day["date"] + ".json")).write_text(json.dumps(day), encoding="utf8")
            days.append(day)
    result = summarize(days)
    result["protocol_sha256"] = hashlib.sha256(
        Path(__file__).with_name("liquidation_protocol.md").read_bytes()
    ).hexdigest()
    digest = hashlib.sha256()
    # Auxiliary uptime checks for liquidation 404s are separate from trading inputs.
    for row in sorted(manifest["symbol_hours"], key=lambda r: (r["date"], r["symbol"])):
        for kind, found in sorted({"liquidations": row["liq_file"], **row["files"]}.items()):
            path = BASE / row["date"] / row["hour"] / f"{row['symbol']}_{kind}.parquet"
            digest.update(path.relative_to(BASE).as_posix().encode())
            if found:
                with path.open("rb") as f:
                    digest.update(hashlib.file_digest(f, "sha256").digest())
            else:
                digest.update(b"HTTP 404")
    result["archive_inputs_sha256"] = digest.hexdigest()
    (OUTPUT / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
