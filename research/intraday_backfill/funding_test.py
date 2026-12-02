"""Frozen F1 calendar test. Run python -m research.intraday_backfill.funding_test."""

import csv
import hashlib
import json
import math
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from statistics import fmean

from . import market

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data" / "intraday_funding"
MINUTE = 60_000
EIGHT_HOURS = 480 * MINUTE
DAY = 3 * EIGHT_HOURS
START = int(datetime(2026, 9, 1, tzinfo=UTC).timestamp()) * 1000
END = int(datetime(2026, 12, 1, tzinfo=UTC).timestamp()) * 1000
FEE = 0.00055
SPREAD = 0.0001
SLIPPAGE = 0.0002
Z = 2.1585


def signal(premium_bars, time_ms):
    values = [premium_bars.get(time_ms - i * MINUTE) for i in (20, 15, 10)]
    if any(value is None for value in values):
        return None
    premium = sum(Decimal(str(value.close)) for value in values) / 3
    side = int(premium < 0) - int(premium > 0)
    return side, float(premium)


def pnl(side, entry, exit_price, funding_per_unit, spread, slip):
    fill_in = entry * (1 + side * (spread + slip))
    fill_out = exit_price * (1 - side * (spread + slip))
    scale = 10000 / fill_in
    gross = side * (exit_price - entry) * scale
    spread_cost = spread * (entry + exit_price) * scale
    slip_cost = slip * (entry + exit_price) * scale
    fee = FEE * (fill_in + fill_out) * scale
    funding = funding_per_unit * scale
    net = gross - spread_cost - slip_cost - fee + funding
    return {
        "gross": gross,
        "fee": fee,
        "spread": spread_cost,
        "slippage": slip_cost,
        "funding": funding,
        "net": net,
    }


def backtest_symbol(symbol, start, end, quotes, premiums, rates, mark_at):
    counts = Counter()
    rows = []
    times = sorted(rates)
    for t in range(start, end, EIGHT_HOURS):
        counts["calendar_slots"] += 1
        entry_t, exit_t = t + MINUTE, t + 31 * MINUTE
        idea = signal(premiums, t)
        entry_bar, exit_bar = quotes.get(entry_t), quotes.get(exit_t)
        if idea is None or entry_bar is None or exit_bar is None:
            counts["missing_bars"] += 1
            continue
        counts["complete_slots"] += 1
        ix = bisect_left(times, t)
        if ix < 2 or times[ix - 2 : ix] != [t - 2 * EIGHT_HOURS, t - EIGHT_HOURS]:
            counts["skip_prior_schedule"] += 1
            continue
        if t not in rates:
            counts["predicted_settlement_absent"] += 1
        side, premium = idea
        if not side:
            counts["skip_zero_signal"] += 1
            continue
        crossed = times[bisect_right(times, entry_t) : bisect_right(times, exit_t)]
        funding_per_unit = 0.0
        for ts in crossed:
            mark = mark_at(ts)
            if not mark or ts % MINUTE:
                counts["missing_settlement_mark"] += 1
                break
            funding_per_unit -= side * rates[ts] * mark
        else:
            principal = pnl(side, entry_bar.open, exit_bar.open, funding_per_unit, SPREAD, SLIPPAGE)
            fee_only = pnl(side, entry_bar.open, exit_bar.open, funding_per_unit, 0, 0)
            best_entry = entry_bar.low if side > 0 else entry_bar.high
            best_exit = exit_bar.high if side > 0 else exit_bar.low
            best = pnl(side, best_entry, best_exit, funding_per_unit, 0, 0)
            rows.append(
                {
                    "symbol": symbol,
                    "settlement_utc": datetime.fromtimestamp(t / 1000, UTC).isoformat(),
                    "entry_t": entry_t,
                    "exit_t": exit_t,
                    "side": side,
                    "premium_signal": premium,
                    "reference_entry": entry_bar.open,
                    "reference_exit": exit_bar.open,
                    "crossed_settlements": len(crossed),
                    **principal,
                    "fee_only": fee_only["net"],
                    "minute_extremes": best["net"],
                }
            )
    return rows, counts


def clustered(rows, metric):
    if not rows:
        return {"mean": None, "se": None, "lower": None, "upper": None}
    mu = fmean(r[metric] for r in rows)
    days = defaultdict(float)
    for r in rows:
        days[r["entry_t"] // DAY] += r[metric] - mu
    d = len(days)
    se = math.sqrt(d / (d - 1) * sum(x * x for x in days.values())) / len(rows) if d >= 2 else None
    return {
        "mean": mu,
        "se": se,
        "lower": mu - Z * se if se is not None else None,
        "upper": mu + Z * se if se is not None else None,
    }


def summarize(rows, counts):
    n = len(rows)
    days = len({r["entry_t"] // DAY for r in rows})
    net = clustered(rows, "net")
    if (
        counts["calendar_slots"] == 0
        or counts["complete_slots"] < 0.95 * counts["calendar_slots"]
        or n < 200
        or days < 30
        or counts["missing_settlement_mark"]
    ):
        verdict = "insufficient_data"
    elif net["mean"] >= 5 and net["lower"] > 0:
        verdict = "passes_price_proxy_requires_executable_quotes"
    elif net["upper"] < 5:
        verdict = "excluded_minimum_5bps_under_model"
    else:
        verdict = "useful_effect_not_established"
    return {
        "verdict": verdict,
        "counts": dict(counts),
        "trades": n,
        "entry_days": days,
        "sides": dict(Counter("long" if r["side"] == 1 else "short" for r in rows)),
        "symbol_trades": dict(Counter(r["symbol"] for r in rows)),
        "funding_crossings": sum(r["crossed_settlements"] for r in rows),
        "mean_bps": {
            k: fmean(r[k] for r in rows) if n else None
            for k in ("gross", "fee", "spread", "slippage", "funding", "net")
        },
        "day_clustered_bps": {
            k: clustered(rows, k) for k in ("net", "fee_only", "minute_extremes")
        },
        "fixed_notional_net_usdt": math.fsum(r["net"] * 300 / 10000 for r in rows),
    }


def digest_file(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def main():
    rows, counts = [], Counter()
    input_hash = hashlib.sha256()
    source_counts = {}
    for symbol in market.SYMBOLS:
        quotes = market.bars(symbol, START - DAY, END, "trade", 1)
        premiums = market.bars(symbol, START - DAY, END, "premium", 5)
        rates = market.funding_history(symbol, START - DAY, END)
        source_counts[symbol] = {
            "trade_1m": len(quotes),
            "premium_5m": len(premiums),
            "rates": len(rates),
        }
        for kind, data in (("trade", quotes), ("premium", premiums), ("funding", rates)):
            input_hash.update(f"{symbol}/{kind}\n".encode())
            for t, row in sorted(data.items()):
                nums = [row] if kind == "funding" else [row.open, row.high, row.low, row.close]
                input_hash.update(json.dumps([t, *nums], separators=(",", ":")).encode() + b"\n")

        def mark_at(ts, symbol=symbol):
            mark = market.bars(symbol, ts, ts + MINUTE, "mark", 1).get(ts)
            if mark:
                input_hash.update(f"{symbol}/settlement_mark/{ts}/{mark.open}\n".encode())
                return mark.open
            return None

        trades, stats = backtest_symbol(symbol, START, END, quotes, premiums, rates, mark_at)
        rows.extend(trades)
        counts.update(stats)
    rows.sort(key=lambda row: (row["entry_t"], row["symbol"]))
    DATA.mkdir(exist_ok=True, parents=True)
    if rows:
        with (DATA / "funding_f1_trades.csv").open("w", encoding="utf-8", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    summary = {
        "protocol": "F1",
        "period_utc_inclusive": ["2026-09-01", "2026-11-30"],
        "symbols": list(market.SYMBOLS),
        "protocol_sha256": digest_file(HERE / "funding_protocol.md"),
        "calculator_sha256": digest_file(Path(__file__)),
        "source_rows": source_counts,
        "source_ohlc_rates_sha256": input_hash.hexdigest(),
        **summarize(rows, counts),
    }
    result = json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)
    (HERE / "funding_result.json").write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
