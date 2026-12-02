"""Audit the SOLUSDT August 29, 2025 outage in three exchange-published trade files."""

import json
from pathlib import Path

from research.intraday_history import archive as ar
from research.intraday_history.daily_reference import read_rows
from research.intraday_history.tape_witness import AGG, MIN, RAW, month_trade_day, records

SYMBOL = "SOLUSDT"
DAY = "2025-08-29"
RESTART = 1756449420000
FIRST = 2619828616
LAST = 2619828620


def examine():
    daily, dr = ar.get_zip(SYMBOL, "trades", "1m", DAY)
    agg, ag = ar.get_zip(SYMBOL, "aggTrades", "1m", DAY)
    klines, kr = ar.get_zip(SYMBOL, "klines", "1m", DAY)
    if not all(s.get("official_sha256") for s in [dr, ag, kr]):
        raise ValueError("Missing exchange-published daily SHA256")
    monthly, mr = month_trade_day(SYMBOL, DAY)
    minutes = range(RESTART // MIN - 20, RESTART // MIN + 1)
    bars = read_rows(klines)
    grouped = records(agg, AGG, minutes)
    match = grouped[(grouped["first"] == FIRST) & (grouped["last"] == LAST)]
    if len(match) != 1:
        raise ValueError("Expected one archivally identified aggregate")
    grouped_minute = grouped[grouped.time // MIN == RESTART // MIN]
    report = {
        "symbol": SYMBOL,
        "day": DAY,
        "sources": {"daily": dr, "agg": ag, "monthly": mr, "kline": kr},
        "aggregate": json.loads(match.to_json(orient="records"))[0],
        "aggressive_side": "sell" if bool(match.maker.iloc[0]) else "buy",
        "old_trades_rest_limit": "Binance documents a one-month lookup limit for /fapi/v1/historicalTrades.",
        "rest_reference": "https://developers.binance.com/docs/derivatives/usds-margined-futures/market-data/rest-api/Old-Trades-Lookup",
        "aggregate_restart_minute_base_volume": round(float(grouped_minute.qty.sum()), 8),
        "kline_restart_minute": json.loads(bars.loc[RESTART].to_json()),
        "empty_kline_minutes_before_restart": int(
            (bars.loc[RESTART - 19 * MIN : RESTART - MIN].trades == 0).sum()
        ),
    }
    for label, path in [("daily", daily), ("monthly", monthly)]:
        tape = records(path, RAW, minutes)
        group = tape[tape.id.between(FIRST, LAST)]
        minute = tape[tape.time // MIN == RESTART // MIN]
        report[label] = {
            "individual_records_in_aggregate": json.loads(group.to_json(orient="records")),
            "absent_ids": sorted(set(range(FIRST, LAST + 1)) - set(group.id)),
            "unmatched_aggregate_quantity": round(float(match.qty.iloc[0] - group.qty.sum()), 8),
            "unmatched_aggregate_usdt": round(
                float((match.qty.iloc[0] - group.qty.sum()) * match.price.iloc[0]), 8
            ),
            "restart_minute": {
                "open": float(minute.price.iloc[0]),
                "close": float(minute.price.iloc[-1]),
                "trades": len(minute),
                "base_volume": round(float(minute.qty.sum()), 8),
                "quote_volume": round(float(minute.quote.sum()), 8),
                "taker_buy_quantity": round(float(minute.loc[~minute.maker, "qty"].sum()), 8),
            },
            "prints_in_19_prior_minutes": int(
                (tape.time.between(RESTART - 19 * MIN, RESTART - 1)).sum()
            ),
        }
    report["confirmed_by_individual_archives"] = all(
        not report[label]["absent_ids"] and report[label]["unmatched_aggregate_quantity"] == 0
        for label in ("daily", "monthly")
    )
    ar.save_json(Path(__file__).with_name("sol_trade_gap.json"), report)
    print({s: v["absent_ids"] for s, v in report.items() if s in ["daily", "monthly"]})


if __name__ == "__main__":
    examine()
