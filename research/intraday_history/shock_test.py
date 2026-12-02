"""Run the historical price/turnover tests C and D specified in shock_protocol.md."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from research.intraday_backfill.funding_test import pnl

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data" / "intraday_history"
STEP = 900_000
HOUR = 4 * STEP
DAY = 24 * HOUR
START = pd.Timestamp("2019-12-01", tz="UTC").value // 1_000_000
SPLIT = pd.Timestamp("2024-12-01", tz="UTC").value // 1_000_000
END = pd.Timestamp("2026-12-01", tz="UTC").value // 1_000_000
SYMBOLS = ("BTCUSDT", "ETHUSDT", "SOLUSDT")


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_file(path, expected):
    if sha256(path) != expected:
        raise ValueError(f"Archive digest changed: {path}")


def checked_bars(path, digest, start, step):
    verify_file(path, digest)
    bars = pd.read_parquet(path, columns=["open_ms", "open", "close", "quote_volume"])
    if not np.array_equal(bars.open_ms.values, np.arange(start, END, step)):
        raise ValueError(f"Missing or unordered original bars: {path}")
    if (
        not np.isfinite(bars).all().all()
        or (bars[["open", "close"]] <= 0).any().any()
        or (bars.quote_volume < 0).any()
    ):
        raise ValueError(f"Invalid original prices/turnover: {path}")
    if step == STEP:
        return bars
    # Published zero-trade minutes have a reference price but cannot supply an execution.
    group = bars.open_ms // STEP * STEP
    bars.loc[bars.quote_volume == 0, ["open", "close"]] = np.nan
    result = bars.groupby(group, sort=False).agg(
        open=("open", "first"),
        close=("close", "last"),
        quote_volume=("quote_volume", "sum"),
        size=("open_ms", "size"),
    )
    return result[result["size"] == STEP // step].drop(columns="size").reset_index()


def event_features(bars):
    b = bars.set_index("open_ms")
    body = b.close - b.open
    size = (body / b.open).abs()
    # A zero-trade bar contributes zero movement, as recorded by the exchange.
    size = size.where(b.quote_volume > 0, 0.0)
    median_size = size.rolling(96).median().shift(1)
    median_volume = b.quote_volume.rolling(96).median().shift(1)
    impulse = (
        (b.index % HOUR == 2 * STEP)
        & (median_size > 0)
        & (median_volume > 0)
        & (size >= 1.5 * median_size)
        & (b.quote_volume >= 1.5 * median_volume)
        & (b.quote_volume.shift(-1) > 0)
    )
    # A forecast ends with the confirmation bar; future prices first enter in executions().
    side = np.sign(body[impulse]).astype(int)
    retrace = -side * (b.close.shift(-1)[impulse] - b.close[impulse]) / body[impulse].abs()
    return pd.DataFrame(
        {
            "decision_ms": side.index + 2 * STEP,
            "side": side.values,
            "r": retrace.values,
            "v": (size[impulse] / median_size[impulse]).values,
        }
    )


def executions(events, bars, funding):
    book = bars.set_index("open_ms")
    events = events.loc[events.decision_ms + 3 * STEP <= book.index[-1]].copy()
    events["entry_ms"] = events.decision_ms + STEP
    events["exit_ms"] = events.decision_ms + 3 * STEP
    for price, clock in [("entry", "entry_ms"), ("exit", "exit_ms")]:
        at = book.reindex(events[clock])
        events[price] = at.open.where(at.quote_volume > 0).values
    # The first print may be anywhere in its candle. Published Binance settlements can
    # fall a few ms after the hour. The open-ended exit candle excludes that hour.
    before = np.searchsorted(funding, events.entry_ms, side="left")
    after = np.searchsorted(funding, events.exit_ms + STEP, side="left")
    if (before != after).any():
        raise ValueError("A settlement may fall inside the holding interval")
    base = pnl(events.side, events.entry, events.exit, 0.0, 0.0001, 0.0002)
    for key, value in base.items():
        events[key] = value
    events["fee_only"] = pnl(events.side, events.entry, events.exit, 0.0, 0, 0)["net"]
    events["stress"] = pnl(events.side, events.entry, events.exit, 0.0, 0.0002, 0.0004)["net"]
    return events


def features(rows):
    return np.column_stack((np.clip(rows.r, -4, 4), np.clip(np.log(rows.v), 0, 3)))


def fit(rows):
    train = rows[(rows.exit_ms + STEP <= SPLIT) & rows.net.notna()]
    if len(train) < 3:
        raise ValueError("Insufficient pre-split training observations")
    x = features(train)
    center, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale == 0] = 1.0
    x = (x - center) / scale
    y = train.net.values
    slopes = np.linalg.solve(
        x.T @ x / len(x) + 0.1 * np.eye(x.shape[1]), x.T @ (y - y.mean()) / len(x)
    )
    return {
        "n_train": len(y),
        "latest_train_exit_bar_ms": int(train.exit_ms.max()),
        "center": center.tolist(),
        "scale": scale.tolist(),
        "intercept": float(y.mean()),
        "beta": slopes.tolist(),
    }


def predict(rows, model):
    x = (features(rows) - model["center"]) / model["scale"]
    return model["intercept"] + x @ model["beta"]


def metrics(rows):
    filled = rows[rows.net.notna()]
    n = len(filled)
    stats = {
        "signals": len(rows),
        "missing_entry": int(rows.entry.isna().sum()),
        "missing_exit_after_entry": int((rows.entry.notna() & rows.exit.isna()).sum()),
        "trades": n,
    }
    if not n:
        return {**stats, "decision": "no_fills" if len(rows) else "no_signals"}
    days = filled.entry_ms // DAY
    week = (days + 3) // 7  # 1970-01-01 was a Thursday.
    mean = filled.net.mean()
    residual = (filled.net - mean).groupby(week).sum()
    w = len(residual)
    ci = 2.576 * np.sqrt(w / (w - 1) * (residual**2).sum()) / n if w >= 2 else None
    lo, hi = (mean - ci, mean + ci) if ci is not None else (None, None)
    verdict = "inconclusive"
    if stats["missing_exit_after_entry"] or stats["missing_entry"]:
        verdict = "unpriced_signals"
    elif n < 200 or days.nunique() < 30 or w < 12:
        verdict = "insufficient"
    elif mean >= 5 and lo > 0:
        verdict = "candidate"
    elif hi < 5:
        verdict = "useful_effect_excluded"
    return {
        **stats,
        "days": int(days.nunique()),
        "weeks": w,
        "mean_bp": float(mean),
        "lo_bp": lo,
        "hi_bp": hi,
        "decision": verdict,
        **{
            k: float(filled[k].mean())
            for k in ["gross", "fee", "spread", "slippage", "funding", "fee_only", "stress"]
        },
        "fixed_300_net_usdt": float(filled.net.sum() * 300 / 10_000),
    }


def describe(rows):
    chosen = rows.r <= 0.25
    return {
        "c": metrics(rows[chosen]),
        "d": metrics(rows[rows.predicted >= 5]),
        "all_events": metrics(rows),
        "other_retracement": metrics(rows[~chosen]),
        "prediction_min_max": [float(rows.predicted.min()), float(rows.predicted.max())]
        if len(rows)
        else None,
    }


def binance_source(symbol):
    # The original monthly files can contain valid-looking, false zero-trade candles.
    # A regular time grid or an exchange checksum alone does not admit that file.
    for minutes in (1, 5, 15):
        for filename in (f"validated_cd_{minutes}m.json", f"validated_{minutes}m.json"):
            path = DATA / filename
            if path.is_file():
                report = json.loads(path.read_text(encoding="utf8"))
                if set(report) != set(SYMBOLS):
                    raise ValueError(f"Incomplete verification report: {path}")
                rec = report[symbol]
                if minutes == 1 and rec.get("daily_check_sha256") != sha256(
                    DATA / "daily_reference" / "summary.json"
                ):
                    continue
                if rec["admissible"] is True:
                    return minutes, rec
    return None


def load_market(venue, symbol, quality):
    root = (DATA / "bybit" if venue == "bybit" else DATA) / symbol
    if venue == "bybit":
        if (
            not quality["qualified"]
            or not quality["funding"]["qualified"]
            or not quality.get("eligible_first_print_turnover", False)
        ):
            return None
        first = pd.Timestamp(quality["first_recorded_trade_utc"]).value // 1_000_000
        start = max(START, first // STEP * STEP)
        if start != quality["expected_start_ms"] or quality["expected_end_exclusive_ms"] != END:
            raise ValueError("Invalid Bybit bounds")
        bars = checked_bars(root / "bars15.parquet", quality["bars_sha256"], start, STEP)
        verify_file(root / "funding.parquet", quality["funding_sha256"])
    else:
        source = binance_source(symbol)
        if not source or not quality["channels"]["funding_settlements_rates"]:
            return None
        minutes, evidence = source
        step = minutes * 60_000
        first = pd.Timestamp(quality["first_traded_minute_utc"]).value // 1_000_000
        verify_file(root / "funding.parquet", quality["funding"]["parquet_sha256"])
        bars = checked_bars(
            DATA / evidence["parquet_path"],
            evidence["parquet_sha256"],
            max(START, first // step * step),
            step,
        )
    rates = pd.read_parquet(root / "funding.parquet", columns=["funding_ms", "rate"])
    times = rates.funding_ms.to_numpy()
    if (
        len(times) != quality["funding"]["rows"]
        or not np.isfinite(rates).all().all()
        or (np.diff(times) <= 0).any()
    ):
        raise ValueError("Invalid funding ledger")
    return executions(event_features(bars), bars, times)


def main():
    binance = json.loads((DATA / "coverage_1m.json").read_text(encoding="utf8"))
    bybit = json.loads((DATA / "bybit" / "manifest.json").read_text(encoding="utf8"))["symbols"]
    markets = {}
    for venue, source in [("bybit", bybit), ("binance", binance)]:
        for sym in SYMBOLS:
            events = load_market(venue, sym, source[sym])
            if events is not None:
                markets[f"{venue}/{sym}"] = events
    primary = "bybit/BTCUSDT" if "bybit/BTCUSDT" in markets else "binance/BTCUSDT"
    result = {
        "primary": None,
        "markets": {},
        "protocol_sha256": sha256(HERE / "shock_protocol.md"),
        "code_sha256": sha256(Path(__file__)),
        "cutoff_ms": SPLIT,
        "binance_sources": {sym: binance_source(sym) for sym in SYMBOLS},
    }
    output = HERE / "shock_results.json"
    if primary not in markets:
        result["status"] = "no_admissible_primary"
        output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
        return
    model = fit(markets[primary])
    result.update(primary=primary, model=model, status="evaluated")
    (DATA / "events").mkdir(exist_ok=True)
    for name, rows in markets.items():
        rows["predicted"] = predict(rows, model)
        ledger = DATA / "events" / (name.replace("/", "_") + "_cd.parquet")
        rows["rule_c_entry"] = rows.r <= 0.25
        rows["rule_d_entry"] = rows.predicted >= 5
        rows.to_parquet(ledger, index=False)
        check = rows[rows.decision_ms >= SPLIT]
        year = pd.to_datetime(rows.decision_ms, unit="ms", utc=True).dt.year
        result["markets"][name] = {
            "ledger_sha256": sha256(ledger),
            "holdout": describe(check),
            "year": {str(y): describe(g) for y, g in rows.groupby(year)},
        }
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
