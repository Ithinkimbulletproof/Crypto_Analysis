"""Offline chronological tests of the two rules frozen in bar_protocol.md."""

import hashlib
import json
import math
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from research.intraday_backfill.funding_test import FEE, pnl

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data" / "intraday_history"
MIN = 60_000
HOUR = 60 * MIN
DAY = 24 * HOUR
BLOCK = 15 * MIN
Z = 2.576
SPREAD = 0.0001
SLIP = 0.0002
SYMBOLS = ("BTCUSDT", "ETHUSDT", "SOLUSDT")
HOLDS = {"A": 30 * MIN, "B": 15 * MIN}
COLS = ["open_ms", "open", "high", "low", "close", "quote_volume", "taker_buy_quote", "trades"]


def december(year):
    return int(datetime(year, 12, 1, tzinfo=UTC).timestamp()) * 1000


START, SPLIT, END = december(2019), december(2024), december(2026)


def iso(t):
    return datetime.fromtimestamp(int(t) / 1000, tz=UTC).isoformat()


def validate_bars(frame, step, first, end):
    """Reject an incomplete source entirely before computing signals or returns."""
    if step not in (MIN, 5 * MIN, BLOCK):
        raise ValueError("Unexpected bar interval")
    t = frame.open_ms.to_numpy()
    if not len(t) or first % step or end % step or t[0] != first or t[-1] != end - step:
        raise ValueError("File boundaries disagree with declared complete coverage")
    if len(t) != (end - first) // step or np.any(np.diff(t) != step):
        raise ValueError("Incomplete or duplicate native time grid")
    for col in COLS[1:]:
        if not np.isfinite(frame[col].to_numpy()).all():
            raise ValueError(f"Nonfinite market value: {col}")
    if (
        (frame.low <= 0).any()
        or (frame.low > frame[["open", "close"]].min(axis=1)).any()
        or (frame.high < frame[["open", "close"]].max(axis=1)).any()
    ):
        raise ValueError("Invalid trade-price candle")
    if (
        (frame.quote_volume < 0)
        | (frame.taker_buy_quote < 0)
        | (frame.taker_buy_quote > frame.quote_volume + 1e-6)
        | (frame.trades < 0)
    ).any():
        raise ValueError("Invalid turnover or trade count")


def aggregate(frame, step):
    """Return 15m bars timestamped at their first possible decision time."""
    group = frame.groupby(frame.open_ms // BLOCK, sort=True)
    out = group.agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        volume=("quote_volume", "sum"),
        buy=("taker_buy_quote", "sum"),
        min_trades=("trades", "min"),
        rows=("open_ms", "size"),
    )
    out.index = (out.index + 1) * BLOCK
    out.index.name = "decision_ms"
    # Keep incomplete/empty blocks on the grid so rolling windows cannot span a hole.
    out.loc[(out.rows != BLOCK // step) | (out.min_trades <= 0), :] = np.nan
    return out


def signals(bars):
    hi, lo, op, close = (bars[k] for k in ("high", "low", "open", "close"))
    prior_hi = hi.shift(1).rolling(8, min_periods=8).max()
    prior_lo = lo.shift(1).rolling(8, min_periods=8).min()
    span = hi - lo
    rel = span / op
    typical = rel.shift(1).rolling(32, min_periods=32).median()
    buy, vol = bars.buy, bars.volume
    good = (span > 0) & (vol > 0)
    buying = good & (buy >= 0.55 * vol)
    selling = good & (buy <= 0.45 * vol)
    expansion = rel >= 1.5 * typical
    a_long = buying & expansion & (close > prior_hi) & (close - op >= 0.5 * span)
    a_short = selling & expansion & (close < prior_lo) & (op - close >= 0.5 * span)
    returned = close.between(prior_lo, prior_hi)
    middle = (hi + lo) * 0.5
    b_short = buying & returned & (hi > prior_hi) & (lo >= prior_lo) & (close <= middle)
    b_long = selling & returned & (lo < prior_lo) & (hi <= prior_hi) & (close >= middle)
    return pd.DataFrame(
        {
            "A": a_long.astype("int8") - a_short.astype("int8"),
            "B": b_long.astype("int8") - b_short.astype("int8"),
        },
        index=bars.index,
    )


def inside_hour(entry, exit_t, step):
    # First trade may print anywhere inside its native execution candle.
    hour_start = entry // HOUR * HOUR
    return entry >= hour_start + 15_000 and exit_t + step <= hour_start + HOUR - 15_000


def periods():
    return [
        (f"diagnostic_{year}_{year + 1}", december(year), december(year + 1))
        for year in range(2019, 2024)
    ] + [("holdout", SPLIT, END)]


def calc_fills(side, entry, exit_t, entry_bar, exit_bar, t, rule):
    base, final = float(entry_bar.open), float(exit_bar.open)
    basic = pnl(side, base, final, 0, SPREAD, SLIP)
    best_in = float(entry_bar.low if side > 0 else entry_bar.high)
    best_out = float(exit_bar.high if side > 0 else exit_bar.low)
    return {
        "rule": rule,
        "decision_ms": t,
        "entry_ms": entry,
        "exit_ms": exit_t,
        "side": side,
        "entry_ref": base,
        "exit_ref": final,
        "entry_fill": base * (1 + side * (SPREAD + SLIP)),
        "exit_fill": final * (1 - side * (SPREAD + SLIP)),
        **basic,
        "fee_only": pnl(side, base, final, 0, 0, 0)["net"],
        "double_depth_cost": pnl(side, base, final, 0, 2 * SPREAD, 2 * SLIP)["net"],
        "hindsight_bar_extremes": pnl(side, best_in, best_out, 0, 0, 0)["net"],
        "same_time_long": pnl(1, base, final, 0, SPREAD, SLIP)["net"],
        "same_time_short": pnl(-1, base, final, 0, SPREAD, SLIP)["net"],
    }


def simulate(
    rule, sign, native, step, funding_times, left, right, *, next_print=False, pauses=None
):
    candidates = sign[(sign != 0) & (sign.index >= left) & (sign.index < right)]
    rows, counts = [], Counter()
    counts["signal"] = len(candidates)
    first = int(native.open_ms.iat[0])
    last_exit = -1
    for ordinal, (t, raw_side) in enumerate(candidates.items(), start=1):
        t = int(t)
        side = int(raw_side)
        entry = t + step
        exit_t = entry + HOLDS[rule]
        if not inside_hour(entry, exit_t, step):
            counts["skip_hour_boundary"] += 1
            continue
        if exit_t + step > right:
            counts["skip_period_end"] += 1
            continue
        if t < last_exit:
            counts["skip_existing_position"] += 1
            continue
        a = (entry - first) // step
        b = (exit_t - first) // step
        if a < 0 or b >= len(native):
            raise ValueError("Expected execution outside verified archive")
        entry_bar = native.iloc[a]
        if entry_bar.trades <= 0:
            counts["empty_entry"] += 1
            continue
        exit_bar = native.iloc[b]
        if exit_bar.trades <= 0:
            actual = b + 1
            while actual < len(native) and native.trades.iat[actual] <= 0:
                actual += 1
            later = int(native.open_ms.iat[actual]) if actual < len(native) else None
            if pauses is not None:
                pauses.append(
                    {
                        "decision_utc": iso(t),
                        "entry_utc": iso(entry),
                        "planned_exit_utc": iso(exit_t),
                        "first_nonempty_bar_utc": iso(later) if later is not None else None,
                        "extra_minutes": (later - exit_t) // MIN if later is not None else None,
                        "side": side,
                    }
                )
            if not next_print or later is None or later + step > right:
                counts["unpriceable_exit"] += 1
                counts["signals_after_unresolved_position"] = len(candidates) - ordinal
                # Unknown position at the scheduled exit. Preserve the primary failure.
                break
            if not inside_hour(entry, later, step):
                counts["unpriceable_exit"] += 1
                counts["signals_after_unresolved_position"] = len(candidates) - ordinal
                break
            exit_t = later
            exit_bar = native.iloc[actual]
            counts["exit_deferred"] += 1
        # The schedule can be checked ex post because it is never an entry feature.
        f = np.searchsorted(funding_times, entry - 15_000)
        if f < len(funding_times) and funding_times[f] <= exit_t + step + 15_000:
            raise ValueError("Funding boundary too close for a zero-funding intrahour model")
        rows.append(calc_fills(side, entry, exit_t, entry_bar, exit_bar, t, rule))
        last_exit = exit_t
    counts["filled"] = len(rows)
    return rows, counts


def clustered(x, entry_ms):
    """Equal weight per trade, sandwich standard error with UTC Monday-week clusters."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    if not n:
        return {"mean": None, "se": None, "lower": None, "upper": None, "weeks": 0}
    week = (np.asarray(entry_ms, dtype=np.int64) // DAY + 3) // 7
    _, inv = np.unique(week, return_inverse=True)
    mean = float(x.mean())
    residuals = np.bincount(inv, weights=x - mean)
    w = len(residuals)
    se = math.sqrt(w / (w - 1) * float(residuals @ residuals)) / n if w > 1 else None
    return {
        "mean": mean,
        "se": se,
        "lower": mean - Z * se if se is not None else None,
        "upper": mean + Z * se if se is not None else None,
        "weeks": w,
    }


def summarize(rows, counts):
    df = pd.DataFrame(rows)
    if not len(df):
        return {"counts": dict(counts), "n": 0, "verdict": "insufficient_data"}
    dt = pd.to_datetime(df.entry_ms, unit="ms", utc=True)
    q = dt.dt.year * 4 + dt.dt.quarter
    weight = df.side.gt(0).groupby(q).transform("mean")
    benchmark = weight * df.same_time_long + (1 - weight) * df.same_time_short
    days = int((df.entry_ms // DAY).nunique())
    net = clustered(df.net, df.entry_ms)
    selection = clustered(df.net - benchmark, df.entry_ms)
    if len(df) < 200 or days < 30 or net["se"] is None or counts.get("unpriceable_exit", 0):
        verdict = "insufficient_data"
    elif net["mean"] >= 5 and net["lower"] > 0 and selection["lower"] > 0:
        verdict = "historical_candidate"
    elif net["upper"] < 5:
        verdict = "minimum_effect_excluded"
    else:
        verdict = "minimum_effect_unconfirmed"
    return {
        "counts": dict(counts),
        "n": len(df),
        "entry_days": days,
        "longs": int(df.side.gt(0).sum()),
        "verdict": verdict,
        "net": net,
        "directional_increment": selection,
        "quarter_exposure_reference_net": float(benchmark.mean()),
        "components_bps": {
            c: float(df[c].mean()) for c in ("gross", "spread", "slippage", "fee", "funding", "net")
        },
        "scenarios": {
            c: clustered(df[c], df.entry_ms)
            for c in ("fee_only", "double_depth_cost", "hindsight_bar_extremes", "same_time_long")
        },
        "net_usdt_fixed_300": float(df.net.sum() * 300 / 10000),
        "win_rate": float(df.net.gt(0).mean()),
        "net_bps_p05": float(df.net.quantile(0.05)),
        "net_bps_p95": float(df.net.quantile(0.95)),
    }


def file_hash(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def native_admitted(record):
    return record.get("admissible") is True and record.get("native_only_admissible") is True


class UnavailableArchive(ValueError):
    def __init__(self, reasons):
        super().__init__(f"No admissible primary archive: {reasons}")
        self.reasons = reasons


def select_grid(*, supplemental=False):
    reasons = {}
    for step in (1,) if supplemental else (1, 5, 15):
        manifest = DATA / f"coverage_{step}m.json"
        semantic = DATA / f"validated_{step}m.json"
        if not manifest.exists():
            reasons[f"{step}m"] = "source unavailable or audit incomplete"
            continue
        if not semantic.is_file():
            reasons[f"{step}m"] = "independent tape validation unavailable"
            continue
        coverage = json.loads(manifest.read_text(encoding="utf8"))
        validation = json.loads(semantic.read_text(encoding="utf8"))
        if set(coverage) != set(SYMBOLS) or set(validation) != set(SYMBOLS):
            reasons[f"{step}m"] = "Archive audit still in progress"
            continue
        if step == 1:
            daily = DATA / "daily_reference" / "summary.json"
            digest = file_hash(daily) if daily.is_file() else None
            for symbol, record in validation.items():
                if record.get("admissible") and (
                    not digest or record.get("daily_check_sha256") != digest
                ):
                    validation[symbol] = {
                        **record,
                        "admissible": False,
                        "reason": "Final full-history daily reference reconciliation pending",
                    }
        if supplemental and validation["BTCUSDT"].get("admissible") is not True:
            reasons[f"{step}m"] = validation["BTCUSDT"]["reason"]
            continue
        if not supplemental and not native_admitted(validation["BTCUSDT"]):
            btc_evidence = validation["BTCUSDT"]
            if btc_evidence.get("admissible") and btc_evidence.get("raw_reconstructions"):
                reasons[f"{step}m"] = (
                    f"{btc_evidence['raw_reconstructions']} candles require reconstruction "
                    "from individual trades; primary requires exchange-published native candles"
                )
            else:
                reasons[f"{step}m"] = f"No fully validated native candles: {btc_evidence['reason']}"
            continue
        coverage = {s: {**coverage[s], "independent_validation": validation[s]} for s in SYMBOLS}
        btc = coverage["BTCUSDT"]
        n = (END - START) // (step * MIN)
        if (
            btc["complete_grid"]
            and btc["bars"] == btc["expected_bars"] == n
            and btc["missing_bars"] == 0
        ):
            return step * MIN, coverage, reasons
        reasons[f"{step}m"] = "primary instrument did not pass coverage gate"
    raise UnavailableArchive(reasons)


def eligible_source(symbol, cov, step):
    first_trade = int(pd.Timestamp(cov["first_traded_minute_utc"]).timestamp() * 1000)
    expected = max(START, first_trade // step * step)
    lower = int(pd.Timestamp(cov["expected_from"]).timestamp() * 1000)
    upper = int(pd.Timestamp(cov["expected_until_exclusive"]).timestamp() * 1000)
    if lower != expected or upper != END or (symbol == "BTCUSDT" and lower != START):
        return None, "unexpected_listing_or_end"
    if (
        not cov["complete_grid"]
        or cov["missing_bars"]
        or cov["expected_bars"] != cov["bars"]
        or cov["bars"] != (END - lower) // step
    ):
        return None, "incomplete_grid"
    return lower, None


def checked_funding(symbol, first):
    funding = pd.read_parquet(DATA / symbol / "funding.parquet", columns=["funding_ms", "rate"])
    f = funding.funding_ms.to_numpy()
    if not len(f) or not np.isfinite(funding.rate.to_numpy()).all():
        raise ValueError("Unavailable complete funding schedule")
    hours = np.rint(f / HOUR).astype(np.int64)
    if (
        int(f[0]) < first
        or int(f[0]) - first > 8 * HOUR + 15_000
        or END - int(f[-1]) > 8 * HOUR + 15_000
        or np.max(abs(f - hours * HOUR)) > 15_000
        or not np.isin(np.diff(hours), [1, 2, 4, 8]).all()
    ):
        raise ValueError("Settlement coverage or UTC-hour precision not confirmed")
    return f


def run_version(*, supplemental=False):
    suffix = "_supplemental" if supplemental else ""
    result = HERE / f"bar_result{suffix}.json"
    summary = {
        "assessment": "supplemental_after_data_audit" if supplemental else "preregistered_native",
        "protocol_sha256": file_hash(HERE / "bar_protocol.md"),
        "calculator_sha256": file_hash(Path(__file__)),
        "prior_attempt_pnl_module_sha256": file_hash(
            HERE.parent / "intraday_backfill" / "funding_test.py"
        ),
        "end_exclusive": iso(END),
        "holdout_from": iso(SPLIT),
        "validation_files_sha256": {
            path.name: file_hash(path) for path in sorted(DATA.glob("validated_*m.json"))
        },
        "fee_bps_per_side": FEE * 10000,
        "stats": {},
    }
    try:
        step, coverage, unused = select_grid(supplemental=supplemental)
    except UnavailableArchive as exc:
        summary["status"] = (
            "no_admissible_supplemental" if supplemental else "no_admissible_primary"
        )
        summary["input_resolution_rejections"] = exc.reasons
        if not supplemental or result.exists():
            result.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
        print(summary["status"], exc.reasons, flush=True)
        return summary
    summary.update(
        status="evaluated", native_minutes=step // MIN, input_resolution_rejections=unused
    )
    ledgers = []
    diagnostic_ledgers = []
    for symbol in SYMBOLS:
        evidence = coverage[symbol]["independent_validation"]
        if (supplemental and evidence.get("admissible") is not True) or (
            not supplemental and not native_admitted(evidence)
        ):
            summary["stats"][symbol] = {
                "excluded": evidence["reason"]
                if supplemental
                else f"No fully validated native candles: {evidence['reason']}"
            }
            continue
        lower, reason = eligible_source(symbol, coverage[symbol], step)
        if reason:
            summary["stats"][symbol] = {"excluded": reason}
            continue
        path = DATA / evidence["parquet_path"]
        audit = DATA / evidence["provenance_path"]
        if file_hash(audit) != evidence["provenance_sha256"]:
            raise ValueError(f"Historical validation evidence changed for {symbol}")
        h = file_hash(path)
        if h != evidence["parquet_sha256"]:
            raise ValueError(f"Historical file hash mismatch {symbol}")
        native = pd.read_parquet(path, columns=COLS)
        try:
            validate_bars(native, step, lower, END)
            funds = checked_funding(symbol, lower)
        except ValueError as exc:
            summary["stats"][symbol] = {"excluded": str(exc)}
            continue
        signs = signals(aggregate(native, step))
        results = {
            "from": iso(lower),
            "bars": len(native),
            "native_file_sha256": h,
            "verified_source_path": evidence["parquet_path"],
            "validation_sha256": file_hash(DATA / f"validated_{step // MIN}m.json"),
            "funding_file_sha256": file_hash(DATA / symbol / "funding.parquet"),
            "rules": {},
        }
        for rule in HOLDS:
            sections = {}
            for name, left, right in periods():
                pauses = []
                rows, counts = simulate(
                    rule, signs[rule], native, step, funds, max(lower, left), right, pauses=pauses
                )
                sections[name] = summarize(rows, counts)
                if pauses:
                    sections[name]["empty_scheduled_exits"] = pauses
                    later_pauses = []
                    later_rows, later_counts = simulate(
                        rule,
                        signs[rule],
                        native,
                        step,
                        funds,
                        max(lower, left),
                        right,
                        next_print=True,
                        pauses=later_pauses,
                    )
                    diagnostic = summarize(later_rows, later_counts)
                    diagnostic.pop("verdict")
                    diagnostic["empty_scheduled_exits"] = later_pauses
                    sections[name]["posthoc_next_nonempty_exit_same_hour"] = diagnostic
                    diagnostic_ledgers.extend(
                        {"symbol": symbol, "section": name, **row} for row in later_rows
                    )
                ledgers.extend({"symbol": symbol, "section": name, **row} for row in rows)
            unresolved = [
                name
                for name, section in sections.items()
                if section["counts"].get("unpriceable_exit")
            ]
            if unresolved:
                sections["holdout"]["unresolved_exit_sections"] = unresolved
                if sections["holdout"]["verdict"] == "historical_candidate":
                    sections["holdout"]["verdict"] = "insufficient_data"
            results["rules"][rule] = sections
        summary["stats"][symbol] = results
        del native
    out = DATA / "results"
    out.mkdir(parents=True, exist_ok=True)
    ledger = out / f"bar_trades{suffix}.parquet"
    pd.DataFrame(ledgers).to_parquet(ledger, index=False, compression="zstd")
    summary["ledger_sha256"] = file_hash(ledger)
    if diagnostic_ledgers:
        late = out / f"bar_trades{suffix}_posthoc_exit.parquet"
        pd.DataFrame(diagnostic_ledgers).to_parquet(late, index=False, compression="zstd")
        summary["posthoc_ledger_sha256"] = file_hash(late)
    result.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf8")
    for sym, data in summary["stats"].items():
        if "excluded" in data:
            print(sym, "excluded:", data["excluded"])
            continue
        for rule, sections in data["rules"].items():
            holdout = sections["holdout"]
            print(sym, rule, holdout["n"], holdout.get("net"), holdout["verdict"], flush=True)
    return summary


def run():
    primary = run_version()
    if primary.get("native_minutes") != 1:
        run_version(supplemental=True)
    return primary


if __name__ == "__main__":
    run()
