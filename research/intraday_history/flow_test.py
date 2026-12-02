"""Offline test of the fixed two-hour BTC rule in flow_protocol.md."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from research.intraday_backfill import funding_test
from research.intraday_history import bar_tests as archive

HERE = Path(__file__).resolve().parent
DATA = archive.DATA
START, END = archive.START, archive.END
CUTOFF = int(pd.Timestamp("2022-12-01", tz="UTC").timestamp()) * 1000
MINUTE, HOUR, DAY = archive.MIN, archive.HOUR, archive.DAY
LOOKBACK, CHUNK = 60, 5
DECISION_STEP = 4 * HOUR
HOLD = 120
SPREAD, SLIP = archive.SPREAD, archive.SLIP
MAX_MATCH_AGE = 180 * DAY
Z = 2.2414
MIN_NET_BP = 5.0
COVARIATES = ("imbalance", "log_turnover", "signed_move_bp", "log_volatility", "flow_center")
CALIPERS = np.array([0.06, np.log(2), 50, np.log(2), 2.0])


def signal_hours(bars):
    clock = bars.open_ms.to_numpy()
    scheduled = np.flatnonzero(clock % DECISION_STEP == 0)
    signal_end = scheduled[scheduled >= LOOKBACK]
    indexes = signal_end[:, None] + np.arange(-LOOKBACK, 0)
    active = (bars.trades.to_numpy()[indexes] > 0).all(axis=1)
    turnover = bars.quote_volume.to_numpy()[indexes]
    minute_flow = 2 * bars.taker_buy_quote.to_numpy()[indexes] - turnover
    chunk_flow = minute_flow.reshape(len(indexes), LOOKBACK // CHUNK, CHUNK).sum(axis=2)
    volume = turnover.sum(axis=1)
    net = chunk_flow.sum(axis=1)
    imbalance = np.divide(
        abs(net), volume, out=np.zeros_like(volume, dtype=float), where=volume > 0
    )
    sign = np.sign(net).astype(np.int8)
    start = bars.open.to_numpy()[indexes[:, 0]]
    closes = bars.close.to_numpy()[indexes]
    path = np.log(np.column_stack((start, closes)))
    diffusion = 10_000 * np.sqrt((np.diff(path, axis=1) ** 2).sum(axis=1))
    qualifies = active & (imbalance >= 0.10) & (diffusion > 0)
    push = np.maximum(sign[qualifies, None] * chunk_flow[qualifies], 0)
    total_push = push.sum(axis=1)
    effective = total_push**2 / (push**2).sum(axis=1)
    center = (push @ np.arange(LOOKBACK // CHUNK)) / total_push
    rows = pd.DataFrame(
        {
            "decision_ms": clock[signal_end[qualifies]],
            "side": sign[qualifies],
            "imbalance": imbalance[qualifies],
            "turnover": volume[qualifies],
            "volatility_bp": diffusion[qualifies],
            "signed_move_bp": (10_000.0 * sign * (path[:, -1] - path[:, 0]))[qualifies],
            "effective_blocks": effective,
            "flow_center": center,
        }
    )
    counts = {}
    for name, left, right in (("calibration", START, CUTOFF), ("holdout", CUTOFF, END)):
        in_period = (clock[signal_end] >= left) & (clock[signal_end] < right)
        counts[name] = {
            "scheduled": int(((clock[scheduled] >= left) & (clock[scheduled] < right)).sum()),
            "full_history": int(in_period.sum()),
            "all_minutes_traded": int((in_period & active).sum()),
            "eligible": int((in_period & qualifies).sum()),
        }
    return rows, counts


def classify(hours):
    calibration = hours.loc[hours.decision_ms < CUTOFF, "effective_blocks"]
    if calibration.empty:
        raise ValueError("No eligible calibration hours")
    low, high = np.quantile(calibration, [0.25, 0.75], method="linear")
    if low >= high:
        raise ValueError("Both frozen quartile cutoffs coincide")
    holdout = hours[hours.decision_ms >= CUTOFF].copy()
    holdout["group"] = np.select(
        [holdout.effective_blocks >= high, holdout.effective_blocks <= low],
        ["persistent", "concentrated"],
        default="middle",
    )
    return holdout, {
        "hours": len(calibration),
        "q25_effective_blocks": float(low),
        "q75_effective_blocks": float(high),
    }


def covariates(hours):
    return hours.assign(
        log_turnover=np.log(hours.turnover), log_volatility=np.log(hours.volatility_bp)
    )[list(COVARIATES)].to_numpy()


def match_controls(holdout):
    times = holdout.decision_ms.to_numpy()
    if (np.diff(times) <= 0).any():
        raise ValueError("Expected unique chronological decisions")
    side = holdout.side.to_numpy()
    utc_time = times % DAY
    x = covariates(holdout)
    control = holdout.group.eq("concentrated").to_numpy(copy=True)
    pairs = []
    for i in np.flatnonzero(holdout.group.eq("persistent")):
        lag = times[i] - times
        candidates = np.flatnonzero(
            control
            & (side == side[i])
            & (utc_time == utc_time[i])
            & (lag > 0)
            & (lag <= MAX_MATCH_AGE)
        )[::-1]  # For equal distances pick the later observation.
        deltas = (x[candidates] - x[i]) / CALIPERS
        nearby = (abs(deltas) <= 1).all(axis=1)
        if not nearby.any():
            continue
        candidates, deltas = candidates[nearby], deltas[nearby]
        distance = (deltas**2).sum(axis=1) + (lag[candidates] / MAX_MATCH_AGE) ** 2
        best = int(distance.argmin())
        j = candidates[best]
        control[j] = False
        pairs.append((int(times[i]), int(times[j]), float(lag[j] / DAY), float(distance[best])))
    return pd.DataFrame(
        pairs, columns=["persistent_ms", "concentrated_ms", "lag_days", "distance_squared"]
    )


def executions(holdout, bars, funding):
    out = holdout.copy()
    clock = bars.open_ms.to_numpy()
    decision = out.decision_ms.to_numpy()
    entry = decision + MINUTE
    deadline = entry + HOLD * MINUTE
    if ((entry < clock[0]) | (deadline > clock[-1])).any():
        raise ValueError("Scheduled trade extends beyond verified inputs")
    entry_idx = (entry - clock[0]) // MINUTE
    exit_idx = (deadline - clock[0]) // MINUTE
    trades = bars.trades.to_numpy()
    traded = clock[trades > 0]
    next_print = np.searchsorted(traded, deadline)
    possible_exit = np.r_[traded, -1][next_print]
    has_entry = trades[entry_idx] > 0
    has_exit = (possible_exit >= deadline) & (possible_exit < decision + DECISION_STEP)
    buffered_entry = entry - 15_000
    buffered_exit = possible_exit + MINUTE + 15_000
    funding_free = np.searchsorted(funding, buffered_entry) == np.searchsorted(
        funding, buffered_exit, side="right"
    )
    status = np.select(
        [~has_entry, ~has_exit, ~funding_free],
        ["cancelled_entry", "unpriced_exit", "unpriced_funding"],
        default="filled",
    )
    filled = status == "filled"
    openings = bars.open.to_numpy()
    out["entry_ms"] = entry
    out["planned_exit_ms"] = deadline
    out["exit_ms"] = pd.array(np.where(filled, possible_exit, np.nan), dtype="Int64")
    out["exit_delay_minutes"] = (out.exit_ms - out.planned_exit_ms) // MINUTE
    out["execution"] = status
    out["entry_ref"] = np.where(has_entry, openings[entry_idx], np.nan)
    safe_exit_idx = np.where(filled, (possible_exit - clock[0]) // MINUTE, 0)
    out["exit_ref"] = np.where(filled, openings[safe_exit_idx], np.nan)
    out["entry_fill"] = out.entry_ref * (1 + out.side * (SPREAD + SLIP))
    out["exit_fill"] = out.exit_ref * (1 - out.side * (SPREAD + SLIP))
    for name, value in funding_test.pnl(
        out.side, out.entry_ref, out.exit_ref, 0.0, SPREAD, SLIP
    ).items():
        out[name] = value
    out["fee_only"] = funding_test.pnl(out.side, out.entry_ref, out.exit_ref, 0.0, 0, 0)["net"]
    out["stress"] = funding_test.pnl(
        out.side, out.entry_ref, out.exit_ref, 0.0, 2 * SPREAD, 2 * SLIP
    )["net"]
    out["net_usdt_fixed_300"] = 300 * out.net / 10_000
    future_indexes = exit_idx[:, None] + np.arange(-HOLD, 0)
    future_turnover = bars.quote_volume.to_numpy()[future_indexes].sum(axis=1)
    future_buy = bars.taker_buy_quote.to_numpy()[future_indexes].sum(axis=1)
    out["future_signed_flow_pct"] = (
        100.0
        * out.side
        * np.divide(
            2 * future_buy - future_turnover,
            future_turnover,
            out=np.full(len(out), np.nan),
            where=future_turnover > 0,
        )
    )
    return out


def week(time_ms):
    return (time_ms // DAY + 3) // 7  # 1970-01-01 was a Thursday.


def hac_interval(arms, left=CUTOFF, right=END):
    """HAC interval for one mean or a difference, with legs at their execution dates."""
    if any(len(rows) == 0 for rows, _, _ in arms):
        return {"mean": None, "se": None, "lower": None, "upper": None}
    first_week = week(left)
    n_weeks = week(right - 1) - first_week + 1
    influence = np.zeros(n_weeks)
    mean = 0.0
    for rows, field, sign in arms:
        x = rows[field].to_numpy()
        center = x.mean()
        location = week(rows.entry_ms.to_numpy()) - first_week
        if (location < 0).any() or (location >= n_weeks).any() or not np.isfinite(x).all():
            raise ValueError("Invalid observation in HAC window")
        mean += sign * center
        influence += np.bincount(location, (x - center) * sign / len(x), minlength=n_weeks)
    variance = influence @ influence
    for lag in range(1, min(4, n_weeks - 1) + 1):
        variance += 2 * (1 - lag / 5) * (influence[lag:] @ influence[:-lag])
    se = np.sqrt(max(variance, 0))
    return {
        "mean": float(mean),
        "se": float(se),
        "lower": float(mean - Z * se),
        "upper": float(mean + Z * se),
    }


def unpriced(rows):
    return rows.execution.str.startswith("unpriced").sum()


def support(rows):
    return {
        "closed": len(rows),
        "days": int((rows.entry_ms // DAY).nunique()),
        "active_weeks": int(week(rows.entry_ms).nunique()),
    }


def adequate(info):
    return info["closed"] >= 200 and info["days"] >= 30 and info["active_weeks"] >= 12


def rule_summary(rows):
    valid = rows[rows.execution == "filled"]
    summary = {
        "signals": len(rows),
        **support(valid),
        "cancelled_entry": int(rows.execution.eq("cancelled_entry").sum()),
        "unpriced_exits": int(unpriced(rows)),
        "delayed_exits": int(valid.exit_delay_minutes.gt(0).sum()),
        "net_bp": hac_interval([(valid, "net", 1)]),
    }
    if not valid.empty:
        fields = ["gross", "fee", "spread", "slippage", "funding", "fee_only", "stress"]
        summary["mean_components_bp"] = {k: float(valid[k].mean()) for k in fields}
        summary["net_usdt_fixed_300"] = float(valid.net_usdt_fixed_300.sum())
        summary["win_rate"] = float(valid.net.gt(0).mean())
    return summary


def matched_summary(events, pairs):
    by_time = events.set_index("decision_ms")
    high, low = by_time.loc[pairs.persistent_ms], by_time.loc[pairs.concentrated_ms]
    both_filled = high.execution.eq("filled").to_numpy() & low.execution.eq("filled").to_numpy()
    issues = int(unpriced(high) + unpriced(low))
    high, low = high[both_filled], low[both_filled]
    report = {
        "formed": len(pairs),
        **support(high),
        "unpriced_legs": issues,
        "median_calendar_lag_days": float(pairs.lag_days.median()) if not pairs.empty else None,
        "net_increment_bp": hac_interval([(high, "net", 1), (low, "net", -1)]),
    }
    if not len(high):
        return report
    report.update(high_net_bp=float(high.net.mean()), low_net_bp=float(low.net.mean()))
    both_flows = (
        high.future_signed_flow_pct.notna().to_numpy()
        & low.future_signed_flow_pct.notna().to_numpy()
    )
    report["future_flow_increment_pp"] = hac_interval(
        [
            (high[both_flows], "future_signed_flow_pct", 1),
            (low[both_flows], "future_signed_flow_pct", -1),
        ]
    )
    if len(high) > 1:
        hx, lx = covariates(high), covariates(low)
        delta = hx.mean(axis=0) - lx.mean(axis=0)
        pooled = np.sqrt((hx.var(axis=0, ddof=1) + lx.var(axis=0, ddof=1)) / 2)
        smd = [
            float(d / p) if p else (0.0 if d == 0 else None)
            for d, p in zip(delta, pooled, strict=True)
        ]
        report["standardized_mean_differences"] = dict(zip(COVARIATES, smd, strict=True))
        report["balanced"] = all(x is not None and abs(x) <= 0.20 for x in smd)
    return report


def conclusion(rule, matched):
    net = rule["net_bp"]
    increment = matched["net_increment_bp"]
    economic = "insufficient_evidence"
    if adequate(rule) and not rule["unpriced_exits"]:
        if net["upper"] < MIN_NET_BP:
            economic = "minimum_effect_excluded"
        elif net["mean"] >= MIN_NET_BP and net["lower"] > 0:
            economic = "observed_threshold_met"
        else:
            economic = "minimum_effect_unconfirmed"
    comparative = "insufficient_evidence"
    if adequate(matched) and not matched["unpriced_legs"] and matched.get("balanced", False):
        if increment["lower"] > 0:
            comparative = "positive_increment"
        elif increment["upper"] <= 0:
            comparative = "positive_increment_excluded"
        else:
            comparative = "increment_unconfirmed"
    return {
        "economic": economic,
        "comparative": comparative,
        "advances": economic == "observed_threshold_met" and comparative == "positive_increment",
    }


def load_input():
    step, metadata, _ = archive.select_grid(supplemental=True)
    info = metadata["BTCUSDT"]
    lower, reason = archive.eligible_source("BTCUSDT", info, step)
    if (
        step != MINUTE
        or lower != START
        or reason
        or not info["channels"]["funding_settlements_rates"]
    ):
        raise ValueError(
            "A fully audited seven-year BTC minute archive and funding dates are required"
        )
    source = info["independent_validation"]
    bars_path = DATA / source["parquet_path"]
    funding_path = DATA / "BTCUSDT" / "funding.parquet"
    digests = {
        "bars_sha256": source["parquet_sha256"],
        "repair_provenance_sha256": source["provenance_sha256"],
        "funding_sha256": info["funding"]["parquet_sha256"],
        "validation_sha256": archive.file_hash(DATA / "validated_1m.json"),
    }
    for path, key in (
        (bars_path, "bars_sha256"),
        (DATA / source["provenance_path"], "repair_provenance_sha256"),
        (funding_path, "funding_sha256"),
    ):
        if archive.file_hash(path) != digests[key]:
            raise ValueError(f"Hash mismatch in {path}")
    bars = pd.read_parquet(bars_path, columns=archive.COLS)
    archive.validate_bars(bars, step, START, END)
    if not bars.trades.eq(0).equals(bars.quote_volume.eq(0)):
        raise ValueError("Zero trades and turnover disagree")
    funding = archive.checked_funding("BTCUSDT", START)
    scheduled = (funding + HOUR // 2) // HOUR * HOUR
    if not np.array_equal(scheduled, np.arange(START, END, 8 * HOUR)):
        raise ValueError("Funding history disagrees with the eight-hour BTC schedule")
    return bars, funding, digests


def main():
    bars, funding, evidence = load_input()
    features, counts = signal_hours(bars)
    holdout, calibration = classify(features)
    pairs = match_controls(holdout)
    events = executions(holdout, bars, funding)
    rule = events[events.group == "persistent"]
    economic = rule_summary(rule)
    comparison = matched_summary(events, pairs)
    calendar_year = pd.to_datetime(rule.entry_ms, unit="ms", utc=True).dt.year
    yearly = {}
    for year, part in rule.groupby(calendar_year):
        fill = part[part.execution == "filled"]
        yearly[str(year)] = {
            "closed": len(fill),
            "mean_net_bp": float(fill.net.mean()) if len(fill) else None,
        }
    out = DATA / "results"
    out.mkdir(exist_ok=True)
    hashes = {}
    for name, ledger in (("events", events), ("pairs", pairs)):
        dest = out / f"flow_{name}.parquet"
        ledger.to_parquet(dest, index=False, compression="zstd")
        hashes[name + "_sha256"] = archive.file_hash(dest)
    result = {
        "symbol": "BTCUSDT",
        "rows": len(bars),
        "funding_events": len(funding),
        "calibration_start_utc": archive.iso(START),
        "holdout_start_utc": archive.iso(CUTOFF),
        "end_exclusive_utc": archive.iso(END),
        "archive": evidence,
        "protocol_sha256": archive.file_hash(HERE / "flow_protocol.md"),
        "runner_sha256": archive.file_hash(Path(__file__)),
        "ledgers": hashes,
        "hour_counts": counts,
        "calibration": calibration,
        "groups": {k: int(v) for k, v in holdout.group.value_counts().items()},
        "persistent": economic,
        "matched": comparison,
        "diagnostic_calendar_year": yearly,
        "verdict": conclusion(economic, comparison),
    }
    (HERE / "flow_result.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n"
    )
    print(
        json.dumps(
            {
                "verdict": result["verdict"],
                "net_bp": economic["net_bp"],
                "matched": comparison["net_increment_bp"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
