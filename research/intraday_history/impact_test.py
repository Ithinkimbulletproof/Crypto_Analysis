"""Offline BTC price-response study registered in impact_protocol.md."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from research.intraday_backfill import funding_test
from research.intraday_history import archive as ar
from research.intraday_history import flow_test as flow

HERE = Path(__file__).resolve().parent
MINUTE, HOUR, DAY = flow.MINUTE, flow.HOUR, flow.DAY
SLOT = 8 * HOUR
HOLD = 240 * MINUTE
REFERENCE_AGE = 365 * DAY
REFERENCE_COUNT = 64
REFERENCE_RADIUS = np.array([0.12, np.log(3), np.log(3)])
PAIR_RADIUS = np.array([0.06, np.log(2), np.log(2)])
COVARIATES = ("imbalance", "log_turnover", "log_prior_volatility")


def signal_hours(bars):
    clock = bars.open_ms.to_numpy()
    slots = np.flatnonzero((clock % HOUR == 0) & np.isin(clock // HOUR % 8, [1, 2, 3]))
    evaluation = slots[slots >= 120]
    observation = evaluation[:, None] + np.arange(-60, 0)
    history = observation - 60
    traded = bars.trades.to_numpy()
    active = (traded[observation] > 0).all(axis=1) & (traded[history] > 0).all(axis=1)
    opens, closes = bars.open.to_numpy(), bars.close.to_numpy()
    volume = bars.quote_volume.to_numpy()[observation].sum(axis=1)
    buy = bars.taker_buy_quote.to_numpy()[observation].sum(axis=1)
    imbalance = np.divide(2 * buy - volume, volume, out=np.zeros_like(volume), where=volume > 0)
    flow_side = np.sign(imbalance).astype(np.int8)
    response = 10_000.0 * flow_side * np.log(closes[evaluation - 1] / opens[evaluation - 60])
    before = np.log(np.column_stack((opens[evaluation - 120], closes[history])))
    vol = 10_000 * np.linalg.norm(np.diff(before, axis=1), axis=1)
    strong = active & (abs(imbalance) >= 0.10)
    eligible = strong & (response >= 0) & (vol > 0)
    result = pd.DataFrame(
        {
            "decision_ms": clock[evaluation[eligible]],
            "flow_side": flow_side[eligible],
            "side": -flow_side[eligible],
            "imbalance": abs(imbalance[eligible]),
            "turnover": volume[eligible],
            "prior_volatility_bp": vol[eligible],
            "response_bp": response[eligible],
        }
    )
    counts = {}
    for label, start, end in (
        ("history", flow.START, flow.CUTOFF),
        ("holdout", flow.CUTOFF, flow.END),
    ):
        within = (clock[evaluation] >= start) & (clock[evaluation] < end)
        counts[label] = {
            "scheduled": int(((clock[slots] >= start) & (clock[slots] < end)).sum()),
            "all_minutes_traded": int((within & active).sum()),
            "strong_flow": int((within & strong).sum()),
            "eligible_response": int((within & eligible).sum()),
        }
    return result, counts


def feature_space(hours):
    return np.column_stack(
        (hours.imbalance, np.log(hours.turnover), np.log(hours.prior_volatility_bp))
    )


def reference_hours(hours):
    out = hours.copy()
    clock = out.decision_ms.to_numpy()
    if (np.diff(clock) <= 0).any():
        raise ValueError("Expected strictly increasing decision times")
    signs = out.flow_side.to_numpy()
    moves = out.response_bp.to_numpy()
    utc_hours = clock // HOUR % 24
    features = feature_space(out)
    thresholds = np.full((len(out), 4), np.nan)
    counts = np.zeros(len(out), dtype=int)
    first = np.searchsorted(clock, clock - REFERENCE_AGE)
    for i in np.flatnonzero(clock >= flow.START + REFERENCE_AGE):
        earlier = np.arange(first[i], i)
        delta = (features[earlier] - features[i]) / REFERENCE_RADIUS
        allowed = (signs[earlier] == signs[i]) & (abs(delta) <= 1).all(axis=1)
        past, delta = earlier[allowed], delta[allowed]
        counts[i] = len(past)
        if len(past) < REFERENCE_COUNT:
            continue
        gap = abs(utc_hours[past] - utc_hours[i])
        distance = (delta**2).sum(axis=1) + (np.minimum(gap, 24 - gap) / 8) ** 2
        chosen = past[np.lexsort((-clock[past], distance))[:REFERENCE_COUNT]]
        thresholds[i] = np.quantile(moves[chosen], [0.2, 0.4, 0.5, 0.6], method="linear")
    out[["q20_bp", "q40_bp", "typical_bp", "q60_bp"]] = thresholds
    out["reference_candidates"] = counts
    usable = out.q20_bp < out.q40_bp
    out["group"] = np.select(
        [~usable, out.response_bp <= out.q20_bp, out.response_bp.between(out.q40_bp, out.q60_bp)],
        ["unavailable_reference", "weak", "ordinary"],
        default="other",
    )
    out["response_residual_bp"] = out.response_bp - out.typical_bp
    return out


def control_period(hours):
    out = hours[hours.decision_ms >= flow.CUTOFF].copy()
    out["cycle_ms"] = out.decision_ms // SLOT * SLOT
    weak = out.group.eq("weak")
    first_weak = ~out.loc[weak, "cycle_ms"].duplicated()
    out["selection"] = out.group
    out.loc[weak, "selection"] = np.where(first_weak, "selected", "later_same_cycle")
    return out


def match_controls(out):
    clock = out.decision_ms.to_numpy()
    utc = clock % DAY
    cycles = out.cycle_ms.to_numpy()
    signs = out.flow_side.to_numpy()
    features = feature_space(out)
    available = out.group.eq("ordinary").to_numpy(copy=True)
    pairs = []
    for i in np.flatnonzero(out.selection.eq("selected")):
        age = clock[i] - clock
        choices = np.flatnonzero(
            available & (signs == signs[i]) & (utc == utc[i]) & (age > 0) & (age <= REFERENCE_AGE)
        )[::-1]  # Prefer the most recent candidate when distances coincide.
        delta = (features[choices] - features[i]) / PAIR_RADIUS
        nearby = (abs(delta) <= 1).all(axis=1)
        if not nearby.any():
            continue
        choices, delta = choices[nearby], delta[nearby]
        distance = (delta**2).sum(axis=1) + (age[choices] / REFERENCE_AGE) ** 2
        best = choices[int(distance.argmin())]
        available[cycles == cycles[best]] = False
        pairs.append((int(clock[i]), int(clock[best]), int(age[best] // DAY)))
    return pd.DataFrame(pairs, columns=["weak_ms", "ordinary_ms", "lag_days"])


def trade(orders, bars, funding):
    out = orders.copy()
    clock = bars.open_ms.to_numpy()
    entry = out.decision_ms.to_numpy() + MINUTE
    deadline = entry + HOLD
    if ((entry < clock[0]) | (deadline > clock[-1])).any():
        raise ValueError("Planned execution outside audited archive")
    entry_pos = (entry - clock[0]) // MINUTE
    active = bars.trades.to_numpy() > 0
    printed = clock[active]
    exit_time = np.r_[printed, -1][np.searchsorted(printed, deadline)]
    exit_in_cycle = (exit_time >= deadline) & (exit_time < out.cycle_ms.to_numpy() + SLOT)
    funding_free = np.searchsorted(funding, entry - 15_000) == np.searchsorted(
        funding, exit_time + MINUTE + 15_000, side="right"
    )
    execution = np.select(
        [~active[entry_pos], ~exit_in_cycle, ~funding_free],
        ["cancelled_entry", "unpriced_exit", "unpriced_funding"],
        default="filled",
    )
    filled = execution == "filled"
    exit_pos = np.where(filled, (exit_time - clock[0]) // MINUTE, 0)
    prices = bars.open.to_numpy()
    out["entry_ms"] = entry
    out["planned_exit_ms"] = deadline
    out["exit_ms"] = pd.array(np.where(filled, exit_time, np.nan), dtype="Int64")
    out["exit_delay_minutes"] = (out.exit_ms - out.planned_exit_ms) // MINUTE
    out["execution"] = execution
    out["entry_ref"] = np.where(active[entry_pos], prices[entry_pos], np.nan)
    out["exit_ref"] = np.where(filled, prices[exit_pos], np.nan)
    out["entry_fill"] = out.entry_ref * (1 + out.side * (flow.SPREAD + flow.SLIP))
    out["exit_fill"] = out.exit_ref * (1 - out.side * (flow.SPREAD + flow.SLIP))
    for field, value in funding_test.pnl(
        out.side, out.entry_ref, out.exit_ref, 0, flow.SPREAD, flow.SLIP
    ).items():
        out[field] = value
    out["fee_only"] = funding_test.pnl(out.side, out.entry_ref, out.exit_ref, 0, 0, 0)["net"]
    out["stress"] = funding_test.pnl(
        out.side, out.entry_ref, out.exit_ref, 0, 2 * flow.SPREAD, 2 * flow.SLIP
    )["net"]
    out["net_usdt_fixed_300"] = 300 * out.net / 10_000
    return out


def matched_summary(weak_trades, ordinary_trades, pairs):
    weak = weak_trades.set_index("decision_ms").loc[pairs.weak_ms]
    ordinary = ordinary_trades.set_index("decision_ms").loc[pairs.ordinary_ms]
    complete = weak.execution.eq("filled").to_numpy() & ordinary.execution.eq("filled").to_numpy()
    unresolved = int(flow.unpriced(weak) + flow.unpriced(ordinary))
    weak, ordinary = weak[complete], ordinary[complete]
    summary = {
        "formed": len(pairs),
        **flow.support(weak),
        "unpriced_legs": unresolved,
        "median_lag_days": float(pairs.lag_days.median()) if len(pairs) else None,
        "net_increment_bp": flow.hac_interval([(weak, "net", 1), (ordinary, "net", -1)]),
    }
    if len(weak) > 1:
        a, b = feature_space(weak), feature_space(ordinary)
        pooled = np.sqrt((a.var(axis=0, ddof=1) + b.var(axis=0, ddof=1)) / 2)
        diff = a.mean(axis=0) - b.mean(axis=0)
        smd = [
            float(x / y) if y else (0.0 if x == 0 else None)
            for x, y in zip(diff, pooled, strict=True)
        ]
        summary.update(
            standardized_mean_differences=dict(zip(COVARIATES, smd, strict=True)),
            balanced=all(x is not None and abs(x) <= 0.2 for x in smd),
            weak_net_bp=float(weak.net.mean()),
            ordinary_net_bp=float(ordinary.net.mean()),
            weak_response_bp=float(weak.response_bp.median()),
            ordinary_response_bp=float(ordinary.response_bp.median()),
        )
    return summary


def diagnostic_groups(ledger):
    filled = ledger[ledger.execution.eq("filled")].copy()
    filled["year"] = pd.to_datetime(filled.entry_ms, unit="ms", utc=True).dt.year
    return {
        "year": {
            str(y): {"closed": len(p), "net_bp": float(p.net.mean())}
            for y, p in filled.groupby("year")
        },
        "side": {
            "long" if s > 0 else "short": {"closed": len(p), "net_bp": float(p.net.mean())}
            for s, p in filled.groupby("side")
        },
        "median_response_bp": float(filled.response_bp.median()) if len(filled) else None,
        "median_typical_response_bp": float(filled.typical_bp.median()) if len(filled) else None,
        "median_response_residual_bp": float(filled.response_residual_bp.median())
        if len(filled)
        else None,
    }


def main():
    bars, funding, evidence = flow.load_input()
    raw_hours, counts = signal_hours(bars)
    events = control_period(reference_hours(raw_hours))
    pairs = match_controls(events)
    weak = trade(events[events.selection.eq("selected")], bars, funding)
    normal = trade(events[events.decision_ms.isin(pairs.ordinary_ms)], bars, funding)
    primary = flow.rule_summary(weak)
    comparison = matched_summary(weak, normal, pairs)
    outputs = flow.DATA / "results"
    outputs.mkdir(exist_ok=True)
    hashes = {}
    for label, frame in (("hours", events), ("pairs", pairs), ("weak", weak), ("ordinary", normal)):
        path = outputs / f"impact_{label}.parquet"
        frame.to_parquet(path, index=False, compression="zstd")
        hashes[label + "_sha256"] = ar.file_sha(path)
    result = {
        "symbol": "BTCUSDT",
        "rows": len(bars),
        "history_from_utc": ar.iso(flow.START),
        "holdout_from_utc": ar.iso(flow.CUTOFF),
        "until_exclusive_utc": ar.iso(flow.END),
        "archive": evidence,
        "funding_events": len(funding),
        "protocol_sha256": ar.file_sha(HERE / "impact_protocol.md"),
        "runner_sha256": ar.file_sha(Path(__file__)),
        "ledger_hashes": hashes,
        "hour_counts": counts,
        "selection_counts": {k: int(v) for k, v in events.selection.value_counts().items()},
        "weak": primary,
        "matched": comparison,
        "diagnostics": diagnostic_groups(weak),
        "verdict": flow.conclusion(primary, comparison),
    }
    ar.save_json(HERE / "impact_result.json", result)
    print(
        json.dumps({"verdict": result["verdict"], "weak": primary, "matched": comparison}, indent=2)
    )


if __name__ == "__main__":
    main()
