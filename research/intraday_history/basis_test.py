"""Apply the frozen BTC spot/perpetual basis test to the audited histories."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from research.intraday_backfill import funding_test
from research.intraday_history import archive as ar
from research.intraday_history import bar_tests as bars_check
from research.intraday_history import flow_test as flow
from research.intraday_history import spot_archive

HERE = Path(__file__).resolve().parent
MINUTE, HOUR, DAY = flow.MINUTE, flow.HOUR, flow.DAY
FUNDING_CYCLE = 8 * HOUR
HOLD = 240 * MINUTE
TRADE_FIELDS = ["open_ms", "open", "close", "trades"]


def signals(perp, spot):
    clock = perp.open_ms.to_numpy()
    if not np.array_equal(clock, spot.open_ms):
        raise ValueError("Perpetual and spot calendars are different")
    hours = np.flatnonzero((clock % HOUR == 0) & np.isin(clock // HOUR % 8, [1, 2, 3]))
    hours = hours[hours >= 15]
    minute_indexes = hours[:, None] + np.arange(-15, 0)
    both = (perp.trades.to_numpy() > 0) & (spot.trades.to_numpy() > 0)
    active = both[minute_indexes].all(axis=1)
    basis = 10_000 * np.log(perp.close.to_numpy() / spot.close.to_numpy())
    decision = clock[hours]
    observed = pd.Series(np.where(active, np.median(basis[minute_indexes], axis=1), np.nan))
    same_hour = observed.groupby(decision // HOUR % 24, sort=False)
    baseline = same_hour.transform(lambda run: run.shift().rolling(60, min_periods=54).median())
    baseline = baseline.where(decision - 60 * DAY >= clock[0])
    return pd.DataFrame(
        {
            "decision_ms": decision,
            "minute_pair_available": active,
            "basis_bp": observed,
            "baseline_bp": baseline,
            "residual_bp": observed - baseline,
        }
    )


def choose(events, cutoff=flow.CUTOFF):
    estimation = events.loc[events.decision_ms < cutoff, "residual_bp"].dropna().abs()
    if estimation.empty:
        raise ValueError("No calibration basis observations")
    threshold = float(np.quantile(estimation, 0.9, method="linear"))
    holdout = events[events.decision_ms >= cutoff].copy()
    holdout["funding_cycle_ms"] = holdout.decision_ms // FUNDING_CYCLE * FUNDING_CYCLE
    candidate = holdout.residual_bp.abs().ge(threshold) & holdout.residual_bp.ne(0)
    first = ~holdout.loc[candidate, "funding_cycle_ms"].duplicated()
    holdout["selection"] = np.where(
        holdout.residual_bp.notna(), "below_threshold", "unavailable_signal"
    )
    holdout.loc[candidate, "selection"] = np.where(first, "selected", "later_same_cycle")
    holdout["side"] = -np.sign(holdout.residual_bp.fillna(0)).astype(np.int8)
    info = {"calibration_hours": len(estimation), "abs_residual_p90_bp": threshold}
    return holdout, info


def trade(selected, perp, spot, funding):
    out = selected.copy()
    start, last = perp.open_ms.iat[0], perp.open_ms.iat[-1]
    decision = out.decision_ms.to_numpy()
    entry = decision + MINUTE
    planned_exit = entry + HOLD
    if ((entry < start) | (planned_exit > last)).any():
        raise ValueError("Planned trade outside the audited histories")
    ei = (entry - start) // MINUTE
    active = perp.trades.to_numpy() > 0
    trading_times = perp.open_ms.to_numpy()[active]
    possible_exit = np.r_[trading_times, -1][np.searchsorted(trading_times, planned_exit)]
    cycle_end = out.funding_cycle_ms.to_numpy() + FUNDING_CYCLE
    before = np.searchsorted(funding, entry - 15_000)
    after = np.searchsorted(funding, possible_exit + MINUTE + 15_000, side="right")
    status = np.select(
        [
            ~active[ei],
            (possible_exit < planned_exit) | (possible_exit >= cycle_end),
            before != after,
        ],
        ["cancelled_entry", "unpriced_exit", "unpriced_funding"],
        default="filled",
    )
    filled = status == "filled"
    xi = np.where(filled, (possible_exit - start) // MINUTE, 0)
    prices = perp.open.to_numpy()
    out["execution"] = status
    out["entry_ms"] = entry
    out["planned_exit_ms"] = planned_exit
    out["exit_ms"] = pd.array(np.where(filled, possible_exit, np.nan), dtype="Int64")
    out["exit_delay_minutes"] = (out.exit_ms - out.planned_exit_ms) // MINUTE
    out["entry_ref"] = np.where(active[ei], prices[ei], np.nan)
    out["exit_ref"] = np.where(filled, prices[xi], np.nan)
    out["entry_fill"] = out.entry_ref * (1 + out.side * (flow.SPREAD + flow.SLIP))
    out["exit_fill"] = out.exit_ref * (1 - out.side * (flow.SPREAD + flow.SLIP))
    for key, value in funding_test.pnl(
        out.side, out.entry_ref, out.exit_ref, 0, flow.SPREAD, flow.SLIP
    ).items():
        out[key] = value
    out["fee_only"] = funding_test.pnl(out.side, out.entry_ref, out.exit_ref, 0, 0, 0)["net"]
    out["stress"] = funding_test.pnl(
        out.side, out.entry_ref, out.exit_ref, 0, 2 * flow.SPREAD, 2 * flow.SLIP
    )["net"]
    out["net_usdt_fixed_300"] = 300.0 * out.net / 10_000

    spot_active = spot.trades.to_numpy() > 0
    spot_price = spot.open.to_numpy()
    out["spot_entry_ref"] = np.where(active[ei] & spot_active[ei], spot_price[ei], np.nan)
    out["spot_exit_ref"] = np.where(filled & spot_active[xi], spot_price[xi], np.nan)
    out["entry_basis_bp"] = 10_000 * np.log(out.entry_ref / out.spot_entry_ref)
    out["exit_basis_bp"] = 10_000 * np.log(out.exit_ref / out.spot_exit_ref)
    out["perp_correction_bp"] = 10_000.0 * out.side * np.log(out.exit_ref / out.entry_ref)
    out["spot_catchup_bp"] = -10_000.0 * out.side * np.log(out.spot_exit_ref / out.spot_entry_ref)
    out["convergence_bp"] = out.perp_correction_bp + out.spot_catchup_bp
    return out


def results(out):
    filled = out[out.execution == "filled"]
    both = filled[filled.convergence_bp.notna()]
    sample = flow.support(filled)
    paired = flow.support(both)
    net = flow.hac_interval([(filled, "net", 1)])
    unpriced = int(flow.unpriced(out))
    narrowing = flow.hac_interval([(both, "convergence_bp", 1)])
    economics = "insufficient_evidence"
    if flow.adequate(sample) and not unpriced:
        if net["upper"] < flow.MIN_NET_BP:
            economics = "minimum_effect_excluded"
        elif net["mean"] >= flow.MIN_NET_BP and net["lower"] > 0:
            economics = "observed_threshold_met"
        else:
            economics = "minimum_effect_unconfirmed"
    has_joint_coverage = flow.adequate(paired) and len(both) == len(filled) and not unpriced
    result = {
        "signals": len(out),
        **sample,
        "cancelled_entry": int(out.execution.eq("cancelled_entry").sum()),
        "unpriced_exits": unpriced,
        "delayed_exits": int(filled.exit_delay_minutes.gt(0).sum()),
        "net_bp": net,
        "paired_spot": {
            **paired,
            "unpriced_spot": len(filled) - len(both),
            "convergence_bp": narrowing,
            "perp_correction_bp": flow.hac_interval([(both, "perp_correction_bp", 1)]),
            "spot_catchup_bp": flow.hac_interval([(both, "spot_catchup_bp", 1)]),
        },
        "verdict": {
            "economics": economics,
            "advances": economics == "observed_threshold_met"
            and has_joint_coverage
            and narrowing["lower"] > 0,
        },
    }
    if not filled.empty:
        fields = ["gross", "fee", "spread", "slippage", "funding", "fee_only", "stress"]
        result["means_bp"] = {k: float(filled[k].mean()) for k in fields}
        result["win_rate"] = float(filled.net.gt(0).mean())
        result["net_usdt_fixed_300"] = float(filled.net_usdt_fixed_300.sum())
        result["median_abs_signal_residual_bp"] = float(filled.residual_bp.abs().median())
    return result


def checked_spot():
    quality = spot_archive.ROOT / "spot_quality.json"
    report = json.loads(quality.read_text(encoding="utf8"))
    if report["qualified"] is not True or report["minutes"] != (flow.END - flow.START) // MINUTE:
        raise ValueError("The full Binance spot series is required. See spot_quality.json")
    for filename, key in (
        ("spot_sources.json", "sources_sha256"),
        ("spot_audit_days.json", "provenance_sha256"),
        ("bars_verified.parquet", "parquet_sha256"),
    ):
        if ar.file_sha(spot_archive.ROOT / filename) != report[key]:
            raise ValueError(f"Hash mismatch in spot {filename}")
    spot = pd.read_parquet(spot_archive.ROOT / "bars_verified.parquet", columns=bars_check.COLS)
    quiet = spot.trades.eq(0)
    if (
        not np.array_equal(spot.open_ms, np.arange(flow.START, flow.END, MINUTE))
        or not ar.valid_bar_rows(spot.loc[~quiet]).all()
        or not spot.loc[quiet, spot_archive.PRICES].isna().all().all()
        or not spot.loc[quiet, ["quote_volume", "taker_buy_quote"]].eq(0).all().all()
    ):
        raise ValueError("Invalid spot grid, market minute or verified absence-of-trade label")
    return spot[TRADE_FIELDS], {**report, "quality_sha256": ar.file_sha(quality)}


def diagnostics(out):
    closed = out[out.execution == "filled"].copy()
    closed["year"] = pd.to_datetime(closed.entry_ms, unit="ms", utc=True).dt.year
    return {
        "year": {
            str(y): {"closed": len(part), "mean_net_bp": float(part.net.mean())}
            for y, part in closed.groupby("year")
        },
        "side": {
            "long" if side > 0 else "short": {
                "closed": len(part),
                "mean_net_bp": float(part.net.mean()),
            }
            for side, part in closed.groupby("side")
        },
        "abs_signal_at_least_22_bp": results(out[out.residual_bp.abs() >= 22]),
    }


def main():
    spot, spot_evidence = checked_spot()
    perp, funding, perp_evidence = flow.load_input()
    perp = perp[TRADE_FIELDS]
    event, calibration = choose(signals(perp, spot))
    ledger = trade(event[event.selection == "selected"], perp, spot, funding)
    output = ar.BASE / "results"
    output.mkdir(exist_ok=True)
    hashes = {}
    for label, frame in (("events", event), ("trades", ledger)):
        path = output / f"basis_{label}.parquet"
        frame.to_parquet(path, index=False, compression="zstd")
        hashes[label + "_sha256"] = ar.file_sha(path)
    report = {
        "research": "BTCUSDT Binance: spot and linear perpetual",
        "rows_each": len(perp),
        "history_from_utc": ar.START.isoformat(),
        "until_exclusive_utc": ar.END.isoformat(),
        "holdout_from_utc": ar.iso(flow.CUTOFF),
        "spot_quality": spot_evidence,
        "perpetual_evidence": perp_evidence,
        "protocol_sha256": ar.file_sha(HERE / "basis_protocol.md"),
        "runner_sha256": ar.file_sha(Path(__file__)),
        "ledger_hashes": hashes,
        "calibration": calibration,
        "holdout_selection": {k: int(v) for k, v in event.selection.value_counts().items()},
        "holdout": results(ledger),
        "diagnostics": diagnostics(ledger),
    }
    ar.save_json(HERE / "basis_result.json", report)
    print(json.dumps(report["holdout"], indent=2), flush=True)


if __name__ == "__main__":
    main()
