"""Offline first-passage study. See round_protocol.md for the frozen rules."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from research.intraday_backfill import funding_test
from research.intraday_history import archive
from research.intraday_history import flow_test as flow

HERE = Path(__file__).resolve().parent
MINUTE, HOUR, DAY = flow.MINUTE, flow.HOUR, flow.DAY
SLOT = 8 * HOUR
HOLD = HOUR
AGE = 365 * DAY
FEATURES = ["log_price", "log_volatility", "prior_move_bp", "signal_move"]
LIMITS = np.array([np.log(1.5), np.log(2), 100.0, 1.5])


def signals(bars, cutoff=flow.CUTOFF):
    """The audited grid is continuous. Exclude the signal minute from both extrema."""
    clock = bars.open_ms.to_numpy() + MINUTE
    if not np.all(np.diff(clock) == MINUTE):
        raise ValueError("Missing or unordered minutes")
    eligible = (clock >= cutoff) & bars.trades.gt(0).rolling(1441).min().eq(1).to_numpy()
    high = bars.high.rolling(1440).max().shift().to_numpy()
    low = bars.low.rolling(1440).min().shift().to_numpy()
    close = bars.close.to_numpy()
    events = []
    for grid, offset in (("round", 0), ("control", 371)):
        above = offset + 1000 * (np.floor((high - offset) / 1000) + 1)
        below = offset + 1000 * (np.ceil((low - offset) / 1000) - 1)
        up = close > above
        i = np.flatnonzero(eligible & (up | (close < below)))
        side = np.where(up[i], 1, -1)
        decision = clock[i]
        cycle = decision // SLOT * SLOT
        allowed = (decision > cycle) & (decision + MINUTE + HOLD < cycle + SLOT)
        first = np.zeros(len(i), dtype=bool)
        first[allowed] = ~pd.Index(cycle[allowed]).duplicated()

        # Compute features on candidate rows only. The 60 returns end at i-1.
        past = np.log(close[i[:, None] + np.arange(-61, 0)])
        sigma = np.linalg.norm(np.diff(past, axis=1), axis=1)
        log_vol = np.log(sigma, where=sigma > 0, out=np.full(len(i), np.nan))
        events.append(
            pd.DataFrame(
                {
                    "decision_ms": decision,
                    "cycle_ms": cycle,
                    "grid": grid,
                    "side": side,
                    "level": np.where(up[i], above[i], below[i]).astype(np.int64),
                    "prior_high": high[i],
                    "prior_low": low[i],
                    "signal_close": close[i],
                    "selection": np.select(
                        [~allowed, first], ["outside_window", "selected"], default="later_in_cycle"
                    ),
                    "log_price": past[:, -1],
                    "log_volatility": log_vol,
                    "prior_move_bp": side * 10000 * (past[:, -1] - past[:, 0]),
                    "signal_move": np.arcsinh(side * 1000 * np.log(close[i] / close[i - 1])),
                }
            )
        )
    out = pd.concat(events, ignore_index=True)
    out["simultaneous_round"] = out.decision_ms.isin(events[0].decision_ms)
    return out.sort_values(["decision_ms", "grid"], ignore_index=True)


def match_controls(primary, controls):
    """One earlier control per breakout, without replacement or execution information."""
    c = controls.sort_values("decision_ms", ascending=False)
    available = ~c.simultaneous_round.to_numpy()
    time = c.decision_ms.to_numpy()
    x = c[FEATURES].to_numpy()
    pairs = []
    for row in primary.sort_values("decision_ms").itertuples():
        lag = row.decision_ms - time
        delta = (x - [getattr(row, k) for k in FEATURES]) / LIMITS
        ok = (
            available
            & (c.side.to_numpy() == row.side)
            & (c.cycle_ms.to_numpy() < row.cycle_ms)
            & (lag <= AGE)
            & (np.abs(delta) <= 1).all(axis=1)
        )
        if not ok.any():
            continue
        clock = np.abs((lag + DAY // 2) % DAY - DAY // 2)
        distance = (delta**2).sum(axis=1) + (lag / AGE) ** 2 + (clock / SLOT) ** 2
        j = int(np.argmin(np.where(ok, distance, np.inf)))
        available[j] = False
        pairs.append((row.decision_ms, time[j], lag[j] / DAY, distance[j]))
    return pd.DataFrame(pairs, columns=["round_ms", "control_ms", "lag_days", "distance"])


def trade(orders, bars, funding):
    out = orders.copy()
    entry = out.decision_ms.to_numpy() + MINUTE
    target = entry + HOLD
    if ((entry < bars.open_ms.iloc[0]) | (target > bars.open_ms.iloc[-1])).any():
        raise ValueError("Execution outside archive")
    prints = bars.loc[bars.trades.gt(0), ["open_ms", "open"]].set_index("open_ms").open
    entry_ref = prints.reindex(entry).to_numpy()
    # The first trade can occur anywhere within its minute. Guard the whole exit minute.
    last = prints.index.to_numpy()
    end = np.append(last, -1)[last.searchsorted(target)]
    missing = (end < target) | (end >= out.cycle_ms.to_numpy() + SLOT)
    near_funding = np.searchsorted(funding, entry - 15_000) != np.searchsorted(
        funding, end + MINUTE + 15_000, side="right"
    )
    out["execution"] = np.select(
        [np.isnan(entry_ref), missing, near_funding],
        ["cancelled_entry", "unpriced_exit", "unpriced_funding"],
        default="filled",
    )
    filled = out.execution.eq("filled").to_numpy()
    out["entry_ms"] = entry
    out["planned_exit_ms"] = target
    out["exit_ms"] = pd.array(np.where(filled, end, np.nan), dtype="Int64")
    out["exit_delay_minutes"] = (out.exit_ms - target) // MINUTE
    out["entry_ref"] = entry_ref
    out["exit_ref"] = np.where(filled, prints.reindex(end).to_numpy(), np.nan)
    out["entry_fill"] = out.entry_ref * (1 + out.side * (flow.SPREAD + flow.SLIP))
    out["exit_fill"] = out.exit_ref * (1 - out.side * (flow.SPREAD + flow.SLIP))
    args = (out.side, out.entry_ref, out.exit_ref, 0.0)
    for field, value in funding_test.pnl(*args, flow.SPREAD, flow.SLIP).items():
        out[field] = value
    out["fee_only"] = funding_test.pnl(*args, 0, 0)["net"]
    out["stress"] = funding_test.pnl(*args, 2 * flow.SPREAD, 2 * flow.SLIP)["net"]
    out["net_usdt_fixed_300"] = 300 * out.net / 10000
    return out


def comparison(primary, controls, pairs):
    a = primary.set_index("decision_ms").loc[pairs.round_ms]
    b = controls.set_index("decision_ms").loc[pairs.control_ms]
    unresolved = int(flow.unpriced(a) + flow.unpriced(b))
    complete = a.execution.eq("filled").to_numpy() & b.execution.eq("filled").to_numpy()
    a, b = a[complete], b[complete]
    result = {
        "formed": len(pairs),
        **flow.support(a),
        "unpriced_legs": unresolved,
        "median_lag_days": float(pairs.lag_days.median()) if len(pairs) else None,
        "net_increment_bp": flow.hac_interval([(a, "net", 1), (b, "net", -1)]),
    }
    if len(a) >= 2:
        smd = {}
        for k in FEATURES:
            scale = np.sqrt((a[k].var() + b[k].var()) / 2)
            delta = a[k].mean() - b[k].mean()
            smd[k] = float(delta / scale) if scale else (0.0 if delta == 0 else None)
        result.update(
            round_net_bp=float(a.net.mean()),
            control_net_bp=float(b.net.mean()),
            standardized_mean_differences=smd,
            balanced=all(v is not None and abs(v) <= 0.20 for v in smd.values()),
        )
    return result


def diagnostics(ledger):
    filled = ledger[ledger.execution.eq("filled")]
    year = pd.to_datetime(filled.entry_ms, unit="ms", utc=True).dt.year
    side = filled.side.map({1: "long", -1: "short"})
    return {
        name: {
            str(k): {"closed": len(g), "net_bp": float(g.net.mean())}
            for k, g in filled.groupby(group)
        }
        for name, group in (("year", year), ("side", side))
    }


def main():
    bars, funding, evidence = flow.load_input()
    events = signals(bars)
    selected = events[events.selection.eq("selected")]
    primary = selected[selected.grid.eq("round")]
    controls = selected[selected.grid.eq("control")]
    pairs = match_controls(primary, controls)
    primary = trade(primary, bars, funding)
    controls = trade(controls, bars, funding)
    rule = flow.rule_summary(primary)
    matched = comparison(primary, controls, pairs)
    outputs = flow.DATA / "results"
    outputs.mkdir(exist_ok=True)
    hashes = {}
    for label, frame in (
        ("events", events),
        ("round", primary),
        ("control", controls),
        ("pairs", pairs),
    ):
        path = outputs / f"round_{label}.parquet"
        frame.to_parquet(path, index=False, compression="zstd")
        hashes[label] = archive.file_sha(path)
    result = {
        "symbol": "BTCUSDT",
        "history_from_utc": archive.iso(flow.START),
        "evaluation_from_utc": archive.iso(flow.CUTOFF),
        "until_exclusive_utc": archive.iso(flow.END),
        "rows": len(bars),
        "confirmed_idle_minutes": int(bars.trades.eq(0).sum()),
        "funding_events": len(funding),
        "archive": evidence,
        "protocol_sha256": archive.file_sha(HERE / "round_protocol.md"),
        "runner_sha256": archive.file_sha(Path(__file__)),
        "ledger_sha256": hashes,
        "selection_counts": {
            grid: {k: int(v) for k, v in g.selection.value_counts().items()}
            for grid, g in events.groupby("grid")
        },
        "controls_also_crossing_round": int(controls.simultaneous_round.sum()),
        "round": rule,
        "matched": matched,
        "diagnostics": diagnostics(primary),
        "verdict": flow.conclusion(rule, matched),
    }
    archive.save_json(HERE / "round_result.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
