"""
Grid backtest simulation — запуск grid-стратегии на исторических данных.

Единая реализация для run_single_backtest и run_portfolio_backtest.
Не содержит live-логики (ордера, Bybit API и т.д.).

Приведено в соответствие с live (G1):
  - buy_levels = только уровни НИЖЕ текущей цены
  - actual_levels ограничен GRID_NUM_LEVELS
  - stale policy: bought > GRID_STALE_HOURS → force close (убыток)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from crypto_analysis.trading.grid_trading import (
    DEFAULT_GRID_PARAMS,
    GridParams,
    apply_fee_floor,
    compute_grid_params,
)
from crypto_analysis.trading.strategy_config import GRID_FEE_PER_FILL
from crypto_analysis.trading.strategy_utils import compute_bb_series, compute_atr_series


@dataclass
class GridBacktestResult:
    trades: list[dict] = field(default_factory=list)
    total_pnl: float = 0.0
    fee_total: float = 0.0
    trade_count: int = 0
    block_counts: dict[str, int] = field(
        default_factory=lambda: {"hmm": 0, "bb_narrow": 0, "adx": 0, "ml_signal": 0}
    )
    bars_active: int = 0
    size_sum: float = 0.0
    fills_sum: int = 0
    stale_count: int = 0
    stale_loss: float = 0.0
    # G0.2 — периодический ряд для Sharpe/Deflated-Sharpe/Calmar (тюнер G0.3).
    # bar_returns[i] = чистый реализованный PnL на баре (start_index + i), net of fees.
    # equity_curve[i] = кумулятивный реализованный PnL до этого бара включительно.
    bar_returns: list[float] = field(default_factory=list)
    equity_curve: list[float] = field(default_factory=list)


def simulate_grid_on_history(
    history: pd.DataFrame,
    signals_df: pd.DataFrame,
    adx_series: pd.Series,
    currency: str,
    start_index: int = 0,
    signal_pairs: set[str] | None = None,
    collect_trades: bool = True,
    params: "GridParams | None" = None,
) -> GridBacktestResult:
    """
    Прогнать grid-стратегию по историческим барам.

    Логика приведена в соответствие с live run_grid_cycle:
      - Уровни только НИЖЕ текущей цены (buy-side)
      - Число уровней ограничено GRID_NUM_LEVELS
      - Stale policy: bought fill старше GRID_STALE_HOURS закрывается по текущей цене
    """
    p = params if params is not None else DEFAULT_GRID_PARAMS
    result = GridBacktestResult()

    close_prices = history["close_price"]
    bb_lower, bb_upper = compute_bb_series(close_prices, p.bb_window)
    grid_atr = compute_atr_series(
        history["high_price"], history["low_price"], close_prices, p.atr_window
    )

    hmm_states = (
        signals_df["hmm_state"]
        if "hmm_state" in signals_df.columns
        else pd.Series([-1] * len(signals_df), index=signals_df.index)
    )

    use_ml = signal_pairs is not None and currency in signal_pairs

    grid_active = False
    grid_levels: list[float] = []
    # fills: {level: {"filled": bool, "buy_price": float, "bought_bar": int}}
    grid_fills: dict[float, dict] = {}
    grid_step = 0.0
    cum_pnl = 0.0

    for gi in range(start_index, len(history)):
        bar_pnl = 0.0
        hmm_st = int(hmm_states.iloc[gi]) if gi < len(hmm_states) else -1
        bbl = bb_lower.iloc[gi] if gi < len(bb_lower) else np.nan
        bbu = bb_upper.iloc[gi] if gi < len(bb_upper) else np.nan
        c_high = float(history["high_price"].iloc[gi])
        c_low = float(history["low_price"].iloc[gi])
        c_close = float(close_prices.iloc[gi])
        c_atr = grid_atr.iloc[gi] if gi < len(grid_atr) else np.nan

        bb_valid = not pd.isna(bbl) and not pd.isna(bbu) and bbu > bbl
        bb_width_pct = (bbu - bbl) / c_close if bb_valid and c_close > 0 else 0
        atr_pct = c_atr / c_close if not pd.isna(c_atr) and c_close > 0 else 0

        gi_adx = (
            float(adx_series.iloc[gi])
            if gi < len(adx_series) and not pd.isna(adx_series.iloc[gi])
            else None
        )

        if use_ml and gi < len(signals_df):
            gi_signal = signals_df.iloc[gi]["signal"]
            gi_strength = signals_df.iloc[gi]["signal_strength"]
        else:
            gi_signal = "HOLD"
            gi_strength = "weak"

        gp = compute_grid_params(
            bb_width_pct=bb_width_pct,
            atr_pct=atr_pct,
            adx_value=gi_adx,
            hmm_state=hmm_st,
            ml_signal=gi_signal,
            ml_signal_strength=gi_strength,
            currency=currency,
            params=p,
        )

        if gp["active"]:
            result.bars_active += 1
            if not grid_active:
                grid_active = True
                bb_step = (bbu - bbl) / (p.num_levels + 1)
                min_step = (
                    c_atr * p.min_step_atr_mult * gp["step_mult"]
                    if not pd.isna(c_atr)
                    else bb_step
                )
                grid_step = max(bb_step, min_step)
                grid_step = apply_fee_floor(grid_step, c_close, p)  # G0.4
                actual_levels = max(2, int((bbu - bbl) / grid_step) - 1)
                actual_levels = min(actual_levels, p.num_levels)
                all_levels = [bbl + grid_step * (k + 1) for k in range(actual_levels)]
                grid_levels = [lvl for lvl in all_levels if lvl < c_close]
                grid_fills = {
                    lvl: {"filled": False, "buy_price": 0.0, "bought_bar": 0}
                    for lvl in grid_levels
                }

            g_order_size = gp["order_size_usd"]
            g_max_fills = gp["max_fills"]
            result.size_sum += g_order_size
            result.fills_sum += g_max_fills

            open_count = sum(1 for v in grid_fills.values() if v["filled"])

            # --- Stale policy: force close fills held > GRID_STALE_HOURS bars ---
            for lvl in grid_levels:
                if not grid_fills[lvl]["filled"]:
                    continue
                bars_held = gi - grid_fills[lvl]["bought_bar"]
                if bars_held >= p.stale_hours:
                    buy_price = grid_fills[lvl]["buy_price"]
                    pnl = ((c_close - buy_price) / buy_price) * g_order_size
                    fee_cost = GRID_FEE_PER_FILL * g_order_size
                    pnl -= fee_cost
                    result.total_pnl += pnl
                    result.fee_total += fee_cost
                    result.stale_count += 1
                    result.stale_loss += pnl
                    bar_pnl += pnl
                    if collect_trades:
                        result.trades.append({
                            "time": history["date"].iloc[gi],
                            "level": lvl,
                            "pnl": pnl,
                            "reason": "stale",
                        })
                    grid_fills[lvl] = {"filled": False, "buy_price": 0.0, "bought_bar": 0}
                    open_count -= 1

            # --- Normal grid logic: buy at level, sell at level + step ---
            for lvl in grid_levels:
                if not grid_fills[lvl]["filled"] and c_low <= lvl:
                    if open_count < g_max_fills:
                        grid_fills[lvl] = {
                            "filled": True,
                            "buy_price": lvl,
                            "bought_bar": gi,
                        }
                        open_count += 1
                elif grid_fills[lvl]["filled"] and c_high >= lvl + grid_step:
                    buy_price = grid_fills[lvl]["buy_price"]
                    pnl = (grid_step / buy_price) * g_order_size
                    fee_cost = GRID_FEE_PER_FILL * g_order_size
                    pnl -= fee_cost
                    result.total_pnl += pnl
                    result.trade_count += 1
                    result.fee_total += fee_cost
                    bar_pnl += pnl
                    if collect_trades:
                        result.trades.append({
                            "time": history["date"].iloc[gi],
                            "level": lvl,
                            "pnl": pnl,
                            "reason": "tp",
                        })
                    grid_fills[lvl] = {"filled": False, "buy_price": 0.0, "bought_bar": 0}
                    open_count -= 1
        else:
            br = gp["block_reason"]
            if br in result.block_counts:
                result.block_counts[br] += 1
            if grid_active:
                grid_active = False

        cum_pnl += bar_pnl
        result.bar_returns.append(bar_pnl)
        result.equity_curve.append(cum_pnl)

    return result
