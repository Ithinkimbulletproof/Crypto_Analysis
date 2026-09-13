"""
Grid backtest simulation — запуск grid-стратегии на исторических данных.

Единая реализация для run_single_backtest и run_portfolio_backtest.
Не содержит live-логики (ордера, Bybit API и т.д.).

Приведено в соответствие с live run_grid_cycle:
  - buy_levels = только уровни НИЖЕ текущей цены
  - actual_levels ограничен GRID_NUM_LEVELS
  - stale policy: bought дольше GRID_STALE_HOURS ЧАСОВ по реальным меткам
    времени (не «столько же баров») → force close (реализованный PnL)
  - recenter: цена ушла за BB на recenter_bb_mult × ширину → ликвидация + пересбор
  - при gate-off / recenter / конце истории открытый инвентарь ЛИКВИДИРУЕТСЯ по
    текущей цене (реализуется прибыль ИЛИ убыток) — не теряется молча
  - slippage_frac: проскальзывание на сторону (buy+sell), сверх round-trip-fee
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
from crypto_analysis.trading.strategy_utils import compute_atr_series, compute_bb_series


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
    recenter_count: int = 0
    # Принудительные закрытия инвентаря (gate-off / recenter / конец истории):
    # раньше терялись молча, теперь реализуют PnL (обычно убыток в тренде).
    forced_count: int = 0
    forced_loss: float = 0.0
    # G0.2 — периодический ряд для Sharpe/Deflated-Sharpe/Calmar (тюнер G0.3).
    # bar_returns[i] = чистый реализованный PnL на баре (start_index + i), net of costs.
    # equity_curve[i] = кумулятивный реализованный PnL до этого бара включительно.
    bar_returns: list[float] = field(default_factory=list)
    equity_curve: list[float] = field(default_factory=list)


def _close_long(
    buy_price: float,
    size: float,
    exit_price: float,
    params: GridParams,
    slippage_frac: float,
) -> tuple[float, float]:
    """Реализованный PnL закрытия длинной позиции + удержанная комиссия.

    gross = (exit-buy)/buy · size; costs = round-trip fee + 2·slippage (обе стороны).
    """
    gross = ((exit_price - buy_price) / buy_price) * size if buy_price > 0 else 0.0
    fee = params.fee_per_fill * size
    slip = 2.0 * slippage_frac * size
    return gross - fee - slip, fee


def _bar_hours(history: pd.DataFrame) -> np.ndarray:
    """Часы от первого бара для каждого бара истории.

    Stale-политика задаётся в ЧАСАХ (stale_hours) и в live считается по
    реальным меткам времени. Раньше бэктест сравнивал разницу ИНДЕКСОВ баров
    с тем же числом — это совпадает, только пока бары строго часовые и в
    истории нет пропусков. При отсутствии/непригодности колонки date
    откатываемся на номер бара (прежнее поведение).
    """
    if "date" not in history.columns:
        return np.arange(len(history), dtype=float)
    dates = pd.to_datetime(history["date"], errors="coerce", utc=True)
    if dates.isna().all():
        return np.arange(len(history), dtype=float)
    hours = (dates - dates.iloc[0]).dt.total_seconds().to_numpy() / 3600.0
    return np.nan_to_num(hours, nan=0.0)


def _should_recenter(bb_lower: float, bb_upper: float, price: float, mult: float) -> bool:
    """Паритет с live _should_recenter_grid: цена вышла за BB на mult × ширину."""
    if not bb_lower or not bb_upper or bb_upper <= bb_lower:
        return False
    threshold = (bb_upper - bb_lower) * mult
    return price > bb_upper + threshold or price < bb_lower - threshold


def _liquidate_inventory(
    grid_fills: dict,
    exit_price: float,
    params: GridParams,
    slippage_frac: float,
    result: GridBacktestResult,
    reason: str,
    collect_trades: bool,
    history: pd.DataFrame,
    gi: int,
) -> float:
    """Закрыть ВЕСЬ открытый инвентарь по exit_price (реализовать PnL). Возвращает
    суммарный реализованный PnL (для bar_pnl). Обновляет result.forced_*."""
    pnl_sum = 0.0
    for lvl, f in grid_fills.items():
        if not f.get("filled"):
            continue
        pnl, fee = _close_long(f["buy_price"], f["size"], exit_price, params, slippage_frac)
        result.total_pnl += pnl
        result.fee_total += fee
        result.forced_count += 1
        result.forced_loss += pnl
        pnl_sum += pnl
        if collect_trades:
            result.trades.append(
                {
                    "time": history["date"].iloc[gi],
                    "level": lvl,
                    "pnl": pnl,
                    "reason": reason,
                }
            )
        f["filled"] = False
    return pnl_sum


def simulate_grid_on_history(
    history: pd.DataFrame,
    signals_df: pd.DataFrame,
    adx_series: pd.Series,
    currency: str,
    start_index: int = 0,
    signal_pairs: set[str] | None = None,
    collect_trades: bool = True,
    params: GridParams | None = None,
    slippage_frac: float = 0.0,
) -> GridBacktestResult:
    """
    Прогнать grid-стратегию по историческим барам.

    Логика приведена в соответствие с live run_grid_cycle: buy-side уровни,
    ограничение GRID_NUM_LEVELS, stale-close, recenter при уходе цены за BB,
    ликвидация инвентаря при gate-off/recenter/конце истории.

    slippage_frac — проскальзывание на сторону (round-trip = 2×), сверх fee.
    """
    p = params if params is not None else DEFAULT_GRID_PARAMS
    result = GridBacktestResult()

    close_prices = history["close_price"]
    bar_hours = _bar_hours(history)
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
    # fills: {level: {"filled": bool, "buy_price": float, "bought_bar": int, "size": float}}
    grid_fills: dict[float, dict] = {}
    grid_step = 0.0
    grid_bb_lower = 0.0
    grid_bb_upper = 0.0
    cum_pnl = 0.0
    last_index = len(history) - 1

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
            g_order_size = gp["order_size_usd"]
            g_max_fills = gp["max_fills"]

            # --- Recenter (паритет с live): цена ушла за BB → ликвидируем и пересобираем ---
            if grid_active and _should_recenter(
                grid_bb_lower, grid_bb_upper, c_close, p.recenter_bb_mult
            ):
                bar_pnl += _liquidate_inventory(
                    grid_fills,
                    c_close,
                    p,
                    slippage_frac,
                    result,
                    "recenter",
                    collect_trades,
                    history,
                    gi,
                )
                result.recenter_count += 1
                grid_active = False

            # --- (Пере)сбор сетки на активации (только при валидном BB) ---
            if not grid_active:
                if not bb_valid:
                    cum_pnl += bar_pnl
                    result.bar_returns.append(bar_pnl)
                    result.equity_curve.append(cum_pnl)
                    continue
                grid_active = True
                bb_step = (bbu - bbl) / (p.num_levels + 1)
                min_step = (
                    c_atr * p.min_step_atr_mult * gp["step_mult"] if not pd.isna(c_atr) else bb_step
                )
                grid_step = max(bb_step, min_step)
                grid_step = apply_fee_floor(grid_step, c_close, p)  # G0.4
                actual_levels = max(2, int((bbu - bbl) / grid_step) - 1)
                actual_levels = min(actual_levels, p.num_levels)
                all_levels = [bbl + grid_step * (k + 1) for k in range(actual_levels)]
                grid_levels = [lvl for lvl in all_levels if lvl < c_close]
                grid_fills = {
                    lvl: {"filled": False, "buy_price": 0.0, "bought_bar": 0, "size": 0.0}
                    for lvl in grid_levels
                }
                grid_bb_lower, grid_bb_upper = bbl, bbu

            result.size_sum += g_order_size
            result.fills_sum += g_max_fills

            open_count = sum(1 for v in grid_fills.values() if v["filled"])

            # --- Stale policy: force close fills held > stale_hours ЧАСОВ ---
            for lvl in grid_levels:
                f = grid_fills[lvl]
                if not f["filled"]:
                    continue
                if bar_hours[gi] - bar_hours[f["bought_bar"]] >= p.stale_hours:
                    pnl, fee = _close_long(f["buy_price"], f["size"], c_close, p, slippage_frac)
                    result.total_pnl += pnl
                    result.fee_total += fee
                    result.stale_count += 1
                    result.stale_loss += pnl
                    bar_pnl += pnl
                    if collect_trades:
                        result.trades.append(
                            {
                                "time": history["date"].iloc[gi],
                                "level": lvl,
                                "pnl": pnl,
                                "reason": "stale",
                            }
                        )
                    grid_fills[lvl] = {
                        "filled": False,
                        "buy_price": 0.0,
                        "bought_bar": 0,
                        "size": 0.0,
                    }
                    open_count -= 1

            # --- Normal grid logic: buy at level, sell at level + step ---
            for lvl in grid_levels:
                f = grid_fills[lvl]
                if not f["filled"] and c_low <= lvl:
                    if open_count < g_max_fills:
                        grid_fills[lvl] = {
                            "filled": True,
                            "buy_price": lvl,
                            "bought_bar": gi,
                            "size": g_order_size,
                        }
                        open_count += 1
                elif f["filled"] and c_high >= lvl + grid_step:
                    pnl, fee = _close_long(
                        f["buy_price"], f["size"], lvl + grid_step, p, slippage_frac
                    )
                    result.total_pnl += pnl
                    result.trade_count += 1
                    result.fee_total += fee
                    bar_pnl += pnl
                    if collect_trades:
                        result.trades.append(
                            {
                                "time": history["date"].iloc[gi],
                                "level": lvl,
                                "pnl": pnl,
                                "reason": "tp",
                            }
                        )
                    grid_fills[lvl] = {
                        "filled": False,
                        "buy_price": 0.0,
                        "bought_bar": 0,
                        "size": 0.0,
                    }
                    open_count -= 1

            # --- Конец истории: mark-to-market открытого инвентаря ---
            if gi == last_index:
                bar_pnl += _liquidate_inventory(
                    grid_fills,
                    c_close,
                    p,
                    slippage_frac,
                    result,
                    "eod",
                    collect_trades,
                    history,
                    gi,
                )
        else:
            br = gp["block_reason"]
            if br in result.block_counts:
                result.block_counts[br] += 1
            # Gate-off: ликвидируем открытый инвентарь (не теряем молча)
            if grid_active:
                bar_pnl += _liquidate_inventory(
                    grid_fills,
                    c_close,
                    p,
                    slippage_frac,
                    result,
                    "gate_off",
                    collect_trades,
                    history,
                    gi,
                )
                grid_active = False
                grid_levels = []
                grid_fills = {}

        cum_pnl += bar_pnl
        result.bar_returns.append(bar_pnl)
        result.equity_curve.append(cum_pnl)

    return result
