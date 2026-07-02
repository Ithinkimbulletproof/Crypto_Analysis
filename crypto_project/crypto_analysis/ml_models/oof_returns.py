"""OOS-доходности сигнала для экономического ValidationGate (3c).

Считает реализованный PnL сделок, которые ПРЕДСКАЗАЛА модель на OOF-барах, той же
path-aware симуляцией SL/TP/trailing, что и таргет (train_models `_simulate_direction`).
Даёт денежные метрики (Sharpe / Profit Factor / PSR) поверх F1 — F1 ≠ PnL.

ВАЖНО: это ЗЕРКАЛО логики таргета, вынесенное отдельно, чтобы НЕ трогать рабочий
target-путь (правка там изменила бы модели). Если меняешь барьерную логику в
train_models `_simulate_direction` — синхронизируй здесь. Для VALIDATION-метрики
допускается лёгкий дрейф; это не источник истины для обучения.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class SimParams:
    sl_mult: float
    tp_mult: float
    max_holding: int
    trailing_activation: float
    sl_min: float
    sl_max: float
    tp_min: float
    tp_max: float
    lock_ratio: float
    lock_150: float
    lock_200: float
    fee_round_trip: float


def compute_atr(high, low, close, period: int = 14) -> np.ndarray:
    """ATR-14 идентична таргету/бэктесту (strategy_utils.compute_atr_series)."""
    high = np.asarray(high, float); low = np.asarray(low, float); close = np.asarray(close, float)
    n = len(close)
    if n == 0:
        return np.array([])
    high_low = np.abs(high - low)
    high_close = np.empty(n); low_close = np.empty(n)
    high_close[0] = high_low[0]; low_close[0] = high_low[0]
    high_close[1:] = np.abs(high[1:] - close[:-1])
    low_close[1:] = np.abs(low[1:] - close[:-1])
    tr = np.maximum(high_low, np.maximum(high_close, low_close))
    return pd.Series(tr).rolling(period, min_periods=1).mean().values


def simulate_trade(entry_idx: int, direction: str, close, high, low, atr,
                   p: SimParams) -> float:
    """PnL одной сделки (после комиссий). Зеркало _simulate_direction."""
    n = len(close)
    entry_price = close[entry_idx]
    cur_atr = atr[entry_idx]
    if cur_atr <= 0 or np.isnan(cur_atr) or entry_price <= 0:
        return 0.0

    sl_pct = np.clip(cur_atr * p.sl_mult / entry_price, p.sl_min, p.sl_max)
    tp_pct = np.clip(cur_atr * p.tp_mult / entry_price, p.tp_min, p.tp_max)

    if direction == "LONG":
        sl_price = entry_price * (1 - sl_pct)
        tp_price = entry_price * (1 + tp_pct)
    else:
        sl_price = entry_price * (1 + sl_pct)
        tp_price = entry_price * (1 - tp_pct)

    trailing_active = False
    end_idx = min(entry_idx + p.max_holding, n - 1)

    for k in range(entry_idx + 1, end_idx + 1):
        c_high = high[k]; c_low = low[k]

        if trailing_active and tp_pct > 0:
            extreme = c_high if direction == "LONG" else c_low
            if direction == "LONG":
                progress = (extreme - entry_price) / entry_price / tp_pct
            else:
                progress = (entry_price - extreme) / entry_price / tp_pct
            if progress >= p.trailing_activation:
                lock = (p.lock_200 if progress >= 2.0
                        else p.lock_150 if progress >= 1.5 else p.lock_ratio)
                if direction == "LONG":
                    sl_price = max(sl_price, entry_price + lock * (extreme - entry_price))
                else:
                    sl_price = min(sl_price, entry_price - lock * (entry_price - extreme))

        if direction == "LONG":
            if c_low <= sl_price:
                return (sl_price - entry_price) / entry_price - p.fee_round_trip
            if not trailing_active and c_high >= tp_price:
                trailing_active = True
                progress = (c_high - entry_price) / entry_price / tp_pct if tp_pct > 0 else 0
                if progress >= p.trailing_activation:
                    lock = (p.lock_200 if progress >= 2.0
                            else p.lock_150 if progress >= 1.5 else p.lock_ratio)
                    sl_price = max(sl_price, entry_price + lock * (c_high - entry_price))
        else:
            if c_high >= sl_price:
                return (entry_price - sl_price) / entry_price - p.fee_round_trip
            if not trailing_active and c_low <= tp_price:
                trailing_active = True
                progress = (entry_price - c_low) / entry_price / tp_pct if tp_pct > 0 else 0
                if progress >= p.trailing_activation:
                    lock = (p.lock_200 if progress >= 2.0
                            else p.lock_150 if progress >= 1.5 else p.lock_ratio)
                    sl_price = min(sl_price, entry_price - lock * (entry_price - c_low))

    exit_price = close[min(end_idx, n - 1)]
    if direction == "LONG":
        return (exit_price - entry_price) / entry_price - p.fee_round_trip
    return (entry_price - exit_price) / entry_price - p.fee_round_trip


def simulate_signal_returns(pred_classes, close, high, low, atr,
                            p: SimParams, entry_positions=None) -> np.ndarray:
    """Массив PnL по сделкам, которые предсказала модель (class 2=LONG, 0=SHORT).

    ``entry_positions`` — позиции баров-входов в полных массивах цен (для OOF,
    разбросанных по фолдам); по умолчанию 0..len-1. NO_TRADE (class 1) пропускается.
    """
    close = np.asarray(close, float); high = np.asarray(high, float)
    low = np.asarray(low, float); atr = np.asarray(atr, float)
    pred_classes = np.asarray(pred_classes, int)
    if entry_positions is None:
        entry_positions = np.arange(len(pred_classes))
    else:
        entry_positions = np.asarray(entry_positions, int)

    returns = []
    for pred, idx in zip(pred_classes, entry_positions):
        if pred == 2:
            returns.append(simulate_trade(idx, "LONG", close, high, low, atr, p))
        elif pred == 0:
            returns.append(simulate_trade(idx, "SHORT", close, high, low, atr, p))
    return np.asarray(returns, dtype=float)


def build_sim_params(horizon: str) -> SimParams:
    """Собирает SimParams из strategy_config для горизонта (как таргет ~359-383)."""
    from crypto_analysis.trading.strategy_config import (
        ADAPTIVE_SL_MIN, ADAPTIVE_SL_MAX, ADAPTIVE_TP_MIN, ADAPTIVE_TP_MAX,
        MAX_HOLDING_PERIODS, TRAILING_LOCK_RATIO, TRAILING_LOCK_150,
        TRAILING_LOCK_200, DEFAULT_SLIPPAGE, TAKER_FEE,
        sl_multipliers_for, tp_multipliers_for, trailing_activation_for,
    )
    strength = "very_strong"
    return SimParams(
        sl_mult=sl_multipliers_for(horizon).get(strength, 3.0),
        tp_mult=tp_multipliers_for(horizon).get(strength, 2.0),
        max_holding=MAX_HOLDING_PERIODS.get(horizon, 36),
        trailing_activation=trailing_activation_for(horizon),
        sl_min=ADAPTIVE_SL_MIN, sl_max=ADAPTIVE_SL_MAX,
        tp_min=ADAPTIVE_TP_MIN, tp_max=ADAPTIVE_TP_MAX,
        lock_ratio=TRAILING_LOCK_RATIO, lock_150=TRAILING_LOCK_150,
        lock_200=TRAILING_LOCK_200,
        fee_round_trip=TAKER_FEE * 2 + DEFAULT_SLIPPAGE * 2,
    )


def oof_economic_metrics(pred_classes, close, high, low, horizon: str,
                         entry_positions=None) -> dict:
    """OOF-предсказания → {sharpe, profit_factor, deflated_sharpe(=PSR), n_trades}.

    deflated_sharpe здесь = PSR (P(SR>0)) — в авто-ретрейне нет Optuna-sweep, так
    что multiple-testing дефляции нет (полный DSR с trial-Sharpes — в bulk-tune).
    """
    from crypto_analysis.ml_models.deflated_sharpe import (
        economic_summary, probabilistic_sharpe_ratio,
    )
    atr = compute_atr(high, low, close)
    p = build_sim_params(horizon)
    returns = simulate_signal_returns(pred_classes, close, high, low, atr, p,
                                      entry_positions=entry_positions)
    summary = economic_summary(returns)
    psr = probabilistic_sharpe_ratio(
        summary["sharpe"], summary["n_obs"], sr_benchmark=0.0,
        skew=summary["skew"], kurtosis=summary["kurtosis"],
    ) if summary["n_obs"] >= 2 else float("nan")
    return {
        "sharpe": summary["sharpe"],
        "profit_factor": summary["profit_factor"],
        "deflated_sharpe": psr,
        "n_trades": summary["n_obs"],
    }
