"""
Общие утилиты торговых стратегий.

Функции, которые ранее дублировались между backtest.py и live_monitor.py,
вынесены сюда для единообразного использования.
"""
from __future__ import annotations

import pandas as pd
import numpy as np

from crypto_analysis.trading.strategy_config import (
    TRAILING_ACTIVATION,
    TRAILING_LOCK_RATIO,
    TRAILING_LOCK_150,
    TRAILING_LOCK_200,
    STRENGTH_RANK,
)


# =====================================================================
# Trailing Stop
# =====================================================================
def trailing_sl(
    pos_type: str,
    entry_price: float,
    tp_pct: float,
    extreme_price: float,
    current_sl: float,
) -> float:
    """
    Вычислить новый trailing SL на основе максимума/минимума цены.

    Args:
        pos_type: "LONG" или "SHORT"
        entry_price: цена входа
        tp_pct: take-profit в долях (0.02 = 2%)
        extreme_price: максимальная (LONG) / минимальная (SHORT) цена с момента входа
        current_sl: текущий уровень stop-loss

    Returns:
        Новый SL (не хуже текущего).
    """
    if tp_pct <= 0:
        return current_sl

    if pos_type == "LONG":
        progress = (extreme_price - entry_price) / entry_price / tp_pct
    else:
        progress = (entry_price - extreme_price) / entry_price / tp_pct

    if progress < TRAILING_ACTIVATION:
        return current_sl

    if progress >= 2.0:
        lock = TRAILING_LOCK_200
    elif progress >= 1.5:
        lock = TRAILING_LOCK_150
    else:
        lock = TRAILING_LOCK_RATIO

    if pos_type == "LONG":
        new_sl = entry_price + lock * (extreme_price - entry_price)
        return max(current_sl, new_sl)
    else:
        new_sl = entry_price - lock * (entry_price - extreme_price)
        return min(current_sl, new_sl)


# =====================================================================
# Bollinger Bands (pandas Series version — для бэктеста)
# =====================================================================
def compute_bb_series(
    close_prices: pd.Series,
    window: int = 20,
) -> tuple[pd.Series, pd.Series]:
    """
    Bollinger Bands на всём ряде (для бэктеста).

    Returns:
        (lower_band, upper_band) как pd.Series.
    """
    mid = close_prices.rolling(window).mean()
    std = close_prices.rolling(window).std()
    return mid - 2 * std, mid + 2 * std


# =====================================================================
# ATR (pandas Series version — для бэктеста)
# =====================================================================
def compute_atr_series(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    window: int = 14,
) -> pd.Series:
    """
    Average True Range на всём ряде (для бэктеста).

    Returns:
        ATR как pd.Series.
    """
    tr = pd.DataFrame({
        "hl": high - low,
        "hc": (high - close.shift()).abs(),
        "lc": (low - close.shift()).abs(),
    }).max(axis=1)
    return tr.rolling(window, min_periods=1).mean()


# =====================================================================
# Выбор лучшего сигнала
# =====================================================================
def select_best_signal(candidates: list[dict]) -> dict | None:
    """
    Выбрать лучший сигнал из кандидатов разных монет.

    Ранжирование: signal_strength -> confidence -> ADX -> ликвидность (BTC).
    """
    if not candidates:
        return None

    def sort_key(c: dict) -> tuple:
        sr = STRENGTH_RANK.get(c.get("signal_strength", "weak"), 0)
        conf = float(c.get("confidence", 0))
        adx = c.get("adx_value")
        adx_val = float(adx) if adx is not None and not (isinstance(adx, float) and np.isnan(adx)) else 0.0
        is_btc = 1 if c.get("currency") == "BTC_USDT" else 0
        return (sr, conf, adx_val, is_btc)

    return max(candidates, key=sort_key)
