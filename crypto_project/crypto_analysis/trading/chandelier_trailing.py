"""ATR Chandelier trailing stop (Фаза 4.2).

Волатильностный трейлинг: стоп идёт на фиксированном ATR-расстоянии от
экстремума с момента входа и ТОЛЬКО подтягивается (ратчет).
    LONG:  stop = highest_high − k·ATR   (растёт с новыми максимумами)
    SHORT: stop = lowest_low  + k·ATR    (падает с новыми минимумами)

Отличие от `strategy_utils.trailing_sl` (profit-lock: лочит % профита на кратных
TP) — здесь дистанция задаётся волатильностью (ATR), а не % TP; шире в высокой
vol, уже в низкой. `k` (lock-ratio) АДАПТИВЕН по режиму: тренд — свободнее (даём
прибыли течь), боковик — туже (быстрее фиксируем, т.к. вероятен возврат).

Модуль — ЧИСТЫЙ evaluator (numeric-входы → новый стоп + сигнал). Экстремум/ATR/
режим считает вызывающий; активация трейлинга (ENABLE_CHANDELIER_TRAILING),
per-asset калибровка `k`, врезка в live_monitor/бэктест и координация с
`trailing_sl` (какой режим) — отдельный слой. look-ahead-safe: пробой стопа
проверяется по ТЕКУЩЕМУ стопу (выставлен по прошлому бару) ДО ратчета.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass

logger = logging.getLogger(__name__)


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


CHANDELIER_BASE_K = _env_float("CHANDELIER_BASE_K", 3.0)
CHANDELIER_ACTIVATION_ATR = _env_float("CHANDELIER_ACTIVATION_ATR", 1.0)

CHANDELIER_K_BY_REGIME = {
    "trending_up": 3.0,
    "trending_down": 3.0,
    "ranging": 2.0,
    "volatile": 2.5,
    "transition": 2.5,
}

PARTIAL_TP_LEVELS = ((1.5, 0.25), (3.0, 0.25))


@dataclass
class ChandelierState:
    direction: str
    entry_price: float
    extreme_price: float
    trailing_stop: float
    activated: bool = False


def chandelier_stop(direction: str, extreme_price: float, atr: float, k: float) -> float:
    """Уровень Chandelier-стопа от экстремума. LONG: extreme−k·ATR; SHORT: extreme+k·ATR."""
    if direction == "LONG":
        return extreme_price - k * atr
    return extreme_price + k * atr


def regime_adjusted_k(regime: str, base_k: float = CHANDELIER_BASE_K) -> float:
    """k (ATR-множитель) по режиму: тренд свободнее, боковик туже."""
    return CHANDELIER_K_BY_REGIME.get(regime, base_k)


def update_trailing(
    state: ChandelierState, high: float, low: float, atr: float, regime: str = "",
) -> tuple[ChandelierState, bool]:
    """Обновить трейлинг на новом баре. Возвращает (новый ChandelierState, stop_hit).

    look-ahead-safe: пробой проверяется по ТЕКУЩЕМУ стопу (выставлен по прошлому
    бару), затем экстремум и стоп ратчетятся на следующий бар.
    """
    if state.direction == "LONG":
        stop_hit = low <= state.trailing_stop
        extreme = max(state.extreme_price, high)
        favorable = extreme - state.entry_price
    else:
        stop_hit = high >= state.trailing_stop
        extreme = min(state.extreme_price, low)
        favorable = state.entry_price - extreme

    activated = state.activated or (atr > 0 and favorable >= CHANDELIER_ACTIVATION_ATR * atr)

    new_stop = state.trailing_stop
    if activated and atr > 0:
        candidate = chandelier_stop(state.direction, extreme, atr, regime_adjusted_k(regime))
        if state.direction == "LONG":
            new_stop = max(state.trailing_stop, candidate)
        else:
            new_stop = min(state.trailing_stop, candidate)

    new_state = ChandelierState(
        direction=state.direction,
        entry_price=state.entry_price,
        extreme_price=extreme,
        trailing_stop=new_stop,
        activated=activated,
    )
    return new_state, stop_hit


def partial_tp_fraction(direction: str, entry_price: float, price: float, atr: float) -> float:
    """Кумулятивная доля позиции к закрытию при текущей цене (частичный TP по
    ATR-уровням прибыли). Вызывающий вычитает уже закрытое."""
    if atr <= 0:
        return 0.0
    profit_atr = (price - entry_price) / atr if direction == "LONG" else (entry_price - price) / atr
    frac = 0.0
    for level, portion in PARTIAL_TP_LEVELS:
        if profit_atr >= level:
            frac += portion
    return min(1.0, frac)
