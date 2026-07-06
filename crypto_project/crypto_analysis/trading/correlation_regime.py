"""Dynamic correlation regime + BTC-hedge (Фаза 4.4).

В крахе корреляции крипто-корзины уходят к 1.0 → диверсификация перестаёт
работать, и без хеджа портфель = одна большая коррелированная ставка. Режим
определяется средней парной корреляцией:
    < 0.5   decorrelated  — диверсификация работает
    0.5-0.7 accumulation
    0.7-0.85 rally
    ≥ 0.85  crash         — всё падает вместе

**BTC-hedge**: только в risk-off (высокая корреляция И отрицательный моментум
корзины) хеджируем часть длинной книги шортом BTC (offset систематической
крипто-беты). В rally (корреляция высокая, но растём) — хедж не нужен.

Модуль — ЧИСТЫЙ evaluator (returns-матрица + momentum → режим / hedge-доля).
Источник returns/momentum, применение хеджа — слой live/6.0. Флаг
ENABLE_CORR_REGIME_HEDGE.
"""
from __future__ import annotations

import logging
import os

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


CORR_REGIME_ACCUM = _env_float("CORR_REGIME_ACCUM", 0.5)
CORR_REGIME_RALLY = _env_float("CORR_REGIME_RALLY", 0.7)
CORR_REGIME_CRASH = _env_float("CORR_REGIME_CRASH", 0.85)
BTC_HEDGE_MAX = _env_float("BTC_HEDGE_MAX", 0.5)


def average_pairwise_correlation(returns) -> float:
    """Средняя парная корреляция (off-diagonal) корзины активов. nan при <2
    активах / нехватке данных."""
    df = pd.DataFrame(returns)
    if df.shape[1] < 2:
        return float("nan")
    corr = df.corr().to_numpy()
    off = corr[np.triu_indices(corr.shape[0], k=1)]
    off = off[np.isfinite(off)]
    if len(off) == 0:
        return float("nan")
    return float(off.mean())


def correlation_regime(avg_corr: float) -> str:
    """Режим по средней корреляции: decorrelated / accumulation / rally / crash."""
    if not np.isfinite(avg_corr):
        return "unknown"
    if avg_corr >= CORR_REGIME_CRASH:
        return "crash"
    if avg_corr >= CORR_REGIME_RALLY:
        return "rally"
    if avg_corr >= CORR_REGIME_ACCUM:
        return "accumulation"
    return "decorrelated"


def is_risk_off(avg_corr: float, basket_momentum: float) -> bool:
    """Risk-off: crash-уровень корреляции И отрицательный моментум корзины."""
    return bool(
        np.isfinite(avg_corr) and avg_corr >= CORR_REGIME_CRASH and basket_momentum < 0
    )


def btc_hedge_fraction(
    avg_corr: float, basket_momentum: float, max_hedge: float = BTC_HEDGE_MAX,
) -> float:
    """Доля длинной книги под BTC-хедж. Хеджируем только в падении (momentum<0):
    crash → max_hedge; rally → max_hedge/2; иначе 0."""
    if basket_momentum >= 0 or not np.isfinite(avg_corr):
        return 0.0
    regime = correlation_regime(avg_corr)
    if regime == "crash":
        return float(max_hedge)
    if regime == "rally":
        return float(max_hedge * 0.5)
    return 0.0
