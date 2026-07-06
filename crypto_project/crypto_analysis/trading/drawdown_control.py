"""CVaR / CDaR drawdown-control sizing (Фаза 4.4, группа E2).

Ограничение размера по ХВОСТУ риска на portfolio-уровне — отличается от линейного
DD-throttle (Kelly, 4.3) и от HRP-весов:
  * **CVaR** (Conditional VaR / expected shortfall) — средний убыток в худших α%
    исходов (хуже, чем VaR = просто α-квантиль).
  * **CDaR** (Conditional Drawdown at Risk) — средняя из худших α% просадок equity.
  * **drawdown_control_scale** — множитель ≤1: ужимает размер, чтобы текущий
    CVaR/CDaR не превышал таргет (target/current при превышении).

Модуль — ЧИСТЫЙ evaluator (returns-ряд → метрики/множитель). Сбор returns
портфеля, таргеты (политика — подтвердить до live) и врезка поверх HRP+copula+
Kelly — слой live/6.0. Активация — ENABLE_DRAWDOWN_CONTROL. Ref: oronimbus/
drawdown-control.
"""
from __future__ import annotations

import logging
import os

import numpy as np

logger = logging.getLogger(__name__)


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


DD_CONTROL_ALPHA = _env_float("DD_CONTROL_ALPHA", 0.05)
DD_CONTROL_TARGET_CVAR = _env_float("DD_CONTROL_TARGET_CVAR", 0.03)
DD_CONTROL_TARGET_CDAR = _env_float("DD_CONTROL_TARGET_CDAR", 0.15)
_MIN_POINTS = 20


def _clean(returns) -> np.ndarray:
    r = np.asarray(returns, dtype="float64")
    return r[np.isfinite(r)]


def value_at_risk(returns, alpha: float = DD_CONTROL_ALPHA) -> float:
    """VaR_α = магнитуда α-квантиля доходностей (положит. при убытке). nan при
    нехватке данных."""
    r = _clean(returns)
    if len(r) < _MIN_POINTS or not 0 < alpha < 1:
        return float("nan")
    return float(max(0.0, -np.quantile(r, alpha)))


def conditional_var(returns, alpha: float = DD_CONTROL_ALPHA) -> float:
    """CVaR_α = средний убыток в худших α% исходов (≥ VaR)."""
    r = _clean(returns)
    if len(r) < _MIN_POINTS or not 0 < alpha < 1:
        return float("nan")
    threshold = np.quantile(r, alpha)
    tail = r[r <= threshold]
    if len(tail) == 0:
        return float("nan")
    return float(max(0.0, -tail.mean()))


def drawdown_series(returns) -> np.ndarray:
    """Просадка equity (аддитивный cumsum доходностей): peak − cum, ≥0."""
    r = _clean(returns)
    if len(r) == 0:
        return np.array([])
    cum = np.cumsum(r)
    peak = np.maximum.accumulate(cum)
    return peak - cum


def conditional_drawdown(returns, alpha: float = DD_CONTROL_ALPHA) -> float:
    """CDaR_α = средняя из худших α% просадок."""
    dd = drawdown_series(returns)
    if len(dd) < _MIN_POINTS or not 0 < alpha < 1:
        return float("nan")
    k = max(1, int(np.ceil(alpha * len(dd))))
    worst = np.sort(dd)[-k:]
    return float(worst.mean())


def risk_scale(current: float, target: float) -> float:
    """Множитель ≤1: target/current при превышении таргета, иначе 1.0."""
    if not np.isfinite(current) or current <= 0 or not np.isfinite(target) or target <= 0:
        return 1.0
    return float(min(1.0, target / current))


def drawdown_control_scale(
    returns, target_cvar: float | None = DD_CONTROL_TARGET_CVAR,
    target_cdar: float | None = DD_CONTROL_TARGET_CDAR,
    alpha: float = DD_CONTROL_ALPHA,
) -> float:
    """Sizing-множитель ≤1 = min(CVaR-scale, CDaR-scale). None-таргет → пропуск."""
    scale = 1.0
    if target_cvar is not None:
        scale = min(scale, risk_scale(conditional_var(returns, alpha), target_cvar))
    if target_cdar is not None:
        scale = min(scale, risk_scale(conditional_drawdown(returns, alpha), target_cdar))
    return float(scale)
