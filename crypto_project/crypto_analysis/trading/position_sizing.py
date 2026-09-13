"""Kelly position sizing (Фаза 3.5).

Калиброванная вероятность P(take) из MetaLabeler даёт честную оценку win-rate,
поэтому её можно использовать в формуле Kelly для размера ставки (в отличие от
over-confident stacking-probs). Используется фракционный Kelly (quarter-Kelly по
умолчанию) с жёсткими клампами — full Kelly слишком агрессивен на финансах.

Чистые функции, без обращения к БД. Врезка в live sizing — Фаза 6.0.

Фаза 4.3 (adaptive Kelly): поверх фракционного Kelly — vol-targeting (E1,
size ∝ 1/forecast-vol), масштаб по уверенности, DD-throttle, correlation-
adjustment (crypto-long как один кластер). Всё — чистые множители, композит
`adaptive_position_size_pct`. Пороги — константы ниже (ENV-override). Врезка +
источники (forecast-vol из HAR-RV/GARCH, DD, корреляции открытых позиций) —
слой live/6.0. Активация — ENABLE_ADAPTIVE_KELLY.
"""

from __future__ import annotations

from crypto_analysis.trading.strategy_config import POSITION_SIZE_PCT, env_float

# Доля полного Kelly: 0.25 = quarter-Kelly. Единственная константа на модуль —
# раньше position_size_pct брал 0.25, а adaptive_position_size_pct — 0.5.
KELLY_MULT = env_float("KELLY_MULT", 0.25)


def kelly_fraction(p_win: float, rr: float) -> float:
    """Полный Kelly: f* = p - (1-p)/rr = (p·rr - (1-p)) / rr.

    p_win — вероятность выигрыша [0,1]; rr — соотношение выигрыш/проигрыш (>0).
    Возвращает долю банка (может быть отрицательной → ставку не делать).
    """
    p = float(p_win)
    if rr <= 0:
        return 0.0
    f = (p * rr - (1.0 - p)) / rr
    return float(f)


def position_size_pct(
    p_win: float,
    rr: float,
    kelly_mult: float = KELLY_MULT,
    max_pct: float = POSITION_SIZE_PCT,
    min_pct: float = 0.0,
) -> float:
    """Доля банка на позицию: фракционный Kelly с клампом.

    kelly_mult — доля от полного Kelly (KELLY_MULT = quarter-Kelly, консервативно).
    max_pct по умолчанию — POSITION_SIZE_PCT из strategy_config.
    Отрицательный edge → 0. Итог зажимается в [min_pct, max_pct].
    """
    f = kelly_fraction(p_win, rr)
    if f <= 0:
        return float(min_pct)
    sized = f * float(kelly_mult)
    return float(min(max(sized, min_pct), max_pct))


VOL_TARGET = env_float("VOL_TARGET", 0.02)
VOL_SCALE_MIN = env_float("VOL_SCALE_MIN", 0.5)
VOL_SCALE_MAX = env_float("VOL_SCALE_MAX", 2.0)
CONF_FLOOR = env_float("KELLY_CONF_FLOOR", 0.5)
CONF_SCALE_MIN = env_float("KELLY_CONF_SCALE_MIN", 0.5)
CONF_SCALE_MAX = env_float("KELLY_CONF_SCALE_MAX", 1.0)
DD_THROTTLE_START = env_float("DD_THROTTLE_START", 5.0)
DD_THROTTLE_FULL = env_float("DD_THROTTLE_FULL", 15.0)
DD_THROTTLE_FLOOR = env_float("DD_THROTTLE_FLOOR", 0.3)
CORR_THRESHOLD = env_float("KELLY_CORR_THRESHOLD", 0.7)
CORR_MAX_PENALTY = env_float("KELLY_CORR_MAX_PENALTY", 0.5)


def vol_target_scale(
    forecast_vol: float,
    target_vol: float = VOL_TARGET,
    lo: float = VOL_SCALE_MIN,
    hi: float = VOL_SCALE_MAX,
) -> float:
    """E1 vol-targeting: множитель size ∝ target/forecast, зажат в [lo, hi].
    forecast_vol и target_vol — в ОДНИХ единицах (напр., дневная σ). ≤0 → 1.0."""
    if forecast_vol <= 0:
        return 1.0
    return float(min(max(target_vol / forecast_vol, lo), hi))


def confidence_scale(
    confidence: float,
    floor_conf: float = CONF_FLOOR,
    lo: float = CONF_SCALE_MIN,
    hi: float = CONF_SCALE_MAX,
) -> float:
    """Масштаб по уверенности: линейно lo (conf≤floor) → hi (conf=1)."""
    if confidence <= floor_conf:
        return float(lo)
    t = (confidence - floor_conf) / (1.0 - floor_conf)
    return float(lo + t * (hi - lo))


def drawdown_throttle(
    current_dd_pct: float,
    start: float = DD_THROTTLE_START,
    full: float = DD_THROTTLE_FULL,
    floor: float = DD_THROTTLE_FLOOR,
) -> float:
    """DD-throttle: 1.0 до start%, линейно до floor к full%. dd в % (положит.)."""
    if current_dd_pct <= start:
        return 1.0
    if current_dd_pct >= full:
        return float(floor)
    t = (current_dd_pct - start) / (full - start)
    return float(1.0 - t * (1.0 - floor))


def correlation_adjustment(
    max_correlation: float,
    threshold: float = CORR_THRESHOLD,
    max_penalty: float = CORR_MAX_PENALTY,
) -> float:
    """Снижение размера при корреляции с открытыми позициями (crypto-long —
    один risk-кластер). corr≤threshold → 1.0; corr=1 → 1−max_penalty."""
    if max_correlation <= threshold:
        return 1.0
    t = (max_correlation - threshold) / (1.0 - threshold)
    return float(1.0 - t * max_penalty)


def adaptive_position_size_pct(
    p_win: float,
    rr: float,
    *,
    forecast_vol: float | None = None,
    confidence: float | None = None,
    current_dd_pct: float = 0.0,
    max_correlation: float = 0.0,
    kelly_mult: float = KELLY_MULT,
    max_pct: float = POSITION_SIZE_PCT,
    min_pct: float = 0.0,
) -> float:
    """Адаптивный размер (Фаза 4.3): фракционный Kelly × vol-target × conf ×
    DD-throttle × corr-adjust, зажат в [min_pct, max_pct]. Отсутствующий вход
    (None / дефолт) → соответствующий множитель = 1.0."""
    base = position_size_pct(p_win, rr, kelly_mult=kelly_mult, max_pct=1.0, min_pct=0.0)
    if base <= 0:
        return float(min_pct)
    scale = 1.0
    if forecast_vol is not None:
        scale *= vol_target_scale(forecast_vol)
    if confidence is not None:
        scale *= confidence_scale(confidence)
    scale *= drawdown_throttle(current_dd_pct)
    scale *= correlation_adjustment(max_correlation)
    return float(min(max(base * scale, min_pct), max_pct))
