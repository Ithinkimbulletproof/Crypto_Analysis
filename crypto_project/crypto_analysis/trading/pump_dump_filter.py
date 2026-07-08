"""Pump-and-dump фильтр (Фаза 5.2) — избегание манипулятивных всплесков на альтах.

Паттерн P&D на low-cap: всплеск объёма > 10× baseline за короткое окно + всплеск
funding > 3× нормы (crowded position перед squeeze). На крупных парах (> $50M cap)
не срабатывает. Сигнал в такой момент = вход в манипуляцию → skip.

Модуль — ЧИСТЫЙ evaluator над готовыми числами. Расчёт vol/funding baseline из фич
и врезка в live_monitor._evaluate_signal (skip при setup) — слой 6.0. Активация —
ENABLE_ADVERSARIAL_DETECTION.
"""
from __future__ import annotations

import logging
import math
import os

logger = logging.getLogger(__name__)


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


VOL_SPIKE_MULT = _env_float("PD_VOL_SPIKE_MULT", 10.0)
FUNDING_SPIKE_MULT = _env_float("PD_FUNDING_SPIKE_MULT", 3.0)
MARKET_CAP_THRESHOLD_USD = _env_float("PD_MARKET_CAP_THRESHOLD_USD", 50_000_000.0)


def volume_ratio(current_vol: float, baseline_vol: float) -> float:
    """current / baseline. nan при непригодном baseline."""
    if not (math.isfinite(current_vol) and math.isfinite(baseline_vol)) or baseline_vol <= 0:
        return float("nan")
    return float(current_vol / baseline_vol)


def funding_ratio(current_funding: float, baseline_funding: float) -> float:
    """|current| / |baseline| (funding знаковый; crowded = магнитуда растёт).
    nan при нулевом/непригодном baseline."""
    if not (math.isfinite(current_funding) and math.isfinite(baseline_funding)):
        return float("nan")
    denom = abs(baseline_funding)
    if denom <= 0:
        return float("nan")
    return float(abs(current_funding) / denom)


def is_pump_dump_setup(
    vol_ratio: float, funding_ratio_: float, market_cap_usd: float | None,
    vol_mult: float = VOL_SPIKE_MULT, funding_mult: float = FUNDING_SPIKE_MULT,
    cap_threshold: float = MARKET_CAP_THRESHOLD_USD,
) -> bool:
    """True, если low-cap пара + всплеск объёма > vol_mult И funding > funding_mult.
    Крупная пара (cap > threshold) или nan-вход → False."""
    if market_cap_usd is None or not math.isfinite(market_cap_usd):
        return False
    if market_cap_usd > cap_threshold:
        return False
    if not (math.isfinite(vol_ratio) and math.isfinite(funding_ratio_)):
        return False
    return vol_ratio > vol_mult and funding_ratio_ > funding_mult
