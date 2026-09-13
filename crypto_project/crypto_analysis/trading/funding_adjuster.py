"""
Phase 2.2 part B+C — funding-aware SL/TP and confidence adjusters.

Эти утилиты НЕ открывают сделки ради funding-payment (carry trading
запрещён при VIP 0 — см. Phase 2.3 decision). Они только корректно
учитывают funding-cost для уже принятого ML-сигнала:

  * `adjust_tp_for_funding`  — расширяет TP-таргет, если позиция платит
    funding, или сужает, если получает (LONG/SHORT-симметрично).
    Это математически корректная коррекция P&L — magnitude настолько
    мала (≤ 0.045% на 36h), что не стимулирует farming, просто чинит
    breakeven.
  * `funding_confidence_modifier` — penalty crowded-стороне (longs
    crowded → confidence LONG × 0.85). Дефолтный режим penalty_only:
    contrarian-сторона **не получает boost** — при VIP 0 положительный
    "carry edge" отрицателен (round-trip 0.075% > funding 0.01-0.03%),
    поэтому boost 1.10 в шорт при positive funding фактически толкал
    бы бота в скрытый funding-farming. См. блок «Decision: collect/
    farming-режим УДАЛЁН навсегда» в Фазе 2.3.

    Боост противоположной стороны можно включить через
    `FUNDING_CARRY_BOOST_ENABLED=1` ТОЛЬКО при VIP 3+ или native
    maker-rebate (round-trip < 0.06%). Дефолт = False.

Обе функции работают и со скалярами, и с массивами/Series — это
позволяет использовать их в bulk-режиме backtest (vectorized) и
поштучно в live_monitor / make_predictions.

NB: `funding_rate` — decimal (0.0001 = 0.01% per 8h cycle), как в
DerivativesData / FundingRatePrecise.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from crypto_analysis.trading.strategy_config import (
    FUNDING_CARRY_BOOST_ENABLED,
    FUNDING_INTERVAL_HOURS,
)

ScalarOrArray = float | int | Iterable[float]

_LONG_TOKENS = frozenset({"long", "buy", "1", "+1", "bull"})
_SHORT_TOKENS = frozenset({"short", "sell", "-1", "bear"})

DEFAULT_EXTREME_THRESHOLD = 0.0001  # 0.01% per 8h funding cycle
# Интервал начисления funding — параметр биржи, живёт в strategy_config.
DEFAULT_FUNDING_INTERVAL_HOURS = FUNDING_INTERVAL_HOURS

CROWDED_PENALTY = 0.85  # crowded same-side: confidence × 0.85
COUNTER_TREND_BOOST = 1.10  # contrarian-side, only at VIP 3+ / rebate
NEUTRAL = 1.0  # default contrarian behavior at VIP 0


def _normalize_direction(direction: str) -> str:
    """
    Нормализует строку направления в "long" / "short" или
    бросает ValueError.
    """
    if direction is None:
        raise ValueError("signal_direction is None")
    token = str(direction).strip().lower()
    if token in _LONG_TOKENS:
        return "long"
    if token in _SHORT_TOKENS:
        return "short"
    raise ValueError(f"Unknown signal_direction: {direction!r}")


def expected_funding_cost(
    funding_rate: ScalarOrArray,
    holding_bars: int,
    funding_interval_hours: int = DEFAULT_FUNDING_INTERVAL_HOURS,
) -> ScalarOrArray:
    """
    Прогнозируемая стоимость funding за `holding_bars` 1h-баров
    (decimal pct). LONG в среднем платит при positive funding —
    функция возвращает абсолютную величину cost (без знака).

    Используется как helper в `adjust_tp_for_funding`.

    NB: предполагается, что funding_rate стабилен на всём окне
    holding_bars. На реальной траектории funding меняется каждые 8h —
    для точного учёта используйте `execution_cost.compute_funding_cost`.
    """
    if holding_bars < 0:
        raise ValueError("holding_bars must be >= 0")
    if funding_interval_hours <= 0:
        raise ValueError("funding_interval_hours must be > 0")
    payments = holding_bars / funding_interval_hours
    return funding_rate * payments


def adjust_tp_for_funding(
    tp_pct: float,
    funding_rate: float,
    holding_bars: int,
    signal_direction: str,
    funding_interval_hours: int = DEFAULT_FUNDING_INTERVAL_HOURS,
) -> float:
    """
    Корректирует процент TP на ожидаемый funding cost за период
    удержания позиции.

    Логика (без carry-trading, см. Phase 2.3):
      * LONG:  positive funding → платим → TP = tp_pct + cost (шире)
      * LONG:  negative funding → получаем → TP = tp_pct + cost (cost<0,
                                                                 уже)
      * SHORT: positive funding → получаем → TP = tp_pct - cost (уже)
      * SHORT: negative funding → платим   → TP = tp_pct - cost (шире,
                                                                cost<0)

    Унифицированно: knew_tp = tp_pct + sign * cost, где sign = +1
    для LONG, -1 для SHORT.

    Args:
        tp_pct: исходный целевой TP в pct (например 0.02 = 2%).
        funding_rate: decimal pct per 8h cycle.
        holding_bars: max holding в 1h-барах.
        signal_direction: "long" / "short" (или buy/sell, 1/-1).

    Returns:
        Скорректированный TP-pct (положительный — TP в сторону прибыли).
    """
    direction = _normalize_direction(signal_direction)
    cost = expected_funding_cost(
        funding_rate,
        holding_bars,
        funding_interval_hours,
    )
    if direction == "long":
        return float(tp_pct + cost)
    # short
    return float(tp_pct - cost)


def funding_confidence_modifier(
    funding_rate: float,
    signal_direction: str,
    extreme_threshold: float = DEFAULT_EXTREME_THRESHOLD,
    carry_boost_enabled: bool | None = None,
) -> float:
    """
    Возвращает множитель уверенности модели при текущем funding.

    ── DEFAULT (penalty-only, VIP 0-safe) ──
      * LONG  + funding > +threshold → 0.85 (longs crowded → squeeze risk)
      * SHORT + funding < -threshold → 0.85 (shorts crowded → squeeze risk)
      * остальные комбинации → 1.0 (НЕТ boost противоположной стороне!)

    Почему нет boost противоположной стороне:
    при Bybit VIP 0 round-trip 0.075% > typical funding 0.01-0.03%, так
    что любой "carry edge" отрицательный. Boost 1.10 на SHORT при
    positive funding фактически стимулировал бы скрытый funding-farming
    (заходить в шорт ради комбинации carry+squeeze, эмпирически минус).
    См. Фаза 2.3 «Decision: collect/farming-режим УДАЛЁН навсегда».

    ── ALTERNATE (symmetric, VIP 3+ / native rebate) ──
    Только при `FUNDING_CARRY_BOOST_ENABLED=True` (или явно через
    `carry_boost_enabled=True`):
      * LONG  + funding < -threshold → 1.10 (carry edge + short squeeze)
      * SHORT + funding > +threshold → 1.10 (carry edge + long squeeze)
    При VIP 3+ round-trip ≈0.06% и carry edge становится ≥0.

    Args:
        funding_rate: decimal pct per 8h cycle.
        signal_direction: "long" / "short" (или buy/sell, 1/-1).
        extreme_threshold: |funding| > этого = extreme. Default 0.0001.
        carry_boost_enabled: явный override. None → используем глобальный
            флаг `strategy_config.FUNDING_CARRY_BOOST_ENABLED`.
    """
    if extreme_threshold <= 0:
        raise ValueError("extreme_threshold must be > 0")
    direction = _normalize_direction(signal_direction)

    if funding_rate is None or (isinstance(funding_rate, float) and np.isnan(funding_rate)):
        return NEUTRAL

    boost_enabled = (
        FUNDING_CARRY_BOOST_ENABLED if carry_boost_enabled is None else bool(carry_boost_enabled)
    )

    contrarian_mult = COUNTER_TREND_BOOST if boost_enabled else NEUTRAL

    if direction == "long":
        if funding_rate > extreme_threshold:
            return CROWDED_PENALTY
        if funding_rate < -extreme_threshold:
            return contrarian_mult
        return NEUTRAL
    # short
    if funding_rate > extreme_threshold:
        return contrarian_mult
    if funding_rate < -extreme_threshold:
        return CROWDED_PENALTY
    return NEUTRAL
