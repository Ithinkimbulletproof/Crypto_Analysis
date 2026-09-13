"""Intelligent stop placement (Фаза 4.2b).

Стоп ставится не на «очевидном» уровне, где его выбьют:
  * **jitter** ±JITTER_FRAC·ATR — детерминированный сдвиг (не рандом-у-всех-один);
  * **logical placement** — чуть ЗА уровнем структуры (поддержка LONG / сопр. SHORT);
  * **round-number avoidance** — не на психологическом круглом уровне;
  * **liq-cluster avoidance** — не в зоне ликвидационного кластера (магнит для вика).

«Mental stops» (SL держит бот, не биржа) — это РЕЖИМ ИСПОЛНЕНИЯ (флаг
`ENABLE_MENTAL_STOPS`), а не расчёт: модуль лишь считает ЦЕНУ стопа. Врезка
(мониторить и закрывать самому) — слой live_monitor.

Модуль — ЧИСТЫЙ evaluator (numeric-входы → цена стопа). Уровни структуры и
liq-кластеры передаёт вызывающий (S/R-детектор, EstimatedLiquidationLevel).
Jitter ДЕТЕРМИНИРОВАН по seed (hashlib, НЕ `hash()` — стабильно across runs) →
backtest=live паритет.
"""

from __future__ import annotations

import hashlib
import logging
import math

logger = logging.getLogger(__name__)

JITTER_FRAC = 0.10
ROUND_NEAR_FRAC = 0.15
ROUND_BUFFER_FRAC = 0.10
LIQ_NEAR_FRAC = 0.30
LIQ_BUFFER_FRAC = 0.20
STRUCT_BUFFER_FRAC = 0.10


def _deterministic_unit(seed) -> float:
    """Псевдо-случайное в [-1, 1) от seed, стабильно across runs (не зависит от
    PYTHONHASHSEED) → воспроизводимый jitter для паритета backtest/live."""
    digest = hashlib.md5(str(seed).encode("utf-8")).hexdigest()[:8]
    return (int(digest, 16) % 20000) / 10000.0 - 1.0


def apply_jitter(stop_price: float, atr: float, seed, jitter_frac: float = JITTER_FRAC) -> float:
    """Детерминированный сдвиг стопа в пределах ±jitter_frac·ATR."""
    if atr <= 0:
        return stop_price
    return stop_price + _deterministic_unit(seed) * jitter_frac * atr


def _price_round_magnitude(price: float) -> float:
    """Шаг «круглого» уровня для цены такого порядка (для BTC ~1000, для 0.5 ~0.01).

    Имя не _round_step: так называется совсем другая функция в bybit_executor
    (округление вниз до шага биржи), и совпадение имён в одном пакете путало.
    """
    if price <= 0:
        return 0.0
    return 10.0 ** (math.floor(math.log10(price)) - 1)


def avoid_round_number(
    stop_price: float,
    direction: str,
    atr: float,
    near_frac: float = ROUND_NEAR_FRAC,
    buffer_frac: float = ROUND_BUFFER_FRAC,
) -> float:
    """Если стоп близко к круглому уровню — сдвинуть ЗА него (дальше от цены)."""
    step = _price_round_magnitude(stop_price)
    if step <= 0 or atr <= 0:
        return stop_price
    nearest = round(stop_price / step) * step
    if abs(stop_price - nearest) <= near_frac * atr:
        buf = buffer_frac * atr
        return nearest - buf if direction == "LONG" else nearest + buf
    return stop_price


def avoid_liquidation_clusters(
    stop_price: float,
    direction: str,
    clusters,
    atr: float,
    near_frac: float = LIQ_NEAR_FRAC,
    buffer_frac: float = LIQ_BUFFER_FRAC,
) -> float:
    """Если стоп в зоне liq-кластера — увести ЗА кластер (дальше от цены)."""
    if not clusters or atr <= 0:
        return stop_price
    buf = buffer_frac * atr
    for cluster in sorted(clusters, key=lambda c: abs(c - stop_price)):
        if abs(stop_price - cluster) <= near_frac * atr:
            return cluster - buf if direction == "LONG" else cluster + buf
    return stop_price


def place_below_structure(
    direction: str,
    structure_levels,
    atr: float,
    fallback_stop: float,
    buffer_frac: float = STRUCT_BUFFER_FRAC,
) -> float:
    """Разместить стоп чуть ЗА ближайшим уровнем структуры от fallback_stop
    (поддержка ниже — LONG / сопротивление выше — SHORT). Нет уровней → fallback."""
    if not structure_levels or atr <= 0:
        return fallback_stop
    buf = buffer_frac * atr
    if direction == "LONG":
        below = [s for s in structure_levels if s <= fallback_stop]
        return (max(below) - buf) if below else fallback_stop
    above = [s for s in structure_levels if s >= fallback_stop]
    return (min(above) + buf) if above else fallback_stop


def place_intelligent_stop(
    intended_stop: float,
    direction: str,
    atr: float,
    seed,
    structure_levels=None,
    liq_clusters=None,
) -> float:
    """Композиция: структура → jitter → round-avoid → liq-avoid. Возвращает
    финальную цену стопа."""
    stop = place_below_structure(direction, structure_levels, atr, intended_stop)
    stop = apply_jitter(stop, atr, seed)
    stop = avoid_round_number(stop, direction, atr)
    return avoid_liquidation_clusters(stop, direction, liq_clusters or [], atr)
