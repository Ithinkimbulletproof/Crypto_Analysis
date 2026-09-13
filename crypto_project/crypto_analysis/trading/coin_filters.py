"""
Индивидуальные фильтры входа по монетам.

ВАЖНО про происхождение чисел: таблица COIN_FILTER_OVERRIDES — результат
ручной подгонки под историю четырёх пар, зафиксированный в исходнике. Это
осознанный оверфит на прошлом (BTC/ETH разрешены только в SHORT), а не
выведенная закономерность; пересматривать её нужно вместе с гиперпараметрами
после каждого значимого переобучения. Вынос таблицы в hyperparams/ как данных
— отдельная задача.

Логгера в модуле нет намеренно: check_coin_signal_filter возвращает причину
отказа строкой, а пишет её вызывающий код (там есть контекст пары и цикла).
"""

from __future__ import annotations

import logging
from copy import deepcopy
from typing import Any

from crypto_analysis.trading.strategy_config import HORIZONS

logger = logging.getLogger(__name__)

CoinFilters = dict[str, dict[str, dict[str, Any]]]

# Горизонт, под который подобраны оверрайды ниже (ключи внутри таблицы).
DEFAULT_FILTER_HORIZON = "24h"


# Индивидуальные фильтры по монетам/горизонтам.
# Поддерживаемые ключи:
# - hmm_states: list[int]
# - min_adx / max_adx: float
# - allowed_sides: ["LONG", "SHORT"] (или одна сторона)
# - min_confidence_long / min_confidence_short: float
COIN_FILTER_OVERRIDES: CoinFilters = {
    "ADA_USDT": {
        "24h": {
            "min_adx": 25.0,
        }
    },
    # Профиль для мейджоров: более консервативные входы и только SHORT,
    # потому что в текущих тестах LONG-плечо чаще давало отрицательный вклад.
    "BTC_USDT": {
        "24h": {
            "allowed_sides": ["SHORT"],
            "min_adx": 24.0,
            "max_adx": 42.0,
            "min_confidence_short": 0.42,
        }
    },
    "ETH_USDT": {
        "24h": {
            "allowed_sides": ["SHORT"],
            "min_adx": 24.0,
            "max_adx": 42.0,
            "min_confidence_short": 0.42,
        }
    },
    # SOL: торгуем в более "спокойном" режиме (низкий ADX)
    # и отдельно ужесточаем LONG, чтобы отсечь слабые лонговые входы.
    "SOL_USDT": {
        "24h": {
            "max_adx": 25.0,
            "min_confidence_long": 0.45,
        }
    },
}


def build_backtest_filters(
    currencies: list[str],
    horizons: list[str] | None = None,
) -> CoinFilters:
    """Собрать фильтры {валюта: {горизонт: правила}} для набора валют.

    horizons — какие горизонты подготовить (по умолчанию HORIZONS из
    strategy_config). Для горизонтов, которых нет в COIN_FILTER_OVERRIDES,
    остаются пустые правила: подобраны оверрайды только под
    DEFAULT_FILTER_HORIZON.
    """
    wanted = list(horizons or HORIZONS) or [DEFAULT_FILTER_HORIZON]
    filters: CoinFilters = {cur: {h: {} for h in wanted} for cur in currencies}
    for cur, cur_horizons in COIN_FILTER_OVERRIDES.items():
        if cur not in filters:
            filters[cur] = {h: {} for h in wanted}
        for horizon, cfg in cur_horizons.items():
            filters[cur][horizon] = deepcopy(cfg)
    return filters


def check_coin_signal_filter(
    signal: str,
    adx_value: float | None,
    hmm_state: int,
    currency_filters: dict[str, Any] | None,
) -> tuple[bool, str]:
    if not currency_filters:
        return True, ""

    signal = str(signal).upper()
    allowed_sides = currency_filters.get("allowed_sides")
    if allowed_sides is not None:
        allowed = {str(side).upper() for side in allowed_sides}
        if signal not in allowed:
            return False, f"side={signal} disabled"

    allowed_hmm = currency_filters.get("hmm_states")
    if allowed_hmm is not None and hmm_state not in allowed_hmm:
        return False, f"HMM {hmm_state}"

    min_adx = currency_filters.get("min_adx")
    if min_adx is not None:
        if adx_value is None:
            return False, f"ADX <= {min_adx}"
        if float(adx_value) <= float(min_adx):
            return False, f"ADX <= {min_adx}"

    max_adx = currency_filters.get("max_adx")
    if max_adx is not None:
        if adx_value is None:
            return False, f"ADX >= {max_adx}"
        if float(adx_value) >= float(max_adx):
            return False, f"ADX >= {max_adx}"

    return True, ""
