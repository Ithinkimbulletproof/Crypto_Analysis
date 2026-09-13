"""Общие куски живого торгового цикла: ``live_monitor`` ⇄ ``make_predictions``.

Живой контур существует в двух полных реализациях. ``live_monitor`` —
долгоживущий процесс с гридом, трейлингом и heartbeat; ``make_predictions`` —
одноразовый (или почасовой) прогон под ту же стратегию. Сводить их в одну
точку входа слишком рискованно: у них разный жизненный цикл, разный источник
SL/TP и разные тексты причин отказа, которые уезжают в
``prediction_attempts.csv`` и читаются адаптивным контроллером.

Поэтому здесь собрано только то, что у них СОВПАДАЛО построчно:

* ``list_unified_currencies`` — список пар по файлам ``unified_data_*.csv``;
* ``normalize_adx`` / ``min_strength_for`` / ``lean_direction`` /
  ``signal_conf_floor`` — кирпичи оценки сигнала;
* ``available_usdt`` / ``wallet_usdt`` — чтение баланса Bybit;
* ``holding_duration`` / ``infer_exit_reason`` / ``funding_cost`` —
  восстановление длительности, причины закрытия и стоимости фандинга;
* ``apply_portfolio_caps`` / ``mark_dropped_attempts`` — портфельные лимиты
  и проставление причины отсева в журнал попыток.

Тексты причин отказа и форматирование логов СОЗНАТЕЛЬНО оставлены на стороне
команд: они попадают в CSV и в Telegram, и унификация строк — это уже смена
поведения, а не рефакторинг.

Модуль чистый: без Django, без сети, без чтения файлов кроме ``os.listdir``.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

import pandas as pd

from crypto_analysis.trading.strategy_config import (
    FUNDING_INTERVAL_HOURS,
    MAX_NEW_ENTRIES_PER_CYCLE,
    MAX_SIDE_EXPOSURE_SHARE,
    MIN_CONFIDENCE_LONG_24H,
    MIN_CONFIDENCE_SHORT_24H,
    MIN_STRENGTH_FOR_LONG_24H,
    MIN_STRENGTH_FOR_SHORT_24H,
    REGIME_CONF_MULT,
)
from crypto_analysis.trading.strategy_utils import compute_conf_floor

#: Префикс и суффикс имени объединённого кадра одной пары.
UNIFIED_PREFIX = "unified_data_"
UNIFIED_SUFFIX = ".csv"


# =====================================================================
# Список пар по файлам данных
# =====================================================================
def list_unified_currencies(
    data_dir: str | os.PathLike[str],
    *,
    allowed: Iterable[str] | None = None,
    sort: bool = True,
) -> list[str]:
    """Пары, для которых есть ``unified_data_<PAIR>.csv`` в ``data_dir``.

    Имя пары получается тем же ``replace``-ом, что и раньше во всех пяти
    копиях, — не срезом, чтобы результат совпадал байт в байт на любых
    именах файлов.

    Args:
        data_dir: каталог с объединёнными кадрами. Отсутствующий каталог —
            не ошибка, возвращается пустой список.
        allowed: если задано, остаются только пары из этого множества
            (порядок сохраняется). ``None`` — не фильтровать.
        sort: ``True`` (по умолчанию) — отсортировать и убрать дубли
            (поведение ``make_predictions`` / ``rebuild_prediction_attempts``);
            ``False`` — вернуть в порядке ``os.listdir`` (поведение
            ``live_monitor``: от порядка зависит очередь обработки монет и,
            при равных ключах сортировки, выбор кандидата).

    Returns:
        Список имён пар в подчёркнутом формате (``BTC_USDT``).
    """
    try:
        names = os.listdir(data_dir)
    except OSError:
        return []
    currencies = [
        f.replace(UNIFIED_PREFIX, "").replace(UNIFIED_SUFFIX, "")
        for f in names
        if f.startswith(UNIFIED_PREFIX) and f.endswith(UNIFIED_SUFFIX)
    ]
    if sort:
        currencies = sorted(set(currencies))
    if allowed is not None:
        allowed_set = set(allowed)
        currencies = [c for c in currencies if c in allowed_set]
    return currencies


# =====================================================================
# Кирпичи оценки сигнала
# =====================================================================
def normalize_adx(value: Any) -> float | None:
    """ADX как ``float`` либо ``None``, если значения нет.

    ``None`` и ``NaN`` — одно и то же «ADX не посчитан»: фильтры монеты
    трактуют их одинаково, но сравнение с числом на NaN молча даёт False.
    """
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        return None
    return float(value)


def min_strength_for(signal: str) -> tuple[str, ...]:
    """Допустимые силы сигнала для направления (24h).

    Пороги LONG и SHORT раздельные: общий алиас на LONG-кортеж не пропускал
    бы ужесточение SHORT.
    """
    return MIN_STRENGTH_FOR_LONG_24H if signal == "LONG" else MIN_STRENGTH_FOR_SHORT_24H


def lean_direction(signal: str, probabilities: Sequence[float] | None) -> str:
    """Гипотетическое направление: куда склоняется модель.

    Для ``LONG``/``SHORT`` — сам сигнал. Для ``HOLD`` — сторона с большей
    вероятностью, при равенстве ``LONG`` (так было во всех копиях).
    """
    if signal != "HOLD":
        return signal
    probs = list(probabilities or [])
    long_p = float(probs[2]) if len(probs) > 2 else 0.0
    short_p = float(probs[0]) if len(probs) > 0 else 0.0
    return "LONG" if long_p >= short_p else "SHORT"


def signal_conf_floor(
    signal: str,
    *,
    coin_filters: Mapping[str, Any] | None,
    regime: Any,
    long_floor: float = MIN_CONFIDENCE_LONG_24H,
    short_floor: float = MIN_CONFIDENCE_SHORT_24H,
    regime_conf_mult: Mapping[str, Mapping[str, float]] = REGIME_CONF_MULT,
) -> float:
    """Порог уверенности для входа — с разбором направления и режима.

    Обёртка над :func:`strategy_utils.compute_conf_floor`, которая берёт на
    себя выбор «по направлению»: базовый пол, монетный пол, режимный
    множитель и нижнюю границу. Ровно этот блок был трижды выписан
    вручную (live_monitor, make_predictions, rebuild_prediction_attempts).

    Args:
        signal: ``LONG`` или ``SHORT``. Любое другое значение
            обрабатывается по ветке SHORT — так делали все три копии
            (``... if signal == "LONG" else ...``).
        coin_filters: фильтры монеты на этом горизонте; берутся ключи
            ``min_confidence_long`` / ``min_confidence_short``. ``None``
            или пустой dict — монетного пола нет.
        regime: имя рыночного режима для ``regime_conf_mult``.
        long_floor: базовый (адаптивный) пол LONG.
        short_floor: базовый (адаптивный) пол SHORT.
        regime_conf_mult: таблица режимных множителей.

    Returns:
        Порог уверенности в долях единицы.
    """
    is_long = signal == "LONG"
    filters = coin_filters or {}
    base_floor = long_floor if is_long else short_floor
    coin_floor = filters.get("min_confidence_long" if is_long else "min_confidence_short")
    mult = float(regime_conf_mult.get(signal, {}).get(str(regime), 1.0))
    min_floor = MIN_CONFIDENCE_LONG_24H if is_long else MIN_CONFIDENCE_SHORT_24H
    return compute_conf_floor(
        base_floor=base_floor,
        coin_floor=coin_floor,
        regime_mult=mult,
        min_floor=min_floor,
    )


# =====================================================================
# Баланс кошелька
# =====================================================================
def available_usdt(balance: Mapping[str, Any] | None) -> Any:
    """Свободный USDT из ответа биржи. Пустой ответ → ``0``.

    Значение возвращается как есть (без ``float()``): вызывающие форматируют
    и умножают его сами, а принудительное приведение типа меняло бы вывод
    там, где биржа отдаёт ``Decimal``.
    """
    if not balance:
        return 0
    return balance.get("usdt_available", balance.get("available", 0))


def wallet_usdt(balance: Mapping[str, Any] | None) -> Any:
    """Полный USDT-баланс кошелька из ответа биржи. Пустой ответ → ``0``."""
    if not balance:
        return 0
    return balance.get("usdt_wallet", balance.get("total", 0))


# =====================================================================
# Закрытие позиции: длительность, причина, фандинг
# =====================================================================
def holding_duration(entry_time: Any, current_time: Any) -> tuple[float, int]:
    """Сколько держали позицию: (часы, бары).

    Обе метки приводятся к tz-naive: в журнале время aware (Django), а в
    ``unified_data_*.csv`` — naive, и вычитание одного из другого падает.
    Бар живого контура — один час, поэтому ``bars_held = int(hours)``.
    """
    entry_ts = pd.Timestamp(entry_time)
    if getattr(entry_ts, "tz", None) is not None:
        entry_ts = entry_ts.tz_localize(None)
    current_ts = pd.Timestamp(current_time)
    if getattr(current_ts, "tz", None) is not None:
        current_ts = current_ts.tz_localize(None)
    hours_held = (current_ts - entry_ts).total_seconds() / 3600
    return hours_held, int(hours_held)


def infer_exit_reason(
    direction: str,
    entry_price: Any,
    sl_price: Any,
    exit_price: Any,
) -> str:
    """Восстановить причину закрытия по цене выхода.

    Биржа не сообщает, что именно сработало, — известна только цена. Логика
    та же, что была выписана в ``live_monitor._check_single_position`` и
    ``make_predictions._check_open_positions``:

    * выход в минус (LONG ниже входа, SHORT выше) — ``SL``;
    * выход в плюс — ``TP``, либо ``TRAILING``, если стоп уже был
      подтянут за точку входа;
    * выход ровно по входу — ``SL`` (консервативно: комиссии съедают ноль).

    Args:
        direction: ``LONG`` или ``SHORT``.
        entry_price: цена входа из журнала.
        sl_price: текущий стоп из журнала — по нему видно, был ли трейлинг.
        exit_price: фактическая цена выхода с биржи.
    """
    entry = float(entry_price)
    trailing_active = (direction == "LONG" and sl_price > entry) or (
        direction == "SHORT" and sl_price < entry
    )
    if direction == "LONG":
        if exit_price < entry:
            return "SL"
        if exit_price > entry:
            return "TRAILING" if trailing_active else "TP"
        return "SL"
    if exit_price > entry:
        return "SL"
    if exit_price < entry:
        return "TRAILING" if trailing_active else "TP"
    return "SL"


def funding_cost(
    hours_held: float,
    direction: str,
    rate: float,
    interval_hours: float = FUNDING_INTERVAL_HOURS,
) -> float:
    """Стоимость фандинга за время удержания позиции.

    Число списаний — целое число полных интервалов фандинга. Для SHORT знак
    обратный: короткая сторона получает ставку, а не платит её.
    """
    periods = int(hours_held / interval_hours)
    cost = periods * rate
    return -cost if direction == "SHORT" else cost


# =====================================================================
# Портфельные лимиты
# =====================================================================
def apply_portfolio_caps(
    candidates: Sequence[Mapping[str, Any]],
    open_trades: Iterable[Any] | None,
    *,
    side_field: str,
    key_fn: Callable[[Mapping[str, Any]], Any],
    drop_non_directional: bool = True,
    max_new_entries: int = MAX_NEW_ENTRIES_PER_CYCLE,
    max_side_share: float = MAX_SIDE_EXPOSURE_SHARE,
) -> tuple[list[Mapping[str, Any]], dict[Any, str]]:
    """Отсечь кандидатов по портфельным лимитам.

    Два ограничения, в этом порядке:

    1. не больше ``max_new_entries`` новых входов за цикл — лишние
       отсекаются с причиной ``cycle_limit``;
    2. direction-cap: доля одной стороны в портфеле после входа не должна
       превышать ``max_side_share``. Кандидат отсекается
       (``direction_cap_long`` / ``direction_cap_short``) ТОЛЬКО если в
       этом же цикле есть кандидат противоположной стороны — иначе
       ограничение просто заморозило бы торговлю в тренде.

    Кандидаты обязаны быть уже отсортированы по приоритету: функция берёт
    их в заданном порядке.

    Args:
        candidates: отсортированные кандидаты (dict-подобные).
        open_trades: уже открытые сделки — считается только их сторона.
        side_field: ключ со стороной сделки. У ``live_monitor`` это
            ``signal_type``, у ``make_predictions`` — ``signal``.
        key_fn: как построить ключ причины отсева. У ``live_monitor`` это
            строка ``"{currency}::{horizon}"``, у ``make_predictions`` —
            кортеж ``(currency, horizon)``; ключ потом ищется в журнале
            попыток, поэтому формат остаётся за вызывающим.
        drop_non_directional: что делать с кандидатом без стороны.
            ``True`` — отсечь с причиной ``non_directional`` (поведение
            ``live_monitor``); ``False`` — пропустить в отбор без учёта
            в лимитах стороны (поведение ``make_predictions``).
        max_new_entries: потолок новых входов за цикл.
        max_side_share: максимальная доля одной стороны.

    Returns:
        ``(selected, dropped)`` — отобранные кандидаты и словарь
        ``key_fn(кандидат) -> причина`` по отсеянным.
    """
    dropped: dict[Any, str] = {}
    if not candidates:
        return [], dropped

    side_open = {"LONG": 0, "SHORT": 0}
    for trade in open_trades or []:
        side = str(getattr(trade, "direction", "") or getattr(trade, "type", "")).upper()
        if side in side_open:
            side_open[side] += 1

    selected: list[Mapping[str, Any]] = []
    side_new = {"LONG": 0, "SHORT": 0}

    for candidate in candidates:
        if len(selected) >= max_new_entries:
            dropped[key_fn(candidate)] = "cycle_limit"
            continue

        side = str(candidate.get(side_field, "")).upper()
        if side not in ("LONG", "SHORT"):
            if drop_non_directional:
                dropped[key_fn(candidate)] = "non_directional"
                continue
            selected.append(candidate)
            continue

        after_side = side_open[side] + side_new[side] + 1
        opposite = "SHORT" if side == "LONG" else "LONG"
        total_after = (
            side_open["LONG"] + side_open["SHORT"] + side_new["LONG"] + side_new["SHORT"] + 1
        )
        side_share = after_side / max(1, total_after)

        if side_share > max_side_share:
            has_opposite = any(
                str(other.get(side_field, "")).upper() == opposite for other in candidates
            )
            if has_opposite:
                dropped[key_fn(candidate)] = f"direction_cap_{side.lower()}"
                continue

        selected.append(candidate)
        side_new[side] += 1

    return selected, dropped


def mark_dropped_attempts(
    attempts: Iterable[dict[str, Any]],
    dropped: Mapping[Any, str],
    key_fn: Callable[[Mapping[str, Any]], Any],
) -> None:
    """Проставить причину портфельного отсева в строки журнала попыток.

    Правится только то, что прошло фильтры (``passed_filters == 1``): у
    отсеянных раньше уже есть своя, более точная причина, и перезаписывать
    её портфельной нельзя — адаптивный контроллер считает по ней статистику.

    Строки правятся на месте.
    """
    if not dropped:
        return
    for attempt in attempts:
        try:
            passed = int(attempt.get("passed_filters", 0) or 0)
        except (TypeError, ValueError):
            continue
        if passed != 1:
            continue
        reason = dropped.get(key_fn(attempt))
        if reason:
            attempt["passed_filters"] = 0
            attempt["skip_reason"] = reason


__all__ = [
    "UNIFIED_PREFIX",
    "UNIFIED_SUFFIX",
    "apply_portfolio_caps",
    "available_usdt",
    "funding_cost",
    "holding_duration",
    "infer_exit_reason",
    "lean_direction",
    "list_unified_currencies",
    "mark_dropped_attempts",
    "min_strength_for",
    "normalize_adx",
    "signal_conf_floor",
    "wallet_usdt",
]
