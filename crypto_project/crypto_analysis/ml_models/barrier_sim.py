"""Path-aware барьерная симуляция сделки — ЕДИНСТВЕННАЯ реализация.

Эта симуляция определяет сразу всё количественное в проекте:

* метки обучения (``train_models`` — trending-ветка dual-regime таргета);
* OOS-доходности экономического ValidationGate (``oof_returns``);
* результаты A/B сравнения схем баров (``bar_sampling_ab``).

Раньше она существовала пятью копиями с контрактом «правишь тут — не забудь
поправить там», без единого теста на совпадение. Копии успели разойтись
(разные резолверы SL-мультипликаторов, разные проверки на вырожденный вход),
то есть цифры из обучения, из walk-forward и из A/B формально несопоставимы.
Теперь копия одна, а параметры приходят снаружи через :class:`SimParams`.

Логика барьеров: вход по close бара ``entry_idx``, SL/TP в долях цены из ATR,
клип в ADAPTIVE_*_MIN/MAX. Достижение TP НЕ закрывает позицию, а взводит
трейлинг (lock-уровень зависит от того, насколько далеко ушла цена);
выход — по trailing-SL либо по таймауту ``max_holding`` баров.

Исполнение стопа — с учётом ГЭПА. Стоп-маркет не исполняется по своей цене,
если бар открылся уже за ней: ордер срабатывает на открытии и уходит по рынку.
Поэтому цена выхода — ``min(open, sl)`` для LONG и ``max(open, sl)`` для SHORT,
а массив открытий приходит СНАРУЖИ обязательным аргументом: подстановка close
по умолчанию тихо сохраняла бы прежний оптимизм там, где вызывающий забыл
передать данные.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Плечи трейлинга: при какой доле пройденного TP какой процент профита фиксируем.
_TRAILING_STEP_200 = 2.0
_TRAILING_STEP_150 = 1.5


@dataclass
class SimParams:
    """Параметры барьеров одной сделки (см. strategy_config, per-horizon)."""

    sl_mult: float
    tp_mult: float
    max_holding: int
    trailing_activation: float
    sl_min: float
    sl_max: float
    tp_min: float
    tp_max: float
    lock_ratio: float
    lock_150: float
    lock_200: float
    fee_round_trip: float
    # Стоимость удержания. Комиссия платится за круг и не зависит от времени,
    # а фондирование начисляется каждые funding_interval_hours часов, поэтому
    # оно считается от фактической длины сделки, а не входит в fee_round_trip.
    # Знак — как в trading/funding_adjuster: LONG платит при положительной
    # ставке, SHORT получает.
    funding_rate: float = 0.0
    funding_interval_hours: int = 8


def compute_atr(high, low, close, period: int = 14) -> np.ndarray:
    """ATR-N как numpy-массив.

    Тонкая обёртка над ``strategy_utils.compute_atr_series`` — той же функцией,
    которой считает ATR бэктест. Раньше здесь (и ещё в трёх местах) лежала
    построчная копия формулы.
    """
    import pandas as pd

    from crypto_analysis.trading.strategy_utils import compute_atr_series

    close_s = pd.Series(np.asarray(close, dtype=float))
    if len(close_s) == 0:
        return np.array([])
    high_s = pd.Series(np.asarray(high, dtype=float))
    low_s = pd.Series(np.asarray(low, dtype=float))
    return compute_atr_series(high_s, low_s, close_s, window=period).to_numpy()


def _lock_for(progress: float, p: SimParams) -> float:
    """Доля профита, которую фиксирует трейлинг при пройденных `progress` TP."""
    if progress >= _TRAILING_STEP_200:
        return p.lock_200
    if progress >= _TRAILING_STEP_150:
        return p.lock_150
    return p.lock_ratio


def stop_exit_price(bar_open: float, sl_price: float, is_long: bool) -> float:
    """Фактическая цена исполнения стоп-маркета на баре с учётом гэпа.

    Условие срабатывания стопа — касание уровня тенью бара, но исполнение по
    этому уровню возможно только если бар до него ДОШЁЛ. Если бар открылся уже
    за стопом (новость, каскад ликвидаций, тонкий ночной стакан), ордер
    срабатывает на открытии и уходит по рынку — то есть заметно хуже.

    Если открытие непригодно (NaN или неположительное), остаётся уровень стопа:
    выдумывать цену не из чего.
    """
    if not np.isfinite(bar_open) or bar_open <= 0:
        return sl_price
    return min(bar_open, sl_price) if is_long else max(bar_open, sl_price)


def simulate_trade(
    entry_idx: int,
    direction: str,
    close,
    high,
    low,
    atr,
    p: SimParams,
    *,
    open_prices,
) -> float:
    """PnL одной сделки в долях от входа, после комиссий round-trip.

    ``open_prices`` — цены открытия тех же баров; параметр обязательный и
    keyword-only, потому что от него зависит цена выхода по стопу при гэпе
    (см. :func:`stop_exit_price`), а умолчание по close вернуло бы прежнюю
    систематическую недооценку убытков.

    Возвращает 0.0, если вход вырожден (нет ATR или неположительная цена).
    """
    n = len(close)
    entry_price = close[entry_idx]
    cur_atr = atr[entry_idx]
    if cur_atr <= 0 or np.isnan(cur_atr) or entry_price <= 0:
        return 0.0

    is_long = direction == "LONG"
    sl_pct = np.clip(cur_atr * p.sl_mult / entry_price, p.sl_min, p.sl_max)
    tp_pct = np.clip(cur_atr * p.tp_mult / entry_price, p.tp_min, p.tp_max)

    funding_sign = 1.0 if is_long else -1.0

    def _net(gross: float, holding_bars: int) -> float:
        """Чистый PnL: из валового вычитаются круг и фондирование за удержание."""
        return gross - p.fee_round_trip - funding_sign * _funding_cost(holding_bars, p)

    if is_long:
        sl_price = entry_price * (1 - sl_pct)
        tp_price = entry_price * (1 + tp_pct)
    else:
        sl_price = entry_price * (1 + sl_pct)
        tp_price = entry_price * (1 - tp_pct)

    trailing_active = False
    end_idx = min(entry_idx + p.max_holding, n - 1)

    for k in range(entry_idx + 1, end_idx + 1):
        c_high = high[k]
        c_low = low[k]

        # Трейлинг уже взведён — подтягиваем SL за экстремумом бара.
        if trailing_active and tp_pct > 0:
            extreme = c_high if is_long else c_low
            progress = (
                (extreme - entry_price) / entry_price / tp_pct
                if is_long
                else (entry_price - extreme) / entry_price / tp_pct
            )
            if progress >= p.trailing_activation:
                lock = _lock_for(progress, p)
                if is_long:
                    sl_price = max(sl_price, entry_price + lock * (extreme - entry_price))
                else:
                    sl_price = min(sl_price, entry_price - lock * (entry_price - extreme))

        if is_long:
            if c_low <= sl_price:
                fill = stop_exit_price(open_prices[k], sl_price, True)
                return _net((fill - entry_price) / entry_price, k - entry_idx)
            if not trailing_active and c_high >= tp_price:
                trailing_active = True
                progress = (c_high - entry_price) / entry_price / tp_pct if tp_pct > 0 else 0.0
                if progress >= p.trailing_activation:
                    lock = _lock_for(progress, p)
                    sl_price = max(sl_price, entry_price + lock * (c_high - entry_price))
        else:
            if c_high >= sl_price:
                fill = stop_exit_price(open_prices[k], sl_price, False)
                return _net((entry_price - fill) / entry_price, k - entry_idx)
            if not trailing_active and c_low <= tp_price:
                trailing_active = True
                progress = (entry_price - c_low) / entry_price / tp_pct if tp_pct > 0 else 0.0
                if progress >= p.trailing_activation:
                    lock = _lock_for(progress, p)
                    sl_price = min(sl_price, entry_price - lock * (entry_price - c_low))

    # Таймаут: закрытие по close последнего бара окна удержания.
    exit_price = close[end_idx]
    holding = end_idx - entry_idx
    if is_long:
        return _net((exit_price - entry_price) / entry_price, holding)
    return _net((entry_price - exit_price) / entry_price, holding)


def simulate_signal_returns(
    pred_classes,
    close,
    high,
    low,
    atr,
    p: SimParams,
    entry_positions=None,
    *,
    open_prices,
) -> np.ndarray:
    """Массив PnL по сделкам, которые предсказала модель (2=LONG, 0=SHORT).

    ``entry_positions`` — позиции баров-входов в полных массивах цен (для OOF,
    разбросанных по фолдам); по умолчанию 0..len-1. NO_TRADE (1) пропускается.
    ``open_prices`` обязателен — см. :func:`simulate_trade`.
    """
    close = np.asarray(close, float)
    high = np.asarray(high, float)
    low = np.asarray(low, float)
    atr = np.asarray(atr, float)
    open_prices = np.asarray(open_prices, float)
    pred_classes = np.asarray(pred_classes, int)
    if entry_positions is None:
        entry_positions = np.arange(len(pred_classes))
    else:
        entry_positions = np.asarray(entry_positions, int)

    returns = []
    for pred, idx in zip(pred_classes, entry_positions, strict=False):
        if pred == 2:
            returns.append(
                simulate_trade(idx, "LONG", close, high, low, atr, p, open_prices=open_prices)
            )
        elif pred == 0:
            returns.append(
                simulate_trade(idx, "SHORT", close, high, low, atr, p, open_prices=open_prices)
            )
    return np.asarray(returns, dtype=float)


def build_sim_params(horizon: str, strength: str = "very_strong") -> SimParams:
    """Собрать :class:`SimParams` для горизонта из strategy_config.

    Один резолвер на все три потребителя: раньше train_models и oof_returns
    брали per-horizon ``sl_multipliers_for``, а bar_sampling_ab — плоские legacy
    ``ADAPTIVE_SL_MULTIPLIERS``, то есть A/B сравнивал ветки по другому таргету.
    """
    from crypto_analysis.trading.strategy_config import (
        ADAPTIVE_SL_MAX,
        ADAPTIVE_SL_MIN,
        ADAPTIVE_TP_MAX,
        ADAPTIVE_TP_MIN,
        FUNDING_INTERVAL_HOURS,
        TRAILING_LOCK_150,
        TRAILING_LOCK_200,
        TRAILING_LOCK_RATIO,
        sl_multipliers_for,
        tp_multipliers_for,
        trailing_activation_for,
    )

    return SimParams(
        sl_mult=sl_multipliers_for(horizon).get(strength, 3.0),
        tp_mult=tp_multipliers_for(horizon).get(strength, 2.0),
        max_holding=max_holding_for(horizon),
        trailing_activation=trailing_activation_for(horizon),
        sl_min=ADAPTIVE_SL_MIN,
        sl_max=ADAPTIVE_SL_MAX,
        tp_min=ADAPTIVE_TP_MIN,
        tp_max=ADAPTIVE_TP_MAX,
        lock_ratio=TRAILING_LOCK_RATIO,
        lock_150=TRAILING_LOCK_150,
        lock_200=TRAILING_LOCK_200,
        fee_round_trip=fee_round_trip(),
        funding_rate=funding_rate_for_sim(),
        funding_interval_hours=FUNDING_INTERVAL_HOURS,
    )


def max_holding_for(horizon: str) -> int:
    """Окно удержания в барах = purge-зона таргета для этого горизонта.

    Литерал 36 (значение для 24h) раньше был продублирован в шести модулях как
    fallback; здесь он один.
    """
    from crypto_analysis.trading.strategy_config import MAX_HOLDING_PERIODS

    return int(MAX_HOLDING_PERIODS.get(horizon, MAX_HOLDING_PERIODS["24h"]))


def _funding_cost(holding_bars: int, p: SimParams) -> float:
    """Фондирование за `holding_bars` часов, без знака направления.

    Начисление идёт каждые ``funding_interval_hours``; за 36 баров при ставке
    0.01% это 0.045% — порядка трети комиссионного круга, поэтому пропускать
    его в разметке нельзя: таргет становится систематически оптимистичнее live.
    """
    if p.funding_rate == 0.0 or p.funding_interval_hours <= 0:
        return 0.0
    return p.funding_rate * (holding_bars / p.funding_interval_hours)


def funding_rate_for_sim() -> float:
    """Ставка фондирования для симуляции: 0.0, если учёт выключен флагом."""
    from crypto_analysis.trading.strategy_config import (
        BACKTEST_FUNDING_COST_ENABLED,
        FUNDING_RATE_DEFAULT,
    )

    return float(FUNDING_RATE_DEFAULT) if BACKTEST_FUNDING_COST_ENABLED else 0.0


def fee_round_trip() -> float:
    """Комиссия+проскальзывание за полный круг (вход + выход)."""
    from crypto_analysis.trading.strategy_config import DEFAULT_SLIPPAGE, TAKER_FEE

    return TAKER_FEE * 2 + DEFAULT_SLIPPAGE * 2
