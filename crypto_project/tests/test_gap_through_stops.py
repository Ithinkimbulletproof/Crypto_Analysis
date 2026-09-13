"""Исполнение стопа при гэпе: стоп-маркет не даёт цену лучше открытия бара.

Раньше и разметка таргета, и бэктест считали, что стоп исполняется РОВНО по
своей цене: условие срабатывания — ``candle_low <= sl_price``, а цена выхода —
``sl_price``. Это игнорирует гэп: если бар ОТКРЫЛСЯ уже ниже стопа, ордер
срабатывает на открытии и уходит по рынку, то есть заметно хуже. В крипте гэпы
внутри часовых баров реальны — новости, каскады ликвидаций, тонкий ночной
стакан. Итог: убытки систематически занижены и в метках обучения, и в оценке
стратегии — ровно тот класс ошибок, из-за которого бэктест выглядит лучше боя.

Правильная модель исполнения (она же в бэктесте):

* LONG:  ``exit = min(open_бара, sl_price)``
* SHORT: ``exit = max(open_бара, sl_price)``

Трейлинг-стоп — тоже стоп-маркет, и подчиняется тому же правилу.

Ряды синтетические, генератор локальный: ни сети, ни БД.
"""

from __future__ import annotations

import numpy as np
import pytest

from crypto_analysis.ml_models.barrier_sim import SimParams, simulate_trade, stop_exit_price

FEE = 0.0015  # круг: TAKER_FEE * 2 + DEFAULT_SLIPPAGE * 2

# ATR=5 при цене входа 100 и множителях 3.0/2.0 даёт ровные барьеры:
# sl_pct = clip(0.15, 0.01, 0.10) = 0.10 → SL на 90 (LONG) / 110 (SHORT);
# tp_pct = clip(0.10, 0.01, 0.20) = 0.10 → TP на 110 (LONG) / 90 (SHORT).
ENTRY = 100.0
ATR = 5.0
SL_PCT = 0.10
TP_PCT = 0.10


def _params(**over) -> SimParams:
    """Барьеры с ровными числами; фондирование выключено, чтобы не мешало."""
    base = {
        "sl_mult": 3.0,
        "tp_mult": 2.0,
        "max_holding": 10,
        "trailing_activation": 1.0,
        "sl_min": 0.01,
        "sl_max": 0.10,
        "tp_min": 0.01,
        "tp_max": 0.20,
        "lock_ratio": 0.5,
        "lock_150": 0.6,
        "lock_200": 0.7,
        "fee_round_trip": FEE,
        "funding_rate": 0.0,
        "funding_interval_hours": 8,
    }
    base.update(over)
    return SimParams(**base)


def _flat_bars(n: int = 12):
    """Ровный ряд вокруг цены входа: open/high/low/close/atr одной длины.

    Все сценарии ниже — это ровный фон плюс ОДИН размеченный бар, чтобы в
    результате не было ничего, кроме проверяемого выхода.
    """
    close = np.full(n, ENTRY)
    high = np.full(n, ENTRY)
    low = np.full(n, ENTRY)
    open_ = np.full(n, ENTRY)
    atr = np.full(n, ATR)
    return open_, high, low, close, atr


def _pnl_from_level(level: float, is_long: bool) -> float:
    """Чистый PnL, если бы выход состоялся ровно по уровню `level`."""
    gross = (level - ENTRY) / ENTRY if is_long else (ENTRY - level) / ENTRY
    return gross - FEE


class TestGapThroughStopLoss:
    """Бар открылся за стопом — убыток считается от открытия, а не от стопа."""

    def test_long_gap_below_stop_exits_at_open(self):
        sl_price = ENTRY * (1 - SL_PCT)  # 90
        gap_open = 85.0  # бар открылся НИЖЕ стопа

        open_, high, low, close, atr = _flat_bars()
        open_[1] = gap_open
        high[1] = 86.0
        low[1] = 84.0
        close[1] = 85.0

        pnl = simulate_trade(0, "LONG", close, high, low, atr, _params(), open_prices=open_)

        optimistic = _pnl_from_level(sl_price, is_long=True)  # прежнее поведение
        assert pnl == pytest.approx(_pnl_from_level(gap_open, is_long=True), abs=1e-12), (
            "стоп-маркет при гэпе обязан исполниться по цене открытия бара"
        )
        assert pnl < optimistic - 1e-9, (
            "убыток при гэпе обязан быть СТРОГО больше, чем при выходе по цене стопа"
        )

    def test_short_gap_above_stop_exits_at_open(self):
        sl_price = ENTRY * (1 + SL_PCT)  # 110
        gap_open = 115.0  # бар открылся ВЫШЕ стопа

        open_, high, low, close, atr = _flat_bars()
        open_[1] = gap_open
        high[1] = 116.0
        low[1] = 114.0
        close[1] = 115.0

        pnl = simulate_trade(0, "SHORT", close, high, low, atr, _params(), open_prices=open_)

        optimistic = _pnl_from_level(sl_price, is_long=False)
        assert pnl == pytest.approx(_pnl_from_level(gap_open, is_long=False), abs=1e-12)
        assert pnl < optimistic - 1e-9, (
            "для SHORT гэп вверх обязан ухудшать выход ровно так же, как гэп вниз для LONG"
        )

    @pytest.mark.parametrize("direction", ["LONG", "SHORT"])
    def test_deeper_gap_costs_strictly_more(self, direction):
        """Величина гэпа переносится в PnL один к одному, а не зажимается стопом."""
        is_long = direction == "LONG"
        pnls = []
        for gap in (2.0, 6.0, 12.0):
            open_, high, low, close, atr = _flat_bars()
            gap_open = ENTRY * (1 - SL_PCT) - gap if is_long else ENTRY * (1 + SL_PCT) + gap
            open_[1] = gap_open
            high[1] = gap_open + 1.0
            low[1] = gap_open - 1.0
            close[1] = gap_open
            pnls.append(
                simulate_trade(0, direction, close, high, low, atr, _params(), open_prices=open_)
            )

        assert pnls[0] > pnls[1] > pnls[2], "более глубокий гэп обязан давать больший убыток"


class TestNoGapBehaviourUnchanged:
    """Защита от того, что правка испортила обычный случай (стоп задет тенью)."""

    def test_long_shadow_only_still_exits_at_stop(self):
        sl_price = ENTRY * (1 - SL_PCT)  # 90

        open_, high, low, close, atr = _flat_bars()
        open_[1] = 99.5  # открытие ВНУТРИ диапазона, выше стопа
        high[1] = 100.5
        low[1] = 89.0  # стоп задет только тенью
        close[1] = 95.0

        pnl = simulate_trade(0, "LONG", close, high, low, atr, _params(), open_prices=open_)
        assert pnl == pytest.approx(_pnl_from_level(sl_price, is_long=True), abs=1e-12), (
            "без гэпа выход обязан остаться ровно по цене стопа — прежнее поведение"
        )

    def test_short_shadow_only_still_exits_at_stop(self):
        sl_price = ENTRY * (1 + SL_PCT)  # 110

        open_, high, low, close, atr = _flat_bars()
        open_[1] = 100.5  # открытие внутри диапазона, ниже стопа
        high[1] = 111.0  # стоп задет только тенью
        low[1] = 99.5
        close[1] = 105.0

        pnl = simulate_trade(0, "SHORT", close, high, low, atr, _params(), open_prices=open_)
        assert pnl == pytest.approx(_pnl_from_level(sl_price, is_long=False), abs=1e-12)

    def test_open_exactly_at_stop_is_the_boundary(self):
        """Открытие ровно на стопе — граница: результат тот же, что без гэпа."""
        sl_price = ENTRY * (1 - SL_PCT)

        open_, high, low, close, atr = _flat_bars()
        open_[1] = sl_price
        high[1] = sl_price + 0.5
        low[1] = sl_price - 1.0
        close[1] = sl_price

        pnl = simulate_trade(0, "LONG", close, high, low, atr, _params(), open_prices=open_)
        assert pnl == pytest.approx(_pnl_from_level(sl_price, is_long=True), abs=1e-12)


class TestTrailingStopObeysTheSameRule:
    """Трейлинг — тоже стоп-маркет: гэп сквозь него стоит ровно столько же."""

    @staticmethod
    def _armed_series(n: int = 12):
        """Ряд, где на баре 1 взводится трейлинг и подтягивает SL на 114.

        Бар 1 не трогает исходный стоп 90, но пробивает TP 110 и уходит до 120:
        progress = 20 / 10 = 2.0 TP → фиксируется lock_200 = 0.7 профита,
        то есть SL переезжает на 100 + 0.7 * 20 = 114.
        """
        open_, high, low, close, atr = _flat_bars(n)
        open_[1] = 112.0
        high[1] = 120.0
        low[1] = 111.0
        close[1] = 118.0
        return open_, high, low, close, atr

    TRAILING_SL = 114.0

    def test_gap_below_trailing_exits_at_open(self):
        open_, high, low, close, atr = self._armed_series()
        gap_open = 100.0  # бар 2 открылся далеко ниже подтянутого стопа
        open_[2] = gap_open
        high[2] = 101.0
        low[2] = 99.0
        close[2] = 100.0

        pnl = simulate_trade(0, "LONG", close, high, low, atr, _params(), open_prices=open_)

        optimistic = _pnl_from_level(self.TRAILING_SL, is_long=True)
        assert pnl == pytest.approx(_pnl_from_level(gap_open, is_long=True), abs=1e-12), (
            "трейлинг при гэпе обязан вести себя как обычный стоп: выход по открытию"
        )
        assert pnl < optimistic - 1e-9, (
            "гэп сквозь трейлинг превращал зафиксированную прибыль в убыток, "
            "а прежняя модель продолжала записывать её как прибыль"
        )

    def test_trailing_without_gap_unchanged(self):
        open_, high, low, close, atr = self._armed_series()
        open_[2] = 116.0  # открытие ВЫШЕ трейлинг-стопа: гэпа нет
        high[2] = 117.0
        low[2] = 113.0  # стоп задет тенью
        close[2] = 115.0

        pnl = simulate_trade(0, "LONG", close, high, low, atr, _params(), open_prices=open_)
        assert pnl == pytest.approx(_pnl_from_level(self.TRAILING_SL, is_long=True), abs=1e-12), (
            "без гэпа трейлинг обязан отдавать ровно зафиксированный уровень"
        )

    def test_gap_hits_trailing_and_plain_stop_identically(self):
        """Одна и та же цена открытия — один и тот же выход, взведён трейлинг или нет."""
        gap_open = 80.0

        armed_open, armed_high, armed_low, armed_close, atr = self._armed_series()
        armed_open[2], armed_high[2], armed_low[2], armed_close[2] = (
            gap_open,
            gap_open + 1.0,
            gap_open - 1.0,
            gap_open,
        )
        armed = simulate_trade(
            0, "LONG", armed_close, armed_high, armed_low, atr, _params(), open_prices=armed_open
        )

        plain_open, plain_high, plain_low, plain_close, atr = _flat_bars()
        plain_open[1], plain_high[1], plain_low[1], plain_close[1] = (
            gap_open,
            gap_open + 1.0,
            gap_open - 1.0,
            gap_open,
        )
        plain = simulate_trade(
            0, "LONG", plain_close, plain_high, plain_low, atr, _params(), open_prices=plain_open
        )

        assert armed == pytest.approx(plain, abs=1e-12), (
            "цена исполнения стоп-маркета не зависит от того, откуда взялся уровень"
        )


class TestStopExitPriceHelper:
    """Точечные проверки самой формулы — её же зовёт бэктест."""

    @pytest.mark.parametrize(
        ("bar_open", "sl_price", "is_long", "expected"),
        [
            (85.0, 90.0, True, 85.0),  # LONG: гэп вниз → открытие
            (99.0, 90.0, True, 90.0),  # LONG: без гэпа → стоп
            (115.0, 110.0, False, 115.0),  # SHORT: гэп вверх → открытие
            (101.0, 110.0, False, 110.0),  # SHORT: без гэпа → стоп
        ],
    )
    def test_formula(self, bar_open, sl_price, is_long, expected):
        assert stop_exit_price(bar_open, sl_price, is_long) == pytest.approx(expected)

    @pytest.mark.parametrize("bad_open", [np.nan, 0.0, -5.0, np.inf])
    def test_unusable_open_falls_back_to_stop(self, bad_open):
        """Непригодное открытие — остаёмся на уровне стопа, а не выдумываем цену."""
        assert stop_exit_price(bad_open, 90.0, True) == 90.0
        assert stop_exit_price(bad_open, 110.0, False) == 110.0
