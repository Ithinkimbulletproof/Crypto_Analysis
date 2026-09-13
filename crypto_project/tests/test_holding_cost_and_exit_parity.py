"""Стоимость удержания и согласованность правила выхода между обучением и боем.

Два инварианта, каждый из которых раньше нарушался молча.

1. ФОНДИРОВАНИЕ. Флаг ``BACKTEST_FUNDING_COST_ENABLED`` был объявлен в
   strategy_config и не читался ни одной строкой кода: ни разметка таргета,
   ни бэктест не платили за удержание позиции. При 36 барах удержания и
   ставке 0.01% за 8 часов это 0.045% — около трети комиссионного круга
   0.15%. Пропуск делал метки систематически оптимистичнее того, что
   получится в бою, причём тем сильнее, чем дольше держится сделка.

2. ПРАВИЛО ВЫХОДА. В разметке и бэктесте касание TP не закрывает позицию,
   а взводит трейлинг. В live по умолчанию жёсткий TP уходил на биржу и
   закрывал сделку в момент касания — то есть модель обучалась на одном
   распределении исходов, а торговала по другому. Комментарий в live_monitor
   это признавал: «позиция часто закрывается на TP до активации trailing».
"""

from __future__ import annotations

import numpy as np
import pytest

from crypto_analysis.ml_models.barrier_sim import (
    SimParams,
    build_sim_params,
    funding_rate_for_sim,
    simulate_trade,
)
from crypto_analysis.trading import strategy_config

FEE = 0.0015  # круг: TAKER_FEE * 2 + DEFAULT_SLIPPAGE * 2
RATE = 0.0001  # ставка фондирования за цикл, как FUNDING_RATE_DEFAULT
INTERVAL = 8


def _params(**over) -> SimParams:
    base = {
        "sl_mult": 3.0,
        "tp_mult": 2.0,
        "max_holding": 36,
        "trailing_activation": 1.0,
        "sl_min": 0.005,
        "sl_max": 0.05,
        "tp_min": 0.003,
        "tp_max": 0.08,
        "lock_ratio": 0.5,
        "lock_150": 0.6,
        "lock_200": 0.7,
        "fee_round_trip": FEE,
        "funding_rate": 0.0,
        "funding_interval_hours": INTERVAL,
    }
    base.update(over)
    return SimParams(**base)


def _quiet_path(n: int = 50):
    """Ряд, который не достаёт ни до TP, ни до SL: выход строго по таймауту.

    ATR = 1 при цене 100 даёт SL 3% и TP 2%; дрейф 0.01% за бар за 36 баров
    уводит цену лишь на 0.36%, поэтому барьеры заведомо не трогаются и
    длительность сделки известна точно.
    """
    close = 100.0 + 0.01 * np.arange(n)
    return close, close + 0.05, close - 0.05, np.ones(n), close.copy()


class TestFundingChargedForHolding:
    """Фондирование вычитается по фактической длине сделки."""

    def test_long_pays_short_receives(self):
        close, high, low, atr, open_ = _quiet_path()
        free = simulate_trade(0, "LONG", close, high, low, atr, _params(), open_prices=open_)
        paid = simulate_trade(
            0, "LONG", close, high, low, atr, _params(funding_rate=RATE), open_prices=open_
        )
        expected = RATE * 36 / INTERVAL

        assert paid == pytest.approx(free - expected, abs=1e-12), (
            "LONG обязан платить фондирование за каждые 8 часов удержания"
        )

        free_s = simulate_trade(0, "SHORT", close, high, low, atr, _params(), open_prices=open_)
        paid_s = simulate_trade(
            0, "SHORT", close, high, low, atr, _params(funding_rate=RATE), open_prices=open_
        )
        assert paid_s == pytest.approx(free_s + expected, abs=1e-12), (
            "SHORT при положительной ставке получает — знак как в funding_adjuster"
        )

    @pytest.mark.parametrize("holding", [8, 16, 24, 36])
    def test_cost_scales_with_duration(self, holding):
        """Издержка пропорциональна длительности, а не факту сделки."""
        close, high, low, atr, open_ = _quiet_path()
        free = simulate_trade(
            0, "LONG", close, high, low, atr, _params(max_holding=holding), open_prices=open_
        )
        paid = simulate_trade(
            0,
            "LONG",
            close,
            high,
            low,
            atr,
            _params(max_holding=holding, funding_rate=RATE),
            open_prices=open_,
        )
        assert free - paid == pytest.approx(RATE * holding / INTERVAL, abs=1e-12)

    def test_magnitude_is_not_negligible(self):
        """Фиксируем порядок величины: это треть комиссионного круга, а не шум."""
        cost_36_bars = RATE * 36 / INTERVAL
        assert cost_36_bars == pytest.approx(0.00045, abs=1e-9)
        assert cost_36_bars / FEE > 0.25, (
            "если доля от круга упала ниже четверти — изменились константы, "
            "и вывод о значимости фондирования надо пересмотреть"
        )


class TestFundingFlagIsActuallyRead:
    """Флаг влияет на симуляцию — раньше он не читался вовсе."""

    def test_disabled_gives_zero_rate(self, monkeypatch):
        monkeypatch.setattr(strategy_config, "BACKTEST_FUNDING_COST_ENABLED", False)
        assert funding_rate_for_sim() == 0.0

    def test_enabled_gives_configured_rate(self, monkeypatch):
        monkeypatch.setattr(strategy_config, "BACKTEST_FUNDING_COST_ENABLED", True)
        assert funding_rate_for_sim() == pytest.approx(strategy_config.FUNDING_RATE_DEFAULT)

    def test_enabled_by_default(self):
        """Умолчание — учитывать. Пропуск издержки делает метки оптимистичными."""
        assert strategy_config.BACKTEST_FUNDING_COST_ENABLED is True

    def test_build_sim_params_propagates_funding(self):
        p = build_sim_params("24h")
        assert p.funding_rate == pytest.approx(strategy_config.FUNDING_RATE_DEFAULT)
        assert p.funding_interval_hours == strategy_config.FUNDING_INTERVAL_HOURS


class TestExitRuleParity:
    """Касание TP взводит трейлинг, а не закрывает сделку — и live обязан совпадать."""

    @staticmethod
    def _breakout_path(n: int = 20):
        """Цена пробивает TP на первом баре и продолжает расти, не задевая трейлинг."""
        close = 100.0 + 2.0 * np.arange(n)
        return close, close + 1.0, close - 0.2, np.ones(n), close.copy()

    def test_tp_touch_does_not_close_position(self):
        close, high, low, atr, open_ = self._breakout_path()
        p = _params()
        pnl = simulate_trade(0, "LONG", close, high, low, atr, p, open_prices=open_)

        tp_pct = 0.02  # ATR 1 при цене 100 и множителе 2.0
        hard_tp_pnl = tp_pct - FEE

        assert high[1] >= close[0] * (1 + tp_pct), "проверочный ряд обязан пробить TP на баре 1"
        assert pnl > hard_tp_pnl * 2, (
            "TP закрыл позицию: PnL совпал с выходом по жёсткому тейку. "
            "В разметке TP обязан лишь взводить трейлинг, иначе обучение и бой "
            "реализуют разные распределения исходов"
        )

    def test_live_default_matches_label_semantics(self):
        """Биржевой TP по умолчанию не ставится — иначе бой разойдётся с обучением."""
        assert strategy_config.EXCHANGE_KEEP_TP_WITH_TRAILING is False, (
            "жёсткий TP на бирже закрывает сделку в момент касания, а метки "
            "обучения строятся на выходе по trailing-SL или таймауту"
        )


class TestSlippageNeverOptimisticWithoutOrderbook:
    """Режим «реалистичного» проскальзывания обязан ужесточать оценку, а не смягчать.

    Модель складывает спред, импакт и риск времени. Без стакана и котировок
    первые две компоненты обнуляются, и на данных бэктеста (где истории
    стакана нет в принципе) остаётся только риск времени — величина меньше
    плоской константы. Без пола включение флага делало бы бэктест
    оптимистичнее, чем он был до него.
    """

    def test_floor_applies_when_depth_and_spread_missing(self, monkeypatch):
        from crypto_analysis.trading import slippage_adapter

        monkeypatch.setattr(strategy_config, "REALISTIC_SLIPPAGE_ENABLED", True)
        slippage_adapter.reset_cached_model()

        # ATR 0.2% от цены — режим, где риск времени заведомо ниже константы.
        frac = slippage_adapter.get_slippage_fraction(
            symbol="SOL/USDT",
            side="LONG",
            order_usd=1_000.0,
            atr_pct=0.002,
            ob_depth_top5_usd=None,
            spread_bps=None,
        )
        assert frac >= strategy_config.DEFAULT_SLIPPAGE, (
            "без данных о стакане и спреде оценка не может быть мягче плоской константы: "
            "отсутствие данных означает «не знаем», а не «издержки нет»"
        )

    def test_disabled_flag_returns_exactly_the_constant(self, monkeypatch):
        from crypto_analysis.trading import slippage_adapter

        monkeypatch.setattr(strategy_config, "REALISTIC_SLIPPAGE_ENABLED", False)
        slippage_adapter.reset_cached_model()

        frac = slippage_adapter.get_slippage_fraction(
            symbol="BTC/USDT", side="LONG", order_usd=1_000.0, atr_pct=0.01
        )
        assert frac == pytest.approx(strategy_config.DEFAULT_SLIPPAGE, abs=0.0)
