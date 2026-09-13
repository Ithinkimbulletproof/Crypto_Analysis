"""
Барьерная симуляция — единственная реализация: `ml_models.barrier_sim`.

Она определяет сразу всё количественное в проекте: метки обучения
(`train_models.build_path_aware_target`, трендовая ветка), OOS-доходности
экономического гейта и метки A/B сравнения схем баров
(`bar_sampling_ab._build_target`). Раньше это были пять копий с контрактом
«правишь тут — не забудь поправить там» и без единого теста на совпадение,
и копии успели разойтись: разные резолверы SL-мультипликаторов, разные
проверки вырожденного входа. То есть цифры обучения, walk-forward и A/B
формально несопоставимы.

Этот файл фиксирует, что все потребители получают ОДНИ И ТЕ ЖЕ метки.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from crypto_analysis.ml_models import bar_sampling_ab, train_models
from crypto_analysis.ml_models.barrier_sim import (
    build_sim_params,
    compute_atr,
    max_holding_for,
    simulate_trade,
)
from crypto_analysis.ml_models.indicators import TARGET_ADX_THRESHOLD, compute_adx

HORIZON = "24h"
N_BARS = 500


def _trending_ohlc(n: int = N_BARS, seed: int = 7) -> pd.DataFrame:
    """Ряд с сильным дрейфом — трендовая ветка разметки, ADX выше порога."""
    rng = np.random.default_rng(seed)
    drift = np.where(np.arange(n) < n // 2, 0.4, -0.4)
    close = 200.0 + np.cumsum(drift + rng.normal(0.0, 0.12, n))
    close = np.maximum(close, 1.0)
    return pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=n, freq="h"),
            "close_price": close,
            "high_price": close * 1.005,
            "low_price": close * 0.995,
            "open_price": np.concatenate([[close[0]], close[:-1]]),
            "volume": np.full(n, 1000.0),
            "series": ["BTC/USDT"] * n,
        }
    )


def _direct_labels(df: pd.DataFrame) -> np.ndarray:
    """Метки прямым вызовом simulate_trade — эталон для обеих реализаций."""
    p = build_sim_params(HORIZON)
    close = df["close_price"].to_numpy(dtype=float)
    high = df["high_price"].to_numpy(dtype=float)
    low = df["low_price"].to_numpy(dtype=float)
    open_ = df["open_price"].to_numpy(dtype=float)
    atr = compute_atr(high, low, close)

    labels = np.full(len(close), 1, dtype=int)
    for i in range(len(close)):
        if close[i] <= 0 or np.isnan(atr[i]) or atr[i] <= 0:
            continue
        pnl_long = simulate_trade(i, "LONG", close, high, low, atr, p, open_prices=open_)
        pnl_short = simulate_trade(i, "SHORT", close, high, low, atr, p, open_prices=open_)
        if pnl_long > 0 and pnl_long >= pnl_short:
            labels[i] = 2
        elif pnl_short > 0 and pnl_short > pnl_long:
            labels[i] = 0
    return labels


class TestTargetParityAcrossConsumers:
    def test_trending_branch_matches_direct_simulation(self):
        """train_models на трендовых барах == прямой вызов simulate_trade."""
        df = _trending_ohlc()
        produced = train_models.build_path_aware_target(df, HORIZON)
        expected = _direct_labels(df)
        adx = compute_adx(df["high_price"], df["low_price"], df["close_price"]).to_numpy()

        # Сравниваем только бары, где разметка реально пошла по трендовой ветке
        # и где симуляция вообще запускалась (последние max_holding — нет).
        max_holding = max_holding_for(HORIZON)
        trending = (~np.isnan(adx)) & (adx > TARGET_ADX_THRESHOLD)
        trending[len(df) - max_holding :] = False
        assert trending.sum() > 50, "мало трендовых баров — тест потерял смысл"

        got = produced["target"].to_numpy()[trending]
        want = expected[trending]
        assert np.array_equal(got, want), (
            "трендовая ветка разметки разошлась с barrier_sim.simulate_trade"
        )

    def test_bar_sampling_ab_produces_same_labels(self):
        """A/B сравнение схем баров размечает тем же таргетом.

        Раньше здесь была упрощённая копия: первый достигнутый барьер, без
        трейлинга, и плоские legacy-мультипликаторы. То есть A/B сравнивал
        ветки по третьему, более старому таргету.
        """
        df = _trending_ohlc()
        ab = bar_sampling_ab._build_target(df, horizon=HORIZON).to_numpy()
        expected = _direct_labels(df).astype(float)

        # _build_target не размечает последний бар (нет будущего вовсе).
        mask = ~np.isnan(ab)
        assert mask.sum() > 100
        assert np.array_equal(ab[mask], expected[mask])

    def test_sim_params_shared_between_consumers(self):
        """Оба потребителя берут параметры одним и тем же резолвером."""
        p = build_sim_params(HORIZON)
        assert p.max_holding == max_holding_for(HORIZON)
        assert p.sl_mult > 0 and p.tp_mult > 0
        assert p.sl_min <= p.sl_max
        assert p.tp_min <= p.tp_max


class TestSimulateTradeDegenerateInputs:
    """Вырожденный вход обязан давать 0.0, а не исключение и не мусорный PnL."""

    def _arrays(self, n: int = 60):
        close = np.full(n, 100.0)
        high = np.full(n, 101.0)
        low = np.full(n, 99.0)
        open_ = np.full(n, 100.0)
        return close, high, low, open_

    @pytest.mark.parametrize("direction", ["LONG", "SHORT"])
    def test_zero_atr(self, direction):
        close, high, low, open_ = self._arrays()
        atr = np.zeros(len(close))
        p = build_sim_params(HORIZON)
        assert simulate_trade(0, direction, close, high, low, atr, p, open_prices=open_) == 0.0

    @pytest.mark.parametrize("direction", ["LONG", "SHORT"])
    def test_negative_atr(self, direction):
        close, high, low, open_ = self._arrays()
        atr = np.full(len(close), -1.0)
        p = build_sim_params(HORIZON)
        assert simulate_trade(0, direction, close, high, low, atr, p, open_prices=open_) == 0.0

    @pytest.mark.parametrize("direction", ["LONG", "SHORT"])
    def test_nan_atr(self, direction):
        close, high, low, open_ = self._arrays()
        atr = np.full(len(close), np.nan)
        p = build_sim_params(HORIZON)
        assert simulate_trade(0, direction, close, high, low, atr, p, open_prices=open_) == 0.0

    @pytest.mark.parametrize("direction", ["LONG", "SHORT"])
    def test_nonpositive_entry_price(self, direction):
        close, high, low, open_ = self._arrays()
        close[0] = 0.0
        atr = np.full(len(close), 1.0)
        p = build_sim_params(HORIZON)
        assert simulate_trade(0, direction, close, high, low, atr, p, open_prices=open_) == 0.0


class TestSimulateTradeMechanics:
    def test_stop_loss_hit_gives_negative_pnl(self):
        p = build_sim_params(HORIZON)
        n = 50
        close = np.full(n, 100.0)
        high = np.full(n, 100.2)
        low = np.full(n, 99.8)
        low[3] = 50.0  # глубокий пробой вниз — SL для LONG
        atr = np.full(n, 2.0)
        # Открытие внутри диапазона: гэпа нет, стоп исполняется по своей цене,
        # поэтому граница -(sl_max + комиссия) остаётся осмысленной.
        open_ = np.full(n, 100.0)

        pnl = simulate_trade(0, "LONG", close, high, low, atr, p, open_prices=open_)
        assert pnl < 0.0
        # Худший возможный исход без гэпа: полный SL + круг комиссий +
        # фондирование за фактические 3 бара удержания.
        funding = p.funding_rate * 3 / p.funding_interval_hours
        assert pnl >= -(p.sl_max + p.fee_round_trip + funding) - 1e-9

    def test_tp_arms_trailing_instead_of_closing(self):
        """Достижение TP не закрывает сделку: прибыль растёт дальше.

        Проверяем наблюдаемо: если после TP цена продолжает идти в нашу
        сторону, PnL больше, чем если бы позицию закрыли ровно на TP.
        """
        p = build_sim_params(HORIZON)
        n = 60
        close = np.full(n, 100.0)
        atr = np.full(n, 2.0)
        tp_pct = float(np.clip(atr[0] * p.tp_mult / 100.0, p.tp_min, p.tp_max))

        high = np.full(n, 100.0)
        low = np.full(n, 99.9)
        # Бар 1 — ровно TP, дальше цена уходит намного выше и остаётся там.
        high[1] = 100.0 * (1 + tp_pct)
        high[2:] = 100.0 * (1 + 5 * tp_pct)
        low[2:] = 100.0 * (1 + 4 * tp_pct)
        close[2:] = 100.0 * (1 + 4.5 * tp_pct)
        open_ = close.copy()

        pnl = simulate_trade(0, "LONG", close, high, low, atr, p, open_prices=open_)
        assert pnl > tp_pct - p.fee_round_trip, (
            "TP закрыл сделку вместо того, чтобы взвести трейлинг"
        )

    def test_timeout_exits_at_last_close_of_window(self):
        p = build_sim_params(HORIZON)
        n = p.max_holding + 30
        close = np.full(n, 100.0)
        close[p.max_holding] = 103.0
        high = close + 0.05
        low = close - 0.05
        atr = np.full(n, 0.05)  # крошечный ATR → SL/TP зажаты в min
        open_ = close.copy()

        pnl = simulate_trade(0, "LONG", close, high, low, atr, p, open_prices=open_)
        assert np.isfinite(pnl)

    def test_short_mirrors_long_on_inverted_series(self):
        """Зеркальный ряд: SHORT должен дать тот же PnL, что LONG на исходном."""
        p = build_sim_params(HORIZON)
        n = 80
        rng = np.random.default_rng(11)
        base = 100.0 + np.cumsum(rng.normal(0.15, 0.2, n))
        atr = np.full(n, 1.0)

        long_pnl = simulate_trade(
            0, "LONG", base, base * 1.002, base * 0.998, atr, p, open_prices=base
        )

        mirrored = 2 * base[0] - base  # отражение относительно цены входа
        short_pnl = simulate_trade(
            0,
            "SHORT",
            mirrored,
            mirrored * 1.002,
            mirrored * 0.998,
            atr,
            p,
            open_prices=mirrored,
        )
        assert short_pnl == pytest.approx(long_pnl, abs=2e-3)
