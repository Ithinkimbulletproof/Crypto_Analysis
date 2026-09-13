"""
Разметка таргета и веса сэмплов: `ml_models.train_models`.

Два инварианта, которые тихо ломались до правки:

1. Нормированная сила тренда лежала в колонке ``trend_strength``, которую
   ниже по пайплайну безусловно перезаписывал
   `FeatureEngineer.create_regime_features` сырым отношением
   ``|ema12-ema26| / close`` (масштаб ~0.001-0.05). Поэтому режимный
   множитель весов ``0.8 + 0.4 * trend_strength`` схлопывался в константу
   ≈0.802 для ВСЕХ сэмплов — то есть не работал вовсе. Колонка переименована
   в ``target_trend_strength_norm``.
2. Ветка выбора режима при разметке теперь считает ADX тем же
   `indicators.compute_adx`, которым гейтится сигнал, и сравнивает с
   `TARGET_ADX_THRESHOLD`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from crypto_analysis.ml_models.barrier_sim import build_sim_params
from crypto_analysis.ml_models.indicators import TARGET_ADX_THRESHOLD, compute_adx
from crypto_analysis.ml_models.train_models import (
    TARGET_TREND_COL,
    TREND_WEIGHT_BASE,
    TREND_WEIGHT_SPAN,
    _mean_reversion_label,
    build_path_aware_target,
    build_sample_weights,
)

HORIZON = "24h"
N_BARS = 600


def _trending_ohlc(n: int = N_BARS, seed: int = 1) -> pd.DataFrame:
    """Ряд с выраженными трендовыми участками — ADX заведомо высокий."""
    rng = np.random.default_rng(seed)
    drift = np.concatenate(
        [
            np.full(n // 3, 0.35),
            np.full(n // 3, -0.35),
            np.full(n - 2 * (n // 3), 0.35),
        ]
    )
    close = 100.0 + np.cumsum(drift + rng.normal(0.0, 0.10, n))
    close = np.maximum(close, 1.0)
    return pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=n, freq="h"),
            "close_price": close,
            "high_price": close * 1.004,
            "low_price": close * 0.996,
            "open_price": np.concatenate([[close[0]], close[:-1]]),
            "volume": np.full(n, 1000.0),
            "series": ["BTC/USDT"] * n,
        }
    )


def _flat_ohlc(n: int = N_BARS, seed: int = 2) -> pd.DataFrame:
    """Боковик вокруг 100: ADX низкий → должна выбираться mean-reversion ветка.

    Цена — белый шум вокруг уровня (а не случайное блуждание): направление
    меняется почти каждый бар, и ADX по Уайлдеру остаётся низким.
    """
    rng = np.random.default_rng(seed)
    close = 100.0 + rng.normal(0.0, 0.4, n)
    return pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=n, freq="h"),
            "close_price": close,
            "high_price": close * 1.002,
            "low_price": close * 0.998,
            "open_price": np.concatenate([[close[0]], close[:-1]]),
            "volume": np.full(n, 1000.0),
            "series": ["BTC/USDT"] * n,
        }
    )


# ════════════════════════════════════════════════════════════════
# (а)(б) Схема результата build_path_aware_target
# ════════════════════════════════════════════════════════════════


class TestPathAwareTargetSchema:
    def test_adds_expected_columns(self):
        out = build_path_aware_target(_trending_ohlc(), HORIZON)
        for col in ("target", TARGET_TREND_COL, "market_regime"):
            assert col in out.columns

    def test_does_not_add_trend_strength(self):
        """Старое имя `trend_strength` конфликтовало с фичей режима.

        Если оно вернётся, FeatureEngineer снова перезапишет метапризнак
        сырым отношением EMA, и веса сэмплов снова станут константой.
        """
        out = build_path_aware_target(_trending_ohlc(), HORIZON)
        assert "trend_strength" not in out.columns
        assert TARGET_TREND_COL == "target_trend_strength_norm"

    def test_trend_strength_is_normalised_and_not_constant(self):
        out = build_path_aware_target(_trending_ohlc(), HORIZON)
        s = out[TARGET_TREND_COL].astype(float)
        assert s.between(0.0, 1.0).all(), "нормировка вышла за [0, 1]"
        assert s.nunique() > 10, "метапризнак выродился в константу"
        assert s.std() > 1e-3

    def test_target_values_are_valid_classes(self):
        out = build_path_aware_target(_trending_ohlc(), HORIZON)
        assert set(out["target"].unique()) <= {0, 1, 2}

    def test_market_regime_labels(self):
        out = build_path_aware_target(_trending_ohlc(), HORIZON)
        assert set(out["market_regime"].unique()) <= {"trend", "flat", "mixed"}

    def test_input_frame_is_not_mutated(self):
        src = _trending_ohlc()
        before = list(src.columns)
        build_path_aware_target(src, HORIZON)
        assert list(src.columns) == before


# ════════════════════════════════════════════════════════════════
# (в) Выбор ветки по ADX
# ════════════════════════════════════════════════════════════════


class TestRegimeBranch:
    def test_flat_series_is_below_adx_threshold(self):
        """Предусловие: на боковике ADX действительно ниже порога."""
        df = _flat_ohlc()
        adx = compute_adx(df["high_price"], df["low_price"], df["close_price"]).to_numpy()
        valid = adx[~np.isnan(adx)]
        assert valid.size > 0
        assert float(np.median(valid)) <= TARGET_ADX_THRESHOLD

    def test_mean_reversion_label_fires_on_oversold_return(self):
        """Ручной ряд: перепроданность → возврат к SMA даёт метку LONG(2).

        Проверяем саму ветку `_mean_reversion_label`, потому что именно её
        выбирает разметка при ADX ниже TARGET_ADX_THRESHOLD.
        """
        p = build_sim_params(HORIZON)
        n = 40
        i = 10
        close = np.full(n, 100.0)
        close[i] = 80.0  # глубокая перепроданность
        high = close.copy()
        low = close.copy()
        # После входа цена возвращается к SMA=100 без пробоя стопа
        high[i + 1 :] = 101.0
        low[i + 1 :] = 99.5

        atr = np.full(n, 1.0)
        rsi = np.full(n, 50.0)
        rsi[i] = 10.0  # < RSI_OVERSOLD
        sma = np.full(n, 100.0)
        bb_upper = np.full(n, 110.0)
        bb_lower = np.full(n, 90.0)

        label = _mean_reversion_label(
            i, close, high, low, atr, rsi, sma, bb_upper, bb_lower, p, mr_holding=18
        )
        assert label == 2

    def test_mean_reversion_label_is_no_trade_without_signal(self):
        p = build_sim_params(HORIZON)
        n = 40
        i = 10
        close = np.full(n, 100.0)
        high = np.full(n, 100.5)
        low = np.full(n, 99.5)
        atr = np.full(n, 1.0)
        rsi = np.full(n, 50.0)  # нейтральный RSI
        sma = np.full(n, 100.0)
        bb_upper = np.full(n, 110.0)
        bb_lower = np.full(n, 90.0)

        label = _mean_reversion_label(
            i, close, high, low, atr, rsi, sma, bb_upper, bb_lower, p, mr_holding=18
        )
        assert label == 1


# ════════════════════════════════════════════════════════════════
# Веса сэмплов
# ════════════════════════════════════════════════════════════════


class TestSampleWeights:
    def _y(self, n: int = 300) -> pd.Series:
        rng = np.random.default_rng(4)
        y = rng.integers(0, 3, n)
        return pd.Series(y)

    def test_trend_strength_actually_varies_weights(self):
        """Раньше множитель силы тренда был константой ≈0.802 на всех сэмплах."""
        y = self._y()
        rng = np.random.default_rng(5)
        trend = rng.uniform(0.0, 1.0, len(y))

        with_trend = build_sample_weights(y, train_trend_strength=trend)
        without = build_sample_weights(y, train_trend_strength=None)

        assert not np.allclose(with_trend, without), (
            "веса не зависят от силы тренда — множитель снова выродился"
        )
        # Внутри одного класса и близких позиций вес обязан различаться
        cls0 = np.flatnonzero(y.to_numpy() == 0)
        assert np.std(with_trend[cls0]) > np.std(without[cls0])

    def test_trend_multiplier_range(self):
        """Вклад силы тренда лежит ровно в [BASE, BASE + SPAN] = [0.8, 1.2]."""
        assert pytest.approx(0.8) == TREND_WEIGHT_BASE
        assert pytest.approx(1.2) == TREND_WEIGHT_BASE + TREND_WEIGHT_SPAN

        trend = np.array([0.0, 0.5, 1.0])
        mult = TREND_WEIGHT_BASE + TREND_WEIGHT_SPAN * trend
        assert mult.min() == pytest.approx(TREND_WEIGHT_BASE)
        assert mult.max() == pytest.approx(TREND_WEIGHT_BASE + TREND_WEIGHT_SPAN)

    def test_none_trend_strength_is_neutral(self):
        """При train_trend_strength=None веса от него не зависят вообще."""
        y = self._y()
        a = build_sample_weights(y, train_trend_strength=None)
        b = build_sample_weights(y, train_trend_strength=np.ones(len(y)))
        # np.ones даёт постоянный множитель 1.2, а нормировка на среднее
        # делает результат идентичным «без множителя».
        np.testing.assert_allclose(a, b, rtol=1e-12)

    def test_weights_normalised_to_mean_one(self):
        y = self._y()
        w = build_sample_weights(y, train_trend_strength=np.linspace(0, 1, len(y)))
        assert float(np.mean(w)) == pytest.approx(1.0)

    def test_trend_strength_from_target_flows_into_weights(self):
        """Сквозной путь: колонка из разметки годится как вход весов."""
        out = build_path_aware_target(_trending_ohlc(), HORIZON)
        y = out["target"].astype(int)
        trend = out[TARGET_TREND_COL].astype(float).to_numpy()

        w = build_sample_weights(y, train_trend_strength=trend)
        assert len(w) == len(y)
        assert np.std(w) > 0.0
