"""
Детектор рыночного режима: `trading.regime_detector`.

Правки, которые здесь зафиксированы:

* `detect_regimes` векторизована через `np.select`. Построчный цикл по
  `.iloc` (и скалярная `compute_regime_for_row`, которую никто не вызывал)
  удалены, а правила перенесены в докстрингу. Тест проверяет, что векторная
  реализация действительно следует этим правилам — включая приоритет
  `volatile` над трендом.
* Добавлена `normalize_regime_key`: ключи режимов приходят из разных
  источников и ищутся в словарях правил; нормализация обязана быть одной
  и той же при записи и при поиске.
* `detect_regime_change` на короткой истории отдаёт «transition» без
  падения — и больше не пересчитывает ряд режимов дважды.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from crypto_analysis.trading.regime_detector import (
    ATR_VOLATILE_MULTIPLIER,
    REGIME_WINDOW,
    REGIMES,
    detect_regime_change,
    detect_regimes,
    normalize_regime_key,
)
from crypto_analysis.trading.strategy_config import ADX_TREND_THRESHOLD


def _ohlc(close: np.ndarray, spread: float = 0.004) -> pd.DataFrame:
    close = np.asarray(close, dtype=float)
    return pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=len(close), freq="h", tz="UTC"),
            "close_price": close,
            "high_price": close * (1 + spread),
            "low_price": close * (1 - spread),
            "open_price": np.concatenate([[close[0]], close[:-1]]),
            "volume": np.full(len(close), 1000.0),
        }
    )


class TestNormalizeRegimeKey:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            (" Trending_Up ", "trending_up"),
            ("TRENDING_UP", "trending_up"),
            ("trending_up", "trending_up"),
            ("Ranging", "ranging"),
            (None, ""),
            ("", ""),
            ("   ", ""),
        ],
    )
    def test_canonical_form(self, raw, expected):
        assert normalize_regime_key(raw) == expected

    def test_is_idempotent(self):
        once = normalize_regime_key(" Trending_Up ")
        assert normalize_regime_key(once) == once


class TestDetectRegimes:
    def test_returns_only_known_labels(self):
        rng = np.random.default_rng(0)
        close = 100.0 + np.cumsum(rng.normal(0.0, 0.5, 1200))
        out = detect_regimes(_ohlc(np.maximum(close, 1.0)))
        assert set(out.unique()) <= set(REGIMES)
        assert len(out) == 1200

    def test_strong_uptrend_is_trending_up(self):
        n = 1500
        rng = np.random.default_rng(1)
        close = 100.0 + np.cumsum(0.3 + rng.normal(0.0, 0.05, n))
        df = _ohlc(close, spread=0.001)
        out = detect_regimes(df)

        tail = out.tail(200)
        assert (tail == "trending_up").mean() > 0.7, (
            f"устойчивый рост не распознан как trending_up: {tail.value_counts().to_dict()}"
        )

    def test_strong_downtrend_is_trending_down(self):
        n = 1500
        rng = np.random.default_rng(2)
        close = 500.0 - np.cumsum(0.2 + rng.normal(0.0, 0.03, n))
        df = _ohlc(np.maximum(close, 1.0), spread=0.001)
        out = detect_regimes(df)
        tail = out.tail(200)
        assert (tail == "trending_down").mean() > 0.7

    def test_volatility_wins_over_trend(self):
        """ATR-всплеск обязан перебивать трендовую метку — правило №1."""
        n = 1500
        rng = np.random.default_rng(3)
        close = 100.0 + np.cumsum(0.3 + rng.normal(0.0, 0.05, n))
        df = _ohlc(close, spread=0.001)

        without_spike = detect_regimes(df)
        assert without_spike.iloc[-1] == "trending_up"

        # Расширяем бар настолько, чтобы ATR ушёл выше множителя
        spiked = df.copy()
        idx = spiked.index[-1]
        spiked.loc[idx, "high_price"] = spiked.loc[idx, "close_price"] * 2.0
        spiked.loc[idx, "low_price"] = spiked.loc[idx, "close_price"] * 0.5

        with_spike = detect_regimes(spiked)
        assert with_spike.iloc[-1] == "volatile", (
            "приоритет правил нарушен: volatile должен проверяться ПЕРВЫМ"
        )
        assert pytest.approx(2.0) == ATR_VOLATILE_MULTIPLIER

    def test_trend_threshold_comes_from_config(self):
        """Порог ADX берётся из strategy_config, а не из локальной копии."""
        import crypto_analysis.trading.regime_detector as rd

        assert not hasattr(rd, "ADX_TREND")  # старого локального имени нет
        assert ADX_TREND_THRESHOLD == 25

    def test_scalar_row_helper_is_gone(self):
        import crypto_analysis.trading.regime_detector as rd

        assert not hasattr(rd, "compute_regime_for_row"), (
            "скалярный помощник никогда не вызывался — он не должен вернуться"
        )

    def test_index_is_preserved(self):
        rng = np.random.default_rng(5)
        df = _ohlc(100.0 + np.cumsum(rng.normal(0.0, 0.4, 300)))
        df.index = pd.RangeIndex(start=500, stop=800)
        out = detect_regimes(df)
        assert out.index.equals(df.index)


class TestDetectRegimeChange:
    def test_short_history_returns_transition(self):
        rng = np.random.default_rng(6)
        n = REGIME_WINDOW + 50  # заведомо меньше REGIME_WINDOW + 100
        df = _ohlc(100.0 + np.cumsum(rng.normal(0.0, 0.4, n)))

        res = detect_regime_change(df)
        assert res["current_regime"] == "transition"
        assert res["regime_changed"] is False
        assert res["confidence"] == 0.0
        assert res["details"]["error"]

    def test_long_history_returns_full_payload(self):
        rng = np.random.default_rng(7)
        df = _ohlc(100.0 + np.cumsum(rng.normal(0.0, 0.4, 1200)))

        res = detect_regime_change(df, previous_regime="ranging")
        assert res["current_regime"] in REGIMES
        # previous_regime — ДЕТЕКТИРОВАННЫЙ по предыдущему полуокну; переданное
        # значение используется только как фолбэк, если полуокна не хватило.
        assert res["previous_regime"] in REGIMES
        assert bool(res["regime_changed"]) in (True, False)
        assert 0.0 <= res["confidence"] <= 1.0
        assert set(res["signals"]) == {"window_based", "cusum", "volatility"}

    def test_regimes_are_computed_once(self, monkeypatch):
        """Раньше внутри вызывался ещё и get_current_regime — второй проход
        по той же истории в живом цикле мониторинга."""
        import crypto_analysis.trading.regime_detector as rd

        calls = {"n": 0}
        original = rd.detect_regimes

        def counting(df):
            calls["n"] += 1
            return original(df)

        monkeypatch.setattr(rd, "detect_regimes", counting)

        rng = np.random.default_rng(8)
        df = _ohlc(100.0 + np.cumsum(rng.normal(0.0, 0.4, 1200)))
        rd.detect_regime_change(df)

        assert calls["n"] == 1, f"detect_regimes вызван {calls['n']} раз(а) вместо одного"
