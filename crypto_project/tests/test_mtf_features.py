"""
Real Multi-Timeframe features.

Тесты для `crypto_analysis.ml_models.mtf_features`:

* backward-compat: нет OHLC / нет date / empty → no-op
* настоящая OHLC-агрегация при ресемпле (open=first/high=max/low=min/close=last/vol=sum)
* все mtf_*-колонки создаются; диапазоны RSI/ADX ∈ [0, 100]
* trend_direction ∈ {-1, 0, +1}; up-тренд → +1, down-тренд → -1
* look-ahead: htf-фича появляется только ПОСЛЕ закрытия higher-TF бара
* chunk-aware: ресемпл не склеивается через границу chunk_id
* multi-series обрабатываются независимо
* mtf_consensus_long/short ∈ 0..3, mtf_alignment ∈ {0, 1}
* mtf_confidence_modifier: штрафы/буст и нейтральные случаи
* интеграция через FeatureEngineer.create_real_mtf_features
"""

from __future__ import annotations

from datetime import UTC

import numpy as np
import pandas as pd
import pytest

from crypto_analysis.ml_models.feature_engineering import FeatureEngineer
from crypto_analysis.ml_models.mtf_features import (
    MTF_FEATURE_COLUMNS,
    _resample_ohlcv,
    add_mtf_features,
    mtf_confidence_modifier,
)

UTC = UTC


def _make_1h(
    n_hours: int, start: str = "2024-01-01", series: str = "BTC/USDT", closes=None
) -> pd.DataFrame:
    dates = pd.date_range(start, periods=n_hours, freq="h", tz=UTC)
    if closes is None:
        closes = np.linspace(100.0, 200.0, n_hours)
    closes = np.asarray(closes, dtype=float)
    return pd.DataFrame(
        {
            "series": [series] * n_hours,
            "date": dates,
            "open_price": np.concatenate([[closes[0]], closes[:-1]]),
            "high_price": closes * 1.002,
            "low_price": closes * 0.998,
            "close_price": closes,
            "volume": np.ones(n_hours) * 1000.0,
        }
    )


class TestNoop:
    def test_missing_ohlc_is_noop(self):
        df = pd.DataFrame(
            {
                "date": pd.date_range("2024-01-01", periods=10, freq="h", tz=UTC),
                "close_price": np.arange(10.0),
            }
        )
        out = add_mtf_features(df)
        assert not any(c in out.columns for c in MTF_FEATURE_COLUMNS)

    def test_missing_date_is_noop(self):
        df = _make_1h(50).drop(columns=["date"])
        out = add_mtf_features(df)
        assert not any(c in out.columns for c in MTF_FEATURE_COLUMNS)

    def test_empty_df(self):
        df = _make_1h(10).iloc[0:0]
        out = add_mtf_features(df)
        assert len(out) == 0


class TestResample:
    def test_true_ohlc_aggregation(self):
        df = _make_1h(8)
        df["high_price"] = [1, 5, 3, 2, 10, 6, 7, 8]
        df["low_price"] = [0.9, 0.5, 0.7, 0.6, 2.0, 1.5, 1.8, 1.0]
        df["open_price"] = [10, 11, 12, 13, 20, 21, 22, 23]
        df["close_price"] = [100, 101, 102, 103, 200, 201, 202, 203]
        df["volume"] = [1, 2, 3, 4, 5, 6, 7, 8]
        g = df.set_index("date")[["open_price", "high_price", "low_price", "close_price", "volume"]]
        bars = _resample_ohlcv(g, "4h")
        assert len(bars) == 2
        first = bars.iloc[0]
        assert first["open_price"] == 10
        assert first["high_price"] == 5
        assert first["low_price"] == 0.5
        assert first["close_price"] == 103
        assert first["volume"] == 1 + 2 + 3 + 4


class TestColumnsAndRanges:
    def test_all_columns_created(self):
        out = add_mtf_features(_make_1h(24 * 30))
        for c in MTF_FEATURE_COLUMNS:
            assert c in out.columns

    def test_rsi_in_range(self):
        # зигзаг, чтобы RSI не вырождался в константу 100/0
        n = 24 * 40
        base = np.linspace(100, 200, n)
        closes = base + np.tile([0.0, 5.0, -3.0, 2.0], n // 4 + 1)[:n]
        out = add_mtf_features(_make_1h(n, closes=closes))
        rsi = out["mtf_4h_rsi"].dropna()
        assert len(rsi) > 0
        assert ((rsi >= 0) & (rsi <= 100)).all()

    def test_adx_in_range(self):
        out = add_mtf_features(_make_1h(24 * 40))
        adx = out["mtf_4h_adx"].dropna()
        assert ((adx >= 0) & (adx <= 100)).all()

    def test_trend_direction_domain(self):
        out = add_mtf_features(_make_1h(24 * 30))
        vals = set(out["mtf_4h_trend_direction"].dropna().unique())
        assert vals.issubset({-1.0, 0.0, 1.0})

    def test_consensus_domain(self):
        out = add_mtf_features(_make_1h(24 * 30))
        assert out["mtf_consensus_long"].between(0, 3).all()
        assert out["mtf_consensus_short"].between(0, 3).all()
        assert set(out["mtf_alignment"].unique()).issubset({0, 1})


class TestTrendSign:
    def test_uptrend_positive(self):
        out = add_mtf_features(_make_1h(24 * 30, closes=np.linspace(100, 400, 24 * 30)))
        assert out["mtf_4h_trend_direction"].dropna().iloc[-1] == 1.0
        assert out["mtf_1d_trend_direction"].dropna().iloc[-1] == 1.0

    def test_downtrend_negative(self):
        out = add_mtf_features(_make_1h(24 * 30, closes=np.linspace(400, 100, 24 * 30)))
        assert out["mtf_4h_trend_direction"].dropna().iloc[-1] == -1.0
        assert out["mtf_1d_trend_direction"].dropna().iloc[-1] == -1.0

    def test_strong_uptrend_consensus_long(self):
        out = add_mtf_features(_make_1h(24 * 30, closes=np.linspace(100, 400, 24 * 30)))
        assert out["mtf_consensus_long"].iloc[-1] == 3
        assert out["mtf_alignment"].iloc[-1] == 1


class TestLookAhead:
    def test_no_value_before_first_htf_close(self):
        out = add_mtf_features(_make_1h(48))
        # первый 4h-бар [00:00, 04:00) закрывается в 04:00 → строки 0..3 NaN
        assert out["mtf_4h_trend_direction"].iloc[:4].isna().all()
        assert pd.notna(out["mtf_4h_trend_direction"].iloc[4])

    def test_daily_value_only_after_close(self):
        out = add_mtf_features(_make_1h(72))
        # первый 1d-бар закрывается через 24h → строки 0..23 NaN
        assert out["mtf_1d_trend_direction"].iloc[:24].isna().all()
        assert pd.notna(out["mtf_1d_trend_direction"].iloc[24])


class TestChunkAware:
    def test_resample_resets_across_chunk(self):
        chunk0 = _make_1h(24 * 20, start="2024-01-01")
        chunk0["chunk_id"] = 0
        chunk1 = _make_1h(24 * 20, start="2024-06-01")
        chunk1["chunk_id"] = 1
        df = pd.concat([chunk0, chunk1], ignore_index=True)
        out = add_mtf_features(df)
        first_chunk1 = out.iloc[len(chunk0)]
        # начало нового chunk → нет завершённого 4h-бара внутри chunk → NaN
        assert pd.isna(first_chunk1["mtf_4h_trend_direction"])


class TestMultiSeries:
    def test_series_independent(self):
        up = _make_1h(24 * 20, series="BTC/USDT", closes=np.linspace(100, 400, 24 * 20))
        down = _make_1h(24 * 20, series="ETH/USDT", closes=np.linspace(400, 100, 24 * 20))
        df = pd.concat([up, down], ignore_index=True)
        out = add_mtf_features(df)
        btc = out[out["series"] == "BTC/USDT"]["mtf_4h_trend_direction"].dropna().iloc[-1]
        eth = out[out["series"] == "ETH/USDT"]["mtf_4h_trend_direction"].dropna().iloc[-1]
        assert btc == 1.0
        assert eth == -1.0


class TestConfidenceModifier:
    def test_non_directional_signal(self):
        assert mtf_confidence_modifier("NEUTRAL") == 1.0
        assert mtf_confidence_modifier("") == 1.0

    def test_long_aligned_no_change(self):
        assert (
            mtf_confidence_modifier("LONG", mtf_4h_trend_direction=1, mtf_1d_trend_direction=1)
            == 1.0
        )

    def test_long_against_4h_penalty(self):
        assert mtf_confidence_modifier("LONG", mtf_4h_trend_direction=-1) == pytest.approx(0.80)

    def test_long_against_1d_penalty(self):
        assert mtf_confidence_modifier("LONG", mtf_1d_trend_direction=-1) == pytest.approx(0.70)

    def test_long_against_both_compounded(self):
        assert mtf_confidence_modifier(
            "LONG", mtf_4h_trend_direction=-1, mtf_1d_trend_direction=-1
        ) == pytest.approx(0.56)

    def test_long_full_consensus_boost(self):
        assert mtf_confidence_modifier(
            "LONG", mtf_4h_trend_direction=1, mtf_1d_trend_direction=1, consensus_long=3
        ) == pytest.approx(1.15)

    def test_short_against_4h_penalty(self):
        assert mtf_confidence_modifier("SHORT", mtf_4h_trend_direction=1) == pytest.approx(0.80)

    def test_short_full_consensus_boost(self):
        assert mtf_confidence_modifier(
            "SHORT", mtf_4h_trend_direction=-1, mtf_1d_trend_direction=-1, consensus_short=3
        ) == pytest.approx(1.15)

    def test_neutral_directions_no_change(self):
        assert (
            mtf_confidence_modifier("LONG", mtf_4h_trend_direction=0, mtf_1d_trend_direction=0)
            == 1.0
        )


class TestFeatureEngineerIntegration:
    def test_method_delegates(self):
        fe = FeatureEngineer()
        out = fe.create_real_mtf_features(_make_1h(24 * 30))
        for c in MTF_FEATURE_COLUMNS:
            assert c in out.columns
        assert out["mtf_4h_rsi"].notna().any()
