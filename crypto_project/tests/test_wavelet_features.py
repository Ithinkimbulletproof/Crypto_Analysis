"""
Phase 3.5.2 — Causal Wavelet Multi-Resolution features.

Тесты для `crypto_analysis.ml_models.wavelet_features.add_wavelet_features`:

* no-op: empty DF / нет close_price / нет pywt
* схема: создаются все WAVELET_FEATURE_COLUMNS
* energy-балансы: lf+hf+d2+d3 ≈ 1 (level=3 → ровно 4 полосы)
* энтропия в [0,1]
* warm-up: первые window-1 баров = NaN
* regime: гладкий тренд → высокая доля low-freq; шум → высокая доля high-freq
* LOOK-AHEAD SAFETY: значение на баре i не меняется при добавлении будущих баров
* chunk-aware: после границы chunk_id окно стартует заново (NaN в начале chunk)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from crypto_analysis.ml_models.wavelet_features import (
    DEFAULT_WINDOW,
    WAVELET_FEATURE_COLUMNS,
    add_wavelet_features,
)

pytest.importorskip("pywt")

UTC = "UTC"


def _skeleton(close: np.ndarray, series: str = "BTC/USDT", chunk_id=None) -> pd.DataFrame:
    n = len(close)
    df = pd.DataFrame({
        "series": [series] * n,
        "date": pd.date_range("2024-01-01", periods=n, freq="h", tz=UTC),
        "close_price": close,
        "volume": np.ones(n) * 1000.0,
    })
    if chunk_id is not None:
        df["chunk_id"] = chunk_id
    return df


class TestNoop:
    def test_empty(self):
        out = add_wavelet_features(pd.DataFrame())
        assert out.empty

    def test_missing_close(self):
        df = pd.DataFrame({"x": [1, 2, 3]})
        out = add_wavelet_features(df)
        assert list(out.columns) == ["x"]

    def test_too_short_all_nan(self):
        df = _skeleton(np.linspace(100, 110, DEFAULT_WINDOW - 5))
        out = add_wavelet_features(df)
        for c in WAVELET_FEATURE_COLUMNS:
            assert c in out.columns
        assert out["wav_lf_ratio"].isna().all()


class TestSchema:
    def test_columns_created(self):
        df = _skeleton(100 + np.cumsum(np.random.default_rng(0).normal(0, 0.5, 300)))
        out = add_wavelet_features(df)
        for c in WAVELET_FEATURE_COLUMNS:
            assert c in out.columns

    def test_energy_ratios_sum_to_one(self):
        rng = np.random.default_rng(1)
        df = _skeleton(100 + np.cumsum(rng.normal(0, 0.5, 400)))
        out = add_wavelet_features(df, level=3)
        s = (
            out["wav_lf_ratio"] + out["wav_hf_ratio"]
            + out["wav_energy_d2_ratio"] + out["wav_energy_d3_ratio"]
        ).dropna()
        assert len(s) > 0
        assert np.allclose(s.to_numpy(), 1.0, atol=1e-6)

    def test_entropy_bounded(self):
        rng = np.random.default_rng(2)
        df = _skeleton(100 + np.cumsum(rng.normal(0, 0.5, 400)))
        out = add_wavelet_features(df)
        ent = out["wav_entropy"].dropna()
        assert (ent >= -1e-9).all() and (ent <= 1.0 + 1e-9).all()

    def test_warmup_nan(self):
        df = _skeleton(100 + np.cumsum(np.random.default_rng(3).normal(0, 0.5, 200)))
        out = add_wavelet_features(df, window=DEFAULT_WINDOW)
        assert out["wav_lf_ratio"].iloc[: DEFAULT_WINDOW - 1].isna().all()
        assert out["wav_lf_ratio"].iloc[DEFAULT_WINDOW - 1:].notna().any()


class TestRegime:
    def test_smooth_trend_high_lf(self):
        # Чистая экспонента без шума → энергия почти вся в тренде.
        close = 100 * np.exp(np.linspace(0, 0.3, 300))
        out = add_wavelet_features(_skeleton(close))
        assert out["wav_lf_ratio"].dropna().mean() > 0.9

    def test_noisy_higher_hf_than_trend(self):
        rng = np.random.default_rng(7)
        smooth = 100 * np.exp(np.linspace(0, 0.3, 400))
        noisy = smooth * (1 + rng.normal(0, 0.01, 400))
        hf_smooth = add_wavelet_features(_skeleton(smooth))["wav_hf_ratio"].dropna().mean()
        hf_noisy = add_wavelet_features(_skeleton(noisy))["wav_hf_ratio"].dropna().mean()
        assert hf_noisy > hf_smooth


class TestLookAhead:
    def test_value_stable_when_future_appended(self):
        rng = np.random.default_rng(11)
        close = 100 + np.cumsum(rng.normal(0, 0.5, 400))
        full = add_wavelet_features(_skeleton(close))
        # Срезаем будущее: значение на баре i должно совпадать (causal окно).
        cut = 250
        partial = add_wavelet_features(_skeleton(close[: cut + 1]))
        for c in ("wav_lf_ratio", "wav_hf_ratio", "wav_entropy", "wav_trend_dev"):
            a = full[c].iloc[cut]
            b = partial[c].iloc[cut]
            assert np.isclose(a, b, atol=1e-9, equal_nan=True), c


class TestChunkAware:
    def test_chunk_boundary_resets_window(self):
        rng = np.random.default_rng(13)
        n = 200
        close = 100 + np.cumsum(rng.normal(0, 0.5, 2 * n))
        chunk = np.array([0] * n + [1] * n)
        df = _skeleton(close, chunk_id=chunk)
        out = add_wavelet_features(df, window=DEFAULT_WINDOW)
        # Начало второго chunk должно снова уйти в warm-up NaN.
        second = out.iloc[n : n + DEFAULT_WINDOW - 1]
        assert second["wav_lf_ratio"].isna().all()
        assert out["wav_lf_ratio"].iloc[n + DEFAULT_WINDOW - 1:].notna().any()
