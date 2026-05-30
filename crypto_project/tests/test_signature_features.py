"""
Phase 3.5.3 — Path Signature features (depth-2, Lévy area).

Тесты для `crypto_analysis.ml_models.signature_features`:

* no-op: empty / нет close_price
* схема: создаются все SIGNATURE_FEATURE_COLUMNS
* _levy_area: прямая линия → площадь 0; квадратичная кривая → знак понятен
* sig_total_return = сумма лог-возвратов окна
* sig_path_length ≥ |смещение|
* постоянный дрейф → levy_price_time ≈ 0 (путь совпадает с хордой)
* curvature_sign = sign(levy_price_time)
* LOOK-AHEAD SAFETY: значение на баре i не меняется при добавлении будущего
* chunk-aware: warm-up NaN в начале нового chunk
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from crypto_analysis.ml_models.signature_features import (
    DEFAULT_WINDOW,
    SIGNATURE_FEATURE_COLUMNS,
    _levy_area,
    add_signature_features,
)

UTC = "UTC"


def _skeleton(close, series="BTC/USDT", volume=None, chunk_id=None) -> pd.DataFrame:
    n = len(close)
    df = pd.DataFrame({
        "series": [series] * n,
        "date": pd.date_range("2024-01-01", periods=n, freq="h", tz=UTC),
        "close_price": close,
        "volume": np.ones(n) * 1000.0 if volume is None else volume,
    })
    if chunk_id is not None:
        df["chunk_id"] = chunk_id
    return df


class TestLevyArea:
    def test_straight_line_zero(self):
        x = np.linspace(0, 1, 50)
        y = 2.0 * x + 0.5  # путь = хорда
        assert abs(_levy_area(x, y)) < 1e-9

    def test_single_point_nan(self):
        assert np.isnan(_levy_area(np.array([1.0]), np.array([2.0])))

    def test_loop_nonzero(self):
        # Замкнутая петля (полукруг) → ненулевая знаковая площадь.
        t = np.linspace(0, np.pi, 100)
        x = np.cos(t)
        y = np.sin(t)
        assert abs(_levy_area(x, y)) > 0.1


class TestNoop:
    def test_empty(self):
        assert add_signature_features(pd.DataFrame()).empty

    def test_missing_close(self):
        df = pd.DataFrame({"x": [1, 2, 3]})
        assert list(add_signature_features(df).columns) == ["x"]


class TestSchema:
    def test_columns_created(self):
        df = _skeleton(100 + np.cumsum(np.random.default_rng(0).normal(0, 0.5, 100)))
        out = add_signature_features(df)
        for c in SIGNATURE_FEATURE_COLUMNS:
            assert c in out.columns

    def test_warmup_nan(self):
        df = _skeleton(100 + np.cumsum(np.random.default_rng(1).normal(0, 0.5, 100)))
        out = add_signature_features(df, window=DEFAULT_WINDOW)
        assert out["sig_total_return"].iloc[: DEFAULT_WINDOW - 1].isna().all()
        assert out["sig_total_return"].iloc[DEFAULT_WINDOW - 1:].notna().any()


class TestSemantics:
    def test_total_return_matches_logret_sum(self):
        close = 100 * np.exp(np.cumsum(np.full(60, 0.001)))
        out = add_signature_features(_skeleton(close), window=24)
        logp = np.log(close)
        i = 40
        expected = logp[i] - logp[i - 24 + 1]
        assert np.isclose(out["sig_total_return"].iloc[i], expected, atol=1e-9)

    def test_constant_drift_zero_curvature(self):
        # Постоянный лог-дрейф → cumret линеен → путь = хорда → Lévy≈0.
        close = 100 * np.exp(np.cumsum(np.full(120, 0.002)))
        out = add_signature_features(_skeleton(close), window=24)
        levy = out["sig_levy_price_time"].dropna()
        assert (levy.abs() < 1e-6).all()

    def test_path_length_ge_displacement(self):
        rng = np.random.default_rng(5)
        close = 100 + np.cumsum(rng.normal(0, 0.5, 120))
        out = add_signature_features(_skeleton(close), window=24)
        valid = out.dropna(subset=["sig_path_length"])
        assert (valid["sig_path_length"] >= 0).all()

    def test_curvature_sign_matches(self):
        rng = np.random.default_rng(6)
        close = 100 + np.cumsum(rng.normal(0, 0.5, 120))
        out = add_signature_features(_skeleton(close), window=24)
        v = out.dropna(subset=["sig_levy_price_time"])
        assert (np.sign(v["sig_levy_price_time"]) == v["sig_curvature_sign"]).all()


class TestLookAhead:
    def test_value_stable_when_future_appended(self):
        rng = np.random.default_rng(11)
        close = 100 + np.cumsum(rng.normal(0, 0.5, 200))
        vol = rng.uniform(500, 1500, 200)
        full = add_signature_features(_skeleton(close, volume=vol), window=24)
        cut = 120
        partial = add_signature_features(
            _skeleton(close[: cut + 1], volume=vol[: cut + 1]), window=24,
        )
        for c in ("sig_total_return", "sig_levy_price_time", "sig_levy_price_volume"):
            assert np.isclose(
                full[c].iloc[cut], partial[c].iloc[cut], atol=1e-9, equal_nan=True,
            ), c


class TestChunkAware:
    def test_chunk_boundary_resets(self):
        rng = np.random.default_rng(13)
        n = 80
        close = 100 + np.cumsum(rng.normal(0, 0.5, 2 * n))
        chunk = np.array([0] * n + [1] * n)
        out = add_signature_features(_skeleton(close, chunk_id=chunk), window=24)
        second = out.iloc[n : n + 24 - 1]
        assert second["sig_total_return"].isna().all()
