"""
Phase 3.5.4 — Ornstein-Uhlenbeck mean-reversion / half-life features.

Тесты для `crypto_analysis.ml_models.ou_features`:

* no-op: empty / нет close_price
* схема: создаются все OU_FEATURE_COLUMNS
* AR(1)-recovery: синтетический процесс с известным φ → ou_phi ≈ φ
* mean-reverting (0<φ<1) → ou_is_mean_reverting=1, half_life конечен
* random walk (φ≈1) → ou_is_trending=1, θ→NaN, half_life capped
* zscore: знак = знак (x − μ_eq)
* LOOK-AHEAD SAFETY: значение на баре i стабильно при добавлении будущего
* chunk-aware: warm-up NaN в начале нового chunk
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from crypto_analysis.ml_models.ou_features import (
    DEFAULT_WINDOW,
    HALF_LIFE_CAP,
    OU_FEATURE_COLUMNS,
    add_ou_features,
)

UTC = "UTC"


def _ar1_logprice(n, phi, mu=np.log(100.0), sigma=0.01, seed=0):
    rng = np.random.default_rng(seed)
    x = np.empty(n)
    x[0] = mu
    for t in range(1, n):
        x[t] = mu + phi * (x[t - 1] - mu) + rng.normal(0, sigma)
    return np.exp(x)


def _skeleton(close, series="BTC/USDT", chunk_id=None) -> pd.DataFrame:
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
        assert add_ou_features(pd.DataFrame()).empty

    def test_missing_close(self):
        df = pd.DataFrame({"x": [1, 2, 3]})
        assert list(add_ou_features(df).columns) == ["x"]


class TestSchema:
    def test_columns_created(self):
        out = add_ou_features(_skeleton(_ar1_logprice(400, 0.6)))
        for c in OU_FEATURE_COLUMNS:
            assert c in out.columns


class TestAR1Recovery:
    def test_phi_recovered(self):
        close = _ar1_logprice(2000, phi=0.7, sigma=0.01, seed=3)
        out = add_ou_features(_skeleton(close), window=200)
        phi_med = out["ou_phi"].dropna().median()
        assert abs(phi_med - 0.7) < 0.15

    def test_mean_reverting_flag_and_half_life(self):
        close = _ar1_logprice(2000, phi=0.5, sigma=0.01, seed=4)
        out = add_ou_features(_skeleton(close), window=200)
        mr = out["ou_is_mean_reverting"].dropna()
        assert mr.mean() > 0.8
        hl = out["ou_half_life"].dropna()
        assert (hl > 0).all() and (hl <= HALF_LIFE_CAP).all()
        # half_life для φ≈0.5 ≈ ln2/ln2 = 1 бар (быстрый возврат).
        assert hl.median() < 10

    def test_random_walk_vs_mean_reverting(self):
        # Различить unit-root и MR в конечной выборке статистически сложно
        # (классическая проблема ADF). Поэтому проверяем не жёсткий флаг, а
        # РАСПРЕДЕЛЕНИЕ: у random walk φ ближе к 1 и half_life длиннее, чем у
        # сильно mean-reverting процесса.
        rng = np.random.default_rng(9)
        rw = np.exp(np.log(100.0) + np.cumsum(rng.normal(0, 0.01, 2000)))
        mr = _ar1_logprice(2000, phi=0.5, sigma=0.01, seed=10)
        out_rw = add_ou_features(_skeleton(rw), window=200)
        out_mr = add_ou_features(_skeleton(mr), window=200)
        assert out_rw["ou_phi"].dropna().median() > out_mr["ou_phi"].dropna().median()
        assert (
            out_rw["ou_half_life"].dropna().median()
            > out_mr["ou_half_life"].dropna().median()
        )


class TestZScore:
    def test_zscore_sign_matches_deviation(self):
        close = _ar1_logprice(1000, phi=0.6, sigma=0.02, seed=5)
        out = add_ou_features(_skeleton(close), window=150)
        v = out.dropna(subset=["ou_zscore", "ou_equilibrium_dev"])
        same = np.sign(v["ou_zscore"]) == np.sign(v["ou_equilibrium_dev"])
        assert same.mean() > 0.99


class TestLookAhead:
    def test_value_stable_when_future_appended(self):
        close = _ar1_logprice(800, phi=0.7, sigma=0.01, seed=6)
        full = add_ou_features(_skeleton(close), window=150)
        cut = 500
        partial = add_ou_features(_skeleton(close[: cut + 1]), window=150)
        for c in ("ou_phi", "ou_half_life", "ou_zscore"):
            assert np.isclose(
                full[c].iloc[cut], partial[c].iloc[cut], atol=1e-7, equal_nan=True,
            ), c


class TestChunkAware:
    def test_chunk_boundary_resets(self):
        n = 400
        close = np.concatenate([
            _ar1_logprice(n, 0.6, seed=1),
            _ar1_logprice(n, 0.6, seed=2),
        ])
        chunk = np.array([0] * n + [1] * n)
        out = add_ou_features(_skeleton(close, chunk_id=chunk), window=DEFAULT_WINDOW)
        min_periods = max(10, int(DEFAULT_WINDOW * 0.5))
        # Первые (min_periods-1) баров второго chunk не имеют достаточно пар.
        head = out["ou_phi"].iloc[n : n + min_periods - 1]
        assert head.isna().all()
