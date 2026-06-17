"""
Phase 3.5.6 — complexity / long-memory features (Hurst R/S, Higuchi FD,
permutation entropy).

Тесты для `crypto_analysis.ml_models.complexity_features`:

* no-op: empty / нет close_price
* схема: создаются все COMPLEXITY_FEATURE_COLUMNS
* Hurst: персистентный (AR1 φ>0) ряд → H выше, чем анти-персистентный (φ<0)
* permutation entropy: монотонный ряд → ~0, шум → высоко
* Higuchi FD: шумный ряд → FD выше гладкого
* hurst_regime: знак относительно порогов
* LOOK-AHEAD: значение бара i стабильно при добавлении будущих баров
* chunk-aware: warm-up NaN в начале нового chunk
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from crypto_analysis.ml_models.complexity_features import (
    COMPLEXITY_FEATURE_COLUMNS,
    DEFAULT_WINDOW,
    add_complexity_features,
)

UTC = "UTC"


def _ar1_returns(n, phi, sigma=0.01, seed=0):
    rng = np.random.default_rng(seed)
    r = np.zeros(n)
    for t in range(1, n):
        r[t] = phi * r[t - 1] + rng.normal(0, sigma)
    return r


def _price(returns, base=100.0):
    return base * np.exp(np.cumsum(returns))


def _df(close, series="BTC/USDT", chunk_id=None):
    n = len(close)
    df = pd.DataFrame({
        "series": [series] * n,
        "date": pd.date_range("2024-01-01", periods=n, freq="h", tz=UTC),
        "close_price": np.clip(close, 1e-6, None),
    })
    if chunk_id is not None:
        df["chunk_id"] = chunk_id
    return df


class TestNoop:
    def test_empty(self):
        assert add_complexity_features(pd.DataFrame()).empty

    def test_missing_close(self):
        df = pd.DataFrame({"x": [1, 2, 3]})
        assert list(add_complexity_features(df).columns) == ["x"]


class TestSchema:
    def test_columns_created(self):
        out = add_complexity_features(_df(_price(_ar1_returns(300, 0.0))),
                                      window=96)
        for c in COMPLEXITY_FEATURE_COLUMNS:
            assert c in out.columns


class TestHurst:
    def test_persistent_higher_than_antipersistent(self):
        persist = _df(_price(_ar1_returns(600, 0.6, seed=1)))
        antipersist = _df(_price(_ar1_returns(600, -0.6, seed=2)))
        hp = add_complexity_features(persist, window=96)["hurst_rs"].dropna()
        ha = add_complexity_features(antipersist, window=96)["hurst_rs"].dropna()
        assert hp.median() > ha.median()

    def test_regime_sign(self):
        persist = add_complexity_features(
            _df(_price(_ar1_returns(600, 0.7, seed=3))), window=96)
        v = persist.dropna(subset=["hurst_rs", "hurst_regime"])
        # regime согласован с порогами Hurst.
        hi = v[v["hurst_rs"] >= 0.55]
        lo = v[v["hurst_rs"] <= 0.45]
        assert (hi["hurst_regime"] == 1.0).all()
        assert (lo["hurst_regime"] == -1.0).all()


class TestPermEntropy:
    def test_monotonic_low_entropy(self):
        # Permutation entropy считается по ПОСЛЕДОВАТЕЛЬНОСТИ ДОХОДНОСТЕЙ.
        # Строго монотонные доходности → один порядковый паттерн (0,1,2) →
        # энтропия ~0. (Случайные положительные доходности дали бы высокую
        # энтропию — это корректно, предсказуемость про порядок, не про знак.)
        ramp = np.linspace(0.0005, 0.01, 400)
        mono = add_complexity_features(_df(_price(ramp)), window=96)
        noisy = add_complexity_features(
            _df(_price(_ar1_returns(400, 0.0, seed=6))), window=96)
        assert mono["perm_entropy"].dropna().median() < 0.2
        assert (
            noisy["perm_entropy"].dropna().median()
            > mono["perm_entropy"].dropna().median()
        )


class TestHiguchi:
    def test_noisy_higher_fd_than_smooth(self):
        smooth = add_complexity_features(
            _df(_price(_ar1_returns(400, 0.0, sigma=0.0005, seed=7) + 0.003)),
            window=96)
        noisy = add_complexity_features(
            _df(_price(_ar1_returns(400, 0.0, sigma=0.03, seed=8))), window=96)
        assert (
            noisy["higuchi_fd"].dropna().median()
            > smooth["higuchi_fd"].dropna().median()
        )


class TestLookAhead:
    def test_value_stable_when_future_appended(self):
        close = _price(_ar1_returns(400, 0.3, seed=9))
        full = add_complexity_features(_df(close), window=DEFAULT_WINDOW)
        cut = 300
        partial = add_complexity_features(_df(close[: cut + 1]),
                                          window=DEFAULT_WINDOW)
        for c in ("hurst_rs", "higuchi_fd", "perm_entropy"):
            assert np.isclose(
                full[c].iloc[cut], partial[c].iloc[cut],
                atol=1e-9, equal_nan=True,
            ), c


class TestChunkAware:
    def test_chunk_boundary_warmup_nan(self):
        n = 200
        a = _df(_price(_ar1_returns(n, 0.2, seed=1)), chunk_id=0)
        b = _df(_price(_ar1_returns(n, 0.2, seed=2)), chunk_id=1)
        df = pd.concat([a, b], ignore_index=True)
        out = add_complexity_features(df, window=DEFAULT_WINDOW)
        # начало второго chunk: пока не накопилось окно → NaN.
        head = out["hurst_rs"].iloc[n: n + DEFAULT_WINDOW - 1]
        assert head.isna().all()
