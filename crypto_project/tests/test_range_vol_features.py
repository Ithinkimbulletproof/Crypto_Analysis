"""
range-based volatility features (Garman-Klass / Rogers-Satchell /
Parkinson).

Тесты для `crypto_analysis.ml_models.range_vol_features`:

* no-op: empty / отсутствует часть O/H/L/C
* схема: создаются все RANGE_VOL_FEATURE_COLUMNS
* constant bar (O=H=L=C) → нулевая волатильность
* монотонность: шире диапазон → выше rv_parkinson
* Parkinson точность: при постоянном H/L rv_parkinson = |ln(H/L)|/(2√ln2)
* LOOK-AHEAD: значение бара i стабильно при добавлении будущих баров
* chunk-aware: warm-up NaN в начале нового chunk
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from crypto_analysis.ml_models.range_vol_features import (
    DEFAULT_WINDOW,
    RANGE_VOL_FEATURE_COLUMNS,
    add_range_vol_features,
)

UTC = "UTC"
_LN2 = float(np.log(2.0))


def _ohlc(
    n, *, base=100.0, hl_ratio=1.0, drift=0.0, noise=0.0, seed=0, series="BTC/USDT", chunk_id=None
):
    """Синтетические OHLC бары. hl_ratio = H/L (постоянный), close = base·(1+drift)^t."""
    rng = np.random.default_rng(seed)
    close = base * (1.0 + drift) ** np.arange(n) + noise * rng.standard_normal(n)
    close = np.clip(close, 1e-6, None)
    open_ = np.concatenate([[close[0]], close[:-1]])
    geom = np.sqrt(np.maximum(open_ * close, 1e-12))
    high = geom * np.sqrt(hl_ratio)
    low = geom / np.sqrt(hl_ratio)
    high = np.maximum.reduce([high, open_, close])
    low = np.minimum.reduce([low, open_, close])
    df = pd.DataFrame(
        {
            "series": [series] * n,
            "date": pd.date_range("2024-01-01", periods=n, freq="h", tz=UTC),
            "open_price": open_,
            "high_price": high,
            "low_price": low,
            "close_price": close,
            "volume": np.ones(n) * 1000.0,
        }
    )
    if chunk_id is not None:
        df["chunk_id"] = chunk_id
    return df


class TestNoop:
    def test_empty(self):
        assert add_range_vol_features(pd.DataFrame()).empty

    def test_missing_high(self):
        df = pd.DataFrame(
            {
                "open_price": [1.0, 2.0],
                "low_price": [1.0, 2.0],
                "close_price": [1.0, 2.0],
            }
        )
        out = add_range_vol_features(df)
        assert "rv_parkinson" not in out.columns


class TestSchema:
    def test_columns_created(self):
        out = add_range_vol_features(_ohlc(100, hl_ratio=1.01))
        for c in RANGE_VOL_FEATURE_COLUMNS:
            assert c in out.columns


class TestValues:
    def test_constant_bar_zero_vol(self):
        # O=H=L=C → нулевой диапазон и тело → нулевая range-vol.
        out = add_range_vol_features(_ohlc(100, hl_ratio=1.0))
        for c in ("rv_parkinson", "rv_garman_klass", "rv_rogers_satchell"):
            v = out[c].dropna()
            assert np.allclose(v, 0.0, atol=1e-9), c

    def test_wider_range_higher_parkinson(self):
        narrow = add_range_vol_features(_ohlc(200, hl_ratio=1.002))
        wide = add_range_vol_features(_ohlc(200, hl_ratio=1.02))
        assert wide["rv_parkinson"].dropna().median() > narrow["rv_parkinson"].dropna().median()

    def test_parkinson_exact_constant_ratio(self):
        # при постоянном H/L=r: σ²_P = ln(r)²/(4ln2) → rv = |ln r|/(2√ln2)
        r = 1.03
        out = add_range_vol_features(_ohlc(300, hl_ratio=r), window=50)
        expected = abs(np.log(r)) / (2.0 * np.sqrt(_LN2))
        got = out["rv_parkinson"].dropna()
        assert np.allclose(got, expected, atol=1e-6)


class TestLookAhead:
    def test_value_stable_when_future_appended(self):
        df = _ohlc(400, hl_ratio=1.01, drift=0.0005, noise=0.3, seed=7)
        full = add_range_vol_features(df, window=DEFAULT_WINDOW)
        cut = 250
        partial = add_range_vol_features(df.iloc[: cut + 1].copy(), window=DEFAULT_WINDOW)
        for c in ("rv_parkinson", "rv_garman_klass", "rv_vol_of_vol"):
            assert np.isclose(
                full[c].iloc[cut],
                partial[c].iloc[cut],
                atol=1e-9,
                equal_nan=True,
            ), c


class TestChunkAware:
    def test_chunk_boundary_warmup_nan(self):
        n = 200
        a = _ohlc(n, hl_ratio=1.01, seed=1, chunk_id=0)
        b = _ohlc(n, hl_ratio=1.01, seed=2, chunk_id=1)
        df = pd.concat([a, b], ignore_index=True)
        out = add_range_vol_features(df, window=DEFAULT_WINDOW)
        min_periods = max(2, int(DEFAULT_WINDOW / 3.0))
        # Начало второго chunk: первые (min_periods-1) баров не имеют окна.
        head = out["rv_parkinson"].iloc[n : n + min_periods - 1]
        assert head.isna().all()
