"""
B3 (16.06.2026) — on-chain valuation features: SSR + NVT / NVT-Signal.

Тесты для `crypto_analysis.ml_models.onchain_valuation_features`:

* no-op: empty / нет source-колонок (SSR и NVT независимо)
* SSR: значение = BTC mcap / stablecoin supply; z-score варьируется
* NVT: значение = mcap / transfer value; no-op если transfer пуст (Pro-gated)
* LOOK-AHEAD: ssr_zscore бара i стабилен при добавлении будущего
* chunk-aware: warm-up NaN z-score в начале нового chunk
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from crypto_analysis.ml_models.onchain_valuation_features import (
    DEFAULT_ZWINDOW,
    add_onchain_valuation_features,
)

UTC = "UTC"


def _df(n, *, mcap_total=2e12, dom=50.0, stable=1.5e11, stable_noise=0.0,
        cm_mcap=None, tfr=None, series="BTC/USDT", chunk_id=None, seed=0):
    rng = np.random.default_rng(seed)
    data = {
        "series": [series] * n,
        "date": pd.date_range("2024-01-01", periods=n, freq="h", tz=UTC),
        "close_price": np.full(n, 100.0),
        "cross_total_crypto_mcap": np.full(n, mcap_total),
        "cross_btc_dominance": np.full(n, dom),
        "onchain_stablecoin_mcap_total_usd": (
            np.full(n, stable) + stable_noise * rng.standard_normal(n)
        ),
    }
    if cm_mcap is not None:
        data["onchain_CapMrktCurUSD"] = np.full(n, cm_mcap)
    if tfr is not None:
        data["onchain_TxTfrValAdjUSD"] = tfr
    df = pd.DataFrame(data)
    if chunk_id is not None:
        df["chunk_id"] = chunk_id
    return df


class TestNoop:
    def test_empty(self):
        assert add_onchain_valuation_features(pd.DataFrame()).empty

    def test_no_source_cols(self):
        df = pd.DataFrame({"series": ["BTC/USDT"] * 3, "close_price": [1, 2, 3]})
        out = add_onchain_valuation_features(df)
        assert "ssr" not in out.columns and "nvt" not in out.columns


class TestSSR:
    def test_ssr_value(self):
        out = add_onchain_valuation_features(
            _df(200, mcap_total=2e12, dom=50.0, stable=1.5e11))
        # BTC mcap = 2e12 * 50/100 = 1e12; SSR = 1e12 / 1.5e11.
        expected = 1e12 / 1.5e11
        assert np.allclose(out["ssr"].dropna(), expected, rtol=1e-9)

    def test_ssr_zscore_varies_and_present(self):
        out = add_onchain_valuation_features(
            _df(900, stable=1.5e11, stable_noise=5e9, seed=3))
        z = out["ssr_zscore"].dropna()
        assert len(z) > 0 and z.abs().max() > 0.0
        assert "ssr_change_7d" in out.columns


class TestNVT:
    def test_nvt_value(self):
        tfr = np.full(200, 5e9)
        out = add_onchain_valuation_features(
            _df(200, cm_mcap=1e12, tfr=tfr))
        assert np.allclose(out["nvt"].dropna(), 1e12 / 5e9, rtol=1e-9)
        assert "nvt_signal" in out.columns

    def test_nvt_noop_when_transfer_empty(self):
        # Колонка присутствует, но вся NaN (free-tier без Pro-метрики).
        tfr = np.full(200, np.nan)
        out = add_onchain_valuation_features(
            _df(200, cm_mcap=1e12, tfr=tfr))
        # nvt не должен создаваться (или быть полностью NaN).
        assert "nvt" not in out.columns or out["nvt"].notna().sum() == 0


class TestLookAhead:
    def test_ssr_zscore_stable_when_future_appended(self):
        df = _df(700, stable=1.5e11, stable_noise=4e9, seed=5)
        full = add_onchain_valuation_features(df)
        cut = 500
        partial = add_onchain_valuation_features(df.iloc[: cut + 1].copy())
        assert np.isclose(
            full["ssr_zscore"].iloc[cut], partial["ssr_zscore"].iloc[cut],
            atol=1e-7, equal_nan=True,
        )


class TestChunkAware:
    def test_zscore_warmup_per_chunk(self):
        n = 300
        a = _df(n, stable_noise=4e9, seed=1, chunk_id=0)
        b = _df(n, stable_noise=4e9, seed=2, chunk_id=1)
        df = pd.concat([a, b], ignore_index=True)
        out = add_onchain_valuation_features(df)
        min_periods = max(24, int(DEFAULT_ZWINDOW / 6.0))
        head = out["ssr_zscore"].iloc[n: n + min_periods - 1]
        assert head.isna().all()
