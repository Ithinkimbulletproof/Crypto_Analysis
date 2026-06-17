"""
A4/C2 (16.06.2026) — Deribit options-implied features + aggregator pull.

* feature-модуль: no-op / schema / VRP / dvol z-score / change / look-ahead / chunk
* get_deribit_options_df (django_db): currency→series, floor к часу, last
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from crypto_analysis.ml_models.deribit_options_features import (
    DERIBIT_FEATURE_COLUMNS,
    add_deribit_options_features,
)

UTC = "UTC"


def _df(n, *, dvol=None, skew=None, pc=None, close=None,
        series="BTC/USDT", chunk_id=None):
    data = {
        "series": [series] * n,
        "date": pd.date_range("2024-01-01", periods=n, freq="h", tz=UTC),
    }
    if close is not None:
        data["close_price"] = close
    if dvol is not None:
        data["dvol"] = dvol
    if skew is not None:
        data["skew_25d"] = skew
    if pc is not None:
        data["put_call_oi_ratio"] = pc
    d = pd.DataFrame(data)
    if chunk_id is not None:
        d["chunk_id"] = chunk_id
    return d


class TestNoop:
    def test_empty(self):
        assert add_deribit_options_features(pd.DataFrame()).empty

    def test_no_implied_cols(self):
        df = pd.DataFrame({"close_price": [1.0, 2.0, 3.0]})
        out = add_deribit_options_features(df)
        assert "vrp" not in out.columns and "dvol_zscore" not in out.columns


class TestSchema:
    def test_columns(self):
        n = 200
        out = add_deribit_options_features(
            _df(n, dvol=np.full(n, 55.0), skew=np.full(n, 2.0),
                pc=np.full(n, 1.0), close=np.full(n, 100.0)),
            realized_window=50, zwindow=50)
        for c in DERIBIT_FEATURE_COLUMNS:
            assert c in out.columns


class TestVRP:
    def test_vrp_equals_dvol_when_realized_zero(self):
        # постоянная цена → realized vol = 0 → vrp = dvol.
        n = 200
        out = add_deribit_options_features(
            _df(n, dvol=np.full(n, 55.0), close=np.full(n, 100.0)),
            realized_window=50, zwindow=50)
        vrp = out["vrp"].dropna()
        assert np.allclose(vrp, 55.0, atol=1e-6)

    def test_vrp_lower_when_realized_high(self):
        # высокая realized vol → vrp ниже dvol.
        n = 300
        rng = np.random.default_rng(1)
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.05, n)))
        out = add_deribit_options_features(
            _df(n, dvol=np.full(n, 55.0), close=close),
            realized_window=50, zwindow=50)
        assert out["vrp"].dropna().median() < 55.0


class TestDVOL:
    def test_zscore_spike(self):
        n = 200
        dvol = np.concatenate([np.full(n - 1, 50.0), [120.0]])
        out = add_deribit_options_features(_df(n, dvol=dvol), zwindow=100)
        assert out["dvol_zscore"].iloc[-1] > 4

    def test_change_24h(self):
        n = 60
        dvol = np.arange(n, dtype=float)  # +1 каждый бар
        out = add_deribit_options_features(_df(n, dvol=dvol), zwindow=30)
        assert np.allclose(out["dvol_change_24h"].dropna(), 24.0)


class TestLookAhead:
    def test_dvol_zscore_stable(self):
        n = 400
        dvol = 50 + np.random.default_rng(2).normal(0, 5, n)
        full = add_deribit_options_features(_df(n, dvol=dvol))
        cut = 300
        partial = add_deribit_options_features(_df(cut + 1, dvol=dvol[: cut + 1]))
        assert np.isclose(full["dvol_zscore"].iloc[cut],
                          partial["dvol_zscore"].iloc[cut],
                          atol=1e-9, equal_nan=True)


class TestChunkAware:
    def test_zscore_resets_per_chunk(self):
        n = 200
        dvol = 50 + np.random.default_rng(3).normal(0, 5, 2 * n)
        chunk = np.array([0] * n + [1] * n)
        out = add_deribit_options_features(
            _df(2 * n, dvol=dvol, chunk_id=chunk), zwindow=100)
        min_p = max(2, int(100 / 3.0))
        head = out["dvol_zscore"].iloc[n: n + min_p - 1]
        assert head.isna().all()


@pytest.mark.django_db
class TestAggregatorPull:
    def test_currency_to_series_floor_last(self):
        from datetime import datetime, timezone
        from crypto_analysis.models import DeribitOptionsData
        from crypto_analysis.preprocess.data_aggregator_integration import (
            get_deribit_options_df,
        )

        base = datetime(2024, 1, 1, 12, 0, tzinfo=timezone.utc)
        DeribitOptionsData.objects.create(
            currency="BTC", timestamp=base.replace(minute=5), dvol=50.0)
        DeribitOptionsData.objects.create(
            currency="BTC", timestamp=base.replace(minute=55), dvol=60.0)
        DeribitOptionsData.objects.create(
            currency="ETH", timestamp=base.replace(minute=10), dvol=70.0,
            skew_25d=3.0, put_call_oi_ratio=1.2)

        df = get_deribit_options_df()
        assert {"series", "date", "dvol", "skew_25d", "put_call_oi_ratio"} <= set(df.columns)
        btc = df[df["series"] == "BTC/USDT"]
        assert len(btc) == 1 and btc["dvol"].iloc[0] == 60.0
        assert (df["series"] == "ETH/USDT").any()
