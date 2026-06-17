"""
A3 (16.06.2026) — Coinbase Premium features + aggregator pull.

* feature-модуль (чистый, без БД): no-op / schema / streak / sign-flip /
  z-score / look-ahead / chunk-aware
* get_coinbase_premium_df (django_db): symbol→series, floor к часу, last per час
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from crypto_analysis.ml_models.coinbase_premium_features import (
    COINBASE_PREMIUM_FEATURE_COLUMNS,
    add_coinbase_premium_features,
)

UTC = "UTC"


def _df(premium, series="BTC/USDT", chunk_id=None):
    n = len(premium)
    d = pd.DataFrame({
        "series": [series] * n,
        "date": pd.date_range("2024-01-01", periods=n, freq="h", tz=UTC),
        "cb_premium_bps": premium,
    })
    if chunk_id is not None:
        d["chunk_id"] = chunk_id
    return d


class TestNoop:
    def test_empty(self):
        assert add_coinbase_premium_features(pd.DataFrame()).empty

    def test_missing_col(self):
        df = pd.DataFrame({"x": [1, 2, 3]})
        assert list(add_coinbase_premium_features(df).columns) == ["x"]


class TestSchema:
    def test_columns(self):
        out = add_coinbase_premium_features(_df(np.random.randn(200) * 5))
        for c in COINBASE_PREMIUM_FEATURE_COLUMNS:
            assert c in out.columns


class TestStreak:
    def test_signed_streak(self):
        prem = [2, 3, 1, -1, -2, 4]
        out = add_coinbase_premium_features(_df(prem))
        assert list(out["cb_premium_streak"]) == [1, 2, 3, -1, -2, 1]

    def test_streak_resets_per_chunk(self):
        prem = [1, 2, 3, 4, 5, 6]
        chunk = [0, 0, 0, 1, 1, 1]
        out = add_coinbase_premium_features(_df(prem, chunk_id=chunk))
        # второй chunk стартует заново, не продолжает streak первого.
        assert list(out["cb_premium_streak"]) == [1, 2, 3, 1, 2, 3]


class TestSignFlip:
    def test_flip_flag(self):
        prem = [1, 2, -1, -2, 3]
        out = add_coinbase_premium_features(_df(prem))
        assert list(out["cb_premium_sign_flip"]) == [0, 0, 1, 0, 1]


class TestZScore:
    def test_spike_high_z(self):
        prem = np.concatenate([np.full(180, 1.0), [50.0]])
        out = add_coinbase_premium_features(_df(prem))
        assert out["cb_premium_zscore"].iloc[-1] > 5

    def test_constant_nan_z(self):
        out = add_coinbase_premium_features(_df(np.full(200, 3.0)))
        # std=0 → z NaN.
        assert out["cb_premium_zscore"].dropna().empty


class TestLookAhead:
    def test_zscore_stable_when_future_appended(self):
        prem = np.random.default_rng(3).normal(0, 5, 400)
        full = add_coinbase_premium_features(_df(prem))
        cut = 300
        partial = add_coinbase_premium_features(_df(prem[: cut + 1]))
        assert np.isclose(
            full["cb_premium_zscore"].iloc[cut],
            partial["cb_premium_zscore"].iloc[cut],
            atol=1e-9, equal_nan=True,
        )


@pytest.mark.django_db
class TestAggregatorPull:
    def test_symbol_to_series_floor_hour_last(self):
        from django.utils import timezone as djtz
        from datetime import datetime, timezone
        from crypto_analysis.models import CoinbasePremium
        from crypto_analysis.preprocess.data_aggregator_integration import (
            get_coinbase_premium_df,
        )

        base = datetime(2024, 1, 1, 10, 0, tzinfo=timezone.utc)
        # два снимка в одном часе → берём последний
        CoinbasePremium.objects.create(
            symbol="BTC/USDT", timestamp=base.replace(minute=5), premium_bps=3.0)
        CoinbasePremium.objects.create(
            symbol="BTC/USDT", timestamp=base.replace(minute=50), premium_bps=7.0)
        CoinbasePremium.objects.create(
            symbol="ETH/USDT", timestamp=base.replace(minute=10), premium_bps=-2.0)

        df = get_coinbase_premium_df()
        assert set(df.columns) == {"series", "date", "cb_premium_bps"}
        btc = df[df["series"] == "BTC/USDT"]
        assert len(btc) == 1
        assert btc["cb_premium_bps"].iloc[0] == 7.0  # last-of-hour
        assert btc["date"].iloc[0] == pd.Timestamp("2024-01-01 10:00", tz=UTC)
        assert (df["series"] == "ETH/USDT").any()
