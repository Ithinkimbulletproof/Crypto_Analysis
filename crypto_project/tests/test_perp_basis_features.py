"""
B2 (16.06.2026) — perp basis + cross-venue funding term structure.

* feature-модуль: no-op / schema / basis_annualized / dispersion / spread /
  look-ahead / chunk
* get_funding_precise_df (django_db): pivot по бирже, symbol→series, mark/pred
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from crypto_analysis.ml_models.perp_basis_features import (
    FUNDING_PERIODS_PER_YEAR,
    PERP_BASIS_FEATURE_COLUMNS,
    add_perp_basis_features,
)

UTC = "UTC"


def _df(n, *, by=None, bin_=None, okx=None, mark=None, pred=None, close=None,
        series="BTC/USDT", chunk_id=None):
    data = {
        "series": [series] * n,
        "date": pd.date_range("2024-01-01", periods=n, freq="h", tz=UTC),
    }
    if close is not None:
        data["close_price"] = close
    if by is not None:
        data["fp_funding_bybit"] = by
    if bin_ is not None:
        data["fp_funding_binance"] = bin_
    if okx is not None:
        data["fp_funding_okx"] = okx
    if mark is not None:
        data["fp_mark_price"] = mark
    if pred is not None:
        data["fp_predicted_bybit"] = pred
    d = pd.DataFrame(data)
    if chunk_id is not None:
        d["chunk_id"] = chunk_id
    return d


class TestNoop:
    def test_empty(self):
        assert add_perp_basis_features(pd.DataFrame()).empty

    def test_no_fp_cols(self):
        df = pd.DataFrame({"series": ["BTC/USDT"] * 3, "close_price": [1, 2, 3]})
        out = add_perp_basis_features(df)
        assert "basis_annualized" not in out.columns


class TestSchema:
    def test_columns(self):
        n = 200
        out = add_perp_basis_features(_df(
            n, by=np.full(n, 1e-4), bin_=np.full(n, 2e-4), okx=np.full(n, 3e-4),
            mark=np.full(n, 100.0), pred=np.full(n, 1.5e-4), close=np.full(n, 100.5)))
        for c in PERP_BASIS_FEATURE_COLUMNS:
            assert c in out.columns


class TestBasis:
    def test_basis_annualized(self):
        out = add_perp_basis_features(_df(50, by=np.full(50, 1e-4)))
        assert np.allclose(out["basis_annualized"].dropna(),
                           1e-4 * FUNDING_PERIODS_PER_YEAR)

    def test_dispersion(self):
        n = 50
        out = add_perp_basis_features(_df(
            n, by=np.full(n, 1e-4), bin_=np.full(n, 2e-4), okx=np.full(n, 3e-4)))
        # std([1e-4, 2e-4, 3e-4], ddof=1) = 1e-4
        assert np.allclose(out["funding_dispersion"].dropna(), 1e-4, rtol=1e-6)

    def test_spread(self):
        n = 50
        out = add_perp_basis_features(_df(
            n, by=np.full(n, 1e-4), bin_=np.full(n, 3e-4)))
        assert np.allclose(out["funding_spread_bin_by"].dropna(), 2e-4)

    def test_perp_mark_basis(self):
        n = 50
        out = add_perp_basis_features(_df(
            n, by=np.full(n, 1e-4), mark=np.full(n, 100.0), close=np.full(n, 101.0)))
        # (101-100)/100 = 0.01
        assert np.allclose(out["perp_mark_basis"].dropna(), 0.01)


class TestLookAhead:
    def test_basis_zscore_stable(self):
        n = 400
        by = 1e-4 + np.random.default_rng(1).normal(0, 3e-5, n)
        full = add_perp_basis_features(_df(n, by=by))
        cut = 300
        partial = add_perp_basis_features(_df(cut + 1, by=by[: cut + 1]))
        assert np.isclose(full["basis_annualized_zscore"].iloc[cut],
                          partial["basis_annualized_zscore"].iloc[cut],
                          atol=1e-9, equal_nan=True)


class TestChunkAware:
    def test_zscore_resets(self):
        n = 200
        by = 1e-4 + np.random.default_rng(2).normal(0, 3e-5, 2 * n)
        chunk = np.array([0] * n + [1] * n)
        out = add_perp_basis_features(_df(2 * n, by=by, chunk_id=chunk))
        mp = max(2, int(168 / 3.0))
        head = out["basis_annualized_zscore"].iloc[n: n + mp - 1]
        assert head.isna().all()


@pytest.mark.django_db
class TestAggregatorPull:
    def test_pivot_by_exchange(self):
        from datetime import datetime, timezone
        from crypto_analysis.models import FundingRatePrecise
        from crypto_analysis.preprocess.data_aggregator_integration import (
            get_funding_precise_df,
        )

        ft = datetime(2024, 1, 1, 8, 0, tzinfo=timezone.utc)
        FundingRatePrecise.objects.create(
            exchange="bybit", symbol="BTCUSDT", funding_time=ft,
            funding_rate=1e-4, predicted_rate=1.2e-4, mark_price_at_funding=42000.0)
        FundingRatePrecise.objects.create(
            exchange="binance", symbol="BTCUSDT", funding_time=ft, funding_rate=2e-4)
        # OKX использует dash-формат — должен нормализоваться в ту же series.
        FundingRatePrecise.objects.create(
            exchange="okx", symbol="BTC-USDT-SWAP", funding_time=ft, funding_rate=3e-4)

        df = get_funding_precise_df()
        row = df[df["series"] == "BTC/USDT"].iloc[0]
        assert row["fp_funding_bybit"] == 1e-4
        assert row["fp_funding_binance"] == 2e-4
        assert row["fp_funding_okx"] == 3e-4  # OKX dash-формат подхвачен
        assert row["fp_mark_price"] == 42000.0
        assert row["fp_predicted_bybit"] == 1.2e-4
