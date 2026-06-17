"""
A1 (16.06.2026) — Order Flow Imbalance (Cont–Kukanov) features.

* no-op: empty / нет depth- и best-колонок
* depth-OFI: ΔBidDepth − ΔAskDepth; norm clip; sign persistence
* best-level Cont OFI: точное значение по формуле
* look-ahead: zscore стабилен; chunk-aware reset
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from crypto_analysis.ml_models.ofi_features import (
    OFI_BEST_COLUMNS,
    OFI_DEPTH_COLUMNS,
    add_ofi_features,
)

UTC = "UTC"


def _df(n, *, bid_depth=None, ask_depth=None, pb=None, qb=None, pa=None, qa=None,
        series="BTC/USDT", chunk_id=None):
    data = {
        "series": [series] * n,
        "date": pd.date_range("2024-01-01", periods=n, freq="h", tz=UTC),
    }
    if bid_depth is not None:
        data["ob_total_bid_depth"] = bid_depth
        data["ob_total_ask_depth"] = ask_depth
    if pb is not None:
        data["ob_best_bid_price"] = pb
        data["ob_best_bid_size"] = qb
        data["ob_best_ask_price"] = pa
        data["ob_best_ask_size"] = qa
    d = pd.DataFrame(data)
    if chunk_id is not None:
        d["chunk_id"] = chunk_id
    return d


class TestNoop:
    def test_empty(self):
        assert add_ofi_features(pd.DataFrame()).empty

    def test_no_cols(self):
        df = pd.DataFrame({"series": ["BTC/USDT"] * 3, "close_price": [1, 2, 3]})
        out = add_ofi_features(df)
        assert "ofi_depth" not in out.columns and "ofi_best" not in out.columns


class TestDepthOFI:
    def test_columns(self):
        n = 60
        out = add_ofi_features(_df(n, bid_depth=np.full(n, 1e6),
                                   ask_depth=np.full(n, 1e6)))
        for c in OFI_DEPTH_COLUMNS:
            assert c in out.columns

    def test_value(self):
        bid = [100.0, 150.0, 150.0]
        ask = [100.0, 100.0, 120.0]
        out = add_ofi_features(_df(3, bid_depth=bid, ask_depth=ask))
        # bar1: Δbid=50, Δask=0 → 50; bar2: Δbid=0, Δask=20 → -20
        assert out["ofi_depth"].iloc[1] == 50.0
        assert out["ofi_depth"].iloc[2] == -20.0

    def test_norm_clip(self):
        bid = np.array([1e6, 1e9])
        ask = np.array([1e6, 1e6])
        out = add_ofi_features(_df(2, bid_depth=bid, ask_depth=ask))
        assert (out["ofi_depth_norm"].dropna().abs() <= 1.0).all()


class TestBestOFI:
    def test_columns(self):
        n = 60
        out = add_ofi_features(_df(n, pb=np.full(n, 100.0), qb=np.full(n, 10.0),
                                   pa=np.full(n, 101.0), qa=np.full(n, 10.0)))
        for c in OFI_BEST_COLUMNS:
            assert c in out.columns

    def test_cont_formula_value(self):
        # bar0: pb100 qb10 pa101 qa10; bar1: pb100 qb15 pa101 qa8
        pb = [100.0, 100.0]; qb = [10.0, 15.0]
        pa = [101.0, 101.0]; qa = [10.0, 8.0]
        out = add_ofi_features(_df(2, pb=pb, qb=qb, pa=pa, qa=qa))
        # dW = 15 - 10 = 5; dV = 8 - 10 = -2; OFI = 5 - (-2) = 7
        assert out["ofi_best"].iloc[1] == 7.0
        assert np.isnan(out["ofi_best"].iloc[0])


class TestLookAhead:
    def test_zscore_stable(self):
        n = 200
        rng = np.random.default_rng(4)
        bid = 1e6 + np.cumsum(rng.normal(0, 1e4, n))
        ask = 1e6 + np.cumsum(rng.normal(0, 1e4, n))
        full = add_ofi_features(_df(n, bid_depth=bid, ask_depth=ask))
        cut = 150
        partial = add_ofi_features(_df(cut + 1, bid_depth=bid[: cut + 1],
                                       ask_depth=ask[: cut + 1]))
        assert np.isclose(full["ofi_depth_zscore"].iloc[cut],
                          partial["ofi_depth_zscore"].iloc[cut],
                          atol=1e-6, equal_nan=True)


class TestChunkAware:
    def test_depth_diff_resets_per_chunk(self):
        bid = [100.0, 150.0, 999.0, 200.0]
        ask = [100.0, 100.0, 100.0, 100.0]
        chunk = [0, 0, 1, 1]
        out = add_ofi_features(_df(4, bid_depth=bid, ask_depth=ask, chunk_id=chunk))
        # первый бар второго chunk (idx2) → diff NaN (не тянет из chunk0).
        assert np.isnan(out["ofi_depth"].iloc[2])
        assert out["ofi_depth"].iloc[3] == 200.0 - 999.0
