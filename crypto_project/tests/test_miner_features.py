"""
C1 (16.06.2026) — Bitcoin miner/network features (Hash Ribbons, difficulty, mempool).

* no-op / schema
* Hash Ribbons: спад hashrate → capitulation=1, рост → 0
* difficulty_change pct
* look-ahead / chunk-aware
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from crypto_analysis.ml_models.miner_features import (
    MINER_FEATURE_COLUMNS,
    add_miner_features,
)

UTC = "UTC"


def _df(n, *, hashrate=None, difficulty=None, fee=None, vbytes=None,
        series="BTC/USDT", chunk_id=None):
    data = {
        "series": [series] * n,
        "date": pd.date_range("2024-01-01", periods=n, freq="h", tz=UTC),
    }
    if hashrate is not None:
        data["miner_hashrate"] = hashrate
    if difficulty is not None:
        data["miner_difficulty"] = difficulty
    if fee is not None:
        data["miner_fee_fastest"] = fee
    if vbytes is not None:
        data["miner_mempool_vbytes"] = vbytes
    d = pd.DataFrame(data)
    if chunk_id is not None:
        d["chunk_id"] = chunk_id
    return d


class TestNoop:
    def test_empty(self):
        assert add_miner_features(pd.DataFrame()).empty

    def test_no_miner_cols(self):
        df = pd.DataFrame({"series": ["BTC/USDT"] * 3, "close_price": [1, 2, 3]})
        out = add_miner_features(df)
        assert "hash_ribbon_ratio" not in out.columns


class TestSchema:
    def test_columns(self):
        n = 300
        out = add_miner_features(
            _df(n, hashrate=np.full(n, 6e20), difficulty=np.full(n, 8e13),
                fee=np.full(n, 20.0), vbytes=np.full(n, 5e6)),
            ma_short=30, ma_long=60, diff_lag=14, zwindow=24)
        for c in MINER_FEATURE_COLUMNS:
            assert c in out.columns


class TestHashRibbon:
    def test_capitulation_on_declining_hashrate(self):
        n = 300
        hr = np.linspace(7e20, 5e20, n)  # спад → ma30 < ma60
        out = add_miner_features(_df(n, hashrate=hr),
                                 ma_short=30, ma_long=60)
        cap = out["miner_capitulation"].dropna()
        assert cap.tail(100).mean() > 0.9
        assert (out["hash_ribbon_ratio"].dropna() < 1.0).tail(100).mean() > 0.9

    def test_no_capitulation_on_rising(self):
        n = 300
        hr = np.linspace(5e20, 7e20, n)  # рост → ma30 > ma60
        out = add_miner_features(_df(n, hashrate=hr),
                                 ma_short=30, ma_long=60)
        assert out["miner_capitulation"].dropna().tail(100).mean() < 0.1


class TestDifficulty:
    def test_difficulty_change(self):
        n = 60
        diff = np.full(n, 8e13)
        diff[30:] = 8e13 * 1.1  # +10% после 30 бара
        out = add_miner_features(_df(n, difficulty=diff),
                                 ma_short=10, ma_long=20, diff_lag=14)
        # бар 40: lag→26 (до скачка) vs 40 (после) = +10%; бар 44: lag→30 (оба
        # после скачка) = 0.
        assert out["miner_difficulty_change"].iloc[40] > 0.05
        assert out["miner_difficulty_change"].iloc[44] == 0.0


class TestLookAhead:
    def test_hash_ribbon_stable(self):
        n = 300
        hr = 6e20 + np.cumsum(np.random.default_rng(2).normal(0, 1e18, n))
        full = add_miner_features(_df(n, hashrate=hr), ma_short=30, ma_long=60)
        cut = 200
        partial = add_miner_features(_df(cut + 1, hashrate=hr[: cut + 1]),
                                     ma_short=30, ma_long=60)
        assert np.isclose(full["hash_ribbon_ratio"].iloc[cut],
                          partial["hash_ribbon_ratio"].iloc[cut],
                          atol=1e-9, equal_nan=True)


class TestChunkAware:
    def test_ma_resets_per_chunk(self):
        n = 200
        hr = np.concatenate([np.full(n, 6e20), np.full(n, 6e20)])
        chunk = np.array([0] * n + [1] * n)
        out = add_miner_features(_df(2 * n, hashrate=hr, chunk_id=chunk),
                                 ma_short=30, ma_long=60)
        mp = max(2, int(60 / 3.0))
        head = out["hash_ribbon_ratio"].iloc[n: n + mp - 1]
        assert head.isna().all()
