"""Тесты VPIN (Фаза 5.1) — чистый evaluator toxicity."""
import numpy as np
import pytest

from crypto_analysis.trading.vpin import (
    assess_toxicity,
    bucket_imbalance,
    bucket_size_usd,
    bucketize,
    vpin,
    vpin_level,
)


class TestBucketize:
    def test_accumulates_to_threshold(self):
        b = bucketize([1, 1, 1, 1], [1, 1, 1, 1], bucket_usd=2.0)
        assert b.shape == (4, 2)
        assert np.allclose(b, 1.0)

    def test_multi_minute_bucket(self):
        b = bucketize([1, 1, 1], [1, 1, 1], bucket_usd=4.0)
        assert b.shape == (1, 2)
        assert np.allclose(b[0], [2.0, 2.0])

    def test_drops_incomplete_tail(self):
        b = bucketize([1, 1, 1], [1, 1, 0.4], bucket_usd=2.0)
        assert b.shape == (2, 2)

    def test_skips_nonfinite(self):
        b = bucketize([1, np.nan, 1], [1, 1, 1], bucket_usd=2.0)
        assert b.shape == (2, 2)

    def test_bad_input_empty(self):
        assert bucketize([1, 1], [1], bucket_usd=2.0).shape == (0, 2)
        assert bucketize([1, 1], [1, 1], bucket_usd=0.0).shape == (0, 2)


class TestImbalance:
    def test_balanced_zero(self):
        assert bucket_imbalance([[1, 1], [2, 2]]).tolist() == [0.0, 0.0]

    def test_one_sided_one(self):
        assert bucket_imbalance([[2, 0], [0, 3]]).tolist() == [1.0, 1.0]

    def test_empty_bucket_zero(self):
        assert bucket_imbalance([[0, 0]]).tolist() == [0.0]


class TestVpin:
    def test_balanced_low(self):
        b = np.tile([1.0, 1.0], (25, 1))
        assert vpin(b) == 0.0

    def test_one_sided_high(self):
        b = np.tile([2.0, 0.0], (25, 1))
        assert vpin(b) == 1.0

    def test_insufficient_nan(self):
        b = np.tile([2.0, 0.0], (5, 1))
        assert np.isnan(vpin(b))


class TestVpinLevel:
    def test_toxic_top_percentile(self):
        hist = np.linspace(0.0, 1.0, 101)
        assert vpin_level(0.97, hist) == "toxic"

    def test_elevated_mid_high(self):
        hist = np.linspace(0.0, 1.0, 101)
        assert vpin_level(0.90, hist) == "elevated"

    def test_normal_low(self):
        hist = np.linspace(0.0, 1.0, 101)
        assert vpin_level(0.50, hist) == "normal"

    def test_insufficient_history_normal(self):
        assert vpin_level(0.99, [0.5] * 5) == "normal"

    def test_degenerate_history_normal(self):
        assert vpin_level(0.0, [0.0] * 50) == "normal"

    def test_nan_current_normal(self):
        assert vpin_level(float("nan"), np.linspace(0, 1, 50)) == "normal"


class TestAssessToxicity:
    def test_balanced_normal(self):
        s = assess_toxicity([1.0] * 60, [1.0] * 60, bucket_usd=1.0)
        assert s.level == "normal"
        assert s.n_buckets == 60

    def test_flow_turns_one_sided(self):
        buy = [1.0] * 40 + [2.0] * 20
        sell = [1.0] * 40 + [0.0] * 20
        s = assess_toxicity(buy, sell, bucket_usd=1.0)
        assert s.level in ("elevated", "toxic")
        assert s.vpin > 0.0

    def test_sparse_neutral(self):
        s = assess_toxicity([1.0] * 5, [1.0] * 5, bucket_usd=1.0)
        assert s.level == "normal"
        assert np.isnan(s.vpin)


class TestBucketSize:
    def test_btc_largest(self):
        assert bucket_size_usd("BTC/USDT") > bucket_size_usd("SOL/USDT")

    def test_default_for_unknown(self):
        assert bucket_size_usd(None) == bucket_size_usd("SOL_USDT")
