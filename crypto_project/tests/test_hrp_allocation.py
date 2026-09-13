"""Тесты HRP allocation (Фаза 4.4) — чистый evaluator."""

import numpy as np
import pandas as pd
import pytest

from crypto_analysis.trading.hrp_allocation import correlation_distance, hrp_weights


def _returns(cols, cov, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    data = rng.multivariate_normal(np.zeros(len(cols)), cov, size=n)
    return pd.DataFrame(data, columns=cols)


class TestCorrelationDistance:
    def test_identical_zero(self):
        corr = pd.DataFrame([[1.0, 1.0], [1.0, 1.0]], index=["a", "b"], columns=["a", "b"])
        d = correlation_distance(corr)
        assert d.loc["a", "b"] == pytest.approx(0.0)

    def test_anticorrelated_one(self):
        corr = pd.DataFrame([[1.0, -1.0], [-1.0, 1.0]], index=["a", "b"], columns=["a", "b"])
        assert correlation_distance(corr).loc["a", "b"] == pytest.approx(1.0)


class TestHRPWeights:
    def test_single_asset(self):
        assert hrp_weights(pd.DataFrame({"a": [0.1, -0.2, 0.05]})) == {"a": 1.0}

    def test_empty(self):
        assert hrp_weights(pd.DataFrame()) == {}

    def test_weights_sum_to_one_and_positive(self):
        cov = np.diag([0.01, 0.02, 0.04, 0.03])
        w = hrp_weights(_returns(["a", "b", "c", "d"], cov))
        assert sum(w.values()) == pytest.approx(1.0, abs=1e-9)
        assert all(v > 0 for v in w.values())

    def test_lower_variance_gets_more_weight(self):
        cov = np.diag([0.01, 0.09])  # b в 9× волатильнее
        w = hrp_weights(_returns(["low", "high"], cov))
        assert w["low"] > w["high"]

    def test_equal_variance_uncorrelated_balanced(self):
        cov = np.diag([0.02, 0.02])
        w = hrp_weights(_returns(["a", "b"], cov))
        assert w["a"] == pytest.approx(0.5, abs=0.05)

    def test_clustered_structure(self):
        # два кластера: (a1,a2) сильно коррелированы, (b1,b2) сильно коррелированы
        cov = np.array(
            [
                [0.02, 0.018, 0.0, 0.0],
                [0.018, 0.02, 0.0, 0.0],
                [0.0, 0.0, 0.02, 0.018],
                [0.0, 0.0, 0.018, 0.02],
            ]
        )
        w = hrp_weights(_returns(["a1", "a2", "b1", "b2"], cov))
        assert sum(w.values()) == pytest.approx(1.0, abs=1e-9)
        assert all(v > 0 for v in w.values())
        # симметрия: кластеры идентичны → суммы весов кластеров близки
        assert (w["a1"] + w["a2"]) == pytest.approx(w["b1"] + w["b2"], abs=0.1)
