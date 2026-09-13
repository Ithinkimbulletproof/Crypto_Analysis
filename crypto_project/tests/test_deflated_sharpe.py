"""
D2 (16.06.2026) — Deflated Sharpe Ratio (Bailey & López de Prado).

* PSR монотонна по sr_hat и n_obs
* expected_max_sharpe растёт с N и σ
* DSR: много trials с разбросом → benchmark выше → DSR ниже
* sharpe_from_returns корректен
"""

from __future__ import annotations

import numpy as np

from crypto_analysis.ml_models.deflated_sharpe import (
    deflated_sharpe_ratio,
    expected_max_sharpe,
    probabilistic_sharpe_ratio,
    sharpe_from_returns,
)


class TestPSR:
    def test_zero_sr_gives_half(self):
        assert abs(probabilistic_sharpe_ratio(0.0, 100) - 0.5) < 1e-9

    def test_monotonic_in_sr(self):
        a = probabilistic_sharpe_ratio(0.1, 100)
        b = probabilistic_sharpe_ratio(0.3, 100)
        assert b > a > 0.5

    def test_monotonic_in_n(self):
        a = probabilistic_sharpe_ratio(0.15, 50)
        b = probabilistic_sharpe_ratio(0.15, 500)
        assert b > a  # больше наблюдений → выше уверенность

    def test_invalid_n(self):
        assert np.isnan(probabilistic_sharpe_ratio(0.2, 1))


class TestExpectedMax:
    def test_grows_with_n(self):
        rng = np.random.default_rng(0)
        small = rng.normal(0, 0.1, 5)
        large = rng.normal(0, 0.1, 200)
        assert expected_max_sharpe(large) > expected_max_sharpe(small)

    def test_grows_with_sigma(self):
        narrow = np.random.default_rng(1).normal(0, 0.05, 100)
        wide = np.random.default_rng(1).normal(0, 0.5, 100)
        assert expected_max_sharpe(wide) > expected_max_sharpe(narrow)

    def test_degenerate(self):
        assert expected_max_sharpe([0.1]) == 0.0
        assert expected_max_sharpe([0.1, 0.1, 0.1]) == 0.0  # σ=0


class TestDSR:
    def test_more_trials_lower_dsr(self):
        # один и тот же best SR, но больше испытаний с разбросом → ниже DSR.
        rng = np.random.default_rng(2)
        few = list(rng.normal(0, 0.1, 5))
        many = list(rng.normal(0, 0.1, 300))
        best = 0.4
        dsr_few = deflated_sharpe_ratio(best, few, n_obs=500)
        dsr_many = deflated_sharpe_ratio(best, many, n_obs=500)
        assert dsr_many < dsr_few

    def test_strong_edge_survives(self):
        # очень высокий SR на длинной выборке при малом числе trials → DSR высок.
        trials = list(np.random.default_rng(3).normal(0, 0.05, 10))
        dsr = deflated_sharpe_ratio(1.0, trials, n_obs=1000)
        assert dsr > 0.9

    def test_range(self):
        trials = list(np.random.default_rng(4).normal(0, 0.1, 50))
        dsr = deflated_sharpe_ratio(0.2, trials, n_obs=300)
        assert 0.0 <= dsr <= 1.0


class TestSharpeFromReturns:
    def test_known_sharpe(self):
        rng = np.random.default_rng(5)
        r = rng.normal(0.01, 0.05, 5000)
        sr, n, _skew, kurt = sharpe_from_returns(r)
        assert abs(sr - 0.01 / 0.05) < 0.05
        assert n == 5000
        assert abs(kurt - 3.0) < 0.5  # нормаль → ~3

    def test_degenerate(self):
        sr, _n, _skew, _kurt = sharpe_from_returns([1.0])
        assert np.isnan(sr)
