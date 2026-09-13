"""Тесты copula tail-dependence (Фаза 4.4) — чистый evaluator."""

import numpy as np
import pytest

from crypto_analysis.trading.tail_dependence import (
    clayton_lambda_l,
    empirical_lower_tail_dependence,
    student_t_lambda,
    tail_aware_adjustment,
)


class TestEmpirical:
    def test_perfect_dependence_high(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=5000)
        assert empirical_lower_tail_dependence(x, x.copy(), q=0.05) > 0.9

    def test_independent_low(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=5000)
        y = rng.normal(size=5000)
        assert empirical_lower_tail_dependence(x, y, q=0.05) < 0.3

    def test_insufficient_nan(self):
        assert np.isnan(empirical_lower_tail_dependence([0.1, 0.2], [0.1, 0.2]))


class TestClayton:
    def test_positive_dependence_in_unit(self):
        rng = np.random.default_rng(2)
        x = rng.normal(size=3000)
        y = 0.8 * x + 0.6 * rng.normal(size=3000)
        lam = clayton_lambda_l(x, y)
        assert 0.0 < lam < 1.0

    def test_independent_zero(self):
        rng = np.random.default_rng(3)
        lam = clayton_lambda_l(rng.normal(size=3000), rng.normal(size=3000))
        assert lam == pytest.approx(0.0, abs=0.15)

    def test_negative_dependence_zero(self):
        rng = np.random.default_rng(4)
        x = rng.normal(size=3000)
        assert clayton_lambda_l(x, -x) == 0.0


class TestStudentT:
    def test_high_rho_high_lambda(self):
        assert student_t_lambda(0.9, nu=4) > 0.4

    def test_zero_rho_low(self):
        assert student_t_lambda(0.0, nu=4) < 0.2

    def test_rho_one_is_one(self):
        assert student_t_lambda(1.0, nu=4) == pytest.approx(1.0)

    def test_higher_rho_more_dependence(self):
        assert student_t_lambda(0.9, 4) > student_t_lambda(0.3, 4)


class TestTailAwareAdjustment:
    def test_below_threshold_full(self):
        assert tail_aware_adjustment(0.2, threshold=0.3, max_penalty=0.5) == 1.0

    def test_full_dependence_max_penalty(self):
        assert tail_aware_adjustment(1.0, threshold=0.3, max_penalty=0.5) == pytest.approx(0.5)

    def test_graded(self):
        assert tail_aware_adjustment(0.65, threshold=0.3, max_penalty=0.5) == pytest.approx(0.75)

    def test_nan_is_neutral(self):
        assert tail_aware_adjustment(float("nan")) == 1.0
