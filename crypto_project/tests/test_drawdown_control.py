"""Тесты CVaR/CDaR drawdown-control (Фаза 4.4 E2) — чистый evaluator."""

import numpy as np
import pytest

from crypto_analysis.trading.drawdown_control import (
    conditional_drawdown,
    conditional_var,
    drawdown_control_scale,
    drawdown_series,
    risk_scale,
    value_at_risk,
)


class TestVaRCVaR:
    def test_var_nonnegative_on_losses(self):
        rng = np.random.default_rng(0)
        r = rng.normal(-0.001, 0.02, 2000)
        assert value_at_risk(r, alpha=0.05) > 0

    def test_cvar_ge_var(self):
        rng = np.random.default_rng(1)
        r = rng.normal(0.0, 0.02, 2000)
        assert conditional_var(r, 0.05) >= value_at_risk(r, 0.05) - 1e-9

    def test_worse_returns_higher_cvar(self):
        rng = np.random.default_rng(2)
        calm = rng.normal(0.0, 0.01, 2000)
        wild = rng.normal(0.0, 0.05, 2000)
        assert conditional_var(wild, 0.05) > conditional_var(calm, 0.05)

    def test_insufficient_nan(self):
        assert np.isnan(value_at_risk([0.01, -0.02, 0.0]))


class TestDrawdown:
    def test_monotonic_up_no_drawdown(self):
        dd = drawdown_series([0.01] * 50)
        assert float(np.max(dd)) == pytest.approx(0.0)

    def test_dip_creates_drawdown(self):
        r = [0.01] * 20 + [-0.05] * 5 + [0.01] * 20
        dd = drawdown_series(r)
        assert float(np.max(dd)) > 0.0

    def test_cdar_positive_on_dip(self):
        r = [0.01] * 30 + [-0.03] * 10 + [0.01] * 30
        assert conditional_drawdown(r, 0.1) > 0.0


class TestRiskScale:
    def test_below_target_full(self):
        assert risk_scale(0.02, 0.03) == 1.0

    def test_above_target_shrinks(self):
        assert risk_scale(0.06, 0.03) == pytest.approx(0.5)

    def test_degenerate_neutral(self):
        assert risk_scale(float("nan"), 0.03) == 1.0
        assert risk_scale(0.0, 0.03) == 1.0


class TestDrawdownControlScale:
    def test_calm_full_size(self):
        rng = np.random.default_rng(3)
        calm = rng.normal(0.0005, 0.003, 2000)
        assert drawdown_control_scale(calm, target_cvar=0.03, target_cdar=0.15) == pytest.approx(
            1.0
        )

    def test_wild_shrinks(self):
        rng = np.random.default_rng(4)
        wild = rng.normal(-0.001, 0.05, 2000)
        s = drawdown_control_scale(wild, target_cvar=0.03, target_cdar=0.15)
        assert 0.0 < s < 1.0

    def test_none_targets_neutral(self):
        rng = np.random.default_rng(5)
        r = rng.normal(0.0, 0.05, 500)
        assert drawdown_control_scale(r, target_cvar=None, target_cdar=None) == 1.0
