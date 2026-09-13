"""Тесты correlation-regime + BTC-hedge (Фаза 4.4) — чистый evaluator."""

import numpy as np
import pandas as pd
import pytest

from crypto_analysis.trading.correlation_regime import (
    average_pairwise_correlation,
    btc_hedge_fraction,
    correlation_regime,
    is_risk_off,
)


class TestAvgCorr:
    def test_highly_correlated_near_one(self):
        rng = np.random.default_rng(0)
        base = rng.normal(size=1000)
        df = pd.DataFrame(
            {
                "a": base + rng.normal(0, 0.01, 1000),
                "b": base + rng.normal(0, 0.01, 1000),
                "c": base + rng.normal(0, 0.01, 1000),
            }
        )
        assert average_pairwise_correlation(df) > 0.9

    def test_independent_near_zero(self):
        rng = np.random.default_rng(1)
        df = pd.DataFrame({c: rng.normal(size=2000) for c in "abc"})
        assert abs(average_pairwise_correlation(df)) < 0.15

    def test_single_asset_nan(self):
        assert np.isnan(average_pairwise_correlation(pd.DataFrame({"a": [0.1, 0.2, 0.3]})))


class TestRegime:
    @pytest.mark.parametrize(
        "corr,expected",
        [
            (0.3, "decorrelated"),
            (0.6, "accumulation"),
            (0.78, "rally"),
            (0.9, "crash"),
        ],
    )
    def test_thresholds(self, corr, expected):
        assert correlation_regime(corr) == expected

    def test_nan_unknown(self):
        assert correlation_regime(float("nan")) == "unknown"


class TestRiskOff:
    def test_crash_and_falling_is_risk_off(self):
        assert is_risk_off(0.9, basket_momentum=-0.02) is True

    def test_crash_but_rising_not_risk_off(self):
        assert is_risk_off(0.9, basket_momentum=0.02) is False

    def test_low_corr_falling_not_risk_off(self):
        assert is_risk_off(0.4, basket_momentum=-0.02) is False


class TestBtcHedge:
    def test_crash_falling_max_hedge(self):
        assert btc_hedge_fraction(0.9, -0.02, max_hedge=0.5) == pytest.approx(0.5)

    def test_rally_falling_half_hedge(self):
        assert btc_hedge_fraction(0.78, -0.02, max_hedge=0.5) == pytest.approx(0.25)

    def test_rising_no_hedge(self):
        assert btc_hedge_fraction(0.9, 0.02) == 0.0

    def test_accumulation_no_hedge(self):
        assert btc_hedge_fraction(0.6, -0.02) == 0.0
