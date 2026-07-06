"""Тесты adaptive Kelly sizing (Фаза 4.3) — чистые множители + композит."""
import pytest

from crypto_analysis.trading.position_sizing import (
    adaptive_position_size_pct,
    confidence_scale,
    correlation_adjustment,
    drawdown_throttle,
    position_size_pct,
    vol_target_scale,
)


class TestVolTarget:
    def test_equal_is_one(self):
        assert vol_target_scale(0.02, target_vol=0.02) == pytest.approx(1.0)

    def test_high_vol_shrinks_clipped(self):
        assert vol_target_scale(0.10, target_vol=0.02, lo=0.5, hi=2.0) == pytest.approx(0.5)

    def test_low_vol_grows_clipped(self):
        assert vol_target_scale(0.005, target_vol=0.02, lo=0.5, hi=2.0) == pytest.approx(2.0)

    def test_zero_noop(self):
        assert vol_target_scale(0.0) == 1.0


class TestConfidenceScale:
    def test_floor_gives_lo(self):
        assert confidence_scale(0.5, floor_conf=0.5, lo=0.5, hi=1.0) == pytest.approx(0.5)

    def test_full_gives_hi(self):
        assert confidence_scale(1.0, floor_conf=0.5, lo=0.5, hi=1.0) == pytest.approx(1.0)

    def test_monotonic(self):
        assert confidence_scale(0.9) > confidence_scale(0.6)


class TestDrawdownThrottle:
    def test_no_dd_full_size(self):
        assert drawdown_throttle(0.0, start=5, full=15, floor=0.3) == 1.0

    def test_deep_dd_floor(self):
        assert drawdown_throttle(20.0, start=5, full=15, floor=0.3) == pytest.approx(0.3)

    def test_midpoint_graded(self):
        assert drawdown_throttle(10.0, start=5, full=15, floor=0.3) == pytest.approx(0.65)


class TestCorrelationAdjustment:
    def test_below_threshold_full(self):
        assert correlation_adjustment(0.5, threshold=0.7, max_penalty=0.5) == 1.0

    def test_full_corr_max_penalty(self):
        assert correlation_adjustment(1.0, threshold=0.7, max_penalty=0.5) == pytest.approx(0.5)

    def test_graded(self):
        assert correlation_adjustment(0.85, threshold=0.7, max_penalty=0.5) == pytest.approx(0.75)


class TestAdaptiveComposite:
    def test_negative_edge_min(self):
        assert adaptive_position_size_pct(0.2, 1.0, min_pct=0.0) == 0.0

    def test_scaling_reduces_size(self):
        base = adaptive_position_size_pct(0.7, 1.5, kelly_mult=0.5, max_pct=1.0)
        scaled = adaptive_position_size_pct(
            0.7, 1.5, kelly_mult=0.5, max_pct=1.0,
            forecast_vol=0.10, current_dd_pct=10.0, max_correlation=0.85,
        )
        assert 0 < scaled < base

    def test_clamped_to_max(self):
        out = adaptive_position_size_pct(0.99, 5.0, kelly_mult=0.5, max_pct=0.08,
                                         confidence=1.0, forecast_vol=0.005)
        assert out <= 0.08

    def test_missing_inputs_are_neutral(self):
        base = position_size_pct(0.7, 1.5, kelly_mult=0.5, max_pct=1.0)
        out = adaptive_position_size_pct(0.7, 1.5, kelly_mult=0.5, max_pct=1.0)
        assert out == pytest.approx(base)
