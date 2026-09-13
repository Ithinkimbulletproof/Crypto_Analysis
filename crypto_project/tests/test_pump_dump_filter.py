"""Тесты pump-dump фильтра (Фаза 5.2) — чистый evaluator."""

import numpy as np

from crypto_analysis.trading.pump_dump_filter import (
    funding_ratio,
    is_pump_dump_setup,
    volume_ratio,
)

_SMALL_CAP = 10_000_000.0
_LARGE_CAP = 100_000_000.0


class TestRatios:
    def test_volume_ratio(self):
        assert volume_ratio(100.0, 10.0) == 10.0

    def test_volume_ratio_bad_baseline_nan(self):
        assert np.isnan(volume_ratio(100.0, 0.0))

    def test_funding_ratio_magnitude(self):
        assert funding_ratio(-0.03, 0.01) == 3.0

    def test_funding_ratio_zero_baseline_nan(self):
        assert np.isnan(funding_ratio(0.03, 0.0))


class TestPumpDumpSetup:
    def test_small_cap_double_spike_true(self):
        assert is_pump_dump_setup(12.0, 4.0, _SMALL_CAP) is True

    def test_large_cap_false(self):
        assert is_pump_dump_setup(12.0, 4.0, _LARGE_CAP) is False

    def test_volume_below_false(self):
        assert is_pump_dump_setup(5.0, 4.0, _SMALL_CAP) is False

    def test_funding_below_false(self):
        assert is_pump_dump_setup(12.0, 2.0, _SMALL_CAP) is False

    def test_none_cap_false(self):
        assert is_pump_dump_setup(12.0, 4.0, None) is False

    def test_nan_ratio_false(self):
        assert is_pump_dump_setup(float("nan"), 4.0, _SMALL_CAP) is False
