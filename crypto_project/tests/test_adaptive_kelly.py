"""Тесты adaptive Kelly sizing — чистые множители + композит."""

import pytest

from crypto_analysis.trading.position_sizing import (
    adaptive_position_size_pct,
    confidence_scale,
    correlation_adjustment,
    drawdown_throttle,
    position_size_pct,
    vol_target_scale,
)

# Граничные значения множителей — таблицами: это ровно те числа, ради
# которых слои и написаны, и добавление ещё одной границы должно стоить
# одну строку, а не ещё один метод.


class TestVolTarget:
    @pytest.mark.parametrize(
        ("realized", "expected"),
        [
            (0.02, 1.0),  # реализованная = целевая → без изменений
            (0.10, 0.5),  # в 5 раз выше цели → упирается в нижний клип
            (0.005, 2.0),  # вчетверо ниже цели → упирается в верхний клип
        ],
    )
    def test_clipped_scale(self, realized, expected):
        assert vol_target_scale(realized, target_vol=0.02, lo=0.5, hi=2.0) == pytest.approx(
            expected
        )

    def test_zero_noop(self):
        assert vol_target_scale(0.0) == 1.0


class TestConfidenceScale:
    @pytest.mark.parametrize(("conf", "expected"), [(0.5, 0.5), (1.0, 1.0), (0.75, 0.75)])
    def test_linear_between_floor_and_one(self, conf, expected):
        assert confidence_scale(conf, floor_conf=0.5, lo=0.5, hi=1.0) == pytest.approx(expected)

    def test_monotonic(self):
        assert confidence_scale(0.9) > confidence_scale(0.6)


class TestDrawdownThrottle:
    @pytest.mark.parametrize(
        ("dd_pct", "expected"),
        [
            (0.0, 1.0),  # просадки нет → полный размер
            (5.0, 1.0),  # ровно на старте throttling
            (10.0, 0.65),  # середина между start и full
            (15.0, 0.3),  # ровно на полном throttling
            (20.0, 0.3),  # глубже — не ниже пола
        ],
    )
    def test_graded_between_start_and_full(self, dd_pct, expected):
        assert drawdown_throttle(dd_pct, start=5, full=15, floor=0.3) == pytest.approx(expected)


class TestCorrelationAdjustment:
    @pytest.mark.parametrize(
        ("corr", "expected"),
        [
            (0.5, 1.0),  # ниже порога → штрафа нет
            (0.7, 1.0),  # ровно на пороге → штрафа ещё нет
            (0.85, 0.75),  # середина между порогом и единицей
            (1.0, 0.5),  # полная корреляция → максимальный штраф
        ],
    )
    def test_penalty_above_threshold(self, corr, expected):
        assert correlation_adjustment(corr, threshold=0.7, max_penalty=0.5) == pytest.approx(
            expected
        )


class TestAdaptiveComposite:
    def test_negative_edge_min(self):
        assert adaptive_position_size_pct(0.2, 1.0, min_pct=0.0) == 0.0

    def test_scaling_reduces_size(self):
        base = adaptive_position_size_pct(0.7, 1.5, kelly_mult=0.5, max_pct=1.0)
        scaled = adaptive_position_size_pct(
            0.7,
            1.5,
            kelly_mult=0.5,
            max_pct=1.0,
            forecast_vol=0.10,
            current_dd_pct=10.0,
            max_correlation=0.85,
        )
        assert 0 < scaled < base

    def test_clamped_to_max(self):
        out = adaptive_position_size_pct(
            0.99, 5.0, kelly_mult=0.5, max_pct=0.08, confidence=1.0, forecast_vol=0.005
        )
        assert out <= 0.08

    def test_missing_inputs_are_neutral(self):
        base = position_size_pct(0.7, 1.5, kelly_mult=0.5, max_pct=1.0)
        out = adaptive_position_size_pct(0.7, 1.5, kelly_mult=0.5, max_pct=1.0)
        assert out == pytest.approx(base)
