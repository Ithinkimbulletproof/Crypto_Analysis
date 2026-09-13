"""
Пересчёт масштаба уверенности: `trading.confidence_calibrator`.

Класс называется «калибратором», но настоящей калибровки вероятностей здесь
нет — это эмпирический множитель (win-rate / средняя уверенность) с клипом.
Докстринга приведена к факту; тесты фиксируют то, что реально гарантируется:

* ключи режимов нормализуются И при записи, И при чтении (иначе режимный
  множитель молча не находится и применяется глобальный);
* при отсутствии правила по паре возвращается raw_conf, зажатый в [0, 1];
* множитель не выходит за GLOBAL_SCALE_MIN/MAX даже при экстремальных
  win-rate и средней уверенности.
"""

from __future__ import annotations

import logging

import pandas as pd
import pytest

from crypto_analysis.trading.confidence_calibrator import (
    GLOBAL_SCALE_MAX,
    GLOBAL_SCALE_MIN,
    REGIME_SCALE_MAX,
    REGIME_SCALE_MIN,
    ConfidenceCalibrator,
)

PAIR = "BTC/USDT"
SIGNAL = "LONG"


def _attempts(tmp_path, rows):
    path = tmp_path / "attempts.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def _row(regime: str, conf: float, pnl: float) -> dict:
    return {
        "currency": PAIR,
        "signal": SIGNAL,
        "confidence": conf,
        "virtual_pnl": pnl,
        "market_regime": regime,
    }


class TestRegimeScaleLookup:
    @pytest.mark.parametrize("query", ["trending_up", "TRENDING_UP", " Trending_Up "])
    def test_regime_scale_found_in_any_case(self, tmp_path, query):
        """Режимный множитель обязан находиться при любом регистре имени."""
        rows = [_row("Trending_Up", 0.5, 1.0) for _ in range(30)]
        rows += [_row("ranging", 0.5, -1.0) for _ in range(30)]
        calib = ConfidenceCalibrator.build_from_csv(
            _attempts(tmp_path, rows), min_samples=10, regime_min_samples=10
        )

        rule = calib.rules[(PAIR, SIGNAL)]
        assert set(rule.by_regime_scale) == {"trending_up", "ranging"}

        up = calib.calibrate(PAIR, SIGNAL, raw_conf=0.5, regime=query)
        down = calib.calibrate(PAIR, SIGNAL, raw_conf=0.5, regime="ranging")
        assert up > down, (
            "режимный множитель не применился — гейт пошёл по глобальному "
            "масштабу, хотя правило по режиму существует"
        )

    def test_unknown_regime_uses_global_scale(self, tmp_path):
        rows = [_row("trending_up", 0.5, 1.0) for _ in range(30)]
        calib = ConfidenceCalibrator.build_from_csv(
            _attempts(tmp_path, rows), min_samples=10, regime_min_samples=10
        )
        rule = calib.rules[(PAIR, SIGNAL)]
        got = calib.calibrate(PAIR, SIGNAL, raw_conf=0.4, regime="never_seen")
        assert got == pytest.approx(0.4 * rule.global_scale)


class TestFallbacks:
    def test_no_rule_returns_clipped_raw(self, tmp_path):
        calib = ConfidenceCalibrator(rules={})
        assert calib.calibrate(PAIR, SIGNAL, raw_conf=0.42) == pytest.approx(0.42)
        assert calib.calibrate(PAIR, SIGNAL, raw_conf=1.7) == pytest.approx(1.0)
        assert calib.calibrate(PAIR, SIGNAL, raw_conf=-0.3) == pytest.approx(0.0)

    def test_non_directional_signal_is_passthrough(self):
        calib = ConfidenceCalibrator(rules={})
        assert calib.calibrate(PAIR, "HOLD", raw_conf=0.77) == pytest.approx(0.77)

    def test_missing_file_warns_and_disables(self, tmp_path, caplog):
        with caplog.at_level(logging.WARNING):
            calib = ConfidenceCalibrator.build_from_csv(tmp_path / "nope.csv")
        assert calib.rules == {}
        assert any("attempts" in r.message for r in caplog.records), (
            "отсутствие файла раньше проходило молча"
        )


class TestScaleClipping:
    def test_global_scale_never_exceeds_bounds(self, tmp_path):
        """Экстремальный WR при крошечной средней уверенности → клип сверху."""
        rows = [_row("trending_up", 0.01, 1.0) for _ in range(50)]
        calib = ConfidenceCalibrator.build_from_csv(
            _attempts(tmp_path, rows), min_samples=10, regime_min_samples=10
        )
        rule = calib.rules[(PAIR, SIGNAL)]
        assert rule.global_scale == pytest.approx(GLOBAL_SCALE_MAX)

    def test_global_scale_never_drops_below_bounds(self, tmp_path):
        """Нулевой WR при высокой уверенности → клип снизу, а не ноль."""
        rows = [_row("trending_up", 0.99, -1.0) for _ in range(50)]
        calib = ConfidenceCalibrator.build_from_csv(
            _attempts(tmp_path, rows), min_samples=10, regime_min_samples=10
        )
        rule = calib.rules[(PAIR, SIGNAL)]
        assert rule.global_scale == pytest.approx(GLOBAL_SCALE_MIN)

    def test_regime_scale_bounds_are_wider_than_global(self):
        assert REGIME_SCALE_MIN < GLOBAL_SCALE_MIN
        assert REGIME_SCALE_MAX > GLOBAL_SCALE_MAX

    def test_result_is_always_in_unit_range(self, tmp_path):
        rows = [_row("trending_up", 0.01, 1.0) for _ in range(50)]
        calib = ConfidenceCalibrator.build_from_csv(
            _attempts(tmp_path, rows), min_samples=10, regime_min_samples=10
        )
        for raw in (0.0, 0.5, 0.95, 1.0):
            got = calib.calibrate(PAIR, SIGNAL, raw_conf=raw, regime="trending_up")
            assert 0.0 <= got <= 1.0


class TestHonestDocstring:
    def test_docstring_says_what_is_absent(self):
        doc = ConfidenceCalibrator.__doc__ or ""
        lowered = doc.lower()
        assert "не калибровка" in lowered or "не калибр" in lowered
        for absent in ("isotonic", "платт"):
            assert absent in lowered, f"докстринга обязана явно называть, чего здесь нет ({absent})"
