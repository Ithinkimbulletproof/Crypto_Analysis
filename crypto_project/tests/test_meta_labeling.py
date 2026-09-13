"""
Meta-Labeling (López de Prado) + Kelly sizing.

Покрываем:
* triple_barrier_labels: TP-first→1, SL-first→0, timeout→0, SHORT-сторона,
  SL приоритет в баре, clamp, невалидный ATR/entry, длины
* MetaLabeler: fallback при <min_samples / один класс, fit→predict_proba_take,
  should_take threshold, классы 0/1
* Kelly: формула, отрицательный edge→0, fractional, clamp max/min
"""

from __future__ import annotations

import numpy as np
import pytest

from crypto_analysis.ml_models.meta_labeler import (
    MetaLabeler,
    triple_barrier_labels,
)
from crypto_analysis.trading.position_sizing import kelly_fraction, position_size_pct


def _flat_series(n, price=100.0):
    close = np.full(n, price)
    return close, close.copy(), close.copy(), np.full(n, 1.0)


class TestTripleBarrier:
    def test_long_tp_hit_first(self):
        close = np.array([100.0, 100, 100, 100, 100])
        high = np.array([100.0, 100, 110, 100, 100])  # бар 2 пробивает TP
        low = np.array([100.0, 100, 100, 100, 100])
        atr = np.full(5, 2.0)
        labels = triple_barrier_labels(
            close,
            high,
            low,
            atr,
            [0],
            ["LONG"],
            tp_mult=2.0,
            sl_mult=2.0,
            max_hold=4,
            tp_max=0.08,
        )
        assert labels[0] == 1

    def test_long_sl_hit_first(self):
        close = np.array([100.0, 100, 100, 100, 100])
        high = np.array([100.0, 100, 100, 100, 100])
        low = np.array([100.0, 95, 100, 100, 100])  # бар 1 пробивает SL
        atr = np.full(5, 2.0)
        labels = triple_barrier_labels(
            close,
            high,
            low,
            atr,
            [0],
            ["LONG"],
            tp_mult=2.0,
            sl_mult=2.0,
            max_hold=4,
        )
        assert labels[0] == 0

    def test_timeout_is_zero(self):
        close, high, low, atr = _flat_series(6)
        labels = triple_barrier_labels(
            close,
            high,
            low,
            atr,
            [0],
            ["LONG"],
            tp_mult=2.0,
            sl_mult=2.0,
            max_hold=3,
        )
        assert labels[0] == 0

    def test_short_tp_hit_first(self):
        close = np.array([100.0, 100, 100, 100])
        high = np.array([100.0, 100, 100, 100])
        low = np.array([100.0, 90, 100, 100])  # цена падает → SHORT TP
        atr = np.full(4, 2.0)
        labels = triple_barrier_labels(
            close,
            high,
            low,
            atr,
            [0],
            ["SHORT"],
            tp_mult=2.0,
            sl_mult=2.0,
            max_hold=3,
            tp_max=0.08,
        )
        assert labels[0] == 1

    def test_sl_priority_within_bar(self):
        # один бар пробивает и SL и TP — SL приоритет (метка 0)
        close = np.array([100.0, 100, 100])
        high = np.array([100.0, 110, 100])
        low = np.array([100.0, 95, 100])
        atr = np.full(3, 2.0)
        labels = triple_barrier_labels(
            close,
            high,
            low,
            atr,
            [0],
            ["LONG"],
            tp_mult=2.0,
            sl_mult=2.0,
            max_hold=2,
        )
        assert labels[0] == 0

    def test_invalid_atr_skipped(self):
        close, high, low, _ = _flat_series(4)
        atr = np.array([0.0, 0.0, 0.0, 0.0])
        labels = triple_barrier_labels(
            close,
            high,
            low,
            atr,
            [0],
            ["LONG"],
            tp_mult=2.0,
            sl_mult=2.0,
            max_hold=3,
        )
        assert labels[0] == 0

    def test_length_mismatch_raises(self):
        close, high, low, atr = _flat_series(4)
        with pytest.raises(ValueError):
            triple_barrier_labels(
                close, high, low, atr, [0, 1], ["LONG"], tp_mult=2.0, sl_mult=2.0, max_hold=2
            )

    def test_multiple_signals(self):
        close = np.array([100.0] * 10)
        high = np.array([100.0] * 10)
        low = np.array([100.0] * 10)
        high[3] = 120  # сигнал 2 (idx=2) TP
        low[6] = 80  # сигнал 5 (idx=5) SL
        atr = np.full(10, 2.0)
        labels = triple_barrier_labels(
            close,
            high,
            low,
            atr,
            [2, 5],
            ["LONG", "LONG"],
            tp_mult=2.0,
            sl_mult=2.0,
            max_hold=3,
            tp_max=0.08,
        )
        assert labels[0] == 1
        assert labels[1] == 0


class TestMetaLabeler:
    def _make_data(self, n=400, n_feat=6, seed=0):
        rng = np.random.default_rng(seed)
        X = rng.standard_normal((n, n_feat))
        # таргет зависит от первой фичи → обучаемо
        y = (X[:, 0] + rng.normal(0, 0.5, n) > 0).astype(int)
        return X, y

    def test_fallback_when_too_few_samples(self):
        ml = MetaLabeler(min_samples=200)
        X, y = self._make_data(n=50)
        ml.fit(X, y)
        assert ml.fitted_ is False
        proba = ml.predict_proba_take(X[:5])
        assert np.allclose(proba, 1.0)  # pass-through

    def test_fallback_single_class(self):
        ml = MetaLabeler(min_samples=10)
        X = np.random.default_rng(0).standard_normal((50, 4))
        y = np.ones(50, dtype=int)
        ml.fit(X, y)
        assert ml.fitted_ is False

    def test_fit_and_predict(self):
        ml = MetaLabeler(min_samples=100)
        X, y = self._make_data(n=400)
        ml.fit(X, y)
        assert ml.fitted_ is True
        proba = ml.predict_proba_take(X)
        assert proba.shape == (400,)
        assert ((proba >= 0) & (proba <= 1)).all()

    def test_should_take_threshold(self):
        ml = MetaLabeler(min_samples=100, threshold=0.55)
        X, y = self._make_data(n=400)
        ml.fit(X, y)
        proba = ml.predict_proba_take(X)
        take = ml.should_take(X)
        assert np.array_equal(take, proba >= 0.55)

    def test_build_meta_targets_delegates(self):
        ml = MetaLabeler()
        close = np.array([100.0, 100, 100, 100])
        high = np.array([100.0, 100, 120, 100])
        low = np.array([100.0, 100, 100, 100])
        atr = np.full(4, 2.0)
        labels = ml.build_meta_targets(
            close, high, low, atr, [0], ["LONG"], tp_mult=2.0, sl_mult=2.0, max_hold=3
        )
        assert labels[0] == 1

    def test_unfitted_predict_is_fallback(self):
        ml = MetaLabeler(fallback_prob=1.0)
        assert ml.predict_proba_take(np.zeros((3, 4)))[0] == 1.0


class TestKelly:
    def test_kelly_formula(self):
        # p=0.6, rr=1 → f = 0.6 - 0.4 = 0.2
        assert kelly_fraction(0.6, 1.0) == pytest.approx(0.2)

    def test_kelly_negative_edge(self):
        # p=0.4, rr=1 → f = -0.2 (отрицательный)
        assert kelly_fraction(0.4, 1.0) < 0

    def test_kelly_higher_rr(self):
        # p=0.5, rr=2 → f = (0.5*2 - 0.5)/2 = 0.25
        assert kelly_fraction(0.5, 2.0) == pytest.approx(0.25)

    def test_kelly_zero_rr(self):
        assert kelly_fraction(0.6, 0.0) == 0.0

    def test_position_size_fractional(self):
        # full kelly 0.2, quarter → 0.05
        assert position_size_pct(0.6, 1.0, kelly_mult=0.25, max_pct=0.08) == pytest.approx(0.05)

    def test_position_size_negative_edge_zero(self):
        assert position_size_pct(0.4, 1.0) == 0.0

    def test_position_size_clamped_to_max(self):
        # большой edge → зажат в max_pct
        assert position_size_pct(0.95, 3.0, kelly_mult=1.0, max_pct=0.08) == pytest.approx(0.08)

    def test_position_size_min_floor(self):
        assert position_size_pct(0.3, 1.0, min_pct=0.01) == pytest.approx(0.01)
