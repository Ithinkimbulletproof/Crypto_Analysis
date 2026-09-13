"""Тесты ATR Chandelier trailing (Фаза 4.2) — чистый evaluator."""

import pytest

from crypto_analysis.trading.chandelier_trailing import (
    ChandelierState,
    chandelier_stop,
    partial_tp_fraction,
    regime_adjusted_k,
    update_trailing,
)


class TestStopFormula:
    def test_long(self):
        assert chandelier_stop("LONG", 100.0, 2.0, 3.0) == pytest.approx(94.0)

    def test_short(self):
        assert chandelier_stop("SHORT", 100.0, 2.0, 3.0) == pytest.approx(106.0)


class TestRegimeK:
    def test_trend_looser_than_range(self):
        assert regime_adjusted_k("trending_up") > regime_adjusted_k("ranging")

    def test_unknown_falls_back(self):
        assert regime_adjusted_k("weird", base_k=2.7) == 2.7


class TestUpdateTrailing:
    def _long(self, stop=90.0, extreme=100.0, activated=True):
        return ChandelierState(
            "LONG",
            entry_price=100.0,
            extreme_price=extreme,
            trailing_stop=stop,
            activated=activated,
        )

    def test_ratchets_up_on_new_high(self):
        st = self._long(stop=91.0, extreme=100.0)
        st2, hit = update_trailing(st, high=110.0, low=105.0, atr=2.0, regime="trending_up")
        assert not hit
        assert st2.extreme_price == 110.0
        assert st2.trailing_stop > 91.0

    def test_never_lowers_stop(self):
        st = self._long(stop=104.0, extreme=110.0)
        st2, _ = update_trailing(st, high=106.0, low=105.0, atr=2.0, regime="trending_up")
        assert st2.trailing_stop >= 104.0

    def test_stop_hit_uses_current_stop_before_ratchet(self):
        st = self._long(stop=104.0, extreme=110.0)
        _st2, hit = update_trailing(st, high=108.0, low=103.0, atr=2.0, regime="trending_up")
        assert hit is True

    def test_not_activated_until_favorable_move(self):
        st = ChandelierState(
            "LONG", entry_price=100.0, extreme_price=100.5, trailing_stop=95.0, activated=False
        )
        st2, _ = update_trailing(st, high=100.5, low=99.0, atr=2.0, regime="ranging")
        assert st2.activated is False
        assert st2.trailing_stop == 95.0

    def test_activates_after_one_atr(self):
        st = ChandelierState(
            "LONG", entry_price=100.0, extreme_price=100.0, trailing_stop=95.0, activated=False
        )
        st2, _ = update_trailing(st, high=103.0, low=100.0, atr=2.0, regime="ranging")
        assert st2.activated is True
        assert st2.trailing_stop > 95.0

    def test_short_symmetric(self):
        st = ChandelierState(
            "SHORT", entry_price=100.0, extreme_price=100.0, trailing_stop=105.0, activated=True
        )
        st2, hit = update_trailing(st, high=98.0, low=90.0, atr=2.0, regime="trending_down")
        assert not hit
        assert st2.extreme_price == 90.0
        assert st2.trailing_stop < 105.0

    def test_ranging_stop_tighter_than_trending(self):
        base = self._long(stop=90.0, extreme=100.0)
        st_range, _ = update_trailing(base, high=110.0, low=105.0, atr=2.0, regime="ranging")
        st_trend, _ = update_trailing(base, high=110.0, low=105.0, atr=2.0, regime="trending_up")
        assert st_range.trailing_stop > st_trend.trailing_stop


class TestPartialTP:
    def test_below_first_level(self):
        assert partial_tp_fraction("LONG", 100.0, 101.0, atr=2.0) == 0.0

    def test_first_level(self):
        assert partial_tp_fraction("LONG", 100.0, 103.0, atr=2.0) == pytest.approx(0.25)

    def test_second_level_cumulative(self):
        assert partial_tp_fraction("LONG", 100.0, 106.0, atr=2.0) == pytest.approx(0.5)

    def test_short_direction(self):
        assert partial_tp_fraction("SHORT", 100.0, 97.0, atr=2.0) == pytest.approx(0.25)

    def test_zero_atr(self):
        assert partial_tp_fraction("LONG", 100.0, 110.0, atr=0.0) == 0.0
