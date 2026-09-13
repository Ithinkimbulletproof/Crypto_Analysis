"""
Phase 2.2 part B+C — tests for `trading/funding_adjuster.py`.

Покрытие:

* `_normalize_direction`: long/short tokens, регистр, ValueError на мусоре
* `expected_funding_cost`: math factor, edge cases (negative bars,
  zero interval), arithmetic correctness
* `adjust_tp_for_funding`:
    - LONG positive funding → TP wider
    - LONG negative funding → TP narrower (получаем funding)
    - SHORT positive funding → TP narrower (получаем)
    - SHORT negative funding → TP wider (платим)
    - holding_bars=0 → tp без изменений
    - direction case-insensitive, alias buy/sell
* `funding_confidence_modifier`:
    - LONG + extreme positive → 0.85
    - SHORT + extreme positive → 1.10
    - LONG + extreme negative → 1.10
    - SHORT + extreme negative → 0.85
    - moderate funding (на пороге, под порогом) → 1.0
    - NaN funding → 1.0 (no adjustment)
    - extreme_threshold ≤ 0 → ValueError
"""

from __future__ import annotations

import pytest

from crypto_analysis.trading.funding_adjuster import (
    COUNTER_TREND_BOOST,
    CROWDED_PENALTY,
    DEFAULT_EXTREME_THRESHOLD,
    NEUTRAL,
    _normalize_direction,
    adjust_tp_for_funding,
    expected_funding_cost,
    funding_confidence_modifier,
)

# ───────────────────────────────────────────────────────────────
# _normalize_direction
# ───────────────────────────────────────────────────────────────


class TestNormalizeDirection:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("long", "long"),
            ("LONG", "long"),
            ("Long", "long"),
            ("buy", "long"),
            ("BUY", "long"),
            ("1", "long"),
            ("+1", "long"),
            ("bull", "long"),
            ("short", "short"),
            ("SHORT", "short"),
            ("sell", "short"),
            ("-1", "short"),
            ("bear", "short"),
        ],
    )
    def test_aliases(self, raw, expected):
        assert _normalize_direction(raw) == expected

    @pytest.mark.parametrize("raw", ["", "neutral", "flat", None, "buy_long"])
    def test_invalid(self, raw):
        with pytest.raises(ValueError):
            _normalize_direction(raw)


# ───────────────────────────────────────────────────────────────
# expected_funding_cost
# ───────────────────────────────────────────────────────────────


class TestExpectedFundingCost:
    def test_basic_factor(self):
        # 24 bars / 8h = 3 платежа
        assert expected_funding_cost(0.0001, 24) == pytest.approx(0.0003)
        # 36 bars / 8h = 4.5
        assert expected_funding_cost(0.0001, 36) == pytest.approx(0.00045)

    def test_zero_holding(self):
        assert expected_funding_cost(0.001, 0) == 0.0

    def test_negative_funding_propagates(self):
        # Negative funding rate → negative cost (we receive)
        assert expected_funding_cost(-0.0001, 24) == pytest.approx(-0.0003)

    def test_negative_holding_raises(self):
        with pytest.raises(ValueError):
            expected_funding_cost(0.0001, -1)

    def test_zero_interval_raises(self):
        with pytest.raises(ValueError):
            expected_funding_cost(0.0001, 24, funding_interval_hours=0)


# ───────────────────────────────────────────────────────────────
# adjust_tp_for_funding
# ───────────────────────────────────────────────────────────────


class TestAdjustTpForFunding:
    def test_long_positive_funding_widens_tp(self):
        # LONG платит positive funding → TP должен быть шире (увеличен)
        tp = adjust_tp_for_funding(0.02, 0.0001, 24, "long")
        assert tp == pytest.approx(0.02 + 0.0003)

    def test_long_negative_funding_tightens_tp(self):
        # LONG получает при negative funding → tp + (negative cost) = меньше
        tp = adjust_tp_for_funding(0.02, -0.0001, 24, "long")
        assert tp == pytest.approx(0.02 - 0.0003)

    def test_short_positive_funding_tightens_tp(self):
        # SHORT получает при positive funding → tp - cost (cost>0) = меньше
        tp = adjust_tp_for_funding(0.02, 0.0001, 24, "short")
        assert tp == pytest.approx(0.02 - 0.0003)

    def test_short_negative_funding_widens_tp(self):
        # SHORT платит при negative funding → tp - (negative cost) = больше
        tp = adjust_tp_for_funding(0.02, -0.0001, 24, "short")
        assert tp == pytest.approx(0.02 + 0.0003)

    def test_zero_holding_no_change(self):
        for direction in ("long", "short"):
            assert adjust_tp_for_funding(0.05, 0.001, 0, direction) == pytest.approx(0.05)

    def test_zero_funding_no_change(self):
        assert adjust_tp_for_funding(0.05, 0.0, 36, "long") == pytest.approx(0.05)

    def test_aliases(self):
        # buy = long, sell = short
        assert adjust_tp_for_funding(0.02, 0.0001, 24, "buy") == adjust_tp_for_funding(
            0.02, 0.0001, 24, "long"
        )
        assert adjust_tp_for_funding(0.02, 0.0001, 24, "sell") == adjust_tp_for_funding(
            0.02, 0.0001, 24, "short"
        )

    def test_invalid_direction(self):
        with pytest.raises(ValueError):
            adjust_tp_for_funding(0.02, 0.0001, 24, "neutral")

    def test_returns_float(self):
        out = adjust_tp_for_funding(0.02, 0.0001, 24, "long")
        assert isinstance(out, float)


# ───────────────────────────────────────────────────────────────
# funding_confidence_modifier
# ───────────────────────────────────────────────────────────────


class TestFundingConfidenceModifierVip0Default:
    """
    Дефолтное поведение (VIP 0-safe, FUNDING_CARRY_BOOST_ENABLED=False):
    только penalty crowded-стороне, противоположная сторона = NEUTRAL.

    Это критично для VIP 0 (Bybit round-trip 0.075% > funding 0.01-0.03%):
    boost противоположной стороны = скрытый минусовой carry-trade.
    """

    def test_long_extreme_positive_penalty(self):
        assert funding_confidence_modifier(0.0002, "long") == CROWDED_PENALTY

    def test_short_extreme_negative_penalty(self):
        assert funding_confidence_modifier(-0.0002, "short") == CROWDED_PENALTY

    def test_short_extreme_positive_no_boost_at_vip0(self):
        """VIP 0: SHORT при extreme positive funding — НЕТ boost."""
        assert funding_confidence_modifier(0.0002, "short") == NEUTRAL

    def test_long_extreme_negative_no_boost_at_vip0(self):
        """VIP 0: LONG при extreme negative funding — НЕТ boost."""
        assert funding_confidence_modifier(-0.0002, "long") == NEUTRAL

    def test_at_threshold_no_adjustment(self):
        assert (
            funding_confidence_modifier(
                DEFAULT_EXTREME_THRESHOLD,
                "long",
            )
            == NEUTRAL
        )
        assert (
            funding_confidence_modifier(
                -DEFAULT_EXTREME_THRESHOLD,
                "short",
            )
            == NEUTRAL
        )

    def test_below_threshold_no_adjustment(self):
        for direction in ("long", "short"):
            for fr in (0.0, 0.00005, -0.00005, 0.00009, -0.00009):
                assert funding_confidence_modifier(fr, direction) == NEUTRAL

    def test_nan_funding_no_adjustment(self):
        for direction in ("long", "short"):
            assert (
                funding_confidence_modifier(
                    float("nan"),
                    direction,
                )
                == NEUTRAL
            )

    def test_none_funding_no_adjustment(self):
        for direction in ("long", "short"):
            assert funding_confidence_modifier(None, direction) == NEUTRAL

    def test_custom_threshold(self):
        assert (
            funding_confidence_modifier(
                0.0005,
                "long",
                extreme_threshold=0.001,
            )
            == NEUTRAL
        )

    def test_invalid_threshold(self):
        with pytest.raises(ValueError):
            funding_confidence_modifier(0.001, "long", extreme_threshold=0)

    def test_invalid_direction(self):
        with pytest.raises(ValueError):
            funding_confidence_modifier(0.001, "neutral")


class TestFundingConfidenceModifierVip3Plus:
    """
    Режим с включённым carry boost (только при VIP 3+ / native rebate).
    Включается через carry_boost_enabled=True (или глобальный флаг
    FUNDING_CARRY_BOOST_ENABLED). Symmetric: и penalty, и boost.
    """

    def test_short_positive_funding_gets_boost(self):
        assert (
            funding_confidence_modifier(
                0.0002,
                "short",
                carry_boost_enabled=True,
            )
            == COUNTER_TREND_BOOST
        )

    def test_long_negative_funding_gets_boost(self):
        assert (
            funding_confidence_modifier(
                -0.0002,
                "long",
                carry_boost_enabled=True,
            )
            == COUNTER_TREND_BOOST
        )

    def test_crowded_side_still_penalised_when_boost_on(self):
        """Penalty crowded-стороны работает в обоих режимах."""
        assert (
            funding_confidence_modifier(
                0.0002,
                "long",
                carry_boost_enabled=True,
            )
            == CROWDED_PENALTY
        )
        assert (
            funding_confidence_modifier(
                -0.0002,
                "short",
                carry_boost_enabled=True,
            )
            == CROWDED_PENALTY
        )

    def test_explicit_false_overrides_global_flag(self):
        """
        carry_boost_enabled=False явно отключает boost даже если
        глобальный флаг True (для unit-тестируемых live путей).
        """
        assert (
            funding_confidence_modifier(
                0.0002,
                "short",
                carry_boost_enabled=False,
            )
            == NEUTRAL
        )


class TestVip0LockoutFlagDefault:
    """Регресс-тест: глобальный FUNDING_CARRY_BOOST_ENABLED должен быть
    False, иначе на VIP 0 включается скрытый минусовой carry-trade."""

    def test_global_flag_disabled_by_default(self):
        from crypto_analysis.trading.strategy_config import (
            FUNDING_CARRY_BOOST_ENABLED,
        )

        assert FUNDING_CARRY_BOOST_ENABLED is False, (
            "FUNDING_CARRY_BOOST_ENABLED must remain False until VIP 3+. See Phase 2.3 lockout."
        )
