"""
tests for `trading/funding_timer.py::FundingCycleManager`.

Покрытие:

* Конструктор: defaults / custom / validation (negative window, empty cutoffs)
* `_normalize_side` / `_ensure_utc`: aliases, naive→UTC, tz-aware preserve
* `next_cutoff`:
    - в течение дня (после 16:00 → 00:00 завтра)
    - ровно в момент cutoff (00:00:00.000) → возвращает следующий
    - между cutoffs
    - utc-naive дата трактуется как UTC
* `should_delay_entry`:
    - вне окна → (False, None) даже при unfavorable funding
    - в окне + favorable funding → (False, None) (не farm'им)
    - в окне + unfavorable LONG → (True, cutoff + 1m)
    - в окне + unfavorable SHORT → (True, cutoff + 1m)
    - funding=0 → не unfavorable, no delay
    - NaN funding → no delay
    - None funding → no delay
* `evaluate`: reason — содержательный для логов
* End-to-end: симуляция последовательности now_utc вокруг cutoff
"""

from __future__ import annotations

from datetime import UTC, datetime, time, timedelta, timezone

import pytest

from crypto_analysis.trading.funding_timer import (
    DEFAULT_CUTOFFS_UTC,
    FundingCycleManager,
)

UTC = UTC


# ───────────────────────────────────────────────────────────────
# Construction / validation
# ───────────────────────────────────────────────────────────────


class TestConstruction:
    def test_defaults(self):
        m = FundingCycleManager()
        assert m.avoid_window_min == 15
        assert m.resume_delay_min == 1
        assert m.cutoffs_utc == DEFAULT_CUTOFFS_UTC

    def test_custom_window(self):
        m = FundingCycleManager(
            avoid_window_min=30,
            resume_delay_min=5,
        )
        assert m.avoid_window_min == 30
        assert m.resume_delay_min == 5

    def test_custom_cutoffs_sorted(self):
        m = FundingCycleManager(
            cutoffs_utc=(time(16, 0), time(0, 0), time(8, 0)),
        )
        assert m.cutoffs_utc == (time(0, 0), time(8, 0), time(16, 0))

    def test_negative_window_raises(self):
        with pytest.raises(ValueError):
            FundingCycleManager(avoid_window_min=-1)

    def test_negative_resume_raises(self):
        with pytest.raises(ValueError):
            FundingCycleManager(resume_delay_min=-1)

    def test_empty_cutoffs_raises(self):
        with pytest.raises(ValueError):
            FundingCycleManager(cutoffs_utc=())


# ───────────────────────────────────────────────────────────────
# next_cutoff
# ───────────────────────────────────────────────────────────────


class TestNextCutoff:
    def test_morning_finds_08(self):
        m = FundingCycleManager()
        now = datetime(2026, 5, 11, 7, 30, tzinfo=UTC)
        assert m.next_cutoff(now) == datetime(2026, 5, 11, 8, 0, tzinfo=UTC)

    def test_after_16_finds_00_next_day(self):
        m = FundingCycleManager()
        now = datetime(2026, 5, 11, 23, 45, tzinfo=UTC)
        assert m.next_cutoff(now) == datetime(2026, 5, 12, 0, 0, tzinfo=UTC)

    def test_midday_finds_16(self):
        m = FundingCycleManager()
        now = datetime(2026, 5, 11, 13, 15, tzinfo=UTC)
        assert m.next_cutoff(now) == datetime(2026, 5, 11, 16, 0, tzinfo=UTC)

    def test_exactly_on_cutoff_returns_next(self):
        """Если now == cutoff (миллисекунд=0) — этот cutoff уже считается
        пройденным, возвращается следующий."""
        m = FundingCycleManager()
        now = datetime(2026, 5, 11, 8, 0, 0, tzinfo=UTC)
        assert m.next_cutoff(now) == datetime(2026, 5, 11, 16, 0, tzinfo=UTC)

    def test_naive_datetime_treated_as_utc(self):
        m = FundingCycleManager()
        now_naive = datetime(2026, 5, 11, 7, 30)
        assert m.next_cutoff(now_naive) == datetime(
            2026,
            5,
            11,
            8,
            0,
            tzinfo=UTC,
        )

    def test_other_timezone_converted(self):
        m = FundingCycleManager()
        # 10:00 UTC+3 = 07:00 UTC → next cutoff 08:00 UTC
        msk = timezone(timedelta(hours=3))
        now = datetime(2026, 5, 11, 10, 0, tzinfo=msk)
        assert m.next_cutoff(now) == datetime(2026, 5, 11, 8, 0, tzinfo=UTC)

    def test_custom_cutoffs(self):
        m = FundingCycleManager(cutoffs_utc=(time(4, 0), time(20, 0)))
        now = datetime(2026, 5, 11, 5, 0, tzinfo=UTC)
        assert m.next_cutoff(now) == datetime(2026, 5, 11, 20, 0, tzinfo=UTC)


# ───────────────────────────────────────────────────────────────
# should_delay_entry — основные комбинации
# ───────────────────────────────────────────────────────────────


class TestShouldDelayEntry:
    def test_out_of_window_no_delay(self):
        m = FundingCycleManager()
        # 30 мин до cutoff, окно 15 → out
        now = datetime(2026, 5, 11, 7, 30, tzinfo=UTC)
        delay, resume = m.should_delay_entry(
            now,
            predicted_funding=0.001,
            side="LONG",
        )
        assert delay is False
        assert resume is None

    def test_in_window_unfavorable_long_delays(self):
        m = FundingCycleManager()
        # 5 мин до 08:00, LONG, fr>0 → платим → delay
        now = datetime(2026, 5, 11, 7, 55, tzinfo=UTC)
        delay, resume = m.should_delay_entry(
            now,
            predicted_funding=0.0003,
            side="LONG",
        )
        assert delay is True
        assert resume == datetime(2026, 5, 11, 8, 1, tzinfo=UTC)

    def test_in_window_unfavorable_short_delays(self):
        m = FundingCycleManager()
        now = datetime(2026, 5, 11, 7, 50, tzinfo=UTC)
        delay, resume = m.should_delay_entry(
            now,
            predicted_funding=-0.0005,
            side="SHORT",
        )
        assert delay is True
        assert resume == datetime(2026, 5, 11, 8, 1, tzinfo=UTC)

    def test_in_window_favorable_long_no_delay(self):
        """В окне, но funding нам выгоден (negative для LONG = получаем).
        НЕ задерживаем — это превратило бы avoidance в farming."""
        m = FundingCycleManager()
        now = datetime(2026, 5, 11, 7, 50, tzinfo=UTC)
        delay, resume = m.should_delay_entry(
            now,
            predicted_funding=-0.0003,
            side="LONG",
        )
        assert delay is False
        assert resume is None

    def test_in_window_favorable_short_no_delay(self):
        m = FundingCycleManager()
        now = datetime(2026, 5, 11, 7, 50, tzinfo=UTC)
        delay, resume = m.should_delay_entry(
            now,
            predicted_funding=0.0003,
            side="SHORT",
        )
        assert delay is False
        assert resume is None

    def test_zero_funding_not_unfavorable(self):
        m = FundingCycleManager()
        now = datetime(2026, 5, 11, 7, 50, tzinfo=UTC)
        for side in ("LONG", "SHORT"):
            delay, _resume = m.should_delay_entry(
                now,
                predicted_funding=0.0,
                side=side,
            )
            assert delay is False, f"side={side} should not delay on fr=0"

    def test_nan_funding_no_delay(self):
        m = FundingCycleManager()
        now = datetime(2026, 5, 11, 7, 55, tzinfo=UTC)
        delay, _ = m.should_delay_entry(
            now,
            predicted_funding=float("nan"),
            side="LONG",
        )
        assert delay is False

    def test_none_funding_no_delay(self):
        m = FundingCycleManager()
        now = datetime(2026, 5, 11, 7, 55, tzinfo=UTC)
        delay, _ = m.should_delay_entry(
            now,
            predicted_funding=None,
            side="LONG",
        )
        assert delay is False

    def test_invalid_funding_string_no_delay(self):
        m = FundingCycleManager()
        now = datetime(2026, 5, 11, 7, 55, tzinfo=UTC)
        delay, _ = m.should_delay_entry(
            now,
            predicted_funding="garbage",
            side="LONG",
        )
        assert delay is False

    def test_at_window_boundary_inclusive(self):
        """Ровно 15 минут до cutoff — это в окне (inclusive)."""
        m = FundingCycleManager(avoid_window_min=15)
        now = datetime(2026, 5, 11, 7, 45, tzinfo=UTC)
        delay, _resume = m.should_delay_entry(
            now,
            predicted_funding=0.0003,
            side="LONG",
        )
        assert delay is True

    def test_just_outside_window(self):
        """16 минут — уже снаружи."""
        m = FundingCycleManager(avoid_window_min=15)
        now = datetime(2026, 5, 11, 7, 44, tzinfo=UTC)
        delay, _ = m.should_delay_entry(
            now,
            predicted_funding=0.0003,
            side="LONG",
        )
        assert delay is False

    def test_side_aliases(self):
        m = FundingCycleManager()
        now = datetime(2026, 5, 11, 7, 55, tzinfo=UTC)
        for buy_alias in ("long", "Long", "BUY", "1", "+1", "bull"):
            delay, _ = m.should_delay_entry(
                now,
                predicted_funding=0.0003,
                side=buy_alias,
            )
            assert delay is True, f"alias {buy_alias!r} broken"
        for sell_alias in ("short", "SHORT", "Sell", "-1", "bear"):
            delay, _ = m.should_delay_entry(
                now,
                predicted_funding=-0.0003,
                side=sell_alias,
            )
            assert delay is True, f"alias {sell_alias!r} broken"

    def test_invalid_side_raises(self):
        m = FundingCycleManager()
        now = datetime(2026, 5, 11, 7, 55, tzinfo=UTC)
        for bad in ("neutral", "", None, "FLAT"):
            with pytest.raises(ValueError):
                m.should_delay_entry(now, 0.0003, side=bad)


# ───────────────────────────────────────────────────────────────
# evaluate (with reason)
# ───────────────────────────────────────────────────────────────


class TestEvaluate:
    def test_reason_explains_window(self):
        m = FundingCycleManager()
        now = datetime(2026, 5, 11, 7, 0, tzinfo=UTC)
        d = m.evaluate(now, 0.0003, "LONG")
        assert d.should_delay is False
        assert "out of avoid window" in d.reason
        assert d.minutes_to_cutoff == pytest.approx(60.0)

    def test_reason_explains_favorable(self):
        m = FundingCycleManager()
        now = datetime(2026, 5, 11, 7, 50, tzinfo=UTC)
        d = m.evaluate(now, -0.0003, "LONG")
        assert d.should_delay is False
        assert "favorable" in d.reason
        assert d.unfavorable is False

    def test_reason_explains_defer(self):
        m = FundingCycleManager()
        now = datetime(2026, 5, 11, 7, 50, tzinfo=UTC)
        d = m.evaluate(now, 0.0003, "LONG")
        assert d.should_delay is True
        assert "defer entry" in d.reason
        assert d.unfavorable is True
        assert d.resume_at == datetime(2026, 5, 11, 8, 1, tzinfo=UTC)


# ───────────────────────────────────────────────────────────────
# End-to-end: walk через час around cutoff
# ───────────────────────────────────────────────────────────────


class TestWalkAroundCutoff:
    def test_minute_by_minute_state(self):
        m = FundingCycleManager(
            avoid_window_min=15,
            resume_delay_min=1,
        )
        # LONG, positive funding → должны delay в окне 07:45..07:59
        cutoff = datetime(2026, 5, 11, 8, 0, tzinfo=UTC)

        # 07:30 — снаружи окна
        d1 = m.evaluate(cutoff - timedelta(minutes=30), 0.0003, "LONG")
        assert d1.should_delay is False

        # 07:45 — на границе (inclusive)
        d2 = m.evaluate(cutoff - timedelta(minutes=15), 0.0003, "LONG")
        assert d2.should_delay is True
        assert d2.resume_at == cutoff + timedelta(minutes=1)

        # 07:55 — внутри окна
        d3 = m.evaluate(cutoff - timedelta(minutes=5), 0.0003, "LONG")
        assert d3.should_delay is True

        # 08:00 ровно — cutoff УЖЕ прошёл, next_cutoff = 16:00
        d4 = m.evaluate(cutoff, 0.0003, "LONG")
        assert d4.should_delay is False
        assert d4.next_cutoff == datetime(2026, 5, 11, 16, 0, tzinfo=UTC)

        # 08:01 — вход снова разрешён (далеко от 16:00)
        d5 = m.evaluate(cutoff + timedelta(minutes=1), 0.0003, "LONG")
        assert d5.should_delay is False

    def test_short_side_same_window_opposite_funding(self):
        m = FundingCycleManager()
        cutoff = datetime(2026, 5, 11, 16, 0, tzinfo=UTC)
        now = cutoff - timedelta(minutes=5)
        # SHORT с negative funding → платим → delay
        d_unfav = m.evaluate(now, -0.0002, "SHORT")
        assert d_unfav.should_delay is True
        # SHORT с positive funding → получаем → НЕ delay (no farming)
        d_fav = m.evaluate(now, 0.0002, "SHORT")
        assert d_fav.should_delay is False
