"""Тесты spoof-детектора (Фаза 5.2) — чистый evaluator поверх WallEvent."""
from datetime import datetime, timedelta
from types import SimpleNamespace

from crypto_analysis.trading.spoof_detector import (
    is_spoof,
    recent_spoofs,
    spoof_bias,
    spoof_pressure,
)

_BASE = datetime(2026, 7, 8, 12, 0, 0)


def _wall(side="bid", disappeared=True, filled=False, duration=4.0,
          size=600_000.0, when=None):
    spawned = when or _BASE
    return SimpleNamespace(
        side=side,
        spawned_at=spawned,
        disappeared_at=(spawned + timedelta(seconds=duration)) if disappeared else None,
        duration_sec=duration if disappeared else None,
        was_filled=filled,
        initial_size_usd=size,
    )


class TestIsSpoof:
    def test_short_unfilled_is_spoof(self):
        assert is_spoof(_wall(duration=4.0)) is True

    def test_filled_not_spoof(self):
        assert is_spoof(_wall(filled=True)) is False

    def test_active_not_spoof(self):
        assert is_spoof(_wall(disappeared=False)) is False

    def test_long_lived_not_spoof(self):
        assert is_spoof(_wall(duration=12.0)) is False

    def test_below_min_size_not_spoof(self):
        assert is_spoof(_wall(size=100_000.0), min_size_usd=500_000.0) is False


class TestSpoofBias:
    def test_bid_spoof_bearish(self):
        assert spoof_bias(_wall(side="bid")) == "bearish"

    def test_ask_spoof_bullish(self):
        assert spoof_bias(_wall(side="ask")) == "bullish"

    def test_non_spoof_neutral(self):
        assert spoof_bias(_wall(filled=True)) == "neutral"


class TestRecentSpoofs:
    def test_in_window_included(self):
        now = _BASE + timedelta(minutes=5)
        walls = [_wall(when=_BASE)]
        assert len(recent_spoofs(walls, now, minutes=15)) == 1

    def test_outside_window_excluded(self):
        now = _BASE + timedelta(minutes=5)
        walls = [_wall(when=_BASE - timedelta(minutes=20))]
        assert recent_spoofs(walls, now, minutes=15) == []

    def test_filled_excluded(self):
        now = _BASE + timedelta(minutes=5)
        walls = [_wall(when=_BASE, filled=True)]
        assert recent_spoofs(walls, now) == []


class TestSpoofPressure:
    def test_bid_dominant_bearish(self):
        now = _BASE + timedelta(minutes=5)
        walls = [_wall(side="bid"), _wall(side="bid"), _wall(side="ask")]
        p = spoof_pressure(walls, now)
        assert p["bias"] == "bearish"
        assert p["bid_spoofs"] == 2 and p["ask_spoofs"] == 1

    def test_ask_dominant_bullish(self):
        now = _BASE + timedelta(minutes=5)
        walls = [_wall(side="ask"), _wall(side="ask")]
        assert spoof_pressure(walls, now)["bias"] == "bullish"

    def test_balanced_neutral(self):
        now = _BASE + timedelta(minutes=5)
        walls = [_wall(side="bid"), _wall(side="ask")]
        assert spoof_pressure(walls, now)["bias"] == "neutral"

    def test_no_spoofs_neutral(self):
        now = _BASE + timedelta(minutes=5)
        walls = [_wall(filled=True), _wall(disappeared=False)]
        p = spoof_pressure(walls, now)
        assert p["total"] == 0 and p["bias"] == "neutral"
