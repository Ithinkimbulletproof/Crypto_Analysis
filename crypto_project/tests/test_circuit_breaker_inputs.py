"""Тесты адаптера сбора входов circuit breaker (Фаза 4.1)."""

from datetime import timedelta

import pytest
from django.utils import timezone

from crypto_analysis.models import MarketData, TradeRecord
from crypto_analysis.trading.circuit_breaker_inputs import (
    daily_pnl_pct,
    data_stale_minutes,
    gather_inputs,
    rolling_drawdown_and_streak,
    vol_ratio,
)

PAIR = "BTC/USDT"


def _mk_trade(pnl, exit_dt, currency=PAIR):
    return TradeRecord.objects.create(
        currency=currency,
        horizon="24h",
        direction="LONG",
        signal_strength="strong",
        confidence=0.7,
        entry_price=100.0,
        entry_time=exit_dt - timedelta(hours=1),
        exit_price=101.0,
        exit_time=exit_dt,
        sl_price=98.0,
        tp_price=103.0,
        sl_percent=0.02,
        tp_percent=0.03,
        pnl_percent=pnl,
        exit_reason=("SL" if pnl <= 0 else "TP"),
    )


def _mk_bar(dt, high, low, close, currency=PAIR):
    return MarketData.objects.create(
        cryptocurrency=currency,
        date=dt,
        open_price=close,
        high_price=high,
        low_price=low,
        close_price=close,
        volume=1.0,
    )


@pytest.mark.django_db
class TestDailyPnl:
    def test_sums_today_only(self):
        now = timezone.now()
        _mk_trade(2.0, now)
        _mk_trade(-1.5, now)
        _mk_trade(5.0, now - timedelta(days=2))
        assert daily_pnl_pct(PAIR) == pytest.approx(0.5)

    def test_none_when_empty(self):
        assert daily_pnl_pct(PAIR) is None


@pytest.mark.django_db
class TestDrawdownStreak:
    def test_consecutive_losses(self):
        now = timezone.now()
        _mk_trade(3.0, now - timedelta(hours=4))
        _mk_trade(-1.0, now - timedelta(hours=3))
        _mk_trade(-1.0, now - timedelta(hours=2))
        _mk_trade(-1.0, now - timedelta(hours=1))
        dd, consec = rolling_drawdown_and_streak(PAIR)
        assert consec == 3
        assert dd is not None and dd > 0

    def test_none_when_empty(self):
        dd, consec = rolling_drawdown_and_streak(PAIR)
        assert dd is None
        assert consec == 0


@pytest.mark.django_db
class TestVolRatio:
    def test_spike_ratio_above_one(self):
        now = timezone.now()
        n = 96
        for i in range(n):
            dt = now - timedelta(hours=(n - i))
            if i >= n - 24:
                _mk_bar(dt, high=110, low=90, close=100)
            else:
                _mk_bar(dt, high=101, low=99, close=100)
        r = vol_ratio(PAIR)
        assert r is not None and r > 1.5

    def test_none_when_insufficient(self):
        now = timezone.now()
        for i in range(10):
            _mk_bar(now - timedelta(hours=i), 101, 99, 100)
        assert vol_ratio(PAIR) is None


@pytest.mark.django_db
class TestDataStale:
    def test_minutes_since_last(self):
        _mk_bar(timezone.now() - timedelta(minutes=45), 101, 99, 100)
        m = data_stale_minutes(PAIR)
        assert m is not None and 40 < m < 50

    def test_none_when_empty(self):
        assert data_stale_minutes(PAIR) is None


@pytest.mark.django_db
class TestGatherInputs:
    def test_assembles_and_passthrough(self):
        now = timezone.now()
        _mk_trade(-2.0, now)
        _mk_bar(now - timedelta(minutes=10), 101, 99, 100)
        inp = gather_inputs(PAIR, cascade_risk=0.6)
        assert inp.daily_pnl_pct == pytest.approx(-2.0)
        assert inp.consecutive_losses == 1
        assert inp.cascade_risk == 0.6
        assert inp.data_stale_minutes is not None and inp.data_stale_minutes < 20
        assert inp.vol_ratio is None
