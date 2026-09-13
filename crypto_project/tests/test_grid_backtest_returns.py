"""return-series из simulate_grid_on_history; G0.4 — fee-floor паритет в симе.

* bar_returns / equity_curve выровнены по барам
* sum(bar_returns) == total_pnl; equity_curve[-1] == total_pnl
* fee-floor: большой min_net_edge раздвигает шаг → меньше сделок
* params реально прокидываются в сим
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from crypto_analysis.trading.grid_backtest import simulate_grid_on_history
from crypto_analysis.trading.grid_trading import DEFAULT_GRID_PARAMS


def _osc_history(n=800, period=10, amp=0.06, base=100.0, noise=0.0005, seed=0):
    """Колеблющийся ряд (синус + шум). Период < окна BB(20) ⇒ скользящее среднее
    ≈ истинному, полоса центрируется, уровни достижимы — грид стабильно торгует."""
    rng = np.random.default_rng(seed)
    i = np.arange(n)
    close = base * (1 + amp * np.sin(2 * np.pi * i / period)) + rng.normal(0, base * noise, n)
    close = np.clip(close, 1.0, None)
    return pd.DataFrame(
        {
            "date": pd.date_range("2025-01-01", periods=n, freq="h"),
            "close_price": close,
            "high_price": close * 1.002,
            "low_price": close * 0.998,
        }
    )


def _ranging_signals(n):
    return pd.DataFrame({"hmm_state": np.zeros(n, dtype=int)})


def _low_adx(n, val=15.0):
    return pd.Series([val] * n)


class TestReturnSeries:
    def test_lengths_aligned(self):
        h = _osc_history()
        res = simulate_grid_on_history(
            h,
            _ranging_signals(len(h)),
            _low_adx(len(h)),
            "BTC_USDT",
            signal_pairs=None,
            collect_trades=False,
        )
        assert len(res.bar_returns) == len(h)
        assert len(res.equity_curve) == len(h)

    def test_start_index_offset(self):
        h = _osc_history()
        start = 50
        res = simulate_grid_on_history(
            h,
            _ranging_signals(len(h)),
            _low_adx(len(h)),
            "BTC_USDT",
            start_index=start,
            signal_pairs=None,
            collect_trades=False,
        )
        assert len(res.bar_returns) == len(h) - start

    def test_sum_matches_total_pnl(self):
        h = _osc_history()
        res = simulate_grid_on_history(
            h,
            _ranging_signals(len(h)),
            _low_adx(len(h)),
            "BTC_USDT",
            signal_pairs=None,
            collect_trades=False,
        )
        assert abs(sum(res.bar_returns) - res.total_pnl) < 1e-6
        assert abs(res.equity_curve[-1] - res.total_pnl) < 1e-6

    def test_some_trades_happen(self):
        h = _osc_history()
        res = simulate_grid_on_history(
            h,
            _ranging_signals(len(h)),
            _low_adx(len(h)),
            "BTC_USDT",
            signal_pairs=None,
            collect_trades=False,
        )
        assert res.trade_count > 0
        assert res.bars_active > 0


class TestFeeFloorInSim:
    def test_huge_edge_reduces_trades(self):
        h = _osc_history()
        sig, adx = _ranging_signals(len(h)), _low_adx(len(h))
        small = simulate_grid_on_history(
            h,
            sig,
            adx,
            "BTC_USDT",
            signal_pairs=None,
            collect_trades=False,
            params=replace(DEFAULT_GRID_PARAMS, min_net_edge=0.0001),
        )
        huge = simulate_grid_on_history(
            h,
            sig,
            adx,
            "BTC_USDT",
            signal_pairs=None,
            collect_trades=False,
            params=replace(DEFAULT_GRID_PARAMS, min_net_edge=0.03),
        )
        assert small.trade_count > 0
        # широкий fee-floor → шире шаг → не больше сделок
        assert huge.trade_count <= small.trade_count


class TestStalePolicyIsMeasuredInHours:
    """Stale-политика задана в ЧАСАХ и обязана считаться по меткам времени.

    Раньше бэктест сравнивал разницу ИНДЕКСОВ баров с числом часов: это
    совпадает, только пока бары строго часовые и в истории нет пропусков.
    На истории с дырами уровень «висел» дольше, чем разрешено, и бэктест
    показывал сделки, которых live не совершил бы.
    """

    def test_bar_hours_uses_timestamps(self):
        from crypto_analysis.trading.grid_backtest import _bar_hours

        df = _osc_history(n=20)
        # Шестичасовая дыра после 10-го бара
        dates = list(df["date"])
        for i in range(10, len(dates)):
            dates[i] = dates[i] + pd.Timedelta(hours=6)
        df["date"] = dates

        hours = _bar_hours(df)
        assert hours[9] == pytest.approx(9.0)
        assert hours[10] == pytest.approx(16.0), "дыра в истории не учтена в часах"
        assert hours[-1] - hours[0] > len(df) - 1

    def test_falls_back_to_bar_number_without_date(self):
        from crypto_analysis.trading.grid_backtest import _bar_hours

        df = _osc_history(n=15).drop(columns=["date"])
        np.testing.assert_allclose(_bar_hours(df), np.arange(15, dtype=float))

    def test_falls_back_to_bar_number_on_unparsable_dates(self):
        from crypto_analysis.trading.grid_backtest import _bar_hours

        df = _osc_history(n=15)
        df["date"] = ["не дата"] * len(df)
        np.testing.assert_allclose(_bar_hours(df), np.arange(15, dtype=float))

    def test_gap_closes_levels_earlier_than_bar_count(self):
        """На истории с дырой stale-закрытий строго не меньше, чем без неё."""
        n = 400
        base = _osc_history(n=n)
        gapped = base.copy()
        dates = list(gapped["date"])
        # Каждая 20-я «свеча» отстоит на 6 часов — история разрежена
        shift = pd.Timedelta(hours=0)
        for i in range(len(dates)):
            if i and i % 20 == 0:
                shift += pd.Timedelta(hours=5)
            dates[i] = dates[i] + shift
        gapped["date"] = dates

        kw = {
            "signals_df": _ranging_signals(n),
            "adx_series": _low_adx(n),
            "currency": "BTC_USDT",
            "params": DEFAULT_GRID_PARAMS,
        }
        dense = simulate_grid_on_history(history=base, **kw)
        sparse = simulate_grid_on_history(history=gapped, **kw)

        assert sparse.stale_count >= dense.stale_count, (
            "разреженная история обязана давать не меньше stale-закрытий: "
            "уровень удерживается дольше по РЕАЛЬНОМУ времени"
        )

    def test_hourly_history_behaves_as_before(self):
        """Без пропусков новое поведение совпадает со старым (индексы == часы)."""
        from crypto_analysis.trading.grid_backtest import _bar_hours

        df = _osc_history(n=50)
        np.testing.assert_allclose(_bar_hours(df), np.arange(50, dtype=float))
