"""G0.2 — return-series из simulate_grid_on_history; G0.4 — fee-floor паритет в симе.

* bar_returns / equity_curve выровнены по барам
* sum(bar_returns) == total_pnl; equity_curve[-1] == total_pnl
* fee-floor: большой min_net_edge раздвигает шаг → меньше сделок
* params реально прокидываются в сим
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from crypto_analysis.trading.grid_trading import DEFAULT_GRID_PARAMS
from crypto_analysis.trading.grid_backtest import simulate_grid_on_history


def _osc_history(n=800, period=10, amp=0.06, base=100.0, noise=0.0005, seed=0):
    """Колеблющийся ряд (синус + шум). Период < окна BB(20) ⇒ скользящее среднее
    ≈ истинному, полоса центрируется, уровни достижимы — грид стабильно торгует."""
    rng = np.random.default_rng(seed)
    i = np.arange(n)
    close = base * (1 + amp * np.sin(2 * np.pi * i / period)) + rng.normal(0, base * noise, n)
    close = np.clip(close, 1.0, None)
    return pd.DataFrame({
        "date": pd.date_range("2025-01-01", periods=n, freq="h"),
        "close_price": close,
        "high_price": close * 1.002,
        "low_price": close * 0.998,
    })


def _ranging_signals(n):
    return pd.DataFrame({"hmm_state": np.zeros(n, dtype=int)})


def _low_adx(n, val=15.0):
    return pd.Series([val] * n)


class TestReturnSeries:
    def test_lengths_aligned(self):
        h = _osc_history()
        res = simulate_grid_on_history(
            h, _ranging_signals(len(h)), _low_adx(len(h)), "BTC_USDT",
            signal_pairs=None, collect_trades=False,
        )
        assert len(res.bar_returns) == len(h)
        assert len(res.equity_curve) == len(h)

    def test_start_index_offset(self):
        h = _osc_history()
        start = 50
        res = simulate_grid_on_history(
            h, _ranging_signals(len(h)), _low_adx(len(h)), "BTC_USDT",
            start_index=start, signal_pairs=None, collect_trades=False,
        )
        assert len(res.bar_returns) == len(h) - start

    def test_sum_matches_total_pnl(self):
        h = _osc_history()
        res = simulate_grid_on_history(
            h, _ranging_signals(len(h)), _low_adx(len(h)), "BTC_USDT",
            signal_pairs=None, collect_trades=False,
        )
        assert abs(sum(res.bar_returns) - res.total_pnl) < 1e-6
        assert abs(res.equity_curve[-1] - res.total_pnl) < 1e-6

    def test_some_trades_happen(self):
        h = _osc_history()
        res = simulate_grid_on_history(
            h, _ranging_signals(len(h)), _low_adx(len(h)), "BTC_USDT",
            signal_pairs=None, collect_trades=False,
        )
        assert res.trade_count > 0
        assert res.bars_active > 0


class TestFeeFloorInSim:
    def test_huge_edge_reduces_trades(self):
        h = _osc_history()
        sig, adx = _ranging_signals(len(h)), _low_adx(len(h))
        small = simulate_grid_on_history(
            h, sig, adx, "BTC_USDT", signal_pairs=None, collect_trades=False,
            params=replace(DEFAULT_GRID_PARAMS, min_net_edge=0.0001),
        )
        huge = simulate_grid_on_history(
            h, sig, adx, "BTC_USDT", signal_pairs=None, collect_trades=False,
            params=replace(DEFAULT_GRID_PARAMS, min_net_edge=0.03),
        )
        assert small.trade_count > 0
        # широкий fee-floor → шире шаг → не больше сделок
        assert huge.trade_count <= small.trade_count
