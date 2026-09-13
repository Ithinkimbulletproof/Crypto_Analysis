"""Тесты path-aware OOS-симулятора доходности сигнала (3c)."""

import numpy as np

from crypto_analysis.ml_models.oof_returns import (
    SimParams,
    build_sim_params,
    compute_atr,
    oof_economic_metrics,
    simulate_signal_returns,
    simulate_trade,
)

FEE = 0.002
P = SimParams(
    sl_mult=3.0,
    tp_mult=2.0,
    max_holding=10,
    trailing_activation=1.0,
    sl_min=0.01,
    sl_max=0.10,
    tp_min=0.01,
    tp_max=0.20,
    lock_ratio=0.5,
    lock_150=0.6,
    lock_200=0.75,
    fee_round_trip=FEE,
)


def _const(n, v):
    return np.full(n, float(v))


class TestSimulateTrade:
    def test_long_sl_hit(self):
        # atr=5, entry=100 → sl_pct=clip(0.15,.01,.10)=0.10 → sl_price=90.
        n = 12
        close = _const(n, 100.0)
        high = _const(n, 100.0)
        low = _const(n, 100.0)
        low[1] = 89.0  # пробой SL на баре 1
        atr = _const(n, 5.0)
        # Бар открылся на 100 — стоп задет тенью, гэпа нет, выход ровно по 90.
        open_ = _const(n, 100.0)
        r = simulate_trade(0, "LONG", close, high, low, atr, P, open_prices=open_)
        assert abs(r - (-0.10 - FEE)) < 1e-9

    def test_long_timeout_flat(self):
        n = 12
        close = _const(n, 100.0)
        high = _const(n, 100.0)
        low = _const(n, 100.0)
        atr = _const(n, 5.0)
        r = simulate_trade(0, "LONG", close, high, low, atr, P, open_prices=close)
        assert abs(r - (-FEE)) < 1e-9  # выход по close=entry, минус комиссия

    def test_long_uptrend_positive(self):
        n = 12
        close = np.array([100.0 + 2 * k for k in range(n)])
        high = close + 0.5
        low = close - 0.5
        atr = _const(n, 5.0)
        r = simulate_trade(0, "LONG", close, high, low, atr, P, open_prices=close)
        assert r > 0.05

    def test_short_downtrend_positive(self):
        n = 12
        close = np.array([100.0 - 2 * k for k in range(n)])
        high = close + 0.5
        low = close - 0.5
        atr = _const(n, 5.0)
        r = simulate_trade(0, "SHORT", close, high, low, atr, P, open_prices=close)
        assert r > 0.05

    def test_zero_atr_returns_zero(self):
        n = 12
        r = simulate_trade(
            0,
            "LONG",
            _const(n, 100),
            _const(n, 100),
            _const(n, 100),
            _const(n, 0),
            P,
            open_prices=_const(n, 100),
        )
        assert r == 0.0


class TestSignalReturns:
    def test_only_trades_counted(self):
        n = 12
        close = _const(n, 100.0)
        high = _const(n, 100.0)
        low = _const(n, 100.0)
        atr = _const(n, 5.0)
        preds = np.array([2, 1, 0, 1])  # LONG, NO_TRADE, SHORT, NO_TRADE
        positions = np.array([0, 1, 2, 3])
        r = simulate_signal_returns(preds, close, high, low, atr, P, positions, open_prices=close)
        assert len(r) == 2  # только 2 сделки (NO_TRADE пропущены)

    def test_no_trades_empty(self):
        n = 5
        r = simulate_signal_returns(
            np.array([1, 1, 1]),
            _const(n, 100),
            _const(n, 100),
            _const(n, 100),
            _const(n, 5),
            P,
            np.array([0, 1, 2]),
            open_prices=_const(n, 100),
        )
        assert len(r) == 0


class TestAtr:
    def test_atr_length_and_positive(self):
        atr = compute_atr([10, 11, 12], [9, 10, 11], [9.5, 10.5, 11.5])
        assert len(atr) == 3
        assert (atr >= 0).all()

    def test_atr_empty(self):
        assert len(compute_atr([], [], [])) == 0


class TestBuildParams:
    def test_smoke_from_config(self):
        p = build_sim_params("24h")
        assert isinstance(p, SimParams)
        assert p.fee_round_trip > 0
        assert p.max_holding > 0
        assert p.tp_max > p.tp_min


class TestEconomicMetrics:
    def test_keys_and_profitable_uptrend(self):
        n = 60
        close = np.array([100.0 + 0.5 * k for k in range(n)])
        high = close + 0.3
        low = close - 0.3
        preds = np.full(n, 2)  # всё LONG в аптренде
        econ = oof_economic_metrics(preds, close, high, low, "24h", open_prices=close)
        assert set(econ) == {"sharpe", "profit_factor", "deflated_sharpe", "n_trades"}
        assert econ["n_trades"] > 0
        assert econ["profit_factor"] > 1.0

    def test_no_trades_graceful(self):
        n = 20
        econ = oof_economic_metrics(
            np.full(n, 1),
            _const(n, 100),
            _const(n, 100),
            _const(n, 100),
            "24h",
            open_prices=_const(n, 100),
        )
        assert econ["n_trades"] == 0
