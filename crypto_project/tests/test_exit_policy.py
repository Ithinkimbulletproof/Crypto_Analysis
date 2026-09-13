"""Тесты exit-policy scaffold (Фаза 4.5) — симулятор + эвристика."""

import pytest

from crypto_analysis.trading.exit_policy import (
    ExitAction,
    ExitState,
    heuristic_exit_policy,
    simulate_exit_policy,
)


def _hold(_state):
    return ExitAction.HOLD


def _full(_state):
    return ExitAction.FULL_CLOSE


class TestSimulatorBasics:
    def test_hold_realizes_last_price(self):
        prices = [101, 102, 105]  # рост
        res = simulate_exit_policy(prices, entry_price=100, direction="LONG", atr=2.0, policy=_hold)
        assert res.realized_pnl == pytest.approx(0.05)  # (105-100)/100
        assert not res.stopped_out

    def test_full_close_at_first_bar(self):
        prices = [103, 110, 90]
        res = simulate_exit_policy(prices, 100, "LONG", 2.0, policy=_full)
        assert res.realized_pnl == pytest.approx(0.03)  # закрылись на первом баре
        assert res.bars_held == 1

    def test_safety_stop_forces_close(self):
        # ATR=2, safety k=3 → стоп на 100-6=94; бар пробивает
        prices = [99, 93, 110]
        res = simulate_exit_policy(prices, 100, "LONG", 2.0, policy=_hold)
        assert res.stopped_out is True
        assert res.realized_pnl == pytest.approx(-0.06)  # закрыт по стопу 94

    def test_short_direction(self):
        prices = [98, 95]  # цена падает → шорт в плюсе
        res = simulate_exit_policy(prices, 100, "SHORT", 2.0, policy=_hold)
        assert res.realized_pnl == pytest.approx(0.05)  # (100-95)/100


class TestPartialCloses:
    def test_partial_50_reduces_remaining(self):
        calls = {"n": 0}

        def once_50(state):
            calls["n"] += 1
            return ExitAction.PARTIAL_CLOSE_50 if calls["n"] == 1 else ExitAction.HOLD

        prices = [110, 110, 110]  # плоско на +10%
        res = simulate_exit_policy(prices, 100, "LONG", 2.0, policy=once_50)
        # 50% закрыто на +10%, остаток тоже на +10% → всё равно 10%
        assert res.realized_pnl == pytest.approx(0.10)
        assert ExitAction.PARTIAL_CLOSE_50 in res.actions


class TestHeuristic:
    def test_hold_when_flat(self):
        st = ExitState(0, 100.0, 100.0, "LONG", 2.0, 0.0, 0.0, 0, 1.0)
        assert heuristic_exit_policy(st) == ExitAction.HOLD

    def test_tighten_from_one_atr(self):
        st = ExitState(0, 102.5, 100.0, "LONG", 2.0, 0.025, 1.25, 0, 1.0)
        assert heuristic_exit_policy(st) == ExitAction.TIGHTEN_TRAIL

    def test_partial_25_at_1_5_atr_full_position(self):
        st = ExitState(0, 103.0, 100.0, "LONG", 2.0, 0.03, 1.5, 0, 1.0)
        assert heuristic_exit_policy(st) == ExitAction.PARTIAL_CLOSE_25

    def test_partial_50_at_3_atr(self):
        st = ExitState(0, 106.0, 100.0, "LONG", 2.0, 0.06, 3.0, 0, 0.75)
        assert heuristic_exit_policy(st) == ExitAction.PARTIAL_CLOSE_50

    def test_heuristic_on_rising_path_profitable(self):
        prices = [102, 104, 106, 108, 110]
        res = simulate_exit_policy(prices, 100, "LONG", 2.0, policy=heuristic_exit_policy)
        assert res.realized_pnl > 0
        assert len(res.actions) >= 1
