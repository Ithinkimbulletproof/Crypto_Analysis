"""Тесты 6-слойного circuit breaker (Фаза 4.1) — чистый evaluator."""
import pytest

from crypto_analysis.trading.circuit_breaker import (
    CBAction,
    CircuitBreaker,
    CircuitBreakerInputs,
)


def _cb():
    return CircuitBreaker(
        daily_loss_limit=-5.0, daily_loss_warn=-3.0,
        max_drawdown=15.0, drawdown_warn=10.0,
        consec_loss_limit=5, consec_loss_warn=3,
        vol_spike_ratio=3.0, vol_spike_warn=2.0,
        cascade_critical=0.75, cascade_warn=0.5,
        max_data_stale_min=20.0,
    )


def _layer(verdict, name):
    return next(r for r in verdict.layers if r.layer == name)


class TestLayers:
    def test_daily_pnl(self):
        cb = _cb()
        assert _layer(cb.evaluate(CircuitBreakerInputs(daily_pnl_pct=-6.0)), "daily_pnl").action is CBAction.BLOCK_NEW
        assert _layer(cb.evaluate(CircuitBreakerInputs(daily_pnl_pct=-4.0)), "daily_pnl").action is CBAction.REDUCE_SIZE
        assert _layer(cb.evaluate(CircuitBreakerInputs(daily_pnl_pct=1.0)), "daily_pnl").action is CBAction.ALLOW

    def test_drawdown(self):
        cb = _cb()
        assert _layer(cb.evaluate(CircuitBreakerInputs(drawdown_pct=20.0)), "drawdown").action is CBAction.CLOSE_ALL
        assert _layer(cb.evaluate(CircuitBreakerInputs(drawdown_pct=12.0)), "drawdown").action is CBAction.REDUCE_SIZE
        assert _layer(cb.evaluate(CircuitBreakerInputs(drawdown_pct=3.0)), "drawdown").action is CBAction.ALLOW

    def test_consecutive_loss(self):
        cb = _cb()
        assert _layer(cb.evaluate(CircuitBreakerInputs(consecutive_losses=5)), "consecutive_loss").action is CBAction.BLOCK_NEW
        assert _layer(cb.evaluate(CircuitBreakerInputs(consecutive_losses=3)), "consecutive_loss").action is CBAction.REDUCE_SIZE
        assert _layer(cb.evaluate(CircuitBreakerInputs(consecutive_losses=1)), "consecutive_loss").action is CBAction.ALLOW

    def test_vol_spike(self):
        cb = _cb()
        assert _layer(cb.evaluate(CircuitBreakerInputs(vol_ratio=3.5)), "vol_spike").action is CBAction.BLOCK_NEW
        assert _layer(cb.evaluate(CircuitBreakerInputs(vol_ratio=2.2)), "vol_spike").action is CBAction.REDUCE_SIZE
        assert _layer(cb.evaluate(CircuitBreakerInputs(vol_ratio=1.1)), "vol_spike").action is CBAction.ALLOW

    def test_cascade(self):
        cb = _cb()
        assert _layer(cb.evaluate(CircuitBreakerInputs(cascade_risk=0.8)), "cascade").action is CBAction.CLOSE_ALL
        assert _layer(cb.evaluate(CircuitBreakerInputs(cascade_risk=0.6)), "cascade").action is CBAction.BLOCK_NEW
        assert _layer(cb.evaluate(CircuitBreakerInputs(cascade_risk=0.1)), "cascade").action is CBAction.ALLOW

    def test_data_health(self):
        cb = _cb()
        assert _layer(cb.evaluate(CircuitBreakerInputs(data_stale_minutes=25.0)), "data_health").action is CBAction.BLOCK_NEW
        assert _layer(cb.evaluate(CircuitBreakerInputs(data_stale_minutes=5.0)), "data_health").action is CBAction.ALLOW


class TestCombined:
    def test_all_safe_is_allow(self):
        v = _cb().evaluate(CircuitBreakerInputs(
            daily_pnl_pct=0.5, drawdown_pct=2.0, consecutive_losses=1,
            vol_ratio=1.0, cascade_risk=0.1, data_stale_minutes=2.0,
        ))
        assert v.action is CBAction.ALLOW
        assert v.tripped == []

    def test_takes_most_severe(self):
        v = _cb().evaluate(CircuitBreakerInputs(
            drawdown_pct=20.0,   # CLOSE_ALL
            vol_ratio=2.2,       # REDUCE_SIZE
            consecutive_losses=5,  # BLOCK_NEW
        ))
        assert v.action is CBAction.CLOSE_ALL
        assert set(v.tripped) == {"drawdown", "vol_spike", "consecutive_loss"}

    def test_all_none_is_allow(self):
        v = _cb().evaluate(CircuitBreakerInputs())
        assert v.action is CBAction.ALLOW
        assert v.tripped == []
        assert len(v.layers) == 6

    def test_block_new_from_data_only(self):
        v = _cb().evaluate(CircuitBreakerInputs(data_stale_minutes=30.0))
        assert v.action is CBAction.BLOCK_NEW
        assert v.tripped == ["data_health"]


class TestVerdictProperties:
    def test_close_all_props(self):
        v = _cb().evaluate(CircuitBreakerInputs(cascade_risk=0.9))
        assert v.requires_close_all is True
        assert v.blocks_new_entries is True
        assert v.reduces_size is False

    def test_block_new_props(self):
        v = _cb().evaluate(CircuitBreakerInputs(consecutive_losses=6))
        assert v.blocks_new_entries is True
        assert v.requires_close_all is False

    def test_reduce_size_props(self):
        v = _cb().evaluate(CircuitBreakerInputs(vol_ratio=2.5))
        assert v.reduces_size is True
        assert v.blocks_new_entries is False
