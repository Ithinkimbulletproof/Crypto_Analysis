"""Тесты 6-слойного circuit breaker — чистый evaluator."""

import pytest

from crypto_analysis.trading.circuit_breaker import (
    CBAction,
    CircuitBreaker,
    CircuitBreakerInputs,
)


def _cb():
    return CircuitBreaker(
        daily_loss_limit=-5.0,
        daily_loss_warn=-3.0,
        max_drawdown=15.0,
        drawdown_warn=10.0,
        consec_loss_limit=5,
        consec_loss_warn=3,
        vol_spike_ratio=3.0,
        vol_spike_warn=2.0,
        cascade_critical=0.75,
        cascade_warn=0.5,
        max_data_stale_min=20.0,
    )


def _layer(verdict, name):
    return next(r for r in verdict.layers if r.layer == name)


# (поле CircuitBreakerInputs, значение, имя слоя, ожидаемое действие).
# Таблица вместо шести почти одинаковых методов: добавление седьмого слоя —
# это три строки здесь, а не ещё один скопированный метод.
LAYER_CASES = [
    ("daily_pnl_pct", -6.0, "daily_pnl", CBAction.BLOCK_NEW),
    ("daily_pnl_pct", -4.0, "daily_pnl", CBAction.REDUCE_SIZE),
    ("daily_pnl_pct", 1.0, "daily_pnl", CBAction.ALLOW),
    ("drawdown_pct", 20.0, "drawdown", CBAction.CLOSE_ALL),
    ("drawdown_pct", 12.0, "drawdown", CBAction.REDUCE_SIZE),
    ("drawdown_pct", 3.0, "drawdown", CBAction.ALLOW),
    ("consecutive_losses", 5, "consecutive_loss", CBAction.BLOCK_NEW),
    ("consecutive_losses", 3, "consecutive_loss", CBAction.REDUCE_SIZE),
    ("consecutive_losses", 1, "consecutive_loss", CBAction.ALLOW),
    ("vol_ratio", 3.5, "vol_spike", CBAction.BLOCK_NEW),
    ("vol_ratio", 2.2, "vol_spike", CBAction.REDUCE_SIZE),
    ("vol_ratio", 1.1, "vol_spike", CBAction.ALLOW),
    ("cascade_risk", 0.8, "cascade", CBAction.CLOSE_ALL),
    ("cascade_risk", 0.6, "cascade", CBAction.BLOCK_NEW),
    ("cascade_risk", 0.1, "cascade", CBAction.ALLOW),
    ("data_stale_minutes", 25.0, "data_health", CBAction.BLOCK_NEW),
    ("data_stale_minutes", 5.0, "data_health", CBAction.ALLOW),
]


class TestLayers:
    @pytest.mark.parametrize(("field", "value", "layer", "expected"), LAYER_CASES)
    def test_layer_action(self, field, value, layer, expected):
        verdict = _cb().evaluate(CircuitBreakerInputs(**{field: value}))
        assert _layer(verdict, layer).action is expected


class TestCombined:
    def test_all_safe_is_allow(self):
        v = _cb().evaluate(
            CircuitBreakerInputs(
                daily_pnl_pct=0.5,
                drawdown_pct=2.0,
                consecutive_losses=1,
                vol_ratio=1.0,
                cascade_risk=0.1,
                data_stale_minutes=2.0,
            )
        )
        assert v.action is CBAction.ALLOW
        assert v.tripped == []

    def test_takes_most_severe(self):
        v = _cb().evaluate(
            CircuitBreakerInputs(
                drawdown_pct=20.0,  # CLOSE_ALL
                vol_ratio=2.2,  # REDUCE_SIZE
                consecutive_losses=5,  # BLOCK_NEW
            )
        )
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
