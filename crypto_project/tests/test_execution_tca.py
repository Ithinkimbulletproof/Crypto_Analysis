"""Тесты post-trade TCA / markout (E4) / maker-vs-taker (Фаза 5.1)."""

import numpy as np
import pytest

from crypto_analysis.trading.execution_tca import (
    ExecutionRecord,
    aggregate_tca,
    fee_bps,
    maker_vs_taker_decision,
    markout_bps,
    realized_cost_bps,
    slippage_bps,
)


def _rec(**kw):
    base = {"side": "Buy", "arrival_price": 100.0, "exec_price": 100.0, "qty_usd": 10_000.0}
    base.update(kw)
    return ExecutionRecord(**base)


class TestSlippage:
    def test_buy_above_arrival_positive(self):
        assert slippage_bps(_rec(exec_price=100.1)) == pytest.approx(10.0)

    def test_buy_below_arrival_negative(self):
        assert slippage_bps(_rec(exec_price=99.9)) == pytest.approx(-10.0)

    def test_sell_below_arrival_positive(self):
        assert slippage_bps(_rec(side="Sell", exec_price=99.9)) == pytest.approx(10.0)

    def test_bad_side_nan(self):
        assert np.isnan(slippage_bps(_rec(side="?", exec_price=100.1)))


class TestFee:
    def test_fee_bps(self):
        assert fee_bps(_rec(fee_usd=1.0)) == 1.0

    def test_zero_notional_nan(self):
        assert np.isnan(fee_bps(_rec(qty_usd=0.0)))


class TestMarkout:
    def test_buy_favorable_positive(self):
        assert markout_bps(_rec(mid_after={30: 100.2}), 30) == pytest.approx(20.0)

    def test_buy_adverse_negative(self):
        assert markout_bps(_rec(mid_after={30: 99.8}), 30) == pytest.approx(-20.0)

    def test_sell_favorable_positive(self):
        assert markout_bps(_rec(side="Sell", mid_after={30: 99.8}), 30) == pytest.approx(20.0)

    def test_missing_horizon_nan(self):
        assert np.isnan(markout_bps(_rec(mid_after={30: 100.2}), 60))

    def test_no_mid_nan(self):
        assert np.isnan(markout_bps(_rec(), 30))


class TestRealizedCost:
    def test_slippage_plus_fee(self):
        r = _rec(exec_price=100.1, fee_usd=1.0)
        assert realized_cost_bps(r) == pytest.approx(11.0)

    def test_favorable_markout_reduces(self):
        r = _rec(exec_price=100.1, fee_usd=1.0, mid_after={30: 100.2})
        expected = slippage_bps(r) + fee_bps(r) - markout_bps(r, 30)
        assert realized_cost_bps(r, 30) == pytest.approx(expected)
        assert realized_cost_bps(r, 30) < realized_cost_bps(r)


class TestMakerVsTaker:
    def test_high_urgency_taker(self):
        assert maker_vs_taker_decision("high") == "taker"

    def test_toxic_taker(self):
        assert maker_vs_taker_decision("low", vpin_level="toxic") == "taker"

    def test_default_maker_first(self):
        assert maker_vs_taker_decision("low") == "maker"

    def test_large_adverse_taker(self):
        assert maker_vs_taker_decision("medium", expected_markout_bps=-10.0) == "taker"

    def test_mild_adverse_still_maker(self):
        assert maker_vs_taker_decision("medium", expected_markout_bps=-1.0) == "maker"


class TestAggregate:
    def test_empty(self):
        assert aggregate_tca([]) == {"n": 0}

    def test_summary(self):
        recs = [
            _rec(exec_price=100.1, fee_usd=2.0, is_maker=False, mid_after={30: 100.0}),
            _rec(exec_price=100.0, fee_usd=0.2, is_maker=True, mid_after={30: 100.1}),
        ]
        out = aggregate_tca(recs, horizon_sec=30)
        assert out["n"] == 2
        assert out["maker_ratio"] == 0.5
        assert np.isfinite(out["avg_slippage_bps"])
        assert np.isfinite(out["avg_markout_bps"])
        assert np.isfinite(out["avg_realized_cost_bps"])


class TestFeesMatchStrategyConfig:
    """Сторож: TCA обязан считать теми же комиссиями, что и стратегия.

    Ставки в execution_tca — собственные константы (их можно переопределить
    через ENV под конкретную биржу/уровень VIP). Дефолт обязан совпадать
    со strategy_config, иначе post-trade отчёт меряет издержки не той
    стратегии, которая торговала.
    """

    def test_tca_fees_match_strategy_config(self):
        from crypto_analysis.trading import execution_tca as tca
        from crypto_analysis.trading.strategy_config import MAKER_FEE, TAKER_FEE

        assert pytest.approx(MAKER_FEE * 1e4) == tca.MAKER_FEE_BPS
        assert pytest.approx(TAKER_FEE * 1e4) == tca.TAKER_FEE_BPS

    def test_taker_is_not_cheaper_than_maker(self):
        from crypto_analysis.trading import execution_tca as tca

        assert tca.TAKER_FEE_BPS >= tca.MAKER_FEE_BPS
