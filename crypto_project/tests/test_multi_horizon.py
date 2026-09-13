"""
Multi-Horizon (4h + 24h + 7d) + Cross-Horizon Consensus.

Покрываем:

* strategy_config: per-horizon резолверы SL/TP/trailing/strength/leverage/hours
  - 4h tighter, 7d wider, 24h == legacy (backward-compat)
  - MAX_HOLDING_PERIODS 4h=12 / 24h=36 / 7d=168
  - HORIZONS по умолчанию ["24h"], ALL_HORIZONS = 3 горизонта
* HorizonConsensus: anchor / never-against-7d / 4h-alone-needs-very_strong /
  4h+24h strong sufficient / consensus boost / no-anchor skip
"""

from __future__ import annotations

import pytest

from crypto_analysis.trading import strategy_config as cfg
from crypto_analysis.trading.horizon_consensus import (
    CONSENSUS_BOOST,
    HOLD,
    LONG,
    SHORT,
    HorizonConsensus,
    HorizonSignal,
)


class TestHorizonConfig:
    def test_max_holding_periods(self):
        assert cfg.MAX_HOLDING_PERIODS["4h"] == 12
        assert cfg.MAX_HOLDING_PERIODS["24h"] == 36
        assert cfg.MAX_HOLDING_PERIODS["7d"] == 168

    def test_all_horizons(self):
        assert cfg.ALL_HORIZONS == ["4h", "24h", "7d"]

    def test_horizons_default_single(self):
        # без флага MULTI_HORIZON_ENABLED работаем на одном 24h
        if not cfg.MULTI_HORIZON_ENABLED:
            assert cfg.HORIZONS == ["24h"]

    def test_24h_resolvers_backward_compatible(self):
        assert cfg.sl_multipliers_for("24h") == cfg.ADAPTIVE_SL_MULTIPLIERS
        assert cfg.tp_multipliers_for("24h") == cfg.ADAPTIVE_TP_MULTIPLIERS
        assert cfg.trailing_activation_for("24h") == 1.0
        assert cfg.horizon_hours_for("24h") == 24

    def test_unknown_horizon_falls_back_to_24h(self):
        assert cfg.sl_multipliers_for("99x") == cfg.ADAPTIVE_SL_MULTIPLIERS
        assert cfg.tp_multipliers_for("99x") == cfg.ADAPTIVE_TP_MULTIPLIERS
        assert cfg.trailing_activation_for("99x") == 1.0
        assert cfg.horizon_hours_for("99x") == 24

    def test_4h_tighter_than_24h(self):
        sl_4h = cfg.sl_multipliers_for("4h")
        sl_24h = cfg.sl_multipliers_for("24h")
        for strength in ("weak", "strong", "very_strong"):
            assert sl_4h[strength] < sl_24h[strength]

    def test_4h_early_trailing(self):
        assert cfg.trailing_activation_for("4h") == pytest.approx(0.8)

    def test_4h_horizon_hours(self):
        assert cfg.horizon_hours_for("4h") == 4

    def test_7d_wider_than_24h(self):
        sl_7d = cfg.sl_multipliers_for("7d")
        sl_24h = cfg.sl_multipliers_for("24h")
        for strength in ("weak", "strong", "very_strong"):
            assert sl_7d[strength] > sl_24h[strength]

    def test_7d_horizon_hours(self):
        assert cfg.horizon_hours_for("7d") == 168

    def test_7d_only_very_strong(self):
        assert cfg.min_strength_for("7d") == ("very_strong",)

    def test_7d_leverage_one(self):
        assert cfg.max_leverage_for("7d") == 1
        assert cfg.max_leverage_for("24h") == 2
        assert cfg.max_leverage_for("4h") == 2

    def test_min_strength_default(self):
        assert cfg.min_strength_for("24h") == ("strong", "very_strong")


class TestHorizonConsensus:
    def setup_method(self):
        self.engine = HorizonConsensus()

    def test_all_agree_long_boost(self):
        res = self.engine.evaluate(
            {
                "4h": HorizonSignal(LONG, "strong"),
                "24h": HorizonSignal(LONG, "strong"),
                "7d": HorizonSignal(LONG, "very_strong"),
            }
        )
        assert res.decision == "TRADE"
        assert res.side == LONG
        assert res.consensus_score == 3
        assert res.confidence_multiplier == pytest.approx(CONSENSUS_BOOST)

    def test_all_agree_short_boost(self):
        res = self.engine.evaluate(
            {
                "4h": HorizonSignal(SHORT, "strong"),
                "24h": HorizonSignal(SHORT, "strong"),
                "7d": HorizonSignal(SHORT, "very_strong"),
            }
        )
        assert res.decision == "TRADE"
        assert res.side == SHORT
        assert res.consensus_score == 3

    def test_against_7d_skips(self):
        res = self.engine.evaluate(
            {
                "4h": HorizonSignal(LONG, "very_strong"),
                "24h": HorizonSignal(HOLD),
                "7d": HorizonSignal(SHORT, "very_strong"),
            }
        )
        assert res.decision == "SKIP"
        assert "7d" in res.reason

    def test_4h_alone_weak_skips(self):
        res = self.engine.evaluate(
            {
                "4h": HorizonSignal(LONG, "strong"),
                "24h": HorizonSignal(HOLD),
                "7d": HorizonSignal(HOLD),
            }
        )
        assert res.decision == "SKIP"
        assert "4h" in res.reason

    def test_4h_alone_very_strong_trades(self):
        res = self.engine.evaluate(
            {
                "4h": HorizonSignal(LONG, "very_strong"),
                "24h": HorizonSignal(HOLD),
                "7d": HorizonSignal(HOLD),
            }
        )
        assert res.decision == "TRADE"
        assert res.consensus_score == 1
        assert res.confidence_multiplier == pytest.approx(1.0)

    def test_4h_plus_24h_strong_sufficient(self):
        res = self.engine.evaluate(
            {
                "4h": HorizonSignal(LONG, "strong"),
                "24h": HorizonSignal(LONG, "strong"),
                "7d": HorizonSignal(HOLD),
            }
        )
        assert res.decision == "TRADE"
        assert res.consensus_score == 2
        assert res.confidence_multiplier == pytest.approx(1.0)

    def test_24h_only_trades(self):
        res = self.engine.evaluate(
            {
                "4h": HorizonSignal(HOLD),
                "24h": HorizonSignal(LONG, "strong"),
                "7d": HorizonSignal(HOLD),
            }
        )
        assert res.decision == "TRADE"
        assert res.side == LONG
        assert res.consensus_score == 1

    def test_no_anchor_skips(self):
        res = self.engine.evaluate(
            {
                "4h": HorizonSignal(HOLD),
                "24h": HorizonSignal(HOLD),
                "7d": HorizonSignal(HOLD),
            }
        )
        assert res.decision == "SKIP"
        assert res.side == HOLD

    def test_empty_signals_skip(self):
        assert self.engine.evaluate({}).decision == "SKIP"

    def test_7d_agrees_not_against(self):
        res = self.engine.evaluate(
            {
                "24h": HorizonSignal(LONG, "strong"),
                "7d": HorizonSignal(LONG, "very_strong"),
            }
        )
        assert res.decision == "TRADE"
        assert res.consensus_score == 2

    def test_anchor_prefers_24h(self):
        # 24h LONG — якорь; 4h SHORT не делает кандидата SHORT
        res = self.engine.evaluate(
            {
                "4h": HorizonSignal(SHORT, "strong"),
                "24h": HorizonSignal(LONG, "strong"),
                "7d": HorizonSignal(LONG, "very_strong"),
            }
        )
        assert res.side == LONG
        assert res.decision == "TRADE"
        assert res.consensus_score == 2

    def test_lowercase_side_normalized(self):
        res = self.engine.evaluate(
            {
                "24h": HorizonSignal("long", "strong"),
                "7d": HorizonSignal("long", "very_strong"),
            }
        )
        assert res.side == LONG
        assert res.decision == "TRADE"

    def test_none_signal_ignored(self):
        res = self.engine.evaluate(
            {
                "4h": None,
                "24h": HorizonSignal(LONG, "strong"),
                "7d": HorizonSignal(LONG, "very_strong"),
            }
        )
        assert res.decision == "TRADE"
        assert res.consensus_score == 2
