"""
Мета-фильтр сигналов: `trading.signal_quality_gate.SignalQualityGate`.

Ключевая правка — нормализация имён режима ПРИ ЗАПИСИ правила, тем же
хелпером, что и при поиске в `should_take`. Раньше ключ писался как есть
из CSV (`Trending_Up`, `TRENDING_UP`, `trending_up` — три РАЗНЫХ ключа), а
искался в нижнем регистре: режимное правило молча не находилось, и фильтр
оказывался мягче, чем задумано, — то есть пропускал сделки, которые сам же
пометил как убыточные в этом режиме.
"""

from __future__ import annotations

import logging

import pandas as pd
import pytest

from crypto_analysis.trading.signal_quality_gate import SignalQualityGate

PAIR = "BTC/USDT"
SIGNAL = "LONG"
N_PER_REGIME = 30


def _attempts_csv(tmp_path, regime_labels: list[str], *, losing: bool = True):
    """CSV попыток: один режим, записанный в разном регистре."""
    rows = []
    now = pd.Timestamp.now(tz="UTC")
    for r_i, regime in enumerate(regime_labels):
        rows.extend(
            {
                "created_at": (now - pd.Timedelta(hours=r_i * N_PER_REGIME + i)).isoformat(),
                "currency": PAIR,
                "signal": SIGNAL,
                "confidence": 0.50,
                "virtual_pnl": -1.0 if losing else 1.0,
                "market_regime": regime,
            }
            for i in range(N_PER_REGIME)
        )
    path = tmp_path / "attempts.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


class TestRegimeKeyNormalisation:
    def test_mixed_case_labels_collapse_into_one_rule(self, tmp_path):
        path = _attempts_csv(tmp_path, ["Trending_Up", "TRENDING_UP", "trending_up"])
        gate = SignalQualityGate.build_from_csv(path, regime_min_samples=10)

        rule = gate.rules[(PAIR, SIGNAL)]
        assert set(rule.regime_blocked) == {"trending_up"}, (
            f"три написания одного режима дали разные ключи: {sorted(rule.regime_blocked)}"
        )
        assert set(rule.regime_conf_floor) == {"trending_up"}

    @pytest.mark.parametrize("query", ["TRENDING_UP", "Trending_Up", " trending_up "])
    def test_should_take_finds_rule_in_any_case(self, tmp_path, query):
        path = _attempts_csv(tmp_path, ["Trending_Up", "TRENDING_UP", "trending_up"])
        gate = SignalQualityGate.build_from_csv(path, regime_min_samples=10)

        allowed, reason = gate.should_take(PAIR, SIGNAL, confidence=0.9, regime=query)
        assert allowed is False, (
            "режимное правило не нашлось по имени в другом регистре — гейт молча пропустил сделку"
        )
        assert "regime" in reason or "blocked" in reason

    def test_unknown_regime_falls_back_to_pair_floor(self, tmp_path):
        path = _attempts_csv(tmp_path, ["trending_up"], losing=False)
        gate = SignalQualityGate.build_from_csv(path, regime_min_samples=10)
        rule = gate.rules[(PAIR, SIGNAL)]

        allowed, _ = gate.should_take(
            PAIR, SIGNAL, confidence=rule.conf_floor + 0.05, regime="unheard_of"
        )
        assert allowed is True


class TestMissingFile:
    def test_absent_csv_gives_empty_rules_and_warns(self, tmp_path, caplog):
        missing = tmp_path / "nope.csv"
        with caplog.at_level(logging.WARNING):
            gate = SignalQualityGate.build_from_csv(missing)

        assert gate.rules == {}
        assert any("attempts" in r.message for r in caplog.records), (
            "отсутствие файла обязано логироваться как WARNING, а не info"
        )

    def test_gate_without_rules_still_enforces_base_floor(self, tmp_path):
        gate = SignalQualityGate.build_from_csv(tmp_path / "nope.csv", base_conf_floor=0.42)
        assert gate.should_take(PAIR, SIGNAL, confidence=0.41)[0] is False
        assert gate.should_take(PAIR, SIGNAL, confidence=0.43)[0] is True

    def test_empty_csv_gives_empty_rules(self, tmp_path):
        path = tmp_path / "empty.csv"
        pd.DataFrame(columns=["currency", "signal", "confidence", "virtual_pnl"]).to_csv(
            path, index=False
        )
        assert SignalQualityGate.build_from_csv(path).rules == {}


class TestShouldTakeContract:
    def test_hold_is_always_allowed(self):
        gate = SignalQualityGate(rules={})
        allowed, reason = gate.should_take(PAIR, "HOLD", confidence=0.0)
        assert allowed is True
        assert reason == "not_directional"

    def test_blocked_pair_is_rejected_regardless_of_confidence(self, tmp_path):
        path = _attempts_csv(tmp_path, ["trending_up"], losing=True)
        gate = SignalQualityGate.build_from_csv(path, regime_min_samples=10)
        assert gate.rules[(PAIR, SIGNAL)].blocked is True
        assert gate.should_take(PAIR, SIGNAL, confidence=0.99)[0] is False

    def test_margins_are_named_constants(self):
        from crypto_analysis.trading.signal_quality_gate import (
            REGIME_BLOCK_PNL_MARGIN,
            REGIME_BLOCK_WR_MARGIN,
        )

        assert pytest.approx(0.02) == REGIME_BLOCK_WR_MARGIN
        assert pytest.approx(0.03) == REGIME_BLOCK_PNL_MARGIN

    def test_default_floor_comes_from_strategy_config(self):
        import inspect

        from crypto_analysis.trading.strategy_config import MIN_CONFIDENCE_LONG_24H

        sig = inspect.signature(SignalQualityGate.__init__)
        assert sig.parameters["base_conf_floor"].default == MIN_CONFIDENCE_LONG_24H
