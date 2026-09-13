"""
Решающая логика инференса: `ml_models.predictions.decide_signal`.

Это единственная функция, которая превращает вероятности в торговый
сигнал, и её вызывают ОБА пути — live (`make_predictions`) и бэктест
(`precompute_signals_bulk`). Раньше это были две независимые копии по
~200 строк с продублированными порогами; здесь зафиксированы:

* пороги STRONG_PROBA / VERY_STRONG_PROBA на границах;
* fail-closed по ADX: ``adx_value=None`` и NaN → сделки нет
  (раньше live-ветка в этом случае торговала — fail-open);
* HMM-блокировка режимов 0 и 2 даже при сильных вероятностях;
* подъём порога вероятности и требования по голосам в режиме 0;
* точная формула confidence.
"""

from __future__ import annotations

import numpy as np
import pytest

from crypto_analysis.ml_models.predictions import (
    AGREEMENT_BASE,
    AGREEMENT_SPAN,
    HMM_BLOCK_TRADE_STATES,
    HMM_MIN_VOTES,
    HMM_PROB_BOOST,
    HOLD_CONFIDENCE_FACTOR,
    MIN_ADVANTAGE,
    MIN_SIGNAL_PROB,
    SOFT_VOTE_THRESH,
    STRONG_PROBA,
    VERY_STRONG_PROBA,
    decide_signal,
)

TRENDING_ADX = 30.0  # заведомо выше SIGNAL_ADX_MIN
FLAT_ADX = 5.0  # заведомо ниже


def _base(*rows) -> np.ndarray:
    """Вероятности базовых моделей: каждая строка — [SHORT, HOLD, LONG]."""
    return np.asarray(rows, dtype=float)


def _agree_all(direction: str, p: float) -> np.ndarray:
    """Три базовые модели, каждая уверенно голосует за `direction`."""
    rest = (1.0 - p) / 2.0
    row = [p, rest, rest] if direction == "SHORT" else [rest, rest, p]
    return _base(row, row, row)


# ════════════════════════════════════════════════════════════════
# (а) Направление и сила на границах порогов
# ════════════════════════════════════════════════════════════════


class TestDirectionAndStrength:
    @pytest.mark.parametrize(
        ("proba_long", "expected_strength"),
        [
            (MIN_SIGNAL_PROB + MIN_ADVANTAGE, "weak"),
            (STRONG_PROBA - 1e-9, "weak"),
            (STRONG_PROBA, "strong"),
            (VERY_STRONG_PROBA - 1e-9, "strong"),
            (VERY_STRONG_PROBA, "very_strong"),
            (0.60, "very_strong"),
        ],
    )
    def test_long_strength_on_thresholds(self, proba_long, expected_strength):
        proba_short = 0.05
        final = [proba_short, 1.0 - proba_long - proba_short, proba_long]
        d = decide_signal(final, _agree_all("LONG", 0.6), TRENDING_ADX, hmm_state=1)
        assert d.signal == "LONG"
        assert d.strength == expected_strength

    @pytest.mark.parametrize(
        ("proba_short", "expected_strength"),
        [
            (STRONG_PROBA - 1e-9, "weak"),
            (STRONG_PROBA, "strong"),
            (VERY_STRONG_PROBA, "very_strong"),
        ],
    )
    def test_short_strength_on_thresholds(self, proba_short, expected_strength):
        proba_long = 0.05
        final = [proba_short, 1.0 - proba_long - proba_short, proba_long]
        d = decide_signal(final, _agree_all("SHORT", 0.6), TRENDING_ADX, hmm_state=1)
        assert d.signal == "SHORT"
        assert d.strength == expected_strength

    def test_hold_when_probability_below_minimum(self):
        final = [0.20, 0.60, MIN_SIGNAL_PROB - 0.01]
        d = decide_signal(final, _agree_all("LONG", 0.6), TRENDING_ADX, hmm_state=1)
        assert d.signal == "HOLD"
        assert d.strength == "weak"
        assert d.num_agreeing == 0

    def test_hold_when_advantage_below_minimum(self):
        """Направление не опережает противоположное на MIN_ADVANTAGE."""
        proba_long = 0.33
        proba_short = proba_long - MIN_ADVANTAGE + 0.005
        final = [proba_short, 1.0 - proba_long - proba_short, proba_long]
        d = decide_signal(final, _agree_all("LONG", 0.6), TRENDING_ADX, hmm_state=1)
        assert d.signal == "HOLD"

    def test_no_trade_without_enough_soft_votes(self):
        """Вероятности проходят, но ни одна базовая модель не голосует за LONG."""
        final = [0.05, 0.35, 0.60]
        weak_base = _base(
            [0.5, 0.3, SOFT_VOTE_THRESH - 0.01],
            [0.5, 0.3, SOFT_VOTE_THRESH - 0.01],
            [0.5, 0.3, SOFT_VOTE_THRESH - 0.01],
        )
        d = decide_signal(final, weak_base, TRENDING_ADX, hmm_state=1)
        assert d.num_soft_long == 0
        assert d.signal == "HOLD"


# ════════════════════════════════════════════════════════════════
# (б) Fail-closed по ADX
# ════════════════════════════════════════════════════════════════


class TestAdxFailClosed:
    @pytest.mark.parametrize("adx", [None, float("nan"), np.float64("nan")])
    def test_unknown_adx_blocks_trade(self, adx):
        """ADX не посчитался → сделки нет.

        Регрессия: раньше live-путь при недоступном ADX ставил
        has_trend=True и торговал, а бэктест — не торговал. То есть
        торговый гейт в проде был fail-open ровно в тот момент, когда
        данных не хватало.
        """
        final = [0.02, 0.08, 0.90]  # максимально уверенный LONG
        d = decide_signal(final, _agree_all("LONG", 0.9), adx, hmm_state=1)
        assert d.has_trend is False
        assert d.signal == "HOLD"

    def test_adx_below_threshold_blocks_trade(self):
        final = [0.02, 0.08, 0.90]
        d = decide_signal(final, _agree_all("LONG", 0.9), FLAT_ADX, hmm_state=1)
        assert d.has_trend is False
        assert d.signal == "HOLD"

    def test_adx_above_threshold_allows_trade(self):
        final = [0.02, 0.08, 0.90]
        d = decide_signal(final, _agree_all("LONG", 0.9), TRENDING_ADX, hmm_state=1)
        assert d.has_trend is True
        assert d.signal == "LONG"


# ════════════════════════════════════════════════════════════════
# (в) и (г) HMM-режим
# ════════════════════════════════════════════════════════════════


class TestHmmRegimeFilter:
    @pytest.mark.parametrize("state", HMM_BLOCK_TRADE_STATES)
    def test_blocked_states_force_hold(self, state):
        """Режимы 0 и 2 блокируют сделку даже при сильнейших вероятностях."""
        final = [0.02, 0.08, 0.90]
        d = decide_signal(final, _agree_all("LONG", 0.9), TRENDING_ADX, hmm_state=state)
        assert d.blocked_by_hmm is True
        assert d.signal == "HOLD"
        assert d.strength == "weak"
        assert d.num_agreeing == 0

    @pytest.mark.parametrize("state", HMM_BLOCK_TRADE_STATES)
    def test_blocked_flag_false_when_signal_was_hold_anyway(self, state):
        """Флаг ставится только если сделку реально отменили."""
        final = [0.33, 0.34, 0.33]
        d = decide_signal(final, _agree_all("LONG", 0.4), FLAT_ADX, hmm_state=state)
        assert d.signal == "HOLD"
        assert d.blocked_by_hmm is False

    def test_state0_raises_probability_threshold(self):
        assert HMM_PROB_BOOST[0] == pytest.approx(0.03)
        d = decide_signal(
            [0.05, 0.60, 0.35],
            _agree_all("LONG", 0.6),
            TRENDING_ADX,
            hmm_state=0,
        )
        assert d.adj_min_signal_prob == pytest.approx(MIN_SIGNAL_PROB + HMM_PROB_BOOST[0])

    def test_state0_requires_two_votes(self):
        assert HMM_MIN_VOTES[0] == 2
        d = decide_signal(
            [0.05, 0.35, 0.60],
            _agree_all("LONG", 0.6),
            TRENDING_ADX,
            hmm_state=0,
        )
        assert d.min_votes == 2

    def test_unknown_state_uses_defaults(self):
        d = decide_signal(
            [0.05, 0.35, 0.60],
            _agree_all("LONG", 0.6),
            TRENDING_ADX,
            hmm_state=-1,
        )
        assert d.min_votes == 1
        assert d.adj_min_signal_prob == pytest.approx(MIN_SIGNAL_PROB)
        assert d.signal == "LONG"
        assert d.blocked_by_hmm is False

    def test_state1_is_the_only_tradable_regime(self):
        final = [0.05, 0.35, 0.60]
        by_state = {
            s: decide_signal(final, _agree_all("LONG", 0.6), TRENDING_ADX, hmm_state=s).signal
            for s in (0, 1, 2)
        }
        assert by_state[1] == "LONG"
        assert by_state[0] == "HOLD"
        assert by_state[2] == "HOLD"


# ════════════════════════════════════════════════════════════════
# (д) Формула confidence
# ════════════════════════════════════════════════════════════════


class TestConfidenceFormula:
    @pytest.mark.parametrize("n_agreeing", [1, 2, 3])
    def test_signal_confidence_matches_formula(self, n_agreeing):
        """confidence = proba * (AGREEMENT_BASE + SPAN * num_agreeing / K)."""
        proba_long = 0.60
        final = [0.05, 1.0 - proba_long - 0.05, proba_long]
        strong_row = [0.10, 0.20, 0.70]
        silent_row = [0.60, 0.30, SOFT_VOTE_THRESH - 0.01]
        rows = [strong_row] * n_agreeing + [silent_row] * (3 - n_agreeing)
        base = _base(*rows)

        d = decide_signal(final, base, TRENDING_ADX, hmm_state=1)
        assert d.signal == "LONG"
        assert d.num_agreeing == n_agreeing

        expected = proba_long * (AGREEMENT_BASE + AGREEMENT_SPAN * (n_agreeing / 3))
        assert d.confidence == pytest.approx(expected)
        assert d.agreement_ratio == pytest.approx(n_agreeing / 3)

    def test_hold_confidence_is_max_proba_times_factor(self):
        final = [0.20, 0.55, 0.25]
        d = decide_signal(final, _agree_all("LONG", 0.4), FLAT_ADX, hmm_state=1)
        assert d.signal == "HOLD"
        assert d.confidence == pytest.approx(max(final) * HOLD_CONFIDENCE_FACTOR)
        assert pytest.approx(0.7) == HOLD_CONFIDENCE_FACTOR

    def test_short_confidence_uses_short_probability(self):
        proba_short = 0.55
        final = [proba_short, 0.40, 0.05]
        d = decide_signal(final, _agree_all("SHORT", 0.7), TRENDING_ADX, hmm_state=1)
        assert d.signal == "SHORT"
        expected = proba_short * (AGREEMENT_BASE + AGREEMENT_SPAN * 1.0)
        assert d.confidence == pytest.approx(expected)


# ════════════════════════════════════════════════════════════════
# Диагностические поля
# ════════════════════════════════════════════════════════════════


class TestDiagnosticFields:
    def test_argmax_votes_are_reported_separately_from_soft_votes(self):
        """argmax-голоса не участвуют в решении, но должны быть корректны."""
        base = _base(
            [0.10, 0.20, 0.70],  # argmax LONG, soft LONG
            [0.30, 0.45, 0.25],  # argmax HOLD, soft и LONG, и SHORT
            [0.70, 0.20, 0.10],  # argmax SHORT, soft SHORT
        )
        d = decide_signal([0.05, 0.35, 0.60], base, TRENDING_ADX, hmm_state=1)
        assert d.num_long_votes == 1
        assert d.num_short_votes == 1
        # Soft-голоса не взаимоисключающи: модель со «смазанным» распределением
        # засчитывается обеим сторонам — на решение это не влияет, потому что
        # направление уже выбрано вероятностями стекинга.
        assert d.num_soft_long == 2
        assert d.num_soft_short == 2

    def test_single_base_model_is_accepted(self):
        """base_proba формы (3,) — одна модель, не должно падать на atleast_2d."""
        d = decide_signal([0.05, 0.35, 0.60], [0.10, 0.20, 0.70], TRENDING_ADX, hmm_state=1)
        assert d.signal == "LONG"
        assert d.agreement_ratio == pytest.approx(1.0)
