"""Тесты экономического ValidationGate + economic_summary."""

import numpy as np

from crypto_analysis.ml_models.deflated_sharpe import economic_summary
from crypto_analysis.ml_models.walk_forward import ValidationGate


def _good_metrics(**extra):
    m = {
        "f1_weighted": 0.55,
        "LONG_precision": 0.6,
        "SHORT_precision": 0.6,
        "LONG_count": 50,
        "SHORT_count": 50,
    }
    m.update(extra)
    return m


class TestBackwardCompat:
    def test_default_gate_unchanged_no_economic(self):
        # Без экономических порогов и без метрик — как раньше.
        res = ValidationGate().evaluate(_good_metrics())
        assert res["passed"] is True

    def test_default_gate_ignores_present_economic_metrics(self):
        # Метрики есть, но пороги не заданы → не влияют.
        res = ValidationGate().evaluate(_good_metrics(deflated_sharpe=0.1, profit_factor=0.5))
        assert res["passed"] is True

    def test_failing_base_still_fails(self):
        res = ValidationGate().evaluate(_good_metrics(f1_weighted=0.1))
        assert res["passed"] is False
        assert any("F1" in r for r in res["reasons"])


class TestBaseThresholds:
    """Базовые (не экономические) пороги гейта.

    Раньше эти же проверки жили вторым комплектом в
    test_walk_forward_logic.py со своим хелпером `_metrics` — два файла на
    один класс без перекрёстных ссылок. Канонический файл по
    `ValidationGate` — этот.
    """

    def test_all_metrics_good_passes(self):
        res = ValidationGate().evaluate(_good_metrics())
        assert res["passed"] is True
        assert res["recommendation"] == "deploy"
        assert res["reasons"] == []

    def test_low_f1_rejected(self):
        res = ValidationGate(min_f1=0.35).evaluate(_good_metrics(f1_weighted=0.20))
        assert res["passed"] is False
        assert any("F1" in r for r in res["reasons"])
        assert res["recommendation"] == "reject"

    def test_low_wr_proxy_rejected(self):
        res = ValidationGate().evaluate(_good_metrics(LONG_precision=0.10, SHORT_precision=0.10))
        assert res["passed"] is False
        assert any("WR proxy" in r for r in res["reasons"])

    def test_class_collapse_rejected(self):
        res = ValidationGate(min_class_predictions=10).evaluate(_good_metrics(LONG_count=2))
        assert res["passed"] is False
        assert any("LONG count" in r for r in res["reasons"])

    def test_multiple_failures_stay_reject(self):
        res = ValidationGate().evaluate(_good_metrics(f1_weighted=0.10, LONG_count=2))
        assert res["passed"] is False
        assert res["recommendation"] == "reject"
        assert len(res["reasons"]) >= 2


class TestEconomicChecks:
    def test_dsr_pass(self):
        res = ValidationGate(min_dsr=0.9).evaluate(_good_metrics(deflated_sharpe=0.95))
        assert res["passed"] is True

    def test_dsr_fail(self):
        res = ValidationGate(min_dsr=0.9).evaluate(_good_metrics(deflated_sharpe=0.5))
        assert res["passed"] is False
        assert any("DSR" in r for r in res["reasons"])

    def test_profit_factor_fail(self):
        res = ValidationGate(min_profit_factor=1.0).evaluate(_good_metrics(profit_factor=0.8))
        assert res["passed"] is False
        assert any("ProfitFactor" in r for r in res["reasons"])

    def test_sharpe_fail(self):
        res = ValidationGate(min_sharpe=0.1).evaluate(_good_metrics(sharpe=-0.2))
        assert res["passed"] is False
        assert any("Sharpe" in r for r in res["reasons"])

    def test_threshold_set_but_metric_absent_is_skipped(self):
        # Порог задан, но метрики нет → проверка пропускается (не блокирует).
        res = ValidationGate(min_dsr=0.9, min_profit_factor=1.0).evaluate(_good_metrics())
        assert res["passed"] is True

    def test_metrics_summary_includes_economic(self):
        res = ValidationGate(min_dsr=0.9).evaluate(
            _good_metrics(deflated_sharpe=0.95, profit_factor=1.4, sharpe=0.3)
        )
        ms = res["metrics_summary"]
        assert ms["dsr"] == 0.95 and ms["profit_factor"] == 1.4 and ms["sharpe"] == 0.3


class TestEconomicSummary:
    def test_profitable_series(self):
        rng = np.random.default_rng(0)
        r = rng.normal(0.001, 0.01, 500)  # положительный дрейф
        s = economic_summary(r)
        assert s["n_obs"] == 500
        assert s["profit_factor"] > 1.0
        assert s["sharpe"] > 0

    def test_all_gains_infinite_pf(self):
        s = economic_summary([0.01, 0.02, 0.03])
        assert s["profit_factor"] == float("inf")

    def test_empty_returns(self):
        s = economic_summary([])
        assert s["n_obs"] == 0

    def test_losing_series_pf_below_one(self):
        s = economic_summary([0.01, -0.02, -0.03, 0.005])
        assert s["profit_factor"] < 1.0
