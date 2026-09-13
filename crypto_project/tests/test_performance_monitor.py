"""
Мониторинг деградации модели: `trading.performance_monitor`.

Константы порогов переименованы так, чтобы имя совпадало с уровнем, который
С ЭТОГО значения начинается: THRESHOLD_OK/WARNING/CRITICAL использовались со
сдвигом на ступень, и `THRESHOLD_CRITICAL` на деле означал полную остановку
торговли. Прочитать код и понять, при каком score система встанет, было
нельзя — что для модуля, который эту остановку и объявляет, недопустимо.

Здесь зафиксирован фактический маппинг degradation_score → alert_level
и то, какие рекомендации с какого порога включаются.
"""

from __future__ import annotations

import pytest

from crypto_analysis.trading import performance_monitor as pm

SCORE_FUNCS = (
    "_score_win_rate",
    "_score_consecutive_losses",
    "_score_drawdown",
    "_score_regime_change",
    "_score_profit_factor",
    "_score_confidence_accuracy",
)


@pytest.fixture
def degradation_at(monkeypatch):
    """Фабрика: посчитать вердикт при ЗАДАННОМ degradation_score.

    Весь вес отдаётся одной компоненте, а она возвращает нужное значение:
    так итоговый score равен целевому ТОЧНО, без накопления погрешности
    взвешенной суммы (0.7 из шести слагаемых даёт 0.6999999999999998 и
    граничный тест начинает проверять арифметику float, а не маппинг).
    """

    def _run(score: float) -> dict:
        monkeypatch.setattr(pm, "compute_model_version", lambda c, h: "v1")
        monkeypatch.setattr(
            pm,
            "get_rolling_stats",
            lambda *a, **kw: {
                "count": 20,
                "win_rate": 0.5,
                "consecutive_losses": 0,
                "profit_factor": 1.0,
            },
        )
        monkeypatch.setattr(pm, "get_period_stats", lambda *a, **kw: {"max_drawdown": 0.0})
        monkeypatch.setattr(pm, "get_recent_trades", lambda *a, **kw: [object()])
        monkeypatch.setattr(
            pm,
            "WEIGHTS",
            {"win_rate": 1.0} | dict.fromkeys(set(pm.WEIGHTS) - {"win_rate"}, 0.0),
        )
        for name in SCORE_FUNCS:
            monkeypatch.setattr(pm, name, lambda *a, _v=score, **kw: _v)
        return pm.compute_degradation_score("BTC/USDT", "24h")

    return _run


class TestWeightsSumToOne:
    def test_weights_are_a_partition(self):
        assert sum(pm.WEIGHTS.values()) == pytest.approx(1.0)


class TestAlertLevelMapping:
    @pytest.mark.parametrize(
        ("score", "expected"),
        [
            (0.0, "ok"),
            (0.29, "ok"),
            (0.30, "warning"),
            (0.49, "warning"),
            (0.50, "critical"),
            (0.69, "critical"),
            (0.70, "stopped"),
            (1.0, "stopped"),
        ],
    )
    def test_score_to_level(self, degradation_at, score, expected):
        res = degradation_at(score)
        assert res["degradation_score"] == pytest.approx(score)
        assert res["alert_level"] == expected

    def test_constants_match_boundaries(self):
        assert pytest.approx(0.3) == pm.WARNING_AT
        assert pytest.approx(0.5) == pm.CRITICAL_AT
        assert pytest.approx(0.7) == pm.STOP_AT

    def test_old_names_are_gone(self):
        for old in ("THRESHOLD_OK", "THRESHOLD_WARNING", "THRESHOLD_CRITICAL"):
            assert not hasattr(pm, old), (
                f"{old} использовалась со сдвигом на ступень — имя обязано "
                "совпадать с уровнем, который с этого значения начинается"
            )


class TestRecommendations:
    @pytest.mark.parametrize(
        ("score", "stop", "reduce", "retrain"),
        [
            (0.29, False, False, False),
            (0.30, False, False, False),
            (0.49, False, False, False),
            (0.50, False, True, True),
            (0.69, False, True, True),
            (0.70, True, True, True),
        ],
    )
    def test_flags_switch_on_named_thresholds(self, degradation_at, score, stop, reduce, retrain):
        res = degradation_at(score)
        assert res["stop_trading"] is stop
        assert res["reduce_position"] is reduce
        assert res["retrain_recommended"] is retrain

    def test_no_trades_is_ok(self, monkeypatch):
        monkeypatch.setattr(pm, "compute_model_version", lambda c, h: "v1")
        monkeypatch.setattr(pm, "get_rolling_stats", lambda *a, **kw: {"count": 0})
        monkeypatch.setattr(pm, "get_period_stats", lambda *a, **kw: {})
        monkeypatch.setattr(pm, "get_recent_trades", lambda *a, **kw: [])

        res = pm.compute_degradation_score("BTC/USDT", "24h")
        assert res["degradation_score"] == 0.0
        assert res["alert_level"] == "ok"
        assert res["stop_trading"] is False


class TestHorizonsComeFromConfig:
    def test_no_hardcoded_horizon_list(self):
        import inspect

        from crypto_analysis.trading.strategy_config import HORIZONS

        src = inspect.getsource(pm)
        assert 'for horizon in ["24h"]' not in src, (
            "список горизонтов снова захардкожен — при включении MULTI_HORIZON "
            "мониторинг будет молча следить только за 24h"
        )
        assert pm.HORIZONS is HORIZONS

    def test_public_model_version_is_used(self):
        import inspect

        src = inspect.getsource(pm)
        assert "_compute_model_version" not in src, (
            "монитор обязан импортировать публичное имя compute_model_version"
        )
