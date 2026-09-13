"""Тесты compute-слоя Alpha Decay & Drift (Фаза 3.7).

Чистая математика на синтетике — моделей/БД не требуется. SHAP-compute
(compute_shap_report) не покрыт: требует пакет shap + tuned-модель (снимается
ПОСЛЕ bulk-tune), проверяется отдельно на этапе врезки.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.tree import DecisionTreeClassifier

from crypto_analysis.ml_models.alpha_decay_monitor import (
    AlphaDecayMonitor,
    DriftSeverity,
    ShapDriftDetector,
    detect_change_points,
    information_coefficient,
    permutation_importance_mda,
    population_stability_index,
    population_stability_report,
    rolling_information_coefficient,
    shap_drift,
)


class TestInformationCoefficient:
    def test_perfect_positive(self):
        x = np.arange(50, dtype=float)
        assert information_coefficient(x, x) == pytest.approx(1.0)

    def test_perfect_negative(self):
        x = np.arange(50, dtype=float)
        assert information_coefficient(x, -x) == pytest.approx(-1.0)

    def test_noise_near_zero(self):
        rng = np.random.default_rng(0)
        ic = information_coefficient(rng.normal(size=500), rng.normal(size=500))
        assert abs(ic) < 0.15

    def test_insufficient_samples_returns_nan(self):
        assert np.isnan(information_coefficient([1, 2, 3], [3, 2, 1]))

    def test_constant_side_returns_nan(self):
        assert np.isnan(information_coefficient(np.ones(50), np.arange(50.0)))

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError):
            information_coefficient(np.arange(30.0), np.arange(29.0))


class TestRollingIC:
    def test_shape_and_warmup_nan(self):
        rng = np.random.default_rng(1)
        n, w = 60, 30
        preds = rng.normal(size=n)
        rets = preds + rng.normal(scale=0.1, size=n)
        out = rolling_information_coefficient(preds, rets, window=w)
        assert len(out) == n
        assert out.iloc[: w - 1].isna().all()
        assert out.iloc[w - 1 :].notna().all()
        assert out.iloc[-1] > 0.5

    def test_invalid_window_raises(self):
        with pytest.raises(ValueError):
            rolling_information_coefficient(np.arange(30.0), np.arange(30.0), window=0)


class TestPSI:
    def test_identical_near_zero(self):
        rng = np.random.default_rng(2)
        base = rng.normal(size=5000)
        assert population_stability_index(base, base) < 0.01

    def test_shifted_high(self):
        rng = np.random.default_rng(3)
        base = rng.normal(0.0, 1.0, 5000)
        shifted = rng.normal(2.0, 1.0, 5000)
        assert population_stability_index(base, shifted) > 0.4

    def test_insufficient_returns_nan(self):
        assert np.isnan(population_stability_index([1.0, 2.0], [1.0], bins=10))

    def test_report_max_and_worst(self):
        rng = np.random.default_rng(4)
        n = 3000
        expected = pd.DataFrame(
            {
                "stable": rng.normal(0, 1, n),
                "drifted": rng.normal(0, 1, n),
            }
        )
        actual = pd.DataFrame(
            {
                "stable": rng.normal(0, 1, n),
                "drifted": rng.normal(3, 1, n),
            }
        )
        rep = population_stability_report(expected, actual)
        assert rep["worst"] == "drifted"
        assert rep["max"] > rep["per_feature"]["stable"]


class TestChangePoints:
    def test_detects_level_shift(self):
        series = np.concatenate([np.full(40, 0.1), np.full(40, 0.9)])
        cps = detect_change_points(series, min_size=5)
        assert cps, "должна найтись хотя бы одна точка слома"
        assert any(30 <= c <= 50 for c in cps)

    def test_flat_series_no_change(self):
        assert detect_change_points(np.full(80, 0.5)) == []

    def test_too_short_returns_empty(self):
        assert detect_change_points([0.1, 0.9], min_size=5) == []


class TestMDA:
    def _data(self, n=200, seed=0):
        rng = np.random.default_rng(seed)
        informative = rng.normal(size=n)
        noise = rng.normal(size=n)
        y = (informative > 0).astype(int)
        X = pd.DataFrame({"informative": informative, "noise": noise})
        idx = np.arange(n)
        splits = [(idx[: n // 2], idx[n // 2 :]), (idx[n // 2 :], idx[: n // 2])]
        return X, y, splits

    def test_informative_beats_noise(self):
        X, y, splits = self._data()
        mda = permutation_importance_mda(
            lambda: DecisionTreeClassifier(max_depth=3, random_state=0),
            X,
            y,
            splits,
            n_repeats=5,
        )
        assert mda["informative"] > mda["noise"]
        assert mda["noise"] < 0.05


class TestShapDrift:
    def test_identical_not_drifted(self):
        base = {f"f{i}": float(i + 1) for i in range(10)}
        res = shap_drift(base, dict(base))
        assert res["drifted"] is False
        assert res["kendall_tau"] == pytest.approx(1.0)
        assert res["magnitude_drop"] == pytest.approx(0.0)

    def test_magnitude_collapse_drifts(self):
        base = {f"f{i}": float(i + 1) for i in range(10)}
        current = {k: v * 0.2 for k, v in base.items()}
        res = shap_drift(base, current)
        assert res["magnitude_drop"] > 0.5
        assert res["drifted"] is True

    def test_rank_reversal_drifts(self):
        base = {f"f{i}": float(i + 1) for i in range(10)}
        current = {f"f{i}": float(10 - i) for i in range(10)}
        res = shap_drift(base, current)
        assert res["kendall_tau"] < 0.6
        assert res["drifted"] is True

    def test_too_few_common_features(self):
        res = shap_drift({"a": 1.0, "b": 2.0}, {"a": 1.0})
        assert res["drifted"] is None

    def test_nan_values_filtered(self):
        base = {f"f{i}": float(i + 1) for i in range(10)}
        current = dict(base)
        current["f3"] = float("nan")
        res = shap_drift(base, current)
        assert res["drifted"] is False
        assert np.isfinite(res["kendall_tau"])
        assert np.isfinite(res["ks_pvalue"])


class TestAlphaDecayMonitor:
    def test_healthy_is_ok(self):
        x = np.arange(60, dtype=float)
        verdict = AlphaDecayMonitor().evaluate(predictions=x, forward_returns=x)
        assert verdict.severity is DriftSeverity.OK
        assert verdict.ic == pytest.approx(1.0)

    def test_negative_ic_triggers_stop(self):
        x = np.arange(60, dtype=float)
        verdict = AlphaDecayMonitor().evaluate(predictions=x, forward_returns=-x)
        assert verdict.severity is DriftSeverity.STOP

    def test_psi_alarm(self):
        rng = np.random.default_rng(5)
        n = 3000
        base = pd.DataFrame({"f": rng.normal(0, 1, n)})
        recent = pd.DataFrame({"f": rng.normal(3, 1, n)})
        verdict = AlphaDecayMonitor().evaluate(baseline_features=base, recent_features=recent)
        assert verdict.severity is DriftSeverity.ALARM
        assert verdict.psi_worst_feature == "f"

    def test_no_inputs_is_ok(self):
        assert AlphaDecayMonitor().evaluate().severity is DriftSeverity.OK

    def test_ic_severity_boundaries(self):
        m = AlphaDecayMonitor()
        assert m.evaluate(ic=0.05).severity is DriftSeverity.OK
        assert m.evaluate(ic=0.01).severity is DriftSeverity.WARN
        assert m.evaluate(ic=-0.005).severity is DriftSeverity.WARN
        assert m.evaluate(ic=-0.01).severity is DriftSeverity.WARN
        assert m.evaluate(ic=-0.02).severity is DriftSeverity.STOP


class TestShapDriftDetector:
    def test_requires_baseline(self):
        with pytest.raises(ValueError):
            ShapDriftDetector().compare({"a": 1.0})

    def test_set_baseline_and_compare(self):
        base = {f"f{i}": float(i + 1) for i in range(10)}
        det = ShapDriftDetector()
        det.set_baseline(base)
        assert det.compare(dict(base))["drifted"] is False
