"""Тесты adversarial_validation — детектор covariate-shift перед freeze."""

import numpy as np
import pandas as pd

from crypto_analysis.ml_models.adversarial_validation import (
    MODERATE_MAX_AUC,
    STATIONARY_MAX_AUC,
    AdversarialResult,
    _verdict_for_auc,
    adversarial_validation,
)


def _stationary_frame(n=1000, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "f1": rng.normal(0, 1, n),
            "f2": rng.normal(5, 2, n),
            "f3": rng.uniform(-1, 1, n),
        }
    )


def _drifted_frame(n=1000, seed=0):
    """Одна фича резко сдвигается во второй половине — сильный covariate-shift."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "stable1": rng.normal(0, 1, n),
            "stable2": rng.normal(0, 1, n),
            "drifter": rng.normal(0, 1, n),
        }
    )
    df.loc[df.index >= n // 2, "drifter"] += 10.0
    return df


class TestVerdictThresholds:
    def test_stationary(self):
        assert _verdict_for_auc(0.50) == "stationary"
        assert _verdict_for_auc(STATIONARY_MAX_AUC) == "stationary"

    def test_moderate(self):
        assert _verdict_for_auc(STATIONARY_MAX_AUC + 0.01) == "moderate_shift"
        assert _verdict_for_auc(MODERATE_MAX_AUC) == "moderate_shift"

    def test_strong(self):
        assert _verdict_for_auc(MODERATE_MAX_AUC + 0.01) == "strong_shift"
        assert _verdict_for_auc(0.99) == "strong_shift"


class TestStationary:
    def test_iid_features_give_auc_near_half(self):
        res = adversarial_validation(_stationary_frame(), test_frac=0.3)
        assert isinstance(res, AdversarialResult)
        assert res.verdict == "stationary"
        assert res.auc < 0.60
        assert res.n_features == 3


class TestDrift:
    def test_injected_drift_detected(self):
        res = adversarial_validation(_drifted_frame(), test_frac=0.5)
        assert res.verdict == "strong_shift"
        assert res.auc > MODERATE_MAX_AUC

    def test_drifter_is_top_feature(self):
        res = adversarial_validation(_drifted_frame(), test_frac=0.5, top_k=3)
        top_names = [name for name, _imp in res.top_features]
        assert top_names[0] == "drifter"

    def test_exclude_removes_drifter_and_shift(self):
        """Исключив дрейфующую фичу по префиксу, сдвиг исчезает."""
        res = adversarial_validation(_drifted_frame(), test_frac=0.5, exclude_cols=("drift",))
        assert "drifter" not in [n for n, _ in res.top_features]
        assert res.verdict == "stationary"
        assert res.n_features == 2


class TestEdgeCases:
    def test_empty_frame(self):
        res = adversarial_validation(pd.DataFrame())
        assert res.verdict == "insufficient"
        assert res.n_rows == 0

    def test_too_few_rows(self):
        res = adversarial_validation(_stationary_frame(n=10))
        assert res.verdict == "insufficient"

    def test_constant_columns_dropped(self):
        df = _stationary_frame(n=500)
        df["const"] = 3.14
        res = adversarial_validation(df)
        assert res.n_features == 3  # const исключена

    def test_all_constant_insufficient(self):
        df = pd.DataFrame({"a": [1.0] * 500, "b": [2.0] * 500})
        res = adversarial_validation(df)
        assert res.verdict == "insufficient"

    def test_nan_and_inf_handled(self):
        df = _stationary_frame(n=500)
        df.loc[0:10, "f1"] = np.nan
        df.loc[11:20, "f2"] = np.inf
        res = adversarial_validation(df)
        assert res.verdict in ("stationary", "moderate_shift")
        assert res.auc == res.auc  # not NaN

    def test_non_numeric_columns_ignored(self):
        df = _stationary_frame(n=500)
        df["label"] = "x"
        res = adversarial_validation(df)
        assert res.n_features == 3

    def test_as_dict_roundtrip(self):
        res = adversarial_validation(_stationary_frame(n=300))
        d = res.as_dict()
        assert set(d) == {
            "verdict",
            "auc",
            "n_rows",
            "n_features",
            "test_frac",
            "top_features",
            "note",
        }
