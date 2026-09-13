"""
Группа D/scope (16.06.2026) — LogReg как тюнингуемая diversity-модель.

* train_model_on_fold("logreg") строит рабочий Pipeline (scaler+LR), predict_proba
  даёт корректные 3-классовые вероятности (l2 и l1/saga)
* get_param_grid("logreg") отдаёт C + penalty
* get_best_params end-to-end smoke на синтетике (CPU): объектив + нормализация
  грида (bulk_tune_all передаёт грид ОДНОЙ модели) + fold-loop + log_loss
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from crypto_analysis.ml_models.hyperparams_tuner import (
    get_best_params,
    get_param_grid,
)
from crypto_analysis.ml_models.tree_models import train_model_on_fold


def _xy(n=300, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.standard_normal((n, 6)), columns=[f"f{i}" for i in range(6)])
    # циклический 3-классовый таргет → все классы в каждом фолде
    y = pd.Series(np.tile([0, 1, 2], n // 3 + 1)[:n])
    return X, y


class TestLogRegFold:
    def test_l2_proba_3class(self):
        X, y = _xy()
        m = train_model_on_fold(X, y, "logreg", {"C": 1.0, "penalty": "l2"})
        p = m.predict_proba(X)
        assert p.shape == (len(X), 3)
        assert np.allclose(p.sum(axis=1), 1.0, atol=1e-6)

    def test_l1_liblinear_works(self):
        # l1 не в гриде, но модель его поддерживает (→ liblinear, быстрый для l1).
        X, y = _xy(seed=1)
        m = train_model_on_fold(X, y, "logreg", {"C": 0.5, "penalty": "l1"})
        assert m.predict_proba(X).shape == (len(X), 3)


class TestParamGrid:
    def test_logreg_grid(self):
        g = get_param_grid("logreg")
        assert "C" in g and "penalty" in g
        # Грид l1/l2 не меняем (Optuna categorical в существующей студии). Скорость
        # — солвером: l2→lbfgs, l1→liblinear (см. train_model_on_fold).
        assert set(g["penalty"]) == {"l1", "l2"}


class TestGetBestParamsSmoke:
    def test_logreg_end_to_end(self, tmp_path, monkeypatch):
        # hyperparams/ + optuna sqlite пишутся в cwd → изолируем в tmp.
        monkeypatch.chdir(tmp_path)
        X, y = _xy(n=360, seed=2)
        best = get_best_params(
            X_train=X,
            y_train=y,
            model_type="logreg",
            currency="BTC/USDT",
            horizon="24h",
            n_splits=3,
            n_iter=2,
            param_grids=get_param_grid("logreg"),  # грид ОДНОЙ модели
            force_retune=True,
        )
        assert isinstance(best, dict)
        assert "C" in best and "penalty" in best
        assert best["penalty"] in ("l1", "l2")
        # sqlite-студия создана в изолированном cwd
        assert (tmp_path / "hyperparams" / "optuna_studies.db").exists()
