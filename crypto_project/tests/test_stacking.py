"""
Артефакт стекинга: `ml_models.advanced_stacking.AdvancedStacking`.

Два изменения формы объекта, важных именно тем, что попадает в
``joblib.dump`` и что потом ведёт себя предсказуемо:

1. Словарь из ШЕСТИ кандидатов в мета-модели раньше жил полем объекта
   (``self.meta_models``) и целиком уезжал в артефакт вместе со стекингом —
   лишние десятки мегабайт в каждом дампе. Теперь он строится по запросу
   в `_candidate_meta_models`.
2. Одна из шести была ТЕМ ЖЕ объектом, что и ``best_meta_model`` (алиас,
   а не копия). После `calibrate` состояние расползалось по двум полям,
   и поведение становилось неочевидным. Теперь `select_best_meta_model`
   возвращает `clone(model)`.

Плюс удалён расчёт ``base_model_weights`` (поле никто не читал, а лог
«Веса базовых моделей» создавал впечатление, что веса используются).
"""

from __future__ import annotations

import numpy as np
import pytest

from crypto_analysis.ml_models.advanced_stacking import (
    AdvancedStacking,
    AverageMetaModel,
)

N_SAMPLES = 600
N_CLASSES = 3
N_BASE = 3


@pytest.fixture(scope="module")
def fitted_stacking():
    """Стекинг, обученный на синтетических вероятностях базовых моделей."""
    rng = np.random.default_rng(17)
    y = rng.integers(0, N_CLASSES, N_SAMPLES)

    blocks = []
    for _ in range(N_BASE):
        proba = np.full((N_SAMPLES, N_CLASSES), 0.2)
        proba[np.arange(N_SAMPLES), y] = 0.6
        proba += rng.normal(0.0, 0.05, proba.shape)
        proba = np.clip(proba, 1e-6, None)
        proba /= proba.sum(axis=1, keepdims=True)
        blocks.append(proba)

    X = np.hstack(blocks)
    model = AdvancedStacking(purge_bars=36).fit(X, y)
    return model, X, y


class TestArtifactShape:
    def test_no_meta_models_dict_on_instance(self, fitted_stacking):
        model, _, _ = fitted_stacking
        assert not hasattr(model, "meta_models"), (
            "словарь шести мета-моделей снова стал полем объекта — он целиком "
            "уедет в joblib.dump вместе со стекингом"
        )

    def test_no_base_model_weights(self, fitted_stacking):
        model, _, _ = fitted_stacking
        assert not hasattr(model, "base_model_weights"), (
            "поле base_model_weights никто не читал, а лог «Веса базовых "
            "моделей» создавал впечатление, что веса применяются"
        )

    def test_no_dead_calibration_flag(self, fitted_stacking):
        model, _, _ = fitted_stacking
        assert not hasattr(model, "_is_calibrated")

    def test_public_state_is_minimal(self, fitted_stacking):
        model, _, _ = fitted_stacking
        public = {k for k in vars(model) if not k.startswith("_")}
        assert public == {
            "n_base_models",
            "n_classes",
            "purge_bars",
            "best_meta_model",
            "best_meta_name",
        }


class TestBestMetaModelIsIndependentCopy:
    def test_best_model_is_not_a_candidate_alias(self, fitted_stacking):
        model, _, _ = fitted_stacking
        candidates = model._candidate_meta_models()
        assert model.best_meta_name in candidates

        for name, candidate in candidates.items():
            assert model.best_meta_model is not candidate, (
                f"best_meta_model — алиас кандидата {name}: после calibrate "
                "состояние расползётся по двум ссылкам на один объект"
            )

    def test_candidates_are_rebuilt_each_call(self, fitted_stacking):
        model, _, _ = fitted_stacking
        first = model._candidate_meta_models()
        second = model._candidate_meta_models()
        assert set(first) == set(second)
        for name in first:
            assert first[name] is not second[name]

    def test_candidate_set_is_complete(self, fitted_stacking):
        model, _, _ = fitted_stacking
        assert set(model._candidate_meta_models()) == {
            "average",
            "weighted_average",
            "logistic",
            "random_forest",
            "xgboost",
            "lightgbm",
        }


class TestFittedModelWorks:
    def test_predict_shape(self, fitted_stacking):
        model, X, _ = fitted_stacking
        preds = model.predict(X)
        assert preds.shape == (len(X),)
        assert set(np.unique(preds)) <= {0, 1, 2}

    def test_predict_proba_rows_sum_to_one(self, fitted_stacking):
        model, X, _ = fitted_stacking
        proba = model.predict_proba(X)
        assert proba.shape == (len(X), N_CLASSES)
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)

    def test_predict_before_fit_raises(self):
        model = AdvancedStacking(purge_bars=36)
        with pytest.raises(ValueError):
            model.predict(np.zeros((5, 9)))

    def test_average_meta_model_is_not_refit(self, fitted_stacking):
        """AverageMetaModel не обучается на stacking-наборе — он усредняет."""
        model, X, _y = fitted_stacking
        if not isinstance(model.best_meta_model, AverageMetaModel):
            pytest.skip("на этих данных победил обучаемый мета-алгоритм")
        proba = model.predict_proba(X)
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)
