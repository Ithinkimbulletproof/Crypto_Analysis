"""
Phase 3.4 — Ensemble Diversity + Regime Routing + LSTM.

Покрываем чистую/тестируемую инфраструктуру:
* EnsembleDiversityMonitor: correlation matrix, disagreement rate, Fleiss kappa, summary
* DynamicEnsembleWeights: best→max / worst→min, sum=1, single model, equal scores, apply()
* RegimeRouter: routing по state, entropy-fallback, неизвестный ключ, state_to_key map
* CryptoLSTM / LSTMClassifier: forward shape, fit→predict_proba (softmax), make_sequences
"""
from __future__ import annotations

import numpy as np
import pytest

from crypto_analysis.ml_models.ensemble_metrics import EnsembleDiversityMonitor
from crypto_analysis.ml_models.dynamic_weights import DynamicEnsembleWeights
from crypto_analysis.ml_models.regime_routing import RegimeRouter, normalized_entropy


def _proba(argmax_classes, n_classes=3, conf=0.8):
    """Строит proba-матрицу с заданным argmax-классом на каждый сэмпл."""
    arr = np.full((len(argmax_classes), n_classes), (1 - conf) / (n_classes - 1))
    for i, c in enumerate(argmax_classes):
        arr[i, c] = conf
    return arr


class TestDiversityMonitor:
    def setup_method(self):
        self.mon = EnsembleDiversityMonitor()

    def test_correlation_matrix_shape_and_diag(self):
        rng = np.random.default_rng(0)
        preds = {
            "xgb": rng.random((50, 3)),
            "lgb": rng.random((50, 3)),
            "lstm": rng.random((50, 3)),
        }
        corr = self.mon.compute_prediction_correlation(preds)
        assert corr.shape == (3, 3)
        assert np.allclose(np.diag(corr), 1.0)

    def test_identical_models_full_disagreement_zero(self):
        a = _proba([0, 1, 2, 0, 1])
        preds = {"m1": a, "m2": a.copy()}
        assert self.mon.compute_disagreement_rate(preds) == 0.0

    def test_disagreement_rate(self):
        m1 = _proba([0, 0, 0, 0])
        m2 = _proba([0, 1, 1, 0])
        # сэмплы 1,2 расходятся → 0.5
        assert self.mon.compute_disagreement_rate({"a": m1, "b": m2}) == pytest.approx(0.5)

    def test_kappa_full_agreement(self):
        a = _proba([0, 1, 2, 0])
        kappa = self.mon.compute_kappa_diversity({"a": a, "b": a.copy()})
        assert kappa == pytest.approx(1.0)

    def test_kappa_disagreement_lower(self):
        m1 = _proba([0, 1, 2, 0])
        m2 = _proba([2, 0, 1, 2])
        kappa = self.mon.compute_kappa_diversity({"a": m1, "b": m2})
        assert kappa < 1.0

    def test_summary_keys(self):
        rng = np.random.default_rng(1)
        preds = {"a": rng.random((40, 3)), "b": rng.random((40, 3))}
        s = self.mon.summary(preds)
        assert set(s) == {"avg_correlation", "disagreement_rate",
                          "fleiss_kappa", "n_models", "healthy"}

    def test_mismatched_shapes_raise(self):
        with pytest.raises(ValueError):
            self.mon.compute_disagreement_rate({"a": _proba([0, 1]), "b": _proba([0, 1, 2])})

    def test_empty_raises(self):
        with pytest.raises(ValueError):
            self.mon.compute_disagreement_rate({})


class TestDynamicWeights:
    def test_best_gets_more_than_worst(self):
        dw = DynamicEnsembleWeights()
        w = dw.update({"good": 0.65, "mid": 0.55, "bad": 0.45})
        assert w["good"] > w["mid"] > w["bad"]

    def test_weights_sum_to_one(self):
        dw = DynamicEnsembleWeights()
        w = dw.update({"a": 0.6, "b": 0.5, "c": 0.4})
        assert sum(w.values()) == pytest.approx(1.0)

    def test_single_model(self):
        dw = DynamicEnsembleWeights()
        assert dw.update({"only": 0.7}) == {"only": 1.0}

    def test_equal_scores_equal_weights(self):
        dw = DynamicEnsembleWeights()
        w = dw.update({"a": 0.5, "b": 0.5, "c": 0.5})
        assert w["a"] == pytest.approx(w["b"]) == pytest.approx(w["c"])

    def test_invalid_bounds(self):
        with pytest.raises(ValueError):
            DynamicEnsembleWeights(min_weight=0.5, max_weight=0.4)

    def test_empty_perf_raises(self):
        with pytest.raises(ValueError):
            DynamicEnsembleWeights().update({})

    def test_apply_weighted_average(self):
        dw = DynamicEnsembleWeights()
        dw.update({"a": 0.9, "b": 0.1})  # a доминирует
        a = _proba([0, 0], conf=0.9)
        b = _proba([2, 2], conf=0.9)
        out = dw.apply({"a": a, "b": b})
        # argmax должен тяготеть к классу модели "a" (0)
        assert np.argmax(out[0]) == 0

    def test_apply_no_weights_equal(self):
        dw = DynamicEnsembleWeights()
        a = _proba([0, 0])
        b = _proba([2, 2])
        out = dw.apply({"a": a, "b": b})
        assert out.shape == (2, 3)


class _StubModel:
    def __init__(self, label):
        self.label = label

    def predict(self, X):
        return np.array([self.label] * len(X))

    def predict_proba(self, X):
        p = np.zeros((len(X), 3))
        p[:, self.label] = 1.0
        return p


class TestRegimeRouter:
    def setup_method(self):
        self.models = {
            "trending_up": _StubModel(2),
            "ranging": _StubModel(1),
            "volatile": _StubModel(0),
        }
        self.baseline = _StubModel(1)
        self.router = RegimeRouter(self.models, self.baseline, entropy_threshold=0.8)

    def test_normalized_entropy_bounds(self):
        assert normalized_entropy([1.0, 0.0, 0.0]) == pytest.approx(0.0)
        assert normalized_entropy([1 / 3, 1 / 3, 1 / 3]) == pytest.approx(1.0)

    def test_routes_to_regime_model(self):
        key, model, fb = self.router.select("trending_up", [0.9, 0.05, 0.05])
        assert key == "trending_up"
        assert fb is False
        assert model is self.models["trending_up"]

    def test_high_entropy_fallback(self):
        key, model, fb = self.router.select("trending_up", [0.34, 0.33, 0.33])
        assert fb is True
        assert model is self.baseline

    def test_unknown_key_fallback(self):
        key, model, fb = self.router.select("nonexistent", [0.9, 0.05, 0.05])
        assert fb is True
        assert model is self.baseline

    def test_state_to_key_mapping(self):
        router = RegimeRouter(
            self.models, self.baseline, entropy_threshold=0.9,
            state_to_key={0: "volatile", 1: "ranging", 2: "trending_up"},
        )
        key, model, fb = router.select(2, [0.9, 0.05, 0.05])
        assert key == "trending_up"

    def test_route_proba_uses_selected_model(self):
        proba = self.router.route_proba(np.zeros((3, 5)), "volatile", [0.95, 0.03, 0.02])
        assert np.argmax(proba[0]) == 0

    def test_no_state_proba_skips_entropy(self):
        key, model, fb = self.router.select("ranging", None)
        assert key == "ranging"
        assert fb is False


class TestLSTM:
    def test_forward_shape(self):
        import torch
        from crypto_analysis.ml_models.lstm_model import CryptoLSTM
        model = CryptoLSTM(n_features=8, hidden_size=16, num_layers=1,
                           n_classes=3, attention_heads=2)
        out = model(torch.randn(4, 10, 8))
        assert out.shape == (4, 3)

    def test_make_sequences(self):
        from crypto_analysis.ml_models.lstm_model import LSTMClassifier
        feats = np.arange(20).reshape(10, 2)
        seqs = LSTMClassifier.make_sequences(feats, seq_len=4)
        assert seqs.shape == (7, 4, 2)

    def test_make_sequences_too_short(self):
        from crypto_analysis.ml_models.lstm_model import LSTMClassifier
        seqs = LSTMClassifier.make_sequences(np.zeros((3, 2)), seq_len=5)
        assert seqs.shape == (0, 5, 2)

    @pytest.mark.slow
    def test_fit_predict_smoke(self):
        from crypto_analysis.ml_models.lstm_model import LSTMClassifier
        rng = np.random.default_rng(0)
        X = rng.standard_normal((64, 6, 5)).astype(np.float32)
        y = rng.integers(0, 3, size=64)
        clf = LSTMClassifier(hidden_size=16, num_layers=1, attention_heads=2,
                             batch_size=16, max_epochs=2, patience=5)
        clf.fit(X, y)
        proba = clf.predict_proba(X)
        assert proba.shape == (64, 3)
        assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-5)
        preds = clf.predict(X)
        assert set(np.unique(preds)).issubset({0, 1, 2})
