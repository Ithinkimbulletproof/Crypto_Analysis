"""
Scope (16.06.2026) — LSTM как тюнингуемая sequence-модель в bulk-tuner.

* _expand_proba_to_3: passthrough на полных 3 классах; расширение при пропуске
* get_param_grid("lstm") отдаёт arch/seq гиперпараметры
* _lstm_fold_loss: возвращает inf если фолд короче seq_len (guard)
* _lstm_fold_loss: на крошечных данных (CPU, 1 эпоха) даёт конечный log_loss
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import crypto_analysis.ml_models.hyperparams_tuner as ht
from crypto_analysis.ml_models.hyperparams_tuner import (
    _expand_proba_to_3,
    _lstm_fold_loss,
    get_param_grid,
)


class TestExpandProba:
    def test_full_passthrough(self):
        p = np.array([[0.2, 0.3, 0.5], [0.1, 0.1, 0.8]])
        out = _expand_proba_to_3(p, [0, 1, 2])
        assert np.allclose(out, p)

    def test_missing_class_expanded(self):
        # модель видела только классы [0, 2] → 2 колонки → разворачиваем в 3
        p = np.array([[0.6, 0.4], [0.3, 0.7]])
        out = _expand_proba_to_3(p, [0, 2])
        assert out.shape == (2, 3)
        assert np.allclose(out.sum(axis=1), 1.0)
        assert out[0, 1] < 1e-6  # отсутствующий класс ~0


class TestParamGrid:
    def test_lstm_grid(self):
        g = get_param_grid("lstm")
        for k in ("hidden_size", "num_layers", "dropout", "lr", "attention_heads", "seq_len"):
            assert k in g


def _fold(n, ncols=5, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.standard_normal((n, ncols)), columns=[f"f{i}" for i in range(ncols)])
    y = pd.Series(np.tile([0, 1, 2], n // 3 + 1)[:n])
    return X, y


class TestShortFoldGuard:
    def test_returns_inf_when_too_short(self):
        Xtr, ytr = _fold(20)
        Xva, yva = _fold(10, seed=1)
        params = {
            "seq_len": 48,
            "hidden_size": 32,
            "num_layers": 1,
            "dropout": 0.1,
            "attention_heads": 2,
            "lr": 1e-3,
        }
        loss = _lstm_fold_loss(Xtr, ytr, Xva, yva, params)
        assert loss == float("inf")


class TestLstmFoldSmoke:
    def test_finite_loss_cpu(self, monkeypatch):
        import torch

        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        monkeypatch.setattr(ht, "LSTM_TUNE_EPOCHS", 1)
        Xtr, ytr = _fold(140, seed=2)
        Xva, yva = _fold(80, seed=3)
        params = {
            "seq_len": 24,
            "hidden_size": 32,
            "num_layers": 1,
            "dropout": 0.1,
            "attention_heads": 2,
            "lr": 1e-3,
        }
        loss = _lstm_fold_loss(Xtr, ytr, Xva, yva, params)
        assert np.isfinite(loss) and 0.0 < loss < 10.0
