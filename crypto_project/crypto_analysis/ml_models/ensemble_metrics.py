"""Ensemble diversity metrics (Фаза 3.4, Block B).

Структурное разнообразие base-моделей важнее dataset-разнообразия: гетерогенный
ансамбль (tree + linear + sequential) даёт меньшую корреляцию ошибок и выше
directional accuracy. Этот модуль мониторит, насколько base-модели реально
расходятся в предсказаниях.

`EnsembleDiversityMonitor` принимает dict `model_name -> proba[n_samples, n_classes]`.
Чистый numpy/pandas, без обращения к БД.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _stack(base_predictions: dict) -> tuple[list, np.ndarray]:
    """dict name->proba(n,k) → (names, array(n_models, n, k)). Валидирует формы."""
    if not base_predictions:
        raise ValueError("base_predictions пуст")
    names = list(base_predictions.keys())
    arrs = [np.asarray(base_predictions[n], dtype=float) for n in names]
    shapes = {a.shape for a in arrs}
    if len(shapes) != 1:
        raise ValueError(f"Несовпадающие формы предсказаний: {shapes}")
    if arrs[0].ndim != 2:
        raise ValueError("Каждое предсказание должно быть 2D (n_samples, n_classes)")
    return names, np.stack(arrs, axis=0)


class EnsembleDiversityMonitor:
    def __init__(
        self,
        high_corr_pair: float = 0.90,
        avg_corr_alert: float = 0.85,
        min_disagreement: float = 0.20,
    ):
        self.high_corr_pair = high_corr_pair
        self.avg_corr_alert = avg_corr_alert
        self.min_disagreement = min_disagreement

    def compute_prediction_correlation(self, base_predictions: dict) -> pd.DataFrame:
        """Корреляция предсказаний между моделями (по flatten-вектору вероятностей).

        Возвращает квадратный DataFrame (models × models). Логирует warning для
        пар > high_corr_pair.
        """
        names, stack = _stack(base_predictions)
        n_models = len(names)
        flat = stack.reshape(n_models, -1)  # (n_models, n_samples*n_classes)

        corr = np.eye(n_models)
        for i in range(n_models):
            for j in range(i + 1, n_models):
                a, b = flat[i], flat[j]
                if np.std(a) < 1e-12 or np.std(b) < 1e-12:
                    c = 0.0
                else:
                    c = float(np.corrcoef(a, b)[0, 1])
                corr[i, j] = corr[j, i] = c
                if abs(c) > self.high_corr_pair:
                    logger.warning(
                        "Высокая корреляция предсказаний %s↔%s: %.3f (> %.2f)",
                        names[i], names[j], c, self.high_corr_pair,
                    )
        return pd.DataFrame(corr, index=names, columns=names)

    def average_pairwise_correlation(self, base_predictions: dict) -> float:
        names, _ = _stack(base_predictions)
        if len(names) < 2:
            return 0.0
        corr = self.compute_prediction_correlation(base_predictions).values
        iu = np.triu_indices_from(corr, k=1)
        return float(np.mean(corr[iu]))

    def compute_disagreement_rate(self, base_predictions: dict) -> float:
        """Доля сэмплов, где модели НЕ согласны по argmax-классу."""
        _, stack = _stack(base_predictions)
        preds = np.argmax(stack, axis=2)  # (n_models, n_samples)
        if preds.shape[0] < 2:
            return 0.0
        first = preds[0]
        agree = np.all(preds == first, axis=0)  # (n_samples,)
        return float(np.mean(~agree))

    def compute_kappa_diversity(self, base_predictions: dict) -> float:
        """Fleiss' kappa по argmax-классам (raters=модели, items=сэмплы).

        kappa→1: модели согласны (низкое разнообразие); kappa→0/отрицат.: разнообразны.
        """
        _, stack = _stack(base_predictions)
        n_models, n_samples, n_classes = stack.shape
        if n_models < 2 or n_samples == 0:
            return 1.0

        preds = np.argmax(stack, axis=2)  # (n_models, n_samples)
        # count matrix: items × categories
        counts = np.zeros((n_samples, n_classes), dtype=float)
        for m in range(n_models):
            counts[np.arange(n_samples), preds[m]] += 1.0

        n_raters = n_models
        p_j = counts.sum(axis=0) / (n_samples * n_raters)  # доля по категориям
        P_i = (np.sum(counts ** 2, axis=1) - n_raters) / (n_raters * (n_raters - 1))
        P_bar = float(np.mean(P_i))
        P_e = float(np.sum(p_j ** 2))
        denom = 1.0 - P_e
        if abs(denom) < 1e-12:
            return 1.0
        return float((P_bar - P_e) / denom)

    def summary(self, base_predictions: dict) -> dict:
        avg_corr = self.average_pairwise_correlation(base_predictions)
        disagreement = self.compute_disagreement_rate(base_predictions)
        kappa = self.compute_kappa_diversity(base_predictions)
        healthy = (avg_corr < self.avg_corr_alert) and (disagreement >= self.min_disagreement)
        return {
            "avg_correlation": avg_corr,
            "disagreement_rate": disagreement,
            "fleiss_kappa": kappa,
            "n_models": len(base_predictions),
            "healthy": bool(healthy),
        }
