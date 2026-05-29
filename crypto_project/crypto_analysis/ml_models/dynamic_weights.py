"""Dynamic ensemble weighting by recent performance (Фаза 3.4, Block D).

Веса base-моделей пересчитываются по их свежей OOF-производительности (например,
accuracy/F1 за последние ~30 дней): лучшая модель получает ~max_weight, худшая —
~min_weight. Это не даёт «протухшим» моделям тянуть ансамбль вниз. Обновляется
на каждом retrain-цикле.

Чистый numpy. Применение `apply()` — взвешенное усреднение вероятностей base-моделей.
"""
from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)


class DynamicEnsembleWeights:
    def __init__(self, min_weight: float = 0.15, max_weight: float = 0.40):
        if not (0.0 < min_weight < max_weight):
            raise ValueError("Требуется 0 < min_weight < max_weight")
        self.min_weight = float(min_weight)
        self.max_weight = float(max_weight)
        self.weights: dict[str, float] = {}

    def update(self, performance: dict[str, float]) -> dict[str, float]:
        """performance: model_name -> recent score (выше = лучше). → нормированные веса."""
        if not performance:
            raise ValueError("performance пуст")

        names = list(performance.keys())
        scores = np.array([float(performance[n]) for n in names], dtype=float)

        if len(names) == 1:
            self.weights = {names[0]: 1.0}
            return dict(self.weights)

        smin, smax = scores.min(), scores.max()
        if smax - smin < 1e-12:
            raw = np.full(len(names), (self.min_weight + self.max_weight) / 2.0)
        else:
            # лучший → max_weight, худший → min_weight, линейно между
            raw = self.min_weight + (self.max_weight - self.min_weight) * (
                (scores - smin) / (smax - smin)
            )

        raw = raw / raw.sum()  # renormalise → sum = 1
        self.weights = {n: float(w) for n, w in zip(names, raw)}
        logger.info("Dynamic ensemble weights: %s", self.weights)
        return dict(self.weights)

    def apply(self, base_predictions: dict[str, np.ndarray]) -> np.ndarray:
        """Взвешенное усреднение вероятностей. Использует текущие веса.

        Модели без веса (нет в self.weights) получают равную долю остатка;
        если веса ещё не считались — равные веса.
        """
        if not base_predictions:
            raise ValueError("base_predictions пуст")
        names = list(base_predictions.keys())
        arrs = [np.asarray(base_predictions[n], dtype=float) for n in names]
        shapes = {a.shape for a in arrs}
        if len(shapes) != 1:
            raise ValueError(f"Несовпадающие формы предсказаний: {shapes}")

        if self.weights:
            w = np.array([self.weights.get(n, 0.0) for n in names], dtype=float)
            if w.sum() <= 0:
                w = np.ones(len(names))
        else:
            w = np.ones(len(names))
        w = w / w.sum()

        stacked = np.stack(arrs, axis=0)  # (n_models, n, k)
        weighted = (stacked * w.reshape(-1, 1, 1)).sum(axis=0)
        return weighted
