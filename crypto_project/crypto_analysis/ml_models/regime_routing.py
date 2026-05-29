"""Regime routing (Фаза 3.4, Block E).

HMM используется как **router**, а не gate: вместо блокировки торговли в части
состояний мы маршрутизируем инференс к регим-специфичной модели (trending_up /
trending_down / ranging / volatile), каждая из которых обучена на барах своего
режима. При высокой неопределённости режима (энтропия state-вероятностей выше
порога) — fallback на baseline-ансамбль.

Сам RegimeRouter — чистая логика маршрутизации + entropy-fallback. Обучение
4× регим-специфичных стэков выполняется в bulk-tune (Фаза 3.6); сюда модели
подаются уже готовыми (объекты с predict/predict_proba).
"""
from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)


def normalized_entropy(probs) -> float:
    """Нормированная энтропия Шеннона ∈ [0, 1] (0 — уверенно, 1 — равномерно)."""
    p = np.asarray(probs, dtype=float).ravel()
    p = p[p > 0]
    if p.size <= 1:
        return 0.0
    p = p / p.sum()
    ent = -np.sum(p * np.log(p))
    return float(ent / np.log(len(p)))


class RegimeRouter:
    def __init__(
        self,
        models: dict,
        baseline,
        entropy_threshold: float = 0.5,
        state_to_key=None,
    ):
        """
        models: dict regime_key -> модель (predict/predict_proba).
        baseline: fallback-модель (uncertain regime / неизвестный ключ).
        state_to_key: опциональный маппинг сырого HMM-state → regime_key.
        """
        self.models = dict(models or {})
        self.baseline = baseline
        self.entropy_threshold = float(entropy_threshold)
        self.state_to_key = dict(state_to_key) if state_to_key else None

    def _resolve_key(self, state):
        if self.state_to_key is not None:
            return self.state_to_key.get(state, None)
        return state

    def select(self, state, state_proba=None) -> tuple:
        """→ (regime_key, model, used_fallback: bool)."""
        if state_proba is not None:
            ent = normalized_entropy(state_proba)
            if ent > self.entropy_threshold:
                logger.debug("Regime uncertain (entropy %.3f > %.2f) → baseline",
                             ent, self.entropy_threshold)
                return ("baseline", self.baseline, True)

        key = self._resolve_key(state)
        model = self.models.get(key)
        if model is None:
            return ("baseline", self.baseline, True)
        return (key, model, False)

    def route_proba(self, features, state, state_proba=None) -> np.ndarray:
        _, model, _ = self.select(state, state_proba)
        return model.predict_proba(features)

    def route(self, features, state, state_proba=None) -> np.ndarray:
        _, model, _ = self.select(state, state_proba)
        return model.predict(features)
