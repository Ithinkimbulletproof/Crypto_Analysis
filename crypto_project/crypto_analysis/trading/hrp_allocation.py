"""Hierarchical Risk Parity allocation (Фаза 4.4).

HRP (López de Prado): распределение веса по коррелированным парам БЕЗ инверсии
ковариации (устойчивее Markowitz на нестабильных крипто-корреляциях). Шаги:
corr → distance d=√((1−corr)/2) → иерархическая кластеризация → quasi-diag
(порядок листьев дендрограммы) → recursive bisection (inverse-variance между
кластерами сверху вниз). Веса ≥0, сумма = 1.

Модуль — ЧИСТЫЙ evaluator (returns-матрица → веса). Источник returns (истории
пар), пересчёт по расписанию/дрейфу, врезка в sizing поверх Kelly (Фаза 4.3),
correlation-regime/BTC-hedge/copula/CVaR-CDaR и координация с portfolio_budget —
отдельные инкременты 4.4 / слой live-6.0. Активация — ENABLE_HRP_ALLOCATION.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def correlation_distance(corr: pd.DataFrame) -> pd.DataFrame:
    """d = √((1−corr)/2) — метрика расстояния для кластеризации."""
    return (((1.0 - corr) / 2.0).clip(lower=0.0)) ** 0.5


def _cluster_variance(cov: pd.DataFrame, items: list) -> float:
    """Дисперсия inverse-variance-портфеля кластера (вклад в bisection)."""
    sub = cov.loc[items, items].values
    diag = np.diag(sub).astype(float).copy()
    diag[diag <= 0] = 1e-12
    ivp = 1.0 / diag
    ivp /= ivp.sum()
    return float(ivp @ sub @ ivp)


def _recursive_bisection(cov: pd.DataFrame, sorted_items: list) -> pd.Series:
    """Recursive bisection HRP: сверху вниз делим порядок пополам, вес между
    половинами — inverse-variance."""
    weights = pd.Series(1.0, index=sorted_items, dtype=float)
    clusters = [list(sorted_items)]
    while clusters:
        next_clusters = []
        for cluster in clusters:
            if len(cluster) <= 1:
                continue
            half = len(cluster) // 2
            left, right = cluster[:half], cluster[half:]
            var_left = _cluster_variance(cov, left)
            var_right = _cluster_variance(cov, right)
            total = var_left + var_right
            alpha = 1.0 - var_left / total if total > 0 else 0.5
            for item in left:
                weights[item] *= alpha
            for item in right:
                weights[item] *= 1.0 - alpha
            next_clusters.append(left)
            next_clusters.append(right)
        clusters = next_clusters
    return weights


def hrp_weights(returns) -> dict:
    """HRP-веса по матрице доходностей (строки — время, столбцы — активы).
    Возвращает {актив: вес}, веса ≥0, сумма = 1. 1 актив → {актив: 1.0}."""
    returns = pd.DataFrame(returns).dropna(axis=1, how="all")
    assets = list(returns.columns)
    if not assets:
        return {}
    if len(assets) == 1:
        return {assets[0]: 1.0}

    import scipy.cluster.hierarchy as sch
    from scipy.spatial.distance import squareform

    cov = returns.cov()
    corr = returns.corr().fillna(0.0)
    dist = correlation_distance(corr)
    link = sch.linkage(squareform(dist.values, checks=False), method="single")
    order = sch.leaves_list(link)
    sorted_assets = [assets[i] for i in order]

    weights = _recursive_bisection(cov, sorted_assets)
    total = float(weights.sum())
    if total <= 0:
        equal = 1.0 / len(assets)
        return dict.fromkeys(assets, equal)
    return {a: float(weights[a] / total) for a in assets}
