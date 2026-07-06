"""Copula tail-dependence (Фаза 4.4).

Pearson-корреляция СИММЕТРИЧНА и не различает совместный рост vs совместное
падение. У BTC/ETH lower-tail dependence (совместные краши) сильнее upper-tail →
две позиции в lower-tail-зоне НЕЛЬЗЯ обе на full-Kelly (зависимость делает их
не-независимыми именно в крахе, когда это опаснее всего).

λ_L (коэффициент нижней хвостовой зависимости) ∈ [0,1]:
  * `empirical_lower_tail_dependence` — model-free (доля совместных пробоев
    q-квантиля / q); робастен, ничего не предполагает.
  * `clayton_lambda_l` — Clayton copula (только нижний хвост): θ из Kendall-τ,
    λ_L = 2^(−1/θ).
  * `student_t_lambda` — Student-t copula (симметричный хвост) из ρ и ν.
  * `tail_aware_adjustment` — sizing-множитель: снижает размер при высокой λ_L
    с уже открытыми позициями (дополняет Pearson-corr из position_sizing).

Модуль — ЧИСТЫЙ evaluator. Сбор returns, выбор оценщика, врезка в Kelly (4.3) —
слой live/6.0. Активация — ENABLE_TAIL_AWARE_SIZING.
"""
from __future__ import annotations

import logging
import os

import numpy as np

logger = logging.getLogger(__name__)


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


TAIL_Q = _env_float("TAIL_DEP_Q", 0.05)
TAIL_DEP_THRESHOLD = _env_float("TAIL_DEP_THRESHOLD", 0.3)
TAIL_DEP_MAX_PENALTY = _env_float("TAIL_DEP_MAX_PENALTY", 0.5)
_MIN_TAIL_POINTS = 100


def empirical_lower_tail_dependence(x, y, q: float = TAIL_Q) -> float:
    """Model-free λ_L: P(оба ≤ q-квантиля) / q. Независимость → ≈q; совместный
    хвост → →1. nan при нехватке данных."""
    x = np.asarray(x, dtype="float64")
    y = np.asarray(y, dtype="float64")
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < _MIN_TAIL_POINTS or q <= 0:
        return float("nan")
    qx = np.quantile(x, q)
    qy = np.quantile(y, q)
    joint = float(np.mean((x <= qx) & (y <= qy)))
    return float(min(1.0, joint / q))


def clayton_lambda_l(x, y) -> float:
    """λ_L из Clayton-copula: θ = 2τ/(1−τ) (Kendall-τ), λ_L = 2^(−1/θ). τ≤0 → 0."""
    from scipy.stats import kendalltau

    x = np.asarray(x, dtype="float64")
    y = np.asarray(y, dtype="float64")
    mask = np.isfinite(x) & np.isfinite(y)
    if int(mask.sum()) < 3:
        return float("nan")
    tau = kendalltau(x[mask], y[mask]).statistic
    if not np.isfinite(tau) or tau <= 0.0:
        return 0.0
    if tau >= 1.0:
        return 1.0
    theta = 2.0 * tau / (1.0 - tau)
    return float(2.0 ** (-1.0 / theta))


def student_t_lambda(rho: float, nu: float) -> float:
    """Хвостовая зависимость Student-t copula (симметричная λ_L=λ_U) из
    корреляции ρ и степеней свободы ν."""
    from scipy.stats import t

    if nu <= 0 or abs(rho) >= 1.0:
        return 1.0 if abs(rho) >= 1.0 else 0.0
    arg = -np.sqrt((nu + 1.0) * (1.0 - rho) / (1.0 + rho))
    return float(2.0 * t.cdf(arg, df=nu + 1.0))


def tail_aware_adjustment(
    max_lambda_l: float, threshold: float = TAIL_DEP_THRESHOLD,
    max_penalty: float = TAIL_DEP_MAX_PENALTY,
) -> float:
    """Sizing-множитель по макс. λ_L с открытыми позициями: λ_L≤threshold → 1.0;
    λ_L=1 → 1−max_penalty. Дополняет Pearson correlation_adjustment из Kelly."""
    if not np.isfinite(max_lambda_l) or max_lambda_l <= threshold:
        return 1.0
    scaled = (max_lambda_l - threshold) / (1.0 - threshold)
    return float(1.0 - scaled * max_penalty)
