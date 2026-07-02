"""Deflated Sharpe Ratio (Группа D2, 16.06.2026) — Bailey & López de Prado 2014.

Зачем: bulk-tune (Фаза 3.6) перебирает СОТНИ Optuna-trials. Лучший Sharpe из N
испытаний завышен селекционным смещением (multiple testing). DSR корректирует
Sharpe на (a) число испытаний N + разброс их Sharpe, (b) ненормальность
доходностей (skew/kurtosis) → даёт P(истинный SR > 0) после дефляции.

Использование в gate/bulk_tuner:
    dsr = deflated_sharpe_ratio(best_sr, trial_sharpes, n_obs, skew, kurt)
    # dsr — вероятность, что edge реален; dsr < ~0.95 → не промоутить champion.

Чистые функции (scipy.stats.norm) — тестируются без обучения.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

_EULER_MASCHERONI = 0.5772156649015329


def probabilistic_sharpe_ratio(
    sr_hat: float,
    n_obs: int,
    sr_benchmark: float = 0.0,
    skew: float = 0.0,
    kurtosis: float = 3.0,
) -> float:
    """PSR = P(истинный SR > sr_benchmark) при наблюдаемом sr_hat за n_obs баров.

    sr_hat / sr_benchmark — в тех же единицах (per-bar или annualized — лишь бы
    согласованно). kurtosis — НЕ избыточный (нормаль = 3.0).
    """
    if n_obs is None or n_obs < 2:
        return float("nan")
    denom = 1.0 - skew * sr_hat + ((kurtosis - 1.0) / 4.0) * sr_hat ** 2
    if denom <= 0:
        return float("nan")
    z = (sr_hat - sr_benchmark) * np.sqrt(n_obs - 1) / np.sqrt(denom)
    return float(norm.cdf(z))


def expected_max_sharpe(trial_sharpes) -> float:
    """Ожидаемый МАКСИМУМ Sharpe из N независимых испытаний при истинном SR=0
    (Bailey & LdP): E[max] = σ_SR · [(1−γ)·Φ⁻¹(1−1/N) + γ·Φ⁻¹(1−1/(N·e))].

    σ_SR — стандартное отклонение Sharpe по испытаниям, N — их число.
    """
    sr = np.asarray([s for s in trial_sharpes if s is not None and np.isfinite(s)],
                    dtype=float)
    n = sr.size
    if n < 2:
        return 0.0
    sigma = float(np.std(sr, ddof=1))
    if sigma <= 1e-12:
        return 0.0
    g = _EULER_MASCHERONI
    term = (
        (1.0 - g) * norm.ppf(1.0 - 1.0 / n)
        + g * norm.ppf(1.0 - 1.0 / (n * np.e))
    )
    return sigma * term


def deflated_sharpe_ratio(
    sr_hat: float,
    trial_sharpes,
    n_obs: int,
    skew: float = 0.0,
    kurtosis: float = 3.0,
) -> float:
    """DSR = PSR с benchmark = ожидаемый максимум Sharpe из N испытаний.

    Возвращает P(истинный SR > deflated benchmark) ∈ [0, 1]. Высокий DSR
    (≳0.95) = edge переживает поправку на multiple-testing; низкий = вероятно
    удача перебора.
    """
    sr_benchmark = expected_max_sharpe(trial_sharpes)
    return probabilistic_sharpe_ratio(
        sr_hat, n_obs, sr_benchmark=sr_benchmark, skew=skew, kurtosis=kurtosis,
    )


def economic_summary(returns) -> dict:
    """Экономические метрики из массива OOS-доходностей (на сделку/бар).

    Возвращает {sharpe (per-bar), n_obs, profit_factor, skew, kurtosis}. DSR
    здесь НЕ считается — ему нужны trial-Sharpes из Optuna-студии (см.
    deflated_sharpe_ratio); gate проверяет уже готовый wf_metrics['deflated_sharpe'].
    """
    sr, n_obs, skew, kurt = sharpe_from_returns(returns)
    r = np.asarray([x for x in returns if x is not None and np.isfinite(x)],
                   dtype=float)
    gains = float(r[r > 0].sum()) if r.size else 0.0
    losses = float(-r[r < 0].sum()) if r.size else 0.0
    if losses > 0:
        pf = gains / losses
    else:
        pf = float("inf") if gains > 0 else float("nan")
    return {
        "sharpe": sr,
        "n_obs": n_obs,
        "profit_factor": pf,
        "skew": skew,
        "kurtosis": kurt,
    }


def sharpe_from_returns(returns) -> tuple[float, int, float, float]:
    """(sharpe per-bar, n_obs, skew, kurtosis) из массива доходностей."""
    r = np.asarray([x for x in returns if x is not None and np.isfinite(x)],
                   dtype=float)
    n = r.size
    if n < 2:
        return float("nan"), n, 0.0, 3.0
    mu = float(np.mean(r))
    sd = float(np.std(r, ddof=1))
    if sd <= 0:
        return float("nan"), n, 0.0, 3.0
    sr = mu / sd
    # skew / kurtosis (не избыточный)
    z = (r - mu) / sd
    skew = float(np.mean(z ** 3))
    kurt = float(np.mean(z ** 4))
    return sr, n, skew, kurt
