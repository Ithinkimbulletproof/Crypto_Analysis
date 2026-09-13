"""Deflated Sharpe Ratio (Группа D2, 16.06.2026) — Bailey & López de Prado 2014.

Зачем: bulk-tune (Фаза 3.6) перебирает СОТНИ Optuna-trials. Лучший Sharpe из N
испытаний завышен селекционным смещением (multiple testing). DSR корректирует
Sharpe на (a) число испытаний N + разброс их Sharpe, (b) ненормальность
доходностей (skew/kurtosis) → даёт P(истинный SR > 0) после дефляции.

Публичный API (всё — чистые функции на numpy/scipy, Django не требуется):

* :func:`sharpe_from_returns` — (SR per-bar, n_obs, skew, kurtosis) из ряда
  доходностей; с него начинают обе половины проекта;
* :func:`economic_summary` — тот же разбор плюс profit-factor, в виде dict
  для отчётов и gate-проверок;
* :func:`probabilistic_sharpe_ratio` — PSR, P(истинный SR > benchmark);
* :func:`expected_max_sharpe` — планка «случайного максимума» по N испытаниям;
* :func:`deflated_sharpe_ratio` — PSR с этой планкой в качестве benchmark.

Типовой вызов из gate/bulk_tuner:

    sr, n_obs, skew, kurt = sharpe_from_returns(oos_returns)
    dsr = deflated_sharpe_ratio(sr, trial_sharpes, n_obs, skew=skew, kurtosis=kurt)
    # dsr — вероятность, что edge реален; dsr < ~0.95 → не промоутить champion.

ЕДИНИЦЫ: sr_hat, sr_benchmark и элементы trial_sharpes должны быть в ОДНИХ
единицах (все per-bar либо все годовые). Смешивание молча завышает или
занижает DSR — ошибка не всплывёт ни в одном исключении.

ДВОЙНИК В research/: ``research/scripts/deflated_and_walkforward.py`` считает
DSR своей копией формулы намеренно — research/ не зависит от Django-части
репозитория. Формула там та же (проверено: планка, знаменатель PSR и
константа Эйлера-Маскерони совпадают); при правке формулы править ОБА места.
Отличие только в оценке моментов: research берёт ``scipy.stats.skew/kurtosis``
(нормировка на смещённое σ), здесь моменты считаются по σ с ddof=1.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from scipy.stats import norm

__all__ = [
    "deflated_sharpe_ratio",
    "economic_summary",
    "expected_max_sharpe",
    "probabilistic_sharpe_ratio",
    "sharpe_from_returns",
]


def _finite(values: Iterable[float]) -> np.ndarray:
    """Отбросить None/NaN/±inf и вернуть float-массив.

    Общий вход всех функций модуля: ряды приходят из walk-forward и из
    Optuna-студий, где пропуск фолда — обычное дело, и каждая функция раньше
    отсеивала его своей копией этого же выражения.
    """
    return np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=float)


def sharpe_from_returns(returns: Iterable[float]) -> tuple[float, int, float, float]:
    """(sharpe per-bar, n_obs, skew, kurtosis) из массива доходностей.

    Args:
        returns: доходности на бар/сделку; None и нечисловые значения
            отбрасываются.

    Returns:
        Кортеж ``(sr, n_obs, skew, kurtosis)``. ``sr`` — ``nan`` при выборке
        короче двух точек или нулевом разбросе; ``kurtosis`` — НЕ избыточный
        (нормаль = 3.0), в вырожденном случае возвращаются (0.0, 3.0).
    """
    r = _finite(returns)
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
    skew = float(np.mean(z**3))
    kurt = float(np.mean(z**4))
    return sr, n, skew, kurt


def economic_summary(returns: Iterable[float]) -> dict:
    """Экономические метрики из массива OOS-доходностей (на сделку/бар).

    Returns:
        ``{"sharpe" (per-bar), "n_obs", "profit_factor", "skew", "kurtosis"}``.
        ``profit_factor`` = сумма прибылей / сумма убытков: ``inf`` при
        прибыли без убытков, ``nan`` при пустой выборке.

    DSR здесь НЕ считается — ему нужны trial-Sharpes из Optuna-студии (см.
    :func:`deflated_sharpe_ratio`); gate проверяет уже готовый
    ``wf_metrics['deflated_sharpe']``.
    """
    sr, n_obs, skew, kurt = sharpe_from_returns(returns)
    r = _finite(returns)
    gains = float(r[r > 0].sum()) if r.size else 0.0
    losses = float(-r[r < 0].sum()) if r.size else 0.0
    # Нет убытков: бесконечный PF при наличии прибыли, иначе метрика не определена.
    pf = gains / losses if losses > 0 else (float("inf") if gains > 0 else float("nan"))
    return {
        "sharpe": sr,
        "n_obs": n_obs,
        "profit_factor": pf,
        "skew": skew,
        "kurtosis": kurt,
    }


def probabilistic_sharpe_ratio(
    sr_hat: float,
    n_obs: int,
    sr_benchmark: float = 0.0,
    skew: float = 0.0,
    kurtosis: float = 3.0,
) -> float:
    """PSR = P(истинный SR > sr_benchmark) при наблюдаемом sr_hat за n_obs баров.

    Args:
        sr_hat: наблюдённый Sharpe.
        n_obs: число наблюдений, по которым он посчитан.
        sr_benchmark: планка сравнения В ТЕХ ЖЕ единицах, что ``sr_hat``.
        skew: асимметрия доходностей.
        kurtosis: НЕ избыточный эксцесс (нормаль = 3.0).

    Returns:
        Вероятность в [0, 1]; ``nan`` при ``n_obs < 2`` и при неположительном
        подкоренном выражении (сильная асимметрия) — «значения нет», а не 0.0.
    """
    if n_obs is None or n_obs < 2:
        return float("nan")
    denom = 1.0 - skew * sr_hat + ((kurtosis - 1.0) / 4.0) * sr_hat**2
    if denom <= 0:
        return float("nan")
    z = (sr_hat - sr_benchmark) * np.sqrt(n_obs - 1) / np.sqrt(denom)
    return float(norm.cdf(z))


def expected_max_sharpe(trial_sharpes: Iterable[float]) -> float:
    """Ожидаемый МАКСИМУМ Sharpe из N независимых испытаний при истинном SR=0
    (Bailey & LdP): E[max] = σ_SR · [(1−γ)·Φ⁻¹(1−1/N) + γ·Φ⁻¹(1−1/(N·e))].

    Args:
        trial_sharpes: Sharpe всех испытаний перебора (не только лучшего) в
            тех же единицах, в которых потом передаётся ``sr_hat``.

    Returns:
        Планка «случайного максимума». ``0.0`` при одном испытании
        (``Φ⁻¹(1−1/1) = +inf``) и при нулевом разбросе — оба входа законны,
        но формулу ломают, поэтому дефляция в этих случаях выключается.
    """
    sr = _finite(trial_sharpes)
    n = sr.size
    if n < 2:
        return 0.0
    sigma = float(np.std(sr, ddof=1))
    if sigma <= 1e-12:
        return 0.0
    # Константа Эйлера-Маскерони — из numpy, а не переписанная руками:
    # обрезанная копия даёт расхождение в младших знаках с research-двойником.
    g = np.euler_gamma
    term = (1.0 - g) * norm.ppf(1.0 - 1.0 / n) + g * norm.ppf(1.0 - 1.0 / (n * np.e))
    return sigma * term


def deflated_sharpe_ratio(
    sr_hat: float,
    trial_sharpes: Iterable[float],
    n_obs: int,
    skew: float = 0.0,
    kurtosis: float = 3.0,
) -> float:
    """DSR = PSR с benchmark = ожидаемый максимум Sharpe из N испытаний.

    Args:
        sr_hat: Sharpe лучшего испытания.
        trial_sharpes: Sharpe ВСЕХ испытаний перебора, в тех же единицах.
        n_obs: число наблюдений, по которым посчитан ``sr_hat``.
        skew / kurtosis: моменты доходностей лучшего испытания
            (``kurtosis`` — не избыточный).

    Returns:
        P(истинный SR > deflated benchmark) ∈ [0, 1]; ``nan`` на вырожденной
        выборке. Высокий DSR (≳0.95) = edge переживает поправку на
        multiple-testing; низкий = вероятно удача перебора.
    """
    sr_benchmark = expected_max_sharpe(trial_sharpes)
    return probabilistic_sharpe_ratio(
        sr_hat,
        n_obs,
        sr_benchmark=sr_benchmark,
        skew=skew,
        kurtosis=kurtosis,
    )
