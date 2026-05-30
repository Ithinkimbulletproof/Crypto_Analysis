"""Ornstein-Uhlenbeck mean-reversion / half-life features (Фаза 3.5.4).

OU-процесс: dX = θ(μ − X)dt + σ dW — простейший процесс с ПОСТОЯННЫМ
полупериодом возврата к среднему. Дискретный аналог — AR(1):
    x_t = a + φ·x_{t-1} + ε,   φ = e^{−θ·Δt}.
Отсюда:
    θ        = −ln(φ)            — скорость возврата к среднему;
    half_life = ln(2)/θ          — за сколько баров отклонение схлопнется вдвое;
    μ_eq     = a/(1−φ)           — равновесный уровень (долгосрочное среднее);
    z-score  = (x − μ_eq)/σ_eq   — теоретически обоснованный MR-вход
                                    (альтернатива Bollinger).

Чего НЕТ у RSI/BB: они фиксируют ФАКТ отклонения, но не скорость возврата.
half_life говорит, стоит ли вообще ждать reversion (2–48h торгуемо, >168h —
нет смысла), а φ≥1 (взрыв) = трендовый/импульсный режим → флаг переключения.

Реализация: rolling AR(1) через rolling-суммы (closed-form OLS, без statsmodels
на каждом баре) — дёшево и векторно. Chunk-aware: регрессия не пересекает
границы chunk_id (после простоя ПК окно стартует заново).

Зависимости — только numpy/pandas.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

DEFAULT_WINDOW = 72          # 3 дня при 1h-барах
MIN_PERIODS_FRAC = 0.5       # доля окна для первого валидного значения
HALF_LIFE_CAP = 1000.0       # потолок (бары); выше = практически не reverting
PHI_TREND_THRESHOLD = 0.98   # φ ≥ → почти random-walk / трендовый режим

OU_FEATURE_COLUMNS = (
    "ou_phi",                 # AR(1) коэффициент
    "ou_theta",               # скорость возврата (−ln φ)
    "ou_half_life",           # ln(2)/θ, капнут
    "ou_zscore",              # (x − μ_eq)/σ_eq — MR-вход
    "ou_equilibrium_dev",     # x − μ_eq (лог-цена)
    "ou_is_mean_reverting",   # флаг 0<φ<threshold
    "ou_is_trending",         # флаг φ≥threshold (взрыв/тренд)
)


def _rolling_ar1(
    x: pd.Series,
    window: int,
    min_periods: int,
) -> pd.DataFrame:
    """Closed-form rolling OLS для x_t ~ a + φ·x_{t-1}. Возвращает DataFrame
    с колонками phi, mu_eq, sigma_eq (индекс = индекс x)."""
    xl = x.shift(1)
    pair_ok = x.notna() & xl.notna()
    y = x.where(pair_ok)
    lag = xl.where(pair_ok)

    n = pair_ok.rolling(window, min_periods=min_periods).sum()
    sx = lag.rolling(window, min_periods=min_periods).sum()
    sy = y.rolling(window, min_periods=min_periods).sum()
    sxx = (lag * lag).rolling(window, min_periods=min_periods).sum()
    sxy = (lag * y).rolling(window, min_periods=min_periods).sum()

    denom = n * sxx - sx * sx
    denom = denom.where(denom.abs() > 1e-12, np.nan)
    phi = (n * sxy - sx * sy) / denom
    a = (sy - phi * sx) / n

    one_minus_phi = (1.0 - phi).where((1.0 - phi).abs() > 1e-6, np.nan)
    mu_eq = a / one_minus_phi
    sigma_eq = y.rolling(window, min_periods=min_periods).std()

    return pd.DataFrame(
        {"phi": phi, "mu_eq": mu_eq, "sigma_eq": sigma_eq}, index=x.index,
    )


def add_ou_features(
    df: pd.DataFrame,
    *,
    price_col: str = "close_price",
    series_col: str = "series",
    chunk_col: str = "chunk_id",
    window: int = DEFAULT_WINDOW,
    phi_trend_threshold: float = PHI_TREND_THRESHOLD,
    half_life_cap: float = HALF_LIFE_CAP,
) -> pd.DataFrame:
    """Добавляет OU mean-reversion / half-life фичи. No-op при отсутствии
    price_col."""
    if df is None or len(df) == 0:
        return df.copy() if df is not None else df
    if price_col not in df.columns:
        return df.copy()

    out = df.copy()
    logp = np.log(out[price_col].clip(lower=1e-12).astype("float64"))
    min_periods = max(10, int(window * MIN_PERIODS_FRAC))

    group_cols: list[str] = []
    if series_col in out.columns and out[series_col].nunique(dropna=False) > 1:
        group_cols.append(series_col)
    if chunk_col in out.columns:
        group_cols.append(chunk_col)

    phi = pd.Series(np.nan, index=out.index)
    mu_eq = pd.Series(np.nan, index=out.index)
    sigma_eq = pd.Series(np.nan, index=out.index)

    def _apply(idx: pd.Index) -> None:
        res = _rolling_ar1(logp.loc[idx], window, min_periods)
        phi.loc[idx] = res["phi"].to_numpy()
        mu_eq.loc[idx] = res["mu_eq"].to_numpy()
        sigma_eq.loc[idx] = res["sigma_eq"].to_numpy()

    if group_cols:
        for _, g in out.groupby(group_cols, sort=False, dropna=False):
            _apply(g.index)
    else:
        _apply(out.index)

    out["ou_phi"] = phi

    # θ определена только для 0 < φ < 1 (валидный возврат к среднему).
    phi_valid = phi.where((phi > 0) & (phi < 1.0))
    theta = -np.log(phi_valid)
    out["ou_theta"] = theta
    half_life = np.log(2.0) / theta
    out["ou_half_life"] = half_life.clip(upper=half_life_cap)

    sigma_safe = sigma_eq.where(sigma_eq > 1e-12, np.nan)
    out["ou_equilibrium_dev"] = logp - mu_eq
    out["ou_zscore"] = (logp - mu_eq) / sigma_safe

    out["ou_is_mean_reverting"] = (
        (phi > 0) & (phi < phi_trend_threshold)
    ).astype(float)
    out["ou_is_trending"] = (phi >= phi_trend_threshold).astype(float)

    return out
