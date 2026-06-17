"""Complexity / long-memory features — Hurst, Higuchi fractal dim, permutation entropy (Фаза 3.5.6).

Зачем (Группа B4/B5, дополнение 16.06.2026): дать сигналы, ортогональные текущему
набору.
  * **Hurst (R/S)** — экспонента долгой памяти. Это НЕ дубль OU (Фаза 3.5.4): OU
    меряет СКОРОСТЬ возврата к среднему (θ/half_life, φ=AR1 коэффициент), Hurst —
    ПЕРСИСТЕНТНОСТЬ/анти-персистентность через self-similarity scaling (другой
    матобъект). H>0.5 = трендовость, H<0.5 = mean-reversion, H≈0.5 = случайное
    блуждание. Для BTC характерно H≈0.32–0.45 (анти-персистентность на 1h).
  * **Higuchi fractal dimension** — «изломанность» траектории лог-цены (FD≈2−H в
    идеале, но оценивается НЕЗАВИСИМО от R/S → не строго коллинеарна Hurst).
  * **Permutation entropy** (Bandt-Pompe) — энтропия порядковых паттернов
    доходностей ∈ [0,1]: 0 = полностью предсказуемо, 1 = шум. НЕ дубль `wav_entropy`
    (та — энтропия ЭНЕРГИИ по частотным полосам, не порядка значений).

Sample entropy НЕ берём: O(W²) на бар → дорого; permutation entropy даёт ту же
диагностику предсказуемости робастно и за O(W).

Инварианты: look-ahead-safe (только trailing-окно `[i-W+1..i]`), chunk-aware
(окно не пересекает границы chunk_id — non-24/7). Зависимости — numpy/pandas.
"""
from __future__ import annotations

import logging
from math import factorial

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

DEFAULT_WINDOW = 128        # достаточно для R/S с под-окнами до 64
PERM_ORDER = 3              # порядок permutation entropy
HIGUCHI_KMAX = 8
_EPS = 1e-12
_PERSIST_HI = 0.55         # H ≥ → персистентный/трендовый режим
_PERSIST_LO = 0.45         # H ≤ → анти-персистентный/mean-reverting

COMPLEXITY_FEATURE_COLUMNS = (
    "hurst_rs",          # Hurst (rescaled range)
    "higuchi_fd",        # фрактальная размерность (Higuchi)
    "perm_entropy",      # permutation entropy ∈ [0,1]
    "hurst_regime",      # +1 персистентный / -1 анти-персистентный / 0 нейтр.
)


def _hurst_rs(returns: np.ndarray) -> float:
    """Hurst через rescaled range (R/S): наклон log(R/S) ~ log(размер окна)."""
    x = returns[np.isfinite(returns)]
    n = x.shape[0]
    if n < 16:
        return np.nan
    sizes = [s for s in (8, 16, 32, 64, 128) if s <= n // 2]
    if len(sizes) < 2:
        return np.nan
    log_rs: list[float] = []
    log_n: list[float] = []
    for s in sizes:
        nchunks = n // s
        rs_vals: list[float] = []
        for k in range(nchunks):
            seg = x[k * s:(k + 1) * s]
            m = seg.mean()
            dev = np.cumsum(seg - m)
            rng = dev.max() - dev.min()
            sd = seg.std()
            if sd > _EPS:
                rs_vals.append(rng / sd)
        if rs_vals:
            log_rs.append(np.log(np.mean(rs_vals)))
            log_n.append(np.log(s))
    if len(log_n) < 2:
        return np.nan
    return float(np.polyfit(log_n, log_rs, 1)[0])


def _higuchi_fd(logprice: np.ndarray, kmax: int = HIGUCHI_KMAX) -> float:
    """Higuchi fractal dimension: наклон log(L(k)) ~ log(1/k)."""
    x = logprice[np.isfinite(logprice)]
    n = x.shape[0]
    if n < kmax + 1:
        return np.nan
    lengths: list[float] = []
    used_k: list[int] = []
    for k in range(1, kmax + 1):
        lk: list[float] = []
        for m in range(k):
            idx = np.arange(m, n, k)
            if idx.shape[0] < 2:
                continue
            diff_sum = np.sum(np.abs(np.diff(x[idx])))
            norm = (n - 1) / (((idx.shape[0] - 1)) * k)
            lk.append(diff_sum * norm)
        if lk:
            lengths.append(np.log(np.mean(lk)))
            used_k.append(k)
    if len(used_k) < 2:
        return np.nan
    ln_inv_k = np.log(1.0 / np.asarray(used_k, dtype="float64"))
    return float(np.polyfit(ln_inv_k, lengths, 1)[0])


def _perm_entropy(returns: np.ndarray, order: int = PERM_ORDER) -> float:
    """Нормализованная permutation entropy (Bandt-Pompe) ∈ [0,1]."""
    x = returns[np.isfinite(returns)]
    n = x.shape[0]
    if n < order + 1:
        return np.nan
    counts: dict[tuple, int] = {}
    for i in range(n - order + 1):
        pattern = tuple(np.argsort(x[i:i + order], kind="stable"))
        counts[pattern] = counts.get(pattern, 0) + 1
    c = np.asarray(list(counts.values()), dtype="float64")
    p = c / c.sum()
    ent = -np.sum(p * np.log(p))
    return float(ent / np.log(factorial(order)))


def _edge_complexity(
    logp: np.ndarray,
    logret: np.ndarray,
    window: int,
) -> np.ndarray:
    """Для каждого бара — [hurst, higuchi, perm_entropy] по trailing-окну. Causal."""
    n = logp.shape[0]
    out = np.full((n, 3), np.nan, dtype="float64")
    if n < window:
        return out
    for i in range(window - 1, n):
        lp = logp[i - window + 1:i + 1]
        lr = logret[i - window + 1:i + 1]
        if not np.any(np.isfinite(lp)):
            continue
        out[i, 0] = _hurst_rs(lr)
        out[i, 1] = _higuchi_fd(lp)
        out[i, 2] = _perm_entropy(lr)
    return out


def add_complexity_features(
    df: pd.DataFrame,
    *,
    price_col: str = "close_price",
    series_col: str = "series",
    chunk_col: str = "chunk_id",
    window: int = DEFAULT_WINDOW,
) -> pd.DataFrame:
    """Добавляет complexity-фичи (Hurst / Higuchi FD / permutation entropy +
    режимный флаг). No-op при отсутствии price_col / достаточной истории."""
    if df is None or len(df) == 0:
        return df.copy() if df is not None else df
    if price_col not in df.columns:
        return df.copy()

    out = df.copy()
    for c in COMPLEXITY_FEATURE_COLUMNS:
        out[c] = np.nan

    logp_full = np.log(out[price_col].clip(lower=_EPS).astype("float64"))

    group_cols: list[str] = []
    if series_col in out.columns and out[series_col].nunique(dropna=False) > 1:
        group_cols.append(series_col)
    if chunk_col in out.columns:
        group_cols.append(chunk_col)

    base_cols = ["hurst_rs", "higuchi_fd", "perm_entropy"]

    def _apply(idx: pd.Index) -> None:
        lp = logp_full.loc[idx].to_numpy()
        # log-returns ВНУТРИ группы (diff не пересекает chunk/series).
        lr = np.concatenate([[np.nan], np.diff(lp)])
        res = _edge_complexity(lp, lr, window)
        for j, col in enumerate(base_cols):
            out.loc[idx, col] = res[:, j]

    if group_cols:
        for _, g in out.groupby(group_cols, sort=False, dropna=False):
            _apply(g.index)
    else:
        _apply(out.index)

    h = out["hurst_rs"]
    out["hurst_regime"] = np.where(
        h >= _PERSIST_HI, 1.0, np.where(h <= _PERSIST_LO, -1.0, 0.0)
    )
    # там, где Hurst не посчитан (warm-up) — режим NaN, а не ложный 0.
    out.loc[h.isna(), "hurst_regime"] = np.nan

    return out
