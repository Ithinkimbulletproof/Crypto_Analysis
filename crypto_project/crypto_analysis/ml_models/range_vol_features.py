"""Range-based volatility estimators (Garman-Klass / Rogers-Satchell / Parkinson) — Фаза 3.5.5.

Зачем (Группа B1, дополнение 16.06.2026): `create_volatility_features` сейчас даёт
только close-to-close `std` + ATR. ATR — это средний true range (УРОВЕНЬ), а не
оценка ДИСПЕРСИИ. Range-оценки используют весь бар O/H/L/C и при тех же данных
дают в ~5-7× более эффективную оценку вариации (Parkinson 1980, Garman-Klass 1980,
Rogers-Satchell 1991).

Состав (per-bar variance → chunk-aware rolling mean → sqrt = vol):
  * Parkinson:        σ²_P  = ln(H/L)² / (4 ln2)                    — только диапазон;
  * Garman-Klass:     σ²_GK = 0.5·ln(H/L)² − (2 ln2 − 1)·ln(C/O)²   — диапазон + тело;
  * Rogers-Satchell:  σ²_RS = ln(H/C)·ln(H/O) + ln(L/C)·ln(L/O)     — drift-independent.

Yang-Zhang НЕ берём: в 24/7 крипте нет overnight gap → его open-jump член почти
ничего не добавляет, а GK/RS строго лучше (см. раздел «Неподходящие» в плане).

Доп. фичи:
  * rv_gk_to_close_ratio — GK-vol / close-to-close std: >1 = много внутрибарной
    активности относительно close-to-close (proxy на intrabar jump/шум);
  * rv_vol_of_vol — rolling std самой Parkinson-вариации (волатильность волатильности).

Инварианты: look-ahead-safe (per-bar оценка из текущего бара + trailing rolling),
chunk-aware (rolling не пересекает границы chunk_id — non-24/7). Зависимости —
только numpy/pandas.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

DEFAULT_WINDOW = 24            # 1 день при 1h-барах
MIN_PERIODS_FRAC = 1.0 / 3.0   # доля окна для первого валидного значения
_LN2 = float(np.log(2.0))
_EPS = 1e-12

RANGE_VOL_FEATURE_COLUMNS = (
    "rv_parkinson",          # rolling vol по Parkinson
    "rv_garman_klass",       # rolling vol по Garman-Klass
    "rv_rogers_satchell",    # rolling vol по Rogers-Satchell (drift-independent)
    "rv_gk_to_close_ratio",  # GK-vol / close-to-close std (intrabar activity)
    "rv_vol_of_vol",         # rolling std Parkinson-вариации (vol-of-vol)
)


def _safe_log_ratio(a: pd.Series, b: pd.Series) -> pd.Series:
    """ln(a/b) с защитой от непозитивных значений."""
    aa = a.clip(lower=_EPS).astype("float64")
    bb = b.clip(lower=_EPS).astype("float64")
    return np.log(aa / bb)


def add_range_vol_features(
    df: pd.DataFrame,
    *,
    open_col: str = "open_price",
    high_col: str = "high_price",
    low_col: str = "low_price",
    close_col: str = "close_price",
    series_col: str = "series",
    chunk_col: str = "chunk_id",
    window: int = DEFAULT_WINDOW,
) -> pd.DataFrame:
    """Добавляет range-based vol фичи. No-op, если нет полного набора O/H/L/C."""
    if df is None or len(df) == 0:
        return df.copy() if df is not None else df
    required = (open_col, high_col, low_col, close_col)
    if not all(c in df.columns for c in required):
        return df.copy()

    out = df.copy()

    o = out[open_col]
    h = out[high_col]
    l = out[low_col]
    c = out[close_col]

    # ── per-bar variance estimators (single-bar → look-ahead-safe сами по себе) ──
    hl = _safe_log_ratio(h, l)            # ln(H/L)
    co = _safe_log_ratio(c, o)            # ln(C/O)
    hc = _safe_log_ratio(h, c)            # ln(H/C)
    ho = _safe_log_ratio(h, o)            # ln(H/O)
    lc = _safe_log_ratio(l, c)            # ln(L/C)
    lo = _safe_log_ratio(l, o)            # ln(L/O)

    var_park = (hl * hl) / (4.0 * _LN2)
    var_gk = 0.5 * (hl * hl) - (2.0 * _LN2 - 1.0) * (co * co)
    var_rs = hc * ho + lc * lo

    min_periods = max(2, int(window * MIN_PERIODS_FRAC))

    park = pd.Series(np.nan, index=out.index)
    gk = pd.Series(np.nan, index=out.index)
    rs = pd.Series(np.nan, index=out.index)
    cc = pd.Series(np.nan, index=out.index)   # close-to-close std
    vov = pd.Series(np.nan, index=out.index)  # vol-of-vol

    group_cols: list[str] = []
    if series_col in out.columns and out[series_col].nunique(dropna=False) > 1:
        group_cols.append(series_col)
    if chunk_col in out.columns:
        group_cols.append(chunk_col)

    def _apply(idx: pd.Index) -> None:
        pv = var_park.loc[idx]
        gv = var_gk.loc[idx]
        rv = var_rs.loc[idx]
        # close-to-close log-returns считаем ВНУТРИ группы, чтобы .diff() не
        # пересекал границу chunk/series (иначе первый бар чанка = leak).
        logret = np.log(c.loc[idx].clip(lower=_EPS).astype("float64")).diff()

        park.loc[idx] = np.sqrt(
            pv.rolling(window, min_periods=min_periods).mean().clip(lower=0.0)
        )
        gk.loc[idx] = np.sqrt(
            gv.rolling(window, min_periods=min_periods).mean().clip(lower=0.0)
        )
        rs.loc[idx] = np.sqrt(
            rv.rolling(window, min_periods=min_periods).mean().clip(lower=0.0)
        )
        cc.loc[idx] = logret.rolling(window, min_periods=min_periods).std()
        vov.loc[idx] = pv.rolling(window, min_periods=min_periods).std()

    if group_cols:
        for _, g in out.groupby(group_cols, sort=False, dropna=False):
            _apply(g.index)
    else:
        _apply(out.index)

    out["rv_parkinson"] = park
    out["rv_garman_klass"] = gk
    out["rv_rogers_satchell"] = rs
    cc_safe = cc.where(cc > _EPS, np.nan)
    out["rv_gk_to_close_ratio"] = gk / cc_safe
    out["rv_vol_of_vol"] = vov

    return out
