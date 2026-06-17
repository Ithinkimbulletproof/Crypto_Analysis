"""Perp basis + cross-venue funding term structure (Группа B2, 16.06.2026).

Поверх source-колонок fp_funding_bybit/binance/okx, fp_mark_price,
fp_predicted_bybit (из get_funding_precise_df → unified). Basis = «один из
чистейших индикаторов настроений фьючерсного рынка», ортогонален самому funding
(уровень премии vs ставка).

Mandatory (есть fp_funding_bybit):
* basis_annualized = funding × 3 × 365 (годовой carry);
* basis_annualized_zscore (chunk-aware 7d);
* funding_dispersion = std funding по биржам (рыночная согласованность).

Optional:
* funding_spread_bin_by = binance − bybit (cross-venue арбитраж);
* funding_predicted_surprise = predicted − actual (funding surprise);
* perp_mark_basis = (close − mark)/mark (моментный перп-базис; шумный — mark на
  8h cutoff).

Инварианты: look-ahead-safe + chunk-aware. No-op если нет fp_* колонок.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

FUNDING_PERIODS_PER_YEAR = 3 * 365  # 3 выплаты/день
ZWINDOW = 168                       # 7d
MIN_PERIODS_FRAC = 1.0 / 3.0
_EPS = 1e-12

PERP_BASIS_MANDATORY_COLUMNS = (
    "basis_annualized", "basis_annualized_zscore", "funding_dispersion",
)
PERP_BASIS_OPTIONAL_COLUMNS = (
    "funding_spread_bin_by", "funding_predicted_surprise", "perp_mark_basis",
)
PERP_BASIS_FEATURE_COLUMNS = (
    PERP_BASIS_MANDATORY_COLUMNS + PERP_BASIS_OPTIONAL_COLUMNS
)


def _group_cols(df: pd.DataFrame, series_col: str, chunk_col: str) -> list[str]:
    cols: list[str] = []
    if series_col in df.columns and df[series_col].nunique(dropna=False) > 1:
        cols.append(series_col)
    if chunk_col in df.columns:
        cols.append(chunk_col)
    return cols


def add_perp_basis_features(
    df: pd.DataFrame,
    *,
    series_col: str = "series",
    chunk_col: str = "chunk_id",
    close_col: str = "close_price",
    zwindow: int = ZWINDOW,
) -> pd.DataFrame:
    """Добавляет perp-basis / funding term structure фичи. No-op если нет fp_*."""
    if df is None or len(df) == 0:
        return df.copy() if df is not None else df
    fp_funding_cols = [c for c in df.columns if c.startswith("fp_funding_")]
    if not fp_funding_cols and "fp_mark_price" not in df.columns:
        return df.copy()

    out = df.copy()
    min_periods = max(2, int(zwindow * MIN_PERIODS_FRAC))
    group_cols = _group_cols(out, series_col, chunk_col)

    def _zscore(value: pd.Series) -> pd.Series:
        res = pd.Series(np.nan, index=out.index)

        def _apply(idx):
            v = value.loc[idx]
            m = v.rolling(zwindow, min_periods=min_periods).mean()
            s = v.rolling(zwindow, min_periods=min_periods).std()
            res.loc[idx] = (v - m) / s.where(s > _EPS, np.nan)
        if group_cols:
            for _, g in out.groupby(group_cols, sort=False, dropna=False):
                _apply(g.index)
        else:
            _apply(out.index)
        return res

    # ── basis (mandatory) ──────────────────────────────────────────────
    if "fp_funding_bybit" in out.columns:
        fb = out["fp_funding_bybit"].astype("float64")
        basis = fb * FUNDING_PERIODS_PER_YEAR
        out["basis_annualized"] = basis
        out["basis_annualized_zscore"] = _zscore(basis)

    # dispersion по всем доступным биржам (row-wise std, skipna)
    if fp_funding_cols:
        fp = out[fp_funding_cols].astype("float64")
        out["funding_dispersion"] = fp.std(axis=1, skipna=True)

    # ── optional ───────────────────────────────────────────────────────
    if "fp_funding_binance" in out.columns and "fp_funding_bybit" in out.columns:
        out["funding_spread_bin_by"] = (
            out["fp_funding_binance"].astype("float64")
            - out["fp_funding_bybit"].astype("float64")
        )
    if "fp_predicted_bybit" in out.columns and "fp_funding_bybit" in out.columns:
        out["funding_predicted_surprise"] = (
            out["fp_predicted_bybit"].astype("float64")
            - out["fp_funding_bybit"].astype("float64")
        )
    if "fp_mark_price" in out.columns and close_col in out.columns:
        mark = out["fp_mark_price"].astype("float64")
        out["perp_mark_basis"] = (
            (out[close_col].astype("float64") - mark)
            / mark.where(mark.abs() > _EPS, np.nan)
        )

    return out
