"""Deribit options-implied features (Группа A4/C2, 16.06.2026).

Поверх source-колонок ``dvol`` / ``skew_25d`` / ``put_call_oi_ratio`` (из
get_deribit_options_df → unified, только BTC/ETH; SOL → NaN → no-op для SOL).

Ключевая фича — **VRP (variance risk premium)** = DVOL (implied, forward) −
realized annualized vol (из close). IV−RV — известный ортогональный предиктор,
не выводимый ни из одной текущей фичи (все они backward-realized).

Фичи: dvol_zscore, dvol_change_24h, vrp, skew_25d_zscore, pc_oi_ratio_zscore.

Инварианты: look-ahead-safe (trailing) + chunk-aware (z-score/diff не пересекают
chunk_id/series). No-op если нет ни одной implied-колонки.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from crypto_analysis.ml_models._chunk_utils import EPS as _EPS
from crypto_analysis.ml_models._chunk_utils import (
    MIN_PERIODS_FRAC_DEFAULT as MIN_PERIODS_FRAC,
)
from crypto_analysis.ml_models._chunk_utils import (
    apply_per_group,
    chunk_zscore,
    group_cols,
)

logger = logging.getLogger(__name__)

ZWINDOW = 168  # 7d для z-score
REALIZED_WINDOW = 720  # 30d realized vol (под 30d DVOL)
ANNUALIZATION = float(np.sqrt(24 * 365))  # hourly → annualized

DERIBIT_FEATURE_COLUMNS = (
    "dvol_zscore",
    "dvol_change_24h",
    "vrp",
    "skew_25d_zscore",
    "pc_oi_ratio_zscore",
)


def add_deribit_options_features(
    df: pd.DataFrame,
    *,
    dvol_col: str = "dvol",
    skew_col: str = "skew_25d",
    pc_col: str = "put_call_oi_ratio",
    close_col: str = "close_price",
    series_col: str = "series",
    chunk_col: str = "chunk_id",
    zwindow: int = ZWINDOW,
    realized_window: int = REALIZED_WINDOW,
) -> pd.DataFrame:
    """Добавляет Deribit implied-vol фичи. No-op если нет ни одной implied-колонки."""
    if df is None or len(df) == 0:
        return df.copy() if df is not None else df
    if not any(c in df.columns for c in (dvol_col, skew_col, pc_col)):
        return df.copy()

    out = df.copy()
    min_periods = max(2, int(zwindow * MIN_PERIODS_FRAC))
    rv_min_periods = max(24, int(realized_window * MIN_PERIODS_FRAC))
    gcols = group_cols(out, series_col, chunk_col)

    def _zscore(series: pd.Series) -> pd.Series:
        return chunk_zscore(out, series, gcols, zwindow, min_periods)

    # ── DVOL ───────────────────────────────────────────────────────────
    if dvol_col in out.columns:
        dvol = out[dvol_col].astype("float64")
        out["dvol_zscore"] = _zscore(dvol)

        chg = pd.Series(np.nan, index=out.index)
        vrp = pd.Series(np.nan, index=out.index)
        has_close = close_col in out.columns

        def _apply_dvol(idx):
            chg.loc[idx] = dvol.loc[idx].diff(24).to_numpy()
            if has_close:
                lp = np.log(out.loc[idx, close_col].clip(lower=_EPS).astype("float64"))
                logret = lp.diff()
                realized = (
                    logret.rolling(realized_window, min_periods=rv_min_periods).std()
                    * ANNUALIZATION
                    * 100.0
                )
                vrp.loc[idx] = (dvol.loc[idx] - realized).to_numpy()

        apply_per_group(out, gcols, _apply_dvol)

        out["dvol_change_24h"] = chg
        if has_close:
            out["vrp"] = vrp

    # ── skew / put-call OI ─────────────────────────────────────────────
    if skew_col in out.columns:
        out["skew_25d_zscore"] = _zscore(out[skew_col].astype("float64"))
    if pc_col in out.columns:
        out["pc_oi_ratio_zscore"] = _zscore(out[pc_col].astype("float64"))

    return out
