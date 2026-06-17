"""Bitcoin miner / network features (Группа C1, 16.06.2026).

Поверх GLOBAL source-колонок miner_* (из get_miner_df → unified, BTC-макро,
раздаётся всем парам). Майнерская экономика опережает форс-продажи.

Mandatory (бэкфиллятся — hashrate/difficulty):
* hash_ribbon_ratio = MA30d / MA60d hashrate; miner_capitulation = (MA30<MA60)
  → Hash Ribbons, классический индикатор циклических днов.
* miner_difficulty_change = pct_change(14d) difficulty.

Optional (mempool/fees live-only):
* mempool_congestion = z-score fee_fastest (7d); miner_fee_pressure = z-score
  mempool_vbytes (7d) — стресс/комиссионное давление.

Инварианты: look-ahead-safe (trailing MA) + chunk-aware. No-op если нет miner_*.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

MA_SHORT = 720      # 30d
MA_LONG = 1440      # 60d
DIFF_LAG = 336      # 14d
ZWINDOW = 168       # 7d
MIN_PERIODS_FRAC = 1.0 / 3.0
_EPS = 1e-9

MINER_MANDATORY_COLUMNS = (
    "hash_ribbon_ratio", "miner_capitulation", "miner_difficulty_change",
)
MINER_OPTIONAL_COLUMNS = ("mempool_congestion", "miner_fee_pressure")
MINER_FEATURE_COLUMNS = MINER_MANDATORY_COLUMNS + MINER_OPTIONAL_COLUMNS


def _group_cols(df: pd.DataFrame, series_col: str, chunk_col: str) -> list[str]:
    cols: list[str] = []
    if series_col in df.columns and df[series_col].nunique(dropna=False) > 1:
        cols.append(series_col)
    if chunk_col in df.columns:
        cols.append(chunk_col)
    return cols


def add_miner_features(
    df: pd.DataFrame,
    *,
    series_col: str = "series",
    chunk_col: str = "chunk_id",
    ma_short: int = MA_SHORT,
    ma_long: int = MA_LONG,
    diff_lag: int = DIFF_LAG,
    zwindow: int = ZWINDOW,
) -> pd.DataFrame:
    """Добавляет miner/network фичи. No-op если нет miner_* колонок."""
    if df is None or len(df) == 0:
        return df.copy() if df is not None else df
    if not any(c.startswith("miner_") for c in df.columns):
        return df.copy()

    out = df.copy()
    group_cols = _group_cols(out, series_col, chunk_col)

    def _roll(value: pd.Series, window: int, how: str) -> pd.Series:
        mp = max(2, int(window * MIN_PERIODS_FRAC))
        res = pd.Series(np.nan, index=out.index)

        def _apply(idx):
            r = value.loc[idx].rolling(window, min_periods=mp)
            res.loc[idx] = getattr(r, how)().to_numpy()
        if group_cols:
            for _, g in out.groupby(group_cols, sort=False, dropna=False):
                _apply(g.index)
        else:
            _apply(out.index)
        return res

    def _zscore(value: pd.Series, window: int) -> pd.Series:
        m = _roll(value, window, "mean")
        s = _roll(value, window, "std")
        return (value - m) / s.where(s > _EPS, np.nan)

    def _pct_change(value: pd.Series, lag: int) -> pd.Series:
        res = pd.Series(np.nan, index=out.index)

        def _apply(idx):
            res.loc[idx] = value.loc[idx].pct_change(lag).to_numpy()
        if group_cols:
            for _, g in out.groupby(group_cols, sort=False, dropna=False):
                _apply(g.index)
        else:
            _apply(out.index)
        return res

    # ── Hash Ribbons (mandatory) ───────────────────────────────────────
    if "miner_hashrate" in out.columns:
        hr = out["miner_hashrate"].astype("float64")
        ma_s = _roll(hr, ma_short, "mean")
        ma_l = _roll(hr, ma_long, "mean")
        out["hash_ribbon_ratio"] = ma_s / ma_l.where(ma_l > _EPS, np.nan)
        out["miner_capitulation"] = (
            (ma_s < ma_l) & ma_s.notna() & ma_l.notna()
        ).astype(float)

    if "miner_difficulty" in out.columns:
        out["miner_difficulty_change"] = _pct_change(
            out["miner_difficulty"].astype("float64"), diff_lag)

    # ── mempool / fees (optional, live-only) ───────────────────────────
    if "miner_fee_fastest" in out.columns:
        out["mempool_congestion"] = _zscore(
            out["miner_fee_fastest"].astype("float64"), zwindow)
    if "miner_mempool_vbytes" in out.columns:
        out["miner_fee_pressure"] = _zscore(
            out["miner_mempool_vbytes"].astype("float64"), zwindow)

    return out
