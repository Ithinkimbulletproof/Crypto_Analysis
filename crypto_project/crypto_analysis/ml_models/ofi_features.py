"""Order Flow Imbalance (OFI) features — Группа A1 (Cont–Kukanov), 16.06.2026.

OFI = ПОТОК (изменение книги между снимками), ортогонален статичному
ob_pressure_score / ob_imbalance_* (УРОВЕНЬ дисбаланса в моменте). Один из
сильнейших краткосрочных предикторов цены по микроструктуре.

Два уровня (L2-дельты не бэкфиллятся → копятся с правки коллектора):
* **Depth-OFI** — из ob_total_bid_depth / ob_total_ask_depth (УЖЕ собираются):
  ΔBidDepth − ΔAskDepth между часовыми снимками («integrated OFI» уровня
  глубины). Доступен сразу.
* **Best-level Cont OFI** — из ob_best_bid_price/size, ob_best_ask_price/size
  (новые поля): классическая формула Cont–Kukanov. Появится после накопления.

Инварианты: look-ahead-safe (diff/shift только назад) + chunk-aware (поток не
пересекает chunk_id/series). No-op если нет ни depth-, ни best-колонок.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

ZWINDOW = 24
MA_WINDOW = 6
MIN_PERIODS_FRAC = 1.0 / 3.0
_EPS = 1e-9

OFI_DEPTH_COLUMNS = (
    "ofi_depth", "ofi_depth_norm", "ofi_depth_zscore",
    "ofi_depth_ma_6h", "ofi_sign_persistence",
)
OFI_BEST_COLUMNS = ("ofi_best", "ofi_best_zscore")
OFI_FEATURE_COLUMNS = OFI_DEPTH_COLUMNS + OFI_BEST_COLUMNS


def _group_cols(df: pd.DataFrame, series_col: str, chunk_col: str) -> list[str]:
    cols: list[str] = []
    if series_col in df.columns and df[series_col].nunique(dropna=False) > 1:
        cols.append(series_col)
    if chunk_col in df.columns:
        cols.append(chunk_col)
    return cols


def add_ofi_features(
    df: pd.DataFrame,
    *,
    series_col: str = "series",
    chunk_col: str = "chunk_id",
    zwindow: int = ZWINDOW,
) -> pd.DataFrame:
    """Добавляет OFI фичи (depth-уровень всегда, best-уровень если есть поля)."""
    if df is None or len(df) == 0:
        return df.copy() if df is not None else df

    has_depth = "ob_total_bid_depth" in df.columns and "ob_total_ask_depth" in df.columns
    has_best = all(c in df.columns for c in (
        "ob_best_bid_price", "ob_best_bid_size",
        "ob_best_ask_price", "ob_best_ask_size",
    ))
    if not has_depth and not has_best:
        return df.copy()

    out = df.copy()
    min_periods = max(2, int(zwindow * MIN_PERIODS_FRAC))
    group_cols = _group_cols(out, series_col, chunk_col)

    def _zscore_into(value: pd.Series, target: pd.Series) -> None:
        def _apply(idx):
            v = value.loc[idx]
            m = v.rolling(zwindow, min_periods=min_periods).mean()
            s = v.rolling(zwindow, min_periods=min_periods).std()
            target.loc[idx] = (v - m) / s.where(s > _EPS, np.nan)
        if group_cols:
            for _, g in out.groupby(group_cols, sort=False, dropna=False):
                _apply(g.index)
        else:
            _apply(out.index)

    # ── Depth-OFI ──────────────────────────────────────────────────────
    if has_depth:
        bid = out["ob_total_bid_depth"].astype("float64")
        ask = out["ob_total_ask_depth"].astype("float64")
        ofi = pd.Series(np.nan, index=out.index)
        ma = pd.Series(np.nan, index=out.index)
        streak = pd.Series(np.nan, index=out.index)

        def _apply_depth(idx):
            d = bid.loc[idx].diff() - ask.loc[idx].diff()
            ofi.loc[idx] = d.to_numpy()
            ma.loc[idx] = d.rolling(MA_WINDOW, min_periods=1).mean().to_numpy()
            sign = np.sign(d.fillna(0.0))
            change = sign != sign.shift(1)
            block = change.cumsum()
            run = sign.groupby(block).cumcount() + 1
            streak.loc[idx] = (run * sign).to_numpy()

        if group_cols:
            for _, g in out.groupby(group_cols, sort=False, dropna=False):
                _apply_depth(g.index)
        else:
            _apply_depth(out.index)

        out["ofi_depth"] = ofi
        total = (bid + ask).where((bid + ask) > _EPS, np.nan)
        out["ofi_depth_norm"] = (ofi / total).clip(-1.0, 1.0)
        out["ofi_depth_ma_6h"] = ma
        out["ofi_sign_persistence"] = streak
        z = pd.Series(np.nan, index=out.index)
        _zscore_into(ofi, z)
        out["ofi_depth_zscore"] = z

    # ── Best-level Cont OFI ────────────────────────────────────────────
    if has_best:
        pb = out["ob_best_bid_price"].astype("float64")
        qb = out["ob_best_bid_size"].astype("float64")
        pa = out["ob_best_ask_price"].astype("float64")
        qa = out["ob_best_ask_size"].astype("float64")
        ofi_b = pd.Series(np.nan, index=out.index)

        def _apply_best(idx):
            Pb, Qb = pb.loc[idx], qb.loc[idx]
            Pa, Qa = pa.loc[idx], qa.loc[idx]
            Pb1, Qb1 = Pb.shift(1), Qb.shift(1)
            Pa1, Qa1 = Pa.shift(1), Qa.shift(1)
            dW = (Pb >= Pb1).astype(float) * Qb - (Pb <= Pb1).astype(float) * Qb1
            dV = (Pa <= Pa1).astype(float) * Qa - (Pa >= Pa1).astype(float) * Qa1
            e = dW - dV
            # первый бар группы (shift NaN) → NaN
            e[Pb1.isna()] = np.nan
            ofi_b.loc[idx] = e.to_numpy()

        if group_cols:
            for _, g in out.groupby(group_cols, sort=False, dropna=False):
                _apply_best(g.index)
        else:
            _apply_best(out.index)

        out["ofi_best"] = ofi_b
        zb = pd.Series(np.nan, index=out.index)
        _zscore_into(ofi_b, zb)
        out["ofi_best_zscore"] = zb

    return out
