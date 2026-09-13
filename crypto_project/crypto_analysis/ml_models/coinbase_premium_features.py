"""Coinbase Premium features (Группа A3, 16.06.2026).

Поверх source-колонки ``cb_premium_bps`` (из get_coinbase_premium_df → unified).
Прокси спроса институционалов США: устойчивый положительный premium и его
ускорение исторически предшествуют апсайду.

Фичи: сглаживание (4h/24h), chunk-aware z-score (7d), signed streak (сколько
баров подряд premium одного знака) и sign-flip флаг.

Инварианты: look-ahead-safe (trailing rolling), chunk-aware (окна/streak не
пересекают границы chunk_id и series — non-24/7). No-op если cb_premium_bps нет
(коллектор ещё не накопил) → блок не ломает пайплайн.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from crypto_analysis.ml_models._chunk_utils import EPS as _EPS
from crypto_analysis.ml_models._chunk_utils import (
    MIN_PERIODS_FRAC_DEFAULT as MIN_PERIODS_FRAC,
)
from crypto_analysis.ml_models._chunk_utils import apply_per_group, group_cols

logger = logging.getLogger(__name__)

ZWINDOW = 168  # 7 дней при 1h-барах
MA_SHORT = 4
MA_LONG = 24

COINBASE_PREMIUM_FEATURE_COLUMNS = (
    "cb_premium_ma_4h",
    "cb_premium_ma_24h",
    "cb_premium_zscore",
    "cb_premium_streak",
    "cb_premium_sign_flip",
)


def add_coinbase_premium_features(
    df: pd.DataFrame,
    *,
    premium_col: str = "cb_premium_bps",
    series_col: str = "series",
    chunk_col: str = "chunk_id",
    zwindow: int = ZWINDOW,
) -> pd.DataFrame:
    """Добавляет Coinbase-premium derivative-фичи. No-op если premium_col нет."""
    if df is None or len(df) == 0:
        return df.copy() if df is not None else df
    if premium_col not in df.columns:
        return df.copy()

    out = df.copy()
    prem = out[premium_col].astype("float64")
    min_periods = max(2, int(zwindow * MIN_PERIODS_FRAC))
    gcols = group_cols(out, series_col, chunk_col)

    ma4 = pd.Series(np.nan, index=out.index)
    ma24 = pd.Series(np.nan, index=out.index)
    z = pd.Series(np.nan, index=out.index)
    streak = pd.Series(np.nan, index=out.index)
    flip = pd.Series(np.nan, index=out.index)

    def _apply(idx: pd.Index) -> None:
        p = prem.loc[idx]
        ma4.loc[idx] = p.rolling(MA_SHORT, min_periods=1).mean()
        ma24.loc[idx] = p.rolling(MA_LONG, min_periods=max(2, MA_LONG // 3)).mean()
        m = p.rolling(zwindow, min_periods=min_periods).mean()
        s = p.rolling(zwindow, min_periods=min_periods).std()
        z.loc[idx] = (p - m) / s.where(s > _EPS, np.nan)

        sign = np.sign(p.fillna(0.0))
        prev = sign.shift(1)
        change = sign != prev
        block = change.cumsum()
        run = sign.groupby(block).cumcount() + 1
        streak.loc[idx] = (run * sign).to_numpy()
        # flip только при ВАЛИДНОМ предыдущем баре (не на первом баре группы).
        flip.loc[idx] = (
            ((sign != 0) & prev.notna() & (prev != 0) & (sign != prev)).astype(float).to_numpy()
        )

    apply_per_group(out, gcols, _apply)

    out["cb_premium_ma_4h"] = ma4
    out["cb_premium_ma_24h"] = ma24
    out["cb_premium_zscore"] = z
    out["cb_premium_streak"] = streak
    out["cb_premium_sign_flip"] = flip

    return out
