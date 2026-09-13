"""Chunk-aware хелперы для feature-слоя (единый источник истины).

Главная инженерная гарантия этого слоя — rolling-окна НЕ пересекают границы
непрерывных отрезков данных: разные торговые пары (`series`) и разные куски
истории между гэпами (`chunk_id`, см. dataset_stitching.assign_chunk_ids).
Без такой группировки окно «сшивает» конец одного чанка с началом следующего
и фича тихо начинает течь через разрыв.

Раньше эта логика была скопирована в дюжину feature-модулей: опечатка в любой
копии ломала гарантию только для одной группы фич и молча. Здесь она одна.

Использование::

    from crypto_analysis.ml_models._chunk_utils import chunk_zscore, group_cols

    gcols = group_cols(out)
    out["x_zscore"] = chunk_zscore(out, value, gcols, window=168, min_periods=56)
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

# Порог отсечки вырожденной дисперсии: std <= EPS считаем нулевым и даём NaN,
# чтобы не делить на ~0 и не получать выбросы в сотни сигм.
EPS = 1e-9

# Доля окна, при которой rolling уже считается «прогретым». 1/3 — компромисс:
# меньше — много шумных значений на старте чанка, больше — длинный NaN-хвост.
MIN_PERIODS_FRAC_DEFAULT = 1.0 / 3.0


def group_cols(
    df: pd.DataFrame,
    series_col: str = "series",
    chunk_col: str = "chunk_id",
) -> list[str]:
    """Колонки группировки для chunk-aware rolling.

    `series` добавляется только если пар реально больше одной (иначе groupby —
    лишняя работа), `chunk_id` — всегда, когда присутствует.
    """
    cols: list[str] = []
    if series_col in df.columns and df[series_col].nunique(dropna=False) > 1:
        cols.append(series_col)
    if chunk_col in df.columns:
        cols.append(chunk_col)
    return cols


def apply_per_group(
    df: pd.DataFrame,
    gcols: list[str],
    fn: Callable[[pd.Index], None],
) -> None:
    """Вызвать `fn(idx)` для индекса каждой группы (или всего df, если групп нет).

    `fn` пишет результат по переданному индексу в заранее созданные Series —
    так значения остаются выровненными по исходному индексу df.
    """
    if gcols:
        for _, g in df.groupby(gcols, sort=False, dropna=False):
            fn(g.index)
    else:
        fn(df.index)


def min_periods_for(window: int, frac: float = MIN_PERIODS_FRAC_DEFAULT, floor: int = 2) -> int:
    """min_periods для окна `window`: доля окна, но не меньше `floor`."""
    return max(floor, int(window * frac))


def chunk_zscore(
    df: pd.DataFrame,
    value: pd.Series,
    gcols: list[str],
    window: int,
    min_periods: int,
    eps: float = EPS,
) -> pd.Series:
    """Trailing z-score внутри каждой группы (series/chunk), look-ahead-safe.

    Окно скользит только по прошлым барам своей группы; при вырожденной
    дисперсии (std <= eps) возвращается NaN, а не деление на ~0.
    Группы берутся из `df` (там живут series/chunk_id), значения — из `value`.
    """
    res = pd.Series(np.nan, index=value.index, dtype="float64")

    def _apply(idx: pd.Index) -> None:
        v = value.loc[idx]
        m = v.rolling(window, min_periods=min_periods).mean()
        s = v.rolling(window, min_periods=min_periods).std()
        res.loc[idx] = (v - m) / s.where(s > eps, np.nan)

    apply_per_group(df, gcols, _apply)
    return res


def chunk_rolling(
    df: pd.DataFrame,
    value: pd.Series,
    gcols: list[str],
    window: int,
    how: str = "mean",
    min_periods: int | None = None,
) -> pd.Series:
    """Trailing rolling-агрегат (`mean`/`std`/`sum`/…) внутри каждой группы."""
    mp = min_periods if min_periods is not None else min_periods_for(window)
    res = pd.Series(np.nan, index=value.index, dtype="float64")

    def _apply(idx: pd.Index) -> None:
        r = value.loc[idx].rolling(window, min_periods=mp)
        res.loc[idx] = getattr(r, how)().to_numpy()

    apply_per_group(df, gcols, _apply)
    return res


def chunk_pct_change(
    df: pd.DataFrame,
    value: pd.Series,
    gcols: list[str],
    lag: int,
) -> pd.Series:
    """`pct_change(lag)` внутри каждой группы: на первых `lag` барах чанка NaN,
    а не «перетекание» через границу разрыва истории."""
    res = pd.Series(np.nan, index=value.index, dtype="float64")

    def _apply(idx: pd.Index) -> None:
        res.loc[idx] = value.loc[idx].pct_change(lag).to_numpy()

    apply_per_group(df, gcols, _apply)
    return res
