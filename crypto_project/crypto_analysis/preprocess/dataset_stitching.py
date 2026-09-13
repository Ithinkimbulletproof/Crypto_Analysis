"""
Dataset stitching helpers (Фаза 2.1).

Когда ПК выключен или коллекторы падают, в unified_dataframe появляются
"дыры" во времени. Наивное применение rolling-окон поверх таких дыр приводит
к смешиванию "вчерашних" rolling-значений с "сегодняшним" баром — это
latent data leak и одновременно источник мусорных фич.

Здесь собраны чистые (без Django / DB) утилиты, которые используются:

* `data_aggregator.build_unified_dataframe` — для присвоения `chunk_id`,
  `time_since_last_bar_minutes` и единой политики forward-fill по слабо
  обновляющимся источникам (sentiment, macro, on-chain).
* `feature_engineering` (Фазы 2.1a-e) — чтобы rolling-окна для orderbook,
  ликвидаций, taker-buy-sell сбрасывались на границах chunk.

Дизайн:

* Всё работает на `pd.Series` / `pd.DataFrame` — никаких классов и side-effects.
* Все функции idempotent: повторный вызов на уже аннотированном DF даёт
  тот же результат.
* Таймзоны не меняются — на входе ожидается UTC-aware DatetimeIndex / Series
  (unified_dataframe его уже локализует).
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import timedelta

import numpy as np
import pandas as pd

# Значения по умолчанию подобраны под 1h-бар unified_dataframe.
# - > 90 мин между barами = точно "дыра" (коллектор пропустил больше часа).
# - > 4 часов = новый chunk (LSTM / rolling resets).
DEFAULT_GAP_THRESHOLD = timedelta(minutes=90)
DEFAULT_CHUNK_THRESHOLD = timedelta(hours=4)


TimeDeltaLike = timedelta | pd.Timedelta | str


def _to_timedelta(value: TimeDeltaLike) -> pd.Timedelta:
    if isinstance(value, pd.Timedelta):
        return value
    if isinstance(value, timedelta):
        return pd.Timedelta(value)
    return pd.Timedelta(value)


def ensure_utc_series(series: pd.Series) -> pd.Series:
    """Привести серию к tz-aware UTC datetime, не меняя индекс.

    Единственное правило локализации времени в ``preprocess``: наивная
    datetime-колонка считается уже записанной в UTC и просто локализуется,
    не-datetime разбирается с ``utc=True`` (мусор → NaT). Раньше эти три
    строки были скопированы в четыре модуля, и часть копий падала на
    не-datetime колонке вместо того, чтобы её разобрать.
    """
    if not pd.api.types.is_datetime64_any_dtype(series):
        series = pd.to_datetime(series, utc=True, errors="coerce")
    elif getattr(series.dt, "tz", None) is None:
        series = series.dt.tz_localize("UTC")
    return series


#: Прежнее внутреннее имя — оставлено, чтобы не трогать вызовы ниже по файлу.
_ensure_datetime_series = ensure_utc_series


def detect_time_gaps(
    timestamps: pd.Series,
    threshold: TimeDeltaLike = DEFAULT_GAP_THRESHOLD,
) -> pd.Series:
    """
    Возвращает булев `pd.Series` ту же длину, что и `timestamps`.

    ``True`` напротив бара = перед этим баром была дыра больше ``threshold``.
    Первый бар всегда False (нет "перед"). Порядок входной серии сохраняется,
    индекс не меняется — можно присваивать обратно в DF как колонку.
    """
    if len(timestamps) == 0:
        return pd.Series([], dtype=bool, index=timestamps.index)

    ts = _ensure_datetime_series(timestamps)
    threshold_td = _to_timedelta(threshold)
    gaps = ts.diff() > threshold_td
    # diff() для первого элемента = NaT → False, но явно зафиксируем.
    return gaps.fillna(False).astype(bool)


def assign_chunk_ids(
    timestamps: pd.Series,
    gap_threshold: TimeDeltaLike = DEFAULT_CHUNK_THRESHOLD,
) -> pd.Series:
    """
    Инкрементальный ID непрерывного сегмента истории (chunk).

    На каждом gap ``> gap_threshold`` ID увеличивается на 1. Используется
    для groupby при построении rolling-фич, чтобы окно не выходило за
    границу chunk.

    Гарантии:
        * Первый бар — chunk_id = 0.
        * Монотонно неубывающая int-серия.
        * Пустая входная серия → пустой int-Series.
    """
    if len(timestamps) == 0:
        return pd.Series([], dtype=np.int64, index=timestamps.index)

    gaps = detect_time_gaps(timestamps, gap_threshold)
    return gaps.cumsum().astype(np.int64)


def annotate_time_structure(
    df: pd.DataFrame,
    time_col: str = "date",
    group_col: str | None = "series",
    gap_threshold: TimeDeltaLike = DEFAULT_GAP_THRESHOLD,
    chunk_threshold: TimeDeltaLike = DEFAULT_CHUNK_THRESHOLD,
    inplace: bool = False,
) -> pd.DataFrame:
    """
    Добавить к DF колонки ``time_since_last_bar_minutes``, ``has_gap`` и
    ``chunk_id``. Все вычисляются per-group (по-умолчанию per-series).

    Ничего не удаляет и не переставляет исходные колонки. Если
    ``group_col is None`` — считает как одну большую серию.

    Используется:
      * build_unified_dataframe — после последнего merge_asof.
      * rolling_by_chunk — полагается на колонку ``chunk_id``.
    """
    if df.empty:
        out = df if inplace else df.copy()
        out["time_since_last_bar_minutes"] = pd.Series(dtype=float)
        out["has_gap"] = pd.Series(dtype=bool)
        out["chunk_id"] = pd.Series(dtype=np.int64)
        return out

    if time_col not in df.columns:
        raise KeyError(f"time_col={time_col!r} не найден в DataFrame")

    out = df if inplace else df.copy()
    ts = _ensure_datetime_series(out[time_col])
    out[time_col] = ts

    if group_col is None or group_col not in out.columns:
        out = out.sort_values(time_col).reset_index(drop=True)
        ts = out[time_col]
        delta = ts.diff().dt.total_seconds() / 60.0
        out["time_since_last_bar_minutes"] = delta
        out["has_gap"] = detect_time_gaps(ts, gap_threshold).values
        out["chunk_id"] = assign_chunk_ids(ts, chunk_threshold).values
        return out

    out = out.sort_values([group_col, time_col]).reset_index(drop=True)

    # Per-group diff: groupby().diff() возвращает Series с правильным index.
    delta = out.groupby(group_col)[time_col].diff().dt.total_seconds() / 60.0
    out["time_since_last_bar_minutes"] = delta

    gap_td = _to_timedelta(gap_threshold)
    out["has_gap"] = out.groupby(group_col)[time_col].diff().gt(gap_td).fillna(False).astype(bool)

    chunk_td = _to_timedelta(chunk_threshold)
    chunk_break = (
        out.groupby(group_col)[time_col].diff().gt(chunk_td).fillna(False).astype(np.int64)
    )
    # Внутри каждой группы ID стартует с 0 и инкрементируется на chunk_break.
    out["chunk_id"] = chunk_break.groupby(out[group_col]).cumsum().astype(np.int64)
    return out


def rolling_by_chunk(
    df: pd.DataFrame,
    value_col: str,
    window: int,
    agg: str = "mean",
    chunk_col: str = "chunk_id",
    group_col: str | None = "series",
    min_periods: int = 1,
) -> pd.Series:
    """
    Rolling-агрегация, которая **не пересекает границы chunk_id**.

    Аналог ``df.groupby(series).rolling(window).mean()``, но дополнительно
    группирует по ``chunk_id`` — после дыры во времени окно стартует
    заново и не смешивает "старые" значения orderbook/liquidations с
    текущими. Возвращает Series с тем же индексом, что и ``df``.
    """
    if value_col not in df.columns:
        raise KeyError(f"value_col={value_col!r} не найден")
    if chunk_col not in df.columns:
        raise KeyError(
            f"chunk_col={chunk_col!r} не найден — сначала вызовите annotate_time_structure"
        )

    keys: list[pd.Series] = []
    if group_col and group_col in df.columns:
        keys.append(df[group_col])
    keys.append(df[chunk_col])

    grouped = df.groupby(keys, sort=False)[value_col]

    if agg == "mean":
        result = grouped.transform(lambda s: s.rolling(window, min_periods=min_periods).mean())
    elif agg == "sum":
        result = grouped.transform(lambda s: s.rolling(window, min_periods=min_periods).sum())
    elif agg == "std":
        result = grouped.transform(lambda s: s.rolling(window, min_periods=min_periods).std())
    elif agg == "max":
        result = grouped.transform(lambda s: s.rolling(window, min_periods=min_periods).max())
    elif agg == "min":
        result = grouped.transform(lambda s: s.rolling(window, min_periods=min_periods).min())
    else:
        raise ValueError(f"agg={agg!r} не поддерживается (mean/sum/std/max/min)")

    return result


def forward_fill_with_max_gap(
    df: pd.DataFrame,
    value_cols: Iterable[str],
    time_col: str = "date",
    max_gap: TimeDeltaLike = timedelta(days=2),
    group_col: str | None = None,
) -> pd.DataFrame:
    """
    Forward-fill для медленно обновляющихся источников (sentiment, macro,
    on-chain), **но с лимитом по реальному времени**.

    Отличие от обычного ``ffill``: если между последним известным значением
    и текущим баром прошло больше ``max_gap``, значение НЕ пробрасывается
    — остаётся NaN. Это защищает от ситуации "коллектор sentiment молчал
    неделю, а мы всё ещё берём старое значение как актуальное".

    Возвращает копию DF с заменёнными колонками.
    """
    if df.empty:
        return df.copy()

    out = df.copy()
    ts = _ensure_datetime_series(out[time_col])
    out[time_col] = ts

    max_gap_td = _to_timedelta(max_gap)

    def _fill_group(group: pd.DataFrame) -> pd.DataFrame:
        group = group.sort_values(time_col)
        for col in value_cols:
            if col not in group.columns:
                continue
            raw = group[col]
            # Timestamps последнего "валидного" значения на каждой строке.
            valid_idx = raw.notna()
            last_valid_ts = group[time_col].where(valid_idx).ffill()
            # Собственно forward-filled values.
            ffilled = raw.ffill()
            # Разница до последнего валидного значения.
            age = group[time_col] - last_valid_ts
            # Где age > max_gap — очищаем.
            too_old = age > max_gap_td
            ffilled = ffilled.mask(too_old)
            group[col] = ffilled
        return group

    if group_col and group_col in out.columns:
        parts = [_fill_group(g) for _, g in out.groupby(group_col, sort=False)]
        out = pd.concat(parts).sort_index()
    else:
        out = _fill_group(out)

    return out


__all__ = [
    "DEFAULT_CHUNK_THRESHOLD",
    "DEFAULT_GAP_THRESHOLD",
    "annotate_time_structure",
    "assign_chunk_ids",
    "detect_time_gaps",
    "forward_fill_with_max_gap",
    "rolling_by_chunk",
]
