"""Фабрики синтетических кадров для тестов feature-инженерии.

До этого модуля один и тот же каркас (`series` + почасовой `date` +
`close_price`/`volume`) был скопирован байт-в-байт в девять тестовых файлов,
а «кадр с произвольными колонками» — ещё в семь. Здесь он один.

Все фабрики возвращают ЧАСОВЫЕ бары с tz-aware датами (UTC) — ровно та
сетка, на которой работает пайплайн: `chunk_id` добавляется только если
передан явно, потому что часть feature-блоков ведёт себя иначе при его
наличии, и «случайно появившаяся» колонка ломала бы смысл теста.
"""

from __future__ import annotations

from datetime import UTC

import numpy as np
import pandas as pd

DEFAULT_SERIES = "BTC/USDT"
DEFAULT_START = "2024-01-01"
DEFAULT_VOLUME = 1000.0

# Диапазон цены по умолчанию: монотонный рост, чтобы индикаторы были
# определены, а знак тренда — предсказуем.
DEFAULT_CLOSE_FROM = 100.0
DEFAULT_CLOSE_TO = 200.0


def hourly_index(n: int, start: str = DEFAULT_START) -> pd.DatetimeIndex:
    """Часовая сетка UTC длиной ``n``."""
    return pd.date_range(start, periods=n, freq="h", tz=UTC)


def hourly_skeleton(
    n_hours: int = 24 * 40,
    series: str = DEFAULT_SERIES,
    *,
    chunk_id=None,
    start: str = DEFAULT_START,
) -> pd.DataFrame:
    """Базовый кадр `series/date/close_price/volume` на ``n_hours`` баров.

    Цена — линейный рост 100 → 200, объём константный. Специфичные для
    блока колонки тест дописывает сам.
    """
    return close_frame(
        np.linspace(DEFAULT_CLOSE_FROM, DEFAULT_CLOSE_TO, n_hours),
        series=series,
        chunk_id=chunk_id,
        start=start,
    )


def close_frame(
    close,
    *,
    series: str = DEFAULT_SERIES,
    volume=None,
    chunk_id=None,
    start: str = DEFAULT_START,
) -> pd.DataFrame:
    """Тот же каркас, но с ЗАДАННЫМ рядом цен (для тестов на форму ряда)."""
    close = np.asarray(close, dtype=float)
    n = len(close)
    df = pd.DataFrame(
        {
            "series": [series] * n,
            "date": hourly_index(n, start),
            "close_price": close,
            "volume": np.full(n, DEFAULT_VOLUME) if volume is None else volume,
        }
    )
    if chunk_id is not None:
        df["chunk_id"] = chunk_id
    return df


def feature_frame(
    n: int,
    *,
    series: str = DEFAULT_SERIES,
    chunk_id=None,
    start: str = DEFAULT_START,
    **cols,
) -> pd.DataFrame:
    """Кадр `series/date` + произвольные колонки из ``cols``.

    ``None`` в значении означает «колонки нет» — так тесты проверяют
    backward-compat ветки feature-блоков (нет входной колонки → no-op).
    """
    data: dict[str, object] = {
        "series": [series] * n,
        "date": hourly_index(n, start),
        **{name: values for name, values in cols.items() if values is not None},
    }
    df = pd.DataFrame(data)
    if chunk_id is not None:
        df["chunk_id"] = chunk_id
    return df


def ohlcv_frame(
    n: int = 300,
    *,
    seed: int = 42,
    series: str = DEFAULT_SERIES,
    start: str = DEFAULT_START,
    freq: str = "h",
    tz=None,
    start_price: float = 100.0,
    sigma: float = 0.5,
) -> pd.DataFrame:
    """Случайное блуждание с полным OHLCV — вход для FE и бэктеста.

    Детерминирован по ``seed``; цена зажата снизу, чтобы не уходить в ноль
    (деления на цену разбросаны по всему пайплайну).
    """
    rng = np.random.default_rng(seed)
    close = start_price + np.cumsum(rng.normal(0.0, sigma, n))
    close = np.maximum(close, 1.0)
    return pd.DataFrame(
        {
            "date": pd.date_range(start, periods=n, freq=freq, tz=tz),
            "open_price": close + rng.normal(0.0, 0.1, n),
            "high_price": close + rng.uniform(0.0, 0.5, n),
            "low_price": close - rng.uniform(0.0, 0.5, n),
            "close_price": close,
            "volume": rng.uniform(100.0, 1000.0, n),
            "series": [series] * n,
        }
    )
