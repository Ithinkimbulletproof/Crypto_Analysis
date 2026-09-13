"""Технические индикаторы ML-слоя — одна реализация на всех потребителей.

ADX раньше считался ТРЕМЯ разными способами и сравнивался с ДВУМЯ порогами:

* ``train_models`` — ручное SMA-сглаживание, порог 25, определял режим при
  разметке ТАРГЕТА («чему учим модель»);
* ``predictions`` — ``ta.trend.ADXIndicator`` (сглаживание Уайлдера), порог 22,
  гейтил СИГНАЛ («когда торгуем»);
* ``mtf_features`` — третья, своя SMA-реализация для фичи ``mtf_4h_adx``.

Модель учили «что делать в тренде» по одному определению тренда, а в сделку
пускали по другому — тихое train-serving несоответствие в центре стратегии.
Здесь определение одно (Уайлдер, как у ``ta`` и как в учебнике), а два порога
названы явно: если разница между ними осознанная, пусть она будет видна.

Сами пороги и окно живут в ``trading/strategy_config.py`` рядом с порогами
разметки режима (ADX_TREND_THRESHOLD / ADX_RANGE_THRESHOLD): порог «тренд»
у разметки таргета и у разметки режима — ОДНА величина, и держать её в двух
файлах значит однажды поправить только один. Здесь они только
переэкспортируются под историческими именами.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from crypto_analysis.trading.strategy_config import (
    ADX_WINDOW as ADX_PERIOD,
)
from crypto_analysis.trading.strategy_config import (
    MIN_ADX_BARS_FACTOR,
    SIGNAL_ADX_MIN,
    TARGET_ADX_THRESHOLD,
)
from crypto_analysis.trading.strategy_utils import true_range

__all__ = [
    "ADX_PERIOD",
    "MIN_ADX_BARS_FACTOR",
    "SIGNAL_ADX_MIN",
    "TARGET_ADX_THRESHOLD",
    "compute_adx",
]


def compute_adx(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    window: int = ADX_PERIOD,
) -> pd.Series:
    """ADX по Уайлдеру. Единственная реализация для таргета, сигнала и фич.

    Используется ``ta.trend.ADXIndicator`` — та же библиотека, которой ADX
    считался на инференсе, чтобы значения совпадали бит-в-бит. Если ``ta``
    недоступна, считается эквивалентная формула на ``ewm(alpha=1/window)``
    (сглаживание Уайлдера = RMA).

    На коротком ряде ADX не определён: Уайлдеру нужны ``window`` баров на
    первичное сглаживание и ещё ``window`` на сглаживание DX. ``ta`` на такой
    вход падает (``negative dimensions``/``IndexError``), поэтому короткий ряд
    отсекается здесь и возвращается ряд NaN — «значения нет», а не исключение.
    Это важно для higher-timeframe фич (4h/1d бары в начале истории) и для
    инференса на урезанном окне, где сигнал должен просто остаться без ADX.
    """
    index = high.index if isinstance(high, pd.Series) else None
    high = pd.Series(np.asarray(high, dtype=float), index=index)
    low = pd.Series(np.asarray(low, dtype=float), index=index)
    close = pd.Series(np.asarray(close, dtype=float), index=index)

    if len(close) < MIN_ADX_BARS_FACTOR * window:
        return pd.Series(np.nan, index=close.index, dtype="float64")

    try:
        import ta

        return ta.trend.ADXIndicator(
            high=high, low=low, close=close, window=window, fillna=False
        ).adx()
    except ImportError:
        return _adx_wilder(high, low, close, window)


def _adx_wilder(high: pd.Series, low: pd.Series, close: pd.Series, window: int) -> pd.Series:
    """Резервная реализация ADX по Уайлдеру (RMA = ewm с alpha=1/window).

    True Range берётся из ``strategy_utils.true_range`` — той же формулы, по
    которой считается ATR всего проекта; своя копия здесь означала бы, что
    ADX и ATR могут разъехаться по определению True Range.
    """
    up = high.diff()
    down = -low.diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=high.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=high.index)

    tr = true_range(high, low, close)

    def _rma(s: pd.Series) -> pd.Series:
        return s.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()

    atr = _rma(tr).replace(0, np.nan)
    plus_di = 100 * _rma(plus_dm) / atr
    minus_di = 100 * _rma(minus_dm) / atr
    di_sum = (plus_di + minus_di).replace(0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / di_sum
    return _rma(dx)
