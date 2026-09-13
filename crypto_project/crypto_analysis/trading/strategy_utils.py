"""
Общие утилиты торговых стратегий.

Функции, которые ранее дублировались между backtest.py, live_monitor.py,
make_predictions.py и пересборкой журнала попыток, вынесены сюда: порог
уверенности, нормализация дат объединённого кадра, ATR/ADX/BB, трейлинг.
Одна реализация на всех — иначе бэктест и живой контур принимают разные
сделки на одних и тех же данных, и расхождение видно только по итогам.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from crypto_analysis.trading.strategy_config import (
    ADX_WINDOW,
    MAX_CONFIDENCE_FLOOR,
    MIN_CONFIDENCE_LONG_24H,
    STRENGTH_RANK,
    TRAILING_ACTIVATION,
    TRAILING_LOCK_150,
    TRAILING_LOCK_200,
    TRAILING_LOCK_RATIO,
)

logger = logging.getLogger(__name__)


# =====================================================================
# Формат цены
# =====================================================================
def format_price(price: float | None) -> str:
    """Отформатировать цену по её величине.

    Фиксированный ``:.2f`` превращал цены 1000PEPE/BONK/SHIB в «0.00» —
    и лог денежной операции оставался без цены. Здесь число знаков зависит
    от порядка величины: >= 100 -> 2, >= 1 -> 4, >= 0.01 -> 6, иначе 8.
    Хвостовые нули убираются.
    """
    if price is None:
        return "-"
    try:
        value = float(price)
    except (TypeError, ValueError):
        return str(price)
    magnitude = abs(value)
    if magnitude >= 100:
        digits = 2
    elif magnitude >= 1:
        digits = 4
    elif magnitude >= 0.01:
        digits = 6
    else:
        digits = 8
    text = f"{value:.{digits}f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


# =====================================================================
# Порог уверенности для входа
# =====================================================================
def compute_conf_floor(
    base_floor: float,
    coin_floor: float | None,
    regime_mult: float,
    min_floor: float = MIN_CONFIDENCE_LONG_24H,
    max_floor: float = MAX_CONFIDENCE_FLOOR,
) -> float:
    """Минимальная уверенность, с которой сигнал допускается к входу.

    Порядок операций жёсткий и повторяет сложившуюся формулу:
    монетный пол применяется ДО режимного множителя, результат зажимается
    в ``[min_floor, max_floor]``::

        min(max_floor, max(min_floor, max(base_floor, coin_floor) * regime_mult))

    Порядок нельзя менять местами: умножить на режим сначала, а взять
    максимум с монетным полом потом — уже другой порог, и бэктест начнёт
    принимать сделки, которые живой контур отвергает (и наоборот).

    Args:
        base_floor: базовый пол направления (адаптивный, из AdaptiveController
            или MIN_CONFIDENCE_{LONG,SHORT}_24H).
        coin_floor: пол из per-coin фильтров (``min_confidence_long/short``).
            ``None`` — фильтра нет, монетный пол не применяется.
        regime_mult: множитель рыночного режима (REGIME_CONF_MULT).
        min_floor: нижняя граница — порог не опускается ниже неё даже при
            «щедром» режимном множителе.
        max_floor: верхняя граница (MAX_CONFIDENCE_FLOOR = 0.80).

    Returns:
        Порог уверенности в долях единицы (0.35 = 35%).
    """
    floor = float(base_floor)
    if coin_floor is not None:
        floor = max(floor, float(coin_floor))
    return min(float(max_floor), max(float(min_floor), floor * float(regime_mult)))


# =====================================================================
# Нормализация дат объединённого кадра
# =====================================================================
def normalize_unified_dates(
    df: pd.DataFrame,
    column: str = "date",
    *,
    naive: bool = True,
    coerce: bool = False,
) -> pd.DataFrame:
    """Единый разбор колонки с датой из ``unified_data_*.csv``.

    Без этого у разных файлов после ``read_csv`` получаются tz-aware и
    tz-naive Timestamp с одним и тем же моментом времени — они не равны
    внутри ``set``, и портфельный бэктест даёт пустое пересечение дат.

    Числовая колонка читается как unix-секунды, строковая — как дата с
    зоной. В обоих случаях момент времени приводится к UTC. Строки с
    неразобранной датой отбрасываются с предупреждением — тихо терять бары
    нельзя, по числу в логе видно масштаб проблемы.

    Умолчания воспроизводят каноническую версию —
    ``backtest._normalize_unified_dataframe_dates``. Два флага нужны
    потому, что копии этой функции расходились ровно в двух местах, и
    оба расхождения осмысленные (см. Args); подгонять их под одно
    поведение молча нельзя — сравнения дат у вызывающих сломаются.

    Args:
        df: кадр с колонкой дат.
        column: имя колонки (по умолчанию ``date``).
        naive: ``True`` (по умолчанию) — снять зону после приведения к UTC,
            результат ``datetime64[ns]``. Так делает бэктест: дальше даты
            сравниваются с naive-границами. ``False`` — оставить
            ``datetime64[ns, UTC]``; это нужно там, где дата потом
            сравнивается с tz-aware ``Timestamp`` (пересборка журнала
            попыток, валидация истории в make_predictions).
        coerce: ``False`` (по умолчанию) — строковая колонка разбирается
            строго, неразбираемое значение поднимает исключение pandas.
            ``True`` — ``errors="coerce", format="mixed"``: смешанные
            форматы допускаются, мусор становится NaT и отбрасывается
            общим механизмом ниже. На числовую колонку флаг не влияет.

    Returns:
        Копия кадра: колонка ``column`` — ``datetime64[ns]`` (при
        ``naive=True``) либо ``datetime64[ns, UTC]``; индекс сброшен,
        если что-то отброшено.
    """
    out = df.copy()
    col = out[column]
    if np.issubdtype(col.dtype, np.number):
        out[column] = pd.to_datetime(col, unit="s", utc=True)
    elif coerce:
        out[column] = pd.to_datetime(col, utc=True, errors="coerce", format="mixed")
    else:
        out[column] = pd.to_datetime(col, utc=True)
    if naive and getattr(out[column].dt, "tz", None) is not None:
        out[column] = out[column].dt.tz_convert("UTC").dt.tz_localize(None)
    bad = out[column].isna().sum()
    if bad:
        logger.warning(f"  Отброшено строк с некорректной {column}: {bad}")
        out = out.dropna(subset=[column]).reset_index(drop=True)
    return out


# =====================================================================
# Trailing Stop
# =====================================================================
def trailing_sl(
    pos_type: str,
    entry_price: float,
    tp_pct: float,
    extreme_price: float,
    current_sl: float,
) -> float:
    """
    Вычислить новый trailing SL на основе максимума/минимума цены.

    Args:
        pos_type: "LONG" или "SHORT"
        entry_price: цена входа
        tp_pct: take-profit в долях (0.02 = 2%)
        extreme_price: максимальная (LONG) / минимальная (SHORT) цена с момента входа
        current_sl: текущий уровень stop-loss

    Returns:
        Новый SL (не хуже текущего).
    """
    if tp_pct <= 0:
        return current_sl

    if pos_type == "LONG":
        progress = (extreme_price - entry_price) / entry_price / tp_pct
    else:
        progress = (entry_price - extreme_price) / entry_price / tp_pct

    if progress < TRAILING_ACTIVATION:
        return current_sl

    if progress >= 2.0:
        lock = TRAILING_LOCK_200
    elif progress >= 1.5:
        lock = TRAILING_LOCK_150
    else:
        lock = TRAILING_LOCK_RATIO

    if pos_type == "LONG":
        new_sl = entry_price + lock * (extreme_price - entry_price)
        return max(current_sl, new_sl)
    new_sl = entry_price - lock * (entry_price - extreme_price)
    return min(current_sl, new_sl)


# =====================================================================
# Bollinger Bands (pandas Series version — для бэктеста)
# =====================================================================
def compute_bb_series(
    close_prices: pd.Series,
    window: int = 20,
) -> tuple[pd.Series, pd.Series]:
    """
    Bollinger Bands на всём ряде (для бэктеста).

    Returns:
        (lower_band, upper_band) как pd.Series.
    """
    mid = close_prices.rolling(window).mean()
    std = close_prices.rolling(window).std()
    return mid - 2 * std, mid + 2 * std


# =====================================================================
# ATR — три реализации, и это не дубль
#
# True Range у всех ОДИН (функция true_range ниже). Расходятся только
# сглаживания, и подменять одно другим нельзя:
#
#   * compute_atr_series — простое скользящее среднее (SMA) с
#     min_periods=1. Это ATR торгового контура: по нему считаются
#     адаптивные SL/TP в бэктесте, в живом мониторе, в шаге грид-сетки,
#     в разметке режимов и в симуляции барьеров. min_periods=1 означает
#     «на коротком хвосте отдай хоть что-то»: на первом баре ATR = TR.
#   * compute_atr_feature — то же SMA, но БЕЗ min_periods: прогрев
#     остаётся NaN. Это ATR фичевого слоя (feature_engineering, mtf),
#     где значение на неполном окне — утечка будущего в обучение.
#   * compute_atr_wilder — сглаживание Уайлдера (рекурсия с сидом-SMA).
#     Так считает ta.volatility.AverageTrueRange, которым построена фича
#     «ATR 14» в preprocess/data_preprocessing.py, и так же устроено
#     внутреннее сглаживание ADX.
#
# Уайлдер даёт систематически ДРУГОЙ ряд (более гладкий, с длинной
# памятью), а min_periods сдвигает начало ряда, поэтому «унифицировать»
# их в одну функцию значит молча сдвинуть либо все стопы, либо всю фичу.
# =====================================================================
def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    """True Range: max(H-L, |H-C_prev|, |L-C_prev|).

    Общее основание обеих реализаций ATR. На первом баре C_prev = NaN,
    и ``max`` по строке даёт H-L — как в ta и во всех прежних копиях.
    """
    return pd.DataFrame(
        {
            "hl": high - low,
            "hc": (high - close.shift()).abs(),
            "lc": (low - close.shift()).abs(),
        }
    ).max(axis=1)


def compute_atr_series(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    window: int = 14,
) -> pd.Series:
    """ATR на SMA-сглаживании — единственная реализация для торгового контура.

    Args:
        high / low / close: ряды цен бара (одинаковый индекс).
        window: окно усреднения в барах.

    Returns:
        pd.Series той же длины и с тем же индексом. NaN не бывает начиная
        с первого бара (``min_periods=1``), если на входе нет NaN.
    """
    return true_range(high, low, close).rolling(window, min_periods=1).mean()


def compute_atr_feature(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    window: int = 14,
) -> pd.Series:
    """ATR фичевого слоя: SMA от True Range БЕЗ ``min_periods``.

    Третье сглаживание, и оно обязано остаться отдельным от
    ``compute_atr_series``: там ``min_periods=1``, то есть на прогреве ATR
    уже имеет значение. Для торгового контура это правильно («дай хоть
    что-то»), а для фичи — утечка: модель получила бы значение на баре, на
    котором его ещё не существовало. Здесь первые ``window - 1`` баров NaN.

    Одна реализация на обе фичи, которые её используют:
    ``ml_models.feature_engineering.TechnicalIndicators.atr`` (ATR спота) и
    ``ml_models.mtf_features._atr`` (ATR higher-TF бара) — раньше это были
    две отдельные копии одной строки в разных модулях.

    Returns:
        pd.Series той же длины и с тем же индексом.
    """
    return true_range(high, low, close).rolling(window=window).mean()


def compute_atr_wilder(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    window: int = 14,
) -> pd.Series:
    """ATR на сглаживании Уайлдера — для фичевого слоя и индикаторов.

    Сид — среднее первых ``window`` значений TR, дальше рекурсия
    ``ATR_i = (ATR_{i-1} * (window - 1) + TR_i) / window``. Ровно так
    считает ``ta.volatility.AverageTrueRange``, поэтому значения совпадают
    с фичей «ATR 14» начиная с бара ``window - 1``.

    ОТЛИЧИЕ от ta: прогрев (бары до ``window - 1``) здесь NaN, а ta
    заполняет его нулями. Ноль в ATR — это не «волатильности нет», а «ещё
    не посчитано», и на нём делят; NaN честнее. Если нужен байт-в-байт
    старый вектор с нулями, вызывающий делает ``.fillna(0.0)``.

    Returns:
        pd.Series той же длины и с тем же индексом; первые ``window - 1``
        значений — NaN. При ряде короче ``window`` — весь ряд NaN.
    """
    tr = true_range(high, low, close)
    values = tr.to_numpy(dtype=float)
    out = np.full(len(values), np.nan, dtype=float)
    if len(values) >= window > 0:
        out[window - 1] = np.nanmean(values[:window])
        for i in range(window, len(values)):
            out[i] = (out[i - 1] * (window - 1) + values[i]) / window
    return pd.Series(out, index=tr.index, name="atr")


# =====================================================================
# ADX (сглаживание Уайлдера через ta)
# =====================================================================
def compute_adx_series(df: pd.DataFrame, window: int = ADX_WINDOW) -> pd.Series:
    """
    ADX по всей истории — единственная реализация для пакета trading.

    Используется ta.trend.ADXIndicator (сглаживание Уайлдера). Ручные
    реализации через SMA true range дают ДРУГОЙ ряд, поэтому смешивать их
    нельзя: фильтр входа и разметка режима должны видеть один и тот же ADX.

    Окно по умолчанию — ``ADX_WINDOW`` из strategy_config, а не литерал 14:
    иначе правка конфига доезжала бы только до тех вызовов, где окно
    передают явно, и вызывающий без аргумента молча получал бы другой ряд.

    Ожидаемые колонки: high_price, low_price, close_price.
    При отсутствии ta или ошибке расчёта возвращается ряд NaN той же длины.
    """
    try:
        import ta

        return ta.trend.ADXIndicator(
            df["high_price"],
            df["low_price"],
            df["close_price"],
            window=window,
        ).adx()
    except Exception:
        return pd.Series([np.nan] * len(df), index=df.index, name="adx")


def compute_adx_last(df: pd.DataFrame, window: int = ADX_WINDOW) -> float | None:
    """Последнее значение ADX или None (мало данных / ta недоступен)."""
    series = compute_adx_series(df, window=window)
    if len(series) == 0:
        return None
    value = series.iloc[-1]
    return None if pd.isna(value) else float(value)


# =====================================================================
# Выбор лучшего сигнала
# =====================================================================
def select_best_signal(candidates: list[dict]) -> dict | None:
    """
    Выбрать лучший сигнал из кандидатов разных монет.

    Ранжирование: signal_strength -> confidence -> ADX -> ликвидность (BTC).
    """
    if not candidates:
        return None

    def sort_key(c: dict) -> tuple:
        sr = STRENGTH_RANK.get(c.get("signal_strength", "weak"), 0)
        conf = float(c.get("confidence", 0))
        adx = c.get("adx_value")
        adx_val = (
            float(adx)
            if adx is not None and not (isinstance(adx, float) and np.isnan(adx))
            else 0.0
        )
        is_btc = 1 if c.get("currency") == "BTC_USDT" else 0
        return (sr, conf, adx_val, is_btc)

    return max(candidates, key=sort_key)
