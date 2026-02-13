"""
Детектор рыночного режима и смены тренда.

Определяет текущий режим рынка:
  - trending_up:    ADX > 25, EMA20 > EMA50, цена выше EMA20
  - trending_down:  ADX > 25, EMA20 < EMA50, цена ниже EMA20
  - ranging:        ADX < 20, BB width сужается, цена внутри BB
  - volatile:       ATR > 2x среднего ATR(30d), резкие движения
  - transition:     смена режима (промежуточное состояние)

Детекция смены:
  1. Скользящее окно режимов (48ч): если >= 60% нового режима — фиксируем переход
  2. CUSUM на returns: детектирует сдвиг среднего
  3. Тест волатильности: сравнение ATR(24ч) vs ATR(72ч)
  4. Комбинированный сигнал: 2 из 3 индикаторов согласны — смена подтверждена
"""

import logging
from collections import Counter
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Пороги для определения режимов
ADX_TREND_THRESHOLD = 25
ADX_RANGE_THRESHOLD = 20
ATR_VOLATILE_MULTIPLIER = 2.0
BB_WINDOW = 20

# CUSUM параметры
CUSUM_THRESHOLD = 0.03  # 3% кумулятивный сдвиг для срабатывания
CUSUM_DRIFT = 0.001     # Допустимый дрифт

# Параметры детекции смены
REGIME_WINDOW = 48          # Скользящее окно в часах (свечах)
REGIME_DOMINANCE = 0.60     # 60% для подтверждения нового режима
VOL_SHIFT_THRESHOLD = 1.5   # ATR(24h) / ATR(72h) > 1.5 = волатильность выросла


def compute_regime_for_row(
    adx: float,
    ema20: float,
    ema50: float,
    close: float,
    atr: float,
    atr_30d_mean: float,
    bb_upper: float,
    bb_lower: float,
    bb_width_shrinking: bool,
) -> str:
    """Определить режим рынка для одной свечи."""

    # Проверяем высокую волатильность (приоритет)
    if atr_30d_mean > 0 and atr > ATR_VOLATILE_MULTIPLIER * atr_30d_mean:
        return "volatile"

    # Трендовые режимы
    if not np.isnan(adx) and adx >= ADX_TREND_THRESHOLD:
        if ema20 > ema50 and close > ema20:
            return "trending_up"
        elif ema20 < ema50 and close < ema20:
            return "trending_down"

    # Боковик
    if not np.isnan(adx) and adx < ADX_RANGE_THRESHOLD:
        if bb_lower <= close <= bb_upper and bb_width_shrinking:
            return "ranging"

    # Переходный режим (не подходит ни под одну чёткую категорию)
    return "transition"


def detect_regimes(df: pd.DataFrame) -> pd.Series:
    """
    Определить режим рынка для каждой строки DataFrame.
    
    Ожидаемые колонки: close_price, high_price, low_price (как минимум).
    Всё остальное рассчитывается внутри.
    """
    import ta

    close = df["close_price"]
    high = df["high_price"]
    low = df["low_price"]

    # Индикаторы
    ema20 = close.ewm(span=20, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()

    # ADX
    try:
        adx_indicator = ta.trend.ADXIndicator(high, low, close, window=14)
        adx = adx_indicator.adx()
    except Exception:
        adx = pd.Series([np.nan] * len(df), index=df.index)

    # ATR
    tr = pd.DataFrame({
        "hl": high - low,
        "hc": (high - close.shift()).abs(),
        "lc": (low - close.shift()).abs(),
    }).max(axis=1)
    atr = tr.rolling(14, min_periods=1).mean()
    atr_30d = atr.rolling(30 * 24, min_periods=24).mean()  # 30 дней (часовые свечи)

    # Bollinger Bands
    bb_mid = close.rolling(BB_WINDOW).mean()
    bb_std = close.rolling(BB_WINDOW).std()
    bb_upper = bb_mid + 2 * bb_std
    bb_lower = bb_mid - 2 * bb_std
    bb_width = bb_upper - bb_lower
    bb_width_shrinking = bb_width < bb_width.rolling(10).mean()

    regimes = []
    for i in range(len(df)):
        regime = compute_regime_for_row(
            adx=adx.iloc[i] if i < len(adx) else np.nan,
            ema20=ema20.iloc[i],
            ema50=ema50.iloc[i],
            close=close.iloc[i],
            atr=atr.iloc[i],
            atr_30d_mean=atr_30d.iloc[i] if not np.isnan(atr_30d.iloc[i]) else atr.iloc[i],
            bb_upper=bb_upper.iloc[i] if not np.isnan(bb_upper.iloc[i]) else close.iloc[i] * 1.1,
            bb_lower=bb_lower.iloc[i] if not np.isnan(bb_lower.iloc[i]) else close.iloc[i] * 0.9,
            bb_width_shrinking=bool(bb_width_shrinking.iloc[i]) if not np.isnan(bb_width_shrinking.iloc[i]) else False,
        )
        regimes.append(regime)

    return pd.Series(regimes, index=df.index, name="regime")


def get_current_regime(df: pd.DataFrame) -> str:
    """Получить текущий режим рынка (по последним данным)."""
    if len(df) < 50:
        return "transition"

    regimes = detect_regimes(df.tail(REGIME_WINDOW + 50))  # +50 для прогрева индикаторов
    recent = regimes.tail(REGIME_WINDOW)

    # Доминирующий режим в окне
    counter = Counter(recent)
    most_common_regime, count = counter.most_common(1)[0]

    if count / len(recent) >= REGIME_DOMINANCE:
        return most_common_regime

    return "transition"


def _cusum_test(returns: np.ndarray, threshold: float = CUSUM_THRESHOLD, drift: float = CUSUM_DRIFT) -> dict:
    """
    CUSUM тест на сдвиг среднего доходности.
    
    Если кумулятивная сумма отклонений от среднего превышает threshold,
    фиксируем сдвиг (изменение рыночного поведения).
    """
    mean_return = returns.mean()

    # Верхний CUSUM (рост выше ожидаемого)
    s_pos = np.zeros(len(returns))
    # Нижний CUSUM (падение ниже ожидаемого)
    s_neg = np.zeros(len(returns))

    for i in range(1, len(returns)):
        s_pos[i] = max(0, s_pos[i - 1] + returns[i] - mean_return - drift)
        s_neg[i] = max(0, s_neg[i - 1] - returns[i] + mean_return - drift)

    triggered_up = np.any(s_pos > threshold)
    triggered_down = np.any(s_neg > threshold)

    return {
        "mean_shift_detected": triggered_up or triggered_down,
        "shift_up": bool(triggered_up),
        "shift_down": bool(triggered_down),
        "max_s_pos": float(s_pos.max()),
        "max_s_neg": float(s_neg.max()),
    }


def _volatility_shift_test(
    atr_recent: np.ndarray, atr_previous: np.ndarray
) -> dict:
    """
    Тест на смену волатильности: ATR последних 24ч vs предыдущих 72ч.
    """
    if len(atr_recent) == 0 or len(atr_previous) == 0:
        return {"volatility_shifted": False, "ratio": 1.0}

    mean_recent = np.nanmean(atr_recent)
    mean_previous = np.nanmean(atr_previous)

    if mean_previous <= 0:
        return {"volatility_shifted": False, "ratio": 1.0}

    ratio = mean_recent / mean_previous

    return {
        "volatility_shifted": ratio > VOL_SHIFT_THRESHOLD or ratio < (1 / VOL_SHIFT_THRESHOLD),
        "ratio": float(ratio),
        "direction": "up" if ratio > 1 else "down",
    }


def detect_regime_change(df: pd.DataFrame, previous_regime: Optional[str] = None) -> dict:
    """
    Комплексная детекция смены рыночного режима.
    
    Использует три метода:
    1. Скользящее окно режимов (ADX-based)
    2. CUSUM тест на returns
    3. Тест волатильности (ATR shift)
    
    Если 2 из 3 указывают на изменение — смена подтверждена.
    
    Возвращает:
        {
            "current_regime": str,
            "previous_regime": str | None,
            "regime_changed": bool,
            "confidence": float,  # 0-1 уверенность в смене
            "signals": {
                "window_based": bool,
                "cusum": bool,
                "volatility": bool,
            },
            "details": dict,
        }
    """
    if len(df) < REGIME_WINDOW + 100:
        return {
            "current_regime": "transition",
            "previous_regime": previous_regime,
            "regime_changed": False,
            "confidence": 0.0,
            "signals": {"window_based": False, "cusum": False, "volatility": False},
            "details": {"error": "Недостаточно данных"},
        }

    close = df["close_price"].values
    high = df["high_price"].values
    low = df["low_price"].values

    # 1. Текущий и предыдущий режим через окно
    regimes = detect_regimes(df)
    current_regime = get_current_regime(df)

    # Предыдущий режим — по первой половине окна
    half = REGIME_WINDOW // 2
    prev_window = regimes.iloc[-(REGIME_WINDOW + half):-REGIME_WINDOW]
    if len(prev_window) > 0:
        prev_counter = Counter(prev_window)
        detected_previous, _ = prev_counter.most_common(1)[0]
    else:
        detected_previous = previous_regime

    window_changed = (
        detected_previous is not None
        and current_regime != detected_previous
        and current_regime != "transition"
    )

    # 2. CUSUM тест
    returns = pd.Series(close).pct_change().dropna().values
    if len(returns) > REGIME_WINDOW:
        recent_returns = returns[-REGIME_WINDOW:]
        cusum_result = _cusum_test(recent_returns)
        cusum_changed = cusum_result["mean_shift_detected"]
    else:
        cusum_result = {"mean_shift_detected": False, "max_s_pos": 0, "max_s_neg": 0}
        cusum_changed = False

    # 3. Тест волатильности
    tr = np.maximum(
        high[1:] - low[1:],
        np.maximum(
            np.abs(high[1:] - close[:-1]),
            np.abs(low[1:] - close[:-1])
        )
    )
    atr_all = pd.Series(tr).rolling(14, min_periods=1).mean().values

    if len(atr_all) > 72:
        vol_result = _volatility_shift_test(
            atr_recent=atr_all[-24:],
            atr_previous=atr_all[-72:-24],
        )
        vol_changed = vol_result["volatility_shifted"]
    else:
        vol_result = {"volatility_shifted": False, "ratio": 1.0}
        vol_changed = False

    # Комбинированное решение: 2 из 3
    signals = [window_changed, cusum_changed, vol_changed]
    change_count = sum(signals)
    regime_changed = change_count >= 2

    confidence = change_count / 3.0

    result = {
        "current_regime": current_regime,
        "previous_regime": detected_previous or previous_regime,
        "regime_changed": regime_changed,
        "confidence": confidence,
        "signals": {
            "window_based": window_changed,
            "cusum": cusum_changed,
            "volatility": vol_changed,
        },
        "details": {
            "cusum": cusum_result,
            "volatility": vol_result,
            "regime_counts": dict(Counter(regimes.tail(REGIME_WINDOW))),
        },
    }

    if regime_changed:
        logger.warning(
            f"[REGIME] Смена режима: {detected_previous} -> {current_regime} "
            f"(уверенность: {confidence:.0%}, сигналы: window={window_changed}, "
            f"cusum={cusum_changed}, vol={vol_changed})"
        )

    return result
