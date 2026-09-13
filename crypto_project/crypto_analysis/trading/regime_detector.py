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

import numpy as np
import pandas as pd

from crypto_analysis.trading.strategy_config import (
    ADX_RANGE_THRESHOLD,
    ADX_TREND_THRESHOLD,
    ADX_WINDOW,
)
from crypto_analysis.trading.strategy_utils import (
    compute_adx_series,
    compute_atr_series,
    true_range,
)

logger = logging.getLogger(__name__)

# Пороги ADX импортируются из strategy_config — они общие с гридом.
ATR_VOLATILE_MULTIPLIER = 2.0  # ATR выше стольких средних ATR(30d) → volatile
BB_WINDOW = 20

# Все режимы, которые может вернуть detect_regimes
REGIMES = ("volatile", "trending_up", "trending_down", "ranging", "transition")

# CUSUM параметры
CUSUM_THRESHOLD = 0.03  # 3% кумулятивный сдвиг для срабатывания
CUSUM_DRIFT = 0.001  # Допустимый дрифт

# Параметры детекции смены
REGIME_WINDOW = 48  # Скользящее окно в часах (свечах)
REGIME_DOMINANCE = 0.60  # 60% для подтверждения нового режима
VOL_SHIFT_THRESHOLD = 1.5  # ATR(24h) / ATR(72h) > 1.5 = волатильность выросла


def normalize_regime_key(regime: str | None) -> str:
    """Привести имя режима к каноничному виду (нижний регистр, без пробелов).

    Ключи режимов приходят из разных источников (detect_regimes, старые строки
    CSV, ручные правки), а ищутся в словарях правил. Нормализация должна быть
    одна и та же при записи ключа и при поиске — иначе правило по режиму
    молча не находится, и фильтр становится мягче, чем задумано.
    """
    return str(regime or "").strip().lower()


def detect_regimes(df: pd.DataFrame) -> pd.Series:
    """
    Определить режим рынка для каждой строки DataFrame.

    Правила (проверяются в этом порядке, первый сработавший выигрывает):
      1. volatile      — ATR > ATR_VOLATILE_MULTIPLIER × ATR(30d)
      2. trending_up   — ADX >= ADX_TREND_THRESHOLD, EMA20 > EMA50, close > EMA20
      3. trending_down — ADX >= ADX_TREND_THRESHOLD, EMA20 < EMA50, close < EMA20
      4. ranging       — ADX < ADX_RANGE_THRESHOLD, close внутри BB, BB сужается
      5. transition    — всё остальное

    Ожидаемые колонки: close_price, high_price, low_price (как минимум).
    Всё остальное рассчитывается внутри.

    Реализация векторная (np.select): построчный цикл по .iloc убран —
    функция вызывается в живом цикле мониторинга на многолетней часовой
    истории. NaN в любом сравнении даёт False, как и в прежней скалярной
    версии с проверками np.isnan.
    """
    close = df["close_price"]
    high = df["high_price"]
    low = df["low_price"]

    # Индикаторы
    ema20 = close.ewm(span=20, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()

    # ADX и ATR — общие реализации из strategy_utils; окно ADX — именованное
    # ADX_WINDOW, а не литерал: с ним же сверяются пороги ниже.
    adx = compute_adx_series(df, window=ADX_WINDOW)
    atr = compute_atr_series(high, low, close, window=14)
    atr_30d = atr.rolling(30 * 24, min_periods=24).mean()  # 30 дней (часовые свечи)

    # Bollinger Bands
    bb_mid = close.rolling(BB_WINDOW).mean()
    bb_std = close.rolling(BB_WINDOW).std()
    bb_upper = bb_mid + 2 * bb_std
    bb_lower = bb_mid - 2 * bb_std
    bb_width = bb_upper - bb_lower
    bb_width_shrinking = bb_width < bb_width.rolling(10).mean()

    # Те же fallback-и, что и в скалярной версии
    atr_ref = atr_30d.fillna(atr)
    bb_up = bb_upper.fillna(close * 1.1)
    bb_lo = bb_lower.fillna(close * 0.9)
    shrinking = bb_width_shrinking.fillna(False).astype(bool)

    is_volatile = (atr_ref > 0) & (atr > ATR_VOLATILE_MULTIPLIER * atr_ref)
    trend = adx >= ADX_TREND_THRESHOLD
    is_up = trend & (ema20 > ema50) & (close > ema20)
    is_down = trend & (ema20 < ema50) & (close < ema20)
    is_range = (adx < ADX_RANGE_THRESHOLD) & (bb_lo <= close) & (close <= bb_up) & shrinking

    regimes = np.select(
        [is_volatile, is_up, is_down, is_range],
        ["volatile", "trending_up", "trending_down", "ranging"],
        default="transition",
    )
    return pd.Series(regimes, index=df.index, name="regime")


def _dominant_regime(regimes: pd.Series) -> str:
    """Доминирующий режим в окне REGIME_WINDOW или "transition"."""
    recent = regimes.tail(REGIME_WINDOW)
    if len(recent) == 0:
        return "transition"
    most_common_regime, count = Counter(recent).most_common(1)[0]
    if count / len(recent) >= REGIME_DOMINANCE:
        return str(most_common_regime)
    return "transition"


def get_current_regime(df: pd.DataFrame) -> str:
    """Получить текущий режим рынка (по последним данным)."""
    if len(df) < 50:
        return "transition"

    regimes = detect_regimes(df.tail(REGIME_WINDOW + 50))  # +50 для прогрева индикаторов
    return _dominant_regime(regimes)


def _cusum_test(
    returns: np.ndarray, threshold: float = CUSUM_THRESHOLD, drift: float = CUSUM_DRIFT
) -> dict:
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


def _volatility_shift_test(atr_recent: np.ndarray, atr_previous: np.ndarray) -> dict:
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


def detect_regime_change(df: pd.DataFrame, previous_regime: str | None = None) -> dict:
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

    # 1. Текущий и предыдущий режим через окно.
    # Ряд режимов считается ОДИН раз: раньше здесь вызывался ещё и
    # get_current_regime(df), который пересчитывал detect_regimes на хвосте.
    regimes = detect_regimes(df)
    current_regime = _dominant_regime(regimes)

    # Предыдущий режим — по первой половине окна
    half = REGIME_WINDOW // 2
    prev_window = regimes.iloc[-(REGIME_WINDOW + half) : -REGIME_WINDOW]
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
    # True Range — общая формула из strategy_utils (здесь лежала её четвёртая
    # копия, записанная через np.maximum). ПЕРВЫЙ бар отбрасывается намеренно:
    # у него нет предыдущего close, и прежняя numpy-версия его не считала.
    # Поэтому длина ряда и все значения совпадают с ней бит-в-бит, а вместе с
    # ними — граница `len(atr_all) > 72` и хвостовые срезы ниже.
    tr = true_range(df["high_price"], df["low_price"], df["close_price"]).to_numpy()[1:]
    atr_all = pd.Series(tr).rolling(14, min_periods=1).mean().to_numpy()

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
