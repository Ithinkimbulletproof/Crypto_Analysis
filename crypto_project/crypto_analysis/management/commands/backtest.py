import logging
import time
from django.core.management.base import BaseCommand
import pandas as pd
import numpy as np
import os
from collections import defaultdict
import traceback

from crypto_analysis.ml_models.predictions import (
    load_model_and_transformer,
    make_predictions,
    precompute_signals_bulk,
)

# --- Константы для бэктестирования (Bybit Futures) ---
# Комиссии Bybit:
MAKER_FEE = 0.0001  # 0.01% для лимитных ордеров (maker)
TAKER_FEE = 0.0006  # 0.06% для рыночных ордеров (taker)
USE_MAKER_ORDERS = False  # False = Market ордера (taker), как в live_monitor
DEFAULT_SLIPPAGE = 0.0002  # 0.02% проскальзывание (минимальное для лимитных ордеров)
FUNDING_RATE = 0.0001  # 0.01% каждые 8 часов (среднее значение, может быть +/-)
FUNDING_INTERVAL_HOURS = 8  # Funding rate каждые 8 часов

DEFAULT_LOOKBACK = 48
POSITION_SIZE = 0.10  # 10% от баланса на сделку
MODEL_DIR = "models"

# Дополнительные фильтры
COOLDOWN_AFTER_LOSS = 0  # 0 = без паузы. Кулдаун 2 ухудшал результат (пропуск прибыльных входов после убытка).
CONSECUTIVE_SIGNALS_REQUIRED = 1  # Требовать N одинаковых сигналов подряд для входа (1 = без подтверждения)

# Максимальное время удержания (по результатам бэктеста: прибыльные закрываются быстрее)
MAX_HOLDING_PERIODS = {
    "1h": 12,   # 12 ч (бэктест: прибыльные ~10 баров)
    "24h": 36,  # 36 баров. Сокращение до 24 ухудшало результат (TIMEOUT WR 73% → 58%).
}

# Для 1h и 24h не входить по слабому сигналу (1 модель)
# 1h: weak даёт 1496 сделок с WR 40.3%, avg PnL -0.16% → отключаем weak
MIN_STRENGTH_FOR_1H = ("strong", "very_strong")
MIN_STRENGTH_FOR_24H = ("strong", "very_strong")
# На 24h SHORT точность 37.8% — требуем very_strong для SHORT
MIN_STRENGTH_FOR_SHORT_24H = ("very_strong",)

# --- Per-currency фильтры для бэктеста ---
# Каждый ключ — currency, внутри — dict по horizon с параметрами:
#   hmm_states: list допустимых HMM-режимов (None = все кроме заблокированных)
#   min_adx: минимальный ADX для входа (None = нет ограничения)
# BTC_USDT 1h: medium-vol (HMM=1) + ADX>40 по результатам бэктеста (+8.43%)
# Новые монеты стартуют без дополнительных фильтров (только strong + HMM block state 0)
BACKTEST_FILTERS = {
    "BTC_USDT": {
        "1h": {"hmm_states": [1], "min_adx": 40},
        "24h": {},
    },
    # Новые пары — без дополнительных фильтров, подберём после бэктеста
    "ETH_USDT": {"1h": {}, "24h": {}},
    "BNB_USDT": {"1h": {}, "24h": {}},
    "ADA_USDT": {"1h": {}, "24h": {}},
    "SOL_USDT": {"1h": {}, "24h": {}},
    "XRP_USDT": {"1h": {}, "24h": {}},
}


# --- Адаптивные SL/TP множители (ATR-based) ---
# TP > SL для положительного R/R при ~50% WR
ADAPTIVE_SL_MULTIPLIERS = {
    "weak": 1.0,
    "strong": 1.5,
    "very_strong": 2.0,
}
ADAPTIVE_TP_MULTIPLIERS = {
    "weak": 1.5,
    "strong": 2.5,
    "very_strong": 3.0,
}
# Границы безопасности для адаптивных SL/TP
ADAPTIVE_SL_MIN = 0.005   # 0.5%
ADAPTIVE_SL_MAX = 0.05    # 5%
ADAPTIVE_TP_MIN = 0.003   # 0.3%
ADAPTIVE_TP_MAX = 0.08    # 8%


def run_single_backtest(currency, horizon, lookback, verbose=False):
    """
    Бэктест под стратегию ручного управления фьючерсами:
    - Получаем сигнал LONG/SHORT
    - Открываем позицию с адаптивными SL/TP (ATR × множитель)
    - Держим до SL или TP (или максимум N свечей)
    - Закрываем и фиксируем результат
    """
    # --- Загрузка данных ---
    history_file = os.path.join("data_exports", f"unified_data_{currency}.csv")
    if not os.path.exists(history_file):
        logging.error(f"Файл с данными не найден: {history_file}")
        return

    history = pd.read_csv(history_file)
    if np.issubdtype(history["date"].dtype, np.number):
        history["date"] = pd.to_datetime(history["date"], unit="s")
    else:
        history["date"] = pd.to_datetime(history["date"])
        
    if len(history) < lookback:
        logging.warning(f"Недостаточно данных для бэктеста {currency}")
        return

    # --- Загрузка моделей ---
    try:
        models, transformers = load_model_and_transformer(currency, horizon=horizon)
    except Exception as e:
        logging.error(f"Не удалось загрузить модели для {currency} ({horizon}): {e}")
        return

    # --- Инициализация ---
    max_holding_period = MAX_HOLDING_PERIODS.get(horizon, 24)
    balance = 1.0
    position = None
    entry_price = 0
    entry_idx = 0
    trades = []
    equity_curve = []
    
    # Дополнительные фильтры
    cooldown_until = 0  # Индекс, до которого не торгуем (после убытка)
    last_signals = []  # Последние N сигналов для проверки последовательности

    # Счётчики для verbose (почему нет входа)
    skip_atr = 0
    skip_hold = 0
    skip_consecutive = 0
    
    # Предвычисление ATR для всего датасета (ускорение)
    high_low = history["high_price"] - history["low_price"]
    high_close = np.abs(history["high_price"] - history["close_price"].shift())
    low_close = np.abs(history["low_price"] - history["close_price"].shift())
    tr = pd.DataFrame({"hl": high_low, "hc": high_close, "lc": low_close}).max(axis=1)
    atr_series = tr.rolling(14, min_periods=1).mean()  # Предвычисленный ATR для всех точек
    
    # Предвычисление ADX для всего датасета (ускорение)
    try:
        import ta
        adx_indicator = ta.trend.ADXIndicator(
            history['high_price'], history['low_price'], history['close_price'], window=14
        )
        adx_series = adx_indicator.adx()
    except Exception:
        adx_series = pd.Series([30.0] * len(history))  # Если ошибка, считаем что тренд есть (>= 25)

    # Предвычисление rolling volatility для circuit breaker
    # Если rolling vol за 5 баров > 3× исторической средней — не входим (экстрим: FTX и т.д.)
    returns_series = history['close_price'].pct_change()
    CIRCUIT_BREAKER_WINDOW = 5
    CIRCUIT_BREAKER_MULT = 3.0
    rolling_vol_cb = returns_series.rolling(CIRCUIT_BREAKER_WINDOW, min_periods=1).std()
    expanding_vol_cb = returns_series.expanding(min_periods=CIRCUIT_BREAKER_WINDOW).std()

    # --- Предвычисление ВСЕХ сигналов разом (основное ускорение) ---
    logging.info("  Предвычисление сигналов для всего датасета...")
    precomp_start = time.time()
    signals_df = precompute_signals_bulk(
        history, models, transformers,
        horizon=horizon, currency=currency, lookback=lookback,
        adx_series=adx_series
    )
    precomp_elapsed = time.time() - precomp_start
    logging.info(f"  Предвычисление завершено за {precomp_elapsed:.1f}с")

    total_iterations = len(history) - lookback - max_holding_period
    start_time = time.time()
    last_log_time = start_time
    last_log_pct = -1
    
    # --- Основной цикл ---
    i = lookback
    while i < len(history) - max_holding_period:
        current_iteration = i - lookback + 1
        progress_pct = (current_iteration / total_iterations) * 100
        
        # Логирование прогресса каждые 10%
        current_time = time.time()
        should_log = (int(progress_pct) // 10 > int(last_log_pct) // 10) or (current_time - last_log_time) >= 60
        
        if should_log:
            elapsed_time = current_time - start_time
            if current_iteration > 0:
                avg_time_per_iter = elapsed_time / current_iteration
                remaining_iterations = total_iterations - current_iteration
                eta_seconds = avg_time_per_iter * remaining_iterations
                logging.info(f"  Прогресс: {progress_pct:.1f}% | "
                           f"Время: {int(elapsed_time//60)}м {int(elapsed_time%60)}с | "
                           f"ETA: {int(eta_seconds//60)}м {int(eta_seconds%60)}с | "
                           f"Сделок: {len(trades)} | Баланс: {balance:.4f}")
            if verbose and current_iteration > 0:
                total_iters = i - lookback + 1
                logging.info(f"  [verbose] Пропуски: ATR={skip_atr}, HOLD={skip_hold}, consec={skip_consecutive} (итераций без позиции: {total_iters})")
            last_log_time = current_time
            last_log_pct = progress_pct
        
        current_price = history["close_price"].iloc[i]
        current_date = history["date"].iloc[i]

        # Если нет позиции — ищем сигнал
        if position is None:
            # Проверка cooldown (пауза после убыточной сделки)
            if i < cooldown_until:
                i += 1
                continue
            
            # Фильтр волатильности (ATR) - используем предвычисленное значение
            atr = atr_series.iloc[i]
            
            # Расчет порога входа: комиссии + проскальзывание
            estimated_fee = (MAKER_FEE if USE_MAKER_ORDERS else TAKER_FEE) * 2
            breakeven_move = current_price * (estimated_fee + 2 * DEFAULT_SLIPPAGE)
            
            # Требуем ATR >= 2x расходов (смягчено с 3x)
            min_volatility = breakeven_move * 2.0
            
            if pd.isna(atr) or atr < min_volatility:
                last_signals = []  # Сбрасываем при низкой волатильности
                skip_atr += 1
                i += 1
                continue

            # Circuit breaker: не входим при экстремальной волатильности (FTX-подобные события)
            cur_rolling_vol = rolling_vol_cb.iloc[i]
            cur_hist_vol = expanding_vol_cb.iloc[i]
            if not pd.isna(cur_rolling_vol) and not pd.isna(cur_hist_vol) and cur_hist_vol > 0:
                if cur_rolling_vol > CIRCUIT_BREAKER_MULT * cur_hist_vol:
                    skip_atr += 1
                    i += 1
                    continue

            # Берём предвычисленный сигнал
            row = signals_df.iloc[i]
            signal = row["signal"]
            confidence = row["confidence"]
            signal_strength = row["signal_strength"]
            entry_adx = row["adx_value"]
            entry_proba_long = row.get("proba_long", 0)
            entry_proba_hold = row.get("proba_hold", 0)
            entry_proba_short = row.get("proba_short", 0)
            entry_xgb_pred = row.get("xgb_pred", "HOLD")
            entry_lgb_pred = row.get("lgb_pred", "HOLD")
            entry_catboost_pred = row.get("catboost_pred", "HOLD")
            entry_hmm_state = int(row.get("hmm_state", -1))
            
            # Проверка последовательных сигналов
            if signal in ["LONG", "SHORT"]:
                last_signals.append(signal)
                # Оставляем только последние N сигналов
                if len(last_signals) > CONSECUTIVE_SIGNALS_REQUIRED:
                    last_signals = last_signals[-CONSECUTIVE_SIGNALS_REQUIRED:]
                
                # Проверяем, что все последние N сигналов одинаковые
                if len(last_signals) < CONSECUTIVE_SIGNALS_REQUIRED:
                    skip_consecutive += 1
                    i += 1
                    continue
                if not all(s == signal for s in last_signals):
                    skip_consecutive += 1
                    i += 1
                    continue
                # Сигнал подтверждён!
            else:
                last_signals = []
                skip_hold += 1

            # Не входим по слабому сигналу (1 модель): на 1h и 24h weak даёт отрицательный avg PnL
            min_strength = MIN_STRENGTH_FOR_1H if horizon == "1h" else MIN_STRENGTH_FOR_24H
            if signal in ["LONG", "SHORT"] and signal_strength not in min_strength:
                skip_hold += 1
                i += 1
                continue

            # Для 24h SHORT требуем very_strong (точность SHORT 37.8% — хуже случайного)
            if signal == "SHORT" and horizon == "24h" and signal_strength not in MIN_STRENGTH_FOR_SHORT_24H:
                skip_hold += 1
                i += 1
                continue

            # Фильтр уверенности для «сильных» сигналов на 24h:
            # «сильный» (2 модели) на 24h в среднем −0.20%, но при proba >= 0.28 результат лучше
            MIN_PROBA_FOR_STRONG_24H = 0.28
            if signal in ["LONG", "SHORT"] and horizon == "24h" and signal_strength == "strong":
                sig_proba = entry_proba_long if signal == "LONG" else entry_proba_short
                if sig_proba < MIN_PROBA_FOR_STRONG_24H:
                    skip_hold += 1
                    i += 1
                    continue

            # Per-currency фильтр (HMM state + ADX) из BACKTEST_FILTERS
            if signal in ["LONG", "SHORT"]:
                currency_filters = BACKTEST_FILTERS.get(currency, {}).get(horizon, {})
                allowed_hmm = currency_filters.get("hmm_states")  # None = без ограничения
                min_adx_filter = currency_filters.get("min_adx")  # None = без ограничения
                if allowed_hmm is not None and entry_hmm_state not in allowed_hmm:
                    skip_hold += 1
                    i += 1
                    continue
                if min_adx_filter is not None:
                    adx_ok = (entry_adx is not None and not pd.isna(entry_adx) and float(entry_adx) > min_adx_filter)
                    if not adx_ok:
                        skip_hold += 1
                        i += 1
                        continue

            if signal in ["LONG", "SHORT"]:
                position = signal
                # Комиссия при входе (maker для лимитных, taker для рыночных)
                entry_fee = MAKER_FEE if USE_MAKER_ORDERS else TAKER_FEE
                entry_price = current_price * (1 + DEFAULT_SLIPPAGE if signal == "LONG" else 1 - DEFAULT_SLIPPAGE)
                entry_idx = i
                entry_date = current_date
                entry_confidence = confidence
                entry_signal_strength = signal_strength  # Сохраняем силу сигнала
                entry_adx_value = entry_adx  # Сохраняем ADX
                entry_fee_rate = entry_fee
                
                # Адаптивный SL/TP через ATR × множитель (зависит от силы сигнала)
                current_atr = atr_series.iloc[i]
                if pd.isna(current_atr) or current_atr <= 0:
                    current_atr = atr_series.iloc[max(0, i-1)]
                
                sl_mult = ADAPTIVE_SL_MULTIPLIERS.get(signal_strength, 2.0)
                tp_mult = ADAPTIVE_TP_MULTIPLIERS.get(signal_strength, 1.5)
                
                sl_from_atr = (current_atr * sl_mult) / current_price
                tp_from_atr = (current_atr * tp_mult) / current_price
                
                stop_loss_pct = max(ADAPTIVE_SL_MIN, min(ADAPTIVE_SL_MAX, sl_from_atr))
                take_profit_pct = max(ADAPTIVE_TP_MIN, min(ADAPTIVE_TP_MAX, tp_from_atr))
                
                # Установка SL/TP уровней
                if position == "LONG":
                    stop_loss_price = entry_price * (1 - stop_loss_pct)
                    take_profit_price = entry_price * (1 + take_profit_pct)
                else:  # SHORT
                    stop_loss_price = entry_price * (1 + stop_loss_pct)
                    take_profit_price = entry_price * (1 - take_profit_pct)
            
            i += 1
        
        else:
            # Есть позиция — проверяем SL/TP и время
            bars_held = i - entry_idx
            should_close = False
            exit_reason = None
            exit_price = None
            
            # Проверка SL/TP по high/low (внутри свечи, как на бирже)
            candle_high = history["high_price"].iloc[i]
            candle_low = history["low_price"].iloc[i]

            # Трейлинг стоп ОТКЛЮЧЁН:
            # На таймфрейме 24h (дневные свечи) подтяжка SL к безубытку при 50% до TP
            # приводит к массовому закрытию по SL после нормальных откатов.
            # Средний выигрыш падает с +2.23% до +0.89%, 96% сделок закрываются по SL.
            # Для крипто-фьючерсов с высокой волатильностью фиксированный SL/TP лучше.

            if position == "LONG":
                if candle_low <= stop_loss_price:
                    should_close = True
                    exit_reason = "SL"
                    exit_price = stop_loss_price * (1 - DEFAULT_SLIPPAGE)
                elif candle_high >= take_profit_price:
                    should_close = True
                    exit_reason = "TP"
                    exit_price = take_profit_price * (1 - DEFAULT_SLIPPAGE)
            else:  # SHORT
                if candle_high >= stop_loss_price:
                    should_close = True
                    exit_reason = "SL"
                    exit_price = stop_loss_price * (1 + DEFAULT_SLIPPAGE)
                elif candle_low <= take_profit_price:
                    should_close = True
                    exit_reason = "TP"
                    exit_price = take_profit_price * (1 + DEFAULT_SLIPPAGE)
            
            # Если максимальное время истекло, закрываем по текущей цене (таймаут)
            if not should_close and bars_held >= max_holding_period:
                should_close = True
                exit_reason = "TIMEOUT"
                exit_price = current_price * (1 - DEFAULT_SLIPPAGE if position == "LONG" else 1 + DEFAULT_SLIPPAGE)
            
            if should_close:
                # Комиссия при выходе (обычно taker при закрытии по SL/TP, но можно и maker)
                exit_fee = TAKER_FEE if exit_reason in ["SL", "TP"] else (MAKER_FEE if USE_MAKER_ORDERS else TAKER_FEE)
                
                # Расчет P&L
                if position == "LONG":
                    pnl_pct = (exit_price - entry_price) / entry_price
                else:  # SHORT
                    pnl_pct = (entry_price - exit_price) / entry_price
                
                # Комиссии Bybit (вход + выход)
                pnl_pct -= (entry_fee_rate + exit_fee)
                
                # Funding rate (каждые 8 часов)
                # Предполагаем, что каждая свеча = 1 час для 1h, или 24 часа для 24h
                hours_held = bars_held * (1 if horizon == "1h" else 24)
                funding_periods = int(hours_held / FUNDING_INTERVAL_HOURS)
                
                if funding_periods > 0:
                    # Funding rate: LONG платит, SHORT получает (или наоборот, зависит от знака)
                    # Для простоты используем среднее значение 0.01%
                    funding_cost = funding_periods * FUNDING_RATE
                    # Если LONG и funding положительный - платим, если SHORT - получаем
                    # Упрощенно: LONG всегда платит funding
                    if position == "LONG":
                        pnl_pct -= funding_cost
                    else:  # SHORT
                        pnl_pct += funding_cost  # SHORT получает funding
                
                # Обновление баланса
                trade_size = balance * POSITION_SIZE
                balance += pnl_pct * trade_size
                
                # Фактическое движение цены в направлении сигнала
                if position == "LONG":
                    actual_move_pct = (exit_price - entry_price) / entry_price * 100
                else:
                    actual_move_pct = (entry_price - exit_price) / entry_price * 100

                trades.append({
                    "entry_time": entry_date,
                    "exit_time": current_date,
                    "type": position,
                    "entry_price": entry_price,
                    "exit_price": exit_price,
                    "pnl_pct": pnl_pct * 100,
                    "actual_move_pct": actual_move_pct,
                    "confidence": entry_confidence,
                    "signal_strength": entry_signal_strength,
                    "adx": entry_adx_value,
                    "bars_held": bars_held,
                    "exit_reason": exit_reason,
                    "sl_pct": stop_loss_pct * 100,
                    "tp_pct": take_profit_pct * 100,
                    "proba_long": entry_proba_long,
                    "proba_hold": entry_proba_hold,
                    "proba_short": entry_proba_short,
                    "xgb_pred": entry_xgb_pred,
                    "lgb_pred": entry_lgb_pred,
                    "catboost_pred": entry_catboost_pred,
                    "hmm_state": entry_hmm_state,
                })
                
                # Cooldown после убыточной сделки
                if pnl_pct < 0:
                    cooldown_until = i + COOLDOWN_AFTER_LOSS
                
                # Сброс счётчика последовательных сигналов
                last_signals = []
                position = None
            
            i += 1
        
        equity_curve.append({"date": current_date, "balance": balance})

    # --- Закрытие последней позиции ---
    if position is not None:
        # Проверяем SL/TP на оставшихся свечах
        exit_idx = entry_idx + 1
        exit_reason = "TIME"
        exit_price = None
        
        while exit_idx < len(history):
            check_high = history["high_price"].iloc[exit_idx]
            check_low = history["low_price"].iloc[exit_idx]
            check_close = history["close_price"].iloc[exit_idx]

            if position == "LONG":
                if check_low <= stop_loss_price:
                    exit_reason = "SL"
                    exit_price = stop_loss_price * (1 - DEFAULT_SLIPPAGE)
                    break
                elif check_high >= take_profit_price:
                    exit_reason = "TP"
                    exit_price = take_profit_price * (1 - DEFAULT_SLIPPAGE)
                    break
            else:  # SHORT
                if check_high >= stop_loss_price:
                    exit_reason = "SL"
                    exit_price = stop_loss_price * (1 + DEFAULT_SLIPPAGE)
                    break
                elif check_low <= take_profit_price:
                    exit_reason = "TP"
                    exit_price = take_profit_price * (1 + DEFAULT_SLIPPAGE)
                    break

            # Если достигли максимального времени удержания
            if exit_idx - entry_idx >= max_holding_period:
                exit_price = check_close * (1 - DEFAULT_SLIPPAGE if position == "LONG" else 1 + DEFAULT_SLIPPAGE)
                break

            exit_idx += 1
        
        # Если не закрыли выше, закрываем по последней цене
        if exit_price is None:
            exit_idx = len(history) - 1
            exit_price = history["close_price"].iloc[exit_idx] * (1 - DEFAULT_SLIPPAGE if position == "LONG" else 1 + DEFAULT_SLIPPAGE)
        
        # Комиссия при выходе
        exit_fee = TAKER_FEE if exit_reason in ["SL", "TP"] else (MAKER_FEE if USE_MAKER_ORDERS else TAKER_FEE)
        
        if position == "LONG":
            pnl_pct = (exit_price - entry_price) / entry_price
        else:
            pnl_pct = (entry_price - exit_price) / entry_price
        
        # Комиссии Bybit
        pnl_pct -= (entry_fee_rate + exit_fee)
        
        # Funding rate
        bars_held = exit_idx - entry_idx
        hours_held = bars_held * (1 if horizon == "1h" else 24)
        funding_periods = int(hours_held / FUNDING_INTERVAL_HOURS)
        if funding_periods > 0:
            funding_cost = funding_periods * FUNDING_RATE
            if position == "LONG":
                pnl_pct -= funding_cost
            else:
                pnl_pct += funding_cost
        
        trade_size = balance * POSITION_SIZE
        balance += pnl_pct * trade_size
        
        if position == "LONG":
            actual_move_pct = (exit_price - entry_price) / entry_price * 100
        else:
            actual_move_pct = (entry_price - exit_price) / entry_price * 100

        trades.append({
            "entry_time": entry_date,
            "exit_time": history["date"].iloc[exit_idx],
            "type": position,
            "entry_price": entry_price,
            "exit_price": exit_price,
            "pnl_pct": pnl_pct * 100,
            "actual_move_pct": actual_move_pct,
            "confidence": entry_confidence,
            "signal_strength": entry_signal_strength,
            "adx": entry_adx_value,
            "bars_held": exit_idx - entry_idx,
            "exit_reason": exit_reason,
            "sl_pct": stop_loss_pct * 100 if 'stop_loss_pct' in dir() else 0,
            "tp_pct": take_profit_pct * 100 if 'take_profit_pct' in dir() else 0,
            "proba_long": entry_proba_long if 'entry_proba_long' in dir() else 0,
            "proba_hold": entry_proba_hold if 'entry_proba_hold' in dir() else 0,
            "proba_short": entry_proba_short if 'entry_proba_short' in dir() else 0,
            "xgb_pred": entry_xgb_pred if 'entry_xgb_pred' in dir() else "HOLD",
            "lgb_pred": entry_lgb_pred if 'entry_lgb_pred' in dir() else "HOLD",
            "catboost_pred": entry_catboost_pred if 'entry_catboost_pred' in dir() else "HOLD",
            "hmm_state": entry_hmm_state if 'entry_hmm_state' in dir() else -1,
        })

    # --- Статистика ---
    trades_df = pd.DataFrame(trades)
    equity_df = pd.DataFrame(equity_curve)

    if verbose:
        total_no_position = skip_atr + skip_hold + skip_consecutive
        logging.info(f"  [verbose] Итого пропусков: ATR={skip_atr}, HOLD={skip_hold}, consec={skip_consecutive} (всего итераций без позиции: {total_no_position})")
    
    if len(trades_df) == 0:
        logging.warning("Нет сделок для анализа")
        return
    
    total_return = (balance - 1.0) * 100
    max_drawdown = ((equity_df["balance"].cummax() - equity_df["balance"]).max() / 
                    equity_df["balance"].cummax().max()) * 100
    num_trades = len(trades_df)
    win_rate = (trades_df["pnl_pct"] > 0).mean() * 100
    
    # Дополнительная статистика
    avg_win = trades_df[trades_df["pnl_pct"] > 0]["pnl_pct"].mean() if (trades_df["pnl_pct"] > 0).any() else 0
    avg_loss = trades_df[trades_df["pnl_pct"] < 0]["pnl_pct"].mean() if (trades_df["pnl_pct"] < 0).any() else 0
    
    long_trades = trades_df[trades_df["type"] == "LONG"]
    short_trades = trades_df[trades_df["type"] == "SHORT"]
    long_winrate = (long_trades["pnl_pct"] > 0).mean() * 100 if len(long_trades) > 0 else 0
    short_winrate = (short_trades["pnl_pct"] > 0).mean() * 100 if len(short_trades) > 0 else 0
    
    # Статистика по причинам закрытия
    sl_trades = trades_df[trades_df["exit_reason"] == "SL"]
    tp_trades = trades_df[trades_df["exit_reason"] == "TP"]
    time_trades = trades_df[trades_df["exit_reason"] == "TIME"]
    
    logging.info(f"\n{'='*50}")
    logging.info(f"📊 РЕЗУЛЬТАТЫ {currency} ({horizon}) [ADAPTIVE ATR]")
    logging.info(f"{'='*50}")
    logging.info(f"Условия Bybit:")
    logging.info(f"  Комиссия: {'Maker' if USE_MAKER_ORDERS else 'Taker'} ({MAKER_FEE*100 if USE_MAKER_ORDERS else TAKER_FEE*100:.2f}% вход, {TAKER_FEE*100:.2f}% выход)")
    logging.info(f"  Funding: {FUNDING_RATE*100:.3f}% каждые {FUNDING_INTERVAL_HOURS}ч")
    logging.info(f"  SL/TP: АДАПТИВНЫЙ (ATR × множитель, границы SL={ADAPTIVE_SL_MIN*100:.1f}%-{ADAPTIVE_SL_MAX*100:.1f}%, TP={ADAPTIVE_TP_MIN*100:.1f}%-{ADAPTIVE_TP_MAX*100:.1f}%)")
    logging.info(f"{'='*50}")
    logging.info(f"Общий доход:     {total_return:+.2f}%")
    logging.info(f"Макс. просадка:  {max_drawdown:.2f}%")
    logging.info(f"Всего сделок:    {num_trades}")
    logging.info(f"Win Rate:        {win_rate:.1f}%")
    logging.info(f"Средний выигрыш: {avg_win:+.2f}%")
    logging.info(f"Средний проигрыш:{avg_loss:+.2f}%")
    logging.info(f"")
    logging.info(f"По типам:")
    logging.info(f"  LONG:  {len(long_trades)} сделок, WR={long_winrate:.1f}%")
    logging.info(f"  SHORT: {len(short_trades)} сделок, WR={short_winrate:.1f}%")
    logging.info(f"")
    
    # Статистика по силе сигналов
    weak_trades = trades_df[trades_df["signal_strength"] == "weak"]
    strong_trades = trades_df[trades_df["signal_strength"] == "strong"]
    very_strong_trades = trades_df[trades_df["signal_strength"] == "very_strong"]
    
    weak_winrate = (weak_trades["pnl_pct"] > 0).mean() * 100 if len(weak_trades) > 0 else 0
    strong_winrate = (strong_trades["pnl_pct"] > 0).mean() * 100 if len(strong_trades) > 0 else 0
    very_strong_winrate = (very_strong_trades["pnl_pct"] > 0).mean() * 100 if len(very_strong_trades) > 0 else 0
    
    weak_avg_pnl = weak_trades["pnl_pct"].mean() if len(weak_trades) > 0 else 0
    strong_avg_pnl = strong_trades["pnl_pct"].mean() if len(strong_trades) > 0 else 0
    very_strong_avg_pnl = very_strong_trades["pnl_pct"].mean() if len(very_strong_trades) > 0 else 0
    
    # Среднее время удержания по силе сигнала
    weak_avg_bars = weak_trades["bars_held"].mean() if len(weak_trades) > 0 else 0
    strong_avg_bars = strong_trades["bars_held"].mean() if len(strong_trades) > 0 else 0
    very_strong_avg_bars = very_strong_trades["bars_held"].mean() if len(very_strong_trades) > 0 else 0
    
    logging.info(f"По силе сигналов:")
    logging.info(f"  Слабый (1 модель):        {len(weak_trades):3d} сделок, WR={weak_winrate:5.1f}%, Avg PnL={weak_avg_pnl:+.2f}%, Avg Bars={weak_avg_bars:.1f}")
    logging.info(f"  Сильный (2 модели):       {len(strong_trades):3d} сделок, WR={strong_winrate:5.1f}%, Avg PnL={strong_avg_pnl:+.2f}%, Avg Bars={strong_avg_bars:.1f}")
    logging.info(f"  Очень сильный (3 модели): {len(very_strong_trades):3d} сделок, WR={very_strong_winrate:5.1f}%, Avg PnL={very_strong_avg_pnl:+.2f}%, Avg Bars={very_strong_avg_bars:.1f}")
    logging.info(f"")
    
    # Статистика по причинам закрытия с PnL
    timeout_trades = trades_df[trades_df["exit_reason"] == "TIMEOUT"]
    sl_avg_pnl = sl_trades["pnl_pct"].mean() if len(sl_trades) > 0 else 0
    tp_avg_pnl = tp_trades["pnl_pct"].mean() if len(tp_trades) > 0 else 0
    timeout_avg_pnl = timeout_trades["pnl_pct"].mean() if len(timeout_trades) > 0 else 0
    timeout_winrate = (timeout_trades["pnl_pct"] > 0).mean() * 100 if len(timeout_trades) > 0 else 0
    
    logging.info(f"По причинам закрытия:")
    logging.info(f"  SL:      {len(sl_trades):3d} ({len(sl_trades)/num_trades*100:5.1f}%), Avg PnL={sl_avg_pnl:+.2f}%")
    logging.info(f"  TP:      {len(tp_trades):3d} ({len(tp_trades)/num_trades*100:5.1f}%), Avg PnL={tp_avg_pnl:+.2f}%")
    logging.info(f"  TIMEOUT: {len(timeout_trades):3d} ({len(timeout_trades)/num_trades*100:5.1f}%), Avg PnL={timeout_avg_pnl:+.2f}%, WR={timeout_winrate:.1f}%")
    logging.info(f"")
    
    # Анализ TIMEOUT сделок — можно ли улучшить?
    if len(timeout_trades) > 0:
        timeout_positive = timeout_trades[timeout_trades["pnl_pct"] > 0]
        timeout_negative = timeout_trades[timeout_trades["pnl_pct"] < 0]
        
        if len(timeout_positive) > 0:
            timeout_pos_avg = timeout_positive["pnl_pct"].mean()
            timeout_pos_max = timeout_positive["pnl_pct"].max()
        else:
            timeout_pos_avg = 0
            timeout_pos_max = 0
            
        if len(timeout_negative) > 0:
            timeout_neg_avg = timeout_negative["pnl_pct"].mean()
            timeout_neg_min = timeout_negative["pnl_pct"].min()
        else:
            timeout_neg_avg = 0
            timeout_neg_min = 0
        
        logging.info(f"Анализ TIMEOUT сделок:")
        logging.info(f"  Прибыльные: {len(timeout_positive)} (avg={timeout_pos_avg:+.2f}%, max={timeout_pos_max:+.2f}%)")
        logging.info(f"  Убыточные:  {len(timeout_negative)} (avg={timeout_neg_avg:+.2f}%, min={timeout_neg_min:+.2f}%)")
        
        # Рекомендации
        avg_tp = trades_df["tp_pct"].mean() if "tp_pct" in trades_df.columns else 1.5
        avg_sl = trades_df["sl_pct"].mean() if "sl_pct" in trades_df.columns else 2.0
        if timeout_pos_avg > avg_tp:
            logging.info(f"  💡 Рекомендация: Увеличить TP или время удержания (прибыльные TIMEOUT > среднего TP)")
        if abs(timeout_neg_avg) > avg_sl and len(timeout_negative) > len(timeout_positive):
            logging.info(f"  💡 Рекомендация: Уменьшить SL или время удержания (убытки накапливаются)")
    
    logging.info(f"")
    
    # Статистика по времени удержания
    avg_bars_all = trades_df["bars_held"].mean()
    avg_bars_winners = trades_df[trades_df["pnl_pct"] > 0]["bars_held"].mean() if (trades_df["pnl_pct"] > 0).any() else 0
    avg_bars_losers = trades_df[trades_df["pnl_pct"] < 0]["bars_held"].mean() if (trades_df["pnl_pct"] < 0).any() else 0
    
    logging.info(f"Время удержания (свечей):")
    logging.info(f"  Все сделки:   {avg_bars_all:.1f}")
    logging.info(f"  Прибыльные:   {avg_bars_winners:.1f}")
    logging.info(f"  Убыточные:    {avg_bars_losers:.1f}")
    
    # Рекомендация по времени
    if avg_bars_winners < avg_bars_losers:
        logging.info(f"  💡 Прибыльные закрываются быстрее — можно уменьшить макс. время удержания")
    
    logging.info(f"")
    
    # Статистика по адаптивным SL/TP
    if "sl_pct" in trades_df.columns:
        logging.info(f"Адаптивные SL/TP (фактически использованные):")
        logging.info(f"  SL: min={trades_df['sl_pct'].min():.2f}%, max={trades_df['sl_pct'].max():.2f}%, avg={trades_df['sl_pct'].mean():.2f}%")
        logging.info(f"  TP: min={trades_df['tp_pct'].min():.2f}%, max={trades_df['tp_pct'].max():.2f}%, avg={trades_df['tp_pct'].mean():.2f}%")
        logging.info(f"")

    # Анализ ADX
    if "adx" in trades_df.columns:
        trades_with_adx = trades_df[trades_df["adx"].notna() & (trades_df["adx"] > 0)]
        if len(trades_with_adx) > 0:
            # Разбиваем по уровням ADX (порог входа >= 25)
            adx_low = trades_with_adx[trades_with_adx["adx"] < 25]
            adx_medium = trades_with_adx[(trades_with_adx["adx"] >= 25) & (trades_with_adx["adx"] < 40)]
            adx_high = trades_with_adx[trades_with_adx["adx"] >= 40]
            
            adx_low_wr = (adx_low["pnl_pct"] > 0).mean() * 100 if len(adx_low) > 0 else 0
            adx_medium_wr = (adx_medium["pnl_pct"] > 0).mean() * 100 if len(adx_medium) > 0 else 0
            adx_high_wr = (adx_high["pnl_pct"] > 0).mean() * 100 if len(adx_high) > 0 else 0
            
            adx_low_pnl = adx_low["pnl_pct"].mean() if len(adx_low) > 0 else 0
            adx_medium_pnl = adx_medium["pnl_pct"].mean() if len(adx_medium) > 0 else 0
            adx_high_pnl = adx_high["pnl_pct"].mean() if len(adx_high) > 0 else 0
            
            logging.info(f"По уровню ADX (сила тренда):")
            logging.info(f"  ADX < 25 (слабый):   {len(adx_low):3d} сделок, WR={adx_low_wr:5.1f}%, Avg PnL={adx_low_pnl:+.2f}%")
            logging.info(f"  ADX 25-40 (средний): {len(adx_medium):3d} сделок, WR={adx_medium_wr:5.1f}%, Avg PnL={adx_medium_pnl:+.2f}%")
            logging.info(f"  ADX > 40 (сильный):  {len(adx_high):3d} сделок, WR={adx_high_wr:5.1f}%, Avg PnL={adx_high_pnl:+.2f}%")
            
            # Рекомендации по ADX: при близком Avg PnL предпочитаем диапазон с большим числом сделок
            candidates = [
                (adx_low_pnl, "< 25", len(adx_low)),
                (adx_medium_pnl, "25-40", len(adx_medium)),
                (adx_high_pnl, "> 40", len(adx_high)),
            ]
            best_pnl = max(c[0] for c in candidates)
            best_adx = max(
                [c for c in candidates if c[0] >= best_pnl - 0.15],
                key=lambda x: (x[2], x[0]),
            )  # среди близких по PnL — больше сделок, затем PnL
            if best_adx[0] > 0:
                logging.info(f"  💡 Лучшие результаты при ADX {best_adx[1]}")

    # ==================================================================
    # 🔬 ДИАГНОСТИКА: Подробный анализ просадок и качества сигналов
    # ==================================================================
    logging.info(f"\n{'='*50}")
    logging.info(f"🔬 ДИАГНОСТИКА СИГНАЛОВ {currency} ({horizon})")
    logging.info(f"{'='*50}")

    # --- 1. Точность направления: предсказали LONG, цена пошла вверх? ---
    if "actual_move_pct" in trades_df.columns:
        direction_correct = (trades_df["actual_move_pct"] > 0).sum()
        direction_wrong = (trades_df["actual_move_pct"] <= 0).sum()
        direction_acc = direction_correct / num_trades * 100 if num_trades > 0 else 0
        logging.info(f"\nТочность направления (цена пошла в сторону сигнала):")
        logging.info(f"  Верно: {direction_correct} ({direction_acc:.1f}%)")
        logging.info(f"  Неверно: {direction_wrong} ({100 - direction_acc:.1f}%)")

        # По типам
        for ttype in ["LONG", "SHORT"]:
            tt = trades_df[trades_df["type"] == ttype]
            if len(tt) > 0:
                tt_correct = (tt["actual_move_pct"] > 0).sum()
                tt_acc = tt_correct / len(tt) * 100
                avg_correct_move = tt[tt["actual_move_pct"] > 0]["actual_move_pct"].mean() if tt_correct > 0 else 0
                avg_wrong_move = tt[tt["actual_move_pct"] <= 0]["actual_move_pct"].mean() if (len(tt) - tt_correct) > 0 else 0
                logging.info(f"  {ttype}: {tt_correct}/{len(tt)} верно ({tt_acc:.1f}%), "
                           f"avg верных={avg_correct_move:+.2f}%, avg неверных={avg_wrong_move:+.2f}%")

    # --- 2. Анализ базовых моделей: кто чаще ошибается ---
    if "xgb_pred" in trades_df.columns:
        logging.info(f"\nТочность базовых моделей (предсказание совпало с направлением цены):")
        for model_name, col in [("XGBoost", "xgb_pred"), ("LightGBM", "lgb_pred"), ("CatBoost", "catboost_pred")]:
            if col not in trades_df.columns:
                continue
            # Модель предсказала LONG/SHORT, и это совпало с фактическим направлением
            model_trades = trades_df[trades_df[col].isin(["LONG", "SHORT"])]
            if len(model_trades) == 0:
                logging.info(f"  {model_name}: нет LONG/SHORT предсказаний")
                continue

            # Модель предсказала X, и цена пошла в сторону X
            model_correct = 0
            model_wrong_to_signal = 0  # модель ≠ стекинг, и стекинг проиграл
            model_agree_to_signal = 0  # модель = стекинг
            for _, tr in trades_df.iterrows():
                model_pred = tr[col]
                trade_type = tr["type"]
                actual = tr.get("actual_move_pct", 0)

                if model_pred == trade_type:
                    model_agree_to_signal += 1
                    if actual > 0:
                        model_correct += 1
                else:
                    model_wrong_to_signal += 1

            # Сколько раз модель была права среди сделок где она совпала со стекингом
            agree_acc = model_correct / model_agree_to_signal * 100 if model_agree_to_signal > 0 else 0
            disagree_pct = model_wrong_to_signal / num_trades * 100 if num_trades > 0 else 0

            # Когда модель не согласна со стекингом — какой PnL у этих сделок?
            disagree_trades = trades_df[trades_df[col] != trades_df["type"]]
            disagree_pnl = disagree_trades["pnl_pct"].mean() if len(disagree_trades) > 0 else 0
            agree_trades = trades_df[trades_df[col] == trades_df["type"]]
            agree_pnl = agree_trades["pnl_pct"].mean() if len(agree_trades) > 0 else 0

            logging.info(f"  {model_name}:")
            logging.info(f"    Согласен со стекингом: {model_agree_to_signal}/{num_trades} "
                       f"({model_agree_to_signal/num_trades*100:.0f}%), направление верно: {agree_acc:.1f}%, avg PnL={agree_pnl:+.2f}%")
            logging.info(f"    НЕ согласен:           {model_wrong_to_signal}/{num_trades} "
                       f"({disagree_pct:.0f}%), avg PnL этих сделок={disagree_pnl:+.2f}%")

    # --- 3. Вероятности при убыточных vs прибыльных сделках ---
    if "proba_long" in trades_df.columns:
        logging.info(f"\nВероятности стекинга при входе:")
        winners = trades_df[trades_df["pnl_pct"] > 0]
        losers = trades_df[trades_df["pnl_pct"] <= 0]

        if len(winners) > 0:
            w_plong = winners["proba_long"].mean()
            w_phold = winners["proba_hold"].mean()
            w_pshort = winners["proba_short"].mean()
            logging.info(f"  Прибыльные ({len(winners)}): L={w_plong:.3f} H={w_phold:.3f} S={w_pshort:.3f}")
        if len(losers) > 0:
            l_plong = losers["proba_long"].mean()
            l_phold = losers["proba_hold"].mean()
            l_pshort = losers["proba_short"].mean()
            logging.info(f"  Убыточные  ({len(losers)}):  L={l_plong:.3f} H={l_phold:.3f} S={l_pshort:.3f}")

        if len(winners) > 0 and len(losers) > 0:
            # Определяем максимальную вероятность для сигнала
            w_max_signal = winners.apply(lambda r: r["proba_long"] if r["type"] == "LONG" else r["proba_short"], axis=1)
            l_max_signal = losers.apply(lambda r: r["proba_long"] if r["type"] == "LONG" else r["proba_short"], axis=1)
            logging.info(f"  Avg вероятность сигнала: прибыльные={w_max_signal.mean():.3f}, убыточные={l_max_signal.mean():.3f}")

            diff = w_max_signal.mean() - l_max_signal.mean()
            if abs(diff) < 0.02:
                logging.info(f"  ⚠️ Вероятности прибыльных и убыточных сделок почти не отличаются — модель слабо различает!")

    # --- 4. TOP-10 худших сделок ---
    logging.info(f"\n📉 TOP-10 убыточных сделок:")
    worst = trades_df.nsmallest(10, "pnl_pct")
    for _, tr in worst.iterrows():
        entry_t = pd.Timestamp(tr["entry_time"]).strftime("%Y-%m-%d %H:%M") if pd.notna(tr.get("entry_time")) else "?"
        logging.info(
            f"  {entry_t} | {tr['type']:5s} | PnL={tr['pnl_pct']:+.2f}% | "
            f"move={tr.get('actual_move_pct', 0):+.2f}% | "
            f"conf={tr.get('confidence', 0):.2f} | {tr.get('signal_strength', '?')} | "
            f"exit={tr.get('exit_reason', '?')} | bars={tr.get('bars_held', 0)} | "
            f"SL={tr.get('sl_pct', 0):.1f}% TP={tr.get('tp_pct', 0):.1f}% | "
            f"L={tr.get('proba_long', 0):.2f} H={tr.get('proba_hold', 0):.2f} S={tr.get('proba_short', 0):.2f} | "
            f"xgb={tr.get('xgb_pred', '?')} lgb={tr.get('lgb_pred', '?')} cat={tr.get('catboost_pred', '?')} | "
            f"hmm={int(tr.get('hmm_state', -1))}"
        )

    # --- 5. Помесячный PnL ---
    if "entry_time" in trades_df.columns:
        logging.info(f"\n📅 Помесячный PnL:")
        entry_times = pd.to_datetime(trades_df["entry_time"])
        if entry_times.dt.tz is not None:
            entry_times = entry_times.dt.tz_localize(None)
        trades_df["month"] = entry_times.dt.to_period("M")
        monthly = trades_df.groupby("month").agg(
            count=("pnl_pct", "count"),
            total_pnl=("pnl_pct", "sum"),
            avg_pnl=("pnl_pct", "mean"),
            win_rate=("pnl_pct", lambda x: (x > 0).mean() * 100),
        )
        for month, row in monthly.iterrows():
            bar = "+" * int(max(0, row["total_pnl"] / 0.5)) + "-" * int(max(0, -row["total_pnl"] / 0.5))
            logging.info(
                f"  {month} | {int(row['count']):3d} сделок | "
                f"Total={row['total_pnl']:+6.2f}% | Avg={row['avg_pnl']:+.2f}% | "
                f"WR={row['win_rate']:.0f}% | {bar}"
            )
        trades_df.drop(columns=["month"], inplace=True, errors="ignore")

    # --- 6. Серии убытков ---
    logging.info(f"\nСерии подряд убыточных сделок:")
    is_loss = (trades_df["pnl_pct"] <= 0).values
    max_streak = 0
    current_streak = 0
    streaks = []
    for loss in is_loss:
        if loss:
            current_streak += 1
        else:
            if current_streak > 0:
                streaks.append(current_streak)
            current_streak = 0
    if current_streak > 0:
        streaks.append(current_streak)

    if streaks:
        max_streak = max(streaks)
        avg_streak = sum(streaks) / len(streaks)
        logging.info(f"  Макс. серия убытков подряд: {max_streak}")
        logging.info(f"  Средняя серия убытков: {avg_streak:.1f}")
        logging.info(f"  Кол-во серий: {len(streaks)}")
    else:
        logging.info(f"  Нет убыточных серий")

    # --- 7. Risk/Reward анализ ---
    logging.info(f"\n⚖️ Risk/Reward анализ:")
    if avg_win > 0 and avg_loss < 0:
        rr_ratio = avg_win / abs(avg_loss)
        logging.info(f"  Avg Win / Avg Loss = {rr_ratio:.2f}")
        expected_value = (win_rate / 100) * avg_win + ((100 - win_rate) / 100) * avg_loss
        logging.info(f"  Математическое ожидание на сделку: {expected_value:+.3f}%")
        if rr_ratio < 1.0:
            logging.info(f"  ⚠️ R/R < 1.0: убытки в среднем БОЛЬШЕ выигрышей. Нужен WR > {1/(1+rr_ratio)*100:.0f}% для прибыли.")
        if expected_value < 0:
            logging.info(f"  ❌ Отрицательное мат. ожидание: стратегия убыточна на текущих параметрах.")
            if avg_loss < -2.5:
                logging.info(f"  💡 SL слишком далеко (avg loss={avg_loss:+.2f}%). Рассмотрите уменьшение SL множителей.")
            if avg_win < 1.5:
                logging.info(f"  💡 TP слишком близко (avg win={avg_win:+.2f}%). Рассмотрите увеличение TP множителей.")

    # --- 8. Анализ по HMM-режимам ---
    if "hmm_state" in trades_df.columns:
        hmm_trades = trades_df[trades_df["hmm_state"] >= 0]
        if len(hmm_trades) > 0:
            state_names = {0: "low-vol (боковик)", 1: "medium-vol (норма)", 2: "high-vol (сильный)"}
            logging.info(f"\n🧠 По HMM-режимам:")
            for st in sorted(hmm_trades["hmm_state"].unique()):
                st_trades = hmm_trades[hmm_trades["hmm_state"] == st]
                st_wr = (st_trades["pnl_pct"] > 0).mean() * 100
                st_avg = st_trades["pnl_pct"].mean()
                st_total = st_trades["pnl_pct"].sum()
                st_name = state_names.get(int(st), f"state {int(st)}")
                logging.info(f"  {st_name}: {len(st_trades)} сделок, WR={st_wr:.1f}%, "
                           f"Avg PnL={st_avg:+.2f}%, Total={st_total:+.2f}%")

    logging.info(f"{'='*50}")


class Command(BaseCommand):
    help = 'Бэктест стратегии: сигнал → вход → выход по SL/TP'

    def add_arguments(self, parser):
        parser.add_argument('currency', nargs='?', type=str, default=None)
        parser.add_argument('--horizon', type=str, default=None)
        parser.add_argument('--verbose', action='store_true', help='Логировать причины пропусков (ATR, HOLD, consec)')
        
    def handle(self, *args, **options):
        logging.info("🚀 Запуск бэктеста (стратегия: адаптивные SL/TP через ATR)")

        # Поиск доступных моделей
        available_models = defaultdict(set)
        if os.path.exists(MODEL_DIR):
            for filename in os.listdir(MODEL_DIR):
                if "_meta.json" in filename and filename.startswith("stacking_"):
                    try:
                        parts = filename.replace("_meta.json", "").replace("stacking_", "").split("_")
                        horizon, currency = parts[0], "_".join(parts[1:])
                        if currency and horizon:
                            available_models[currency].add(horizon)
                    except IndexError:
                        continue
        
        if not available_models:
            logging.error(f"Не найдено моделей в '{MODEL_DIR}'.")
            return

        target_currency = options['currency']
        target_horizon = options['horizon']

        models_to_run = defaultdict(set)
        if target_currency:
            if target_currency not in available_models:
                logging.error(f"Модели для {target_currency} не найдены.")
                return
            if target_horizon:
                if target_horizon not in available_models[target_currency]:
                    logging.error(f"Горизонт {target_horizon} не найден для {target_currency}.")
                    return
                models_to_run[target_currency].add(target_horizon)
            else:
                models_to_run[target_currency] = available_models[target_currency]
        else:
            models_to_run = available_models

        total_backtests = sum(len(horizons) for horizons in models_to_run.values())
        current_backtest = 0
        
        for currency, horizons in sorted(models_to_run.items()):
            for horizon in sorted(list(horizons)):
                current_backtest += 1
                logging.info(f"\n--- Бэктест {current_backtest}/{total_backtests}: {currency} ({horizon}) ---")
                logging.info(f"    SL/TP: АДАПТИВНЫЙ (ATR × множитель)")
                logging.info(f"    Макс. удержание: {MAX_HOLDING_PERIODS.get(horizon, 24)} свечей")
                logging.info(f"    Комиссии Bybit: Maker={MAKER_FEE*100:.2f}%, Taker={TAKER_FEE*100:.2f}%")
                try:
                    run_single_backtest(
                        currency=currency,
                        horizon=horizon,
                        lookback=DEFAULT_LOOKBACK,
                        verbose=options.get('verbose', False),
                    )
                except Exception as e:
                    logging.error(f"Ошибка: {e}")
                    traceback.print_exc()
        
        logging.info("\n✅ Бэктестирование завершено.")
