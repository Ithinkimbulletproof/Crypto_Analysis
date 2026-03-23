import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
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
from crypto_analysis.trading.adaptive_controller import AdaptiveController
from crypto_analysis.trading.confidence_calibrator import ConfidenceCalibrator
from crypto_analysis.trading.coin_filters import (
    build_backtest_filters,
    check_coin_signal_filter,
)
from crypto_analysis.trading.regime_detector import detect_regimes
from crypto_analysis.trading.signal_quality_gate import SignalQualityGate

MAKER_FEE = 0.0002        # 0.02% для лимитных ордеров (futures maker)
TAKER_FEE = 0.00055       # 0.055% для рыночных ордеров (futures taker)
SPOT_MAKER_FEE = 0.0010   # 0.10% для лимитных спот-ордеров (grid)
USE_MAKER_ORDERS = False  # False = Market ордера (taker), как в live_monitor
DEFAULT_SLIPPAGE = 0.0002  # 0.02% проскальзывание (минимальное для лимитных ордеров)

DEFAULT_LOOKBACK = 48
POSITION_SIZE_PCT = 0.05          # 5% баланса на сделку (умеренно агрессивный риск-профиль)
MIN_ORDER_USD = 5.0               # минимум Bybit
INITIAL_BALANCE_USD = 100.0       # стартовый депо для бэктеста
MODEL_DIR = "models"
MAX_NEW_ENTRIES_PER_STEP = 2
try:
    MAX_SIDE_EXPOSURE_SHARE = float(os.getenv("MAX_SIDE_EXPOSURE_SHARE", "0.75"))
except Exception:
    MAX_SIDE_EXPOSURE_SHARE = 0.75
MAX_SIDE_EXPOSURE_SHARE = min(0.95, max(0.50, MAX_SIDE_EXPOSURE_SHARE))

# Дополнительные фильтры
COOLDOWN_AFTER_LOSS = 0  # 0 = без паузы. Кулдаун 2 ухудшал результат (пропуск прибыльных входов после убытка).
CONSECUTIVE_SIGNALS_REQUIRED = 1

MAX_HOLDING_PERIODS = {
    "24h": 36,
}

MIN_STRENGTH_FOR_LONG_24H = ("strong", "very_strong")
MIN_STRENGTH_FOR_SHORT_24H = ("strong", "very_strong")
MIN_CONFIDENCE_LONG_24H = 0.35
MIN_CONFIDENCE_SHORT_24H = 0.35
REGIME_CONF_MULT = {
    "LONG": {"trending_up": 0.95, "trending_down": 1.08, "transition": 1.03},
    "SHORT": {"trending_up": 1.08, "trending_down": 0.95, "transition": 1.03},
}

from django.conf import settings as django_settings
_bt_currencies = sorted(
    set(django_settings.CRYPTOPAIRS_UNDERSCORE)
    | set(django_settings.SIGNAL_PAIRS_UNDERSCORE)
)

BACKTEST_FILTERS = build_backtest_filters(_bt_currencies)

ALLOWED_SIGNAL_COINS_24H = django_settings.SIGNAL_PAIRS_UNDERSCORE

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
LEVERAGE_BY_STRENGTH = {
    "weak": 1,
    "strong": 2,
    "very_strong": 2,
}
ADAPTIVE_SL_MIN = 0.005   # 0.5%
ADAPTIVE_SL_MAX = 0.05    # 5%
ADAPTIVE_TP_MIN = 0.003   # 0.3%
ADAPTIVE_TP_MAX = 0.08    # 8%

TRAILING_ACTIVATION = 1.0
TRAILING_LOCK_RATIO = 0.50
TRAILING_LOCK_150 = 0.60
TRAILING_LOCK_200 = 0.70

GRID_ENABLED = True
from crypto_analysis.trading.grid_trading import (
    GRID_NUM_LEVELS,
    GRID_ORDER_SIZE_USD,
    GRID_FEE_PER_FILL,
    GRID_BB_WINDOW,
    GRID_MIN_RANGE_PCT,
    GRID_ATR_WINDOW,
    GRID_MIN_STEP_ATR_MULT,
    GRID_MAX_OPEN_FILLS,
    compute_grid_params,
)

BACKTEST_START_DATE = pd.Timestamp("2024-01-01").date()


def _normalize_unified_dataframe_dates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Единый парсинг колонки ``date`` из ``unified_data_*.csv``.

    Без этого у разных файлов после read_csv могут получиться tz-aware и tz-naive
    Timestamp с одним и тем же моментом времени — они не равны в ``set``,
    и портфельный бэктест даёт пустое пересечение дат.
    """
    out = df.copy()
    col = out["date"]
    if np.issubdtype(col.dtype, np.number):
        out["date"] = pd.to_datetime(col, unit="s", utc=True)
    else:
        out["date"] = pd.to_datetime(col, utc=True)
    if getattr(out["date"].dt, "tz", None) is not None:
        out["date"] = out["date"].dt.tz_convert("UTC").dt.tz_localize(None)
    bad = out["date"].isna().sum()
    if bad:
        logging.warning(f"  Отброшено строк с некорректной date: {bad}")
        out = out.dropna(subset=["date"]).reset_index(drop=True)
    return out


def _trailing_sl(pos_type, entry_price, tp_pct, extreme_price, current_sl):
    """Вычислить новый trailing SL на основе максимума/минимума цены."""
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
    else:
        new_sl = entry_price - lock * (entry_price - extreme_price)
        return min(current_sl, new_sl)


def _compute_bb(close_prices, window=GRID_BB_WINDOW):
    """Вычислить Bollinger Bands для grid trading."""
    mid = close_prices.rolling(window).mean()
    std = close_prices.rolling(window).std()
    return mid - 2 * std, mid + 2 * std


def _compute_atr(high, low, close, window=GRID_ATR_WINDOW):
    """ATR для grid spacing."""
    tr = pd.DataFrame({
        "hl": high - low,
        "hc": (high - close.shift()).abs(),
        "lc": (low - close.shift()).abs(),
    }).max(axis=1)
    return tr.rolling(window, min_periods=1).mean()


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
    history = _normalize_unified_dataframe_dates(history)

    # Ограничиваем период бэктеста снизу (актуальный рынок)
    history = history[history["date"].dt.date >= BACKTEST_START_DATE].reset_index(drop=True)
        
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
    adaptive_cfg = AdaptiveController.build_from_csv(
        base_pairs={currency},
        attempts_csv=os.path.join("predictions", "prediction_attempts.csv"),
        base_conf=MIN_CONFIDENCE_LONG_24H,
        max_conf=0.75,
        max_conf_step=0.03,
        default_regime_conf_mult=REGIME_CONF_MULT,
    )
    adaptive_pairs = set(adaptive_cfg.get("active_pairs", [currency]))
    conf_long_floor = float(adaptive_cfg.get("min_conf_long_24h", MIN_CONFIDENCE_LONG_24H))
    conf_short_floor = float(adaptive_cfg.get("min_conf_short_24h", MIN_CONFIDENCE_SHORT_24H))
    regime_mult = adaptive_cfg.get("regime_conf_mult", REGIME_CONF_MULT)
    conf_calibrator = ConfidenceCalibrator.build_from_csv()
    signal_gate = SignalQualityGate.build_from_csv(
        base_conf_floor=min(MIN_CONFIDENCE_LONG_24H, MIN_CONFIDENCE_SHORT_24H),
        lookback_per_pair=140,
        recency_halflife_days=21.0,
    )

    max_holding_period = MAX_HOLDING_PERIODS.get(horizon, 24)
    balance = 1.0
    position = None
    trailing_active = False
    entry_price = 0
    entry_idx = 0
    trades = []
    equity_curve = []

    cooldown_until = 0
    last_signals = []

    skip_atr = 0
    skip_hold = 0
    skip_consecutive = 0

    high_low = history["high_price"] - history["low_price"]
    high_close = np.abs(history["high_price"] - history["close_price"].shift())
    low_close = np.abs(history["low_price"] - history["close_price"].shift())
    tr = pd.DataFrame({"hl": high_low, "hc": high_close, "lc": low_close}).max(axis=1)
    atr_series = tr.rolling(14, min_periods=1).mean()

    try:
        import ta
        adx_indicator = ta.trend.ADXIndicator(
            history['high_price'], history['low_price'], history['close_price'], window=14
        )
        adx_series = adx_indicator.adx()
    except Exception:
        adx_series = pd.Series([30.0] * len(history))

    returns_series = history['close_price'].pct_change()
    CIRCUIT_BREAKER_WINDOW = 5
    CIRCUIT_BREAKER_MULT = 3.0
    rolling_vol_cb = returns_series.rolling(CIRCUIT_BREAKER_WINDOW, min_periods=1).std()
    expanding_vol_cb = returns_series.expanding(min_periods=CIRCUIT_BREAKER_WINDOW).std()

    regime_series = detect_regimes(history) if len(history) >= 100 else pd.Series(["transition"] * len(history), index=history.index)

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

    i = lookback
    while i < len(history) - max_holding_period:
        current_iteration = i - lookback + 1
        progress_pct = (current_iteration / total_iterations) * 100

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

        if position is None:
            if i < cooldown_until:
                i += 1
                continue

            atr = atr_series.iloc[i]

            estimated_fee = (MAKER_FEE if USE_MAKER_ORDERS else TAKER_FEE) * 2
            breakeven_move = current_price * (estimated_fee + 2 * DEFAULT_SLIPPAGE)

            min_volatility = breakeven_move * 2.0
            
            if pd.isna(atr) or atr < min_volatility:
                last_signals = []
                skip_atr += 1
                i += 1
                continue

            cur_rolling_vol = rolling_vol_cb.iloc[i]
            cur_hist_vol = expanding_vol_cb.iloc[i]
            if not pd.isna(cur_rolling_vol) and not pd.isna(cur_hist_vol) and cur_hist_vol > 0:
                if cur_rolling_vol > CIRCUIT_BREAKER_MULT * cur_hist_vol:
                    skip_atr += 1
                    i += 1
                    continue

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

            if signal in ["LONG", "SHORT"]:
                last_signals.append(signal)
                if len(last_signals) > CONSECUTIVE_SIGNALS_REQUIRED:
                    last_signals = last_signals[-CONSECUTIVE_SIGNALS_REQUIRED:]

                if len(last_signals) < CONSECUTIVE_SIGNALS_REQUIRED:
                    skip_consecutive += 1
                    i += 1
                    continue
                if not all(s == signal for s in last_signals):
                    skip_consecutive += 1
                    i += 1
                    continue
            else:
                last_signals = []
                skip_hold += 1

            if signal == "LONG" and horizon == "24h" and signal_strength not in MIN_STRENGTH_FOR_LONG_24H:
                skip_hold += 1
                i += 1
                continue
            if signal == "SHORT" and horizon == "24h" and signal_strength not in MIN_STRENGTH_FOR_SHORT_24H:
                skip_hold += 1
                i += 1
                continue
            currency_filters = BACKTEST_FILTERS.get(currency, {}).get(horizon, {})
            market_regime = str(regime_series.iloc[i]) if i < len(regime_series) else "transition"
            confidence = conf_calibrator.calibrate(currency, signal, confidence, regime=market_regime)
            if signal == "LONG" and horizon == "24h":
                conf_floor = min(
                    0.80,
                    max(0.35, conf_long_floor * float(regime_mult.get("LONG", {}).get(market_regime, 1.0))),
                )
                coin_conf_floor = currency_filters.get("min_confidence_long")
                if coin_conf_floor is not None:
                    conf_floor = max(conf_floor, float(coin_conf_floor))
                if confidence < conf_floor:
                    skip_hold += 1
                    i += 1
                    continue
            if signal == "SHORT" and horizon == "24h":
                conf_floor = min(
                    0.80,
                    max(0.35, conf_short_floor * float(regime_mult.get("SHORT", {}).get(market_regime, 1.0))),
                )
                coin_conf_floor = currency_filters.get("min_confidence_short")
                if coin_conf_floor is not None:
                    conf_floor = max(conf_floor, float(coin_conf_floor))
                if confidence < conf_floor:
                    skip_hold += 1
                    i += 1
                    continue
            if signal in ("LONG", "SHORT"):
                allowed, _reason = signal_gate.should_take(
                    currency=currency,
                    signal=signal,
                    confidence=float(confidence),
                    regime=market_regime,
                )
                if not allowed:
                    skip_hold += 1
                    i += 1
                    continue

            if signal in ["LONG", "SHORT"] and horizon == "24h" and currency not in adaptive_pairs:
                skip_hold += 1
                i += 1
                continue

            if signal in ["LONG", "SHORT"]:
                adx_for_filter = None if (entry_adx is None or pd.isna(entry_adx)) else float(entry_adx)
                passed_filter, _reason = check_coin_signal_filter(
                    signal=signal,
                    adx_value=adx_for_filter,
                    hmm_state=entry_hmm_state,
                    currency_filters=currency_filters,
                )
                if not passed_filter:
                    skip_hold += 1
                    i += 1
                    continue

            if signal in ["LONG", "SHORT"]:
                position = signal
                trailing_active = False
                entry_fee = MAKER_FEE if USE_MAKER_ORDERS else TAKER_FEE
                entry_price = current_price * (1 + DEFAULT_SLIPPAGE if signal == "LONG" else 1 - DEFAULT_SLIPPAGE)
                entry_idx = i
                entry_date = current_date
                entry_confidence = confidence
                entry_signal_strength = signal_strength
                entry_adx_value = entry_adx
                entry_fee_rate = entry_fee

                current_atr = atr_series.iloc[i]
                if pd.isna(current_atr) or current_atr <= 0:
                    current_atr = atr_series.iloc[max(0, i-1)]
                
                sl_mult = ADAPTIVE_SL_MULTIPLIERS.get(signal_strength, 2.0)
                tp_mult = ADAPTIVE_TP_MULTIPLIERS.get(signal_strength, 1.5)
                
                sl_from_atr = (current_atr * sl_mult) / current_price
                tp_from_atr = (current_atr * tp_mult) / current_price
                
                stop_loss_pct = max(ADAPTIVE_SL_MIN, min(ADAPTIVE_SL_MAX, sl_from_atr))
                take_profit_pct = max(ADAPTIVE_TP_MIN, min(ADAPTIVE_TP_MAX, tp_from_atr))

                if position == "LONG":
                    stop_loss_price = entry_price * (1 - stop_loss_pct)
                    take_profit_price = entry_price * (1 + take_profit_pct)
                else:  # SHORT
                    stop_loss_price = entry_price * (1 + stop_loss_pct)
                    take_profit_price = entry_price * (1 - take_profit_pct)
            
            i += 1
        
        else:
            bars_held = i - entry_idx
            should_close = False
            exit_reason = None
            exit_price = None

            candle_high = history["high_price"].iloc[i]
            candle_low = history["low_price"].iloc[i]

            if trailing_active:
                extreme = candle_high if position == "LONG" else candle_low
                stop_loss_price = _trailing_sl(
                    position, entry_price, take_profit_pct, extreme, stop_loss_price,
                )

            if position == "LONG":
                if candle_low <= stop_loss_price:
                    should_close = True
                    exit_reason = "TRAILING" if trailing_active else "SL"
                    exit_price = stop_loss_price * (1 - DEFAULT_SLIPPAGE)
                elif not trailing_active and candle_high >= take_profit_price:
                    trailing_active = True
                    stop_loss_price = _trailing_sl(
                        position, entry_price, take_profit_pct, candle_high, stop_loss_price,
                    )
            else:
                if candle_high >= stop_loss_price:
                    should_close = True
                    exit_reason = "TRAILING" if trailing_active else "SL"
                    exit_price = stop_loss_price * (1 + DEFAULT_SLIPPAGE)
                elif not trailing_active and candle_low <= take_profit_price:
                    trailing_active = True
                    stop_loss_price = _trailing_sl(
                        position, entry_price, take_profit_pct, candle_low, stop_loss_price,
                    )

            if not should_close and bars_held >= max_holding_period:
                should_close = True
                exit_reason = "TIMEOUT"
                exit_price = current_price * (1 - DEFAULT_SLIPPAGE if position == "LONG" else 1 + DEFAULT_SLIPPAGE)
            
            if should_close:
                exit_fee = TAKER_FEE if exit_reason in ("SL", "TP", "TRAILING") else (MAKER_FEE if USE_MAKER_ORDERS else TAKER_FEE)

                if position == "LONG":
                    pnl_pct = (exit_price - entry_price) / entry_price
                else:
                    pnl_pct = (entry_price - exit_price) / entry_price

                pnl_pct -= (entry_fee_rate + exit_fee)

                leverage = LEVERAGE_BY_STRENGTH.get(entry_signal_strength, 1)
                pnl_effective = pnl_pct * leverage
                trade_size = max(balance * POSITION_SIZE_PCT, MIN_ORDER_USD / INITIAL_BALANCE_USD)
                balance += pnl_effective * trade_size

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
                    "pnl_pct": pnl_effective * 100,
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

                if pnl_effective < 0:
                    cooldown_until = i + COOLDOWN_AFTER_LOSS

                last_signals = []
                position = None
                trailing_active = False
            
            i += 1
        
        equity_curve.append({"date": current_date, "balance": balance})

    if position is not None:
        exit_idx = entry_idx + 1
        exit_reason = "TIME"
        exit_price = None
        
        while exit_idx < len(history):
            check_high = history["high_price"].iloc[exit_idx]
            check_low = history["low_price"].iloc[exit_idx]
            check_close = history["close_price"].iloc[exit_idx]

            if trailing_active:
                extreme = check_high if position == "LONG" else check_low
                stop_loss_price = _trailing_sl(
                    position, entry_price, take_profit_pct, extreme, stop_loss_price,
                )

            if position == "LONG":
                if check_low <= stop_loss_price:
                    exit_reason = "TRAILING" if trailing_active else "SL"
                    exit_price = stop_loss_price * (1 - DEFAULT_SLIPPAGE)
                    break
                elif not trailing_active and check_high >= take_profit_price:
                    trailing_active = True
                    stop_loss_price = _trailing_sl(
                        position, entry_price, take_profit_pct, check_high, stop_loss_price,
                    )
            else:  # SHORT
                if check_high >= stop_loss_price:
                    exit_reason = "TRAILING" if trailing_active else "SL"
                    exit_price = stop_loss_price * (1 + DEFAULT_SLIPPAGE)
                    break
                elif not trailing_active and check_low <= take_profit_price:
                    trailing_active = True
                    stop_loss_price = _trailing_sl(
                        position, entry_price, take_profit_pct, check_low, stop_loss_price,
                    )

            if exit_idx - entry_idx >= max_holding_period:
                exit_price = check_close * (1 - DEFAULT_SLIPPAGE if position == "LONG" else 1 + DEFAULT_SLIPPAGE)
                break

            exit_idx += 1
        
        # Если не закрыли выше, закрываем по последней цене
        if exit_price is None:
            exit_idx = len(history) - 1
            exit_price = history["close_price"].iloc[exit_idx] * (1 - DEFAULT_SLIPPAGE if position == "LONG" else 1 + DEFAULT_SLIPPAGE)
        
        # Комиссия при выходе
        exit_fee = TAKER_FEE if exit_reason in ("SL", "TP", "TRAILING") else (MAKER_FEE if USE_MAKER_ORDERS else TAKER_FEE)
        
        if position == "LONG":
            pnl_pct = (exit_price - entry_price) / entry_price
        else:
            pnl_pct = (entry_price - exit_price) / entry_price
        
        # Комиссии Bybit
        pnl_pct -= (entry_fee_rate + exit_fee)
        
        leverage = LEVERAGE_BY_STRENGTH.get(entry_signal_strength, 1)
        pnl_effective = pnl_pct * leverage
        trade_size = max(balance * POSITION_SIZE_PCT, MIN_ORDER_USD / INITIAL_BALANCE_USD)
        balance += pnl_effective * trade_size
        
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
            "pnl_pct": pnl_effective * 100,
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

    # =====================================================================
    # Параллельные стратегии: Grid Trading
    # =====================================================================
    close_prices = history["close_price"]

    # --- Grid Trading v4: ML-enhanced filters + adaptive sizing ---
    grid_trades = []
    grid_total_pnl = 0.0
    grid_fee_total = 0.0
    grid_block_counts = {"hmm": 0, "bb_narrow": 0, "adx": 0, "ml_signal": 0}
    grid_bars_active = 0
    grid_size_sum = 0.0
    grid_fills_sum = 0

    if GRID_ENABLED:
        bb_lower, bb_upper = _compute_bb(close_prices, GRID_BB_WINDOW)
        grid_atr = _compute_atr(
            history["high_price"], history["low_price"], close_prices, GRID_ATR_WINDOW
        )
        hmm_states_grid = signals_df["hmm_state"] if "hmm_state" in signals_df.columns else pd.Series([-1] * len(signals_df))
        grid_active = False
        grid_levels = []
        grid_fills = {}
        grid_step = 0.0
        g_order_size = GRID_ORDER_SIZE_USD

        for gi in range(lookback, len(history)):
            hmm_st = int(hmm_states_grid.iloc[gi]) if gi < len(hmm_states_grid) else -1
            bbl = bb_lower.iloc[gi] if gi < len(bb_lower) else np.nan
            bbu = bb_upper.iloc[gi] if gi < len(bb_upper) else np.nan
            c_high = history["high_price"].iloc[gi]
            c_low = history["low_price"].iloc[gi]
            c_close = close_prices.iloc[gi]
            c_atr = grid_atr.iloc[gi] if gi < len(grid_atr) else np.nan

            bb_valid = not pd.isna(bbl) and not pd.isna(bbu) and bbu > bbl
            bb_width_pct = (bbu - bbl) / c_close if bb_valid and c_close > 0 else 0
            atr_pct = c_atr / c_close if not pd.isna(c_atr) and c_close > 0 else 0

            gi_adx = float(adx_series.iloc[gi]) if gi < len(adx_series) and not pd.isna(adx_series.iloc[gi]) else None

            # Для ML-фильтра: реальные сигналы только по монетам из SIGNAL_PAIRS_UNDERSCORE,
            # для остальных считаем, что сигнала нет (HOLD), чтобы не блокировать грид.
            if currency in django_settings.SIGNAL_PAIRS_UNDERSCORE and gi < len(signals_df):
                gi_signal = signals_df.iloc[gi]["signal"]
                gi_strength = signals_df.iloc[gi]["signal_strength"]
            else:
                gi_signal = "HOLD"
                gi_strength = "weak"

            gp = compute_grid_params(
                bb_width_pct=bb_width_pct,
                atr_pct=atr_pct,
                adx_value=gi_adx,
                hmm_state=hmm_st,
                ml_signal=gi_signal,
                ml_signal_strength=gi_strength,
                currency=currency,
            )

            if gp["active"]:
                grid_bars_active += 1
                if not grid_active:
                    grid_active = True
                    bb_step = (bbu - bbl) / (GRID_NUM_LEVELS + 1)
                    min_step = c_atr * GRID_MIN_STEP_ATR_MULT * gp["step_mult"] if not pd.isna(c_atr) else bb_step
                    grid_step = max(bb_step, min_step)
                    actual_levels = max(2, int((bbu - bbl) / grid_step) - 1)
                    grid_levels = [bbl + grid_step * (k + 1) for k in range(actual_levels)]
                    grid_fills = {lvl: {"filled": False, "buy_price": 0.0} for lvl in grid_levels}

                g_order_size = gp["order_size_usd"]
                g_max_fills = gp["max_fills"]
                grid_size_sum += g_order_size
                grid_fills_sum += g_max_fills

                open_count = sum(1 for v in grid_fills.values() if v["filled"])
                for lvl in grid_levels:
                    if not grid_fills[lvl]["filled"] and c_low <= lvl:
                        if open_count < g_max_fills:
                            grid_fills[lvl] = {"filled": True, "buy_price": lvl}
                            open_count += 1
                    elif grid_fills[lvl]["filled"] and c_high >= lvl + grid_step:
                        buy_price = grid_fills[lvl]["buy_price"]
                        pnl = (grid_step / buy_price) * g_order_size
                        fee_cost = GRID_FEE_PER_FILL * g_order_size
                        pnl -= fee_cost
                        if pnl > 0:
                            grid_trades.append({
                                "time": history["date"].iloc[gi],
                                "level": lvl,
                                "pnl": pnl,
                            })
                            grid_total_pnl += pnl
                            grid_fee_total += fee_cost
                        grid_fills[lvl] = {"filled": False, "buy_price": 0.0}
                        open_count -= 1
            else:
                br = gp["block_reason"]
                if br in grid_block_counts:
                    grid_block_counts[br] += 1
                if grid_active:
                    grid_active = False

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
    trailing_trades = trades_df[trades_df["exit_reason"] == "TRAILING"]
    time_trades = trades_df[trades_df["exit_reason"] == "TIME"]
    
    logging.info(f"\n{'='*50}")
    logging.info(f"📊 РЕЗУЛЬТАТЫ {currency} ({horizon}) [ADAPTIVE ATR]")
    logging.info(f"{'='*50}")
    logging.info(f"Условия Bybit:")
    logging.info(f"  Комиссия: {'Maker' if USE_MAKER_ORDERS else 'Taker'} ({MAKER_FEE*100 if USE_MAKER_ORDERS else TAKER_FEE*100:.2f}% вход, {TAKER_FEE*100:.2f}% выход)")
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
    
    trailing_avg_pnl = trailing_trades["pnl_pct"].mean() if len(trailing_trades) > 0 else 0
    trailing_winrate = (trailing_trades["pnl_pct"] > 0).mean() * 100 if len(trailing_trades) > 0 else 0

    logging.info(f"По причинам закрытия:")
    logging.info(f"  SL:       {len(sl_trades):3d} ({len(sl_trades)/num_trades*100:5.1f}%), Avg PnL={sl_avg_pnl:+.2f}%")
    logging.info(f"  TP→TRAIL: {len(trailing_trades):3d} ({len(trailing_trades)/num_trades*100:5.1f}%), Avg PnL={trailing_avg_pnl:+.2f}%, WR={trailing_winrate:.1f}%")
    logging.info(f"  TIMEOUT:  {len(timeout_trades):3d} ({len(timeout_trades)/num_trades*100:5.1f}%), Avg PnL={timeout_avg_pnl:+.2f}%, WR={timeout_winrate:.1f}%")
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
    # 💰 ПАРАЛЛЕЛЬНЫЕ СТРАТЕГИИ
    # ==================================================================
    signal_pnl = total_return
    logging.info(f"\n{'='*50}")
    logging.info(f"💰 ПАРАЛЛЕЛЬНЫЕ СТРАТЕГИИ {currency} ({horizon})")
    logging.info(f"{'='*50}")
    logging.info(f"  Сигнальная стратегия PnL: {signal_pnl:+.2f}%")
    if GRID_ENABLED:
        logging.info(f"  Grid Trading v4 (ML-enhanced):")
        logging.info(f"    PnL:            {grid_total_pnl:+.4f} USD ({len(grid_trades)} fill-ов)")
        if grid_fee_total > 0:
            logging.info(f"    Комиссии:       {-grid_fee_total:+.4f} USD (по {GRID_FEE_PER_FILL*100:.2f}% за круг)")
        total_grid_bars = len(history) - lookback
        logging.info(f"    Баров активен:  {grid_bars_active} / {total_grid_bars} ({grid_bars_active/max(1,total_grid_bars)*100:.1f}%)")
        logging.info(f"    Блокировки:")
        logging.info(f"      HMM != 0:     {grid_block_counts['hmm']}")
        logging.info(f"      BB узкий:     {grid_block_counts['bb_narrow']}")
        logging.info(f"      ADX > порог:  {grid_block_counts['adx']}  ← NEW")
        logging.info(f"      ML сигнал:    {grid_block_counts['ml_signal']}  ← NEW")
        if grid_bars_active > 0:
            avg_size = grid_size_sum / grid_bars_active
            avg_fills = grid_fills_sum / grid_bars_active
            logging.info(f"    Адаптивные параметры (средние за активные бары):")
            logging.info(f"      Order size:   ${avg_size:.2f}")
            logging.info(f"      Max fills:    {avg_fills:.1f}")
    else:
        logging.info(f"  Grid Trading:             ОТКЛЮЧЁН")
    logging.info(f"  Доп. доход:                {grid_total_pnl:+.4f} USD")
    logging.info(f"{'='*50}")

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


# =====================================================================
# Ранг силы сигнала для приоритизации (синхрон с live_monitor)
# =====================================================================
STRENGTH_RANK = {"weak": 1, "strong": 2, "very_strong": 3}


def _select_best_signal(candidates: list[dict]) -> dict | None:
    """
    Выбрать лучший сигнал из кандидатов от разных монет.
    Ранжирование: signal_strength → confidence → ADX → ликвидность (BTC).
    Полная синхронизация с live_monitor._select_best_signal.
    """
    if not candidates:
        return None

    def sort_key(c):
        sr = STRENGTH_RANK.get(c["signal_strength"], 0)
        conf = c["confidence"]
        adx = c["adx_value"] if c["adx_value"] is not None and not pd.isna(c["adx_value"]) else 0
        is_btc = 1 if c["currency"] == "BTC_USDT" else 0
        return (sr, conf, adx, is_btc)

    return max(candidates, key=sort_key)


def _prepare_currency_backtest_data(currency: str, horizon: str, lookback: int, max_holding_period: int):
    history_file = os.path.join("data_exports", f"unified_data_{currency}.csv")
    if not os.path.exists(history_file):
        logging.warning(f"  Файл не найден: {history_file}, пропускаем {currency}")
        return None

    history = pd.read_csv(history_file)
    history = _normalize_unified_dataframe_dates(history)
    if len(history) < lookback + max_holding_period:
        logging.warning(f"  Недостаточно данных для {currency} ({len(history)} строк)")
        return None

    try:
        models, transformers = load_model_and_transformer(currency, horizon=horizon)
    except Exception as e:
        logging.error(f"  Ошибка загрузки моделей {currency}: {e}")
        return None

    high_low = history["high_price"] - history["low_price"]
    high_close = np.abs(history["high_price"] - history["close_price"].shift())
    low_close = np.abs(history["low_price"] - history["close_price"].shift())
    tr = pd.DataFrame({"hl": high_low, "hc": high_close, "lc": low_close}).max(axis=1)
    atr_series = tr.rolling(14, min_periods=1).mean()

    try:
        import ta
        adx_indicator = ta.trend.ADXIndicator(
            history["high_price"], history["low_price"], history["close_price"], window=14
        )
        adx_series = adx_indicator.adx()
    except Exception:
        adx_series = pd.Series([30.0] * len(history))

    returns_series = history["close_price"].pct_change()
    rolling_vol_cb = returns_series.rolling(5, min_periods=1).std()
    expanding_vol_cb = returns_series.expanding(min_periods=5).std()

    logging.info(f"  Предвычисление сигналов {currency}...")
    signals_df = precompute_signals_bulk(
        history,
        models,
        transformers,
        horizon=horizon,
        currency=currency,
        lookback=lookback,
        adx_series=adx_series,
    )
    date_to_idx = {d: i for i, d in enumerate(history["date"])}
    regime_series = (
        detect_regimes(history)
        if len(history) >= 100
        else pd.Series(["transition"] * len(history), index=history.index)
    )
    return currency, {
        "history": history,
        "signals": signals_df,
        "regimes": regime_series,
        "atr": atr_series,
        "adx": adx_series,
        "rolling_vol": rolling_vol_cb,
        "expanding_vol": expanding_vol_cb,
        "date_to_idx": date_to_idx,
    }


# =====================================================================
# ПОРТФЕЛЬНЫЙ БЭКТЕСТ — воспроизводит логику live_monitor:
#   - Каждый бар: собрать сигналы со всех монет
#   - Выбрать один лучший (strength > confidence > ADX > BTC)
#   - Одна позиция за раз
# =====================================================================
def run_portfolio_backtest(lookback=DEFAULT_LOOKBACK, verbose=False, precompute_workers=0):
    """
    Портфельный бэктест: одна позиция за раз, выбор лучшего сигнала
    среди всех монет — как в live_monitor.
    """
    currencies = list(BACKTEST_FILTERS.keys())
    horizon = "24h"
    max_holding_period = MAX_HOLDING_PERIODS.get(horizon, 36)
    adaptive_cfg = AdaptiveController.build_from_csv(
        base_pairs=set(ALLOWED_SIGNAL_COINS_24H),
        attempts_csv=os.path.join("predictions", "prediction_attempts.csv"),
        base_conf=MIN_CONFIDENCE_LONG_24H,
        max_conf=0.75,
        max_conf_step=0.03,
        default_regime_conf_mult=REGIME_CONF_MULT,
    )
    adaptive_signal_coins = set(adaptive_cfg.get("active_pairs", ALLOWED_SIGNAL_COINS_24H))
    conf_long_floor = float(adaptive_cfg.get("min_conf_long_24h", MIN_CONFIDENCE_LONG_24H))
    conf_short_floor = float(adaptive_cfg.get("min_conf_short_24h", MIN_CONFIDENCE_SHORT_24H))
    regime_mult = adaptive_cfg.get("regime_conf_mult", REGIME_CONF_MULT)
    conf_calibrator = ConfidenceCalibrator.build_from_csv()
    signal_gate = SignalQualityGate.build_from_csv(
        base_conf_floor=min(MIN_CONFIDENCE_LONG_24H, MIN_CONFIDENCE_SHORT_24H),
        lookback_per_pair=140,
        recency_halflife_days=21.0,
    )
    logging.info(
        "🧠 Adaptive(backtest): pairs=%d long_conf=%.2f short_conf=%.2f",
        len(adaptive_signal_coins),
        conf_long_floor,
        conf_short_floor,
    )

    # ===================== Phase 1: Загрузка и предвычисление ===========
    logging.info(f"📦 Загрузка данных и моделей для {len(currencies)} монет: {currencies}")
    currency_data = {}
    requested_workers = int(precompute_workers or 0)
    if requested_workers <= 0:
        cpu = os.cpu_count() or 2
        workers = max(2, min(8, cpu))
    else:
        workers = max(1, requested_workers)
    if workers == 1:
        for currency in currencies:
            prepared = _prepare_currency_backtest_data(
                currency=currency,
                horizon=horizon,
                lookback=lookback,
                max_holding_period=max_holding_period,
            )
            if prepared is None:
                continue
            cur, payload = prepared
            currency_data[cur] = payload
    else:
        logging.info("⚙️ Параллельная подготовка монет: workers=%d", workers)
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [
                executor.submit(
                    _prepare_currency_backtest_data,
                    currency,
                    horizon,
                    lookback,
                    max_holding_period,
                )
                for currency in currencies
            ]
            for fut in as_completed(futures):
                prepared = fut.result()
                if prepared is None:
                    continue
                cur, payload = prepared
                currency_data[cur] = payload

    if not currency_data:
        logging.error("Нет данных ни по одной монете.")
        return

    # ===================== Phase 2: Общий диапазон дат ==================
    all_date_sets = [set(cd["history"]["date"]) for cd in currency_data.values()]
    common_dates_raw = sorted(set.intersection(*all_date_sets))

    if not common_dates_raw:
        sample = next(iter(currency_data.values()))["history"]["date"]
        logging.error(
            "Пересечение дат по всем монетам пусто (0 общих меток времени). "
            "Проверьте, что по всем парам одна и та же сетка свечей и что даты в CSV "
            "парсятся одинаково (tz-aware vs naive ломает пересечение — используйте "
            "актуальный backtest.py с нормализацией дат)."
        )
        if len(sample) > 0:
            logging.error(
                f"  Пример date у первой монеты: {sample.iloc[0]!r} (dtype={sample.dtype})"
            )
        return

    # Ограничиваем общий период бэктеста снизу по календарной дате
    common_dates = [d for d in common_dates_raw if d.date() >= BACKTEST_START_DATE]

    if not common_dates:
        logging.error(
            f"После фильтра BACKTEST_START_DATE={BACKTEST_START_DATE} не осталось общих дат "
            f"(в пересечении до фильтра: {len(common_dates_raw)}). "
            f"Сдвиньте BACKTEST_START_DATE назад или расширьте историю в БД / prepare_data."
        )
        return

    # Оставляем даты, где у КАЖДОЙ монеты idx >= lookback
    valid_dates = []
    for d in common_dates:
        ok = True
        for cd in currency_data.values():
            idx = cd["date_to_idx"].get(d)
            if idx is None or idx < lookback:
                ok = False
                break
        if ok:
            valid_dates.append(d)

    if len(valid_dates) < max_holding_period + 1:
        logging.error(
            f"Слишком мало валидных общих дат ({len(valid_dates)}) для бэктеста "
            f"(нужно >= {max_holding_period + 1}, с учётом lookback={lookback}). "
            f"Общих дат после фильтра по дате: {len(common_dates)}."
        )
        return

    logging.info(f"📅 Общий диапазон: {valid_dates[0].date()} → {valid_dates[-1].date()}, "
                 f"{len(valid_dates)} дат")

    # ===================== Phase 3: Основной цикл ======================
    # Режим "несколько ордеров": по одному на каждый сильный/очень сильный сигнал (макс. 1 позиция на монету)
    balance = 1.0
    open_positions = []  # список позиций: каждая dict с currency, type, entry_*, sl/tp, trade_size, row
    trades = []
    equity_curve = []
    cooldown_until_i = 0

    skip_atr = 0
    skip_hold = 0
    skip_filter = 0
    side_diag = defaultdict(int)

    total_iterations = len(valid_dates)
    start_time = time.time()
    last_log_pct = -1

    for date_i, current_date in enumerate(valid_dates):
        progress_pct = date_i / total_iterations * 100
        if int(progress_pct) // 10 > int(last_log_pct) // 10:
            elapsed = time.time() - start_time
            eta = elapsed / max(date_i, 1) * (total_iterations - date_i)
            logging.info(
                f"  Прогресс: {progress_pct:.0f}% | "
                f"Время: {int(elapsed//60)}м{int(elapsed%60)}с | "
                f"ETA: {int(eta//60)}м{int(eta%60)}с | "
                f"Сделок: {len(trades)} | Позиций: {len(open_positions)} | Баланс: {balance:.4f}"
            )
            last_log_pct = progress_pct

        # ------ A. Закрытие позиций по SL/TP/TIMEOUT ------
        still_open = []
        for pos in open_positions:
            pos_cur = pos["currency"]
            cd = currency_data.get(pos_cur)
            if cd is None:
                still_open.append(pos)
                continue
            idx = cd["date_to_idx"].get(current_date)
            if idx is None:
                still_open.append(pos)
                continue

            bars_held = date_i - pos["entry_date_i"]
            candle_high = cd["history"]["high_price"].iloc[idx]
            candle_low = cd["history"]["low_price"].iloc[idx]
            current_price = cd["history"]["close_price"].iloc[idx]

            should_close = False
            exit_reason = None
            exit_price = None

            # --- Trailing Stop: обновляем SL если trailing активен ---
            if pos.get("trailing_active", False):
                extreme = candle_high if pos["type"] == "LONG" else candle_low
                pos["sl_price"] = _trailing_sl(
                    pos["type"], pos["entry_price"], pos["tp_pct"], extreme, pos["sl_price"],
                )

            if pos["type"] == "LONG":
                if candle_low <= pos["sl_price"]:
                    should_close = True
                    exit_reason = "TRAILING" if pos.get("trailing_active") else "SL"
                    exit_price = pos["sl_price"] * (1 - DEFAULT_SLIPPAGE)
                elif not pos.get("trailing_active") and candle_high >= pos["tp_price"]:
                    pos["trailing_active"] = True
                    pos["sl_price"] = _trailing_sl(
                        pos["type"], pos["entry_price"], pos["tp_pct"], candle_high, pos["sl_price"],
                    )
            else:
                if candle_high >= pos["sl_price"]:
                    should_close = True
                    exit_reason = "TRAILING" if pos.get("trailing_active") else "SL"
                    exit_price = pos["sl_price"] * (1 + DEFAULT_SLIPPAGE)
                elif not pos.get("trailing_active") and candle_low <= pos["tp_price"]:
                    pos["trailing_active"] = True
                    pos["sl_price"] = _trailing_sl(
                        pos["type"], pos["entry_price"], pos["tp_pct"], candle_low, pos["sl_price"],
                    )

            if not should_close and bars_held >= max_holding_period:
                should_close, exit_reason = True, "TIMEOUT"
                exit_price = current_price * (
                    1 - DEFAULT_SLIPPAGE if pos["type"] == "LONG" else 1 + DEFAULT_SLIPPAGE
                )

            if should_close:
                exit_fee = TAKER_FEE if exit_reason in ("SL", "TP", "TRAILING") else (
                    MAKER_FEE if USE_MAKER_ORDERS else TAKER_FEE
                )
                if pos["type"] == "LONG":
                    pnl_pct = (exit_price - pos["entry_price"]) / pos["entry_price"]
                else:
                    pnl_pct = (pos["entry_price"] - exit_price) / pos["entry_price"]
                pnl_pct -= (pos["entry_fee_rate"] + exit_fee)

                leverage = LEVERAGE_BY_STRENGTH.get(pos["signal_strength"], 1)
                pnl_effective = pnl_pct * leverage
                trade_size = pos["trade_size"]
                balance += pnl_effective * trade_size

                if pos["type"] == "LONG":
                    actual_move = (exit_price - pos["entry_price"]) / pos["entry_price"] * 100
                else:
                    actual_move = (pos["entry_price"] - exit_price) / pos["entry_price"] * 100
                row = pos["row"]
                trades.append({
                    "currency": pos["currency"],
                    "entry_time": pos["entry_date"],
                    "exit_time": current_date,
                    "type": pos["type"],
                    "entry_price": pos["entry_price"],
                    "exit_price": exit_price,
                    "pnl_pct": pnl_effective * 100,
                    "actual_move_pct": actual_move,
                    "confidence": pos["confidence"],
                    "signal_strength": pos["signal_strength"],
                    "adx": pos["adx_value"],
                    "bars_held": bars_held,
                    "exit_reason": exit_reason,
                    "sl_pct": pos["sl_pct"] * 100,
                    "tp_pct": pos["tp_pct"] * 100,
                    "proba_long": row.get("proba_long", 0),
                    "proba_hold": row.get("proba_hold", 0),
                    "proba_short": row.get("proba_short", 0),
                    "hmm_state": int(row.get("hmm_state", -1)),
                })
                if pnl_effective < 0 and COOLDOWN_AFTER_LOSS > 0:
                    cooldown_until_i = date_i + COOLDOWN_AFTER_LOSS
            else:
                still_open.append(pos)

        open_positions = still_open

        # ------ B. Новые сигналы: по одному ордеру на каждый сильный (макс. 1 на монету) ------
        if date_i < cooldown_until_i:
            equity_curve.append({"date": current_date, "balance": balance})
            continue

        open_currencies = {p["currency"] for p in open_positions}
        candidates = []

        for currency, cd in currency_data.items():
            # Сигнальная часть портфеля торгует только монеты из SIGNAL_PAIRS
            if currency not in adaptive_signal_coins:
                continue
            if currency in open_currencies:
                continue
            idx = cd["date_to_idx"][current_date]
            current_price = cd["history"]["close_price"].iloc[idx]
            atr = cd["atr"].iloc[idx]

            estimated_fee = (MAKER_FEE if USE_MAKER_ORDERS else TAKER_FEE) * 2
            breakeven_move = current_price * (estimated_fee + 2 * DEFAULT_SLIPPAGE)
            if pd.isna(atr) or atr < breakeven_move * 2.0:
                skip_atr += 1
                continue

            rv = cd["rolling_vol"].iloc[idx]
            ev = cd["expanding_vol"].iloc[idx]
            if not pd.isna(rv) and not pd.isna(ev) and ev > 0:
                if rv > 3.0 * ev:
                    skip_atr += 1
                    continue

            row = cd["signals"].iloc[idx]
            signal = row["signal"]
            if signal not in ("LONG", "SHORT"):
                skip_hold += 1
                continue
            side_diag[f"raw_{signal.lower()}"] += 1

            signal_strength = row["signal_strength"]
            confidence = row["confidence"]
            entry_adx = row["adx_value"]
            entry_hmm_state = int(row.get("hmm_state", -1))

            # Фильтр силы сигнала: для 24h LONG/SHORT допускаем strong+very_strong.
            if signal == "LONG" and signal_strength not in MIN_STRENGTH_FOR_LONG_24H:
                skip_filter += 1
                side_diag["drop_strength_long"] += 1
                continue
            if signal == "SHORT" and signal_strength not in MIN_STRENGTH_FOR_SHORT_24H:
                skip_filter += 1
                side_diag["drop_strength_short"] += 1
                continue
            regime_name = str(cd["regimes"].iloc[idx]) if idx < len(cd["regimes"]) else "transition"
            confidence = conf_calibrator.calibrate(currency, signal, confidence, regime=regime_name)
            cf = BACKTEST_FILTERS.get(currency, {}).get(horizon, {})
            if signal == "LONG":
                conf_floor = min(
                    0.80,
                    max(0.35, conf_long_floor * float(regime_mult.get("LONG", {}).get(regime_name, 1.0))),
                )
                coin_conf_floor = cf.get("min_confidence_long")
                if coin_conf_floor is not None:
                    conf_floor = max(conf_floor, float(coin_conf_floor))
            else:
                conf_floor = min(
                    0.80,
                    max(0.35, conf_short_floor * float(regime_mult.get("SHORT", {}).get(regime_name, 1.0))),
                )
                coin_conf_floor = cf.get("min_confidence_short")
                if coin_conf_floor is not None:
                    conf_floor = max(conf_floor, float(coin_conf_floor))
            if signal == "LONG" and confidence < conf_floor:
                skip_filter += 1
                side_diag["drop_conf_long"] += 1
                continue
            if signal == "SHORT" and confidence < conf_floor:
                skip_filter += 1
                side_diag["drop_conf_short"] += 1
                continue
            allowed, _reason = signal_gate.should_take(
                currency=currency,
                signal=signal,
                confidence=float(confidence),
                regime=regime_name,
            )
            if not allowed:
                skip_filter += 1
                side_diag[f"drop_gate_{signal.lower()}"] += 1
                continue
            if signal_strength == "strong":
                sig_proba = row.get("proba_long", 0) if signal == "LONG" else row.get("proba_short", 0)
                if sig_proba < 0.28:
                    skip_filter += 1
                    side_diag[f"drop_proba_{signal.lower()}"] += 1
                    continue

            adx_for_filter = None if (entry_adx is None or pd.isna(entry_adx)) else float(entry_adx)
            passed_filter, _reason = check_coin_signal_filter(
                signal=signal,
                adx_value=adx_for_filter,
                hmm_state=entry_hmm_state,
                currency_filters=cf,
            )
            if not passed_filter:
                skip_filter += 1
                side_diag[f"drop_coin_filter_{signal.lower()}"] += 1
                continue

            side_diag[f"pass_filters_{signal.lower()}"] += 1
            candidates.append({
                "currency": currency,
                "signal": signal,
                "signal_strength": signal_strength,
                "confidence": confidence,
                "adx_value": entry_adx,
                "idx": idx,
                "current_price": current_price,
                "atr": atr,
                "row": row,
            })

        # Открываем только top-N сигналов за шаг (ограничение портфельного риска).
        candidates.sort(
            key=lambda s: (
                {"weak": 1, "strong": 2, "very_strong": 3}.get(s.get("signal_strength", "weak"), 0),
                float(s.get("confidence", 0)),
                float(s.get("adx_value") or 0),
            ),
            reverse=True,
        )
        selected_candidates = []
        side_open = {
            "LONG": sum(1 for p in open_positions if p.get("type") == "LONG"),
            "SHORT": sum(1 for p in open_positions if p.get("type") == "SHORT"),
        }
        side_new = {"LONG": 0, "SHORT": 0}
        for c in candidates:
            if len(selected_candidates) >= MAX_NEW_ENTRIES_PER_STEP:
                side = str(c.get("signal", "")).upper()
                if side in ("LONG", "SHORT"):
                    side_diag[f"drop_topn_{side.lower()}"] += 1
                continue
            side = str(c.get("signal", "")).upper()
            if side in ("LONG", "SHORT"):
                total_after = side_open["LONG"] + side_open["SHORT"] + side_new["LONG"] + side_new["SHORT"] + 1
                side_after = side_open[side] + side_new[side] + 1
                side_share = side_after / max(1, total_after)
                if side_share > MAX_SIDE_EXPOSURE_SHARE:
                    opp = "SHORT" if side == "LONG" else "LONG"
                    has_opp = any(str(x.get("signal", "")).upper() == opp for x in candidates)
                    if has_opp:
                        side_diag[f"drop_side_share_{side.lower()}"] += 1
                        continue
                side_new[side] += 1
            selected_candidates.append(c)
            if side in ("LONG", "SHORT"):
                side_diag[f"selected_{side.lower()}"] += 1
        candidates = selected_candidates

        # Открываем по одной позиции на каждый прошедший фильтры сигнал (разные монеты)
        for best in candidates:
            cur = best["currency"]
            sig = best["signal"]
            cprice = best["current_price"]
            sig_strength = best["signal_strength"]

            entry_price = cprice * (1 + DEFAULT_SLIPPAGE if sig == "LONG" else 1 - DEFAULT_SLIPPAGE)
            entry_fee = MAKER_FEE if USE_MAKER_ORDERS else TAKER_FEE

            cur_atr = best["atr"]
            sl_mult = ADAPTIVE_SL_MULTIPLIERS.get(sig_strength, 2.0)
            tp_mult = ADAPTIVE_TP_MULTIPLIERS.get(sig_strength, 1.5)
            sl_from_atr = (cur_atr * sl_mult) / cprice
            tp_from_atr = (cur_atr * tp_mult) / cprice
            stop_loss_pct = max(ADAPTIVE_SL_MIN, min(ADAPTIVE_SL_MAX, sl_from_atr))
            take_profit_pct = max(ADAPTIVE_TP_MIN, min(ADAPTIVE_TP_MAX, tp_from_atr))

            if sig == "LONG":
                sl_price = entry_price * (1 - stop_loss_pct)
                tp_price = entry_price * (1 + take_profit_pct)
            else:
                sl_price = entry_price * (1 + stop_loss_pct)
                tp_price = entry_price * (1 - take_profit_pct)

            trade_size = max(balance * POSITION_SIZE_PCT, MIN_ORDER_USD / INITIAL_BALANCE_USD)
            open_positions.append({
                "currency": cur,
                "type": sig,
                "entry_price": entry_price,
                "entry_date": current_date,
                "entry_date_i": date_i,
                "entry_fee_rate": entry_fee,
                "sl_price": sl_price,
                "tp_price": tp_price,
                "sl_pct": stop_loss_pct,
                "tp_pct": take_profit_pct,
                "signal_strength": sig_strength,
                "confidence": best["confidence"],
                "adx_value": best["adx_value"],
                "row": best["row"],
                "trade_size": trade_size,
                "trailing_active": False,
            })

        equity_curve.append({"date": current_date, "balance": balance})

    # =====================================================================
    # Фоновые стратегии: Grid Trading (только монеты из CRYPTOPAIRS)
    # =====================================================================
    port_grid_total = 0.0
    port_grid_count = 0
    port_grid_fee_total = 0.0
    grid_by_currency: dict[str, float] = {}
    port_grid_block_counts = {"hmm": 0, "bb_narrow": 0, "adx": 0, "ml_signal": 0}
    port_grid_bars_active = 0
    port_grid_size_sum = 0.0
    port_grid_fills_sum = 0
    _grid_coins = set(django_settings.CRYPTOPAIRS_UNDERSCORE)

    for cur, cd in currency_data.items():
        if cur not in _grid_coins:
            continue
        cp = cd["history"]["close_price"]

        # --- Grid v4: ML-enhanced filters + adaptive sizing ---
        grid_pnl_cur = 0.0
        if GRID_ENABLED:
            bbl, bbu = _compute_bb(cp, GRID_BB_WINDOW)
            g_atr = _compute_atr(
                cd["history"]["high_price"], cd["history"]["low_price"], cp, GRID_ATR_WINDOW
            )
            sigs = cd["signals"]
            hmm_col = sigs["hmm_state"] if "hmm_state" in sigs.columns else pd.Series([-1] * len(sigs))
            adx_col = cd["adx"]

            g_active = False
            g_levels = []
            g_fills = {}
            g_step = 0.0
            g_order_size = GRID_ORDER_SIZE_USD
            for gi in range(len(cp)):
                hst = int(hmm_col.iloc[gi]) if gi < len(hmm_col) else -1
                bl = bbl.iloc[gi] if gi < len(bbl) else np.nan
                bu = bbu.iloc[gi] if gi < len(bbu) else np.nan
                ch = cd["history"]["high_price"].iloc[gi]
                cl = cd["history"]["low_price"].iloc[gi]
                cc = cp.iloc[gi]
                ca = g_atr.iloc[gi] if gi < len(g_atr) else np.nan

                bb_valid = not pd.isna(bl) and not pd.isna(bu) and bu > bl
                bb_w = (bu - bl) / cc if bb_valid and cc > 0 else 0
                atr_pct = ca / cc if not pd.isna(ca) and cc > 0 else 0

                gi_adx = float(adx_col.iloc[gi]) if gi < len(adx_col) and not pd.isna(adx_col.iloc[gi]) else None

                # Реальные ML-сигналы только для монет из SIGNAL_PAIRS_UNDERSCORE;
                # для остальных грид не блокируется по ML (HOLD/weak).
                if cur in django_settings.SIGNAL_PAIRS_UNDERSCORE and gi < len(sigs):
                    gi_signal = sigs.iloc[gi]["signal"]
                    gi_strength = sigs.iloc[gi]["signal_strength"]
                else:
                    gi_signal = "HOLD"
                    gi_strength = "weak"

                gp = compute_grid_params(
                    bb_width_pct=bb_w,
                    atr_pct=atr_pct,
                    adx_value=gi_adx,
                    hmm_state=hst,
                    ml_signal=gi_signal,
                    ml_signal_strength=gi_strength,
                    currency=cur,
                )

                if gp["active"]:
                    port_grid_bars_active += 1
                    if not g_active:
                        g_active = True
                        bb_step = (bu - bl) / (GRID_NUM_LEVELS + 1)
                        min_step = ca * GRID_MIN_STEP_ATR_MULT * gp["step_mult"] if not pd.isna(ca) else bb_step
                        g_step = max(bb_step, min_step)
                        actual_lvls = max(2, int((bu - bl) / g_step) - 1)
                        g_levels = [bl + g_step * (k + 1) for k in range(actual_lvls)]
                        g_fills = {lvl: {"filled": False, "bp": 0.0} for lvl in g_levels}

                    g_order_size = gp["order_size_usd"]
                    g_max_fills = gp["max_fills"]
                    port_grid_size_sum += g_order_size
                    port_grid_fills_sum += g_max_fills

                    g_open = sum(1 for v in g_fills.values() if v["filled"])
                    for lvl in g_levels:
                        if not g_fills[lvl]["filled"] and cl <= lvl:
                            if g_open < g_max_fills:
                                g_fills[lvl] = {"filled": True, "bp": lvl}
                                g_open += 1
                        elif g_fills[lvl]["filled"] and ch >= lvl + g_step:
                            bp = g_fills[lvl]["bp"]
                            pnl = (g_step / bp) * g_order_size
                            fee_cost = GRID_FEE_PER_FILL * g_order_size
                            pnl -= fee_cost
                            if pnl > 0:
                                grid_pnl_cur += pnl
                                port_grid_total += pnl
                                port_grid_count += 1
                                port_grid_fee_total += fee_cost
                            g_fills[lvl] = {"filled": False, "bp": 0.0}
                            g_open -= 1
                else:
                    br = gp["block_reason"]
                    if br in port_grid_block_counts:
                        port_grid_block_counts[br] += 1
                    if g_active:
                        g_active = False

        if grid_pnl_cur > 0:
            grid_by_currency[cur] = grid_pnl_cur

    # ===================== Phase 4: Статистика ==========================
    trades_df = pd.DataFrame(trades)
    equity_df = pd.DataFrame(equity_curve)

    if verbose:
        logging.info(f"  [verbose] Пропуски: ATR={skip_atr}, HOLD={skip_hold}, Filter={skip_filter}")
        if side_diag:
            logging.info(
                "  [verbose] Стороны (raw): LONG=%s SHORT=%s",
                side_diag.get("raw_long", 0),
                side_diag.get("raw_short", 0),
            )
            logging.info(
                "  [verbose] После фильтров: LONG=%s SHORT=%s",
                side_diag.get("pass_filters_long", 0),
                side_diag.get("pass_filters_short", 0),
            )
            logging.info(
                "  [verbose] Выбрано в top-N: LONG=%s SHORT=%s",
                side_diag.get("selected_long", 0),
                side_diag.get("selected_short", 0),
            )
            logging.info(
                "  [verbose] Отсев LONG: strength=%s conf=%s gate=%s coin_filter=%s topN=%s side_share=%s",
                side_diag.get("drop_strength_long", 0),
                side_diag.get("drop_conf_long", 0),
                side_diag.get("drop_gate_long", 0),
                side_diag.get("drop_coin_filter_long", 0),
                side_diag.get("drop_topn_long", 0),
                side_diag.get("drop_side_share_long", 0),
            )
            logging.info(
                "  [verbose] Отсев SHORT: strength=%s conf=%s gate=%s coin_filter=%s topN=%s side_share=%s",
                side_diag.get("drop_strength_short", 0),
                side_diag.get("drop_conf_short", 0),
                side_diag.get("drop_gate_short", 0),
                side_diag.get("drop_coin_filter_short", 0),
                side_diag.get("drop_topn_short", 0),
                side_diag.get("drop_side_share_short", 0),
            )

    if len(trades_df) == 0:
        logging.warning("Нет сделок для анализа")
        return

    total_return = (balance - 1.0) * 100
    max_drawdown = (
        (equity_df["balance"].cummax() - equity_df["balance"]).max()
        / equity_df["balance"].cummax().max()
    ) * 100
    num_trades = len(trades_df)
    win_rate = (trades_df["pnl_pct"] > 0).mean() * 100
    avg_win = trades_df[trades_df["pnl_pct"] > 0]["pnl_pct"].mean() if (trades_df["pnl_pct"] > 0).any() else 0
    avg_loss = trades_df[trades_df["pnl_pct"] < 0]["pnl_pct"].mean() if (trades_df["pnl_pct"] < 0).any() else 0

    logging.info(f"\n{'='*60}")
    logging.info(f"📊 РЕЗУЛЬТАТЫ ПОРТФЕЛЬНОГО БЭКТЕСТА [ADAPTIVE ATR]")
    logging.info(f"Режим:           несколько ордеров (по одному на каждый сильный сигнал, макс. 1 на монету)")
    logging.info(f"Размер ордера:   {POSITION_SIZE_PCT*100:.0f}% баланса (мин ${MIN_ORDER_USD}), депо ${INITIAL_BALANCE_USD}")
    logging.info(f"{'='*60}")
    # Для сигнальной стратегии логируем только монеты из SIGNAL_PAIRS,
    # фоновые стратегии ниже всё равно считаются по всему списку CRYPTOPAIRS.
    signal_coins = [c for c in sorted(currency_data.keys()) if c in adaptive_signal_coins]
    logging.info(f"Монеты:          {', '.join(signal_coins)}")
    logging.info(f"Горизонт:        {horizon}")
    logging.info(f"Период:          {valid_dates[0].date()} → {valid_dates[-1].date()}")
    logging.info(f"{'='*60}")
    logging.info(f"Общий доход:     {total_return:+.2f}%")
    logging.info(f"Макс. просадка:  {max_drawdown:.2f}%")
    logging.info(f"Всего сделок:    {num_trades}")
    logging.info(f"Win Rate:        {win_rate:.1f}%")
    logging.info(f"Средний выигрыш: {avg_win:+.2f}%")
    logging.info(f"Средний проигрыш:{avg_loss:+.2f}%")
    if avg_win > 0 and avg_loss < 0:
        rr = avg_win / abs(avg_loss)
        me = (win_rate / 100) * avg_win + ((100 - win_rate) / 100) * avg_loss
        logging.info(f"R/R:             {rr:.2f}")
        logging.info(f"Мат. ожидание:   {me:+.3f}% на сделку")

    # --- По монетам ---
    logging.info(f"\n{'='*60}")
    logging.info(f"📈 РАЗБИВКА ПО МОНЕТАМ")
    logging.info(f"{'='*60}")
    logging.info(f"{'Монета':<12} {'Сделки':>6} {'WR':>6} {'Avg PnL':>9} {'Total PnL':>10} {'Avg Bars':>9}")
    logging.info(f"{'-'*60}")
    for cur in sorted(currency_data.keys()):
        ct = trades_df[trades_df["currency"] == cur]
        if len(ct) == 0:
            logging.info(f"{cur:<12} {'0':>6}")
            continue
        c_wr = (ct["pnl_pct"] > 0).mean() * 100
        c_avg = ct["pnl_pct"].mean()
        c_total = ct["pnl_pct"].sum()
        c_bars = ct["bars_held"].mean()
        logging.info(f"{cur:<12} {len(ct):>6} {c_wr:>5.1f}% {c_avg:>+8.2f}% {c_total:>+9.2f}% {c_bars:>8.1f}")

    # --- По типам ---
    long_trades = trades_df[trades_df["type"] == "LONG"]
    short_trades = trades_df[trades_df["type"] == "SHORT"]
    long_wr = (long_trades["pnl_pct"] > 0).mean() * 100 if len(long_trades) > 0 else 0
    short_wr = (short_trades["pnl_pct"] > 0).mean() * 100 if len(short_trades) > 0 else 0
    logging.info(f"\nПо типам:")
    logging.info(f"  LONG:  {len(long_trades)} сделок, WR={long_wr:.1f}%")
    logging.info(f"  SHORT: {len(short_trades)} сделок, WR={short_wr:.1f}%")

    # --- По силе сигналов ---
    logging.info(f"\nПо силе сигналов:")
    for strength_name in ["weak", "strong", "very_strong"]:
        st = trades_df[trades_df["signal_strength"] == strength_name]
        if len(st) == 0:
            continue
        s_wr = (st["pnl_pct"] > 0).mean() * 100
        s_avg = st["pnl_pct"].mean()
        logging.info(f"  {strength_name:<15}: {len(st):3d} сделок, WR={s_wr:5.1f}%, Avg PnL={s_avg:+.2f}%")

    # --- По причинам закрытия ---
    logging.info(f"\nПо причинам закрытия:")
    for reason in ["SL", "TRAILING", "TIMEOUT"]:
        rt = trades_df[trades_df["exit_reason"] == reason]
        if len(rt) == 0:
            continue
        r_pct = len(rt) / num_trades * 100
        r_avg = rt["pnl_pct"].mean()
        r_wr = (rt["pnl_pct"] > 0).mean() * 100
        label = "TP→TRAIL" if reason == "TRAILING" else reason
        logging.info(f"  {label:<8}: {len(rt):3d} ({r_pct:5.1f}%), Avg PnL={r_avg:+.2f}%, WR={r_wr:.1f}%")

    # --- Помесячный PnL ---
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

    logging.info(f"\nСерии убытков подряд:")
    is_loss = (trades_df["pnl_pct"] <= 0).values
    streaks = []
    cur_streak = 0
    for loss in is_loss:
        if loss:
            cur_streak += 1
        else:
            if cur_streak > 0:
                streaks.append(cur_streak)
            cur_streak = 0
    if cur_streak > 0:
        streaks.append(cur_streak)
    if streaks:
        logging.info(f"  Макс. серия: {max(streaks)}, Средняя: {sum(streaks)/len(streaks):.1f}, "
                     f"Кол-во серий: {len(streaks)}")
    else:
        logging.info(f"  Нет убыточных серий")

    if "hmm_state" in trades_df.columns:
        hmm_trades = trades_df[trades_df["hmm_state"] >= 0]
        if len(hmm_trades) > 0:
            state_names = {0: "low-vol", 1: "medium-vol", 2: "high-vol"}
            logging.info(f"\n🧠 По HMM-режимам:")
            for st in sorted(hmm_trades["hmm_state"].unique()):
                st_t = hmm_trades[hmm_trades["hmm_state"] == st]
                st_wr = (st_t["pnl_pct"] > 0).mean() * 100
                st_avg = st_t["pnl_pct"].mean()
                st_total = st_t["pnl_pct"].sum()
                logging.info(f"  {state_names.get(int(st), f'state {st}')}: "
                             f"{len(st_t)} сделок, WR={st_wr:.1f}%, "
                             f"Avg={st_avg:+.2f}%, Total={st_total:+.2f}%")

    logging.info(f"\n{'='*60}")
    logging.info(f"💰 ПАРАЛЛЕЛЬНЫЕ СТРАТЕГИИ (портфель)")
    logging.info(f"{'='*60}")
    logging.info(f"  Сигнальная стратегия PnL: {total_return:+.2f}%")
    if GRID_ENABLED:
        logging.info(f"  Grid Trading v4 (ML-enhanced):")
        logging.info(f"    PnL:            {port_grid_total:+.4f} USD ({port_grid_count} fill-ов)")
        if port_grid_fee_total > 0:
            logging.info(f"    Комиссии:       {-port_grid_fee_total:+.4f} USD (по {GRID_FEE_PER_FILL*100:.2f}% за круг)")
        logging.info(f"    Баров активен:  {port_grid_bars_active}")
        logging.info(f"    Блокировки (все монеты суммарно):")
        logging.info(f"      HMM != 0:     {port_grid_block_counts['hmm']}")
        logging.info(f"      BB узкий:     {port_grid_block_counts['bb_narrow']}")
        logging.info(f"      ADX > порог:  {port_grid_block_counts['adx']}  ← NEW")
        logging.info(f"      ML сигнал:    {port_grid_block_counts['ml_signal']}  ← NEW")
        if port_grid_bars_active > 0:
            avg_size = port_grid_size_sum / port_grid_bars_active
            avg_fills = port_grid_fills_sum / port_grid_bars_active
            logging.info(f"    Адаптивные параметры (средние за активные бары):")
            logging.info(f"      Order size:   ${avg_size:.2f}")
            logging.info(f"      Max fills:    {avg_fills:.1f}")
    else:
        logging.info(f"  Grid Trading:             ОТКЛЮЧЁН")
    logging.info(f"  Доп. доход:                {port_grid_total:+.4f} USD")

    logging.info(f"\n{'─'*60}")
    logging.info(f"  📊 Фоновый доход по монетам:")
    logging.info(f"  {'Монета':<14} {'Grid':>10}")
    logging.info(f"  {'─'*26}")
    for cur in sorted(currency_data.keys()):
        g_pnl = grid_by_currency.get(cur, 0.0)
        if g_pnl == 0:
            continue
        logging.info(f"  {cur:<14} {g_pnl:>+10.2f}")
    logging.info(f"{'='*60}")


class Command(BaseCommand):
    help = 'Бэктест стратегии: сигнал -> вход -> выход по SL/TP'

    def add_arguments(self, parser):
        parser.add_argument('currency', nargs='?', type=str, default=None,
                            help='Конкретная монета (напр. BTC_USDT). Без аргумента — портфельный бэктест.')
        parser.add_argument('--horizon', type=str, default=None)
        parser.set_defaults(verbose=True)
        parser.add_argument(
            '--verbose',
            action='store_true',
            dest='verbose',
            help='Подробный лог (включен по умолчанию).',
        )
        parser.add_argument(
            '--no-verbose',
            action='store_false',
            dest='verbose',
            help='Отключить подробный лог.',
        )
        parser.add_argument(
            '--portfolio-workers',
            type=int,
            default=0,
            help='Потоки для подготовки монет в портфельном бэктесте (0 = авто, по умолчанию асинхронно).',
        )

    def handle(self, *args, **options):
        target_currency = options['currency']

        if not target_currency:
            logging.info("🚀 Запуск ПОРТФЕЛЬНОГО бэктеста (логика live_monitor: один ордер за раз)")
            try:
                run_portfolio_backtest(
                    lookback=DEFAULT_LOOKBACK,
                    verbose=options.get('verbose', False),
                    precompute_workers=max(1, int(options.get('portfolio_workers', 1))),
                )
            except Exception as e:
                logging.error(f"Ошибка портфельного бэктеста: {e}")
                traceback.print_exc()
            logging.info("\n✅ Бэктестирование завершено.")
            return

        logging.info("🚀 Запуск бэктеста (стратегия: адаптивные SL/TP через ATR)")

        available_models = defaultdict(set)
        if os.path.exists(MODEL_DIR):
            for filename in os.listdir(MODEL_DIR):
                if "_meta.json" in filename and filename.startswith("stacking_"):
                    try:
                        parts = filename.replace("_meta.json", "").replace("stacking_", "").split("_")
                        horizon_p, currency_p = parts[0], "_".join(parts[1:])
                        if currency_p and horizon_p:
                            available_models[currency_p].add(horizon_p)
                    except IndexError:
                        continue

        if not available_models:
            logging.error(f"Не найдено моделей в '{MODEL_DIR}'.")
            return

        target_horizon = options['horizon']
        models_to_run = defaultdict(set)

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

        total_backtests = sum(len(hs) for hs in models_to_run.values())
        current_bt = 0

        for currency, horizons in sorted(models_to_run.items()):
            for horizon in sorted(list(horizons)):
                current_bt += 1
                logging.info(f"\n--- Бэктест {current_bt}/{total_backtests}: {currency} ({horizon}) ---")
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
