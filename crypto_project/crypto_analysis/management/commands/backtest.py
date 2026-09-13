import logging
import math
import os
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

import pandas as pd
from django.conf import settings as django_settings
from django.core.management.base import BaseCommand

from crypto_analysis.ml_models.barrier_sim import stop_exit_price
from crypto_analysis.ml_models.predictions import (
    load_model_and_transformer,
    precompute_signals_bulk,
)

# Импорт модуля, а не функции: _slippage_fraction() вызывается в горячих циклах
# по барам, и import внутри неё стоил бы дороже самого расчёта.
from crypto_analysis.trading import slippage_adapter
from crypto_analysis.trading.adaptive_controller import AdaptiveController
from crypto_analysis.trading.coin_filters import (
    build_backtest_filters,
    check_coin_signal_filter,
)
from crypto_analysis.trading.confidence_calibrator import ConfidenceCalibrator
from crypto_analysis.trading.grid_backtest import simulate_grid_on_history
from crypto_analysis.trading.regime_detector import detect_regimes
from crypto_analysis.trading.signal_quality_gate import SignalQualityGate
from crypto_analysis.trading.strategy_config import (
    ADAPTIVE_SL_MAX,
    ADAPTIVE_SL_MIN,
    ADAPTIVE_SL_MULTIPLIERS,
    ADAPTIVE_TP_MAX,
    ADAPTIVE_TP_MIN,
    ADAPTIVE_TP_MULTIPLIERS,
    ADX_WINDOW,
    ATR_WINDOW,
    ATTEMPTS_CSV_PATH,
    DATA_DIR,
    DEFAULT_LOOKBACK,
    DEFAULT_MAX_HOLDING,
    GRID_FEE_PER_FILL,
    LEVERAGE_BY_STRENGTH,
    MAKER_FEE,
    # Реэкспорт: верхний зажим порога уверенности импортируют из этого модуля
    # (тест паритета backtest/live сверяет его с live_monitor).
    MAX_CONFIDENCE_FLOOR,  # noqa: F401
    MAX_HOLDING_PERIODS,
    MAX_NEW_ENTRIES_PER_CYCLE,
    MAX_SIDE_EXPOSURE_SHARE,
    MIN_BARS_FOR_REGIMES,
    MIN_CONFIDENCE_LONG_24H,
    MIN_CONFIDENCE_SHORT_24H,
    MIN_ORDER_USD,
    MIN_PROBA_FOR_STRONG_24H,
    MIN_STRENGTH_FOR_LONG_24H,
    MIN_STRENGTH_FOR_SHORT_24H,
    MODEL_DIR,
    POSITION_SIZE_PCT,
    REGIME_CONF_MULT,
    STRENGTH_RANK,
    TAKER_FEE,
)
from crypto_analysis.trading.strategy_utils import (
    compute_adx_series,
    compute_atr_series,
    compute_conf_floor,
    normalize_unified_dates,
    trailing_sl,
)

logger = logging.getLogger(__name__)

# =====================================================================
# Backtest-specific constants
# =====================================================================
USE_MAKER_ORDERS = False
INITIAL_BALANCE_USD = 100.0
COOLDOWN_AFTER_LOSS = 0
CONSECUTIVE_SIGNALS_REQUIRED = 1

# Circuit breaker: окно короткой волатильности и множитель к исторической.
CIRCUIT_BREAKER_WINDOW = 5
CIRCUIT_BREAKER_MULT = 3.0


# Множители ATR, если силы сигнала нет в ADAPTIVE_*_MULTIPLIERS.
DEFAULT_SL_MULT = 2.0
DEFAULT_TP_MULT = 1.5

_bt_currencies = sorted(
    set(django_settings.CRYPTOPAIRS_UNDERSCORE) | set(django_settings.SIGNAL_PAIRS_UNDERSCORE)
)

BACKTEST_FILTERS = build_backtest_filters(_bt_currencies)

ALLOWED_SIGNAL_COINS_24H = django_settings.SIGNAL_PAIRS_UNDERSCORE

BACKTEST_START_DATE = pd.Timestamp("2024-01-01").date()


# Разбор колонки ``date`` объединённого кадра и порог уверенности для входа
# живут в trading/strategy_utils: обе формулы обязаны совпадать с live-контуром
# побайтно, а раньше были выписаны здесь и ещё в трёх файлах. Имена оставлены
# прежними — на них ссылаются вызовы ниже и тест паритета backtest/live.
_normalize_unified_dataframe_dates = normalize_unified_dates
_compute_conf_floor = compute_conf_floor


# =====================================================================
# Проскальзывание: единая точка входа
# =====================================================================
# Раньше бэктест умножал цену на константу DEFAULT_SLIPPAGE в ~14 местах, и
# флаг REALISTIC_SLIPPAGE_ENABLED не влиял ни на что: модель проскальзывания
# просто не звалась. Теперь все эти места идут через _slippage_fraction(),
# которая делегирует в trading/slippage_adapter и передаёт туда контекст,
# доступный в точке вызова.


def _atr_pct(atr, price) -> float | None:
    """
    ATR в долях цены — вход модели проскальзывания (и impact, и time-risk
    компоненты масштабируются волатильностью).

    Возвращает None, если ATR или цена отсутствуют, нулевые, отрицательные
    или NaN: модель трактует None как «волатильность неизвестна» и уходит во
    fallback, тогда как NaN протёк бы в арифметику и отравил всю оценку.
    """
    try:
        value = float(atr) / float(price)
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    if not (value > 0.0) or not math.isfinite(value):
        return None
    return value


def _order_usd(balance: float, signal_strength: str | None = None) -> float:
    """
    Нотионал ордера в долларах — вход модели проскальзывания (physical impact
    растёт как sqrt(order_usd / depth)).

    Баланс внутри бэктеста нормирован (1.0 == INITIAL_BALANCE_USD), поэтому
    размер считается той же формулой, что и ``trade_size`` в расчёте PnL, затем
    переводится в USD и домножается на плечо силы сигнала: на бирже в стакан
    уходит именно нотионал с плечом, а не маржа.
    """
    trade_size = max(balance * POSITION_SIZE_PCT, MIN_ORDER_USD / INITIAL_BALANCE_USD)
    leverage = LEVERAGE_BY_STRENGTH.get(signal_strength, 1) if signal_strength else 1
    return trade_size * INITIAL_BALANCE_USD * leverage


def _slippage_fraction(
    *,
    symbol: str,
    side: str,
    order_usd: float | None = None,
    atr_pct: float | None = None,
    timestamp=None,
) -> float:
    """
    Единственная точка получения проскальзывания в бэктесте: доля цены,
    готовая для ``price * (1 ± frac)``.

    При ``REALISTIC_SLIPPAGE_ENABLED=0`` (дефолт) адаптер возвращает ровно
    ``DEFAULT_SLIPPAGE`` — числа бэктеста бит-в-бит те же, что были до врезки.
    При ``=1`` включается `RealisticSlippageModel`, и ATR, размер ордера и
    торговая сессия начинают влиять на цену исполнения.

    ``order_usd=None`` означает «ордер ещё не размерен» (например, добарьерная
    проверка окупаемости, где сторона и сила сигнала ещё не прочитаны). Модель
    принимает только число, поэтому передаём 0.0: при нулевом размере impact-
    компонента зануляется — ровно то поведение «нет входа», что нужно.

    ``ob_depth_top5_usd`` и ``spread_bps`` не передаются никогда: истории
    стакана у бэктеста нет, эти компоненты остаются нулевыми.
    """
    # NaT — подкласс datetime, но ломает classify_session, поэтому отсеиваем.
    ts = timestamp if isinstance(timestamp, datetime) and not pd.isna(timestamp) else None
    return slippage_adapter.get_slippage_fraction(
        symbol=symbol,
        side=side,
        order_usd=0.0 if order_usd is None else float(order_usd),
        atr_pct=atr_pct,
        timestamp=ts,
    )


def _position_exit_slippage(pos: dict, ref_price, atr, timestamp) -> float:
    """
    Проскальзывание на выход из портфельной позиции.

    Размер берём из сохранённого на входе ``trade_size`` (нормированная доля
    баланса) — переводим в USD и домножаем на плечо силы сигнала.
    """
    leverage = LEVERAGE_BY_STRENGTH.get(pos["signal_strength"], 1)
    return _slippage_fraction(
        symbol=pos["currency"],
        side=pos["type"],
        order_usd=pos["trade_size"] * INITIAL_BALANCE_USD * leverage,
        atr_pct=_atr_pct(atr, ref_price),
        timestamp=timestamp,
    )


def _sl_tp_from_atr(atr: float, price: float, signal_strength: str) -> tuple[float, float]:
    """
    Адаптивные SL/TP в долях цены: ATR x множитель силы сигнала, зажатые
    в границы ADAPTIVE_*_MIN/MAX.

    Бэктест берёт множители из strategy_config, live (adaptive_sl_tp) — из
    строки БД AdaptiveSLTPConfig, которую меняет оптимизатор. Это осознанное
    расхождение, а не единая формула.
    """
    sl_mult = ADAPTIVE_SL_MULTIPLIERS.get(signal_strength, DEFAULT_SL_MULT)
    tp_mult = ADAPTIVE_TP_MULTIPLIERS.get(signal_strength, DEFAULT_TP_MULT)
    sl_pct = max(ADAPTIVE_SL_MIN, min(ADAPTIVE_SL_MAX, (atr * sl_mult) / price))
    tp_pct = max(ADAPTIVE_TP_MIN, min(ADAPTIVE_TP_MAX, (atr * tp_mult) / price))
    return sl_pct, tp_pct


def _log_hmm_distribution(signals_df: pd.DataFrame, lookback: int, currency: str) -> None:
    """Распределение HMM-состояний по барам: без него silent failure HMM не виден."""
    if "hmm_state" not in signals_df.columns:
        return
    states = signals_df["hmm_state"].iloc[lookback:]
    total_bars = len(states)
    if total_bars == 0:
        return
    counts = states.value_counts().sort_index()
    state_names = {-1: "N/A", 0: "low-vol", 1: "medium-vol", 2: "high-vol"}
    parts = [
        f"{state_names.get(int(s), s)}={int(c)}({c / total_bars * 100:.1f}%)"
        for s, c in counts.items()
    ]
    logger.info(f"  {currency} HMM баров: {', '.join(parts)}")
    blocked = int(counts.get(0, 0)) + int(counts.get(2, 0))
    logger.info(
        f"  {currency} HMM блокирует сигналы: {blocked}/{total_bars} баров "
        f"({blocked / total_bars * 100:.1f}%)"
    )
    if len(counts) == 1:
        logger.warning(f"  ⚠ HMM SILENT FAILURE ({currency}): все бары в одном состоянии!")


def _prepare_currency_backtest_data(
    currency: str, horizon: str, lookback: int, max_holding_period: int
) -> dict | None:
    """
    Готовит всё, что нужно обеим веткам бэктеста: историю, ATR, ADX,
    короткую/историческую волатильность для circuit breaker, режимы рынка
    и предвычисленные сигналы моделей.

    История обрезается снизу по ``BACKTEST_START_DATE`` одинаково для одиночного
    и портфельного режимов: иначе индикаторы, режимы и сигналы считаются на разных
    окнах и метрики двух режимов несравнимы.
    """
    history_file = os.path.join(DATA_DIR, f"unified_data_{currency}.csv")
    if not os.path.exists(history_file):
        logger.warning(f"  Файл не найден: {history_file}, пропускаем {currency}")
        return None

    history = pd.read_csv(history_file)
    history = _normalize_unified_dataframe_dates(history)
    history = history[history["date"].dt.date >= BACKTEST_START_DATE].reset_index(drop=True)
    if len(history) < lookback + max_holding_period:
        logger.warning(f"  Недостаточно данных для {currency} ({len(history)} строк)")
        return None

    try:
        models, transformers = load_model_and_transformer(currency, horizon=horizon)
    except Exception as e:
        logger.error(f"  Ошибка загрузки моделей {currency} ({horizon}): {e}")
        return None

    atr_series = compute_atr_series(
        history["high_price"],
        history["low_price"],
        history["close_price"],
        window=ATR_WINDOW,
    )

    adx_series = compute_adx_series(history, window=ADX_WINDOW)
    if adx_series.isna().all():
        # Раньше здесь подставлялась константа 30.0 — она проходит порог ADX>=25,
        # то есть отказ ta бесшумно ОТКЛЮЧАЛ все ADX-фильтры. NaN закрывает их;
        # ряд целиком из NaN на такой длине истории означает именно отказ ta.
        logger.error(f"  Не удалось посчитать ADX для {currency}: ряд целиком NaN")

    returns_series = history["close_price"].pct_change()
    rolling_vol_cb = returns_series.rolling(CIRCUIT_BREAKER_WINDOW, min_periods=1).std()
    expanding_vol_cb = returns_series.expanding(min_periods=CIRCUIT_BREAKER_WINDOW).std()

    logger.info(f"  Предвычисление сигналов {currency} ({horizon})...")
    precomp_start = time.time()
    signals_df = precompute_signals_bulk(
        history,
        models,
        transformers,
        horizon=horizon,
        currency=currency,
        lookback=lookback,
        adx_series=adx_series,
    )
    logger.info(f"  Предвычисление {currency} завершено за {time.time() - precomp_start:.1f}с")

    _log_hmm_distribution(signals_df, lookback, currency)

    regime_series = (
        detect_regimes(history)
        if len(history) >= MIN_BARS_FOR_REGIMES
        else pd.Series(["transition"] * len(history), index=history.index)
    )
    return {
        "history": history,
        "signals": signals_df,
        "regimes": regime_series,
        "atr": atr_series,
        "adx": adx_series,
        "rolling_vol": rolling_vol_cb,
        "expanding_vol": expanding_vol_cb,
        "date_to_idx": {d: i for i, d in enumerate(history["date"])},
    }


def run_single_backtest(currency, horizon, lookback, verbose=False):
    """
    Бэктест под стратегию ручного управления фьючерсами:
    - Получаем сигнал LONG/SHORT
    - Открываем позицию с адаптивными SL/TP (ATR × множитель)
    - Держим до SL или TP (или максимум N свечей)
    - Закрываем и фиксируем результат
    """
    max_holding_period = MAX_HOLDING_PERIODS.get(horizon, DEFAULT_MAX_HOLDING)

    # --- Загрузка данных, индикаторов и предвычисленных сигналов ---
    prepared = _prepare_currency_backtest_data(
        currency=currency,
        horizon=horizon,
        lookback=lookback,
        max_holding_period=max_holding_period,
    )
    if prepared is None:
        return

    history = prepared["history"]
    signals_df = prepared["signals"]
    regime_series = prepared["regimes"]
    atr_series = prepared["atr"]
    adx_series = prepared["adx"]
    rolling_vol_cb = prepared["rolling_vol"]
    expanding_vol_cb = prepared["expanding_vol"]

    # --- Инициализация ---
    adaptive_cfg = AdaptiveController.build_from_csv(
        base_pairs={currency},
        attempts_csv=ATTEMPTS_CSV_PATH,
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

    def _exit_slip(bar_idx: int, ref_price, ref_date) -> float:
        """
        Проскальзывание на выход из текущей открытой позиции.

        Замыкание, а не аргументы: сторона, баланс и сила сигнала лежат в
        локальных переменных цикла, а звать это надо из семи мест.
        """
        return _slippage_fraction(
            symbol=currency,
            side=position,
            order_usd=_order_usd(balance, entry_signal_strength),
            atr_pct=_atr_pct(atr_series.iloc[bar_idx], ref_price),
            timestamp=ref_date,
        )

    total_iterations = len(history) - lookback - max_holding_period
    start_time = time.time()
    last_log_time = start_time
    last_log_pct = -1

    i = lookback
    while i < len(history) - max_holding_period:
        current_iteration = i - lookback + 1
        progress_pct = (current_iteration / total_iterations) * 100

        current_time = time.time()
        should_log = (int(progress_pct) // 10 > int(last_log_pct) // 10) or (
            current_time - last_log_time
        ) >= 60

        if should_log:
            elapsed_time = current_time - start_time
            if current_iteration > 0:
                avg_time_per_iter = elapsed_time / current_iteration
                remaining_iterations = total_iterations - current_iteration
                eta_seconds = avg_time_per_iter * remaining_iterations
                logger.info(
                    f"  Прогресс: {progress_pct:.1f}% | "
                    f"Время: {int(elapsed_time // 60)}м {int(elapsed_time % 60)}с | "
                    f"ETA: {int(eta_seconds // 60)}м {int(eta_seconds % 60)}с | "
                    f"Сделок: {len(trades)} | Баланс: {balance:.4f}"
                )
            if verbose and current_iteration > 0:
                total_iters = i - lookback + 1
                logger.info(
                    f"  [verbose] Пропуски: ATR={skip_atr}, HOLD={skip_hold}, consec={skip_consecutive} (итераций без позиции: {total_iters})"
                )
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
            # Сторона сделки здесь ещё неизвестна (сигнал читается ниже), а
            # модель её всё равно игнорирует — передаём LONG как нейтральную.
            # Множитель 2 — круговой рейс: проскальзывание на входе и на выходе.
            breakeven_slip = _slippage_fraction(
                symbol=currency,
                side="LONG",
                order_usd=_order_usd(balance),
                atr_pct=_atr_pct(atr, current_price),
                timestamp=current_date,
            )
            breakeven_move = current_price * (estimated_fee + 2 * breakeven_slip)

            min_volatility = breakeven_move * 2.0

            if pd.isna(atr) or atr < min_volatility:
                last_signals = []
                skip_atr += 1
                i += 1
                continue

            cur_rolling_vol = rolling_vol_cb.iloc[i]
            cur_hist_vol = expanding_vol_cb.iloc[i]
            if (
                not pd.isna(cur_rolling_vol)
                and not pd.isna(cur_hist_vol)
                and cur_hist_vol > 0
                and cur_rolling_vol > CIRCUIT_BREAKER_MULT * cur_hist_vol
            ):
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

            if (
                signal == "LONG"
                and horizon == "24h"
                and signal_strength not in MIN_STRENGTH_FOR_LONG_24H
            ):
                skip_hold += 1
                i += 1
                continue
            if (
                signal == "SHORT"
                and horizon == "24h"
                and signal_strength not in MIN_STRENGTH_FOR_SHORT_24H
            ):
                skip_hold += 1
                i += 1
                continue
            currency_filters = BACKTEST_FILTERS.get(currency, {}).get(horizon, {})
            market_regime = str(regime_series.iloc[i]) if i < len(regime_series) else "transition"
            confidence = conf_calibrator.calibrate(
                currency, signal, confidence, regime=market_regime
            )
            if signal == "LONG" and horizon == "24h":
                conf_floor = _compute_conf_floor(
                    base_floor=conf_long_floor,
                    coin_floor=currency_filters.get("min_confidence_long"),
                    regime_mult=regime_mult.get("LONG", {}).get(market_regime, 1.0),
                    min_floor=MIN_CONFIDENCE_LONG_24H,
                )
                if confidence < conf_floor:
                    skip_hold += 1
                    i += 1
                    continue
            if signal == "SHORT" and horizon == "24h":
                conf_floor = _compute_conf_floor(
                    base_floor=conf_short_floor,
                    coin_floor=currency_filters.get("min_confidence_short"),
                    regime_mult=regime_mult.get("SHORT", {}).get(market_regime, 1.0),
                    min_floor=MIN_CONFIDENCE_SHORT_24H,
                )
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
                adx_for_filter = (
                    None if (entry_adx is None or pd.isna(entry_adx)) else float(entry_adx)
                )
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
                entry_slip = _slippage_fraction(
                    symbol=currency,
                    side=signal,
                    order_usd=_order_usd(balance, signal_strength),
                    atr_pct=_atr_pct(atr, current_price),
                    timestamp=current_date,
                )
                entry_price = current_price * (
                    1 + entry_slip if signal == "LONG" else 1 - entry_slip
                )
                entry_idx = i
                entry_date = current_date
                entry_confidence = confidence
                entry_signal_strength = signal_strength
                entry_adx_value = entry_adx
                entry_fee_rate = entry_fee

                current_atr = atr_series.iloc[i]
                if pd.isna(current_atr) or current_atr <= 0:
                    current_atr = atr_series.iloc[max(0, i - 1)]

                stop_loss_pct, take_profit_pct = _sl_tp_from_atr(
                    current_atr, current_price, signal_strength
                )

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
            candle_open = history["open_price"].iloc[i]

            if trailing_active:
                extreme = candle_high if position == "LONG" else candle_low
                stop_loss_price = trailing_sl(
                    position,
                    entry_price,
                    take_profit_pct,
                    extreme,
                    stop_loss_price,
                )

            if position == "LONG":
                if candle_low <= stop_loss_price:
                    should_close = True
                    exit_reason = "TRAILING" if trailing_active else "SL"
                    exit_price = stop_exit_price(candle_open, stop_loss_price, True) * (
                        1 - _exit_slip(i, current_price, current_date)
                    )
                elif not trailing_active and candle_high >= take_profit_price:
                    trailing_active = True
                    stop_loss_price = trailing_sl(
                        position,
                        entry_price,
                        take_profit_pct,
                        candle_high,
                        stop_loss_price,
                    )
            else:
                if candle_high >= stop_loss_price:
                    should_close = True
                    exit_reason = "TRAILING" if trailing_active else "SL"
                    exit_price = stop_exit_price(candle_open, stop_loss_price, False) * (
                        1 + _exit_slip(i, current_price, current_date)
                    )
                elif not trailing_active and candle_low <= take_profit_price:
                    trailing_active = True
                    stop_loss_price = trailing_sl(
                        position,
                        entry_price,
                        take_profit_pct,
                        candle_low,
                        stop_loss_price,
                    )

            if not should_close and bars_held >= max_holding_period:
                should_close = True
                exit_reason = "TIMEOUT"
                timeout_slip = _exit_slip(i, current_price, current_date)
                exit_price = current_price * (
                    1 - timeout_slip if position == "LONG" else 1 + timeout_slip
                )

            if should_close:
                exit_fee = (
                    TAKER_FEE
                    if exit_reason in ("SL", "TRAILING")
                    else (MAKER_FEE if USE_MAKER_ORDERS else TAKER_FEE)
                )

                if position == "LONG":
                    pnl_pct = (exit_price - entry_price) / entry_price
                else:
                    pnl_pct = (entry_price - exit_price) / entry_price

                pnl_pct -= entry_fee_rate + exit_fee

                leverage = LEVERAGE_BY_STRENGTH.get(entry_signal_strength, 1)
                pnl_effective = pnl_pct * leverage
                trade_size = max(balance * POSITION_SIZE_PCT, MIN_ORDER_USD / INITIAL_BALANCE_USD)
                balance += pnl_effective * trade_size

                if position == "LONG":
                    actual_move_pct = (exit_price - entry_price) / entry_price * 100
                else:
                    actual_move_pct = (entry_price - exit_price) / entry_price * 100

                trades.append(
                    {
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
                    }
                )

                if pnl_effective < 0:
                    cooldown_until = i + COOLDOWN_AFTER_LOSS

                last_signals = []
                position = None
                trailing_active = False

            i += 1

        equity_curve.append({"date": current_date, "balance": balance})

    if position is not None:
        exit_idx = entry_idx + 1
        exit_reason = "TIMEOUT"
        exit_price = None

        while exit_idx < len(history):
            check_high = history["high_price"].iloc[exit_idx]
            check_low = history["low_price"].iloc[exit_idx]
            check_close = history["close_price"].iloc[exit_idx]
            check_open = history["open_price"].iloc[exit_idx]
            check_date = history["date"].iloc[exit_idx]

            if trailing_active:
                extreme = check_high if position == "LONG" else check_low
                stop_loss_price = trailing_sl(
                    position,
                    entry_price,
                    take_profit_pct,
                    extreme,
                    stop_loss_price,
                )

            if position == "LONG":
                if check_low <= stop_loss_price:
                    exit_reason = "TRAILING" if trailing_active else "SL"
                    exit_price = stop_exit_price(check_open, stop_loss_price, True) * (
                        1 - _exit_slip(exit_idx, check_close, check_date)
                    )
                    break
                if not trailing_active and check_high >= take_profit_price:
                    trailing_active = True
                    stop_loss_price = trailing_sl(
                        position,
                        entry_price,
                        take_profit_pct,
                        check_high,
                        stop_loss_price,
                    )
            else:  # SHORT
                if check_high >= stop_loss_price:
                    exit_reason = "TRAILING" if trailing_active else "SL"
                    exit_price = stop_exit_price(check_open, stop_loss_price, False) * (
                        1 + _exit_slip(exit_idx, check_close, check_date)
                    )
                    break
                if not trailing_active and check_low <= take_profit_price:
                    trailing_active = True
                    stop_loss_price = trailing_sl(
                        position,
                        entry_price,
                        take_profit_pct,
                        check_low,
                        stop_loss_price,
                    )

            if exit_idx - entry_idx >= max_holding_period:
                tail_slip = _exit_slip(exit_idx, check_close, check_date)
                exit_price = check_close * (1 - tail_slip if position == "LONG" else 1 + tail_slip)
                break

            exit_idx += 1

        # Если не закрыли выше, закрываем по последней цене
        if exit_price is None:
            exit_idx = len(history) - 1
            last_close = history["close_price"].iloc[exit_idx]
            last_slip = _exit_slip(exit_idx, last_close, history["date"].iloc[exit_idx])
            exit_price = last_close * (1 - last_slip if position == "LONG" else 1 + last_slip)

        # Комиссия при выходе
        exit_fee = (
            TAKER_FEE
            if exit_reason in ("SL", "TRAILING")
            else (MAKER_FEE if USE_MAKER_ORDERS else TAKER_FEE)
        )

        if position == "LONG":
            pnl_pct = (exit_price - entry_price) / entry_price
        else:
            pnl_pct = (entry_price - exit_price) / entry_price

        # Комиссии Bybit
        pnl_pct -= entry_fee_rate + exit_fee

        leverage = LEVERAGE_BY_STRENGTH.get(entry_signal_strength, 1)
        pnl_effective = pnl_pct * leverage
        trade_size = max(balance * POSITION_SIZE_PCT, MIN_ORDER_USD / INITIAL_BALANCE_USD)
        balance += pnl_effective * trade_size

        if position == "LONG":
            actual_move_pct = (exit_price - entry_price) / entry_price * 100
        else:
            actual_move_pct = (entry_price - exit_price) / entry_price * 100

        trades.append(
            {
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
                "sl_pct": stop_loss_pct * 100,
                "tp_pct": take_profit_pct * 100,
                "proba_long": entry_proba_long,
                "proba_hold": entry_proba_hold,
                "proba_short": entry_proba_short,
                "xgb_pred": entry_xgb_pred,
                "lgb_pred": entry_lgb_pred,
                "catboost_pred": entry_catboost_pred,
                "hmm_state": entry_hmm_state,
            }
        )

    # =====================================================================
    # Параллельные стратегии: Grid Trading
    # =====================================================================
    gr = simulate_grid_on_history(
        history=history,
        signals_df=signals_df,
        adx_series=adx_series,
        currency=currency,
        start_index=lookback,
        signal_pairs=set(django_settings.SIGNAL_PAIRS_UNDERSCORE),
    )
    grid_trades = gr.trades
    grid_total_pnl = gr.total_pnl
    grid_fee_total = gr.fee_total
    grid_block_counts = gr.block_counts
    grid_bars_active = gr.bars_active
    grid_size_sum = gr.size_sum
    grid_fills_sum = gr.fills_sum
    grid_stale_count = gr.stale_count
    grid_stale_loss = gr.stale_loss

    # --- Статистика ---
    trades_df = pd.DataFrame(trades)
    equity_df = pd.DataFrame(equity_curve)

    if verbose:
        total_no_position = skip_atr + skip_hold + skip_consecutive
        logger.info(
            f"  [verbose] Итого пропусков: ATR={skip_atr}, HOLD={skip_hold}, consec={skip_consecutive} (всего итераций без позиции: {total_no_position})"
        )

    if len(trades_df) == 0:
        logger.warning("Нет сделок для анализа")
        return

    total_return = (balance - 1.0) * 100
    max_drawdown = (
        (equity_df["balance"].cummax() - equity_df["balance"]).max()
        / equity_df["balance"].cummax().max()
    ) * 100
    num_trades = len(trades_df)
    win_rate = (trades_df["pnl_pct"] > 0).mean() * 100

    # Дополнительная статистика
    avg_win = (
        trades_df[trades_df["pnl_pct"] > 0]["pnl_pct"].mean()
        if (trades_df["pnl_pct"] > 0).any()
        else 0
    )
    avg_loss = (
        trades_df[trades_df["pnl_pct"] < 0]["pnl_pct"].mean()
        if (trades_df["pnl_pct"] < 0).any()
        else 0
    )

    long_trades = trades_df[trades_df["type"] == "LONG"]
    short_trades = trades_df[trades_df["type"] == "SHORT"]
    long_winrate = (long_trades["pnl_pct"] > 0).mean() * 100 if len(long_trades) > 0 else 0
    short_winrate = (short_trades["pnl_pct"] > 0).mean() * 100 if len(short_trades) > 0 else 0

    # Статистика по причинам закрытия
    sl_trades = trades_df[trades_df["exit_reason"] == "SL"]
    trailing_trades = trades_df[trades_df["exit_reason"] == "TRAILING"]

    logger.info(f"\n{'=' * 50}")
    logger.info(f"📊 РЕЗУЛЬТАТЫ {currency} ({horizon}) [ADAPTIVE ATR]")
    logger.info(f"{'=' * 50}")
    logger.info("Условия Bybit:")
    logger.info(
        f"  Комиссия: {'Maker' if USE_MAKER_ORDERS else 'Taker'} ({MAKER_FEE * 100 if USE_MAKER_ORDERS else TAKER_FEE * 100:.2f}% вход, {TAKER_FEE * 100:.2f}% выход)"
    )
    logger.info(
        f"  SL/TP: АДАПТИВНЫЙ (ATR × множитель, границы SL={ADAPTIVE_SL_MIN * 100:.1f}%-{ADAPTIVE_SL_MAX * 100:.1f}%, TP={ADAPTIVE_TP_MIN * 100:.1f}%-{ADAPTIVE_TP_MAX * 100:.1f}%)"
    )
    logger.info(f"{'=' * 50}")
    logger.info(f"Общий доход:     {total_return:+.2f}%")
    logger.info(f"Макс. просадка:  {max_drawdown:.2f}%")
    logger.info(f"Всего сделок:    {num_trades}")
    logger.info(f"Win Rate:        {win_rate:.1f}%")
    logger.info(f"Средний выигрыш: {avg_win:+.2f}%")
    logger.info(f"Средний проигрыш:{avg_loss:+.2f}%")
    logger.info("")
    logger.info("По типам:")
    logger.info(f"  LONG:  {len(long_trades)} сделок, WR={long_winrate:.1f}%")
    logger.info(f"  SHORT: {len(short_trades)} сделок, WR={short_winrate:.1f}%")
    logger.info("")

    # Статистика по силе сигналов
    weak_trades = trades_df[trades_df["signal_strength"] == "weak"]
    strong_trades = trades_df[trades_df["signal_strength"] == "strong"]
    very_strong_trades = trades_df[trades_df["signal_strength"] == "very_strong"]

    weak_winrate = (weak_trades["pnl_pct"] > 0).mean() * 100 if len(weak_trades) > 0 else 0
    strong_winrate = (strong_trades["pnl_pct"] > 0).mean() * 100 if len(strong_trades) > 0 else 0
    very_strong_winrate = (
        (very_strong_trades["pnl_pct"] > 0).mean() * 100 if len(very_strong_trades) > 0 else 0
    )

    weak_avg_pnl = weak_trades["pnl_pct"].mean() if len(weak_trades) > 0 else 0
    strong_avg_pnl = strong_trades["pnl_pct"].mean() if len(strong_trades) > 0 else 0
    very_strong_avg_pnl = very_strong_trades["pnl_pct"].mean() if len(very_strong_trades) > 0 else 0

    # Среднее время удержания по силе сигнала
    weak_avg_bars = weak_trades["bars_held"].mean() if len(weak_trades) > 0 else 0
    strong_avg_bars = strong_trades["bars_held"].mean() if len(strong_trades) > 0 else 0
    very_strong_avg_bars = (
        very_strong_trades["bars_held"].mean() if len(very_strong_trades) > 0 else 0
    )

    logger.info("По силе сигналов:")
    logger.info(
        f"  Слабый (1 модель):        {len(weak_trades):3d} сделок, WR={weak_winrate:5.1f}%, Avg PnL={weak_avg_pnl:+.2f}%, Avg Bars={weak_avg_bars:.1f}"
    )
    logger.info(
        f"  Сильный (2 модели):       {len(strong_trades):3d} сделок, WR={strong_winrate:5.1f}%, Avg PnL={strong_avg_pnl:+.2f}%, Avg Bars={strong_avg_bars:.1f}"
    )
    logger.info(
        f"  Очень сильный (3 модели): {len(very_strong_trades):3d} сделок, WR={very_strong_winrate:5.1f}%, Avg PnL={very_strong_avg_pnl:+.2f}%, Avg Bars={very_strong_avg_bars:.1f}"
    )
    logger.info("")

    # Статистика по причинам закрытия с PnL
    timeout_trades = trades_df[trades_df["exit_reason"] == "TIMEOUT"]
    sl_avg_pnl = sl_trades["pnl_pct"].mean() if len(sl_trades) > 0 else 0
    timeout_avg_pnl = timeout_trades["pnl_pct"].mean() if len(timeout_trades) > 0 else 0
    timeout_winrate = (timeout_trades["pnl_pct"] > 0).mean() * 100 if len(timeout_trades) > 0 else 0

    trailing_avg_pnl = trailing_trades["pnl_pct"].mean() if len(trailing_trades) > 0 else 0
    trailing_winrate = (
        (trailing_trades["pnl_pct"] > 0).mean() * 100 if len(trailing_trades) > 0 else 0
    )

    logger.info("По причинам закрытия:")
    logger.info(
        f"  SL:       {len(sl_trades):3d} ({len(sl_trades) / num_trades * 100:5.1f}%), Avg PnL={sl_avg_pnl:+.2f}%"
    )
    logger.info(
        f"  TP→TRAIL: {len(trailing_trades):3d} ({len(trailing_trades) / num_trades * 100:5.1f}%), Avg PnL={trailing_avg_pnl:+.2f}%, WR={trailing_winrate:.1f}%"
    )
    logger.info(
        f"  TIMEOUT:  {len(timeout_trades):3d} ({len(timeout_trades) / num_trades * 100:5.1f}%), Avg PnL={timeout_avg_pnl:+.2f}%, WR={timeout_winrate:.1f}%"
    )
    logger.info("")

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

        logger.info("Анализ TIMEOUT сделок:")
        logger.info(
            f"  Прибыльные: {len(timeout_positive)} (avg={timeout_pos_avg:+.2f}%, max={timeout_pos_max:+.2f}%)"
        )
        logger.info(
            f"  Убыточные:  {len(timeout_negative)} (avg={timeout_neg_avg:+.2f}%, min={timeout_neg_min:+.2f}%)"
        )

        # Рекомендации
        avg_tp = trades_df["tp_pct"].mean() if "tp_pct" in trades_df.columns else 1.5
        avg_sl = trades_df["sl_pct"].mean() if "sl_pct" in trades_df.columns else 2.0
        if timeout_pos_avg > avg_tp:
            logger.info(
                "  💡 Рекомендация: Увеличить TP или время удержания (прибыльные TIMEOUT > среднего TP)"
            )
        if abs(timeout_neg_avg) > avg_sl and len(timeout_negative) > len(timeout_positive):
            logger.info(
                "  💡 Рекомендация: Уменьшить SL или время удержания (убытки накапливаются)"
            )

    logger.info("")

    # Статистика по времени удержания
    avg_bars_all = trades_df["bars_held"].mean()
    avg_bars_winners = (
        trades_df[trades_df["pnl_pct"] > 0]["bars_held"].mean()
        if (trades_df["pnl_pct"] > 0).any()
        else 0
    )
    avg_bars_losers = (
        trades_df[trades_df["pnl_pct"] < 0]["bars_held"].mean()
        if (trades_df["pnl_pct"] < 0).any()
        else 0
    )

    logger.info("Время удержания (свечей):")
    logger.info(f"  Все сделки:   {avg_bars_all:.1f}")
    logger.info(f"  Прибыльные:   {avg_bars_winners:.1f}")
    logger.info(f"  Убыточные:    {avg_bars_losers:.1f}")

    # Рекомендация по времени
    if avg_bars_winners < avg_bars_losers:
        logger.info("  💡 Прибыльные закрываются быстрее — можно уменьшить макс. время удержания")

    logger.info("")

    # Статистика по адаптивным SL/TP
    if "sl_pct" in trades_df.columns:
        logger.info("Адаптивные SL/TP (фактически использованные):")
        logger.info(
            f"  SL: min={trades_df['sl_pct'].min():.2f}%, max={trades_df['sl_pct'].max():.2f}%, avg={trades_df['sl_pct'].mean():.2f}%"
        )
        logger.info(
            f"  TP: min={trades_df['tp_pct'].min():.2f}%, max={trades_df['tp_pct'].max():.2f}%, avg={trades_df['tp_pct'].mean():.2f}%"
        )
        logger.info("")

    # Анализ ADX
    if "adx" in trades_df.columns:
        trades_with_adx = trades_df[trades_df["adx"].notna() & (trades_df["adx"] > 0)]
        if len(trades_with_adx) > 0:
            # Разбиваем по уровням ADX (порог входа >= 25)
            adx_low = trades_with_adx[trades_with_adx["adx"] < 25]
            adx_medium = trades_with_adx[
                (trades_with_adx["adx"] >= 25) & (trades_with_adx["adx"] < 40)
            ]
            adx_high = trades_with_adx[trades_with_adx["adx"] >= 40]

            adx_low_wr = (adx_low["pnl_pct"] > 0).mean() * 100 if len(adx_low) > 0 else 0
            adx_medium_wr = (adx_medium["pnl_pct"] > 0).mean() * 100 if len(adx_medium) > 0 else 0
            adx_high_wr = (adx_high["pnl_pct"] > 0).mean() * 100 if len(adx_high) > 0 else 0

            adx_low_pnl = adx_low["pnl_pct"].mean() if len(adx_low) > 0 else 0
            adx_medium_pnl = adx_medium["pnl_pct"].mean() if len(adx_medium) > 0 else 0
            adx_high_pnl = adx_high["pnl_pct"].mean() if len(adx_high) > 0 else 0

            logger.info("По уровню ADX (сила тренда):")
            logger.info(
                f"  ADX < 25 (слабый):   {len(adx_low):3d} сделок, WR={adx_low_wr:5.1f}%, Avg PnL={adx_low_pnl:+.2f}%"
            )
            logger.info(
                f"  ADX 25-40 (средний): {len(adx_medium):3d} сделок, WR={adx_medium_wr:5.1f}%, Avg PnL={adx_medium_pnl:+.2f}%"
            )
            logger.info(
                f"  ADX > 40 (сильный):  {len(adx_high):3d} сделок, WR={adx_high_wr:5.1f}%, Avg PnL={adx_high_pnl:+.2f}%"
            )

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
                logger.info(f"  💡 Лучшие результаты при ADX {best_adx[1]}")

    # ==================================================================
    # 💰 ПАРАЛЛЕЛЬНЫЕ СТРАТЕГИИ
    # ==================================================================
    logger.info(f"\n{'=' * 50}")
    logger.info(f"💰 ПАРАЛЛЕЛЬНЫЕ СТРАТЕГИИ {currency} ({horizon})")
    logger.info(f"{'=' * 50}")
    logger.info(f"  Сигнальная стратегия PnL: {total_return:+.2f}%")
    logger.info("  Grid Trading v4 (ML-enhanced):")
    logger.info(f"    PnL:            {grid_total_pnl:+.4f} USD ({len(grid_trades)} fill-ов)")
    if grid_fee_total > 0:
        logger.info(
            f"    Комиссии:       {-grid_fee_total:+.4f} USD (по {GRID_FEE_PER_FILL * 100:.2f}% за круг)"
        )
    total_grid_bars = len(history) - lookback
    logger.info(
        f"    Баров активен:  {grid_bars_active} / {total_grid_bars} ({grid_bars_active / max(1, total_grid_bars) * 100:.1f}%)"
    )
    logger.info("    Блокировки:")
    logger.info(f"      HMM != 0:     {grid_block_counts['hmm']}")
    logger.info(f"      BB узкий:     {grid_block_counts['bb_narrow']}")
    logger.info(f"      ADX > порог:  {grid_block_counts['adx']}  ← NEW")
    logger.info(f"      ML сигнал:    {grid_block_counts['ml_signal']}  ← NEW")
    if grid_stale_count > 0:
        logger.info(f"    Stale closes:   {grid_stale_count} (PnL={grid_stale_loss:+.4f} USD)")
    if grid_bars_active > 0:
        avg_size = grid_size_sum / grid_bars_active
        avg_fills = grid_fills_sum / grid_bars_active
        logger.info("    Адаптивные параметры (средние за активные бары):")
        logger.info(f"      Order size:   ${avg_size:.2f}")
        logger.info(f"      Max fills:    {avg_fills:.1f}")
    logger.info(f"  Доп. доход:                {grid_total_pnl:+.4f} USD")
    logger.info(f"{'=' * 50}")

    # ==================================================================
    # 🔬 ДИАГНОСТИКА: Подробный анализ просадок и качества сигналов
    # ==================================================================
    logger.info(f"\n{'=' * 50}")
    logger.info(f"🔬 ДИАГНОСТИКА СИГНАЛОВ {currency} ({horizon})")
    logger.info(f"{'=' * 50}")

    # --- 1. Точность направления: предсказали LONG, цена пошла вверх? ---
    if "actual_move_pct" in trades_df.columns:
        direction_correct = (trades_df["actual_move_pct"] > 0).sum()
        direction_wrong = (trades_df["actual_move_pct"] <= 0).sum()
        direction_acc = direction_correct / num_trades * 100 if num_trades > 0 else 0
        logger.info("\nТочность направления (цена пошла в сторону сигнала):")
        logger.info(f"  Верно: {direction_correct} ({direction_acc:.1f}%)")
        logger.info(f"  Неверно: {direction_wrong} ({100 - direction_acc:.1f}%)")

        # По типам
        for ttype in ["LONG", "SHORT"]:
            tt = trades_df[trades_df["type"] == ttype]
            if len(tt) > 0:
                tt_correct = (tt["actual_move_pct"] > 0).sum()
                tt_acc = tt_correct / len(tt) * 100
                avg_correct_move = (
                    tt[tt["actual_move_pct"] > 0]["actual_move_pct"].mean() if tt_correct > 0 else 0
                )
                avg_wrong_move = (
                    tt[tt["actual_move_pct"] <= 0]["actual_move_pct"].mean()
                    if (len(tt) - tt_correct) > 0
                    else 0
                )
                logger.info(
                    f"  {ttype}: {tt_correct}/{len(tt)} верно ({tt_acc:.1f}%), "
                    f"avg верных={avg_correct_move:+.2f}%, avg неверных={avg_wrong_move:+.2f}%"
                )

    # --- 2. Анализ базовых моделей: кто чаще ошибается ---
    if "xgb_pred" in trades_df.columns:
        logger.info("\nТочность базовых моделей (предсказание совпало с направлением цены):")
        for model_name, col in [
            ("XGBoost", "xgb_pred"),
            ("LightGBM", "lgb_pred"),
            ("CatBoost", "catboost_pred"),
        ]:
            if col not in trades_df.columns:
                continue
            # Модель предсказала LONG/SHORT, и это совпало с фактическим направлением
            model_trades = trades_df[trades_df[col].isin(["LONG", "SHORT"])]
            if len(model_trades) == 0:
                logger.info(f"  {model_name}: нет LONG/SHORT предсказаний")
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
            agree_acc = (
                model_correct / model_agree_to_signal * 100 if model_agree_to_signal > 0 else 0
            )
            disagree_pct = model_wrong_to_signal / num_trades * 100 if num_trades > 0 else 0

            # Когда модель не согласна со стекингом — какой PnL у этих сделок?
            disagree_trades = trades_df[trades_df[col] != trades_df["type"]]
            disagree_pnl = disagree_trades["pnl_pct"].mean() if len(disagree_trades) > 0 else 0
            agree_trades = trades_df[trades_df[col] == trades_df["type"]]
            agree_pnl = agree_trades["pnl_pct"].mean() if len(agree_trades) > 0 else 0

            logger.info(f"  {model_name}:")
            logger.info(
                f"    Согласен со стекингом: {model_agree_to_signal}/{num_trades} "
                f"({model_agree_to_signal / num_trades * 100:.0f}%), направление верно: {agree_acc:.1f}%, avg PnL={agree_pnl:+.2f}%"
            )
            logger.info(
                f"    НЕ согласен:           {model_wrong_to_signal}/{num_trades} "
                f"({disagree_pct:.0f}%), avg PnL этих сделок={disagree_pnl:+.2f}%"
            )

    # --- 3. Вероятности при убыточных vs прибыльных сделках ---
    if "proba_long" in trades_df.columns:
        logger.info("\nВероятности стекинга при входе:")
        winners = trades_df[trades_df["pnl_pct"] > 0]
        losers = trades_df[trades_df["pnl_pct"] <= 0]

        if len(winners) > 0:
            w_plong = winners["proba_long"].mean()
            w_phold = winners["proba_hold"].mean()
            w_pshort = winners["proba_short"].mean()
            logger.info(
                f"  Прибыльные ({len(winners)}): L={w_plong:.3f} H={w_phold:.3f} S={w_pshort:.3f}"
            )
        if len(losers) > 0:
            l_plong = losers["proba_long"].mean()
            l_phold = losers["proba_hold"].mean()
            l_pshort = losers["proba_short"].mean()
            logger.info(
                f"  Убыточные  ({len(losers)}):  L={l_plong:.3f} H={l_phold:.3f} S={l_pshort:.3f}"
            )

        if len(winners) > 0 and len(losers) > 0:
            # Определяем максимальную вероятность для сигнала
            w_max_signal = winners.apply(
                lambda r: r["proba_long"] if r["type"] == "LONG" else r["proba_short"], axis=1
            )
            l_max_signal = losers.apply(
                lambda r: r["proba_long"] if r["type"] == "LONG" else r["proba_short"], axis=1
            )
            logger.info(
                f"  Avg вероятность сигнала: прибыльные={w_max_signal.mean():.3f}, убыточные={l_max_signal.mean():.3f}"
            )

            diff = w_max_signal.mean() - l_max_signal.mean()
            if abs(diff) < 0.02:
                logger.info(
                    "  ⚠️ Вероятности прибыльных и убыточных сделок почти не отличаются — модель слабо различает!"
                )

    # --- 4. TOP-10 худших сделок ---
    logger.info("\n📉 TOP-10 убыточных сделок:")
    worst = trades_df.nsmallest(10, "pnl_pct")
    for _, tr in worst.iterrows():
        entry_t = (
            pd.Timestamp(tr["entry_time"]).strftime("%Y-%m-%d %H:%M")
            if pd.notna(tr.get("entry_time"))
            else "?"
        )
        logger.info(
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
        logger.info("\n📅 Помесячный PnL:")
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
            bar = "+" * int(max(0, row["total_pnl"] / 0.5)) + "-" * int(
                max(0, -row["total_pnl"] / 0.5)
            )
            logger.info(
                f"  {month} | {int(row['count']):3d} сделок | "
                f"Total={row['total_pnl']:+6.2f}% | Avg={row['avg_pnl']:+.2f}% | "
                f"WR={row['win_rate']:.0f}% | {bar}"
            )
        trades_df.drop(columns=["month"], inplace=True, errors="ignore")

    # --- 6. Серии убытков ---
    logger.info("\nСерии подряд убыточных сделок:")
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
        logger.info(f"  Макс. серия убытков подряд: {max_streak}")
        logger.info(f"  Средняя серия убытков: {avg_streak:.1f}")
        logger.info(f"  Кол-во серий: {len(streaks)}")
    else:
        logger.info("  Нет убыточных серий")

    # --- 7. Risk/Reward анализ ---
    logger.info("\n⚖️ Risk/Reward анализ:")
    if avg_win > 0 and avg_loss < 0:
        rr_ratio = avg_win / abs(avg_loss)
        logger.info(f"  Avg Win / Avg Loss = {rr_ratio:.2f}")
        expected_value = (win_rate / 100) * avg_win + ((100 - win_rate) / 100) * avg_loss
        logger.info(f"  Математическое ожидание на сделку: {expected_value:+.3f}%")
        if rr_ratio < 1.0:
            logger.info(
                f"  ⚠️ R/R < 1.0: убытки в среднем БОЛЬШЕ выигрышей. Нужен WR > {1 / (1 + rr_ratio) * 100:.0f}% для прибыли."
            )
        if expected_value < 0:
            logger.info(
                "  ❌ Отрицательное мат. ожидание: стратегия убыточна на текущих параметрах."
            )
            if avg_loss < -2.5:
                logger.info(
                    f"  💡 SL слишком далеко (avg loss={avg_loss:+.2f}%). Рассмотрите уменьшение SL множителей."
                )
            if avg_win < 1.5:
                logger.info(
                    f"  💡 TP слишком близко (avg win={avg_win:+.2f}%). Рассмотрите увеличение TP множителей."
                )

    # --- 8. Анализ по HMM-режимам ---
    if "hmm_state" in trades_df.columns:
        hmm_trades = trades_df[trades_df["hmm_state"] >= 0]
        if len(hmm_trades) > 0:
            state_names = {0: "low-vol (боковик)", 1: "medium-vol (норма)", 2: "high-vol (сильный)"}
            logger.info("\n🧠 По HMM-режимам:")
            for st in sorted(hmm_trades["hmm_state"].unique()):
                st_trades = hmm_trades[hmm_trades["hmm_state"] == st]
                st_wr = (st_trades["pnl_pct"] > 0).mean() * 100
                st_avg = st_trades["pnl_pct"].mean()
                st_total = st_trades["pnl_pct"].sum()
                st_name = state_names.get(int(st), f"state {int(st)}")
                logger.info(
                    f"  {st_name}: {len(st_trades)} сделок, WR={st_wr:.1f}%, "
                    f"Avg PnL={st_avg:+.2f}%, Total={st_total:+.2f}%"
                )

    logger.info(f"{'=' * 50}")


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
    max_holding_period = MAX_HOLDING_PERIODS.get(horizon, DEFAULT_MAX_HOLDING)
    adaptive_cfg = AdaptiveController.build_from_csv(
        base_pairs=set(ALLOWED_SIGNAL_COINS_24H),
        attempts_csv=ATTEMPTS_CSV_PATH,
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
    logger.info(
        "🧠 Adaptive(backtest): pairs=%d long_conf=%.2f short_conf=%.2f",
        len(adaptive_signal_coins),
        conf_long_floor,
        conf_short_floor,
    )

    # ===================== Phase 1: Загрузка и предвычисление ===========
    logger.info(f"📦 Загрузка данных и моделей для {len(currencies)} монет: {currencies}")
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
            if prepared is not None:
                currency_data[currency] = prepared
    else:
        logger.info("⚙️ Параллельная подготовка монет: workers=%d", workers)
        with ThreadPoolExecutor(max_workers=workers) as executor:
            future_to_currency = {
                executor.submit(
                    _prepare_currency_backtest_data,
                    currency,
                    horizon,
                    lookback,
                    max_holding_period,
                ): currency
                for currency in currencies
            }
            for fut in as_completed(future_to_currency):
                prepared = fut.result()
                if prepared is not None:
                    currency_data[future_to_currency[fut]] = prepared

    if not currency_data:
        logger.error("Нет данных ни по одной монете.")
        return

    # ===================== Phase 2: Общий диапазон дат ==================
    all_date_sets = [set(cd["history"]["date"]) for cd in currency_data.values()]
    common_dates_raw = sorted(set.intersection(*all_date_sets))

    if not common_dates_raw:
        sample = next(iter(currency_data.values()))["history"]["date"]
        logger.error(
            "Пересечение дат по всем монетам пусто (0 общих меток времени). "
            "Проверьте, что по всем парам одна и та же сетка свечей и что даты в CSV "
            "парсятся одинаково (tz-aware vs naive ломает пересечение — используйте "
            "актуальный backtest.py с нормализацией дат)."
        )
        if len(sample) > 0:
            logger.error(
                f"  Пример date у первой монеты: {sample.iloc[0]!r} (dtype={sample.dtype})"
            )
        return

    # Ограничиваем общий период бэктеста снизу по календарной дате
    common_dates = [d for d in common_dates_raw if d.date() >= BACKTEST_START_DATE]

    if not common_dates:
        logger.error(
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
        logger.error(
            f"Слишком мало валидных общих дат ({len(valid_dates)}) для бэктеста "
            f"(нужно >= {max_holding_period + 1}, с учётом lookback={lookback}). "
            f"Общих дат после фильтра по дате: {len(common_dates)}."
        )
        return

    logger.info(
        f"📅 Общий диапазон: {valid_dates[0].date()} → {valid_dates[-1].date()}, "
        f"{len(valid_dates)} дат"
    )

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
            logger.info(
                f"  Прогресс: {progress_pct:.0f}% | "
                f"Время: {int(elapsed // 60)}м{int(elapsed % 60)}с | "
                f"ETA: {int(eta // 60)}м{int(eta % 60)}с | "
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
            candle_open = cd["history"]["open_price"].iloc[idx]
            current_price = cd["history"]["close_price"].iloc[idx]

            should_close = False
            exit_reason = None
            exit_price = None

            # --- Trailing Stop: обновляем SL если trailing активен ---
            if pos.get("trailing_active", False):
                extreme = candle_high if pos["type"] == "LONG" else candle_low
                pos["sl_price"] = trailing_sl(
                    pos["type"],
                    pos["entry_price"],
                    pos["tp_pct"],
                    extreme,
                    pos["sl_price"],
                )

            if pos["type"] == "LONG":
                if candle_low <= pos["sl_price"]:
                    should_close = True
                    exit_reason = "TRAILING" if pos.get("trailing_active") else "SL"
                    exit_price = stop_exit_price(candle_open, pos["sl_price"], True) * (
                        1
                        - _position_exit_slippage(
                            pos, current_price, cd["atr"].iloc[idx], current_date
                        )
                    )
                elif not pos.get("trailing_active") and candle_high >= pos["tp_price"]:
                    pos["trailing_active"] = True
                    pos["sl_price"] = trailing_sl(
                        pos["type"],
                        pos["entry_price"],
                        pos["tp_pct"],
                        candle_high,
                        pos["sl_price"],
                    )
            else:
                if candle_high >= pos["sl_price"]:
                    should_close = True
                    exit_reason = "TRAILING" if pos.get("trailing_active") else "SL"
                    exit_price = stop_exit_price(candle_open, pos["sl_price"], False) * (
                        1
                        + _position_exit_slippage(
                            pos, current_price, cd["atr"].iloc[idx], current_date
                        )
                    )
                elif not pos.get("trailing_active") and candle_low <= pos["tp_price"]:
                    pos["trailing_active"] = True
                    pos["sl_price"] = trailing_sl(
                        pos["type"],
                        pos["entry_price"],
                        pos["tp_pct"],
                        candle_low,
                        pos["sl_price"],
                    )

            if not should_close and bars_held >= max_holding_period:
                should_close, exit_reason = True, "TIMEOUT"
                timeout_slip = _position_exit_slippage(
                    pos, current_price, cd["atr"].iloc[idx], current_date
                )
                exit_price = current_price * (
                    1 - timeout_slip if pos["type"] == "LONG" else 1 + timeout_slip
                )

            if should_close:
                exit_fee = (
                    TAKER_FEE
                    if exit_reason in ("SL", "TRAILING")
                    else (MAKER_FEE if USE_MAKER_ORDERS else TAKER_FEE)
                )
                if pos["type"] == "LONG":
                    pnl_pct = (exit_price - pos["entry_price"]) / pos["entry_price"]
                else:
                    pnl_pct = (pos["entry_price"] - exit_price) / pos["entry_price"]
                pnl_pct -= pos["entry_fee_rate"] + exit_fee

                leverage = LEVERAGE_BY_STRENGTH.get(pos["signal_strength"], 1)
                pnl_effective = pnl_pct * leverage
                trade_size = pos["trade_size"]
                balance += pnl_effective * trade_size

                if pos["type"] == "LONG":
                    actual_move = (exit_price - pos["entry_price"]) / pos["entry_price"] * 100
                else:
                    actual_move = (pos["entry_price"] - exit_price) / pos["entry_price"] * 100
                row = pos["row"]
                trades.append(
                    {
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
                    }
                )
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
            # Сторона сделки здесь ещё неизвестна (сигнал читается ниже), а
            # модель её всё равно игнорирует — передаём LONG как нейтральную.
            breakeven_slip = _slippage_fraction(
                symbol=currency,
                side="LONG",
                order_usd=_order_usd(balance),
                atr_pct=_atr_pct(atr, current_price),
                timestamp=current_date,
            )
            breakeven_move = current_price * (estimated_fee + 2 * breakeven_slip)
            if pd.isna(atr) or atr < breakeven_move * 2.0:
                skip_atr += 1
                continue

            rv = cd["rolling_vol"].iloc[idx]
            ev = cd["expanding_vol"].iloc[idx]
            if not pd.isna(rv) and not pd.isna(ev) and ev > 0 and rv > CIRCUIT_BREAKER_MULT * ev:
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
                conf_floor = _compute_conf_floor(
                    base_floor=conf_long_floor,
                    coin_floor=cf.get("min_confidence_long"),
                    regime_mult=regime_mult.get("LONG", {}).get(regime_name, 1.0),
                    min_floor=MIN_CONFIDENCE_LONG_24H,
                )
            else:
                conf_floor = _compute_conf_floor(
                    base_floor=conf_short_floor,
                    coin_floor=cf.get("min_confidence_short"),
                    regime_mult=regime_mult.get("SHORT", {}).get(regime_name, 1.0),
                    min_floor=MIN_CONFIDENCE_SHORT_24H,
                )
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
                sig_proba = (
                    row.get("proba_long", 0) if signal == "LONG" else row.get("proba_short", 0)
                )
                if sig_proba < MIN_PROBA_FOR_STRONG_24H:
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
            candidates.append(
                {
                    "currency": currency,
                    "signal": signal,
                    "signal_strength": signal_strength,
                    "confidence": confidence,
                    "adx_value": entry_adx,
                    "idx": idx,
                    "current_price": current_price,
                    "atr": atr,
                    "row": row,
                }
            )

        # Открываем только top-N сигналов за шаг (ограничение портфельного риска).
        candidates.sort(
            key=lambda s: (
                STRENGTH_RANK.get(s.get("signal_strength", "weak"), 0),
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
            if len(selected_candidates) >= MAX_NEW_ENTRIES_PER_CYCLE:
                side = str(c.get("signal", "")).upper()
                if side in ("LONG", "SHORT"):
                    side_diag[f"drop_topn_{side.lower()}"] += 1
                continue
            side = str(c.get("signal", "")).upper()
            if side in ("LONG", "SHORT"):
                total_after = (
                    side_open["LONG"]
                    + side_open["SHORT"]
                    + side_new["LONG"]
                    + side_new["SHORT"]
                    + 1
                )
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

            entry_slip = _slippage_fraction(
                symbol=cur,
                side=sig,
                order_usd=_order_usd(balance, sig_strength),
                atr_pct=_atr_pct(best["atr"], cprice),
                timestamp=current_date,
            )
            entry_price = cprice * (1 + entry_slip if sig == "LONG" else 1 - entry_slip)
            entry_fee = MAKER_FEE if USE_MAKER_ORDERS else TAKER_FEE

            stop_loss_pct, take_profit_pct = _sl_tp_from_atr(best["atr"], cprice, sig_strength)

            if sig == "LONG":
                sl_price = entry_price * (1 - stop_loss_pct)
                tp_price = entry_price * (1 + take_profit_pct)
            else:
                sl_price = entry_price * (1 + stop_loss_pct)
                tp_price = entry_price * (1 - take_profit_pct)

            trade_size = max(balance * POSITION_SIZE_PCT, MIN_ORDER_USD / INITIAL_BALANCE_USD)
            open_positions.append(
                {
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
                }
            )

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
    port_grid_stale_count = 0
    port_grid_stale_loss = 0.0
    _grid_coins = set(django_settings.CRYPTOPAIRS_UNDERSCORE)
    _signal_pairs = set(django_settings.SIGNAL_PAIRS_UNDERSCORE)

    for cur, cd in currency_data.items():
        if cur not in _grid_coins:
            continue

        gr = simulate_grid_on_history(
            history=cd["history"],
            signals_df=cd["signals"],
            adx_series=cd["adx"],
            currency=cur,
            start_index=0,
            signal_pairs=_signal_pairs,
            collect_trades=False,
        )

        port_grid_total += gr.total_pnl
        port_grid_count += gr.trade_count
        port_grid_fee_total += gr.fee_total
        port_grid_bars_active += gr.bars_active
        port_grid_size_sum += gr.size_sum
        port_grid_fills_sum += gr.fills_sum
        port_grid_stale_count += gr.stale_count
        port_grid_stale_loss += gr.stale_loss
        for k, v in gr.block_counts.items():
            port_grid_block_counts[k] = port_grid_block_counts.get(k, 0) + v

        grid_by_currency[cur] = gr.total_pnl

    # ===================== Phase 4: Статистика ==========================
    trades_df = pd.DataFrame(trades)
    equity_df = pd.DataFrame(equity_curve)

    if verbose:
        logger.info(f"  [verbose] Пропуски: ATR={skip_atr}, HOLD={skip_hold}, Filter={skip_filter}")
        if side_diag:
            logger.info(
                "  [verbose] Стороны (raw): LONG=%s SHORT=%s",
                side_diag.get("raw_long", 0),
                side_diag.get("raw_short", 0),
            )
            logger.info(
                "  [verbose] После фильтров: LONG=%s SHORT=%s",
                side_diag.get("pass_filters_long", 0),
                side_diag.get("pass_filters_short", 0),
            )
            logger.info(
                "  [verbose] Выбрано в top-N: LONG=%s SHORT=%s",
                side_diag.get("selected_long", 0),
                side_diag.get("selected_short", 0),
            )
            logger.info(
                "  [verbose] Отсев LONG: strength=%s conf=%s gate=%s coin_filter=%s topN=%s side_share=%s",
                side_diag.get("drop_strength_long", 0),
                side_diag.get("drop_conf_long", 0),
                side_diag.get("drop_gate_long", 0),
                side_diag.get("drop_coin_filter_long", 0),
                side_diag.get("drop_topn_long", 0),
                side_diag.get("drop_side_share_long", 0),
            )
            logger.info(
                "  [verbose] Отсев SHORT: strength=%s conf=%s gate=%s coin_filter=%s topN=%s side_share=%s",
                side_diag.get("drop_strength_short", 0),
                side_diag.get("drop_conf_short", 0),
                side_diag.get("drop_gate_short", 0),
                side_diag.get("drop_coin_filter_short", 0),
                side_diag.get("drop_topn_short", 0),
                side_diag.get("drop_side_share_short", 0),
            )

    if len(trades_df) == 0:
        logger.warning("Нет сделок для анализа")
        return

    total_return = (balance - 1.0) * 100
    max_drawdown = (
        (equity_df["balance"].cummax() - equity_df["balance"]).max()
        / equity_df["balance"].cummax().max()
    ) * 100
    num_trades = len(trades_df)
    win_rate = (trades_df["pnl_pct"] > 0).mean() * 100
    avg_win = (
        trades_df[trades_df["pnl_pct"] > 0]["pnl_pct"].mean()
        if (trades_df["pnl_pct"] > 0).any()
        else 0
    )
    avg_loss = (
        trades_df[trades_df["pnl_pct"] < 0]["pnl_pct"].mean()
        if (trades_df["pnl_pct"] < 0).any()
        else 0
    )

    logger.info(f"\n{'=' * 60}")
    logger.info("📊 РЕЗУЛЬТАТЫ ПОРТФЕЛЬНОГО БЭКТЕСТА [ADAPTIVE ATR]")
    logger.info(
        "Режим:           несколько ордеров (по одному на каждый сильный сигнал, макс. 1 на монету)"
    )
    logger.info(
        f"Размер ордера:   {POSITION_SIZE_PCT * 100:.0f}% баланса (мин ${MIN_ORDER_USD}), депо ${INITIAL_BALANCE_USD}"
    )
    logger.info(f"{'=' * 60}")
    # Для сигнальной стратегии логируем только монеты из SIGNAL_PAIRS,
    # фоновые стратегии ниже всё равно считаются по всему списку CRYPTOPAIRS.
    signal_coins = [c for c in sorted(currency_data.keys()) if c in adaptive_signal_coins]
    logger.info(f"Монеты:          {', '.join(signal_coins)}")
    logger.info(f"Горизонт:        {horizon}")
    logger.info(f"Период:          {valid_dates[0].date()} → {valid_dates[-1].date()}")
    logger.info(f"{'=' * 60}")
    logger.info(f"Общий доход:     {total_return:+.2f}%")
    logger.info(f"Макс. просадка:  {max_drawdown:.2f}%")
    logger.info(f"Всего сделок:    {num_trades}")
    logger.info(f"Win Rate:        {win_rate:.1f}%")
    logger.info(f"Средний выигрыш: {avg_win:+.2f}%")
    logger.info(f"Средний проигрыш:{avg_loss:+.2f}%")
    if avg_win > 0 and avg_loss < 0:
        rr = avg_win / abs(avg_loss)
        me = (win_rate / 100) * avg_win + ((100 - win_rate) / 100) * avg_loss
        logger.info(f"R/R:             {rr:.2f}")
        logger.info(f"Мат. ожидание:   {me:+.3f}% на сделку")

    # --- По монетам ---
    logger.info(f"\n{'=' * 60}")
    logger.info("📈 РАЗБИВКА ПО МОНЕТАМ")
    logger.info(f"{'=' * 60}")
    logger.info(
        f"{'Монета':<12} {'Сделки':>6} {'WR':>6} {'Avg PnL':>9} {'Total PnL':>10} {'Avg Bars':>9}"
    )
    logger.info(f"{'-' * 60}")
    for cur in sorted(currency_data.keys()):
        ct = trades_df[trades_df["currency"] == cur]
        if len(ct) == 0:
            logger.info(f"{cur:<12} {'0':>6}")
            continue
        c_wr = (ct["pnl_pct"] > 0).mean() * 100
        c_avg = ct["pnl_pct"].mean()
        c_total = ct["pnl_pct"].sum()
        c_bars = ct["bars_held"].mean()
        logger.info(
            f"{cur:<12} {len(ct):>6} {c_wr:>5.1f}% {c_avg:>+8.2f}% {c_total:>+9.2f}% {c_bars:>8.1f}"
        )

    # --- По типам ---
    long_trades = trades_df[trades_df["type"] == "LONG"]
    short_trades = trades_df[trades_df["type"] == "SHORT"]
    long_wr = (long_trades["pnl_pct"] > 0).mean() * 100 if len(long_trades) > 0 else 0
    short_wr = (short_trades["pnl_pct"] > 0).mean() * 100 if len(short_trades) > 0 else 0
    logger.info("\nПо типам:")
    logger.info(f"  LONG:  {len(long_trades)} сделок, WR={long_wr:.1f}%")
    logger.info(f"  SHORT: {len(short_trades)} сделок, WR={short_wr:.1f}%")

    # --- По силе сигналов ---
    logger.info("\nПо силе сигналов:")
    for strength_name in ["weak", "strong", "very_strong"]:
        st = trades_df[trades_df["signal_strength"] == strength_name]
        if len(st) == 0:
            continue
        s_wr = (st["pnl_pct"] > 0).mean() * 100
        s_avg = st["pnl_pct"].mean()
        logger.info(
            f"  {strength_name:<15}: {len(st):3d} сделок, WR={s_wr:5.1f}%, Avg PnL={s_avg:+.2f}%"
        )

    # --- По причинам закрытия ---
    logger.info("\nПо причинам закрытия:")
    for reason in ["SL", "TRAILING", "TIMEOUT"]:
        rt = trades_df[trades_df["exit_reason"] == reason]
        if len(rt) == 0:
            continue
        r_pct = len(rt) / num_trades * 100
        r_avg = rt["pnl_pct"].mean()
        r_wr = (rt["pnl_pct"] > 0).mean() * 100
        label = "TP→TRAIL" if reason == "TRAILING" else reason
        logger.info(
            f"  {label:<8}: {len(rt):3d} ({r_pct:5.1f}%), Avg PnL={r_avg:+.2f}%, WR={r_wr:.1f}%"
        )

    # --- Помесячный PnL ---
    if "entry_time" in trades_df.columns:
        logger.info("\n📅 Помесячный PnL:")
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
            bar = "+" * int(max(0, row["total_pnl"] / 0.5)) + "-" * int(
                max(0, -row["total_pnl"] / 0.5)
            )
            logger.info(
                f"  {month} | {int(row['count']):3d} сделок | "
                f"Total={row['total_pnl']:+6.2f}% | Avg={row['avg_pnl']:+.2f}% | "
                f"WR={row['win_rate']:.0f}% | {bar}"
            )
        trades_df.drop(columns=["month"], inplace=True, errors="ignore")

    logger.info("\nСерии убытков подряд:")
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
        logger.info(
            f"  Макс. серия: {max(streaks)}, Средняя: {sum(streaks) / len(streaks):.1f}, "
            f"Кол-во серий: {len(streaks)}"
        )
    else:
        logger.info("  Нет убыточных серий")

    if "hmm_state" in trades_df.columns:
        hmm_trades = trades_df[trades_df["hmm_state"] >= 0]
        if len(hmm_trades) > 0:
            state_names = {0: "low-vol", 1: "medium-vol", 2: "high-vol"}
            logger.info("\n🧠 По HMM-режимам:")
            for st in sorted(hmm_trades["hmm_state"].unique()):
                st_t = hmm_trades[hmm_trades["hmm_state"] == st]
                st_wr = (st_t["pnl_pct"] > 0).mean() * 100
                st_avg = st_t["pnl_pct"].mean()
                st_total = st_t["pnl_pct"].sum()
                logger.info(
                    f"  {state_names.get(int(st), f'state {st}')}: "
                    f"{len(st_t)} сделок, WR={st_wr:.1f}%, "
                    f"Avg={st_avg:+.2f}%, Total={st_total:+.2f}%"
                )

    logger.info(f"\n{'=' * 60}")
    logger.info("💰 ПАРАЛЛЕЛЬНЫЕ СТРАТЕГИИ (портфель)")
    logger.info(f"{'=' * 60}")
    logger.info(f"  Сигнальная стратегия PnL: {total_return:+.2f}%")
    logger.info("  Grid Trading v4 (ML-enhanced):")
    logger.info(f"    PnL:            {port_grid_total:+.4f} USD ({port_grid_count} fill-ов)")
    if port_grid_fee_total > 0:
        logger.info(
            f"    Комиссии:       {-port_grid_fee_total:+.4f} USD (по {GRID_FEE_PER_FILL * 100:.2f}% за круг)"
        )
    logger.info(f"    Баров активен:  {port_grid_bars_active}")
    logger.info("    Блокировки (все монеты суммарно):")
    logger.info(f"      HMM != 0:     {port_grid_block_counts['hmm']}")
    logger.info(f"      BB узкий:     {port_grid_block_counts['bb_narrow']}")
    logger.info(f"      ADX > порог:  {port_grid_block_counts['adx']}  ← NEW")
    logger.info(f"      ML сигнал:    {port_grid_block_counts['ml_signal']}  ← NEW")
    if port_grid_stale_count > 0:
        logger.info(
            f"    Stale closes:   {port_grid_stale_count} (PnL={port_grid_stale_loss:+.4f} USD)"
        )
    if port_grid_bars_active > 0:
        avg_size = port_grid_size_sum / port_grid_bars_active
        avg_fills = port_grid_fills_sum / port_grid_bars_active
        logger.info("    Адаптивные параметры (средние за активные бары):")
        logger.info(f"      Order size:   ${avg_size:.2f}")
        logger.info(f"      Max fills:    {avg_fills:.1f}")
    logger.info(f"  Доп. доход:                {port_grid_total:+.4f} USD")

    logger.info(f"\n{'─' * 60}")
    logger.info("  📊 Фоновый доход по монетам:")
    logger.info(f"  {'Монета':<14} {'Grid':>10}")
    logger.info(f"  {'─' * 26}")
    for cur in sorted(currency_data.keys()):
        g_pnl = grid_by_currency.get(cur, 0.0)
        logger.info(f"  {cur:<14} {g_pnl:>+10.2f}")
    logger.info(f"{'=' * 60}")


class Command(BaseCommand):
    help = "Бэктест стратегии: сигнал -> вход -> выход по SL/TP"

    def add_arguments(self, parser):
        parser.add_argument(
            "currency",
            nargs="?",
            type=str,
            default=None,
            help=(
                "Конкретная монета (напр. BTC_USDT) — одиночный бэктест: одна позиция, "
                "своя история. Без аргумента запускается ДРУГОЙ алгоритм — портфельный "
                "бэктест по всем монетам с общей сеткой дат и лимитами на портфель."
            ),
        )
        parser.add_argument("--horizon", type=str, default=None)
        parser.set_defaults(verbose=True)
        parser.add_argument(
            "--verbose",
            action="store_true",
            dest="verbose",
            help="Подробный лог (включен по умолчанию).",
        )
        parser.add_argument(
            "--no-verbose",
            action="store_false",
            dest="verbose",
            help="Отключить подробный лог.",
        )
        parser.add_argument(
            "--portfolio-workers",
            type=int,
            default=0,
            help=(
                "Потоки для подготовки монет в портфельном бэктесте "
                "(0 = авто: min(8, max(2, cpu_count)))."
            ),
        )

    def handle(self, *args, **options):
        target_currency = options["currency"]

        if not target_currency:
            logger.info("🚀 Запуск ПОРТФЕЛЬНОГО бэктеста (логика live_monitor: один ордер за раз)")
            try:
                run_portfolio_backtest(
                    lookback=DEFAULT_LOOKBACK,
                    verbose=options.get("verbose", False),
                    precompute_workers=int(options.get("portfolio_workers", 0) or 0),
                )
            except Exception as e:
                logger.error(f"Ошибка портфельного бэктеста: {e}", exc_info=True)
            logger.info("\n✅ Бэктестирование завершено.")
            return

        logger.info("🚀 Запуск бэктеста (стратегия: адаптивные SL/TP через ATR)")

        available_models = defaultdict(set)
        if os.path.exists(MODEL_DIR):
            for filename in os.listdir(MODEL_DIR):
                if "_meta.json" in filename and filename.startswith("stacking_"):
                    try:
                        parts = (
                            filename.replace("_meta.json", "").replace("stacking_", "").split("_")
                        )
                        horizon_p, currency_p = parts[0], "_".join(parts[1:])
                        if currency_p and horizon_p:
                            available_models[currency_p].add(horizon_p)
                    except IndexError:
                        continue

        if not available_models:
            logger.error(f"Не найдено моделей в '{MODEL_DIR}'.")
            return

        target_horizon = options["horizon"]
        models_to_run = defaultdict(set)

        if target_currency not in available_models:
            logger.error(f"Модели для {target_currency} не найдены.")
            return
        if target_horizon:
            if target_horizon not in available_models[target_currency]:
                logger.error(f"Горизонт {target_horizon} не найден для {target_currency}.")
                return
            models_to_run[target_currency].add(target_horizon)
        else:
            models_to_run[target_currency] = available_models[target_currency]

        total_backtests = sum(len(hs) for hs in models_to_run.values())
        current_bt = 0

        for currency, horizons in sorted(models_to_run.items()):
            for horizon in sorted(horizons):
                current_bt += 1
                logger.info(
                    f"\n--- Бэктест {current_bt}/{total_backtests}: {currency} ({horizon}) ---"
                )
                logger.info("    SL/TP: АДАПТИВНЫЙ (ATR × множитель)")
                logger.info(
                    f"    Макс. удержание: "
                    f"{MAX_HOLDING_PERIODS.get(horizon, DEFAULT_MAX_HOLDING)} свечей"
                )
                logger.info(
                    f"    Комиссии Bybit: Maker={MAKER_FEE * 100:.2f}%, Taker={TAKER_FEE * 100:.2f}%"
                )
                try:
                    run_single_backtest(
                        currency=currency,
                        horizon=horizon,
                        lookback=DEFAULT_LOOKBACK,
                        verbose=options.get("verbose", False),
                    )
                except Exception as e:
                    logger.error(f"Ошибка бэктеста {currency} ({horizon}): {e}", exc_info=True)

        logger.info("\n✅ Бэктестирование завершено.")
