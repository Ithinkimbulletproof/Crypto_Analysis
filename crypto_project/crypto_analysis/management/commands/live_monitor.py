"""
Живой мониторинг — daemon-команда, объединяющая все модули.

Запуск:
    python manage.py live_monitor
    python manage.py live_monitor --interval 3600   # каждый час (по умолчанию)
    python manage.py live_monitor --paper            # paper trading (по умолчанию)
    python manage.py live_monitor --once             # один цикл и выход

Цикл работы (каждый час):
    1. prepare_data — обновить данные с бирж
    2. make_predictions — получить сигналы для всех валют
    3. Проверить открытые позиции — закрыть по SL/TP/TIMEOUT
    4. Открыть новые позиции по сигналам (paper trading)
    5. regime_detector — проверить режим рынка
    6. performance_monitor — проверить здоровье моделей
    7. adaptive_sl_tp — пересчитать уровни (если надо)
    8. Отправить уведомления в Telegram (если надо)
"""

import logging
import os
import signal
import sys
import time
from datetime import timedelta

import numpy as np
import pandas as pd
from django.core.management import call_command
from django.core.management.base import BaseCommand
from django.utils import timezone

from crypto_analysis.ml_models.predictions import (
    load_model_and_transformer,
    make_predictions,
)
from crypto_analysis.models import TradeRecord
from crypto_analysis.trading.adaptive_sl_tp import (
    compute_adaptive_sl_tp,
    optimize_all as optimize_all_sltp,
)
from crypto_analysis.trading.performance_monitor import (
    check_all_models,
    THRESHOLD_CRITICAL,
    THRESHOLD_WARNING,
)
from crypto_analysis.trading.regime_detector import (
    detect_regime_change,
    get_current_regime,
)
from crypto_analysis.trading.trade_journal import (
    close_trade,
    get_open_trades,
    open_trade,
)
from crypto_analysis.trading import telegram_notifier as tg

logger = logging.getLogger(__name__)

# Константы
DATA_DIR = "data_exports"
DEFAULT_LOOKBACK = 48

# Bybit fees
MAKER_FEE = 0.0001
TAKER_FEE = 0.0006
DEFAULT_SLIPPAGE = 0.0002
FUNDING_RATE = 0.0001
FUNDING_INTERVAL_HOURS = 8

MAX_HOLDING_PERIODS = {
    "1h": 15,
    "24h": 72,
}


class Command(BaseCommand):
    help = "Живой мониторинг: сигналы, paper trading, детекция деградации, Telegram-отчёты"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._running = True
        self._last_daily_report = None
        self._last_sltp_optimization = None
        self._known_regimes = {}  # {currency: regime}
        self._cycle_count = 0

    def add_arguments(self, parser):
        parser.add_argument(
            "--interval", type=int, default=3600,
            help="Интервал между циклами в секундах (по умолчанию 3600 = 1 час)",
        )
        parser.add_argument(
            "--paper", action="store_true", default=True,
            help="Paper trading режим (по умолчанию)",
        )
        parser.add_argument(
            "--once", action="store_true", default=False,
            help="Выполнить один цикл и выйти",
        )
        parser.add_argument(
            "--no-prepare", action="store_true", default=False,
            help="Не обновлять данные (prepare_data) перед каждым циклом",
        )

    def handle(self, *args, **options):
        interval = options["interval"]
        is_paper = options["paper"]
        run_once = options["once"]
        no_prepare = options["no_prepare"]

        # Graceful shutdown
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)

        mode_str = "PAPER" if is_paper else "LIVE"
        logger.info(f"{'='*60}")
        logger.info(f"  LIVE MONITOR запущен ({mode_str})")
        logger.info(f"  Интервал: {interval}с | Once: {run_once}")
        logger.info(f"{'='*60}")

        while self._running:
            try:
                cycle_start = time.time()
                self._cycle_count += 1
                logger.info(f"\n--- Цикл #{self._cycle_count} | {timezone.now().strftime('%Y-%m-%d %H:%M')} ---")

                self._run_cycle(
                    no_prepare=no_prepare,
                    is_paper=is_paper,
                )

                elapsed = time.time() - cycle_start
                logger.info(f"--- Цикл #{self._cycle_count} завершён за {elapsed:.0f}с ---")

                if run_once:
                    logger.info("Режим --once: выход")
                    break

                # Ожидание до следующего цикла
                sleep_time = max(0, interval - elapsed)
                if sleep_time > 0:
                    logger.info(f"Следующий цикл через {sleep_time:.0f}с...")
                    time.sleep(sleep_time)

            except KeyboardInterrupt:
                logger.info("Получен сигнал остановки")
                break
            except Exception as e:
                logger.error(f"Ошибка в цикле: {e}", exc_info=True)
                # Пауза перед повторной попыткой
                time.sleep(min(interval, 60))

        logger.info("LIVE MONITOR остановлен")

    def _signal_handler(self, signum, frame):
        logger.info(f"Получен сигнал {signum}, останавливаемся...")
        self._running = False

    def _run_cycle(self, no_prepare: bool, is_paper: bool):
        """Один цикл мониторинга."""

        # === 1. Обновление данных ===
        if not no_prepare:
            logger.info("[1/7] Обновление данных (prepare_data)...")
            try:
                call_command("prepare_data")
            except Exception as e:
                logger.warning(f"prepare_data ошибка: {e}. Используем имеющиеся данные.")
        else:
            logger.info("[1/7] Пропуск prepare_data (--no-prepare)")

        # === 2. Определение доступных валют ===
        unified_files = []
        if os.path.exists(DATA_DIR):
            unified_files = [
                f for f in os.listdir(DATA_DIR)
                if f.startswith("unified_data_") and f.endswith(".csv")
            ]

        if not unified_files:
            logger.error(f"Нет файлов данных в {DATA_DIR}")
            return

        currencies = [f.replace("unified_data_", "").replace(".csv", "") for f in unified_files]
        logger.info(f"[2/7] Валюты: {', '.join(currencies)}")

        # === 3. Проверка и закрытие открытых позиций ===
        logger.info("[3/7] Проверка открытых позиций...")
        self._check_open_positions(currencies)

        # === 4. Получение сигналов и открытие позиций ===
        logger.info("[4/7] Получение сигналов...")
        regime_changes = {}

        for currency in currencies:
            try:
                df = pd.read_csv(os.path.join(DATA_DIR, f"unified_data_{currency}.csv"))
                if np.issubdtype(df["date"].dtype, np.number):
                    df["date"] = pd.to_datetime(df["date"], unit="s")
                else:
                    df["date"] = pd.to_datetime(df["date"])

                if len(df) < DEFAULT_LOOKBACK:
                    logger.warning(f"Недостаточно данных для {currency}: {len(df)}")
                    continue

                # Определение режима
                regime_result = detect_regime_change(
                    df, previous_regime=self._known_regimes.get(currency)
                )
                current_regime = regime_result["current_regime"]
                regime_changes[currency] = regime_result["regime_changed"]

                if regime_result["regime_changed"]:
                    old_regime = self._known_regimes.get(currency)
                    tg.notify_regime_change(
                        currency=currency,
                        old_regime=old_regime,
                        new_regime=current_regime,
                        confidence=regime_result["confidence"],
                        signals=regime_result["signals"],
                    )

                self._known_regimes[currency] = current_regime

                # Предсказания
                window = df.tail(DEFAULT_LOOKBACK).copy()
                self._process_signals(
                    currency=currency,
                    window=window,
                    df_full=df,
                    regime=current_regime,
                    is_paper=is_paper,
                )

            except Exception as e:
                logger.error(f"Ошибка обработки {currency}: {e}", exc_info=True)

        # === 5. Мониторинг здоровья моделей ===
        logger.info("[5/7] Проверка здоровья моделей...")
        alerts = check_all_models(currencies, regime_changes)
        self._process_alerts(alerts)

        # === 6. Оптимизация SL/TP (раз в сутки) ===
        logger.info("[6/7] Проверка SL/TP...")
        now = timezone.now()
        if (
            self._last_sltp_optimization is None
            or (now - self._last_sltp_optimization).total_seconds() > 86400
        ):
            for currency in currencies:
                try:
                    results = optimize_all_sltp(currency)
                    if results:
                        logger.info(f"[ADAPTIVE] Обновлено {len(results)} конфигураций SL/TP для {currency}")
                except Exception as e:
                    logger.error(f"Ошибка оптимизации SL/TP для {currency}: {e}")
            self._last_sltp_optimization = now
        else:
            logger.info("[6/7] SL/TP оптимизация не требуется (раз в сутки)")

        # === 7. Ежедневный отчёт ===
        logger.info("[7/7] Проверка отчёта...")
        if (
            self._last_daily_report is None
            or (now - self._last_daily_report).total_seconds() > 86400
        ):
            self._send_daily_reports(currencies)
            self._last_daily_report = now

    def _process_signals(
        self,
        currency: str,
        window: pd.DataFrame,
        df_full: pd.DataFrame,
        regime: str,
        is_paper: bool,
    ):
        """Обработать сигналы для одной валюты."""

        # Проверяем, нет ли уже открытой позиции
        open_trades = get_open_trades(currency)
        if open_trades:
            logger.info(f"  {currency}: есть открытая позиция, пропускаем новые сигналы")
            return

        for horizon in ["1h", "24h"]:
            try:
                models, transformers = load_model_and_transformer(currency, horizon)
                if not models or "stacking" not in models:
                    continue

                # Предвычисляем ADX
                import ta
                try:
                    adx_indicator = ta.trend.ADXIndicator(
                        df_full["high_price"], df_full["low_price"], df_full["close_price"], window=14
                    )
                    adx_value = adx_indicator.adx().iloc[-1]
                except Exception:
                    adx_value = None

                results = make_predictions(
                    window,
                    lookback=DEFAULT_LOOKBACK,
                    loaded_models=models,
                    loaded_transformers=transformers,
                    currency=currency,
                    horizons_to_predict=[horizon],
                    precomputed_adx=adx_value,
                )

                if horizon not in results:
                    continue

                pred = results[horizon]
                signal_type = pred["signal"]
                if signal_type == "HOLD":
                    continue

                signal_strength = pred.get("signal_strength", "weak")
                confidence = pred["confidence"]
                current_price = float(window["close_price"].iloc[-1])
                current_time = window["date"].iloc[-1]

                # ATR для адаптивных SL/TP
                high_low = df_full["high_price"] - df_full["low_price"]
                high_close = (df_full["high_price"] - df_full["close_price"].shift()).abs()
                low_close = (df_full["low_price"] - df_full["close_price"].shift()).abs()
                tr = pd.DataFrame({"hl": high_low, "hc": high_close, "lc": low_close}).max(axis=1)
                current_atr = float(tr.rolling(14, min_periods=1).mean().iloc[-1])

                # Волатильность
                returns = df_full["close_price"].pct_change().dropna()
                volatility = float(returns.rolling(24).std().iloc[-1]) if len(returns) > 24 else None

                # Адаптивные SL/TP
                sltp = compute_adaptive_sl_tp(
                    currency=currency,
                    horizon=horizon,
                    signal_strength=signal_strength,
                    current_atr=current_atr,
                    current_price=current_price,
                )

                sl_pct = sltp["sl_percent"]
                tp_pct = sltp["tp_percent"]

                # Расчёт SL/TP цен
                if signal_type == "LONG":
                    entry_price = current_price * (1 + DEFAULT_SLIPPAGE)
                    sl_price = entry_price * (1 - sl_pct)
                    tp_price = entry_price * (1 + tp_pct)
                else:
                    entry_price = current_price * (1 - DEFAULT_SLIPPAGE)
                    sl_price = entry_price * (1 + sl_pct)
                    tp_price = entry_price * (1 - tp_pct)

                # Открываем сделку
                trade = open_trade(
                    currency=currency,
                    horizon=horizon,
                    direction=signal_type,
                    signal_strength=signal_strength,
                    confidence=confidence,
                    agreement_ratio=pred.get("agreement_ratio", 0),
                    adx_value=pred.get("adx_value"),
                    num_agreeing_models=pred.get("num_agreeing_models", 0),
                    entry_price=entry_price,
                    entry_time=current_time,
                    sl_price=sl_price,
                    tp_price=tp_price,
                    sl_percent=sl_pct,
                    tp_percent=tp_pct,
                    market_regime=regime,
                    atr_at_entry=current_atr,
                    volatility_at_entry=volatility,
                    is_paper=is_paper,
                )

                # Telegram уведомление
                tg.notify_signal(
                    currency=currency,
                    horizon=horizon,
                    direction=signal_type,
                    signal_strength=signal_strength,
                    confidence=confidence,
                    sl_percent=sl_pct,
                    tp_percent=tp_pct,
                    entry_price=entry_price,
                    adx_value=pred.get("adx_value"),
                    regime=regime,
                )

                logger.info(
                    f"  {currency}/{horizon}: {signal_type} @ {entry_price:.2f} "
                    f"SL={sl_pct*100:.1f}% TP={tp_pct*100:.1f}% ({sltp['source']})"
                )

                break  # Одна позиция на валюту

            except Exception as e:
                logger.error(f"  Ошибка сигналов {currency}/{horizon}: {e}", exc_info=True)

    def _check_open_positions(self, currencies: list[str]):
        """Проверить открытые позиции: закрыть по SL/TP/TIMEOUT."""

        for currency in currencies:
            open_positions = get_open_trades(currency)
            if not open_positions:
                continue

            # Загружаем текущие данные
            data_file = os.path.join(DATA_DIR, f"unified_data_{currency}.csv")
            if not os.path.exists(data_file):
                continue

            df = pd.read_csv(data_file)
            if np.issubdtype(df["date"].dtype, np.number):
                df["date"] = pd.to_datetime(df["date"], unit="s")
            else:
                df["date"] = pd.to_datetime(df["date"])

            current_price = float(df["close_price"].iloc[-1])
            current_time = df["date"].iloc[-1]

            for trade in open_positions:
                should_close = False
                exit_reason = None
                exit_price = None

                # Проверка SL
                if trade.direction == "LONG" and current_price <= trade.sl_price:
                    should_close = True
                    exit_reason = "SL"
                    exit_price = trade.sl_price * (1 - DEFAULT_SLIPPAGE)
                elif trade.direction == "SHORT" and current_price >= trade.sl_price:
                    should_close = True
                    exit_reason = "SL"
                    exit_price = trade.sl_price * (1 + DEFAULT_SLIPPAGE)

                # Проверка TP
                if not should_close:
                    if trade.direction == "LONG" and current_price >= trade.tp_price:
                        should_close = True
                        exit_reason = "TP"
                        exit_price = trade.tp_price * (1 - DEFAULT_SLIPPAGE)
                    elif trade.direction == "SHORT" and current_price <= trade.tp_price:
                        should_close = True
                        exit_reason = "TP"
                        exit_price = trade.tp_price * (1 + DEFAULT_SLIPPAGE)

                # Проверка TIMEOUT
                if not should_close:
                    max_bars = MAX_HOLDING_PERIODS.get(trade.horizon, 15)
                    # Считаем количество свечей с момента входа
                    entry_time = pd.Timestamp(trade.entry_time)
                    if hasattr(entry_time, 'tz') and entry_time.tz is not None:
                        entry_time = entry_time.tz_localize(None)
                    current_ts = pd.Timestamp(current_time)
                    if hasattr(current_ts, 'tz') and current_ts.tz is not None:
                        current_ts = current_ts.tz_localize(None)

                    hours_held = (current_ts - entry_time).total_seconds() / 3600
                    bars_held = int(hours_held)  # 1 бар = 1 час

                    if bars_held >= max_bars:
                        should_close = True
                        exit_reason = "TIMEOUT"
                        exit_price = current_price * (
                            1 - DEFAULT_SLIPPAGE if trade.direction == "LONG" else 1 + DEFAULT_SLIPPAGE
                        )

                if should_close and exit_price is not None:
                    # Расчёт расходов
                    entry_fee = MAKER_FEE
                    exit_fee = TAKER_FEE if exit_reason in ["SL", "TP"] else MAKER_FEE

                    entry_time = pd.Timestamp(trade.entry_time)
                    if hasattr(entry_time, 'tz') and entry_time.tz is not None:
                        entry_time = entry_time.tz_localize(None)
                    current_ts = pd.Timestamp(current_time)
                    if hasattr(current_ts, 'tz') and current_ts.tz is not None:
                        current_ts = current_ts.tz_localize(None)
                    hours_held = (current_ts - entry_time).total_seconds() / 3600
                    bars_held = int(hours_held)

                    funding_periods = int(hours_held / FUNDING_INTERVAL_HOURS)
                    funding_cost = funding_periods * FUNDING_RATE if trade.direction == "LONG" else -funding_periods * FUNDING_RATE

                    close_trade(
                        trade=trade,
                        exit_price=exit_price,
                        exit_time=current_time,
                        exit_reason=exit_reason,
                        bars_held=bars_held,
                        fees_paid=entry_fee + exit_fee,
                        funding_paid=funding_cost,
                    )

                    tg.notify_trade_closed(
                        currency=trade.currency,
                        direction=trade.direction,
                        horizon=trade.horizon,
                        pnl_percent=trade.pnl_percent,
                        exit_reason=exit_reason,
                        bars_held=bars_held,
                        entry_price=trade.entry_price,
                        exit_price=exit_price,
                    )

    def _process_alerts(self, alerts: list[dict]):
        """Обработать алерты от performance monitor."""
        for alert in alerts:
            tg.notify_degradation_alert(
                currency=alert["currency"],
                horizon=alert["horizon"],
                degradation_score=alert["degradation_score"],
                alert_level=alert["alert_level"],
                reason=alert.get("retrain_reason"),
                retrain_recommended=alert.get("retrain_recommended", False),
                stop_trading=alert.get("stop_trading", False),
            )

            # Если нужно переобучение
            if alert.get("retrain_recommended"):
                tg.notify_retrain_needed(
                    currency=alert["currency"],
                    horizons=[alert["horizon"]],
                    reason=alert.get("retrain_reason", "Деградация модели"),
                    degradation_score=alert["degradation_score"],
                )

    def _send_daily_reports(self, currencies: list[str]):
        """Отправить ежедневные отчёты по всем валютам."""
        from crypto_analysis.trading.trade_journal import get_period_stats, get_rolling_stats
        from crypto_analysis.trading.performance_monitor import compute_degradation_score

        for currency in currencies:
            try:
                stats_24h = get_period_stats(currency, days=1)
                stats_7d = get_period_stats(currency, days=7)

                # Средний degradation
                deg_scores = []
                for horizon in ["1h", "24h"]:
                    result = compute_degradation_score(currency, horizon)
                    deg_scores.append(result["degradation_score"])
                avg_deg = np.mean(deg_scores) if deg_scores else 0

                tg.notify_daily_report(
                    currency=currency,
                    win_rate_24h=stats_24h.get("win_rate"),
                    win_rate_7d=stats_7d.get("win_rate"),
                    total_pnl_24h=stats_24h.get("total_pnl"),
                    total_pnl_7d=stats_7d.get("total_pnl"),
                    trades_count_24h=stats_24h.get("count", 0),
                    max_drawdown_7d=stats_7d.get("max_drawdown"),
                    degradation_score=avg_deg,
                    regime=self._known_regimes.get(currency),
                )
            except Exception as e:
                logger.error(f"Ошибка ежедневного отчёта {currency}: {e}")
