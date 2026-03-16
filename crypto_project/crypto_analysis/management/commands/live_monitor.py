"""
Живой мониторинг — daemon-команда, объединяющая все модули.

Запуск:
    python manage.py live_monitor
    python manage.py live_monitor --interval 3600   # каждый час (по умолчанию)
    python manage.py live_monitor --once             # один цикл и выход

Цикл работы (каждый час):
    1. prepare_data — обновить данные с бирж
    2. make_predictions — получить сигналы для всех валют
    3. Проверить открытые позиции — закрыть по SL/TP/TIMEOUT (на бирже и в БД)
    4. Открыть новую позицию по сигналу — реальный ордер на Bybit
    5. performance_monitor — проверить здоровье моделей
    6. Telegram-уведомления (сигнал+ордер, здоровье, heartbeat)

Ордера:
    - Размер: $5 за позицию
    - Максимум 1 открытый ордер на все валюты
    - SL/TP выставляются на бирже (MarkPrice)
    - Плечо: 1x (без маржинального плеча)

Telegram-уведомления:
    - Получен сигнал → выставлен ордер с характеристиками
    - Мониторинг здоровья моделей (при проблемах)
    - Heartbeat: если за 24ч нет ни одного нового ордера — отчёт «система жива»
"""

import hashlib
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
from crypto_analysis.models import ModelHealth, TradeRecord
from crypto_analysis.trading.adaptive_sl_tp import (
    compute_adaptive_sl_tp,
)
from crypto_analysis.trading.bybit_executor import (
    check_exchange_position,
    close_existing_position,
    open_position as bybit_open_position,
    check_balance,
    update_trading_stop,
    get_funding_rate,
    get_recent_closed_pnl,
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
    _compute_model_version,
    close_trade,
    get_open_trades,
    open_trade,
)
from crypto_analysis.trading import telegram_notifier as tg
from crypto_analysis.trading.grid_trading import (
    run_grid_cycle,
    get_grid_positions,
    close_all_grid_positions,
)
logger = logging.getLogger(__name__)

# Константы
DATA_DIR = "data_exports"
# Путь к файлу остановки: при старте handle() подменяется на <рабочая_папка>/data_exports/live_monitor.stop
# и рабочая папка пишется в registry, чтобы stop_live_monitor создавал файл там же
_REGISTRY_DIR = os.path.join(os.environ.get("APPDATA", os.path.expanduser("~")), "Crypto_Analysis")
REGISTRY_CWD_FILE = os.path.join(_REGISTRY_DIR, "monitor_cwd.txt")
STOP_FILE = os.path.join(_REGISTRY_DIR, "live_monitor.stop")  # по умолчанию; в handle() переопределяется
DEFAULT_LOOKBACK = 48
DEFAULT_INTERVAL = 15 * 60  # 15 минут в секундах (базовый интервал цикла)
INTERVAL_WITH_POSITION_SEC = 15 * 60  # 15 мин — при открытом ордере (чаще проверять скользящий)

# Bybit fees
MAKER_FEE = 0.0001
TAKER_FEE = 0.0006
DEFAULT_SLIPPAGE = 0.0002
FUNDING_RATE = 0.0001
FUNDING_INTERVAL_HOURS = 8

MAX_HOLDING_PERIODS = {
    "24h": 36,  # синхрон с бэктестом (меньше накопление убытков)
}

# Входим только по very_strong на 24h (weak/strong по бэктесту дают слабый или отрицательный avg PnL)
MIN_STRENGTH_FOR_24H = ("very_strong",)

# Per-currency фильтры (синхрон с backtest.py)
from crypto_analysis.management.commands.backtest import BACKTEST_FILTERS

# Ранг силы сигнала для приоритизации (больше = лучше)
STRENGTH_RANK = {"weak": 1, "strong": 2, "very_strong": 3}

# Размер ордера: % от доступного баланса, но не менее Bybit min notional
POSITION_SIZE_PCT = 0.10   # 10% баланса
MIN_ORDER_USD = 5.0        # минимум Bybit

# Плечо по силе сигнала (синхрон с бэктестом)
LEVERAGE_BY_STRENGTH = {
    "weak": 1,
    "strong": 2,
    "very_strong": 7,
}

# Trailing Stop (синхрон с бэктестом)
TRAILING_ACTIVATION = 1.0    # активация после 100% TP
TRAILING_LOCK_RATIO = 0.50   # lock 50% профита при 100-149% TP
TRAILING_LOCK_150 = 0.60     # lock 60% при 150-199% TP
TRAILING_LOCK_200 = 0.70     # lock 70% при 200%+ TP

# Heartbeat: если за 24ч нет ни одного нового ордера
HEARTBEAT_INTERVAL_HOURS = 24
# Периодический статус-отчёт в Telegram (каждые 6ч; при старте не дублируем — только «LIVE MONITOR запущен»)
STATUS_REPORT_INTERVAL_HOURS = 6


class Command(BaseCommand):
    help = "Живой мониторинг: сигналы, реальная торговля через Bybit, Telegram-отчёты"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._running = True
        self._trading_paused = False  # Пауза торговли при деградации
        self._model_version = ""     # Хэш текущих моделей
        self._last_heartbeat = None
        self._last_status_report = None  # первый отчёт через 6ч (при старте — только «LIVE MONITOR запущен»)
        self._run_start = None
        self._known_regimes = {}  # {currency: regime}
        self._cycle_count = 0

    def add_arguments(self, parser):
        parser.add_argument(
            "--interval", type=int, default=DEFAULT_INTERVAL,
            help="Интервал между циклами в секундах, когда нет открытых позиций (по умолчанию 3600). При открытой позиции — 15 мин.",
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
        global STOP_FILE
        interval = options["interval"]
        run_once = options["once"]
        no_prepare = options["no_prepare"]

        # Файл остановки — в рабочей папке монитора; пишем её в registry, чтобы stop_live_monitor создавал файл там же
        cwd = os.getcwd()
        STOP_FILE = os.path.join(cwd, DATA_DIR, "live_monitor.stop")
        try:
            os.makedirs(_REGISTRY_DIR, exist_ok=True)
            with open(REGISTRY_CWD_FILE, "w", encoding="utf-8") as f:
                f.write(cwd)
        except OSError as e:
            logger.warning("Не удалось записать registry для stop_live_monitor: %s", e)

        # Graceful shutdown
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)

        logger.info(f"{'='*60}")
        logger.info(f"  LIVE MONITOR запущен (TRADING)")
        logger.info(f"  Интервал: {interval}с ({interval/3600:.1f}ч) | Once: {run_once}")
        logger.info(f"  Размер ордера: {POSITION_SIZE_PCT*100:.0f}% баланса (мин ${MIN_ORDER_USD})")
        logger.info(f"{'='*60}")

        from django.conf import settings as django_settings

        # Стартовая проверка грида: если при старте есть сохранённое состояние сетки —
        # просто логируем и шлём уведомление в Telegram, что грид продолжит работу.
        # Сами лимитные ордера висят на бирже; синхронизация и управление происходят
        # в _run_cycle() через run_grid_cycle / _manage_existing_grid.
        try:
            from crypto_analysis.trading.grid_trading import get_grid_positions as _get_grid_pos

            gr_pos = _get_grid_pos()
            if gr_pos:
                pairs = list(gr_pos.keys())
                logger.info(
                    "  [STARTUP] Обнаружено сохранённое состояние грида: %s. "
                    "Сетка будет продолжена с существующими лимитными ордерами.",
                    ", ".join(pairs),
                )
                tg.send_message(
                    "🔁 <b>Грид восстановлен после перезапуска</b>\n\n"
                    f"Пары: {', '.join(pairs)}\n"
                    "Лимитные ордера на бирже сохранены, управление продолжится "
                    "с текущего состояния (как на момент старта)."
                )
        except Exception as e:
            logger.error("  Ошибка проверки состояния грида при старте: %s", e, exc_info=True)

        # Стартовая проверка: подчистка осиротевших спотовых остатков
        # Пыль (< $1) игнорируется — её можно конвертировать на Bybit вручную
        from crypto_analysis.trading.bybit_executor import (
            get_coin_balance, get_session as _get_sess, get_current_price,
            place_spot_market_order,
        )
        MIN_ORPHAN_USD = 1.0
        try:
            _sess = _get_sess()
            if _sess:
                stablecoin = {"USDT", "USDC", "USD"}
                all_coins = set()
                for pair in django_settings.CRYPTOPAIRS:
                    base = pair.replace("/USDT", "").replace("_USDT", "")
                    if base not in stablecoin:
                        all_coins.add(base)
                orphan_sold = []
                dust_coins = []
                for coin in sorted(all_coins):
                    bal = get_coin_balance(coin)
                    if not bal or bal <= 0:
                        continue
                    cur = f"{coin}_USDT"
                    price = get_current_price(_sess, cur)
                    value_usd = bal * price if price else 0
                    if value_usd < MIN_ORPHAN_USD:
                        if value_usd > 0.01:
                            dust_coins.append(f"{coin} (${value_usd:.2f})")
                        continue
                    logger.warning(f"  ⚠️ Осиротевший спот: {coin} = {bal} (${value_usd:.2f})")
                    result = place_spot_market_order(_sess, cur, "Sell", str(bal))
                    if result:
                        orphan_sold.append(f"{coin} (${value_usd:.2f})")
                        logger.info(f"  ✅ Продан осиротевший {coin}")
                    else:
                        logger.warning(f"  ❌ Не удалось продать {coin} — продай вручную")
                if dust_coins:
                    logger.info(f"  Пыль (< ${MIN_ORPHAN_USD}): {', '.join(dust_coins)}")
                if orphan_sold:
                    tg.send_message(
                        f"🧹 <b>Подчищены спотовые остатки</b>\n"
                        f"{', '.join(orphan_sold)}"
                    )
        except Exception as e:
            logger.error(f"  Ошибка подчистки спотовых остатков: {e}", exc_info=True)

        # Стартовая проверка: обнаружение моделей и проверка здоровья
        startup_currencies = self._detect_currencies()
        if startup_currencies:
            self._startup_health_check(startup_currencies)

        balance = check_balance()
        bal_total = balance.get("usdt_wallet", balance.get("total", 0)) if balance else 0
        bal_avail = balance.get("usdt_available", balance.get("available", 0)) if balance else 0
        open_count = len(get_open_trades())
        tg.notify_startup(
            balance_usdt=bal_total,
            balance_available=bal_avail,
            open_positions=open_count,
            signal_pairs=list(django_settings.SIGNAL_PAIRS),
            all_pairs=list(django_settings.CRYPTOPAIRS),
        )
        self._last_status_report = timezone.now()
        self._run_start = time.time()

        while self._running:
            try:
                cycle_start = time.time()
                self._cycle_count += 1
                logger.info(
                    f"\n--- Цикл #{self._cycle_count} | "
                    f"{timezone.now().strftime('%Y-%m-%d %H:%M')} ---"
                )

                # Остановка по файлу-сигналу (ярлык / python manage.py stop_live_monitor)
                if os.path.exists(STOP_FILE):
                    try:
                        os.remove(STOP_FILE)
                    except OSError:
                        pass
                    logger.info("  Обнаружен файл остановки — завершаем работу...")
                    self._running = False
                    break

                self._run_cycle(no_prepare=no_prepare)

                elapsed = time.time() - cycle_start
                logger.info(f"--- Цикл #{self._cycle_count} завершён за {elapsed:.0f}с ---")

                self._check_status_report()

                if run_once:
                    logger.info("Режим --once: выход")
                    break

                # Интервал: 15 мин при открытых позициях, иначе из настроек
                open_trades = get_open_trades()
                effective_interval = INTERVAL_WITH_POSITION_SEC if open_trades else interval
                sleep_time = max(0, effective_interval - elapsed)
                if sleep_time > 0:
                    label = f"{sleep_time // 60:.0f} мин"
                    logger.info(f"Следующий цикл через {sleep_time:.0f}с ({label})...")
                    slept = 0
                    while slept < sleep_time and self._running:
                        chunk = min(2, sleep_time - slept)  # проверка каждые 2 сек — быстрая остановка
                        time.sleep(chunk)
                        slept += chunk
                        if os.path.exists(STOP_FILE):
                            try:
                                os.remove(STOP_FILE)
                            except OSError:
                                pass
                            logger.info("  Обнаружен файл остановки — завершаем работу...")
                            self._running = False
                            break

            except KeyboardInterrupt:
                logger.info("Получен сигнал остановки")
                break
            except Exception as e:
                logger.error(f"Ошибка в цикле: {e}", exc_info=True)
                tg.send_message(
                    f"⚠️ <b>Ошибка в цикле #{self._cycle_count}</b>\n\n"
                    f"<code>{str(e)[:500]}</code>"
                )
                # Пауза перед повторной попыткой
                time.sleep(min(interval, 60))

        # При остановке: только показываем итоговый баланс, грид не трогаем (может продолжать жить на бирже)
        logger.info("Остановка LIVE MONITOR: грид и фоновые стратегии не закрываются автоматически.")
        try:
            balance = check_balance()
            bal_total = balance.get("usdt_wallet", balance.get("total", 0)) if balance else 0
            bal_avail = balance.get("usdt_available", balance.get("available", 0)) if balance else 0

            logger.info(f"  Баланс: ${bal_total:.2f} (доступно ${bal_avail:.2f})")
            tg.send_message(
                f"🛑 <b>LIVE MONITOR остановлен</b>\n\n"
                f"💰 Баланс: ${bal_total:.2f}\n"
                f"   Доступно: ${bal_avail:.2f}\n\n"
                f"ℹ️ Грид и фоновые спотовые ордера не закрыты автоматически. "
                f"Используй команду <code>close_grid</code>, если хочешь полностью выйти в USDT."
            )
        except Exception as e:
            logger.error(f"Ошибка отчёта при остановке: {e}", exc_info=True)
            tg.send_message("🛑 <b>LIVE MONITOR остановлен</b>\n⚠️ Ошибка получения баланса")

    def _signal_handler(self, signum, frame):
        logger.info(f"Получен сигнал {signum}, останавливаемся...")
        self._running = False

    # ==========================================================
    # Основной цикл
    # ==========================================================

    def _run_cycle(self, no_prepare: bool):
        """Один цикл мониторинга."""
        if os.path.exists(STOP_FILE):
            try:
                os.remove(STOP_FILE)
            except OSError:
                pass
            logger.info("  Обнаружен файл остановки — завершаем работу...")
            self._running = False
            return

        # === 1. Обновление данных ===
        if not no_prepare:
            logger.info("[1/6] Обновление данных (prepare_data)...")
            try:
                call_command("prepare_data")
            except Exception as e:
                logger.warning(f"prepare_data ошибка: {e}. Используем имеющиеся данные.")
        else:
            logger.info("[1/6] Пропуск prepare_data (--no-prepare)")

        if os.path.exists(STOP_FILE):
            try:
                os.remove(STOP_FILE)
            except OSError:
                pass
            logger.info("  Файл остановки — завершаем...")
            self._running = False
            return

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

        currencies = [
            f.replace("unified_data_", "").replace(".csv", "")
            for f in unified_files
        ]
        from django.conf import settings as django_settings
        # Вселенная для live: все монеты из CRYPTOPAIRS (фон) ИЛИ SIGNAL_PAIRS (сигналы)
        allowed_all = set(django_settings.CRYPTOPAIRS_UNDERSCORE) | set(
            django_settings.SIGNAL_PAIRS_UNDERSCORE
        )
        currencies = [c for c in currencies if c in allowed_all]
        logger.info(f"[2/6] Валюты: {', '.join(currencies)}")

        # === 3. Проверка и закрытие открытых позиций ===
        logger.info("[3/6] Проверка открытых позиций...")
        self._check_open_positions(currencies)

        # === 4. Получение сигналов и открытие позиций ===
        # Если на паузе — проверяем, обновились ли модели
        if self._trading_paused:
            logger.info("[4/6] ⏸ Торговля на паузе — проверка обновления моделей...")
            self._check_model_update(currencies)
            if self._trading_paused:
                logger.info("[4/6] Модели не обновлены — новые ордера не выставляются")

        logger.info("[4/6] Получение сигналов...")
        regime_changes = {}
        signal_candidates = []  # Кандидаты: dict с данными сигнала по каждой монете

        all_open = get_open_trades()
        open_currencies = {t.currency for t in all_open}
        if open_currencies:
            logger.info(
                f"  Открытые позиции ({len(all_open)}): "
                f"{', '.join(f'#{t.id} {t.currency}' for t in all_open)}"
            )

        for currency in currencies:
            try:
                df = pd.read_csv(
                    os.path.join(DATA_DIR, f"unified_data_{currency}.csv")
                )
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
                    logger.info(
                        f"  Смена режима {currency}: "
                        f"{old_regime} → {current_regime}"
                    )

                self._known_regimes[currency] = current_regime

                # Собираем сигналы: пропускаем монеты с открытой позицией
                if not self._trading_paused and currency not in open_currencies:
                    window = df.tail(DEFAULT_LOOKBACK).copy()
                    candidate = self._evaluate_signal(
                        currency=currency,
                        window=window,
                        df_full=df,
                        regime=current_regime,
                    )
                    if candidate is not None:
                        signal_candidates.append(candidate)

            except Exception as e:
                logger.error(
                    f"Ошибка обработки {currency}: {e}", exc_info=True
                )

        # === 4b. Открываем по одному ордеру на каждый сильный сигнал (макс. 1 на монету) ===
        if signal_candidates and not self._trading_paused:
            # Перед ордером: закрываем фоновые стратегии, освобождая капитал
            gr_active = get_grid_positions()
            if gr_active:
                logger.info(
                    f"  🔄 Есть сигнал — закрываем фоновые стратегии "
                    f"(grid={len(gr_active)})..."
                )
                bg_closed = [f"grid:{c}" for c in close_all_grid_positions()]
                if bg_closed:
                    tg.notify_background_strategy(
                        "Фон закрыт",
                        f"Закрыто: {', '.join(bg_closed)}\nПричина: сигнал на вход",
                    )

            opened_count = 0
            for sig in signal_candidates:
                opened = self._execute_signal(sig)
                if opened:
                    opened_count += 1
            if opened_count:
                logger.info(f"  📈 Открыто {opened_count} новых позиций")

        # === 4c. Фоновые стратегии (Grid) ===
        # Grid решает сам (по HMM state == 0), активировать ли сетку — синхрон с backtest
        try:
            _fresh_open = get_open_trades()
            dir_currencies = {t.currency for t in _fresh_open}
            bg_currencies = [c for c in currencies if c not in dir_currencies]

            if not bg_currencies:
                logger.info(
                    f"  [BG] Все пары заняты сигналами ({len(dir_currencies)}) — "
                    f"фон пропущен"
                )
            else:
                logger.info(f"  [GRID] Проверяем {len(bg_currencies)} монет...")
                for currency in bg_currencies:
                    try:
                        df = pd.read_csv(
                            os.path.join(DATA_DIR, f"unified_data_{currency}.csv")
                        )
                        if np.issubdtype(df["date"].dtype, np.number):
                            df["date"] = pd.to_datetime(df["date"], unit="s")
                        else:
                            df["date"] = pd.to_datetime(df["date"])

                        gr_result = run_grid_cycle(currency, df, dir_currencies)
                        if gr_result["action"] in ("opened", "managed"):
                            logger.info(
                                f"  [GRID] {currency}: {gr_result['action']} "
                                f"— {gr_result['details']}"
                            )
                        elif gr_result["action"] == "skipped":
                            logger.info(
                                f"  [GRID] {currency}: пропуск — {gr_result['details']}"
                            )
                        if gr_result["action"] == "opened":
                            tg.notify_background_strategy(
                                "Grid открыт",
                                f"Пара: {currency}\n{gr_result['details']}",
                            )
                    except Exception as e:
                        logger.error(f"  [GRID] {currency}: {e}", exc_info=True)
        except Exception as e:
            logger.error(f"  [BG] Ошибка фоновой стратегии: {e}", exc_info=True)

        if os.path.exists(STOP_FILE):
            try:
                os.remove(STOP_FILE)
            except OSError:
                pass
            logger.info("  Файл остановки — завершаем...")
            self._running = False
            return

        # === 5. Мониторинг здоровья моделей ===
        logger.info("[5/6] Проверка здоровья моделей...")
        alerts = check_all_models(currencies, regime_changes)
        self._process_alerts(alerts)

        # === 6. Heartbeat — если давно не было ордеров ===
        logger.info("[6/6] Проверка heartbeat...")
        self._check_heartbeat()

    # ==========================================================
    # Обработка сигналов и ордеров
    # ==========================================================

    def _evaluate_signal(
        self,
        currency: str,
        window: pd.DataFrame,
        df_full: pd.DataFrame,
        regime: str,
    ) -> dict | None:
        """
        Оценить сигнал для одной валюты (без открытия позиции).
        Возвращает dict с данными лучшего кандидата или None, если сигнала нет.
        Проверка открытых позиций выполняется в _run_cycle (один раз перед циклом).
        """
        best_candidate = None

        for horizon in ["24h"]:
            try:
                models, transformers = load_model_and_transformer(
                    currency, horizon
                )
                if not models or "stacking" not in models:
                    continue

                # ADX
                import ta
                try:
                    adx_indicator = ta.trend.ADXIndicator(
                        df_full["high_price"],
                        df_full["low_price"],
                        df_full["close_price"],
                        window=14,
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
                # Фильтр по силе сигнала: в бою используем только very_strong на 24h
                if signal_strength not in MIN_STRENGTH_FOR_24H:
                    continue

                if horizon == "24h" and currency not in django_settings.SIGNAL_PAIRS_UNDERSCORE:
                    continue

                # Per-currency фильтры (ADX/HMM) — синхрон с бэктестом
                cf = BACKTEST_FILTERS.get(currency, {}).get(horizon, {})
                allowed_hmm = cf.get("hmm_states")
                min_adx_f = cf.get("min_adx")
                if allowed_hmm is not None:
                    hmm_state = pred.get("hmm_state", -1)
                    if hmm_state not in allowed_hmm:
                        continue
                if min_adx_f is not None:
                    adx_val = pred.get("adx_value")
                    if adx_val is None or pd.isna(adx_val) or float(adx_val) <= min_adx_f:
                        continue

                confidence = pred["confidence"]
                current_price = float(window["close_price"].iloc[-1])
                current_time = window["date"].iloc[-1]

                # ATR для адаптивных SL/TP
                high_low = df_full["high_price"] - df_full["low_price"]
                high_close = (
                    df_full["high_price"] - df_full["close_price"].shift()
                ).abs()
                low_close = (
                    df_full["low_price"] - df_full["close_price"].shift()
                ).abs()
                tr = pd.DataFrame(
                    {"hl": high_low, "hc": high_close, "lc": low_close}
                ).max(axis=1)
                current_atr = float(
                    tr.rolling(14, min_periods=1).mean().iloc[-1]
                )

                # Волатильность
                returns = df_full["close_price"].pct_change().dropna()
                volatility = (
                    float(returns.rolling(24).std().iloc[-1])
                    if len(returns) > 24
                    else None
                )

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
                    entry_price = current_price
                    sl_price = entry_price * (1 - sl_pct)
                    tp_price = entry_price * (1 + tp_pct)
                else:
                    entry_price = current_price
                    sl_price = entry_price * (1 + sl_pct)
                    tp_price = entry_price * (1 - tp_pct)

                candidate = {
                    "currency": currency,
                    "horizon": horizon,
                    "signal_type": signal_type,
                    "signal_strength": signal_strength,
                    "confidence": confidence,
                    "adx_value": adx_value,
                    "current_price": current_price,
                    "current_time": current_time,
                    "entry_price": entry_price,
                    "sl_price": sl_price,
                    "tp_price": tp_price,
                    "sl_pct": sl_pct,
                    "tp_pct": tp_pct,
                    "current_atr": current_atr,
                    "volatility": volatility,
                    "regime": regime,
                    "pred": pred,
                }

                logger.info(
                    f"  📊 Кандидат: {currency}/{horizon} {signal_type} "
                    f"(сила={signal_strength}, conf={confidence:.2f}, "
                    f"ADX={adx_value:.1f if adx_value else '?'})"
                )

                # Берём лучший горизонт для этой монеты
                if best_candidate is None:
                    best_candidate = candidate
                else:
                    old_rank = STRENGTH_RANK.get(best_candidate["signal_strength"], 0)
                    new_rank = STRENGTH_RANK.get(signal_strength, 0)
                    old_key = (old_rank, best_candidate["confidence"], best_candidate["adx_value"] or 0)
                    new_key = (new_rank, confidence, adx_value or 0)
                    if new_key > old_key:
                        best_candidate = candidate

                break  # Одна попытка на горизонт для валюты

            except Exception as e:
                logger.error(
                    f"  Ошибка сигналов {currency}/{horizon}: {e}",
                    exc_info=True,
                )

        return best_candidate

    def _select_best_signal(self, candidates: list[dict]) -> dict | None:
        """
        Выбрать лучший сигнал из кандидатов от разных монет.
        Ранжирование: signal_strength → confidence → ADX.
        При полном равенстве: предпочитаем BTC как наиболее ликвидный.
        """
        if not candidates:
            return None

        def sort_key(c):
            strength_rank = STRENGTH_RANK.get(c["signal_strength"], 0)
            conf = c["confidence"]
            adx = c["adx_value"] or 0
            # При равенстве BTC предпочтительнее (ликвидность)
            is_btc = 1 if c["currency"] == "BTC_USDT" else 0
            return (strength_rank, conf, adx, is_btc)

        candidates.sort(key=sort_key, reverse=True)
        best = candidates[0]

        if len(candidates) > 1:
            logger.info(
                f"  🏆 Лучший сигнал из {len(candidates)} кандидатов: "
                f"{best['currency']}/{best['horizon']} {best['signal_type']} "
                f"(сила={best['signal_strength']}, conf={best['confidence']:.2f})"
            )
            for c in candidates[1:]:
                logger.info(
                    f"     ↳ Пропущен: {c['currency']}/{c['horizon']} "
                    f"{c['signal_type']} (сила={c['signal_strength']}, "
                    f"conf={c['confidence']:.2f})"
                )

        return best

    def _execute_signal(self, sig: dict) -> bool:
        """
        Выставить ордер по выбранному сигналу.
        Возвращает True, если ордер успешно выставлен.
        """
        currency = sig["currency"]
        horizon = sig["horizon"]
        signal_type = sig["signal_type"]
        signal_strength = sig["signal_strength"]
        confidence = sig["confidence"]
        entry_price = sig["entry_price"]
        sl_price = sig["sl_price"]
        tp_price = sig["tp_price"]
        sl_pct = sig["sl_pct"]
        tp_pct = sig["tp_pct"]
        current_atr = sig["current_atr"]
        volatility = sig["volatility"]
        regime = sig["regime"]
        pred = sig["pred"]
        current_time = sig["current_time"]

        logger.info(
            f"  {currency}/{horizon}: сигнал {signal_type} "
            f"(сила={signal_strength}, conf={confidence:.2f})"
        )

        leverage = LEVERAGE_BY_STRENGTH.get(signal_strength, 1)

        bal = check_balance()
        avail = bal.get("usdt_available", bal.get("available", 0)) if bal else 0
        order_size_usd = max(avail * POSITION_SIZE_PCT, MIN_ORDER_USD)
        logger.info(f"  Размер ордера: ${order_size_usd:.2f} ({POSITION_SIZE_PCT*100:.0f}% от ${avail:.2f})")

        bybit_result = bybit_open_position(
            currency=currency,
            direction=signal_type,
            sl_price=sl_price,
            tp_price=tp_price,
            order_size_usd=order_size_usd,
            leverage=leverage,
        )

        if bybit_result:
            actual_entry = bybit_result.get("entry_price", entry_price)
            actual_qty = bybit_result.get("qty", "?")
            order_id = bybit_result.get("order_id", "?")

            # Записываем в журнал сделок
            trade = open_trade(
                currency=currency,
                horizon=horizon,
                direction=signal_type,
                signal_strength=signal_strength,
                confidence=confidence,
                agreement_ratio=pred.get("agreement_ratio", 0),
                adx_value=pred.get("adx_value"),
                num_agreeing_models=pred.get(
                    "num_agreeing_models", 0
                ),
                entry_price=actual_entry,
                entry_time=current_time,
                sl_price=sl_price,
                tp_price=tp_price,
                sl_percent=sl_pct,
                tp_percent=tp_pct,
                market_regime=regime,
                atr_at_entry=current_atr,
                volatility_at_entry=volatility,
                is_paper=False,
            )

            # В уведомлении TP/SL пересчитываем от фактической цены входа:
            # для SHORT — TP < entry < SL, для LONG — SL < entry < TP
            entry = float(actual_entry)
            if signal_type == "SHORT":
                display_sl = entry * (1 + sl_pct)
                display_tp = entry * (1 - tp_pct)
            else:
                display_sl = entry * (1 - sl_pct)
                display_tp = entry * (1 + tp_pct)
            tg.notify_order_placed(
                currency=currency,
                horizon=horizon,
                direction=signal_type,
                signal_strength=signal_strength,
                confidence=confidence,
                entry_price=actual_entry,
                sl_price=display_sl,
                tp_price=display_tp,
                sl_percent=sl_pct,
                tp_percent=tp_pct,
                qty=actual_qty,
                order_size_usd=order_size_usd,
                order_id=order_id,
                adx_value=pred.get("adx_value"),
                regime=regime,
                leverage=leverage,
            )

            logger.info(
                f"  ✅ Ордер выставлен: {signal_type} {currency} "
                f"@ {actual_entry:.2f} qty={actual_qty} "
                f"SL={sl_pct*100:.1f}% TP={tp_pct*100:.1f}% "
                f"leverage={leverage}x"
            )
            return True

        else:
            logger.warning(
                f"  ❌ Не удалось выставить ордер {signal_type} "
                f"{currency}"
            )
            return False

    # ==========================================================
    # Проверка и закрытие позиций
    # ==========================================================

    def _check_open_positions(self, currencies: list[str]):
        """
        Проверить открытые позиции в БД.
        Для каждой:
          - Проверить состояние на бирже (закрыта ли по SL/TP)
          - Закрыть по TIMEOUT если превышен лимит
        """

        all_open = get_open_trades()
        if not all_open:
            logger.info("  Нет открытых позиций")
            return

        for trade in all_open:
            try:
                self._check_single_position(trade)
            except Exception as e:
                logger.error(
                    f"  Ошибка проверки позиции #{trade.id}: {e}",
                    exc_info=True,
                )

    def _check_single_position(self, trade: TradeRecord):
        """Проверить одну открытую позицию."""

        currency = trade.currency

        # Проверяем на бирже — возможно, SL/TP уже сработал
        exchange_pos = check_exchange_position(currency)

        if exchange_pos and exchange_pos["size"] == 0:
            # Позиция size=0 на бирже. Нужно убедиться, что это именно ТЕКУЩАЯ сделка закрылась.
            closed = get_recent_closed_pnl(currency, limit=3)

            trade_entry_ms = int(trade.entry_time.timestamp() * 1000) if trade.entry_time else 0
            closed_time_ms = closed.get("updatedTime", 0) if closed else 0

            if closed and closed_time_ms > trade_entry_ms and closed.get("avgExitPrice"):
                actual_exit_price = closed["avgExitPrice"]
            else:
                logger.warning(
                    f"  ⚠️ Позиция #{trade.id} {currency}: size=0, но нет свежего закрытия "
                    f"(closed_time={closed_time_ms}, entry_time={trade_entry_ms}). "
                    f"Пропускаем — позиция могла только открыться."
                )
                return
            current_time = timezone.now()
            exit_price = actual_exit_price

            entry = float(trade.entry_price)
            trailing_active = (
                (trade.direction == "LONG" and trade.sl_price > entry)
                or (trade.direction == "SHORT" and trade.sl_price < entry)
            )
            if trade.direction == "LONG":
                if actual_exit_price < entry:
                    exit_reason = "SL"
                elif actual_exit_price > entry:
                    exit_reason = "TRAILING" if trailing_active else "TP"
                else:
                    exit_reason = "SL"
            else:
                if actual_exit_price > entry:
                    exit_reason = "SL"
                elif actual_exit_price < entry:
                    exit_reason = "TRAILING" if trailing_active else "TP"
                else:
                    exit_reason = "SL"

            logger.info(
                f"  Позиция #{trade.id} {currency} закрыта на бирже: {exit_reason} "
                f"(выход {actual_exit_price:.2f}, вход {entry:.2f})"
            )

            entry_time = pd.Timestamp(trade.entry_time)
            if hasattr(entry_time, "tz") and entry_time.tz is not None:
                entry_time = entry_time.tz_localize(None)
            current_ts = pd.Timestamp(current_time)
            if hasattr(current_ts, "tz") and current_ts.tz is not None:
                current_ts = current_ts.tz_localize(None)
            hours_held = (current_ts - entry_time).total_seconds() / 3600
            bars_held = int(hours_held)

            funding_periods = int(hours_held / FUNDING_INTERVAL_HOURS)
            real_rate = get_funding_rate(currency)
            rate = real_rate if real_rate is not None else FUNDING_RATE
            funding_cost = funding_periods * rate
            if trade.direction == "SHORT":
                funding_cost = -funding_cost

            close_trade(
                trade=trade,
                exit_price=exit_price,
                exit_time=current_time,
                exit_reason=exit_reason,
                bars_held=bars_held,
                fees_paid=TAKER_FEE * 2,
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
            return

        # Позиция ещё открыта на бирже — trailing stop + TIMEOUT
        data_file = os.path.join(DATA_DIR, f"unified_data_{currency}.csv")
        if not os.path.exists(data_file):
            return

        df = pd.read_csv(data_file)
        if np.issubdtype(df["date"].dtype, np.number):
            df["date"] = pd.to_datetime(df["date"], unit="s")
        else:
            df["date"] = pd.to_datetime(df["date"])

        current_price = float(df["close_price"].iloc[-1])
        current_time = df["date"].iloc[-1]

        max_bars = MAX_HOLDING_PERIODS.get(trade.horizon, 15)
        entry_time = pd.Timestamp(trade.entry_time)
        if hasattr(entry_time, "tz") and entry_time.tz is not None:
            entry_time = entry_time.tz_localize(None)
        current_ts = pd.Timestamp(current_time)
        if hasattr(current_ts, "tz") and current_ts.tz is not None:
            current_ts = current_ts.tz_localize(None)
        hours_held = (current_ts - entry_time).total_seconds() / 3600
        bars_held = int(hours_held)

        # --- Trailing Stop: подтягиваем SL если цена прошла TP ---
        if trade.tp_percent and trade.tp_percent > 0:
            df_since_entry = df[df["date"] >= entry_time]
            if trade.direction == "LONG":
                extreme_price = float(df_since_entry["high_price"].max()) if len(df_since_entry) > 0 else current_price
                progress = (extreme_price - trade.entry_price) / trade.entry_price / trade.tp_percent
            else:
                extreme_price = float(df_since_entry["low_price"].min()) if len(df_since_entry) > 0 else current_price
                progress = (trade.entry_price - extreme_price) / trade.entry_price / trade.tp_percent

            if progress >= TRAILING_ACTIVATION:
                if progress >= 2.0:
                    lock = TRAILING_LOCK_200
                elif progress >= 1.5:
                    lock = TRAILING_LOCK_150
                else:
                    lock = TRAILING_LOCK_RATIO

                if trade.direction == "LONG":
                    new_sl = trade.entry_price + lock * (extreme_price - trade.entry_price)
                    should_update = new_sl > trade.sl_price
                else:
                    new_sl = trade.entry_price - lock * (trade.entry_price - extreme_price)
                    should_update = new_sl < trade.sl_price

                if should_update:
                    ok = update_trading_stop(currency, sl_price=new_sl, tp_price=None)
                    if ok:
                        old_sl = trade.sl_price
                        trade.sl_price = new_sl
                        trade.save(update_fields=["sl_price", "updated_at"])
                        logger.info(
                            f"  TRAILING: #{trade.id} {currency} {trade.direction} "
                            f"SL {old_sl:.4f} → {new_sl:.4f} "
                            f"(lock={lock:.0%}, progress={progress:.1%})"
                        )
                        tg.notify_trailing_update(
                            currency=currency,
                            direction=trade.direction,
                            old_sl=old_sl,
                            new_sl=new_sl,
                            lock=lock,
                            progress=progress,
                        )

        if bars_held >= max_bars:
            logger.info(
                f"  TIMEOUT: позиция #{trade.id} {currency} "
                f"удерживается {bars_held} свечей (макс {max_bars})"
            )

            close_result = close_existing_position(currency)
            exit_price = current_price

            funding_periods = int(hours_held / FUNDING_INTERVAL_HOURS)
            real_rate = get_funding_rate(currency)
            rate = real_rate if real_rate is not None else FUNDING_RATE
            funding_cost = funding_periods * rate
            if trade.direction == "SHORT":
                funding_cost = -funding_cost

            close_trade(
                trade=trade,
                exit_price=exit_price,
                exit_time=current_time,
                exit_reason="TIMEOUT",
                bars_held=bars_held,
                fees_paid=TAKER_FEE * 2,
                funding_paid=funding_cost,
            )

            tg.notify_trade_closed(
                currency=trade.currency,
                direction=trade.direction,
                horizon=trade.horizon,
                pnl_percent=trade.pnl_percent,
                exit_reason="TIMEOUT",
                bars_held=bars_held,
                entry_price=trade.entry_price,
                exit_price=exit_price,
            )
        else:
            unrealised = ""
            if exchange_pos and exchange_pos.get("unrealised_pnl") is not None:
                unrealised = f" (PnL: {exchange_pos['unrealised_pnl']:.4f})"
            logger.info(
                f"  Позиция #{trade.id} {currency} {trade.direction} "
                f"открыта {bars_held}ч/{max_bars}ч{unrealised}"
            )

    # ==========================================================
    # Мониторинг здоровья и алерты
    # ==========================================================

    def _process_alerts(self, alerts: list[dict]):
        """Обработать алерты от performance monitor."""
        stop_details = {}

        for alert in alerts:
            if alert["alert_level"] in ("warning", "critical", "stopped"):
                tg.notify_health_alert(
                    currency=alert["currency"],
                    horizon=alert["horizon"],
                    degradation_score=alert["degradation_score"],
                    alert_level=alert["alert_level"],
                    reason=alert.get("retrain_reason"),
                    retrain_recommended=alert.get(
                        "retrain_recommended", False
                    ),
                )

            # Собираем модели с критической деградацией
            if alert.get("stop_trading"):
                key = f"{alert['currency']}/{alert['horizon']}"
                stop_details[key] = {"score": alert["degradation_score"]}

        # Если есть модели, требующие остановки — ставим на паузу
        if stop_details and not self._trading_paused:
            self._trading_paused = True
            tg.notify_trading_paused(
                reason="Критическая деградация модели",
                degradation_details=stop_details,
            )
            logger.warning(
                "[MONITOR] Торговля приостановлена — "
                "критическая деградация моделей"
            )

    # ==========================================================
    # Управление версиями моделей и паузой торговли
    # ==========================================================

    def _detect_currencies(self) -> list[str]:
        """Определить доступные валюты по файлам данных."""
        if not os.path.exists(DATA_DIR):
            return []
        return [
            f.replace("unified_data_", "").replace(".csv", "")
            for f in os.listdir(DATA_DIR)
            if f.startswith("unified_data_") and f.endswith(".csv")
        ]

    def _get_model_version_hash(self, currencies: list[str]) -> str:
        """Вычислить общий хэш всех файлов моделей."""
        all_versions = []
        for currency in currencies:
            for horizon in ["24h"]:
                version = _compute_model_version(currency, horizon)
                all_versions.append(version)
        return hashlib.md5(
            "".join(sorted(all_versions)).encode()
        ).hexdigest()[:16]

    def _startup_health_check(self, currencies: list[str]):
        """
        При запуске: определить, можно ли торговать.

        Логика:
          - Вычислить версию моделей
          - Проверить, есть ли в БД активные stop_trading флаги
          - Если есть И модели те же → пауза (ждём обновления)
          - Если есть И модели обновились → сброс флагов, торговля
          - Если нет стопов → торговля разрешена
        """
        self._model_version = self._get_model_version_hash(currencies)
        logger.info(f"[STARTUP] Версия моделей: {self._model_version}")

        stopped = ModelHealth.objects.filter(stop_trading=True)
        if not stopped.exists():
            logger.info("[STARTUP] Нет активных стопов — торговля разрешена")
            self._trading_paused = False
            return

        # Есть стопы — сравниваем версию моделей с последней сделкой
        last_trade = TradeRecord.objects.order_by("-entry_time").first()
        last_version = last_trade.model_version if last_trade else ""

        if last_version and self._model_version != last_version:
            # Модели обновлены! Сбрасываем стопы
            stopped.update(
                stop_trading=False,
                reduce_position=False,
                alert_level="ok",
            )
            self._trading_paused = False

            balance = check_balance()
            balance_str = f"${balance['available']:.2f}" if balance else "N/A"
            tg.notify_trading_resumed(
                model_version=self._model_version,
                balance=balance_str,
            )
            logger.info(
                f"[STARTUP] Новые модели обнаружены "
                f"({last_version} → {self._model_version}). "
                f"Торговля возобновлена."
            )
        else:
            # Те же модели — торговля запрещена
            self._trading_paused = True
            details = {
                f"{s.currency}/{s.horizon}": {"score": s.degradation_score}
                for s in stopped
            }
            tg.notify_trading_paused(
                reason="Модели не обновлены после критической деградации",
                degradation_details=details,
            )
            logger.warning(
                "[STARTUP] Торговля приостановлена — "
                "модели не обновлены после деградации"
            )

    def _check_model_update(self, currencies: list[str]) -> bool:
        """
        Проверить, обновились ли файлы моделей (без рестарта сервера).
        Если да — сбросить стопы и возобновить торговлю.
        Возвращает True, если торговля возобновлена.
        """
        new_version = self._get_model_version_hash(currencies)
        if new_version == self._model_version:
            return False

        old_version = self._model_version
        self._model_version = new_version

        # Сбрасываем стопы
        ModelHealth.objects.filter(stop_trading=True).update(
            stop_trading=False,
            reduce_position=False,
            alert_level="ok",
        )
        self._trading_paused = False

        balance = check_balance()
        balance_str = f"${balance['available']:.2f}" if balance else "N/A"
        tg.notify_trading_resumed(
            model_version=new_version,
            balance=balance_str,
        )
        logger.info(
            f"[MONITOR] Модели обновлены "
            f"({old_version} → {new_version}). "
            f"Торговля возобновлена."
        )
        return True

    # ==========================================================
    # Статус-отчёт каждые 6ч (без дублирования при старте)
    # ==========================================================

    def _check_status_report(self):
        """Раз в 6ч отправить полный статус-отчёт в Telegram (при старте уже отправлено «LIVE MONITOR запущен»)."""
        if self._last_status_report is None or self._run_start is None:
            return
        now = timezone.now()
        sec_since = (now - self._last_status_report).total_seconds()
        if sec_since < STATUS_REPORT_INTERVAL_HOURS * 3600:
            return
        try:
            from crypto_analysis.management.commands.make_predictions import (
                _get_balance_info,
                _get_model_health,
            )
            from crypto_analysis.trading.telegram_notifier import notify_heartbeat

            bal = _get_balance_info()
            open_trades = get_open_trades()
            health = _get_model_health()
            uptime_hours = (time.time() - self._run_start) / 3600

            notify_heartbeat(
                balance_usdt=bal.get("usdt_wallet", bal.get("total", 0)),
                balance_available=bal.get("usdt_available", bal.get("available", 0)),
                open_positions=len(open_trades),
                cycle_count=self._cycle_count,
                uptime_hours=uptime_hours,
                model_health=health,
            )
            self._last_status_report = now
            logger.info("[STATUS] Отправлен 6-часовой отчёт в Telegram")
        except Exception as e:
            logger.warning("Ошибка отправки 6-часового отчёта: %s", e)

    # ==========================================================
    # Heartbeat
    # ==========================================================

    def _check_heartbeat(self):
        """
        Если за 24ч от последнего ордера не было ни одного нового ордера,
        отправить отчёт, что система жива.
        """
        now = timezone.now()

        # Находим последний ордер
        last_trade = (
            TradeRecord.objects.order_by("-entry_time").first()
        )

        if last_trade:
            time_since_last = (now - last_trade.created_at).total_seconds()
            hours_since = time_since_last / 3600
        else:
            hours_since = 999  # Ни одного ордера никогда

        # Проверяем, нужно ли слать heartbeat
        should_send = False
        if hours_since >= HEARTBEAT_INTERVAL_HOURS:
            if (
                self._last_heartbeat is None
                or (now - self._last_heartbeat).total_seconds()
                >= HEARTBEAT_INTERVAL_HOURS * 3600
            ):
                should_send = True

        if should_send:
            balance = check_balance()
            bal_total = balance.get("usdt_wallet", balance.get("total", 0)) if balance else 0
            bal_avail = balance.get("usdt_available", balance.get("available", 0)) if balance else 0
            open_count = len(get_open_trades())
            uptime_hours = (time.time() - self._run_start) / 3600

            tg.notify_heartbeat(
                balance_usdt=bal_total,
                balance_available=bal_avail,
                open_positions=open_count,
                cycle_count=self._cycle_count,
                uptime_hours=uptime_hours,
            )
            self._last_heartbeat = now
            logger.info("[HEARTBEAT] Отправлен отчёт о работоспособности")
