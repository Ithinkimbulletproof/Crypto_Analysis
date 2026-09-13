import contextlib
import hashlib
import json
import logging
import os
import signal
import threading
import time
from datetime import UTC
from pathlib import Path

import pandas as pd
from django.conf import settings as django_settings
from django.core.management import call_command
from django.core.management.base import BaseCommand
from django.db import close_old_connections
from django.db.utils import InterfaceError, OperationalError
from django.utils import timezone

from crypto_analysis.ml_models.auto_retrain import AutoRetrainer
from crypto_analysis.ml_models.predictions import (
    load_model_and_transformer,
    make_predictions,
)
from crypto_analysis.models import ModelHealth, TradeRecord
from crypto_analysis.trading import telegram_notifier as tg
from crypto_analysis.trading.adaptive_controller import AdaptiveController
from crypto_analysis.trading.adaptive_sl_tp import (
    compute_adaptive_sl_tp,
)
from crypto_analysis.trading.attempt_log import build_attempt_row
from crypto_analysis.trading.bybit_executor import (
    check_balance,
    check_exchange_position,
    close_existing_position,
    get_funding_rate,
    get_recent_closed_pnl,
    update_trading_stop,
)
from crypto_analysis.trading.bybit_executor import (
    open_position as bybit_open_position,
)
from crypto_analysis.trading.coin_filters import (
    build_backtest_filters,
    check_coin_signal_filter,
)
from crypto_analysis.trading.confidence_calibrator import ConfidenceCalibrator
from crypto_analysis.trading.grid_trading import (
    get_grid_positions,
    run_grid_cycle,
)
from crypto_analysis.trading.live_cycle import (
    apply_portfolio_caps,
    available_usdt,
    funding_cost,
    holding_duration,
    infer_exit_reason,
    lean_direction,
    list_unified_currencies,
    mark_dropped_attempts,
    min_strength_for,
    normalize_adx,
    signal_conf_floor,
    wallet_usdt,
)
from crypto_analysis.trading.performance_monitor import (
    check_all_models,
)
from crypto_analysis.trading.regime_detector import (
    detect_regime_change,
)
from crypto_analysis.trading.signal_quality_gate import SignalQualityGate
from crypto_analysis.trading.strategy_config import (
    ADX_WINDOW,
    ATR_WINDOW,
    ATTEMPTS_CSV_PATH,
    DATA_DIR,
    DEFAULT_LOOKBACK,
    DEFAULT_MAX_HOLDING,
    EXCHANGE_KEEP_TP_WITH_TRAILING,
    FUNDING_RATE_DEFAULT,
    GRID_ENABLED_LIVE,
    GRID_NEW_ORDERS_CAP_PCT,
    LEVERAGE_BY_STRENGTH,
    LIVE_HEARTBEAT_INTERVAL_HOURS,
    LIVE_HORIZON,
    MAX_CONFIDENCE_FLOOR,  # noqa: F401  — реэкспорт: зажим порога уверенности
    MAX_DATA_STALE_MINUTES,
    MAX_HOLDING_PERIODS,
    MAX_SIDE_EXPOSURE_SHARE,
    MIN_CONFIDENCE_LONG_24H,
    MIN_CONFIDENCE_SHORT_24H,
    MIN_ORDER_USD,
    POSITION_SIZE_PCT,
    REGIME_CONF_MULT,
    SIGNAL_CAPITAL_RESERVE_PCT,
    SIGNAL_ENABLED_LIVE,
    STATUS_REPORT_INTERVAL_HOURS,
    STRENGTH_RANK,
    TAKER_FEE,
    TRAILING_ACTIVATION,
    TRAILING_LOCK_150,
    TRAILING_LOCK_200,
    TRAILING_LOCK_RATIO,
)
from crypto_analysis.trading.strategy_utils import (
    compute_adx_last,
    compute_atr_series,
    normalize_unified_dates,
    trailing_sl,
)
from crypto_analysis.trading.trade_journal import (
    _compute_model_version,
    close_trade,
    get_open_trades,
    open_trade,
)

logger = logging.getLogger(__name__)

_REGISTRY_DIR = os.path.join(os.environ.get("APPDATA", os.path.expanduser("~")), "Crypto_Analysis")
REGISTRY_CWD_FILE = os.path.join(_REGISTRY_DIR, "monitor_cwd.txt")

# Имя файла-флага остановки. Сам путь считается в handle() относительно cwd
# монитора и живёт в self._stop_file: рабочая директория известна только там.
STOP_FILE_NAME = "live_monitor.stop"

DEFAULT_INTERVAL = 15 * 60
INTERVAL_WITH_POSITION_SEC = 15 * 60

MIN_CONFIDENCE_FOR_LONG_24H_FLOOR = MIN_CONFIDENCE_LONG_24H
MIN_CONFIDENCE_FOR_SHORT_24H_FLOOR = MIN_CONFIDENCE_SHORT_24H


SIGNAL_GATE_ENABLED = True
ADAPTIVE_RUNTIME_ENABLED = True
ADAPTIVE_CONFIG_FILE = Path(DATA_DIR) / "live_adaptive_config.json"

ADAPTIVE_MAX_CONF_STEP = 0.03
ADAPTIVE_DISABLE_STREAK = 2
ADAPTIVE_ENABLE_STREAK = 2
ADAPTIVE_COOLDOWN_STARTS = 2

# Heartbeat живого монитора — 24 часа (у make_predictions свой, 6ч: это
# разные режимы запуска, а не рассинхрон).
HEARTBEAT_INTERVAL_HOURS = LIVE_HEARTBEAT_INTERVAL_HOURS
DB_RETRY_ATTEMPTS = 3
DB_RETRY_DELAY_SEC = 2


def _attempt_key(item: dict) -> str:
    """Ключ «монета::горизонт»: связывает кандидата с его строкой журнала попыток."""
    return f"{item.get('currency')}::{item.get('horizon')}"


def _candidate_sort_key(candidate: dict) -> tuple:
    """
    Ранжирование кандидатов: сила сигнала -> confidence -> ADX -> ликвидность (BTC).

    ADX может прийти как NaN (``nan or 0`` даёт nan, а не 0) — приводим к 0.0,
    иначе порядок сортировки становится неопределённым.
    """
    adx_val = normalize_adx(candidate.get("adx_value")) or 0.0
    return (
        STRENGTH_RANK.get(candidate.get("signal_strength", "weak"), 0),
        float(candidate.get("confidence", 0) or 0),
        adx_val,
        1 if candidate.get("currency") == "BTC_USDT" else 0,
    )


def _is_data_fresh_enough(window: pd.DataFrame, currency: str) -> bool:
    """
    Data-quality gate (Phase 1.0) для live-сигналов.

    Проверяет, что последний бар во входном window не старее
    MAX_DATA_STALE_MINUTES минут относительно текущего UTC. При
    stale-данных отказываемся генерировать сигнал: лучше пропустить
    свечу, чем выдать сигнал на устаревшем feature-vector.

    Также пишет событие stale_data в DataQualityEvent для аудита.
    """
    if window is None or window.empty or "date" not in window.columns:
        return False

    try:
        last_ts = pd.to_datetime(window["date"].iloc[-1], utc=True)
        from datetime import datetime

        now_utc = pd.Timestamp(datetime.now(UTC))
        stale_min = (now_utc - last_ts).total_seconds() / 60.0
    except Exception as e:
        # Fail-closed: не смогли доказать свежесть — сигнал не генерируем.
        logger.error(
            "Stale-gate: не удалось разобрать таймстамп %s: %s", currency, e, exc_info=True
        )
        return False

    if stale_min <= MAX_DATA_STALE_MINUTES:
        return True

    logger.warning(
        "⚠️ Stale data gate: %s latest bar=%s (stale=%.1f min > %d min), сигнал НЕ генерируется",
        currency,
        last_ts,
        stale_min,
        MAX_DATA_STALE_MINUTES,
    )

    try:
        from crypto_analysis.models import DataQualityEvent

        DataQualityEvent.objects.create(
            event_type="stale_data",
            severity="warning" if stale_min < MAX_DATA_STALE_MINUTES * 4 else "critical",
            symbol=currency,
            source_table="MarketData",
            timestamp=last_ts.to_pydatetime(),
            details={
                "stale_minutes": round(stale_min, 1),
                "max_stale_min": MAX_DATA_STALE_MINUTES,
                "context": "live_monitor._evaluate_signal",
            },
            blocks_training=False,
        )
    except Exception:
        logger.debug("Failed to persist DataQualityEvent for stale_data", exc_info=True)

    return False


class Command(BaseCommand):
    help = "Живой мониторинг: сигналы, реальная торговля через Bybit, Telegram-отчёты"

    # Проскальзывание в live НЕ моделируется: цена входа берётся из фактического
    # fill-а биржи, комиссии считаются как TAKER_FEE * 2. Бэктест, наоборот,
    # закладывает DEFAULT_SLIPPAGE в каждую цену входа и выхода — поэтому PnL
    # журнала и PnL бэктеста сравнимы только с поправкой на это.

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._running = True
        self._trading_paused = False  # Пауза торговли при деградации
        self._model_version = ""  # Хэш текущих моделей
        self._last_heartbeat = None
        self._last_status_report = (
            None  # первый отчёт через 6ч (при старте — только «LIVE MONITOR запущен»)
        )
        self._run_start = None
        self._known_regimes = {}  # {currency: regime}
        self._cycle_count = 0
        self._signal_gate: SignalQualityGate | None = None
        self._confidence_calibrator: ConfidenceCalibrator | None = None
        self._active_signal_pairs: set[str] = set(django_settings.SIGNAL_PAIRS_UNDERSCORE)
        self._min_conf_long_24h: float = MIN_CONFIDENCE_FOR_LONG_24H_FLOOR
        self._min_conf_short_24h: float = MIN_CONFIDENCE_FOR_SHORT_24H_FLOOR
        self._regime_conf_mult: dict[str, dict[str, float]] = dict(REGIME_CONF_MULT)
        self._auto_retrainer: AutoRetrainer | None = None
        self._stop_file = os.path.join(DATA_DIR, STOP_FILE_NAME)

    def add_arguments(self, parser):
        parser.add_argument(
            "--interval",
            type=int,
            default=DEFAULT_INTERVAL,
            help=(
                "Интервал между циклами в секундах, когда нет открытых позиций "
                f"(по умолчанию {DEFAULT_INTERVAL}). При открытой позиции — "
                f"{INTERVAL_WITH_POSITION_SEC // 60} мин."
            ),
        )
        parser.add_argument(
            "--once",
            action="store_true",
            default=False,
            help="Выполнить один цикл и выйти",
        )
        parser.add_argument(
            "--no-prepare",
            action="store_true",
            default=False,
            help="Не обновлять данные (prepare_data) перед каждым циклом",
        )
        parser.add_argument(
            "--auto-retrain",
            action="store_true",
            default=False,
            help="Enable automatic model retraining in background thread",
        )
        parser.add_argument(
            "--retrain-interval",
            type=float,
            default=24.0,
            help="Auto-retrain check interval in hours (default: 24)",
        )
        parser.add_argument(
            "--max-model-age",
            type=float,
            default=72.0,
            help="Force retrain if model older than N hours (default: 72)",
        )

    def handle(self, *args, **options):
        interval = options["interval"]
        run_once = options["once"]
        no_prepare = options["no_prepare"]

        cwd = os.getcwd()
        self._stop_file = os.path.join(cwd, DATA_DIR, STOP_FILE_NAME)
        try:
            os.makedirs(_REGISTRY_DIR, exist_ok=True)
            with open(REGISTRY_CWD_FILE, "w", encoding="utf-8") as f:
                f.write(cwd)
        except OSError as e:
            logger.warning("Не удалось записать registry для stop_live_monitor: %s", e)

        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)

        logger.info(f"{'=' * 60}")
        logger.info("  LIVE MONITOR запущен (TRADING)")
        logger.info(f"  Интервал: {interval}с ({interval / 3600:.1f}ч) | Once: {run_once}")
        logger.info(
            f"  Размер ордера: {POSITION_SIZE_PCT * 100:.0f}% баланса (мин ${MIN_ORDER_USD})"
        )
        logger.info(
            "  Deep controls: side_cap=%.0f%% | keep_tp_with_trailing=%s",
            MAX_SIDE_EXPOSURE_SHARE * 100,
            "ON" if EXCHANGE_KEEP_TP_WITH_TRAILING else "OFF (custom trailing only)",
        )
        logger.info(f"{'=' * 60}")

        try:
            logger.info("  [STARTUP] Проверка grid_positions.json...")
            gr_pos = get_grid_positions()
            logger.info("  [STARTUP] grid_positions.json: %d пар", len(gr_pos))
            if gr_pos:
                grid_summary_lines = []
                for pair, info in gr_pos.items():
                    lvls = info.get("levels", [])
                    active_lvls = sum(
                        1
                        for lvl in lvls
                        if lvl.get("status") in ("buy_pending", "sell_pending", "bought")
                    )
                    inv = float(info.get("inventory_qty", 0))
                    size = info.get("order_size_usd", "?")
                    grid_summary_lines.append(
                        f"  {pair}: {active_lvls} уровней, инв={inv:.6f}, ордер=${size}"
                    )
                summary = "\n".join(grid_summary_lines)
                logger.info("  [STARTUP] Грид восстановлен:\n%s", summary)
                try:
                    logger.info(
                        "  [STARTUP] Пытаемся отправить TG-уведомление о восстановлении грида..."
                    )
                    ok = tg.send_message(
                        "🔁 <b>Грид восстановлен после перезапуска</b>\n\n"
                        + summary.replace("  ", "")
                        + "\n\n"
                    )
                    logger.info("  [STARTUP] Результат отправки TG о гриде: %s", ok)
                except Exception as tg_err:
                    logger.error("  Ошибка отправки TG о восстановлении грида: %s", tg_err)
            else:
                logger.info("  [STARTUP] Нет сохранённого грида — начнём с нуля")
        except Exception as e:
            logger.error("  Ошибка проверки состояния грида при старте: %s", e, exc_info=True)

        startup_currencies = self._detect_currencies()
        if startup_currencies:
            self._startup_health_check(startup_currencies)

        previous_cfg, runtime_cfg = self._load_and_apply_adaptive_runtime_config()
        if SIGNAL_GATE_ENABLED:
            self._signal_gate = SignalQualityGate.build_from_csv(
                base_conf_floor=min(self._min_conf_long_24h, self._min_conf_short_24h),
                lookback_per_pair=140,
                recency_halflife_days=21.0,
            )
        self._confidence_calibrator = ConfidenceCalibrator.build_from_csv()
        if ADAPTIVE_RUNTIME_ENABLED:
            self._notify_adaptive_config_change(previous_cfg, runtime_cfg)

        balance = check_balance()
        bal_total = wallet_usdt(balance)
        bal_avail = available_usdt(balance)
        open_count = len(self._safe_get_open_trades())
        tg.notify_startup(
            balance_usdt=bal_total,
            balance_available=bal_avail,
            open_positions=open_count,
            signal_pairs=sorted(self._active_signal_pairs),
            all_pairs=list(django_settings.CRYPTOPAIRS),
        )
        self._last_status_report = timezone.now()
        self._run_start = time.time()

        if options.get("auto_retrain"):
            self._auto_retrainer = AutoRetrainer(
                retrain_interval_hours=options.get("retrain_interval", 24.0),
                max_model_age_hours=options.get("max_model_age", 72.0),
                enabled=True,
            )
            self._auto_retrainer.start_background()
            logger.info(
                "[STARTUP] Auto-retrain enabled (interval=%.0fh, max_age=%.0fh)",
                options.get("retrain_interval", 24.0),
                options.get("max_model_age", 72.0),
            )

        while self._running:
            try:
                cycle_start = time.time()
                self._cycle_count += 1
                logger.info(
                    f"\n--- Цикл #{self._cycle_count} | "
                    f"{timezone.now().strftime('%Y-%m-%d %H:%M')} ---"
                )

                if self._stop_requested():
                    break

                self._run_cycle(no_prepare=no_prepare)

                elapsed = time.time() - cycle_start
                logger.info(f"--- Цикл #{self._cycle_count} завершён за {elapsed:.0f}с ---")

                self._check_status_report()

                if run_once:
                    logger.info("Режим --once: выход")
                    break

                open_trades = self._safe_get_open_trades()
                effective_interval = INTERVAL_WITH_POSITION_SEC if open_trades else interval
                sleep_time = max(0, effective_interval - elapsed)
                if sleep_time > 0:
                    label = f"{sleep_time // 60:.0f} мин"
                    logger.info(f"Следующий цикл через {sleep_time:.0f}с ({label})...")
                    slept = 0
                    while slept < sleep_time and self._running:
                        chunk = min(2, sleep_time - slept)
                        time.sleep(chunk)
                        slept += chunk
                        if self._stop_requested():
                            break

            except KeyboardInterrupt:
                logger.info("Получен сигнал остановки")
                break
            except Exception as e:
                logger.error(f"Ошибка в цикле: {e}", exc_info=True)
                tg.send_message(f"⚠️ <b>Ошибка в цикле</b>\n\n<code>{str(e)[:500]}</code>")
                time.sleep(min(interval, 60))

        try:
            balance = check_balance()
            bal_total = wallet_usdt(balance)
            bal_avail = available_usdt(balance)

            logger.info(f"  Баланс: ${bal_total:.2f} (доступно ${bal_avail:.2f})")
            tg.send_message(
                f"🛑 <b>LIVE MONITOR остановлен</b>\n\n"
                f"💰 Баланс: ${bal_total:.2f}\n"
                f"   Доступно: ${bal_avail:.2f}\n\n"
            )
        except Exception as e:
            logger.error(f"Ошибка отчёта при остановке: {e}", exc_info=True)
            tg.send_message("🛑 <b>LIVE MONITOR остановлен</b>\n⚠️ Ошибка получения баланса")

    def _stop_requested(self) -> bool:
        """
        Проверить файл-флаг остановки (его создаёт команда ``stop_live_monitor``).

        Файл удаляется сразу, чтобы следующий запуск монитора не остановился
        на нём же. При обнаружении переводит цикл в состояние остановки.
        """
        if not os.path.exists(self._stop_file):
            return False
        with contextlib.suppress(OSError):
            os.remove(self._stop_file)
        logger.info("  Обнаружен файл остановки — завершаем работу...")
        self._running = False
        return True

    def _signal_handler(self, signum, frame):
        logger.info(f"Получен сигнал {signum}, останавливаемся...")
        self._running = False
        if self._auto_retrainer:
            self._auto_retrainer.stop()

    def _load_and_apply_adaptive_runtime_config(self) -> tuple[dict, dict]:
        base_pairs = set(django_settings.SIGNAL_PAIRS_UNDERSCORE)
        previous_cfg: dict = {}
        if ADAPTIVE_CONFIG_FILE.exists():
            try:
                previous_cfg = json.loads(ADAPTIVE_CONFIG_FILE.read_text(encoding="utf-8"))
            except Exception as e:
                logger.warning("  [ADAPTIVE] Не удалось прочитать прошлый конфиг: %s", e)
                previous_cfg = {}

        runtime_cfg = self._build_adaptive_runtime_config(base_pairs, previous_cfg)
        self._active_signal_pairs = set(runtime_cfg.get("active_pairs", sorted(base_pairs)))
        self._min_conf_long_24h = float(
            runtime_cfg.get("min_conf_long_24h", MIN_CONFIDENCE_FOR_LONG_24H_FLOOR)
        )
        self._min_conf_short_24h = float(
            runtime_cfg.get("min_conf_short_24h", MIN_CONFIDENCE_FOR_SHORT_24H_FLOOR)
        )
        self._regime_conf_mult = runtime_cfg.get("regime_conf_mult", self._regime_conf_mult)

        try:
            ADAPTIVE_CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
            ADAPTIVE_CONFIG_FILE.write_text(
                json.dumps(runtime_cfg, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception as e:
            logger.warning("  [ADAPTIVE] Не удалось сохранить конфиг: %s", e)

        logger.info(
            "  [ADAPTIVE] Активных сигнал-пар: %d | min_conf LONG=%.2f SHORT=%.2f",
            len(self._active_signal_pairs),
            self._min_conf_long_24h,
            self._min_conf_short_24h,
        )
        if runtime_cfg.get("disabled_pairs"):
            logger.info(
                "  [ADAPTIVE] Отключены пары: %s",
                ", ".join(runtime_cfg["disabled_pairs"]),
            )
        return previous_cfg, runtime_cfg

    def _clamp_conf_step(self, previous: float | None, target: float) -> float:
        if previous is None:
            return float(target)
        lo = float(previous) - ADAPTIVE_MAX_CONF_STEP
        hi = float(previous) + ADAPTIVE_MAX_CONF_STEP
        return float(min(max(float(target), lo), hi))

    def _build_adaptive_runtime_config(
        self, base_pairs: set[str], previous_cfg: dict | None = None
    ) -> dict:
        if not ADAPTIVE_RUNTIME_ENABLED:
            return {
                "enabled": False,
                "generated_at": timezone.now().isoformat(),
                "source": "prediction_attempts.csv",
                "rows_used": 0,
                "active_pairs": sorted(base_pairs),
                "disabled_pairs": [],
                "min_conf_long_24h": float(MIN_CONFIDENCE_FOR_LONG_24H_FLOOR),
                "min_conf_short_24h": float(MIN_CONFIDENCE_FOR_SHORT_24H_FLOOR),
                "regime_conf_mult": self._regime_conf_mult,
                "pair_states": {},
                "reason": "adaptive_disabled",
            }

        return AdaptiveController.build_from_csv(
            base_pairs=base_pairs,
            previous_cfg=previous_cfg,
            attempts_csv=ATTEMPTS_CSV_PATH,
            base_conf=float(MIN_CONFIDENCE_FOR_LONG_24H_FLOOR),
            max_conf=0.75,
            max_conf_step=ADAPTIVE_MAX_CONF_STEP,
            disable_streak_need=ADAPTIVE_DISABLE_STREAK,
            enable_streak_need=ADAPTIVE_ENABLE_STREAK,
            reenable_cooldown_starts=ADAPTIVE_COOLDOWN_STARTS,
            default_regime_conf_mult=self._regime_conf_mult,
        )

    def _notify_adaptive_config_change(self, previous_cfg: dict, runtime_cfg: dict) -> None:
        keys = (
            "active_pairs",
            "disabled_pairs",
            "min_conf_long_24h",
            "min_conf_short_24h",
            "regime_conf_mult",
        )
        prev_cmp = {k: previous_cfg.get(k) for k in keys} if previous_cfg else {}
        curr_cmp = {k: runtime_cfg.get(k) for k in keys}
        if prev_cmp == curr_cmp:
            logger.info("  [ADAPTIVE] Изменений в конфиге нет")
            return

        disabled = runtime_cfg.get("disabled_pairs", [])
        disabled_text = ", ".join(disabled) if disabled else "нет"
        active_count = len(runtime_cfg.get("active_pairs", []))
        msg = (
            "🧠 <b>Adaptive-конфиг обновлён при старте</b>\n\n"
            f"📡 Активных пар: {active_count}\n"
            f"🚫 Отключены: {disabled_text}\n"
            f"🎯 MIN_CONF LONG: {float(runtime_cfg.get('min_conf_long_24h', MIN_CONFIDENCE_FOR_LONG_24H_FLOOR)):.2f}\n"
            f"🎯 MIN_CONF SHORT: {float(runtime_cfg.get('min_conf_short_24h', MIN_CONFIDENCE_FOR_SHORT_24H_FLOOR)):.2f}\n"
            f"📊 Строк истории: {int(runtime_cfg.get('rows_used', 0))}"
        )
        tg.send_message(msg)

    def _run_cycle(self, no_prepare: bool):
        """Один цикл мониторинга."""
        close_old_connections()
        if self._stop_requested():
            return

        if not no_prepare:
            logger.info("[1/6] Обновление данных (prepare_data)...")
            try:
                call_command("prepare_data")
            except Exception as e:
                logger.warning(f"prepare_data ошибка: {e}. Используем имеющиеся данные.")
        else:
            logger.info("[1/6] Пропуск prepare_data (--no-prepare)")

        if self._stop_requested():
            return

        # sort=False: порядок os.listdir определяет очередь обработки монет
        # и, при равных ключах сортировки, выбор кандидата — менять нельзя.
        currencies = list_unified_currencies(DATA_DIR, sort=False)
        if not currencies:
            logger.error(f"Нет файлов данных в {DATA_DIR}")
            return

        allowed_all = set(django_settings.CRYPTOPAIRS_UNDERSCORE) | set(
            django_settings.SIGNAL_PAIRS_UNDERSCORE
        )
        currencies = [c for c in currencies if c in allowed_all]
        self._coin_filters = build_backtest_filters(currencies)
        logger.info(f"[2/6] Валюты: {', '.join(currencies)}")

        logger.info("[3/6] Проверка открытых позиций...")
        self._check_open_positions(currencies)

        if self._trading_paused:
            logger.info("[4/6] ⏸ Торговля на паузе — проверка обновления моделей...")
            self._check_model_update(currencies)
            if self._trading_paused:
                logger.info("[4/6] Модели не обновлены — новые ордера не выставляются")

        logger.info("[4/6] Получение сигналов...")
        regime_changes = {}
        signal_candidates = []
        prediction_attempts = []

        all_open = self._safe_get_open_trades()
        open_currencies = {t.currency for t in all_open}
        if open_currencies:
            logger.info(
                f"  Открытые позиции ({len(all_open)}): "
                f"{', '.join(f'#{t.id} {t.currency}' for t in all_open)}"
            )

        for currency in currencies:
            try:
                df = normalize_unified_dates(
                    pd.read_csv(os.path.join(DATA_DIR, f"unified_data_{currency}.csv"))
                )

                if len(df) < DEFAULT_LOOKBACK:
                    logger.warning(f"Недостаточно данных для {currency}: {len(df)}")
                    continue

                regime_result = detect_regime_change(
                    df, previous_regime=self._known_regimes.get(currency)
                )
                current_regime = regime_result["current_regime"]
                regime_changes[currency] = regime_result["regime_changed"]

                if regime_result["regime_changed"]:
                    old_regime = self._known_regimes.get(currency)
                    logger.info(f"  Смена режима {currency}: {old_regime} → {current_regime}")

                self._known_regimes[currency] = current_regime

                if (
                    SIGNAL_ENABLED_LIVE
                    and not self._trading_paused
                    and currency not in open_currencies
                ):
                    window = df.tail(DEFAULT_LOOKBACK).copy()
                    candidate, attempt_row = self._evaluate_signal(
                        currency=currency,
                        window=window,
                        df_full=df,
                        regime=current_regime,
                    )
                    if (
                        currency in django_settings.SIGNAL_PAIRS_UNDERSCORE
                        and attempt_row is not None
                    ):
                        prediction_attempts.append(attempt_row)
                    if candidate is not None:
                        signal_candidates.append(candidate)

            except Exception as e:
                logger.error(f"Ошибка обработки {currency}: {e}", exc_info=True)

        if signal_candidates and not self._trading_paused:
            signal_candidates.sort(key=_candidate_sort_key, reverse=True)
            signal_candidates, dropped_reasons = self._apply_portfolio_caps(
                signal_candidates,
                all_open,
            )
            mark_dropped_attempts(prediction_attempts, dropped_reasons, key_fn=_attempt_key)

            bal_info = check_balance()
            avail = available_usdt(bal_info)
            if avail < MIN_ORDER_USD:
                logger.warning(
                    "  ⏭ Сигналы пропущены: доступно $%.2f < минимального ордера $%.2f",
                    float(avail),
                    float(MIN_ORDER_USD),
                )
                tg.send_message(
                    "⏭ <b>Сигнал пропущен</b>\n\n"
                    f"Недостаточно свободного USDT для входа: ${float(avail):.2f} "
                    f"(минимум ${float(MIN_ORDER_USD):.2f}).\n"
                    "Позиции не открывались."
                )
            else:
                opened_count = 0
                for sig in signal_candidates:
                    opened = self._execute_signal(sig)
                    if opened:
                        opened_count += 1
                        for attempt in prediction_attempts:
                            if (
                                attempt["currency"] == sig["currency"]
                                and attempt["horizon"] == sig["horizon"]
                            ):
                                attempt["order_placed"] = 1
                if opened_count:
                    logger.info(f"  📈 Открыто {opened_count} новых позиций")

        if GRID_ENABLED_LIVE:
            try:
                _fresh_open = self._safe_get_open_trades()
                dir_currencies = {t.currency for t in _fresh_open}
                bg_currencies = [c for c in currencies if c not in dir_currencies]

                if not bg_currencies:
                    logger.info(
                        f"  [BG] Все пары заняты сигналами ({len(dir_currencies)}) — фон пропущен"
                    )
                else:
                    bal_info = check_balance()
                    wallet = wallet_usdt(bal_info)
                    avail = available_usdt(bal_info)
                    signal_reserve_usd = max(
                        MIN_ORDER_USD, float(wallet) * SIGNAL_CAPITAL_RESERVE_PCT
                    )
                    grid_cap_usd = float(wallet) * GRID_NEW_ORDERS_CAP_PCT
                    grid_new_budget_remaining = max(
                        0.0, min(float(avail) - signal_reserve_usd, grid_cap_usd)
                    )

                    logger.info(
                        "  [GRID] Бюджет новых сеток: $%.2f (avail=$%.2f, reserve_signals=$%.2f)",
                        grid_new_budget_remaining,
                        float(avail),
                        float(signal_reserve_usd),
                    )
                    logger.info(f"  [GRID] Проверяем {len(bg_currencies)} монет...")
                    for currency in bg_currencies:
                        try:
                            df = normalize_unified_dates(
                                pd.read_csv(os.path.join(DATA_DIR, f"unified_data_{currency}.csv"))
                            )

                            gr_result = run_grid_cycle(
                                currency,
                                df,
                                dir_currencies,
                                max_new_grid_usdt=grid_new_budget_remaining,
                            )
                            if gr_result["action"] in ("opened", "managed"):
                                logger.info(
                                    f"  [GRID] {currency}: {gr_result['action']} "
                                    f"— {gr_result['details']}"
                                )
                                if gr_result["action"] == "opened":
                                    reserved = float(gr_result.get("reserved_usd", 0) or 0)
                                    grid_new_budget_remaining = max(
                                        0.0, grid_new_budget_remaining - reserved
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

        if self._stop_requested():
            return

        try:
            from crypto_analysis.management.commands.make_predictions import (
                ATTEMPTS_CSV,
                _log_threshold_analysis,
                _save_prediction_attempts,
                _validate_old_attempts,
            )

            if prediction_attempts:
                _save_prediction_attempts(prediction_attempts)
                logger.info(f"  [VALIDATE] Записано попыток: {len(prediction_attempts)}")
            if not os.path.exists(ATTEMPTS_CSV):
                logger.info(f"  [VALIDATE] Файл не найден: {ATTEMPTS_CSV}")
            else:
                validated = _validate_old_attempts()
                logger.info(f"  [VALIDATE] Провалидировано предиктов: {validated}")
                _log_threshold_analysis()
        except Exception as e:
            logger.warning(f"  [VALIDATE] Ошибка валидации предиктов: {e}")

        logger.info("[5/6] Проверка здоровья моделей...")
        alerts = check_all_models(currencies, regime_changes)
        self._process_alerts(alerts)

        logger.info("[6/6] Проверка heartbeat...")
        self._check_heartbeat()

    def _evaluate_signal(
        self,
        currency: str,
        window: pd.DataFrame,
        df_full: pd.DataFrame,
        regime: str,
    ) -> tuple[dict | None, dict | None]:
        """
        Оценить сигнал для одной валюты (без открытия позиции).
        Возвращает dict с данными лучшего кандидата или None, если сигнала нет.
        Проверка открытых позиций выполняется в _run_cycle (один раз перед циклом).
        """
        if not SIGNAL_ENABLED_LIVE:
            return None, None

        if not _is_data_fresh_enough(window, currency):
            return None, None

        attempt_row = None

        # Live-цикл работает на одном горизонте: attempt_row, фильтры «24h»
        # и запись в prediction_attempts.csv рассчитаны ровно на одну запись
        # за вызов. Мульти-горизонт включается не здесь, а в bulk-обвязке.
        horizon = LIVE_HORIZON
        try:
            try:
                models, transformers = load_model_and_transformer(currency, horizon)
            except (FileNotFoundError, OSError) as e:
                # Отдельная ветка: иначе отсутствующий артефакт модели неотличим
                # в логе от любой другой ошибки внутри 200-строчного try ниже.
                logger.error(
                    "  %s/%s: не удалось прочитать артефакты моделей: %s", currency, horizon, e
                )
                return None, None
            if not models or "stacking" not in models:
                logger.warning(
                    "  %s/%s: нет stacking-модели — сигнал не считаем", currency, horizon
                )
                return None, None

            adx_value = compute_adx_last(df_full, window=ADX_WINDOW)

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
                return None, None

            pred = results[horizon]
            signal_type = pred["signal"]
            proba = pred.get("probabilities", [0, 0, 0])
            raw_confidence = float(pred.get("confidence", 0) or 0)
            signal_strength = pred.get("signal_strength", "weak")
            adx_value = pred.get("adx_value", adx_value)
            hmm_state = pred.get("hmm_state", -1)

            lean = lean_direction(signal_type, proba)
            confidence = raw_confidence
            if self._confidence_calibrator is not None and signal_type in ("LONG", "SHORT"):
                confidence = self._confidence_calibrator.calibrate(
                    currency=currency,
                    signal=signal_type,
                    raw_conf=raw_confidence,
                    regime=str(regime),
                )

            current_price = float(window["close_price"].iloc[-1])
            current_time = window["date"].iloc[-1]

            current_atr = float(
                compute_atr_series(
                    df_full["high_price"],
                    df_full["low_price"],
                    df_full["close_price"],
                    window=ATR_WINDOW,
                ).iloc[-1]
            )

            returns = df_full["close_price"].pct_change().dropna()
            volatility = float(returns.rolling(24).std().iloc[-1]) if len(returns) > 24 else None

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
            if lean == "LONG":
                entry_price = current_price
                sl_price = entry_price * (1 - sl_pct)
                tp_price = entry_price * (1 + tp_pct)
            else:
                entry_price = current_price
                sl_price = entry_price * (1 + sl_pct)
                tp_price = entry_price * (1 - tp_pct)

            skip_reason = ""
            gate_reason = ""
            # Пороги силы у LONG и SHORT раздельные (как в backtest/make_predictions):
            # общий алиас на LONG-кортеж не пропускал бы ужесточение SHORT.
            if signal_type == "HOLD":
                skip_reason = "HOLD"
            elif signal_strength not in min_strength_for(signal_type):
                skip_reason = f"strength={signal_strength}"
            elif horizon == LIVE_HORIZON and currency not in self._active_signal_pairs:
                skip_reason = "монета вне adaptive SIGNAL_PAIRS"
            else:
                cf = self._coin_filters.get(currency, {}).get(horizon, {})
                adx_for_filter = normalize_adx(adx_value)
                passed_filter, filter_reason = check_coin_signal_filter(
                    signal=signal_type,
                    adx_value=adx_for_filter,
                    hmm_state=hmm_state,
                    currency_filters=cf,
                )
                if not passed_filter:
                    skip_reason = filter_reason
                else:
                    conf_floor = signal_conf_floor(
                        signal_type,
                        coin_filters=cf,
                        regime=regime,
                        long_floor=self._min_conf_long_24h,
                        short_floor=self._min_conf_short_24h,
                        regime_conf_mult=self._regime_conf_mult,
                    )
                    if confidence < conf_floor:
                        skip_reason = f"confidence < {conf_floor:.2f}"
                    elif self._signal_gate is not None:
                        allowed, reason = self._signal_gate.should_take(
                            currency, signal_type, float(confidence), regime=str(regime)
                        )
                        if not allowed:
                            gate_reason = reason
                            skip_reason = f"gate: {reason}"
                            logger.info(f"  [GATE] {currency} {signal_type}: пропуск — {reason}")

            attempt_row = build_attempt_row(
                currency=currency,
                horizon=horizon,
                signal=signal_type,
                lean_direction=lean,
                confidence=confidence,
                raw_confidence=raw_confidence,
                adaptive_threshold=pred.get("adaptive_threshold", ""),
                signal_strength=signal_strength,
                proba_short=proba[0],
                proba_hold=proba[1],
                proba_long=proba[2],
                entry_price=entry_price,
                sl_price=sl_price,
                tp_price=tp_price,
                adx_value=adx_value,
                hmm_state=hmm_state,
                market_regime=regime,
                skip_reason=skip_reason,
                gate_reason=gate_reason,
                source="live_monitor",
            )

            if skip_reason:
                return None, attempt_row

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
                f"ADX={f'{float(adx_value):.1f}' if adx_value is not None and not pd.isna(adx_value) else '?'})"
            )

            return candidate, attempt_row

        except Exception as e:
            logger.error(
                f"  Ошибка сигналов {currency}/{horizon}: {e}",
                exc_info=True,
            )

        return None, attempt_row

    def _apply_portfolio_caps(
        self,
        candidates: list[dict],
        open_trades: list,
    ) -> tuple[list[dict], dict[str, str]]:
        """
        Отсечь кандидатов по портфельным лимитам:
        - максимум новых входов за цикл;
        - direction-cap (не перегружать портфель в одну сторону).

        Сама логика — общая с make_predictions (trading.live_cycle); здесь
        только привязка к полю ``signal_type`` и к ключу «монета::горизонт».
        """
        return apply_portfolio_caps(
            candidates,
            open_trades,
            side_field="signal_type",
            key_fn=_attempt_key,
        )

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
        avail = available_usdt(bal)
        if avail < MIN_ORDER_USD:
            logger.warning(
                "  ⏭ Пропуск %s %s: доступно $%.2f < минимального ордера $%.2f",
                signal_type,
                currency,
                float(avail),
                float(MIN_ORDER_USD),
            )
            return False
        order_size_usd = max(avail * POSITION_SIZE_PCT, MIN_ORDER_USD)
        logger.info(
            f"  Размер ордера: ${order_size_usd:.2f} ({POSITION_SIZE_PCT * 100:.0f}% от ${avail:.2f})"
        )

        exchange_tp = tp_price if EXCHANGE_KEEP_TP_WITH_TRAILING else None
        bybit_result = bybit_open_position(
            currency=currency,
            direction=signal_type,
            sl_price=sl_price,
            tp_price=exchange_tp,
            order_size_usd=order_size_usd,
            leverage=leverage,
        )

        if bybit_result:
            actual_entry = bybit_result.get("entry_price", entry_price)
            actual_qty = bybit_result.get("qty", "?")
            order_id = bybit_result.get("order_id", "?")

            open_trade(
                currency=currency,
                horizon=horizon,
                direction=signal_type,
                signal_strength=signal_strength,
                confidence=confidence,
                agreement_ratio=pred.get("agreement_ratio", 0),
                adx_value=pred.get("adx_value"),
                num_agreeing_models=pred.get("num_agreeing_models", 0),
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
                f"SL={sl_pct * 100:.1f}% TP={tp_pct * 100:.1f}% "
                f"leverage={leverage}x"
            )
            return True

        logger.warning(f"  ❌ Не удалось выставить ордер {signal_type} {currency}")
        return False

    def _check_open_positions(self, currencies: list[str]):
        """
        Проверить открытые позиции в БД.
        Для каждой:
          - Проверить состояние на бирже (закрыта ли по SL/TP)
          - Закрыть по TIMEOUT если превышен лимит
        """

        all_open = self._safe_get_open_trades()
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

        exchange_pos = check_exchange_position(currency)

        if exchange_pos and exchange_pos["size"] == 0:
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
            exit_reason = infer_exit_reason(
                trade.direction,
                entry_price=trade.entry_price,
                sl_price=trade.sl_price,
                exit_price=actual_exit_price,
            )

            logger.info(
                f"  Позиция #{trade.id} {currency} закрыта на бирже: {exit_reason} "
                f"(выход {actual_exit_price:.2f}, вход {entry:.2f})"
            )

            hours_held, bars_held = holding_duration(trade.entry_time, current_time)

            real_rate = get_funding_rate(currency)
            rate = real_rate if real_rate is not None else FUNDING_RATE_DEFAULT
            funding_paid = funding_cost(hours_held, trade.direction, rate)

            close_trade(
                trade=trade,
                exit_price=exit_price,
                exit_time=current_time,
                exit_reason=exit_reason,
                bars_held=bars_held,
                fees_paid=TAKER_FEE * 2,
                funding_paid=funding_paid,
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

        data_file = os.path.join(DATA_DIR, f"unified_data_{currency}.csv")
        if not os.path.exists(data_file):
            return

        df = normalize_unified_dates(pd.read_csv(data_file))

        current_price = float(df["close_price"].iloc[-1])
        current_time = df["date"].iloc[-1]

        max_bars = MAX_HOLDING_PERIODS.get(trade.horizon, DEFAULT_MAX_HOLDING)
        # entry_time нужен отдельно: ниже по нему режется кадр баров (df["date"]
        # уже tz-naive), а длительность считает общий holding_duration.
        entry_time = pd.Timestamp(trade.entry_time)
        if getattr(entry_time, "tz", None) is not None:
            entry_time = entry_time.tz_localize(None)
        hours_held, bars_held = holding_duration(trade.entry_time, current_time)

        # Для кастомного trailing отключаем биржевой TP (один раз за запуск на сделку),
        # иначе позиция часто закрывается на TP до активации trailing.
        if not EXCHANGE_KEEP_TP_WITH_TRAILING:
            detached = update_trading_stop(
                currency=currency,
                sl_price=float(trade.sl_price),
                tp_price=None,
            )
            if detached:
                logger.info(
                    "  TRAILING MODE: TP отключен на бирже для сделки #%s %s",
                    trade.id,
                    currency,
                )

        if trade.tp_percent and trade.tp_percent > 0:
            df_since_entry = df[df["date"] >= entry_time]
            if trade.direction == "LONG":
                extreme_price = (
                    float(df_since_entry["high_price"].max())
                    if len(df_since_entry) > 0
                    else current_price
                )
                progress = (
                    (extreme_price - trade.entry_price) / trade.entry_price / trade.tp_percent
                )
            else:
                extreme_price = (
                    float(df_since_entry["low_price"].min())
                    if len(df_since_entry) > 0
                    else current_price
                )
                progress = (
                    (trade.entry_price - extreme_price) / trade.entry_price / trade.tp_percent
                )

            if progress >= TRAILING_ACTIVATION:
                new_sl = trailing_sl(
                    pos_type=trade.direction,
                    entry_price=trade.entry_price,
                    tp_pct=trade.tp_percent,
                    extreme_price=extreme_price,
                    current_sl=trade.sl_price,
                )
                should_update = new_sl != trade.sl_price
                lock = (
                    TRAILING_LOCK_200
                    if progress >= 2.0
                    else TRAILING_LOCK_150
                    if progress >= 1.5
                    else TRAILING_LOCK_RATIO
                )

                if should_update:
                    exchange_tp = (
                        float(trade.tp_price)
                        if EXCHANGE_KEEP_TP_WITH_TRAILING and trade.tp_price
                        else None
                    )
                    ok = update_trading_stop(currency, sl_price=new_sl, tp_price=exchange_tp)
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
            if close_result is None:
                # None означает и «позиции на бирже уже нет», и сбой API —
                # различить их можно только на стороне bybit_executor.
                logger.warning(
                    "  TIMEOUT: биржа не подтвердила закрытие #%s %s — "
                    "сделка закрывается в журнале, проверьте позицию вручную",
                    trade.id,
                    currency,
                )
            exit_price = current_price

            real_rate = get_funding_rate(currency)
            rate = real_rate if real_rate is not None else FUNDING_RATE_DEFAULT
            funding_paid = funding_cost(hours_held, trade.direction, rate)

            close_trade(
                trade=trade,
                exit_price=exit_price,
                exit_time=current_time,
                exit_reason="TIMEOUT",
                bars_held=bars_held,
                fees_paid=TAKER_FEE * 2,
                funding_paid=funding_paid,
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
                    retrain_recommended=alert.get("retrain_recommended", False),
                )

            if alert.get("stop_trading"):
                key = f"{alert['currency']}/{alert['horizon']}"
                stop_details[key] = {"score": alert["degradation_score"]}

        if stop_details and not self._trading_paused:
            self._trading_paused = True
            tg.notify_trading_paused(
                reason="Критическая деградация модели",
                degradation_details=stop_details,
            )
            logger.warning("[MONITOR] Торговля приостановлена — критическая деградация моделей")

            if self._auto_retrainer and not self._auto_retrainer.is_retraining:
                for key in stop_details:
                    currency = key.split("/")[0]
                    horizon = key.split("/")[1] if "/" in key else "24h"
                    logger.info(
                        "[AUTO-RETRAIN] Degradation triggered retrain for %s (%s)",
                        currency,
                        horizon,
                    )
                    threading.Thread(
                        target=self._auto_retrainer.retrain_currency,
                        args=(currency, horizon),
                        kwargs={"validate": True},
                        name=f"retrain-{currency}",
                        daemon=True,
                    ).start()
                    break

    def _detect_currencies(self) -> list[str]:
        """Определить доступные валюты по файлам данных."""
        return list_unified_currencies(DATA_DIR, sort=False)

    def _get_model_version_hash(self, currencies: list[str]) -> str:
        """Вычислить общий хэш всех файлов моделей."""
        all_versions = [_compute_model_version(currency, LIVE_HORIZON) for currency in currencies]
        return hashlib.md5("".join(sorted(all_versions)).encode()).hexdigest()[:16]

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

        last_trade = TradeRecord.objects.order_by("-entry_time").first()
        last_version = last_trade.model_version if last_trade else ""

        if last_version and self._model_version != last_version:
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
            self._trading_paused = True
            details = {f"{s.currency}/{s.horizon}": {"score": s.degradation_score} for s in stopped}
            tg.notify_trading_paused(
                reason="Модели не обновлены после критической деградации",
                degradation_details=details,
            )
            logger.warning(
                "[STARTUP] Торговля приостановлена — модели не обновлены после деградации"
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
            f"[MONITOR] Модели обновлены ({old_version} → {new_version}). Торговля возобновлена."
        )
        return True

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
            open_trades = self._safe_get_open_trades()
            health = _get_model_health()
            uptime_hours = (time.time() - self._run_start) / 3600

            notify_heartbeat(
                balance_usdt=wallet_usdt(bal),
                balance_available=available_usdt(bal),
                open_positions=len(open_trades),
                cycle_count=self._cycle_count,
                uptime_hours=uptime_hours,
                model_health=health,
            )
            self._last_status_report = now
            logger.info("[STATUS] Отправлен 6-часовой отчёт в Telegram")
        except Exception as e:
            logger.warning("Ошибка отправки 6-часового отчёта: %s", e)

    def _check_heartbeat(self):
        """
        Если за 24ч от последнего ордера не было ни одного нового ордера,
        отправить отчёт, что система жива.
        """
        now = timezone.now()

        last_trade = TradeRecord.objects.order_by("-entry_time").first()

        if last_trade:
            time_since_last = (now - last_trade.created_at).total_seconds()
            hours_since = time_since_last / 3600
        else:
            hours_since = 999

        should_send = hours_since >= HEARTBEAT_INTERVAL_HOURS and (
            self._last_heartbeat is None
            or (now - self._last_heartbeat).total_seconds() >= HEARTBEAT_INTERVAL_HOURS * 3600
        )

        if should_send:
            balance = check_balance()
            bal_total = wallet_usdt(balance)
            bal_avail = available_usdt(balance)
            open_count = len(self._safe_get_open_trades())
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

    def _safe_get_open_trades(self) -> list:
        """Получить открытые сделки с авто-восстановлением соединения к БД."""
        for attempt in range(1, DB_RETRY_ATTEMPTS + 1):
            try:
                close_old_connections()
                return get_open_trades()
            except (OperationalError, InterfaceError) as e:
                if attempt < DB_RETRY_ATTEMPTS:
                    logger.warning(
                        "  [DB] get_open_trades: обрыв соединения "
                        "(attempt %d/%d), retry через %ds: %s",
                        attempt,
                        DB_RETRY_ATTEMPTS,
                        DB_RETRY_DELAY_SEC * attempt,
                        e,
                    )
                    close_old_connections()
                    time.sleep(DB_RETRY_DELAY_SEC * attempt)
                    continue
                logger.error("  [DB] get_open_trades: retries exhausted", exc_info=True)
                return []
            except Exception:
                logger.error("  [DB] get_open_trades: unexpected error", exc_info=True)
                return []
        return []
