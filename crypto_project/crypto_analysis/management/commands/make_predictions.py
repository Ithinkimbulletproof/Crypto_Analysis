import logging
import signal
import sys
import time
import os
import pandas as pd
import numpy as np
from django.core.management.base import BaseCommand
from django.core.management import call_command
from django.utils import timezone

from crypto_analysis.ml_models.predictions import make_predictions
from crypto_analysis.management.commands.backtest import (
    DEFAULT_LOOKBACK,
    ADAPTIVE_SL_MULTIPLIERS, ADAPTIVE_TP_MULTIPLIERS,
    ADAPTIVE_SL_MIN, ADAPTIVE_SL_MAX,
    ADAPTIVE_TP_MIN, ADAPTIVE_TP_MAX,
    MAX_HOLDING_PERIODS,
    MIN_STRENGTH_FOR_24H,
    MIN_STRENGTH_FOR_SHORT_24H,
    BACKTEST_FILTERS,
    LEVERAGE_BY_STRENGTH,
)

logger = logging.getLogger(__name__)

ORDER_SIZE_USD = 5.0
MIN_PROBA_FOR_STRONG_24H = 0.28

DATA_DIR = "data_exports"
PREDICTIONS_DIR = "predictions"

TAKER_FEE = 0.0006
FUNDING_RATE = 0.0001
FUNDING_INTERVAL_HOURS = 8

HEARTBEAT_INTERVAL_HOURS = 6

ATTEMPTS_CSV = os.path.join(PREDICTIONS_DIR, "prediction_attempts.csv")


def _simulate_position(direction, entry_price, sl_price, tp_price, bars_df, max_bars=36):
    """Simulate one position through price bars until SL/TP/TIMEOUT."""
    for i in range(min(max_bars, len(bars_df))):
        bar = bars_df.iloc[i]
        if direction == "LONG":
            if bar["low_price"] <= sl_price:
                pnl = (sl_price - entry_price) / entry_price * 100
                return {"outcome": "SL", "virtual_pnl": pnl, "bars_held": i + 1}
            if bar["high_price"] >= tp_price:
                pnl = (tp_price - entry_price) / entry_price * 100
                return {"outcome": "TP", "virtual_pnl": pnl, "bars_held": i + 1}
        else:
            if bar["high_price"] >= sl_price:
                pnl = (entry_price - sl_price) / entry_price * 100
                return {"outcome": "SL", "virtual_pnl": pnl, "bars_held": i + 1}
            if bar["low_price"] <= tp_price:
                pnl = (entry_price - tp_price) / entry_price * 100
                return {"outcome": "TP", "virtual_pnl": pnl, "bars_held": i + 1}

    last_idx = min(max_bars, len(bars_df)) - 1
    if last_idx < 0:
        return None
    exit_price = float(bars_df["close_price"].iloc[last_idx])
    if direction == "LONG":
        pnl = (exit_price - entry_price) / entry_price * 100
    else:
        pnl = (entry_price - exit_price) / entry_price * 100
    return {"outcome": "TIMEOUT", "virtual_pnl": pnl, "bars_held": last_idx + 1}


def _save_prediction_attempts(attempts):
    """Добавить новые попытки в CSV: читаем файл, дописываем строки, сохраняем целиком."""
    if not attempts:
        return
    os.makedirs(PREDICTIONS_DIR, exist_ok=True)
    df_new = pd.DataFrame(attempts)
    if os.path.exists(ATTEMPTS_CSV) and os.path.getsize(ATTEMPTS_CSV) > 0:
        try:
            df_old = pd.read_csv(ATTEMPTS_CSV)
            df_combined = pd.concat([df_old, df_new], ignore_index=True)
        except Exception:
            df_combined = df_new
    else:
        df_combined = df_new
    df_combined.to_csv(ATTEMPTS_CSV, index=False)


def _validate_old_attempts():
    """Validate unvalidated attempts older than 36h using actual prices. Returns count."""
    if not os.path.exists(ATTEMPTS_CSV):
        return 0
    try:
        df = pd.read_csv(ATTEMPTS_CSV)
    except Exception:
        return 0
    if df.empty:
        return 0

    df["created_at"] = pd.to_datetime(df["created_at"])
    now = pd.Timestamp.now()
    cutoff = now - pd.Timedelta(hours=36)

    needs_validation = df["validated_at"].isna() & (df["created_at"] <= cutoff)
    if not needs_validation.any():
        return 0

    validated_count = 0
    for idx in df[needs_validation].index:
        row = df.loc[idx]
        currency = row["currency"]
        data_file = os.path.join(DATA_DIR, f"unified_data_{currency}.csv")
        if not os.path.exists(data_file):
            continue
        try:
            history = pd.read_csv(data_file)
            if np.issubdtype(history["date"].dtype, np.number):
                history["date"] = pd.to_datetime(history["date"], unit="s")
            else:
                history["date"] = pd.to_datetime(history["date"])
        except Exception:
            continue

        future_bars = history[history["date"] > row["created_at"]].reset_index(drop=True)
        if len(future_bars) < 1:
            continue

        max_bars = MAX_HOLDING_PERIODS.get(row["horizon"], 36)
        direction = row.get("lean_direction") or row["signal"]
        result = _simulate_position(
            direction=direction,
            entry_price=float(row["entry_price"]),
            sl_price=float(row["sl_price"]),
            tp_price=float(row["tp_price"]),
            bars_df=future_bars,
            max_bars=max_bars,
        )
        if result:
            df.at[idx, "validated_at"] = now.isoformat()
            df.at[idx, "outcome"] = result["outcome"]
            df.at[idx, "virtual_pnl"] = round(result["virtual_pnl"], 4)
            df.at[idx, "bars_held"] = result["bars_held"]
            validated_count += 1

    if validated_count > 0:
        df.to_csv(ATTEMPTS_CSV, index=False)
    return validated_count


def _log_threshold_analysis():
    """Log threshold analysis table for validated prediction attempts."""
    if not os.path.exists(ATTEMPTS_CSV):
        return
    try:
        df = pd.read_csv(ATTEMPTS_CSV)
    except Exception:
        return

    validated = df[df["outcome"].notna() & (df["outcome"] != "")]
    if validated.empty:
        return

    logger.info("\n📊 Анализ порогов (провалидировано: %d)", len(validated))
    logger.info("  %-10s %-8s %-5s %-5s %-5s %-8s %-10s",
                "Порог", "Входов", "TP", "SL", "TO", "WR%", "Avg PnL")
    logger.info("  " + "-" * 51)

    for threshold in [0.35, 0.40, 0.45, 0.50]:
        subset = validated[validated["confidence"] >= threshold]
        if subset.empty:
            logger.info("  %-10.2f 0", threshold)
            continue
        n = len(subset)
        tp = int((subset["outcome"] == "TP").sum())
        sl = int((subset["outcome"] == "SL").sum())
        to = int((subset["outcome"] == "TIMEOUT").sum())
        wr = tp / n * 100
        avg_pnl = subset["virtual_pnl"].mean()
        logger.info("  %-10.2f %-8d %-5d %-5d %-5d %-8.1f %+.2f%%",
                    threshold, n, tp, sl, to, wr, avg_pnl)

    logger.info("")


class BybitUnavailableError(Exception):
    """Оба ключа Bybit не прошли — нужна остановка цикла."""


def _test_bybit_connection() -> dict:
    """Проверка подключения к Bybit API: сессия + баланс. При ошибке 10010 (Unmatched IP) пробует второй ключ."""
    result = {"ok": False, "session": None, "balance": None, "errors": []}

    try:
        from crypto_analysis.trading.bybit_executor import (
            get_session,
            get_wallet_balance,
            _is_fallback_configured,
        )
    except ImportError as e:
        result["errors"].append(f"Не удалось импортировать bybit_executor: {e}")
        return result

    for use_secondary in (False, True):
        if use_secondary and not _is_fallback_configured():
            break
        session = get_session(use_secondary=use_secondary)
        if not session:
            if not use_secondary:
                result["errors"].append("Не удалось создать сессию Bybit (проверь BYBIT_API_KEY/SECRET в .env)")
            continue
        try:
            balance = get_wallet_balance(session)
        except Exception as e:
            if "10010" in str(e) and _is_fallback_configured() and not use_secondary:
                logger.warning("  Первый ключ: Unmatched IP, пробуем второй ключ...")
                continue
            result["errors"].append(f"Ошибка баланса: {e}")
            continue
        if balance is None:
            if not use_secondary:
                result["errors"].append("Не удалось получить баланс (проверь права API ключа)")
            continue
        result["session"] = session
        result["balance"] = balance
        result["ok"] = True
        break

    return result


def _test_telegram_connection() -> dict:
    """Проверка подключения к Telegram."""
    result = {"ok": False, "errors": []}

    try:
        from crypto_analysis.trading.telegram_notifier import send_message, _is_configured
    except ImportError as e:
        result["errors"].append(f"Не удалось импортировать telegram_notifier: {e}")
        return result

    if not _is_configured():
        result["errors"].append("Telegram не настроен (проверь TELEGRAM_BOT_TOKEN/CHAT_ID в .env)")
        return result

    result["ok"] = True
    return result


def _get_balance_info() -> dict:
    """Получить текущий USDT-баланс."""
    try:
        from crypto_analysis.trading.bybit_executor import check_balance
        bal = check_balance()
        if bal:
            return bal
    except Exception:
        pass
    return {"total": 0, "available": 0, "usdt_wallet": 0, "usdt_available": 0}


def _get_model_health() -> dict | None:
    """
    Здоровье моделей по последним снимкам ModelHealth.
    Возвращает dict { "BTC_USDT/24h": {"status": "ok"|"warning"|"critical", "health_pct": 85 }, ... }
    или None, если снимков нет. health_pct = (1 - degradation_score) * 100.
    """
    try:
        from crypto_analysis.models import ModelHealth
        # Последняя запись по каждой паре (currency, horizon)
        healths = ModelHealth.objects.order_by("currency", "horizon", "-timestamp")
        seen = set()
        result = {}
        for h in healths:
            if h.horizon != "24h":
                continue  # только 24h (1h убран из системы)
            key = (h.currency, h.horizon)
            if key in seen:
                continue
            seen.add(key)
            name = f"{h.currency}/{h.horizon}"
            deg = getattr(h, "degradation_score", 0.0) or 0.0
            health_pct = round((1.0 - deg) * 100)
            status = "ok"
            if deg >= 0.7:
                status = "critical"
            elif deg >= 0.5:
                status = "warning"
            result[name] = {"status": status, "health_pct": max(0, min(100, health_pct))}
        return result if result else None
    except Exception:
        return None


def _send_status_report(cycle_count: int, uptime_hours: float, is_startup: bool = False):
    """Отправить статус-отчёт в Telegram."""
    try:
        from crypto_analysis.trading.telegram_notifier import notify_status_report
        from crypto_analysis.trading.trade_journal import get_open_trades

        bal = _get_balance_info()
        open_trades = get_open_trades()
        positions = []
        for t in open_trades:
            positions.append({
                "currency": t.currency,
                "direction": t.direction,
                "entry_price": t.entry_price,
            })

        health = _get_model_health()

        notify_status_report(
            balance_usdt=bal.get("usdt_wallet", bal.get("total", 0)),
            balance_available=bal.get("usdt_available", bal.get("available", 0)),
            open_positions=positions,
            model_health=health,
            cycle_count=cycle_count,
            uptime_hours=uptime_hours,
            is_startup=is_startup,
        )
    except Exception as e:
        logger.error(f"Ошибка отправки статус-отчёта: {e}")


def _check_open_positions():
    """
    Проверить открытые позиции: закрыть по SL/TP (на бирже) или TIMEOUT.
    Упрощённая версия из live_monitor.
    """
    try:
        from crypto_analysis.trading.trade_journal import get_open_trades, close_trade
        from crypto_analysis.trading.bybit_executor import check_exchange_position, close_existing_position
        from crypto_analysis.trading.telegram_notifier import notify_trade_closed
    except ImportError as e:
        logger.error(f"Не удалось импортировать модули для проверки позиций: {e}")
        return

    all_open = get_open_trades()
    if not all_open:
        return

    for trade in all_open:
        try:
            currency = trade.currency
            exchange_pos = check_exchange_position(currency)

            entry_time = pd.Timestamp(trade.entry_time)
            if hasattr(entry_time, "tz") and entry_time.tz is not None:
                entry_time = entry_time.tz_localize(None)
            now_ts = pd.Timestamp.now()
            hours_held = (now_ts - entry_time).total_seconds() / 3600
            bars_held = int(hours_held)

            funding_periods = int(hours_held / FUNDING_INTERVAL_HOURS)
            funding_cost = funding_periods * FUNDING_RATE
            if trade.direction == "SHORT":
                funding_cost = -funding_cost

            if exchange_pos and exchange_pos["size"] == 0:
                # SL/TP сработал на бирже
                current_price = trade.entry_price
                data_file = os.path.join(DATA_DIR, f"unified_data_{currency}.csv")
                if os.path.exists(data_file):
                    df = pd.read_csv(data_file)
                    current_price = float(df["close_price"].iloc[-1])

                if trade.direction == "LONG":
                    if current_price <= trade.sl_price * 1.001:
                        exit_reason, exit_price = "SL", trade.sl_price
                    elif current_price >= trade.tp_price * 0.999:
                        exit_reason, exit_price = "TP", trade.tp_price
                    else:
                        exit_reason, exit_price = "SL", current_price
                else:
                    if current_price >= trade.sl_price * 0.999:
                        exit_reason, exit_price = "SL", trade.sl_price
                    elif current_price <= trade.tp_price * 1.001:
                        exit_reason, exit_price = "TP", trade.tp_price
                    else:
                        exit_reason, exit_price = "SL", current_price

                logger.info(f"  Позиция #{trade.id} {currency} закрыта на бирже ({exit_reason})")

                close_trade(
                    trade=trade,
                    exit_price=exit_price,
                    exit_time=now_ts,
                    exit_reason=exit_reason,
                    bars_held=bars_held,
                    fees_paid=TAKER_FEE * 2,
                    funding_paid=funding_cost,
                )
                notify_trade_closed(
                    currency=currency,
                    direction=trade.direction,
                    horizon=trade.horizon,
                    pnl_percent=trade.pnl_percent,
                    exit_reason=exit_reason,
                    bars_held=bars_held,
                    entry_price=trade.entry_price,
                    exit_price=exit_price,
                )
                continue

            # Проверка TIMEOUT
            max_bars = MAX_HOLDING_PERIODS.get(trade.horizon, 36)
            if bars_held >= max_bars:
                logger.info(
                    f"  TIMEOUT: позиция #{trade.id} {currency} "
                    f"удерживается {bars_held}ч (макс {max_bars})"
                )

                current_price = trade.entry_price
                data_file = os.path.join(DATA_DIR, f"unified_data_{currency}.csv")
                if os.path.exists(data_file):
                    df = pd.read_csv(data_file)
                    current_price = float(df["close_price"].iloc[-1])

                close_existing_position(currency)
                close_trade(
                    trade=trade,
                    exit_price=current_price,
                    exit_time=now_ts,
                    exit_reason="TIMEOUT",
                    bars_held=bars_held,
                    fees_paid=TAKER_FEE * 2,
                    funding_paid=funding_cost,
                )
                notify_trade_closed(
                    currency=currency,
                    direction=trade.direction,
                    horizon=trade.horizon,
                    pnl_percent=trade.pnl_percent,
                    exit_reason="TIMEOUT",
                    bars_held=bars_held,
                    entry_price=trade.entry_price,
                    exit_price=current_price,
                )
            else:
                logger.info(
                    f"  Позиция #{trade.id} {currency} {trade.direction}: "
                    f"удерживается {bars_held}ч из {max_bars}"
                )

        except Exception as e:
            logger.error(f"  Ошибка проверки позиции #{trade.id}: {e}", exc_info=True)


class Command(BaseCommand):
    help = "Предсказания + ордера. Флаги: --loop (цикл каждый час), --dry-run, --test-only, --no-prepare"

    def add_arguments(self, parser):
        parser.add_argument('currency', nargs='?', type=str, default=None,
                            help='Валюта (например, BTC_USDT). Если не указана — все из CRYPTOPAIRS.')
        parser.add_argument('--horizon', type=str, default=None,
                            help='Горизонт: 24h.')
        parser.add_argument('--no-prepare', action='store_true',
                            help='Не вызывать prepare_data перед предсказанием.')
        parser.add_argument('--dry-run', action='store_true',
                            help='Только показать сигналы, НЕ выставлять ордера.')
        parser.add_argument('--test-only', action='store_true',
                            help='Только проверка подключений, без предсказаний.')
        parser.add_argument('--loop', action='store_true',
                            help='Цикл: запуск каждый час (скользящий интервал).')
        parser.add_argument('--interval', type=int, default=3600,
                            help='Интервал между циклами в секундах (по умолчанию 3600).')

    def handle(self, *args, **options):
        if options.get('loop'):
            self._run_loop(options)
        else:
            self._run_once(options)

    def _run_loop(self, options):
        """Режим цикла: запуск каждый час, heartbeat каждые 6ч."""
        interval = options.get('interval', 3600)
        loop_start = time.time()
        cycle_count = 0
        last_heartbeat = time.time()  # первый отчёт через 6 часов

        # Корректное завершение по Ctrl+C
        stop_flag = [False]

        def _signal_handler(sig, frame):
            logger.info("\n⏹ Получен сигнал остановки, завершаю...")
            stop_flag[0] = True

        signal.signal(signal.SIGINT, _signal_handler)
        signal.signal(signal.SIGTERM, _signal_handler)

        logger.info("=" * 60)
        logger.info(f"🔄 Запуск в режиме LOOP (интервал {interval}с = {interval/3600:.1f}ч)")
        logger.info("=" * 60)

        # Сначала проверяем Bybit и кэшируем рабочую сессию
        bybit_test = _test_bybit_connection()
        if not bybit_test["ok"]:
            try:
                from crypto_analysis.trading.telegram_notifier import notify_bybit_both_keys_failed
                notify_bybit_both_keys_failed(bybit_test.get("errors", []))
            except Exception as e:
                logger.error(f"Не удалось отправить уведомление в Telegram: {e}")
            logger.error("Bybit недоступен (оба ключа не прошли). Остановка.")
            return
        from crypto_analysis.trading.bybit_executor import set_working_session
        set_working_session(bybit_test["session"])
        _send_status_report(cycle_count=0, uptime_hours=0, is_startup=True)

        while not stop_flag[0]:
            cycle_count += 1
            uptime_hours = (time.time() - loop_start) / 3600

            logger.info(f"\n{'='*60}")
            logger.info(f"🔄 Цикл #{cycle_count} (аптайм {uptime_hours:.1f}ч)")
            logger.info(f"{'='*60}")

            try:
                self._run_once(options)
            except BybitUnavailableError:
                logger.error("Bybit недоступен (оба ключа не прошли). Остановка.")
                stop_flag[0] = True
            except Exception as e:
                logger.error(f"Ошибка в цикле #{cycle_count}: {e}", exc_info=True)

            # Heartbeat каждые 6 часов
            hours_since_heartbeat = (time.time() - last_heartbeat) / 3600
            if hours_since_heartbeat >= HEARTBEAT_INTERVAL_HOURS:
                _send_status_report(
                    cycle_count=cycle_count,
                    uptime_hours=uptime_hours,
                )
                last_heartbeat = time.time()

            if stop_flag[0]:
                break

            logger.info(f"\n⏳ Следующий цикл через {interval}с...")
            # Спим с проверкой stop_flag каждые 10 секунд
            slept = 0
            while slept < interval and not stop_flag[0]:
                chunk = min(10, interval - slept)
                time.sleep(chunk)
                slept += chunk

        logger.info(f"✅ Остановлено после {cycle_count} циклов ({uptime_hours:.1f}ч)")

    def _run_once(self, options):
        """Один цикл: данные → сигналы → проверка позиций → ордера."""
        dry_run = options.get('dry_run', False)
        test_only = options.get('test_only', False)
        is_loop = options.get('loop', False)

        logger.info("=" * 60)
        logger.info("🚀 Запуск make_predictions (портфельный режим)")
        logger.info("=" * 60)

        # ============================================================
        # Phase 0: Проверка подключений
        # ============================================================
        logger.info("\n📡 [0/5] Проверка подключений...")

        bybit_test = _test_bybit_connection()
        if bybit_test["ok"]:
            from crypto_analysis.trading.bybit_executor import set_working_session
            set_working_session(bybit_test["session"])
            bal = bybit_test.get("balance", {})
            usdt_wallet = bal.get("usdt_wallet", "?") if isinstance(bal, dict) else "?"
            usdt_avail = bal.get("usdt_available", "?") if isinstance(bal, dict) else "?"
            logger.info(f"  ✅ Bybit API: подключено (USDT баланс={usdt_wallet}, доступно для ордеров={usdt_avail})")
        else:
            for err in bybit_test["errors"]:
                logger.error(f"  ❌ Bybit: {err}")
            if not dry_run:
                logger.error("  ⚠️  Bybit не доступен — ордера не будут выставлены!")
            if options.get("loop"):
                try:
                    from crypto_analysis.trading.telegram_notifier import notify_bybit_both_keys_failed
                    notify_bybit_both_keys_failed(bybit_test.get("errors", []))
                except Exception as e:
                    logger.error(f"Не удалось отправить уведомление в Telegram: {e}")
                raise BybitUnavailableError()

        tg_test = _test_telegram_connection()
        if tg_test["ok"]:
            logger.info(f"  ✅ Telegram: настроен")
        else:
            for err in tg_test["errors"]:
                logger.warning(f"  ⚠️  Telegram: {err}")

        open_currencies = set()
        try:
            from crypto_analysis.trading.trade_journal import get_open_trades
            all_open = get_open_trades()
            if all_open:
                open_currencies = {t.currency for t in all_open}
                logger.info(f"  📂 Открытые позиции ({len(all_open)}): "
                            f"{', '.join(f'{t.currency} {t.direction}' for t in all_open)}")
            else:
                logger.info(f"  📂 Открытых позиций нет")
        except Exception as e:
            logger.warning(f"  ⚠️  Не удалось проверить открытые позиции: {e}")

        if dry_run:
            logger.info(f"\n  🔒 Режим DRY-RUN: ордера НЕ будут выставлены\n")
        else:
            logger.info(f"\n  🔴 Режим LIVE: ордера БУДУТ выставлены при сильных сигналах\n")

        if test_only:
            logger.info("✅ Тест подключений завершён (--test-only).")
            return

        start_time = time.time()
        os.makedirs(PREDICTIONS_DIR, exist_ok=True)

        # ============================================================
        # Phase 1: Обновление данных
        # ============================================================
        if not options.get('no_prepare', False):
            logger.info("[1/5] Обновление данных (prepare_data)...")
            try:
                call_command('prepare_data')
            except Exception as e:
                logger.warning(f"prepare_data завершился с ошибкой: {e}. Используем имеющиеся данные.")
        else:
            logger.info("[1/5] Пропуск prepare_data (--no-prepare).")

        try:
            validated = _validate_old_attempts()
            if validated:
                logger.info(f"  Провалидировано предиктов: {validated}")
            _log_threshold_analysis()
        except Exception as e:
            logger.debug(f"Валидация предиктов: {e}")

        # ============================================================
        # Phase 2: Проверка и закрытие открытых позиций
        # ============================================================
        logger.info("[2/5] Проверка открытых позиций (SL/TP/TIMEOUT)...")
        _check_open_positions()

        # Обновляем список открытых после закрытий
        try:
            from crypto_analysis.trading.trade_journal import get_open_trades
            all_open = get_open_trades()
            open_currencies = {t.currency for t in all_open} if all_open else set()
        except Exception:
            pass

        # ============================================================
        # Phase 3: Определение списка валют
        # ============================================================
        logger.info("[3/5] Определение валют...")

        try:
            unified_files = [f for f in os.listdir(DATA_DIR) if f.startswith("unified_data_") and f.endswith(".csv")]
            if not unified_files:
                logger.error(f"Не найдены файлы с данными в '{DATA_DIR}'. Сначала запустите prepare_data.")
                return

            all_currencies = sorted(set(f.replace("unified_data_", "").replace(".csv", "") for f in unified_files))

            env_pairs = os.getenv("CRYPTOPAIRS", "").strip()
            if env_pairs:
                allowed = [s.strip().replace("/", "_") for s in env_pairs.split(",") if s.strip()]
                all_currencies = [c for c in all_currencies if c in allowed]

            target_currency = options.get('currency')
            if target_currency:
                target_currency = target_currency.replace("/", "_")
                if target_currency not in all_currencies:
                    logger.error(f"Валюта {target_currency} не найдена. Доступные: {', '.join(all_currencies)}")
                    return
                currencies = [target_currency]
            else:
                currencies = all_currencies

            target_horizon = options.get('horizon')
            if target_horizon and target_horizon not in ['24h']:
                logger.error(f"Неверный горизонт: {target_horizon}. Используйте: 24h")
                return

            logger.info(f"  Портфель: {', '.join(currencies)}")

        except Exception as e:
            logger.error(f"Критическая ошибка: {e}")
            return

        # Проверка здоровья моделей (снимки для отчёта в Telegram)
        try:
            perf_logger = logging.getLogger("crypto_analysis.trading.performance_monitor")
            old_level = perf_logger.level
            perf_logger.setLevel(logging.WARNING)
            from crypto_analysis.trading.performance_monitor import check_all_models
            check_all_models(currencies, regime_changes=None)
            perf_logger.setLevel(old_level)
        except Exception as e:
            logger.debug(f"Проверка здоровья моделей: {e}")

        # ============================================================
        # Phase 4: Генерация сигналов
        # ============================================================
        logger.info("\n[4/5] Сигналы по портфелю\n")

        signals_to_execute = []
        prediction_attempts = []
        executed_orders = set()

        for currency in currencies:
            try:
                df_unified = pd.read_csv(os.path.join(DATA_DIR, f"unified_data_{currency}.csv"))
                if np.issubdtype(df_unified["date"].dtype, np.number):
                    df_unified["date"] = pd.to_datetime(df_unified["date"], unit="s")
                else:
                    df_unified["date"] = pd.to_datetime(df_unified["date"])

                if len(df_unified) < DEFAULT_LOOKBACK:
                    logger.warning(f"  {currency}: недостаточно данных ({len(df_unified)} строк)")
                    continue

                window = df_unified.tail(DEFAULT_LOOKBACK)

                current_regime = "unknown"
                try:
                    from crypto_analysis.trading.regime_detector import get_current_regime
                    if len(df_unified) >= 50:
                        current_regime = get_current_regime(df_unified)
                except Exception:
                    pass

                precomputed_adx = None
                if 'high_price' in df_unified.columns and 'low_price' in df_unified.columns and len(df_unified) >= 20:
                    try:
                        import ta
                        adx_indicator = ta.trend.ADXIndicator(
                            df_unified['high_price'], df_unified['low_price'],
                            df_unified['close_price'], window=14
                        )
                        adx_series = adx_indicator.adx()
                        precomputed_adx = adx_series.iloc[-1] if len(adx_series) > 0 else None
                    except Exception:
                        precomputed_adx = None

                horizons_to_predict = [target_horizon] if target_horizon else None
                results = make_predictions(
                    window, lookback=DEFAULT_LOOKBACK,
                    currency=currency,
                    horizons_to_predict=horizons_to_predict,
                    precomputed_adx=precomputed_adx,
                )

                for horizon, res in results.items():
                    signal_val = res['signal']
                    confidence = res['confidence']
                    signal_strength = res.get('signal_strength', 'unknown')
                    proba = res.get('probabilities', [0, 0, 0])
                    adx_value = res.get('adx_value', None)
                    adx_text = f"{adx_value:.1f}" if adx_value is not None and not pd.isna(adx_value) else "N/A"

                    atr_value = res.get('atr_value')
                    current_price = float(window['close_price'].iloc[-1])

                    # Гипотетическое направление: куда склоняется модель (для HOLD — по вероятностям)
                    if signal_val == "HOLD":
                        lean_direction = "LONG" if proba[2] >= proba[0] else "SHORT"
                    else:
                        lean_direction = signal_val

                    if atr_value and atr_value > 0 and current_price > 0:
                        sl_mult = ADAPTIVE_SL_MULTIPLIERS.get(signal_strength, 2.0)
                        tp_mult = ADAPTIVE_TP_MULTIPLIERS.get(signal_strength, 1.5)
                        sl_pct = max(ADAPTIVE_SL_MIN, min(ADAPTIVE_SL_MAX, (atr_value * sl_mult) / current_price))
                        tp_pct = max(ADAPTIVE_TP_MIN, min(ADAPTIVE_TP_MAX, (atr_value * tp_mult) / current_price))
                    else:
                        sl_pct, tp_pct = 0.02, 0.015

                    if lean_direction == "LONG":
                        sl_price = current_price * (1 - sl_pct)
                        tp_price = current_price * (1 + tp_pct)
                    else:
                        sl_price = current_price * (1 + sl_pct)
                        tp_price = current_price * (1 - tp_pct)

                    if signal_val == "HOLD":
                        logger.info(f"  [{currency}]")
                        logger.info(f"    Сигнал: HOLD  (S={proba[0]:.0%} H={proba[1]:.0%} L={proba[2]:.0%}, ADX={adx_text})")
                        logger.info("")
                        skip_reason = "HOLD"
                    else:
                        skip_reason = None
                        if signal_strength not in MIN_STRENGTH_FOR_24H:
                            skip_reason = f"сила {signal_strength}"
                        elif signal_val == "SHORT" and signal_strength not in MIN_STRENGTH_FOR_SHORT_24H:
                            skip_reason = "SHORT только very_strong"
                        elif signal_strength == "strong":
                            sig_proba = proba[2] if signal_val == "LONG" else proba[0]
                            if sig_proba < MIN_PROBA_FOR_STRONG_24H:
                                skip_reason = f"proba {sig_proba:.2f} < 0.28"
                        else:
                            hmm_state = res.get("hmm_state", -1)
                            cf = BACKTEST_FILTERS.get(currency, {}).get(horizon, {})
                            allowed_hmm = cf.get("hmm_states")
                            min_adx_f = cf.get("min_adx")
                            if allowed_hmm is not None and hmm_state not in allowed_hmm:
                                skip_reason = f"HMM {hmm_state}"
                            elif min_adx_f is not None and (adx_value is None or pd.isna(adx_value) or float(adx_value) <= min_adx_f):
                                skip_reason = f"ADX <= {min_adx_f}"
                        if not skip_reason and currency in open_currencies:
                            skip_reason = "позиция уже открыта"

                        models_txt = {"very_strong": "3 модели", "strong": "2 модели", "weak": "1 модель"}.get(signal_strength, "?")
                        logger.info(f"  [{currency}]")
                        logger.info(f"    Сигнал: {signal_val}  ({models_txt}, {signal_strength})")
                        logger.info(f"    Уверенность: {confidence:.0%}  ADX: {adx_text}")
                        logger.info(f"    Цена: ${current_price:,.2f}  SL: {sl_pct*100:.1f}%  TP: {tp_pct*100:.1f}%")
                        if skip_reason:
                            logger.info(f"    Результат: ⏭ не прошёл — {skip_reason}")
                        else:
                            logger.info(f"    Результат: ✅ к ордеру")
                            signals_to_execute.append({
                                "currency": currency,
                                "horizon": horizon,
                                "signal": signal_val,
                                "signal_strength": signal_strength,
                                "confidence": confidence,
                                "current_price": current_price,
                                "sl_price": sl_price,
                                "tp_price": tp_price,
                                "sl_pct": sl_pct,
                                "tp_pct": tp_pct,
                                "adx_value": adx_value,
                                "atr_value": atr_value,
                                "pred": res,
                                "regime": current_regime,
                            })
                        logger.info("")

                    prediction_attempts.append({
                        "created_at": pd.Timestamp.now().isoformat(),
                        "currency": currency,
                        "horizon": horizon,
                        "signal": signal_val,
                        "lean_direction": lean_direction,
                        "confidence": confidence,
                        "adaptive_threshold": res.get("adaptive_threshold", ""),
                        "signal_strength": signal_strength,
                        "leverage": LEVERAGE_BY_STRENGTH.get(signal_strength, 1),
                        "proba_short": proba[0],
                        "proba_hold": proba[1],
                        "proba_long": proba[2],
                        "entry_price": current_price,
                        "sl_price": sl_price,
                        "tp_price": tp_price,
                        "passed_filters": 0 if skip_reason else 1,
                        "skip_reason": skip_reason or "",
                        "order_placed": 0,
                        "validated_at": "",
                        "outcome": "",
                        "virtual_pnl": "",
                        "bars_held": "",
                    })

                df_pred = pd.DataFrame([{"currency": currency, "horizon": h, **r} for h, r in results.items()])
                df_pred.to_csv(os.path.join(PREDICTIONS_DIR, f"predictions_{currency}.csv"), index=False)

            except Exception as e:
                logger.error(f"  {currency}: {e}", exc_info=True)

        # ============================================================
        # Phase 5: Итог и ордера
        # ============================================================
        logger.info("[5/5] Итог")
        logger.info(f"  Прошли фильтры: {len(signals_to_execute)} сигнал(ов)")
        logger.info(f"  Режим: {'DRY-RUN (ордера не выставлены)' if dry_run else 'LIVE (ордера на Bybit)'}")

        if not signals_to_execute:
            logger.info("  Ордеров нет — нет сигналов, прошедших фильтры.")
        elif dry_run:
            logger.info("  Сигналы (ордера не выставлены):")
            for sig in signals_to_execute:
                logger.info(f"    • {sig['currency']} {sig['signal']} ({sig['signal_strength']}) "
                           f"conf={sig['confidence']:.0%}  SL={sig['sl_pct']*100:.1f}% TP={sig['tp_pct']*100:.1f}%")
        else:
            if not bybit_test["ok"]:
                logger.error("  ❌ Bybit не доступен — ордера не могут быть выставлены!")
            else:
                from crypto_analysis.trading.bybit_executor import open_position as bybit_open_position
                from crypto_analysis.trading.telegram_notifier import notify_order_placed
                from crypto_analysis.trading.trade_journal import open_trade

                opened_count = 0
                for sig in signals_to_execute:
                    logger.info(f"\n  📤 Выставление ордера: {sig['signal']} {sig['currency']}...")

                    leverage = LEVERAGE_BY_STRENGTH.get(sig["signal_strength"], 1)
                    bybit_result = bybit_open_position(
                        currency=sig["currency"],
                        direction=sig["signal"],
                        sl_price=sig["sl_price"],
                        tp_price=sig["tp_price"],
                        order_size_usd=ORDER_SIZE_USD,
                        leverage=leverage,
                    )

                    if bybit_result:
                        actual_entry = bybit_result.get("entry_price", sig["current_price"])
                        actual_qty = bybit_result.get("qty", "?")
                        order_id = bybit_result.get("order_id", "?")
                        executed_orders.add((sig["currency"], sig["horizon"]))

                        logger.info(f"  ✅ Ордер выставлен: {sig['signal']} {sig['currency']} "
                                    f"@ {actual_entry} qty={actual_qty} "
                                    f"SL={sig['sl_pct']*100:.1f}% TP={sig['tp_pct']*100:.1f}%")

                        try:
                            open_trade(
                                currency=sig["currency"],
                                horizon=sig["horizon"],
                                direction=sig["signal"],
                                signal_strength=sig["signal_strength"],
                                confidence=sig["confidence"],
                                agreement_ratio=sig["pred"].get("agreement_ratio", 0),
                                adx_value=sig["adx_value"],
                                num_agreeing_models=sig["pred"].get("num_agreeing_models", 0),
                                entry_price=actual_entry,
                                entry_time=pd.Timestamp.now(),
                                sl_price=sig["sl_price"],
                                tp_price=sig["tp_price"],
                                sl_percent=sig["sl_pct"],
                                tp_percent=sig["tp_pct"],
                                market_regime=sig.get("regime", "unknown"),
                                atr_at_entry=sig["atr_value"] or 0,
                                volatility_at_entry=0,
                                is_paper=False,
                            )
                        except Exception as e:
                            logger.error(f"  Ошибка записи в журнал: {e}")

                        try:
                            notify_order_placed(
                                currency=sig["currency"],
                                horizon=sig["horizon"],
                                direction=sig["signal"],
                                signal_strength=sig["signal_strength"],
                                confidence=sig["confidence"],
                                entry_price=actual_entry,
                                sl_price=sig["sl_price"],
                                tp_price=sig["tp_price"],
                                sl_percent=sig["sl_pct"],
                                tp_percent=sig["tp_pct"],
                                qty=actual_qty,
                                order_size_usd=ORDER_SIZE_USD,
                                order_id=order_id,
                                adx_value=sig["adx_value"],
                                regime=sig.get("regime", "unknown"),
                            )
                        except Exception as e:
                            logger.error(f"  Ошибка Telegram: {e}")

                        opened_count += 1
                    else:
                        logger.error(f"  ❌ Не удалось выставить ордер {sig['signal']} {sig['currency']}")
                        try:
                            from crypto_analysis.trading.telegram_notifier import send_message as tg_send
                            tg_send(
                                f"⚠️ <b>Ордер не выставлен</b>\n\n"
                                f"Сигнал: {sig['signal']} {sig['currency']}/{sig['horizon']}\n"
                                f"Причина: ошибка Bybit API"
                            )
                        except Exception:
                            pass

                logger.info(f"\n  📊 Итого выставлено ордеров: {opened_count} из {len(signals_to_execute)}")

        for attempt in prediction_attempts:
            if (attempt["currency"], attempt["horizon"]) in executed_orders:
                attempt["order_placed"] = 1
        _save_prediction_attempts(prediction_attempts)
        if prediction_attempts:
            logger.info(f"  Записано попыток предиктов: {len(prediction_attempts)}")

        total_time = time.time() - start_time
        logger.info(f"\n✅ Завершено за {total_time:.1f}с")
