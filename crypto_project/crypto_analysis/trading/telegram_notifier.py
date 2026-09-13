"""
Telegram-уведомления для торговой системы.

Типы сообщений:
  1. Старт системы
  2. Heartbeat (каждые 6ч)
  3. Ордер выставлен
  4. Сделка закрыта
  5. Фоновая стратегия — что запущено и почему
  6. Здоровье моделей — алерт при деградации
  7. Bybit недоступен
  8. Торговля остановлена / возобновлена
"""

import logging
import os

from django.conf import settings

from crypto_analysis.trading.strategy_config import env_bool
from crypto_analysis.trading.strategy_utils import format_price

logger = logging.getLogger(__name__)

# Канал включается переменной окружения, как остальные флаги проекта.
# Раньше здесь стояло жёсткое False, из-за чего молчали все алерты
# («оба ключа Bybit не прошли», «торговля приостановлена», деградация моделей),
# а диагностика при этом жаловалась на отсутствие токена в .env.
TELEGRAM_ENABLED = env_bool("TELEGRAM_ENABLED", False)


def _credentials() -> tuple[str, str]:
    """Токен и chat_id из Django settings (читаются при каждом вызове)."""
    return (
        getattr(settings, "TELEGRAM_BOT_TOKEN", "") or "",
        str(getattr(settings, "TELEGRAM_CHAT_ID", "") or ""),
    )


def is_configured() -> bool:
    """Канал включён флагом И есть токен с chat_id."""
    if not TELEGRAM_ENABLED:
        return False
    token, chat_id = _credentials()
    return bool(token and chat_id)


def has_credentials() -> bool:
    """Есть ли токен и chat_id (независимо от флага TELEGRAM_ENABLED).

    Нужна диагностике, чтобы отличить «выключен флагом» от «нет токена».
    """
    token, chat_id = _credentials()
    return bool(token and chat_id)


# Историческое приватное имя: импортируется из make_predictions.
_is_configured = is_configured


async def _send_message_async(text: str, parse_mode: str = "HTML") -> bool:
    if not is_configured():
        return False
    import asyncio

    from telegram import Bot

    token, chat_id = _credentials()
    try:
        from telegram.request import HTTPXRequest

        connect_timeout = float(os.getenv("TELEGRAM_CONNECT_TIMEOUT", "20.0"))
        read_timeout = float(os.getenv("TELEGRAM_READ_TIMEOUT", "60.0"))
        write_timeout = float(os.getenv("TELEGRAM_WRITE_TIMEOUT", "60.0"))
        request = HTTPXRequest(
            connect_timeout=connect_timeout,
            read_timeout=read_timeout,
            write_timeout=write_timeout,
        )
        bot = Bot(token=token, request=request)
    except ImportError:
        bot = Bot(token=token)
    for attempt in range(3):
        try:
            await bot.send_message(
                chat_id=chat_id,
                text=text,
                parse_mode=parse_mode,
            )
            return True
        except Exception as e:
            err_name = type(e).__name__.lower()
            msg = str(e).lower()
            is_timeout = "timeout" in err_name or "timed out" in msg
            if attempt < 2 and is_timeout:
                await asyncio.sleep(2.0 * (attempt + 1))
                continue
            logger.error(
                "[TG] Ошибка отправки "
                f"(attempt {attempt + 1}/3, timeout={is_timeout}, type={type(e).__name__}): {e}"
            )
            return False
    return False


# Ссылки на фоновые задачи отправки: без них задача может быть собрана GC
# до завершения (asyncio хранит только слабые ссылки).
_pending_sends: set = set()


def send_message(text: str, parse_mode: str = "HTML") -> bool:
    if not is_configured():
        return False
    try:
        import asyncio

        try:
            loop = asyncio.get_running_loop()
            task = loop.create_task(_send_message_async(text, parse_mode))
            _pending_sends.add(task)
            task.add_done_callback(_pending_sends.discard)
            return True
        except RuntimeError:
            return asyncio.run(_send_message_async(text, parse_mode))
    except ImportError:
        logger.warning("[TG] python-telegram-bot не установлен")
        return False
    except Exception as e:
        logger.error(f"[TG] Ошибка отправки: {e}")
        return False


# ============================================================
# 1. Старт системы
# ============================================================


def notify_startup(
    balance_usdt: float,
    balance_available: float,
    open_positions: int,
    signal_pairs: list[str],
    all_pairs: list[str],
    model_health: dict | None = None,
) -> bool:
    """
    Стартовое сообщение:
    Система запущена
    - Баланс: <$>
    - Сигнальные пары: <кол-во> ✅/⚠️
    - Фоновые пары: <кол-во> ✅/⚠️
    Если есть просадки — ниже списком.
    """
    sig_count = len(signal_pairs)
    bg_count = len(all_pairs)

    ok_icon = "✅"
    warn_icon = "⚠️"

    # Разбор здоровья моделей: какие в warning/critical
    warning_models: list[str] = []
    critical_models: list[str] = []

    if model_health:
        for name, info in model_health.items():
            status = info.get("status") if isinstance(info, dict) else str(info)

            if status == "warning":
                warning_models.append(name)
            elif status in ("critical", "stopped"):
                critical_models.append(name)

    # Иконки по здоровью
    sig_icon = ok_icon
    bg_icon = ok_icon

    if warning_models or critical_models:
        sig_icon = warn_icon
        bg_icon = warn_icon

    lines = [
        "🚀 <b>Система запущена</b>",
        f"💰 Баланс: ${balance_usdt:.2f}",
        f"📡 Сигнальные пары: {sig_count} {sig_icon}",
        f"🌊 Фоновые пары: {bg_count} {bg_icon}",
    ]

    if warning_models or critical_models:
        lines.append("")
        lines.append("<b>Модели с просадкой:</b>")
        if warning_models:
            lines.append("Жёлтая зона:")
            lines.extend(f"• {name}" for name in sorted(warning_models))
        if critical_models:
            lines.append("Красная зона:")
            lines.extend(f"• {name}" for name in sorted(critical_models))

    text = "\n".join(lines)
    return send_message(text)


# ============================================================
# 2. Heartbeat (каждые 6ч)
# ============================================================


def notify_heartbeat(
    balance_usdt: float,
    balance_available: float,
    open_positions: int,
    cycle_count: int,
    uptime_hours: float,
    model_health: dict | None = None,
) -> bool:
    text = (
        f"🫀 <b>Heartbeat</b>\n\n"
        f"💰 Баланс: ${balance_usdt:.2f} (доступно ${balance_available:.2f})\n"
        f"📂 Открытых позиций: {open_positions}\n"
        f"⚙️ Циклов: {cycle_count} | Аптайм: {uptime_hours:.1f}ч"
    )
    if model_health:
        text += "\n\nЗдоровье моделей:"
        for name, val in model_health.items():
            if isinstance(val, dict):
                status = val.get("status", "ok")
                pct = val.get("health_pct")
                pct_str = f" {pct}%" if pct is not None else ""
            else:
                status = val
                pct_str = ""
            icon = {"ok": "ok", "warning": "warn", "critical": "CRIT", "stopped": "STOP"}.get(
                status, "?"
            )
            text += f"\n  {name}:{pct_str} [{icon}]"
    return send_message(text)


# ============================================================
# 3. Ордер выставлен
# ============================================================


def notify_order_placed(
    currency: str,
    direction: str,
    entry_price: float,
    sl_price: float,
    tp_price: float,
    sl_percent: float,
    tp_percent: float,
    leverage: int = 1,
    order_size_usd: float = 0,
    confidence: float = 0,
    # unused kwargs for backward compat
    **kwargs,
) -> bool:
    # Немного украшений, но без лишней воды
    dir_emoji = "🟢 LONG" if direction == "LONG" else "🔴 SHORT"
    strength_emoji = "💪"  # сейчас входим только по very_strong

    text = (
        f"{strength_emoji} <b>{dir_emoji} {currency}</b>\n\n"
        f"💰 Вход: {format_price(entry_price)}\n"
        f"🛑 SL: {format_price(sl_price)} ({sl_percent * 100:.1f}%)\n"
        f"🎯 TP: {format_price(tp_price)} ({tp_percent * 100:.1f}%)\n"
        f"📊 Размер: ${order_size_usd:.0f} x{leverage}\n"
        f"🔍 Уверенность: {confidence:.0%}"
    )
    return send_message(text)


# ============================================================
# 4. Сделка закрыта
# ============================================================


def notify_trade_closed(
    currency: str,
    direction: str,
    pnl_percent: float,
    exit_reason: str,
    bars_held: int,
    entry_price: float,
    exit_price: float,
    # unused kwargs for backward compat
    **kwargs,
) -> bool:
    emoji = "✅" if pnl_percent > 0 else "❌"
    reason_map = {"SL": "SL", "TP": "TP", "TRAILING": "Trail", "TIMEOUT": "Timeout"}
    reason = reason_map.get(exit_reason, exit_reason)

    dir_emoji = "🟢 LONG" if direction == "LONG" else "🔴 SHORT"

    text = (
        f"{emoji} <b>Закрыта: {dir_emoji} {currency}</b>\n\n"
        f"💹 PnL: {pnl_percent:+.2f}%\n"
        f"📌 Причина: {reason}\n"
        f"💰 Вход: {format_price(entry_price)} → Выход: {format_price(exit_price)}\n"
        f"⏱ Удержание: {bars_held} свечей"
    )
    return send_message(text)


# ============================================================
# 4.1 Trailing stop обновлён
# ============================================================


def notify_trailing_update(
    currency: str,
    direction: str,
    old_sl: float,
    new_sl: float,
    lock: float,
    progress: float,
) -> bool:
    """
    Короткое уведомление при срабатывании кастомного trailing-стопа.
    """
    dir_emoji = "🟢 LONG" if direction == "LONG" else "🔴 SHORT"
    text = (
        f"🔁 <b>Trailing обновлён</b>\n"
        f"{dir_emoji} {currency}\n"
        f"SL: {format_price(old_sl)} → {format_price(new_sl)}\n"
        f"Lock: {lock:.0%} | Progress: {progress:.1%}"
    )
    return send_message(text)


# ============================================================
# 5. Фоновая стратегия
# ============================================================


def notify_background_strategy(
    strategy: str,
    details: str,
) -> bool:
    text = f"🧩 <b>Фон: {strategy}</b>\n\n{details}"
    return send_message(text)


# ============================================================
# 6. Здоровье моделей
# ============================================================


def notify_health_alert(
    currency: str,
    horizon: str,
    degradation_score: float,
    alert_level: str,
    reason: str | None = None,
    retrain_recommended: bool = False,
) -> bool:
    if alert_level == "ok":
        return False

    level_map = {
        "warning": ("⚠️", "Деградация"),
        "critical": ("🛑", "Критично"),
        "stopped": ("⏹", "Остановлена"),
    }
    icon, title = level_map.get(alert_level, ("❓", alert_level))

    text = f"{icon} <b>{title}: {currency}/{horizon}</b>\n\n📉 Score: {degradation_score:.2f}"
    if reason:
        text += f"\n{reason}"
    if retrain_recommended:
        text += "\n\nНужно переобучение"
    return send_message(text)


# ============================================================
# 7. Bybit недоступен
# ============================================================


def notify_bybit_both_keys_failed(errors: list) -> bool:
    parts = "\n".join(f"  {e}" for e in (errors or [])[:5])
    text = f"🛑 <b>Bybit: оба ключа не прошли</b>\n\nАлгоритм остановлен.\n{parts}"
    return send_message(text)


# ============================================================
# 8. Торговля остановлена / возобновлена
# ============================================================


def notify_trading_paused(reason: str, degradation_details: dict | None = None) -> bool:
    text = f"⏸ <b>Торговля приостановлена</b>\n\n{reason}"
    if degradation_details:
        for key, val in degradation_details.items():
            text += f"\n  {key}: {val['score']:.2f}"
    return send_message(text)


def notify_trading_resumed(model_version: str, balance: str | None = None) -> bool:
    text = f"▶️ <b>Торговля возобновлена</b>\n\nВерсия: {model_version}"
    if balance:
        text += f"\nБаланс: {balance}"
    return send_message(text)


# ============================================================
# Legacy aliases (backward compat)
# ============================================================


def notify_status_report(**kwargs) -> bool:
    """Перенаправляем старые вызовы в heartbeat или startup."""
    if kwargs.get("is_startup"):
        return notify_startup(
            balance_usdt=kwargs.get("balance_usdt", 0),
            balance_available=kwargs.get("balance_available", 0),
            open_positions=len(kwargs.get("open_positions", [])),
            signal_pairs=list(settings.SIGNAL_PAIRS),
            all_pairs=list(settings.CRYPTOPAIRS),
        )
    return notify_heartbeat(
        balance_usdt=kwargs.get("balance_usdt", 0),
        balance_available=kwargs.get("balance_available", 0),
        open_positions=len(kwargs.get("open_positions", [])),
        cycle_count=kwargs.get("cycle_count", 0),
        uptime_hours=kwargs.get("uptime_hours", 0),
        model_health=kwargs.get("model_health"),
    )
