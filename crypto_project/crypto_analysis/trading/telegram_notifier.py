"""
Telegram-уведомления для торговой системы.

Типы сообщений:
  1. Ордер выставлен — сигнал + все характеристики ордера
  2. Сделка закрыта — PnL, причина
  3. Мониторинг здоровья — алерт при деградации модели
  4. Heartbeat — если нет ордеров за 24ч, отчёт «система жива»

HOLD сигналы — без уведомлений.

Конфигурация через .env:
  TELEGRAM_BOT_TOKEN=...
  TELEGRAM_CHAT_ID=...
"""

import logging
from typing import Optional

from django.conf import settings

logger = logging.getLogger(__name__)

# Конфигурация — единый источник из Django settings
TELEGRAM_BOT_TOKEN = settings.TELEGRAM_BOT_TOKEN
TELEGRAM_CHAT_ID = settings.TELEGRAM_CHAT_ID

# Словари
REGIME_NAMES = {
    "trending_up": "Тренд вверх ↑",
    "trending_down": "Тренд вниз ↓",
    "ranging": "Боковик ↔",
    "volatile": "Высокая волат. ⚡",
    "transition": "Переходный 🔄",
}

STRENGTH_NAMES = {
    "weak": "Слабый (1 модель)",
    "strong": "Сильный (2 модели)",
    "very_strong": "Очень сильный (3 модели)",
}


def _is_configured() -> bool:
    """Проверить, настроен ли Telegram."""
    return bool(TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID)


async def _send_message_async(text: str, parse_mode: str = "HTML") -> bool:
    """Отправить сообщение через python-telegram-bot (async)."""
    if not _is_configured():
        logger.debug("[TG] Telegram не настроен, сообщение пропущено")
        return False

    try:
        from telegram import Bot
        bot = Bot(token=TELEGRAM_BOT_TOKEN)
        await bot.send_message(
            chat_id=TELEGRAM_CHAT_ID,
            text=text,
            parse_mode=parse_mode,
        )
        return True
    except Exception as e:
        logger.error(f"[TG] Ошибка отправки: {e}")
        return False


def send_message(text: str, parse_mode: str = "HTML") -> bool:
    """Синхронная обёртка для отправки сообщения."""
    if not _is_configured():
        logger.debug("[TG] Telegram не настроен, сообщение пропущено")
        return False

    try:
        import asyncio
        try:
            loop = asyncio.get_running_loop()
            loop.create_task(_send_message_async(text, parse_mode))
            return True
        except RuntimeError:
            return asyncio.run(_send_message_async(text, parse_mode))
    except ImportError:
        logger.warning(
            "[TG] python-telegram-bot не установлен. "
            "pip install python-telegram-bot"
        )
        return False
    except Exception as e:
        logger.error(f"[TG] Ошибка отправки: {e}")
        return False


# ============================================================
# 1. Сигнал → Ордер выставлен
# ============================================================

def notify_order_placed(
    currency: str,
    horizon: str,
    direction: str,
    signal_strength: str,
    confidence: float,
    entry_price: float,
    sl_price: float,
    tp_price: float,
    sl_percent: float,
    tp_percent: float,
    qty: str,
    order_size_usd: float,
    order_id: str,
    adx_value: float | None = None,
    regime: str | None = None,
    leverage: int = 1,
) -> bool:
    """Уведомление: получен сигнал → выставлен ордер."""
    emoji = "🟢" if direction == "LONG" else "🔴"
    strength_name = STRENGTH_NAMES.get(signal_strength, signal_strength)
    regime_name = REGIME_NAMES.get(regime, regime) if regime else "—"

    text = (
        f"{emoji} <b>СИГНАЛ → ОРДЕР: {direction}</b>\n"
        f"\n"
        f"<b>Валюта:</b> {currency}\n"
        f"<b>Горизонт:</b> {horizon}\n"
        f"<b>Сила сигнала:</b> {strength_name}\n"
        f"<b>Уверенность:</b> {confidence:.1%}\n"
    )
    if adx_value is not None:
        text += f"<b>ADX:</b> {adx_value:.1f}\n"
    text += (
        f"<b>Режим рынка:</b> {regime_name}\n"
        f"\n"
        f"💰 <b>Ордер:</b>\n"
        f"  Цена входа: {entry_price:.2f}\n"
        f"  Размер: ${order_size_usd:.0f} (qty={qty})\n"
        f"  Плечо: {leverage}x\n"
        f"  Стоп-лосс: {sl_price:.2f} ({sl_percent*100:.1f}%)\n"
        f"  Тейк-профит: {tp_price:.2f} ({tp_percent*100:.1f}%)\n"
        f"  Order ID: <code>{order_id}</code>\n"
    )

    return send_message(text)


# ============================================================
# 2. Сделка закрыта
# ============================================================

def notify_trade_closed(
    currency: str,
    direction: str,
    horizon: str,
    pnl_percent: float,
    exit_reason: str,
    bars_held: int,
    entry_price: float,
    exit_price: float,
) -> bool:
    """Уведомление о закрытой сделке."""
    is_win = pnl_percent > 0
    emoji = "✅" if is_win else "❌"
    pnl_sign = "+" if pnl_percent > 0 else ""

    reason_names = {
        "SL": "Стоп-лосс",
        "TP": "Тейк-профит",
        "TIMEOUT": "Таймаут",
    }
    reason_name = reason_names.get(exit_reason, exit_reason)

    text = (
        f"{emoji} <b>Сделка закрыта: {direction} {currency}</b>\n"
        f"\n"
        f"<b>PnL:</b> {pnl_sign}{pnl_percent:.2f}%\n"
        f"<b>Причина:</b> {reason_name}\n"
        f"<b>Удержание:</b> {bars_held} свечей\n"
        f"<b>Вход:</b> {entry_price:.2f} → <b>Выход:</b> {exit_price:.2f}\n"
    )

    return send_message(text)


# ============================================================
# 3. Мониторинг здоровья моделей
# ============================================================

def notify_health_alert(
    currency: str,
    horizon: str,
    degradation_score: float,
    alert_level: str,
    reason: str | None = None,
    retrain_recommended: bool = False,
) -> bool:
    """Алерт деградации модели."""
    if alert_level == "warning":
        emoji = "⚠️"
        title = "Модель деградирует"
    elif alert_level == "critical":
        emoji = "🚨"
        title = "Рекомендуется переобучение"
    elif alert_level == "stopped":
        emoji = "🛑"
        title = "Модель деградировала"
    else:
        return False  # Не отправляем для "ok"

    text = (
        f"{emoji} <b>{title}</b>\n"
        f"\n"
        f"<b>Модель:</b> {currency}/{horizon}\n"
        f"<b>Degradation:</b> {degradation_score:.2f}\n"
    )
    if reason:
        text += f"<b>Причина:</b> {reason}\n"
    if retrain_recommended:
        text += (
            f"\n🔧 Рекомендуется переобучение:\n"
            f"<code>python manage.py train_models {currency}</code>\n"
        )

    return send_message(text)


# ============================================================
# 4. Торговля приостановлена / возобновлена
# ============================================================

def notify_trading_paused(
    reason: str,
    degradation_details: dict | None = None,
) -> bool:
    """Уведомление: торговля остановлена из-за деградации модели."""
    text = (
        f"🛑 <b>ТОРГОВЛЯ ПРИОСТАНОВЛЕНА</b>\n"
        f"\n"
        f"<b>Причина:</b> {reason}\n"
    )
    if degradation_details:
        for key, val in degradation_details.items():
            text += f"  • {key}: degradation={val['score']:.2f}\n"
    text += (
        f"\n"
        f"<b>Что делать:</b>\n"
        f"1. Переобучить модели локально\n"
        f"2. Загрузить новые файлы моделей на сервер\n"
        f"3. Перезапустить live_monitor\n"
        f"\n"
        f"Система продолжит мониторинг открытых позиций, "
        f"но новые ордера НЕ будут выставляться."
    )
    return send_message(text)


def notify_trading_resumed(
    model_version: str,
    balance: str | None = None,
) -> bool:
    """Уведомление: торговля возобновлена после обновления моделей."""
    text = (
        f"✅ <b>ТОРГОВЛЯ ВОЗОБНОВЛЕНА</b>\n"
        f"\n"
        f"Обнаружены новые модели.\n"
        f"Версия: <code>{model_version}</code>\n"
    )
    if balance:
        text += f"Баланс: {balance}\n"
    text += f"\nСистема начинает торговать."
    return send_message(text)


# ============================================================
# 5. Heartbeat — система жива
# ============================================================

def notify_heartbeat(
    hours_since_last_order: float,
    open_positions: int,
    balance: str,
    cycle_count: int,
    regimes: dict | None = None,
) -> bool:
    """Отчёт: система работает, но сигналов нет."""
    regimes_text = ""
    if regimes:
        for cur, reg in regimes.items():
            reg_name = REGIME_NAMES.get(reg, reg)
            regimes_text += f"  {cur}: {reg_name}\n"

    text = (
        f"💚 <b>Система работает</b>\n"
        f"\n"
        f"Последний ордер: {hours_since_last_order:.0f}ч назад\n"
        f"Открытых позиций: {open_positions}\n"
        f"Баланс: {balance}\n"
        f"Циклов выполнено: {cycle_count}\n"
    )
    if regimes_text:
        text += f"\n<b>Режимы рынка:</b>\n{regimes_text}"

    return send_message(text)


# ============================================================
# 6. Периодический отчёт (каждые 6ч / при старте)
# ============================================================

def notify_bybit_both_keys_failed(errors: list) -> bool:
    """Уведомление: оба API-ключа Bybit не прошли, алгоритм останавливается."""
    text = (
        "🛑 <b>Bybit: оба ключа не прошли</b>\n\n"
        "Подключение к бирже недоступно. Алгоритм остановлен.\n\n"
        "<b>Причины:</b>\n"
    )
    for err in (errors or [])[:5]:
        text += f"  • {err}\n"
    return send_message(text)


def notify_status_report(
    balance_usdt: float,
    balance_available: float,
    open_positions: list,
    model_health: dict | None = None,
    cycle_count: int = 0,
    uptime_hours: float = 0,
    is_startup: bool = False,
) -> bool:
    """Статус-отчёт: баланс, позиции, здоровье моделей (в %)."""
    title = "🚀 Система запущена" if is_startup else "📊 Отчёт (каждые 6ч)"

    text = f"<b>{title}</b>\n\n"
    text += f"💰 <b>USDT баланс:</b> ${balance_usdt:.2f}\n"
    text += f"💰 <b>Доступно:</b> ${balance_available:.2f}\n"

    if open_positions:
        text += f"\n📂 <b>Открытые позиции ({len(open_positions)}):</b>\n"
        for pos in open_positions:
            text += f"  • {pos['currency']} {pos['direction']} @ {pos['entry_price']:.2f}\n"
    else:
        text += "\n📂 Открытых позиций нет\n"

    if model_health:
        text += "\n🏥 <b>Здоровье моделей:</b>\n"
        for name, val in model_health.items():
            if isinstance(val, dict):
                status = val.get("status", "ok")
                health_pct = val.get("health_pct")
                pct_str = f" {health_pct}%" if health_pct is not None else ""
            else:
                status = val
                pct_str = ""
            emoji = {"ok": "✅", "warning": "⚠️", "critical": "🚨", "stopped": "🛑"}.get(status, "❓")
            status_label = "" if status == "ok" else f" ({status})"
            text += f"  {emoji} {name}:{pct_str}{status_label}\n"
    else:
        text += "\n🏥 Модели: снимков здоровья нет (запусти performance_monitor для расчёта)\n"

    if cycle_count > 0:
        text += f"\n🔄 Циклов: {cycle_count} | Аптайм: {uptime_hours:.1f}ч\n"

    return send_message(text)
