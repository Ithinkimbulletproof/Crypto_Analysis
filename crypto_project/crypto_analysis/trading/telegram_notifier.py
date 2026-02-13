"""
Telegram-уведомления для торговой системы.

Типы сообщений:
  1. Сигнал на вход (LONG/SHORT)
  2. Сделка закрыта (PnL, причина)
  3. Ежедневный отчёт (WR, PnL, drawdown, здоровье)
  4. Алерт деградации (degradation_score пересёк порог)
  5. Смена режима (новый режим, рекомендации)
  6. Рекомендация переобучения

Конфигурация через .env:
  TELEGRAM_BOT_TOKEN=...
  TELEGRAM_CHAT_ID=...
"""

import logging
import os
from datetime import datetime
from typing import Optional

logger = logging.getLogger(__name__)

# Конфигурация
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

# Эмодзи для сообщений
EMOJI = {
    "signal_long": "\U0001F7E2",      # Зелёный круг
    "signal_short": "\U0001F534",      # Красный круг
    "closed_win": "\U00002705",        # Галочка
    "closed_loss": "\U0000274C",       # Крестик
    "report": "\U0001F4CA",            # Диаграмма
    "warning": "\U000026A0",           # Предупреждение
    "critical": "\U0001F6A8",          # Сирена
    "stop": "\U0001F6D1",             # Стоп
    "regime": "\U0001F300",            # Циклон
    "retrain": "\U0001F527",           # Гаечный ключ
    "rocket": "\U0001F680",            # Ракета
    "money": "\U0001F4B0",             # Мешок денег
    "chart_up": "\U0001F4C8",          # Графит вверх
    "chart_down": "\U0001F4C9",        # График вниз
}

REGIME_NAMES = {
    "trending_up": "Тренд вверх",
    "trending_down": "Тренд вниз",
    "ranging": "Боковик",
    "volatile": "Высокая волатильность",
    "transition": "Переходный",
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
            # Если уже в async контексте, создаём задачу
            loop.create_task(_send_message_async(text, parse_mode))
            return True
        except RuntimeError:
            # Нет запущенного event loop — создаём новый
            return asyncio.run(_send_message_async(text, parse_mode))
    except ImportError:
        logger.warning("[TG] python-telegram-bot не установлен. pip install python-telegram-bot")
        return False
    except Exception as e:
        logger.error(f"[TG] Ошибка отправки: {e}")
        return False


# ============================================================
# Форматирование сообщений
# ============================================================

def notify_signal(
    currency: str,
    horizon: str,
    direction: str,
    signal_strength: str,
    confidence: float,
    sl_percent: float,
    tp_percent: float,
    entry_price: float,
    adx_value: float | None = None,
    regime: str | None = None,
) -> bool:
    """Уведомление о новом сигнале на вход."""
    emoji = EMOJI["signal_long"] if direction == "LONG" else EMOJI["signal_short"]
    strength_name = STRENGTH_NAMES.get(signal_strength, signal_strength)
    regime_name = REGIME_NAMES.get(regime, regime) if regime else "—"

    text = (
        f"{emoji} <b>СИГНАЛ: {direction}</b>\n"
        f"\n"
        f"<b>Валюта:</b> {currency}\n"
        f"<b>Горизонт:</b> {horizon}\n"
        f"<b>Сила:</b> {strength_name}\n"
        f"<b>Уверенность:</b> {confidence:.1%}\n"
        f"<b>Цена входа:</b> {entry_price:.2f}\n"
        f"\n"
        f"{EMOJI['money']} <b>Параметры:</b>\n"
        f"  Стоп-лосс: {sl_percent*100:.1f}%\n"
        f"  Тейк-профит: {tp_percent*100:.1f}%\n"
    )
    if adx_value is not None:
        text += f"  ADX: {adx_value:.1f}\n"
    text += f"  Режим: {regime_name}\n"

    return send_message(text)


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
    emoji = EMOJI["closed_win"] if is_win else EMOJI["closed_loss"]
    pnl_sign = "+" if pnl_percent > 0 else ""

    reason_names = {
        "SL": "Стоп-лосс",
        "TP": "Тейк-профит",
        "TIMEOUT": "Таймаут",
        "MANUAL": "Ручное",
        "SIGNAL": "Обратный сигнал",
    }
    reason_name = reason_names.get(exit_reason, exit_reason)

    text = (
        f"{emoji} <b>Сделка закрыта: {direction}</b>\n"
        f"\n"
        f"<b>Валюта:</b> {currency} ({horizon})\n"
        f"<b>PnL:</b> {pnl_sign}{pnl_percent:.2f}%\n"
        f"<b>Причина:</b> {reason_name}\n"
        f"<b>Удержание:</b> {bars_held} свечей\n"
        f"<b>Вход:</b> {entry_price:.2f} → <b>Выход:</b> {exit_price:.2f}\n"
    )

    return send_message(text)


def notify_daily_report(
    currency: str,
    win_rate_24h: float | None,
    win_rate_7d: float | None,
    total_pnl_24h: float | None,
    total_pnl_7d: float | None,
    trades_count_24h: int,
    max_drawdown_7d: float | None,
    degradation_score: float,
    regime: str | None = None,
) -> bool:
    """Ежедневный отчёт."""
    regime_name = REGIME_NAMES.get(regime, regime) if regime else "—"

    # Иконка в зависимости от PnL
    if total_pnl_24h is not None:
        pnl_emoji = EMOJI["chart_up"] if total_pnl_24h > 0 else EMOJI["chart_down"]
    else:
        pnl_emoji = EMOJI["report"]

    # Форматирование
    wr_24h = f"{win_rate_24h:.0%}" if win_rate_24h is not None else "—"
    wr_7d = f"{win_rate_7d:.0%}" if win_rate_7d is not None else "—"
    pnl_24h = f"{total_pnl_24h:+.2f}%" if total_pnl_24h is not None else "—"
    pnl_7d = f"{total_pnl_7d:+.2f}%" if total_pnl_7d is not None else "—"
    dd_7d = f"{max_drawdown_7d:.1f}%" if max_drawdown_7d is not None else "—"

    # Здоровье модели
    if degradation_score < 0.3:
        health_emoji = "\U00002705"
        health_text = "OK"
    elif degradation_score < 0.5:
        health_emoji = EMOJI["warning"]
        health_text = "Внимание"
    elif degradation_score < 0.7:
        health_emoji = EMOJI["critical"]
        health_text = "Переобучение!"
    else:
        health_emoji = EMOJI["stop"]
        health_text = "СТОП"

    text = (
        f"{EMOJI['report']} <b>Ежедневный отчёт: {currency}</b>\n"
        f"\n"
        f"{pnl_emoji} <b>Результаты:</b>\n"
        f"  PnL 24ч: {pnl_24h}\n"
        f"  PnL 7д:  {pnl_7d}\n"
        f"  WR 24ч:  {wr_24h}\n"
        f"  WR 7д:   {wr_7d}\n"
        f"  Сделок за 24ч: {trades_count_24h}\n"
        f"\n"
        f"  Drawdown 7д: {dd_7d}\n"
        f"  Режим: {regime_name}\n"
        f"\n"
        f"{health_emoji} <b>Здоровье моделей:</b> {health_text} ({degradation_score:.2f})\n"
    )

    return send_message(text)


def notify_degradation_alert(
    currency: str,
    horizon: str,
    degradation_score: float,
    alert_level: str,
    reason: str | None = None,
    retrain_recommended: bool = False,
    stop_trading: bool = False,
) -> bool:
    """Алерт деградации модели."""
    if alert_level == "warning":
        emoji = EMOJI["warning"]
        title = "ВНИМАНИЕ: модель деградирует"
    elif alert_level == "critical":
        emoji = EMOJI["critical"]
        title = "РЕКОМЕНДУЕТСЯ ПЕРЕОБУЧЕНИЕ"
    elif alert_level == "stopped":
        emoji = EMOJI["stop"]
        title = "СТОП: модель деградировала"
    else:
        return False  # Не отправляем для "ok"

    text = (
        f"{emoji} <b>{title}</b>\n"
        f"\n"
        f"<b>Модель:</b> {currency}/{horizon}\n"
        f"<b>Degradation Score:</b> {degradation_score:.2f}\n"
    )
    if reason:
        text += f"<b>Причина:</b> {reason}\n"
    if retrain_recommended:
        text += f"\n{EMOJI['retrain']} Рекомендуется переобучение моделей\n"
    if stop_trading:
        text += f"\n{EMOJI['stop']} Торговля по этой модели приостановлена\n"

    return send_message(text)


def notify_regime_change(
    currency: str,
    old_regime: str | None,
    new_regime: str,
    confidence: float,
    signals: dict | None = None,
) -> bool:
    """Уведомление о смене рыночного режима."""
    old_name = REGIME_NAMES.get(old_regime, old_regime) if old_regime else "—"
    new_name = REGIME_NAMES.get(new_regime, new_regime)

    text = (
        f"{EMOJI['regime']} <b>Смена режима: {currency}</b>\n"
        f"\n"
        f"<b>Было:</b> {old_name}\n"
        f"<b>Стало:</b> {new_name}\n"
        f"<b>Уверенность:</b> {confidence:.0%}\n"
    )

    if signals:
        text += f"\n<b>Сигналы:</b>\n"
        text += f"  Окно режимов: {'Да' if signals.get('window_based') else 'Нет'}\n"
        text += f"  CUSUM: {'Да' if signals.get('cusum') else 'Нет'}\n"
        text += f"  Волатильность: {'Да' if signals.get('volatility') else 'Нет'}\n"

    # Рекомендации по режиму
    recommendations = {
        "volatile": "Рекомендуется сузить SL/TP, уменьшить размер позиции",
        "ranging": "Осторожно: боковик плох для трендовых стратегий",
        "trending_up": "Приоритет LONG сигналам",
        "trending_down": "Приоритет SHORT сигналам",
        "transition": "Рекомендуется воздержаться от новых сделок",
    }
    rec = recommendations.get(new_regime)
    if rec:
        text += f"\n<b>Рекомендация:</b> {rec}\n"

    return send_message(text)


def notify_retrain_needed(
    currency: str,
    horizons: list[str],
    reason: str,
    degradation_score: float,
) -> bool:
    """Рекомендация к переобучению моделей."""
    horizons_str = ", ".join(horizons)

    text = (
        f"{EMOJI['retrain']} <b>Требуется переобучение</b>\n"
        f"\n"
        f"<b>Валюта:</b> {currency}\n"
        f"<b>Горизонты:</b> {horizons_str}\n"
        f"<b>Degradation:</b> {degradation_score:.2f}\n"
        f"<b>Причина:</b> {reason}\n"
        f"\n"
        f"Команда:\n"
        f"<code>python manage.py train_models {currency}</code>\n"
    )

    return send_message(text)
