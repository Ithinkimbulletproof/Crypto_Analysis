"""
Закрыть грид: отменить все лимитные ордера, продать инвентарь, отправить баланс в Telegram.

Работает сам по себе — монитор может быть включён или выключен.
Перед сном: python manage.py close_grid — и можно выключать ПК.
"""

from django.core.management.base import BaseCommand

from crypto_analysis.trading import telegram_notifier as tg
from crypto_analysis.trading.bybit_executor import (
    get_full_account_balance,
    get_session,
    sell_all_to_usdt,
)
from crypto_analysis.trading.grid_trading import close_all_grid_positions


def _format_breakdown(coins: list[dict]) -> str:
    """Строка разбивки по монетам для Telegram."""
    if not coins:
        return "—"
    lines = []
    for c in coins:
        coin = c.get("coin", "")
        wb = c.get("wallet_balance") or 0
        uv = c.get("usd_value") or 0
        if coin and (wb > 0 or uv > 0):
            lines.append(f"  • {coin}: {wb:.6g} (${uv:.2f})")
    return "\n".join(lines) if lines else "—"


class Command(BaseCommand):
    help = (
        "Закрыть грид (ордера + инвентарь), продать все монеты в USDT, показать баланс в Telegram."
    )

    def handle(self, *args, **options):
        if not get_session():
            self.stdout.write(self.style.ERROR("Нет сессии Bybit. Проверь .env (API ключи)."))
            return

        gr_closed = close_all_grid_positions()
        # Баланс и разбивка по монетам до продажи
        balance = get_full_account_balance()
        bal_total = balance.get("total", 0) if balance else 0
        bal_avail = balance.get("available", 0) if balance else 0
        coins = balance.get("coins", []) if balance else []
        breakdown = _format_breakdown(coins)

        # Продать все монеты (кроме USDT) в USDT
        sold = sell_all_to_usdt()
        if sold:
            self.stdout.write(self.style.SUCCESS(f"Продано в USDT: {', '.join(sold)}"))

        # Итоговый баланс после продажи
        balance_after = get_full_account_balance()
        total_after = balance_after.get("total", 0) if balance_after else bal_total
        avail_after = balance_after.get("available", 0) if balance_after else bal_avail
        coins_after = balance_after.get("coins", []) if balance_after else []
        breakdown_after = _format_breakdown(coins_after)

        # Текст для Telegram
        parts = ["🛑 <b>Грид остановлен</b>\n"]
        if gr_closed:
            parts.append(f"Закрыто пар: {', '.join(gr_closed)}\n")
        else:
            parts.append("Активного грида не было.\n")
        parts.append("<b>До продажи (по монетам):</b>\n")
        parts.append(breakdown)
        parts.append("\n\n")
        if sold:
            parts.append(f"<b>Продано в USDT:</b> {', '.join(sold)}\n\n")
        parts.append("<b>После (по монетам):</b>\n")
        parts.append(breakdown_after)
        parts.append(f"\n\n💰 Итого: ${total_after:.2f} (доступно ${avail_after:.2f})")

        if gr_closed:
            self.stdout.write(self.style.SUCCESS(f"Грид закрыт: {', '.join(gr_closed)}"))
        else:
            self.stdout.write("Активного грида не было.")
        tg.send_message("".join(parts))
        self.stdout.write(
            self.style.SUCCESS(
                f"Баланс: ${total_after:.2f} (доступно ${avail_after:.2f}). "
                "Уведомление в Telegram отправлено."
            )
        )
