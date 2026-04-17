"""
Django management command: collect_trades.

Запускает WebSocket-коллектор raw trades (Bybit publicTrade) для SIGNAL_PAIRS.
Работает бесконечно. Flush per-minute агрегатов в TradeAggregate + dollar bars
в DollarBar каждые ~30 секунд.

Использование:
    python manage.py collect_trades
    python manage.py collect_trades --pairs BTC/USDT,ETH/USDT
"""
import signal
import sys

from django.conf import settings
from django.core.management.base import BaseCommand

from crypto_analysis.fetching.trades_collector import TradesCollector


class Command(BaseCommand):
    help = "Сбор raw trades (Bybit) с агрегацией в TradeAggregate + DollarBar"

    def add_arguments(self, parser):
        parser.add_argument(
            "--pairs",
            type=str,
            default="",
            help="Пары через запятую. По умолчанию — CRYPTOPAIRS (все монеты для ML)",
        )
        parser.add_argument(
            "--signal-only",
            action="store_true",
            help="Собирать только SIGNAL_PAIRS (меньше WS-трафика, для live-режима)",
        )

    def handle(self, *args, **options):
        raw = options["pairs"]
        if raw:
            pairs = [p.strip() for p in raw.split(",") if p.strip()]
        elif options.get("signal_only"):
            pairs = list(getattr(settings, "SIGNAL_PAIRS", []) or settings.CRYPTOPAIRS)
        else:
            # По умолчанию собираем raw trades по ВСЕМ парам CRYPTOPAIRS,
            # т.к. для ML нужны order-flow / whale / VPIN фичи на всех монетах.
            pairs = list(settings.CRYPTOPAIRS)

        symbols = [p.replace("/", "").replace("_", "") for p in pairs]
        self.stdout.write(self.style.SUCCESS(
            f"Запуск TradesCollector для {len(symbols)} пар: {', '.join(symbols)}"
        ))

        collector = TradesCollector(symbols=symbols)

        def _shutdown(signum, frame):
            self.stdout.write(self.style.WARNING("\nОстановка TradesCollector…"))
            collector.stop()
            sys.exit(0)

        signal.signal(signal.SIGINT, _shutdown)
        signal.signal(signal.SIGTERM, _shutdown)

        collector.start()
