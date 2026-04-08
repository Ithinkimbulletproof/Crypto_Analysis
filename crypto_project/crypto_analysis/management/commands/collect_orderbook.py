"""
Django management command: collect_orderbook

Запускает WebSocket-коллектор orderbook (Bybit, depth 50).
Каждые 60 секунд агрегирует microstructure features и сохраняет в DB.
Работает бесконечно.

Использование:
    python manage.py collect_orderbook
    python manage.py collect_orderbook --pairs BTC/USDT,ETH/USDT
    python manage.py collect_orderbook --interval 30
"""
import signal
import sys

from django.conf import settings
from django.core.management.base import BaseCommand

from crypto_analysis.fetching.orderbook_collector import OrderbookCollector


class Command(BaseCommand):
    help = "Сбор orderbook microstructure features через Bybit WebSocket (бесконечный процесс)"

    def add_arguments(self, parser):
        parser.add_argument(
            "--pairs",
            type=str,
            default="",
            help="Пары через запятую. По умолчанию — CRYPTOPAIRS из .env",
        )
        parser.add_argument(
            "--interval",
            type=int,
            default=60,
            help="Интервал агрегации в секундах (default: 60)",
        )

    def handle(self, *args, **options):
        raw_pairs = options["pairs"]
        if raw_pairs:
            pairs = [p.strip() for p in raw_pairs.split(",") if p.strip()]
        else:
            pairs = list(settings.CRYPTOPAIRS)

        symbols = [p.replace("/", "").replace("_", "") for p in pairs]
        self.stdout.write(self.style.SUCCESS(
            f"Запуск orderbook коллектора для {len(symbols)} пар "
            f"(агрегация каждые {options['interval']}с)"
        ))

        collector = OrderbookCollector(
            symbols=symbols, aggregate_sec=options["interval"]
        )

        def _shutdown(signum, frame):
            self.stdout.write(self.style.WARNING("\nОстановка orderbook коллектора…"))
            collector.stop()
            sys.exit(0)

        signal.signal(signal.SIGINT, _shutdown)
        signal.signal(signal.SIGTERM, _shutdown)

        collector.start()
