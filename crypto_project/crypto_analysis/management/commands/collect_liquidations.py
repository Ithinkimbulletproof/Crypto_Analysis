"""
Django management command: collect_liquidations

Запускает WebSocket-коллектор ликвидаций Bybit для всех CRYPTOPAIRS.
Работает бесконечно (Ctrl+C для остановки).

Использование:
    python manage.py collect_liquidations
    python manage.py collect_liquidations --pairs BTC/USDT,ETH/USDT
    python manage.py collect_liquidations --batch 100
"""
import signal
import sys

from django.conf import settings
from django.core.management.base import BaseCommand

from crypto_analysis.fetching.liquidation_collector import LiquidationCollector


class Command(BaseCommand):
    help = "Сбор данных ликвидаций Bybit через WebSocket (бесконечный процесс)"

    def add_arguments(self, parser):
        parser.add_argument(
            "--pairs",
            type=str,
            default="",
            help="Пары через запятую (BTC/USDT,ETH/USDT). По умолчанию — все CRYPTOPAIRS из .env",
        )
        parser.add_argument(
            "--batch",
            type=int,
            default=50,
            help="Размер пакета для bulk-вставки в БД (default: 50)",
        )

    def handle(self, *args, **options):
        raw_pairs = options["pairs"]
        if raw_pairs:
            pairs = [p.strip() for p in raw_pairs.split(",") if p.strip()]
        else:
            pairs = list(settings.CRYPTOPAIRS)

        symbols = [p.replace("/", "").replace("_", "") for p in pairs]
        self.stdout.write(self.style.SUCCESS(
            f"Запуск коллектора ликвидаций для {len(symbols)} пар: {', '.join(symbols)}"
        ))

        collector = LiquidationCollector(symbols=symbols, batch_size=options["batch"])

        def _shutdown(signum, frame):
            self.stdout.write(self.style.WARNING("\nОстановка коллектора…"))
            collector.stop()
            sys.exit(0)

        signal.signal(signal.SIGINT, _shutdown)
        signal.signal(signal.SIGTERM, _shutdown)

        collector.start()
