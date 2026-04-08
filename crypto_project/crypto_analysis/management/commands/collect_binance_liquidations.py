"""
Django management command: collect_binance_liquidations

Запускает WebSocket-коллектор ликвидаций Binance Futures.
Работает бесконечно параллельно с Bybit-коллектором (collect_liquidations).

Использование:
    python manage.py collect_binance_liquidations
    python manage.py collect_binance_liquidations --pairs BTC/USDT,ETH/USDT
    python manage.py collect_binance_liquidations --all
    python manage.py collect_binance_liquidations --batch 100
"""
import signal
import sys

from django.conf import settings
from django.core.management.base import BaseCommand

from crypto_analysis.fetching.binance_liquidation_collector import BinanceLiquidationCollector


class Command(BaseCommand):
    help = "Сбор ликвидаций Binance Futures через WebSocket (бесконечный процесс)"

    def add_arguments(self, parser):
        parser.add_argument(
            "--pairs",
            type=str,
            default="",
            help="Пары через запятую (BTC/USDT,ETH/USDT). По умолчанию — SIGNAL_PAIRS.",
        )
        parser.add_argument(
            "--all",
            action="store_true",
            help="Собирать ликвидации по ВСЕМ символам Binance (без фильтра).",
        )
        parser.add_argument(
            "--batch",
            type=int,
            default=50,
            help="Размер пакета для bulk-вставки в БД (default: 50)",
        )

    def handle(self, *args, **options):
        if options["all"]:
            symbols = None
            self.stdout.write(self.style.SUCCESS(
                "Запуск Binance коллектора для ВСЕХ символов"
            ))
        else:
            raw_pairs = options["pairs"]
            if raw_pairs:
                pairs = [p.strip() for p in raw_pairs.split(",") if p.strip()]
            else:
                pairs = list(settings.CRYPTOPAIRS)

            symbols = [p.replace("/", "").replace("_", "").upper() for p in pairs]
            self.stdout.write(self.style.SUCCESS(
                f"Запуск Binance коллектора для {len(symbols)} пар: {', '.join(symbols)}"
            ))

        collector = BinanceLiquidationCollector(
            symbols=symbols, batch_size=options["batch"]
        )

        def _shutdown(signum, frame):
            self.stdout.write(self.style.WARNING("\nОстановка Binance коллектора…"))
            collector.stop()
            sys.exit(0)

        signal.signal(signal.SIGINT, _shutdown)
        signal.signal(signal.SIGTERM, _shutdown)

        collector.start()
