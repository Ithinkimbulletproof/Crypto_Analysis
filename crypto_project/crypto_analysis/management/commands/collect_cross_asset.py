"""
Django management command: collect_cross_asset

Периодический сбор macro / cross-asset данных:
- BTC dominance (CoinGecko free)
- ETH/BTC ratio (CCXT)
- DXY, VIX, S&P500, Gold, US10Y (yfinance)

Использование:
    python manage.py collect_cross_asset
    python manage.py collect_cross_asset --loop --interval 30
"""
import signal
import sys

from django.core.management.base import BaseCommand

from crypto_analysis.fetching.cross_asset_collector import (
    collect_cross_asset_snapshot,
    collect_cross_asset_loop,
    backfill_cross_asset,
)


class Command(BaseCommand):
    help = "Сбор macro/cross-asset данных (BTC.D, DXY, VIX, SPX, Gold, US10Y)"

    def add_arguments(self, parser):
        parser.add_argument(
            "--loop",
            action="store_true",
            help="Работать в бесконечном цикле",
        )
        parser.add_argument(
            "--interval",
            type=int,
            default=30,
            help="Интервал в минутах (default: 30)",
        )
        parser.add_argument(
            "--backfill-only",
            action="store_true",
            help="Только backfill пропущенных данных и выход",
        )

    def handle(self, *args, **options):
        def _shutdown(signum, frame):
            self.stdout.write(self.style.WARNING("\nОстановка..."))
            sys.exit(0)

        signal.signal(signal.SIGINT, _shutdown)
        signal.signal(signal.SIGTERM, _shutdown)

        if options["backfill_only"]:
            self.stdout.write("Backfill cross-asset данных...")
            n = backfill_cross_asset()
            self.stdout.write(self.style.SUCCESS(f"Backfill: +{n} записей"))
            return

        if options["loop"]:
            self.stdout.write(self.style.SUCCESS(
                f"Запуск cross-asset коллектора (loop, каждые {options['interval']} мин)"
            ))
            collect_cross_asset_loop(interval_min=options["interval"])
        else:
            self.stdout.write("Одноразовый сбор cross-asset данных...")
            result = collect_cross_asset_snapshot()
            if result:
                self.stdout.write(self.style.SUCCESS(f"Сохранено: {result}"))
            else:
                self.stdout.write(self.style.WARNING("Данные не получены"))
