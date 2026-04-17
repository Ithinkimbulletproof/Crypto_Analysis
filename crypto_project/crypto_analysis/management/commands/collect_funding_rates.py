"""
Django management command: collect_funding_rates.

Собирает точные funding rates с Bybit / Binance / OKX, включая predicted rate
на следующий цикл. Пишется в FundingRatePrecise.

Использование:
    python manage.py collect_funding_rates
    python manage.py collect_funding_rates --loop --interval 30
    python manage.py collect_funding_rates --pairs BTC/USDT,ETH/USDT
"""
import signal
import sys
import time

from django.conf import settings
from django.core.management.base import BaseCommand

from crypto_analysis.fetching.funding_rate_collector import collect_funding_rates


class Command(BaseCommand):
    help = "Сбор точных funding rates (Bybit+Binance+OKX) → FundingRatePrecise"

    def add_arguments(self, parser):
        parser.add_argument("--pairs", type=str, default="")
        parser.add_argument("--loop", action="store_true")
        parser.add_argument("--interval", type=int, default=30,
                            help="Интервал минут (default 30)")

    def handle(self, *args, **options):
        raw = options["pairs"]
        if raw:
            pairs = [p.strip() for p in raw.split(",") if p.strip()]
        else:
            pairs = list(settings.CRYPTOPAIRS)

        loop = options["loop"]
        interval_sec = options["interval"] * 60
        running = True

        def _shutdown(signum, frame):
            nonlocal running
            self.stdout.write(self.style.WARNING("\nОстановка…"))
            running = False
            sys.exit(0)

        signal.signal(signal.SIGINT, _shutdown)
        signal.signal(signal.SIGTERM, _shutdown)

        self.stdout.write(self.style.SUCCESS(
            f"Funding rates collector: pairs={len(pairs)} loop={loop}"
        ))

        while running:
            try:
                res = collect_funding_rates(pairs)
                self.stdout.write(
                    f"bybit={res['bybit']} binance={res['binance']} okx={res['okx']}"
                )
            except Exception as e:
                self.stderr.write(self.style.ERROR(f"Funding cycle error: {e}"))

            if not loop:
                break

            self.stdout.write(f"Next cycle in {options['interval']} min")
            time.sleep(interval_sec)
