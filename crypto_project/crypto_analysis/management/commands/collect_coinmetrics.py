"""
Django management command: collect_coinmetrics.

CoinMetrics Community on-chain collector (Фаза 2.1e).
Free, без API-ключа. BTC и ETH: MVRV, NUPL, active addresses, exchange flows,
whale-proxy (AdrBalUSD10MCnt).

Использование:
    python manage.py collect_coinmetrics --backfill --days 1095
    python manage.py collect_coinmetrics                                 # один refresh
    python manage.py collect_coinmetrics --loop --interval-hours 6       # фоновой режим
    python manage.py collect_coinmetrics --loop --no-backfill
"""
import signal
import sys
import time

from django.core.management.base import BaseCommand

from crypto_analysis.fetching.coinmetrics_community_collector import (
    backfill_history,
    refresh_latest,
)


class Command(BaseCommand):
    help = "CoinMetrics Community on-chain metrics collector (BTC/ETH)"

    def add_arguments(self, parser):
        parser.add_argument("--loop", action="store_true",
                            help="Бесконечный цикл с интервалом")
        parser.add_argument("--interval-hours", type=int, default=6,
                            help="Пауза между refresh-циклами (default=6)")
        parser.add_argument("--backfill", action="store_true",
                            help="Выполнить исторический backfill")
        parser.add_argument("--days", type=int, default=365 * 3,
                            help="Сколько дней backfill (default=3y)")
        parser.add_argument("--no-backfill", action="store_true",
                            help="В режиме --loop не выполнять backfill на старте")

    def handle(self, *args, **options):
        loop = options["loop"]
        interval_hours = max(options["interval_hours"], 1)
        do_backfill = options["backfill"]
        backfill_days = options["days"]
        skip_backfill = options["no_backfill"]

        running = True

        def _shutdown(signum, frame):
            nonlocal running
            self.stdout.write(self.style.WARNING("\nОстановка CoinMetrics collector…"))
            running = False
            sys.exit(0)

        signal.signal(signal.SIGINT, _shutdown)
        signal.signal(signal.SIGTERM, _shutdown)

        self.stdout.write(self.style.SUCCESS(
            f"CoinMetrics Community: loop={loop} interval={interval_hours}h "
            f"backfill={do_backfill or (loop and not skip_backfill)}"
        ))

        if do_backfill or (loop and not skip_backfill):
            try:
                n = backfill_history(days=backfill_days)
                self.stdout.write(f"Backfill created {n} rows")
            except Exception as e:
                self.stderr.write(self.style.ERROR(f"Backfill error: {e}"))
            if do_backfill and not loop:
                return

        while running:
            try:
                n = refresh_latest(days=7)
                self.stdout.write(f"Refresh: wrote {n} rows")
            except Exception as e:
                self.stderr.write(self.style.ERROR(f"Refresh cycle error: {e}"))

            if not loop:
                break

            self.stdout.write(f"Next cycle in {interval_hours}h")
            time.sleep(interval_hours * 3600)
