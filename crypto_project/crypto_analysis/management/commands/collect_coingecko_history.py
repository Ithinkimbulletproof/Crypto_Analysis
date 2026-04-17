"""
Django management command: collect_coingecko_history.

CoinGecko per-coin historical price/mcap/volume (Фаза 2.1e).
Free public API. Backfill 365d + daily refresh.

Использование:
    python manage.py collect_coingecko_history --backfill --days 365
    python manage.py collect_coingecko_history                      # один refresh
    python manage.py collect_coingecko_history --loop --interval-hours 12
"""
import signal
import sys
import time

from django.core.management.base import BaseCommand

from crypto_analysis.fetching.coingecko_history_collector import (
    backfill_history,
    refresh_latest,
)


class Command(BaseCommand):
    help = "CoinGecko per-coin historical price/mcap/volume collector"

    def add_arguments(self, parser):
        parser.add_argument("--loop", action="store_true")
        parser.add_argument("--interval-hours", type=int, default=12)
        parser.add_argument("--backfill", action="store_true")
        parser.add_argument("--days", type=int, default=365)
        parser.add_argument("--no-backfill", action="store_true")

    def handle(self, *args, **options):
        loop = options["loop"]
        interval_hours = max(options["interval_hours"], 1)
        do_backfill = options["backfill"]
        backfill_days = options["days"]
        skip_backfill = options["no_backfill"]

        running = True

        def _shutdown(signum, frame):
            nonlocal running
            self.stdout.write(self.style.WARNING("\nОстановка CoinGecko history collector…"))
            running = False
            sys.exit(0)

        signal.signal(signal.SIGINT, _shutdown)
        signal.signal(signal.SIGTERM, _shutdown)

        self.stdout.write(self.style.SUCCESS(
            f"CoinGecko history: loop={loop} interval={interval_hours}h "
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
