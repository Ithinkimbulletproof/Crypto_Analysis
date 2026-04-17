"""
Django management command: collect_defillama_history.

DefiLlama historical stablecoin supply (Фаза 2.1e).
Free, без API-ключа. Глобальная сумма + per-coin (USDT/USDC/DAI/…) daily
история с 2021.

Использование:
    python manage.py collect_defillama_history --backfill
    python manage.py collect_defillama_history                       # один refresh
    python manage.py collect_defillama_history --loop --interval-hours 24
"""
import signal
import sys
import time

from django.core.management.base import BaseCommand

from crypto_analysis.fetching.defillama_history_collector import (
    backfill_global_history,
    backfill_per_stable_history,
    refresh_latest,
)


class Command(BaseCommand):
    help = "DefiLlama historical stablecoin supply collector"

    def add_arguments(self, parser):
        parser.add_argument("--loop", action="store_true")
        parser.add_argument("--interval-hours", type=int, default=24)
        parser.add_argument("--backfill", action="store_true")
        parser.add_argument("--no-backfill", action="store_true")

    def handle(self, *args, **options):
        loop = options["loop"]
        interval_hours = max(options["interval_hours"], 1)
        do_backfill = options["backfill"]
        skip_backfill = options["no_backfill"]

        running = True

        def _shutdown(signum, frame):
            nonlocal running
            self.stdout.write(self.style.WARNING("\nОстановка DefiLlama collector…"))
            running = False
            sys.exit(0)

        signal.signal(signal.SIGINT, _shutdown)
        signal.signal(signal.SIGTERM, _shutdown)

        self.stdout.write(self.style.SUCCESS(
            f"DefiLlama history: loop={loop} interval={interval_hours}h "
            f"backfill={do_backfill or (loop and not skip_backfill)}"
        ))

        if do_backfill or (loop and not skip_backfill):
            try:
                g = backfill_global_history()
                p = backfill_per_stable_history()
                self.stdout.write(f"Backfill: global={g} per-coin={p} rows")
            except Exception as e:
                self.stderr.write(self.style.ERROR(f"Backfill error: {e}"))
            if do_backfill and not loop:
                return

        while running:
            try:
                n = refresh_latest()
                self.stdout.write(f"Refresh: wrote {n} rows")
            except Exception as e:
                self.stderr.write(self.style.ERROR(f"Refresh cycle error: {e}"))

            if not loop:
                break

            self.stdout.write(f"Next cycle in {interval_hours}h")
            time.sleep(interval_hours * 3600)
