"""
Django management command: collect_google_trends.

Сбор Google Trends данных через pytrends (бесплатно, без ключа).
ВАЖНО: Google агрессивно банит за частые запросы — используем
--interval-hours >= 6 в цикле.

Использование:
    python manage.py collect_google_trends
    python manage.py collect_google_trends --loop --interval-hours 6
    python manage.py collect_google_trends --weekly  # разово backfill weekly 5y
    python manage.py collect_google_trends --keywords bitcoin,ethereum,solana
"""
import signal
import sys
import time

from django.core.management.base import BaseCommand

from crypto_analysis.fetching.google_trends_collector import (
    collect_trends_once, DEFAULT_KEYWORDS,
)


class Command(BaseCommand):
    help = "Сбор Google Trends (daily 90d + опционально weekly 5y), бесплатно без ключа"

    def add_arguments(self, parser):
        parser.add_argument("--loop", action="store_true")
        parser.add_argument("--interval-hours", type=int, default=6)
        parser.add_argument("--weekly", action="store_true",
                            help="Также собрать weekly 5y (long-term context)")
        parser.add_argument("--keywords", type=str, default="",
                            help="Comma-separated keywords (default DEFAULT_KEYWORDS)")

    def handle(self, *args, **options):
        kws = options["keywords"]
        keywords = [k.strip() for k in kws.split(",") if k.strip()] if kws else DEFAULT_KEYWORDS

        loop = options["loop"]
        interval_hours = options["interval_hours"]
        weekly = options["weekly"]
        running = True

        def _shutdown(signum, frame):
            nonlocal running
            self.stdout.write(self.style.WARNING("\nОстановка…"))
            running = False
            sys.exit(0)

        signal.signal(signal.SIGINT, _shutdown)
        signal.signal(signal.SIGTERM, _shutdown)

        self.stdout.write(self.style.SUCCESS(
            f"GoogleTrends: keywords={len(keywords)} loop={loop} "
            f"interval={interval_hours}h weekly={weekly}"
        ))

        counter = 0
        while running:
            try:
                include_weekly = weekly or (loop and counter % 28 == 0)
                n = collect_trends_once(keywords, include_weekly=include_weekly)
                self.stdout.write(f"Saved +{n} rows (weekly={include_weekly})")
                counter += 1
            except Exception as e:
                self.stderr.write(self.style.ERROR(f"GoogleTrends cycle error: {e}"))

            if not loop:
                break

            self.stdout.write(f"Next cycle in {interval_hours}h")
            time.sleep(interval_hours * 3600)
