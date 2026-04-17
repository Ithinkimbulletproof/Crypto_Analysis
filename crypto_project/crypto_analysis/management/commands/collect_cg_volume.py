"""
Django management command: collect_cg_volume.

CoinGecko adjusted-volume — для wash-volume фильтра (Фаза 1.0-D).
Бесплатно, без API-ключа. Intervallo 6h по умолчанию (у CoinGecko
free-tier всё равно daily granularity).

Использование:
    python manage.py collect_cg_volume                     # один live snapshot
    python manage.py collect_cg_volume --loop              # непрерывный цикл
    python manage.py collect_cg_volume --loop --interval-hours 6
    python manage.py collect_cg_volume --backfill          # только backfill 90д
    python manage.py collect_cg_volume --backfill --days 90
"""
import signal
import sys
import time

from django.core.management.base import BaseCommand

from crypto_analysis.fetching.coingecko_volume_collector import (
    backfill_history,
    collect_live_snapshot,
)


class Command(BaseCommand):
    help = "CoinGecko adjusted-volume collector (wash-volume filter)"

    def add_arguments(self, parser):
        parser.add_argument("--loop", action="store_true",
                            help="Запустить бесконечный цикл с интервалом")
        parser.add_argument("--interval-hours", type=int, default=6,
                            help="Пауза между snapshot-циклами в часах (default=6)")
        parser.add_argument("--backfill", action="store_true",
                            help="Выполнить backfill истории (и выйти, если без --loop)")
        parser.add_argument("--days", type=int, default=90,
                            help="Сколько дней backfill (free-tier max ≈ 90)")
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
            self.stdout.write(self.style.WARNING("\nОстановка CoinGecko collector…"))
            running = False
            sys.exit(0)

        signal.signal(signal.SIGINT, _shutdown)
        signal.signal(signal.SIGTERM, _shutdown)

        self.stdout.write(self.style.SUCCESS(
            f"CoinGecko volume: loop={loop} interval={interval_hours}h "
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
                n = collect_live_snapshot()
                self.stdout.write(f"Live snapshot: wrote {n} rows")
            except Exception as e:
                self.stderr.write(self.style.ERROR(f"Snapshot cycle error: {e}"))

            if not loop:
                break

            self.stdout.write(f"Next cycle in {interval_hours}h")
            time.sleep(interval_hours * 3600)
