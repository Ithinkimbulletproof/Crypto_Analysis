"""
Django management command: collect_deribit_options (Группа A4/C2)

DVOL (бэкфиллится) + 25d skew proxy + put/call OI ratio (live-only) для BTC/ETH.

    python manage.py collect_deribit_options
    python manage.py collect_deribit_options --loop --interval 30
    python manage.py collect_deribit_options --backfill-only
"""
import signal
import sys

from django.core.management.base import BaseCommand

from crypto_analysis.fetching.deribit_options_collector import (
    collect_deribit_snapshot,
    collect_deribit_loop,
    backfill_dvol,
)


class Command(BaseCommand):
    help = "Сбор Deribit options-implied (DVOL/skew/put-call OI) для BTC/ETH"

    def add_arguments(self, parser):
        parser.add_argument("--loop", action="store_true")
        parser.add_argument("--interval", type=int, default=30,
                            help="Интервал в минутах (default: 30)")
        parser.add_argument("--backfill-only", action="store_true",
                            help="Только бэкфилл DVOL и выход")

    def handle(self, *args, **options):
        def _shutdown(signum, frame):
            self.stdout.write(self.style.WARNING("\nОстановка..."))
            sys.exit(0)

        signal.signal(signal.SIGINT, _shutdown)
        signal.signal(signal.SIGTERM, _shutdown)

        if options["backfill_only"]:
            n = backfill_dvol()
            self.stdout.write(self.style.SUCCESS(f"DVOL backfill: +{n} записей"))
            return

        if options["loop"]:
            self.stdout.write(self.style.SUCCESS(
                f"Запуск Deribit options коллектора (loop, каждые "
                f"{options['interval']} мин)"
            ))
            collect_deribit_loop(interval_min=options["interval"])
        else:
            n = collect_deribit_snapshot()
            self.stdout.write(self.style.SUCCESS(f"Сохранено снимков: {n}"))
