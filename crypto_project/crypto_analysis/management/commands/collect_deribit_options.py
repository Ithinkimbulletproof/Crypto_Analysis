"""
Django management command: collect_deribit_options (Группа A4/C2)

DVOL (бэкфиллится) + 25d skew proxy + put/call OI ratio (live-only) для BTC/ETH.

    python manage.py collect_deribit_options
    python manage.py collect_deribit_options --loop --interval 30
    python manage.py collect_deribit_options --backfill-only
"""

from crypto_analysis.fetching.deribit_options_collector import (
    backfill_dvol,
    collect_deribit_loop,
    collect_deribit_snapshot,
)
from crypto_analysis.management.commands._collector_base import CollectorCommand


class Command(CollectorCommand):
    help = "Сбор Deribit options-implied (DVOL/skew/put-call OI) для BTC/ETH"

    def add_arguments(self, parser):
        self.add_loop_argument(parser)
        self.add_interval_argument(parser, default=30, help="Интервал в минутах (default: 30)")
        parser.add_argument(
            "--backfill-only", action="store_true", help="Только бэкфилл DVOL и выход"
        )

    def handle(self, *args, **options):
        self.install_shutdown("\nОстановка...", exit_process=True)

        if options["backfill_only"]:
            n = backfill_dvol()
            self.stdout.write(self.style.SUCCESS(f"DVOL backfill: +{n} записей"))
            return

        if options["loop"]:
            self.stdout.write(
                self.style.SUCCESS(
                    f"Запуск Deribit options коллектора (loop, каждые {options['interval']} мин)"
                )
            )
            collect_deribit_loop(interval_min=options["interval"])
        else:
            n = collect_deribit_snapshot()
            self.stdout.write(self.style.SUCCESS(f"Сохранено снимков: {n}"))
