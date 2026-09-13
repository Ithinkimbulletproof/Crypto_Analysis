"""
Django management command: collect_miner (Группа C1)

Bitcoin miner / network economics (hashrate, difficulty, mempool, fees) из
mempool.space. hashrate/difficulty бэкфиллятся.

    python manage.py collect_miner
    python manage.py collect_miner --loop --interval-hours 6
    python manage.py collect_miner --backfill-only
"""

from crypto_analysis.fetching.miner_collector import (
    backfill_miner,
    collect_miner_loop,
    collect_miner_snapshot,
)
from crypto_analysis.management.commands._collector_base import CollectorCommand


class Command(CollectorCommand):
    help = "Сбор Bitcoin miner/network метрик (hashrate, difficulty, mempool, fees)"

    def add_arguments(self, parser):
        self.add_loop_argument(parser)
        self.add_interval_argument(
            parser, flag="--interval-hours", default=6, help="Интервал в часах (default: 6)"
        )
        parser.add_argument("--backfill-only", action="store_true")

    def handle(self, *args, **options):
        self.install_shutdown("\nОстановка...", exit_process=True)

        if options["backfill_only"]:
            n = backfill_miner()
            self.stdout.write(self.style.SUCCESS(f"Miner backfill: +{n} записей"))
            return

        if options["loop"]:
            self.stdout.write(
                self.style.SUCCESS(
                    f"Запуск miner коллектора (loop, каждые {options['interval_hours']}ч)"
                )
            )
            collect_miner_loop(interval_hours=options["interval_hours"])
        else:
            res = collect_miner_snapshot()
            self.stdout.write(self.style.SUCCESS(f"Снимок: {res}"))
