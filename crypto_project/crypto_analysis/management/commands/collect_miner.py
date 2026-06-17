"""
Django management command: collect_miner (Группа C1)

Bitcoin miner / network economics (hashrate, difficulty, mempool, fees) из
mempool.space. hashrate/difficulty бэкфиллятся.

    python manage.py collect_miner
    python manage.py collect_miner --loop --interval-hours 6
    python manage.py collect_miner --backfill-only
"""
import signal
import sys

from django.core.management.base import BaseCommand

from crypto_analysis.fetching.miner_collector import (
    collect_miner_snapshot,
    collect_miner_loop,
    backfill_miner,
)


class Command(BaseCommand):
    help = "Сбор Bitcoin miner/network метрик (hashrate, difficulty, mempool, fees)"

    def add_arguments(self, parser):
        parser.add_argument("--loop", action="store_true")
        parser.add_argument("--interval-hours", type=int, default=6,
                            help="Интервал в часах (default: 6)")
        parser.add_argument("--backfill-only", action="store_true")

    def handle(self, *args, **options):
        def _shutdown(signum, frame):
            self.stdout.write(self.style.WARNING("\nОстановка..."))
            sys.exit(0)

        signal.signal(signal.SIGINT, _shutdown)
        signal.signal(signal.SIGTERM, _shutdown)

        if options["backfill_only"]:
            n = backfill_miner()
            self.stdout.write(self.style.SUCCESS(f"Miner backfill: +{n} записей"))
            return

        if options["loop"]:
            self.stdout.write(self.style.SUCCESS(
                f"Запуск miner коллектора (loop, каждые "
                f"{options['interval_hours']}ч)"
            ))
            collect_miner_loop(interval_hours=options["interval_hours"])
        else:
            res = collect_miner_snapshot()
            self.stdout.write(self.style.SUCCESS(f"Снимок: {res}"))
