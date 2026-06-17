"""
Django management command: collect_coinbase_premium (Группа A3)

Coinbase Premium Index = (Coinbase USD − offshore USDT)/offshore × 1e4.
Прокси спроса институционалов США. НЕ бэкфиллится — копить с запуска.

Использование:
    python manage.py collect_coinbase_premium
    python manage.py collect_coinbase_premium --loop --interval 15
"""
import signal
import sys

from django.core.management.base import BaseCommand

from crypto_analysis.fetching.coinbase_premium_collector import (
    collect_coinbase_premium_snapshot,
    collect_coinbase_premium_loop,
)


class Command(BaseCommand):
    help = "Сбор Coinbase Premium Index (US institutional demand proxy)"

    def add_arguments(self, parser):
        parser.add_argument("--loop", action="store_true",
                            help="Работать в бесконечном цикле")
        parser.add_argument("--interval", type=int, default=15,
                            help="Интервал в минутах (default: 15)")

    def handle(self, *args, **options):
        def _shutdown(signum, frame):
            self.stdout.write(self.style.WARNING("\nОстановка..."))
            sys.exit(0)

        signal.signal(signal.SIGINT, _shutdown)
        signal.signal(signal.SIGTERM, _shutdown)

        if options["loop"]:
            self.stdout.write(self.style.SUCCESS(
                f"Запуск Coinbase Premium коллектора (loop, каждые "
                f"{options['interval']} мин)"
            ))
            collect_coinbase_premium_loop(interval_min=options["interval"])
        else:
            self.stdout.write("Одноразовый сбор Coinbase Premium...")
            n = collect_coinbase_premium_snapshot()
            self.stdout.write(self.style.SUCCESS(f"Сохранено снимков: {n}"))
