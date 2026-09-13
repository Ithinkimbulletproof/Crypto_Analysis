"""
Django management command: collect_coinbase_premium (Группа A3)

Coinbase Premium Index = (Coinbase USD − offshore USDT)/offshore × 1e4.
Прокси спроса институционалов США. НЕ бэкфиллится — копить с запуска.

Использование:
    python manage.py collect_coinbase_premium
    python manage.py collect_coinbase_premium --loop --interval 15
"""

from crypto_analysis.fetching.coinbase_premium_collector import (
    collect_coinbase_premium_loop,
    collect_coinbase_premium_snapshot,
)
from crypto_analysis.management.commands._collector_base import CollectorCommand


class Command(CollectorCommand):
    help = "Сбор Coinbase Premium Index (US institutional demand proxy)"

    def add_arguments(self, parser):
        self.add_loop_argument(parser, help="Работать в бесконечном цикле")
        self.add_interval_argument(parser, default=15, help="Интервал в минутах (default: 15)")

    def handle(self, *args, **options):
        self.install_shutdown("\nОстановка...", exit_process=True)

        if options["loop"]:
            self.stdout.write(
                self.style.SUCCESS(
                    f"Запуск Coinbase Premium коллектора (loop, каждые {options['interval']} мин)"
                )
            )
            collect_coinbase_premium_loop(interval_min=options["interval"])
        else:
            self.stdout.write("Одноразовый сбор Coinbase Premium...")
            n = collect_coinbase_premium_snapshot()
            self.stdout.write(self.style.SUCCESS(f"Сохранено снимков: {n}"))
