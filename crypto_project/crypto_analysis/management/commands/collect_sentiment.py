"""
Django management command: collect_sentiment

Периодический сбор sentiment данных из бесплатных источников:
- Fear & Greed Index (alternative.me)
- CoinGecko trending (social attention proxy)

Использование:
    python manage.py collect_sentiment
    python manage.py collect_sentiment --loop --interval 30
"""

from crypto_analysis.fetching.sentiment_collector import (
    backfill_fear_greed,
    collect_sentiment_loop,
    collect_sentiment_snapshot,
)
from crypto_analysis.management.commands._collector_base import CollectorCommand


class Command(CollectorCommand):
    help = "Сбор sentiment данных (Fear&Greed, CoinGecko trending)"

    def add_arguments(self, parser):
        self.add_loop_argument(parser, help="Работать в бесконечном цикле")
        self.add_interval_argument(parser, default=30, help="Интервал в минутах (default: 30)")
        parser.add_argument(
            "--backfill-only",
            action="store_true",
            help="Только backfill Fear&Greed истории и выход",
        )

    def handle(self, *args, **options):
        self.install_shutdown("\nОстановка...", exit_process=True)

        if options["backfill_only"]:
            self.stdout.write("Backfill Fear&Greed данных...")
            n = backfill_fear_greed()
            self.stdout.write(self.style.SUCCESS(f"Backfill: +{n} записей"))
            return

        if options["loop"]:
            self.stdout.write(
                self.style.SUCCESS(
                    f"Запуск sentiment коллектора (loop, каждые {options['interval']} мин)"
                )
            )
            collect_sentiment_loop(interval_min=options["interval"])
        else:
            self.stdout.write("Одноразовый сбор sentiment данных...")
            n = collect_sentiment_snapshot()
            self.stdout.write(self.style.SUCCESS(f"Сохранено: {n} записей"))
