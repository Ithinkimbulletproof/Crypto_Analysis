"""
Django management command: collect_sentiment

Периодический сбор sentiment данных из бесплатных источников:
- Fear & Greed Index (alternative.me)
- CoinGecko trending (social attention proxy)

Использование:
    python manage.py collect_sentiment
    python manage.py collect_sentiment --loop --interval 30
"""
import signal
import sys

from django.core.management.base import BaseCommand

from crypto_analysis.fetching.sentiment_collector import (
    collect_sentiment_snapshot,
    collect_sentiment_loop,
    backfill_fear_greed,
)


class Command(BaseCommand):
    help = "Сбор sentiment данных (Fear&Greed, CoinGecko trending)"

    def add_arguments(self, parser):
        parser.add_argument(
            "--loop",
            action="store_true",
            help="Работать в бесконечном цикле",
        )
        parser.add_argument(
            "--interval",
            type=int,
            default=30,
            help="Интервал в минутах (default: 30)",
        )
        parser.add_argument(
            "--backfill-only",
            action="store_true",
            help="Только backfill Fear&Greed истории и выход",
        )

    def handle(self, *args, **options):
        def _shutdown(signum, frame):
            self.stdout.write(self.style.WARNING("\nОстановка..."))
            sys.exit(0)

        signal.signal(signal.SIGINT, _shutdown)
        signal.signal(signal.SIGTERM, _shutdown)

        if options["backfill_only"]:
            self.stdout.write("Backfill Fear&Greed данных...")
            n = backfill_fear_greed()
            self.stdout.write(self.style.SUCCESS(f"Backfill: +{n} записей"))
            return

        if options["loop"]:
            self.stdout.write(self.style.SUCCESS(
                f"Запуск sentiment коллектора (loop, каждые {options['interval']} мин)"
            ))
            collect_sentiment_loop(interval_min=options["interval"])
        else:
            self.stdout.write("Одноразовый сбор sentiment данных...")
            n = collect_sentiment_snapshot()
            self.stdout.write(self.style.SUCCESS(f"Сохранено: {n} записей"))
