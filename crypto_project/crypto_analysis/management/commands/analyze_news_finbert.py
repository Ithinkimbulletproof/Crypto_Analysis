"""Django management command: analyze_news_finbert (Фаза 3.3).

Прогоняет накопленные NewsHeadline через FinBERT и пишет per-asset sentiment
в SentimentData(source="finbert"). Требует `transformers` (опциональная зависимость).

Usage:
    python manage.py analyze_news_finbert
    python manage.py analyze_news_finbert --days 90
    python manage.py analyze_news_finbert --days 7 --dry-run
"""

from datetime import timedelta

from django.core.management.base import BaseCommand
from django.utils import timezone

from crypto_analysis.fetching.news_analyzer import run_finbert_analysis


class Command(BaseCommand):
    help = "Analyze accumulated NewsHeadline via FinBERT → SentimentData(source='finbert')"

    def add_arguments(self, parser):
        parser.add_argument(
            "--days",
            type=int,
            default=None,
            help="Анализировать заголовки за последние N дней (по умолчанию — все)",
        )
        parser.add_argument(
            "--dry-run",
            action="store_true",
            help="Не писать в БД, только посчитать",
        )

    def handle(self, *args, **options):
        since = None
        if options["days"]:
            since = timezone.now() - timedelta(days=options["days"])

        self.stdout.write("FinBERT NLP анализ заголовков...")
        try:
            result = run_finbert_analysis(since=since, write=not options["dry_run"])
        except RuntimeError as exc:
            self.stderr.write(self.style.ERROR(str(exc)))
            return

        self.stdout.write(
            self.style.SUCCESS(
                f"Заголовков: {result['headlines']}, записей: {result['written']}, "
                f"символов: {result['symbols']}" + (" (dry-run)" if options["dry_run"] else "")
            )
        )
