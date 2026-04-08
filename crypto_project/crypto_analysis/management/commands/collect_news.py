"""
Django management command: collect_news

Periodic collection of crypto news headlines from free RSS sources.
Headlines are stored raw for future FinBERT NLP analysis.

Usage:
    python manage.py collect_news
    python manage.py collect_news --loop --interval 15
"""
import signal
import sys

from django.core.management.base import BaseCommand

from crypto_analysis.fetching.news_collector import (
    collect_news_snapshot,
    collect_news_loop,
)


class Command(BaseCommand):
    help = "Collect crypto news headlines from RSS feeds (CoinTelegraph, CoinDesk, etc.)"

    def add_arguments(self, parser):
        parser.add_argument(
            "--loop",
            action="store_true",
            help="Run in infinite loop",
        )
        parser.add_argument(
            "--interval",
            type=int,
            default=15,
            help="Interval in minutes (default: 15)",
        )

    def handle(self, *args, **options):
        def _shutdown(signum, frame):
            self.stdout.write(self.style.WARNING("\nStopping..."))
            sys.exit(0)

        signal.signal(signal.SIGINT, _shutdown)
        signal.signal(signal.SIGTERM, _shutdown)

        if options["loop"]:
            self.stdout.write(self.style.SUCCESS(
                f"Starting news collector (loop, every {options['interval']} min)"
            ))
            collect_news_loop(interval_min=options["interval"])
        else:
            self.stdout.write("One-shot news collection...")
            n = collect_news_snapshot()
            self.stdout.write(self.style.SUCCESS(f"Collected: {n} new headlines"))
