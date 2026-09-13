"""
Django management command: collect_news

Periodic collection of crypto news headlines from free RSS sources.
Headlines are stored raw for future FinBERT NLP analysis.

Usage:
    python manage.py collect_news
    python manage.py collect_news --loop --interval 15
"""

from crypto_analysis.fetching.news_collector import (
    collect_news_loop,
    collect_news_snapshot,
)
from crypto_analysis.management.commands._collector_base import CollectorCommand


class Command(CollectorCommand):
    help = "Collect crypto news headlines from RSS feeds (CoinTelegraph, CoinDesk, etc.)"

    def add_arguments(self, parser):
        self.add_loop_argument(parser, help="Run in infinite loop")
        self.add_interval_argument(parser, default=15, help="Interval in minutes (default: 15)")

    def handle(self, *args, **options):
        self.install_shutdown("\nStopping...", exit_process=True)

        if options["loop"]:
            self.stdout.write(
                self.style.SUCCESS(
                    f"Starting news collector (loop, every {options['interval']} min)"
                )
            )
            collect_news_loop(interval_min=options["interval"])
        else:
            self.stdout.write("One-shot news collection...")
            n = collect_news_snapshot()
            self.stdout.write(self.style.SUCCESS(f"Collected: {n} new headlines"))
