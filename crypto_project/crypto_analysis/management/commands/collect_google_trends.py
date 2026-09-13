"""
Django management command: collect_google_trends.

Сбор Google Trends данных через pytrends (бесплатно, без ключа).
ВАЖНО: Google агрессивно банит за частые запросы — используем
--interval-hours >= 6 в цикле.

Использование:
    python manage.py collect_google_trends
    python manage.py collect_google_trends --loop --interval-hours 6
    python manage.py collect_google_trends --weekly  # разово backfill weekly 5y
    python manage.py collect_google_trends --keywords bitcoin,ethereum,solana
"""

from crypto_analysis.fetching.google_trends_collector import (
    DEFAULT_KEYWORDS,
    collect_trends_once,
)
from crypto_analysis.management.commands._collector_base import CollectorCommand


class Command(CollectorCommand):
    help = "Сбор Google Trends (daily 90d + опционально weekly 5y), бесплатно без ключа"

    def add_arguments(self, parser):
        self.add_loop_argument(parser)
        self.add_interval_argument(parser, flag="--interval-hours", default=6)
        parser.add_argument(
            "--weekly", action="store_true", help="Также собрать weekly 5y (long-term context)"
        )
        parser.add_argument(
            "--keywords",
            type=str,
            default="",
            help="Comma-separated keywords (default DEFAULT_KEYWORDS)",
        )

    def handle(self, *args, **options):
        kws = options["keywords"]
        keywords = [k.strip() for k in kws.split(",") if k.strip()] if kws else DEFAULT_KEYWORDS

        loop = options["loop"]
        interval_hours = options["interval_hours"]
        weekly = options["weekly"]

        flag = self.install_shutdown("\nОстановка…", exit_process=True)

        self.stdout.write(
            self.style.SUCCESS(
                f"GoogleTrends: keywords={len(keywords)} loop={loop} "
                f"interval={interval_hours}h weekly={weekly}"
            )
        )

        # Weekly-срез тяжёлый и почти не меняется — в цикле берём его раз в
        # 28 итераций, а не каждую.
        counter = 0

        def _cycle():
            nonlocal counter
            include_weekly = weekly or (loop and counter % 28 == 0)
            n = collect_trends_once(keywords, include_weekly=include_weekly)
            self.stdout.write(f"Saved +{n} rows (weekly={include_weekly})")
            counter += 1

        self.run_periodic(
            _cycle,
            flag=flag,
            loop=loop,
            interval_sec=interval_hours * 3600,
            next_message=f"Next cycle in {interval_hours}h",
            error_prefix="GoogleTrends cycle error",
        )
