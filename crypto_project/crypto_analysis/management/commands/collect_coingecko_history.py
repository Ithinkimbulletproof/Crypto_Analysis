"""
Django management command: collect_coingecko_history.

CoinGecko per-coin historical price/mcap/volume (Фаза 2.1e).
Free public API. Backfill 365d + daily refresh.

Использование:
    python manage.py collect_coingecko_history --backfill --days 365
    python manage.py collect_coingecko_history                      # один refresh
    python manage.py collect_coingecko_history --loop --interval-hours 12
"""

from crypto_analysis.fetching.coingecko_history_collector import (
    backfill_history,
    refresh_latest,
)
from crypto_analysis.management.commands._collector_base import CollectorCommand


class Command(CollectorCommand):
    help = "CoinGecko per-coin historical price/mcap/volume collector"

    def add_arguments(self, parser):
        self.add_loop_argument(parser)
        self.add_interval_argument(parser, flag="--interval-hours", default=12)
        parser.add_argument("--backfill", action="store_true")
        parser.add_argument("--days", type=int, default=365)
        parser.add_argument("--no-backfill", action="store_true")

    def handle(self, *args, **options):
        loop = options["loop"]
        interval_hours = max(options["interval_hours"], 1)
        do_backfill = options["backfill"]
        backfill_days = options["days"]
        skip_backfill = options["no_backfill"]

        flag = self.install_shutdown("\nОстановка CoinGecko history collector…", exit_process=True)

        self.announce_loop(
            "CoinGecko history",
            loop=loop,
            interval_hours=interval_hours,
            backfill=do_backfill or (loop and not skip_backfill),
        )

        def _backfill():
            n = backfill_history(days=backfill_days)
            self.stdout.write(f"Backfill created {n} rows")

        def _refresh():
            n = refresh_latest(days=7)
            self.stdout.write(f"Refresh: wrote {n} rows")

        if do_backfill or (loop and not skip_backfill):
            self.run_warmup(_backfill)
            if do_backfill and not loop:
                return

        self.run_periodic(
            _refresh,
            flag=flag,
            loop=loop,
            interval_sec=interval_hours * 3600,
            next_message=f"Next cycle in {interval_hours}h",
            error_prefix="Refresh cycle error",
        )
