"""
Django management command: collect_defillama_history.

DefiLlama historical stablecoin supply (Фаза 2.1e).
Free, без API-ключа. Глобальная сумма + per-coin (USDT/USDC/DAI/…) daily
история с 2021.

Использование:
    python manage.py collect_defillama_history --backfill
    python manage.py collect_defillama_history                       # один refresh
    python manage.py collect_defillama_history --loop --interval-hours 24
"""

from crypto_analysis.fetching.defillama_history_collector import (
    backfill_global_history,
    backfill_per_stable_history,
    refresh_latest,
)
from crypto_analysis.management.commands._collector_base import CollectorCommand


class Command(CollectorCommand):
    help = "DefiLlama historical stablecoin supply collector"

    def add_arguments(self, parser):
        self.add_loop_argument(parser)
        self.add_interval_argument(parser, flag="--interval-hours", default=24)
        parser.add_argument("--backfill", action="store_true")
        parser.add_argument("--no-backfill", action="store_true")

    def handle(self, *args, **options):
        loop = options["loop"]
        interval_hours = max(options["interval_hours"], 1)
        do_backfill = options["backfill"]
        skip_backfill = options["no_backfill"]

        flag = self.install_shutdown("\nОстановка DefiLlama collector…", exit_process=True)

        self.announce_loop(
            "DefiLlama history",
            loop=loop,
            interval_hours=interval_hours,
            backfill=do_backfill or (loop and not skip_backfill),
        )

        def _backfill():
            g = backfill_global_history()
            p = backfill_per_stable_history()
            self.stdout.write(f"Backfill: global={g} per-coin={p} rows")

        def _refresh():
            n = refresh_latest()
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
