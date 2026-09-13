"""
Django management command: collect_coinmetrics.

CoinMetrics Community on-chain collector (Фаза 2.1e).
Free, без API-ключа. BTC и ETH: MVRV, NUPL, active addresses, exchange flows,
whale-proxy (AdrBalUSD10MCnt).

Использование:
    python manage.py collect_coinmetrics --backfill --days 1095
    python manage.py collect_coinmetrics                                 # один refresh
    python manage.py collect_coinmetrics --loop --interval-hours 6       # фоновой режим
    python manage.py collect_coinmetrics --loop --no-backfill
"""

from crypto_analysis.fetching.coinmetrics_community_collector import (
    backfill_history,
    refresh_latest,
)
from crypto_analysis.management.commands._collector_base import CollectorCommand


class Command(CollectorCommand):
    help = "CoinMetrics Community on-chain metrics collector (BTC/ETH)"

    def add_arguments(self, parser):
        self.add_loop_argument(parser, help="Бесконечный цикл с интервалом")
        self.add_interval_argument(
            parser,
            flag="--interval-hours",
            default=6,
            help="Пауза между refresh-циклами (default=6)",
        )
        parser.add_argument(
            "--backfill", action="store_true", help="Выполнить исторический backfill"
        )
        parser.add_argument(
            "--days", type=int, default=365 * 3, help="Сколько дней backfill (default=3y)"
        )
        parser.add_argument(
            "--no-backfill",
            action="store_true",
            help="В режиме --loop не выполнять backfill на старте",
        )

    def handle(self, *args, **options):
        loop = options["loop"]
        interval_hours = max(options["interval_hours"], 1)
        do_backfill = options["backfill"]
        backfill_days = options["days"]
        skip_backfill = options["no_backfill"]

        flag = self.install_shutdown("\nОстановка CoinMetrics collector…", exit_process=True)

        self.announce_loop(
            "CoinMetrics Community",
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
