"""
Django management command: collect_cg_volume.

CoinGecko adjusted-volume — для wash-volume фильтра (Фаза 1.0-D).
Бесплатно, без API-ключа. Intervallo 6h по умолчанию (у CoinGecko
free-tier всё равно daily granularity).

Использование:
    python manage.py collect_cg_volume                     # один live snapshot
    python manage.py collect_cg_volume --loop              # непрерывный цикл
    python manage.py collect_cg_volume --loop --interval-hours 6
    python manage.py collect_cg_volume --backfill          # только backfill 90д
    python manage.py collect_cg_volume --backfill --days 90
"""

from crypto_analysis.fetching.coingecko_volume_collector import (
    backfill_history,
    collect_live_snapshot,
)
from crypto_analysis.management.commands._collector_base import CollectorCommand


class Command(CollectorCommand):
    help = "CoinGecko adjusted-volume collector (wash-volume filter)"

    def add_arguments(self, parser):
        self.add_loop_argument(parser, help="Запустить бесконечный цикл с интервалом")
        self.add_interval_argument(
            parser,
            flag="--interval-hours",
            default=6,
            help="Пауза между snapshot-циклами в часах (default=6)",
        )
        parser.add_argument(
            "--backfill",
            action="store_true",
            help="Выполнить backfill истории (и выйти, если без --loop)",
        )
        parser.add_argument(
            "--days", type=int, default=90, help="Сколько дней backfill (free-tier max ≈ 90)"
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

        # Обработчик сигнала только гасит флаг, без sys.exit: SystemExit из
        # обработчика прилетал в произвольную точку — в том числе посреди
        # bulk_create.
        flag = self.install_shutdown("\nОстановка CoinGecko collector…")

        self.announce_loop(
            "CoinGecko volume",
            loop=loop,
            interval_hours=interval_hours,
            backfill=do_backfill or (loop and not skip_backfill),
        )

        def _backfill():
            n = backfill_history(days=backfill_days)
            self.stdout.write(f"Backfill created {n} rows")

        def _snapshot():
            n = collect_live_snapshot()
            self.stdout.write(f"Live snapshot: wrote {n} rows")

        if do_backfill or (loop and not skip_backfill):
            self.run_warmup(_backfill)
            if do_backfill and not loop:
                return

        self.run_periodic(
            _snapshot,
            flag=flag,
            loop=loop,
            interval_sec=interval_hours * 3600,
            next_message=f"Next cycle in {interval_hours}h",
            error_prefix="Snapshot cycle error",
        )
