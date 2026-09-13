"""
Django management command: collect_onchain.

Собирает on-chain / macro-crypto метрики из бесплатных источников:
  - CoinGecko (global, defi, per-coin supply)
  - DefiLlama (stablecoin supply)
  - FarSide (BTC ETF flows)
  - Blockchair (BTC/ETH chain stats)
  - Mempool.space (BTC mempool)

Работа:
  • одноразово (по умолчанию)
  • в цикле --loop с раздельными fast/slow интервалами

Использование:
    python manage.py collect_onchain
    python manage.py collect_onchain --loop --fast 10 --slow 60
    python manage.py collect_onchain --only fast
    python manage.py collect_onchain --only slow
"""

import time

from crypto_analysis.fetching.onchain_collector import (
    collect_onchain_fast,
    collect_onchain_slow,
)
from crypto_analysis.management.commands._collector_base import CollectorCommand


class Command(CollectorCommand):
    help = "Сбор on-chain / macro метрик (CoinGecko, DefiLlama, FarSide, Blockchair, Mempool)"

    def add_arguments(self, parser):
        self.add_loop_argument(parser)
        self.add_interval_argument(
            parser, flag="--fast", default=10, help="Интервал fast цикла, мин (default 10)"
        )
        self.add_interval_argument(
            parser, flag="--slow", default=60, help="Интервал slow цикла, мин (default 60)"
        )
        parser.add_argument("--only", choices=["fast", "slow"], default="")
        self.add_pairs_argument(parser, help="Override пар (обычно не нужно)")

    def handle(self, *args, **options):
        pairs = self.resolve_pairs(options)

        loop = options["loop"]
        only = options["only"]
        fast_sec = options["fast"] * 60
        slow_sec = options["slow"] * 60

        # Обработчик сигнала только гасит флаг, без sys.exit: SystemExit из
        # обработчика прилетал в произвольную точку — в том числе посреди
        # bulk_create.
        flag = self.install_shutdown()

        self.stdout.write(
            self.style.SUCCESS(
                f"Onchain collector: loop={loop} only={only or 'both'} "
                f"fast={options['fast']}min slow={options['slow']}min pairs={len(pairs)}"
            )
        )

        last_slow = 0.0

        if not loop:
            if only in ("", "fast"):
                n = collect_onchain_fast(pairs)
                self.stdout.write(f"FAST: +{n} rows")
            if only in ("", "slow"):
                n = collect_onchain_slow(pairs)
                self.stdout.write(f"SLOW: +{n} rows")
            return

        def _cycle():
            nonlocal last_slow
            if only in ("", "fast"):
                collect_onchain_fast(pairs)

            if only == "slow" or (only == "" and time.time() - last_slow >= slow_sec):
                collect_onchain_slow(pairs)
                last_slow = time.time()

        sleep_sec = fast_sec if only != "slow" else slow_sec
        self.run_periodic(
            _cycle,
            flag=flag,
            loop=True,
            interval_sec=sleep_sec,
            next_message=f"Next cycle in {sleep_sec // 60} min",
            error_prefix="Onchain cycle error",
        )
