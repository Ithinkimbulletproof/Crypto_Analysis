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
import signal
import sys
import time

from django.conf import settings
from django.core.management.base import BaseCommand

from crypto_analysis.fetching.onchain_collector import (
    collect_onchain_fast, collect_onchain_slow,
)


class Command(BaseCommand):
    help = "Сбор on-chain / macro метрик (CoinGecko, DefiLlama, FarSide, Blockchair, Mempool)"

    def add_arguments(self, parser):
        parser.add_argument("--loop", action="store_true")
        parser.add_argument("--fast", type=int, default=10,
                            help="Интервал fast цикла, мин (default 10)")
        parser.add_argument("--slow", type=int, default=60,
                            help="Интервал slow цикла, мин (default 60)")
        parser.add_argument("--only", choices=["fast", "slow"], default="")
        parser.add_argument("--pairs", type=str, default="",
                            help="Override пар (обычно не нужно)")

    def handle(self, *args, **options):
        raw = options["pairs"]
        if raw:
            pairs = [p.strip() for p in raw.split(",") if p.strip()]
        else:
            pairs = list(settings.CRYPTOPAIRS)

        loop = options["loop"]
        only = options["only"]
        fast_sec = options["fast"] * 60
        slow_sec = options["slow"] * 60

        running = True

        def _shutdown(signum, frame):
            nonlocal running
            self.stdout.write(self.style.WARNING("\nОстановка…"))
            running = False
            sys.exit(0)

        signal.signal(signal.SIGINT, _shutdown)
        signal.signal(signal.SIGTERM, _shutdown)

        self.stdout.write(self.style.SUCCESS(
            f"Onchain collector: loop={loop} only={only or 'both'} "
            f"fast={options['fast']}min slow={options['slow']}min pairs={len(pairs)}"
        ))

        last_slow = 0.0

        if not loop:
            if only in ("", "fast"):
                n = collect_onchain_fast(pairs)
                self.stdout.write(f"FAST: +{n} rows")
            if only in ("", "slow"):
                n = collect_onchain_slow(pairs)
                self.stdout.write(f"SLOW: +{n} rows")
            return

        while running:
            try:
                if only in ("", "fast"):
                    collect_onchain_fast(pairs)

                if only == "slow" or (only == "" and time.time() - last_slow >= slow_sec):
                    collect_onchain_slow(pairs)
                    last_slow = time.time()
            except Exception as e:
                self.stderr.write(self.style.ERROR(f"Onchain cycle error: {e}"))

            sleep_sec = fast_sec if only != "slow" else slow_sec
            self.stdout.write(f"Next cycle in {sleep_sec // 60} min")
            time.sleep(sleep_sec)
