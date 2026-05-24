"""
Django management command: collect_extra_derivatives

Сбор дополнительных деривативных данных из бесплатных источников:
- Binance Taker Buy/Sell Volume
- Estimated Liquidation Levels (расчётные)

Может работать:
1. Одноразово (по умолчанию)
2. В цикле --loop с интервалом --interval минут

Использование:
    python manage.py collect_extra_derivatives
    python manage.py collect_extra_derivatives --loop --interval 15
    python manage.py collect_extra_derivatives --pairs BTC/USDT,ETH/USDT
    python manage.py collect_extra_derivatives --only taker
    python manage.py collect_extra_derivatives --only liq_levels
"""
import signal
import sys
import time

from django.conf import settings
from django.core.management.base import BaseCommand

from crypto_analysis.fetching.derivatives_extra_collector import (
    collect_all_extra_derivatives,
    fetch_taker_buy_sell,
    compute_estimated_liq_levels,
)


class Command(BaseCommand):
    help = "Сбор доп. деривативных данных: Binance taker volume + estimated liq levels"

    def add_arguments(self, parser):
        parser.add_argument(
            "--pairs",
            type=str,
            default="",
            help="Пары через запятую. По умолчанию — CRYPTOPAIRS из .env",
        )
        parser.add_argument(
            "--loop",
            action="store_true",
            help="Работать в бесконечном цикле",
        )
        parser.add_argument(
            "--interval",
            type=int,
            default=15,
            help="Интервал между итерациями в минутах (default: 15)",
        )
        parser.add_argument(
            "--only",
            type=str,
            choices=["taker", "liq_levels"],
            default="",
            help="Собрать только указанный тип данных",
        )

    def handle(self, *args, **options):
        raw_pairs = options["pairs"]
        if raw_pairs:
            pairs = [p.strip() for p in raw_pairs.split(",") if p.strip()]
        else:
            pairs = list(settings.CRYPTOPAIRS)

        self.stdout.write(self.style.SUCCESS(
            f"Сбор доп. деривативов для {len(pairs)} пар"
        ))

        only = options["only"]
        loop = options["loop"]
        interval_sec = options["interval"] * 60
        running = True

        def _shutdown(signum, frame):
            nonlocal running
            self.stdout.write(self.style.WARNING("\nОстановка…"))
            running = False
            # sys.exit(0)  # Убрано, чтобы цикл завершался штатно и не рвал bulk_create

        signal.signal(signal.SIGINT, _shutdown)
        signal.signal(signal.SIGTERM, _shutdown)

        while running:
            try:
                if only == "taker":
                    n = fetch_taker_buy_sell(pairs)
                    self.stdout.write(f"Taker Buy/Sell: +{n} записей")
                elif only == "liq_levels":
                    n = compute_estimated_liq_levels(pairs)
                    self.stdout.write(f"Estimated Liq Levels: {n} snapshots")
                else:
                    result = collect_all_extra_derivatives(pairs)
                    self.stdout.write(
                        f"Taker: +{result['taker_buy_sell']}, "
                        f"LiqLevels: {result['liq_levels']}"
                    )
            except Exception as e:
                self.stderr.write(self.style.ERROR(f"Ошибка: {e}"))

            if not loop:
                break

            self.stdout.write(f"Следующий цикл через {options['interval']} мин...")
            time.sleep(interval_sec)
