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

from crypto_analysis.fetching.derivatives_extra_collector import (
    collect_all_extra_derivatives,
    compute_estimated_liq_levels,
    fetch_taker_buy_sell,
)
from crypto_analysis.management.commands._collector_base import CollectorCommand


class Command(CollectorCommand):
    help = "Сбор доп. деривативных данных: Binance taker volume + estimated liq levels"

    def add_arguments(self, parser):
        self.add_pairs_argument(
            parser, help="Пары через запятую. По умолчанию — CRYPTOPAIRS из .env"
        )
        self.add_loop_argument(parser, help="Работать в бесконечном цикле")
        self.add_interval_argument(
            parser, default=15, help="Интервал между итерациями в минутах (default: 15)"
        )
        parser.add_argument(
            "--only",
            type=str,
            choices=["taker", "liq_levels"],
            default="",
            help="Собрать только указанный тип данных",
        )

    def handle(self, *args, **options):
        pairs = self.resolve_pairs(options)

        self.stdout.write(self.style.SUCCESS(f"Сбор доп. деривативов для {len(pairs)} пар"))

        only = options["only"]
        loop = options["loop"]
        interval_sec = options["interval"] * 60

        # Обработчик сигнала только гасит флаг, без sys.exit: SystemExit из
        # обработчика прилетал в произвольную точку — в том числе посреди
        # bulk_create.
        flag = self.install_shutdown()

        def _cycle():
            if only == "taker":
                n = fetch_taker_buy_sell(pairs)
                self.stdout.write(f"Taker Buy/Sell: +{n} записей")
            elif only == "liq_levels":
                n = compute_estimated_liq_levels(pairs)
                self.stdout.write(f"Estimated Liq Levels: {n} snapshots")
            else:
                result = collect_all_extra_derivatives(pairs)
                self.stdout.write(
                    f"Taker: +{result['taker_buy_sell']}, LiqLevels: {result['liq_levels']}"
                )

        self.run_periodic(
            _cycle,
            flag=flag,
            loop=loop,
            interval_sec=interval_sec,
            next_message=f"Следующий цикл через {options['interval']} мин...",
            error_prefix="Ошибка",
        )
