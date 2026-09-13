"""
Django management command: collect_funding_rates.

Собирает точные funding rates с Bybit / Binance / OKX, включая predicted rate
на следующий цикл. Пишется в FundingRatePrecise.

Использование:
    python manage.py collect_funding_rates
    python manage.py collect_funding_rates --loop --interval 30
    python manage.py collect_funding_rates --pairs BTC/USDT,ETH/USDT
"""

from crypto_analysis.fetching.funding_rate_collector import collect_funding_rates
from crypto_analysis.management.commands._collector_base import CollectorCommand


class Command(CollectorCommand):
    help = "Сбор точных funding rates (Bybit+Binance+OKX) → FundingRatePrecise"

    def add_arguments(self, parser):
        self.add_pairs_argument(parser, help=None)
        self.add_loop_argument(parser)
        self.add_interval_argument(parser, default=30, help="Интервал минут (default 30)")

    def handle(self, *args, **options):
        pairs = self.resolve_pairs(options)

        loop = options["loop"]
        interval_sec = options["interval"] * 60

        # Обработчик сигнала только гасит флаг, без sys.exit: SystemExit из
        # обработчика прилетал в произвольную точку — в том числе посреди
        # bulk_create.
        flag = self.install_shutdown()

        self.stdout.write(
            self.style.SUCCESS(f"Funding rates collector: pairs={len(pairs)} loop={loop}")
        )

        def _cycle():
            res = collect_funding_rates(pairs)
            self.stdout.write(f"bybit={res['bybit']} binance={res['binance']} okx={res['okx']}")

        self.run_periodic(
            _cycle,
            flag=flag,
            loop=loop,
            interval_sec=interval_sec,
            next_message=f"Next cycle in {options['interval']} min",
            error_prefix="Funding cycle error",
        )
