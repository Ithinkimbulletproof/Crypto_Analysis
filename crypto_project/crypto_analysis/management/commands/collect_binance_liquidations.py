"""
Django management command: collect_binance_liquidations

Запускает WebSocket-коллектор ликвидаций Binance Futures.
Работает бесконечно параллельно с Bybit-коллектором (collect_liquidations).

Использование:
    python manage.py collect_binance_liquidations
    python manage.py collect_binance_liquidations --pairs BTC/USDT,ETH/USDT
    python manage.py collect_binance_liquidations --all
    python manage.py collect_binance_liquidations --batch 100
"""

from crypto_analysis.fetching.binance_liquidation_collector import BinanceLiquidationCollector
from crypto_analysis.management.commands._collector_base import CollectorCommand


class Command(CollectorCommand):
    help = "Сбор ликвидаций Binance Futures через WebSocket (бесконечный процесс)"

    def add_arguments(self, parser):
        self.add_pairs_argument(
            parser,
            help="Пары через запятую (BTC/USDT,ETH/USDT). По умолчанию — SIGNAL_PAIRS.",
        )
        parser.add_argument(
            "--all",
            action="store_true",
            help="Собирать ликвидации по ВСЕМ символам Binance (без фильтра).",
        )
        self.add_batch_argument(parser)

    def handle(self, *args, **options):
        if options["all"]:
            symbols = None
            self.stdout.write(self.style.SUCCESS("Запуск Binance коллектора для ВСЕХ символов"))
        else:
            symbols = self.resolve_symbols(options)
            self.stdout.write(
                self.style.SUCCESS(
                    f"Запуск Binance коллектора для {len(symbols)} пар: {', '.join(symbols)}"
                )
            )

        collector = BinanceLiquidationCollector(symbols=symbols, batch_size=options["batch"])
        self.run_ws_collector(collector, message="\nОстановка Binance коллектора…")
