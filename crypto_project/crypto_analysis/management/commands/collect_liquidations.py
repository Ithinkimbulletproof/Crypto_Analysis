"""
Django management command: collect_liquidations

Запускает WebSocket-коллектор ликвидаций Bybit для всех CRYPTOPAIRS.
Работает бесконечно (Ctrl+C для остановки).

Использование:
    python manage.py collect_liquidations
    python manage.py collect_liquidations --pairs BTC/USDT,ETH/USDT
    python manage.py collect_liquidations --batch 100
"""

from crypto_analysis.fetching.liquidation_collector import LiquidationCollector
from crypto_analysis.management.commands._collector_base import CollectorCommand


class Command(CollectorCommand):
    help = "Сбор данных ликвидаций Bybit через WebSocket (бесконечный процесс)"

    def add_arguments(self, parser):
        self.add_pairs_argument(
            parser,
            help="Пары через запятую (BTC/USDT,ETH/USDT). По умолчанию — все CRYPTOPAIRS из .env",
        )
        self.add_batch_argument(parser)

    def handle(self, *args, **options):
        symbols = self.resolve_symbols(options)
        self.stdout.write(
            self.style.SUCCESS(
                f"Запуск коллектора ликвидаций для {len(symbols)} пар: {', '.join(symbols)}"
            )
        )

        collector = LiquidationCollector(symbols=symbols, batch_size=options["batch"])
        self.run_ws_collector(collector, message="\nОстановка коллектора…")
