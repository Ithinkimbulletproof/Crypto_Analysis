"""
Django management command: collect_orderbook

Запускает WebSocket-коллектор orderbook (Bybit, depth 50).
Каждые 60 секунд агрегирует microstructure features и сохраняет в DB.
Работает бесконечно.

Использование:
    python manage.py collect_orderbook
    python manage.py collect_orderbook --pairs BTC/USDT,ETH/USDT
    python manage.py collect_orderbook --interval 30
"""

from crypto_analysis.fetching.orderbook_collector import OrderbookCollector
from crypto_analysis.management.commands._collector_base import CollectorCommand


class Command(CollectorCommand):
    help = "Сбор orderbook microstructure features через Bybit WebSocket (бесконечный процесс)"

    def add_arguments(self, parser):
        self.add_pairs_argument(parser)
        self.add_interval_argument(
            parser,
            default=60,
            help="Интервал агрегации в секундах (default: 60)",
        )

    def handle(self, *args, **options):
        symbols = self.resolve_symbols(options)
        self.stdout.write(
            self.style.SUCCESS(
                f"Запуск orderbook коллектора для {len(symbols)} пар "
                f"(агрегация каждые {options['interval']}с)"
            )
        )

        collector = OrderbookCollector(symbols=symbols, aggregate_sec=options["interval"])
        self.run_ws_collector(collector, message="\nОстановка orderbook коллектора…")
