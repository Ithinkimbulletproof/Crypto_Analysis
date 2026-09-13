"""
Django management command: collect_trades.

Запускает WebSocket-коллектор raw trades (Bybit publicTrade) для SIGNAL_PAIRS.
Работает бесконечно. Flush per-minute агрегатов в TradeAggregate + dollar bars
в DollarBar каждые ~30 секунд.

Использование:
    python manage.py collect_trades
    python manage.py collect_trades --pairs BTC/USDT,ETH/USDT
"""

from django.conf import settings

from crypto_analysis.fetching.trades_collector import TradesCollector
from crypto_analysis.management.commands._collector_base import CollectorCommand


class Command(CollectorCommand):
    help = "Сбор raw trades (Bybit) с агрегацией в TradeAggregate + DollarBar"

    def add_arguments(self, parser):
        self.add_pairs_argument(
            parser,
            help="Пары через запятую. По умолчанию — CRYPTOPAIRS (все монеты для ML)",
        )
        parser.add_argument(
            "--signal-only",
            action="store_true",
            help="Собирать только SIGNAL_PAIRS (меньше WS-трафика, для live-режима)",
        )

    def handle(self, *args, **options):
        if options.get("signal_only"):
            default_pairs = list(getattr(settings, "SIGNAL_PAIRS", []) or settings.CRYPTOPAIRS)
        else:
            # По умолчанию собираем raw trades по ВСЕМ парам CRYPTOPAIRS,
            # т.к. для ML нужны order-flow / whale / VPIN фичи на всех монетах.
            default_pairs = list(settings.CRYPTOPAIRS)

        symbols = self.resolve_symbols(options, default=default_pairs)
        self.stdout.write(
            self.style.SUCCESS(
                f"Запуск TradesCollector для {len(symbols)} пар: {', '.join(symbols)}"
            )
        )

        collector = TradesCollector(symbols=symbols)
        self.run_ws_collector(collector, message="\nОстановка TradesCollector…")
