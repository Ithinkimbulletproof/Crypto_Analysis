"""
Одноразовая (идемпотентная) миграция Fear & Greed Index
из MarketData (cryptocurrency='FEAR_GREED') в SentimentData
(source='fear_greed', symbol='GLOBAL').

Почему:
    Исторически F&G хранился в MarketData как fake-OHLCV ряд
    (close_price = raw 0..100). Это семантически неверно — индекс не
    является рыночными ценами, и из-за присутствия в MarketData его
    приходилось повсеместно исключать из агрегатов (exclude-set'ы).
    Теперь F&G живёт в единой таблице SentimentData (рядом с
    CoinGecko trending, news, lunarcrush и т.д.). data_aggregator
    читает raw_value из SentimentData и получает тот же fear_greed_index
    (0..100), который видели модели ранее → полная обратная совместимость.

Что делает команда:
    1. Переливает существующие FEAR_GREED-записи из MarketData в
       SentimentData (source='fear_greed', symbol='GLOBAL',
       raw_value=close_price, sentiment_score=(value-50)/50,
       timestamp нормализован к 12:00 UTC).
    2. С флагом --delete удаляет старые записи из MarketData.
    3. Идемпотентна: повторный запуск не создаёт дубликатов
       (благодаря unique_together + ignore_conflicts + проверке
       по timestamp__date).

Использование:
    python manage.py migrate_feargreed --dry-run       # показать, что будет сделано
    python manage.py migrate_feargreed                 # перелить (MarketData не трогаем)
    python manage.py migrate_feargreed --delete        # перелить + удалить из MarketData
"""

from datetime import UTC

from django.core.management.base import BaseCommand
from django.db import transaction

from crypto_analysis.models import MarketData, SentimentData


class Command(BaseCommand):
    help = "Миграция Fear & Greed Index: MarketData → SentimentData"

    def add_arguments(self, parser):
        parser.add_argument(
            "--dry-run",
            action="store_true",
            help="Только показать план, без записи в БД",
        )
        parser.add_argument(
            "--delete",
            action="store_true",
            help="После успешной переливки удалить старые записи MarketData.FEAR_GREED",
        )

    def handle(self, *args, **opts):
        dry_run = opts["dry_run"]
        do_delete = opts["delete"]

        md_qs = MarketData.objects.filter(cryptocurrency="FEAR_GREED")
        md_count = md_qs.count()
        self.stdout.write(f"MarketData.FEAR_GREED: {md_count} записей")

        sd_count_before = SentimentData.objects.filter(source="fear_greed", symbol="GLOBAL").count()
        self.stdout.write(f"SentimentData(fear_greed, GLOBAL) до: {sd_count_before} записей")

        if md_count == 0:
            self.stdout.write(
                self.style.WARNING("В MarketData нет записей FEAR_GREED — переливать нечего.")
            )
            if do_delete and not dry_run:
                self.stdout.write("Ничего не удаляем (пусто).")
            return

        existing_dates = set(
            SentimentData.objects.filter(source="fear_greed", symbol="GLOBAL").values_list(
                "timestamp__date", flat=True
            )
        )

        objs = []
        skipped_existing = 0
        skipped_bad_value = 0

        for row in md_qs.values("date", "close_price").iterator():
            dt = row["date"]
            val = row["close_price"]

            if val is None or val <= 0 or val > 100:
                skipped_bad_value += 1
                continue

            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=UTC)

            ts = dt.replace(hour=12, minute=0, second=0, microsecond=0)

            if ts.date() in existing_dates:
                skipped_existing += 1
                continue

            normalized = (float(val) - 50.0) / 50.0
            objs.append(
                SentimentData(
                    symbol="GLOBAL",
                    timestamp=ts,
                    source="fear_greed",
                    sentiment_score=round(normalized, 4),
                    raw_value=float(val),
                    volume_score=None,
                )
            )
            existing_dates.add(ts.date())

        self.stdout.write(
            f"К переливке: {len(objs)} | уже были: {skipped_existing} | "
            f"битых (val<=0 или >100 или None): {skipped_bad_value}"
        )

        if dry_run:
            self.stdout.write(self.style.NOTICE("DRY-RUN: запись в БД НЕ выполнена."))
            if do_delete:
                self.stdout.write(
                    self.style.NOTICE(
                        f"DRY-RUN: при реальном запуске было бы удалено "
                        f"{md_count} записей MarketData.FEAR_GREED"
                    )
                )
            return

        with transaction.atomic():
            if objs:
                SentimentData.objects.bulk_create(objs, ignore_conflicts=True)

            sd_count_after = SentimentData.objects.filter(
                source="fear_greed", symbol="GLOBAL"
            ).count()
            added = sd_count_after - sd_count_before
            self.stdout.write(
                self.style.SUCCESS(
                    f"SentimentData: было {sd_count_before} → стало {sd_count_after} (+{added})"
                )
            )

            if do_delete:
                deleted, _ = md_qs.delete()
                self.stdout.write(
                    self.style.SUCCESS(f"Удалено из MarketData: {deleted} записей FEAR_GREED")
                )

        self.stdout.write(self.style.SUCCESS("Миграция завершена."))
