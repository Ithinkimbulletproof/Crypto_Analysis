"""
Полная очистка рыночных таблиц.

Команда необратимо стирает историю, на которой обучаются модели, поэтому
по умолчанию она ничего не удаляет: сначала печатает, сколько строк будет
удалено, и требует подтверждения (или флага --noinput для скриптов).

    python manage.py delete_all_data --dry-run
    python manage.py delete_all_data
    python manage.py delete_all_data --noinput
"""

from django.core.management.base import BaseCommand, CommandError

from crypto_analysis.models import (
    CryptoPrediction,
    DerivativesData,
    IndicatorData,
    LiquidationData,
    MarketData,
)

CONFIRM_WORD = "DELETE"


class Command(BaseCommand):
    help = "Удаляет все данные из рыночных таблиц (с подтверждением)"

    def add_arguments(self, parser):
        parser.add_argument(
            "--dry-run",
            action="store_true",
            help="Только показать количество строк по таблицам, ничего не удалять.",
        )
        parser.add_argument(
            "--noinput",
            "--no-input",
            action="store_true",
            dest="noinput",
            help="Не спрашивать подтверждение (для скриптов).",
        )

    def handle(self, *args, **options):
        tables = [
            ("IndicatorData", IndicatorData),
            ("MarketData", MarketData),
            ("CryptoPrediction", CryptoPrediction),
            ("DerivativesData", DerivativesData),
            ("LiquidationData", LiquidationData),
        ]

        counts = {name: model.objects.count() for name, model in tables}
        total = sum(counts.values())

        self.stdout.write("Будет удалено:")
        for name, _model in tables:
            self.stdout.write(f"  {name}: {counts[name]} строк")
        self.stdout.write(f"  ИТОГО: {total} строк")

        if options["dry_run"]:
            self.stdout.write(self.style.WARNING("--dry-run: ничего не удалено."))
            return

        if total == 0:
            self.stdout.write("Таблицы уже пусты — удалять нечего.")
            return

        if not options["noinput"]:
            self.stdout.write(
                self.style.WARNING(
                    "Это необратимо: вся история рынка, на которой обучаются модели, будет стёрта."
                )
            )
            answer = input(f"Введите {CONFIRM_WORD} для подтверждения: ").strip()
            if answer != CONFIRM_WORD:
                raise CommandError("Подтверждение не получено — удаление отменено.")

        for name, model in tables:
            deleted, _ = model.objects.all().delete()
            self.stdout.write(f"  {name}: удалено {deleted}")

        self.stdout.write(self.style.SUCCESS("Все данные успешно удалены"))
