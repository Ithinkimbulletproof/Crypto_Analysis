from django.core.management.base import BaseCommand
from crypto_analysis.models import (
    IndicatorData,
    MarketData,
    CryptoPrediction,
    DerivativesData,
    LiquidationData,
)


class Command(BaseCommand):
    help = "Удаляет все данные из указанных моделей"

    def handle(self, *args, **kwargs):
        tables = [
            ("IndicatorData", IndicatorData),
            ("MarketData", MarketData),
            ("CryptoPrediction", CryptoPrediction),
            ("DerivativesData", DerivativesData),
            ("LiquidationData", LiquidationData),
        ]
        for name, model in tables:
            count, _ = model.objects.all().delete()
            self.stdout.write(f"  {name}: удалено {count}")

        self.stdout.write(self.style.SUCCESS("Все данные успешно удалены"))
