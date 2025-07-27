from django.core.management.base import BaseCommand
from crypto_analysis.models import (
    IndicatorData,
    MarketData,
    CryptoPrediction,
)


class Command(BaseCommand):
    # --- Описание команды для Django ---
    help = "Удаляет все данные из указанных моделей"

    def handle(self, *args, **kwargs):
        # --- Удаление данных из моделей ---
        # Удаление всех записей из таблиц IndicatorData, MarketData и CryptoPrediction.
        IndicatorData.objects.all().delete()
        MarketData.objects.all().delete()
        CryptoPrediction.objects.all().delete()
        self.stdout.write(self.style.SUCCESS("Все данные успешно удалены"))
