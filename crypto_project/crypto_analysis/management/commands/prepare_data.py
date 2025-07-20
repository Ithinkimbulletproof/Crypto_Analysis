import time
import asyncio
import logging
from django.core.management.base import BaseCommand
from crypto_analysis.fetching.data_fetcher import run_complete_data_fetch
from crypto_analysis.preprocess.data_preprocessing import (
    preprocess_data as indicator_preprocess,
)
from crypto_analysis.preprocess.data_aggregator import save_csv_files_by_currency

logger = logging.getLogger(__name__)

class Command(BaseCommand):
    """
    Обновляет рыночные данные, рассчитывает индикаторы и сохраняет агрегированные CSV-файлы.
    """
    help = "Шаг 1: Подготовка всех данных для обучения и предсказаний."

    def handle(self, *args, **kwargs):
        asyncio.run(self.async_handle(*args, **kwargs))

    async def async_handle(self, *args, **kwargs):
        self.stdout.write(self.style.SUCCESS("🚀 Запуск полного цикла подготовки данных..."))
        start_total_time = time.time()

        try:
            # Шаг 1: Получение данных
            self.stdout.write("1. Получение свежих данных с бирж...")
            start_time = time.time()
            await run_complete_data_fetch()
            self.stdout.write(self.style.SUCCESS(f"   ...данные получены за {time.time() - start_time:.2f} сек"))

            # Шаг 2: Расчёт индикаторов
            self.stdout.write("2. Расчёт технических индикаторов...")
            start_time = time.time()
            await asyncio.to_thread(indicator_preprocess)
            self.stdout.write(self.style.SUCCESS(f"   ...индикаторы рассчитаны за {time.time() - start_time:.2f} сек"))

            # Шаг 3: Агрегация и сохранение CSV
            self.stdout.write("3. Агрегация данных и сохранение в CSV...")
            start_time = time.time()
            await asyncio.to_thread(save_csv_files_by_currency)
            self.stdout.write(self.style.SUCCESS(f"   ...данные сохранены за {time.time() - start_time:.2f} сек"))

            total_time = time.time() - start_total_time
            self.stdout.write(self.style.SUCCESS(f"\n✅ Вся подготовка данных завершена за {total_time:.2f} сек!"))

        except Exception as e:
            logger.error(f"Ошибка при подготовке данных: {e}", exc_info=True)
            self.stdout.write(self.style.ERROR(f"Критическая ошибка: {e}")) 