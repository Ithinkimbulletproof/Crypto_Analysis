import time
import asyncio
import logging
from django.core.management.base import BaseCommand
from crypto_analysis.fetching.data_fetcher import run_complete_data_fetch
from crypto_analysis.preprocess.data_preprocessing import (
    preprocess_data as indicator_preprocess,
)
from crypto_analysis.preprocess.data_aggregator import save_csv_files_by_currency
from crypto_analysis.ml_models.train_models import train_and_save_models

logger = logging.getLogger(__name__)


class Command(BaseCommand):
    help = "Получает данные с бирж, рассчитывает индикаторы и сохраняет данные для каждой криптовалюты в отдельный CSV"

    def handle(self, *args, **kwargs):
        asyncio.run(self.async_handle(*args, **kwargs))

    async def async_handle(self, *args, **kwargs):
        start_total_time = time.time()
        try:
            self.stdout.write(self.style.SUCCESS("Запуск получения данных..."))
            start_time = time.time()
            await run_complete_data_fetch()
            self.stdout.write(
                self.style.SUCCESS(
                    f"Данные получены за {time.time() - start_time:.2f} сек"
                )
            )

            self.stdout.write(self.style.SUCCESS("Запуск расчёта индикаторов..."))
            start_time = time.time()
            await asyncio.to_thread(indicator_preprocess)
            self.stdout.write(
                self.style.SUCCESS(
                    f"Индикаторы рассчитаны за {time.time() - start_time:.2f} сек"
                )
            )

            self.stdout.write(
                self.style.SUCCESS("Сохранение данных по каждой валюте...")
            )
            start_time = time.time()
            save_path = await asyncio.to_thread(save_csv_files_by_currency)
            self.stdout.write(
                self.style.SUCCESS(
                    f"Данные сохранены за {time.time() - start_time:.2f} сек"
                )
            )

            self.stdout.write(self.style.SUCCESS("Запуск обучения моделей..."))
            start_time = time.time()
            await asyncio.to_thread(train_and_save_models)
            self.stdout.write(
                self.style.SUCCESS(
                    f"Обучение моделей завершено за {time.time() - start_time:.2f} сек"
                )
            )

            self.stdout.write(self.style.SUCCESS("Готово!"))
        except Exception as e:
            logger.error(f"Ошибка: {e}")
            self.stdout.write(self.style.ERROR(f"Ошибка: {e}"))
