import time
import asyncio
import logging
from django.core.management.base import BaseCommand
from django.db import close_old_connections
from crypto_analysis.fetching.data_fetcher import run_complete_data_fetch
from crypto_analysis.preprocess.data_preprocessing import (
    preprocess_data as indicator_preprocess,
)
from crypto_analysis.preprocess.data_aggregator import save_csv_files_by_currency

logger = logging.getLogger(__name__)

DB_RETRY_ATTEMPTS = 3
DB_RETRY_DELAY = 5


def _run_with_db_retry(func, label: str):
    """Выполнить func() с авто-переподключением к БД при обрыве соединения."""
    for attempt in range(1, DB_RETRY_ATTEMPTS + 1):
        try:
            return func()
        except Exception as e:
            is_db_error = "OperationalError" in type(e).__name__ or "connection" in str(e).lower()
            if is_db_error and attempt < DB_RETRY_ATTEMPTS:
                logger.warning(
                    f"   [{label}] Обрыв соединения с БД (попытка {attempt}/{DB_RETRY_ATTEMPTS}): {e}"
                )
                close_old_connections()
                time.sleep(DB_RETRY_DELAY * attempt)
                continue
            raise


class Command(BaseCommand):
    help = "Шаг 1: Подготовка всех данных для обучения и предсказаний."

    def handle(self, *args, **kwargs):
        asyncio.run(self.async_handle(*args, **kwargs))

    async def async_handle(self, *args, **kwargs):
        logger.info("🚀 Запуск полного цикла подготовки данных...")
        start_total_time = time.time()

        try:
            # Шаг 1: Получение данных
            logger.info("1. Получение свежих данных с бирж...")
            start_time = time.time()
            await run_complete_data_fetch()
            logger.info(f"   ...данные получены за {time.time() - start_time:.2f} сек")

            # Шаг 2: Расчёт индикаторов
            logger.info("2. Расчёт технических индикаторов...")
            start_time = time.time()
            await asyncio.to_thread(
                _run_with_db_retry, indicator_preprocess, "индикаторы"
            )
            logger.info(f"   ...индикаторы рассчитаны за {time.time() - start_time:.2f} сек")

            # Шаг 3: Агрегация и сохранение CSV
            logger.info("3. Агрегация данных и сохранение в CSV...")
            start_time = time.time()
            await asyncio.to_thread(
                _run_with_db_retry, save_csv_files_by_currency, "агрегация"
            )
            logger.info(f"   ...данные сохранены за {time.time() - start_time:.2f} сек")

            total_time = time.time() - start_total_time
            logger.info(f"\n✅ Вся подготовка данных завершена за {total_time:.2f} сек!")

        except Exception as e:
            logger.error(f"Ошибка при подготовке данных: {e}", exc_info=True)
            logger.error(f"Критическая ошибка: {e}")
