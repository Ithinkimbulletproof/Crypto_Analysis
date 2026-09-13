import asyncio
import logging
import time

from django.core.management.base import BaseCommand, CommandError
from django.db import close_old_connections
from django.db.utils import InterfaceError, OperationalError

from crypto_analysis.fetching.data_fetcher import run_complete_data_fetch
from crypto_analysis.preprocess.data_aggregator import save_csv_files_by_currency
from crypto_analysis.preprocess.data_preprocessing import (
    preprocess_data as indicator_preprocess,
)

logger = logging.getLogger(__name__)

DB_RETRY_ATTEMPTS = 3
DB_RETRY_DELAY = 5


def _run_with_db_retry(func, label: str):
    """
    Выполнить func() с авто-переподключением к БД при обрыве соединения.

    Ретраятся только настоящие ошибки БД (OperationalError/InterfaceError).
    Раньше тип определялся по строке имени класса и по подстроке "connection"
    в тексте: InterfaceError не ловился вовсе, а сетевой таймаут к бирже
    ретраился как ошибка БД.
    """
    last_error: Exception | None = None
    for attempt in range(1, DB_RETRY_ATTEMPTS + 1):
        try:
            return func()
        except (OperationalError, InterfaceError) as e:
            last_error = e
            if attempt >= DB_RETRY_ATTEMPTS:
                break
            logger.warning(
                f"   [{label}] Обрыв соединения с БД (попытка {attempt}/{DB_RETRY_ATTEMPTS}): {e}"
            )
            close_old_connections()
            time.sleep(DB_RETRY_DELAY * attempt)
    raise last_error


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
            await asyncio.to_thread(_run_with_db_retry, indicator_preprocess, "индикаторы")
            logger.info(f"   ...индикаторы рассчитаны за {time.time() - start_time:.2f} сек")

            # Шаг 3: Агрегация и сохранение CSV
            logger.info("3. Агрегация данных и сохранение в CSV...")
            start_time = time.time()
            await asyncio.to_thread(_run_with_db_retry, save_csv_files_by_currency, "агрегация")
            logger.info(f"   ...данные сохранены за {time.time() - start_time:.2f} сек")

            total_time = time.time() - start_total_time
            logger.info(f"\n✅ Вся подготовка данных завершена за {total_time:.2f} сек!")

        except Exception as e:
            # Раньше исключение проглатывалось, и команда всегда завершалась
            # кодом 0: вызывающие (live_monitor, make_predictions) не могли
            # отличить успешную подготовку от провала и шли торговать
            # на вчерашних CSV.
            logger.error(f"Ошибка при подготовке данных: {e}", exc_info=True)
            raise CommandError(f"Подготовка данных не завершена: {e}") from e
