import time
import asyncio
import logging
from django.core.management.base import BaseCommand
from crypto_analysis.ml_models.train_models import train_and_save_models # Убедитесь, что эта функция существует

logger = logging.getLogger(__name__)

class Command(BaseCommand):
    """
    Обучает все модели на основе последних подготовленных данных из CSV-файлов.
    """
    help = "Шаг 2: Обучение моделей на подготовленных данных."

    def handle(self, *args, **kwargs):
        self.stdout.write(self.style.SUCCESS("🚀 Запуск обучения моделей..."))
        start_time = time.time()

        try:
            # Запускаем синхронную функцию обучения в отдельном потоке
            asyncio.run(asyncio.to_thread(train_and_save_models))
            
            total_time = time.time() - start_time
            self.stdout.write(self.style.SUCCESS(f"\n✅ Обучение всех моделей завершено за {total_time:.2f} сек!"))

        except Exception as e:
            logger.error(f"Ошибка при обучении моделей: {e}", exc_info=True)
            self.stdout.write(self.style.ERROR(f"Критическая ошибка: {e}")) 