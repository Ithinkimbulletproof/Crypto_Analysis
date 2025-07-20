import time
import os
import asyncio
import logging
import pandas as pd
from django.core.management.base import BaseCommand
from crypto_analysis.ml_models.predictions import make_predictions

logger = logging.getLogger(__name__)

class Command(BaseCommand):
    """
    Делает предсказания для всех валют, используя последние данные и обученные модели.
    """
    help = "Шаг 3: Создание предсказаний на основе готовых данных."

    def handle(self, *args, **kwargs):
        self.stdout.write(self.style.SUCCESS("🚀 Запуск создания предсказаний..."))
        start_time = time.time()
        
        DATA_DIR = "data_exports"
        PREDICTIONS_DIR = "predictions"
        os.makedirs(PREDICTIONS_DIR, exist_ok=True)

        try:
            unified_files = [f for f in os.listdir(DATA_DIR) if f.startswith("unified_data_") and f.endswith(".csv")]
            if not unified_files:
                self.stdout.write(self.style.ERROR(f"Не найдены файлы с данными в '{DATA_DIR}'. Сначала запустите 'prepare_data'."))
                return

            currencies = sorted(set(f.replace("unified_data_", "").replace(".csv", "") for f in unified_files))
            
            for currency in currencies:
                try:
                    self.stdout.write(f"\nПредсказания для {currency}...")
                    
                    # Загружаем последние данные для этой валюты
                    df_unified = pd.read_csv(os.path.join(DATA_DIR, f"unified_data_{currency}.csv"))
                    
                    # Передаем весь датафрейм, т.к. make_predictions сама возьмет последние данные
                    results = make_predictions(df_unified) 

                    for horizon, res in results.items():
                        self.stdout.write(self.style.SUCCESS(
                            f"   {currency} {horizon}: SIGNAL={res['signal']} CONF={res['confidence']:.2f}"
                        ))
                    
                    # Сохраняем предсказания
                    df_pred = pd.DataFrame([{"currency": currency, "horizon": h, **res} for h, res in results.items()])
                    df_pred.to_csv(os.path.join(PREDICTIONS_DIR, f"predictions_{currency}.csv"), index=False)

                except Exception as e:
                    self.stdout.write(self.style.ERROR(f"   Ошибка предсказания для {currency}: {e}"))

            total_time = time.time() - start_time
            self.stdout.write(self.style.SUCCESS(f"\n✅ Предсказания для всех валют созданы за {total_time:.2f} сек!"))

        except Exception as e:
            logger.error(f"Критическая ошибка при создании предсказаний: {e}", exc_info=True)
            self.stdout.write(self.style.ERROR(f"Критическая ошибка: {e}")) 