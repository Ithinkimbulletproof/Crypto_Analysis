import logging
import time
import os
import pandas as pd
import numpy as np
from django.core.management.base import BaseCommand
from crypto_analysis.ml_models.predictions import make_predictions
from crypto_analysis.management.commands.backtest import DEFAULT_LOOKBACK


class Command(BaseCommand):
    # --- Описание команды для Django ---
    help = "Шаг 3: Создание предсказаний на основе готовых данных."

    def handle(self, *args, **kwargs):
        # --- Инициализация и настройка ---
        logging.info("🚀 Запуск создания предсказаний...")
        start_time = time.time()

        DATA_DIR = "data_exports"
        PREDICTIONS_DIR = "predictions"
        os.makedirs(PREDICTIONS_DIR, exist_ok=True)

        try:
            # --- Поиск и обработка файлов с унифицированными данными ---
            # Проверяем наличие файлов, созданных на шаге prepare_data.
            unified_files = [f for f in os.listdir(DATA_DIR) if f.startswith("unified_data_") and f.endswith(".csv")]
            if not unified_files:
                logging.error(f"Не найдены файлы с данными в '{DATA_DIR}'. Сначала запустите 'prepare_data'.")
                return

            # Извлекаем названия валют из имен файлов
            currencies = sorted(set(f.replace("unified_data_", "").replace(".csv", "") for f in unified_files))

            # --- Цикл по каждой валюте для создания предсказаний ---
            for currency in currencies:
                try:
                    logging.info(f"\nПредсказания для {currency}...")

                    # Загрузка унифицированных данных для текущей валюты
                    df_unified = pd.read_csv(os.path.join(DATA_DIR, f"unified_data_{currency}.csv"))
                    
                    # Преобразование колонки 'date' в формат datetime
                    if np.issubdtype(df_unified["date"].dtype, np.number):
                        df_unified["date"] = pd.to_datetime(df_unified["date"], unit="s")
                    else:
                        df_unified["date"] = pd.to_datetime(df_unified["date"])

                    # --- Проверка достаточности данных и генерация предсказаний ---
                    if len(df_unified) >= DEFAULT_LOOKBACK:
                        # Берем последнее окно данных, необходимое для предсказания
                        window = df_unified.tail(DEFAULT_LOOKBACK)
                        # Вызов основной функции для создания предсказаний
                        results = make_predictions(window, lookback=DEFAULT_LOOKBACK, currency=currency) # Добавил currency
                    else:
                        logging.warning(f"   Недостаточно данных для предсказания для {currency}. Пропускаем.")
                        continue

                    # --- Логирование и сохранение результатов предсказаний ---
                    for horizon, res in results.items():
                        logging.info(
                            f"   {currency} {horizon}: SIGNAL={res['signal']} CONF={res['confidence']:.2f}"
                        )

                    # Преобразование результатов в DataFrame и сохранение в CSV
                    df_pred = pd.DataFrame([{"currency": currency, "horizon": h, **res} for h, res in results.items()])
                    df_pred.to_csv(os.path.join(PREDICTIONS_DIR, f"predictions_{currency}.csv"), index=False)

                except Exception as e:
                    # Обработка ошибок для конкретной валюты
                    logging.error(f"   Ошибка предсказания для {currency}: {e}")

            # --- Завершение работы и вывод общего времени выполнения ---
            total_time = time.time() - start_time
            logging.info(f"\n✅ Предсказания для всех валют созданы за {total_time:.2f} сек!")

        except Exception as e:
            # Обработка критических ошибок на уровне всей команды
            logging.error(f"Критическая ошибка: {e}")
