import logging
import time
import os
import pandas as pd
import numpy as np
from django.core.management.base import BaseCommand
from crypto_analysis.ml_models.predictions import make_predictions
from crypto_analysis.management.commands.backtest import DEFAULT_LOOKBACK


class Command(BaseCommand):
    help = "Шаг 3: Создание предсказаний на основе готовых данных."

    def handle(self, *args, **kwargs):
        logging.info("🚀 Запуск создания предсказаний...")
        start_time = time.time()

        DATA_DIR = "data_exports"
        PREDICTIONS_DIR = "predictions"
        os.makedirs(PREDICTIONS_DIR, exist_ok=True)

        try:
            unified_files = [f for f in os.listdir(DATA_DIR) if f.startswith("unified_data_") and f.endswith(".csv")]
            if not unified_files:
                logging.error(f"Не найдены файлы с данными в '{DATA_DIR}'. Сначала запустите 'prepare_data'.")
                return

            currencies = sorted(set(f.replace("unified_data_", "").replace(".csv", "") for f in unified_files))

            for currency in currencies:
                try:
                    logging.info(f"\nПредсказания для {currency}...")

                    df_unified = pd.read_csv(os.path.join(DATA_DIR, f"unified_data_{currency}.csv"))
                    
                    if np.issubdtype(df_unified["date"].dtype, np.number):
                        df_unified["date"] = pd.to_datetime(df_unified["date"], unit="s")
                    else:
                        df_unified["date"] = pd.to_datetime(df_unified["date"])

                    if len(df_unified) >= DEFAULT_LOOKBACK:
                        window = df_unified.tail(DEFAULT_LOOKBACK)
                        results = make_predictions(window, lookback=DEFAULT_LOOKBACK)
                    else:
                        logging.warning(f"   Недостаточно данных для предсказания для {currency}.")
                        continue

                    for horizon, res in results.items():
                        logging.info(
                            f"   {currency} {horizon}: SIGNAL={res['signal']} CONF={res['confidence']:.2f}"
                        )

                    df_pred = pd.DataFrame([{"currency": currency, "horizon": h, **res} for h, res in results.items()])
                    df_pred.to_csv(os.path.join(PREDICTIONS_DIR, f"predictions_{currency}.csv"), index=False)

                except Exception as e:
                    logging.error(f"   Ошибка предсказания для {currency}: {e}")

            total_time = time.time() - start_time
            logging.info(f"\n✅ Предсказания для всех валют созданы за {total_time:.2f} сек!")

        except Exception as e:
            logging.error(f"Критическая ошибка: {e}")
