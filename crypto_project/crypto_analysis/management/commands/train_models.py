import logging
from django.core.management.base import BaseCommand
import warnings
from crypto_analysis.ml_models.train_models import train_all_models
from crypto_analysis.ml_models.hyperparams_tuner import load_and_preprocess_data_by_currency

warnings.filterwarnings("ignore", category=RuntimeWarning)

logger = logging.getLogger(__name__)


class Command(BaseCommand):
    help = 'Запускает обучение моделей машинного обучения для всех доступных криптовалют.'

    def handle(self, *args, **options):
        logger.info('🚀 Запуск обучения моделей...')

        try:
            logger.info('Шаг 1/3: Загрузка и предобработка данных...')
            data_by_currency = load_and_preprocess_data_by_currency()

            if not data_by_currency:
                logger.error('Не найдены данные для обучения. Убедитесь, что файлы data_exports/ существуют.')
                return

            logger.info(f'Данные успешно загружены для валют: {list(data_by_currency.keys())}')

            horizons = ["1h", "24h"]

            for currency, data in data_by_currency.items():
                if "unified" not in data or "processed" not in data:
                    logger.warning(f'Пропуск валюты {currency}: отсутствуют unified или processed данные.')
                    continue

                df_unified = data['unified']
                df_processed = data['processed']

                for horizon in horizons:
                    logger.info(f'--- Начинаем обучение для {currency} на горизонте {horizon} ---')

                    train_all_models(
                        df_unified=df_unified,
                        df_processed=df_processed,
                        currency=currency,
                        horizon=horizon
                    )
                    logger.info(f'--- Обучение для {currency} на горизонте {horizon} завершено ---')

            logger.info('✅ Все модели успешно обучены!')

        except Exception as e:
            logger.critical(f'Критическая ошибка: {e}', exc_info=True)
