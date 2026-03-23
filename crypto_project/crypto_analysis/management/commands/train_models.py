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

            horizons = ["24h"]
            cycle_results = []
            skipped_pairs = []

            for currency, data in data_by_currency.items():
                if "unified" not in data or "processed" not in data:
                    logger.warning(f'Пропуск валюты {currency}: отсутствуют unified или processed данные.')
                    skipped_pairs.append((currency, "missing_data"))
                    continue

                df_unified = data['unified']
                df_processed = data['processed']

                for horizon in horizons:
                    logger.info(f'--- Начинаем обучение для {currency} на горизонте {horizon} ---')

                    result = train_all_models(
                        df_unified=df_unified,
                        df_processed=df_processed,
                        currency=currency,
                        horizon=horizon,
                        detailed_eval_logs=False,
                    )
                    logger.info(f'--- Обучение для {currency} на горизонте {horizon} завершено ---')
                    if isinstance(result, dict):
                        cycle_results.append(result)
                    else:
                        cycle_results.append(
                            {
                                "currency": currency,
                                "horizon": horizon,
                                "holdout_size": 0,
                                "evaluated_models": 0,
                                "best_model": "",
                                "best_f1": 0.0,
                                "best_roc_auc": 0.0,
                                "status": "no_result",
                                "labels_all": "",
                                "labels_holdout": "",
                                "imbalance_all": 0.0,
                                "imbalance_holdout": 0.0,
                                "holdout_classes": 0,
                            }
                        )

            logger.info("\n📊 Краткая сводка обучения по всему циклу")
            logger.info("(S/H/L = доли SHORT/HOLD/LONG в %; Imb = max%−min%, чем меньше — тем ровнее классы)")
            logger.info("-" * 140)
            logger.info(
                f"{'Currency':<12} {'Hor':<5} {'Status':<12} {'Hold':>6} {'Cls':>3} "
                f"{'All S/H/L%':<12} {'ImbA':>5} "
                f"{'Hld S/H/L%':<12} {'ImbH':>5} "
                f"{'F1':>7} {'ROC':>7}  {'Best'}"
            )
            logger.info("-" * 140)
            for row in cycle_results:
                logger.info(
                    f"{str(row.get('currency', '')):<12} "
                    f"{str(row.get('horizon', '')):<5} "
                    f"{str(row.get('status', '')):<12} "
                    f"{int(row.get('holdout_size', 0)):>6} "
                    f"{int(row.get('holdout_classes', 0)):>3} "
                    f"{str(row.get('labels_all', '') or '—'):<12} "
                    f"{float(row.get('imbalance_all', 0.0)):>5.1f} "
                    f"{str(row.get('labels_holdout', '') or '—'):<12} "
                    f"{float(row.get('imbalance_holdout', 0.0)):>5.1f} "
                    f"{float(row.get('best_f1', 0.0)):>7.4f} "
                    f"{float(row.get('best_roc_auc', 0.0)):>7.4f}  "
                    f"{str(row.get('best_model', ''))}"
                )
            if skipped_pairs:
                logger.info("-" * 140)
                logger.info(f"Пропущено валют: {len(skipped_pairs)}")
                logger.info(", ".join(f"{c}:{r}" for c, r in skipped_pairs[:20]))

            logger.info('✅ Все модели успешно обучены!')

        except Exception as e:
            logger.critical(f'Критическая ошибка: {e}', exc_info=True)
