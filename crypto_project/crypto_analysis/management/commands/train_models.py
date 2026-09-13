import logging
import warnings

from django.core.management.base import BaseCommand

from crypto_analysis.ml_models.hyperparams_tuner import load_and_preprocess_data_by_currency
from crypto_analysis.ml_models.train_models import train_all_models
from crypto_analysis.preprocess.data_quality import (
    MIN_QUALITY_SCORE_FOR_RETRAIN,
    is_retrain_allowed,
)

warnings.filterwarnings("ignore", category=RuntimeWarning)

logger = logging.getLogger(__name__)


class Command(BaseCommand):
    help = "Запускает обучение моделей машинного обучения для всех доступных криптовалют."

    def add_arguments(self, parser):
        parser.add_argument(
            "--force",
            action="store_true",
            help="Проигнорировать data-quality gate (не рекомендуется)",
        )
        parser.add_argument(
            "--quality-lookback",
            type=int,
            default=7,
            help="Сколько дней DataQualityEvent учитывать в gate",
        )

    def handle(self, *args, **options):
        logger.info("🚀 Запуск обучения моделей...")

        force = options.get("force", False)
        lookback = options.get("quality_lookback", 7)
        allowed, score, blocking = is_retrain_allowed(
            lookback_days=lookback,
            min_score=MIN_QUALITY_SCORE_FOR_RETRAIN,
        )
        logger.info(
            "Data Quality Gate (Phase 1.0): score=%.4f, blocking_events=%d, threshold=%.2f → %s",
            score,
            blocking,
            MIN_QUALITY_SCORE_FOR_RETRAIN,
            "OPEN" if allowed else "BLOCKED",
        )
        if not allowed:
            if not force:
                logger.error(
                    "❌ Ретрейн заблокирован data-quality gate. "
                    "Проверь `python manage.py check_data_quality` для деталей. "
                    "Чтобы форс-проход: --force"
                )
                return
            logger.warning(
                "⚠️ Data-quality gate сработал, но --force включён. "
                "Продолжаем обучение под ответственность оператора."
            )

        try:
            logger.info("Шаг 1/3: Загрузка и предобработка данных...")
            data_by_currency = load_and_preprocess_data_by_currency()

            if not data_by_currency:
                logger.error(
                    "Не найдены данные для обучения. Убедитесь, что файлы data_exports/ существуют."
                )
                return

            logger.info(f"Данные успешно загружены для валют: {list(data_by_currency.keys())}")

            horizons = ["24h"]
            cycle_results = []
            skipped_pairs = []

            for currency, data in data_by_currency.items():
                if "unified" not in data or "processed" not in data:
                    logger.warning(
                        f"Пропуск валюты {currency}: отсутствуют unified или processed данные."
                    )
                    skipped_pairs.append((currency, "missing_data"))
                    continue

                df_unified = data["unified"]
                df_processed = data["processed"]

                for horizon in horizons:
                    logger.info(f"--- Начинаем обучение для {currency} на горизонте {horizon} ---")

                    result = train_all_models(
                        df_unified=df_unified,
                        df_processed=df_processed,
                        currency=currency,
                        horizon=horizon,
                        detailed_eval_logs=False,
                    )
                    logger.info(f"--- Обучение для {currency} на горизонте {horizon} завершено ---")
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
            logger.info(
                "(S/H/L = доли SHORT/HOLD/LONG в %; Imb = max%−min%, чем меньше — тем ровнее классы)"
            )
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
                    f"{row.get('currency', '')!s:<12} "
                    f"{row.get('horizon', '')!s:<5} "
                    f"{row.get('status', '')!s:<12} "
                    f"{int(row.get('holdout_size', 0)):>6} "
                    f"{int(row.get('holdout_classes', 0)):>3} "
                    f"{row.get('labels_all', '') or '—'!s:<12} "
                    f"{float(row.get('imbalance_all', 0.0)):>5.1f} "
                    f"{row.get('labels_holdout', '') or '—'!s:<12} "
                    f"{float(row.get('imbalance_holdout', 0.0)):>5.1f} "
                    f"{float(row.get('best_f1', 0.0)):>7.4f} "
                    f"{float(row.get('best_roc_auc', 0.0)):>7.4f}  "
                    f"{row.get('best_model', '')!s}"
                )
            if skipped_pairs:
                logger.info("-" * 140)
                logger.info(f"Пропущено валют: {len(skipped_pairs)}")
                logger.info(", ".join(f"{c}:{r}" for c, r in skipped_pairs[:20]))

            logger.info("✅ Все модели успешно обучены!")

        except Exception as e:
            logger.critical(f"Критическая ошибка: {e}", exc_info=True)
