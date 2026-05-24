"""
Django management command: bulk_tune_all

Запуск массового перебора гиперпараметров (Optuna) для всех/выбранных пар
и горизонтов. Поддерживает инкрементальное накопление (SQLite storage).

Использование:
    python manage.py bulk_tune_all --warmup
    python manage.py bulk_tune_all --pairs BTC/USDT,ETH/USDT
"""
import os
import logging
from django.core.management.base import BaseCommand
from django.conf import settings

from crypto_analysis.ml_models.hyperparams_tuner import (
    load_and_preprocess_data_by_currency,
    get_best_params,
    get_param_grid,
)
from crypto_analysis.ml_models.tree_models import prepare_data_for_training

logger = logging.getLogger("bulk_tuner")


class Command(BaseCommand):
    help = "Массовый перебор гиперпараметров (Optuna) с инкрементальным сохранением"

    def add_arguments(self, parser):
        parser.add_argument(
            "--pairs",
            type=str,
            default="",
            help="Пары через запятую. По умолчанию — SIGNAL_PAIRS",
        )
        parser.add_argument(
            "--warmup",
            action="store_true",
            help="Warm-up режим: 50 триалов, без early-stop patience",
        )
        parser.add_argument(
            "--trials",
            type=int,
            default=100,
            help="Целевое количество испытаний (default: 100)",
        )
        parser.add_argument(
            "--models",
            type=str,
            default="xgb,lgb,catboost",
            help="Модели через запятую (default: xgb,lgb,catboost)",
        )
        parser.add_argument(
            "--horizons",
            type=str,
            default="24h",
            help="Горизонты через запятую (default: 24h)",
        )

    def handle(self, *args, **options):
        # Настройка логирования для Optuna
        logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
        
        raw_pairs = options["pairs"]
        if raw_pairs:
            pairs = [p.strip() for p in raw_pairs.split(",") if p.strip()]
        else:
            pairs = list(getattr(settings, "SIGNAL_PAIRS", ["BTC/USDT", "ETH/USDT", "SOL/USDT"]))

        models = [m.strip() for m in options["models"].split(",")]
        horizons = [h.strip() for h in options["horizons"].split(",")]
        
        n_trials = 50 if options["warmup"] else options["trials"]
        
        self.stdout.write(self.style.SUCCESS(
            f"Запуск bulk_tune_all. Пары: {len(pairs)}, Модели: {models}, "
            f"Горизонты: {horizons}, Trials: {n_trials} (warmup={options['warmup']})"
        ))

        # Создаём директорию для SQLite БД если её нет
        os.makedirs("hyperparams", exist_ok=True)

        self.stdout.write("Загрузка данных...")
        data_by_currency = load_and_preprocess_data_by_currency()
        
        for pair in pairs:
            safe_pair = pair.replace("/", "_")
            if pair not in data_by_currency and safe_pair not in data_by_currency:
                self.stdout.write(self.style.WARNING(f"Нет данных для {pair}, пропускаем"))
                continue
                
            currency_key = pair if pair in data_by_currency else safe_pair
            data = data_by_currency[currency_key]
            
            for horizon in horizons:
                target_col = f"target_{horizon}"
                self.stdout.write(f"\n--- Подготовка {pair} | {horizon} ---")
                
                try:
                    X_train, X_test, y_train, y_test = prepare_data_for_training(
                        data, target_col=target_col, horizon=horizon
                    )
                except Exception as e:
                    self.stdout.write(self.style.ERROR(f"Ошибка подготовки {pair} {horizon}: {e}"))
                    continue
                    
                for model_type in models:
                    self.stdout.write(self.style.SUCCESS(
                        f"\n>>> Тюнинг {model_type} | {pair} | {horizon} <<<"
                    ))
                    
                    try:
                        get_best_params(
                            X_train=X_train,
                            y_train=y_train,
                            model_type=model_type,
                            currency=pair,
                            horizon=horizon,
                            n_splits=5,
                            n_iter=n_trials,
                            param_grids=get_param_grid(model_type),
                            force_retune=False, # Всегда False, чтобы использовать SQLite
                        )
                    except Exception as e:
                        self.stdout.write(self.style.ERROR(f"Ошибка тюнинга {model_type}: {e}"))

        self.stdout.write(self.style.SUCCESS("\n✅ Bulk tune завершён!"))
        self.stdout.write("Для просмотра результатов выполните: optuna-dashboard sqlite:///hyperparams/optuna_studies.db")
