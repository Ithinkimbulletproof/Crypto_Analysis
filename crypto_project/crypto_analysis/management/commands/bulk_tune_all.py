"""
Django management command: bulk_tune_all

Запуск массового перебора гиперпараметров (Optuna) для всех/выбранных пар
и горизонтов. Поддерживает инкрементальное накопление (SQLite storage).

Использование:
    python manage.py bulk_tune_all                       # база: SIGNAL_PAIRS × 5 моделей × 3 горизонта, до 110 триалов/студию
    python manage.py bulk_tune_all --pairs BTC/USDT      # конкретная пара/пачка/альты
    python manage.py bulk_tune_all --warmup --pairs BTC/USDT   # прогрев: до 50 триалов/студию, потом стоп
    python manage.py bulk_tune_all --use-cache           # пропустить Optuna, если есть кэш

Резюм по ТОТАЛУ триалов студии (pruned/fail в зачёт): warmup=50, полный=110,
инкрементально докручивает. Прогрев после 50 — глушится (не залипает).
"""

import logging
import os

import numpy as np
from django.conf import settings
from django.core.management.base import BaseCommand

from crypto_analysis.management.commands._console import reconfigure_stdio
from crypto_analysis.ml_models.hyperparams_tuner import (
    EARLY_STOP_PATIENCE,
    get_best_params,
    get_param_grid,
    load_and_preprocess_data_by_currency,
    studies_complete,
)
from crypto_analysis.ml_models.train_models import train_all_models
from crypto_analysis.symbols import to_underscore


def _prepare_xy(data: dict, currency: str, horizon: str):
    """Строит (X_all, y_all) тем же пайплайном, что обучение (target + FE).

    Использует train_all_models(prepare_only=True), чтобы тюнить на идентичной
    матрице. X сводим к числовым колонкам с заполнением NaN — что и ждут деревья.
    """
    df_unified = data.get("unified")
    df_processed = data.get("processed", df_unified)
    if df_unified is None:
        raise ValueError("Нет unified-данных для подготовки X/y")

    _df_enhanced, X_all, y_all = train_all_models(
        df_unified,
        df_processed,
        currency,
        horizon,
        prepare_only=True,
    )
    X_num = X_all.select_dtypes(include=[np.number]).copy()
    X_num = X_num.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return X_num, y_all.astype(int)


class Command(BaseCommand):
    help = "Массовый перебор гиперпараметров (Optuna) с инкрементальным сохранением"

    def add_arguments(self, parser):
        parser.add_argument(
            "--pairs",
            type=str,
            default="",
            help="Пары через запятую. По умолчанию — SIGNAL_PAIRS (обучаемые/"
            "торгуемые, BTC/ETH/SOL). Явный охват: --pairs BTC/USDT,ETH/USDT "
            "(пачка, альты, или все 21 для расширения post-6.0).",
        )
        parser.add_argument(
            "--warmup",
            action="store_true",
            help="Прогрев: цель 50 триалов ВСЕГО на студию (с прунами в зачёт), "
            "потом глушится. Дальше полный добивает до 110.",
        )
        parser.add_argument(
            "--trials",
            type=int,
            default=110,
            help="Целевое ЧИСЛО ТРИАЛОВ ВСЕГО на студию (default 110; warmup=50). "
            "Инкрементально: докручивает студию до этого числа (pruned/fail "
            "идут в зачёт). 50 warmup + 60 = 110. Меньше — через --trials.",
        )
        parser.add_argument(
            "--models",
            type=str,
            default="xgb,lgb,catboost,logreg,lstm",
            help="Модели через запятую (default: ВСЕ 5 — xgb,lgb,catboost,logreg,lstm). "
            "База без флагов тюнит полный ансамбль; сузить можно явным --models.",
        )
        parser.add_argument(
            "--horizons",
            type=str,
            default="4h,24h,7d",
            help="Горизонты через запятую (default: 4h,24h,7d — все горизонты). "
            "Дефолт включает 7d, поэтому базовая команда без флагов "
            "покрывает полный набор; флаг указывать не нужно. NB: если всё же "
            "передаёте вручную в PowerShell — берите в кавычки "
            '(--horizons "4h,24h,7d"), иначе 7d парсится как decimal 7.',
        )
        parser.add_argument(
            "--skip-audit",
            action="store_true",
            help="Пропустить feature-coverage pre-gate. НЕ рекомендуется.",
        )
        parser.add_argument(
            "--shallow",
            action="store_true",
            help="Shallow retune: 20 trials, 3 фолда (drift-alert, не полный bulk).",
        )
        parser.add_argument(
            "--patience",
            type=int,
            default=EARLY_STOP_PATIENCE,
            help="Early-stop: остановить студию после N триалов без улучшения "
            "лучшего результата и перейти к следующей модели (экономия на "
            "вышедших на плато). Резюм-безопасно. 0 = выключить early-stop.",
        )
        parser.add_argument(
            "--use-cache",
            action="store_true",
            help="Использовать кэш best_params JSON (пропустить Optuna, если кэш "
            "есть). ПО УМОЛЧАНИЮ база = полный перебор (кэш игнорируется), "
            "т.к. устаревший кэш давал no-op. Optuna SQLite-студия всё равно "
            "резюмируется (load_if_exists).",
        )
        parser.add_argument(
            "--force-retune",
            action="store_true",
            help="Deprecated: перебор с нуля теперь ДЕФОЛТ. Оставлен для "
            "совместимости (= базовому поведению).",
        )
        parser.add_argument(
            "--dry-run",
            action="store_true",
            help="Показать очередь (pairs × horizons × models) и выйти.",
        )

    def handle(self, *args, **options):
        # Windows-консоль (cp1251) падает на emoji в INFO-логах FeatureEngineer
        # → logging печатает полный stacktrace на каждую строку. Переводим
        # потоки в UTF-8, чтобы многочасовой bulk-tune не утонул в спаме.
        reconfigure_stdio()
        # Настройка логирования для Optuna
        logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

        raw_pairs = options["pairs"]
        if raw_pairs:
            pairs = [p.strip() for p in raw_pairs.split(",") if p.strip()]
        else:
            # Дефолт = SIGNAL_PAIRS (реально обучаются/торгуются — BTC/ETH/SOL).
            # Остальные CRYPTOPAIRS (21) лишь копят данные до расширения post-6.0;
            # тюнить их сейчас = впустую. Явный охват (пачки/альты) — через --pairs.
            pairs = list(getattr(settings, "SIGNAL_PAIRS", ["BTC/USDT", "ETH/USDT", "SOL/USDT"]))

        models = [m.strip() for m in options["models"].split(",")]
        horizons = [h.strip() for h in options["horizons"].split(",")]

        # База без флагов = полный перебор (кэш игнорируется — устаревший кэш
        # best_params давал no-op). --use-cache возвращает старое кэш-поведение.
        force_retune = options["force_retune"] or (not options["use_cache"])
        patience = options["patience"]

        if options["shallow"]:
            n_trials, n_splits = 20, 3
        else:
            n_trials, n_splits = (50 if options["warmup"] else options["trials"]), 5

        queue = [(p, h, m) for p in pairs for h in horizons for m in models]

        # --dry-run: показать очередь и выйти (без данных, без gate)
        if options["dry_run"]:
            self.stdout.write(
                self.style.SUCCESS(
                    f"DRY-RUN: {len(queue)} studies (pairs={len(pairs)} × "
                    f"horizons={len(horizons)} × models={len(models)}), "
                    f"trials/study={n_trials}, folds={n_splits}"
                )
            )
            for p, h, m in queue:
                self.stdout.write(f"  {p} | {h} | {m}")
            return

        if not options.get("skip_audit"):
            from crypto_analysis.management.commands.audit_feature_coverage import run_audit

            self.stdout.write("Pre-gate 1/2: audit_feature_coverage...")
            audit = run_audit()
            if audit["status"] == "CRITICAL":
                self.stderr.write(
                    self.style.ERROR(
                        "CRITICAL: feature-coverage audit не пройден — bulk-tune отменён.\n"
                        f"  missing_engineering: {audit['missing_engineering']}\n"
                        f"  missing_transformer: {audit['missing_transformer']}\n"
                        f"  schema_drift: {audit['schema_drift']}\n"
                        "Исправьте разрывы или запустите с --skip-audit (на свой риск)."
                    )
                )
                raise SystemExit(2)
            self.stdout.write(
                self.style.SUCCESS(
                    f"Pre-gate 1/2 OK ({audit['status']}): {audit['mandatory_count']} mandatory-фич покрыты."
                )
            )

            # Pre-tune gate (Фаза 3.6): Feature Freeze snapshot. Drift схемы фич
            # без bump версии → отказ (накопленные trials стали бы невалидны).
            from crypto_analysis.ml_models.feature_freeze import (
                FEATURE_FREEZE_VERSION,
                FeatureFreezeError,
                assert_feature_freeze,
            )

            self.stdout.write(f"Pre-gate 2/2: feature_freeze (v{FEATURE_FREEZE_VERSION})...")
            try:
                assert_feature_freeze()
            except FeatureFreezeError as exc:
                self.stderr.write(self.style.ERROR(f"FEATURE FREEZE: {exc}"))
                raise SystemExit(3) from exc
            self.stdout.write(
                self.style.SUCCESS("Pre-gate 2/2 OK: схема фич совпадает со snapshot.")
            )

        self.stdout.write(
            self.style.SUCCESS(
                f"Запуск bulk_tune_all. Пары: {len(pairs)}, Модели: {models}, "
                f"Горизонты: {horizons}, Trials: {n_trials}, Folds: {n_splits} "
                f"(warmup={options['warmup']}, shallow={options['shallow']})"
            )
        )

        # Создаём директорию для SQLite БД если её нет
        os.makedirs("hyperparams", exist_ok=True)

        self.stdout.write("Загрузка данных...")
        # Грузим ровно запрошенный батч пар (а не жёстко SIGNAL_PAIRS), чтобы
        # тюнить любую пару из общего универсума пачками.
        data_by_currency = load_and_preprocess_data_by_currency(pairs=pairs)

        for pair in pairs:
            safe_pair = to_underscore(pair)
            if pair not in data_by_currency and safe_pair not in data_by_currency:
                self.stdout.write(self.style.WARNING(f"Нет данных для {pair}, пропускаем"))
                continue

            currency_key = pair if pair in data_by_currency else safe_pair
            data = data_by_currency[currency_key]

            for horizon in horizons:
                # Ранний пропуск: если все запрошенные модели пары×горизонта уже
                # добиты до n_trials, тюнить нечего — не гоняем дорогой FE (~100с).
                if studies_complete(pair, horizon, models, n_trials, patience):
                    self.stdout.write(
                        self.style.WARNING(
                            f"⏭️  {pair} | {horizon}: все {len(models)} студий готовы "
                            f"(≥ {n_trials} триалов или плато) — пропуск данных и тюнинга."
                        )
                    )
                    continue

                self.stdout.write(f"\n--- Подготовка {pair} | {horizon} ---")

                try:
                    X_train, y_train = _prepare_xy(data, pair, horizon)
                except Exception as e:
                    self.stdout.write(self.style.ERROR(f"Ошибка подготовки {pair} {horizon}: {e}"))
                    continue

                for model_type in models:
                    self.stdout.write(
                        self.style.SUCCESS(f"\n>>> Тюнинг {model_type} | {pair} | {horizon} <<<")
                    )

                    try:
                        get_best_params(
                            X_train=X_train,
                            y_train=y_train,
                            model_type=model_type,
                            currency=pair,
                            horizon=horizon,
                            n_splits=n_splits,
                            n_iter=n_trials,
                            param_grids=get_param_grid(model_type),
                            # База = полный перебор (см. force_retune выше);
                            # --use-cache → пропустить Optuna при наличии кэша.
                            force_retune=force_retune,
                            patience=patience,
                        )
                    except Exception as e:
                        self.stdout.write(self.style.ERROR(f"Ошибка тюнинга {model_type}: {e}"))

        self.stdout.write(self.style.SUCCESS("\n✅ Bulk tune завершён!"))
        self.stdout.write(
            "Для просмотра результатов выполните: optuna-dashboard sqlite:///hyperparams/optuna_studies.db"
        )
