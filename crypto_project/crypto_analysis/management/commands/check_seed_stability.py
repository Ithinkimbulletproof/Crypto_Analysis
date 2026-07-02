"""Seed-стабильность топ-конфигов Optuna-студии (post-tune диагностика).

`objective` тюнит с random_state=42 → «лучший» trial найден на одном сиде. Эта
команда берёт top-N param-сетов из готовой студии и переоценивает каждый на
нескольких сидах тем же CV; если seed-разброс лучшего ≥ разрыва до 2-го конфига,
выбор победителя = шум перебора.

Запускать ПОСЛЕ bulk_tune_all (нужна заполненная студия):
    python manage.py check_seed_stability --pair BTC/USDT --horizon 24h --model xgb
    python manage.py check_seed_stability --pair BTC/USDT --horizon 24h --model lgb --top 5 --seeds 42,1,7,13
"""
import logging

import optuna
from django.core.management.base import BaseCommand

from crypto_analysis.ml_models.feature_freeze import FEATURE_FREEZE_VERSION
from crypto_analysis.ml_models.hyperparams_tuner import (
    load_and_preprocess_data_by_currency,
)
from crypto_analysis.ml_models.seed_stability import run_seed_stability
from crypto_analysis.management.commands.bulk_tune_all import _prepare_xy

logger = logging.getLogger("bulk_tuner")

STORAGE_URL = "sqlite:///hyperparams/optuna_studies.db?timeout=60"


class Command(BaseCommand):
    help = "Seed-стабильность топ-конфигов Optuna-студии (post-tune)"

    def add_arguments(self, parser):
        parser.add_argument("--pair", type=str, required=True, help="Напр. BTC/USDT")
        parser.add_argument("--horizon", type=str, default="24h")
        parser.add_argument("--model", type=str, default="xgb",
                            help="xgb|lgb|catboost|logreg|lstm")
        parser.add_argument("--top", type=int, default=3,
                            help="Сколько лучших конфигов проверять (default 3)")
        parser.add_argument("--seeds", type=str, default="42,1,7",
                            help="Сиды через запятую (default 42,1,7)")
        parser.add_argument("--n-splits", type=int, default=5)

    def handle(self, *args, **options):
        import sys
        for _stream in (sys.stdout, sys.stderr):
            try:
                _stream.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
            except Exception:
                pass

        pair = options["pair"]
        horizon = options["horizon"]
        model = options["model"]
        top = options["top"]
        seeds = tuple(int(s) for s in options["seeds"].split(",") if s.strip())
        n_splits = options["n_splits"]

        study_name = f"{pair}__{horizon}__{model}__v{FEATURE_FREEZE_VERSION}"
        try:
            study = optuna.load_study(study_name=study_name, storage=STORAGE_URL)
        except (KeyError, Exception) as exc:  # noqa: BLE001
            self.stderr.write(self.style.ERROR(
                f"Студия '{study_name}' не найдена ({exc}). "
                f"Сначала запусти bulk_tune_all для {pair}/{horizon}/{model}."
            ))
            raise SystemExit(1)

        completed = [t for t in study.trials
                     if t.state == optuna.trial.TrialState.COMPLETE and t.value is not None]
        if len(completed) < 2:
            self.stderr.write(self.style.ERROR(
                f"В студии только {len(completed)} завершённых trial — нечего сравнивать."
            ))
            raise SystemExit(1)

        completed.sort(key=lambda t: t.value)
        top_trials = completed[:top]
        param_sets = [t.params for t in top_trials]
        labels = [f"#{t.number}(tune={t.value:.4f})" for t in top_trials]

        self.stdout.write(self.style.SUCCESS(
            f"Seed-стабильность: {pair}/{horizon}/{model}, top-{len(top_trials)} из "
            f"{len(completed)} trial, сиды={seeds}. Загрузка данных..."
        ))

        data = load_and_preprocess_data_by_currency(pairs=[pair])
        key = pair if pair in data else pair.replace("/", "_")
        if key not in data:
            self.stderr.write(self.style.ERROR(f"Нет данных для {pair}"))
            raise SystemExit(1)
        X, y = _prepare_xy(data[key], pair, horizon)

        result = run_seed_stability(
            model, param_sets, X, y, seeds=seeds, n_splits=n_splits, labels=labels)

        self.stdout.write("\n%-28s %10s %10s   %s" % ("Config (tune-loss)", "mean", "seed-std", "losses"))
        self.stdout.write("-" * 78)
        for c in result["configs"]:
            losses_s = ", ".join(f"{x:.4f}" for x in c["losses"])
            self.stdout.write("%-28s %10.4f %10.4f   [%s]" % (
                c["id"], c["mean"], c["std"], losses_s))

        self.stdout.write("\n" + "=" * 60)
        verdict = result["verdict"]
        style = self.style.SUCCESS if verdict == "robust" else self.style.WARNING
        if result.get("gap") is not None:
            self.stdout.write(style(
                f"Вердикт: {verdict.upper()} — разрыв до 2-го={result['gap']:.4f}, "
                f"seed-std лучшего={result['best_std']:.4f}"))
        else:
            self.stdout.write(style(f"Вердикт: {verdict.upper()}"))
        self.stdout.write(f"  {result['note']}")
