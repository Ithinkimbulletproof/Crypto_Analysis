"""
Phase 3.0.C — A/B comparison between bar sampling strategies.

Usage:
    python manage.py compare_bar_sampling
    python manage.py compare_bar_sampling --currency BTC/USDT
    python manage.py compare_bar_sampling --branches time,time_fracdiff,dollar
    python manage.py compare_bar_sampling --folds 4 --output-dir logs/ab

Сравнение трёх веток:

* ``time`` — текущий 1h time-bar baseline.
* ``time_fracdiff`` — те же 1h bars + ENABLE_FRACTIONAL_DIFF.
* ``dollar`` — dollar bars из ``TradeAggregate`` (Phase 3.0.B). Если
  TradeAggregate ещё пуст для пары — branch помечается ``skipped``.

Результат: JSON + markdown в ``logs/ab_bar_sampling/`` (или путь,
переданный --output-dir).
"""

from __future__ import annotations

import pandas as pd
from django.conf import settings
from django.core.management.base import BaseCommand

from crypto_analysis.symbols import to_slash

DEFAULT_BRANCHES = ("time", "time_fracdiff", "dollar")


class Command(BaseCommand):
    help = "Compare time / time+fracdiff / dollar bar sampling via walk-forward."

    def add_arguments(self, parser):
        parser.add_argument(
            "--currency",
            type=str,
            default="",
            help="One currency BTC/USDT (default: settings.SIGNAL_PAIRS)",
        )
        parser.add_argument(
            "--horizon",
            type=str,
            default="24h",
            help="Prediction horizon (default 24h)",
        )
        parser.add_argument(
            "--folds",
            type=int,
            default=4,
            help="Walk-forward folds (default 4)",
        )
        parser.add_argument(
            "--purge",
            type=int,
            default=36,
            help="Purge bars between train/test (default 36)",
        )
        parser.add_argument(
            "--min-train",
            type=int,
            default=1500,
            help="Min train samples per fold",
        )
        parser.add_argument(
            "--branches",
            type=str,
            default=",".join(DEFAULT_BRANCHES),
            help="Comma-separated branch list (subset of time/time_fracdiff/dollar)",
        )
        parser.add_argument(
            "--output-dir",
            type=str,
            default="logs/ab_bar_sampling",
            help="Where to write JSON + markdown report",
        )
        parser.add_argument(
            "--primary-metric",
            type=str,
            default="f1_weighted",
            choices=("f1_weighted", "accuracy", "sharpe_oos", "information_coefficient"),
        )

    def handle(self, *args, **options):
        from crypto_analysis.ml_models.bar_sampling_ab import (
            default_feature_pipeline,
            run_ab_comparison,
            save_report,
        )

        currencies = (
            [options["currency"]]
            if options["currency"]
            else sorted(getattr(settings, "SIGNAL_PAIRS", []))
        )
        if not currencies:
            self.stderr.write(self.style.ERROR("Не задан --currency и settings.SIGNAL_PAIRS пуст"))
            return

        branches = [b.strip() for b in options["branches"].split(",") if b.strip()]
        invalid = [b for b in branches if b not in DEFAULT_BRANCHES]
        if invalid:
            self.stderr.write(
                self.style.ERROR(f"Unknown branches: {invalid}. Allowed: {DEFAULT_BRANCHES}")
            )
            return

        self.stdout.write(
            self.style.SUCCESS(
                f"AB comparison: {len(currencies)} currencies × "
                f"{len(branches)} branches (horizon={options['horizon']}, "
                f"folds={options['folds']})"
            )
        )

        bars_loader = _make_bars_loader(
            horizon=options["horizon"],
            stdout=self.stdout,
            style=self.style,
        )
        wf_trainer = _make_wf_trainer(
            folds=options["folds"],
            purge=options["purge"],
            min_train=options["min_train"],
        )

        results = run_ab_comparison(
            currencies=currencies,
            bars_loader=bars_loader,
            feature_pipeline=default_feature_pipeline,
            wf_trainer=wf_trainer,
            horizon=options["horizon"],
            branches=branches,
            primary_metric=options["primary_metric"],
        )

        out_dir = options["output_dir"]
        extras = {
            "horizon": options["horizon"],
            "folds": options["folds"],
            "purge": options["purge"],
            "min_train": options["min_train"],
            "primary_metric": options["primary_metric"],
        }
        json_path, md_path = save_report(results, out_dir, extras=extras)
        self.stdout.write(self.style.SUCCESS(f"JSON: {json_path}"))
        self.stdout.write(self.style.SUCCESS(f"Markdown: {md_path}"))

        # Краткий итог в stdout
        for comp in results:
            self.stdout.write(
                f"  {comp.currency:12s} → winner: {comp.winner or '—'} "
                f"({comp.winner_reason or 'n/a'})"
            )


# ──────────────────────────────────────────────────────────────────────
# Loader / Trainer factories — изолируют тяжёлые импорты от unit-тестов
# ──────────────────────────────────────────────────────────────────────


def _make_bars_loader(horizon: str, stdout, style):
    """
    Возвращает callable(currency, branch) → bars DataFrame.

    * `time` и `time_fracdiff` — оба берут unified_dataframe (один и
      тот же sample, разница только в фичах).
    * `dollar` — bars построенные из TradeAggregate. При пустом
      aggregate — пустой DataFrame, evaluator пометит branch как
      "empty bars_df" и продолжит.
    """

    def loader(currency: str, branch: str) -> pd.DataFrame:
        if branch in ("time", "time_fracdiff"):
            return _load_unified_for_currency(currency)
        if branch == "dollar":
            return _load_dollar_bars_for_currency(currency, stdout, style)
        return pd.DataFrame()

    return loader


def _load_unified_for_currency(currency: str) -> pd.DataFrame:
    from crypto_analysis.ml_models.hyperparams_tuner import (
        load_and_preprocess_data_by_currency,
    )

    all_data = load_and_preprocess_data_by_currency()
    slash_key = to_slash(currency)
    data = all_data.get(slash_key) or all_data.get(currency)
    if not data or "unified" not in data:
        return pd.DataFrame()
    return data["unified"].copy()


def _load_dollar_bars_for_currency(currency: str, stdout, style) -> pd.DataFrame:
    """
    Сначала пытаемся персистент DollarBar (Phase 0.A), при его пустоте —
    строим on-the-fly из TradeAggregate.
    """
    from crypto_analysis.preprocess.alternative_bars import (
        DEFAULT_DOLLAR_THRESHOLDS_USD,
        build_alt_bars_from_aggregates,
        load_dollar_bars_df,
        load_trade_aggregates_df,
    )

    sym_concat = currency.replace("/", "")
    bars = load_dollar_bars_df(symbols=[sym_concat, currency])
    if not bars.empty:
        # Filter to single series (когда DB-symbol = 'BTCUSDT')
        bars = bars[bars["series"] == to_slash(currency)]
        if not bars.empty:
            stdout.write(f"  dollar: loaded {len(bars)} persisted DollarBar rows for {currency}")
            return bars

    aggs = load_trade_aggregates_df(symbols=[sym_concat, currency])
    if aggs.empty:
        stdout.write(
            style.WARNING(
                f"  dollar branch skipped for {currency}: "
                f"ни DollarBar ни TradeAggregate не содержат данных"
            )
        )
        return pd.DataFrame()

    aggs = aggs[aggs["series"] == to_slash(currency)]
    if aggs.empty:
        stdout.write(
            style.WARNING(
                f"  dollar branch skipped for {currency}: aggregates "
                f"не содержат записей после фильтра series"
            )
        )
        return pd.DataFrame()

    thresholds = {
        currency: DEFAULT_DOLLAR_THRESHOLDS_USD.get(
            currency,
            DEFAULT_DOLLAR_THRESHOLDS_USD["DEFAULT"],
        )
    }
    return build_alt_bars_from_aggregates(
        aggs,
        bar_type="dollar",
        thresholds=thresholds,
    )


def _make_wf_trainer(folds: int, purge: int, min_train: int):
    """
    Production trainer на базе ``PurgedWalkForwardSplit + WalkForwardTrainer``.
    Возвращает dict с метриками (или error-dict при провале).
    """
    from crypto_analysis.ml_models.walk_forward import (
        PurgedWalkForwardSplit,
        ValidationGate,
        WalkForwardTrainer,
    )

    splitter = PurgedWalkForwardSplit(
        n_folds=folds,
        purge_bars=purge,
        min_train_size=min_train,
    )
    gate = ValidationGate()

    def trainer(X: pd.DataFrame, y: pd.Series, currency: str, horizon: str) -> dict:
        if len(X) < min_train + purge + 200:
            return {
                "status": "insufficient_data",
                "f1_weighted": None,
                "gate_passed": False,
            }
        wf = WalkForwardTrainer(splitter=splitter, currency=currency, horizon=horizon)
        metrics = wf.run(X, y)
        gate_result = gate.evaluate(metrics)
        metrics["gate_passed"] = bool(gate_result.get("passed"))
        return metrics

    return trainer
