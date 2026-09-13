"""
Django management command: walk_forward_backtest

Runs purged walk-forward validation for one or all currencies.
Produces realistic OOF metrics + CSCV overfitting probability.

Usage:
    python manage.py walk_forward_backtest
    python manage.py walk_forward_backtest --currency BTC_USDT
    python manage.py walk_forward_backtest --folds 10 --purge 36
    python manage.py walk_forward_backtest --currency ETH_USDT --detailed
"""

import time

from django.conf import settings
from django.core.management.base import BaseCommand

from crypto_analysis.management.commands._collector_base import install_shutdown_handlers
from crypto_analysis.symbols import to_slash
from crypto_analysis.trading.strategy_config import DEFAULT_MAX_HOLDING, LIVE_HORIZON

# Параметры dual-regime разметки таргета здесь больше не живут: разметку
# делает ml_models.train_models.build_path_aware_target — та же функция, по
# которой обучается прод-модель.

# Минимум баров истории, ниже которого walk-forward не имеет смысла.
MIN_ROWS_FOR_WF = 500


class Command(BaseCommand):
    help = "Run purged walk-forward validation with CSCV overfitting analysis"

    def add_arguments(self, parser):
        parser.add_argument(
            "--currency",
            type=str,
            default="",
            help="Single currency (e.g. BTC_USDT). Default: all SIGNAL_PAIRS.",
        )
        parser.add_argument(
            "--horizon",
            type=str,
            default=LIVE_HORIZON,
            help=f"Prediction horizon (default: {LIVE_HORIZON})",
        )
        parser.add_argument(
            "--folds",
            type=int,
            default=5,
            help="Number of walk-forward folds (default: 5)",
        )
        parser.add_argument(
            "--purge",
            type=int,
            default=DEFAULT_MAX_HOLDING,
            help=(
                "Purge bars between train/test "
                f"(default: {DEFAULT_MAX_HOLDING} = DEFAULT_MAX_HOLDING)"
            ),
        )
        parser.add_argument(
            "--min-train",
            type=int,
            default=2000,
            help="Minimum training samples per fold (default: 2000)",
        )
        parser.add_argument(
            "--detailed",
            action="store_true",
            help="Print detailed per-fold and per-class metrics",
        )

    def handle(self, *args, **options):
        import logging

        from crypto_analysis.ml_models.walk_forward import (
            PurgedWalkForwardSplit,
            ValidationGate,
            WalkForwardTrainer,
            save_wf_report,
        )

        logger = logging.getLogger("walk_forward_backtest")

        # Обработчик SIGINT/SIGTERM — общий с командами collect_* (там он лежал
        # девятнадцатью копиями). exit_process=True сохраняет прежнее поведение:
        # walk-forward обрывается там, где его застал сигнал.
        install_shutdown_handlers(self, "\nStopping...", exit_process=True)

        horizon = options["horizon"]

        if options["currency"]:
            currencies = [options["currency"]]
        else:
            currencies = list(settings.SIGNAL_PAIRS_UNDERSCORE)

        self.stdout.write(
            self.style.SUCCESS(
                f"Walk-Forward Backtest: {len(currencies)} currencies, "
                f"{options['folds']} folds, purge={options['purge']}, "
                f"horizon={horizon}"
            )
        )

        splitter = PurgedWalkForwardSplit(
            n_folds=options["folds"],
            purge_bars=options["purge"],
            min_train_size=options["min_train"],
        )

        from crypto_analysis.trading.strategy_config import (
            ECONOMIC_GATE_MIN_DSR,
            ECONOMIC_GATE_MIN_PROFIT_FACTOR,
            ENABLE_ECONOMIC_GATE,
        )

        econ_kwargs = (
            {
                "min_dsr": ECONOMIC_GATE_MIN_DSR,
                "min_profit_factor": ECONOMIC_GATE_MIN_PROFIT_FACTOR,
            }
            if ENABLE_ECONOMIC_GATE
            else {}
        )
        gate = ValidationGate(**econ_kwargs)
        all_results = []

        for currency in currencies:
            self.stdout.write(f"\n{'=' * 60}")
            self.stdout.write(f"  Processing: {currency}")
            self.stdout.write(f"{'=' * 60}")

            try:
                X_all, y_all, sample_weights = self._prepare_data(currency, horizon, logger)
            except Exception as e:
                self.stderr.write(self.style.ERROR(f"Data preparation failed for {currency}: {e}"))
                continue

            if len(X_all) < options["min_train"] + options["purge"] + 200:
                self.stderr.write(
                    self.style.WARNING(
                        f"Not enough data for {currency}: {len(X_all)} samples "
                        f"(need {options['min_train'] + options['purge'] + 200}+)"
                    )
                )
                continue

            trainer = WalkForwardTrainer(
                splitter=splitter,
                currency=currency,
                horizon=horizon,
            )

            start_time = time.time()
            metrics = trainer.run(X_all, y_all, sample_weights)
            elapsed = time.time() - start_time

            if metrics.get("status") != "ok":
                self.stderr.write(
                    self.style.ERROR(
                        f"WF failed for {currency}: {metrics.get('reason', 'unknown')}"
                    )
                )
                continue

            gate_result = gate.evaluate(metrics)
            metrics["gate"] = gate_result
            metrics["elapsed_total_sec"] = round(elapsed, 1)

            save_wf_report(currency, horizon, metrics)

            self._print_summary(
                currency, horizon, metrics, gate_result, elapsed, options["detailed"]
            )
            all_results.append({"currency": currency, **metrics, "gate": gate_result})

        self.stdout.write(f"\n{'=' * 60}")
        self.stdout.write("  SUMMARY")
        self.stdout.write(f"{'=' * 60}")

        for r in all_results:
            status = "PASS" if r["gate"]["passed"] else "FAIL"
            pf = r.get("profit_factor")
            pf_str = f"{pf:.3f}" if pf is not None else "N/A"
            self.stdout.write(
                f"  {r['currency']:15s} | F1={r.get('f1_weighted', 0):.4f} | "
                f"PF={pf_str:>6s} | Gate: {status}"
            )

    def _prepare_data(self, currency, horizon, logger):
        """Prepare X_all, y_all for walk-forward (reuses train_all_models target logic)."""
        import numpy as np
        import pandas as pd
        from sklearn.utils.class_weight import compute_class_weight

        from crypto_analysis.ml_models.feature_engineering import FeatureEngineer
        from crypto_analysis.ml_models.feature_freeze import NON_FEATURE_COLUMNS
        from crypto_analysis.ml_models.hyperparams_tuner import load_and_preprocess_data_by_currency
        from crypto_analysis.ml_models.train_models import (
            TARGET_TREND_COL,
            build_path_aware_target,
        )

        all_data = load_and_preprocess_data_by_currency()
        slash_currency = to_slash(currency)

        data = all_data.get(slash_currency) or all_data.get(currency)
        if not data or "unified" not in data or "processed" not in data:
            raise ValueError(f"No data for {currency}")

        df_unified = data["unified"].copy()
        df_processed = data["processed"].copy()

        if len(df_unified) < MIN_ROWS_FOR_WF:
            raise ValueError(f"Insufficient data: {len(df_unified)} rows")

        # --- Path-aware target ---
        # Разметка берётся ИЗ ПРОДОВОГО кода обучения: walk-forward валидирует
        # модели, обученные на ЭТИХ метках, поэтому копия разметки здесь означает,
        # что WF меряет другой таргет. Раньше так и было: пятая копия барьерной
        # симуляции (с недостижимой веткой `if end_idx < n`), свой ADX на SMA
        # вместо сглаживания Уайлдера и свои RSI/BB — около 180 строк, успевших
        # разойтись с train_models.
        df_unified = build_path_aware_target(df_unified, horizon)

        df_merged = pd.merge(
            df_processed,
            df_unified[["date", "target", TARGET_TREND_COL, "market_regime"]],
            on="date",
            how="left",
        )
        df_merged.dropna(subset=["target"], inplace=True)
        df_merged["target"] = df_merged["target"].astype(int)

        fe = FeatureEngineer()
        df_enhanced = fe.engineer_features(df_merged)

        y_all = df_enhanced["target"]
        X_all = df_enhanced.drop(columns=sorted(NON_FEATURE_COLUMNS), errors="ignore")
        X_all.columns = X_all.columns.str.replace(" ", "_", regex=False).str.replace(
            ".", "_", regex=False
        )

        # Sample weights
        classes = np.unique(y_all)
        cw = compute_class_weight(class_weight="balanced", classes=classes, y=y_all)
        cw_dict = dict(zip(classes, cw, strict=True))
        sw = y_all.map(cw_dict).values
        n_sw = len(sw)
        time_decay = np.exp(np.linspace(-1, 0, n_sw))
        time_decay = (time_decay - time_decay.min()) / (time_decay.max() - time_decay.min())
        time_decay = 0.6 + 0.4 * time_decay
        sw = sw * time_decay
        sw = sw / sw.mean()

        logger.info(
            "Prepared %s: %d samples, %d features, target dist: %s",
            currency,
            len(X_all),
            len(X_all.columns),
            dict(y_all.value_counts().sort_index()),
        )

        return X_all, y_all, sw

    def _print_summary(self, currency, horizon, metrics, gate_result, elapsed, detailed):
        """Print formatted WF results."""
        self.stdout.write(f"\n  {currency} ({horizon}) — {elapsed:.0f}s total")
        self.stdout.write(f"  F1 (weighted):  {metrics.get('f1_weighted', 0):.4f}")
        self.stdout.write(f"  Precision:      {metrics.get('precision_weighted', 0):.4f}")
        self.stdout.write(f"  Recall:         {metrics.get('recall_weighted', 0):.4f}")
        roc = metrics.get("roc_auc_weighted")
        self.stdout.write(f"  ROC-AUC:        {roc:.4f}" if roc else "  ROC-AUC:        N/A")
        pf = metrics.get("profit_factor")
        self.stdout.write(
            f"  Profit Factor:  {pf:.3f}" if pf is not None else "  Profit Factor:  N/A"
        )
        sharpe = metrics.get("sharpe")
        self.stdout.write(
            f"  OOS Sharpe:     {sharpe:.3f}" if sharpe is not None else "  OOS Sharpe:     N/A"
        )

        if metrics.get("stacking_f1"):
            self.stdout.write(f"  Stacking F1:    {metrics['stacking_f1']:.4f}")

        status = (
            self.style.SUCCESS("PASSED") if gate_result["passed"] else self.style.ERROR("REJECTED")
        )
        self.stdout.write(f"  Gate:           {status} ({gate_result['recommendation']})")
        if gate_result["reasons"]:
            for r in gate_result["reasons"]:
                self.stdout.write(f"    - {r}")

        if detailed and metrics.get("folds"):
            self.stdout.write("\n  Per-fold results:")
            for f in metrics["folds"]:
                self.stdout.write(
                    f"    Fold {f['fold']}: train={f['train_size']}, "
                    f"test={f['test_size']}, features={f['n_features']}, "
                    f"F1={f['f1_weighted']:.4f}, {f['elapsed_sec']:.0f}s"
                )

            for cls in ["LONG", "SHORT", "HOLD"]:
                p = metrics.get(f"{cls}_precision", 0)
                r = metrics.get(f"{cls}_recall", 0)
                c = metrics.get(f"{cls}_count", 0)
                self.stdout.write(f"    {cls:5s}: precision={p:.3f}, recall={r:.3f}, n={c}")
