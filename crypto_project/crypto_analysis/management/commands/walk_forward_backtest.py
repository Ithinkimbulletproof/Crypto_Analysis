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
import signal
import sys
import time

from django.conf import settings
from django.core.management.base import BaseCommand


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
            default="24h",
            help="Prediction horizon (default: 24h)",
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
            default=36,
            help="Purge bars between train/test (default: 36 = MAX_HOLDING_PERIODS)",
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
        import numpy as np
        import pandas as pd

        from crypto_analysis.ml_models.walk_forward import (
            PurgedWalkForwardSplit,
            WalkForwardTrainer,
            ValidationGate,
            save_wf_report,
        )

        logger = logging.getLogger("walk_forward_backtest")

        def _shutdown(signum, frame):
            self.stdout.write(self.style.WARNING("\nStopping..."))
            sys.exit(0)

        signal.signal(signal.SIGINT, _shutdown)
        signal.signal(signal.SIGTERM, _shutdown)

        horizon = options["horizon"]

        if options["currency"]:
            currencies = [options["currency"]]
        else:
            currencies = list(settings.SIGNAL_PAIRS_UNDERSCORE)

        self.stdout.write(self.style.SUCCESS(
            f"Walk-Forward Backtest: {len(currencies)} currencies, "
            f"{options['folds']} folds, purge={options['purge']}, "
            f"horizon={horizon}"
        ))

        splitter = PurgedWalkForwardSplit(
            n_folds=options["folds"],
            purge_bars=options["purge"],
            min_train_size=options["min_train"],
        )

        from crypto_analysis.trading.strategy_config import (
            ENABLE_ECONOMIC_GATE,
            ECONOMIC_GATE_MIN_DSR,
            ECONOMIC_GATE_MIN_PROFIT_FACTOR,
        )
        econ_kwargs = (
            dict(min_dsr=ECONOMIC_GATE_MIN_DSR,
                 min_profit_factor=ECONOMIC_GATE_MIN_PROFIT_FACTOR)
            if ENABLE_ECONOMIC_GATE else {}
        )
        gate = ValidationGate(**econ_kwargs)
        all_results = []

        for currency in currencies:
            self.stdout.write(f"\n{'='*60}")
            self.stdout.write(f"  Processing: {currency}")
            self.stdout.write(f"{'='*60}")

            try:
                X_all, y_all, sample_weights = self._prepare_data(
                    currency, horizon, logger
                )
            except Exception as e:
                self.stderr.write(self.style.ERROR(
                    f"Data preparation failed for {currency}: {e}"
                ))
                continue

            if len(X_all) < options["min_train"] + options["purge"] + 200:
                self.stderr.write(self.style.WARNING(
                    f"Not enough data for {currency}: {len(X_all)} samples "
                    f"(need {options['min_train'] + options['purge'] + 200}+)"
                ))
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
                self.stderr.write(self.style.ERROR(
                    f"WF failed for {currency}: {metrics.get('reason', 'unknown')}"
                ))
                continue

            gate_result = gate.evaluate(metrics)
            metrics["gate"] = gate_result
            metrics["elapsed_total_sec"] = round(elapsed, 1)

            report_path = save_wf_report(currency, horizon, metrics)

            self._print_summary(currency, horizon, metrics, gate_result, elapsed, options["detailed"])
            all_results.append({"currency": currency, **metrics, "gate": gate_result})

        self.stdout.write(f"\n{'='*60}")
        self.stdout.write("  SUMMARY")
        self.stdout.write(f"{'='*60}")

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
        from crypto_analysis.ml_models.feature_engineering import FeatureEngineer
        from crypto_analysis.ml_models.hyperparams_tuner import load_and_preprocess_data_by_currency
        from crypto_analysis.trading.strategy_config import (
            ADAPTIVE_SL_MULTIPLIERS, ADAPTIVE_TP_MULTIPLIERS,
            ADAPTIVE_SL_MIN, ADAPTIVE_SL_MAX,
            ADAPTIVE_TP_MIN, ADAPTIVE_TP_MAX,
            MAX_HOLDING_PERIODS,
            TRAILING_ACTIVATION, TRAILING_LOCK_RATIO,
            TRAILING_LOCK_150, TRAILING_LOCK_200,
            DEFAULT_SLIPPAGE, TAKER_FEE, MAKER_FEE,
        )
        from sklearn.utils.class_weight import compute_class_weight

        all_data = load_and_preprocess_data_by_currency()
        slash_currency = currency.replace("_", "/")

        data = all_data.get(slash_currency) or all_data.get(currency)
        if not data or "unified" not in data or "processed" not in data:
            raise ValueError(f"No data for {currency}")

        df_unified = data["unified"].copy()
        df_processed = data["processed"].copy()

        if len(df_unified) < 500:
            raise ValueError(f"Insufficient data: {len(df_unified)} rows")

        # --- Path-aware target (same as train_models.py) ---
        max_holding = MAX_HOLDING_PERIODS.get(horizon, 36)
        target_strength = "very_strong"
        sl_mult = ADAPTIVE_SL_MULTIPLIERS.get(target_strength, 3.0)
        tp_mult = ADAPTIVE_TP_MULTIPLIERS.get(target_strength, 2.0)

        close = df_unified["close_price"].values
        high = df_unified["high_price"].values
        low = df_unified["low_price"].values
        n = len(close)

        high_low = np.abs(high - low)
        high_close = np.empty(n); high_close[0] = high_low[0]
        low_close = np.empty(n); low_close[0] = high_low[0]
        high_close[1:] = np.abs(high[1:] - close[:-1])
        low_close[1:] = np.abs(low[1:] - close[:-1])
        tr = np.maximum(high_low, np.maximum(high_close, low_close))
        atr = pd.Series(tr).rolling(14, min_periods=1).mean().values

        fee_round_trip = TAKER_FEE * 2 + DEFAULT_SLIPPAGE * 2
        targets = np.full(n, 1, dtype=np.int32)

        close_s = pd.Series(close)
        plus_dm = np.zeros(n); minus_dm = np.zeros(n)
        for idx in range(1, n):
            up_move = high[idx] - high[idx - 1]
            down_move = low[idx - 1] - low[idx]
            if up_move > down_move and up_move > 0: plus_dm[idx] = up_move
            if down_move > up_move and down_move > 0: minus_dm[idx] = down_move

        adx_period = 14
        smooth_plus = pd.Series(plus_dm).rolling(adx_period, min_periods=1).mean().values
        smooth_minus = pd.Series(minus_dm).rolling(adx_period, min_periods=1).mean().values
        plus_di = smooth_plus / (atr + 1e-10) * 100
        minus_di = smooth_minus / (atr + 1e-10) * 100
        dx = np.abs(plus_di - minus_di) / (plus_di + minus_di + 1e-10) * 100
        adx_14 = pd.Series(dx).rolling(adx_period, min_periods=1).mean().values

        delta_c = close_s.diff()
        gain_c = delta_c.where(delta_c > 0, 0.0).rolling(14, min_periods=1).mean()
        loss_c = (-delta_c.where(delta_c < 0, 0.0)).rolling(14, min_periods=1).mean()
        rsi_14 = (100 - 100 / (1 + gain_c / (loss_c + 1e-10))).values

        sma_20 = close_s.rolling(20, min_periods=1).mean().values
        std_20 = close_s.rolling(20, min_periods=1).std(ddof=0).values
        bb_upper = sma_20 + 2 * std_20
        bb_lower = sma_20 - 2 * std_20

        ADX_THRESHOLD = 25
        mr_holding = max(max_holding // 2, 12)

        def _sim_dir(entry_idx, direction):
            entry_price = close[entry_idx]
            cur_atr = atr[entry_idx]
            if cur_atr <= 0 or np.isnan(cur_atr):
                return 0.0
            sl_pct = np.clip(cur_atr * sl_mult / entry_price, ADAPTIVE_SL_MIN, ADAPTIVE_SL_MAX)
            tp_pct = np.clip(cur_atr * tp_mult / entry_price, ADAPTIVE_TP_MIN, ADAPTIVE_TP_MAX)

            if direction == "LONG":
                sl_price = entry_price * (1 - sl_pct)
                tp_price = entry_price * (1 + tp_pct)
            else:
                sl_price = entry_price * (1 + sl_pct)
                tp_price = entry_price * (1 - tp_pct)

            end_idx = min(entry_idx + max_holding, n)
            for j in range(entry_idx + 1, end_idx):
                if direction == "LONG":
                    if low[j] <= sl_price:
                        return -(sl_pct + fee_round_trip)
                    if high[j] >= tp_price:
                        return tp_pct - fee_round_trip
                    progress = (high[j] - entry_price) / entry_price / tp_pct if tp_pct > 0 else 0
                    if progress >= TRAILING_ACTIVATION:
                        lock = TRAILING_LOCK_RATIO
                        if progress >= 2.0: lock = TRAILING_LOCK_200
                        elif progress >= 1.5: lock = TRAILING_LOCK_150
                        new_sl = entry_price + lock * (high[j] - entry_price)
                        sl_price = max(sl_price, new_sl)
                else:
                    if high[j] >= sl_price:
                        return -(sl_pct + fee_round_trip)
                    if low[j] <= tp_price:
                        return tp_pct - fee_round_trip
                    progress = (entry_price - low[j]) / entry_price / tp_pct if tp_pct > 0 else 0
                    if progress >= TRAILING_ACTIVATION:
                        lock = TRAILING_LOCK_RATIO
                        if progress >= 2.0: lock = TRAILING_LOCK_200
                        elif progress >= 1.5: lock = TRAILING_LOCK_150
                        new_sl = entry_price - lock * (entry_price - low[j])
                        sl_price = min(sl_price, new_sl)

            if end_idx < n:
                exit_price = close[min(end_idx, n - 1)]
                pnl = (exit_price - entry_price) / entry_price if direction == "LONG" else (entry_price - exit_price) / entry_price
                return pnl - fee_round_trip
            return 0.0

        for i in range(n - max_holding):
            if np.isnan(close[i]) or close[i] <= 0:
                continue
            cur_adx = adx_14[i]
            is_ranging = (not np.isnan(cur_adx)) and cur_adx <= ADX_THRESHOLD

            if is_ranging:
                cur_rsi = rsi_14[i]
                cur_close = close[i]
                if cur_rsi < 30 and cur_close < bb_lower[i] and sma_20[i] > cur_close:
                    target_exit = sma_20[i]
                    mr_sl = cur_close * (1 - np.clip(atr[i] * sl_mult / cur_close, ADAPTIVE_SL_MIN, ADAPTIVE_SL_MAX))
                    for k in range(i + 1, min(i + mr_holding, n)):
                        if low[k] <= mr_sl: break
                        if high[k] >= target_exit:
                            if (target_exit - cur_close) / cur_close - fee_round_trip > 0:
                                targets[i] = 2
                            break
                elif cur_rsi > 70 and cur_close > bb_upper[i] and sma_20[i] < cur_close:
                    target_exit = sma_20[i]
                    mr_sl = cur_close * (1 + np.clip(atr[i] * sl_mult / cur_close, ADAPTIVE_SL_MIN, ADAPTIVE_SL_MAX))
                    for k in range(i + 1, min(i + mr_holding, n)):
                        if high[k] >= mr_sl: break
                        if low[k] <= target_exit:
                            if (cur_close - target_exit) / cur_close - fee_round_trip > 0:
                                targets[i] = 0
                            break
            else:
                pnl_long = _sim_dir(i, "LONG")
                pnl_short = _sim_dir(i, "SHORT")
                if pnl_long > 0 and pnl_long >= pnl_short:
                    targets[i] = 2
                elif pnl_short > 0 and pnl_short > pnl_long:
                    targets[i] = 0

        df_unified["target"] = targets

        ema_fast = df_unified["close_price"].ewm(span=12, adjust=False).mean()
        ema_slow = df_unified["close_price"].ewm(span=26, adjust=False).mean()
        ts_raw = abs(ema_fast - ema_slow) / df_unified["close_price"]
        ts_norm = (ts_raw - ts_raw.rolling(100).min()) / (ts_raw.rolling(100).max() - ts_raw.rolling(100).min() + 1e-8)
        ts_norm = ts_norm.fillna(0.5)
        df_unified["trend_strength"] = ts_norm
        df_unified["market_regime"] = np.where(ts_norm > 0.6, "trend", np.where(ts_norm < 0.4, "flat", "mixed"))

        df_merged = pd.merge(
            df_processed,
            df_unified[["date", "target", "trend_strength", "market_regime"]],
            on="date", how="left",
        )
        df_merged.dropna(subset=["target"], inplace=True)
        df_merged["target"] = df_merged["target"].astype(int)

        fe = FeatureEngineer()
        df_enhanced = fe.engineer_features(df_merged)

        y_all = df_enhanced["target"]
        X_all = df_enhanced.drop(
            columns=["target", "date", "news_hour", "series",
                     "close_price_1h", "close_price_24h",
                     "trend_strength", "market_regime"],
            errors="ignore",
        )
        X_all.columns = (
            X_all.columns.str.replace(' ', '_', regex=False)
            .str.replace('.', '_', regex=False)
        )

        # Sample weights
        classes = np.unique(y_all)
        cw = compute_class_weight(class_weight='balanced', classes=classes, y=y_all)
        cw_dict = dict(zip(classes, cw))
        sw = y_all.map(cw_dict).values
        n_sw = len(sw)
        time_decay = np.exp(np.linspace(-1, 0, n_sw))
        time_decay = (time_decay - time_decay.min()) / (time_decay.max() - time_decay.min())
        time_decay = 0.6 + 0.4 * time_decay
        sw = sw * time_decay
        sw = sw / sw.mean()

        logger.info(
            "Prepared %s: %d samples, %d features, target dist: %s",
            currency, len(X_all), len(X_all.columns),
            dict(y_all.value_counts().sort_index()),
        )

        return X_all, y_all, sw

    def _print_summary(self, currency, horizon, metrics, gate_result, elapsed, detailed):
        """Print formatted WF results."""
        self.stdout.write(f"\n  {currency} ({horizon}) — "
                          f"{elapsed:.0f}s total")
        self.stdout.write(f"  F1 (weighted):  {metrics.get('f1_weighted', 0):.4f}")
        self.stdout.write(f"  Precision:      {metrics.get('precision_weighted', 0):.4f}")
        self.stdout.write(f"  Recall:         {metrics.get('recall_weighted', 0):.4f}")
        roc = metrics.get('roc_auc_weighted')
        self.stdout.write(f"  ROC-AUC:        {roc:.4f}" if roc else "  ROC-AUC:        N/A")
        pf = metrics.get('profit_factor')
        self.stdout.write(f"  Profit Factor:  {pf:.3f}" if pf is not None else "  Profit Factor:  N/A")
        sharpe = metrics.get('sharpe')
        self.stdout.write(f"  OOS Sharpe:     {sharpe:.3f}" if sharpe is not None else "  OOS Sharpe:     N/A")

        if metrics.get("stacking_f1"):
            self.stdout.write(f"  Stacking F1:    {metrics['stacking_f1']:.4f}")

        status = self.style.SUCCESS("PASSED") if gate_result["passed"] else self.style.ERROR("REJECTED")
        self.stdout.write(f"  Gate:           {status} ({gate_result['recommendation']})")
        if gate_result["reasons"]:
            for r in gate_result["reasons"]:
                self.stdout.write(f"    - {r}")

        if detailed and metrics.get("folds"):
            self.stdout.write(f"\n  Per-fold results:")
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
