"""
Management command: verify_backtest_live_parity.

Фаза 1.4: проверка, что backtest (precompute_signals_bulk) и live
(make_predictions) выдают идентичный сигнал и близкие вероятности
для последнего закрытого бара истории.

Без этой проверки нельзя верить бэктесту: если в precompute забудут
вызвать FeatureEngineer — transformer добьёт недостающие feature-колонки
нулями, и бэктест перестанет отражать live.

Использование:
    python manage.py verify_backtest_live_parity --currency BTC/USDT
    python manage.py verify_backtest_live_parity --currency BTC/USDT --horizon 24h
    python manage.py verify_backtest_live_parity --all            # все валюты по unified_data_*.csv
    python manage.py verify_backtest_live_parity --all --prob-tol 1e-6 --strict
    python manage.py verify_backtest_live_parity --currency BTC/USDT --dump-diff  # если не parity — сохранить diff
"""
from __future__ import annotations

import os
import sys
import glob
import json
import logging
from typing import Optional

import numpy as np
import pandas as pd
from django.core.management.base import BaseCommand, CommandError

from crypto_analysis.ml_models.predictions import (
    make_predictions,
    precompute_signals_bulk,
    load_model_and_transformer,
)


DATA_DIR = "data_exports"
DEFAULT_HORIZON = "24h"
DEFAULT_LOOKBACK = 48
DEFAULT_WINDOW_BARS = 200          # окно для make_predictions (достаточно для SMA_50 / rolling_24)
DEFAULT_PROB_TOL = 1e-6


class Command(BaseCommand):
    help = ("Фаза 1.4: проверка parity между backtest (precompute_signals_bulk) "
            "и live (make_predictions) на последнем закрытом баре.")

    def add_arguments(self, parser):
        parser.add_argument("--currency", type=str, default="",
                            help="Одна валюта, напр. BTC/USDT. Если пусто — используется --all.")
        parser.add_argument("--all", action="store_true",
                            help="Перебрать все unified_data_*.csv в DATA_DIR.")
        parser.add_argument("--horizon", type=str, default=DEFAULT_HORIZON)
        parser.add_argument("--lookback", type=int, default=DEFAULT_LOOKBACK,
                            help="Lookback для precompute_signals_bulk (default=48)")
        parser.add_argument("--window-bars", type=int, default=DEFAULT_WINDOW_BARS,
                            help="Сколько последних баров передавать в make_predictions (default=200)")
        parser.add_argument("--prob-tol", type=float, default=DEFAULT_PROB_TOL,
                            help="Допустимая разница по вероятностям (default=1e-6)")
        parser.add_argument("--strict", action="store_true",
                            help="Падать с non-zero exit-code при расхождении.")
        parser.add_argument("--dump-diff", action="store_true",
                            help="При расхождении сохранить feature-diff в reports/parity_diff_<cur>.csv.")

    def handle(self, *args, **opts):
        currency: str = opts["currency"].strip()
        run_all: bool = opts["all"]
        horizon: str = opts["horizon"]
        lookback: int = opts["lookback"]
        window_bars: int = opts["window_bars"]
        prob_tol: float = opts["prob_tol"]
        strict: bool = opts["strict"]
        dump_diff: bool = opts["dump_diff"]

        # Без флагов = максимальный охват: прогнать ВСЕ валюты (эквивалент --all).
        if not currency and not run_all:
            run_all = True
            self.stdout.write(
                "Ни --currency, ни --all не заданы → режим --all (все unified_data_*.csv)."
            )

        targets: list[str] = []
        if run_all:
            pattern = os.path.join(DATA_DIR, "unified_data_*.csv")
            for path in sorted(glob.glob(pattern)):
                name = os.path.basename(path).replace("unified_data_", "").replace(".csv", "")
                targets.append(name)
        else:
            targets = [currency.replace("/", "_")]

        if not targets:
            raise CommandError(f"Не найдено ни одной валюты (pattern={DATA_DIR}/unified_data_*.csv)")

        n_ok, n_fail = 0, 0
        failures: list[dict] = []

        for cur in targets:
            csv_path = os.path.join(DATA_DIR, f"unified_data_{cur}.csv")
            if not os.path.exists(csv_path):
                self.stderr.write(f"[SKIP] {cur}: нет файла {csv_path}")
                continue

            df = pd.read_csv(csv_path)
            if len(df) < window_bars:
                self.stderr.write(f"[SKIP] {cur}: в файле всего {len(df)} баров < window_bars={window_bars}")
                continue

            try:
                result = self._verify_one(df, cur, horizon, lookback, window_bars, prob_tol, dump_diff)
            except Exception as e:
                self.stderr.write(f"[ERROR] {cur}: {e}")
                if strict:
                    raise
                failures.append({"currency": cur, "reason": f"exception: {e}"})
                n_fail += 1
                continue

            if result["ok"]:
                n_ok += 1
                self.stdout.write(self.style.SUCCESS(
                    f"[OK] {cur}/{horizon}: signal={result['signal']} "
                    f"Δprob_max={result['prob_max_diff']:.2e}"
                ))
            else:
                n_fail += 1
                failures.append({"currency": cur, **result})
                self.stderr.write(self.style.ERROR(
                    f"[FAIL] {cur}/{horizon}: live={result['live_signal']} "
                    f"backtest={result['backtest_signal']} "
                    f"Δprob_max={result['prob_max_diff']:.2e} "
                    f"reason={result['reason']}"
                ))

        self.stdout.write("")
        self.stdout.write(f"Parity report: OK={n_ok}  FAIL={n_fail}  TOTAL={n_ok + n_fail}")

        if failures and strict:
            sys.exit(1)

    def _verify_one(
        self,
        df: pd.DataFrame,
        currency: str,
        horizon: str,
        lookback: int,
        window_bars: int,
        prob_tol: float,
        dump_diff: bool,
    ) -> dict:
        """Сверяет последние N баров между live и backtest.

        Возвращает dict с ключами:
            ok, signal, live_signal, backtest_signal, prob_max_diff, reason
        """
        history = df.tail(window_bars).copy().reset_index(drop=True)

        models, transformers = load_model_and_transformer(currency, horizon)
        if not models or "stacking" not in models or "tree" not in transformers:
            return {
                "ok": False,
                "live_signal": None,
                "backtest_signal": None,
                "prob_max_diff": float("nan"),
                "reason": "модели не загружены (нет stacking или tree transformer)",
                "signal": None,
            }

        live = make_predictions(
            window=history.copy(),
            lookback=lookback,
            currency=currency,
            loaded_models=models,
            loaded_transformers=transformers,
            horizons_to_predict=[horizon],
        )
        if horizon not in live:
            return {
                "ok": False, "live_signal": None, "backtest_signal": None,
                "prob_max_diff": float("nan"),
                "reason": f"make_predictions не вернул horizon={horizon}",
                "signal": None,
            }

        signals_df = precompute_signals_bulk(
            history=history.copy(),
            models=models,
            transformers=transformers,
            horizon=horizon,
            currency=currency,
            lookback=lookback,
        )
        last = signals_df.iloc[-1]

        live_signal = live[horizon]["signal"]
        backtest_signal = str(last["signal"])

        live_probs = np.asarray(live[horizon]["probabilities"], dtype=float)  # [S, H, L]
        bt_probs = np.asarray([last["proba_short"], last["proba_hold"], last["proba_long"]], dtype=float)
        prob_diffs = np.abs(live_probs - bt_probs)
        prob_max_diff = float(prob_diffs.max())

        ok = True
        reasons: list[str] = []
        if live_signal != backtest_signal:
            ok = False
            reasons.append("signals_differ")
        if prob_max_diff > prob_tol:
            ok = False
            reasons.append(f"prob_diff>{prob_tol:g}")

        if not ok and dump_diff:
            self._dump_feature_diff(history, currency, horizon, models, transformers, lookback)

        return {
            "ok": ok,
            "signal": live_signal if ok else None,
            "live_signal": live_signal,
            "backtest_signal": backtest_signal,
            "prob_max_diff": prob_max_diff,
            "reason": ",".join(reasons) if reasons else "",
            "live_probs": live_probs.tolist(),
            "backtest_probs": bt_probs.tolist(),
        }

    def _dump_feature_diff(self, history, currency, horizon, models, transformers, lookback):
        """При расхождении — сохранить diff feature vectors последней строки в CSV."""
        from crypto_analysis.ml_models.feature_engineering import FeatureEngineer

        os.makedirs("reports", exist_ok=True)
        transformer_tree = transformers["tree"]

        fe = FeatureEngineer()
        live_enh = fe.engineer_features(history.copy())
        live_X = transformer_tree.transform(live_enh).iloc[[-1]].apply(pd.to_numeric, errors="coerce").fillna(0)

        bt_enh = fe.engineer_features(history.copy())
        bt_X = transformer_tree.transform(bt_enh).iloc[[-1]].apply(pd.to_numeric, errors="coerce").fillna(0)

        common = sorted(set(live_X.columns) & set(bt_X.columns))
        diff_rows = []
        for col in common:
            lv = float(live_X[col].iloc[0])
            bv = float(bt_X[col].iloc[0])
            if not np.isclose(lv, bv, atol=1e-9, equal_nan=False):
                diff_rows.append({"column": col, "live": lv, "backtest": bv, "diff": lv - bv})

        only_live = sorted(set(live_X.columns) - set(bt_X.columns))
        only_bt = sorted(set(bt_X.columns) - set(live_X.columns))

        out_path = f"reports/parity_diff_{currency}_{horizon}.csv"
        pd.DataFrame(diff_rows).to_csv(out_path, index=False)
        meta = {
            "currency": currency,
            "horizon": horizon,
            "only_in_live_features": only_live,
            "only_in_backtest_features": only_bt,
            "diff_rows": len(diff_rows),
        }
        with open(f"reports/parity_diff_{currency}_{horizon}.meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)
        self.stderr.write(f"[DIFF] сохранён: {out_path}")
