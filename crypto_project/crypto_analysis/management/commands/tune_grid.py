"""manage.py tune_grid — отдельный model-independent Optuna-стади параметров грида (G0.3).

Подбирает GridParams по OOS-Sharpe (purged walk-forward) + Deflated Sharpe / PBO.
НЕ зависит от обученного сигнального ансамбля (ML-фильтр выключен). HMM-state
берётся из models/hmm_24h_{пара}.pkl если есть (faithful по режиму), иначе =0.

Пример:
    manage.py tune_grid --currency BTC_USDT --trials 60 --folds 4
    manage.py tune_grid --currency ETH_USDT --storage sqlite:///grid_tuning/eth.db
"""

import json
import logging
import os

import numpy as np
import pandas as pd
from django.core.management.base import BaseCommand

from crypto_analysis.trading.grid_tuner import (
    build_adx_series,
    build_hmm_state_series,
    tune_grid,
)
from crypto_analysis.trading.strategy_config import DATA_DIR

logger = logging.getLogger(__name__)


class Command(BaseCommand):
    help = "Тюнинг параметров грид-стратегии (отдельный Optuna-стади, без зависимости от моделей)."

    def add_arguments(self, parser):
        parser.add_argument("--currency", type=str, default="BTC_USDT", help="Пара (e.g. BTC_USDT)")
        parser.add_argument("--trials", type=int, default=40)
        parser.add_argument("--folds", type=int, default=4)
        parser.add_argument(
            "--min-train", type=int, default=2000, help="min_train_size для PurgedWalkForwardSplit"
        )
        parser.add_argument(
            "--purge", type=int, default=24, help="purge_bars (≈ горизонт удержания)"
        )
        parser.add_argument("--blocks", type=int, default=8, help="число блоков для PBO (чётное)")
        parser.add_argument(
            "--storage",
            type=str,
            default=None,
            help="Optuna storage URL (sqlite:///...) для резюмируемости",
        )
        parser.add_argument(
            "--out",
            type=str,
            default=None,
            help="Куда сохранить best_params JSON (по умолчанию grid_tuning/)",
        )
        parser.add_argument(
            "--slippage-bps",
            type=float,
            default=0.0,
            help="проскальзывание на сторону в bps (round-trip = 2×)",
        )

    def handle(self, *args, **opts):
        currency = opts["currency"]
        data_file = os.path.join(DATA_DIR, f"unified_data_{currency}.csv")
        if not os.path.exists(data_file):
            logger.error("❌ Нет файла данных: %s", data_file)
            return

        history = pd.read_csv(data_file)
        if "date" in history.columns:
            if np.issubdtype(history["date"].dtype, np.number):
                history["date"] = pd.to_datetime(history["date"], unit="s")
            else:
                history["date"] = pd.to_datetime(history["date"])
        need = {"close_price", "high_price", "low_price"}
        if not need.issubset(history.columns):
            logger.error("❌ В данных нет колонок %s", need - set(history.columns))
            return

        logger.info(
            "🎯 Тюнинг грида %s: %d баров, trials=%d, folds=%d",
            currency,
            len(history),
            opts["trials"],
            opts["folds"],
        )

        signals_df = build_hmm_state_series(history, currency)
        adx_series = build_adx_series(history)

        try:
            result = tune_grid(
                history,
                signals_df,
                adx_series,
                currency,
                n_trials=opts["trials"],
                n_folds=opts["folds"],
                purge_bars=opts["purge"],
                min_train_size=opts["min_train"],
                n_blocks=opts["blocks"],
                storage=opts["storage"],
                slippage_frac=opts["slippage_bps"] / 1e4,
                study_name=f"grid_{currency}",
            )
        except ValueError as e:
            logger.error("❌ Не удалось построить walk-forward фолды: %s", e)
            return

        logger.info("=== РЕЗУЛЬТАТ %s ===", currency)
        logger.info("  Best OOS Sharpe : %.4f", result["best_oos_sharpe"])
        logger.info("  Deflated Sharpe : %s", result["deflated_sharpe"])
        logger.info("  PBO             : %s", result["pbo"])
        logger.info("  Best params     : %s", json.dumps(result["best_params"], ensure_ascii=False))

        out_path = opts["out"] or os.path.join("grid_tuning", f"grid_best_params_{currency}.json")
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        logger.info("💾 Сохранено: %s", out_path)
