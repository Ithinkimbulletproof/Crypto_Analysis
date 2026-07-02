"""
Walk-Forward Validation Pipeline with Purged CV + CSCV.

Provides:
- PurgedWalkForwardSplit: anchored expanding window with purge + embargo
- WalkForwardTrainer: fold-by-fold training → OOF predictions → stacking → CSCV
- compute_cscv_probability: Combinatorially Symmetric CV overfitting metric
- ValidationGate: auto-retrain acceptance/rejection logic

References:
- Marcos Lopez de Prado, "Advances in Financial Machine Learning" (AFML)
- FreqAI walk-forward + expiration + rollback pattern
"""
import os
import json
import logging
import hashlib
import time
from copy import deepcopy
from datetime import datetime, timezone
from itertools import combinations
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    f1_score, precision_score, recall_score,
    roc_auc_score, log_loss,
)
from sklearn.utils.class_weight import compute_class_weight

logger = logging.getLogger(__name__)


# ════════════════════════════════════════════════════════════════
# 1. Purged Walk-Forward Splitter
# ════════════════════════════════════════════════════════════════

class PurgedWalkForwardSplit:
    """
    Anchored expanding-window walk-forward splitter with purge and embargo.

    Train window always starts at index 0 and expands.
    Between train end and test start: purge zone (bars whose labels
    overlap temporally with test data).
    After test end: embargo zone (autocorrelation buffer).

    Parameters
    ----------
    n_folds : int
        Number of walk-forward folds.
    purge_bars : int
        Bars to remove between last train bar and first test bar.
        Should equal MAX_HOLDING_PERIODS for the horizon.
    embargo_pct : float
        Fraction of test fold size added as embargo after test end.
    min_train_size : int
        Minimum number of training samples for a fold to be valid.
    """

    def __init__(
        self,
        n_folds: int = 5,
        purge_bars: int = 36,
        embargo_pct: float = 0.02,
        min_train_size: int = 2000,
    ):
        self.n_folds = n_folds
        self.purge_bars = purge_bars
        self.embargo_pct = embargo_pct
        self.min_train_size = min_train_size

    def split(self, n_samples: int) -> list[tuple[np.ndarray, np.ndarray]]:
        """
        Generate (train_indices, test_indices) for each fold.

        Fold layout (anchored expanding window):
          Fold k: Train [0 .. boundary_k]
                  Purge (boundary_k .. boundary_k + purge_bars]  ← excluded
                  Test  (boundary_k + purge_bars .. boundary_{k+1}]

        Returns list of (train_idx, test_idx) numpy arrays.
        """
        test_total = n_samples - self.min_train_size - self.purge_bars
        if test_total <= 0:
            raise ValueError(
                f"Not enough samples ({n_samples}) for min_train={self.min_train_size} "
                f"+ purge={self.purge_bars}. Need at least {self.min_train_size + self.purge_bars + 100}."
            )

        fold_test_size = test_total // self.n_folds
        if fold_test_size < 50:
            raise ValueError(
                f"Test fold too small ({fold_test_size}). "
                f"Reduce n_folds or provide more data."
            )

        folds = []
        for k in range(self.n_folds):
            train_end = self.min_train_size + k * fold_test_size
            test_start = train_end + self.purge_bars
            test_end = test_start + fold_test_size

            if k == self.n_folds - 1:
                test_end = n_samples

            if test_end > n_samples:
                test_end = n_samples
            if test_start >= test_end:
                continue

            embargo_size = max(1, int(self.embargo_pct * (test_end - test_start)))
            embargo_end = min(test_end + embargo_size, n_samples)

            train_idx = np.arange(0, train_end)
            test_idx = np.arange(test_start, test_end)

            if len(train_idx) < self.min_train_size:
                continue

            folds.append((train_idx, test_idx))

            logger.info(
                "  Fold %d/%d: train [0..%d] (%d bars), "
                "purge %d bars, test [%d..%d] (%d bars), embargo %d bars",
                k + 1, self.n_folds, train_end - 1, len(train_idx),
                self.purge_bars, test_start, test_end - 1, len(test_idx),
                embargo_size,
            )

        if not folds:
            raise ValueError("No valid folds generated. Check data size and parameters.")

        return folds

    def describe(self, n_samples: int) -> str:
        """Human-readable summary of the split plan."""
        folds = self.split(n_samples)
        total_test = sum(len(t) for _, t in folds)
        lines = [
            f"PurgedWalkForwardSplit: {len(folds)} folds, "
            f"purge={self.purge_bars}, embargo={self.embargo_pct:.0%}",
            f"  Total samples: {n_samples}, "
            f"test coverage: {total_test}/{n_samples} ({total_test/n_samples:.1%})",
        ]
        return "\n".join(lines)


# ════════════════════════════════════════════════════════════════
# 2. Walk-Forward Trainer
# ════════════════════════════════════════════════════════════════

class WalkForwardTrainer:
    """
    Runs walk-forward training across all folds, collecting OOF predictions
    for stacking and realistic metric evaluation.

    Does NOT replace train_all_models for deployment — this is a VALIDATION tool.
    After WF proves the strategy works, deploy via normal train_all_models.

    Parameters
    ----------
    splitter : PurgedWalkForwardSplit
    currency : str
    horizon : str
    n_jobs : int
        CPU threads for tree models (hardware constraint: 8 of 14 cores).
    """

    def __init__(
        self,
        splitter: PurgedWalkForwardSplit,
        currency: str,
        horizon: str = "24h",
        n_jobs: int = 8,
    ):
        self.splitter = splitter
        self.currency = currency
        self.horizon = horizon
        self.n_jobs = n_jobs
        self.fold_results = []
        self.oof_predictions = None
        self.oof_labels = None

    def run(
        self,
        X_all: pd.DataFrame,
        y_all: pd.Series,
        sample_weights_all: Optional[np.ndarray] = None,
    ) -> dict:
        """
        Execute walk-forward validation across all folds.

        Returns dict with OOF metrics, per-fold results, CSCV probability.
        """
        from crypto_analysis.ml_models.train_models import (
            train_xgb, train_lgb, train_catboost,
        )
        from crypto_analysis.ml_models.hyperparams_tuner import (
            remove_collinear_features,
            remove_low_variance_features,
            remove_unstable_features,
        )
        from crypto_analysis.ml_models.advanced_stacking import AdvancedStacking

        n_samples = len(X_all)
        n_classes = len(np.unique(y_all))
        folds = self.splitter.split(n_samples)
        safe_currency = self.currency.replace("/", "_")

        logger.info(
            "=" * 60 + "\n"
            "  Walk-Forward Validation: %s (%s)\n"
            "  %d folds, %d samples, %d classes\n" +
            "=" * 60,
            self.currency, self.horizon, len(folds), n_samples, n_classes,
        )

        oof_base_preds = np.full((n_samples, n_classes * 3), np.nan)
        oof_labels = np.full(n_samples, -1, dtype=int)
        self.fold_results = []

        for fold_idx, (train_idx, test_idx) in enumerate(folds):
            fold_start = time.time()
            logger.info("\n--- Fold %d/%d ---", fold_idx + 1, len(folds))

            X_train = X_all.iloc[train_idx].copy()
            y_train = y_all.iloc[train_idx].copy()
            X_test = X_all.iloc[test_idx].copy()
            y_test = y_all.iloc[test_idx].copy()

            sw_fold = None
            if sample_weights_all is not None:
                sw_fold = sample_weights_all[train_idx]

            # --- Per-fold feature selection ---
            selected_cols = self._select_features(X_train, y_train)
            X_train = X_train[selected_cols]
            X_test = X_test[selected_cols]

            logger.info(
                "  Train: %d samples, Test: %d samples, Features: %d",
                len(X_train), len(X_test), len(selected_cols),
            )

            # --- Train base models ---
            try:
                xgb_model = train_xgb(
                    X_train, y_train, safe_currency, self.horizon,
                    sample_weight=sw_fold,
                )
                lgb_model = train_lgb(
                    X_train, y_train, safe_currency, self.horizon,
                    sample_weight=sw_fold,
                )
                cat_model = train_catboost(
                    X_train, y_train, safe_currency, self.horizon,
                    sample_weight=sw_fold,
                )
            except Exception as e:
                logger.error("Fold %d training failed: %s", fold_idx + 1, e)
                continue

            # --- Predict on test (OOF) ---
            try:
                preds_xgb = xgb_model.predict_proba(X_test)
                preds_lgb = lgb_model.predict_proba(X_test)
                preds_cat = cat_model.predict_proba(X_test)
            except Exception as e:
                logger.error("Fold %d prediction failed: %s", fold_idx + 1, e)
                continue

            base_concat = np.concatenate([preds_xgb, preds_lgb, preds_cat], axis=1)
            oof_base_preds[test_idx] = base_concat
            oof_labels[test_idx] = y_test.values

            # NOTE (Phase 1.2): per-fold stacking removed.
            # Старая схема обучала AdvancedStacking на in-sample predictions
            # базовых моделей (X_stack_train = xgb.predict_proba(X_train)),
            # а затем оценивала на OOF — meta-модель видела переобученные
            # in-sample паттерны base-моделей. Теперь stacking обучается
            # один раз после всех folds на OOF base preds с purged inner split
            # (см. блок "Global stacking on OOF" ниже).

            # --- Per-fold metrics ---
            fold_preds = np.argmax(base_concat, axis=1)
            fold_f1 = f1_score(y_test, fold_preds, average="weighted", zero_division=0)

            elapsed = time.time() - fold_start
            fold_result = {
                "fold": fold_idx + 1,
                "train_size": len(train_idx),
                "test_size": len(test_idx),
                "n_features": len(selected_cols),
                "f1_weighted": float(fold_f1),
                "elapsed_sec": round(elapsed, 1),
            }
            self.fold_results.append(fold_result)
            logger.info(
                "  Fold %d result: F1=%.4f, time=%.1fs",
                fold_idx + 1, fold_f1, elapsed,
            )

        # --- Aggregate OOF metrics ---
        valid_mask = oof_labels >= 0
        if valid_mask.sum() == 0:
            logger.error("No valid OOF predictions generated!")
            return {"status": "failed", "reason": "no valid folds"}

        self.oof_predictions = oof_base_preds[valid_mask]
        self.oof_labels = oof_labels[valid_mask]

        oof_preds_class = np.argmax(self.oof_predictions[:, :3], axis=1)

        metrics = self._compute_metrics(self.oof_labels, self.oof_predictions, oof_preds_class)

        # --- Global stacking on OOF (Phase 1.2) ---
        # Inner purged temporal split по OOF base preds:
        #   [ STACK_FIT ] [ PURGE ] [ STACK_EVAL ]
        # stacking обучается на первой части и оценивается на второй.
        # Purge между ними защищает от label-leakage (path-aware target).
        purge_bars = self.splitter.purge_bars
        n_valid = len(self.oof_labels)
        stack_eval_size = max(int(n_valid * 0.20), 100)
        stack_fit_end = n_valid - stack_eval_size - purge_bars

        if stack_fit_end >= 200 and len(np.unique(self.oof_labels[:stack_fit_end])) > 1:
            try:
                oof_preds_clean = np.nan_to_num(self.oof_predictions)
                global_stacking = AdvancedStacking(purge_bars=purge_bars)
                global_stacking.fit(
                    oof_preds_clean[:stack_fit_end],
                    self.oof_labels[:stack_fit_end],
                )

                stack_eval_start = stack_fit_end + purge_bars
                stack_eval_X = oof_preds_clean[stack_eval_start:]
                stack_eval_y = self.oof_labels[stack_eval_start:]
                stack_preds_class = global_stacking.predict(stack_eval_X)

                stack_f1 = f1_score(
                    stack_eval_y, stack_preds_class,
                    average="weighted", zero_division=0,
                )
                metrics["stacking_f1"] = float(stack_f1)
                logger.info(
                    "  Stacking global F1 (OOF, purged inner split): %.4f "
                    "(fit n=%d, purge=%d, eval n=%d, meta=%s)",
                    stack_f1, stack_fit_end, purge_bars,
                    len(stack_eval_y), global_stacking.best_meta_name,
                )
            except Exception as e:
                logger.warning("Global stacking on OOF failed: %s", e)
                metrics["stacking_f1"] = None
        else:
            logger.warning(
                "Недостаточно OOF для global stacking (fit_end=%d, n_valid=%d, "
                "purge=%d). Пропускаем stacking metrics.",
                stack_fit_end, n_valid, purge_bars,
            )
            metrics["stacking_f1"] = None

        # --- CSCV ---
        try:
            cscv_prob = compute_cscv_probability(
                self.oof_labels, self.oof_predictions,
                n_groups=10,
            )
            metrics["cscv_overfit_probability"] = float(cscv_prob)
            logger.info("  CSCV Overfit Probability: %.2f%%", cscv_prob * 100)
        except Exception as e:
            logger.warning("CSCV computation failed: %s", e)
            metrics["cscv_overfit_probability"] = None

        # --- OOS economic metrics (3c): PnL предсказанных сделок path-aware
        #     симуляцией (Sharpe/PF/PSR). F1 ≠ PnL; кормит экономический
        #     ValidationGate. Guarded — никогда не ломает WF.
        try:
            price_cols = ("close_price", "high_price", "low_price")
            if all(c in X_all.columns for c in price_cols):
                from crypto_analysis.ml_models.oof_returns import oof_economic_metrics
                valid_positions = np.where(valid_mask)[0]
                if self.oof_predictions.shape[1] == 9:  # 3 base × 3 classes → soft-vote
                    ens_class = np.argmax(
                        self.oof_predictions.reshape(-1, 3, 3).mean(axis=1), axis=1)
                else:
                    ens_class = np.argmax(self.oof_predictions[:, :3], axis=1)
                econ = oof_economic_metrics(
                    ens_class,
                    X_all["close_price"].values,
                    X_all["high_price"].values,
                    X_all["low_price"].values,
                    self.horizon, entry_positions=valid_positions,
                )
                metrics.update(econ)
                logger.info(
                    "  OOS economic: Sharpe=%.3f PF=%.3f PSR=%.3f trades=%d",
                    econ["sharpe"], econ["profit_factor"],
                    econ["deflated_sharpe"], econ["n_trades"],
                )
            else:
                logger.info("  OOS economic metrics: пропущено (нет OHLC в X_all)")
        except Exception as e:
            logger.warning("OOS economic metrics failed: %s", e)

        metrics["folds"] = self.fold_results
        metrics["status"] = "ok"

        # --- Summary ---
        logger.info(
            "\n" + "=" * 60 + "\n"
            "  Walk-Forward Results: %s (%s)\n"
            "  OOF samples: %d | F1: %.4f | CSCV overfit: %s\n" +
            "=" * 60,
            self.currency, self.horizon,
            valid_mask.sum(),
            metrics.get("f1_weighted", 0),
            f"{cscv_prob:.1%}" if metrics.get("cscv_overfit_probability") is not None else "N/A",
        )

        return metrics

    def _select_features(
        self, X_train: pd.DataFrame, y_train: pd.Series
    ) -> list[str]:
        """Per-fold feature selection (same logic as train_models.py)."""
        from crypto_analysis.ml_models.hyperparams_tuner import (
            remove_collinear_features,
            remove_low_variance_features,
            remove_unstable_features,
        )

        X_sel = X_train.copy()
        X_sel = remove_low_variance_features(X_sel, variance_threshold=1e-4)
        X_sel = remove_collinear_features(X_sel, threshold=0.90, method='correlation')

        if len(X_sel.columns) > 50:
            X_sel = remove_unstable_features(
                X_sel, y_train,
                stability_threshold=0.30,
                window_size=min(200, len(X_sel) // 4),
            )

        if len(X_sel.columns) > 80:
            correlations = X_sel.apply(
                lambda col: abs(col.corr(y_train))
                if col.dtype in [np.float64, np.float32] else 0
            ).fillna(0)
            low_corr = correlations[correlations < 0.01].index.tolist()
            if low_corr and len(X_sel.columns) - len(low_corr) > 30:
                X_sel = X_sel.drop(columns=low_corr)

        max_features = 150
        if len(X_sel.columns) > max_features:
            correlations = X_sel.apply(
                lambda col: abs(col.corr(y_train))
                if col.dtype in [np.float64, np.float32] else 0
            ).fillna(0)
            top = correlations.nlargest(max_features).index.tolist()
            X_sel = X_sel[top]

        if len(X_sel.columns) < 10:
            X_sel = X_train.copy()
            X_sel = remove_low_variance_features(X_sel, variance_threshold=1e-6)
            X_sel = remove_collinear_features(X_sel, threshold=0.95, method='correlation')

        return X_sel.columns.tolist()

    @staticmethod
    def _compute_metrics(
        y_true: np.ndarray,
        probas: np.ndarray,
        y_pred: np.ndarray,
    ) -> dict:
        """Compute classification metrics on OOF predictions."""
        classes = np.unique(y_true)
        metrics = {
            "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
            "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
            "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        }

        try:
            avg_proba = probas[:, :3]
            metrics["roc_auc_weighted"] = float(
                roc_auc_score(y_true, avg_proba, multi_class="ovr", average="weighted", labels=classes)
            )
        except Exception:
            metrics["roc_auc_weighted"] = None

        for cls_val, cls_name in [(0, "SHORT"), (1, "HOLD"), (2, "LONG")]:
            mask = y_true == cls_val
            pred_mask = y_pred == cls_val
            if mask.sum() > 0 and pred_mask.sum() > 0:
                tp = ((y_pred == cls_val) & (y_true == cls_val)).sum()
                metrics[f"{cls_name}_precision"] = float(tp / max(pred_mask.sum(), 1))
                metrics[f"{cls_name}_recall"] = float(tp / max(mask.sum(), 1))
                metrics[f"{cls_name}_count"] = int(mask.sum())

        logger.info(
            "  OOF Metrics: F1=%.4f, Precision=%.4f, Recall=%.4f, ROC-AUC=%s",
            metrics["f1_weighted"],
            metrics["precision_weighted"],
            metrics["recall_weighted"],
            f"{metrics['roc_auc_weighted']:.4f}" if metrics.get("roc_auc_weighted") else "N/A",
        )

        return metrics


# ════════════════════════════════════════════════════════════════
# 3. CSCV Overfitting Probability
# ════════════════════════════════════════════════════════════════

def compute_cscv_probability(
    y_true: np.ndarray,
    probas: np.ndarray,
    n_groups: int = 10,
    metric_fn=None,
) -> float:
    """
    Combinatorially Symmetric Cross-Validation (CSCV) overfitting probability.

    Splits OOF predictions into n_groups chronological blocks.
    For each combination of n_groups/2 blocks as "in-sample" vs "out-of-sample":
      compute metric on both halves.
    P(overfit) = fraction of combinations where IS metric > OOS metric.

    If P(overfit) > 0.50, the strategy is likely overfit.

    Parameters
    ----------
    y_true : array, shape (n,)
    probas : array, shape (n, n_classes * 3) — OOF base model probas
    n_groups : int — number of chronological blocks (even)
    metric_fn : callable(y_true, y_pred) → float, default=f1_weighted

    Returns
    -------
    float : probability of overfitting [0.0, 1.0]
    """
    if metric_fn is None:
        def metric_fn(yt, yp):
            return f1_score(yt, yp, average="weighted", zero_division=0)

    n = len(y_true)
    if n_groups % 2 != 0:
        n_groups -= 1
    half = n_groups // 2

    block_size = n // n_groups
    if block_size < 20:
        raise ValueError(f"Too few samples per block ({block_size}). Reduce n_groups.")

    blocks_y = []
    blocks_pred = []
    for i in range(n_groups):
        start = i * block_size
        end = start + block_size if i < n_groups - 1 else n
        blocks_y.append(y_true[start:end])
        blocks_pred.append(np.argmax(probas[start:end, :3], axis=1))

    group_indices = list(range(n_groups))
    combos = list(combinations(group_indices, half))

    max_combos = 252
    if len(combos) > max_combos:
        rng = np.random.RandomState(42)
        selected = rng.choice(len(combos), size=max_combos, replace=False)
        combos = [combos[i] for i in selected]

    overfit_count = 0
    total = 0

    for is_blocks in combos:
        oos_blocks = tuple(i for i in group_indices if i not in is_blocks)

        y_is = np.concatenate([blocks_y[i] for i in is_blocks])
        pred_is = np.concatenate([blocks_pred[i] for i in is_blocks])
        y_oos = np.concatenate([blocks_y[i] for i in oos_blocks])
        pred_oos = np.concatenate([blocks_pred[i] for i in oos_blocks])

        if len(np.unique(y_is)) < 2 or len(np.unique(y_oos)) < 2:
            continue

        metric_is = metric_fn(y_is, pred_is)
        metric_oos = metric_fn(y_oos, pred_oos)

        if metric_is > metric_oos:
            overfit_count += 1
        total += 1

    if total == 0:
        return 0.5

    return overfit_count / total


# ════════════════════════════════════════════════════════════════
# 4. Validation Gate (for auto-retrain)
# ════════════════════════════════════════════════════════════════

class ValidationGate:
    """
    Decides whether a newly retrained model should replace the current champion.

    Checks:
    1. F1 weighted >= threshold
    2. Win rate proxy (LONG+SHORT precision) >= threshold
    3. CSCV overfit probability <= threshold
    4. No severe class collapse (each class predicted at least N times)
    5. (опционально) экономические: DSR / Sharpe / Profit Factor >= порога.
       Включаются, ТОЛЬКО если порог задан И метрика присутствует в wf_metrics
       (иначе проверка пропускается — не блокирует при отсутствии данных). F1 ≠
       PnL, поэтому промоут champion'а стоит гейтить и денежной метрикой (D2).
       По умолчанию min_* = None → поведение гейта БЕЗ изменений (backward-compat).
    """

    def __init__(
        self,
        min_f1: float = 0.35,
        min_wr_proxy: float = 0.40,
        max_cscv_overfit: float = 0.55,
        min_class_predictions: int = 10,
        min_dsr: float | None = None,
        min_sharpe: float | None = None,
        min_profit_factor: float | None = None,
    ):
        self.min_f1 = min_f1
        self.min_wr_proxy = min_wr_proxy
        self.max_cscv_overfit = max_cscv_overfit
        self.min_class_predictions = min_class_predictions
        self.min_dsr = min_dsr
        self.min_sharpe = min_sharpe
        self.min_profit_factor = min_profit_factor

    def evaluate(self, wf_metrics: dict) -> dict:
        """
        Evaluate walk-forward metrics against gate thresholds.

        Returns dict with:
          passed: bool
          reasons: list of failure reasons (empty if passed)
          recommendation: 'deploy' | 'reject' | 'review'
        """
        reasons = []

        f1 = wf_metrics.get("f1_weighted", 0)
        if f1 < self.min_f1:
            reasons.append(f"F1 {f1:.4f} < {self.min_f1}")

        long_prec = wf_metrics.get("LONG_precision", 0)
        short_prec = wf_metrics.get("SHORT_precision", 0)
        wr_proxy = (long_prec + short_prec) / 2 if (long_prec + short_prec) > 0 else 0
        if wr_proxy < self.min_wr_proxy:
            reasons.append(f"WR proxy {wr_proxy:.4f} < {self.min_wr_proxy}")

        cscv = wf_metrics.get("cscv_overfit_probability")
        if cscv is not None and cscv > self.max_cscv_overfit:
            reasons.append(f"CSCV overfit {cscv:.2%} > {self.max_cscv_overfit:.0%}")

        for cls_name in ["LONG", "SHORT"]:
            count = wf_metrics.get(f"{cls_name}_count", 0)
            if count < self.min_class_predictions:
                reasons.append(f"{cls_name} count {count} < {self.min_class_predictions}")

        # --- (5) Экономические проверки (аддитивно, только если порог задан
        #         И метрика есть). F1/precision ≠ PnL: champion должен быть ещё
        #         и денежно устойчив (Deflated Sharpe отсекает удачу перебора).
        dsr = wf_metrics.get("deflated_sharpe")
        if self.min_dsr is not None and dsr is not None and dsr < self.min_dsr:
            reasons.append(f"DSR {dsr:.3f} < {self.min_dsr}")

        sharpe = wf_metrics.get("sharpe")
        if self.min_sharpe is not None and sharpe is not None and sharpe < self.min_sharpe:
            reasons.append(f"Sharpe {sharpe:.3f} < {self.min_sharpe}")

        pf = wf_metrics.get("profit_factor")
        if self.min_profit_factor is not None and pf is not None and pf < self.min_profit_factor:
            reasons.append(f"ProfitFactor {pf:.3f} < {self.min_profit_factor}")

        passed = len(reasons) == 0
        recommendation = "deploy" if passed else "reject"

        if not passed and len(reasons) == 1 and "CSCV" in reasons[0]:
            recommendation = "review"

        result = {
            "passed": passed,
            "reasons": reasons,
            "recommendation": recommendation,
            "metrics_summary": {
                "f1": f1,
                "wr_proxy": wr_proxy,
                "cscv": cscv,
                "dsr": dsr,
                "sharpe": sharpe,
                "profit_factor": pf,
            },
        }

        logger.info(
            "ValidationGate: %s (%s)%s",
            "PASSED" if passed else "REJECTED",
            recommendation,
            f" — {'; '.join(reasons)}" if reasons else "",
        )

        return result


# ════════════════════════════════════════════════════════════════
# 5. Model Versioning Helpers
# ════════════════════════════════════════════════════════════════

def compute_model_version(currency: str, horizon: str) -> str:
    """Compute a hash of current model files for version tracking."""
    model_dir = "models"
    safe_currency = currency.replace("/", "_")
    files = [
        f"xgb_{horizon}_{safe_currency}.pkl",
        f"lgb_{horizon}_{safe_currency}.pkl",
        f"catboost_{horizon}_{safe_currency}.pkl",
        f"stacking_{horizon}_{safe_currency}.pkl",
    ]
    hasher = hashlib.md5()
    for fname in files:
        path = os.path.join(model_dir, fname)
        if os.path.exists(path):
            hasher.update(str(os.path.getmtime(path)).encode())
            hasher.update(str(os.path.getsize(path)).encode())
    return hasher.hexdigest()[:12]


def save_wf_report(
    currency: str,
    horizon: str,
    metrics: dict,
    gate_result: Optional[dict] = None,
    model_type: str = "stacking",
    model_version_obj=None,
):
    """
    Save walk-forward validation report as JSON AND persist to WalkForwardResult.

    Args:
        currency:   'BTC/USDT' и т.п.
        horizon:    '12h' / '24h' / ...
        metrics:    dict c f1_weighted, LONG_precision, cscv_overfit_probability, ...
        gate_result: опционально результат ValidationGate.evaluate() (passed/reasons/recommendation)
        model_type:  какая модель в отчёте (stacking/xgb/lgb/catboost/…)
        model_version_obj: опциональный Django-объект ModelVersion,
                           с которым связать отчёт (Фаза 1.1)
    """
    report_dir = os.path.join("models", "wf_reports")
    os.makedirs(report_dir, exist_ok=True)

    safe_currency = currency.replace("/", "_")
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"wf_{safe_currency}_{horizon}_{ts}.json"

    report = {
        "currency": currency,
        "horizon": horizon,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_version": compute_model_version(currency, horizon),
        "model_type": model_type,
        **metrics,
    }
    if gate_result:
        report["gate"] = gate_result

    path = os.path.join(report_dir, filename)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)

    logger.info("WF report saved: %s", path)

    _persist_wf_result_to_db(
        currency=currency,
        horizon=horizon,
        model_type=model_type,
        metrics=metrics,
        gate_result=gate_result,
        report_path=path,
        model_version_obj=model_version_obj,
    )

    return path


def _persist_wf_result_to_db(
    currency: str,
    horizon: str,
    model_type: str,
    metrics: dict,
    gate_result: Optional[dict],
    report_path: str,
    model_version_obj,
):
    """
    Идемпотентная запись WalkForwardResult. Ошибки логируем, но не
    прерываем обучение (отчёт уже на диске — данные не потеряны).
    """
    try:
        from crypto_analysis.models import WalkForwardResult
        from django.db import close_old_connections

        close_old_connections()

        gate_passed = bool(gate_result and gate_result.get("passed"))
        recommendation = (gate_result or {}).get("recommendation", "review")
        gate_reasons = list((gate_result or {}).get("reasons", []))

        WalkForwardResult.objects.create(
            currency=currency,
            horizon=horizon,
            model_type=model_type,
            model_version=model_version_obj,
            timestamp=datetime.now(timezone.utc),
            n_folds=metrics.get("n_folds"),
            train_size=metrics.get("train_size"),
            test_size=metrics.get("test_size") or metrics.get("oof_size"),
            f1_weighted=metrics.get("f1_weighted"),
            accuracy=metrics.get("accuracy"),
            long_precision=metrics.get("LONG_precision"),
            long_recall=metrics.get("LONG_recall"),
            short_precision=metrics.get("SHORT_precision"),
            short_recall=metrics.get("SHORT_recall"),
            long_count=metrics.get("LONG_count"),
            short_count=metrics.get("SHORT_count"),
            hold_count=metrics.get("HOLD_count"),
            cscv_overfit_probability=metrics.get("cscv_overfit_probability"),
            information_coefficient=metrics.get("information_coefficient"),
            psi_max_feature=metrics.get("psi_max_feature"),
            gate_passed=gate_passed,
            gate_reasons=gate_reasons,
            recommendation=recommendation,
            report_path=report_path,
            raw_metrics={k: v for k, v in metrics.items()
                         if isinstance(v, (int, float, str, bool, list, dict, type(None)))},
        )
        logger.debug("WalkForwardResult persisted for %s %s", currency, horizon)
    except Exception as e:
        logger.warning("Failed to persist WalkForwardResult: %s", e)
