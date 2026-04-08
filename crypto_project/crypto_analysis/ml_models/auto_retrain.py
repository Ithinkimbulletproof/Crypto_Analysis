"""
Auto-Retrain Pipeline.

Background thread that:
1. Periodically checks model age / degradation signals
2. Retrains models in a separate thread (CPU-bound, ~30-60 min)
3. Runs Walk-Forward validation on the new models
4. Applies ValidationGate to decide deploy vs reject
5. Atomic model swap (champion-challenger) with rollback
6. Sends Telegram notifications at each stage

Designed to work within live_monitor.py's main loop.
"""
import json
import logging
import os
import shutil
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

MODEL_DIR = "models"
BACKUP_DIR = os.path.join(MODEL_DIR, "backup")
RETRAIN_LOCK_FILE = os.path.join(MODEL_DIR, ".retrain_lock")

MODEL_FILES_PATTERN = [
    "xgb_{horizon}_{currency}.pkl",
    "xgb_{horizon}_{currency}_meta.json",
    "lgb_{horizon}_{currency}.pkl",
    "lgb_{horizon}_{currency}_meta.json",
    "catboost_{horizon}_{currency}.pkl",
    "catboost_{horizon}_{currency}_meta.json",
    "stacking_{horizon}_{currency}.pkl",
    "stacking_{horizon}_{currency}_meta.json",
    "multi_stacking_{horizon}_{currency}.pkl",
    "multi_stacking_{horizon}_{currency}_meta.json",
    "transformer_tree_{currency}_{horizon}.joblib",
    "transformer_seq_{currency}_{horizon}.joblib",
]


class AutoRetrainer:
    """
    Manages automatic model retraining with validation and rollback.

    Parameters
    ----------
    retrain_interval_hours : float
        How often to check if retrain is needed (default: 24h).
    max_model_age_hours : float
        Maximum model age before forced retrain (default: 72h).
    wf_folds : int
        Walk-forward folds for validation (default: 5).
    enabled : bool
        Master switch — set False to disable auto-retrain entirely.
    """

    def __init__(
        self,
        retrain_interval_hours: float = 24.0,
        max_model_age_hours: float = 72.0,
        wf_folds: int = 5,
        enabled: bool = True,
    ):
        self.retrain_interval_hours = retrain_interval_hours
        self.max_model_age_hours = max_model_age_hours
        self.wf_folds = wf_folds
        self.enabled = enabled

        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._retraining = False
        self._last_retrain_check = 0.0
        self._last_retrain_result: Optional[dict] = None

    @property
    def is_retraining(self) -> bool:
        return self._retraining

    def start_background(self):
        """Start the auto-retrain check loop in a background thread."""
        if not self.enabled:
            logger.info("[AUTO-RETRAIN] Disabled, skipping background thread")
            return
        if self._thread and self._thread.is_alive():
            logger.warning("[AUTO-RETRAIN] Thread already running")
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._background_loop,
            name="auto-retrain",
            daemon=True,
        )
        self._thread.start()
        logger.info("[AUTO-RETRAIN] Background thread started (interval: %.1fh)", self.retrain_interval_hours)

    def stop(self):
        """Signal the background thread to stop."""
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=10)
        logger.info("[AUTO-RETRAIN] Stopped")

    def should_retrain(self, currency: str, horizon: str = "24h") -> tuple[bool, str]:
        """
        Check if retraining is needed for a currency.

        Returns (needs_retrain, reason).
        """
        safe_currency = currency.replace("/", "_")

        meta_file = os.path.join(MODEL_DIR, f"xgb_{horizon}_{safe_currency}_meta.json")
        if not os.path.exists(meta_file):
            return True, "no model files found"

        try:
            with open(meta_file, "r") as f:
                meta = json.load(f)
            updated_at = meta.get("updated_at", "")
            if updated_at:
                model_dt = datetime.fromisoformat(updated_at.replace("Z", "+00:00"))
                age_hours = (datetime.now(timezone.utc) - model_dt).total_seconds() / 3600
                if age_hours > self.max_model_age_hours:
                    return True, f"model age {age_hours:.0f}h > {self.max_model_age_hours:.0f}h"
        except Exception as e:
            logger.warning("[AUTO-RETRAIN] Error reading meta: %s", e)
            return True, f"meta read error: {e}"

        # Check degradation flag in DB
        try:
            from crypto_analysis.models import ModelHealth
            from django.db import close_old_connections
            close_old_connections()
            stopped = ModelHealth.objects.filter(
                currency=currency, horizon=horizon, stop_trading=True
            ).first()
            if stopped:
                return True, f"degradation alert (score={stopped.degradation_score})"
        except Exception:
            pass

        return False, "model is fresh"

    def retrain_currency(
        self,
        currency: str,
        horizon: str = "24h",
        validate: bool = True,
    ) -> dict:
        """
        Retrain models for a single currency with optional WF validation.

        Steps:
        1. Backup current models
        2. Run train_all_models
        3. If validate: run WF → ValidationGate
        4. If gate passes: keep new models
        5. If gate fails: rollback to backup

        Returns result dict with status, metrics, gate decision.
        """
        safe_currency = currency.replace("/", "_")

        if os.path.exists(RETRAIN_LOCK_FILE):
            return {"status": "skipped", "reason": "retrain already in progress"}

        self._retraining = True
        result = {"currency": currency, "horizon": horizon, "status": "unknown"}

        try:
            Path(RETRAIN_LOCK_FILE).touch()

            _send_retrain_notification(
                f"Retrain started for {currency} ({horizon})",
                level="info",
            )
            logger.info("[AUTO-RETRAIN] Starting retrain for %s (%s)", currency, horizon)

            # Step 1: Backup
            backup_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
            backup_path = self._backup_models(safe_currency, horizon, backup_tag)
            logger.info("[AUTO-RETRAIN] Backup: %s", backup_path)

            # Step 2: Train
            train_start = time.time()
            try:
                train_result = self._run_training(currency, horizon)
            except Exception as e:
                logger.error("[AUTO-RETRAIN] Training failed: %s", e, exc_info=True)
                self._rollback_models(safe_currency, horizon, backup_tag)
                result.update(status="train_failed", reason=str(e))
                _send_retrain_notification(
                    f"Retrain FAILED for {currency}: {e}", level="error"
                )
                return result
            train_elapsed = time.time() - train_start
            logger.info("[AUTO-RETRAIN] Training done in %.0fs", train_elapsed)

            result["train_time_sec"] = round(train_elapsed, 1)
            result["train_result"] = {
                k: v for k, v in train_result.items()
                if k in ("best_model", "best_f1", "best_roc_auc", "status", "holdout_size")
            }

            # Step 3: WF Validation (optional)
            if validate:
                logger.info("[AUTO-RETRAIN] Running Walk-Forward validation...")
                wf_start = time.time()
                try:
                    wf_metrics = self._run_wf_validation(currency, horizon)
                except Exception as e:
                    logger.error("[AUTO-RETRAIN] WF validation failed: %s", e, exc_info=True)
                    wf_metrics = None

                wf_elapsed = time.time() - wf_start
                result["wf_time_sec"] = round(wf_elapsed, 1)

                if wf_metrics and wf_metrics.get("status") == "ok":
                    result["wf_metrics"] = {
                        k: v for k, v in wf_metrics.items()
                        if k in ("f1_weighted", "precision_weighted", "recall_weighted",
                                 "roc_auc_weighted", "cscv_overfit_probability",
                                 "stacking_f1", "LONG_precision", "SHORT_precision")
                    }

                    # Step 4: ValidationGate
                    from crypto_analysis.ml_models.walk_forward import ValidationGate, save_wf_report
                    gate = ValidationGate()
                    gate_result = gate.evaluate(wf_metrics)
                    result["gate"] = gate_result

                    save_wf_report(currency, horizon, wf_metrics)

                    if gate_result["passed"]:
                        logger.info("[AUTO-RETRAIN] Gate PASSED — deploying new models")
                        result["status"] = "deployed"
                        _send_retrain_notification(
                            f"Retrain SUCCESS for {currency}\n"
                            f"F1={wf_metrics.get('f1_weighted', 0):.4f}, "
                            f"CSCV={wf_metrics.get('cscv_overfit_probability', 'N/A')}\n"
                            f"Gate: PASSED — models deployed",
                            level="success",
                        )
                    else:
                        logger.warning(
                            "[AUTO-RETRAIN] Gate REJECTED — rolling back: %s",
                            gate_result["reasons"],
                        )
                        self._rollback_models(safe_currency, horizon, backup_tag)
                        result["status"] = "rejected"
                        _send_retrain_notification(
                            f"Retrain REJECTED for {currency}\n"
                            f"Reasons: {'; '.join(gate_result['reasons'])}\n"
                            f"Models rolled back to previous version",
                            level="warning",
                        )
                else:
                    logger.warning("[AUTO-RETRAIN] WF validation failed/incomplete, keeping new models")
                    result["status"] = "deployed_no_validation"
                    _send_retrain_notification(
                        f"Retrain for {currency}: models deployed (WF validation skipped/failed)",
                        level="warning",
                    )
            else:
                result["status"] = "deployed_no_validation"

        finally:
            self._retraining = False
            try:
                os.remove(RETRAIN_LOCK_FILE)
            except OSError:
                pass

        self._last_retrain_result = result
        return result

    def _run_training(self, currency: str, horizon: str) -> dict:
        """Run the standard training pipeline."""
        from crypto_analysis.ml_models.hyperparams_tuner import load_and_preprocess_data_by_currency
        from crypto_analysis.ml_models.train_models import train_all_models

        all_data = load_and_preprocess_data_by_currency()
        slash_currency = currency.replace("_", "/")
        data = all_data.get(slash_currency) or all_data.get(currency)

        if not data or "unified" not in data or "processed" not in data:
            raise ValueError(f"No data available for {currency}")

        return train_all_models(
            df_unified=data["unified"],
            df_processed=data["processed"],
            currency=slash_currency,
            horizon=horizon,
        )

    def _run_wf_validation(self, currency: str, horizon: str) -> dict:
        """Run walk-forward validation on freshly trained models."""
        import numpy as np
        import pandas as pd
        from crypto_analysis.ml_models.walk_forward import (
            PurgedWalkForwardSplit,
            WalkForwardTrainer,
        )
        from crypto_analysis.trading.strategy_config import MAX_HOLDING_PERIODS

        from crypto_analysis.management.commands.walk_forward_backtest import Command as WFCmd
        wf_cmd = WFCmd()

        purge_bars = MAX_HOLDING_PERIODS.get(horizon, 36)
        X_all, y_all, sample_weights = wf_cmd._prepare_data(currency, horizon, logger)

        splitter = PurgedWalkForwardSplit(
            n_folds=self.wf_folds,
            purge_bars=purge_bars,
            min_train_size=2000,
        )
        trainer = WalkForwardTrainer(
            splitter=splitter,
            currency=currency,
            horizon=horizon,
        )

        return trainer.run(X_all, y_all, sample_weights)

    def _backup_models(self, safe_currency: str, horizon: str, tag: str) -> str:
        """Backup current model files to backup directory."""
        backup_path = os.path.join(BACKUP_DIR, f"{safe_currency}_{horizon}_{tag}")
        os.makedirs(backup_path, exist_ok=True)

        for pattern in MODEL_FILES_PATTERN:
            fname = pattern.format(currency=safe_currency, horizon=horizon)
            src = os.path.join(MODEL_DIR, fname)
            if os.path.exists(src):
                shutil.copy2(src, os.path.join(backup_path, fname))

        return backup_path

    def _rollback_models(self, safe_currency: str, horizon: str, tag: str):
        """Restore model files from backup."""
        backup_path = os.path.join(BACKUP_DIR, f"{safe_currency}_{horizon}_{tag}")
        if not os.path.exists(backup_path):
            logger.error("[ROLLBACK] Backup not found: %s", backup_path)
            return

        restored = 0
        for pattern in MODEL_FILES_PATTERN:
            fname = pattern.format(currency=safe_currency, horizon=horizon)
            src = os.path.join(backup_path, fname)
            dst = os.path.join(MODEL_DIR, fname)
            if os.path.exists(src):
                shutil.copy2(src, dst)
                restored += 1

        logger.info("[ROLLBACK] Restored %d files from %s", restored, backup_path)

    def _background_loop(self):
        """Background thread: periodically check and retrain if needed."""
        import django
        django.setup()
        from django.conf import settings as django_settings

        logger.info("[AUTO-RETRAIN] Background loop started")

        while not self._stop_event.is_set():
            try:
                self._stop_event.wait(timeout=self.retrain_interval_hours * 3600)
                if self._stop_event.is_set():
                    break

                currencies = list(django_settings.SIGNAL_PAIRS_UNDERSCORE)
                for currency in currencies:
                    if self._stop_event.is_set():
                        break

                    needs, reason = self.should_retrain(currency)
                    if needs:
                        logger.info(
                            "[AUTO-RETRAIN] %s needs retrain: %s",
                            currency, reason,
                        )
                        self.retrain_currency(currency)
                    else:
                        logger.debug("[AUTO-RETRAIN] %s is fresh", currency)

            except Exception as e:
                logger.error("[AUTO-RETRAIN] Background loop error: %s", e, exc_info=True)
                self._stop_event.wait(timeout=300)

        logger.info("[AUTO-RETRAIN] Background loop ended")


def _send_retrain_notification(message: str, level: str = "info"):
    """Send retrain status via Telegram."""
    try:
        from crypto_analysis.trading import telegram_notifier as tg

        prefix = {
            "info": "ℹ️",
            "success": "✅",
            "warning": "⚠️",
            "error": "❌",
        }.get(level, "ℹ️")

        tg.send_message(f"{prefix} <b>Auto-Retrain</b>\n\n{message}")
    except Exception as e:
        logger.warning("[AUTO-RETRAIN] TG notification failed: %s", e)
