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

import contextlib
import json
import logging
import os
import shutil
import threading
import time
from datetime import UTC, datetime

from crypto_analysis.ml_models import paths
from crypto_analysis.symbols import to_slash, to_underscore

logger = logging.getLogger(__name__)

MODEL_DIR = paths.MODEL_DIR
BACKUP_DIR = paths.BACKUP_DIR
RETRAIN_LOCK_FILE = os.path.join(MODEL_DIR, ".retrain_lock")

# Лок старше этого возраста считается протухшим (процесс убит/питание пропало
# между touch и finally) и перехватывается с warning.
STALE_LOCK_AFTER_HOURS = 6.0

MODEL_FILES_PATTERN = [
    "xgb_{horizon}_{currency}.pkl",
    "xgb_{horizon}_{currency}_meta.json",
    "lgb_{horizon}_{currency}.pkl",
    "lgb_{horizon}_{currency}_meta.json",
    "catboost_{horizon}_{currency}.pkl",
    "catboost_{horizon}_{currency}_meta.json",
    "stacking_{horizon}_{currency}.pkl",
    "stacking_{horizon}_{currency}_meta.json",
    "transformer_tree_{currency}_{horizon}.joblib",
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

        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._retraining = False
        self._last_retrain_check = 0.0
        self._last_retrain_result: dict | None = None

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
        logger.info(
            "[AUTO-RETRAIN] Background thread started (interval: %.1fh)",
            self.retrain_interval_hours,
        )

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
        # Фоновый цикл берёт пары из SIGNAL_PAIRS_UNDERSCORE ('BTC_USDT'), а в БД
        # ModelHealth/ModelVersion пишется slash-форма ('BTC/USDT') — фильтр по
        # underscore не находил НИЧЕГО: триггер по деградации не срабатывал
        # никогда. Underscore-форма нужна только для имён файлов.
        currency = _slash_currency(currency)
        safe_currency = _safe_currency(currency)

        meta_file = os.path.join(MODEL_DIR, f"xgb_{horizon}_{safe_currency}_meta.json")
        if not os.path.exists(meta_file):
            return True, "no model files found"

        try:
            with open(meta_file) as f:
                meta = json.load(f)
            updated_at = meta.get("updated_at", "")
            if updated_at:
                model_dt = datetime.fromisoformat(updated_at.replace("Z", "+00:00"))
                age_hours = (datetime.now(UTC) - model_dt).total_seconds() / 3600
                if age_hours > self.max_model_age_hours:
                    return True, f"model age {age_hours:.0f}h > {self.max_model_age_hours:.0f}h"
        except Exception as e:
            logger.warning("[AUTO-RETRAIN] Error reading meta: %s", e)
            return True, f"meta read error: {e}"

        # Check degradation flag in DB
        try:
            from django.db import close_old_connections

            from crypto_analysis.models import ModelHealth

            close_old_connections()
            stopped = ModelHealth.objects.filter(
                currency=currency, horizon=horizon, stop_trading=True
            ).first()
            if stopped:
                return True, f"degradation alert (score={stopped.degradation_score})"
        except Exception as e:
            logger.warning("[AUTO-RETRAIN] ModelHealth недоступен для %s: %s", currency, e)

        return False, "model is fresh"

    def retrain_currency(
        self,
        currency: str,
        horizon: str = "24h",
        validate: bool = True,
        trigger: str = "age",
    ) -> dict:
        """
        Retrain models for a single currency with optional WF validation.

        Steps:
        1. Backup current models
        2. Run train_all_models
        3. If validate: run WF → ValidationGate
        4. If gate passes: keep new models + create ModelVersion (champion)
        5. If gate fails: rollback to backup + mark RetrainEvent rejected

        Все ключевые шаги пишутся в RetrainEvent (Фаза 1.1) для полной
        прослеживаемости решений auto-retrain во времени.

        Returns result dict with status, metrics, gate decision.
        """
        currency = _slash_currency(currency)
        safe_currency = _safe_currency(currency)

        if not _acquire_lock():
            return {"status": "skipped", "reason": "retrain already in progress"}

        self._retraining = True
        result = {"currency": currency, "horizon": horizon, "status": "unknown"}

        event_started_at = datetime.now(UTC)
        prev_version = _get_current_champion(currency, horizon)
        data_quality_score = _safe_quality_score()

        try:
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
                _persist_retrain_event(
                    currency=currency,
                    horizon=horizon,
                    trigger=trigger,
                    action="failed",
                    started_at=event_started_at,
                    previous_version=prev_version,
                    new_version=None,
                    wf_result=None,
                    backup_tag=backup_tag,
                    backup_path=backup_path,
                    reasons=[],
                    error_message=str(e),
                    data_quality_score=data_quality_score,
                )
                _send_retrain_notification(f"Retrain FAILED for {currency}: {e}", level="error")
                return result
            train_elapsed = time.time() - train_start
            logger.info("[AUTO-RETRAIN] Training done in %.0fs", train_elapsed)

            result["train_time_sec"] = round(train_elapsed, 1)
            result["train_result"] = {
                k: v
                for k, v in train_result.items()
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
                        k: v
                        for k, v in wf_metrics.items()
                        if k
                        in (
                            "f1_weighted",
                            "precision_weighted",
                            "recall_weighted",
                            "roc_auc_weighted",
                            "profit_factor",
                            "sharpe",
                            "deflated_sharpe",
                            "stacking_f1",
                            "LONG_precision",
                            "SHORT_precision",
                        )
                    }

                    # Step 4: ValidationGate
                    from crypto_analysis.ml_models.walk_forward import (
                        ValidationGate,
                        save_wf_report,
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
                    gate_result = gate.evaluate(wf_metrics)
                    result["gate"] = gate_result

                    new_version = _create_candidate_model_version(
                        currency=currency,
                        horizon=horizon,
                        wf_metrics=wf_metrics,
                        train_result=train_result,
                        parent_version=prev_version,
                    )
                    save_wf_report(
                        currency,
                        horizon,
                        wf_metrics,
                        gate_result=gate_result,
                        model_type="stacking",
                        model_version_obj=new_version,
                    )
                    wf_result_obj = _fetch_last_wf_result(currency, horizon)

                    if gate_result["passed"]:
                        logger.info("[AUTO-RETRAIN] Gate PASSED — deploying new models")
                        result["status"] = "deployed"
                        _promote_model_version(new_version, prev_version)
                        _persist_retrain_event(
                            currency=currency,
                            horizon=horizon,
                            trigger=trigger,
                            action="promoted",
                            started_at=event_started_at,
                            previous_version=prev_version,
                            new_version=new_version,
                            wf_result=wf_result_obj,
                            backup_tag=backup_tag,
                            backup_path=backup_path,
                            reasons=[],
                            error_message="",
                            data_quality_score=data_quality_score,
                        )
                        _send_retrain_notification(
                            f"Retrain SUCCESS for {currency}\n"
                            f"F1={wf_metrics.get('f1_weighted', 0):.4f}, "
                            f"PF={wf_metrics.get('profit_factor', 'N/A')}\n"
                            f"Gate: PASSED — models deployed",
                            level="success",
                        )
                    else:
                        logger.warning(
                            "[AUTO-RETRAIN] Gate REJECTED — rolling back: %s",
                            gate_result["reasons"],
                        )
                        self._rollback_models(safe_currency, horizon, backup_tag)
                        _mark_version_rejected(new_version, gate_result["reasons"])
                        result["status"] = "rejected"
                        _persist_retrain_event(
                            currency=currency,
                            horizon=horizon,
                            trigger=trigger,
                            action="rejected",
                            started_at=event_started_at,
                            previous_version=prev_version,
                            new_version=new_version,
                            wf_result=wf_result_obj,
                            backup_tag=backup_tag,
                            backup_path=backup_path,
                            reasons=gate_result["reasons"],
                            error_message="",
                            data_quality_score=data_quality_score,
                        )
                        _send_retrain_notification(
                            f"Retrain REJECTED for {currency}\n"
                            f"Reasons: {'; '.join(gate_result['reasons'])}\n"
                            f"Models rolled back to previous version",
                            level="warning",
                        )
                else:
                    # Гейт валидации ОБЯЗАН быть fail-closed: раньше любая
                    # транзиентная ошибка WF (мало данных на фолд, падение
                    # импорта, OOM) приводила к автодеплою непроверенной модели
                    # в систему, торгующую реальными деньгами, причём в БД это
                    # записывалось как успешный промоут.
                    reason = (wf_metrics or {}).get("reason", "wf_validation_failed")
                    logger.error(
                        "[AUTO-RETRAIN] WF validation failed/incomplete (%s) — откатываем модели",
                        reason,
                    )
                    self._rollback_models(safe_currency, horizon, backup_tag)
                    result["status"] = "rollback_no_validation"
                    result["reason"] = reason
                    _persist_retrain_event(
                        currency=currency,
                        horizon=horizon,
                        trigger=trigger,
                        action="failed",
                        started_at=event_started_at,
                        previous_version=prev_version,
                        new_version=None,
                        wf_result=None,
                        backup_tag=backup_tag,
                        backup_path=backup_path,
                        reasons=["wf_validation_skipped_or_failed", str(reason)],
                        error_message="",
                        data_quality_score=data_quality_score,
                    )
                    _send_retrain_notification(
                        f"Retrain for {currency}: WF validation failed ({reason}) — "
                        f"модели откатаны на предыдущую версию",
                        level="error",
                    )
            else:
                result["status"] = "deployed_no_validation"
                _persist_retrain_event(
                    currency=currency,
                    horizon=horizon,
                    trigger=trigger,
                    action="promoted",
                    started_at=event_started_at,
                    previous_version=prev_version,
                    new_version=None,
                    wf_result=None,
                    backup_tag=backup_tag,
                    backup_path=backup_path,
                    reasons=["validate=False"],
                    error_message="",
                    data_quality_score=data_quality_score,
                )

        finally:
            self._retraining = False
            _release_lock()

        self._last_retrain_result = result
        return result

    def _run_training(self, currency: str, horizon: str) -> dict:
        """Run the standard training pipeline."""
        from crypto_analysis.ml_models.hyperparams_tuner import load_and_preprocess_data_by_currency
        from crypto_analysis.ml_models.train_models import train_all_models

        all_data = load_and_preprocess_data_by_currency()
        slash_currency = _slash_currency(currency)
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
        from crypto_analysis.ml_models.barrier_sim import max_holding_for
        from crypto_analysis.ml_models.train_models import prepare_wf_matrix
        from crypto_analysis.ml_models.walk_forward import (
            PurgedWalkForwardSplit,
            WalkForwardTrainer,
        )

        purge_bars = max_holding_for(horizon)
        X_all, y_all, sample_weights = prepare_wf_matrix(currency, horizon)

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
                            currency,
                            reason,
                        )
                        self.retrain_currency(currency)
                    else:
                        logger.debug("[AUTO-RETRAIN] %s is fresh", currency)

            except Exception as e:
                logger.error("[AUTO-RETRAIN] Background loop error: %s", e, exc_info=True)
                self._stop_event.wait(timeout=300)

        logger.info("[AUTO-RETRAIN] Background loop ended")


def _slash_currency(currency: str) -> str:
    """'BTC_USDT' → 'BTC/USDT'. Формат, в котором пара хранится в БД.

    Алиас :func:`crypto_analysis.symbols.to_slash`; имя оставлено как
    точка вызова внутри модуля.
    """
    return to_slash(currency)


def _safe_currency(currency: str) -> str:
    """'BTC/USDT' → 'BTC_USDT'. Формат для имён файлов моделей.

    Алиас :func:`crypto_analysis.symbols.to_underscore`; имя оставлено
    как точка вызова внутри модуля.
    """
    return to_underscore(currency)


def _acquire_lock() -> bool:
    """Атомарно взять лок ретрейна. False — ретрейн уже идёт.

    Раньше здесь были ``if os.path.exists(...)`` и ``Path(...).touch()`` через
    одиннадцать строк: между проверкой и созданием помещалась гонка, а сам файл
    не содержал ни PID, ни времени, поэтому упавший процесс оставлял вечный лок,
    после которого авторетрейн молча переставал работать.
    """
    os.makedirs(os.path.dirname(RETRAIN_LOCK_FILE) or ".", exist_ok=True)
    payload = json.dumps({"pid": os.getpid(), "acquired_at": datetime.now(UTC).isoformat()})
    try:
        fd = os.open(RETRAIN_LOCK_FILE, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        if not _lock_is_stale():
            return False
        logger.warning("[AUTO-RETRAIN] Протухший лок %s — перехватываем", RETRAIN_LOCK_FILE)
        _release_lock()
        try:
            fd = os.open(RETRAIN_LOCK_FILE, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except OSError as e:
            logger.warning("[AUTO-RETRAIN] Не удалось перехватить лок: %s", e)
            return False
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(payload)
    return True


def _lock_is_stale() -> bool:
    """Лок старше STALE_LOCK_AFTER_HOURS (или нечитаем) считается брошенным."""
    try:
        age_hours = (time.time() - os.path.getmtime(RETRAIN_LOCK_FILE)) / 3600
    except OSError:
        return True
    return age_hours >= STALE_LOCK_AFTER_HOURS


def _release_lock() -> None:
    """Снять лок ретрейна (отсутствие файла — не ошибка)."""
    with contextlib.suppress(OSError):
        os.remove(RETRAIN_LOCK_FILE)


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


# ════════════════════════════════════════════════════════════════
# Фаза 1.1: ModelVersion + RetrainEvent integration helpers
# ════════════════════════════════════════════════════════════════


def _safe_quality_score() -> float | None:
    """compute_quality_score() с graceful fallback."""
    try:
        from crypto_analysis.preprocess.data_quality import compute_quality_score

        return compute_quality_score(lookback_days=7)
    except Exception as e:
        logger.debug("[AUTO-RETRAIN] quality score unavailable: %s", e)
        return None


def _get_current_champion(currency: str, horizon: str):
    """Вернуть текущий champion ModelVersion (stacking) или None."""
    try:
        from django.db import close_old_connections

        from crypto_analysis.models import ModelVersion

        close_old_connections()
        return (
            ModelVersion.objects.filter(
                currency=currency, horizon=horizon, model_type="stacking", status="champion"
            )
            .order_by("-promoted_at", "-trained_at")
            .first()
        )
    except Exception as e:
        logger.debug("[AUTO-RETRAIN] champion lookup failed: %s", e)
        return None


def _create_candidate_model_version(
    currency: str,
    horizon: str,
    wf_metrics: dict,
    train_result: dict,
    parent_version,
):
    """Создать ModelVersion в статусе 'candidate' сразу после успешного WF."""
    try:
        from django.db import close_old_connections

        from crypto_analysis.ml_models.walk_forward import compute_model_version
        from crypto_analysis.models import ModelVersion

        close_old_connections()

        safe_currency = _safe_currency(currency)
        version_hash = compute_model_version(currency, horizon)
        meta_path = os.path.join(MODEL_DIR, f"stacking_{horizon}_{safe_currency}_meta.json")
        artifacts_path = os.path.join(MODEL_DIR, f"stacking_{horizon}_{safe_currency}.pkl")

        feature_columns = []
        hyperparams: dict = {}
        train_start = None
        train_end = None
        train_rows = None
        if os.path.exists(meta_path):
            try:
                with open(meta_path, encoding="utf-8") as f:
                    meta = json.load(f)
                feature_columns = meta.get("feature_columns", []) or []
                hyperparams = meta.get("hyperparams", {}) or {}
                if meta.get("train_start"):
                    train_start = datetime.fromisoformat(meta["train_start"].replace("Z", "+00:00"))
                if meta.get("train_end"):
                    train_end = datetime.fromisoformat(meta["train_end"].replace("Z", "+00:00"))
                train_rows = meta.get("train_rows")
            except Exception as e:
                logger.debug("[AUTO-RETRAIN] meta parse warning: %s", e)

        version, created = ModelVersion.objects.get_or_create(
            currency=currency,
            horizon=horizon,
            model_type="stacking",
            version_hash=version_hash,
            defaults={
                "status": "candidate",
                "trained_at": datetime.now(UTC),
                "artifacts_path": artifacts_path,
                "meta_json_path": meta_path,
                "train_rows": train_rows,
                "train_start_date": train_start,
                "train_end_date": train_end,
                "f1_weighted": wf_metrics.get("f1_weighted"),
                "long_precision": wf_metrics.get("LONG_precision"),
                "short_precision": wf_metrics.get("SHORT_precision"),
                "cscv_overfit_prob": wf_metrics.get("cscv_overfit_probability"),
                "hyperparams": hyperparams,
                "feature_columns": feature_columns,
                "parent_version": parent_version,
            },
        )
        if created:
            logger.info(
                "[AUTO-RETRAIN] ModelVersion created: %s %s stacking %s",
                currency,
                horizon,
                version_hash[:8],
            )
        return version
    except Exception as e:
        logger.warning("[AUTO-RETRAIN] ModelVersion create failed: %s", e)
        return None


def _promote_model_version(new_version, prev_version):
    """Атомарный switch: prev → archived, new → champion."""
    if new_version is None:
        return
    try:
        from django.db import close_old_connections, transaction

        close_old_connections()
        now = datetime.now(UTC)
        with transaction.atomic():
            if prev_version is not None:
                prev_version.status = "archived"
                prev_version.archived_at = now
                prev_version.save(update_fields=["status", "archived_at"])
            new_version.status = "champion"
            new_version.promoted_at = now
            new_version.save(update_fields=["status", "promoted_at"])
        logger.info(
            "[AUTO-RETRAIN] Promoted %s %s %s → champion",
            new_version.currency,
            new_version.horizon,
            new_version.version_hash[:8],
        )
    except Exception as e:
        logger.warning("[AUTO-RETRAIN] promote failed: %s", e)


def _mark_version_rejected(new_version, reasons: list):
    """Пометить не прошедшую gate версию."""
    if new_version is None:
        return
    try:
        from django.db import close_old_connections

        close_old_connections()
        new_version.status = "rejected"
        new_version.notes = "; ".join(reasons) if reasons else "gate failed"
        new_version.save(update_fields=["status", "notes"])
    except Exception as e:
        logger.warning("[AUTO-RETRAIN] mark_rejected failed: %s", e)


def _fetch_last_wf_result(currency: str, horizon: str):
    """Взять последний WalkForwardResult (создан в save_wf_report)."""
    try:
        from django.db import close_old_connections

        from crypto_analysis.models import WalkForwardResult

        close_old_connections()
        return (
            WalkForwardResult.objects.filter(currency=currency, horizon=horizon)
            .order_by("-timestamp")
            .first()
        )
    except Exception as e:
        logger.debug("[AUTO-RETRAIN] WalkForwardResult lookup failed: %s", e)
        return None


def _persist_retrain_event(
    currency: str,
    horizon: str,
    trigger: str,
    action: str,
    started_at,
    previous_version,
    new_version,
    wf_result,
    backup_tag: str,
    backup_path: str,
    reasons: list,
    error_message: str,
    data_quality_score: float | None,
):
    """Создать запись RetrainEvent (один цикл auto-retrain → одна запись)."""
    try:
        from django.db import close_old_connections

        from crypto_analysis.models import RetrainEvent

        close_old_connections()
        finished = datetime.now(UTC)
        duration = (finished - started_at).total_seconds() if started_at else None
        RetrainEvent.objects.create(
            currency=currency,
            horizon=horizon,
            trigger=trigger,
            action=action,
            started_at=started_at,
            finished_at=finished,
            duration_sec=duration,
            previous_version=previous_version,
            new_version=new_version,
            wf_result=wf_result,
            backup_tag=backup_tag,
            backup_path=backup_path,
            reasons=list(reasons or []),
            error_message=error_message or "",
            data_quality_score=data_quality_score,
        )
        logger.debug("[AUTO-RETRAIN] RetrainEvent persisted: %s/%s → %s", currency, horizon, action)
    except Exception as e:
        logger.warning("[AUTO-RETRAIN] RetrainEvent persist failed: %s", e)
