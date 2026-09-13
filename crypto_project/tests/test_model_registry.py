"""
Model Registry + RetrainEvent state machine.

Покрываем:

* `ModelVersion` unique constraint на
  ``(currency, horizon, model_type, version_hash)``.
* State transitions:
    candidate → champion → archived — через `_promote_model_version`.
    candidate → rejected              — через `_mark_version_rejected`.
* `_get_current_champion` — возвращает последнего champion или None.
* `_persist_retrain_event` — запись действия promoted / rejected / failed
  с корректными ссылками, reasons, duration.
* `save_wf_report` → `_persist_wf_result_to_db` — создаёт
  `WalkForwardResult` c правильным `gate_passed` / `recommendation` /
  `gate_reasons` и связью с ModelVersion.
* `retrain_currency` через AutoRetrainer с замоканными train+WF —
  проверяем, что gate-прошла → promoted, не прошла → rejected +
  rollback, training exception → failed + event persisted.

Не покрываем:
* `_background_loop` (threading) и Telegram — IO-побочки.
* Реальный `_run_training` / `_run_wf_validation` — они дёргают ML.
"""

from __future__ import annotations

import json
import os
import time
from datetime import UTC, datetime, timedelta
from unittest import mock

import pytest
from django.db import IntegrityError

from crypto_analysis.ml_models import auto_retrain
from crypto_analysis.ml_models.auto_retrain import (
    _get_current_champion,
    _mark_version_rejected,
    _persist_retrain_event,
    _promote_model_version,
)
from crypto_analysis.ml_models.walk_forward import save_wf_report
from crypto_analysis.models import ModelVersion, RetrainEvent, WalkForwardResult

UTC = UTC


# ────────────────────────────────────────────────────────────────
# Фикстуры
# ────────────────────────────────────────────────────────────────


def _make_model_version(
    *,
    currency: str = "BTC/USDT",
    horizon: str = "24h",
    model_type: str = "stacking",
    version_hash: str = "0" * 12,
    status: str = "candidate",
    trained_at: datetime | None = None,
    **extra,
):
    base = {
        "currency": currency,
        "horizon": horizon,
        "model_type": model_type,
        "version_hash": version_hash,
        "status": status,
        "trained_at": trained_at or datetime.now(UTC),
        "artifacts_path": "models/fake.pkl",
        "meta_json_path": "models/fake_meta.json",
    }
    base.update(extra)
    return ModelVersion.objects.create(**base)


# ════════════════════════════════════════════════════════════════
# Unique constraint
# ════════════════════════════════════════════════════════════════


@pytest.mark.django_db
class TestModelVersionUniqueConstraint:
    def test_same_hash_different_currency_ok(self):
        _make_model_version(currency="BTC/USDT", version_hash="abc")
        _make_model_version(currency="ETH/USDT", version_hash="abc")
        # Не «не упало», а именно две записи: если constraint однажды
        # превратится в get_or_create, тест обязан это заметить.
        assert ModelVersion.objects.count() == 2

    def test_same_hash_different_horizon_ok(self):
        _make_model_version(horizon="12h", version_hash="abc")
        _make_model_version(horizon="24h", version_hash="abc")
        assert ModelVersion.objects.count() == 2

    def test_same_tuple_raises_integrity_error(self):
        _make_model_version(
            currency="BTC/USDT",
            horizon="24h",
            model_type="stacking",
            version_hash="dup",
        )
        with pytest.raises(IntegrityError):
            _make_model_version(
                currency="BTC/USDT",
                horizon="24h",
                model_type="stacking",
                version_hash="dup",
            )


# ════════════════════════════════════════════════════════════════
# State machine: candidate → champion / archived / rejected
# ════════════════════════════════════════════════════════════════


@pytest.mark.django_db
class TestPromoteAndArchive:
    def test_promote_without_previous_sets_champion(self):
        new = _make_model_version(version_hash="new1", status="candidate")
        _promote_model_version(new, prev_version=None)

        new.refresh_from_db()
        assert new.status == "champion"
        assert new.promoted_at is not None

    def test_promote_archives_previous_champion(self):
        prev = _make_model_version(version_hash="prev1", status="champion")
        prev.promoted_at = datetime.now(UTC) - timedelta(days=1)
        prev.save(update_fields=["promoted_at"])

        new = _make_model_version(version_hash="new2", status="candidate")
        _promote_model_version(new, prev_version=prev)

        prev.refresh_from_db()
        new.refresh_from_db()
        assert prev.status == "archived"
        assert prev.archived_at is not None
        assert new.status == "champion"

    def test_mark_rejected_sets_status_and_notes(self):
        v = _make_model_version(version_hash="rej1", status="candidate")
        _mark_version_rejected(v, reasons=["F1 too low", "CSCV high"])

        v.refresh_from_db()
        assert v.status == "rejected"
        assert "F1 too low" in v.notes
        assert "CSCV high" in v.notes

    def test_mark_rejected_with_none_is_noop(self):
        """None вместо версии — тихий no-op: ни исключения, ни записи в БД."""
        before = ModelVersion.objects.count()
        assert _mark_version_rejected(None, reasons=["x"]) is None
        assert ModelVersion.objects.count() == before

    def test_promote_is_atomic_on_failure(self):
        """Если prev.save() упадёт — new не должен стать champion."""

        prev = _make_model_version(version_hash="atomic_prev", status="champion")
        new = _make_model_version(version_hash="atomic_new", status="candidate")

        with mock.patch.object(
            type(prev),
            "save",
            side_effect=RuntimeError("disk full"),
        ):
            _promote_model_version(new, prev_version=prev)

        new.refresh_from_db()
        prev.refresh_from_db()
        assert new.status == "candidate"
        assert prev.status == "champion"


@pytest.mark.django_db
class TestGetCurrentChampion:
    def test_no_champion_returns_none(self):
        assert _get_current_champion("BTC/USDT", "24h") is None

    def test_returns_latest_champion(self):
        old = _make_model_version(
            version_hash="old",
            status="champion",
            promoted_at=datetime.now(UTC) - timedelta(days=2),
        )
        new = _make_model_version(
            version_hash="new",
            status="champion",
            promoted_at=datetime.now(UTC),
        )
        assert _get_current_champion("BTC/USDT", "24h").pk == new.pk
        assert old.pk != new.pk

    def test_ignores_archived_and_candidate(self):
        _make_model_version(version_hash="a1", status="archived")
        _make_model_version(version_hash="c1", status="candidate")
        assert _get_current_champion("BTC/USDT", "24h") is None

    def test_filters_by_currency_and_horizon(self):
        _make_model_version(
            currency="BTC/USDT",
            horizon="24h",
            version_hash="btc",
            status="champion",
            promoted_at=datetime.now(UTC),
        )
        _make_model_version(
            currency="ETH/USDT",
            horizon="24h",
            version_hash="eth",
            status="champion",
            promoted_at=datetime.now(UTC),
        )
        assert _get_current_champion("BTC/USDT", "24h").currency == "BTC/USDT"
        assert _get_current_champion("DOGE/USDT", "24h") is None


# ════════════════════════════════════════════════════════════════
# RetrainEvent persistence
# ════════════════════════════════════════════════════════════════


@pytest.mark.django_db
class TestPersistRetrainEvent:
    def test_promoted_event_saved(self):
        started = datetime.now(UTC) - timedelta(minutes=10)
        new = _make_model_version(version_hash="p1", status="champion")

        _persist_retrain_event(
            currency="BTC/USDT",
            horizon="24h",
            trigger="age",
            action="promoted",
            started_at=started,
            previous_version=None,
            new_version=new,
            wf_result=None,
            backup_tag="20260418_120000",
            backup_path="/tmp/backup",
            reasons=[],
            error_message="",
            data_quality_score=0.95,
        )

        ev = RetrainEvent.objects.get(currency="BTC/USDT", horizon="24h")
        assert ev.action == "promoted"
        assert ev.trigger == "age"
        assert ev.new_version_id == new.pk
        assert ev.duration_sec is not None and ev.duration_sec >= 0
        assert ev.data_quality_score == pytest.approx(0.95)

    def test_rejected_event_with_reasons(self):
        _persist_retrain_event(
            currency="BTC/USDT",
            horizon="24h",
            trigger="scheduled",
            action="rejected",
            started_at=datetime.now(UTC),
            previous_version=None,
            new_version=None,
            wf_result=None,
            backup_tag="",
            backup_path="",
            reasons=["F1 low", "CSCV high"],
            error_message="",
            data_quality_score=None,
        )
        ev = RetrainEvent.objects.get()
        assert ev.action == "rejected"
        assert "F1 low" in ev.reasons
        assert "CSCV high" in ev.reasons

    def test_failed_event_carries_error_message(self):
        _persist_retrain_event(
            currency="ETH/USDT",
            horizon="12h",
            trigger="manual",
            action="failed",
            started_at=datetime.now(UTC),
            previous_version=None,
            new_version=None,
            wf_result=None,
            backup_tag="",
            backup_path="",
            reasons=[],
            error_message="XGBoost OOM",
            data_quality_score=None,
        )
        ev = RetrainEvent.objects.get()
        assert ev.action == "failed"
        assert ev.error_message == "XGBoost OOM"


# ════════════════════════════════════════════════════════════════
# save_wf_report → WalkForwardResult
# ════════════════════════════════════════════════════════════════


@pytest.mark.django_db
class TestSaveWfReportPersistence:
    def test_creates_walkforwardresult_row(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)

        mv = _make_model_version(version_hash="wf_link", status="candidate")
        metrics = {
            "f1_weighted": 0.62,
            "LONG_precision": 0.56,
            "SHORT_precision": 0.52,
            "LONG_count": 120,
            "SHORT_count": 110,
            "cscv_overfit_probability": 0.30,
            "n_folds": 5,
            "train_size": 8000,
            "oof_size": 2000,
        }
        gate = {
            "passed": True,
            "reasons": [],
            "recommendation": "deploy",
        }

        save_wf_report(
            "BTC/USDT",
            "24h",
            metrics,
            gate_result=gate,
            model_type="stacking",
            model_version_obj=mv,
        )

        row = WalkForwardResult.objects.get(currency="BTC/USDT", horizon="24h")
        assert row.gate_passed is True
        assert row.recommendation == "deploy"
        assert row.f1_weighted == pytest.approx(0.62)
        assert row.model_version_id == mv.pk
        assert row.n_folds == 5
        assert row.test_size == 2000

    def test_rejected_gate_stores_reasons(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)

        metrics = {"f1_weighted": 0.10, "LONG_count": 0, "SHORT_count": 0}
        gate = {
            "passed": False,
            "reasons": ["F1 0.1000 < 0.35", "LONG count 0 < 10"],
            "recommendation": "reject",
        }
        save_wf_report("ETH/USDT", "12h", metrics, gate_result=gate)

        row = WalkForwardResult.objects.get(currency="ETH/USDT", horizon="12h")
        assert row.gate_passed is False
        assert row.recommendation == "reject"
        assert "F1 0.1000 < 0.35" in row.gate_reasons


# ════════════════════════════════════════════════════════════════
# AutoRetrainer.retrain_currency — smoke с замоканным train+WF
# ════════════════════════════════════════════════════════════════


@pytest.mark.django_db
class TestAutoRetrainerRetrainCurrency:
    """
    Полный цикл retrain_currency с моками дорогих шагов.
    Проверяем, что:
      * gate-passed   → status='deployed',  promoted champion, RetrainEvent(promoted)
      * gate-failed   → status='rejected',  rollback вызван,   RetrainEvent(rejected)
      * train failure → status='train_failed', rollback вызван, RetrainEvent(failed)
    """

    @pytest.fixture
    def retrainer(self, tmp_path, monkeypatch):
        models_dir = tmp_path / "models"
        backup_dir = models_dir / "backup"
        models_dir.mkdir()
        backup_dir.mkdir()

        monkeypatch.setattr(auto_retrain, "MODEL_DIR", str(models_dir))
        monkeypatch.setattr(auto_retrain, "BACKUP_DIR", str(backup_dir))
        monkeypatch.setattr(
            auto_retrain,
            "RETRAIN_LOCK_FILE",
            str(models_dir / ".retrain_lock"),
        )

        monkeypatch.setattr(
            auto_retrain,
            "_send_retrain_notification",
            lambda *a, **kw: None,
        )

        r = auto_retrain.AutoRetrainer(enabled=False)
        yield r

    def test_gate_passed_promotes_and_records_event(self, retrainer, monkeypatch):
        monkeypatch.setattr(
            retrainer,
            "_run_training",
            lambda *a, **kw: {
                "best_model": "stacking",
                "best_f1": 0.65,
                "status": "ok",
            },
        )
        monkeypatch.setattr(
            retrainer,
            "_run_wf_validation",
            lambda *a, **kw: {
                "status": "ok",
                "f1_weighted": 0.62,
                "LONG_precision": 0.56,
                "SHORT_precision": 0.52,
                "LONG_count": 120,
                "SHORT_count": 110,
                "cscv_overfit_probability": 0.30,
            },
        )
        monkeypatch.setattr(
            "crypto_analysis.ml_models.walk_forward.compute_model_version",
            lambda c, h: "gatepass1234",
        )

        res = retrainer.retrain_currency("BTC/USDT", horizon="24h", trigger="manual")

        assert res["status"] == "deployed"
        assert res["gate"]["passed"] is True

        champion = ModelVersion.objects.filter(
            currency="BTC/USDT",
            horizon="24h",
            status="champion",
        ).first()
        assert champion is not None
        assert champion.version_hash == "gatepass1234"

        ev = RetrainEvent.objects.filter(
            currency="BTC/USDT",
            horizon="24h",
        ).first()
        assert ev is not None
        assert ev.action == "promoted"
        assert ev.new_version_id == champion.pk

    def test_gate_failed_rejects_and_rolls_back(self, retrainer, monkeypatch):
        monkeypatch.setattr(
            retrainer,
            "_run_training",
            lambda *a, **kw: {"best_model": "stacking", "best_f1": 0.15},
        )
        monkeypatch.setattr(
            retrainer,
            "_run_wf_validation",
            lambda *a, **kw: {
                "status": "ok",
                "f1_weighted": 0.10,
                "LONG_precision": 0.10,
                "SHORT_precision": 0.10,
                "LONG_count": 1,
                "SHORT_count": 1,
                "cscv_overfit_probability": 0.80,
            },
        )
        monkeypatch.setattr(
            "crypto_analysis.ml_models.walk_forward.compute_model_version",
            lambda c, h: "failhash5678",
        )

        rollback_calls = []
        original_rollback = retrainer._rollback_models
        monkeypatch.setattr(
            retrainer,
            "_rollback_models",
            lambda *a, **kw: rollback_calls.append(a) or original_rollback(*a, **kw),
        )

        res = retrainer.retrain_currency("BTC/USDT", horizon="24h", trigger="manual")

        assert res["status"] == "rejected"
        assert res["gate"]["passed"] is False
        assert len(rollback_calls) == 1

        rejected = ModelVersion.objects.filter(
            currency="BTC/USDT",
            horizon="24h",
            status="rejected",
        ).first()
        assert rejected is not None

        ev = RetrainEvent.objects.filter(currency="BTC/USDT").first()
        assert ev.action == "rejected"
        assert ev.reasons

    def test_training_exception_records_failed_event(self, retrainer, monkeypatch):
        def boom(*args, **kw):
            raise RuntimeError("XGBoost OOM")

        monkeypatch.setattr(retrainer, "_run_training", boom)

        rollback_calls = []
        original_rollback = retrainer._rollback_models
        monkeypatch.setattr(
            retrainer,
            "_rollback_models",
            lambda *a, **kw: rollback_calls.append(a) or original_rollback(*a, **kw),
        )

        res = retrainer.retrain_currency("BTC/USDT", horizon="24h", trigger="manual")

        assert res["status"] == "train_failed"
        assert "XGBoost OOM" in res["reason"]
        assert len(rollback_calls) == 1

        assert ModelVersion.objects.count() == 0

        ev = RetrainEvent.objects.get(currency="BTC/USDT")
        assert ev.action == "failed"
        assert "XGBoost OOM" in ev.error_message

    def test_locked_retrain_is_skipped(self, retrainer, monkeypatch):
        from pathlib import Path

        Path(auto_retrain.RETRAIN_LOCK_FILE).touch()

        res = retrainer.retrain_currency("BTC/USDT", horizon="24h", trigger="manual")
        assert res["status"] == "skipped"
        assert "in progress" in res["reason"]

        os.remove(auto_retrain.RETRAIN_LOCK_FILE)

    def test_wf_failed_rolls_back_instead_of_promoting(self, retrainer, monkeypatch):
        """Гейт валидации обязан быть fail-closed.

        Раньше любая транзиентная ошибка WF (мало данных на фолд, падение
        импорта, OOM) приводила к автодеплою НЕПРОВЕРЕННОЙ модели в систему,
        торгующую реальными деньгами, и записывалась в БД как успешный
        промоут — то есть в истории ретрейнов это выглядело нормой.
        """
        monkeypatch.setattr(
            retrainer,
            "_run_training",
            lambda *a, **kw: {"best_model": "stacking", "best_f1": 0.65, "status": "ok"},
        )
        monkeypatch.setattr(
            retrainer,
            "_run_wf_validation",
            lambda *a, **kw: {"status": "failed", "reason": "not enough data"},
        )

        rollback_calls = []
        original_rollback = retrainer._rollback_models
        monkeypatch.setattr(
            retrainer,
            "_rollback_models",
            lambda *a, **kw: rollback_calls.append(a) or original_rollback(*a, **kw),
        )

        res = retrainer.retrain_currency("BTC/USDT", horizon="24h", trigger="manual")

        assert res["status"] == "rollback_no_validation"
        assert res["reason"] == "not enough data"
        assert len(rollback_calls) == 1

        assert not ModelVersion.objects.filter(status="champion").exists()

        ev = RetrainEvent.objects.get(currency="BTC/USDT")
        assert ev.action == "failed"
        assert any("wf_validation" in r for r in ev.reasons)

    def test_wf_exception_also_rolls_back(self, retrainer, monkeypatch):
        """Не только status='failed', но и исключение внутри WF."""
        monkeypatch.setattr(
            retrainer,
            "_run_training",
            lambda *a, **kw: {"best_model": "stacking", "best_f1": 0.65, "status": "ok"},
        )

        def boom(*a, **kw):
            raise RuntimeError("WF import exploded")

        monkeypatch.setattr(retrainer, "_run_wf_validation", boom)

        rollback_calls = []
        original_rollback = retrainer._rollback_models
        monkeypatch.setattr(
            retrainer,
            "_rollback_models",
            lambda *a, **kw: rollback_calls.append(a) or original_rollback(*a, **kw),
        )

        res = retrainer.retrain_currency("BTC/USDT", horizon="24h", trigger="manual")

        assert res["status"] != "deployed"
        assert not ModelVersion.objects.filter(status="champion").exists()
        assert len(rollback_calls) == 1

        ev = RetrainEvent.objects.get(currency="BTC/USDT")
        assert ev.action == "failed"


# ════════════════════════════════════════════════════════════════
# Лок ретрейна
# ════════════════════════════════════════════════════════════════


class TestRetrainLock:
    """Раньше лок был `if exists()` + `touch()` через одиннадцать строк.

    Между проверкой и созданием помещалась гонка, а сам файл не содержал ни
    PID, ни времени — упавший процесс оставлял ВЕЧНЫЙ лок, после которого
    авторетрейн молча переставал работать.
    """

    @pytest.fixture(autouse=True)
    def _lock_in_tmp(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            auto_retrain, "RETRAIN_LOCK_FILE", str(tmp_path / "models" / ".retrain_lock")
        )
        yield
        auto_retrain._release_lock()

    def test_second_acquire_fails(self):
        assert auto_retrain._acquire_lock() is True
        assert auto_retrain._acquire_lock() is False

    def test_lock_file_contains_pid_and_timestamp(self):
        assert auto_retrain._acquire_lock() is True
        with open(auto_retrain.RETRAIN_LOCK_FILE, encoding="utf-8") as f:
            payload = json.load(f)
        assert payload["pid"] == os.getpid()
        datetime.fromisoformat(payload["acquired_at"])  # разбирается как ISO-8601

    def test_stale_lock_is_detected_and_stolen(self):
        assert auto_retrain._acquire_lock() is True
        assert auto_retrain._lock_is_stale() is False

        old = time.time() - (auto_retrain.STALE_LOCK_AFTER_HOURS + 1) * 3600
        os.utime(auto_retrain.RETRAIN_LOCK_FILE, (old, old))

        assert auto_retrain._lock_is_stale() is True
        assert auto_retrain._acquire_lock() is True, "протухший лок обязан перехватываться"

    def test_fresh_lock_is_not_stale(self):
        assert auto_retrain._acquire_lock() is True
        recent = time.time() - (auto_retrain.STALE_LOCK_AFTER_HOURS - 1) * 3600
        os.utime(auto_retrain.RETRAIN_LOCK_FILE, (recent, recent))
        assert auto_retrain._lock_is_stale() is False
        assert auto_retrain._acquire_lock() is False

    def test_release_on_missing_file_is_noop(self):
        assert not os.path.exists(auto_retrain.RETRAIN_LOCK_FILE)
        auto_retrain._release_lock()  # не должно бросать
        auto_retrain._release_lock()


# ════════════════════════════════════════════════════════════════
# Нормализация пары
# ════════════════════════════════════════════════════════════════


@pytest.mark.django_db
class TestCurrencyNormalisation:
    """Фоновый цикл берёт пары из SIGNAL_PAIRS_UNDERSCORE ('BTC_USDT'), а в БД
    ModelHealth/ModelVersion пишется slash-форма — фильтр по underscore не
    находил НИЧЕГО, и триггер ретрейна по деградации не срабатывал никогда.
    """

    def test_underscore_pair_finds_slash_model_health(self, tmp_path, monkeypatch):
        from crypto_analysis.models import ModelHealth

        monkeypatch.setattr(auto_retrain, "MODEL_DIR", str(tmp_path))
        meta = tmp_path / "xgb_24h_BTC_USDT_meta.json"
        meta.write_text(
            json.dumps({"updated_at": datetime.now(UTC).isoformat()}),
            encoding="utf-8",
        )

        ModelHealth.objects.create(
            currency="BTC/USDT",
            horizon="24h",
            stop_trading=True,
            degradation_score=0.9,
        )

        r = auto_retrain.AutoRetrainer(enabled=False)
        needs_retrain, reason = r.should_retrain("BTC_USDT", horizon="24h")
        assert needs_retrain is True
        assert "degradation" in reason

    def test_fresh_model_without_degradation_is_not_retrained(self, tmp_path, monkeypatch):
        monkeypatch.setattr(auto_retrain, "MODEL_DIR", str(tmp_path))
        meta = tmp_path / "xgb_24h_BTC_USDT_meta.json"
        meta.write_text(
            json.dumps({"updated_at": datetime.now(UTC).isoformat()}),
            encoding="utf-8",
        )

        r = auto_retrain.AutoRetrainer(enabled=False)
        needs_retrain, reason = r.should_retrain("BTC_USDT", horizon="24h")
        assert needs_retrain is False
        assert reason == "model is fresh"

    def test_slash_form_is_idempotent(self):
        assert auto_retrain._slash_currency("BTC_USDT") == "BTC/USDT"
        assert auto_retrain._slash_currency("BTC/USDT") == "BTC/USDT"
        assert auto_retrain._safe_currency("BTC/USDT") == "BTC_USDT"
        assert auto_retrain._safe_currency("BTC_USDT") == "BTC_USDT"
