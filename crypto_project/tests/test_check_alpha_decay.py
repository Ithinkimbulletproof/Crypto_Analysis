"""Тесты команды check_alpha_decay (Фаза 3.7): PSI/IC drift + персист DriftEvent."""

import io

import numpy as np
import pandas as pd
import pytest
from django.core.management import call_command

from crypto_analysis.models import DriftEvent

PAIR = "TEST/USDT"


def _write_unified(data_dir, drift=True, n=24 * 60):
    data_dir.mkdir(parents=True, exist_ok=True)
    dates = pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC")
    rng = np.random.default_rng(0)
    recent = dates >= (dates.max() - pd.Timedelta(days=30))
    feat_drift = (
        np.where(recent, rng.normal(4.0, 1.0, n), rng.normal(0.0, 1.0, n))
        if drift
        else rng.normal(0.0, 1.0, n)
    )
    df = pd.DataFrame(
        {
            "date": dates,
            "series": [PAIR] * n,
            "close_price": 100.0 + rng.normal(0.0, 0.01, n),
            "feat_drift": feat_drift,
            "feat_stable": rng.normal(0.0, 1.0, n),
        }
    )
    df.to_csv(data_dir / "unified_data_TEST_USDT.csv", index=False)


def _write_attempts(path, sign=1, n=60):
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1)
    conf = rng.uniform(0.5, 1.0, n)
    pnl = sign * conf * 2.0 + rng.normal(0.0, 0.1, n)
    created = pd.date_range(pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=10), periods=n, freq="h")
    pd.DataFrame(
        {
            "currency": [PAIR] * n,
            "signal": ["LONG"] * n,
            "outcome": ["TP"] * n,
            "virtual_pnl": pnl,
            "confidence": conf,
            "created_at": created,
        }
    ).to_csv(path, index=False)


def _run(**kw):
    call_command(
        "check_alpha_decay",
        "--pairs",
        PAIR,
        "--persist",
        stdout=io.StringIO(),
        stderr=io.StringIO(),
        **kw,
    )


@pytest.mark.django_db
class TestCheckAlphaDecay:
    def test_psi_alarm_persisted(self, tmp_path):
        data_dir = tmp_path / "data_exports"
        _write_unified(data_dir, drift=True)
        _run(data_dir=str(data_dir), attempts_csv=str(tmp_path / "none.csv"), lookback_days=30)
        ev = DriftEvent.objects.filter(drift_type="psi_shift", symbol=PAIR).first()
        assert ev is not None
        assert ev.severity == "alarm"
        assert ev.feature == "feat_drift"
        assert ev.metric_value > 0.4
        assert ev.model_version

    def test_no_psi_when_stable(self, tmp_path):
        data_dir = tmp_path / "data_exports"
        _write_unified(data_dir, drift=False)
        _run(data_dir=str(data_dir), attempts_csv=str(tmp_path / "none.csv"), lookback_days=30)
        ev = DriftEvent.objects.filter(drift_type="psi_shift", symbol=PAIR).first()
        assert ev is not None
        assert ev.severity == "ok"

    def test_ic_negative_triggers_stop(self, tmp_path):
        data_dir = tmp_path / "data_exports"
        data_dir.mkdir()
        attempts = tmp_path / "attempts.csv"
        _write_attempts(attempts, sign=-1)
        _run(data_dir=str(data_dir), attempts_csv=str(attempts))
        ev = DriftEvent.objects.filter(drift_type="ic_decay", symbol=PAIR).first()
        assert ev is not None
        assert ev.metric_value < 0
        assert ev.severity == "stop"

    def test_ic_positive_is_ok(self, tmp_path):
        data_dir = tmp_path / "data_exports"
        data_dir.mkdir()
        attempts = tmp_path / "attempts.csv"
        _write_attempts(attempts, sign=1)
        _run(data_dir=str(data_dir), attempts_csv=str(attempts))
        ev = DriftEvent.objects.filter(drift_type="ic_decay", symbol=PAIR).first()
        assert ev is not None
        assert ev.metric_value > 0
        assert ev.severity == "ok"

    def test_graceful_no_data(self, tmp_path):
        data_dir = tmp_path / "data_exports"
        data_dir.mkdir()
        _run(data_dir=str(data_dir), attempts_csv=str(tmp_path / "none.csv"))
        assert DriftEvent.objects.count() == 0
