"""
Phase 1.3 — Walk-Forward validation pipeline (pure-logic unit tests).

Покрываем:

* `PurgedWalkForwardSplit.split` — количество фолдов, purge gap,
  embargo, anchored expanding window, валидация параметров.
* `compute_cscv_probability` — референсные распределения:
    - deteriorating in-sample → P(overfit) → 1.0
    - random noise           → P(overfit) ≈ 0.5
    - симметричная метрика   → P(overfit) < 1.0
* `ValidationGate.evaluate` — матрица принятий / отказов
  (passed, rejected-F1, rejected-wr, rejected-class, review-cscv).
* `compute_model_version` — стабильность хэша и реакция на изменения.

Не покрываем (см. phase-1.3 implementation notes):
* `WalkForwardTrainer.run()` — дёргает реальные XGBoost/LGB/CatBoost.
* `_persist_wf_result_to_db` — покрыт косвенно тестами phase-1.1.
"""
from __future__ import annotations

import hashlib
import os
import time
from unittest import mock

import numpy as np
import pytest

from crypto_analysis.ml_models.walk_forward import (
    PurgedWalkForwardSplit,
    ValidationGate,
    compute_cscv_probability,
    compute_model_version,
)


# ════════════════════════════════════════════════════════════════
# PurgedWalkForwardSplit
# ════════════════════════════════════════════════════════════════

class TestPurgedWalkForwardSplit:

    def test_basic_folds_created(self):
        splitter = PurgedWalkForwardSplit(
            n_folds=5, purge_bars=36, embargo_pct=0.02, min_train_size=2000,
        )
        folds = splitter.split(n_samples=10_000)
        assert len(folds) == 5

    def test_purge_gap_preserved_between_train_and_test(self):
        splitter = PurgedWalkForwardSplit(
            n_folds=5, purge_bars=36, min_train_size=2000,
        )
        folds = splitter.split(n_samples=10_000)
        for k, (train, test) in enumerate(folds):
            gap = int(test[0]) - int(train[-1]) - 1
            assert gap >= 36, f"fold {k}: gap={gap}"

    def test_train_is_anchored_expanding(self):
        splitter = PurgedWalkForwardSplit(
            n_folds=5, purge_bars=36, min_train_size=2000,
        )
        folds = splitter.split(n_samples=10_000)
        for _, (train, _) in enumerate(folds):
            assert train[0] == 0
        for k in range(1, len(folds)):
            assert len(folds[k][0]) > len(folds[k - 1][0])

    def test_train_and_test_do_not_overlap(self):
        splitter = PurgedWalkForwardSplit(
            n_folds=5, purge_bars=36, min_train_size=2000,
        )
        for train, test in splitter.split(n_samples=10_000):
            assert len(np.intersect1d(train, test)) == 0

    def test_last_fold_reaches_end_of_series(self):
        splitter = PurgedWalkForwardSplit(
            n_folds=5, purge_bars=36, min_train_size=2000,
        )
        folds = splitter.split(n_samples=10_000)
        assert folds[-1][1][-1] == 10_000 - 1

    def test_too_little_data_raises(self):
        splitter = PurgedWalkForwardSplit(
            n_folds=5, purge_bars=36, min_train_size=2000,
        )
        with pytest.raises(ValueError):
            splitter.split(n_samples=2050)

    def test_too_small_test_fold_raises(self):
        splitter = PurgedWalkForwardSplit(
            n_folds=20, purge_bars=36, min_train_size=2000,
        )
        with pytest.raises(ValueError, match="Test fold too small"):
            splitter.split(n_samples=2500)

    def test_describe_contains_key_stats(self):
        splitter = PurgedWalkForwardSplit(n_folds=5, purge_bars=36, min_train_size=2000)
        s = splitter.describe(n_samples=10_000)
        assert "5 folds" in s
        assert "purge=36" in s


# ════════════════════════════════════════════════════════════════
# compute_cscv_probability
# ════════════════════════════════════════════════════════════════

def _probas_for_labels(labels: np.ndarray) -> np.ndarray:
    """
    Собрать (n, 3) one-hot-подобные probas под формат CSCV (argmax по [:,:3]).
    """
    n = len(labels)
    p = np.zeros((n, 3), dtype=float)
    p[np.arange(n), labels] = 1.0
    return p


class TestCSCVProbability:

    def test_perfect_predictions_give_low_overfit(self):
        """Когда предсказания = labels на всех блоках → IS == OOS → P(overfit) ≤ 0.5."""
        rng = np.random.RandomState(42)
        y = rng.randint(0, 3, size=2000)
        p = _probas_for_labels(y)
        prob = compute_cscv_probability(y, p, n_groups=10)
        assert 0.0 <= prob <= 0.5 + 1e-9

    def test_random_predictions_close_to_half(self):
        """Некоррелированные predictions дают P(overfit) ~ 0.5."""
        rng = np.random.RandomState(123)
        y = rng.randint(0, 3, size=5000)
        pred = rng.randint(0, 3, size=5000)
        p = _probas_for_labels(pred)
        prob = compute_cscv_probability(y, p, n_groups=10)
        assert 0.3 <= prob <= 0.7

    def test_deteriorating_quality_detected_as_overfit(self):
        """
        Imitate IS-better-than-OOS: первая половина timeline — хорошо,
        вторая половина — отвратительно. Блоки делятся chronologically,
        и все half-выборки с >=3 хорошими блоками → IS > OOS → P → 1.0.
        """
        rng = np.random.RandomState(7)
        n = 2000
        y = rng.randint(0, 3, size=n)
        pred = y.copy()
        pred[n // 2:] = (pred[n // 2:] + 1) % 3
        pred[3 * n // 4:] = (pred[3 * n // 4:] + 1) % 3
        p = _probas_for_labels(pred)
        prob = compute_cscv_probability(y, p, n_groups=10)
        assert prob >= 0.5

    def test_raises_when_too_few_samples_per_block(self):
        y = np.zeros(50, dtype=int)
        p = _probas_for_labels(y)
        with pytest.raises(ValueError, match="Too few samples per block"):
            compute_cscv_probability(y, p, n_groups=10)


# ════════════════════════════════════════════════════════════════
# ValidationGate.evaluate
# ════════════════════════════════════════════════════════════════

def _metrics(
    f1=0.6, long_p=0.55, short_p=0.55,
    cscv=0.3, long_cnt=100, short_cnt=100,
) -> dict:
    return {
        "f1_weighted": f1,
        "LONG_precision": long_p,
        "SHORT_precision": short_p,
        "cscv_overfit_probability": cscv,
        "LONG_count": long_cnt,
        "SHORT_count": short_cnt,
    }


class TestValidationGate:

    def test_all_metrics_good_passes(self):
        gate = ValidationGate()
        res = gate.evaluate(_metrics())
        assert res["passed"] is True
        assert res["recommendation"] == "deploy"
        assert res["reasons"] == []

    def test_low_f1_rejected(self):
        gate = ValidationGate(min_f1=0.35)
        res = gate.evaluate(_metrics(f1=0.20))
        assert res["passed"] is False
        assert any("F1" in r for r in res["reasons"])
        assert res["recommendation"] == "reject"

    def test_low_wr_proxy_rejected(self):
        gate = ValidationGate()
        res = gate.evaluate(_metrics(long_p=0.10, short_p=0.10))
        assert res["passed"] is False
        assert any("WR proxy" in r for r in res["reasons"])

    def test_class_collapse_rejected(self):
        gate = ValidationGate(min_class_predictions=10)
        res = gate.evaluate(_metrics(long_cnt=2))
        assert res["passed"] is False
        assert any("LONG count" in r for r in res["reasons"])

    def test_cscv_only_failure_marked_review(self):
        gate = ValidationGate(max_cscv_overfit=0.55)
        res = gate.evaluate(_metrics(cscv=0.70))
        assert res["passed"] is False
        assert res["recommendation"] == "review"
        assert len(res["reasons"]) == 1
        assert "CSCV" in res["reasons"][0]

    def test_cscv_none_does_not_trigger(self):
        gate = ValidationGate()
        res = gate.evaluate(_metrics(cscv=None))
        assert res["passed"] is True

    def test_multiple_failures_stay_reject(self):
        gate = ValidationGate()
        res = gate.evaluate(_metrics(f1=0.10, cscv=0.80))
        assert res["passed"] is False
        assert res["recommendation"] == "reject"
        assert len(res["reasons"]) >= 2


# ════════════════════════════════════════════════════════════════
# compute_model_version
# ════════════════════════════════════════════════════════════════

class TestComputeModelVersion:

    def test_hash_is_12_hex_chars(self):
        with mock.patch("crypto_analysis.ml_models.walk_forward.os.path.exists",
                        return_value=False):
            v = compute_model_version("BTC/USDT", "24h")
        assert isinstance(v, str)
        assert len(v) == 12
        assert all(c in "0123456789abcdef" for c in v)

    def test_hash_is_empty_md5_prefix_when_no_files(self):
        """Если ни одного model-файла нет — hasher не получил update → первые 12
        hex от md5() пустой строки."""
        empty = hashlib.md5().hexdigest()[:12]
        with mock.patch("crypto_analysis.ml_models.walk_forward.os.path.exists",
                        return_value=False):
            v = compute_model_version("BTC/USDT", "24h")
        assert v == empty

    def test_hash_changes_when_file_mtime_changes(self, tmp_path, monkeypatch):
        """mtime/size изменились → hash поменялся."""
        monkeypatch.chdir(tmp_path)
        model_dir = tmp_path / "models"
        model_dir.mkdir()
        f = model_dir / "xgb_24h_BTC_USDT.pkl"
        f.write_bytes(b"v1")
        v1 = compute_model_version("BTC/USDT", "24h")
        time.sleep(0.02)
        f.write_bytes(b"v2-different-content")
        os.utime(f, None)
        v2 = compute_model_version("BTC/USDT", "24h")
        assert v1 != v2

    def test_hash_stable_for_same_files(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        model_dir = tmp_path / "models"
        model_dir.mkdir()
        (model_dir / "xgb_24h_BTC_USDT.pkl").write_bytes(b"x" * 100)
        v1 = compute_model_version("BTC/USDT", "24h")
        v2 = compute_model_version("BTC/USDT", "24h")
        assert v1 == v2
