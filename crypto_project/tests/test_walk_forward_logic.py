"""
Walk-Forward validation pipeline (pure-logic unit tests).

Покрываем:

* `PurgedWalkForwardSplit.split` — количество фолдов, purge gap,
  embargo, anchored expanding window, валидация параметров.
* `compute_model_version` — стабильность хэша и реакция на изменения.

Не покрываем здесь (нужны реальные модели или БД):
* `WalkForwardTrainer.run()` — дёргает реальные XGBoost/LGB/CatBoost.
* `_persist_wf_result_to_db` — покрыт косвенно в test_model_registry.py.
"""

from __future__ import annotations

import hashlib
import os
import time
from typing import ClassVar
from unittest import mock

import numpy as np
import pytest

from crypto_analysis.ml_models import walk_forward as wf_mod
from crypto_analysis.ml_models.walk_forward import (
    PurgedWalkForwardSplit,
    compute_model_version,
)

# ════════════════════════════════════════════════════════════════
# PurgedWalkForwardSplit
# ════════════════════════════════════════════════════════════════


class TestPurgedWalkForwardSplit:
    def test_basic_folds_created(self):
        splitter = PurgedWalkForwardSplit(
            n_folds=5,
            purge_bars=36,
            embargo_pct=0.02,
            min_train_size=2000,
        )
        folds = splitter.split(n_samples=10_000)
        assert len(folds) == 5

    def test_purge_gap_preserved_between_train_and_test(self):
        splitter = PurgedWalkForwardSplit(
            n_folds=5,
            purge_bars=36,
            min_train_size=2000,
        )
        folds = splitter.split(n_samples=10_000)
        for k, (train, test) in enumerate(folds):
            gap = int(test[0]) - int(train[-1]) - 1
            assert gap >= 36, f"fold {k}: gap={gap}"

    def test_train_is_anchored_expanding(self):
        splitter = PurgedWalkForwardSplit(
            n_folds=5,
            purge_bars=36,
            min_train_size=2000,
        )
        folds = splitter.split(n_samples=10_000)
        for _, (train, _) in enumerate(folds):
            assert train[0] == 0
        for k in range(1, len(folds)):
            assert len(folds[k][0]) > len(folds[k - 1][0])

    def test_train_and_test_do_not_overlap(self):
        splitter = PurgedWalkForwardSplit(
            n_folds=5,
            purge_bars=36,
            min_train_size=2000,
        )
        for train, test in splitter.split(n_samples=10_000):
            assert len(np.intersect1d(train, test)) == 0

    def test_last_fold_reaches_end_of_series(self):
        splitter = PurgedWalkForwardSplit(
            n_folds=5,
            purge_bars=36,
            min_train_size=2000,
        )
        folds = splitter.split(n_samples=10_000)
        assert folds[-1][1][-1] == 10_000 - 1

    def test_too_little_data_raises(self):
        splitter = PurgedWalkForwardSplit(
            n_folds=5,
            purge_bars=36,
            min_train_size=2000,
        )
        with pytest.raises(ValueError):
            splitter.split(n_samples=2050)

    def test_too_small_test_fold_raises(self):
        splitter = PurgedWalkForwardSplit(
            n_folds=20,
            purge_bars=36,
            min_train_size=2000,
        )
        with pytest.raises(ValueError, match="Test fold too small"):
            splitter.split(n_samples=2500)

    def test_describe_contains_key_stats(self):
        splitter = PurgedWalkForwardSplit(n_folds=5, purge_bars=36, min_train_size=2000)
        s = splitter.describe(n_samples=10_000)
        assert "5 folds" in s
        assert "purge=36" in s


# ════════════════════════════════════════════════════════════════
# compute_model_version
# ════════════════════════════════════════════════════════════════


class TestComputeModelVersion:
    def test_hash_is_12_hex_chars(self):
        with mock.patch(
            "crypto_analysis.ml_models.walk_forward.os.path.exists", return_value=False
        ):
            v = compute_model_version("BTC/USDT", "24h")
        assert isinstance(v, str)
        assert len(v) == 12
        assert all(c in "0123456789abcdef" for c in v)

    def test_hash_is_empty_md5_prefix_when_no_files(self):
        """Если ни одного model-файла нет — hasher не получил update → первые 12
        hex от md5() пустой строки."""
        empty = hashlib.md5().hexdigest()[:12]
        with mock.patch(
            "crypto_analysis.ml_models.walk_forward.os.path.exists", return_value=False
        ):
            v = compute_model_version("BTC/USDT", "24h")
        assert v == empty

    def test_hash_changes_when_file_mtime_changes(self, tmp_path, monkeypatch):
        """mtime/size изменились → hash поменялся.

        Каталог моделей теперь абсолютный (`ml_models.paths.MODEL_DIR`),
        поэтому `chdir` на него больше не влияет — подменяем саму константу.
        """
        model_dir = tmp_path / "models"
        model_dir.mkdir()
        monkeypatch.setattr(wf_mod, "MODEL_DIR", str(model_dir))
        f = model_dir / "xgb_24h_BTC_USDT.pkl"
        f.write_bytes(b"v1")
        v1 = compute_model_version("BTC/USDT", "24h")
        time.sleep(0.02)
        f.write_bytes(b"v2-different-content")
        os.utime(f, None)
        v2 = compute_model_version("BTC/USDT", "24h")
        assert v1 != v2

    def test_hash_stable_for_same_files(self, tmp_path, monkeypatch):
        model_dir = tmp_path / "models"
        model_dir.mkdir()
        monkeypatch.setattr(wf_mod, "MODEL_DIR", str(model_dir))
        (model_dir / "xgb_24h_BTC_USDT.pkl").write_bytes(b"x" * 100)
        v1 = compute_model_version("BTC/USDT", "24h")
        v2 = compute_model_version("BTC/USDT", "24h")
        assert v1 == v2

    def test_model_dir_is_absolute_and_shared(self):
        """MODEL_DIR берётся из общего `ml_models.paths`, а не «models» от cwd.

        Относительный путь означал, что при запуске не из корня проекта
        walk-forward искал модели в другом каталоге, чем их писал тренинг.
        """
        from crypto_analysis.ml_models import paths

        assert os.path.isabs(wf_mod.MODEL_DIR)
        assert wf_mod.MODEL_DIR == paths.MODEL_DIR


# ════════════════════════════════════════════════════════════════
# Embargo: бары после теста фолда k исключаются из train фолда k+1
# ════════════════════════════════════════════════════════════════


class TestEmbargoIsApplied:
    """Раньше embargo_pct считался, логировался и НЕ ДЕЛАЛ НИЧЕГО.

    Параметр документировался как «autocorrelation buffer», но
    `embargo_end` нигде не использовался: train следующего фолда включал
    бары, идущие сразу за тестом предыдущего.
    """

    PARAMS: ClassVar[dict] = {
        "n_folds": 3,
        "purge_bars": 36,
        "embargo_pct": 0.02,
        "min_train_size": 500,
    }
    N_SAMPLES = 2000

    def _folds(self, **overrides):
        params = {**self.PARAMS, **overrides}
        return PurgedWalkForwardSplit(**params).split(n_samples=self.N_SAMPLES)

    def test_train_excludes_embargo_zone_of_previous_folds(self):
        splitter = PurgedWalkForwardSplit(**self.PARAMS)
        folds = splitter.split(n_samples=self.N_SAMPLES)
        assert len(folds) >= 2

        for k in range(1, len(folds)):
            train_k = set(folds[k][0].tolist())
            for prev in range(k):
                prev_test = folds[prev][1]
                test_end = int(prev_test[-1]) + 1
                embargo_size = max(1, int(self.PARAMS["embargo_pct"] * len(prev_test)))
                embargo = set(range(test_end, min(test_end + embargo_size, self.N_SAMPLES)))
                leaked = train_k & embargo
                assert not leaked, (
                    f"fold {k}: в train попали бары embargo-зоны фолда {prev}: "
                    f"{sorted(leaked)[:10]}"
                )

    def test_embargo_actually_changes_the_split(self):
        """Сторож на «параметр снова стал декоративным»."""
        with_embargo = self._folds(embargo_pct=0.20)
        without = self._folds(embargo_pct=0.0)

        sizes_with = [len(tr) for tr, _ in with_embargo]
        sizes_without = [len(tr) for tr, _ in without]
        assert sizes_with != sizes_without, (
            "embargo_pct не влияет на размер train — параметр снова ничего не делает"
        )
        for a, b in zip(sizes_with, sizes_without, strict=True):
            assert a <= b

    def test_purge_and_embargo_are_independent(self):
        """Purge держит зазор ДО теста, embargo убирает бары ПОСЛЕ теста."""
        folds = self._folds()
        for train, test in folds:
            assert int(test[0]) - int(train[-1]) - 1 >= self.PARAMS["purge_bars"]


# ════════════════════════════════════════════════════════════════
# _ensemble_proba: soft-vote, а не «первые три колонки»
# ════════════════════════════════════════════════════════════════


class TestEnsembleProba:
    """OOF-метрики считались по argmax первых трёх колонок — то есть по ОДНОМУ
    XGBoost, тогда как торгует и экономические метрики считает ансамбль.
    В одном методе жили два разных определения «предсказания ансамбля».
    """

    def test_averages_three_blocks(self):
        xgb = np.array([[0.9, 0.05, 0.05], [0.1, 0.1, 0.8]])
        lgb = np.array([[0.1, 0.1, 0.8], [0.2, 0.6, 0.2]])
        cat = np.array([[0.2, 0.7, 0.1], [0.3, 0.3, 0.4]])
        concat = np.hstack([xgb, lgb, cat])
        assert concat.shape == (2, 9)

        out = wf_mod.WalkForwardTrainer._ensemble_proba(concat)
        assert out.shape == (2, 3)
        np.testing.assert_allclose(out, (xgb + lgb + cat) / 3.0)

        # Ключевое отличие от старого поведения: это НЕ первые три колонки.
        assert not np.allclose(out, concat[:, :3])

    def test_single_block_passes_through(self):
        single = np.array([[0.2, 0.3, 0.5], [0.6, 0.1, 0.3]])
        out = wf_mod.WalkForwardTrainer._ensemble_proba(single)
        np.testing.assert_allclose(out, single)

    def test_nan_is_zeroed(self):
        concat = np.full((2, 9), np.nan)
        out = wf_mod.WalkForwardTrainer._ensemble_proba(concat)
        assert np.isfinite(out).all()

    def test_metrics_are_computed_on_ensemble_probabilities(self):
        """`_compute_metrics` обязан получать усреднённые вероятности.

        Собираем вход, где argmax первых трёх колонок (старое поведение)
        и argmax soft-vote (новое) дают РАЗНЫЕ классы, и проверяем, что
        roc_auc считается по усреднённым.
        """
        xgb = np.array([[0.8, 0.1, 0.1]] * 4 + [[0.8, 0.1, 0.1]] * 4)
        lgb = np.array([[0.05, 0.05, 0.9]] * 4 + [[0.05, 0.05, 0.9]] * 4)
        cat = np.array([[0.05, 0.05, 0.9]] * 4 + [[0.05, 0.05, 0.9]] * 4)
        concat = np.hstack([xgb, lgb, cat])

        ens = wf_mod.WalkForwardTrainer._ensemble_proba(concat)
        ens_class = np.argmax(ens, axis=1)
        old_class = np.argmax(concat[:, :3], axis=1)
        assert not np.array_equal(ens_class, old_class), (
            "тест-инструментарий сломан: старое и новое поведение совпали"
        )

        y_true = np.array([2] * 8)
        metrics = wf_mod.WalkForwardTrainer._compute_metrics(y_true, ens, ens_class)
        assert metrics["f1_weighted"] == pytest.approx(1.0)

        old_metrics = wf_mod.WalkForwardTrainer._compute_metrics(y_true, concat[:, :3], old_class)
        assert old_metrics["f1_weighted"] < metrics["f1_weighted"]
