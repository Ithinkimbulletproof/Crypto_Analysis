"""
Data-leakage smoke tests для трёх временных сплитов ML-пайплайна.

Проверяют:

1. `purged_time_series_split` действительно оставляет ``gap >= purge``
   между последним train-индексом и первым test-индексом фолда.
2. `train_models.make_three_level_split` гарантирует, что зоны
   TRAIN / STACKING / VALIDATION не пересекаются и имеют purge gap.
3. `walk_forward.inner_stack_split` (global stacking на OOF) тоже
   сохраняет purge gap между ``stack_fit`` и ``stack_eval``.

Важно: границы считает ПРОДОВЫЙ код. Раньше в этом файле лежала копия
арифметики из train_models (и переписанная в теле теста арифметика
walk_forward) — такой тест не мог упасть при изменении прода и
гарантировал ровно ноль.
"""

from __future__ import annotations

import numpy as np
import pytest

from crypto_analysis.ml_models.advanced_stacking import purged_time_series_split
from crypto_analysis.ml_models.train_models import (
    MIN_TRAIN_FOR_3LEVEL,
    make_three_level_split,
)
from crypto_analysis.ml_models.walk_forward import STACK_MIN_FIT, inner_stack_split


def _boundaries(n_total: int, purge_bars: int) -> dict:
    """Продовые границы 3-level сплита в «плоском» виде (int вместо slice)."""
    split = make_three_level_split(n_total=n_total, purge_bars=purge_bars)
    return {
        "use_3level": split["use_3level"],
        "train_end": split["train"].stop,
        "stack_start": split["stacking"].start,
        "stack_end": split["stacking"].stop,
        "val_start": split["validation"].start,
        "val_end": split["validation"].stop,
        "purge": purge_bars,
    }


class TestPurgedSplitIsolation:
    def test_gap_between_train_and_test_is_at_least_purge(self):
        n, purge = 2000, 36
        folds = list(purged_time_series_split(n_samples=n, n_splits=3, purge=purge))
        assert len(folds) > 0

        for k, (train_idx, test_idx) in enumerate(folds):
            last_train = int(train_idx[-1])
            first_test = int(test_idx[0])
            gap = first_test - last_train - 1
            assert gap >= purge, f"fold {k}: gap={gap} < purge={purge}"
            overlap = np.intersect1d(train_idx, test_idx)
            assert len(overlap) == 0

    def test_returns_empty_when_not_enough_data(self):
        tiny = list(
            purged_time_series_split(
                n_samples=60,
                n_splits=3,
                purge=36,
                min_fold_size=20,
            )
        )
        assert tiny == []


class TestThreeLevelSplitIsolation:
    def test_boundaries_respect_purge(self):
        b = _boundaries(n_total=5000, purge_bars=36)
        assert b["use_3level"]
        assert b["train_end"] < b["stack_start"]
        assert b["stack_end"] < b["val_start"]
        assert b["stack_start"] - b["train_end"] == b["purge"]
        assert b["val_start"] - b["stack_end"] == b["purge"]
        assert b["val_end"] == 5000

    def test_stacking_fit_never_sees_validation(self):
        b = _boundaries(n_total=5000, purge_bars=36)
        stacking_bars = set(range(b["stack_start"], b["stack_end"]))
        validation_bars = set(range(b["val_start"], b["val_end"]))
        assert not (stacking_bars & validation_bars)
        assert min(validation_bars) - max(stacking_bars) - 1 >= b["purge"]

    def test_train_never_sees_stacking_or_validation(self):
        b = _boundaries(n_total=5000, purge_bars=36)
        train_bars = set(range(b["train_end"]))
        stacking_bars = set(range(b["stack_start"], b["stack_end"]))
        validation_bars = set(range(b["val_start"], b["val_end"]))
        assert not (train_bars & stacking_bars)
        assert not (train_bars & validation_bars)
        assert b["stack_start"] - max(train_bars) - 1 >= b["purge"]

    @pytest.mark.parametrize("n_total", [200, 400, 700])
    def test_fallback_when_data_too_small(self, n_total):
        b = _boundaries(n_total=n_total, purge_bars=36)
        assert not b["use_3level"]

    def test_three_level_train_meets_declared_minimum(self):
        """Порог MIN_TRAIN_FOR_3LEVEL — продовая константа, а не копия в тесте."""
        b = _boundaries(n_total=5000, purge_bars=36)
        assert b["train_end"] >= MIN_TRAIN_FOR_3LEVEL

    def test_fallback_split_is_contiguous_holdout(self):
        """Legacy-ветка: stacking и validation — один и тот же holdout."""
        split = make_three_level_split(n_total=400, purge_bars=36)
        assert split["use_3level"] is False
        assert split["stacking"] == split["validation"]
        assert split["train"].stop == split["validation"].start


class TestWalkForwardInnerSplit:
    def test_inner_split_has_purge_gap(self):
        n_valid, purge = 4000, 36
        inner = inner_stack_split(n_valid=n_valid, purge_bars=purge)

        assert inner["enough_data"] is True
        assert inner["stack_fit_end"] >= STACK_MIN_FIT
        assert inner["stack_eval_start"] - inner["stack_fit_end"] == purge
        assert inner["stack_eval_start"] + inner["stack_eval_size"] == n_valid

        fit_bars = set(range(inner["stack_fit_end"]))
        eval_bars = set(range(inner["stack_eval_start"], n_valid))
        assert not (fit_bars & eval_bars)

    @pytest.mark.parametrize("n_valid", [150, 250, 330])
    def test_inner_split_refuses_small_oof(self, n_valid):
        inner = inner_stack_split(n_valid=n_valid, purge_bars=36)
        assert inner["enough_data"] is False
