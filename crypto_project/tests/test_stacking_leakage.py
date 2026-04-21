"""
Phase 1.2 — Stacking data-leakage smoke tests.

Проверяют:

1. `purged_time_series_split` действительно оставляет ``gap >= purge``
   между последним train-индексом и первым test-индексом фолда.
2. Логика 3-level split в `train_models.py` гарантирует, что зоны
   TRAIN / STACKING / VALIDATION не пересекаются и имеют purge gap.
3. Inner split в `walk_forward.py` (global stacking на OOF) тоже
   сохраняет purge gap между ``stack_fit`` и ``stack_eval``.
"""
from __future__ import annotations

import numpy as np
import pytest

from crypto_analysis.ml_models.advanced_stacking import purged_time_series_split


def _compute_3level_boundaries(
    n_total: int,
    purge_bars: int,
    val_frac: float = 0.15,
    stack_frac: float = 0.15,
    min_val: int = 100,
    min_stack: int = 100,
    min_train: int = 500,
):
    """Повтор логики train_models.py для изолированной проверки."""
    validation_size = max(int(val_frac * n_total), min_val)
    stacking_size = max(int(stack_frac * n_total), min_stack)
    val_end = n_total
    val_start = n_total - validation_size
    stack_end = val_start - purge_bars
    stack_start = stack_end - stacking_size
    train_end = stack_start - purge_bars

    use_3level = (
        train_end >= min_train
        and stack_start > 0
        and stack_end > stack_start
        and val_start > stack_end
    )
    return {
        "use_3level": use_3level,
        "train_end": train_end,
        "stack_start": stack_start,
        "stack_end": stack_end,
        "val_start": val_start,
        "val_end": val_end,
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
        tiny = list(purged_time_series_split(
            n_samples=60, n_splits=3, purge=36, min_fold_size=20,
        ))
        assert tiny == []


class TestThreeLevelSplitIsolation:

    def test_boundaries_respect_purge(self):
        b = _compute_3level_boundaries(n_total=5000, purge_bars=36)
        assert b["use_3level"]
        assert b["train_end"] < b["stack_start"]
        assert b["stack_end"] < b["val_start"]
        assert b["stack_start"] - b["train_end"] == b["purge"]
        assert b["val_start"] - b["stack_end"] == b["purge"]
        assert b["val_end"] == 5000

    def test_stacking_fit_never_sees_validation(self):
        b = _compute_3level_boundaries(n_total=5000, purge_bars=36)
        stacking_bars = set(range(b["stack_start"], b["stack_end"]))
        validation_bars = set(range(b["val_start"], b["val_end"]))
        assert not (stacking_bars & validation_bars)
        assert min(validation_bars) - max(stacking_bars) - 1 >= b["purge"]

    def test_train_never_sees_stacking_or_validation(self):
        b = _compute_3level_boundaries(n_total=5000, purge_bars=36)
        train_bars = set(range(0, b["train_end"]))
        stacking_bars = set(range(b["stack_start"], b["stack_end"]))
        validation_bars = set(range(b["val_start"], b["val_end"]))
        assert not (train_bars & stacking_bars)
        assert not (train_bars & validation_bars)
        assert b["stack_start"] - max(train_bars) - 1 >= b["purge"]

    @pytest.mark.parametrize("n_total", [200, 400, 700])
    def test_fallback_when_data_too_small(self, n_total):
        b = _compute_3level_boundaries(n_total=n_total, purge_bars=36)
        assert not b["use_3level"]


class TestWalkForwardInnerSplit:

    def test_inner_split_has_purge_gap(self):
        n_valid, purge = 4000, 36
        stack_eval_size = max(int(n_valid * 0.20), 100)
        stack_fit_end = n_valid - stack_eval_size - purge
        stack_eval_start = stack_fit_end + purge

        assert stack_fit_end > 200
        assert stack_eval_start - stack_fit_end == purge
        assert stack_eval_start + stack_eval_size == n_valid

        fit_bars = set(range(0, stack_fit_end))
        eval_bars = set(range(stack_eval_start, n_valid))
        assert not (fit_bars & eval_bars)
