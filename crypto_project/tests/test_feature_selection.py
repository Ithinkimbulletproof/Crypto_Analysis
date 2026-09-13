"""
Отбор признаков: `train_models.target_association` и `select_features`.

Две правки:

1. Мерой «связи с целью» была ``abs(col.corr(y))`` — корреляция Пирсона с
   меткой, закодированной 0/1/2. Это линейная связь с ПРОИЗВОЛЬНОЙ
   нумерацией классов: признак, который отлично отделяет HOLD(1) от обоих
   направлений, получал корреляцию около нуля и выбрасывался из отбора.
   Теперь считается среднее |point-biserial| по one-vs-rest бинаризации.
2. `walk_forward.WalkForwardTrainer._select_features` был копией блока из
   train_models, и копии разошлись: train в fallback-ветке дополнительно
   обрезал до 150 фич, а walk-forward — нет. То есть WF валидировал не тот
   набор признаков, на котором потом обучалась прод-модель.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from crypto_analysis.ml_models.train_models import (
    select_features,
    target_association,
)
from crypto_analysis.ml_models.walk_forward import (
    PurgedWalkForwardSplit,
    WalkForwardTrainer,
)

N = 900


def _trainer(currency: str) -> WalkForwardTrainer:
    """Тренер только ради `_select_features` — сплиттер здесь не участвует."""
    return WalkForwardTrainer(
        splitter=PurgedWalkForwardSplit(n_folds=3, purge_bars=36, min_train_size=500),
        currency=currency,
        horizon="24h",
    )


def _non_monotone_frame(seed: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    """Признак, идеально отделяющий класс 1 от классов 0 и 2.

    По конструкции он НЕ связан монотонно с меткой 0/1/2: класс 1 стоит
    посередине нумерации, а признак поднимается именно на нём.
    """
    rng = np.random.default_rng(seed)
    y = pd.Series(np.tile([0, 1, 2], N // 3))
    hold_marker = (y == 1).astype(float) * 10.0 + rng.normal(0.0, 0.01, len(y))
    noise = rng.normal(0.0, 1.0, len(y))
    X = pd.DataFrame({"hold_marker": hold_marker, "pure_noise": noise})
    return X, y


class TestTargetAssociation:
    def test_non_monotone_feature_scores_high(self):
        X, y = _non_monotone_frame()
        scores = target_association(X, y)

        pearson = abs(float(np.corrcoef(X["hold_marker"], y)[0, 1]))
        assert pearson < 0.05, "инструментарий теста сломан: признак оказался монотонным"

        assert scores["hold_marker"] > 0.5, (
            "признак, идеально отделяющий HOLD, получил низкий скор — "
            f"вернулась корреляция с номером класса (score={scores['hold_marker']:.3f})"
        )
        assert scores["hold_marker"] > scores["pure_noise"] * 5

    def test_noise_scores_near_zero(self):
        X, y = _non_monotone_frame()
        scores = target_association(X, y)
        assert scores["pure_noise"] < 0.15

    def test_scores_are_in_unit_range(self):
        X, y = _non_monotone_frame()
        scores = target_association(X, y)
        assert scores.between(0.0, 1.0).all()

    def test_all_columns_present_in_result(self):
        X, y = _non_monotone_frame()
        X["text_col"] = "abc"  # нечисловая колонка
        scores = target_association(X, y)
        assert set(scores.index) == set(X.columns)
        assert scores["text_col"] == 0.0

    def test_empty_numeric_frame_returns_zeros(self):
        X = pd.DataFrame({"a": ["x", "y", "z"]})
        y = pd.Series([0, 1, 2])
        scores = target_association(X, y)
        assert (scores == 0.0).all()

    def test_constant_feature_is_not_nan(self):
        X, y = _non_monotone_frame()
        X["constant"] = 1.0
        scores = target_association(X, y)
        assert scores["constant"] == 0.0


class TestSelectFeaturesIsShared:
    """Один и тот же отбор в обучении и в walk-forward."""

    def _frame(self, seed: int = 3) -> tuple[pd.DataFrame, pd.Series]:
        rng = np.random.default_rng(seed)
        n = 800
        y = pd.Series(rng.integers(0, 3, n))
        data = {f"f{i}": rng.normal(0.0, 1.0 + i * 0.01, n) for i in range(40)}
        # Пара признаков, реально связанных с целью
        data["signal_a"] = (y == 2).astype(float) * 3.0 + rng.normal(0.0, 0.5, n)
        data["signal_b"] = (y == 0).astype(float) * 3.0 + rng.normal(0.0, 0.5, n)
        # Заведомо мусорные
        data["constant"] = np.zeros(n)
        data["copy_of_signal_a"] = data["signal_a"] * 1.0001
        return pd.DataFrame(data), y

    def test_same_columns_from_both_entry_points(self):
        X, y = self._frame()
        trainer = _trainer("BTC/USDT")

        from_train = select_features(X.copy(), y.copy())
        from_wf = trainer._select_features(X.copy(), y.copy())

        assert from_train == from_wf, (
            "walk-forward отбирает не тот набор признаков, на котором обучается "
            "прод-модель — копии отбора снова разошлись"
        )

    def test_constant_feature_is_dropped(self):
        X, y = self._frame()
        selected = select_features(X.copy(), y.copy())
        assert "constant" not in selected

    def test_returns_plain_list_of_existing_columns(self):
        X, y = self._frame()
        selected = select_features(X.copy(), y.copy())
        assert isinstance(selected, list)
        assert selected, "отбор не оставил ни одного признака"
        assert set(selected) <= set(X.columns)

    @pytest.mark.parametrize("seed", [1, 2, 5])
    def test_delegation_holds_on_several_inputs(self, seed):
        X, y = self._frame(seed=seed)
        trainer = _trainer("ETH/USDT")
        assert select_features(X.copy(), y.copy()) == trainer._select_features(X.copy(), y.copy())
