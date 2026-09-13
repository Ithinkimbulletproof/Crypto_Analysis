"""
Look-ahead в финальном заполнении пропусков `engineer_features`.

Раньше хвост пайплайна делал ``ffill().bfill()``. `bfill` протягивает
БУДУЩИЕ значения назад: для любой колонки с внутренними пропусками
(`onchain_*`, `sentiment_*`, `liq_*`, `cross_*` приходят реже одного часа
и дырявые) это прямое заглядывание в будущее на каждом баре с NaN. Хуже
того, в бэктесте bfill тянул значение из всей истории, а в live — только
из короткого окна, так что к утечке добавлялся train-serving skew.

Инвариант, который здесь закреплён: значение в баре i не зависит ни от
одного бара с индексом больше i.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from crypto_analysis.ml_models.feature_engineering import FeatureEngineer
from tests.factories import ohlcv_frame

LEAKY_COLUMN = "onchain_mvrv"

# Бар, на котором сравниваем полный прогон с прогоном по урезанной истории.
CUT = 200
N_BARS = 320


def _frame_with_gaps(n: int = N_BARS) -> pd.DataFrame:
    """OHLCV + редкая колонка с NaN в начале и внутренним пропуском.

    Форма пропусков специально повторяет реальные данные: источник
    «включился» не с первого бара и потом пропадал на несколько часов.
    """
    df = ohlcv_frame(n=n, seed=3)
    values = np.linspace(1.0, 3.0, n)
    df[LEAKY_COLUMN] = values
    df.loc[: 40 - 1, LEAKY_COLUMN] = np.nan  # источника ещё не было
    df.loc[120:160, LEAKY_COLUMN] = np.nan  # внутренняя дыра
    return df


class TestNoFutureLeakIntoPast:
    def test_bar_value_does_not_depend_on_later_bars(self):
        """Строка CUT-1 обязана совпасть на полной и на урезанной истории."""
        fe = FeatureEngineer()
        full = fe.engineer_features(_frame_with_gaps().copy())
        partial = fe.engineer_features(_frame_with_gaps().iloc[:CUT].copy())

        row_full = full.iloc[CUT - 1]
        row_partial = partial.iloc[CUT - 1]

        common = [c for c in full.columns if c in partial.columns]
        assert len(common) > 50, "подозрительно мало общих колонок — тест потерял смысл"

        mismatched = []
        for c in common:
            a, b = row_full[c], row_partial[c]
            if isinstance(a, str) or isinstance(b, str) or (pd.isna(a) and pd.isna(b)):
                if a != b and not (pd.isna(a) and pd.isna(b)):
                    mismatched.append(c)
                continue
            try:
                if not np.isclose(float(a), float(b), atol=1e-8, equal_nan=True):
                    mismatched.append(c)
            except (TypeError, ValueError):
                if a != b:
                    mismatched.append(c)

        assert not mismatched, (
            "Значение бара изменилось после дописывания будущих баров — "
            f"утечка будущего в прошлое. Колонки: {mismatched[:15]}"
        )

    def test_leaky_column_head_is_zero_not_future_value(self):
        """Бары до первого валидного значения — 0.0, а не первое будущее.

        Ровно это делал bfill: он заполнял «разогрев» значением, которого
        в тот момент ещё не существовало.
        """
        fe = FeatureEngineer()
        out = fe.engineer_features(_frame_with_gaps().copy())

        assert LEAKY_COLUMN in out.columns
        head = out[LEAKY_COLUMN].iloc[:40].to_numpy(dtype=float)
        first_real = float(_frame_with_gaps()[LEAKY_COLUMN].dropna().iloc[0])

        np.testing.assert_allclose(head, 0.0, atol=1e-12)
        assert not np.isclose(head[0], first_real), (
            "голова колонки заполнена первым БУДУЩИМ значением — вернулся bfill"
        )

    def test_internal_gap_is_filled_forward(self):
        """Внутренняя дыра закрывается последним ПРОШЛЫМ значением."""
        fe = FeatureEngineer()
        src = _frame_with_gaps()
        out = fe.engineer_features(src.copy())

        last_before_gap = float(src[LEAKY_COLUMN].iloc[119])
        first_after_gap = float(src[LEAKY_COLUMN].iloc[161])
        inside = out[LEAKY_COLUMN].iloc[125]

        assert inside == pytest.approx(last_before_gap)
        assert not np.isclose(float(inside), first_after_gap)
