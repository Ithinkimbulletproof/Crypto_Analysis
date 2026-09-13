"""
Состав признаков на выходе `FeatureEngineer.engineer_features`.

Фиксируем две правки, которые меняют СХЕМУ X:

1. Удалён `create_multitimeframe_features` — close-only прокси старшего
   таймфрейма через ``iloc[::period]``. Он давал колонки
   ``rsi_4h`` / ``bb_position_4h`` / ``ema_cross_4h`` / ``volatility_4h``
   и их 1d-аналоги, считая «4-часовой бар» как каждое четвёртое закрытие,
   без high/low и без выравнивания по календарной сетке. Остался
   `create_real_mtf_features` с полной OHLC-агрегацией (``mtf_4h_*``).
2. ``funding_payment_imminent`` создаётся ВСЕГДА: молчаливое исчезновение
   признака при неразобранной дате разводит схему X между обучением
   и инференсом, а `DataTransformer` потом тихо добивает дырку нулём.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from crypto_analysis.ml_models.feature_engineering import FeatureEngineer
from tests.factories import ohlcv_frame

# Колонки close-only прокси, которых больше быть не должно.
REMOVED_MTF_COLUMNS = (
    "rsi_4h",
    "bb_position_4h",
    "ema_cross_4h",
    "volatility_4h",
    "rsi_1d",
    "bb_position_1d",
    "ema_cross_1d",
    "volatility_1d",
)

N_BARS = 24 * 40


@pytest.fixture(scope="module")
def engineered() -> pd.DataFrame:
    df = ohlcv_frame(n=N_BARS, seed=21, tz="UTC")
    df["funding_rate"] = 0.0001
    return FeatureEngineer().engineer_features(df)


class TestMultitimeframeColumns:
    @pytest.mark.parametrize("col", REMOVED_MTF_COLUMNS)
    def test_close_only_proxy_columns_are_gone(self, engineered, col):
        assert col not in engineered.columns, (
            f"{col} — колонка удалённого close-only прокси старшего таймфрейма. "
            "Её возвращение означает, что в матрицу снова попал «4h бар» "
            "как каждое четвёртое закрытие, без high/low."
        )

    def test_real_mtf_columns_are_present(self, engineered):
        mtf = [c for c in engineered.columns if c.startswith("mtf_4h_")]
        assert mtf, "полноценный OHLC-ресемпл mtf_4h_* пропал из пайплайна"
        assert "mtf_4h_trend_direction" in engineered.columns
        assert "mtf_1d_trend_direction" in engineered.columns

    def test_method_is_not_defined_anymore(self):
        assert not hasattr(FeatureEngineer, "create_multitimeframe_features")
        assert hasattr(FeatureEngineer, "create_real_mtf_features")


class TestFundingFlagAlwaysPresent:
    def test_column_exists_after_full_pipeline(self, engineered):
        assert "funding_payment_imminent" in engineered.columns

    def test_column_exists_even_with_unparsable_dates(self):
        """Схема X не должна зависеть от того, разобралась ли дата."""
        df = ohlcv_frame(n=200, seed=22)
        df["funding_rate"] = 0.0001
        df["date"] = ["не дата"] * len(df)

        out = FeatureEngineer().create_funding_features(df)
        assert "funding_payment_imminent" in out.columns
        assert set(np.unique(out["funding_payment_imminent"])) == {0}


class TestPipelineSanity:
    def test_no_infinite_values(self, engineered):
        numeric = engineered.select_dtypes(include=[np.number])
        assert not np.isinf(numeric.to_numpy()).any(), "в матрице появились ±inf"

    def test_row_count_preserved(self, engineered):
        assert len(engineered) == N_BARS
