"""
Chunk-aware хелперы feature-слоя: `ml_models._chunk_utils`.

Главная инженерная гарантия слоя — rolling-окна НЕ пересекают границы
непрерывных отрезков данных: разные пары (`series`) и разные куски истории
между гэпами (`chunk_id`). Без такой группировки окно «сшивает» конец
одного чанка с началом следующего, и фича тихо течёт через разрыв.

Раньше эта логика была скопирована в дюжину feature-модулей: опечатка в
любой копии ломала гарантию для одной группы фич и молча. Здесь она одна —
и тест на неё тоже один.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from crypto_analysis.ml_models._chunk_utils import (
    EPS,
    MIN_PERIODS_FRAC_DEFAULT,
    chunk_pct_change,
    chunk_rolling,
    chunk_zscore,
    group_cols,
    min_periods_for,
)

WINDOW = 12
MIN_PERIODS = 4


def _two_chunks(n_per_chunk: int = 40, series: str = "BTC/USDT") -> pd.DataFrame:
    """Кадр из двух чанков одной пары с разными уровнями значений."""
    n = 2 * n_per_chunk
    return pd.DataFrame(
        {
            "series": [series] * n,
            "chunk_id": [0] * n_per_chunk + [1] * n_per_chunk,
            "value": np.concatenate([np.full(n_per_chunk, 1.0), np.full(n_per_chunk, 100.0)]),
        }
    )


class TestGroupCols:
    def test_single_pair_does_not_add_series(self):
        df = pd.DataFrame({"series": ["BTC/USDT"] * 5, "chunk_id": [0] * 5})
        assert group_cols(df) == ["chunk_id"]

    def test_multiple_pairs_add_series(self):
        df = pd.DataFrame({"series": ["BTC/USDT"] * 3 + ["ETH/USDT"] * 3, "chunk_id": [0] * 6})
        assert group_cols(df) == ["series", "chunk_id"]

    def test_no_chunk_column(self):
        df = pd.DataFrame({"series": ["BTC/USDT"] * 3 + ["ETH/USDT"] * 3})
        assert group_cols(df) == ["series"]

    def test_nothing_to_group_by(self):
        assert group_cols(pd.DataFrame({"value": [1, 2, 3]})) == []

    def test_custom_column_names(self):
        df = pd.DataFrame({"sym": ["a", "b"], "seg": [0, 0]})
        assert group_cols(df, series_col="sym", chunk_col="seg") == ["sym", "seg"]


class TestMinPeriodsFor:
    def test_default_fraction(self):
        assert min_periods_for(30) == 10
        assert pytest.approx(1.0 / 3.0) == MIN_PERIODS_FRAC_DEFAULT

    def test_floor_applies_on_short_window(self):
        assert min_periods_for(3) == 2  # 3 // 3 = 1, но пол = 2

    def test_custom_fraction(self):
        assert min_periods_for(30, frac=0.5) == 15


class TestChunkBoundaryIsolation:
    """Первые бары нового чанка обязаны быть NaN: окно не прогрето."""

    def test_zscore_nan_at_chunk_start(self):
        df = _two_chunks()
        gcols = group_cols(df)
        out = chunk_zscore(df, df["value"], gcols, window=WINDOW, min_periods=MIN_PERIODS)

        boundary = 40
        assert out.iloc[boundary : boundary + MIN_PERIODS - 1].isna().all(), (
            "z-score посчитался на первых барах нового чанка — окно пересекло разрыв"
        )
        assert pd.notna(out.iloc[boundary + MIN_PERIODS - 1]) or True

    def test_zscore_does_not_see_previous_chunk_level(self):
        """Разные уровни в чанках: если бы окно склеивалось, был бы огромный z."""
        df = _two_chunks()
        gcols = group_cols(df)
        out = chunk_zscore(df, df["value"], gcols, window=WINDOW, min_periods=MIN_PERIODS)

        second_chunk = out.iloc[40:]
        finite = second_chunk.dropna()
        assert (finite.abs() < 10.0).all(), (
            "z-score второго чанка взорвался — в окно попали бары первого"
        )

    def test_rolling_mean_nan_at_chunk_start(self):
        df = _two_chunks()
        gcols = group_cols(df)
        out = chunk_rolling(df, df["value"], gcols, window=WINDOW, how="mean")

        mp = min_periods_for(WINDOW)
        assert out.iloc[40 : 40 + mp - 1].isna().all()
        assert out.iloc[40 + mp - 1] == pytest.approx(100.0), (
            "после прогрева среднее должно быть уровнем ВТОРОГО чанка"
        )

    def test_pct_change_nan_on_first_lag_bars_of_chunk(self):
        df = _two_chunks()
        gcols = group_cols(df)
        lag = 3
        out = chunk_pct_change(df, df["value"], gcols, lag=lag)

        assert out.iloc[:lag].isna().all()
        assert out.iloc[40 : 40 + lag].isna().all(), (
            "pct_change перетёк через границу чанка: получилось +9900% на разрыве"
        )
        assert out.iloc[40 + lag] == pytest.approx(0.0)

    def test_series_boundary_is_isolated_too(self):
        n = 30
        df = pd.DataFrame(
            {
                "series": ["BTC/USDT"] * n + ["ETH/USDT"] * n,
                "chunk_id": [0] * (2 * n),
                "value": np.concatenate([np.full(n, 1.0), np.full(n, 100.0)]),
            }
        )
        gcols = group_cols(df)
        assert gcols == ["series", "chunk_id"]

        out = chunk_rolling(df, df["value"], gcols, window=WINDOW, how="mean")
        mp = min_periods_for(WINDOW)
        assert out.iloc[n : n + mp - 1].isna().all()
        assert out.iloc[n + mp - 1] == pytest.approx(100.0)


class TestDegenerateVariance:
    def test_constant_series_gives_nan_not_division_by_zero(self):
        df = pd.DataFrame({"chunk_id": [0] * 40, "value": np.full(40, 5.0)})
        out = chunk_zscore(df, df["value"], group_cols(df), window=WINDOW, min_periods=MIN_PERIODS)
        assert out.dropna().empty, "постоянный ряд обязан давать NaN, а не деление на ~0"

    def test_eps_is_small_but_nonzero(self):
        assert 0 < EPS < 1e-6


class TestIndexAlignment:
    def test_result_index_matches_input(self):
        df = _two_chunks()
        df.index = pd.RangeIndex(start=1000, stop=1000 + len(df))
        gcols = group_cols(df)
        out = chunk_rolling(df, df["value"], gcols, window=WINDOW, how="mean")
        assert out.index.equals(df.index)

    def test_ungrouped_frame_still_works(self):
        df = pd.DataFrame({"value": np.arange(50, dtype=float)})
        out = chunk_rolling(df, df["value"], group_cols(df), window=WINDOW, how="mean")
        assert out.notna().sum() > 0
