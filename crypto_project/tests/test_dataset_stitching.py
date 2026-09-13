"""
Dataset stitching helpers.

Тесты для `preprocess/dataset_stitching.py` — чистые утилиты
(gap detection, chunk IDs, rolling-by-chunk, forward-fill-with-max-gap).
Без DB и без Django — только pandas.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from crypto_analysis.preprocess.dataset_stitching import (
    DEFAULT_CHUNK_THRESHOLD,
    DEFAULT_GAP_THRESHOLD,
    annotate_time_structure,
    assign_chunk_ids,
    detect_time_gaps,
    forward_fill_with_max_gap,
    rolling_by_chunk,
)

UTC = UTC


# ───────────────────────────────────────────────────────────────
# detect_time_gaps
# ───────────────────────────────────────────────────────────────


class TestDetectTimeGaps:
    def test_empty_series_returns_empty(self):
        result = detect_time_gaps(pd.Series([], dtype="datetime64[ns, UTC]"))
        assert len(result) == 0
        assert result.dtype == bool

    def test_continuous_hourly_no_gaps(self):
        ts = pd.date_range("2024-01-01", periods=10, freq="h", tz=UTC).to_series()
        result = detect_time_gaps(ts, threshold=timedelta(minutes=90))
        assert not result.any(), "Нет дыр при ровном hourly bar"

    def test_single_gap_detected(self):
        ts = pd.to_datetime(
            [
                "2024-01-01T00:00",
                "2024-01-01T01:00",
                "2024-01-01T05:00",  # пропущено 3 часа
                "2024-01-01T06:00",
            ],
            utc=True,
        ).to_series()
        result = detect_time_gaps(ts.reset_index(drop=True), threshold=timedelta(minutes=90))
        assert list(result) == [False, False, True, False]

    def test_first_bar_never_gap(self):
        ts = pd.date_range("2024-01-01", periods=3, freq="h", tz=UTC).to_series()
        result = detect_time_gaps(ts)
        assert result.iloc[0] is np.False_ or result.iloc[0] == False  # noqa: E712

    def test_threshold_boundary_exclusive(self):
        # gap ровно 90 мин (= threshold) НЕ считается gap'ом (строгое >).
        ts = (
            pd.to_datetime(
                [
                    "2024-01-01T00:00",
                    "2024-01-01T01:30",
                ],
                utc=True,
            )
            .to_series()
            .reset_index(drop=True)
        )
        result = detect_time_gaps(ts, threshold=timedelta(minutes=90))
        assert not result.any()

    def test_accepts_naive_datetimes(self):
        ts = pd.Series(
            pd.to_datetime(
                [
                    "2024-01-01T00:00",
                    "2024-01-01T04:00",
                ]
            )
        )
        result = detect_time_gaps(ts, threshold=timedelta(minutes=90))
        assert result.iloc[1]


# ───────────────────────────────────────────────────────────────
# assign_chunk_ids
# ───────────────────────────────────────────────────────────────


class TestAssignChunkIds:
    def test_empty_series(self):
        out = assign_chunk_ids(pd.Series([], dtype="datetime64[ns, UTC]"))
        assert len(out) == 0
        assert out.dtype == np.int64

    def test_continuous_history_single_chunk(self):
        ts = pd.date_range("2024-01-01", periods=24, freq="h", tz=UTC).to_series()
        out = assign_chunk_ids(ts)
        assert (out == 0).all()
        assert out.dtype == np.int64

    def test_increments_on_chunk_threshold_exceeded(self):
        ts = (
            pd.to_datetime(
                [
                    "2024-01-01T00:00",
                    "2024-01-01T01:00",
                    "2024-01-01T02:00",
                    "2024-01-02T00:00",  # gap = 22h > 4h threshold
                    "2024-01-02T01:00",
                    "2024-01-05T00:00",  # ещё gap
                ],
                utc=True,
            )
            .to_series()
            .reset_index(drop=True)
        )
        out = assign_chunk_ids(ts, gap_threshold=timedelta(hours=4))
        assert list(out) == [0, 0, 0, 1, 1, 2]

    def test_monotonic_non_decreasing(self):
        ts = (
            pd.to_datetime(
                [
                    "2024-01-01T00:00",
                    "2024-01-05T00:00",
                    "2024-01-10T00:00",
                ],
                utc=True,
            )
            .to_series()
            .reset_index(drop=True)
        )
        out = assign_chunk_ids(ts, gap_threshold=timedelta(hours=4))
        diff = out.diff().dropna()
        assert (diff >= 0).all()


# ───────────────────────────────────────────────────────────────
# annotate_time_structure
# ───────────────────────────────────────────────────────────────


def _toy_df(series_blocks: dict[str, list[str]]) -> pd.DataFrame:
    """``{"BTC/USDT": ["...T00:00", "...T01:00"]}`` → DataFrame."""
    rows = []
    for sym, timestamps in series_blocks.items():
        rows.extend({"series": sym, "date": t, "close_price": 100.0} for t in timestamps)
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"], utc=True)
    return df


class TestAnnotateTimeStructure:
    def test_empty_df_gets_empty_columns(self):
        df = pd.DataFrame(columns=["series", "date"])
        out = annotate_time_structure(df)
        for col in ("time_since_last_bar_minutes", "has_gap", "chunk_id"):
            assert col in out.columns

    def test_raises_on_missing_time_col(self):
        df = pd.DataFrame({"series": ["BTC/USDT"], "close_price": [100]})
        with pytest.raises(KeyError):
            annotate_time_structure(df, time_col="date")

    def test_per_series_independent_chunk_ids(self):
        df = _toy_df(
            {
                "BTC/USDT": [
                    "2024-01-01T00:00",
                    "2024-01-01T01:00",
                    "2024-01-02T00:00",  # gap → chunk 1
                ],
                "ETH/USDT": [
                    "2024-01-01T00:00",
                    "2024-01-01T01:00",
                    "2024-01-01T02:00",
                ],
            }
        )
        out = annotate_time_structure(
            df,
            gap_threshold=timedelta(minutes=90),
            chunk_threshold=timedelta(hours=4),
        )
        btc = out[out["series"] == "BTC/USDT"].reset_index(drop=True)
        eth = out[out["series"] == "ETH/USDT"].reset_index(drop=True)
        assert list(btc["chunk_id"]) == [0, 0, 1]
        assert list(eth["chunk_id"]) == [0, 0, 0]

    def test_has_gap_per_series(self):
        df = _toy_df(
            {
                "BTC/USDT": ["2024-01-01T00:00", "2024-01-01T05:00"],
                "ETH/USDT": ["2024-01-01T00:00", "2024-01-01T01:00"],
            }
        )
        out = annotate_time_structure(df)
        btc = out[out["series"] == "BTC/USDT"].sort_values("date").reset_index(drop=True)
        eth = out[out["series"] == "ETH/USDT"].sort_values("date").reset_index(drop=True)
        assert btc.iloc[1]["has_gap"]
        assert not eth.iloc[1]["has_gap"]

    def test_time_since_last_bar_minutes(self):
        df = _toy_df(
            {
                "BTC/USDT": [
                    "2024-01-01T00:00",
                    "2024-01-01T01:00",
                    "2024-01-01T04:30",
                ]
            }
        )
        out = annotate_time_structure(df).sort_values("date").reset_index(drop=True)
        assert pd.isna(out.iloc[0]["time_since_last_bar_minutes"])
        assert out.iloc[1]["time_since_last_bar_minutes"] == pytest.approx(60.0)
        assert out.iloc[2]["time_since_last_bar_minutes"] == pytest.approx(210.0)


# ───────────────────────────────────────────────────────────────
# rolling_by_chunk — критичный тест на отсутствие leakage через gap
# ───────────────────────────────────────────────────────────────


class TestRollingByChunk:
    def _mk(self, values: list[float], gaps_at: list[int]) -> pd.DataFrame:
        base = datetime(2024, 1, 1, tzinfo=UTC)
        ts = []
        cur = base
        for i in range(len(values)):
            # большой gap (10 часов) → новый chunk_id
            cur += timedelta(hours=10) if i in gaps_at else timedelta(hours=1)
            ts.append(cur)
        df = pd.DataFrame(
            {
                "series": ["BTC/USDT"] * len(values),
                "date": pd.to_datetime(ts, utc=True),
                "x": values,
            }
        )
        return annotate_time_structure(df)

    def test_rolling_does_not_cross_chunk_boundary(self):
        df = self._mk([1, 2, 3, 4, 5], gaps_at=[3])  # gap перед 4
        result = rolling_by_chunk(df, "x", window=3, agg="mean")

        # Ожидание: окна считаются отдельно в chunk=0 (1,2,3) и chunk=1 (4,5)
        # chunk=0: rolling mean = [1, 1.5, 2.0]
        # chunk=1: rolling mean = [4, 4.5]
        expected = [1.0, 1.5, 2.0, 4.0, 4.5]
        assert list(result) == pytest.approx(expected)

    def test_missing_chunk_col_raises(self):
        df = pd.DataFrame(
            {"series": ["X"], "date": [pd.Timestamp("2024-01-01", tz=UTC)], "x": [1.0]}
        )
        with pytest.raises(KeyError):
            rolling_by_chunk(df, "x", window=2)

    def test_unknown_agg_raises(self):
        df = self._mk([1, 2, 3], gaps_at=[])
        with pytest.raises(ValueError):
            rolling_by_chunk(df, "x", window=2, agg="median")


# ───────────────────────────────────────────────────────────────
# forward_fill_with_max_gap
# ───────────────────────────────────────────────────────────────


class TestForwardFillWithMaxGap:
    def test_basic_ffill_within_gap(self):
        df = pd.DataFrame(
            {
                "date": pd.to_datetime(
                    [
                        "2024-01-01T00:00",
                        "2024-01-01T01:00",
                        "2024-01-01T02:00",
                    ],
                    utc=True,
                ),
                "fear_greed_index": [50.0, np.nan, np.nan],
            }
        )
        out = forward_fill_with_max_gap(
            df,
            value_cols=["fear_greed_index"],
            max_gap=timedelta(days=2),
        )
        assert list(out["fear_greed_index"]) == [50.0, 50.0, 50.0]

    def test_stops_ffill_after_max_gap(self):
        df = pd.DataFrame(
            {
                "date": pd.to_datetime(
                    [
                        "2024-01-01T00:00",
                        "2024-01-03T00:00",  # 2 дня после последнего известного
                        "2024-01-04T00:00",  # 3 дня → > 2d лимита
                    ],
                    utc=True,
                ),
                "sent_score": [0.5, np.nan, np.nan],
            }
        )
        out = forward_fill_with_max_gap(
            df,
            value_cols=["sent_score"],
            max_gap=timedelta(days=2),
        )
        # Бар в 00:00 01-03 = 2 дня, это НЕ больше 2 дней → ffill
        # Бар в 00:00 01-04 = 3 дня > 2 дней → NaN
        assert out.iloc[0]["sent_score"] == 0.5
        assert out.iloc[1]["sent_score"] == 0.5
        assert pd.isna(out.iloc[2]["sent_score"])

    def test_group_col_isolates_series(self):
        df = pd.DataFrame(
            {
                "date": pd.to_datetime(
                    [
                        "2024-01-01",
                        "2024-01-02",
                        "2024-01-01",
                        "2024-01-02",
                    ],
                    utc=True,
                ),
                "series": ["BTC/USDT", "BTC/USDT", "ETH/USDT", "ETH/USDT"],
                "val": [1.0, np.nan, 5.0, np.nan],
            }
        )
        out = forward_fill_with_max_gap(
            df,
            value_cols=["val"],
            max_gap=timedelta(days=2),
            group_col="series",
        )
        btc = out[out["series"] == "BTC/USDT"].sort_values("date")
        eth = out[out["series"] == "ETH/USDT"].sort_values("date")
        assert list(btc["val"]) == [1.0, 1.0]
        assert list(eth["val"]) == [5.0, 5.0]

    def test_empty_df_returns_empty(self):
        df = pd.DataFrame(columns=["date", "x"])
        out = forward_fill_with_max_gap(df, value_cols=["x"])
        assert out.empty


# ───────────────────────────────────────────────────────────────
# Default constants sanity
# ───────────────────────────────────────────────────────────────


def test_default_thresholds_are_sensible():
    assert DEFAULT_GAP_THRESHOLD < DEFAULT_CHUNK_THRESHOLD, (
        "gap threshold должен быть < chunk threshold: "
        "gap = 'я заметил дыру', chunk = 'я разрезал историю'"
    )
