"""
Funding Rate Feature Engineering.

Тесты для `FeatureEngineer.create_funding_features`. Покрываем:

* backward-compat: нет `funding_rate` → no-op
* empty DF → empty
* `funding_rate_direction`: signs ∈ {-1, 0, +1}
* `funding_rate_z_score_7d`: chunk-aware, NaN при недостаточной истории
* `funding_rate_streak`: signed, resets on sign-flip / chunk / series
* `funding_expected_cost_24h` / `_36h`: точные коэффициенты 3.0 и 4.5
* `funding_crowding_long` / `_short`: extreme thresholds ±0.01%
* `funding_payment_imminent`: hour ∈ {0, 8, 16} UTC
* `funding_signal_score` ∈ [-1, +1]: contrarian (positive funding → негатив)
* ❌ `funding_carry_edge` отсутствует (явный запрет Phase 2.3)
* Pipeline integration через `engineer_features`
"""

from __future__ import annotations

import logging
from datetime import UTC

import numpy as np
import pandas as pd
import pytest

from crypto_analysis.ml_models.feature_engineering import FeatureEngineer
from tests.factories import hourly_skeleton as _skeleton

UTC = UTC


# ───────────────────────────────────────────────────────────────
# No-op / backward-compat
# ───────────────────────────────────────────────────────────────


class TestFundingNoop:
    def test_empty_df(self):
        fe = FeatureEngineer()
        assert fe.create_funding_features(pd.DataFrame()).empty

    def test_no_funding_rate_col(self):
        fe = FeatureEngineer()
        base = _skeleton(336)
        out = fe.create_funding_features(base)
        new_cols = set(out.columns) - set(base.columns)
        assert not any(c.startswith("funding_") for c in new_cols)

    def test_carry_edge_explicitly_absent(self):
        """Phase 2.3 запрещает carry — `funding_carry_edge` должен
        отсутствовать в любом случае."""
        fe = FeatureEngineer()
        df = _skeleton(n_hours=200)
        df["funding_rate"] = 0.0001
        out = fe.create_funding_features(df)
        assert "funding_carry_edge" not in out.columns


# ───────────────────────────────────────────────────────────────
# Direction
# ───────────────────────────────────────────────────────────────


class TestDirection:
    def test_signs_correct(self):
        fe = FeatureEngineer()
        df = _skeleton(n_hours=4)
        df["funding_rate"] = [0.0001, -0.00005, 0.0, 0.001]
        out = fe.create_funding_features(df)
        assert list(out["funding_rate_direction"]) == [1, -1, 0, 1]


# ───────────────────────────────────────────────────────────────
# Z-score (7d / 168h)
# ───────────────────────────────────────────────────────────────


class TestZScore7d:
    def test_constant_funding_z_zero_or_nan(self):
        """Постоянный funding → std=0 → z = NaN (не делим на ноль)."""
        fe = FeatureEngineer()
        n = 24 * 10  # 10 дней
        df = _skeleton(n_hours=n)
        df["funding_rate"] = 0.0001
        out = fe.create_funding_features(df)
        # На последнем баре std=0 → z = NaN (replace 0→NaN сделан явно)
        assert pd.isna(out["funding_rate_z_score_7d"].iloc[-1])

    def test_spike_at_end_gives_high_z(self):
        fe = FeatureEngineer()
        n = 24 * 10
        df = _skeleton(n_hours=n)
        rng = np.random.default_rng(42)
        df["funding_rate"] = rng.normal(0.0001, 0.00005, n)
        df.loc[df.index[-1], "funding_rate"] = 0.005  # 50× обычного
        out = fe.create_funding_features(df)
        assert out["funding_rate_z_score_7d"].iloc[-1] > 5.0

    def test_chunk_aware_warmup(self):
        """После пересечения chunk_id z-score не должен тащить
        статистику из прошлого chunk: первые баров window // 3
        нового chunk будут NaN (min_periods)."""
        fe = FeatureEngineer()
        n = 24 * 14
        df = _skeleton(n_hours=n)
        df["funding_rate"] = 0.0001
        # Имитируем gap: первая половина — chunk_id=0, вторая — chunk_id=1
        df["chunk_id"] = ([0] * (n // 2)) + ([1] * (n - n // 2))
        out = fe.create_funding_features(df)
        # Первый бар нового chunk — точно NaN (history pust)
        boundary_idx = n // 2
        assert pd.isna(out["funding_rate_z_score_7d"].iloc[boundary_idx])


# ───────────────────────────────────────────────────────────────
# Streak
# ───────────────────────────────────────────────────────────────


class TestStreak:
    def test_signed_consecutive(self):
        fe = FeatureEngineer()
        df = _skeleton(n_hours=6)
        df["funding_rate"] = [0.0001, 0.0001, 0.0001, -0.0001, -0.0001, 0.0001]
        out = fe.create_funding_features(df)
        # Streak: +1, +2, +3, -1, -2, +1
        assert list(out["funding_rate_streak"]) == [1, 2, 3, -1, -2, 1]

    def test_zero_funding_breaks_streak(self):
        fe = FeatureEngineer()
        df = _skeleton(n_hours=5)
        df["funding_rate"] = [0.0001, 0.0001, 0.0, 0.0001, 0.0001]
        out = fe.create_funding_features(df)
        # 0 имеет sign=0 → отдельный run; +1,+2 (чередующийся sign sequence)
        # +0.0001 → sign=+1, streak=1
        # +0.0001 → sign=+1, streak=2
        # 0       → sign=0 (break),  streak=1*0=0
        # +0.0001 → sign=+1, streak=1
        # +0.0001 → sign=+1, streak=2
        assert list(out["funding_rate_streak"]) == [1, 2, 0, 1, 2]

    def test_streak_resets_on_chunk_boundary(self):
        fe = FeatureEngineer()
        df = _skeleton(n_hours=6)
        df["funding_rate"] = [0.0001] * 6
        df["chunk_id"] = [0, 0, 0, 1, 1, 1]
        out = fe.create_funding_features(df)
        # Без chunk_id: 1,2,3,4,5,6
        # С chunk_id: 1,2,3, [reset] 1,2,3
        assert list(out["funding_rate_streak"]) == [1, 2, 3, 1, 2, 3]

    def test_streak_resets_on_series_boundary(self):
        fe = FeatureEngineer()
        df1 = _skeleton(n_hours=3, series="BTC/USDT")
        df2 = _skeleton(n_hours=3, series="ETH/USDT")
        df = pd.concat([df1, df2], ignore_index=True)
        df["funding_rate"] = [0.0001] * 6
        out = fe.create_funding_features(df)
        # 1,2,3, [reset на series] 1,2,3
        assert list(out["funding_rate_streak"]) == [1, 2, 3, 1, 2, 3]


# ───────────────────────────────────────────────────────────────
# Expected cost projections
# ───────────────────────────────────────────────────────────────


class TestExpectedCost:
    def test_24h_factor(self):
        fe = FeatureEngineer()
        df = _skeleton(n_hours=3)
        df["funding_rate"] = [0.0001, 0.0002, -0.0001]
        out = fe.create_funding_features(df)
        np.testing.assert_allclose(
            out["funding_expected_cost_24h"].to_numpy(),
            [0.0001 * 3.0, 0.0002 * 3.0, -0.0001 * 3.0],
            rtol=1e-12,
        )

    def test_36h_factor(self):
        fe = FeatureEngineer()
        df = _skeleton(n_hours=2)
        df["funding_rate"] = [0.0001, 0.0002]
        out = fe.create_funding_features(df)
        np.testing.assert_allclose(
            out["funding_expected_cost_36h"].to_numpy(),
            [0.0001 * 4.5, 0.0002 * 4.5],
            rtol=1e-12,
        )


# ───────────────────────────────────────────────────────────────
# Crowding flags (refined)
# ───────────────────────────────────────────────────────────────


class TestCrowding:
    def test_long_crowded_at_threshold(self):
        fe = FeatureEngineer()
        df = _skeleton(n_hours=5)
        # threshold = 0.0001 (strict >)
        df["funding_rate"] = [0.0, 0.00005, 0.0001, 0.00015, 0.001]
        out = fe.create_funding_features(df)
        assert list(out["funding_crowding_long"]) == [0, 0, 0, 1, 1]
        assert list(out["funding_crowding_short"]) == [0, 0, 0, 0, 0]

    def test_short_crowded_at_negative(self):
        fe = FeatureEngineer()
        df = _skeleton(n_hours=4)
        df["funding_rate"] = [0.0, -0.0001, -0.00015, -0.001]
        out = fe.create_funding_features(df)
        assert list(out["funding_crowding_short"]) == [0, 0, 1, 1]
        assert list(out["funding_crowding_long"]) == [0, 0, 0, 0]


# ───────────────────────────────────────────────────────────────
# Payment imminent flag
# ───────────────────────────────────────────────────────────────


class TestPaymentImminent:
    def test_flags_at_cutoff_hours(self):
        fe = FeatureEngineer()
        # Покрытие сутки часов 0..23
        df = pd.DataFrame(
            {
                "series": ["BTC/USDT"] * 24,
                "date": pd.date_range("2024-01-01", periods=24, freq="h", tz=UTC),
                "close_price": np.linspace(100, 200, 24),
                "funding_rate": [0.0001] * 24,
            }
        )
        out = fe.create_funding_features(df)
        flagged = out.loc[out["funding_payment_imminent"] == 1, "date"].dt.hour
        assert set(flagged.tolist()) == {0, 8, 16}

    def test_no_date_column_still_creates_flag(self):
        """Без `date` колонка всё равно есть и равна нулю.

        Раньше при отсутствии/непарсибельности `date` признак молча
        не создавался — схема X расходилась между обучением и инференсом,
        а `DataTransformer` добивал дырку нулём уже без предупреждения.
        """
        fe = FeatureEngineer()
        df = pd.DataFrame({"funding_rate": [0.0001, 0.0002, 0.0]})
        out = fe.create_funding_features(df)
        assert "funding_payment_imminent" in out.columns
        assert list(out["funding_payment_imminent"]) == [0, 0, 0]

    def test_unparsable_date_keeps_flag_and_warns(self, caplog):
        """Неразбираемая `date` → колонка есть (нули) + WARNING в лог."""
        fe = FeatureEngineer()
        df = pd.DataFrame(
            {
                "series": ["BTC/USDT"] * 3,
                "date": ["не дата", "тоже не дата", "и не дата"],
                "close_price": [100.0, 101.0, 102.0],
                "funding_rate": [0.0001, 0.0002, 0.0],
            }
        )
        with caplog.at_level(logging.WARNING):
            out = fe.create_funding_features(df)
        assert "funding_payment_imminent" in out.columns
        assert list(out["funding_payment_imminent"]) == [0, 0, 0]
        assert any("funding_payment_imminent" in r.message for r in caplog.records), (
            "ожидали warning про неразобранную дату вместо молчаливого except"
        )


# ───────────────────────────────────────────────────────────────
# Composite signal score
# ───────────────────────────────────────────────────────────────


class TestSignalScore:
    def test_contrarian_sign(self):
        """Положительный funding → score < 0 (longs crowded, contrarian)."""
        fe = FeatureEngineer()
        df = _skeleton(n_hours=4)
        df["funding_rate"] = [0.0, 0.0005, -0.0005, 0.001]
        out = fe.create_funding_features(df)
        s = out["funding_signal_score"].to_numpy()
        assert s[0] == pytest.approx(0.0, abs=1e-9)
        assert s[1] < 0
        assert s[2] > 0
        assert s[3] < s[1]  # сильнее positive funding → сильнее негатив

    def test_score_clamped_unit_range(self):
        fe = FeatureEngineer()
        df = _skeleton(n_hours=3)
        df["funding_rate"] = [10.0, -10.0, 1.0]  # абсурдные значения
        out = fe.create_funding_features(df)
        s = out["funding_signal_score"]
        assert (s >= -1.0).all() and (s <= 1.0).all()


# ───────────────────────────────────────────────────────────────
# Pipeline integration
# ───────────────────────────────────────────────────────────────


class TestPipelineIntegration:
    def test_engineer_features_produces_phase_2_2_columns(self):
        fe = FeatureEngineer()
        n = 24 * 14
        rng = np.random.default_rng(0)
        df = pd.DataFrame(
            {
                "series": ["BTC/USDT"] * n,
                "date": pd.date_range("2024-01-01", periods=n, freq="h", tz=UTC),
                "open_price": np.linspace(100, 200, n),
                "high_price": np.linspace(101, 201, n),
                "low_price": np.linspace(99, 199, n),
                "close_price": np.linspace(100, 200, n),
                "volume": np.full(n, 1000.0),
                "funding_rate": rng.normal(0.0001, 0.00005, n),
            }
        )
        out = fe.engineer_features(df)
        for col in (
            "funding_rate_direction",
            "funding_rate_z_score_7d",
            "funding_rate_streak",
            "funding_expected_cost_24h",
            "funding_expected_cost_36h",
            "funding_crowding_long",
            "funding_crowding_short",
            "funding_payment_imminent",
            "funding_signal_score",
        ):
            assert col in out.columns, f"Missing Phase 2.2 column: {col}"

    def test_pipeline_without_funding_works(self):
        fe = FeatureEngineer()
        n = 200
        df = pd.DataFrame(
            {
                "series": ["BTC/USDT"] * n,
                "date": pd.date_range("2024-01-01", periods=n, freq="h", tz=UTC),
                "open_price": np.linspace(100, 200, n),
                "high_price": np.linspace(101, 201, n),
                "low_price": np.linspace(99, 199, n),
                "close_price": np.linspace(100, 200, n),
                "volume": np.full(n, 1000.0),
            }
        )
        out = fe.engineer_features(df)
        # Базовые funding-фичи (создаются _только_ при наличии funding_rate)
        # должны отсутствовать.
        new_funding_2_2 = [
            "funding_rate_direction",
            "funding_rate_z_score_7d",
            "funding_rate_streak",
            "funding_expected_cost_24h",
            "funding_expected_cost_36h",
            "funding_crowding_long",
            "funding_crowding_short",
            "funding_signal_score",
        ]
        for c in new_funding_2_2:
            assert c not in out.columns, (
                f"Phase 2.2 funding feature {c} leaked without funding_rate"
            )
