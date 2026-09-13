"""
Liquidation Feature Engineering.

Тесты для `FeatureEngineer.create_liquidation_features`. Проверяем:

* backward-compat: нет ``liq_*`` → no-op
* empty DF → empty
* Volume: 24h rolling sum, 7d MA, z-score, spike flag (>3× MA)
* Imbalance: 24h агрегированный по long/short sums, 6h MA,
  long_dominance (>0.50) / short_dominance (<-0.50)
* Velocity/Acceleration: diff(1)/diff(2) count
* Whale: avg_size, whale_share, whale_event (>$1M)
* Relative significance: liq_to_market_volume_ratio
* Composite cascade_risk_score ∈ [0,1], warning/critical flags
* Long/short squeeze directional flags
* Pipeline integration + regression guard
* NaN-safe: отсутствующие часы = 0 ликвидаций (после merge_asof NaN ok)
"""

from __future__ import annotations

from datetime import UTC

import numpy as np
import pandas as pd
import pytest

from crypto_analysis.ml_models.feature_engineering import FeatureEngineer
from tests.factories import hourly_skeleton as _skeleton

UTC = UTC


# ───────────────────────────────────────────────────────────────
# Helpers
# ───────────────────────────────────────────────────────────────


# ───────────────────────────────────────────────────────────────
# No liq columns → no-op
# ───────────────────────────────────────────────────────────────


class TestLiquidationNoop:
    def test_empty_df(self):
        fe = FeatureEngineer()
        assert fe.create_liquidation_features(pd.DataFrame()).empty

    def test_no_liq_cols(self):
        fe = FeatureEngineer()
        base = _skeleton()
        out = fe.create_liquidation_features(base)
        new_cols = set(out.columns) - set(base.columns)
        assert not any(c.startswith("liq_") for c in new_cols)

    def test_temp_columns_not_leaked(self):
        """Вспомогательные колонки (`_filled`, `__rolling_tmp__`) не
        должны оставаться в результате."""
        fe = FeatureEngineer()
        df = _skeleton(n_hours=48)
        df["liq_volume_usd_1h"] = np.random.default_rng(0).uniform(0, 1e5, 48)
        df["liq_count_1h"] = np.random.default_rng(1).integers(0, 20, 48).astype(float)
        out = fe.create_liquidation_features(df)
        assert "liq_volume_usd_1h_filled" not in out.columns
        assert "__rolling_tmp__" not in out.columns


# ───────────────────────────────────────────────────────────────
# Volume dynamics
# ───────────────────────────────────────────────────────────────


class TestVolumeDynamics:
    def test_24h_rolling_sum(self):
        fe = FeatureEngineer()
        n = 48
        df = _skeleton(n_hours=n)
        df["liq_volume_usd_1h"] = np.ones(n) * 1000.0
        out = fe.create_liquidation_features(df)
        # 24h sum на последнем баре = 24 * 1000 = 24000
        assert out["liq_volume_usd_24h"].iloc[-1] == pytest.approx(24000.0)

    def test_nan_bars_treated_as_zero(self):
        """NaN в `liq_volume_usd_1h` (нет ликвидаций в этот час) — должен
        учитываться как 0 в арифметике, без NaN-проникновения."""
        fe = FeatureEngineer()
        n = 48
        df = _skeleton(n_hours=n)
        base = np.ones(n) * 1000.0
        base[::3] = np.nan  # каждый 3-й час — нет данных
        df["liq_volume_usd_1h"] = base
        out = fe.create_liquidation_features(df)
        # Результат НЕ должен быть NaN-загрязнён
        assert out["liq_volume_usd_24h"].notna().all()

    def test_volume_spike_flag(self):
        fe = FeatureEngineer()
        n = 24 * 8  # 8 дней
        df = _skeleton(n_hours=n)
        base = np.full(n, 1000.0)
        base[-1] = 100_000.0  # spike 100× среднего
        df["liq_volume_usd_1h"] = base
        out = fe.create_liquidation_features(df)
        assert out["liq_volume_spike"].iloc[-1] == 1
        # Обычные часы — без spike
        assert out["liq_volume_spike"].iloc[48] == 0

    def test_z_score_positive_on_spike(self):
        fe = FeatureEngineer()
        n = 24 * 8
        df = _skeleton(n_hours=n)
        rng = np.random.default_rng(0)
        base = rng.uniform(500, 1500, n)
        base[-1] = 50_000.0
        df["liq_volume_usd_1h"] = base
        out = fe.create_liquidation_features(df)
        assert out["liq_volume_z_score_7d"].iloc[-1] > 5.0


# ───────────────────────────────────────────────────────────────
# Imbalance derivatives
# ───────────────────────────────────────────────────────────────


class TestImbalance:
    def test_24h_imbalance_from_long_short_sums(self):
        fe = FeatureEngineer()
        n = 48
        df = _skeleton(n_hours=n)
        # Per-hour: long=1000, short=500 → 24h: 24000/12000 → (24-12)/(24+12)=1/3
        df["liq_long_volume_usd_1h"] = 1000.0
        df["liq_short_volume_usd_1h"] = 500.0
        out = fe.create_liquidation_features(df)
        assert out["liq_imbalance_24h"].iloc[-1] == pytest.approx(
            1.0 / 3.0,
            rel=1e-6,
        )

    def test_dominance_flags(self):
        fe = FeatureEngineer()
        df = _skeleton(n_hours=5)
        df["liq_imbalance_1h"] = [0.70, 0.10, -0.70, -0.30, 0.55]
        out = fe.create_liquidation_features(df)
        assert list(out["liq_long_dominance"]) == [1, 0, 0, 0, 1]
        assert list(out["liq_short_dominance"]) == [0, 0, 1, 0, 0]

    def test_imbalance_6h_ma(self):
        fe = FeatureEngineer()
        df = _skeleton(n_hours=12)
        df["liq_imbalance_1h"] = [0.5] * 12
        out = fe.create_liquidation_features(df)
        assert out["liq_imbalance_ma_6h"].iloc[-1] == pytest.approx(0.5)


# ───────────────────────────────────────────────────────────────
# Velocity / acceleration
# ───────────────────────────────────────────────────────────────


class TestVelocity:
    def test_velocity_diff(self):
        fe = FeatureEngineer()
        df = _skeleton(n_hours=5)
        df["liq_count_1h"] = [0.0, 5.0, 12.0, 30.0, 20.0]
        out = fe.create_liquidation_features(df)
        np.testing.assert_array_equal(
            out["liq_velocity_1h"].to_numpy(),
            [np.nan, 5.0, 7.0, 18.0, -10.0],
        )

    def test_acceleration_second_diff(self):
        fe = FeatureEngineer()
        df = _skeleton(n_hours=5)
        df["liq_count_1h"] = [0.0, 5.0, 12.0, 30.0, 20.0]
        out = fe.create_liquidation_features(df)
        # acceleration = velocity.diff(1) → [NaN, NaN, 2, 11, -28]
        accel = out["liq_acceleration_1h"].to_numpy()
        assert np.isnan(accel[0]) and np.isnan(accel[1])
        assert accel[2] == pytest.approx(2.0)
        assert accel[3] == pytest.approx(11.0)
        assert accel[4] == pytest.approx(-28.0)


# ───────────────────────────────────────────────────────────────
# Whale markers
# ───────────────────────────────────────────────────────────────


class TestWhales:
    def test_avg_size(self):
        fe = FeatureEngineer()
        df = _skeleton(n_hours=3)
        df["liq_volume_usd_1h"] = [10_000.0, 0.0, 50_000.0]
        df["liq_count_1h"] = [5.0, 0.0, 2.0]
        out = fe.create_liquidation_features(df)
        np.testing.assert_allclose(
            out["liq_avg_size_usd_1h"].to_numpy(),
            [2000.0, 0.0, 25_000.0],
        )

    def test_whale_share(self):
        fe = FeatureEngineer()
        df = _skeleton(n_hours=3)
        df["liq_volume_usd_1h"] = [10_000.0, 0.0, 50_000.0]
        df["liq_max_single_usd_1h"] = [8000.0, 0.0, 45_000.0]
        out = fe.create_liquidation_features(df)
        np.testing.assert_allclose(
            out["liq_whale_share_1h"].to_numpy(),
            [0.80, 0.0, 0.90],  # 0 при 0/0 → fillna(0)
        )

    def test_whale_event_threshold(self):
        fe = FeatureEngineer()
        df = _skeleton(n_hours=4)
        # Нужна вспомогательная колонка, чтобы whale_share посчиталась;
        # берем разумные vol/max.
        df["liq_volume_usd_1h"] = [500_000.0, 2_000_000.0, 0.0, 5_000_000.0]
        df["liq_max_single_usd_1h"] = [500_000.0, 1_500_000.0, 0.0, 3_000_000.0]
        out = fe.create_liquidation_features(df)
        assert list(out["liq_whale_event_1h"]) == [0, 1, 0, 1]


# ───────────────────────────────────────────────────────────────
# Relative significance (vs market volume)
# ───────────────────────────────────────────────────────────────


class TestRelativeSignificance:
    def test_liq_to_market_ratio(self):
        fe = FeatureEngineer()
        df = _skeleton(n_hours=3)
        df["close_price"] = [100.0, 100.0, 100.0]
        df["volume"] = [1000.0, 1000.0, 1000.0]  # market USD = 100_000
        df["liq_volume_usd_1h"] = [10_000.0, 0.0, 50_000.0]
        out = fe.create_liquidation_features(df)
        np.testing.assert_allclose(
            out["liq_to_market_volume_ratio"].to_numpy(),
            [0.1, 0.0, 0.5],
        )


# ───────────────────────────────────────────────────────────────
# Composite cascade risk
# ───────────────────────────────────────────────────────────────


class TestCascadeRisk:
    def test_spike_with_directional_imbalance_and_whale_triggers_critical(self):
        fe = FeatureEngineer()
        n = 24 * 8
        df = _skeleton(n_hours=n)
        base = np.full(n, 1000.0)
        base[-1] = 200_000.0
        df["liq_volume_usd_1h"] = base
        df["liq_count_1h"] = [10.0] * (n - 1) + [150.0]
        df["liq_imbalance_1h"] = [0.0] * (n - 1) + [0.90]
        df["liq_max_single_usd_1h"] = [0.0] * (n - 1) + [2_000_000.0]
        out = fe.create_liquidation_features(df)
        assert out["liq_cascade_risk_score"].iloc[-1] > 0.75
        assert out["liq_cascade_critical"].iloc[-1] == 1
        assert out["liq_cascade_warning"].iloc[-1] == 1

    def test_calm_conditions_give_low_score(self):
        fe = FeatureEngineer()
        n = 24 * 8
        df = _skeleton(n_hours=n)
        df["liq_volume_usd_1h"] = np.full(n, 1000.0)
        df["liq_count_1h"] = np.full(n, 5.0)
        df["liq_imbalance_1h"] = np.zeros(n)
        df["liq_max_single_usd_1h"] = np.full(n, 100.0)
        out = fe.create_liquidation_features(df)
        assert out["liq_cascade_risk_score"].iloc[-1] < 0.30
        assert out["liq_cascade_warning"].iloc[-1] == 0
        assert out["liq_cascade_critical"].iloc[-1] == 0

    def test_score_clamped_in_unit_range(self):
        fe = FeatureEngineer()
        n = 24 * 8
        df = _skeleton(n_hours=n)
        df["liq_volume_usd_1h"] = np.full(n, 1e12)
        df["liq_count_1h"] = np.full(n, 1e6)
        df["liq_imbalance_1h"] = np.full(n, 1.0)
        df["liq_max_single_usd_1h"] = np.full(n, 1e12)
        out = fe.create_liquidation_features(df)
        s = out["liq_cascade_risk_score"].dropna()
        assert (s >= 0).all() and (s <= 1).all()


# ───────────────────────────────────────────────────────────────
# Directional squeeze
# ───────────────────────────────────────────────────────────────


class TestSqueezeDirectional:
    def test_long_squeeze_needs_imb_positive_and_vel_positive(self):
        fe = FeatureEngineer()
        df = _skeleton(n_hours=4)
        df["liq_count_1h"] = [10.0, 20.0, 5.0, 15.0]
        df["liq_imbalance_1h"] = [0.8, 0.8, 0.8, -0.8]
        out = fe.create_liquidation_features(df)
        # velocity: [NaN, +10, -15, +10]
        # row=0: vel=NaN → 0 (fillna)
        # row=1: vel=+10 & imb=+0.8 → long_squeeze=1
        # row=2: vel=-15 → 0
        # row=3: imb=-0.8 & vel=+10 → short_squeeze=1
        assert list(out["liq_long_squeeze_active"]) == [0, 1, 0, 0]
        assert list(out["liq_short_squeeze_active"]) == [0, 0, 0, 1]


# ───────────────────────────────────────────────────────────────
# Pipeline integration
# ───────────────────────────────────────────────────────────────


class TestFullPipelineIntegration:
    def test_engineer_features_calls_liq_block(self):
        fe = FeatureEngineer()
        n = 24 * 10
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
                "liq_volume_usd_1h": rng.uniform(0, 1e5, n),
                "liq_count_1h": rng.integers(0, 50, n).astype(float),
                "liq_long_volume_usd_1h": rng.uniform(0, 5e4, n),
                "liq_short_volume_usd_1h": rng.uniform(0, 5e4, n),
                "liq_imbalance_1h": rng.uniform(-1, 1, n),
                "liq_max_single_usd_1h": rng.uniform(0, 1e6, n),
            }
        )
        out = fe.engineer_features(df)
        for col in (
            "liq_volume_usd_24h",
            "liq_volume_usd_ma_7d",
            "liq_volume_z_score_7d",
            "liq_volume_spike",
            "liq_imbalance_24h",
            "liq_imbalance_ma_6h",
            "liq_long_dominance",
            "liq_short_dominance",
            "liq_velocity_1h",
            "liq_acceleration_1h",
            "liq_avg_size_usd_1h",
            "liq_whale_share_1h",
            "liq_whale_event_1h",
            "liq_to_market_volume_ratio",
            "liq_cascade_risk_score",
            "liq_cascade_warning",
            "liq_cascade_critical",
            "liq_long_squeeze_active",
            "liq_short_squeeze_active",
        ):
            assert col in out.columns, f"Missing: {col}"

    def test_pipeline_without_liq_works(self):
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
        assert not any(c.startswith("liq_") for c in out.columns)


# ───────────────────────────────────────────────────────────────
# Look-ahead: значение бара не зависит от будущих баров
# ───────────────────────────────────────────────────────────────


class TestLookAhead:
    """Самый длинный rolling здесь — 7d (168 баров), и ровно он опаснее всего.

    Инвариант: значение в баре k, посчитанное на истории до k, обязано
    совпасть со значением в баре k, посчитанным на полной истории.
    """

    def _liq_frame(self, n: int) -> pd.DataFrame:
        rng = np.random.default_rng(11)
        df = _skeleton(n_hours=n)
        df["liq_volume_usd_1h"] = rng.uniform(0.0, 1e5, n)
        df["liq_count_1h"] = rng.integers(0, 20, n).astype(float)
        df["liq_long_volume_usd_1h"] = rng.uniform(0.0, 6e4, n)
        df["liq_short_volume_usd_1h"] = rng.uniform(0.0, 6e4, n)
        df["liq_max_single_usd_1h"] = rng.uniform(0.0, 2e6, n)
        return df

    def test_value_stable_when_future_appended(self):
        fe = FeatureEngineer()
        n, cut = 24 * 30, 24 * 20
        full = fe.create_liquidation_features(self._liq_frame(n))
        partial = fe.create_liquidation_features(self._liq_frame(n).iloc[: cut + 1].copy())

        checked = [
            c
            for c in ("liq_volume_usd_24h", "liq_volume_ma_7d", "liq_cascade_risk_score")
            if c in full.columns
        ]
        assert checked, "не нашли ни одной rolling-колонки — тест потерял смысл"
        for c in checked:
            assert np.isclose(
                float(full[c].iloc[cut]),
                float(partial[c].iloc[cut]),
                atol=1e-9,
                equal_nan=True,
            ), c
