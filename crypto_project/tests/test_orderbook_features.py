"""
Order Book Microstructure Feature Engineering.

Тесты для `FeatureEngineer.create_orderbook_features`. Проверяем:

* backward-compat: нет ``ob_*`` колонок → no-op
* empty DF → empty
* spread: MA 24h, z-score, high-spread flag (>5 bps)
* imbalance top1/5/10: MA 6h, velocity 1h diff, extreme bid/ask,
  sign-flip detector
* microprice bias: MA 6h, z-score 24h
* depth: total_depth, change 1h/24h, draining flag (<-20% за 6h)
* depth imbalance total = (bid-ask)/(bid+ask), edge-case total=0
* wall detection: max_single > 5× avg level
* composite pressure score ∈ [-1,+1]: bullish >0.3, bearish <-0.3,
  partial components
* engineer_features pipeline integration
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
# Noop / guards
# ───────────────────────────────────────────────────────────────


class TestOrderbookNoop:
    def test_empty_df(self):
        fe = FeatureEngineer()
        assert fe.create_orderbook_features(pd.DataFrame()).empty

    def test_no_ob_cols(self):
        fe = FeatureEngineer()
        base = _skeleton()
        out = fe.create_orderbook_features(base)
        new_cols = set(out.columns) - set(base.columns)
        assert not any(c.startswith("ob_") for c in new_cols)


# ───────────────────────────────────────────────────────────────
# Spread dynamics
# ───────────────────────────────────────────────────────────────


class TestSpreadDynamics:
    def test_spread_ma_and_z_score(self):
        fe = FeatureEngineer()
        n = 48
        df = _skeleton(n_hours=n)
        base = np.full(n, 2.0)
        base[-3:] = 10.0  # резкий спайк
        df["ob_spread_bps"] = base
        out = fe.create_orderbook_features(df)
        assert "ob_spread_bps_ma_24h" in out.columns
        # z-score на хвосте положительный и большой
        assert out["ob_spread_bps_z_score_24h"].iloc[-1] > 2.0

    def test_spread_high_flag(self):
        fe = FeatureEngineer()
        df = _skeleton(n_hours=6)
        df["ob_spread_bps"] = [1.0, 2.0, 5.5, 8.0, 3.0, 12.0]
        out = fe.create_orderbook_features(df)
        assert list(out["ob_spread_bps_high"]) == [0, 0, 1, 1, 0, 1]


# ───────────────────────────────────────────────────────────────
# Imbalance derivatives
# ───────────────────────────────────────────────────────────────


class TestImbalance:
    def test_imbalance_top5_derivatives(self):
        fe = FeatureEngineer()
        n = 24
        df = _skeleton(n_hours=n)
        df["ob_imbalance_top5"] = np.linspace(-0.5, 0.5, n)
        out = fe.create_orderbook_features(df)
        for col in (
            "ob_imbalance_top5_ma_6h",
            "ob_imbalance_top5_velocity",
            "ob_imbalance_top5_extreme_bid",
            "ob_imbalance_top5_extreme_ask",
            "ob_imbalance_top5_sign_flip",
        ):
            assert col in out.columns

    def test_extreme_bid_flag(self):
        fe = FeatureEngineer()
        df = _skeleton(n_hours=5)
        df["ob_imbalance_top1"] = [-0.40, -0.20, 0.10, 0.35, 0.60]
        out = fe.create_orderbook_features(df)
        assert list(out["ob_imbalance_top1_extreme_bid"]) == [0, 0, 0, 1, 1]
        assert list(out["ob_imbalance_top1_extreme_ask"]) == [1, 0, 0, 0, 0]

    def test_sign_flip_detector(self):
        fe = FeatureEngineer()
        df = _skeleton(n_hours=6)
        df["ob_imbalance_top5"] = [0.2, 0.1, -0.15, -0.2, 0.3, -0.1]
        out = fe.create_orderbook_features(df)
        # row=0: prev=NaN → 0
        # row=1: 0.1 & 0.2 — оба > 0 → 0
        # row=2: -0.15 & 0.1 → flip (+→-) = 1
        # row=3: -0.2 & -0.15 → оба <0 → 0
        # row=4: 0.3 & -0.2 → flip (-→+) = 1
        # row=5: -0.1 & 0.3 → flip (+→-) = 1
        assert list(out["ob_imbalance_top5_sign_flip"]) == [0, 0, 1, 0, 1, 1]

    def test_multiple_levels(self):
        fe = FeatureEngineer()
        n = 12
        df = _skeleton(n_hours=n)
        df["ob_imbalance_top1"] = np.linspace(-0.5, 0.5, n)
        df["ob_imbalance_top5"] = np.linspace(-0.4, 0.4, n)
        df["ob_imbalance_top10"] = np.linspace(-0.3, 0.3, n)
        out = fe.create_orderbook_features(df)
        for lvl in (1, 5, 10):
            assert f"ob_imbalance_top{lvl}_ma_6h" in out.columns
            assert f"ob_imbalance_top{lvl}_velocity" in out.columns


# ───────────────────────────────────────────────────────────────
# Microprice bias
# ───────────────────────────────────────────────────────────────


class TestMicroprice:
    def test_microprice_z_score(self):
        fe = FeatureEngineer()
        n = 48
        df = _skeleton(n_hours=n)
        base = np.zeros(n)
        base[-3:] = 0.005
        df["ob_microprice_bias"] = base
        out = fe.create_orderbook_features(df)
        assert "ob_microprice_bias_ma_6h" in out.columns
        assert out["ob_microprice_bias_z_score_24h"].iloc[-1] > 2.0


# ───────────────────────────────────────────────────────────────
# Depth dynamics
# ───────────────────────────────────────────────────────────────


class TestDepthDynamics:
    def test_total_depth_sum(self):
        fe = FeatureEngineer()
        df = _skeleton(n_hours=4)
        df["ob_total_bid_depth"] = [1000.0] * 4
        df["ob_total_ask_depth"] = [800.0] * 4
        out = fe.create_orderbook_features(df)
        assert (out["ob_total_depth"] == 1800.0).all()

    def test_depth_change_1h(self):
        fe = FeatureEngineer()
        df = _skeleton(n_hours=3)
        df["ob_total_bid_depth"] = [1000.0, 1100.0, 1000.0]
        df["ob_total_ask_depth"] = [1000.0, 1100.0, 1000.0]
        out = fe.create_orderbook_features(df)
        # +10% затем -9.09%
        assert out["ob_total_depth_change_1h"].iloc[1] == pytest.approx(0.10, rel=1e-6)
        assert out["ob_total_depth_change_1h"].iloc[2] == pytest.approx(-0.0909, abs=0.001)

    def test_depth_draining_flag(self):
        fe = FeatureEngineer()
        n = 10
        df = _skeleton(n_hours=n)
        # Первые 6h высокая ликвидность, потом падение >20%
        bid = [1000.0] * 6 + [600.0] * 4
        ask = [1000.0] * 6 + [600.0] * 4
        df["ob_total_bid_depth"] = bid
        df["ob_total_ask_depth"] = ask
        out = fe.create_orderbook_features(df)
        # На индексе 6: total сейчас 1200, 6h назад 2000 → change = -40% → draining=1
        assert out["ob_depth_draining"].iloc[6] == 1

    def test_depth_imbalance_total(self):
        fe = FeatureEngineer()
        df = _skeleton(n_hours=3)
        df["ob_total_bid_depth"] = [1500.0, 500.0, 1000.0]
        df["ob_total_ask_depth"] = [500.0, 1500.0, 1000.0]
        out = fe.create_orderbook_features(df)
        np.testing.assert_allclose(
            out["ob_depth_imbalance_total"].to_numpy(),
            [0.5, -0.5, 0.0],
        )

    def test_zero_total_depth_is_nan(self):
        fe = FeatureEngineer()
        df = _skeleton(n_hours=2)
        df["ob_total_bid_depth"] = [0.0, 0.0]
        df["ob_total_ask_depth"] = [0.0, 0.0]
        out = fe.create_orderbook_features(df)
        assert out["ob_depth_imbalance_total"].isna().all()


# ───────────────────────────────────────────────────────────────
# Wall detection
# ───────────────────────────────────────────────────────────────


class TestWalls:
    def test_wall_bid_detected(self):
        fe = FeatureEngineer()
        df = _skeleton(n_hours=3)
        # avg level = 1000/50 = 20; max_single 200 → 10× → wall
        df["ob_total_bid_depth"] = [1000.0, 1000.0, 1000.0]
        df["ob_total_ask_depth"] = [1000.0, 1000.0, 1000.0]
        df["ob_max_single_bid"] = [10.0, 150.0, 200.0]
        df["ob_max_single_ask"] = [10.0, 10.0, 50.0]
        out = fe.create_orderbook_features(df)
        # bid: threshold = 20 * 5 = 100. row=0: 10 → 0. row=1: 150 → 1. row=2: 200 → 1.
        assert list(out["ob_wall_bid"]) == [0, 1, 1]
        # ask: threshold = 100. Все < 100 → 0.
        assert list(out["ob_wall_ask"]) == [0, 0, 0]

    def test_wall_safe_when_depth_zero(self):
        """Если total_depth=0 → avg=0, деление даёт inf/NaN — флаг должен быть 0, без падения."""
        fe = FeatureEngineer()
        df = _skeleton(n_hours=2)
        df["ob_total_bid_depth"] = [0.0, 0.0]
        df["ob_total_ask_depth"] = [0.0, 0.0]
        df["ob_max_single_bid"] = [100.0, 100.0]
        df["ob_max_single_ask"] = [100.0, 100.0]
        out = fe.create_orderbook_features(df)
        assert list(out["ob_wall_bid"]) == [0, 0]
        assert list(out["ob_wall_ask"]) == [0, 0]


# ───────────────────────────────────────────────────────────────
# Composite pressure score
# ───────────────────────────────────────────────────────────────


class TestPressureScore:
    def test_strong_bid_pressure_is_bullish(self):
        fe = FeatureEngineer()
        n = 3
        df = _skeleton(n_hours=n)
        df["ob_imbalance_top1"] = [0.8] * n
        df["ob_imbalance_top5"] = [0.7] * n
        df["ob_imbalance_top10"] = [0.6] * n
        df["ob_microprice_bias"] = [0.005] * n
        df["ob_total_bid_depth"] = [1500.0] * n
        df["ob_total_ask_depth"] = [500.0] * n
        out = fe.create_orderbook_features(df)
        assert out["ob_pressure_score"].iloc[-1] > 0.30
        assert out["ob_bullish_pressure"].iloc[-1] == 1
        assert out["ob_bearish_pressure"].iloc[-1] == 0

    def test_strong_ask_pressure_is_bearish(self):
        fe = FeatureEngineer()
        n = 3
        df = _skeleton(n_hours=n)
        df["ob_imbalance_top1"] = [-0.8] * n
        df["ob_imbalance_top5"] = [-0.7] * n
        df["ob_imbalance_top10"] = [-0.6] * n
        df["ob_microprice_bias"] = [-0.005] * n
        df["ob_total_bid_depth"] = [500.0] * n
        df["ob_total_ask_depth"] = [1500.0] * n
        out = fe.create_orderbook_features(df)
        assert out["ob_pressure_score"].iloc[-1] < -0.30
        assert out["ob_bearish_pressure"].iloc[-1] == 1
        assert out["ob_bullish_pressure"].iloc[-1] == 0

    def test_score_clamped(self):
        fe = FeatureEngineer()
        df = _skeleton(n_hours=3)
        df["ob_imbalance_top1"] = [2.0, -2.0, 0.0]  # должны clamp'нуться в ±1
        out = fe.create_orderbook_features(df)
        # clamp + единственный компонент → score ∈ [-1, +1]
        assert out["ob_pressure_score"].abs().max() <= 1.0 + 1e-9

    def test_partial_components(self):
        """Если только microprice_bias — score всё равно считается."""
        fe = FeatureEngineer()
        df = _skeleton(n_hours=3)
        df["ob_microprice_bias"] = [0.01, 0.01, 0.01]
        out = fe.create_orderbook_features(df)
        assert "ob_pressure_score" in out.columns
        assert out["ob_pressure_score"].iloc[-1] > 0


# ───────────────────────────────────────────────────────────────
# Pipeline integration
# ───────────────────────────────────────────────────────────────


class TestFullPipelineIntegration:
    def test_engineer_features_calls_orderbook_block(self):
        fe = FeatureEngineer()
        n = 24 * 10
        df = pd.DataFrame(
            {
                "series": ["BTC/USDT"] * n,
                "date": pd.date_range("2024-01-01", periods=n, freq="h", tz=UTC),
                "open_price": np.linspace(100, 200, n),
                "high_price": np.linspace(101, 201, n),
                "low_price": np.linspace(99, 199, n),
                "close_price": np.linspace(100, 200, n),
                "volume": np.ones(n) * 1000,
                "ob_spread_bps": np.full(n, 2.0),
                "ob_imbalance_top1": np.random.default_rng(0).uniform(-1, 1, n),
                "ob_imbalance_top5": np.random.default_rng(1).uniform(-1, 1, n),
                "ob_microprice_bias": np.random.default_rng(2).uniform(-0.01, 0.01, n),
                "ob_total_bid_depth": np.full(n, 1000.0),
                "ob_total_ask_depth": np.full(n, 1000.0),
                "ob_max_single_bid": np.full(n, 150.0),
                "ob_max_single_ask": np.full(n, 150.0),
            }
        )
        out = fe.engineer_features(df)
        for col in (
            "ob_spread_bps_ma_24h",
            "ob_spread_bps_z_score_24h",
            "ob_imbalance_top1_velocity",
            "ob_imbalance_top5_sign_flip",
            "ob_microprice_bias_z_score_24h",
            "ob_total_depth",
            "ob_depth_imbalance_total",
            "ob_wall_bid",
            "ob_pressure_score",
            "ob_bullish_pressure",
        ):
            assert col in out.columns, f"Missing: {col}"

    def test_pipeline_without_ob_works(self):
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
                "volume": np.ones(n) * 1000,
            }
        )
        out = fe.engineer_features(df)
        assert not any(c.startswith("ob_") for c in out.columns)


# ───────────────────────────────────────────────────────────────
# Look-ahead
# ───────────────────────────────────────────────────────────────


class TestLookAhead:
    def _ob_frame(self, n: int) -> pd.DataFrame:
        rng = np.random.default_rng(12)
        df = _skeleton(n_hours=n)
        df["ob_spread_bps"] = rng.uniform(0.5, 5.0, n)
        df["ob_imbalance_top1"] = rng.uniform(-0.5, 0.5, n)
        df["ob_imbalance_top5"] = rng.uniform(-0.4, 0.4, n)
        df["ob_imbalance_top10"] = rng.uniform(-0.3, 0.3, n)
        df["ob_microprice_bias"] = rng.uniform(-0.01, 0.01, n)
        df["ob_total_bid_depth"] = rng.uniform(500.0, 1500.0, n)
        df["ob_total_ask_depth"] = rng.uniform(500.0, 1500.0, n)
        return df

    def test_value_stable_when_future_appended(self):
        fe = FeatureEngineer()
        n, cut = 24 * 20, 24 * 12
        full = fe.create_orderbook_features(self._ob_frame(n))
        partial = fe.create_orderbook_features(self._ob_frame(n).iloc[: cut + 1].copy())

        rolling_cols = [
            c for c in full.columns if c.startswith("ob_") and ("_ma_" in c or "_z_score_" in c)
        ]
        assert rolling_cols, "не нашли ни одной rolling-колонки — тест потерял смысл"
        for c in rolling_cols:
            assert np.isclose(
                float(full[c].iloc[cut]),
                float(partial[c].iloc[cut]),
                atol=1e-9,
                equal_nan=True,
            ), c
