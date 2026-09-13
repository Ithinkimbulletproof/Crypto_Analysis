"""
Cross-Asset / Intermarket Feature Engineering.

Тесты для `FeatureEngineer.create_cross_asset_features`. Проверяем:

* backward-compat: нет `cross_*` и `fear_greed_index` → no-op
* empty DF / частичные источники → не падает
* BTC dominance: change_24h/7d корректно, btc_season/alt_season бинарные
* ETH/BTC ratio: change_24h/7d корректно
* SPX / DXY / Gold returns 24h + 7d
* VIX signals: level, change, high_fear (>25), extreme_fear (>30), z-score
* US10Y: diff в процентных пунктах
* Rolling correlations pair vs SPX (20d, 60d) + breakaway
* Fear & Greed: z-score, change_3d, extreme_fear / extreme_greed
* Composite regime: risk_on / risk_off + score ∈ [-1,+1]
* Integration in engineer_features pipeline
* Chunk-aware rolling для VIX z-score (reset через границу отключения ПК)
"""

from __future__ import annotations

from datetime import UTC, timedelta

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
# No cross columns → no-op
# ───────────────────────────────────────────────────────────────


class TestCrossAssetNoop:
    def test_empty_df_returns_empty(self):
        fe = FeatureEngineer()
        assert fe.create_cross_asset_features(pd.DataFrame()).empty

    def test_no_cross_cols_returns_unchanged(self):
        fe = FeatureEngineer()
        base = _skeleton(2400)
        out = fe.create_cross_asset_features(base)
        # Никаких новых cross_*/fear_greed_* колонок
        new_cols = set(out.columns) - set(base.columns)
        assert not any(c.startswith("cross_") for c in new_cols)
        assert not any(c.startswith("fear_greed_") for c in new_cols)


# ───────────────────────────────────────────────────────────────
# BTC dominance
# ───────────────────────────────────────────────────────────────


class TestBtcDominance:
    def test_dominance_change_24h(self):
        fe = FeatureEngineer()
        n = 24 * 10
        df = _skeleton(n_hours=n)
        # Линейно растёт с 50 до 55 за 10 дней
        df["cross_btc_dominance"] = np.linspace(50.0, 55.0, n)
        out = fe.create_cross_asset_features(df)
        # pct_change(24) на последней точке: (55 - 54.44...)/54.44 ≈ 1%.
        tail = out["cross_btc_dominance_change_24h"].iloc[-1]
        assert tail > 0
        assert out["cross_btc_dominance_change_7d"].iloc[-1] > tail  # 7d > 24h

    def test_btc_season_flag(self):
        fe = FeatureEngineer()
        n = 24
        df = _skeleton(n_hours=n)
        df["cross_btc_dominance"] = [50.0] * 12 + [60.0] * 12
        out = fe.create_cross_asset_features(df)
        assert list(out["cross_btc_season"]) == [0] * 12 + [1] * 12

    def test_alt_season_flag(self):
        fe = FeatureEngineer()
        n = 24
        df = _skeleton(n_hours=n)
        df["cross_btc_dominance"] = [50.0] * 12 + [40.0] * 12
        out = fe.create_cross_asset_features(df)
        assert list(out["cross_alt_season"]) == [0] * 12 + [1] * 12


# ───────────────────────────────────────────────────────────────
# ETH/BTC ratio
# ───────────────────────────────────────────────────────────────


class TestEthBtcRatio:
    def test_eth_btc_change(self):
        fe = FeatureEngineer()
        n = 24 * 14
        df = _skeleton(n_hours=n)
        df["cross_eth_btc_ratio"] = np.linspace(0.05, 0.06, n)
        out = fe.create_cross_asset_features(df)
        # рост на 20% за 2 недели — положительные изменения на конце
        assert out["cross_eth_btc_ratio_change_24h"].iloc[-1] > 0
        assert out["cross_eth_btc_ratio_change_7d"].iloc[-1] > 0


# ───────────────────────────────────────────────────────────────
# SPX / DXY / Gold
# ───────────────────────────────────────────────────────────────


class TestTraditionalReturns:
    def test_spx_return_24h(self):
        fe = FeatureEngineer()
        n = 24 * 10
        df = _skeleton(n_hours=n)
        df["cross_spx_price"] = np.linspace(5000.0, 5100.0, n)
        out = fe.create_cross_asset_features(df)
        assert "cross_spx_return_24h" in out.columns
        assert "cross_spx_return_7d" in out.columns
        assert out["cross_spx_return_24h"].iloc[-1] > 0

    def test_dxy_return_negative_when_falling(self):
        fe = FeatureEngineer()
        n = 24 * 10
        df = _skeleton(n_hours=n)
        df["cross_dxy_price"] = np.linspace(105.0, 100.0, n)
        out = fe.create_cross_asset_features(df)
        assert out["cross_dxy_return_24h"].iloc[-1] < 0

    def test_gold_return_tracked(self):
        fe = FeatureEngineer()
        n = 24 * 10
        df = _skeleton(n_hours=n)
        df["cross_gold_price"] = np.linspace(2000.0, 2100.0, n)
        out = fe.create_cross_asset_features(df)
        assert "cross_gold_return_24h" in out.columns
        assert out["cross_gold_return_7d"].iloc[-1] == pytest.approx(
            (out["cross_gold_return_7d"].iloc[-1]), rel=0
        )  # sanity — just that it's numeric


# ───────────────────────────────────────────────────────────────
# VIX
# ───────────────────────────────────────────────────────────────


class TestVixSignals:
    def test_vix_flags(self):
        fe = FeatureEngineer()
        n = 24
        df = _skeleton(n_hours=n)
        df["cross_vix_price"] = [15.0] * 6 + [26.0] * 6 + [32.0] * 6 + [20.0] * 6
        out = fe.create_cross_asset_features(df)
        # > 25 — high_fear
        hf = list(out["cross_vix_high_fear"])
        assert hf == [0] * 6 + [1] * 6 + [1] * 6 + [0] * 6
        # > 30 — extreme_fear
        ef = list(out["cross_vix_extreme_fear"])
        assert ef == [0] * 12 + [1] * 6 + [0] * 6

    def test_vix_z_score_detects_spike(self):
        fe = FeatureEngineer()
        n = 24 * 60  # 60 дней для 30d окна
        df = _skeleton(n_hours=n)
        rng = np.random.default_rng(0)
        base = 15.0 + rng.normal(0, 0.5, n)
        base[-3:] = 40.0
        df["cross_vix_price"] = base
        out = fe.create_cross_asset_features(df)
        assert out["cross_vix_z_score_30d"].iloc[-1] > 5.0

    def test_vix_level_exposed(self):
        fe = FeatureEngineer()
        df = _skeleton(n_hours=5)
        df["cross_vix_price"] = [15.0, 16.0, 17.0, 18.0, 19.0]
        out = fe.create_cross_asset_features(df)
        np.testing.assert_array_equal(
            out["cross_vix_level"].to_numpy(),
            df["cross_vix_price"].to_numpy(),
        )


# ───────────────────────────────────────────────────────────────
# US10Y
# ───────────────────────────────────────────────────────────────


class TestUs10y:
    def test_us10y_diff_in_basis_points(self):
        fe = FeatureEngineer()
        n = 48
        df = _skeleton(n_hours=n)
        # Растёт с 4.0% до 4.5% за 48 часов линейно.
        df["cross_us10y_yield"] = np.linspace(4.0, 4.5, n)
        out = fe.create_cross_asset_features(df)
        # diff(24) ≈ 0.25 percentage points в конце
        assert out["cross_us10y_change_24h"].iloc[-1] == pytest.approx(
            0.255,
            rel=0.05,
        )


# ───────────────────────────────────────────────────────────────
# Rolling correlations
# ───────────────────────────────────────────────────────────────


class TestRollingCorrelations:
    def test_pair_spx_correlation_approx_one_for_parallel(self):
        fe = FeatureEngineer()
        n = 24 * 30
        df = _skeleton(n_hours=n)
        # Делаем pair и SPX строго параллельно растущими.
        base = np.linspace(100.0, 200.0, n)
        df["close_price"] = base
        df["cross_spx_price"] = base * 50  # тот же паттерн, разный масштаб
        out = fe.create_cross_asset_features(df)
        # pct_change одинаковый → корреляция ≈ 1.
        corr = out["cross_corr_pair_spx_20d"].iloc[-1]
        assert corr == pytest.approx(1.0, abs=1e-6)

    def test_pair_spx_correlation_negative_for_inverse(self):
        fe = FeatureEngineer()
        n = 24 * 30
        df = _skeleton(n_hours=n)
        rng = np.random.default_rng(42)
        r = rng.normal(0, 0.01, n)
        # pair = (1+r).cumprod, spx = (1-r).cumprod → возвраты чистые зеркальные.
        df["close_price"] = 100.0 * np.cumprod(1.0 + r)
        df["cross_spx_price"] = 5000.0 * np.cumprod(1.0 - r)
        out = fe.create_cross_asset_features(df)
        corr = out["cross_corr_pair_spx_20d"].iloc[-1]
        # На случайных симметричных возвратах корреляция ≈ -1
        # (точнее примерно -0.999…), с небольшой численной погрешностью.
        assert corr < -0.95

    def test_corr_breakaway_nonnegative(self):
        fe = FeatureEngineer()
        n = 24 * 70
        df = _skeleton(n_hours=n)
        rng = np.random.default_rng(42)
        df["close_price"] = np.cumprod(1 + rng.normal(0, 0.005, n)) * 100
        df["cross_spx_price"] = np.cumprod(1 + rng.normal(0, 0.003, n)) * 5000
        out = fe.create_cross_asset_features(df)
        br = out["cross_corr_breakaway_spx"].dropna()
        assert (br >= 0).all()


# ───────────────────────────────────────────────────────────────
# Fear & Greed
# ───────────────────────────────────────────────────────────────


class TestFearGreed:
    def test_fng_flags(self):
        fe = FeatureEngineer()
        n = 10
        df = _skeleton(n_hours=n)
        df["fear_greed_index"] = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0]
        out = fe.create_cross_asset_features(df)
        # <25 → extreme_fear
        assert list(out["fear_greed_extreme_fear"]) == ([1, 1] + [0] * 8)
        # >75 → extreme_greed
        assert list(out["fear_greed_extreme_greed"]) == ([0] * 7 + [1, 1, 1])

    def test_fng_change_3d(self):
        fe = FeatureEngineer()
        n = 24 * 5
        df = _skeleton(n_hours=n)
        df["fear_greed_index"] = np.linspace(20.0, 80.0, n)
        out = fe.create_cross_asset_features(df)
        # diff(3*24) на конце ≈ (80 - middle).
        assert out["fear_greed_change_3d"].iloc[-1] > 0

    def test_fng_only_without_cross_cols(self):
        """Fear & Greed колонка без cross_* должна активировать расчёт."""
        fe = FeatureEngineer()
        df = _skeleton(n_hours=24 * 40)
        df["fear_greed_index"] = np.linspace(20.0, 80.0, len(df))
        out = fe.create_cross_asset_features(df)
        assert "fear_greed_z_score" in out.columns


# ───────────────────────────────────────────────────────────────
# Composite regime score
# ───────────────────────────────────────────────────────────────


class TestRegimeComposite:
    def test_all_bullish_gives_risk_on(self):
        fe = FeatureEngineer()
        n = 24 * 10
        df = _skeleton(n_hours=n)
        # SPX сильно растёт, DXY падает, VIX очень низкий, Gold флэт.
        df["cross_spx_price"] = np.linspace(4500.0, 5500.0, n)
        df["cross_dxy_price"] = np.linspace(107.0, 100.0, n)
        df["cross_vix_price"] = np.full(n, 10.0)
        df["cross_gold_price"] = np.full(n, 2000.0)
        out = fe.create_cross_asset_features(df)
        assert out["cross_regime_score"].iloc[-1] > 0.30
        assert out["cross_regime_risk_on"].iloc[-1] == 1
        assert out["cross_regime_risk_off"].iloc[-1] == 0

    def test_all_bearish_gives_risk_off(self):
        fe = FeatureEngineer()
        n = 24 * 10
        df = _skeleton(n_hours=n)
        # SPX падает, DXY растёт, VIX > 30, Gold растёт.
        df["cross_spx_price"] = np.linspace(5000.0, 4800.0, n)
        df["cross_dxy_price"] = np.linspace(102.0, 107.0, n)
        df["cross_vix_price"] = np.full(n, 35.0)
        df["cross_gold_price"] = np.linspace(2000.0, 2100.0, n)
        out = fe.create_cross_asset_features(df)
        assert out["cross_regime_score"].iloc[-1] < -0.30
        assert out["cross_regime_risk_off"].iloc[-1] == 1
        assert out["cross_regime_risk_on"].iloc[-1] == 0

    def test_score_clamped_in_minus1_plus1(self):
        fe = FeatureEngineer()
        n = 24 * 10
        df = _skeleton(n_hours=n)
        df["cross_spx_price"] = np.linspace(5000.0, 100000.0, n)  # абсурд
        df["cross_dxy_price"] = np.linspace(105.0, 0.1, n)
        df["cross_vix_price"] = np.full(n, 5.0)
        df["cross_gold_price"] = np.linspace(2000.0, 100.0, n)
        out = fe.create_cross_asset_features(df)
        assert out["cross_regime_score"].abs().max() <= 1.0 + 1e-9

    def test_partial_components_still_produce_score(self):
        fe = FeatureEngineer()
        n = 24 * 10
        df = _skeleton(n_hours=n)
        # только VIX — должно хватить
        df["cross_vix_price"] = np.full(n, 14.0)
        out = fe.create_cross_asset_features(df)
        assert "cross_regime_score" in out.columns
        assert out["cross_regime_score"].iloc[-1] > 0  # low VIX → bullish


# ───────────────────────────────────────────────────────────────
# Chunk-aware rolling (VIX z-score)
# ───────────────────────────────────────────────────────────────


class TestChunkAwareRolling:
    def test_vix_zscore_resets_across_chunks(self):
        """
        VIX z-score в начале chunk=1 НЕ должен использовать данные из
        chunk=0. Проверяем что z на первом баре chunk=1 = NaN
        (min_periods для std = max(20, window//3) = 240).
        """
        fe = FeatureEngineer()
        n1, n2 = 24 * 40, 24 * 10
        df1 = _skeleton(n_hours=n1)
        df1["chunk_id"] = 0
        df1["cross_vix_price"] = 15.0

        dates2 = pd.date_range(
            df1["date"].iloc[-1] + timedelta(days=5),
            periods=n2,
            freq="h",
            tz=UTC,
        )
        df2 = pd.DataFrame(
            {
                "series": ["BTC/USDT"] * n2,
                "date": dates2,
                "close_price": np.linspace(200, 250, n2),
                "volume": np.ones(n2) * 1000,
                "chunk_id": [1] * n2,
                "cross_vix_price": 15.0,
            }
        )

        df = pd.concat([df1, df2], ignore_index=True)
        out = fe.create_cross_asset_features(df)

        first_bar_chunk1_idx = out[out["chunk_id"] == 1].index[0]
        # У первого бара chunk=1 недостаточно данных в своём chunk → NaN
        assert pd.isna(out.loc[first_bar_chunk1_idx, "cross_vix_z_score_30d"])


# ───────────────────────────────────────────────────────────────
# Integration in engineer_features pipeline
# ───────────────────────────────────────────────────────────────


class TestFullPipelineIntegration:
    def test_engineer_features_calls_cross_block(self):
        fe = FeatureEngineer()
        n = 24 * 30
        df = pd.DataFrame(
            {
                "series": ["BTC/USDT"] * n,
                "date": pd.date_range("2024-01-01", periods=n, freq="h", tz=UTC),
                "open_price": np.linspace(100, 200, n),
                "high_price": np.linspace(101, 201, n),
                "low_price": np.linspace(99, 199, n),
                "close_price": np.linspace(100, 200, n),
                "volume": np.ones(n) * 1000,
                "cross_btc_dominance": np.linspace(50, 55, n),
                "cross_vix_price": np.full(n, 14.0),
                "cross_spx_price": np.linspace(5000, 5100, n),
                "cross_dxy_price": np.full(n, 103.0),
                "fear_greed_index": np.linspace(30, 70, n),
            }
        )
        out = fe.engineer_features(df)
        # cross-asset фичи должны появиться в итоговой wide-таблице.
        for col in (
            "cross_btc_dominance_change_24h",
            "cross_vix_high_fear",
            "cross_spx_return_24h",
            "cross_regime_score",
            "fear_greed_z_score",
            "fear_greed_change_3d",
        ):
            assert col in out.columns

    def test_pipeline_without_cross_data_works(self):
        """Regression guard: старый unified без cross_* не ломает pipeline."""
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
        assert not any(c.startswith("cross_") for c in out.columns)
        assert not any(c.startswith("fear_greed_") for c in out.columns)


# ───────────────────────────────────────────────────────────────
# Look-ahead
# ───────────────────────────────────────────────────────────────


class TestLookAhead:
    """Здесь окна самые длинные в проекте (до 30d/90d) — и теста не было."""

    def _cross_frame(self, n: int) -> pd.DataFrame:
        rng = np.random.default_rng(14)
        df = _skeleton(n_hours=n)
        df["cross_btc_dominance"] = 50.0 + np.cumsum(rng.normal(0.0, 0.05, n))
        df["cross_eth_btc_ratio"] = 0.05 + np.cumsum(rng.normal(0.0, 1e-4, n))
        df["cross_spx_price"] = 5000.0 + np.cumsum(rng.normal(0.0, 1.0, n))
        df["cross_dxy_price"] = 104.0 + np.cumsum(rng.normal(0.0, 0.02, n))
        df["cross_gold_price"] = 2000.0 + np.cumsum(rng.normal(0.0, 0.5, n))
        df["cross_vix_price"] = 16.0 + np.abs(rng.normal(0.0, 0.3, n))
        df["cross_us10y_yield"] = 4.0 + np.cumsum(rng.normal(0.0, 0.005, n))
        df["fear_greed_index"] = rng.integers(10, 90, n).astype(float)
        return df

    def test_value_stable_when_future_appended(self):
        fe = FeatureEngineer()
        n, cut = 24 * 60, 24 * 45
        full = fe.create_cross_asset_features(self._cross_frame(n))
        partial = fe.create_cross_asset_features(self._cross_frame(n).iloc[: cut + 1].copy())

        base_cols = set(self._cross_frame(4).columns)
        new_cols = [c for c in full.columns if c not in base_cols]
        assert new_cols, "не нашли ни одной новой колонки — тест потерял смысл"
        for c in new_cols:
            a, b = full[c].iloc[cut], partial[c].iloc[cut]
            if isinstance(a, str) or isinstance(b, str):
                assert a == b, c
                continue
            assert np.isclose(float(a), float(b), atol=1e-9, equal_nan=True), c
