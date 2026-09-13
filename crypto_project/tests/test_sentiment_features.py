"""
Multi-Source Sentiment Feature Engineering.

Тесты для `FeatureEngineer.create_sentiment_features`. Проверяем:

* backward-compat: нет sentiment_/news_count_1h колонок → no-op
* empty DF → empty
* per-source: z_score_24h, velocity_6h, extreme_pos/_neg binary flags
* aggregate: weighted (news 0.35 / lunar 0.25 / reddit 0.20 / twitter 0.20
  + unknown 0.15), partial sources, sources_count
* aggregate z-score (chunk-aware)
* news_count: 24h sum, 7d MA, velocity 6h, spike flag (>2× MA)
* price-sentiment divergence: 24h sign mismatch → 1
* composite regime: bullish / bearish с учётом divergence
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
# No sentiment/news columns → no-op
# ───────────────────────────────────────────────────────────────


class TestSentimentNoop:
    def test_empty_df(self):
        fe = FeatureEngineer()
        assert fe.create_sentiment_features(pd.DataFrame()).empty

    def test_no_sentiment_cols(self):
        fe = FeatureEngineer()
        base = _skeleton()
        out = fe.create_sentiment_features(base)
        new_cols = set(out.columns) - set(base.columns)
        assert not any(c.startswith("sentiment_") for c in new_cols)
        assert not any(c.startswith("news_") for c in new_cols)

    def test_unrelated_sentiment_col_safe(self):
        """sentiment_<smth>_volume без _score → не ломаемся, но и per-source
        derivatives не появляются."""
        fe = FeatureEngineer()
        base = _skeleton()
        base["sentiment_unknown_volume"] = 1.0
        out = fe.create_sentiment_features(base)
        # Нет _score → per-source derivatives не генерируются
        assert "sentiment_unknown_z_score_24h" not in out.columns


# ───────────────────────────────────────────────────────────────
# Per-source derivatives
# ───────────────────────────────────────────────────────────────


class TestPerSource:
    def test_z_score_and_velocity(self):
        fe = FeatureEngineer()
        n = 48
        df = _skeleton(n_hours=n)
        df["sentiment_lunarcrush_score"] = np.linspace(-0.5, 0.9, n)
        out = fe.create_sentiment_features(df)
        assert "sentiment_lunarcrush_z_score_24h" in out.columns
        assert "sentiment_lunarcrush_velocity_6h" in out.columns
        # velocity: diff(6) > 0 для растущего ряда
        assert out["sentiment_lunarcrush_velocity_6h"].iloc[-1] > 0

    def test_extreme_flags(self):
        fe = FeatureEngineer()
        df = _skeleton(n_hours=6)
        df["sentiment_news_score"] = [0.0, 0.65, 0.70, -0.65, -0.70, 0.30]
        out = fe.create_sentiment_features(df)
        assert list(out["sentiment_news_extreme_pos"]) == [0, 1, 1, 0, 0, 0]
        assert list(out["sentiment_news_extreme_neg"]) == [0, 0, 0, 1, 1, 0]

    def test_multiple_sources_all_derived(self):
        fe = FeatureEngineer()
        n = 48
        df = _skeleton(n_hours=n)
        for src in ("lunarcrush", "news", "reddit", "twitter"):
            df[f"sentiment_{src}_score"] = np.random.default_rng(0).uniform(-1, 1, n)
        out = fe.create_sentiment_features(df)
        for src in ("lunarcrush", "news", "reddit", "twitter"):
            assert f"sentiment_{src}_z_score_24h" in out.columns
            assert f"sentiment_{src}_velocity_6h" in out.columns
            assert f"sentiment_{src}_extreme_pos" in out.columns


# ───────────────────────────────────────────────────────────────
# Aggregate score
# ───────────────────────────────────────────────────────────────


class TestAggregate:
    def test_aggregate_uses_weighted_mean(self):
        """Проверяем что веса применяются: news=0.35 должен доминировать."""
        fe = FeatureEngineer()
        df = _skeleton(n_hours=4)
        df["sentiment_news_score"] = [1.0] * 4
        df["sentiment_reddit_score"] = [-1.0] * 4
        # news (0.35) vs reddit (0.20): aggregate = (0.35*1 - 0.20*1) / 0.55 ≈ 0.273
        out = fe.create_sentiment_features(df)
        expected = (0.35 * 1.0 - 0.20 * 1.0) / (0.35 + 0.20)
        assert out["sentiment_aggregate_score"].iloc[-1] == pytest.approx(
            expected,
            rel=1e-6,
        )
        assert out["sentiment_sources_count"].iloc[-1] == 2

    def test_aggregate_skips_nan_sources(self):
        """Если источник NaN — его вес не учитывается в знаменателе."""
        fe = FeatureEngineer()
        df = _skeleton(n_hours=4)
        df["sentiment_news_score"] = [1.0, 1.0, np.nan, 1.0]
        df["sentiment_reddit_score"] = [-1.0, -1.0, -1.0, -1.0]
        out = fe.create_sentiment_features(df)
        # На row=2: news=NaN → aggregate = -1.0 (только reddit)
        assert out["sentiment_aggregate_score"].iloc[2] == pytest.approx(-1.0)
        assert out["sentiment_sources_count"].iloc[2] == 1

    def test_unknown_source_gets_default_weight(self):
        fe = FeatureEngineer()
        df = _skeleton(n_hours=4)
        df["sentiment_customsource_score"] = [0.5] * 4
        out = fe.create_sentiment_features(df)
        # Только один источник → aggregate = 0.5 независимо от веса
        assert out["sentiment_aggregate_score"].iloc[-1] == pytest.approx(0.5)
        assert out["sentiment_sources_count"].iloc[-1] == 1

    def test_all_nan_row_gives_nan_aggregate(self):
        fe = FeatureEngineer()
        df = _skeleton(n_hours=4)
        df["sentiment_news_score"] = [np.nan] * 4
        df["sentiment_reddit_score"] = [np.nan] * 4
        out = fe.create_sentiment_features(df)
        assert out["sentiment_aggregate_score"].isna().all()
        assert (out["sentiment_sources_count"] == 0).all()

    def test_aggregate_z_score_tracks_spike(self):
        fe = FeatureEngineer()
        n = 48
        df = _skeleton(n_hours=n)
        base = np.full(n, 0.1)
        base[-3:] = 0.9  # резкий прилив позитива
        df["sentiment_news_score"] = base
        out = fe.create_sentiment_features(df)
        assert out["sentiment_aggregate_z_score"].iloc[-1] > 2.0


# ───────────────────────────────────────────────────────────────
# News volume / velocity / spike
# ───────────────────────────────────────────────────────────────


class TestNewsVolume:
    def test_news_count_24h_rolling_sum(self):
        fe = FeatureEngineer()
        n = 48
        df = _skeleton(n_hours=n)
        df["news_count_1h"] = np.ones(n)  # 1 заголовок/час
        out = fe.create_sentiment_features(df)
        # Rolling sum 24h на последнем баре = 24
        assert out["news_count_24h"].iloc[-1] == pytest.approx(24.0)

    def test_news_velocity_6h(self):
        fe = FeatureEngineer()
        n = 24
        df = _skeleton(n_hours=n)
        # Сначала 0, потом 10 заголовков/час
        df["news_count_1h"] = [0.0] * 12 + [10.0] * 12
        out = fe.create_sentiment_features(df)
        # На row=17: diff(6) = 10 - 0 = 10
        assert out["news_velocity_6h"].iloc[17] == pytest.approx(10.0)

    def test_news_spike_flag(self):
        fe = FeatureEngineer()
        n = 24 * 10  # 10 дней
        df = _skeleton(n_hours=n)
        # База 1 заголовок/час, всплеск ×10 в последние 24 часа
        df["news_count_1h"] = [1.0] * (n - 24) + [10.0] * 24
        out = fe.create_sentiment_features(df)
        # news_count_24h для конца = 240, для 7d MA до спайка ~24 → ratio 10× > 2
        assert out["news_volume_spike"].iloc[-1] == 1
        # В начале (без спайка) spike не срабатывает
        assert out["news_volume_spike"].iloc[48] == 0


# ───────────────────────────────────────────────────────────────
# Price-sentiment divergence
# ───────────────────────────────────────────────────────────────


class TestPriceSentimentDivergence:
    def test_price_up_sentiment_down_is_divergence(self):
        fe = FeatureEngineer()
        n = 48
        df = _skeleton(n_hours=n)
        df["close_price"] = np.linspace(100.0, 200.0, n)  # price ↑
        df["sentiment_news_score"] = np.linspace(0.9, -0.9, n)  # sentiment ↓
        out = fe.create_sentiment_features(df)
        # На хвосте: price_chg_24 > 0, sent_chg_24 < 0 → divergence = 1
        assert out["sentiment_price_divergence_24h"].iloc[-1] == 1

    def test_price_up_sentiment_up_no_divergence(self):
        fe = FeatureEngineer()
        n = 48
        df = _skeleton(n_hours=n)
        df["close_price"] = np.linspace(100.0, 200.0, n)
        df["sentiment_news_score"] = np.linspace(-0.9, 0.9, n)  # оба растут
        out = fe.create_sentiment_features(df)
        assert out["sentiment_price_divergence_24h"].iloc[-1] == 0


# ───────────────────────────────────────────────────────────────
# Composite regime
# ───────────────────────────────────────────────────────────────


class TestCompositeRegime:
    def test_strong_positive_no_divergence_is_bullish(self):
        fe = FeatureEngineer()
        n = 48
        df = _skeleton(n_hours=n)
        df["close_price"] = np.linspace(100.0, 200.0, n)
        df["sentiment_news_score"] = np.linspace(0.4, 0.9, n)  # растёт
        out = fe.create_sentiment_features(df)
        assert out["sentiment_regime_bullish"].iloc[-1] == 1
        assert out["sentiment_regime_bearish"].iloc[-1] == 0

    def test_strong_negative_no_divergence_is_bearish(self):
        fe = FeatureEngineer()
        n = 48
        df = _skeleton(n_hours=n)
        df["close_price"] = np.linspace(200.0, 100.0, n)
        df["sentiment_news_score"] = np.linspace(-0.4, -0.9, n)
        out = fe.create_sentiment_features(df)
        assert out["sentiment_regime_bearish"].iloc[-1] == 1
        assert out["sentiment_regime_bullish"].iloc[-1] == 0

    def test_divergence_blocks_bullish_flag(self):
        """Если есть divergence, regime_bullish НЕ включается даже
        при сильно позитивном sentiment."""
        fe = FeatureEngineer()
        n = 48
        df = _skeleton(n_hours=n)
        df["close_price"] = np.linspace(200.0, 100.0, n)  # падает
        df["sentiment_news_score"] = np.linspace(0.4, 0.9, n)  # растёт ← divergence
        out = fe.create_sentiment_features(df)
        assert out["sentiment_price_divergence_24h"].iloc[-1] == 1
        assert out["sentiment_regime_bullish"].iloc[-1] == 0


# ───────────────────────────────────────────────────────────────
# News-only mode (без sentiment колонок)
# ───────────────────────────────────────────────────────────────


class TestNewsOnlyMode:
    def test_news_count_only_produces_news_features(self):
        fe = FeatureEngineer()
        n = 48
        df = _skeleton(n_hours=n)
        df["news_count_1h"] = np.ones(n)
        out = fe.create_sentiment_features(df)
        assert "news_count_24h" in out.columns
        # sentiment_* derivatives не появились (нет sources)
        assert "sentiment_aggregate_score" not in out.columns


# ───────────────────────────────────────────────────────────────
# Pipeline integration
# ───────────────────────────────────────────────────────────────


class TestFullPipelineIntegration:
    def test_engineer_features_calls_sentiment_block(self):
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
                "sentiment_news_score": np.random.default_rng(0).uniform(-1, 1, n),
                "sentiment_reddit_score": np.random.default_rng(1).uniform(-1, 1, n),
                "news_count_1h": np.random.default_rng(2).integers(0, 5, n).astype(float),
            }
        )
        out = fe.engineer_features(df)
        for col in (
            "sentiment_news_z_score_24h",
            "sentiment_reddit_extreme_pos",
            "sentiment_aggregate_score",
            "sentiment_sources_count",
            "news_count_24h",
            "news_volume_spike",
            "sentiment_price_divergence_24h",
            "sentiment_regime_bullish",
        ):
            assert col in out.columns, f"Missing: {col}"

    def test_pipeline_without_sentiment_works(self):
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
        assert not any(c.startswith("sentiment_") for c in out.columns)
        assert not any(c.startswith("news_count_") for c in out.columns)


# ───────────────────────────────────────────────────────────────
# Look-ahead
# ───────────────────────────────────────────────────────────────


class TestLookAhead:
    def _sent_frame(self, n: int) -> pd.DataFrame:
        rng = np.random.default_rng(13)
        df = _skeleton(n_hours=n)
        for src in ("news", "lunarcrush"):
            df[f"sentiment_{src}_score"] = rng.uniform(-1.0, 1.0, n)
        df["news_count_1h"] = rng.integers(0, 10, n).astype(float)
        return df

    def test_value_stable_when_future_appended(self):
        fe = FeatureEngineer()
        n, cut = 24 * 20, 24 * 12
        full = fe.create_sentiment_features(self._sent_frame(n))
        partial = fe.create_sentiment_features(self._sent_frame(n).iloc[: cut + 1].copy())

        rolling_cols = [
            c
            for c in full.columns
            if c.startswith(("sentiment_", "news_")) and ("_z_score_" in c or "_velocity_" in c)
        ]
        assert rolling_cols, "не нашли ни одной rolling-колонки — тест потерял смысл"
        for c in rolling_cols:
            assert np.isclose(
                float(full[c].iloc[cut]),
                float(partial[c].iloc[cut]),
                atol=1e-9,
                equal_nan=True,
            ), c
