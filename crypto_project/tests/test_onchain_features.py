"""
Phase 2.1e — On-chain Feature Engineering.

Тесты для `FeatureEngineer.create_onchain_features` и helper
`_rolling_onchain`. Проверяем:

* backward-compat: если ``onchain_*`` колонок нет → no-op
* безопасность: empty DF / все NaN / только часть источников → не падает
* exchange netflow: FlowIn − FlowOut, rolling 7d sum правильный
* MVRV z-score: 90-day rolling z
* NUPL zones: capitulation (<0) / euphoria (>0.75) бинарно
* active_addresses_zscore: 30d rolling z
* stablecoin supply change: pct_change(7d/30d) + acceleration
* dev activity change: pct_change(4 weeks)
* composite accumulation_score: weighted tanh-sum в диапазоне [-1,+1]
* regime_bullish/bearish: бинарные > 0.30 / < -0.30
* chunk_id-aware rolling: окно не пересекает границу отключения ПК
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from crypto_analysis.ml_models.feature_engineering import FeatureEngineer


UTC = timezone.utc


# ───────────────────────────────────────────────────────────────
# Helpers
# ───────────────────────────────────────────────────────────────

def _skeleton(n_hours: int = 24 * 100, series: str = "BTC/USDT") -> pd.DataFrame:
    """Hourly-bar skeleton без on-chain колонок."""
    dates = pd.date_range("2024-01-01", periods=n_hours, freq="h", tz=UTC)
    return pd.DataFrame({
        "series": [series] * n_hours,
        "date": dates,
        "close_price": np.linspace(100.0, 200.0, n_hours),
        "volume": np.ones(n_hours) * 1000,
    })


def _with_flat_value(df: pd.DataFrame, col: str, value: float) -> pd.DataFrame:
    df = df.copy()
    df[col] = value
    return df


# ───────────────────────────────────────────────────────────────
# No on-chain columns → no-op
# ───────────────────────────────────────────────────────────────

class TestOnchainNoop:
    def test_empty_df_returns_empty(self):
        fe = FeatureEngineer()
        out = fe.create_onchain_features(pd.DataFrame())
        assert out.empty

    def test_no_onchain_cols_returns_unchanged(self):
        fe = FeatureEngineer()
        base = _skeleton()
        out = fe.create_onchain_features(base)
        # Никаких новых колонок не должно появиться.
        new_cols = set(out.columns) - set(base.columns)
        assert new_cols == set()

    def test_only_unrelated_onchain_col_doesnt_raise(self):
        fe = FeatureEngineer()
        base = _skeleton()
        # колонка с префиксом "onchain_" но без ожидаемого ключа
        base["onchain_random_metric"] = 42.0
        # Не должно упасть, но и новых фич не появится.
        out = fe.create_onchain_features(base)
        assert "onchain_mvrv_z_score" not in out.columns
        assert "onchain_accumulation_score" not in out.columns


# ───────────────────────────────────────────────────────────────
# Exchange netflow
# ───────────────────────────────────────────────────────────────

class TestExchangeNetflow:
    def test_netflow_1d_is_in_minus_out(self):
        fe = FeatureEngineer()
        df = _skeleton(n_hours=10)
        df["onchain_FlowInExNtv"] = [100.0] * 10
        df["onchain_FlowOutExNtv"] = [30.0] * 10
        out = fe.create_onchain_features(df)
        assert "onchain_exchange_netflow_1d" in out.columns
        assert (out["onchain_exchange_netflow_1d"] == 70.0).all()

    def test_netflow_7d_is_rolling_sum(self):
        fe = FeatureEngineer()
        df = _skeleton(n_hours=24 * 14)  # 2 недели
        # Постоянный netflow=+1/час → 7d = 168
        df["onchain_FlowInExNtv"] = 1.0
        df["onchain_FlowOutExNtv"] = 0.0
        out = fe.create_onchain_features(df)
        # К концу недели rolling_7d = 168
        assert out["onchain_exchange_netflow_7d"].iloc[-1] == pytest.approx(
            168.0, rel=1e-6
        )

    def test_negative_netflow_for_accumulation(self):
        fe = FeatureEngineer()
        df = _skeleton(n_hours=24 * 10)
        df["onchain_FlowInExNtv"] = 10.0
        df["onchain_FlowOutExNtv"] = 100.0  # outflow > inflow = accumulation
        out = fe.create_onchain_features(df)
        assert (out["onchain_exchange_netflow_1d"] < 0).all()

    def test_nan_handled_as_zero_in_diff(self):
        fe = FeatureEngineer()
        df = _skeleton(n_hours=5)
        df["onchain_FlowInExNtv"] = [np.nan, 10.0, np.nan, 20.0, np.nan]
        df["onchain_FlowOutExNtv"] = [np.nan, np.nan, 5.0, 5.0, np.nan]
        out = fe.create_onchain_features(df)
        # NaN → 0 в fillna, netflow остаётся числовым
        assert out["onchain_exchange_netflow_1d"].notna().all()


# ───────────────────────────────────────────────────────────────
# MVRV z-score
# ───────────────────────────────────────────────────────────────

class TestMvrvZscore:
    def test_flat_mvrv_gives_nan_zscore(self):
        fe = FeatureEngineer()
        df = _skeleton(n_hours=24 * 100)
        df = _with_flat_value(df, "onchain_CapMVRVCur", 2.0)
        out = fe.create_onchain_features(df)
        # При нулевой std результат = NaN (std заменяется на NaN, делим на NaN).
        assert out["onchain_mvrv_z_score"].dropna().empty

    def test_spike_gives_positive_zscore(self):
        fe = FeatureEngineer()
        n = 24 * 100
        df = _skeleton(n_hours=n)
        base = np.ones(n) * 2.0
        base[-5:] = 10.0  # резкий спайк в конце
        df["onchain_CapMVRVCur"] = base
        out = fe.create_onchain_features(df)
        # Последний z-score должен быть положительным и большим.
        tail_z = out["onchain_mvrv_z_score"].iloc[-1]
        assert tail_z > 2.0


# ───────────────────────────────────────────────────────────────
# NUPL zones
# ───────────────────────────────────────────────────────────────

class TestNuplZones:
    def test_capitulation_flag(self):
        fe = FeatureEngineer()
        df = _skeleton(n_hours=10)
        df["onchain_NUPL"] = [-0.1, 0.0, 0.1, -0.5, 0.8, 0.76, 0.74, np.nan, 0.0, -0.2]
        out = fe.create_onchain_features(df)
        # capitulation: nupl < 0
        assert list(out["onchain_nupl_capitulation"]) == [1, 0, 0, 1, 0, 0, 0, 0, 0, 1]
        # euphoria: nupl > 0.75
        assert list(out["onchain_nupl_euphoria"]) == [0, 0, 0, 0, 1, 1, 0, 0, 0, 0]


# ───────────────────────────────────────────────────────────────
# Active addresses z-score
# ───────────────────────────────────────────────────────────────

class TestActiveAddressesZscore:
    def test_spike_detected_at_tail(self):
        fe = FeatureEngineer()
        n = 24 * 60
        df = _skeleton(n_hours=n)
        values = np.full(n, 1_000_000.0) + np.random.default_rng(0).normal(0, 1000, n)
        values[-3:] = 5_000_000.0  # huge spike
        df["onchain_AdrActCnt"] = values
        out = fe.create_onchain_features(df)
        tail_z = out["onchain_active_addresses_zscore"].iloc[-1]
        assert tail_z > 5.0


# ───────────────────────────────────────────────────────────────
# Stablecoin supply change
# ───────────────────────────────────────────────────────────────

class TestStablecoinSupply:
    def test_7d_pct_change(self):
        fe = FeatureEngineer()
        n = 24 * 40
        df = _skeleton(n_hours=n)
        # Линейно растущая supply, +1% в неделю → pct_change(7*24) ~ 0.01
        base_level = 1e11
        df["onchain_stablecoin_mcap_total_usd"] = (
            base_level * (1.0 + np.arange(n) / (7 * 24) * 0.01)
        )
        out = fe.create_onchain_features(df)
        # К концу должен быть ~1% прирост на неделю.
        assert out["onchain_total_supply_change_7d"].iloc[-1] == pytest.approx(
            0.01, rel=0.1,
        )

    def test_usdt_usdc_separate_columns(self):
        fe = FeatureEngineer()
        n = 24 * 40
        df = _skeleton(n_hours=n)
        df["onchain_stable_USDT_supply_usd"] = np.linspace(1e11, 1.01e11, n)
        df["onchain_stable_USDC_supply_usd"] = np.linspace(3e10, 3.01e10, n)
        out = fe.create_onchain_features(df)
        for col in (
            "onchain_usdt_supply_change_7d",
            "onchain_usdt_supply_change_30d",
            "onchain_usdc_supply_change_7d",
            "onchain_usdc_supply_change_30d",
        ):
            assert col in out.columns

    def test_supply_acceleration_is_diff(self):
        fe = FeatureEngineer()
        n = 24 * 50
        df = _skeleton(n_hours=n)
        # Ускоряющаяся supply: за последние 7d +2%, за 30d +0.5%
        s = np.concatenate([
            np.linspace(1e11, 1.005e11, n - 7 * 24),  # медленно
            np.linspace(1.005e11, 1.025e11, 7 * 24),  # резкий рост в конце
        ])
        df["onchain_stablecoin_mcap_total_usd"] = s
        out = fe.create_onchain_features(df)
        assert "onchain_stablecoin_supply_acceleration" in out.columns
        # Последние значения ускорения > 0 (7d растёт быстрее 30d).
        assert out["onchain_stablecoin_supply_acceleration"].iloc[-1] > 0


# ───────────────────────────────────────────────────────────────
# Dev activity
# ───────────────────────────────────────────────────────────────

class TestDevActivity:
    def test_dev_commits_change_4w(self):
        fe = FeatureEngineer()
        n = 24 * 7 * 10  # 10 недель
        df = _skeleton(n_hours=n)
        # Удвоение случилось ровно за 2 недели ДО конца данных,
        # чтобы окно pct_change(4w) захватывало границу 10 → 20.
        half = n - 2 * 7 * 24
        commits = np.concatenate([np.full(half, 10.0), np.full(n - half, 20.0)])
        df["onchain_dev_commits_weekly"] = commits
        out = fe.create_onchain_features(df)
        # s[-1]=20, s[-1-4*7*24]=10 → pct_change = 1.0 (+100%).
        assert out["onchain_dev_commits_change_4w"].iloc[-1] == pytest.approx(
            1.0, abs=0.01,
        )


# ───────────────────────────────────────────────────────────────
# Composite accumulation score
# ───────────────────────────────────────────────────────────────

class TestCompositeScore:
    def test_all_bullish_signals_give_positive_score(self):
        fe = FeatureEngineer()
        n = 24 * 100
        df = _skeleton(n_hours=n)
        # Sustained outflow → netflow_7d < 0 (bullish)
        df["onchain_FlowInExNtv"] = 0.0
        df["onchain_FlowOutExNtv"] = 100.0
        # MVRV z-score отрицательный: стабильный ниже среднего в конце
        mvrv = np.concatenate([
            np.linspace(3.0, 3.0, n - 24), np.full(24, 2.0),
        ])
        df["onchain_CapMVRVCur"] = mvrv
        # Supply растёт
        df["onchain_stablecoin_mcap_total_usd"] = np.linspace(1e11, 1.05e11, n)
        out = fe.create_onchain_features(df)
        tail_score = out["onchain_accumulation_score"].iloc[-1]
        assert tail_score > 0.3
        assert out["onchain_regime_bullish"].iloc[-1] == 1
        assert out["onchain_regime_bearish"].iloc[-1] == 0

    def test_all_bearish_signals_give_negative_score(self):
        fe = FeatureEngineer()
        n = 24 * 100
        df = _skeleton(n_hours=n)
        # Sustained inflow → netflow_7d > 0 (bearish)
        df["onchain_FlowInExNtv"] = 100.0
        df["onchain_FlowOutExNtv"] = 0.0
        # MVRV спайк вверх
        mvrv = np.concatenate([
            np.linspace(3.0, 3.0, n - 24), np.full(24, 10.0),
        ])
        df["onchain_CapMVRVCur"] = mvrv
        # Supply падает
        df["onchain_stablecoin_mcap_total_usd"] = np.linspace(1e11, 0.95e11, n)
        out = fe.create_onchain_features(df)
        tail_score = out["onchain_accumulation_score"].iloc[-1]
        assert tail_score < -0.3
        assert out["onchain_regime_bearish"].iloc[-1] == 1
        assert out["onchain_regime_bullish"].iloc[-1] == 0

    def test_score_clamped_in_minus1_plus1_range(self):
        fe = FeatureEngineer()
        n = 24 * 100
        df = _skeleton(n_hours=n)
        df["onchain_FlowInExNtv"] = 0.0
        df["onchain_FlowOutExNtv"] = 1e20  # абсурд
        df["onchain_CapMVRVCur"] = np.linspace(1, 100, n)
        df["onchain_stablecoin_mcap_total_usd"] = np.linspace(1e11, 1e14, n)
        out = fe.create_onchain_features(df)
        # tanh-нормализация не даёт выйти за пределы [-1,+1]
        assert out["onchain_accumulation_score"].abs().max() <= 1.0 + 1e-9

    def test_partial_components_still_produce_score(self):
        """Если у нас только netflow, без MVRV / stablecoin / dev — score всё равно считается."""
        fe = FeatureEngineer()
        n = 24 * 30
        df = _skeleton(n_hours=n)
        df["onchain_FlowInExNtv"] = 0.0
        df["onchain_FlowOutExNtv"] = 100.0  # accumulation
        out = fe.create_onchain_features(df)
        assert "onchain_accumulation_score" in out.columns
        assert out["onchain_accumulation_score"].iloc[-1] > 0


# ───────────────────────────────────────────────────────────────
# Chunk-aware rolling (leakage guard from Phase 2.1 stitching)
# ───────────────────────────────────────────────────────────────

class TestChunkAwareRolling:
    def test_rolling_resets_across_chunk_boundary(self):
        """
        Критический тест: после отключения ПК rolling 7d НЕ должен
        считать значения из прошлого chunk. Проверяем на netflow_7d.
        """
        fe = FeatureEngineer()
        n1, n2 = 24 * 5, 24 * 5  # два chunk'а по 5 дней
        df1 = _skeleton(n_hours=n1)
        df1["chunk_id"] = 0

        dates2 = pd.date_range(
            df1["date"].iloc[-1] + timedelta(days=3),  # 3-дневный gap
            periods=n2, freq="h", tz=UTC,
        )
        df2 = pd.DataFrame({
            "series": ["BTC/USDT"] * n2,
            "date": dates2,
            "close_price": np.linspace(200, 250, n2),
            "volume": np.ones(n2) * 1000,
            "chunk_id": [1] * n2,
        })

        df = pd.concat([df1, df2], ignore_index=True)
        df["onchain_FlowInExNtv"] = 100.0
        df["onchain_FlowOutExNtv"] = 0.0  # net +100/hour, sustained

        out = fe.create_onchain_features(df)

        # В пределах chunk=1 первые часы должны иметь min_periods,
        # а общее rolling_7d НЕ должно подтягивать значения из chunk=0.
        # Пределы: для первого часа chunk=1 rolling окно содержит 1 значение = 100.
        # Если бы chunk-aware не работал — окно было бы 168 * 100 = 16800.
        first_bar_chunk1 = out[out["chunk_id"] == 1].iloc[0]
        assert first_bar_chunk1["onchain_exchange_netflow_7d"] < 1000, (
            "rolling 7d не должен тащить значения из предыдущего chunk"
        )


# ───────────────────────────────────────────────────────────────
# Integration in engineer_features pipeline
# ───────────────────────────────────────────────────────────────

class TestFullPipelineIntegration:
    def test_engineer_features_calls_onchain_block(self):
        fe = FeatureEngineer()
        n = 200
        df = pd.DataFrame({
            "series": ["BTC/USDT"] * n,
            "date": pd.date_range("2024-01-01", periods=n, freq="h", tz=UTC),
            "open_price": np.linspace(100, 200, n),
            "high_price": np.linspace(101, 201, n),
            "low_price": np.linspace(99, 199, n),
            "close_price": np.linspace(100, 200, n),
            "volume": np.ones(n) * 1000,
            "onchain_FlowInExNtv": 10.0,
            "onchain_FlowOutExNtv": 20.0,
            "onchain_NUPL": 0.8,
        })
        out = fe.engineer_features(df)
        # on-chain фичи должны попасть в итоговую wide-таблицу.
        assert "onchain_exchange_netflow_1d" in out.columns
        assert "onchain_nupl_euphoria" in out.columns
        assert out["onchain_nupl_euphoria"].iloc[-1] == 1

    def test_no_onchain_cols_pipeline_still_works(self):
        """Защита от регрессии: старый unified без on-chain полей должен проходить
        engineer_features без ошибок."""
        fe = FeatureEngineer()
        n = 200
        df = pd.DataFrame({
            "series": ["BTC/USDT"] * n,
            "date": pd.date_range("2024-01-01", periods=n, freq="h", tz=UTC),
            "open_price": np.linspace(100, 200, n),
            "high_price": np.linspace(101, 201, n),
            "low_price": np.linspace(99, 199, n),
            "close_price": np.linspace(100, 200, n),
            "volume": np.ones(n) * 1000,
        })
        out = fe.engineer_features(df)
        # on-chain фичей НЕ должно появиться, но pipeline отработал.
        assert not any(c.startswith("onchain_") for c in out.columns)
