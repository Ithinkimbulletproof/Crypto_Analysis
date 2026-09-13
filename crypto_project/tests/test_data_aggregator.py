"""
Сборка unified-датасета: `preprocess.data_aggregator`.

Правки, которые здесь закреплены:

* падение `add_integrated_features` больше НЕ проглатывается. Раньше
  датасет без нескольких десятков колонок молча уезжал в обучение, а
  расхождение в наборе признаков обнаруживалось сильно позже — уже на
  инференсе, где трансформер добивал недостающее нулями. Теперь это
  `RuntimeError`, а осознанная деградация включается
  ``ALLOW_DEGRADED_FEATURES=1`` и помечается в ``df.attrs``;
* `_impute_numeric` применяется И к train, И к полному ряду: раньше
  ``processed_full_data_*.csv`` уносил NaN и ±inf там, где train уже
  вычищен, — то есть инференс работал на кадре, которого модель не видела;
* медианы для заполнения берутся ТОЛЬКО из train-части (иначе в признаки
  утекает статистика будущего).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from crypto_analysis.preprocess import data_aggregator as agg

MAIN = "BTC/USDT"
ALT = "ETH/USDT"
N_PER_PAIR = 120


def _merged_frame() -> pd.DataFrame:
    rng = np.random.default_rng(9)
    dates = pd.date_range("2024-01-01", periods=N_PER_PAIR, freq="h", tz="UTC")
    rows = []
    for sym, base in ((MAIN, 50_000.0), (ALT, 3_000.0)):
        close = base * (1 + np.cumsum(rng.normal(0.0, 0.001, N_PER_PAIR)))
        rows.append(
            pd.DataFrame(
                {
                    "series": sym,
                    "date": dates,
                    "open_price": close,
                    "high_price": close * 1.002,
                    "low_price": close * 0.998,
                    "close_price": close,
                    "volume": rng.uniform(100.0, 1000.0, N_PER_PAIR),
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


# ════════════════════════════════════════════════════════════════
# Интегрированные признаки: fail-loud вместо молчаливой деградации
# ════════════════════════════════════════════════════════════════


class TestIntegratedFeaturesFailLoud:
    @pytest.fixture
    def exploding_integration(self, monkeypatch):
        import crypto_analysis.preprocess.data_aggregator_integration as integ

        def boom(df, as_of_date=None):
            raise RuntimeError("источник интеграции недоступен")

        monkeypatch.setattr(integ, "add_integrated_features", boom)

    def test_failure_raises_by_default(self, monkeypatch, exploding_integration):
        monkeypatch.delenv("ALLOW_DEGRADED_FEATURES", raising=False)
        monkeypatch.delenv("ENABLE_INTEGRATED_FEATURES", raising=False)

        with pytest.raises(RuntimeError, match="add_integrated_features"):
            agg._add_integrated_features(_merged_frame())

    def test_degraded_flag_returns_marked_frame(self, monkeypatch, exploding_integration):
        monkeypatch.setenv("ALLOW_DEGRADED_FEATURES", "1")
        monkeypatch.delenv("ENABLE_INTEGRATED_FEATURES", raising=False)

        out = agg._add_integrated_features(_merged_frame())
        assert out.attrs["integrated_features"] is False, (
            "деградация обязана быть ВИДНА в attrs, а не молча"
        )

    def test_disabled_block_does_not_raise(self, monkeypatch, exploding_integration):
        monkeypatch.setenv("ENABLE_INTEGRATED_FEATURES", "0")
        monkeypatch.delenv("ALLOW_DEGRADED_FEATURES", raising=False)

        out = agg._add_integrated_features(_merged_frame())
        assert out.attrs["integrated_features"] is False

    def test_success_marks_attrs_true(self, monkeypatch):
        import crypto_analysis.preprocess.data_aggregator_integration as integ

        monkeypatch.delenv("ENABLE_INTEGRATED_FEATURES", raising=False)
        monkeypatch.setattr(integ, "add_integrated_features", lambda df, as_of_date=None: df)

        out = agg._add_integrated_features(_merged_frame())
        assert out.attrs["integrated_features"] is True


# ════════════════════════════════════════════════════════════════
# Блоки признаков по отдельности
# ════════════════════════════════════════════════════════════════


class TestBtcLeaderFeatures:
    def test_adds_expected_columns(self):
        out = agg._add_btc_leader_features(_merged_frame(), MAIN)
        for h in (1, 4, 8, 24):
            assert f"btc_return_{h}h" in out.columns
        assert "btc_volatility_24h" in out.columns

    def test_values_are_shared_across_pairs(self):
        """Фон ведущей монеты одинаков для всех пар на одной дате."""
        out = agg._add_btc_leader_features(_merged_frame(), MAIN)
        last_date = out["date"].max()
        rows = out[out["date"] == last_date]
        assert rows["btc_return_24h"].nunique(dropna=False) == 1

    def test_missing_leader_is_safe(self):
        out = agg._add_btc_leader_features(_merged_frame(), "NOPE/USDT")
        assert len(out) == 2 * N_PER_PAIR


class TestCrossPairRatios:
    def test_leader_ratio_is_one(self):
        out = agg._add_cross_pair_ratios(_merged_frame(), MAIN, set())
        btc_rows = out[out["series"] == MAIN]
        assert (btc_rows["pair_btc_ratio"] == 1.0).all()
        assert (btc_rows["pair_btc_ratio_change_24h"] == 0.0).all()

    def test_alt_ratio_is_price_quotient(self):
        df = _merged_frame()
        out = agg._add_cross_pair_ratios(df, MAIN, set())

        last_date = out["date"].max()
        alt = out[(out["series"] == ALT) & (out["date"] == last_date)].iloc[0]
        btc = df[(df["series"] == MAIN) & (df["date"] == last_date)].iloc[0]
        assert alt["pair_btc_ratio"] == pytest.approx(alt["close_price"] / btc["close_price"])

    def test_no_leader_is_noop(self):
        df = _merged_frame()
        out = agg._add_cross_pair_ratios(df, "", set())
        assert "pair_btc_ratio" not in out.columns

    def test_helper_column_is_dropped(self):
        out = agg._add_cross_pair_ratios(_merged_frame(), MAIN, set())
        assert "_btc_close" not in out.columns


class TestMarketDerivativeAggregates:
    def test_survives_all_nan_funding(self):
        df = _merged_frame()
        df["funding_rate"] = np.nan
        out = agg._add_market_derivative_aggregates(df, set())
        assert len(out) == len(df)

    def test_survives_missing_funding_column(self):
        df = _merged_frame()
        out = agg._add_market_derivative_aggregates(df, set())
        assert len(out) == len(df)


# ════════════════════════════════════════════════════════════════
# preprocessing_data: чистка полного ряда
# ════════════════════════════════════════════════════════════════


def _preprocessing_input() -> pd.DataFrame:
    """Кадр с NaN и ±inf в индикаторной колонке."""
    df = _merged_frame()
    df["news_hour"] = df["date"]
    df["rsi"] = np.linspace(20.0, 80.0, len(df))
    df.loc[5, "rsi"] = np.nan
    df.loc[7, "rsi"] = np.inf
    df.loc[9, "rsi"] = -np.inf
    return df


class TestPreprocessingDataCleansFullSeries:
    def test_full_std_has_no_nan_or_inf(self):
        src = _preprocessing_input()
        processed, features = agg.preprocessing_data(src.copy())

        full = processed["df_full_std"][features]
        assert not full.isna().to_numpy().any(), (
            "полный ряд для инференса унёс NaN — модель увидит не тот кадр, на котором училась"
        )
        assert np.isfinite(full.to_numpy()).all(), "в полном ряду остались ±inf"

    def test_original_frame_is_not_scaled(self):
        src = _preprocessing_input()
        processed, _features = agg.preprocessing_data(src.copy())

        original = processed["df_original"]
        assert original["close_price"].max() > 1000.0, (
            "df_original оказался отмасштабирован — мутация исходного кадра"
        )

    def test_train_and_full_use_the_same_cleaning(self):
        src = _preprocessing_input()
        processed, features = agg.preprocessing_data(src.copy())

        train = processed["df_train_std"][features]
        assert not train.isna().to_numpy().any()
        assert np.isfinite(train.to_numpy()).all()

    def test_dead_keys_are_gone(self):
        src = _preprocessing_input()
        processed, _ = agg.preprocessing_data(src.copy())
        for dead in ("X_test_std", "y_test", "y_test_std_scaled", "df_test_std"):
            assert dead not in processed, f"{dead} — мёртвый ключ удалённой test-ветки"


class TestImputeNumeric:
    def test_prices_are_forward_and_back_filled(self):
        frame = pd.DataFrame({"close_price": [np.nan, 1.0, np.nan, 3.0, np.nan]})
        out = agg._impute_numeric(
            frame.copy(), ["close_price"], [], ["close_price"], pd.Series({"close_price": 0.0})
        )
        assert not out["close_price"].isna().any()
        assert out["close_price"].iloc[0] == 1.0  # bfill на голове

    def test_indicators_use_train_median(self):
        frame = pd.DataFrame({"rsi": [np.nan, np.nan, np.nan]})
        medians = pd.Series({"rsi": 55.0})
        out = agg._impute_numeric(frame.copy(), [], ["rsi"], ["rsi"], medians)
        assert (out["rsi"] == 55.0).all()

    def test_infinities_are_removed(self):
        frame = pd.DataFrame({"x": [np.inf, -np.inf, 1.0]})
        medians = pd.Series({"x": 0.0})
        out = agg._impute_numeric(frame.copy(), [], [], ["x"], medians)
        assert np.isfinite(out["x"].to_numpy()).all()
