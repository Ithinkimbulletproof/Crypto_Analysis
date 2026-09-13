"""
Fractional Differentiation (FFD) tests.

Покрытие:

* `ffd_weights`: рекурсия w_k = -w_{k-1} * (d-k+1)/k, edge cases
  (d=0 → identity, d=1 → classic diff), tau-усечение, max_window cap.
* `ffd_transform_array`: warm-up NaN, NaN propagation внутри окна,
  длинный массив через stride tricks.
* `find_optimal_d`: random-walk → требует высокий d, stationary AR(1)
  → находит низкий d, constant series → fallback max_d с WARN.
* `FractionalDifferentiator`:
    - fit per-series / wildcard
    - transform chunk-aware (нет leak'а через chunk boundary)
    - transform multi-series (groupby по series + chunk)
    - persistence save/load round-trip
    - default_d fallback при отсутствии записи
* Cross-check с `tsfracdiff` (внешняя библиотека) на согласованность
  результата на одной series без chunk'ов.
* Integration: `FeatureEngineer.create_fracdiff_features` добавляет
  fracdiff_* колонки, флаг `ENABLE_FRACTIONAL_DIFF=0` отключает.
* Full pipeline `engineer_features` остаётся работающим, не падает.
"""

from __future__ import annotations

import json
from datetime import UTC
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from crypto_analysis.ml_models.feature_engineering import FeatureEngineer
from crypto_analysis.ml_models.fractional_diff import (
    FractionalDifferentiator,
    apply_fracdiff_to_df,
    ffd_transform_array,
    ffd_weights,
    find_optimal_d,
)

UTC = UTC


# ──────────────────────────────────────────────────────────────────────
# ffd_weights
# ──────────────────────────────────────────────────────────────────────


class TestFFDWeights:
    def test_identity_for_d_zero(self):
        w = ffd_weights(0.0)
        np.testing.assert_array_equal(w, np.array([1.0]))

    def test_classic_diff_for_d_one(self):
        w = ffd_weights(1.0)
        np.testing.assert_allclose(w, np.array([-1.0, 1.0]))

    def test_last_weight_is_one(self):
        """w_0 = 1.0 всегда — в historical-order это последний элемент."""
        for d in (0.1, 0.25, 0.5, 0.75, 0.99):
            w = ffd_weights(d)
            assert w[-1] == 1.0

    def test_recursion_consistency(self):
        """Проверка рекурсии w_k = -w_{k-1} * (d - k + 1) / k."""
        d = 0.4
        w = ffd_weights(d, tau=1e-6, max_window=20)
        # w отдан в historical-order: [w_K, w_{K-1}, ..., w_0]
        # Развернём в forward-order
        w_fwd = w[::-1]
        for k in range(1, len(w_fwd)):
            expected = -w_fwd[k - 1] * (d - k + 1) / k
            np.testing.assert_allclose(w_fwd[k], expected, rtol=1e-12)

    def test_tau_truncation_smaller_tau_longer_window(self):
        w_loose = ffd_weights(0.4, tau=1e-2)
        w_tight = ffd_weights(0.4, tau=1e-5)
        assert len(w_loose) < len(w_tight)

    def test_max_window_cap(self):
        """При очень малом d (длинный хвост) max_window обрезает раньше tau."""
        w = ffd_weights(0.05, tau=1e-12, max_window=10)
        assert len(w) <= 11  # включая w_0 на конце

    def test_invalid_tau_raises(self):
        with pytest.raises(ValueError):
            ffd_weights(0.4, tau=0.0)
        with pytest.raises(ValueError):
            ffd_weights(0.4, tau=-1.0)

    def test_invalid_max_window_raises(self):
        with pytest.raises(ValueError):
            ffd_weights(0.4, max_window=0)

    def test_invalid_d_raises(self):
        with pytest.raises(ValueError):
            ffd_weights(np.nan)
        with pytest.raises(ValueError):
            ffd_weights(np.inf)


# ──────────────────────────────────────────────────────────────────────
# ffd_transform_array
# ──────────────────────────────────────────────────────────────────────


class TestFFDTransformArray:
    def test_warmup_nans(self):
        """Первые (K-1) баров — NaN, дальше — числа."""
        w = ffd_weights(0.4, tau=1e-3, max_window=50)
        k = len(w)
        rng = np.random.default_rng(7)
        x = rng.normal(0, 1, 200)
        out = ffd_transform_array(x, w)
        assert np.all(np.isnan(out[: k - 1]))
        assert not np.any(np.isnan(out[k - 1 :]))

    def test_d_zero_returns_input_with_warmup_zero(self):
        """d=0 → w=[1], значит transform = identity (без warm-up)."""
        x = np.arange(10, dtype=np.float64)
        w = ffd_weights(0.0)
        out = ffd_transform_array(x, w)
        np.testing.assert_array_equal(out, x)

    def test_d_one_returns_diff(self):
        """d=1, w=[-1, 1], transform(x)[t] = x[t] - x[t-1]."""
        x = np.array([10.0, 12.0, 11.0, 15.0, 14.0])
        w = ffd_weights(1.0)
        out = ffd_transform_array(x, w)
        # warm-up = 1 NaN, дальше diff
        assert np.isnan(out[0])
        np.testing.assert_allclose(out[1:], np.diff(x))

    def test_nan_inside_window_propagates(self):
        """NaN внутри окна → результат NaN (нет тихого fillna)."""
        w = ffd_weights(0.4, tau=1e-3, max_window=10)
        k = len(w)
        x = np.arange(30, dtype=np.float64)
        x[10] = np.nan
        out = ffd_transform_array(x, w)
        # все позиции, окно которых пересекает индекс 10, должны быть NaN
        for i in range(10, min(10 + k, 30)):
            assert np.isnan(out[i]), f"position {i} expected NaN"

    def test_empty_input(self):
        out = ffd_transform_array(np.array([]), ffd_weights(0.4))
        assert out.shape == (0,)

    def test_too_short_input(self):
        w = ffd_weights(0.4, tau=1e-3, max_window=100)
        x = np.arange(5, dtype=np.float64)
        out = ffd_transform_array(x, w)
        assert np.all(np.isnan(out))
        assert out.shape == x.shape


# ──────────────────────────────────────────────────────────────────────
# find_optimal_d (ADF-based)
# ──────────────────────────────────────────────────────────────────────


class TestFindOptimalD:
    def test_stationary_series_returns_small_d(self):
        """Стационарный AR(1) с малым коэффициентом → small d достаточно."""
        rng = np.random.default_rng(0)
        n = 1500
        # x_t = 0.1 * x_{t-1} + eps — почти white noise, ADF уже на raw < 0.05
        x = np.zeros(n)
        for t in range(1, n):
            x[t] = 0.1 * x[t - 1] + rng.normal(0, 1)
        d = find_optimal_d(x, precision=0.05)
        # достаточно крошечного d (или вообще близкого к min_d)
        assert d <= 0.2

    def test_random_walk_requires_larger_d(self):
        """Random walk = unit root → нужен ощутимый d."""
        rng = np.random.default_rng(1)
        n = 2000
        x = rng.normal(0, 1, n).cumsum()
        d = find_optimal_d(x, precision=0.05)
        # random walk обычно требует d >= 0.3-0.4
        assert d >= 0.2

    def test_constant_series_falls_back_to_max_d(self):
        """Константа → ADF на дифф всё равно даст p=1 → fallback max_d."""
        x = np.ones(500, dtype=np.float64) * 42.0
        d = find_optimal_d(x, min_d=0.1, max_d=0.9, precision=0.05)
        assert d == pytest.approx(0.9)

    def test_invalid_bounds_raises(self):
        with pytest.raises(ValueError):
            find_optimal_d(np.zeros(500), min_d=0.5, max_d=0.5)
        with pytest.raises(ValueError):
            find_optimal_d(np.zeros(500), precision=0.0)


# ──────────────────────────────────────────────────────────────────────
# FractionalDifferentiator: fit / transform
# ──────────────────────────────────────────────────────────────────────


def _make_random_walk_df(
    n: int = 1500,
    series: str = "BTC/USDT",
    start_price: float = 30000.0,
    seed: int = 0,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rets = rng.normal(0, 0.005, n)
    prices = start_price * np.exp(rets.cumsum())
    dates = pd.date_range("2024-01-01", periods=n, freq="h", tz=UTC)
    return pd.DataFrame(
        {
            "series": [series] * n,
            "date": dates,
            "close_price": prices,
            "volume": rng.uniform(100, 1000, n),
        }
    )


class TestFractionalDifferentiatorFit:
    def test_fit_per_series_populates_orders(self):
        df = pd.concat(
            [
                _make_random_walk_df(series="BTC/USDT", seed=0),
                _make_random_walk_df(series="ETH/USDT", seed=1),
            ],
            ignore_index=True,
        )
        fd = FractionalDifferentiator(features=["close_price"])
        fd.fit(df)
        assert ("BTC/USDT", "close_price") in fd.orders
        assert ("ETH/USDT", "close_price") in fd.orders
        # оба d ∈ [0, 1]
        for d in fd.orders.values():
            assert 0.0 <= d <= 1.0

    def test_fit_wildcard_when_no_series(self):
        df = _make_random_walk_df(series="BTC/USDT").drop(columns=["series"])
        fd = FractionalDifferentiator(features=["close_price"])
        fd.fit(df, per_series=False)
        assert ("*", "close_price") in fd.orders

    def test_fit_skips_missing_features(self):
        df = _make_random_walk_df()
        fd = FractionalDifferentiator(features=["close_price", "no_such_col"])
        fd.fit(df)
        # close_price есть, no_such_col — нет: только один ключ
        assert ("BTC/USDT", "close_price") in fd.orders
        assert ("BTC/USDT", "no_such_col") not in fd.orders

    def test_fit_empty_df_noop(self):
        fd = FractionalDifferentiator(features=["close_price"])
        out = fd.fit(pd.DataFrame())
        assert out is fd
        assert fd.orders == {}


class TestFractionalDifferentiatorTransform:
    def test_adds_fracdiff_columns(self):
        df = _make_random_walk_df(n=500)
        fd = FractionalDifferentiator(features=["close_price", "volume"])
        fd.orders[("BTC/USDT", "close_price")] = 0.4
        fd.orders[("BTC/USDT", "volume")] = 0.5
        out = fd.transform(df)
        assert "fracdiff_close_price" in out.columns
        assert "fracdiff_volume" in out.columns
        assert "close_price" in out.columns  # raw не тронут

    def test_default_d_fallback_when_no_record(self):
        """Без сохранённого d используется default_d."""
        df = _make_random_walk_df(n=500)
        fd = FractionalDifferentiator(features=["close_price"], default_d=0.3)
        out = fd.transform(df)
        # без orders применяется default_d, transform должен дать non-NaN
        # после warm-up.
        non_nan = out["fracdiff_close_price"].dropna()
        assert len(non_nan) > 0

    def test_chunk_isolation_no_leak(self):
        """
        Критический тест: после chunk boundary fracdiff в новом chunk
        не должен зависеть от старых значений. Поставим два chunk с
        радикально разным уровнем close_price — если weights утекли,
        первые баров второго chunk были бы огромные (старый close
        × вес ~0.4).
        """
        n_each = 800
        rng = np.random.default_rng(123)
        prices_a = 30_000 + rng.normal(0, 100, n_each).cumsum()
        prices_b = 1_000 + rng.normal(0, 5, n_each).cumsum()
        dates = pd.date_range("2024-01-01", periods=2 * n_each, freq="h", tz=UTC)
        df = pd.DataFrame(
            {
                "series": ["BTC/USDT"] * (2 * n_each),
                "date": dates,
                "close_price": np.concatenate([prices_a, prices_b]),
                "chunk_id": [0] * n_each + [1] * n_each,
            }
        )

        fd = FractionalDifferentiator(
            features=["close_price"],
            default_d=0.4,
        )
        out = fd.transform(df)

        # Сравним с отдельным transform на чистом prices_b — должно
        # совпасть с fracdiff в индексах второго chunk.
        df_b = pd.DataFrame(
            {
                "series": ["BTC/USDT"] * n_each,
                "date": dates[n_each:],
                "close_price": prices_b,
            }
        )
        fd2 = FractionalDifferentiator(
            features=["close_price"],
            default_d=0.4,
        )
        out_b = fd2.transform(df_b)

        np.testing.assert_allclose(
            out["fracdiff_close_price"].iloc[n_each:].to_numpy(),
            out_b["fracdiff_close_price"].to_numpy(),
            equal_nan=True,
        )

    def test_multi_series_independence(self):
        """Transform по series не смешивает BTC и ETH."""
        df_btc = _make_random_walk_df(series="BTC/USDT", seed=0)
        df_eth = _make_random_walk_df(series="ETH/USDT", seed=1)
        df = pd.concat([df_btc, df_eth], ignore_index=True)
        fd = FractionalDifferentiator(
            features=["close_price"],
            default_d=0.4,
        )
        out = fd.transform(df)

        # Cross-check: транформ только BTC отдельно даёт тот же результат
        fd2 = FractionalDifferentiator(
            features=["close_price"],
            default_d=0.4,
        )
        out_btc_only = fd2.transform(df_btc)
        btc_slice = out[out["series"] == "BTC/USDT"]["fracdiff_close_price"]
        np.testing.assert_allclose(
            btc_slice.to_numpy(),
            out_btc_only["fracdiff_close_price"].to_numpy(),
            equal_nan=True,
        )

    def test_empty_df_returns_copy(self):
        fd = FractionalDifferentiator(features=["close_price"])
        out = fd.transform(pd.DataFrame())
        assert out.empty

    def test_no_matching_features(self):
        df = pd.DataFrame({"foo": [1, 2, 3]})
        fd = FractionalDifferentiator(features=["close_price"])
        out = fd.transform(df)
        assert "fracdiff_close_price" not in out.columns

    def test_per_series_lookup_then_wildcard_then_default(self):
        fd = FractionalDifferentiator(
            features=["close_price"],
            default_d=0.7,
        )
        fd.orders[("*", "close_price")] = 0.5
        fd.orders[("BTC/USDT", "close_price")] = 0.3
        assert fd.get_d("close_price", "BTC/USDT") == 0.3
        assert fd.get_d("close_price", "ETH/USDT") == 0.5
        assert fd.get_d("not_in_orders", "BTC/USDT") == 0.7


class TestFractionalDifferentiatorPersistence:
    def test_save_load_roundtrip(self, tmp_path: Path):
        fd = FractionalDifferentiator(
            features=["close_price", "volume"],
            default_d=0.45,
        )
        fd.orders[("BTC/USDT", "close_price")] = 0.42
        fd.orders[("ETH/USDT", "close_price")] = 0.55
        fd.orders[("*", "volume")] = 0.6

        p = tmp_path / "fracdiff_orders.json"
        fd.save(p)
        assert p.exists()

        fd2 = FractionalDifferentiator.load(p)
        assert fd2.default_d == 0.45
        assert fd2.orders[("BTC/USDT", "close_price")] == pytest.approx(0.42)
        assert fd2.orders[("ETH/USDT", "close_price")] == pytest.approx(0.55)
        assert fd2.orders[("*", "volume")] == pytest.approx(0.6)
        assert set(fd2.features) == {"close_price", "volume"}

    def test_load_missing_file(self, tmp_path: Path):
        p = tmp_path / "does_not_exist.json"
        fd = FractionalDifferentiator.load(p)
        assert fd.orders == {}
        assert fd.features == []

    def test_load_malformed_keys_ignored(self, tmp_path: Path):
        p = tmp_path / "malformed.json"
        p.write_text(
            json.dumps(
                {
                    "features": ["close_price"],
                    "orders": {
                        "BTC/USDT|close_price": 0.4,
                        "invalid_no_pipe_separator": 0.99,
                    },
                }
            ),
            encoding="utf-8",
        )
        fd = FractionalDifferentiator.load(p)
        assert fd.orders == {("BTC/USDT", "close_price"): 0.4}


# ──────────────────────────────────────────────────────────────────────
# Cross-check with tsfracdiff (external library)
# ──────────────────────────────────────────────────────────────────────


class TestTsFracdiffCrossCheck:
    """
    Не пытаемся побитово совпасть с tsfracdiff (он использует expanding-
    окно и Phillips-Perron, мы — FFD и ADF), но проверяем:

    1. Наш FFD на random walk даёт stationary series по ADF p<0.05
       (это primary contract).
    2. tsfracdiff на тех же данных запускается без ошибок и тоже
       находит какой-то d ∈ (0, 1).

    Это даёт защиту от регрессии — если кто-то сломает рекурсию весов
    или ADF-вызов, тест упадёт. И одновременно остаёмся независимы от
    конкретного выбора (significance/unitRootTest) tsfracdiff.
    """

    def test_our_ffd_passes_adf_on_random_walk(self):
        from statsmodels.tsa.stattools import adfuller

        rng = np.random.default_rng(2026)
        n = 1500
        x = rng.normal(0, 1, n).cumsum()

        d_ours = find_optimal_d(x, precision=0.05)
        w = ffd_weights(d_ours)
        diffed = ffd_transform_array(x, w)
        clean = diffed[~np.isnan(diffed)]
        p = adfuller(clean, autolag="AIC")[1]
        assert p < 0.05, f"Our FFD не сделал series stationary (p={p}, d={d_ours})"
        assert 0.0 < d_ours < 1.0

    def test_tsfracdiff_runs_on_same_input(self):
        try:
            from tsfracdiff import FractionalDifferentiator as TsFD
        except ImportError:
            pytest.skip("tsfracdiff not installed")

        rng = np.random.default_rng(2026)
        n = 1500
        x = rng.normal(0, 1, n).cumsum()

        ts_fd = TsFD(significance=0.05, precision=0.05)
        ts_out = ts_fd.FitTransform(pd.DataFrame({"x": x}))
        # tsfracdiff отбрасывает warm-up строки — n_out < n. Главное, что
        # transform отработал, что-то осталось и orders заполнен.
        assert ts_out.shape[1] == 1
        assert ts_out.shape[0] > 0
        assert ts_out.shape[0] <= n
        assert 0.0 < float(ts_fd.orders[0]) <= 1.0


# ──────────────────────────────────────────────────────────────────────
# Integration with FeatureEngineer
# ──────────────────────────────────────────────────────────────────────


class TestFeatureEngineerIntegration:
    def test_create_fracdiff_features_adds_columns(self):
        fe = FeatureEngineer()
        df = _make_random_walk_df(n=600)
        # Также добавим volume (входит в DEFAULT_FRACDIFF_FEATURES)
        out = fe.create_fracdiff_features(df)
        assert "fracdiff_close_price" in out.columns
        assert "fracdiff_volume" in out.columns
        # raw не мутирован
        np.testing.assert_allclose(
            out["close_price"].to_numpy(),
            df["close_price"].to_numpy(),
        )

    def test_disabled_via_env(self, monkeypatch):
        fe = FeatureEngineer()
        df = _make_random_walk_df(n=300)
        monkeypatch.setenv("ENABLE_FRACTIONAL_DIFF", "0")
        out = fe.create_fracdiff_features(df)
        assert "fracdiff_close_price" not in out.columns
        monkeypatch.setenv("ENABLE_FRACTIONAL_DIFF", "False")
        out2 = fe.create_fracdiff_features(df)
        assert "fracdiff_close_price" not in out2.columns

    def test_empty_df_passthrough(self):
        fe = FeatureEngineer()
        out = fe.create_fracdiff_features(pd.DataFrame())
        assert out.empty

    def test_no_matching_features(self):
        fe = FeatureEngineer()
        df = pd.DataFrame({"foo": [1, 2, 3], "bar": [4, 5, 6]})
        out = fe.create_fracdiff_features(df)
        # никаких fracdiff_* колонок не должно быть
        assert not any(c.startswith("fracdiff_") for c in out.columns)

    def test_chunk_aware_in_engineer(self):
        """Внутри create_fracdiff_features при наличии chunk_id обработка
        chunk-aware (это уже покрыто на уровне FractionalDifferentiator,
        но дополнительный smoke не помешает)."""
        fe = FeatureEngineer()
        n_each = 400
        rng = np.random.default_rng(11)
        prices_a = 30_000 + rng.normal(0, 100, n_each).cumsum()
        prices_b = 1_000 + rng.normal(0, 5, n_each).cumsum()
        dates = pd.date_range("2024-01-01", periods=2 * n_each, freq="h", tz=UTC)
        df = pd.DataFrame(
            {
                "series": ["BTC/USDT"] * (2 * n_each),
                "date": dates,
                "close_price": np.concatenate([prices_a, prices_b]),
                "chunk_id": [0] * n_each + [1] * n_each,
            }
        )
        out = fe.create_fracdiff_features(df)
        # Просто smoke: колонка существует, есть non-NaN значения в каждом chunk
        chunk0_nonnan = out.loc[out["chunk_id"] == 0, "fracdiff_close_price"].dropna()
        chunk1_nonnan = out.loc[out["chunk_id"] == 1, "fracdiff_close_price"].dropna()
        assert len(chunk0_nonnan) > 0
        assert len(chunk1_nonnan) > 0

    def test_full_engineer_features_pipeline_works(self):
        """End-to-end smoke: полный pipeline `engineer_features`
        включает create_fracdiff_features и не падает."""
        fe = FeatureEngineer()
        n = 400
        rng = np.random.default_rng(7)
        prices = 30_000 + rng.normal(0, 100, n).cumsum()
        df = pd.DataFrame(
            {
                "cryptocurrency": ["BTC/USDT"] * n,
                "series": ["BTC/USDT"] * n,
                "date": pd.date_range("2024-01-01", periods=n, freq="h", tz=UTC),
                "open_price": prices,
                "high_price": prices * 1.005,
                "low_price": prices * 0.995,
                "close_price": prices,
                "volume": rng.uniform(100, 1000, n),
            }
        )
        out = fe.engineer_features(df)
        # Phase 3.0 column должен присутствовать
        assert "fracdiff_close_price" in out.columns
        assert "fracdiff_high_price" in out.columns
        assert "fracdiff_low_price" in out.columns
        assert "fracdiff_volume" in out.columns


# ──────────────────────────────────────────────────────────────────────
# apply_fracdiff_to_df helper
# ──────────────────────────────────────────────────────────────────────


class TestApplyFracdiffToDf:
    def test_uses_loaded_orders(self, tmp_path: Path):
        p = tmp_path / "orders.json"
        # сохранённый d для BTC|close_price
        FractionalDifferentiator(
            features=["close_price"],
            orders={("BTC/USDT", "close_price"): 0.3},
            default_d=0.7,
        ).save(p)

        df = _make_random_walk_df(n=400)
        out = apply_fracdiff_to_df(
            df,
            features=["close_price"],
            orders_path=p,
            default_d=0.7,
        )
        assert "fracdiff_close_price" in out.columns
        # smoke — non-NaN после warm-up
        assert out["fracdiff_close_price"].dropna().size > 0

    def test_missing_features_noop(self):
        df = pd.DataFrame({"foo": [1, 2, 3]})
        out = apply_fracdiff_to_df(df, features=["close_price"])
        assert out is df  # ровно тот же объект (no-op fast path)

    def test_default_d_used_when_no_orders_path(self):
        df = _make_random_walk_df(n=300)
        out = apply_fracdiff_to_df(
            df,
            features=["close_price"],
            orders_path=None,
            default_d=0.5,
        )
        assert "fracdiff_close_price" in out.columns
