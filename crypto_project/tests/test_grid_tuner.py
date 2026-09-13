"""тюнинг-харнесс грида: метрики (PBO / per-block Sharpe / fold OOS) + smoke tune_grid.

ML-фильтр выключен (signal_pairs=None) ⇒ независимость от обученных моделей.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from crypto_analysis.trading.grid_tuner import (
    compute_pbo,
    fold_oos_sharpe,
    sharpe_per_block,
    tune_grid,
)


def _osc_history(n=2500, period=10, amp=0.06, base=100.0, noise=0.0005, seed=1):
    rng = np.random.default_rng(seed)
    i = np.arange(n)
    close = base * (1 + amp * np.sin(2 * np.pi * i / period)) + rng.normal(0, base * noise, n)
    close = np.clip(close, 1.0, None)
    return pd.DataFrame(
        {
            "date": pd.date_range("2025-01-01", periods=n, freq="h"),
            "close_price": close,
            "high_price": close * 1.002,
            "low_price": close * 0.998,
        }
    )


class TestComputePBO:
    def test_dominant_config_zero_pbo(self):
        # config0 лучший в КАЖДОМ блоке → лучший-IS всегда топ OOS → PBO=0
        perf = np.array([[3, 3, 3, 3], [2, 2, 2, 2], [1, 1, 1, 1]], dtype=float)
        assert compute_pbo(perf) == 0.0

    def test_range_valid(self):
        rng = np.random.default_rng(0)
        perf = rng.normal(size=(8, 6))
        pbo = compute_pbo(perf)
        assert 0.0 <= pbo <= 1.0

    def test_too_few_configs_nan(self):
        assert np.isnan(compute_pbo(np.array([[1.0, 2.0, 3.0, 4.0]])))


class TestBlockAndFoldMetrics:
    def test_sharpe_per_block_shape(self):
        rng = np.random.default_rng(0)
        r = rng.normal(0.01, 0.05, 600)
        v = sharpe_per_block(r, 6)
        assert v.shape == (6,)
        assert np.all(np.isfinite(v))

    def test_constant_returns_zero_sharpe(self):
        v = sharpe_per_block(np.ones(120), 4)
        assert np.allclose(v, 0.0)  # std=0 → sharpe nan → 0.0

    def test_fold_oos_sharpe_finite(self):
        rng = np.random.default_rng(0)
        r = rng.normal(0.02, 0.05, 1000)
        folds = [
            (np.arange(0, 400), np.arange(400, 700)),
            (np.arange(0, 700), np.arange(700, 1000)),
        ]
        sr = fold_oos_sharpe(r, folds)
        assert np.isfinite(sr)

    def test_fold_oos_sharpe_no_signal_neg_inf(self):
        folds = [(np.arange(0, 400), np.arange(400, 700))]
        assert np.isneginf(fold_oos_sharpe(np.zeros(700), folds))


class TestTuneGridSmoke:
    def test_runs_and_returns_valid_dict(self):
        h = _osc_history()
        signals = pd.DataFrame({"hmm_state": np.zeros(len(h), dtype=int)})
        adx = pd.Series([15.0] * len(h))
        res = tune_grid(
            h,
            signals,
            adx,
            "BTC_USDT",
            n_trials=6,
            n_folds=3,
            purge_bars=12,
            min_train_size=600,
            n_blocks=6,
            min_trades=3,
            seed=7,
        )
        assert res["currency"] == "BTC_USDT"
        assert res["n_trials"] == 6
        assert {"min_range_pct", "max_adx", "num_levels"}.issubset(res["best_params"])
        assert res["best_oos_sharpe"] > -1e8  # хоть один валидный фолд
        if res["pbo"] is not None:
            assert 0.0 <= res["pbo"] <= 1.0
        if res["deflated_sharpe"] is not None:
            assert 0.0 <= res["deflated_sharpe"] <= 1.0
