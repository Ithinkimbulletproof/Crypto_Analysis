"""GridParams + param-override в compute_grid_params; G0.4 — apply_fee_floor.

* дефолты GridParams == модульные константы (поведение БЕЗ params не меняется)
* params=None эквивалентно params=DEFAULT_GRID_PARAMS
* инжектируемые params реально меняют фильтры/сайзинг
* apply_fee_floor поднимает узкий шаг до round-trip-fee + edge
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from crypto_analysis.trading.grid_trading import (
    DEFAULT_GRID_PARAMS,
    GRID_ATR_WINDOW,
    GRID_BB_WINDOW,
    GRID_BLOCK_STRONG_SIGNAL,
    GRID_FEE_PER_FILL,
    GRID_MAX_ADX,
    GRID_MAX_OPEN_FILLS,
    GRID_MIN_NET_EDGE,
    GRID_MIN_RANGE_PCT,
    GRID_NUM_LEVELS,
    _compute_atr,
    _compute_bb,
    apply_fee_floor,
    compute_grid_params,
)
from crypto_analysis.trading.strategy_utils import compute_atr_series, compute_bb_series


class TestDefaultsMatchConstants:
    """Дефолты dataclass == константы ⇒ существующее поведение не сдвинуто."""

    def test_defaults(self):
        p = DEFAULT_GRID_PARAMS
        assert p.max_adx == GRID_MAX_ADX
        assert p.min_range_pct == GRID_MIN_RANGE_PCT
        assert p.num_levels == GRID_NUM_LEVELS
        assert p.max_fills == GRID_MAX_OPEN_FILLS
        assert p.block_strong_signal == GRID_BLOCK_STRONG_SIGNAL
        assert p.fee_per_fill == GRID_FEE_PER_FILL
        assert p.min_net_edge == GRID_MIN_NET_EDGE


class TestParamOverrideEquivalence:
    def test_none_equals_default(self):
        kw = {"bb_width_pct": 0.05, "atr_pct": 0.02, "adx_value": 15.0, "hmm_state": 0}
        a = compute_grid_params(**kw, params=None)
        b = compute_grid_params(**kw, params=DEFAULT_GRID_PARAMS)
        assert a == b
        assert a["active"] is True


class TestParamOverrideChangesBehavior:
    def test_min_range_blocks_bb_narrow(self):
        p = replace(DEFAULT_GRID_PARAMS, min_range_pct=0.10)
        r = compute_grid_params(
            bb_width_pct=0.05, atr_pct=0.02, adx_value=15.0, hmm_state=0, params=p
        )
        assert r["active"] is False
        assert r["block_reason"] == "bb_narrow"

    def test_max_adx_blocks_trend(self):
        p = replace(DEFAULT_GRID_PARAMS, max_adx=10.0)
        r = compute_grid_params(
            bb_width_pct=0.05, atr_pct=0.02, adx_value=20.0, hmm_state=0, params=p
        )
        assert r["active"] is False
        assert r["block_reason"] == "adx"

    def test_hmm_blocks_regardless(self):
        r = compute_grid_params(
            bb_width_pct=0.05, atr_pct=0.02, adx_value=15.0, hmm_state=2, params=DEFAULT_GRID_PARAMS
        )
        assert r["active"] is False
        assert r["block_reason"] == "hmm"

    def test_block_strong_signal_toggle(self):
        base_kw = {
            "bb_width_pct": 0.05,
            "atr_pct": 0.02,
            "adx_value": 15.0,
            "hmm_state": 0,
            "ml_signal": "LONG",
            "ml_signal_strength": "very_strong",
        }
        # default flag False → сильный сигнал НЕ блокирует
        assert compute_grid_params(**base_kw, params=DEFAULT_GRID_PARAMS)["active"] is True
        # включаем флаг → блок
        p_on = replace(DEFAULT_GRID_PARAMS, block_strong_signal=True)
        r = compute_grid_params(**base_kw, params=p_on)
        assert r["active"] is False
        assert r["block_reason"] == "ml_signal"

    def test_size_scale_affects_order_size(self):
        wide = replace(DEFAULT_GRID_PARAMS, size_scale_max=3.0)
        narrow = replace(DEFAULT_GRID_PARAMS, size_scale_max=1.0)
        kw = {"bb_width_pct": 0.20, "atr_pct": 0.02, "adx_value": 15.0, "hmm_state": 0}
        big = compute_grid_params(**kw, params=wide)["order_size_usd"]
        small = compute_grid_params(**kw, params=narrow)["order_size_usd"]
        assert big > small


class TestFeeFloor:
    def test_raises_narrow_step(self):
        # min_step = 100 * (0.002 + 0.0005) = 0.25
        assert apply_fee_floor(0.10, 100.0, DEFAULT_GRID_PARAMS) == 0.25

    def test_keeps_wide_step(self):
        assert apply_fee_floor(0.50, 100.0, DEFAULT_GRID_PARAMS) == 0.50

    def test_custom_edge(self):
        p = replace(DEFAULT_GRID_PARAMS, min_net_edge=0.008)  # 0.002+0.008=0.01
        assert abs(apply_fee_floor(0.1, 100.0, p) - 1.0) < 1e-9

    def test_noop_on_bad_price(self):
        assert apply_fee_floor(0.1, 0.0, DEFAULT_GRID_PARAMS) == 0.1


# =====================================================================
# Сторож на расхождение live/backtest в индикаторах грида
# =====================================================================


class TestIndicatorsMatchStrategyUtils:
    """Live-грид и бэктест обязаны считать BB и ATR ОДНОЙ реализацией.

    Раньше в grid_trading лежали свои копии, причём BB считался с
    ПОПУЛЯЦИОННЫМ σ (деление на len), а grid_backtest использовал
    strategy_utils.compute_bb_series с выборочным (ddof=1). При window=20
    это ~2.6% разницы в σ — то есть фильтр «BB width >= GRID_MIN_RANGE_PCT»
    применялся к разным числам, и бэктест грида мерил не ту стратегию,
    которая торгует.
    """

    @staticmethod
    def _ohlc(n: int = 120, seed: int = 4) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        close = 100.0 + np.cumsum(rng.normal(0.0, 0.7, n))
        close = np.maximum(close, 1.0)
        return pd.DataFrame(
            {
                "close_price": close,
                "high_price": close * 1.004,
                "low_price": close * 0.996,
            }
        )

    def test_bb_matches_compute_bb_series(self):
        df = self._ohlc()
        lower, upper = compute_bb_series(df["close_price"], GRID_BB_WINDOW)
        got = _compute_bb(df)
        assert got is not None
        assert got[0] == pytest.approx(float(lower.iloc[-1]))
        assert got[1] == pytest.approx(float(upper.iloc[-1]))

    def test_atr_matches_compute_atr_series(self):
        df = self._ohlc()
        expected = compute_atr_series(
            df["high_price"], df["low_price"], df["close_price"], GRID_ATR_WINDOW
        ).iloc[-1]
        got = _compute_atr(df)
        assert got is not None
        assert got == pytest.approx(float(expected))

    def test_short_history_returns_none(self):
        short = self._ohlc(n=GRID_BB_WINDOW - 1)
        assert _compute_bb(short) is None
        assert _compute_atr(self._ohlc(n=GRID_ATR_WINDOW)) is None

    def test_own_adx_copy_is_gone(self):
        import crypto_analysis.trading.grid_trading as gt

        assert not hasattr(gt, "_compute_adx"), (
            "собственная копия ADX в гриде — третья реализация в проекте"
        )
