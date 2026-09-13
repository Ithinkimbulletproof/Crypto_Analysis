"""shadow режим-фичи (_compute_shadow_regime): расчёт OU/Hurst на хвосте df,
лог-онли. Проверяем схему результата и безопасные no-op.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from crypto_analysis.trading.grid_trading import _compute_shadow_regime


def _ar1_history(n=350, phi=0.7, mu=np.log(100.0), sigma=0.01, seed=0):
    """Mean-reverting AR(1) в лог-цене → OU/Hurst считаемы."""
    rng = np.random.default_rng(seed)
    x = np.empty(n)
    x[0] = mu
    for t in range(1, n):
        x[t] = mu + phi * (x[t - 1] - mu) + rng.normal(0, sigma)
    close = np.exp(x)
    return pd.DataFrame(
        {
            "close_price": close,
            "high_price": close * 1.001,
            "low_price": close * 0.999,
        }
    )


class TestShadowSchema:
    def test_returns_expected_keys(self):
        out = _compute_shadow_regime(_ar1_history())
        assert out is not None
        for k in (
            "ou_half_life",
            "ou_is_mean_reverting",
            "hurst_rs",
            "hurst_regime",
            "augment_would_allow",
        ):
            assert k in out
        assert isinstance(out["augment_would_allow"], bool)

    def test_values_are_float_or_none(self):
        out = _compute_shadow_regime(_ar1_history())
        for k in ("ou_half_life", "hurst_rs"):
            assert out[k] is None or isinstance(out[k], float)


class TestShadowNoop:
    def test_tiny_df_returns_none(self):
        assert _compute_shadow_regime(_ar1_history(n=10)) is None

    def test_missing_close_returns_none(self):
        df = pd.DataFrame({"high_price": [1, 2, 3] * 20, "low_price": [1, 1, 1] * 20})
        assert _compute_shadow_regime(df) is None
