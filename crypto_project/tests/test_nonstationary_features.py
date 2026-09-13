"""Тесты отсева нестационарных фич + доказательство эффективности (AUC↓)."""

import numpy as np
import pandas as pd

from crypto_analysis.ml_models.adversarial_validation import adversarial_validation
from crypto_analysis.ml_models.nonstationary_features import (
    nonstationary_feature_columns,
)

# Реальные имена колонок из X (BTC) — ground truth для проверки курирования.
_DROP_EXPECTED = [
    "date_numeric",
    "date_numeric_1",
    "news_hour_numeric",
    "news_hour_numeric_1",
    "obv",
    "obv_sma_20",
    "cvd",
    "mkt_total_oi",
    "mkt_total_oi_1",
    "miner_difficulty",
    "miner_difficulty_1",
    "onchain_difficulty",
    "onchain_difficulty_onchain_s_1",
    "onchain_PriceUSD",
    "onchain_PriceUSD_onchain_s_1",
    "onchain_stable_USDT_supply_usd",
    "onchain_stable_FDUSD_supply_usd_1",
    "onchain_stable_DAI_supply_usd_onchain_s",
    "miner_hashrate",
    "onchain_hashrate_eh_s",
    "onchain_hashrate_24h_ehs_onchain_s_1",
    "onchain_CapMrktCurUSD",
    "onchain_CapMrktCurUSD_onchain_s_1",
    "onchain_CapRealUSD",
]

# Стационарные производные / циклические ratio — НЕЛЬЗЯ трогать.
_KEEP_EXPECTED = [
    "obv_slope",
    "price_obv_corr_24",
    "price_obv_divergence",
    "cvd_slope_12",
    "cvd_sum_12",
    "cvd_sum_24",
    "cvd_vs_price",
    "miner_difficulty_change",
    "hash_ribbon_ratio",
    "oi_change_1h",
    "onchain_NUPL",
    "onchain_NUPL_onchain_s",
    "onchain_nupl_capitulation",
    "onchain_CapMVRVCur",
    "onchain_CapMVRVCur_onchain_s",
    "onchain_mvrv_z_score",
    "onchain_TxCnt",
    "cb_premium_streak",
    "dvol_zscore",
    "rsi_14",
    "log_return_1h",
]


class TestCuration:
    def test_expected_dropped(self):
        drop = set(nonstationary_feature_columns(_DROP_EXPECTED + _KEEP_EXPECTED))
        for col in _DROP_EXPECTED:
            assert col in drop, f"{col} должна быть исключена"

    def test_expected_kept(self):
        drop = set(nonstationary_feature_columns(_DROP_EXPECTED + _KEEP_EXPECTED))
        for col in _KEEP_EXPECTED:
            assert col not in drop, f"{col} НЕ должна быть исключена (стационарна)"

    def test_difficulty_change_kept_but_level_dropped(self):
        drop = nonstationary_feature_columns(["miner_difficulty", "miner_difficulty_change"])
        assert "miner_difficulty" in drop
        assert "miner_difficulty_change" not in drop

    def test_supply_level_dropped_change_kept(self):
        drop = nonstationary_feature_columns(
            ["onchain_stable_X_supply_usd", "onchain_stable_X_supply_usd_change"]
        )
        assert "onchain_stable_X_supply_usd" in drop
        assert "onchain_stable_X_supply_usd_change" not in drop

    def test_empty(self):
        assert nonstationary_feature_columns([]) == []

    def test_unrelated_untouched(self):
        cols = ["rsi_14", "macd_line", "atr_norm", "bb_position"]
        assert nonstationary_feature_columns(cols) == []


def _drifted_frame(n=1200, seed=0):
    """Монотонно растущий уровень supply + стационарные фичи."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "rsi_14": rng.normal(50, 10, n),
            "log_return_1h": rng.normal(0, 0.01, n),
            "obv_slope": rng.normal(0, 1, n),
        }
    )
    # Монотонный уровень эмиссии (как реальный supply_usd) — растёт со временем.
    df["onchain_stable_USDT_supply_usd"] = np.linspace(80e9, 140e9, n) + rng.normal(0, 1e8, n)
    return df


class TestEfficacy:
    """Доказательство: отсев нестационарной колонки убирает covariate-shift."""

    def test_auc_high_before_drop(self):
        res = adversarial_validation(_drifted_frame(), test_frac=0.3)
        assert res.auc > 0.75  # уровень supply → почти идеальное разделение эпох
        assert res.verdict == "strong_shift"

    def test_auc_collapses_after_drop(self):
        df = _drifted_frame()
        drop = nonstationary_feature_columns(df.columns)
        assert "onchain_stable_USDT_supply_usd" in drop
        res_after = adversarial_validation(df.drop(columns=drop), test_frac=0.3)
        assert res_after.auc < 0.65  # без монотонного уровня эпоха не читается
        assert res_after.verdict in ("stationary", "moderate_shift")

    def test_offender_was_the_top_discriminator(self):
        df = _drifted_frame()
        res = adversarial_validation(df, test_frac=0.3, top_k=1)
        assert res.top_features[0][0] == "onchain_stable_USDT_supply_usd"
