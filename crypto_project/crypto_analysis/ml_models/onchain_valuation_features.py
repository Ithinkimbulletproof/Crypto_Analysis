"""On-chain valuation: SSR + NVT / NVT-Signal — Фаза 2.1e расширение (Группа B3, 16.06.2026).

Ноль новых коллекторов — всё из уже собираемых данных.

* **SSR (Stablecoin Supply Ratio)** = BTC market cap / total stablecoin supply.
  Стандартный прокси «сухого пороха» / покупательной способности: низкий SSR =
  много стейблов относительно BTC = потенциал спроса. BTC mcap берём из cross-asset
  (`cross_total_crypto_mcap × cross_btc_dominance/100`), стейблы — из DefiLlama
  (`onchain_stablecoin_mcap_total_usd`). Глобальная метрика (одинакова по парам).

* **NVT / NVT-Signal** = market cap / on-chain transfer volume (осциллятор пере/
  недооценки). Per-series из CoinMetrics community (`onchain_CapMrktCurUSD`,
  `onchain_TxTfrValAdjUSD`). NB: `TxTfrValAdjUSD` может быть Pro-gated/пустой на
  free-tier → блок NVT делает no-op (фичи остаются NaN), это не ошибка.

Инварианты: look-ahead-safe (point-in-time отношения + trailing z-score),
chunk-aware (z-score/MA не пересекают границы chunk_id — non-24/7). numpy/pandas.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from crypto_analysis.ml_models._chunk_utils import EPS as _EPS
from crypto_analysis.ml_models._chunk_utils import (
    chunk_pct_change,
    chunk_rolling,
    chunk_zscore,
    group_cols,
)

logger = logging.getLogger(__name__)

DEFAULT_ZWINDOW = 720  # 30 дней при 1h-барах
NVT_SIGNAL_WINDOW = 720  # 30d MA для NVT-Signal (практично на нашей истории)
CHANGE_LAG = 168  # 7 дней
# 1/6 вместо общего 1/3: окно здесь 30 дней, а on-chain-источники редкие и
# рваные — при 1/3 первые 10 дней каждого чанка терялись бы целиком.
MIN_PERIODS_FRAC = 1.0 / 6.0

# SSR — глобальные фичи (одинаковы по парам), NVT — per-series.
SSR_FEATURE_COLUMNS = ("ssr", "ssr_zscore", "ssr_change_7d")
NVT_FEATURE_COLUMNS = ("nvt", "nvt_signal", "nvt_zscore")
ONCHAIN_VALUATION_FEATURE_COLUMNS = SSR_FEATURE_COLUMNS + NVT_FEATURE_COLUMNS


def add_onchain_valuation_features(
    df: pd.DataFrame,
    *,
    series_col: str = "series",
    chunk_col: str = "chunk_id",
    zwindow: int = DEFAULT_ZWINDOW,
    nvt_signal_window: int = NVT_SIGNAL_WINDOW,
) -> pd.DataFrame:
    """Добавляет SSR (если есть cross-asset mcap + stablecoin supply) и NVT
    (если есть per-series mcap + transfer value). Каждый суб-блок независимо
    no-op при отсутствии своих source-колонок."""
    if df is None or len(df) == 0:
        return df.copy() if df is not None else df

    out = df.copy()
    gcols = group_cols(out, series_col, chunk_col)
    min_periods = max(24, int(zwindow * MIN_PERIODS_FRAC))

    # ── SSR ────────────────────────────────────────────────────────────
    has_ssr = (
        "cross_total_crypto_mcap" in out.columns
        and "cross_btc_dominance" in out.columns
        and "onchain_stablecoin_mcap_total_usd" in out.columns
    )
    if has_ssr:
        btc_mcap = (
            out["cross_total_crypto_mcap"].astype("float64")
            * out["cross_btc_dominance"].astype("float64")
            / 100.0
        )
        stable = out["onchain_stablecoin_mcap_total_usd"].astype("float64")
        ssr = btc_mcap / stable.where(stable > _EPS, np.nan)
        out["ssr"] = ssr
        out["ssr_zscore"] = chunk_zscore(out, ssr, gcols, zwindow, min_periods)
        out["ssr_change_7d"] = chunk_pct_change(out, ssr, gcols, CHANGE_LAG)

    # ── NVT / NVT-Signal ───────────────────────────────────────────────
    has_nvt = "onchain_CapMrktCurUSD" in out.columns and "onchain_TxTfrValAdjUSD" in out.columns
    if has_nvt:
        mcap = out["onchain_CapMrktCurUSD"].astype("float64")
        tfr = out["onchain_TxTfrValAdjUSD"].astype("float64")
        tfr_safe = tfr.where(tfr > _EPS, np.nan)
        # фактическое наличие данных (не только колонки)
        if tfr_safe.notna().any() and mcap.notna().any():
            nvt = mcap / tfr_safe
            out["nvt"] = nvt
            tfr_ma = chunk_rolling(
                out, tfr, gcols, nvt_signal_window, "mean", min_periods=min_periods
            )
            out["nvt_signal"] = mcap / tfr_ma.where(tfr_ma > _EPS, np.nan)
            out["nvt_zscore"] = chunk_zscore(out, nvt, gcols, zwindow, min_periods)

    return out
