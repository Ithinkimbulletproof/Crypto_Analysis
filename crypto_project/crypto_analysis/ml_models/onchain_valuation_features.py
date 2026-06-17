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

logger = logging.getLogger(__name__)

DEFAULT_ZWINDOW = 720          # 30 дней при 1h-барах
NVT_SIGNAL_WINDOW = 720        # 30d MA для NVT-Signal (практично на нашей истории)
CHANGE_LAG = 168               # 7 дней
MIN_PERIODS_FRAC = 1.0 / 6.0
_EPS = 1e-9

# SSR — глобальные фичи (одинаковы по парам), NVT — per-series.
SSR_FEATURE_COLUMNS = ("ssr", "ssr_zscore", "ssr_change_7d")
NVT_FEATURE_COLUMNS = ("nvt", "nvt_signal", "nvt_zscore")
ONCHAIN_VALUATION_FEATURE_COLUMNS = SSR_FEATURE_COLUMNS + NVT_FEATURE_COLUMNS


def _group_cols(df: pd.DataFrame, series_col: str, chunk_col: str) -> list[str]:
    cols: list[str] = []
    if series_col in df.columns and df[series_col].nunique(dropna=False) > 1:
        cols.append(series_col)
    if chunk_col in df.columns:
        cols.append(chunk_col)
    return cols


def _chunk_zscore(value: pd.Series, df: pd.DataFrame, group_cols: list[str],
                  window: int, min_periods: int) -> pd.Series:
    """Trailing chunk-aware z-score (окно не пересекает границы группы)."""
    out = pd.Series(np.nan, index=value.index)

    def _apply(idx: pd.Index) -> None:
        v = value.loc[idx]
        m = v.rolling(window, min_periods=min_periods).mean()
        s = v.rolling(window, min_periods=min_periods).std()
        out.loc[idx] = (v - m) / s.where(s > _EPS, np.nan)

    if group_cols:
        for _, g in df.groupby(group_cols, sort=False, dropna=False):
            _apply(g.index)
    else:
        _apply(value.index)
    return out


def _chunk_op(value: pd.Series, df: pd.DataFrame, group_cols: list[str],
              window: int, min_periods: int, how: str) -> pd.Series:
    out = pd.Series(np.nan, index=value.index)

    def _apply(idx: pd.Index) -> None:
        v = value.loc[idx]
        r = v.rolling(window, min_periods=min_periods)
        out.loc[idx] = getattr(r, how)().to_numpy()

    if group_cols:
        for _, g in df.groupby(group_cols, sort=False, dropna=False):
            _apply(g.index)
    else:
        _apply(value.index)
    return out


def _chunk_pct_change(value: pd.Series, df: pd.DataFrame, group_cols: list[str],
                      lag: int) -> pd.Series:
    out = pd.Series(np.nan, index=value.index)

    def _apply(idx: pd.Index) -> None:
        out.loc[idx] = value.loc[idx].pct_change(lag).to_numpy()

    if group_cols:
        for _, g in df.groupby(group_cols, sort=False, dropna=False):
            _apply(g.index)
    else:
        _apply(value.index)
    return out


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
    group_cols = _group_cols(out, series_col, chunk_col)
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
            * out["cross_btc_dominance"].astype("float64") / 100.0
        )
        stable = out["onchain_stablecoin_mcap_total_usd"].astype("float64")
        ssr = btc_mcap / stable.where(stable > _EPS, np.nan)
        out["ssr"] = ssr
        out["ssr_zscore"] = _chunk_zscore(ssr, out, group_cols, zwindow, min_periods)
        out["ssr_change_7d"] = _chunk_pct_change(ssr, out, group_cols, CHANGE_LAG)

    # ── NVT / NVT-Signal ───────────────────────────────────────────────
    has_nvt = (
        "onchain_CapMrktCurUSD" in out.columns
        and "onchain_TxTfrValAdjUSD" in out.columns
    )
    if has_nvt:
        mcap = out["onchain_CapMrktCurUSD"].astype("float64")
        tfr = out["onchain_TxTfrValAdjUSD"].astype("float64")
        tfr_safe = tfr.where(tfr > _EPS, np.nan)
        # фактическое наличие данных (не только колонки)
        if tfr_safe.notna().any() and mcap.notna().any():
            nvt = mcap / tfr_safe
            out["nvt"] = nvt
            tfr_ma = _chunk_op(tfr, out, group_cols, nvt_signal_window,
                               min_periods, "mean")
            out["nvt_signal"] = mcap / tfr_ma.where(tfr_ma > _EPS, np.nan)
            out["nvt_zscore"] = _chunk_zscore(nvt, out, group_cols, zwindow,
                                              min_periods)

    return out
