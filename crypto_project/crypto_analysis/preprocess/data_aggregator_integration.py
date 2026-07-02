"""
Data Aggregator Integration (Фаза 2.1).

Подгрузка и merge_asof всех "забытых" источников в unified_dataframe:

    * OrderbookSnapshot    — microstructure (spread, imbalance, depth)
    * LiquidationData /
      BinanceLiquidationData — перпы, long/short/velocity/volume
    * TakerBuySellData     — taker buy/sell ratio (1h bars Binance)
    * SentimentData (all)  — lunarcrush / news / reddit / twitter + fear_greed
    * NewsHeadline         — news_count_1h per symbol
    * CrossAssetData       — btc_dominance / eth_btc_ratio / us10y_yield / etc
    * OnchainData          — btc_hashrate / etf_flows / stable_supply / …

До этой фазы `build_unified_dataframe` использовал только MarketData +
IndicatorData + DerivativesData + Fear & Greed + CoinGeckoAdjustedVolume
— 3 из 8 коллекторов работали вхолостую. Тут мы закрываем этот gap
одним аккуратным merge-слоем.

Дизайн:

* Каждая pull-функция возвращает **уже приведённый к общему формату**
  DataFrame с колонкой ``date`` (UTC-aware) и опционально ``series``
  (как в unified — "BTC/USDT"). Если данных в БД нет — возвращает пустой
  DF, мы тихо пропускаем соответствующий merge.
* Все merge делаются ``merge_asof(direction='backward')`` с тонко
  настроенным ``tolerance``, чтобы не "притягивать" устаревшие данные.
* Ни одна уже существующая колонка df_merged не перезаписывается
  (suffixes проверяются явно).
* Функция ``add_integrated_features`` идемпотентна: повторный вызов на
  том же DF не ломает выдачу (merge с пустой таблицей → no-op).
"""
from __future__ import annotations

import logging
from typing import Iterable, Optional

import numpy as np
import pandas as pd

from crypto_analysis.preprocess.dataset_stitching import annotate_time_structure

log = logging.getLogger(__name__)


# ───────────────────────────────────────────────────────────────
# Symbol normalisation
# ───────────────────────────────────────────────────────────────
# В БД:
#   MarketData/DerivativesData: "BTC/USDT"  (тоже что и в unified.series)
#   OrderbookSnapshot/LiquidationData/TakerBuySellData: "BTCUSDT"
#   SentimentData/OnchainData: обычно base symbol "BTC" (или "GLOBAL")
#   NewsHeadline: CSV "BTC,ETH,SOL" в symbols_mentioned
#
# Все pull-функции конвертируют в единый формат "BTC/USDT", чтобы merge_asof
# c by='series' работал out-of-the-box.

def _perp_to_series(perp_symbol: str) -> Optional[str]:
    """``"BTCUSDT"`` → ``"BTC/USDT"``. Если не заканчивается на USDT — None."""
    if not isinstance(perp_symbol, str):
        return None
    s = perp_symbol.upper().strip()
    for suffix in ("USDT", "USDC", "USD"):
        if s.endswith(suffix) and len(s) > len(suffix):
            return f"{s[:-len(suffix)]}/{suffix}"
    return None


def _base_to_series(base: str, quote: str = "USDT") -> str:
    return f"{base.upper()}/{quote}"


def _series_to_base(series: str) -> Optional[str]:
    """``"BTC/USDT"`` → ``"BTC"``."""
    if not isinstance(series, str) or "/" not in series:
        return None
    return series.split("/", 1)[0].upper()


# ───────────────────────────────────────────────────────────────
# Pull helpers
# ───────────────────────────────────────────────────────────────

def _filter_as_of(qs, as_of_date, field="timestamp"):
    if as_of_date is None:
        return qs
    ts = pd.to_datetime(as_of_date, unit="s", utc=True)
    return qs.filter(**{f"{field}__lte": ts})


def get_orderbook_df(as_of_date=None) -> pd.DataFrame:
    """
    Agregated orderbook snapshots. Один snapshot на ~1 минуту, мы ресэмплим
    к часу (берём последний снимок часа) чтобы идти в ногу с 1h unified.

    Returns: columns = [date, series, spread_bps, imbalance_top1,
        imbalance_top5, imbalance_top10, microprice_bias, total_bid_depth,
        total_ask_depth, depth_gradient, max_single_bid, max_single_ask].
    """
    from crypto_analysis.models import OrderbookSnapshot

    qs = _filter_as_of(OrderbookSnapshot.objects.all(), as_of_date).values(
        "symbol", "timestamp",
        "spread_bps",
        "imbalance_top1", "imbalance_top5", "imbalance_top10",
        "microprice_bias",
        "total_bid_depth", "total_ask_depth",
        "depth_gradient",
        "max_single_bid", "max_single_ask",
        # A1 (16.06.2026): best-level price+size для Cont OFI
        "best_bid", "best_ask", "best_bid_size", "best_ask_size",
    )
    df = pd.DataFrame.from_records(qs)
    if df.empty:
        return df

    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df["series"] = df["symbol"].apply(_perp_to_series)
    df = df.dropna(subset=["series"])
    if df.empty:
        return df

    df["_hour"] = df["timestamp"].dt.floor("h")
    df = (
        df.sort_values(["series", "timestamp"])
        .groupby(["series", "_hour"], as_index=False)
        .last()
    )
    df = df.rename(columns={"_hour": "date"}).drop(
        columns=["timestamp", "symbol"], errors="ignore"
    )
    # Добавим ob_-префикс, чтобы не конфликтовать с прочими колонками.
    rename = {
        "spread_bps": "ob_spread_bps",
        "imbalance_top1": "ob_imbalance_top1",
        "imbalance_top5": "ob_imbalance_top5",
        "imbalance_top10": "ob_imbalance_top10",
        "microprice_bias": "ob_microprice_bias",
        "total_bid_depth": "ob_total_bid_depth",
        "total_ask_depth": "ob_total_ask_depth",
        "depth_gradient": "ob_depth_gradient",
        "max_single_bid": "ob_max_single_bid",
        "max_single_ask": "ob_max_single_ask",
        "best_bid": "ob_best_bid_price",
        "best_ask": "ob_best_ask_price",
        "best_bid_size": "ob_best_bid_size",
        "best_ask_size": "ob_best_ask_size",
    }
    df = df.rename(columns=rename)
    return df[["series", "date"] + list(rename.values())]


def get_liquidations_df(as_of_date=None) -> pd.DataFrame:
    """
    Ликвидации (Bybit + Binance), агрегированные в 1h buckets per symbol.

    Returns: columns = [date, series,
        liq_volume_usd_1h, liq_count_1h,
        liq_long_volume_usd_1h, liq_short_volume_usd_1h,
        liq_imbalance_1h, liq_max_single_usd_1h].
    """
    from crypto_analysis.models import LiquidationData, BinanceLiquidationData

    frames: list[pd.DataFrame] = []
    for model in (LiquidationData, BinanceLiquidationData):
        qs = _filter_as_of(model.objects.all(), as_of_date).values(
            "symbol", "timestamp", "side", "size", "price",
        )
        part = pd.DataFrame.from_records(qs)
        if not part.empty:
            frames.append(part)

    if not frames:
        return pd.DataFrame()

    df = pd.concat(frames, ignore_index=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df["series"] = df["symbol"].apply(_perp_to_series)
    df = df.dropna(subset=["series"])
    if df.empty:
        return df

    df["usd"] = df["size"].astype(float) * df["price"].astype(float)
    # Унифицируем сторону (Bybit: Buy/Sell, Binance: BUY/SELL).
    df["_side_norm"] = df["side"].astype(str).str.upper().str[:4]
    df["is_long_liq"] = (df["_side_norm"] == "SELL")  # SELL side = long liquidated
    df["is_short_liq"] = (df["_side_norm"] == "BUY")

    df["_hour"] = df["timestamp"].dt.floor("h")
    agg = (
        df.groupby(["series", "_hour"], as_index=False)
        .agg(
            liq_volume_usd_1h=("usd", "sum"),
            liq_count_1h=("usd", "size"),
            liq_long_volume_usd_1h=(
                "usd", lambda s: s[df.loc[s.index, "is_long_liq"]].sum()
            ),
            liq_short_volume_usd_1h=(
                "usd", lambda s: s[df.loc[s.index, "is_short_liq"]].sum()
            ),
            liq_max_single_usd_1h=("usd", "max"),
        )
    )
    total = agg["liq_long_volume_usd_1h"] + agg["liq_short_volume_usd_1h"]
    agg["liq_imbalance_1h"] = np.where(
        total > 0,
        (agg["liq_long_volume_usd_1h"] - agg["liq_short_volume_usd_1h"]) / total,
        0.0,
    )
    agg = agg.rename(columns={"_hour": "date"})
    return agg


def get_taker_buy_sell_df(as_of_date=None) -> pd.DataFrame:
    """
    Taker Buy/Sell Ratio (Binance Futures 1h bars). Per-symbol.

    Returns: [date, series, taker_buy_sell_ratio, taker_buy_volume,
        taker_sell_volume].
    """
    from crypto_analysis.models import TakerBuySellData

    qs = _filter_as_of(TakerBuySellData.objects.all(), as_of_date).values(
        "symbol", "timestamp",
        "buy_sell_ratio", "buy_volume", "sell_volume",
    )
    df = pd.DataFrame.from_records(qs)
    if df.empty:
        return df

    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df["series"] = df["symbol"].apply(_perp_to_series)
    df = df.dropna(subset=["series"])
    if df.empty:
        return df

    df = df.rename(
        columns={
            "timestamp": "date",
            "buy_sell_ratio": "taker_buy_sell_ratio",
            "buy_volume": "taker_buy_volume",
            "sell_volume": "taker_sell_volume",
        }
    )
    return df[[
        "series", "date",
        "taker_buy_sell_ratio", "taker_buy_volume", "taker_sell_volume",
    ]]


def get_sentiment_df(as_of_date=None) -> pd.DataFrame:
    """
    Per-symbol sentiment (LunarCrush / news / reddit / twitter).

    Fear&Greed (source='fear_greed', symbol='GLOBAL') уже подтягивается
    в `build_unified_dataframe` — его исключаем здесь, чтобы не дублировать.

    Returns: [date, series, sentiment_<source>_score,
        sentiment_<source>_volume]. Формат wide: одна колонка на source.
    """
    from crypto_analysis.models import SentimentData

    qs = _filter_as_of(
        SentimentData.objects.exclude(source="fear_greed").all(),
        as_of_date,
    ).values("symbol", "timestamp", "source", "sentiment_score", "volume_score")
    df = pd.DataFrame.from_records(qs)
    if df.empty:
        return df

    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    # symbol в SentimentData для lunarcrush/news — base ("BTC"), приведём.
    df["series"] = df["symbol"].apply(lambda s: _base_to_series(s) if s and s != "GLOBAL" else None)
    df = df.dropna(subset=["series"])
    if df.empty:
        return df

    df["_hour"] = df["timestamp"].dt.floor("h")
    df = (
        df.sort_values(["series", "source", "timestamp"])
        .groupby(["series", "source", "_hour"], as_index=False)
        .agg(sentiment_score=("sentiment_score", "last"),
             volume_score=("volume_score", "last"))
    )

    score_wide = df.pivot_table(
        index=["series", "_hour"],
        columns="source",
        values="sentiment_score",
        aggfunc="last",
    )
    score_wide.columns = [f"sentiment_{c}_score" for c in score_wide.columns]

    vol_wide = df.pivot_table(
        index=["series", "_hour"],
        columns="source",
        values="volume_score",
        aggfunc="last",
    )
    vol_wide.columns = [f"sentiment_{c}_volume" for c in vol_wide.columns]

    out = pd.concat([score_wide, vol_wide], axis=1).reset_index()
    out = out.rename(columns={"_hour": "date"})
    return out


def get_news_count_df(as_of_date=None, symbols: Optional[Iterable[str]] = None) -> pd.DataFrame:
    """
    news_count_1h per symbol: сколько заголовков за последний час упомянули
    данный символ в ``symbols_mentioned``.

    ``symbols`` — базовые тикеры для фильтрации (BTC/ETH/SOL…). Если None
    — возвращает counts для всех упомянутых символов в БД.
    """
    from crypto_analysis.models import NewsHeadline

    qs = _filter_as_of(NewsHeadline.objects.all(), as_of_date, field="published_at")
    qs = qs.exclude(symbols_mentioned="").values("published_at", "symbols_mentioned")
    df = pd.DataFrame.from_records(qs)
    if df.empty:
        return df

    df["published_at"] = pd.to_datetime(df["published_at"], utc=True)
    df["_hour"] = df["published_at"].dt.floor("h")
    df["mentions"] = df["symbols_mentioned"].str.upper().str.split(",")

    allowed_bases = {s.upper().strip() for s in symbols} if symbols else None

    rows: list[dict] = []
    for _, row in df.iterrows():
        for sym in row["mentions"]:
            sym = sym.strip()
            if not sym:
                continue
            if allowed_bases is not None and sym not in allowed_bases:
                continue
            rows.append({"base": sym, "date": row["_hour"]})

    if not rows:
        return pd.DataFrame()

    exploded = pd.DataFrame(rows)
    agg = (
        exploded.groupby(["base", "date"], as_index=False)
        .size()
        .rename(columns={"size": "news_count_1h"})
    )
    agg["series"] = agg["base"].apply(lambda b: _base_to_series(b))
    return agg[["series", "date", "news_count_1h"]]


def get_cross_asset_df(as_of_date=None) -> pd.DataFrame:
    """
    Global macro / cross-asset метрики (БЕЗ symbol) — merge как "общий
    фон" для всех валют.

    Returns: [date, btc_dominance, total_crypto_mcap, eth_btc_ratio,
        spx_price, dxy_price, vix_price, gold_price, us10y_yield].
    """
    from crypto_analysis.models import CrossAssetData

    qs = _filter_as_of(CrossAssetData.objects.all(), as_of_date).values(
        "timestamp",
        "btc_dominance", "total_crypto_mcap", "eth_btc_ratio",
        "spx_price", "dxy_price", "vix_price", "gold_price", "us10y_yield",
    )
    df = pd.DataFrame.from_records(qs)
    if df.empty:
        return df

    df = df.rename(columns={"timestamp": "date"})
    df["date"] = pd.to_datetime(df["date"], utc=True)
    df = df.sort_values("date").drop_duplicates(subset=["date"], keep="last")
    rename = {
        "btc_dominance": "cross_btc_dominance",
        "total_crypto_mcap": "cross_total_crypto_mcap",
        "eth_btc_ratio": "cross_eth_btc_ratio",
        "spx_price": "cross_spx_price",
        "dxy_price": "cross_dxy_price",
        "vix_price": "cross_vix_price",
        "gold_price": "cross_gold_price",
        "us10y_yield": "cross_us10y_yield",
    }
    return df.rename(columns=rename)


def get_onchain_df(as_of_date=None) -> pd.DataFrame:
    """
    OnchainData (long-format: metric_name/value) → wide per symbol/timestamp.

    Для символов BTC/ETH/… → per-series колонки ``onchain_btc_<metric>``.
    Для ``symbol='GLOBAL'`` → global колонки ``onchain_<metric>`` (добавляются
    к каждой валюте в unified).

    Returns tuple через dict:
        {
          "per_symbol": DataFrame[series, date, onchain_<metric>...],
          "global":    DataFrame[date, onchain_<metric>...],
        }
    """
    from crypto_analysis.models import OnchainData

    qs = _filter_as_of(OnchainData.objects.all(), as_of_date).values(
        "symbol", "timestamp", "metric_name", "value",
    )
    df = pd.DataFrame.from_records(qs)
    if df.empty:
        return pd.DataFrame()

    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.rename(columns={"timestamp": "date"})

    df_global = df[df["symbol"].str.upper() == "GLOBAL"].copy()
    df_symbols = df[df["symbol"].str.upper() != "GLOBAL"].copy()

    parts: list[pd.DataFrame] = []

    if not df_global.empty:
        wide_g = df_global.pivot_table(
            index="date", columns="metric_name", values="value", aggfunc="last",
        )
        wide_g.columns = [f"onchain_{c}" for c in wide_g.columns]
        wide_g = wide_g.reset_index()
        wide_g["series"] = None  # marker: global → merge без by
        parts.append(wide_g)

    if not df_symbols.empty:
        df_symbols["series"] = df_symbols["symbol"].apply(
            lambda s: _base_to_series(s)
        )
        wide_s = df_symbols.pivot_table(
            index=["series", "date"],
            columns="metric_name", values="value", aggfunc="last",
        )
        wide_s.columns = [f"onchain_{c}" for c in wide_s.columns]
        wide_s = wide_s.reset_index()
        parts.append(wide_s)

    if not parts:
        return pd.DataFrame()

    return pd.concat(parts, ignore_index=True, sort=False)


def get_coinbase_premium_df(as_of_date=None) -> pd.DataFrame:
    """CoinbasePremium (A3) → per-series [series, date, cb_premium_bps].

    symbol уже в формате 'BTC/USDT' = series. Floor к часу + last per час
    (premium собирается каждые ~15 мин, базовая сетка — часовая).
    """
    from crypto_analysis.models import CoinbasePremium

    qs = _filter_as_of(CoinbasePremium.objects.all(), as_of_date).values(
        "symbol", "timestamp", "premium_bps",
    )
    df = pd.DataFrame.from_records(qs)
    if df.empty:
        return pd.DataFrame()

    df["date"] = pd.to_datetime(df["timestamp"], utc=True).dt.floor("h")
    df["series"] = df["symbol"]
    df = df.rename(columns={"premium_bps": "cb_premium_bps"})
    df = (
        df.sort_values("timestamp")
        .groupby(["series", "date"], as_index=False)
        .agg({"cb_premium_bps": "last"})
    )
    return df[["series", "date", "cb_premium_bps"]]


def get_deribit_options_df(as_of_date=None) -> pd.DataFrame:
    """DeribitOptionsData (A4) → per-series [series, date, dvol, skew_25d,
    put_call_oi_ratio]. currency BTC/ETH → series 'BTC/USDT'/'ETH/USDT'.
    Floor к часу + last per час."""
    from crypto_analysis.models import DeribitOptionsData

    qs = _filter_as_of(DeribitOptionsData.objects.all(), as_of_date).values(
        "currency", "timestamp", "dvol", "skew_25d", "put_call_oi_ratio",
    )
    df = pd.DataFrame.from_records(qs)
    if df.empty:
        return pd.DataFrame()

    df["date"] = pd.to_datetime(df["timestamp"], utc=True).dt.floor("h")
    df["series"] = df["currency"].str.upper() + "/USDT"
    df = (
        df.sort_values("timestamp")
        .groupby(["series", "date"], as_index=False)
        .agg({"dvol": "last", "skew_25d": "last", "put_call_oi_ratio": "last"})
    )
    return df[["series", "date", "dvol", "skew_25d", "put_call_oi_ratio"]]


def get_miner_df(as_of_date=None) -> pd.DataFrame:
    """MinerData (C1) → GLOBAL [date, miner_hashrate, miner_difficulty,
    miner_mempool_vbytes, miner_mempool_total_fee, miner_fee_fastest].
    Без series → merge_global_asof (раздаётся всем парам)."""
    from crypto_analysis.models import MinerData

    qs = _filter_as_of(MinerData.objects.all(), as_of_date).values(
        "timestamp", "hashrate", "difficulty",
        "mempool_vbytes", "mempool_total_fee", "fee_fastest",
    )
    df = pd.DataFrame.from_records(qs)
    if df.empty:
        return pd.DataFrame()

    df["date"] = pd.to_datetime(df["timestamp"], utc=True).dt.floor("h")
    df = df.rename(columns={
        "hashrate": "miner_hashrate",
        "difficulty": "miner_difficulty",
        "mempool_vbytes": "miner_mempool_vbytes",
        "mempool_total_fee": "miner_mempool_total_fee",
        "fee_fastest": "miner_fee_fastest",
    })
    df = df.sort_values("date").drop_duplicates(subset=["date"], keep="last")
    return df[[
        "date", "miner_hashrate", "miner_difficulty",
        "miner_mempool_vbytes", "miner_mempool_total_fee", "miner_fee_fastest",
    ]]


def _funding_symbol_to_series(sym) -> Optional[str]:
    """Нормализация символа funding в series для ВСЕХ трёх бирж:
    Bybit/Binance ``"BTCUSDT"`` и OKX ``"BTC-USDT-SWAP"`` / ``"BTC-USDT"``
    → ``"BTC/USDT"``."""
    if not isinstance(sym, str):
        return None
    s = sym.upper().strip()
    if "-" in s:  # OKX-формат
        parts = s.split("-")
        if len(parts) >= 2 and parts[1] in ("USDT", "USDC", "USD"):
            return f"{parts[0]}/{parts[1]}"
        return None
    return _perp_to_series(s)


def get_funding_precise_df(as_of_date=None) -> pd.DataFrame:
    """FundingRatePrecise (B2) → per-series cross-venue funding term structure.

    [series, date, fp_funding_bybit/binance/okx, fp_mark_price (bybit),
    fp_predicted_bybit]. Источник для perp-basis + funding dispersion (Фаза 2.2).
    Нормализует символы всех трёх бирж (включая OKX dash-формат).
    """
    from crypto_analysis.models import FundingRatePrecise

    qs = _filter_as_of(
        FundingRatePrecise.objects.all(), as_of_date, field="funding_time",
    ).values(
        "exchange", "symbol", "funding_time",
        "funding_rate", "predicted_rate", "mark_price_at_funding",
    )
    df = pd.DataFrame.from_records(qs)
    if df.empty:
        return pd.DataFrame()

    df["series"] = df["symbol"].apply(_funding_symbol_to_series)
    df = df.dropna(subset=["series"])
    if df.empty:
        return pd.DataFrame()

    df["date"] = pd.to_datetime(df["funding_time"], utc=True).dt.floor("h")
    df["exchange"] = df["exchange"].str.lower()

    funding = df.pivot_table(
        index=["series", "date"], columns="exchange",
        values="funding_rate", aggfunc="last",
    )
    funding.columns = [f"fp_funding_{c}" for c in funding.columns]

    bybit = (
        df[df["exchange"] == "bybit"]
        .sort_values("funding_time")
        .groupby(["series", "date"])
        .agg(fp_mark_price=("mark_price_at_funding", "last"),
             fp_predicted_bybit=("predicted_rate", "last"))
    )

    out = funding.join(bybit, how="outer").reset_index()
    return out


# ───────────────────────────────────────────────────────────────
# Merge pipeline
# ───────────────────────────────────────────────────────────────

def _merge_per_series_asof(
    df_merged: pd.DataFrame,
    df_src: pd.DataFrame,
    tolerance: Optional[pd.Timedelta] = None,
    label: str = "source",
) -> pd.DataFrame:
    """Safe merge_asof by series, direction='backward'."""
    if df_src is None or df_src.empty:
        log.debug("Skip merge '%s' — source DF empty", label)
        return df_merged
    if "date" not in df_src.columns or "series" not in df_src.columns:
        log.warning("Skip merge '%s' — source DF missing date/series", label)
        return df_merged

    # Нормализация tz.
    if df_merged["date"].dt.tz is None:
        df_merged["date"] = df_merged["date"].dt.tz_localize("UTC")
    if df_src["date"].dt.tz is None:
        df_src["date"] = df_src["date"].dt.tz_localize("UTC")

    # merge_asof требует, чтобы ключ ``on`` был монотонно возрастающим
    # globally в каждом DF (даже когда есть ``by``). Используем ``date``
    # как primary ключ сортировки и сохраняем стабильный порядок внутри
    # группы с помощью stable mergesort.
    left = df_merged.sort_values("date", kind="mergesort").reset_index(drop=True)
    right = df_src.sort_values("date", kind="mergesort").reset_index(drop=True)

    # Конфликты имен — префиксуем правую сторону.
    dupes = (set(right.columns) - {"series", "date"}) & set(left.columns)
    if dupes:
        log.warning("merge '%s' — duplicate columns %s, suffix '_%s'", label, dupes, label)
        right = right.rename(columns={c: f"{c}_{label}" for c in dupes})

    merged = pd.merge_asof(
        left, right,
        on="date", by="series", direction="backward",
        tolerance=tolerance,
    )
    return merged


def _merge_global_asof(
    df_merged: pd.DataFrame,
    df_src: pd.DataFrame,
    tolerance: Optional[pd.Timedelta] = None,
    label: str = "global",
) -> pd.DataFrame:
    """Merge_asof без ``by`` (cross-asset / global onchain)."""
    if df_src is None or df_src.empty:
        return df_merged
    if "date" not in df_src.columns:
        return df_merged

    if df_merged["date"].dt.tz is None:
        df_merged["date"] = df_merged["date"].dt.tz_localize("UTC")
    if df_src["date"].dt.tz is None:
        df_src["date"] = df_src["date"].dt.tz_localize("UTC")

    # Global DF — колонка series не нужна, убираем чтобы не тянула NaN.
    right = df_src.drop(columns=[c for c in ("series",) if c in df_src.columns])
    right = right.sort_values("date").drop_duplicates(subset=["date"], keep="last")

    left = df_merged.sort_values("date").reset_index(drop=True)
    dupes = (set(right.columns) - {"date"}) & set(left.columns)
    if dupes:
        right = right.rename(columns={c: f"{c}_{label}" for c in dupes})

    merged = pd.merge_asof(
        left, right,
        on="date", direction="backward",
        tolerance=tolerance,
    )
    return merged


def add_integrated_features(
    df_merged: pd.DataFrame,
    as_of_date=None,
    *,
    include_orderbook: bool = True,
    include_liquidations: bool = True,
    include_taker: bool = True,
    include_sentiment: bool = True,
    include_news: bool = True,
    include_cross_asset: bool = True,
    include_onchain: bool = True,
    include_coinbase: bool = True,
    include_deribit: bool = True,
    include_miner: bool = True,
    include_funding_precise: bool = True,
    annotate_gaps: bool = True,
) -> pd.DataFrame:
    """
    Принимает уже собранный ``df_merged`` из ``build_unified_dataframe``
    (после основного цикла: market + indicators + fear_greed + derivatives +
    wash-volume + BTC-leader + ETF + market aggregates) и дополняет его
    всеми "забытыми" источниками + аннотацией временной структуры.

    Каждый источник можно отключить через флаг — удобно для юнит-тестов
    и поэтапного rollout.
    """
    if df_merged is None or df_merged.empty:
        return df_merged

    out = df_merged.copy()

    if "date" not in out.columns:
        raise KeyError("df_merged must contain 'date' column")
    if "series" not in out.columns:
        raise KeyError("df_merged must contain 'series' column")

    out["date"] = pd.to_datetime(out["date"], utc=True)

    # Per-series sources: 2h tolerance (OB раз в минуту → всегда свежий,
    # liquidations/taker — 1h buckets, 2h покрывает даже +1 пропуск).
    TWO_H = pd.Timedelta(hours=2)
    ONE_D = pd.Timedelta(days=1)
    SEVEN_D = pd.Timedelta(days=7)

    if include_orderbook:
        out = _merge_per_series_asof(
            out, get_orderbook_df(as_of_date),
            tolerance=TWO_H, label="ob",
        )

    if include_liquidations:
        out = _merge_per_series_asof(
            out, get_liquidations_df(as_of_date),
            tolerance=TWO_H, label="liq",
        )

    if include_taker:
        out = _merge_per_series_asof(
            out, get_taker_buy_sell_df(as_of_date),
            tolerance=TWO_H, label="taker",
        )

    if include_sentiment:
        out = _merge_per_series_asof(
            out, get_sentiment_df(as_of_date),
            tolerance=ONE_D, label="sent",
        )

    if include_news:
        # Определяем набор валют, которые реально в unified.
        bases = (
            out["series"].dropna().apply(_series_to_base).dropna().unique().tolist()
        )
        out = _merge_per_series_asof(
            out, get_news_count_df(as_of_date, symbols=bases),
            tolerance=TWO_H, label="news",
        )
        # news_count_1h: если NaN после merge — значит новостей не было, это 0.
        if "news_count_1h" in out.columns:
            out["news_count_1h"] = out["news_count_1h"].fillna(0.0)

    if include_cross_asset:
        out = _merge_global_asof(
            out, get_cross_asset_df(as_of_date),
            tolerance=ONE_D, label="cross",
        )

    if include_coinbase:
        out = _merge_per_series_asof(
            out, get_coinbase_premium_df(as_of_date),
            tolerance=TWO_H, label="cbprem",
        )

    if include_deribit:
        out = _merge_per_series_asof(
            out, get_deribit_options_df(as_of_date),
            tolerance=TWO_H, label="deribit",
        )

    if include_miner:
        out = _merge_global_asof(
            out, get_miner_df(as_of_date),
            tolerance=SEVEN_D, label="miner",
        )

    if include_funding_precise:
        out = _merge_per_series_asof(
            out, get_funding_precise_df(as_of_date),
            tolerance=pd.Timedelta(hours=9), label="fp",
        )

    if include_onchain:
        onchain = get_onchain_df(as_of_date)
        if not onchain.empty:
            # Global часть — series is NaN.
            mask_global = onchain["series"].isna() if "series" in onchain.columns else None
            # get_onchain_df конкатит global- и per-symbol-части с ОБЪЕДИНЕНИЕМ
            # колонок (метрики GLOBAL и per-symbol не пересекаются), поэтому в
            # global-строках per-symbol-колонки = NaN и наоборот. Дропаем all-NaN
            # в каждой части → global-мерж отдаёт только глобальные метрики,
            # per-symbol только свои → нет дублей-суффиксов `_onchain_s` (пустышек).
            if mask_global is not None and mask_global.any():
                global_part = (onchain[mask_global].drop(columns=["series"])
                               .dropna(axis=1, how="all"))
                out = _merge_global_asof(
                    out, global_part, tolerance=SEVEN_D, label="onchain_g",
                )
            if mask_global is None or (~mask_global).any():
                per_sym = (onchain[~mask_global] if mask_global is not None else onchain)
                per_sym = per_sym.dropna(axis=1, how="all")
                out = _merge_per_series_asof(
                    out, per_sym, tolerance=SEVEN_D, label="onchain_s",
                )

    if annotate_gaps:
        out = annotate_time_structure(
            out, time_col="date", group_col="series",
        )

    return out


__all__ = [
    "get_orderbook_df",
    "get_liquidations_df",
    "get_taker_buy_sell_df",
    "get_sentiment_df",
    "get_news_count_df",
    "get_cross_asset_df",
    "get_onchain_df",
    "get_coinbase_premium_df",
    "get_deribit_options_df",
    "get_miner_df",
    "get_funding_precise_df",
    "add_integrated_features",
]
