"""
Сборка единого обучающего датасета: рынок, индикаторы, деривативы и внешние
источники в одной таблице, затем препроцессинг и выгрузка CSV по каждой паре.
"""

import logging
import os
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from django.conf import settings
from sklearn.preprocessing import StandardScaler

from crypto_analysis.preprocess._queries import filter_as_of
from crypto_analysis.preprocess.dataset_stitching import ensure_utc_series
from crypto_analysis.symbols import to_underscore

warnings.filterwarnings("ignore", category=RuntimeWarning, module="sklearn")
warnings.filterwarnings("ignore", category=RuntimeWarning, module="numpy")

logger = logging.getLogger(__name__)

HOURS_PER_DAY = 24
PRICE_ROLLING_WINDOW = 3
CORR_MIN_PERIODS = 12
BTC_RETURN_HORIZONS_H = [1, 4, 8, 24]
BTC_VOLATILITY_MIN_PERIODS = 6
MKT_FUNDING_MA_WINDOW = 8
WASH_VOLUME_TOLERANCE_DAYS = 3
TRAIN_FRACTION = 0.8
OUTLIER_IQR_FACTOR = 2.5  # мягче стандартных 1.5: обрезаем только явные выбросы
OUTLIER_ZSCORE_FACTOR = 3.5
OUTLIER_PERCENTILE_FALLBACK = (0.01, 0.99)
OUTLIER_PERCENTILE_METHOD = (0.005, 0.995)

DERIVATIVE_COLUMNS = ["funding_rate", "open_interest", "long_ratio", "short_ratio"]
WASH_VOLUME_COLUMNS = [
    "wash_ratio",
    "volume_adjusted_usd",
    "volume_raw_usd_cg",
    "anomaly_exchanges_cg",
    "volume_wash_penalty",
]
MAIN_SYMBOL_CANDIDATES = ["BTC/USDT", "BTCUSDT", "BTC"]
#: значения env-флагов, которые считаем «выключено»
DISABLED_FLAG_VALUES = ("0", "false", "False")


def get_market_data_df(as_of_date=None):
    from crypto_analysis.models import MarketData

    qs = MarketData.objects.all().values(
        "cryptocurrency",
        "date",
        "open_price",
        "high_price",
        "low_price",
        "close_price",
        "volume",
    )
    if as_of_date:
        qs = filter_as_of(qs, as_of_date, field="date", utc=False)
    df = pd.DataFrame.from_records(qs)
    if not df.empty:
        df["date"] = pd.to_datetime(df["date"]).apply(lambda x: x.timestamp())
        df["news_hour"] = (
            pd.to_datetime(df["date"], unit="s").dt.floor("h").apply(lambda x: x.timestamp())
        )
    return df


def get_indicators_df(as_of_date=None):
    from crypto_analysis.models import IndicatorData

    qs = IndicatorData.objects.all().values("cryptocurrency", "date", "indicator_name", "value")
    if as_of_date:
        qs = filter_as_of(qs, as_of_date, field="date", utc=False)
    df = pd.DataFrame.from_records(qs)
    if not df.empty:
        df["date"] = pd.to_datetime(df["date"]).apply(lambda x: x.timestamp())
        df["news_hour"] = (
            pd.to_datetime(df["date"], unit="s").dt.floor("h").apply(lambda x: x.timestamp())
        )
        df = df.pivot_table(
            index=["cryptocurrency", "date", "news_hour"],
            columns="indicator_name",
            values="value",
        ).reset_index()
        return df.dropna(axis=1, how="all")
    return df


def get_derivatives_df(as_of_date=None):
    """Загрузить деривативные данные (funding, OI, L/S ratio) из БД."""
    from crypto_analysis.models import DerivativesData

    qs = DerivativesData.objects.all().values(
        "cryptocurrency",
        "date",
        "funding_rate",
        "open_interest",
        "long_ratio",
        "short_ratio",
    )
    if as_of_date:
        qs = filter_as_of(qs, as_of_date, field="date", utc=False)
    df = pd.DataFrame.from_records(qs)
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"], utc=True)
    df = df.rename(columns={"cryptocurrency": "series"})
    return df.sort_values(["series", "date"]).drop_duplicates(
        subset=["series", "date"], keep="last"
    )


def _add_fear_greed_index(df_merged):
    """
    Подмешать Fear & Greed Index из SentimentData (source='fear_greed', symbol='GLOBAL').

    raw_value = оригинальное значение 0..100 — именно то, что модели видели ранее
    как MarketData.FEAR_GREED.close_price. Индекс дневной, поэтому ресэмплим к дню
    (last за сутки): так merge_asof не прыгает внутри суток, даже если в БД по
    историческим причинам лежит несколько записей за день.
    """
    from crypto_analysis.models import SentimentData

    fg_qs = SentimentData.objects.filter(source="fear_greed", symbol="GLOBAL").values(
        "timestamp", "raw_value"
    )
    df_fg = pd.DataFrame.from_records(fg_qs)
    if df_fg.empty:
        return df_merged

    df_fg = df_fg.rename(columns={"timestamp": "date", "raw_value": "fear_greed_index"})
    df_fg["date"] = pd.to_datetime(df_fg["date"], utc=True)
    df_fg = df_fg.dropna(subset=["fear_greed_index"]).sort_values("date")

    df_fg["_day"] = df_fg["date"].dt.floor("D")
    df_fg = (
        df_fg.groupby("_day", as_index=False)
        .agg({"fear_greed_index": "last"})
        .rename(columns={"_day": "date"})
        .sort_values("date")
    )

    df_merged["date"] = ensure_utc_series(df_merged["date"])

    df_merged = pd.merge_asof(
        df_merged.sort_values("date"),
        df_fg[["date", "fear_greed_index"]],
        on="date",
        direction="backward",
    )
    df_merged["fear_greed_index"] = df_merged["fear_greed_index"].interpolate(method="nearest")
    return df_merged


def _add_derivatives(df_merged, as_of_date=None):
    """Подмешать funding / OI / long-short ratio по каждой паре (merge_asof назад)."""
    df_deriv = get_derivatives_df(as_of_date)
    if not df_deriv.empty:
        df_merged["_dk"] = df_merged["series"].str.replace("/", "_")
        deriv_merge = df_deriv[["date", "series", *DERIVATIVE_COLUMNS]].copy()
        deriv_merge = deriv_merge.rename(columns={"series": "_dk"})

        df_merged["date"] = ensure_utc_series(df_merged["date"])
        deriv_merge["date"] = ensure_utc_series(deriv_merge["date"])

        df_merged = df_merged.sort_values("date")
        deriv_merge = deriv_merge.sort_values("date")

        df_merged = pd.merge_asof(
            df_merged,
            deriv_merge,
            on="date",
            by="_dk",
            direction="backward",
        )
        df_merged = df_merged.drop(columns=["_dk"])

    # Колонки должны существовать всегда: ниже по течению на них рассчитывают.
    for col in DERIVATIVE_COLUMNS:
        if col not in df_merged.columns:
            df_merged[col] = np.nan
    return df_merged


def _add_price_lags(df_merged):
    """Лаг и скользящее среднее цены закрытия внутри каждой серии."""
    for col in ["close_price"]:
        if col in df_merged.columns:
            df_merged[f"{col}_lag1"] = df_merged.groupby("series")[col].shift(1)
            df_merged[f"{col}_rolling3"] = (
                df_merged.groupby("series")[col]
                .rolling(window=PRICE_ROLLING_WINDOW, min_periods=1)
                .mean()
                .reset_index(level=0, drop=True)
            )
    return df_merged


def _detect_main_symbol(df_merged) -> str:
    """Ведущая монета рынка: BTC в любом из принятых написаний, иначе первая серия."""
    series = df_merged["series"].unique()
    for sym in MAIN_SYMBOL_CANDIDATES:
        if sym in series:
            return sym
    return series[0]


def _add_cross_asset_correlations(df_merged, main_symbol, external_assets, windows):
    """Скользящие корреляции ведущей монеты с внешними активами по окнам (в днях)."""
    df_main = (
        df_merged[df_merged["series"] == main_symbol][["date", "close_price"]]
        .copy()
        .drop_duplicates(subset=["date"], keep="last")
        .rename(columns={"close_price": f"close_{main_symbol}"})
        .set_index("date")
    )

    all_corr_series = {}
    for asset in external_assets:
        if asset not in df_merged["series"].unique():
            continue
        df_ext = (
            df_merged[df_merged["series"] == asset][["date", "close_price"]]
            .copy()
            .drop_duplicates(subset=["date"], keep="last")
            .rename(columns={"close_price": f"close_{asset}"})
            .set_index("date")
        )
        df_corr = df_main.join(df_ext, how="inner")
        for win in windows:
            win_h = win * HOURS_PER_DAY
            col_name = f"corr_{main_symbol.lower()}_{asset.lower()}_{win}d"
            all_corr_series[col_name] = (
                df_corr[f"close_{main_symbol}"]
                .rolling(window=win_h, min_periods=CORR_MIN_PERIODS)
                .corr(df_corr[f"close_{asset}"])
            )

    if not all_corr_series:
        return df_merged

    df_all_corr = pd.DataFrame(all_corr_series)
    df_all_corr.index.name = "date"
    return pd.merge(df_merged, df_all_corr.reset_index(), on="date", how="left")


def _add_btc_leader_features(df_merged, main_symbol):
    """Доходности/объём/волатильность ведущей монеты — общий фон для всех пар."""
    df_btc = (
        df_merged[df_merged["series"] == main_symbol][["date", "close_price", "volume"]]
        .copy()
        .sort_values("date")
        .drop_duplicates(subset=["date"], keep="last")
        .set_index("date")
    )

    for h in BTC_RETURN_HORIZONS_H:
        df_btc[f"btc_return_{h}h"] = df_btc["close_price"].pct_change(h, fill_method=None)
    df_btc["btc_volume_change_24h"] = df_btc["volume"].pct_change(HOURS_PER_DAY, fill_method=None)
    df_btc["btc_volatility_24h"] = (
        df_btc["close_price"]
        .pct_change(1, fill_method=None)
        .rolling(HOURS_PER_DAY, min_periods=BTC_VOLATILITY_MIN_PERIODS)
        .std()
    )

    btc_feat_cols = [c for c in df_btc.columns if c.startswith("btc_")]
    if not btc_feat_cols:
        return df_merged

    df_merged = pd.merge(df_merged, df_btc[btc_feat_cols].reset_index(), on="date", how="left")
    logger.info(f"Добавлено {len(btc_feat_cols)} BTC-лидирующих признаков")
    return df_merged


def _add_etf_features(df_merged, external_assets):
    """Агрегаты по ETF-тикерам из внешних активов (суммарный объём и средняя доходность)."""
    etf_tickers = [a for a in external_assets if a in df_merged["series"].unique()]
    if not etf_tickers:
        return df_merged

    etf_frames = []
    for etf in etf_tickers:
        ef = (
            df_merged[df_merged["series"] == etf][["date", "close_price", "volume"]]
            .copy()
            .sort_values("date")
            .drop_duplicates(subset=["date"], keep="last")
            .set_index("date")
        )
        safe = etf.lower().replace("/", "_").replace(" ", "_")
        ef = ef.rename(
            columns={
                "close_price": f"etf_{safe}_close",
                "volume": f"etf_{safe}_volume",
            }
        )
        ef[f"etf_{safe}_return_1d"] = ef[f"etf_{safe}_close"].pct_change(
            HOURS_PER_DAY, fill_method=None
        )
        ef[f"etf_{safe}_vol_change"] = ef[f"etf_{safe}_volume"].pct_change(
            HOURS_PER_DAY, fill_method=None
        )
        etf_frames.append(ef)

    df_etf = pd.concat(etf_frames, axis=1)
    etf_vol_cols = [c for c in df_etf.columns if c.endswith("_volume")]
    if etf_vol_cols:
        df_etf["etf_total_volume"] = df_etf[etf_vol_cols].sum(axis=1)
    etf_ret_cols = [c for c in df_etf.columns if c.endswith("_return_1d")]
    if etf_ret_cols:
        df_etf["etf_avg_return_1d"] = df_etf[etf_ret_cols].mean(axis=1)

    drop_raw = [c for c in df_etf.columns if c.endswith("_close")]
    df_etf = df_etf.drop(columns=drop_raw, errors="ignore").reset_index()
    df_merged = pd.merge(df_merged, df_etf, on="date", how="left")
    logger.info(f"Добавлены ETF-признаки: {list(df_etf.columns)}")
    return df_merged


def _add_market_derivative_aggregates(df_merged, external_assets):
    """Рыночные агрегаты деривативов по всем крипто-парам на каждый час."""
    has_derivs = all(c in df_merged.columns for c in DERIVATIVE_COLUMNS)
    if not has_derivs or df_merged["funding_rate"].notna().sum() == 0:
        return df_merged

    trad_names = set(get_traditional_assets_env().values())
    # Fear & Greed мигрирован в SentimentData и больше не присутствует в df_merged
    # как series — исключение {"FEAR_GREED"} удалено.
    exclude_from_agg = external_assets | trad_names

    df_crypto_only = df_merged[~df_merged["series"].isin(exclude_from_agg)].copy()

    mkt_agg = (
        df_crypto_only.groupby("date")
        .agg(
            mkt_avg_funding=("funding_rate", "mean"),
            mkt_avg_ls_ratio=("long_ratio", lambda x: x.mean() if x.notna().any() else np.nan),
            mkt_total_oi=("open_interest", "sum"),
        )
        .reset_index()
        .sort_values("date")
    )

    mkt_agg["mkt_oi_change_24h"] = mkt_agg["mkt_total_oi"].pct_change(
        HOURS_PER_DAY, fill_method=None
    )
    mkt_agg["mkt_avg_funding_ma8"] = (
        mkt_agg["mkt_avg_funding"].rolling(MKT_FUNDING_MA_WINDOW, min_periods=1).mean()
    )

    df_merged = pd.merge(df_merged, mkt_agg, on="date", how="left")
    logger.info("Добавлены агрегированные рыночные деривативные признаки")
    return df_merged


def _add_cross_pair_ratios(df_merged, main_symbol, external_assets):
    """Относительная сила пары к ведущей монете (ratio и его суточное изменение)."""
    if not main_symbol:
        return df_merged

    all_crypto = [
        s for s in df_merged["series"].unique() if s not in external_assets and s != main_symbol
    ]
    df_btc_close = (
        df_merged[df_merged["series"] == main_symbol][["date", "close_price"]]
        .drop_duplicates(subset=["date"], keep="last")
        .rename(columns={"close_price": "_btc_close"})
    )
    df_merged = pd.merge(df_merged, df_btc_close, on="date", how="left")

    crypto_mask = ~df_merged["series"].isin(external_assets | {main_symbol})
    df_merged.loc[crypto_mask, "pair_btc_ratio"] = df_merged.loc[
        crypto_mask, "close_price"
    ] / df_merged.loc[crypto_mask, "_btc_close"].replace(0, np.nan)
    df_merged["pair_btc_ratio_change_24h"] = df_merged.groupby("series")[
        "pair_btc_ratio"
    ].pct_change(HOURS_PER_DAY, fill_method=None)

    btc_mask = df_merged["series"] == main_symbol
    df_merged.loc[btc_mask, "pair_btc_ratio"] = 1.0
    df_merged.loc[btc_mask, "pair_btc_ratio_change_24h"] = 0.0

    df_merged = df_merged.drop(columns=["_btc_close"])
    logger.info(f"Добавлены кросс-парные BTC ratios для {len(all_crypto)} монет")
    return df_merged


def _add_wash_volume_features(df_merged):
    """
    Wash-volume признаки (Фаза 1.0-D, CoinGecko adjusted_volume).

    Добавляет wash_ratio = raw / adjusted, очищенный объём volume_adjusted_usd и
    производную volume_wash_penalty = 1 / max(wash_ratio, 1): 1.0 — чистый рынок,
    0.5 — raw вдвое больше adjusted. Это признак, а не hard-filter: модель сама
    решает, доверять ли объёму на парах с высоким wash_ratio.
    """
    try:
        from crypto_analysis.models import CoinGeckoAdjustedVolume

        cg_qs = CoinGeckoAdjustedVolume.objects.values(
            "symbol",
            "date",
            "wash_ratio",
            "volume_adjusted_usd",
            "volume_raw_usd",
            "anomaly_exchange_count",
        )
        df_cg = pd.DataFrame.from_records(cg_qs)
    except Exception as e:
        logger.warning(f"CoinGeckoAdjustedVolume недоступен: {e}")
        df_cg = pd.DataFrame()

    if df_cg.empty:
        logger.info("CoinGeckoAdjustedVolume ещё пуст — wash-volume фичи пропущены")
        return df_merged

    df_cg["date"] = pd.to_datetime(df_cg["date"], utc=True)
    df_cg = df_cg.rename(
        columns={
            "symbol": "series",
            "volume_raw_usd": "volume_raw_usd_cg",
            "anomaly_exchange_count": "anomaly_exchanges_cg",
        }
    )
    df_cg["volume_wash_penalty"] = 1.0 / df_cg["wash_ratio"].clip(lower=1.0)
    # merge_asof(on="date", by="series") требует, чтобы ключ `date` был
    # МОНОТОННЫМ ГЛОБАЛЬНО (а не внутри series). Сортировка по
    # ["series","date"] ломает это → "left keys must be sorted".
    # Сортируем по date (stable mergesort), by="series" pandas разруливает сам.
    df_cg = df_cg.sort_values("date", kind="mergesort")

    df_merged["date"] = ensure_utc_series(df_merged["date"])
    df_merged = df_merged.sort_values("date", kind="mergesort").reset_index(drop=True)

    df_merged = pd.merge_asof(
        df_merged,
        df_cg[["series", "date", *WASH_VOLUME_COLUMNS]],
        on="date",
        by="series",
        direction="backward",
        tolerance=pd.Timedelta(days=WASH_VOLUME_TOLERANCE_DAYS),
    )
    logger.info(
        f"Добавлены wash-volume фичи: {WASH_VOLUME_COLUMNS} "
        f"(CoinGecko покрытие: {df_cg['series'].nunique()} пар, "
        f"{len(df_cg)} дневных точек)"
    )
    return df_merged


def _add_integrated_features(df_merged, as_of_date=None):
    """
    Добавить «забытые» источники (Фаза 2.1): orderbook, ликвидации, taker,
    sentiment, news, cross-asset, on-chain и chunk_id — несколько десятков колонок.

    По умолчанию включено; ENABLE_INTEGRATED_FEATURES=0 воспроизводит «старое»
    поведение unified (для сравнения моделей до/после включения признаков).

    Падение интеграции НЕ проглатывается: иначе датасет без десятков колонок
    молча уехал бы в обучение, а расхождение в наборе признаков обнаружилось бы
    сильно позже. Осознанная деградация включается ALLOW_DEGRADED_FEATURES=1.
    """
    if os.getenv("ENABLE_INTEGRATED_FEATURES", "1") in DISABLED_FLAG_VALUES:
        df_merged.attrs["integrated_features"] = False
        return df_merged

    from crypto_analysis.preprocess.data_aggregator_integration import add_integrated_features

    try:
        df_merged = add_integrated_features(df_merged, as_of_date=as_of_date)
    except Exception as exc:
        if os.getenv("ALLOW_DEGRADED_FEATURES", "0") in DISABLED_FLAG_VALUES:
            raise RuntimeError(
                "add_integrated_features упал: unified остался бы без интегрированных "
                "признаков. Почините источник или выставьте ALLOW_DEGRADED_FEATURES=1, "
                "если деградация датасета допустима осознанно."
            ) from exc
        logger.exception(
            f"add_integrated_features упал, продолжаем по ALLOW_DEGRADED_FEATURES: {exc}"
        )
        df_merged.attrs["integrated_features"] = False
        return df_merged

    df_merged.attrs["integrated_features"] = True
    logger.info(
        "Интеграция Фазы 2.1: добавлены orderbook / liquidations / "
        "taker / sentiment / news / cross_asset / onchain + chunk_id"
    )
    return df_merged


def build_unified_dataframe(as_of_date=None):
    """
    Собрать единый датасет: рынок + индикаторы + все внешние источники.

    Оркестратор: каждый блок признаков вынесен в отдельную функцию df → df,
    поэтому блоки тестируются по отдельности, а сборка читается целиком.
    """
    df_market = get_market_data_df(as_of_date)
    df_indicators = get_indicators_df(as_of_date)

    if df_market.empty:
        return pd.DataFrame()

    df_merged = pd.merge(
        df_market,
        df_indicators,
        on=["cryptocurrency", "date", "news_hour"],
        how="left",
        suffixes=("", "_ind"),
    )

    for col in ["date", "news_hour"]:
        if col in df_merged.columns:
            df_merged[col] = pd.to_datetime(df_merged[col], unit="s", utc=True)

    df_merged = _add_fear_greed_index(df_merged)
    df_merged = df_merged.rename(columns={"cryptocurrency": "series"})

    external_assets = set(settings.EXTERNAL_ASSETS)

    df_merged = _add_derivatives(df_merged, as_of_date)
    df_merged = _add_price_lags(df_merged)
    main_symbol = _detect_main_symbol(df_merged)
    df_merged = _add_cross_asset_correlations(
        df_merged, main_symbol, external_assets, settings.MARKET_WINDOWS
    )
    df_merged = _add_btc_leader_features(df_merged, main_symbol)
    df_merged = _add_etf_features(df_merged, external_assets)
    df_merged = _add_market_derivative_aggregates(df_merged, external_assets)
    df_merged = _add_cross_pair_ratios(df_merged, main_symbol, external_assets)
    df_merged = _add_wash_volume_features(df_merged)
    return _add_integrated_features(df_merged, as_of_date)


def validate_data(df):
    """Валидация данных на аномалии"""
    issues = []

    # Проверка на нулевые или отрицательные цены
    price_cols = ["open_price", "high_price", "low_price", "close_price"]
    for col in price_cols:
        if col in df.columns:
            zero_or_neg = (df[col] <= 0).sum()
            if zero_or_neg > 0:
                issues.append(f"{col}: {zero_or_neg} нулевых/отрицательных значений")
                # Заменяем на предыдущее значение
                df[col] = df[col].replace([0, -np.inf], np.nan)
                df[col] = df[col].ffill().bfill()

    # Проверка на отрицательные объемы
    if "volume" in df.columns:
        neg_vol = (df["volume"] < 0).sum()
        if neg_vol > 0:
            issues.append(f"volume: {neg_vol} отрицательных значений")
            df["volume"] = df["volume"].clip(lower=0)

    # Проверка логической согласованности цен
    if all(col in df.columns for col in ["high_price", "low_price", "open_price", "close_price"]):
        invalid_high_low = (df["high_price"] < df["low_price"]).sum()
        if invalid_high_low > 0:
            issues.append(f"high_price < low_price: {invalid_high_low} случаев")
            # Исправляем: high должен быть >= low
            df["high_price"] = df[["high_price", "low_price"]].max(axis=1)

        invalid_ohlc = (
            (df["high_price"] < df["open_price"])
            | (df["high_price"] < df["close_price"])
            | (df["low_price"] > df["open_price"])
            | (df["low_price"] > df["close_price"])
        ).sum()
        if invalid_ohlc > 0:
            issues.append(f"Несогласованность OHLC: {invalid_ohlc} случаев")
            # Исправляем: high должен быть >= всех, low <= всех
            df["high_price"] = df[["high_price", "open_price", "close_price"]].max(axis=1)
            df["low_price"] = df[["low_price", "open_price", "close_price"]].min(axis=1)

    if issues:
        logger.warning(f"Обнаружены проблемы в данных: {', '.join(issues)}")

    return df


def clip_outliers(data, columns, method="iqr"):
    """
    Улучшенная обработка выбросов с использованием IQR или Z-score.
    Вместо удаления выбросов (что разрывает временной ряд), обрезаем их.

    Parameters:
    -----------
    method : str
        'iqr' - использует межквартильный размах (более устойчив к выбросам)
        'zscore' - использует Z-score (более чувствителен)
        'percentile' - использует перцентили (старый метод)
    """
    data = data.copy()

    for col in columns:
        if col not in data.columns:
            continue

        col_data = data[col].dropna()
        if len(col_data) == 0:
            continue

        low_q, high_q = OUTLIER_PERCENTILE_FALLBACK

        if method == "iqr":
            # Метод IQR: более устойчив к выбросам
            q1 = col_data.quantile(0.25)
            q3 = col_data.quantile(0.75)
            iqr = q3 - q1

            if iqr > 0:
                lower_bound = q1 - OUTLIER_IQR_FACTOR * iqr
                upper_bound = q3 + OUTLIER_IQR_FACTOR * iqr
            else:
                # Если IQR = 0, используем перцентили
                lower_bound = col_data.quantile(low_q)
                upper_bound = col_data.quantile(high_q)

        elif method == "zscore":
            mean_val = col_data.mean()
            std_val = col_data.std()

            if std_val > 0:
                lower_bound = mean_val - OUTLIER_ZSCORE_FACTOR * std_val
                upper_bound = mean_val + OUTLIER_ZSCORE_FACTOR * std_val
            else:
                # Если std = 0, используем перцентили
                lower_bound = col_data.quantile(low_q)
                upper_bound = col_data.quantile(high_q)

        else:  # method == 'percentile'
            lower_bound = col_data.quantile(OUTLIER_PERCENTILE_METHOD[0])
            upper_bound = col_data.quantile(OUTLIER_PERCENTILE_METHOD[1])

        # Обрезаем выбросы
        data[col] = data[col].clip(lower=lower_bound, upper=upper_bound)

    return data


def get_timestamp(x):
    return x if isinstance(x, (float, int)) else x.timestamp()


def _impute_numeric(frame, price_cols, indicator_cols, numeric_cols, medians):
    """
    Единая цепочка заполнения пропусков в числовых колонках.

    Цены — ffill/bfill (последняя известная цена), остальное — линейная
    интерполяция и медиана обучающей выборки; затем снимаются ±inf и
    заполняется всё, что осталось. Одна функция на train и на полный ряд,
    чтобы два датасета из одного df не жили по разным правилам.
    """
    for col in price_cols:
        if col in frame.columns:
            frame[col] = frame[col].ffill().bfill()

    for col in indicator_cols:
        if col in frame.columns:
            frame[col] = frame[col].interpolate(method="linear", limit_direction="both")
            frame[col] = frame[col].fillna(medians.get(col, 0))

    present = [col for col in numeric_cols if col in frame.columns]
    frame[present] = frame[present].replace([np.inf, -np.inf], np.nan)
    frame[present] = frame[present].fillna(medians)
    return frame


def preprocessing_data(df):
    if "date" not in df.columns:
        if "date_x" in df.columns:
            df = df.rename(columns={"date_x": "date"})
        elif "date_y" in df.columns:
            df = df.rename(columns={"date_y": "date"})
        else:
            raise KeyError("Не найдена колонка 'date' в DataFrame.")

    # Валидация данных перед обработкой
    df = validate_data(df)

    df = df.sort_values("date").reset_index(drop=True)
    df["date_numeric"] = df["date"].apply(get_timestamp)
    df["news_hour_numeric"] = df["news_hour"].apply(get_timestamp)
    df["hour"] = pd.to_datetime(df["date"], unit="s").dt.hour
    df["dayofweek"] = pd.to_datetime(df["date"], unit="s").dt.dayofweek

    # Улучшенная обработка выбросов с использованием IQR
    price_cols = ["open_price", "high_price", "low_price", "close_price"]
    df = clip_outliers(df, price_cols, method="iqr")

    volume_cols = ["volume"]
    numeric_cols = price_cols + volume_cols + ["date_numeric", "news_hour_numeric"]

    additional_numeric = df.select_dtypes(include=[np.number]).columns.tolist()
    for col in additional_numeric:
        if col not in numeric_cols and col not in ["close_price_1h", "close_price_24h"]:
            numeric_cols.append(col)

    df["close_price_1h"] = df.groupby("series")["close_price"].shift(-1)
    df["close_price_24h"] = df.groupby("series")["close_price"].shift(-24)

    df_train_full = df.dropna(subset=["close_price_1h", "close_price_24h"]).reset_index(drop=True)
    split_idx = int(len(df_train_full) * TRAIN_FRACTION)
    df_train = df_train_full.iloc[:split_idx].copy().reset_index(drop=True)

    # Медианы считаем ТОЛЬКО по обучающей части — ими же заполняем полный ряд,
    # иначе в признаки утекла бы статистика будущего.
    train_medians = df_train[numeric_cols].median()

    price_related_cols = [col for col in numeric_cols if "price" in col.lower()]
    indicator_cols = [col for col in numeric_cols if col not in price_related_cols]

    df_train = _impute_numeric(
        df_train, price_related_cols, indicator_cols, numeric_cols, train_medians
    )

    features_to_scale = numeric_cols.copy()
    if "close_price_1h" in features_to_scale:
        features_to_scale.remove("close_price_1h")
    if "close_price_24h" in features_to_scale:
        features_to_scale.remove("close_price_24h")

    std_scaler = StandardScaler()
    X_train_std = std_scaler.fit_transform(df_train[features_to_scale])

    y_train = df_train[["close_price_1h", "close_price_24h"]]

    target_scaler_std = StandardScaler()
    y_train_std_scaled = target_scaler_std.fit_transform(y_train)

    # Полный ряд для инференса проходит ТУ ЖЕ очистку, что и train: иначе
    # processed_full_data_*.csv уносил бы NaN и ±inf там, где train уже вычищен.
    df_full_std = _impute_numeric(
        df.copy(), price_related_cols, indicator_cols, numeric_cols, train_medians
    )
    df_full_std[features_to_scale] = std_scaler.transform(df_full_std[features_to_scale])

    processed_data = {
        "df_original": df,
        "df_train_std": df_train.reset_index(drop=True),
        "X_train_std": pd.DataFrame(X_train_std, columns=features_to_scale),
        "y_train_std": y_train,
        "y_train_std_scaled": pd.DataFrame(
            y_train_std_scaled, columns=["close_price_1h", "close_price_24h"]
        ),
        "df_full_std": df_full_std,
        "std_scaler": std_scaler,
        "target_scaler_std": target_scaler_std,
    }
    return processed_data, features_to_scale


def process_and_save_currency(currency_df_tuple):
    """Выгрузить в CSV unified / train / full-ряд по одной паре (вызывается в воркере)."""
    currency, df_currency = currency_df_tuple

    save_path = os.path.join(os.getcwd(), "data_exports")
    safe_currency = to_underscore(currency)
    processed_data, _features_to_scale = preprocessing_data(df_currency)
    unified_file = os.path.join(save_path, f"unified_data_{safe_currency}.csv")
    df_currency.to_csv(unified_file, index=False)

    processed_file = os.path.join(save_path, f"processed_data_{safe_currency}.csv")
    processed_data["df_train_std"].to_csv(processed_file, index=False)

    processed_full_std_file = os.path.join(save_path, f"processed_full_data_{safe_currency}.csv")
    processed_data["df_full_std"].to_csv(processed_full_std_file, index=False)
    return f"Saved files for {currency}"


def get_traditional_assets_env():
    """
    Разбор TRADITIONAL_ASSETS: 'TICKER:Имя,...' → {ticker: name}.

    Повторяет data_fetcher.get_traditional_assets; импортировать оттуда нельзя без
    того, чтобы затащить в препроцессинг весь стек загрузчика (ccxt, yfinance),
    поэтому правильное место для разбора — settings.py, как уже сделано для
    EXTERNAL_ASSETS.
    """
    traditional_assets_str = os.getenv("TRADITIONAL_ASSETS", "")
    assets = {}
    for asset in traditional_assets_str.split(","):
        if ":" in asset:
            ticker, name = asset.split(":", 1)
            assets[ticker.strip()] = name.strip()
    return assets


def save_csv_files_by_currency(as_of_date=None):
    df = build_unified_dataframe(as_of_date)
    if df.empty:
        raise ValueError("Объединённый DataFrame пуст!")

    if df.attrs.get("integrated_features") is False:
        logger.warning(
            "unified собран БЕЗ интегрированных признаков "
            "(ENABLE_INTEGRATED_FEATURES=0 или разрешённая деградация) — "
            "в CSV уйдёт урезанный набор колонок"
        )

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        df[col] = df[col].replace([np.inf, -np.inf], np.nan)
        df[col] = df[col].ffill().bfill()

    save_path = os.path.join(os.getcwd(), "data_exports")
    os.makedirs(save_path, exist_ok=True)

    traditional_assets = get_traditional_assets_env()
    traditional_asset_tickers = set(traditional_assets.keys())
    traditional_asset_names = set(traditional_assets.values())

    # Единственный источник истины — settings (он же разбирает переменную окружения).
    external_assets = set(settings.EXTERNAL_ASSETS)

    exclude_assets = traditional_asset_tickers | traditional_asset_names | external_assets

    all_series = list(df["series"].unique())

    # Ограничиваем крипто-пары теми, что заданы в CRYPTOPAIRS (.env),
    # чтобы не тратить время на монеты, которые не участвуют в торговле/обучении.
    allowed_pairs = set(settings.CRYPTOPAIRS_UNDERSCORE) | set(settings.SIGNAL_PAIRS_UNDERSCORE)

    # Сравниваем в одном формате: в БД series = "BTC/USDT", в CRYPTOPAIRS = "BTC/USDT" → нормализуем к "BTC_USDT"
    currencies = [
        c
        for c in all_series
        if c not in exclude_assets and (not allowed_pairs or to_underscore(c) in allowed_pairs)
    ]

    currency_dfs = [(currency, df[df["series"] == currency].copy()) for currency in currencies]
    with ProcessPoolExecutor(max_workers=4) as executor:
        results = executor.map(process_and_save_currency, currency_dfs)
        for result in results:
            logger.info(result)
    return save_path
