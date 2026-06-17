import pandas as pd
import numpy as np
import os
import warnings
import logging
from sklearn.preprocessing import StandardScaler
from concurrent.futures import ProcessPoolExecutor
from django.conf import settings

warnings.filterwarnings("ignore", category=RuntimeWarning, module="sklearn")
warnings.filterwarnings("ignore", category=RuntimeWarning, module="numpy")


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
        qs = qs.filter(date__lte=pd.to_datetime(as_of_date, unit="s"))
    df = pd.DataFrame.from_records(qs)
    if not df.empty:
        df["date"] = pd.to_datetime(df["date"]).apply(lambda x: x.timestamp())
        df["news_hour"] = (
            pd.to_datetime(df["date"], unit="s")
            .dt.floor("h")
            .apply(lambda x: x.timestamp())
        )
    return df


def get_indicators_df(as_of_date=None):
    from crypto_analysis.models import IndicatorData

    qs = IndicatorData.objects.all().values(
        "cryptocurrency", "date", "indicator_name", "value"
    )
    if as_of_date:
        qs = qs.filter(date__lte=pd.to_datetime(as_of_date, unit="s"))
    df = pd.DataFrame.from_records(qs)
    if not df.empty:
        df["date"] = pd.to_datetime(df["date"]).apply(lambda x: x.timestamp())
        df["news_hour"] = (
            pd.to_datetime(df["date"], unit="s")
            .dt.floor("h")
            .apply(lambda x: x.timestamp())
        )
        df = df.pivot_table(
            index=["cryptocurrency", "date", "news_hour"],
            columns="indicator_name",
            values="value",
        ).reset_index()
        df = df.dropna(axis=1, how="all")
    return df


def get_derivatives_df(as_of_date=None):
    """Загрузить деривативные данные (funding, OI, L/S ratio) из БД."""
    from crypto_analysis.models import DerivativesData

    qs = DerivativesData.objects.all().values(
        "cryptocurrency", "date",
        "funding_rate", "open_interest", "long_ratio", "short_ratio",
    )
    if as_of_date:
        qs = qs.filter(date__lte=pd.to_datetime(as_of_date, unit="s"))
    df = pd.DataFrame.from_records(qs)
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"], utc=True)
    df = df.rename(columns={"cryptocurrency": "series"})
    df = df.sort_values(["series", "date"]).drop_duplicates(subset=["series", "date"], keep="last")
    return df


def build_unified_dataframe(as_of_date=None):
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

    # Fear & Greed Index берём из SentimentData (source='fear_greed', symbol='GLOBAL').
    # raw_value = оригинальное значение 0..100 — именно то, что модели видели ранее
    # как MarketData.FEAR_GREED.close_price. Даёт полную обратную совместимость ML.
    # В день может быть несколько записей (backfill в 12:00 UTC + real-time
    # snapshots каждые 30 минут из sentiment_collector). Ресэмплим к дневному,
    # беря последнее значение за день, чтобы merge_asof не прыгал внутри суток.
    from crypto_analysis.models import SentimentData

    fg_qs = SentimentData.objects.filter(
        source="fear_greed", symbol="GLOBAL"
    ).values("timestamp", "raw_value")
    df_fg = pd.DataFrame.from_records(fg_qs)
    if not df_fg.empty:
        df_fg = df_fg.rename(
            columns={"timestamp": "date", "raw_value": "fear_greed_index"}
        )
        df_fg["date"] = pd.to_datetime(df_fg["date"], utc=True)
        df_fg = df_fg.dropna(subset=["fear_greed_index"]).sort_values("date")

        df_fg["_day"] = df_fg["date"].dt.floor("D")
        df_fg = (
            df_fg.groupby("_day", as_index=False)
            .agg({"fear_greed_index": "last"})
            .rename(columns={"_day": "date"})
            .sort_values("date")
        )

        if df_merged["date"].dt.tz is None:
            df_merged["date"] = df_merged["date"].dt.tz_localize("UTC")

        df_merged = pd.merge_asof(
            df_merged.sort_values("date"),
            df_fg[["date", "fear_greed_index"]],
            on="date",
            direction="backward",
        )
        df_merged["fear_greed_index"] = df_merged["fear_greed_index"].interpolate(
            method="nearest"
        )

    df_merged.rename(columns={"cryptocurrency": "series"}, inplace=True)

    df_deriv = get_derivatives_df(as_of_date)
    deriv_cols = ["funding_rate", "open_interest", "long_ratio", "short_ratio"]
    if not df_deriv.empty:
        df_merged["_dk"] = df_merged["series"].str.replace("/", "_")
        deriv_merge = df_deriv[["date", "series"] + deriv_cols].copy()
        deriv_merge = deriv_merge.rename(columns={"series": "_dk"})

        if df_merged["date"].dt.tz is None:
            df_merged["date"] = df_merged["date"].dt.tz_localize("UTC")
        if deriv_merge["date"].dt.tz is None:
            deriv_merge["date"] = deriv_merge["date"].dt.tz_localize("UTC")

        df_merged = df_merged.sort_values("date")
        deriv_merge = deriv_merge.sort_values("date")

        df_merged = pd.merge_asof(
            df_merged, deriv_merge,
            on="date", by="_dk", direction="backward",
        )
        df_merged.drop(columns=["_dk"], inplace=True)

    for col in deriv_cols:
        if col not in df_merged.columns:
            df_merged[col] = np.nan

    for col in ["close_price"]:
        if col in df_merged.columns:
            df_merged[f"{col}_lag1"] = df_merged.groupby("series")[col].shift(1)
            df_merged[f"{col}_rolling3"] = (
                df_merged.groupby("series")[col]
                .rolling(window=3, min_periods=1)
                .mean()
                .reset_index(level=0, drop=True)
            )

    main_symbol = None
    for sym in ["BTC/USDT", "BTCUSDT", "BTC"]:
        if sym in df_merged["series"].unique():
            main_symbol = sym
            break
    if main_symbol is None:
        main_symbol = df_merged["series"].unique()[0]

    external_assets = set(getattr(settings, "EXTERNAL_ASSETS", []))
    windows = getattr(settings, "MARKET_WINDOWS", [7, 14, 30])

    df_main = df_merged[df_merged["series"] == main_symbol][
        ["date", "close_price"]
    ].copy().drop_duplicates(subset=["date"], keep="last")
    df_main = df_main.rename(columns={"close_price": f"close_{main_symbol}"})
    df_main = df_main.set_index("date")

    all_corr_series = {}
    for asset in external_assets:
        if asset not in df_merged["series"].unique():
            continue
        df_ext = df_merged[df_merged["series"] == asset][
            ["date", "close_price"]
        ].copy().drop_duplicates(subset=["date"], keep="last")
        df_ext = df_ext.rename(columns={"close_price": f"close_{asset}"})
        df_ext = df_ext.set_index("date")
        df_corr = df_main.join(df_ext, how="inner")
        for win in windows:
            win_h = win * 24
            col_name = f"corr_{main_symbol.lower()}_{asset.lower()}_{win}d"
            all_corr_series[col_name] = (
                df_corr[f"close_{main_symbol}"]
                .rolling(window=win_h, min_periods=12)
                .corr(df_corr[f"close_{asset}"])
            )

    if all_corr_series:
        df_all_corr = pd.DataFrame(all_corr_series)
        df_all_corr.index.name = "date"
        df_merged = pd.merge(
            df_merged, df_all_corr.reset_index(), on="date", how="left",
        )

    # --- BTC leading indicator features (added to every coin) ---
    df_btc = df_merged[df_merged["series"] == main_symbol][
        ["date", "close_price", "volume"]
    ].copy().sort_values("date").drop_duplicates(subset=["date"], keep="last")
    df_btc = df_btc.set_index("date")

    for h in [1, 4, 8, 24]:
        df_btc[f"btc_return_{h}h"] = df_btc["close_price"].pct_change(h, fill_method=None)
    df_btc["btc_volume_change_24h"] = df_btc["volume"].pct_change(24, fill_method=None)
    df_btc["btc_volatility_24h"] = (
        df_btc["close_price"].pct_change(1, fill_method=None)
        .rolling(24, min_periods=6).std()
    )

    btc_feat_cols = [c for c in df_btc.columns if c.startswith("btc_")]
    if btc_feat_cols:
        df_btc_feats = df_btc[btc_feat_cols].reset_index()
        df_merged = pd.merge(df_merged, df_btc_feats, on="date", how="left")
        logging.info(f"Добавлено {len(btc_feat_cols)} BTC-лидирующих признаков")

    # --- ETF features (if loaded via TRADITIONAL_ASSETS) ---
    etf_tickers = [a for a in external_assets if a in df_merged["series"].unique()]
    if etf_tickers:
        etf_frames = []
        for etf in etf_tickers:
            ef = df_merged[df_merged["series"] == etf][
                ["date", "close_price", "volume"]
            ].copy().sort_values("date").drop_duplicates(subset=["date"], keep="last")
            ef = ef.set_index("date")
            safe = etf.lower().replace("/", "_").replace(" ", "_")
            ef = ef.rename(columns={
                "close_price": f"etf_{safe}_close",
                "volume": f"etf_{safe}_volume",
            })
            ef[f"etf_{safe}_return_1d"] = ef[f"etf_{safe}_close"].pct_change(24, fill_method=None)
            ef[f"etf_{safe}_vol_change"] = ef[f"etf_{safe}_volume"].pct_change(24, fill_method=None)
            etf_frames.append(ef)

        df_etf = pd.concat(etf_frames, axis=1)
        etf_vol_cols = [c for c in df_etf.columns if c.endswith("_volume")]
        if etf_vol_cols:
            df_etf["etf_total_volume"] = df_etf[etf_vol_cols].sum(axis=1)
        etf_ret_cols = [c for c in df_etf.columns if c.endswith("_return_1d")]
        if etf_ret_cols:
            df_etf["etf_avg_return_1d"] = df_etf[etf_ret_cols].mean(axis=1)

        drop_raw = [c for c in df_etf.columns if c.endswith("_close")]
        df_etf = df_etf.drop(columns=drop_raw, errors="ignore")
        df_etf = df_etf.reset_index()
        df_merged = pd.merge(df_merged, df_etf, on="date", how="left")
        logging.info(f"Добавлены ETF-признаки: {list(df_etf.columns)}")

    # --- Market-wide derivatives aggregates ---
    deriv_cols_check = ["funding_rate", "open_interest", "long_ratio", "short_ratio"]
    has_derivs = all(c in df_merged.columns for c in deriv_cols_check)
    if has_derivs and df_merged["funding_rate"].notna().sum() > 0:
        traditional_assets_env = get_traditional_assets_env()
        trad_names = set(traditional_assets_env.values())
        # Fear & Greed мигрирован в SentimentData и больше не присутствует в df_merged
        # как series — исключение {"FEAR_GREED"} удалено.
        exclude_from_agg = external_assets | trad_names

        df_crypto_only = df_merged[~df_merged["series"].isin(exclude_from_agg)].copy()

        mkt_agg = df_crypto_only.groupby("date").agg(
            mkt_avg_funding=("funding_rate", "mean"),
            mkt_avg_ls_ratio=("long_ratio", lambda x: x.mean() if x.notna().any() else np.nan),
            mkt_total_oi=("open_interest", "sum"),
        ).reset_index()

        mkt_agg = mkt_agg.sort_values("date")
        mkt_agg["mkt_oi_change_24h"] = mkt_agg["mkt_total_oi"].pct_change(24, fill_method=None)
        mkt_agg["mkt_avg_funding_ma8"] = mkt_agg["mkt_avg_funding"].rolling(8, min_periods=1).mean()

        df_merged = pd.merge(df_merged, mkt_agg, on="date", how="left")
        logging.info("Добавлены агрегированные рыночные деривативные признаки")

    # --- Cross-pair ratios (relative strength vs BTC) ---
    all_crypto = [s for s in df_merged["series"].unique()
                  if s not in external_assets
                  and s != main_symbol]
    if main_symbol:
        df_btc_close = df_merged[df_merged["series"] == main_symbol][
            ["date", "close_price"]
        ].drop_duplicates(subset=["date"], keep="last").rename(
            columns={"close_price": "_btc_close"}
        )
        df_merged = pd.merge(df_merged, df_btc_close, on="date", how="left")

        crypto_mask = ~df_merged["series"].isin(external_assets | {main_symbol})
        df_merged.loc[crypto_mask, "pair_btc_ratio"] = (
            df_merged.loc[crypto_mask, "close_price"] /
            df_merged.loc[crypto_mask, "_btc_close"].replace(0, np.nan)
        )
        df_merged["pair_btc_ratio_change_24h"] = (
            df_merged.groupby("series")["pair_btc_ratio"].pct_change(24, fill_method=None)
        )

        btc_mask = df_merged["series"] == main_symbol
        df_merged.loc[btc_mask, "pair_btc_ratio"] = 1.0
        df_merged.loc[btc_mask, "pair_btc_ratio_change_24h"] = 0.0

        df_merged.drop(columns=["_btc_close"], inplace=True)
        logging.info(f"Добавлены кросс-парные BTC ratios для {len(all_crypto)} монет")

    # --- Wash-volume features (Фаза 1.0-D, CoinGecko adjusted_volume) ---
    # Добавляет две фичи:
    #   wash_ratio          = raw / adjusted (CoinGecko tickers)
    #   volume_adjusted_usd = "очищенный" от wash-trading объём USD
    # Также даём производную volume_wash_penalty = 1 / max(wash_ratio, 1)
    # — универсальный "штраф": 1.0 = чистый рынок, 0.5 = raw ×2 от adjusted.
    # Используется как feature, а не как hard-filter: модель сама решит,
    # игнорировать ли volume на пары с высоким wash_ratio.
    try:
        from crypto_analysis.models import CoinGeckoAdjustedVolume

        cg_qs = CoinGeckoAdjustedVolume.objects.values(
            "symbol", "date", "wash_ratio",
            "volume_adjusted_usd", "volume_raw_usd",
            "anomaly_exchange_count",
        )
        df_cg = pd.DataFrame.from_records(cg_qs)
    except Exception as e:
        logging.warning(f"CoinGeckoAdjustedVolume недоступен: {e}")
        df_cg = pd.DataFrame()

    if not df_cg.empty:
        df_cg["date"] = pd.to_datetime(df_cg["date"], utc=True)
        df_cg = df_cg.rename(columns={
            "symbol":               "series",
            "wash_ratio":           "wash_ratio",
            "volume_adjusted_usd":  "volume_adjusted_usd",
            "volume_raw_usd":       "volume_raw_usd_cg",
            "anomaly_exchange_count": "anomaly_exchanges_cg",
        })
        df_cg["volume_wash_penalty"] = 1.0 / df_cg["wash_ratio"].clip(lower=1.0)
        # merge_asof(on="date", by="series") требует, чтобы ключ `date` был
        # МОНОТОННЫМ ГЛОБАЛЬНО (а не внутри series). Сортировка по
        # ["series","date"] ломает это → "left keys must be sorted".
        # Сортируем по date (stable mergesort), by="series" pandas разруливает сам.
        df_cg = df_cg.sort_values("date", kind="mergesort")

        if df_merged["date"].dt.tz is None:
            df_merged["date"] = df_merged["date"].dt.tz_localize("UTC")
        df_merged = df_merged.sort_values("date", kind="mergesort").reset_index(drop=True)

        wash_cols = [
            "wash_ratio", "volume_adjusted_usd", "volume_raw_usd_cg",
            "anomaly_exchanges_cg", "volume_wash_penalty",
        ]
        df_merged = pd.merge_asof(
            df_merged,
            df_cg[["series", "date"] + wash_cols],
            on="date", by="series", direction="backward",
            tolerance=pd.Timedelta(days=3),
        )
        logging.info(
            f"Добавлены wash-volume фичи: {wash_cols} "
            f"(CoinGecko покрытие: {df_cg['series'].nunique()} пар, "
            f"{len(df_cg)} дневных точек)"
        )
    else:
        logging.info(
            "CoinGeckoAdjustedVolume ещё пуст — wash-volume фичи пропущены"
        )

    # --- Фаза 2.1: интеграция "забытых" источников ---
    # По умолчанию включено (ENABLE_INTEGRATED_FEATURES=1). Можно выключить
    # переменной окружения чтобы воспроизвести "старое" поведение unified
    # (например, для сравнения моделей до/после включения фичей).
    if os.getenv("ENABLE_INTEGRATED_FEATURES", "1") not in ("0", "false", "False"):
        try:
            from crypto_analysis.preprocess.data_aggregator_integration import (
                add_integrated_features,
            )
            df_merged = add_integrated_features(df_merged, as_of_date=as_of_date)
            logging.info(
                "Интеграция Фазы 2.1: добавлены orderbook / liquidations / "
                "taker / sentiment / news / cross_asset / onchain + chunk_id"
            )
        except Exception as exc:
            logging.exception(
                f"add_integrated_features упал, продолжаем без него: {exc}"
            )

    return df_merged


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
        
        invalid_ohlc = ((df["high_price"] < df["open_price"]) | 
                       (df["high_price"] < df["close_price"]) |
                       (df["low_price"] > df["open_price"]) |
                       (df["low_price"] > df["close_price"])).sum()
        if invalid_ohlc > 0:
            issues.append(f"Несогласованность OHLC: {invalid_ohlc} случаев")
            # Исправляем: high должен быть >= всех, low <= всех
            df["high_price"] = df[["high_price", "open_price", "close_price"]].max(axis=1)
            df["low_price"] = df[["low_price", "open_price", "close_price"]].min(axis=1)
    
    if issues:
        logging.warning(f"Обнаружены проблемы в данных: {', '.join(issues)}")
    
    return df


def clip_outliers(data, columns, method='iqr'):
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
        
        if method == 'iqr':
            # Метод IQR: более устойчив к выбросам
            Q1 = col_data.quantile(0.25)
            Q3 = col_data.quantile(0.75)
            IQR = Q3 - Q1
            
            if IQR > 0:
                lower_bound = Q1 - 2.5 * IQR  # Более мягкая граница, чем стандартные 1.5
                upper_bound = Q3 + 2.5 * IQR
            else:
                # Если IQR = 0, используем перцентили
                lower_bound = col_data.quantile(0.01)
                upper_bound = col_data.quantile(0.99)
        
        elif method == 'zscore':
            # Метод Z-score
            mean_val = col_data.mean()
            std_val = col_data.std()
            
            if std_val > 0:
                z_scores = np.abs((col_data - mean_val) / std_val)
                # Обрезаем значения с |z-score| > 3.5
                lower_bound = mean_val - 3.5 * std_val
                upper_bound = mean_val + 3.5 * std_val
            else:
                # Если std = 0, используем перцентили
                lower_bound = col_data.quantile(0.01)
                upper_bound = col_data.quantile(0.99)
        
        else:  # method == 'percentile'
            # Старый метод перцентилей
            lower_bound = col_data.quantile(0.005)
            upper_bound = col_data.quantile(0.995)
        
        # Обрезаем выбросы
        data[col] = data[col].clip(lower=lower_bound, upper=upper_bound)
    
    return data


def get_timestamp(x):
    return x if isinstance(x, (float, int)) else x.timestamp()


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
    df = clip_outliers(df, price_cols, method='iqr')

    volume_cols = ["volume"]
    numeric_cols = price_cols + volume_cols + ["date_numeric", "news_hour_numeric"]

    additional_numeric = df.select_dtypes(include=[np.number]).columns.tolist()
    for col in additional_numeric:
        if col not in numeric_cols and col not in ["close_price_1h", "close_price_24h"]:
            numeric_cols.append(col)

    df["close_price_1h"] = df.groupby("series")["close_price"].shift(-1)
    df["close_price_24h"] = df.groupby("series")["close_price"].shift(-24)

    df_train_full = df.dropna(subset=["close_price_1h", "close_price_24h"]).reset_index(
        drop=True
    )
    split_idx = int(len(df_train_full) * 0.8)
    df_train = df_train_full.iloc[:split_idx].copy().reset_index(drop=True)
    df_test = df_train_full.iloc[split_idx:].copy().reset_index(drop=True)

    train_medians = df_train[numeric_cols].median()
    train_means = df_train[numeric_cols].mean()
    
    # Улучшенное заполнение пропусков для временных рядов
    # Для ценовых данных используем forward-fill (последняя известная цена)
    # Для индикаторов и других данных - интерполяция или медиана
    
    price_related_cols = [col for col in numeric_cols if 'price' in col.lower()]
    indicator_cols = [col for col in numeric_cols if col not in price_related_cols]
    
    # Для ценовых данных: forward-fill, затем backward-fill
    for col in price_related_cols:
        if col in df_train.columns:
            df_train[col] = df_train[col].ffill().bfill()
        if col in df_test.columns:
            df_test[col] = df_test[col].ffill().bfill()
    
    # Для индикаторов: линейная интерполяция для временных рядов, затем медиана
    for col in indicator_cols:
        if col in df_train.columns:
            # Пробуем линейную интерполяцию (работает для временных рядов)
            df_train[col] = df_train[col].interpolate(method='linear', limit_direction='both')
            # Заполняем оставшиеся пропуски медианой
            df_train[col] = df_train[col].fillna(train_medians.get(col, 0))
        
        if col in df_test.columns:
            df_test[col] = df_test[col].interpolate(method='linear', limit_direction='both')
            df_test[col] = df_test[col].fillna(train_medians.get(col, 0))

    # Обработка бесконечных значений
    df_train[numeric_cols] = df_train[numeric_cols].replace([np.inf, -np.inf], np.nan)
    df_test[numeric_cols] = df_test[numeric_cols].replace([np.inf, -np.inf], np.nan)
    
    # Финальное заполнение оставшихся пропусков
    df_train[numeric_cols] = df_train[numeric_cols].fillna(train_medians)
    df_test[numeric_cols] = df_test[numeric_cols].fillna(train_medians)


    features_to_scale = numeric_cols.copy()
    if "close_price_1h" in features_to_scale:
        features_to_scale.remove("close_price_1h")
    if "close_price_24h" in features_to_scale:
        features_to_scale.remove("close_price_24h")

    std_scaler = StandardScaler()
    X_train_std = std_scaler.fit_transform(df_train[features_to_scale])
    X_test_std = std_scaler.transform(df_test[features_to_scale])

    y_train = df_train[["close_price_1h", "close_price_24h"]]
    y_test = df_test[["close_price_1h", "close_price_24h"]]

    target_scaler_std = StandardScaler()
    y_train_std_scaled = target_scaler_std.fit_transform(y_train)
    y_test_std_scaled = target_scaler_std.transform(y_test)

    df_full_std = df.copy()
    df_full_std[features_to_scale] = std_scaler.transform(df[features_to_scale])

    processed_data = {
        "df_original": df,
        "df_train_std": pd.concat(
            [
                df_train.reset_index(drop=True),
                pd.DataFrame(X_train_std, columns=features_to_scale),
            ],
            axis=1,
        ),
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
    import os

    currency, df_currency = currency_df_tuple
    from .data_aggregator import preprocessing_data

    save_path = os.path.join(os.getcwd(), "data_exports")
    safe_currency = str(currency).strip().replace("/", "_").replace("\\", "_")
    processed_data, features_to_scale = preprocessing_data(df_currency)
    unified_file = os.path.join(save_path, f"unified_data_{safe_currency}.csv")
    df_currency.to_csv(unified_file, index=False)

    processed_file = os.path.join(
        save_path, f"processed_data_{safe_currency}.csv"
    )
    processed_data["df_train_std"].to_csv(processed_file, index=False)

    processed_full_std_file = os.path.join(
        save_path, f"processed_full_data_{safe_currency}.csv"
    )
    processed_data["df_full_std"].to_csv(processed_full_std_file, index=False)
    return f"Saved files for {currency}"


def get_traditional_assets_env():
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

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        df[col] = df[col].replace([np.inf, -np.inf], np.nan)
        df[col] = df[col].ffill().bfill()

    save_path = os.path.join(os.getcwd(), "data_exports")
    os.makedirs(save_path, exist_ok=True)

    traditional_assets = get_traditional_assets_env()
    traditional_asset_tickers = set(traditional_assets.keys())
    traditional_asset_names = set(traditional_assets.values())

    external_assets_env = os.getenv("EXTERNAL_ASSETS", "")
    external_assets = set(
        [x.strip() for x in external_assets_env.split(",") if x.strip()]
    )

    exclude_assets = (
        traditional_asset_tickers
        | traditional_asset_names
        | external_assets
    )

    all_series = list(df["series"].unique())

    # Ограничиваем крипто-пары теми, что заданы в CRYPTOPAIRS (.env),
    # чтобы не тратить время на монеты, которые не участвуют в торговле/обучении.
    from django.conf import settings as django_settings
    allowed_pairs = set(django_settings.CRYPTOPAIRS_UNDERSCORE) | django_settings.SIGNAL_PAIRS_UNDERSCORE

    # Сравниваем в одном формате: в БД series = "BTC/USDT", в CRYPTOPAIRS = "BTC/USDT" → нормализуем к "BTC_USDT"
    def _norm(s):
        return str(s).strip().replace("/", "_")

    currencies = [
        c
        for c in all_series
        if c not in exclude_assets
        and (not allowed_pairs or _norm(c) in allowed_pairs)
    ]

    currency_dfs = [
        (currency, df[df["series"] == currency].copy())
        for currency in currencies
    ]
    with ProcessPoolExecutor(max_workers=4) as executor:
        results = executor.map(process_and_save_currency, currency_dfs)
        for result in results:
            logging.info(result)
    return save_path
