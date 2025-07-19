import pandas as pd
import numpy as np
import os
import warnings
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

    from crypto_analysis.models import MarketData

    fg_qs = MarketData.objects.filter(cryptocurrency="FEAR_GREED").values(
        "date", "close_price"
    )
    df_fg = pd.DataFrame.from_records(fg_qs)
    if not df_fg.empty:
        df_fg = df_fg.rename(columns={"close_price": "fear_greed_index"})
        df_fg["date"] = pd.to_datetime(df_fg["date"])
        df_fg = df_fg.sort_values("date")
        df_merged = pd.merge_asof(
            df_merged.sort_values("date"),
            df_fg[["date", "fear_greed_index"]].sort_values("date"),
            on="date",
            direction="backward",
        )
        df_merged["fear_greed_index"] = df_merged["fear_greed_index"].interpolate(
            method="nearest"
        )

    indicator_cols = [
        c
        for c in df_merged.columns
        if c not in ["cryptocurrency", "date", "news_hour"]
        and df_merged[c].dtype != "O"
    ]
    for col in indicator_cols:
        df_merged[f"{col}_missing"] = df_merged[col].isna().astype(int)
        median = df_merged[col].median()
        df_merged[col] = df_merged[col].fillna(median)

        df_merged[col] = df_merged[col].replace([np.inf, -np.inf], np.nan)
        df_merged[col] = df_merged[col].fillna(median)

    if "close_price" in df_merged.columns:
        df_merged["close_price"] = df_merged["close_price"].interpolate(method="linear")

    for col in ["close_price"]:
        if col in df_merged.columns:
            df_merged[f"{col}_lag1"] = df_merged.groupby("cryptocurrency")[col].shift(1)
            df_merged[f"{col}_rolling3"] = (
                df_merged.groupby("cryptocurrency")[col]
                .rolling(window=3, min_periods=1)
                .mean()
                .reset_index(level=0, drop=True)
            )

    main_symbol = None
    for sym in ["BTC/USDT", "BTCUSDT", "BTC"]:
        if sym in df_merged["cryptocurrency"].unique():
            main_symbol = sym
            break
    if main_symbol is None:
        main_symbol = df_merged["cryptocurrency"].unique()[0]

    external_assets = set(getattr(settings, "EXTERNAL_ASSETS", []))
    windows = getattr(settings, "MARKET_WINDOWS", [7, 14, 30])

    df_main = df_merged[df_merged["cryptocurrency"] == main_symbol][
        ["date", "close_price"]
    ].copy()
    df_main = df_main.rename(columns={"close_price": f"close_{main_symbol}"})
    df_main = df_main.set_index("date")

    for asset in external_assets:
        if asset not in df_merged["cryptocurrency"].unique():
            continue
        df_ext = df_merged[df_merged["cryptocurrency"] == asset][
            ["date", "close_price"]
        ].copy()
        df_ext = df_ext.rename(columns={"close_price": f"close_{asset}"})
        df_ext = df_ext.set_index("date")
        df_corr = df_main.join(df_ext, how="inner")
        for win in windows:
            win_h = win * 24
            col_name = f"corr_{main_symbol.lower()}_{asset.lower()}_{win}d"
            df_corr[col_name] = (
                df_corr[f"close_{main_symbol}"]
                .rolling(window=win_h, min_periods=12)
                .corr(df_corr[f"close_{asset}"])
            )
            df_merged = pd.merge(
                df_merged,
                df_corr[[col_name]].reset_index(),
                on=["date"],
                how="left",
            )

    return df_merged


def remove_outliers_iqr(data, columns):
    for col in columns:
        Q1 = data[col].quantile(0.25)
        Q3 = data[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        data = data[(data[col] >= lower_bound) & (data[col] <= upper_bound)]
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

    df = df.sort_values("date").reset_index(drop=True)
    df["date_numeric"] = df["date"].apply(get_timestamp)
    df["news_hour_numeric"] = df["news_hour"].apply(get_timestamp)
    df["hour"] = pd.to_datetime(df["date"], unit="s").dt.hour
    df["dayofweek"] = pd.to_datetime(df["date"], unit="s").dt.dayofweek

    price_cols = ["open_price", "high_price", "low_price", "close_price"]
    df = remove_outliers_iqr(df, price_cols)

    volume_cols = ["volume"]
    numeric_cols = price_cols + volume_cols + ["date_numeric", "news_hour_numeric"]

    additional_numeric = df.select_dtypes(include=[np.number]).columns.tolist()
    for col in additional_numeric:
        if col not in numeric_cols and col not in ["close_price_1h", "close_price_24h"]:
            numeric_cols.append(col)

    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())

    df[numeric_cols] = df[numeric_cols].replace([np.inf, -np.inf], np.nan)
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())

    df["close_price_1h"] = df.groupby("cryptocurrency")["close_price"].shift(-1)
    df["close_price_24h"] = df.groupby("cryptocurrency")["close_price"].shift(-24)

    features_to_scale = numeric_cols.copy()
    if "close_price_1h" in features_to_scale:
        features_to_scale.remove("close_price_1h")
    if "close_price_24h" in features_to_scale:
        features_to_scale.remove("close_price_24h")

    df_train_full = df.dropna(subset=["close_price_1h", "close_price_24h"]).reset_index(
        drop=True
    )
    split_idx = int(len(df_train_full) * 0.8)
    df_train = df_train_full.iloc[:split_idx].copy().reset_index(drop=True)
    df_test = df_train_full.iloc[split_idx:].copy().reset_index(drop=True)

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
    processed_train_std_file = os.path.join(
        save_path, f"processed_train_std_{safe_currency}.csv"
    )
    processed_data["df_train_std"].to_csv(processed_train_std_file, index=False)
    processed_full_std_file = os.path.join(
        save_path, f"processed_full_std_{safe_currency}.csv"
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
        df[col] = df[col].fillna(df[col].median())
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
        | {"FEAR_GREED"}
    )
    currencies = [c for c in df["cryptocurrency"].unique() if c not in exclude_assets]
    currency_dfs = [
        (currency, df[df["cryptocurrency"] == currency].copy())
        for currency in currencies
    ]
    with ProcessPoolExecutor(max_workers=4) as executor:
        results = executor.map(process_and_save_currency, currency_dfs)
        for result in results:
            print(result)
    return save_path
