import pandas as pd
import numpy as np
import json
import os
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import PCA
from crypto_analysis.models import MarketData, IndicatorData, SentimentData, KeyEntity
import logging


def get_market_data_df(as_of_date=None):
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
        df["date"] = (
            pd.to_datetime(df["date"])
            .dt.tz_localize(None)
            .apply(lambda x: x.timestamp())
        )
        df["news_hour"] = (
            pd.to_datetime(df["date"], unit="s")
            .dt.floor("h")
            .apply(lambda x: x.timestamp())
        )
    return df


def get_indicators_df(as_of_date=None):
    qs = IndicatorData.objects.all().values(
        "cryptocurrency", "date", "indicator_name", "value"
    )
    if as_of_date:
        qs = qs.filter(date__lte=pd.to_datetime(as_of_date, unit="s"))
    df = pd.DataFrame.from_records(qs)
    if not df.empty:
        df["date"] = (
            pd.to_datetime(df["date"])
            .dt.tz_localize(None)
            .apply(lambda x: x.timestamp())
        )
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


def get_news_sentiment_df(as_of_date=None):
    qs = SentimentData.objects.all().values(
        "article__published_at",
        "vader_compound",
        "bert_positive",
        "combined_score",
        "article__title",
    )
    if as_of_date:
        qs = qs.filter(article__published_at__lte=pd.to_datetime(as_of_date, unit="s"))
    df = pd.DataFrame.from_records(qs)
    if not df.empty:
        df.rename(columns={"article__published_at": "date"}, inplace=True)
        df["news_hour"] = (
            pd.to_datetime(df["date"])
            .dt.tz_localize(None)
            .dt.floor("h")
            .apply(lambda x: x.timestamp())
        )
        df = (
            df.groupby("news_hour")[
                ["vader_compound", "bert_positive", "combined_score"]
            ]
            .mean()
            .reset_index()
        )
    return df


def get_key_entities_df(as_of_date=None):
    qs = KeyEntity.objects.all().values("article__published_at", "entity_type", "text")
    if as_of_date:
        qs = qs.filter(article__published_at__lte=pd.to_datetime(as_of_date, unit="s"))
    df = pd.DataFrame.from_records(qs)
    if not df.empty:
        df.rename(columns={"article__published_at": "date"}, inplace=True)
        df["news_hour"] = (
            pd.to_datetime(df["date"])
            .dt.tz_localize(None)
            .dt.floor("h")
            .apply(lambda x: x.timestamp())
        )
        df_entities = (
            df.groupby("news_hour")
            .agg({"entity_type": lambda x: list(x), "text": lambda x: list(x)})
            .reset_index()
        )
        df_entities["entities"] = df_entities.apply(
            lambda row: json.dumps(
                {
                    row["entity_type"][i]: row["text"][i]
                    for i in range(len(row["entity_type"]))
                },
                ensure_ascii=False,
            ),
            axis=1,
        )
        df_entities = df_entities.drop(columns=["entity_type", "text"])
        return df_entities
    return pd.DataFrame()


def build_unified_dataframe(as_of_date=None):
    df_market = get_market_data_df(as_of_date)
    df_indicators = get_indicators_df(as_of_date)
    df_news = get_news_sentiment_df(as_of_date)
    df_entities = get_key_entities_df(as_of_date)

    if df_market.empty:
        return pd.DataFrame()

    df_merged = pd.merge(
        df_market,
        df_indicators,
        on=["cryptocurrency", "date", "news_hour"],
        how="left",
        suffixes=("", "_ind"),
    )

    if not df_news.empty:
        df_merged = pd.merge(
            df_merged, df_news, on="news_hour", how="left", suffixes=("", "_news")
        )
        df_merged["news_available"] = (~df_merged["vader_compound"].isna()).astype(int)

    if not df_entities.empty:
        df_merged = pd.merge(df_merged, df_entities, on="news_hour", how="left")

    for col in ["date", "news_hour"]:
        if col in df_merged.columns:
            df_merged[col] = pd.to_datetime(df_merged[col], unit="s", utc=True)

    sentiment_cols = ["vader_compound", "bert_positive", "combined_score"]
    for col in sentiment_cols:
        df_merged[f"{col}_missing"] = df_merged[col].isna().astype(int)
        df_merged[col] = df_merged[col].fillna(0)
    indicator_cols = [
        c
        for c in df_merged.columns
        if c not in ["cryptocurrency", "date", "news_hour"] + sentiment_cols
        and df_merged[c].dtype != "O"
    ]
    for col in indicator_cols:
        df_merged[f"{col}_missing"] = df_merged[col].isna().astype(int)
        median = df_merged[col].median()
        df_merged[col] = df_merged[col].fillna(median)

    if "close_price" in df_merged.columns:
        df_merged["close_price"] = df_merged["close_price"].interpolate(method="time")

    for col in ["close_price", "vader_compound", "bert_positive", "combined_score"]:
        if col in df_merged.columns:
            df_merged[f"{col}_lag1"] = df_merged.groupby("cryptocurrency")[col].shift(1)
            df_merged[f"{col}_rolling3"] = (
                df_merged.groupby("cryptocurrency")[col]
                .rolling(window=3, min_periods=1)
                .mean()
                .reset_index(level=0, drop=True)
            )

    expected_features = [
        "cryptocurrency",
        "date",
        "news_hour",
        "vader_compound",
        "bert_positive",
        "combined_score",
        "news_available",
    ]
    missing = [f for f in expected_features if f not in df_merged.columns]
    if missing:
        logging.warning(
            f"Внимание: отсутствуют признаки {missing} в итоговом датафрейме. Добавляю их с нулями."
        )
        for col in missing:
            df_merged[col] = 0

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


def process_entities_nlp(entities_series):
    def json_to_text(json_str):
        try:
            data = json.loads(json_str)
            return " ".join([f"{k}_{v}" for k, v in data.items()])
        except Exception:
            return ""

    texts = entities_series.dropna().apply(json_to_text)
    if texts.empty:
        return pd.DataFrame()
    vectorizer = TfidfVectorizer(max_features=50)
    tfidf_matrix = vectorizer.fit_transform(texts)

    pca = PCA()
    reduced = pca.fit_transform(tfidf_matrix.toarray())
    cumulative_variance = np.cumsum(pca.explained_variance_ratio_)
    n_components = np.argmax(cumulative_variance >= 0.95) + 1
    if n_components == 0:
        n_components = 1
    pca = PCA(n_components=n_components)
    reduced = pca.fit_transform(tfidf_matrix.toarray())

    columns = [f"entities_nlp_{i + 1}" for i in range(n_components)]
    df_features = pd.DataFrame(reduced, index=texts.index, columns=columns)
    return df_features


def create_target(df, hours):
    target_col = f"close_price_{hours}h"
    df[target_col] = np.nan
    dates = df["date"].values
    close_prices = df["close_price"].values
    n = len(dates)
    target_prices = np.full(n, np.nan)
    for i in range(n):
        target_time = dates[i] + hours * 3600
        mask = df["date"] >= target_time
        if mask.any():
            j = mask.idxmin()
            target_prices[i] = close_prices[j]
    df[target_col] = target_prices
    return df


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

    if "entities" in df.columns:
        df["num_entities"] = df["entities"].apply(
            lambda x: len(json.loads(x)) if pd.notnull(x) else 0
        )
        nlp_features = process_entities_nlp(df["entities"])
        if not nlp_features.empty:
            df = pd.concat([df, nlp_features], axis=1)
        df = df.drop(columns=["entities"])

    price_cols = ["open_price", "high_price", "low_price", "close_price"]
    df = remove_outliers_iqr(df, price_cols)

    volume_cols = ["volume"]
    sentiment_cols = ["vader_compound", "bert_positive", "combined_score"]
    additional_numeric_cols = []
    if "num_entities" in df.columns:
        additional_numeric_cols.append("num_entities")
    if "entities_nlp_1" in df.columns:
        nlp_cols = [col for col in df.columns if col.startswith("entities_nlp_")]
        additional_numeric_cols.extend(nlp_cols)

    numeric_cols = (
        price_cols
        + volume_cols
        + sentiment_cols
        + ["date_numeric", "news_hour_numeric"]
        + additional_numeric_cols
    )

    additional_numeric = df.select_dtypes(include=[np.number]).columns.tolist()
    for col in additional_numeric:
        if col not in numeric_cols and col not in ["close_price_1h", "close_price_24h"]:
            numeric_cols.append(col)

    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())

    df = create_target(df, 1)
    df = create_target(df, 24)

    features_to_scale = numeric_cols.copy()
    if "close_price_1h" in features_to_scale:
        features_to_scale.remove("close_price_1h")
    if "close_price_24h" in features_to_scale:
        features_to_scale.remove("close_price_24h")

    std_scaler = StandardScaler()
    df_full_std = df.copy()
    df_full_std[features_to_scale] = std_scaler.fit_transform(df[features_to_scale])

    df_train_full = df.dropna(subset=["close_price_1h", "close_price_24h"]).reset_index(
        drop=True
    )

    split_idx = int(len(df_train_full) * 0.8)
    df_train = df_train_full.iloc[:split_idx].copy().reset_index(drop=True)
    df_test = df_train_full.iloc[split_idx:].copy().reset_index(drop=True)

    X_train_std = std_scaler.transform(df_train[features_to_scale])
    X_test_std = std_scaler.transform(df_test[features_to_scale])

    y_train = df_train[["close_price_1h", "close_price_24h"]]
    y_test = df_test[["close_price_1h", "close_price_24h"]]

    target_scaler_std = StandardScaler()
    y_train_std_scaled = target_scaler_std.fit_transform(y_train)
    y_test_std_scaled = target_scaler_std.transform(y_test)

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


def save_csv_files_by_currency(as_of_date=None):
    df = build_unified_dataframe(as_of_date)
    if df.empty:
        raise ValueError("Объединённый DataFrame пуст!")

    save_path = os.path.join(os.getcwd(), "data_exports")
    os.makedirs(save_path, exist_ok=True)

    currencies = df["cryptocurrency"].unique()
    for currency in currencies:
        safe_currency = str(currency).strip().replace("/", "_").replace("\\", "_")
        df_currency = df[df["cryptocurrency"] == currency].copy()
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

    return save_path
