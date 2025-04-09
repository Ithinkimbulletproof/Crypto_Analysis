import numpy as np
import pandas as pd
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


def prepare_features(df, standardize=False):
    df = df.copy()
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df[df["date"].notna()]
        df["hour"] = df["date"].dt.hour
        df["day_of_week"] = df["date"].dt.dayofweek
        df["date_numeric"] = df["date"].apply(lambda x: x.timestamp())
        df.drop(columns=["date"], inplace=True)
        if standardize:
            scaler = StandardScaler()
            df["close_price"] = scaler.fit_transform(df[["close_price"]])
        return df

    news_cols = [
        "cryptocurrency",
        "date_y",
        "entities",
        "news_hour",
        "vader_compound",
        "bert_positive",
        "combined_score",
        "news_available",
    ]
    news_cols += [f"entities_nlp_{i}" for i in range(1, 41)]

    df.drop(columns=news_cols, inplace=True, errors="ignore")

    df.rename(columns=lambda x: x.replace(" ", "_"), inplace=True)
    if "close_price" not in df.columns:
        raise KeyError(
            f"Колонка 'close_price' отсутствует в DataFrame. Доступные колонки: {df.columns.tolist()}"
        )
    df["current_price"] = df["close_price"]
    df["lag_1h"] = df["close_price"].shift(1)
    df["lag_24h"] = df["close_price"].shift(24)
    if standardize:
        from sklearn import preprocessing

        numerical_cols = [
            col
            for col in df.columns
            if df[col].dtype in ["float", "int"]
            and col
            not in [
                "hour",
                "day_of_week",
                "date_numeric",
                "news_hour_numeric",
                "num_entities",
            ]
            + [f"entities_nlp_{i}" for i in range(1, 41)]
        ]
        scaler = preprocessing.StandardScaler()
        df[numerical_cols] = scaler.fit_transform(df[numerical_cols])
    return df


def train_model_on_fold(X, y, model_type, params, fold=None):
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    if model_type.lower() == "xgb":
        params_gpu = params.copy()
        params_gpu.update(
            {
                "tree_method": "hist",
                "device": "cuda",
                "objective": "reg:squarederror",
                "eval_metric": "rmse",
            }
        )

        params_gpu.pop("n_estimators", None)

        dtrain = xgb.DMatrix(X_train, label=y_train)
        dval = xgb.DMatrix(X_val, label=y_val)

        model = xgb.train(
            params=params_gpu,
            dtrain=dtrain,
            num_boost_round=1000,
            evals=[(dval, "validation")],
            early_stopping_rounds=10,
            verbose_eval=False,
        )
        model.dval = dval
        return model

    elif model_type.lower() == "lgb":
        train_data = lgb.Dataset(X_train, label=y_train)
        val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
        params["verbose"] = -1
        model = lgb.train(
            params,
            train_data,
            num_boost_round=1000,
            valid_sets=[val_data],
            callbacks=[lgb.early_stopping(stopping_rounds=10)],
        )
        return model

    elif model_type.lower() == "catboost":
        model = CatBoostRegressor(**params, task_type="GPU", devices="0", verbose=False)
        model.fit(
            X_train,
            y_train,
            eval_set=(X_val, y_val),
            early_stopping_rounds=10,
        )
        return model

    else:
        raise ValueError("model_type должен быть 'xgb', 'lgb' или 'catboost'")


def train_base_models(df, params_xgb, params_lgb, params_cat, target):
    df_prepared = prepare_features(df, standardize=False)

    if target == "price_1h":
        df_prepared["price_1h"] = df_prepared["close_price"].shift(-1)
    elif target == "price_24h":
        df_prepared["price_24h"] = df_prepared["close_price"].shift(-24)
    else:
        raise ValueError("target должен быть 'price_1h' или 'price_24h'")

    df_prepared = df_prepared.dropna()

    X = df_prepared.drop(
        columns=["close_price", "price_1h", "price_24h"], errors="ignore"
    )
    y = df_prepared[target]

    print("Обучение XGBoost...")
    model_xgb = train_model_on_fold(X, y, model_type="xgb", params=params_xgb)
    print("Обучение LightGBM...")
    model_lgb = train_model_on_fold(X, y, model_type="lgb", params=params_lgb)
    print("Обучение CatBoost...")
    model_cat = train_model_on_fold(X, y, model_type="catboost", params=params_cat)

    return {
        "xgb": model_xgb,
        "lgb": model_lgb,
        "catboost": model_cat,
    }


def predict_base_models(models, X):
    X_prepared = prepare_features(X, standardize=False)

    dmatrix = xgb.DMatrix(X_prepared, feature_names=X_prepared.columns.tolist())
    pred_xgb = models["xgb"].predict(dmatrix)

    pred_lgb = models["lgb"].predict(X_prepared)
    pred_cat = models["catboost"].predict(X_prepared)

    return {
        "xgb": pred_xgb,
        "lgb": pred_lgb,
        "catboost": pred_cat,
    }
