import xgboost as xgb
import lightgbm as lgb
import pandas as pd
import numpy as np
from catboost import CatBoostRegressor
from sklearn.metrics import mean_squared_error
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import TimeSeriesSplit


def prepare_features(df, standardize=True):
    df = df.copy()
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df["hour"] = df["date"].dt.hour
        df["day_of_week"] = df["date"].dt.dayofweek
        df["date_numeric"] = df["date"].apply(lambda x: x.timestamp())
        df.drop(columns=["date"], inplace=True)
    cols_to_drop = ["cryptocurrency", "date_y", "entities"] + [
        f"entities_nlp_{i}" for i in range(1, 41)
    ]
    df.drop(columns=cols_to_drop, inplace=True, errors="ignore")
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


def train_model_on_fold(X_train, y_train, model_type, params):
    if model_type.lower() == "xgb":
        params_copy = params.copy()
        params_copy.update({"tree_method": "hist", "device": "cuda:0"})
        model = xgb.XGBRegressor(**params_copy)
        model.fit(X_train, y_train)
        return model
    elif model_type.lower() == "lgb":
        params_copy = params.copy()
        params_copy.update({"device": "gpu", "verbose": -1})
        model = lgb.LGBMRegressor(**params_copy)
        model.fit(X_train, y_train)
        return model
    elif model_type.lower() == "catboost":
        params_copy = params.copy()
        params_copy.update({"task_type": "GPU", "devices": "0", "verbose": False})
        model = CatBoostRegressor(**params_copy)
        model.fit(X_train, y_train, verbose=False)
        return model
    else:
        raise ValueError("model_type должен быть 'xgb', 'lgb' или 'catboost'")


def train_internal_stacking(df, params_xgb, params_lgb, params_cat, target):
    df_prepared = prepare_features(df)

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

    n_samples = len(X)
    oof_preds_xgb = np.zeros(n_samples)
    oof_preds_lgb = np.zeros(n_samples)
    oof_preds_cat = np.zeros(n_samples)

    n_splits = 5
    tscv = TimeSeriesSplit(n_splits=n_splits)

    for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        print(f"Fold {fold + 1}/{n_splits} - Обучение XGBoost:")
        model_xgb = train_model_on_fold(
            X_train, y_train, model_type="xgb", params=params_xgb
        )
        oof_preds_xgb[val_idx] = model_xgb.predict(X_val.values)

        print(f"Fold {fold + 1}/{n_splits} - Обучение LightGBM:")
        model_lgb = train_model_on_fold(
            X_train, y_train, model_type="lgb", params=params_lgb
        )
        oof_preds_lgb[val_idx] = model_lgb.predict(X_val.values)

        print(f"Fold {fold + 1}/{n_splits} - Обучение CatBoost:")
        model_cat = train_model_on_fold(
            X_train, y_train, model_type="catboost", params=params_cat
        )
        oof_preds_cat[val_idx] = model_cat.predict(X_val.values)

    stacking_features = np.column_stack((oof_preds_xgb, oof_preds_lgb, oof_preds_cat))
    meta_model = LinearRegression()
    meta_model.fit(stacking_features, y)
    meta_pred = meta_model.predict(stacking_features)
    mse_meta = mean_squared_error(y, meta_pred)
    print(f"Внутренний стэкинг: meta-model OOF MSE: {mse_meta:.4f}")

    final_model_xgb = train_model_on_fold(X, y, model_type="xgb", params=params_xgb)
    final_model_lgb = train_model_on_fold(X, y, model_type="lgb", params=params_lgb)
    final_model_cat = train_model_on_fold(
        X, y, model_type="catboost", params=params_cat
    )

    return {
        "base_models": {
            "xgb": final_model_xgb,
            "lgb": final_model_lgb,
            "catboost": final_model_cat,
        },
        "meta_model": meta_model,
    }


def predict_internal_stacking(internal_stack, X):
    pred_xgb = internal_stack["base_models"]["xgb"].predict(X.values)
    pred_lgb = internal_stack["base_models"]["lgb"].predict(X.values)
    pred_cat = internal_stack["base_models"]["catboost"].predict(X.values)
    stacking_features = np.column_stack((pred_xgb, pred_lgb, pred_cat))
    return internal_stack["meta_model"].predict(stacking_features)
