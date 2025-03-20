import xgboost as xgb
import lightgbm as lgb
import pandas as pd
import cupy as cp
import numpy as np
from catboost import CatBoostRegressor
from sklearn.metrics import mean_squared_error
from sklearn.linear_model import LinearRegression
from crypto_analysis.ml_models.common_ml_utils import to_cupy_array


def prepare_features(df):
    df = df.copy()
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        five_years_ago = pd.Timestamp.now() - pd.DateOffset(years=5)
        df = df[df["date"] >= five_years_ago]
        df["hour"] = df["date"].dt.hour
        df["day_of_week"] = df["date"].dt.dayofweek
        df["date_numeric"] = df["date"].apply(lambda x: x.timestamp())
        df.drop(columns=["date"], inplace=True)
    cols_to_drop = ["cryptocurrency", "date_y", "entities"]
    df.drop(columns=cols_to_drop, inplace=True, errors="ignore")
    df.rename(columns=lambda x: x.replace(" ", "_"), inplace=True)
    if "close_price" not in df.columns:
        raise KeyError(
            f"Колонка 'close_price' отсутствует в DataFrame. Доступные колонки: {df.columns.tolist()}"
        )
    df["current_price"] = df["close_price"]
    df["lag_1h"] = df["close_price"].shift(4)
    df["lag_24h"] = df["close_price"].shift(96)
    df = df.dropna()
    return df


def train_model(X, y, model_type, params):
    if not params:
        raise ValueError("Параметры модели должны быть переданы извне.")
    split_index = int(len(X) * 0.8)
    X_train, X_val = X.iloc[:split_index], X.iloc[split_index:]
    y_train, y_val = y.iloc[:split_index], y.iloc[split_index:]

    if model_type.lower() == "xgb":
        params.update({"tree_method": "hist", "device": "cuda"})
        model = xgb.XGBRegressor(**params)
        model.fit(X_train, y_train)
        X_val_gpu = cp.asarray(X_val.values)
        y_pred = model.predict(X_val_gpu.get())
    elif model_type.lower() == "lgb":
        params.update({"device": "gpu", "verbose": -1})
        X_train_cp = to_cupy_array(X_train)
        X_val_cp = to_cupy_array(X_val)
        y_train_cp = to_cupy_array(y_train)
        y_val_cp = to_cupy_array(y_val)
        train_data = lgb.Dataset(X_train_cp.get(), label=y_train_cp.get())
        val_data = lgb.Dataset(
            X_val_cp.get(), label=y_val_cp.get(), reference=train_data
        )
        model = lgb.train(params, train_data, valid_sets=[val_data])
        y_pred = model.predict(X_val_cp.get())
    elif model_type.lower() == "catboost":
        params.update({"task_type": "GPU"})
        model = CatBoostRegressor(**params)
        model.fit(X_train, y_train, verbose=False)
        y_pred = model.predict(X_val)
    else:
        raise ValueError("model_type должен быть 'xgb', 'lgb' или 'catboost'")

    mse = mean_squared_error(
        y_val.get() if isinstance(y_val, cp.ndarray) else y_val, y_pred
    )
    print(f"{model_type.upper()} validation MSE: {mse:.4f}")
    return model


def train_internal_stacking(df, params_xgb, params_lgb, params_cat, target):
    df_prepared = prepare_features(df)
    df_prepared["price_1h"] = df_prepared["lag_1h"]
    df_prepared["price_24h"] = df_prepared["lag_24h"]
    X = df_prepared.drop(
        columns=["close_price", "price_1h", "price_24h"], errors="ignore"
    )
    y = df_prepared[target]

    split_index = int(len(X) * 0.8)
    X_train, X_val = X.iloc[:split_index], X.iloc[split_index:]
    y_train, y_val = y.iloc[:split_index], y.iloc[split_index:]

    print("Обучение XGBoost для внутреннего стэкинга:")
    model_xgb = train_model(X_train, y_train, model_type="xgb", params=params_xgb)
    print("Обучение LightGBM для внутреннего стэкинга:")
    model_lgb = train_model(X_train, y_train, model_type="lgb", params=params_lgb)
    print("Обучение CatBoost для внутреннего стэкинга:")
    model_cat = train_model(X_train, y_train, model_type="catboost", params=params_cat)

    pred_xgb = model_xgb.predict(X_val.values)
    pred_lgb = model_lgb.predict(X_val.values)
    pred_cat = model_cat.predict(X_val.values)

    stacking_features = np.column_stack((pred_xgb, pred_lgb, pred_cat))

    meta_model = LinearRegression()
    meta_model.fit(stacking_features, y_val)
    meta_pred = meta_model.predict(stacking_features)
    mse_meta = mean_squared_error(y_val, meta_pred)
    print(f"Внутренний стэкинг: meta-model validation MSE: {mse_meta:.4f}")

    return {
        "base_models": {"xgb": model_xgb, "lgb": model_lgb, "catboost": model_cat},
        "meta_model": meta_model,
    }


def predict_internal_stacking(internal_stack, X):
    pred_xgb = internal_stack["base_models"]["xgb"].predict(X.values)
    pred_lgb = internal_stack["base_models"]["lgb"].predict(X.values)
    pred_cat = internal_stack["base_models"]["catboost"].predict(X.values)
    stacking_features = np.column_stack((pred_xgb, pred_lgb, pred_cat))
    return internal_stack["meta_model"].predict(stacking_features)
