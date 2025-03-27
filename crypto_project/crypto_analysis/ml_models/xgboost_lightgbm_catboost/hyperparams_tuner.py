import gc
import os
import json
import torch
import optuna
import joblib
import logging
import numpy as np
import pandas as pd
import xgboost as xgb
from datetime import datetime
from sklearn.model_selection import TimeSeriesSplit
from crypto_analysis.ml_models.xgboost_lightgbm_catboost.custom_callback import (
    EarlyStopCallback,
)

logging.getLogger("lightgbm").setLevel(logging.ERROR)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "models"
)
os.makedirs(MODEL_DIR, exist_ok=True)
DATA_DIR = "data_exports"

feature_cache = {}


def save_best_params(params, filename):
    with open(filename, "w") as f:
        json.dump(params, f, indent=4)


def load_best_params(filename):
    with open(filename, "r") as f:
        return json.load(f)


def load_and_preprocess_data_by_currency():
    data_by_currency = {}
    for filename in os.listdir(DATA_DIR):
        if filename.startswith("unified_data_") and filename.endswith(".csv"):
            currency = filename[len("unified_data_") : -len(".csv")]
            unified_file = os.path.join(DATA_DIR, f"unified_data_{currency}.csv")
            if os.path.exists(unified_file):
                df_unified = pd.read_csv(unified_file, low_memory=False)
                df_unified["date"] = pd.to_datetime(df_unified["date"], unit="s")
                df_unified.sort_values("date", inplace=True)
                data_by_currency[currency] = {
                    "unified": df_unified,
                }
    return data_by_currency


def select_features_per_target(
    X, y, target_column, var_threshold=1e-4, corr_threshold=0.05
):
    cache_key = hash((X.shape, y.shape, target_column, var_threshold, corr_threshold))
    if cache_key in feature_cache:
        return feature_cache[cache_key]

    variances = X.var()
    features_high_var = variances[variances > var_threshold].index.tolist()
    X_filtered = X[features_high_var]
    corr = X_filtered.corrwith(y[target_column]).abs()
    selected_features = [
        feature for feature in X_filtered.columns if corr[feature] > corr_threshold
    ]

    feature_cache[cache_key] = selected_features
    print(f"✅ Отобраны признаки для {target_column}: {selected_features}")
    return selected_features


def save_model_with_metadata(model, name, currency, data, metrics=None):
    model_path = os.path.join(MODEL_DIR, f"{name}_{currency}.pkl")
    joblib.dump(model, model_path)

    df_unified = data["unified"]
    last_date = df_unified["date"].max()

    if pd.notnull(last_date):
        if isinstance(last_date, pd.Timestamp):
            last_date = last_date.strftime("%Y-%m-%d %H:%M:%S")
    else:
        last_date = "unknown"

    metadata = {
        "model_name": f"{name}_{currency}",
        "currency": currency,
        "last_processed_date": last_date,
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    if metrics is not None:
        metadata["relative_metrics"] = metrics

    meta_path = os.path.join(MODEL_DIR, f"{name}_{currency}_meta.json")
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=4)

    print(
        f"✅ Модель {name}_{currency} сохранена по пути: {model_path} с метаданными: {meta_path}"
    )


def compute_relative_metrics(model, X, y_true, model_name=None, raw_data=None):
    if hasattr(model, "predict"):
        y_pred = model.predict(X)
    else:
        model.eval()
        X_tensor = torch.tensor(
            X.values if isinstance(X, pd.DataFrame) else X, dtype=torch.float32
        ).to(device)
        with torch.no_grad():
            y_pred = model(X_tensor).cpu().numpy().squeeze()

    y_true = np.array(y_true).reshape(-1, 1)
    y_pred = np.array(y_pred).reshape(-1, 1)

    min_len = min(y_true.shape[0], y_pred.shape[0])
    y_true, y_pred = y_true[:min_len], y_pred[:min_len]

    metrics = {}
    for i in range(y_true.shape[1]):
        mask = y_true[:, i] != 0
        if mask.sum() == 0:
            continue
        mape = (
            np.mean(np.abs((y_true[mask, i] - y_pred[mask, i]) / y_true[mask, i])) * 100
        )
        metrics[f"MAPE_{i}h"] = mape

    return metrics


param_grids = {
    "xgb": {
        "n_estimators": (300, 600),
        "max_depth": (3, 10),
        "learning_rate": (0.005, 0.05),
        "subsample": (0.6, 0.95),
        "colsample_bytree": (0.6, 0.95),
        "gamma": [0, 0.1, 0.2],
        "min_child_weight": (1, 10),
        "reg_alpha": (0, 1.0),
        "reg_lambda": (0.5, 3.0),
    },
    "lgb": {
        "n_estimators": (300, 600),
        "learning_rate": (0.005, 0.05),
        "num_leaves": (50, 300),
        "subsample": (0.6, 0.95),
        "bagging_fraction": (0.6, 0.95),
        "bagging_freq": [5, 10],
        "feature_fraction": (0.6, 0.95),
        "min_child_samples": (10, 50),
        "reg_alpha": (0, 1.0),
        "reg_lambda": (0.5, 3.0),
    },
    "catboost": {
        "iterations": (300, 600),
        "depth": (4, 10),
        "learning_rate": (0.005, 0.05),
        "l2_leaf_reg": (1, 10),
        "border_count": [32, 64, 100],
        "bagging_temperature": (0.5, 2.0),
    },
}


def get_param_grid(model_type):
    return param_grids[model_type]


def get_best_params(
    model_class,
    param_grid,
    X,
    y,
    currency,
    model_desc,
    cv=3,
    n_iter=100,
    random_state=42,
    patience=10,
    improvement_threshold=0.1,
):
    from crypto_analysis.ml_models.xgboost_lightgbm_catboost.xgb_lgbm_catboost import (
        train_model_on_fold,
    )

    currency = os.path.basename(currency)
    params_dir = os.path.join("hyperparams", currency)
    os.makedirs(params_dir, exist_ok=True)
    params_file = os.path.join(params_dir, f"{model_desc}_best_params.json")

    if os.path.exists(params_file):
        return load_best_params(params_file)

    print(f"⏳ Оптимизация с Optuna для {model_desc}...")

    def objective(trial):
        params = {}
        for param, values in param_grid.items():
            if isinstance(values, list):
                params[param] = trial.suggest_categorical(param, values)
            elif isinstance(values, tuple):
                if isinstance(values[0], int):
                    params[param] = trial.suggest_int(param, values[0], values[1])
                else:
                    params[param] = trial.suggest_float(param, values[0], values[1])

        if "xgb" in model_desc:
            params.update(
                {
                    "tree_method": "gpu_hist",
                    "objective": "reg:squarederror",
                    "eval_metric": "rmse",
                }
            )
        elif "lgb" in model_desc:
            params.update({"device": "gpu", "objective": "regression"})
        elif "catboost" in model_desc:
            params.update({"task_type": "GPU", "devices": "0", "verbose": False})

        tscv = TimeSeriesSplit(n_splits=cv)
        mape_scores = []

        for train_idx, val_idx in tscv.split(X):
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

            model = train_model_on_fold(
                X_train, y_train, model_type=model_desc.split("_")[0], params=params
            )
            y_pred = model.predict(xgb.DMatrix(X_val))

            mask = y_val != 0
            if mask.sum() == 0:
                continue
            mape = np.mean(np.abs((y_val[mask] - y_pred[mask]) / y_val[mask])) * 100
            mape_scores.append(mape)

            del model
            gc.collect()

        return np.mean(mape_scores) if mape_scores else float("inf")

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=random_state),
    )
    early_stop = EarlyStopCallback(
        patience=patience, improvement_threshold=improvement_threshold
    )
    study.optimize(objective, n_trials=n_iter, callbacks=[early_stop])

    best_params = study.best_params
    save_best_params(best_params, params_file)
    print(f"✅ Лучшие параметры для {model_desc}: {best_params}")
    return best_params
