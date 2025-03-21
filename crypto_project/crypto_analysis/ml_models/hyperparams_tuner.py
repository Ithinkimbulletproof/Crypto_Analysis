import os
import json
import joblib
import pandas as pd
import numpy as np
from datetime import datetime
import torch
from skopt import BayesSearchCV
from crypto_analysis.ml_models.stacking import get_model_predictions
import logging

logging.getLogger("lightgbm").setLevel(logging.ERROR)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "models"
)
os.makedirs(MODEL_DIR, exist_ok=True)

DATA_DIR = "data_exports"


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
            processed_train_std_file = os.path.join(
                DATA_DIR, f"processed_train_std_{currency}.csv"
            )
            processed_train_minmax_file = os.path.join(
                DATA_DIR, f"processed_train_minmax_{currency}.csv"
            )
            if (
                os.path.exists(unified_file)
                and os.path.exists(processed_train_std_file)
                and os.path.exists(processed_train_minmax_file)
            ):
                df_unified = pd.read_csv(unified_file, low_memory=False)
                df_unified["date"] = pd.to_datetime(df_unified["date"], unit="s")
                df_train_std = pd.read_csv(processed_train_std_file, low_memory=False)
                df_train_std["date"] = pd.to_datetime(df_train_std["date"], unit="s")
                df_train_minmax = pd.read_csv(
                    processed_train_minmax_file, low_memory=False
                )
                df_train_minmax["date"] = pd.to_datetime(
                    df_train_minmax["date"], unit="s"
                )
                df_unified.sort_values("date", inplace=True)
                df_train_std.sort_values("date", inplace=True)
                df_train_minmax.sort_values("date", inplace=True)
                data_by_currency[currency] = {
                    "unified": df_unified,
                    "processed_train_std": df_train_std,
                    "processed_train_minmax": df_train_minmax,
                }
    return data_by_currency


def select_features(X, y, var_threshold=1e-4, corr_threshold=0.05):
    variances = X.var()
    features_high_variance = variances[variances > var_threshold].index.tolist()
    X = X[features_high_variance]

    corr_1h = X.corrwith(y["close_price_1h"]).abs()
    corr_24h = X.corrwith(y["close_price_24h"]).abs()

    selected_features = set(corr_1h[corr_1h > corr_threshold].index.tolist()) | set(
        corr_24h[corr_24h > corr_threshold].index.tolist()
    )
    selected_features = list(selected_features)
    print("✅ Отобраны признаки:", selected_features)
    return X[selected_features]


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
    if model_name is not None and (
        model_name.startswith("xgboost") or model_name.startswith("lightgbm")
    ):
        y_pred = get_model_predictions(model, model_name, X, raw_data=raw_data)
        if model_name.endswith("_1h"):
            y_pred = y_pred[:, 0]
        elif model_name.endswith("_24h"):
            y_pred = y_pred[:, 1]
        else:
            y_pred = y_pred[:, 0]
    else:
        try:
            y_pred = model.predict(X)
        except AttributeError:
            model.eval()
            if isinstance(X, pd.DataFrame):
                X_tensor = torch.tensor(X.values, dtype=torch.float32).to(device)
            elif isinstance(X, np.ndarray):
                X_tensor = torch.tensor(X, dtype=torch.float32).to(device)
            else:
                X_tensor = X.to(device)
            if X_tensor.ndim == 2:
                X_tensor = X_tensor.unsqueeze(1)
            with torch.no_grad():
                y_pred_tensor = model(X_tensor)
            y_pred = y_pred_tensor.cpu().numpy().squeeze()

    if isinstance(y_true, pd.DataFrame):
        y_true = y_true.values
    elif isinstance(y_true, pd.Series):
        y_true = y_true.values
    else:
        y_true = np.array(y_true)

    if y_true.ndim == 1:
        y_true = y_true.reshape(-1, 1)
    if y_pred.ndim == 1:
        y_pred = y_pred.reshape(-1, 1)

    min_len = min(y_true.shape[0], y_pred.shape[0])
    y_true = y_true[:min_len]
    y_pred = y_pred[:min_len]

    if y_pred.shape[1] == y_true.shape[1]:
        metrics = {}
        target_names = (
            ["1h", "24h"]
            if y_true.shape[1] == 2
            else [str(i) for i in range(y_true.shape[1])]
        )
        for i in range(y_true.shape[1]):
            mask = y_true[:, i] != 0
            mape = (
                np.mean(np.abs((y_true[mask, i] - y_pred[mask, i]) / y_true[mask, i]))
                * 100
            )
            metrics[f"MAPE_{target_names[i]}"] = mape
        return metrics
    elif y_pred.shape[1] == 1:
        mask = y_true[:, 0] != 0
        mape = (
            np.mean(np.abs((y_true[mask, 0] - y_pred[mask, 0]) / y_true[mask, 0])) * 100
        )
        return {"MAPE": mape}
    else:
        raise ValueError(
            f"Shape mismatch between y_true {y_true.shape} and y_pred {y_pred.shape}"
        )


def get_stacking_input(base_models, X, raw_data=None):
    preds = []
    for name, model in base_models.items():
        if name.startswith("xgboost") or name.startswith("lightgbm"):
            pred = get_model_predictions(model, name, X, raw_data=raw_data)
        else:
            pred = get_model_predictions(model, name, X)
        preds.append(pred)
    min_rows = min(pred.shape[0] for pred in preds)
    preds_aligned = [pred[:min_rows] for pred in preds]
    X_stack = np.hstack(preds_aligned)
    return X_stack


param_grid_xgb = {
    "n_estimators": [300, 350, 400, 450, 500, 550, 600, 650, 700, 750, 800, 850],
    "max_depth": [5, 6, 7, 8, 9, 10, 11, 12],
    "learning_rate": [0.001, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1],
    "subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
    "colsample_bytree": [0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 1.0],
    "gamma": [0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.5],
    "min_child_weight": [1, 2, 3, 4, 5, 6],
    "reg_alpha": [0, 0.001, 0.005, 0.01, 0.05, 0.1],
    "reg_lambda": [0.5, 1, 1.25, 1.5, 1.75, 2],
}

param_grid_lgb = {
    "n_estimators": [300, 350, 400, 450, 500, 550, 600, 650, 700, 750, 800, 850],
    "max_depth": [10, 15, 17, 20, 23, 25, 30],
    "learning_rate": [0.001, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1],
    "num_leaves": [100, 150, 170, 190, 210, 230, 250, 300],
    "subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
    "bagging_fraction": [0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 1.0],
    "bagging_freq": [0, 5, 10, 15],
    "feature_fraction": [0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 1.0],
    "min_child_samples": [10, 20, 25, 30, 35, 40, 50],
    "reg_alpha": [0, 0.001, 0.005, 0.01, 0.05, 0.1],
    "reg_lambda": [0, 0.001, 0.005, 0.01, 0.05, 0.1],
}

param_grid_catboost = {
    "iterations": [300, 350, 400, 450, 500, 550, 600, 650, 700, 750, 800, 850],
    "depth": [4, 5, 6, 7, 8, 9, 10, 11, 12],
    "learning_rate": [0.001, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1],
    "l2_leaf_reg": [1, 3, 5, 7, 9, 11],
    "border_count": [32, 50, 64, 100],
    "bagging_temperature": [0, 1, 2, 3, 5],
}


def get_param_grid(model_name: str):
    if model_name == "xgb":
        return param_grid_xgb
    elif model_name == "lgb":
        return param_grid_lgb
    elif model_name == "catboost":
        return param_grid_catboost
    else:
        raise ValueError(f"Неизвестное имя модели: {model_name}")


def get_best_params(
    model, param_grid, X, y, currency, model_desc, cv, n_iter=100, random_state=42
):
    currency = os.path.basename(currency)
    params_dir = os.path.join("hyperparams", currency)
    print("DEBUG: Папка для гиперпараметров будет:", params_dir)
    os.makedirs(params_dir, exist_ok=True)
    params_file = os.path.join(params_dir, f"{model_desc}_best_params.json")

    if os.path.exists(params_file):
        best_params = load_best_params(params_file)
        print(f"✅ Загружены оптимальные параметры для {model_desc} из {params_file}")
    else:
        print(
            f"⏳ Начинается байесовская оптимизация гиперпараметров для {model_desc}..."
        )
        bayes_search = BayesSearchCV(
            model,
            param_grid,
            cv=cv,
            scoring="neg_mean_squared_error",
            n_jobs=1,
            n_iter=n_iter,
            random_state=random_state,
            verbose=2,
        )
        bayes_search.fit(X, y)
        best_params = bayes_search.best_params_
        save_best_params(best_params, params_file)
        print(
            f"✅ Оптимизация {model_desc} завершена, параметры сохранены в {params_file}"
        )
    return best_params
