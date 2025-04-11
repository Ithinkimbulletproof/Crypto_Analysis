import os
import json
import numpy as np
import pandas as pd
import torch
import joblib
from xgboost import DMatrix
from prophet import Prophet
from crypto_analysis.ml_models.gru import GRUModel
from crypto_analysis.ml_models.n_beats import NBEATSModel

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_DIR = "models"
DATA_DIR = "data_exports"


def load_latest_data(currency, standardized=False):
    """Загружает последние данные: стандартизированные или нестандартизированные."""
    if standardized:
        data_path = os.path.join(DATA_DIR, f"processed_train_std_{currency}.csv")
    else:
        data_path = os.path.join(DATA_DIR, f"unified_data_{currency}.csv")
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Файл {data_path} не найден")
    return pd.read_csv(data_path)


def load_model(name, currency):
    """Загружает модель из файла."""
    model_path = os.path.join(MODEL_DIR, f"{name}_{currency}.pkl")
    meta_path = os.path.join(MODEL_DIR, f"{name}_{currency}_meta.json")

    with open(meta_path, "r") as f:
        metadata = json.load(f)
    model_type = metadata.get("model_type", None)

    if model_type == "pytorch":
        params_file = os.path.join("hyperparams", currency, f"{name}_best_params.json")
        with open(params_file, "r") as f:
            best_params = json.load(f)
        if "gru" in name:
            model = GRUModel(
                input_size=1,
                hidden_size=best_params["hidden_size"],
                num_layers=best_params["num_layers"],
                dropout=best_params["dropout"],
            )
        elif "nbeats" in name:
            lookback = 24
            model = NBEATSModel(
                input_size=lookback,
                hidden_size=best_params["hidden_size"],
                theta_size=1,
                num_blocks=best_params["num_blocks"],
            )
        model.load_state_dict(torch.load(model_path))
        model.to(device)
        model.eval()
    elif model_type == "prophet":
        model = joblib.load(model_path)
    else:
        model = joblib.load(model_path)
    return model


def load_all_models(currency):
    """Загружает все модели для заданной валюты."""
    horizons = ["1h", "24h"]
    models = {}
    for horizon in horizons:
        base_model_names = [
            f"xgb_{horizon}",
            f"lgb_{horizon}",
            f"catboost_{horizon}",
            f"gru_{horizon}",
            f"nbeats_{horizon}",
            f"prophet_{horizon}",
        ]
        stacking_name = f"stacking_{horizon}"

        base_models = {name: load_model(name, currency) for name in base_model_names}
        stacking_model = load_model(stacking_name, currency)

        models[horizon] = {"base_models": base_models, "stacking_model": stacking_model}
    return models


def prepare_gru_prediction_data(df, lookback=24):
    """Подготавливает данные для GRU из уже стандартизированных данных."""
    features = df["close_price"].values  # Предполагается, что данные уже стандартизированы
    X = [features[i - lookback : i] for i in range(lookback, len(df))]
    return np.array(X).reshape(-1, lookback, 1)


def prepare_nbeats_prediction_data(df, lookback=24):
    """Подготавливает данные для N-BEATS из уже стандартизированных данных."""
    features = df["close_price"].values  # Предполагается, что данные уже стандартизированы
    X = [features[i - lookback : i].flatten() for i in range(lookback, len(df))]
    return np.array(X)


def predict_tree_model(model, X):
    """Делает предсказания для древовидных моделей."""
    if "xgb" in str(type(model)).lower():
        dmatrix = DMatrix(X[model.feature_columns], feature_names=model.feature_columns)
        return model.predict(dmatrix)
    return model.predict(X[model.feature_columns])


def predict_gru(model, X):
    """Делает предсказания для GRU."""
    X_tensor = torch.tensor(X, dtype=torch.float32).to(device)
    with torch.no_grad():
        pred = model(X_tensor).cpu().numpy()
    return pred


def predict_nbeats(model, X):
    """Делает предсказания для N-BEATS."""
    X_tensor = torch.tensor(X, dtype=torch.float32).to(device)
    with torch.no_grad():
        pred = model(X_tensor).cpu().numpy()
    return pred


def predict_prophet(model, df, horizon):
    """Делает предсказания для Prophet."""
    additional_regressors = [
        "vader_compound",
        "bert_positive",
        "combined_score",
        "news_available",
    ]
    future_dates = df["date"] + pd.Timedelta(hours=1 if horizon == "1h" else 24)
    future_df = pd.DataFrame({"ds": future_dates})
    for regressor in additional_regressors:
        if regressor in df.columns:
            future_df[regressor] = df[regressor].values
    forecast = model.predict(future_df)
    return forecast["yhat"].values


def make_predictions(currency, lookback=24):
    """Делает предсказания для всех моделей."""
    # Загружаем нестандартизированные данные для деревьев и Prophet
    new_data = load_latest_data(currency, standardized=False)

    # Загружаем стандартизированные данные для GRU и N-BEATS
    new_data_std = load_latest_data(currency, standardized=True)

    # Проверяем синхронизацию данных
    if len(new_data) != len(new_data_std):
        raise ValueError("Длина стандартизированных и нестандартизированных данных не совпадает")

    models = load_all_models(currency)
    N = len(new_data)
    start_index = lookback
    end_index = N

    results = {}
    for horizon in ["1h", "24h"]:
        base_models = models[horizon]["base_models"]
        stacking_model = models[horizon]["stacking_model"]

        # Подготовка данных для деревьев
        X_tree = {
            f"{name}_{horizon}": new_data[base_models[f"{name}_{horizon}"].feature_columns].iloc[start_index:]
            for name in ["xgb", "lgb", "catboost"]
        }

        # Подготовка данных для GRU и N-BEATS из стандартизированных данных
        X_gru = prepare_gru_prediction_data(new_data_std.iloc[:end_index], lookback)
        X_nbeats = prepare_nbeats_prediction_data(new_data_std.iloc[:end_index], lookback)

        # Подготовка данных для Prophet
        future_df = pd.DataFrame(
            {"ds": new_data["date"].iloc[start_index:] + pd.Timedelta(hours=1 if horizon == "1h" else 24)}
        )
        additional_regressors = [
            "vader_compound",
            "bert_positive",
            "combined_score",
            "news_available",
        ]
        for regressor in additional_regressors:
            if regressor in new_data.columns:
                future_df[regressor] = new_data[regressor].iloc[start_index:].values

        # Предсказания базовых моделей
        pred_xgb = predict_tree_model(base_models[f"xgb_{horizon}"], X_tree[f"xgb_{horizon}"])
        pred_lgb = predict_tree_model(base_models[f"lgb_{horizon}"], X_tree[f"lgb_{horizon}"])
        pred_cat = predict_tree_model(base_models[f"catboost_{horizon}"], X_tree[f"catboost_{horizon}"])
        pred_gru = predict_gru(base_models[f"gru_{horizon}"], X_gru)
        pred_nbeats = predict_nbeats(base_models[f"nbeats_{horizon}"], X_nbeats)
        pred_prophet = predict_prophet(base_models[f"prophet_{horizon}"], new_data.iloc[start_index:], horizon)

        # Объединяем предсказания базовых моделей
        base_preds = np.column_stack([pred_xgb, pred_lgb, pred_cat, pred_gru, pred_nbeats, pred_prophet])

        # Вычисляем разброс и итоговое предсказание
        stds = np.std(base_preds, axis=1)
        stacking_pred = stacking_model.predict(base_preds)
        confidence = 1 / (1 + stds)

        results[horizon] = {"predicted": stacking_pred, "confidence": confidence}

    # Формируем результат
    dates = new_data["date"].iloc[start_index:].values
    current_prices = new_data["close_price"].iloc[start_index:].values
    df_results = pd.DataFrame(
        {
            "date": dates,
            "current_price": current_prices,
            "predicted_1h": results["1h"]["predicted"],
            "confidence_1h": results["1h"]["confidence"],
            "predicted_24h": results["24h"]["predicted"],
            "confidence_24h": results["24h"]["confidence"],
        }
    )

    os.makedirs("all_predictions", exist_ok=True)
    df_results.to_csv(os.path.join("all_predictions", f"predictions_{currency}.csv"), index=False)
