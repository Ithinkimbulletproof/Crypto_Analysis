import os
import json
import numpy as np
import pandas as pd
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor
import torch
import joblib
from xgboost import DMatrix
from prophet import Prophet
from crypto_analysis.ml_models.gru import GRUModel
from crypto_analysis.ml_models.n_beats import NBEATSModel
from crypto_analysis.ml_models.xgb_lgbm_catboost import prepare_features

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_DIR = "models"
DATA_DIR = "data_exports"


def load_latest_data(currency, standardized=False):
    if standardized:
        data_path = os.path.join(DATA_DIR, f"processed_full_std_{currency}.csv")
    else:
        data_path = os.path.join(DATA_DIR, f"unified_data_{currency}.csv")
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Файл {data_path} не найден")
    return pd.read_csv(data_path)


def load_model(name, currency):
    meta_path = os.path.join(MODEL_DIR, f"{name}_{currency}_meta.json")
    with open(meta_path, "r") as f:
        metadata = json.load(f)
    model_type = metadata.get("model_type", None)
    model_path = os.path.join(MODEL_DIR, f"{name}_{currency}.pkl")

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

    if "feature_columns" in metadata:
        model.feature_columns = metadata["feature_columns"]
    return model


def load_all_models(currency):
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
    features = df["close_price"].values
    X = [features[i - lookback : i] for i in range(lookback, len(df))]
    return np.array(X).reshape(-1, lookback, 1)


def prepare_nbeats_prediction_data(df, lookback=24):
    features = df["close_price"].values
    X = [features[i - lookback : i].flatten() for i in range(lookback, len(df))]
    return np.array(X)


def predict_tree_model(model, X):
    if isinstance(model, xgb.XGBRegressor):
        model_feature_names = model.get_booster().feature_names
    elif isinstance(model, lgb.LGBMRegressor):
        model_feature_names = model.feature_name_
    elif isinstance(model, CatBoostRegressor):
        model_feature_names = model.feature_names_
    else:
        return model.predict(X)

    X_pred = X.copy()

    for mf in model_feature_names:
        if mf not in X_pred.columns:
            X_pred[mf] = 0

    X_selected = X_pred[model_feature_names]

    return model.predict(X_selected)


def predict_gru(model, X):
    X_tensor = torch.tensor(X, dtype=torch.float32).to(device)
    with torch.no_grad():
        pred = model(X_tensor).cpu().numpy()
    return pred


def predict_nbeats(model, X):
    X_tensor = torch.tensor(X, dtype=torch.float32).to(device)
    with torch.no_grad():
        pred = model(X_tensor).cpu().numpy()
    return pred


def predict_prophet(model, df, horizon):
    dates = pd.to_datetime(df["date"], unit="s")
    future_dates = dates + pd.Timedelta(hours=1 if horizon == "1h" else 24)
    future_df = pd.DataFrame({"ds": future_dates})
    additional_regressors = [
        "vader_compound", "bert_positive", "combined_score", "news_available"
    ]
    for regressor in additional_regressors:
        if regressor in df.columns:
            future_df[regressor] = df[regressor].fillna(0).values
        else:
            future_df[regressor] = 0

    forecast = model.predict(future_df)
    return forecast["yhat"].values


def make_predictions(currency, lookback=24):
    new_data = load_latest_data(currency, standardized=False)
    new_data_std = load_latest_data(currency, standardized=True)

    if len(new_data) != len(new_data_std):
        raise ValueError(
            "Длина стандартизированных и нестандартизированных данных не совпадает"
        )

    new_data_prepared = prepare_features(new_data.copy(), standardize=False)

    models = load_all_models(currency)
    N = len(new_data)

    X_tree = {
        f"{name}_{horizon}": new_data_prepared[
            models[horizon]["base_models"][f"{name}_{horizon}"].feature_columns
        ].iloc[-1:]
        for horizon in ["1h", "24h"]
        for name in ["xgb", "lgb", "catboost"]
    }

    X_gru = prepare_gru_prediction_data(new_data_std.iloc[-lookback:], lookback)
    X_nbeats = prepare_nbeats_prediction_data(new_data_std.iloc[-lookback:], lookback)

    last_date = pd.to_datetime(new_data["date"].iloc[-1], unit="s")
    future_dates = {
        "1h": last_date + pd.Timedelta(hours=1),
        "24h": last_date + pd.Timedelta(hours=24)
    }
    future_df_1h = pd.DataFrame({"ds": [future_dates["1h"]]})
    future_df_24h = pd.DataFrame({"ds": [future_dates["24h"]]})

    additional_regressors = [
        "vader_compound",
        "bert_positive",
        "combined_score",
        "news_available",
    ]
    for regressor in additional_regressors:
        if regressor in new_data.columns:
            last_value = new_data[regressor].iloc[-1]
            future_df_1h[regressor] = [last_value]
            future_df_24h[regressor] = [last_value]

    results = {}
    for horizon in ["1h", "24h"]:
        base_models = models[horizon]["base_models"]
        stacking_model = models[horizon]["stacking_model"]

        pred_xgb = predict_tree_model(
            base_models[f"xgb_{horizon}"], X_tree[f"xgb_{horizon}"]
        )
        pred_lgb = predict_tree_model(
            base_models[f"lgb_{horizon}"], X_tree[f"lgb_{horizon}"]
        )
        pred_cat = predict_tree_model(
            base_models[f"catboost_{horizon}"], X_tree[f"catboost_{horizon}"]
        )

        pred_gru = predict_gru(base_models[f"gru_{horizon}"], X_gru)
        pred_nbeats = predict_nbeats(base_models[f"nbeats_{horizon}"], X_nbeats)

        if horizon == "1h":
            pred_prophet = predict_prophet(
                base_models[f"prophet_{horizon}"], future_df_1h, horizon
            )
        else:
            pred_prophet = predict_prophet(
                base_models[f"prophet_{horizon}"], future_df_24h, horizon
            )

        base_preds = np.column_stack(
            [pred_xgb, pred_lgb, pred_cat, pred_gru, pred_nbeats, pred_prophet]
        )

        stds = np.std(base_preds, axis=1)
        stacking_pred = stacking_model.predict(base_preds)
        confidence = 1 / (1 + stds)

        results[horizon] = {"predicted": stacking_pred[0], "confidence": confidence[0]}

    last_date = new_data["date"].iloc[-1]
    current_price = new_data["close_price"].iloc[-1]
    df_results = pd.DataFrame(
        {
            "date": [last_date],
            "current_price": [current_price],
            "predicted_1h": [results["1h"]["predicted"]],
            "confidence_1h": [results["1h"]["confidence"]],
            "predicted_24h": [results["24h"]["predicted"]],
            "confidence_24h": [results["24h"]["confidence"]],
        }
    )

    os.makedirs("all_predictions", exist_ok=True)
    df_results.to_csv(
        os.path.join("all_predictions", f"predictions_{currency}.csv"), index=False
    )


def run_predictions(lookback=24):
    unified_files = [
        f
        for f in os.listdir(DATA_DIR)
        if f.startswith("unified_data_") and f.endswith(".csv")
    ]

    currencies = sorted(
        set(f.replace("unified_data_", "").replace(".csv", "") for f in unified_files)
    )

    if not currencies:
        print(f"В папке {DATA_DIR} не найдено файлов unified_data_*.csv")
        return

    print(f"Найдены валюты: {currencies}")

    for currency in currencies:
        try:
            print(f"Запуск предсказаний для {currency}...")
            make_predictions(currency, lookback)
        except Exception as e:
            print(f"Ошибка при обработке {currency}: {str(e)}")

    print("Все предсказания завершены!")
