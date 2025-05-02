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


def load_latest_data(currency, standardized=False, as_of_date=None):
    if standardized:
        data_path = os.path.join(DATA_DIR, f"processed_full_std_{currency}.csv")
    else:
        data_path = os.path.join(DATA_DIR, f"unified_data_{currency}.csv")
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Файл {data_path} не найден")
    df = pd.read_csv(data_path)
    if as_of_date is not None:
        df = df[df["date"] <= as_of_date]
    return df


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


def predict_prophet(model, future_df):
    forecast = model.predict(future_df)
    return forecast["yhat"].values[0]


def make_predictions(currency, lookback=24, as_of_date=None):
    new_data = load_latest_data(currency, standardized=False, as_of_date=as_of_date)
    new_data_std = load_latest_data(currency, standardized=True, as_of_date=as_of_date)

    if len(new_data) != len(new_data_std):
        raise ValueError(
            "Длина стандартизированных и нестандартизированных данных не совпадает"
        )

    if len(new_data) < lookback:
        raise ValueError("Недостаточно данных для предсказания")

    new_data_prepared = prepare_features(new_data.copy(), standardize=False)

    models = load_all_models(currency)

    last_index = len(new_data) - 1
    last_date = new_data["date"].iloc[last_index]
    current_price = new_data["close_price"].iloc[last_index]

    results = {}
    for horizon in ["1h", "24h"]:
        base_models = models[horizon]["base_models"]
        stacking_model = models[horizon]["stacking_model"]

        X_tree_last = {
            name: new_data_prepared[
                base_models[f"{name}_{horizon}"].feature_columns
            ].iloc[[last_index]]
            for name in ["xgb", "lgb", "catboost"]
        }

        X_gru_last = (
            new_data_std["close_price"].values[-lookback:].reshape(1, lookback, 1)
        )
        X_nbeats_last = new_data_std["close_price"].values[-lookback:].reshape(1, -1)

        future_dates = {
            "1h": pd.to_datetime(last_date, unit="s") + pd.Timedelta(hours=1),
            "24h": pd.to_datetime(last_date, unit="s") + pd.Timedelta(hours=24),
        }
        future_df = pd.DataFrame({"ds": [future_dates[horizon]]})

        additional_regressors = [
            "vader_compound",
            "bert_positive",
            "combined_score",
            "news_available",
        ]
        for regressor in additional_regressors:
            if regressor in new_data.columns:
                future_df[regressor] = (
                    new_data[regressor].iloc[[last_index]].fillna(0).values
                )
            else:
                future_df[regressor] = [0]

        pred_xgb = predict_tree_model(
            base_models[f"xgb_{horizon}"], X_tree_last["xgb"]
        )[0]
        pred_lgb = predict_tree_model(
            base_models[f"lgb_{horizon}"], X_tree_last["lgb"]
        )[0]
        pred_cat = predict_tree_model(
            base_models[f"catboost_{horizon}"], X_tree_last["catboost"]
        )[0]
        pred_gru = predict_gru(base_models[f"gru_{horizon}"], X_gru_last).flatten()[0]
        pred_nbeats = predict_nbeats(
            base_models[f"nbeats_{horizon}"], X_nbeats_last
        ).flatten()[0]
        pred_prophet = predict_prophet(base_models[f"prophet_{horizon}"], future_df)

        base_preds = np.array(
            [pred_xgb, pred_lgb, pred_cat, pred_gru, pred_nbeats, pred_prophet]
        )

        stacking_pred = stacking_model.predict(base_preds.reshape(1, -1))[0]

        std = np.std(base_preds)
        confidence = 1 / (1 + std)

        results[horizon] = {"predicted": stacking_pred, "confidence": confidence}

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

    os.makedirs("latest_predictions", exist_ok=True)
    df_results.to_csv(
        os.path.join("latest_predictions", f"latest_prediction_{currency}.csv"),
        index=False,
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
