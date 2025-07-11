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
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_DIR = "models"
DATA_DIR = "data_exports"
CALIBRATOR_DIR = "latest_predictions/calibrators"
os.makedirs(CALIBRATOR_DIR, exist_ok=True)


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


def train_confidence_calibrator(currency, error_threshold=None):
    hist_path = os.path.join("latest_predictions", f"history_{currency}.csv")
    if not os.path.exists(hist_path):
        print(f"Нет истории для калибровки confidence по {currency}")
        return None
    df = pd.read_csv(hist_path)
    for horizon in ["1h", "24h"]:
        std_col = f"std_{horizon}"
        range_col = f"range_{horizon}"
        pred_col = f"predicted_{horizon}"
        true_col = "current_price"
        if std_col not in df.columns:
            df[std_col] = df[f"max_{horizon}"] - df[f"min_{horizon}"]
        df[range_col] = df[f"max_{horizon}"] - df[f"min_{horizon}"]
        df[f"error_{horizon}"] = abs(df[pred_col] - df[true_col])
        if error_threshold is None:
            threshold = df[f"error_{horizon}"].median()
        else:
            threshold = error_threshold
        df[f"big_error_{horizon}"] = (df[f"error_{horizon}"] > threshold).astype(int)
        X = df[[std_col, range_col]].values
        y = df[f"big_error_{horizon}"]
        if len(set(y)) < 2:
            print(f"Недостаточно разнообразия для калибровки {horizon} {currency}")
            continue
        clf = LogisticRegression().fit(X, y)
        joblib.dump(
            clf, os.path.join(CALIBRATOR_DIR, f"calibrator_{currency}_{horizon}.pkl")
        )
        print(f"Калибровочная модель для {currency} {horizon} обучена и сохранена.")


def calibrated_confidence(currency, horizon, std, range_):
    path = os.path.join(CALIBRATOR_DIR, f"calibrator_{currency}_{horizon}.pkl")
    if not os.path.exists(path):
        return None
    clf = joblib.load(path)
    proba = clf.predict_proba([[std, range_]])[0, 1]
    return 1 - proba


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

        X_tree_last = {}
        for name in ["xgb", "lgb", "catboost"]:
            feature_cols = getattr(
                base_models[f"{name}_{horizon}"], "feature_columns", None
            )
            X_tmp = new_data_prepared.copy()
            if feature_cols is not None:
                for col in feature_cols:
                    if col not in X_tmp.columns:
                        X_tmp[col] = 0
                X_tree_last[name] = X_tmp[feature_cols].iloc[[last_index]]
            else:
                X_tree_last[name] = X_tmp.iloc[[last_index]]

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
        min_pred = np.min(base_preds)
        max_pred = np.max(base_preds)
        range_ = max_pred - min_pred
        calibrated = calibrated_confidence(currency, horizon, std, range_)
        if calibrated is not None:
            confidence = calibrated
        else:
            confidence = 1 / (1 + std)
        results[horizon] = {
            "predicted": stacking_pred,
            "confidence": confidence,
            "std": std,
            "min": min_pred,
            "max": max_pred,
        }

    df_results = pd.DataFrame(
        {
            "date": [last_date],
            "current_price": [current_price],
            "predicted_1h": [results["1h"]["predicted"]],
            "confidence_1h": [results["1h"]["confidence"]],
            "std_1h": [results["1h"]["std"]],
            "min_1h": [results["1h"]["min"]],
            "max_1h": [results["1h"]["max"]],
            "predicted_24h": [results["24h"]["predicted"]],
            "confidence_24h": [results["24h"]["confidence"]],
            "std_24h": [results["24h"]["std"]],
            "min_24h": [results["24h"]["min"]],
            "max_24h": [results["24h"]["max"]],
        }
    )

    os.makedirs("latest_predictions", exist_ok=True)
    df_results.to_csv(
        os.path.join("latest_predictions", f"latest_prediction_{currency}.csv"),
        index=False,
    )

    hist_path = os.path.join("latest_predictions", f"history_{currency}.csv")
    if os.path.exists(hist_path):
        df_hist = pd.read_csv(hist_path)
        df_hist = pd.concat([df_hist, df_results], ignore_index=True)
    else:
        df_hist = df_results.copy()
    df_hist.to_csv(hist_path, index=False)
    for col in ["predicted_1h", "predicted_24h"]:
        df_hist[f"{col}_ma5"] = df_hist[col].rolling(window=5, min_periods=1).mean()
    plt.figure(figsize=(10, 5))
    plt.plot(
        df_hist["date"],
        df_hist["predicted_1h"] - df_hist["current_price"],
        label="Ошибка 1h",
    )
    plt.plot(
        df_hist["date"],
        df_hist["predicted_24h"] - df_hist["current_price"],
        label="Ошибка 24h",
    )
    plt.plot(df_hist["date"], df_hist["confidence_1h"], label="Confidence 1h")
    plt.plot(df_hist["date"], df_hist["confidence_24h"], label="Confidence 24h")
    plt.plot(df_hist["date"], df_hist["predicted_1h_ma5"], label="MA5 1h")
    plt.plot(df_hist["date"], df_hist["predicted_24h_ma5"], label="MA5 24h")
    plt.legend()
    plt.title(f"Ошибки, Confidence и MA для {currency}")
    plt.xlabel("date")
    plt.ylabel("Значение")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join("latest_predictions", f"errors_confidence_{currency}.png"))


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
            train_confidence_calibrator(currency)
        except Exception as e:
            print(f"Ошибка при обработке {currency}: {str(e)}")

    print("Все предсказания завершены!")
