import os
import json
import numpy as np
import pandas as pd
import warnings
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor
import torch
import joblib
from crypto_analysis.ml_models.gru import GRUModel
from crypto_analysis.ml_models.n_beats import NBEATSModel
from crypto_analysis.ml_models.xgb_lgbm_catboost import DataTransformer
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings('ignore', category=RuntimeWarning, module='sklearn')
warnings.filterwarnings('ignore', category=RuntimeWarning, module='numpy')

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
        arch_params = metadata.get("arch_params", {})
        if "gru" in name:
            model = GRUModel(
                input_size=arch_params.get("input_size", 1),
                hidden_size=arch_params.get("hidden_size", 64),
                num_layers=arch_params.get("num_layers", 1),
                dropout=arch_params.get("dropout", 0.3),
                use_attention=arch_params.get("use_attention", True),
            )
        elif "nbeats" in name:
            model = NBEATSModel(
                input_size=arch_params.get("input_size", 24),
                hidden_size=arch_params.get("hidden_size", 128),
                theta_size=arch_params.get("theta_size", 1),
                num_blocks=arch_params.get("num_blocks", 4),
            )
        model.load_state_dict(torch.load(model_path))
        model.to(device)
        model.eval()
    elif model_type == "pytorch_forecasting":
        model = torch.load(model_path.replace(".pkl", ".pt"))
        model.to(device)
        model.eval()
    elif model_type == "prophet":
        model = joblib.load(model_path)
    else:
        model = joblib.load(model_path)

    if "feature_columns" in metadata:
        model.feature_columns = metadata["feature_columns"]
    if "top_features" in metadata:
        model.top_features = metadata["top_features"]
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
            f"tft_{horizon}",
        ]
        stacking_name = f"stacking_{horizon}"

        base_models = {name: load_model(name, currency) for name in base_model_names}
        stacking_model = load_model(stacking_name, currency)

        models[horizon] = {"base_models": base_models, "stacking_model": stacking_model}
    return models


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


def predict_tft(model, df):
    df_prepared = df.copy()
    if "date" in df_prepared.columns:
        df_prepared["time_idx"] = (df_prepared["date"].astype(int) // 10**9).rank(
            method="dense"
        ).astype(int) - 1
    else:
        df_prepared["time_idx"] = np.arange(len(df_prepared))
    df_prepared["series"] = df_prepared.get("series", "BTC_USDT")

    encoder_data = df_prepared.iloc[-model.max_encoder_length :]
    pred = model.predict(encoder_data)
    return pred[0] if isinstance(pred, (list, np.ndarray)) else pred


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

    models = load_all_models(currency)

    last_index = len(new_data) - 1
    last_date = new_data["date"][last_index]
    current_price = new_data["close_price"][last_index]

    results = {}
    for horizon in ["1h", "24h"]:
        transformer_seq = DataTransformer.load(f"models/transformer_seq_{currency}_{horizon}.joblib")
        X_gru_last, feature_cols_gru = transformer_seq.make_gru_pred_data(new_data_std)
        X_nbeats_last, feature_cols_nbeats = transformer_seq.make_nbeats_pred_data(new_data_std)
        base_models = models[horizon]["base_models"]
        stacking_model = models[horizon]["stacking_model"]

        transformer_xgb = DataTransformer.load(f"models/transformer_xgb_{currency}_{horizon}.joblib")
        transformer_lgb = DataTransformer.load(f"models/transformer_lgb_{currency}_{horizon}.joblib")
        transformer_cat = DataTransformer.load(f"models/transformer_catboost_{currency}_{horizon}.joblib")

        X_tree_last = {}
        if isinstance(new_data, pd.DataFrame):
            last_idx = new_data.index[-1]
            default_index = new_data.index
        else:
            last_idx = len(new_data) - 1
            default_index = pd.RangeIndex(len(new_data))
        for name, transformer in zip(["xgb", "lgb", "catboost"], [transformer_xgb, transformer_lgb, transformer_cat]):
            X_tmp = transformer.transform(new_data.copy())
            if not isinstance(X_tmp, pd.DataFrame):
                if hasattr(X_tmp, 'toarray'):
                    X_tmp = pd.DataFrame(X_tmp.toarray(), columns=transformer.feature_cols_, index=default_index)
                else:
                    X_tmp = pd.DataFrame(X_tmp, columns=transformer.feature_cols_, index=default_index)
            for col in transformer.feature_cols_:
                if col not in X_tmp.columns:
                    X_tmp[col] = 0
            X_tmp = X_tmp[transformer.feature_cols_]
            if last_idx in X_tmp.index:
                X_tree_last[name] = X_tmp.loc[[last_idx]]
            else:
                X_tree_last[name] = X_tmp.iloc[[-1]]

        future_dates = {
            "1h": pd.to_datetime(last_date, unit="s") + pd.Timedelta(hours=1),
            "24h": pd.to_datetime(last_date, unit="s") + pd.Timedelta(hours=24),
        }
        future_df = pd.DataFrame({"ds": [future_dates[horizon]]})

        pred_xgb = predict_tree_model(
            base_models[f"xgb_{horizon}"], X_tree_last["xgb"]
        )[0]
        pred_lgb = predict_tree_model(
            base_models[f"lgb_{horizon}"], X_tree_last["lgb"]
        )[0]
        pred_cat = predict_tree_model(
            base_models[f"catboost_{horizon}"], X_tree_last["catboost"]
        )[0]
        pred_gru = predict_gru(
            base_models[f"gru_{horizon}"], X_gru_last[-1:]
        ).flatten()[0]
        pred_nbeats = predict_nbeats(
            base_models[f"nbeats_{horizon}"], X_nbeats_last[-1:]
        ).flatten()[0]

        print("Предсказание с помощью TFT...")
        tft_model = base_models[f"tft_{horizon}"]
        new_data_tft = new_data.copy()
        new_data_tft["time_idx"] = (pd.to_datetime(new_data_tft["date"], unit='s').astype(int) // 10**9).rank(method="dense").astype(int) - 1
        new_data_tft["series"] = currency.replace("/", "_")
        encoder_data = new_data_tft.iloc[-tft_model.max_encoder_length:]
        pred_tft = tft_model.predict(encoder_data)[0]

        base_preds = np.array(
            [pred_xgb, pred_lgb, pred_cat, pred_gru, pred_nbeats, pred_tft]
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
    df_results.to_csv(f"latest_predictions/prediction_{currency}.csv", index=False)

    if 'close_price_1h' in new_data.columns or 'close_price_24h' in new_data.columns:
        target_col = 'close_price_1h' if 'close_price_1h' in new_data.columns else 'close_price_24h'
        y_true = new_data[target_col][-1]
        print(f"\n📈 Holdout-оценка на последней точке:")
        print(f"XGBoost: {abs(pred_xgb - y_true):.4f}")
        print(f"LightGBM: {abs(pred_lgb - y_true):.4f}")
        print(f"CatBoost: {abs(pred_cat - y_true):.4f}")
        print(f"GRU: {abs(pred_gru - y_true):.4f}")
        print(f"NBEATS: {abs(pred_nbeats - y_true):.4f}")
        print(f"TFT: {abs(pred_tft - y_true):.4f}")
        print(f"Stacking: {abs(stacking_pred - y_true):.4f}")

    return results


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
