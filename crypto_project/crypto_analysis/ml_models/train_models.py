import os
import pandas as pd
from dotenv import load_dotenv
from sklearn.model_selection import TimeSeriesSplit
import xgboost as xgb
import lightgbm as lgb
import torch
from crypto_analysis.ml_models.hyperparams_tuner import get_best_params, get_param_grid
from crypto_analysis.ml_models.utils import (
    load_and_preprocess_data_by_currency,
    select_features,
    save_model_with_metadata,
    compute_relative_metrics,
    get_stacking_input,
)
from crypto_analysis.ml_models.gru_transformer import (
    train_gru_attention,
    train_transformer,
)
from crypto_analysis.ml_models.xgboost_lightgbm import (
    train_xgboost_and_lightgbm,
)
from crypto_analysis.ml_models.prophet_arima import train_prophet, train_arima
from crypto_analysis.ml_models.stacking import train_stacking

BASE_MODELS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "models"
)
os.makedirs(BASE_MODELS_DIR, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Используемое устройство: {device}")


def train_and_save_models():
    load_dotenv()
    print("Начинаю обновление моделей для каждой криптовалюты...")
    data_by_currency = load_and_preprocess_data_by_currency()
    if not data_by_currency:
        raise ValueError("Нет данных для обработки по криптовалютам.")

    cryptopairs = os.getenv("CRYPTOPAIRS")
    if cryptopairs:
        pairs_list = [pair.strip().replace("/", "_") for pair in cryptopairs.split(",")]
        data_by_currency = {
            cur: data for cur, data in data_by_currency.items() if cur in pairs_list
        }
        print(f"✅ Будут обучаться модели только для пар: {pairs_list}")
    else:
        print(
            "✅ Переменная CRYPTOPAIRS не установлена – будут обучаться модели для всех криптовалют."
        )

    tscv = TimeSeriesSplit(n_splits=10)

    xgb_model = xgb.XGBRegressor(
        objective="reg:squarederror", tree_method="hist", device="cuda"
    )
    lgb_model = lgb.LGBMRegressor(
        objective="regression", device="gpu", force_col_wise=True, verbose=-1
    )

    for currency, data in data_by_currency.items():
        print(f"\nОбучение моделей для {currency}...")
        df_train_std = data["processed_train_std"].copy()
        if "cryptocurrency" in df_train_std.columns:
            df_train_std.drop(columns=["cryptocurrency"], inplace=True)
        df_train_std.columns = df_train_std.columns.str.replace(" ", "_")
        df_train_std["date"] = pd.to_datetime(df_train_std["date"])
        raw_data = df_train_std.copy()

        df_hourly = df_train_std[df_train_std["date"].dt.minute == 0].copy()
        df_hourly["close_price_1h"] = df_hourly["close_price"].shift(-1)
        df_4h = df_train_std[
            (df_train_std["date"].dt.minute == 0)
            & (df_train_std["date"].dt.hour % 4 == 0)
        ].copy()
        df_4h["close_price_24h"] = df_4h["close_price"].shift(-6)

        X_train_hourly = df_hourly.select_dtypes(include=["number"]).copy()
        y_train_hourly = df_hourly["close_price_1h"]
        X_train_4h = df_4h.select_dtypes(include=["number"]).copy()
        y_train_4h = df_4h["close_price_24h"]

        X_train_features = select_features(
            df_train_std.select_dtypes(include=["number"]).copy(),
            df_train_std[["close_price_1h", "close_price_24h"]],
        )
        common_features = X_train_features.columns.intersection(X_train_hourly.columns)
        X_train_hourly = X_train_hourly[common_features]
        X_train_4h = X_train_4h[common_features]

        best_params_xgb = {}
        best_params_lgb = {}
        for horizon, target_col in [
            ("1h", "close_price_1h"),
            ("24h", "close_price_24h"),
        ]:
            params_file_xgb = os.path.join(
                BASE_MODELS_DIR, f"best_params_xgb_{horizon}_{currency}.json"
            )
            best_params_xgb[horizon] = get_best_params(
                xgb_model,
                get_param_grid("xgb"),
                X_train_features,
                df_train_std[target_col],
                params_file_xgb,
                f"XGBoost ({horizon}) для {currency}",
                cv=tscv,
            )
            params_file_lgb = os.path.join(
                BASE_MODELS_DIR, f"best_params_lgb_{horizon}_{currency}.json"
            )
            best_params_lgb[horizon] = get_best_params(
                lgb_model,
                get_param_grid("lgb"),
                X_train_features,
                df_train_std[target_col],
                params_file_lgb,
                f"LightGBM ({horizon}) для {currency}",
                cv=tscv,
            )

        gru_models, transformer_models = {}, {}
        for horizon, (X_train, y_train) in {
            "1h": (X_train_hourly, y_train_hourly),
            "24h": (X_train_4h, y_train_4h),
        }.items():
            split_index = int(0.8 * len(X_train))
            X_tr, X_val = X_train.iloc[:split_index], X_train.iloc[split_index:]
            y_tr, y_val = y_train.iloc[:split_index], y_train.iloc[split_index:]
            print(f"Обучение GRU для горизонта {horizon} для {currency}:")
            gru_models[horizon] = train_gru_attention(
                X_tr,
                y_tr,
                validation_data=(X_val, y_val),
                early_stopping_rounds=20,
                seq_len=25,
                epochs=200,
                batch_size=32,
                lr=0.005,
                dropout=0.1,
                impute_method="ffill",
                hidden_size=96,
                num_layers=3,
                device=device,
            )
            print(f"Обучение Transformer для горизонта {horizon} для {currency}:")
            transformer_models[horizon] = train_transformer(
                X_tr,
                y_tr,
                validation_data=(X_val, y_val),
                early_stopping_rounds=20,
                seq_len=15,
                epochs=200,
                batch_size=64,
                lr=0.005,
                dropout=0.2,
                impute_method="ffill",
                d_model=64,
                num_layers=2,
                nhead=4,
                device=device,
            )

        xgb_models, lgb_models = {}, {}
        for horizon, target_col in [
            ("1h", "close_price_1h"),
            ("24h", "close_price_24h"),
        ]:
            print(f"Обучение XGBoost для горизонта {horizon} для {currency}:")
            best_params_xgb[horizon]["tree_method"] = "hist"
            best_params_xgb[horizon]["device"] = "cuda"
            xgb_models[horizon] = train_xgboost_and_lightgbm(
                df_train_std,
                params=best_params_xgb[horizon],
                framework="xgb",
                target=target_col,
            )
            print(f"Обучение LightGBM для горизонта {horizon} для {currency}:")
            best_params_lgb[horizon]["device"] = "gpu"
            lgb_models[horizon] = train_xgboost_and_lightgbm(
                df_train_std,
                params=best_params_lgb[horizon],
                framework="lgb",
                target=target_col,
            )

        print(f"Обучение Prophet для {currency}:")
        model_prophet = train_prophet(
            df_train_std.set_index("date")["close_price"], forecast_tag=currency
        )
        print(f"Обучение ARIMA для {currency}:")
        model_arima = train_arima(
            df_train_std.set_index("date")["close_price"], forecast_tag=currency
        )

        base_models = {
            "gru_1h": gru_models["1h"],
            "gru_24h": gru_models["24h"],
            "transformer_1h": transformer_models["1h"],
            "transformer_24h": transformer_models["24h"],
            "xgboost_1h": xgb_models["1h"],
            "xgboost_24h": xgb_models["24h"],
            "lightgbm_1h": lgb_models["1h"],
            "lightgbm_24h": lgb_models["24h"],
            "prophet": model_prophet,
            "arima": model_arima,
        }

        print(f"Обучение стэкинговой модели для {currency} с 2 выходами...")
        stacking_model = train_stacking(
            base_models,
            X_train_features,
            df_train_std[["close_price_1h", "close_price_24h"]],
            raw_data=raw_data,
            epochs=200,
            lr=0.005,
            device=device,
        )

        X_stack_for_metrics = get_stacking_input(
            base_models, X_train_features, raw_data=raw_data
        )
        metrics_stack = compute_relative_metrics(
            stacking_model,
            X_stack_for_metrics,
            df_train_std[["close_price_1h", "close_price_24h"]],
        )
        metrics = {}
        for model_name, horizon, model, target in [
            ("gru", "1h", gru_models["1h"], "close_price_1h"),
            ("gru", "24h", gru_models["24h"], "close_price_24h"),
            ("transformer", "1h", transformer_models["1h"], "close_price_1h"),
            ("transformer", "24h", transformer_models["24h"], "close_price_24h"),
            ("xgboost", "1h", xgb_models["1h"], "close_price_1h"),
            ("xgboost", "24h", xgb_models["24h"], "close_price_24h"),
            ("lightgbm", "1h", lgb_models["1h"], "close_price_1h"),
            ("lightgbm", "24h", lgb_models["24h"], "close_price_24h"),
        ]:
            if model_name in ["xgboost", "lightgbm"]:
                metrics[f"{model_name}_{horizon}"] = compute_relative_metrics(
                    model,
                    X_train_features,
                    df_train_std[target],
                    model_name=f"{model_name}_{horizon}",
                    raw_data=raw_data,
                )
            else:
                metrics[f"{model_name}_{horizon}"] = compute_relative_metrics(
                    model, X_train_features, df_train_std[target]
                )

        print(f"\nРезультаты для {currency}:")
        print(f"Stacking: {metrics_stack}")
        for key, value in metrics.items():
            print(f"{key}: {value}")

        common_meta = {"unified": data["unified"]}
        models_to_save = [
            (stacking_model, "stacking", "unified", currency, metrics_stack),
            (gru_models["1h"], "gru", "1h", currency, metrics.get("gru_1h")),
            (gru_models["24h"], "gru", "24h", currency, metrics.get("gru_24h")),
            (
                transformer_models["1h"],
                "transformer",
                "1h",
                currency,
                metrics.get("transformer_1h"),
            ),
            (
                transformer_models["24h"],
                "transformer",
                "24h",
                currency,
                metrics.get("transformer_24h"),
            ),
            (xgb_models["1h"], "xgboost", "1h", currency, metrics.get("xgboost_1h")),
            (xgb_models["24h"], "xgboost", "24h", currency, metrics.get("xgboost_24h")),
            (lgb_models["1h"], "lightgbm", "1h", currency, metrics.get("lightgbm_1h")),
            (
                lgb_models["24h"],
                "lightgbm",
                "24h",
                currency,
                metrics.get("lightgbm_24h"),
            ),
            (model_prophet, "prophet", currency, currency, None),
            (model_arima, "arima", currency, currency, None),
        ]
        for mdl, mdl_type, horizon, cur, met in models_to_save:
            save_model_with_metadata(mdl, mdl_type, horizon, cur, common_meta, met)

        print(f"✅ Модели для {currency} обучены и сохранены.")
    print("\n✅ Все модели обучены и сохранены для всех криптовалют.")
