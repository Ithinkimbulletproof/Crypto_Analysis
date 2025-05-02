import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
import torch
import xgboost as xgb
from crypto_analysis.ml_models.gru import prepare_gru_data
from crypto_analysis.ml_models.n_beats import prepare_nbeats_data


def stacking_predictions(base_models, X, df, horizon, lookback=24):
    predictions = []
    lengths = []

    for model_name, model in base_models.items():
        if model_name in ["xgb", "lgb", "catboost"]:
            dmatrix = xgb.DMatrix(X, feature_names=X.columns.tolist())
            pred = model.predict(dmatrix)
            lengths.append(len(pred))
        elif model_name == "gru":
            X_seq, _ = prepare_gru_data(df, lookback=lookback, target_horizon=horizon)
            if len(X_seq) < len(X):
                pred = (
                    model(
                        torch.tensor(X_seq, dtype=torch.float32).to(
                            next(model.parameters()).device
                        )
                    )
                    .detach()
                    .cpu()
                    .numpy()
                )
                lengths.append(len(pred))
            else:
                pred = (
                    model(
                        torch.tensor(X_seq[-len(X) :], dtype=torch.float32).to(
                            next(model.parameters()).device
                        )
                    )
                    .detach()
                    .cpu()
                    .numpy()
                )
                lengths.append(len(pred))
        elif model_name == "nbeats":
            X_seq, _ = prepare_nbeats_data(
                df, lookback=lookback, target_horizon=horizon
            )
            if len(X_seq) < len(X):
                pred = (
                    model(
                        torch.tensor(X_seq, dtype=torch.float32).to(
                            next(model.parameters()).device
                        )
                    )
                    .detach()
                    .cpu()
                    .numpy()
                )
                lengths.append(len(pred))
            else:
                pred = (
                    model(
                        torch.tensor(X_seq[-len(X) :], dtype=torch.float32).to(
                            next(model.parameters()).device
                        )
                    )
                    .detach()
                    .cpu()
                    .numpy()
                )
                lengths.append(len(pred))
        elif model_name == "prophet":
            if "date_numeric" not in df.columns:
                raise ValueError("date_numeric not found in df")
            df_prophet = pd.DataFrame(
                {"ds": pd.to_datetime(df["date_numeric"].iloc[-len(X) :], unit="s")}
            )
            additional_regressors = [
                "vader_compound",
                "bert_positive",
                "combined_score",
                "news_available",
            ]
            for regressor in additional_regressors:
                if regressor in df.columns:
                    df_prophet[regressor] = df[regressor].iloc[-len(X) :]
            forecast = model.predict(df_prophet)
            pred = forecast["yhat"].values
            lengths.append(len(pred))
        predictions.append(pred)

    min_length = min(lengths)
    predictions = [pred[-min_length:] for pred in predictions]
    return np.column_stack(predictions)


def train_stacking_model(
    base_models,
    X_train,
    X_val,
    y_train,
    y_val,
    df_train,
    df_val,
    df_processed_train,
    df_processed_val,
    horizon,
    lookback=24,
):
    if isinstance(X_train, pd.Series):
        X_train = X_train.to_frame()
    elif isinstance(X_train, np.ndarray):
        X_train = pd.DataFrame(X_train, columns=base_models["xgb"].feature_columns)

    if isinstance(X_val, pd.Series):
        X_val = X_val.to_frame()
    elif isinstance(X_val, np.ndarray):
        X_val = pd.DataFrame(X_val, columns=base_models["xgb"].feature_columns)

    if not isinstance(X_train, pd.DataFrame) or not isinstance(X_val, pd.DataFrame):
        raise TypeError("X_train и X_val должны быть pd.DataFrame")

    predictions_list = []
    for model_name, model in base_models.items():
        if model_name in ["xgb", "lgb", "catboost"]:
            if list(X_train.columns) != model.feature_columns:
                print("Несоответствие имен признаков!")
                print("Признаки обучения:", model.feature_columns)
                print("Признаки предсказания:", list(X_train.columns))
            pred = model.predict(X_train)
        elif model_name == "gru":
            X_seq, _ = prepare_gru_data(
                df_processed_train, lookback=lookback, target_horizon=horizon
            )
            model_device = next(model.parameters()).device
            X_tensor = torch.tensor(X_seq, dtype=torch.float32).to(model_device)
            pred = model(X_tensor).detach().cpu().numpy()
        elif model_name == "nbeats":
            X_seq, _ = prepare_nbeats_data(
                df_processed_train, lookback=lookback, target_horizon=horizon
            )
            model_device = next(model.parameters()).device
            X_tensor = torch.tensor(X_seq, dtype=torch.float32).to(model_device)
            pred = model(X_tensor).detach().cpu().numpy()
        elif model_name == "prophet":
            if "date_numeric" not in df_train.columns:
                raise ValueError("date_numeric not found in df")
            df_prophet = pd.DataFrame(
                {
                    "ds": pd.to_datetime(
                        df_train["date_numeric"].iloc[-len(X_train) :], unit="s"
                    )
                }
            )
            additional_regressors = [
                "vader_compound",
                "bert_positive",
                "combined_score",
                "news_available",
            ]
            for regressor in additional_regressors:
                if regressor in df_train.columns:
                    df_prophet[regressor] = df_train[regressor].iloc[-len(X_train) :]
            forecast = model.predict(df_prophet)
            pred = forecast["yhat"].values
        predictions_list.append(pred)

    min_len = min([len(p) for p in predictions_list])
    predictions_truncated = [
        p[-min_len:] if len(p) > min_len else p for p in predictions_list
    ]
    train_preds = np.column_stack(predictions_truncated)
    y_train_truncated = y_train[-min_len:]

    val_predictions_list = []
    for model_name, model in base_models.items():
        if model_name in ["xgb", "lgb", "catboost"]:
            if list(X_val.columns) != model.feature_columns:
                print("Несоответствие имен признаков!")
                print("Признаки обучения:", model.feature_columns)
                print("Признаки предсказания:", list(X_val.columns))
            pred = model.predict(X_val)
        elif model_name == "gru":
            X_seq, _ = prepare_gru_data(
                df_processed_val, lookback=lookback, target_horizon=horizon
            )
            model_device = next(model.parameters()).device
            X_tensor = torch.tensor(X_seq, dtype=torch.float32).to(model_device)
            pred = model(X_tensor).detach().cpu().numpy()
        elif model_name == "nbeats":
            X_seq, _ = prepare_nbeats_data(
                df_processed_val, lookback=lookback, target_horizon=horizon
            )
            model_device = next(model.parameters()).device
            X_tensor = torch.tensor(X_seq, dtype=torch.float32).to(model_device)
            pred = model(X_tensor).detach().cpu().numpy()
        elif model_name == "prophet":
            if "date_numeric" not in df_val.columns:
                raise ValueError("date_numeric not found in df")
            df_prophet = pd.DataFrame(
                {
                    "ds": pd.to_datetime(
                        df_val["date_numeric"].iloc[-len(X_val) :], unit="s"
                    )
                }
            )
            additional_regressors = [
                "vader_compound",
                "bert_positive",
                "combined_score",
                "news_available",
            ]
            for regressor in additional_regressors:
                if regressor in df_val.columns:
                    df_prophet[regressor] = df_val[regressor].iloc[-len(X_val) :]
            forecast = model.predict(df_prophet)
            pred = forecast["yhat"].values
        val_predictions_list.append(pred)

    min_len_val = min([len(p) for p in val_predictions_list])
    val_predictions_truncated = [
        p[-min_len_val:] if len(p) > min_len_val else p for p in val_predictions_list
    ]
    val_preds = np.column_stack(val_predictions_truncated)
    y_val_truncated = y_val[-min_len_val:]

    meta_model = LinearRegression()
    meta_model.fit(val_preds, y_val_truncated)

    val_predictions = meta_model.predict(val_preds)
    mse = mean_squared_error(y_val_truncated, val_predictions)
    print(f"Stacking model MSE: {mse}")

    return meta_model
