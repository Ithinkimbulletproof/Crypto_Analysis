import numpy as np
import pandas as pd
import torch
from crypto_analysis.ml_models.gru import prepare_gru_data
from crypto_analysis.ml_models.n_beats import prepare_nbeats_data


def stacking_predictions(base_models, X, df, horizon, lookback=24):
    predictions = []
    lengths = []

    for model_name, model in base_models.items():
        if model_name in ["xgb", "lgb", "catboost"]:
            feature_cols = getattr(model, "top_features", None) or getattr(
                model, "feature_columns", None
            )
            if feature_cols is not None:
                pred = model.predict(X[feature_cols])
            else:
                pred = model.predict(X)
            lengths.append(len(pred))
        elif model_name in ["gru", "gru_attention"]:
            X_seq, *_ = prepare_gru_data(df, lookback=lookback, target_horizon=horizon)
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
        elif model_name == "nbeats":
            X_seq, *_ = prepare_nbeats_data(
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
        elif model_name == "tft":
            pred = model.predict(df)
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
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import mean_squared_error

    predictions_list = []
    for model_name, model in base_models.items():
        if model_name in ["xgb", "lgb", "catboost"]:
            feature_cols = getattr(model, "top_features", None) or getattr(
                model, "feature_columns", None
            )
            if feature_cols is not None:
                pred = model.predict(X_train[feature_cols])
            else:
                pred = model.predict(X_train)
        elif model_name in ["gru", "gru_attention"]:
            X_seq, *_ = prepare_gru_data(
                df_processed_train, lookback=lookback, target_horizon=horizon
            )
            model_device = next(model.parameters()).device
            X_tensor = torch.tensor(X_seq, dtype=torch.float32).to(model_device)
            pred = model(X_tensor).detach().cpu().numpy()
        elif model_name == "nbeats":
            X_seq, *_ = prepare_nbeats_data(
                df_processed_train, lookback=lookback, target_horizon=horizon
            )
            model_device = next(model.parameters()).device
            X_tensor = torch.tensor(X_seq, dtype=torch.float32).to(model_device)
            pred = model(X_tensor).detach().cpu().numpy()
        elif model_name == "tft":
            pred = model.predict(df_processed_train)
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
            feature_cols = getattr(model, "top_features", None) or getattr(
                model, "feature_columns", None
            )
            if feature_cols is not None:
                pred = model.predict(X_val[feature_cols])
            else:
                pred = model.predict(X_val)
        elif model_name in ["gru", "gru_attention"]:
            X_seq, *_ = prepare_gru_data(
                df_processed_val, lookback=lookback, target_horizon=horizon
            )
            model_device = next(model.parameters()).device
            X_tensor = torch.tensor(X_seq, dtype=torch.float32).to(model_device)
            pred = model(X_tensor).detach().cpu().numpy()
        elif model_name == "nbeats":
            X_seq, *_ = prepare_nbeats_data(
                df_processed_val, lookback=lookback, target_horizon=horizon
            )
            model_device = next(model.parameters()).device
            X_tensor = torch.tensor(X_seq, dtype=torch.float32).to(model_device)
            pred = model(X_tensor).detach().cpu().numpy()
        elif model_name == "tft":
            pred = model.predict(df_processed_val)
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
