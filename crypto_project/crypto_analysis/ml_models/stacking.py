import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
import torch
from crypto_analysis.ml_models.gru import prepare_gru_data
from crypto_analysis.ml_models.n_beats import prepare_nbeats_data


def stacking_predictions(base_models, X, df, horizon, lookback=24):
    predictions = []
    for model_name, model in base_models.items():
        if model_name in ["xgb", "lgb", "catboost"]:
            pred = model.predict(X)
        elif model_name == "gru":
            X_seq, _ = prepare_gru_data(df, lookback=lookback, target_horizon=horizon)
            X_seq = X_seq[-len(X) :]
            model_device = next(model.parameters()).device
            X_tensor = torch.tensor(X_seq, dtype=torch.float32).to(model_device)
            pred = model(X_tensor).detach().cpu().numpy()
        elif model_name == "nbeats":
            X_seq, _ = prepare_nbeats_data(
                df, lookback=lookback, target_horizon=horizon
            )
            X_seq = X_seq[-len(X) :]
            model_device = next(model.parameters()).device
            X_tensor = torch.tensor(X_seq, dtype=torch.float32).to(model_device)
            pred = model(X_tensor).detach().cpu().numpy()
        elif model_name == "prophet":
            df_prophet = df.iloc[-len(X) :].reset_index()[["ds"]].copy()
            additional_regressors = [
                "vader_compound",
                "bert_positive",
                "combined_score",
                "news_available",
            ]
            for regressor in additional_regressors:
                if regressor in df.columns:
                    df_prophet[regressor] = df[regressor].iloc[-len(X) :].values
            forecast = model.predict(df_prophet)
            pred = forecast["yhat"].values
        predictions.append(pred)
    return np.column_stack(predictions)


def train_stacking_model(
    base_models,
    X_train,
    y_train,
    X_val,
    y_val,
    df_train,
    df_val,
    horizon,
    lookback=24,
    device="cpu",
):
    train_preds = stacking_predictions(
        base_models, X_train, df_train, horizon, lookback, device
    )
    val_preds = stacking_predictions(
        base_models, X_val, df_val, horizon, lookback, device
    )

    meta_model = LinearRegression()
    meta_model.fit(train_preds, y_train)

    val_predictions = meta_model.predict(val_preds)
    mse = mean_squared_error(y_val, val_predictions)
    print(f"Stacking model MSE: {mse}")

    return meta_model
