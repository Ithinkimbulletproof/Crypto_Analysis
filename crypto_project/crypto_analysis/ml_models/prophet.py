import pandas as pd
from prophet import Prophet
from sklearn.metrics import mean_squared_error
import numpy as np


def prepare_prophet_data(df, horizon, additional_regressors=None):
    df["ds"] = pd.to_datetime(df["date"], unit="s")
    if horizon == "1h":
        df["y"] = df["close_price"].shift(-1)
    elif horizon == "24h":
        df["y"] = df["close_price"].shift(-24)
    df = df.dropna(subset=["y"])
    if additional_regressors:
        prophet_df = df[["ds", "y"] + additional_regressors].copy()
        prophet_df = prophet_df.loc[:, ~prophet_df.columns.duplicated()]
    else:
        prophet_df = df[["ds", "y"]].copy()
    return prophet_df


def train_prophet_model(df, horizon, currency, additional_regressors=None):
    if additional_regressors is None:
        additional_regressors = []
    if isinstance(additional_regressors, str):
        additional_regressors = [additional_regressors]
    print(f"additional_regressors: {additional_regressors}")

    prophet_df = prepare_prophet_data(df, horizon, additional_regressors)

    print(f"Типы данных в prophet_df:\n{prophet_df.dtypes}")

    if additional_regressors:
        prophet_df[additional_regressors] = prophet_df[additional_regressors].fillna(0)

    if prophet_df["ds"].duplicated().any():
        prophet_df = prophet_df.groupby("ds").mean().reset_index()

    train_size = int(len(prophet_df) * 0.8)
    train_df = prophet_df[:train_size]
    val_df = prophet_df[train_size:]

    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=True,
        seasonality_mode="additive",
    )

    for regressor in additional_regressors:
        model.add_regressor(regressor)

    model.fit(train_df)

    future = model.make_future_dataframe(periods=len(val_df), freq="h")
    if additional_regressors:
        future = future.merge(
            prophet_df[["ds"] + additional_regressors], on="ds", how="left"
        )
    forecast = model.predict(future)

    val_forecast = forecast.tail(len(val_df))
    rmse = np.sqrt(mean_squared_error(val_df["y"], val_forecast["yhat"]))

    return model, rmse
