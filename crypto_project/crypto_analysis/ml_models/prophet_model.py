import logging
import pandas as pd
from prophet import Prophet


logger = logging.getLogger(__name__)

def train_prophet(df_train: pd.DataFrame, df_holdout: pd.DataFrame):

    train_df_copy = df_train.copy()
    train_df_copy['target'] = train_df_copy['target'].astype(int)
    train_data = train_df_copy[['date', 'target']].rename(columns={'date': 'ds', 'target': 'y'})

    train_data['ds'] = train_data['ds'].dt.tz_localize(None)

    logger.info("🚀 Запуск обучения Prophet...")

    model = Prophet(
        yearly_seasonality=False,
        weekly_seasonality=False,
        daily_seasonality=False,
        changepoint_prior_scale=0.2,
        seasonality_prior_scale=15.0,
        holidays_prior_scale=15.0,
        seasonality_mode='multiplicative',
        changepoint_range=0.95,
        n_changepoints=75,
        mcmc_samples=0,
        interval_width=0.95,
        uncertainty_samples=300
    )

    model.add_seasonality(name='hourly', period=24, fourier_order=12)
    model.add_seasonality(name='daily', period=24, fourier_order=8)
    model.add_seasonality(name='weekly', period=24*7, fourier_order=15)
    model.add_seasonality(name='monthly', period=24*30, fourier_order=10)
    model.add_seasonality(name='intraday_4h', period=4, fourier_order=6)
    model.add_seasonality(name='intraday_12h', period=12, fourier_order=8)
    
    model.fit(train_data)
    
    logger.info("✅ Prophet успешно обучен!")

    future = model.make_future_dataframe(periods=len(df_holdout), freq='h')

    forecast = model.predict(future)

    return model, forecast.iloc[-len(df_holdout):]
