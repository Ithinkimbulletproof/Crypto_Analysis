import os
from dotenv import load_dotenv
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
from crypto_analysis.ml_models.xgb_lgbm_catboost import prepare_features
from crypto_analysis.ml_models.hyperparams_tuner import (
    load_and_preprocess_data_by_currency,
    get_best_params,
    get_param_grid,
    save_model_with_metadata,
    select_features_per_target,
)
from crypto_analysis.ml_models.gru_lstm import train_lstm_gru_model


def train_xgb(X, y, currency, horizon):
    best_params = get_best_params(
        XGBRegressor, get_param_grid("xgb"), X, y, currency, f"xgb_{horizon}"
    )
    model = XGBRegressor(
        **best_params,
        tree_method="hist",
        device="cuda",
        objective="reg:squarederror",
        eval_metric="rmse",
    )
    model.fit(X, y)
    return model


def train_lgb(X, y, currency, horizon):
    best_params = get_best_params(
        LGBMRegressor, get_param_grid("lgb"), X, y, currency, f"lgb_{horizon}"
    )
    model = LGBMRegressor(**best_params, device="gpu", objective="regression")
    model.fit(X, y)
    return model


def train_catboost(X, y, currency, horizon):
    best_params = get_best_params(
        CatBoostRegressor,
        get_param_grid("catboost"),
        X,
        y,
        currency,
        f"catboost_{horizon}",
    )
    model = CatBoostRegressor(
        **best_params, task_type="GPU", devices="0", verbose=False
    )
    model.fit(X, y)
    return model


def train_lstm(df, horizon):
    model, scaler = train_lstm_gru_model(
        df, model_type="lstm", target_horizon=horizon, batch_size=32
    )
    return model, scaler


def train_gru(df, horizon):
    model, scaler = train_lstm_gru_model(
        df, model_type="gru", target_horizon=horizon, batch_size=32
    )
    return model, scaler


def train_all_models(df, currency, horizon):
    df_prepared = prepare_features(df.copy(), standardize=False)
    target = "price_1h" if horizon == "1h" else "price_24h"
    df_prepared[target] = df_prepared["close_price"].shift(
        -1 if horizon == "1h" else -24
    )
    df_prepared = df_prepared.dropna()
    X_all = df_prepared.drop(
        columns=["close_price", "price_1h", "price_24h"], errors="ignore"
    )
    selected_features = select_features_per_target(X_all, df_prepared, target)
    X = X_all[selected_features]
    y = df_prepared[target]

    model_xgb = train_xgb(X, y, currency, horizon)
    model_lgb = train_lgb(X, y, currency, horizon)
    model_cat = train_catboost(X, y, currency, horizon)

    model_lstm, scaler_lstm = train_lstm(df, horizon)
    model_gru, scaler_gru = train_gru(df, horizon)

    save_model_with_metadata(
        model_xgb, name=f"xgb_{horizon}", currency=currency, data={"unified": df}
    )
    save_model_with_metadata(
        model_lgb, name=f"lgb_{horizon}", currency=currency, data={"unified": df}
    )
    save_model_with_metadata(
        model_cat, name=f"catboost_{horizon}", currency=currency, data={"unified": df}
    )
    save_model_with_metadata(
        model_lstm,
        name=f"lstm_{horizon}",
        currency=currency,
        data={"unified": df},
        scaler=scaler_lstm,
        model_type="pytorch",
    )
    save_model_with_metadata(
        model_gru,
        name=f"gru_{horizon}",
        currency=currency,
        data={"unified": df},
        scaler=scaler_gru,
        model_type="pytorch",
    )

    print(f"✅ Обучение и сохранение моделей для {horizon} и {currency} завершено!")


def train_and_save_models():
    load_dotenv()
    cryptopairs_env = os.getenv("CRYPTOPAIRS", "")
    allowed_pairs = [
        pair.replace("/", "_").strip()
        for pair in cryptopairs_env.split(",")
        if pair.strip()
    ]
    print("Загруженные пары из CRYPTOPAIRS:", allowed_pairs)

    data_by_currency = load_and_preprocess_data_by_currency()
    horizons = ["1h", "24h"]

    for currency, data in data_by_currency.items():
        normalized_currency = currency.replace("/", "_").strip()
        if allowed_pairs and normalized_currency not in allowed_pairs:
            print(f"Пропускаем {normalized_currency}, так как не входит в CRYPTOPAIRS")
            continue

        print(f"\n🚀 Обучение для криптовалютной пары: {currency}")
        df = data["unified"]

        for horizon in horizons:
            train_all_models(df, currency, horizon)
