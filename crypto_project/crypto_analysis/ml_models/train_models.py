import os
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split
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
    get_best_params_gru,
    get_best_params_nbeats,
)
from crypto_analysis.ml_models.gru import train_gru_model, prepare_gru_data
from crypto_analysis.ml_models.n_beats import train_nbeats_model, prepare_nbeats_data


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


def train_gru(df, horizon, currency):
    lookback = 24
    X, y = prepare_gru_data(df, lookback=lookback, target_horizon=horizon)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    best_params = get_best_params_gru(
        df,
        lookback,
        horizon,
        currency,
        f"gru_{horizon}",
    )

    model, best_val_loss = train_gru_model(
        X_train,
        X_val,
        y_train,
        y_val,
        batch_size=best_params["batch_size"],
        hidden_size=best_params["hidden_size"],
        num_layers=best_params["num_layers"],
        dropout=best_params["dropout"],
        learning_rate=best_params["learning_rate"],
        epochs=200,
    )
    return model


def train_nbeats(df, horizon, currency):
    lookback = 24
    X, y = prepare_nbeats_data(df, lookback=lookback, target_horizon=horizon)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    best_params = get_best_params_nbeats(
        df,
        lookback,
        horizon,
        currency,
        f"nbeats_{horizon}",
    )

    model = train_nbeats_model(
        X_train,
        X_val,
        y_train,
        y_val,
        batch_size=best_params["batch_size"],
        hidden_size=best_params["hidden_size"],
        num_blocks=best_params["num_blocks"],
        learning_rate=best_params["learning_rate"],
        epochs=200,
    )
    return model


def train_all_models(df_unified, df_processed, currency, horizon):
    df48 = df_unified.copy()
    df48["close_price_1h"] = df48["close_price"].shift(-1)
    df48["close_price_24h"] = df48["close_price"].shift(-24)
    df_prepared = prepare_features(df48.copy(), standardize=False)
    target = "close_price_1h" if horizon == "1h" else "close_price_24h"
    df_prepared = df_prepared.dropna()
    X_all = df_prepared.drop(
        columns=["close_price", "close_price_1h", "close_price_24h"], errors="ignore"
    )
    selected_features = select_features_per_target(X_all, df_prepared, target)
    X = X_all[selected_features]
    y = df_prepared[target]

    model_xgb = train_xgb(X, y, currency, horizon)
    model_lgb = train_lgb(X, y, currency, horizon)
    model_cat = train_catboost(X, y, currency, horizon)
    model_gru = train_gru(df_prepared, horizon, currency)
    model_nbeats = train_nbeats(df_processed, horizon, currency)

    save_model_with_metadata(
        model_xgb,
        name=f"xgb_{horizon}",
        currency=currency,
        data={"unified": df_unified},
    )
    save_model_with_metadata(
        model_lgb,
        name=f"lgb_{horizon}",
        currency=currency,
        data={"unified": df_unified},
    )
    save_model_with_metadata(
        model_cat,
        name=f"catboost_{horizon}",
        currency=currency,
        data={"unified": df_unified},
    )
    save_model_with_metadata(
        model_gru,
        name=f"gru_{horizon}",
        currency=currency,
        data={"unified": df_unified},
        model_type="pytorch",
    )
    save_model_with_metadata(
        model_nbeats,
        name=f"nbeats_{horizon}",
        currency=currency,
        data={"unified": df_unified},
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
        df_unified = data.get("unified")
        df_processed = data.get("processed", df_unified)

        for horizon in horizons:
            train_all_models(df_unified, df_processed, currency, horizon)
