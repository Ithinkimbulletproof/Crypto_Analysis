import os
from dotenv import load_dotenv
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
from crypto_analysis.ml_models.xgb_lgbm_catboost import (
    prepare_features,
)
from crypto_analysis.ml_models.hyperparams_tuner import (
    load_and_preprocess_data_by_currency,
    get_best_params,
    get_param_grid,
    save_model_with_metadata,
    select_features_per_target,
)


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

        print(f"\n🚀 Обучение для криптовалютных пар: {currency}")
        df = data["unified"]

        df_prepared = prepare_features(df.copy(), standardize=False)

        for horizon in horizons:
            target = "price_1h" if horizon == "1h" else "price_24h"

            if target == "price_1h":
                df_prepared["price_1h"] = df_prepared["close_price"].shift(-1)
            else:
                df_prepared["price_24h"] = df_prepared["close_price"].shift(-24)
            df_prepared_horizon = df_prepared.dropna()

            X_all = df_prepared_horizon.drop(
                columns=["close_price", "price_1h", "price_24h"], errors="ignore"
            )
            selected_features = select_features_per_target(
                X_all, df_prepared_horizon, target
            )
            X = X_all[selected_features]
            y = df_prepared_horizon[target]

            best_xgb_params = get_best_params(
                XGBRegressor, get_param_grid("xgb"), X, y, currency, f"xgb_{horizon}"
            )
            model_xgb = XGBRegressor(
                **best_xgb_params,
                tree_method="hist",
                device="cuda",
                objective="reg:squarederror",
                eval_metric="rmse",
            )
            model_xgb.fit(X, y)
            save_model_with_metadata(
                model_xgb,
                name=f"xgb_{horizon}",
                currency=currency,
                data=data,
            )

            best_lgb_params = get_best_params(
                LGBMRegressor, get_param_grid("lgb"), X, y, currency, f"lgb_{horizon}"
            )
            model_lgb = LGBMRegressor(
                **best_lgb_params, device="gpu", objective="regression"
            )
            model_lgb.fit(X, y)
            save_model_with_metadata(
                model_lgb,
                name=f"lgb_{horizon}",
                currency=currency,
                data=data,
            )

            best_cat_params = get_best_params(
                CatBoostRegressor,
                get_param_grid("catboost"),
                X,
                y,
                currency,
                f"catboost_{horizon}",
            )
            model_cat = CatBoostRegressor(
                **best_cat_params, task_type="GPU", devices="0", verbose=False
            )
            model_cat.fit(X, y)
            save_model_with_metadata(
                model_cat,
                name=f"catboost_{horizon}",
                currency=currency,
                data=data,
            )

            print(
                f"✅ Обучение и сохранение моделей для {horizon} и {currency} завершено!"
            )
