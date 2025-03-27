import os
import pandas as pd
from dotenv import load_dotenv
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
from crypto_analysis.ml_models.xgb_lgbm_catboost import (
    train_internal_stacking,
    prepare_features,
)
from crypto_analysis.ml_models.hyperparams_tuner import (
    load_and_preprocess_data_by_currency,
    get_best_params,
    get_param_grid,
    save_model_with_metadata,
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

        df_prepared = prepare_features(df.copy(), standardize=True)

        for horizon in horizons:
            target = "price_1h" if horizon == "1h" else "price_24h"

            if target == "price_1h":
                df_prepared["price_1h"] = df_prepared["close_price"].shift(-1)
            else:
                df_prepared["price_24h"] = df_prepared["close_price"].shift(-24)
            df_prepared_horizon = df_prepared.dropna()

            X = df_prepared_horizon.drop(
                columns=["close_price", "price_1h", "price_24h"], errors="ignore"
            )
            y = df_prepared_horizon[target]

            best_xgb = get_best_params(
                XGBRegressor, get_param_grid("xgb"), X, y, currency, f"xgb_{horizon}"
            )
            best_lgb = get_best_params(
                LGBMRegressor, get_param_grid("lgb"), X, y, currency, f"lgb_{horizon}"
            )
            best_cat = get_best_params(
                CatBoostRegressor,
                get_param_grid("catboost"),
                X,
                y,
                currency,
                f"catboost_{horizon}",
            )

            internal_stack = train_internal_stacking(
                df_prepared_horizon,
                best_xgb,
                best_lgb,
                best_cat,
                target=target,
            )

            for model_name, model in internal_stack["base_models"].items():
                save_model_with_metadata(
                    model,
                    name=f"{model_name}_{horizon}",
                    currency=currency,
                    data=data,
                )
            save_model_with_metadata(
                internal_stack["meta_model"],
                name=f"meta_model_{horizon}",
                currency=currency,
                data=data,
            )
            print(
                f"✅ Обучение и сохранение моделей для {horizon} и {currency} завершено!"
            )
