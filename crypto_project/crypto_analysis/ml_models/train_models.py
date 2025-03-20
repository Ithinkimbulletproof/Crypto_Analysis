import os
import xgboost as xgb
import lightgbm as lgb
from dotenv import load_dotenv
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
        df = df.drop(
            columns=["cryptocurrency", "news_hour", "entities"], errors="ignore"
        )

        df_prepared = prepare_features(df)
        df_prepared["price_1h"] = df_prepared["lag_1h"]
        df_prepared["price_24h"] = df_prepared["lag_24h"]
        X = df_prepared.drop(
            columns=["close_price", "price_1h", "price_24h", "date"], errors="ignore"
        )
        y = df_prepared["close_price"]

        for horizon in horizons:
            params_file_xgb = os.path.join(
                "models", f"best_params_xgb_{horizon}_{currency}.json"
            )
            params_file_lgb = os.path.join(
                "models", f"best_params_lgb_{horizon}_{currency}.json"
            )
            params_file_cat = os.path.join(
                "models", f"best_params_cat_{horizon}_{currency}.json"
            )

            best_params_xgb = get_best_params(
                xgb.XGBRegressor(),
                get_param_grid("xgb"),
                X,
                y,
                params_file_xgb,
                f"XGBoost_{horizon}_{currency}",
                cv=25,
            )
            best_params_lgb = get_best_params(
                lgb.LGBMRegressor(),
                get_param_grid("lgb"),
                X,
                y,
                params_file_lgb,
                f"LightGBM_{horizon}_{currency}",
                cv=25,
            )
            best_params_cat = get_best_params(
                CatBoostRegressor(verbose=False),
                get_param_grid("catboost"),
                X,
                y,
                params_file_cat,
                f"CatBoost_{horizon}_{currency}",
                cv=25,
            )

            internal_stack = train_internal_stacking(
                df,
                best_params_xgb,
                best_params_lgb,
                best_params_cat,
                target="close_price",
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
