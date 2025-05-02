import os
import pandas as pd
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
from crypto_analysis.ml_models.prophet import train_prophet_model
from crypto_analysis.ml_models.stacking import train_stacking_model


def train_xgb(X, y, currency, horizon):
    print(
        f"🔍 Начинаем получение лучших параметров для XGBoost ({horizon}) для {currency}..."
    )
    best_params = get_best_params(
        XGBRegressor, get_param_grid("xgb"), X, y, currency, f"xgb_{horizon}"
    )
    print(f"⚙️ Лучшие параметры для XGBoost ({horizon}): {best_params}")
    model = XGBRegressor(
        **best_params,
        tree_method="hist",
        device="cuda",
        objective="reg:squarederror",
        eval_metric="rmse",
    )
    print(f"🚀 Запуск обучения XGBoost для {currency}, горизонт {horizon}...")
    model.fit(X, y)
    model.feature_columns = list(X.columns)
    print(f"✅ XGBoost для {currency} ({horizon}) успешно обучен!")
    return model


def train_lgb(X, y, currency, horizon):
    print(
        f"🔍 Начинаем получение лучших параметров для LightGBM ({horizon}) для {currency}..."
    )
    best_params = get_best_params(
        LGBMRegressor, get_param_grid("lgb"), X, y, currency, f"lgb_{horizon}"
    )
    print(f"⚙️ Лучшие параметры для LightGBM ({horizon}): {best_params}")
    model = LGBMRegressor(**best_params, device="gpu", objective="regression")
    print(f"🚀 Запуск обучения LightGBM для {currency}, горизонт {horizon}...")
    model.fit(X, y)
    model.feature_columns = list(X.columns)
    print(f"✅ LightGBM для {currency} ({horizon}) успешно обучен!")
    return model


def train_catboost(X, y, currency, horizon):
    print(
        f"🔍 Начинаем получение лучших параметров для CatBoost ({horizon}) для {currency}..."
    )
    best_params = get_best_params(
        CatBoostRegressor,
        get_param_grid("catboost"),
        X,
        y,
        currency,
        f"catboost_{horizon}",
    )
    print(f"⚙️ Лучшие параметры для CatBoost ({horizon}): {best_params}")
    model = CatBoostRegressor(
        **best_params, task_type="GPU", devices="0", verbose=False
    )
    print(f"🚀 Запуск обучения CatBoost для {currency}, горизонт {horizon}...")
    model.fit(X, y)
    model.feature_columns = list(X.columns)
    print(f"✅ CatBoost для {currency} ({horizon}) успешно обучен!")
    return model


def train_gru(df, horizon, currency):
    lookback = 24
    print(f"📊 Подготовка данных для GRU ({horizon}) для {currency}...")
    X, y = prepare_gru_data(df, lookback=lookback, target_horizon=horizon)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )
    print(
        f"🔍 Начинаем получение лучших параметров для GRU ({horizon}) для {currency}..."
    )
    best_params = get_best_params_gru(
        df,
        lookback,
        horizon,
        currency,
        f"gru_{horizon}",
    )
    print(f"⚙️ Лучшие параметры для GRU ({horizon}): {best_params}")
    print(f"🚀 Запуск обучения GRU для {currency}, горизонт {horizon}...")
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
        epochs=2000,
    )
    print(f"✅ GRU для {currency} ({horizon}) успешно обучен!")
    return model


def train_nbeats(df, horizon, currency):
    lookback = 24
    print(f"📊 Подготовка данных для N-BEATS ({horizon}) для {currency}...")
    X, y = prepare_nbeats_data(df, lookback=lookback, target_horizon=horizon)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )
    print(
        f"🔍 Начинаем получение лучших параметров для N-BEATS ({horizon}) для {currency}..."
    )
    best_params = get_best_params_nbeats(
        df,
        lookback,
        horizon,
        currency,
        f"nbeats_{horizon}",
    )
    print(f"⚙️ Лучшие параметры для N-BEATS ({horizon}): {best_params}")
    print(f"🚀 Запуск обучения N-BEATS для {currency}, горизонт {horizon}...")
    model = train_nbeats_model(
        X_train,
        X_val,
        y_train,
        y_val,
        batch_size=best_params["batch_size"],
        hidden_size=best_params["hidden_size"],
        num_blocks=best_params["num_blocks"],
        learning_rate=best_params["learning_rate"],
        epochs=2000,
    )
    print(f"✅ N-BEATS для {currency} ({horizon}) успешно обучен!")
    return model


def train_prophet(df, horizon, currency):
    print(f"🔍 Подготовка данных для Prophet ({horizon}) для {currency}...")
    additional_regressors = [
        "vader_compound",
        "bert_positive",
        "combined_score",
        "news_available",
    ]
    print(
        f"Тип additional_regressors: {type(additional_regressors)}, значение: {additional_regressors}"
    )
    model, rmse = train_prophet_model(df, horizon, currency, additional_regressors)
    print(f"✅ Prophet для {currency} ({horizon}) успешно обучен с RMSE: {rmse}")
    return model


def train_all_models(df_unified, df_processed, currency, horizon):
    print(f"🔥 Старт обучения всех моделей для {currency}, горизонт {horizon}...")

    df_prepared = df_unified.copy()
    target = "close_price_1h" if horizon == "1h" else "close_price_24h"
    df_prepared[target] = df_prepared["close_price"].shift(
        -1 if horizon == "1h" else -24
    )
    df_prepared = df_prepared.dropna()

    print(f"📊 Подготовка признаков для {currency}, горизонт {horizon}...")
    df_prepared = prepare_features(df_prepared.copy(), standardize=False)
    X_all = df_prepared.drop(
        columns=["close_price", "close_price_1h", "close_price_24h"], errors="ignore"
    )
    print("Колонки в X_all:", X_all.columns.tolist())
    print(f"🔧 Выбор признаков для цели {target}...")
    selected_features = select_features_per_target(X_all, df_prepared, target)
    X = X_all[selected_features]
    print("Выбранные признаки для", target, ":", selected_features)
    print("Колонки в X:", X.columns.tolist())
    if "close_price_1h" in X.columns:
        print("Предупреждение: 'close_price_1h' присутствует в X!")
    y = df_prepared[target]

    if isinstance(X, pd.Series):
        X = X.to_frame()

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )
    X_train = pd.DataFrame(X_train, columns=X.columns)
    X_val = pd.DataFrame(X_val, columns=X.columns)
    y_train = pd.Series(y_train)
    y_val = pd.Series(y_val)

    df_train = df_prepared.iloc[: len(X_train)].reset_index(drop=True)
    df_val = df_prepared.iloc[len(X_train) :].reset_index(drop=True)

    # Создание df_processed_train и df_processed_val
    df_processed_train = df_processed.iloc[: len(X_train)].reset_index(drop=True)
    df_processed_val = df_processed.iloc[len(X_train) :].reset_index(drop=True)

    if target not in df_train.columns or target not in df_val.columns:
        raise ValueError(f"Колонка '{target}' отсутствует в df_train или df_val")

    print(
        f"📊 Подготовка df_processed для N-BEATS для {currency}, горизонт {horizon}..."
    )
    df_processed = df_processed.copy()
    df_processed[target] = df_processed["close_price"].shift(
        -1 if horizon == "1h" else -24
    )
    df_processed = df_processed.dropna()
    print(f"Колонки в df_processed для N-BEATS: {df_processed.columns.tolist()}")

    print(f"1️⃣ Обучение XGBoost для {currency}, горизонт {horizon}...")
    model_xgb = train_xgb(X_train, y_train, currency, horizon)
    print(f"2️⃣ Обучение LightGBM для {currency}, горизонт {horizon}...")
    model_lgb = train_lgb(X_train, y_train, currency, horizon)
    print(f"3️⃣ Обучение CatBoost для {currency}, горизонт {horizon}...")
    model_cat = train_catboost(X_train, y_train, currency, horizon)
    print(f"4️⃣ Обучение GRU для {currency}, горизонт {horizon}...")
    model_gru = train_gru(df_processed, horizon, currency)
    print(f"5️⃣ Обучение N-BEATS для {currency}, горизонт {horizon}...")
    model_nbeats = train_nbeats(df_processed, horizon, currency)
    print(f"6️⃣ Обучение Prophet для {currency}, горизонт {horizon}...")
    model_prophet = train_prophet(df_unified, horizon, currency)

    base_models = {
        "xgb": model_xgb,
        "lgb": model_lgb,
        "catboost": model_cat,
        "gru": model_gru,
        "nbeats": model_nbeats,
        "prophet": model_prophet,
    }

    print(f"7️⃣ Обучение стекинг-модели для {currency}, горизонт {horizon}...")
    meta_model = train_stacking_model(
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
    )

    print(f"💾 Начинаем сохранение моделей для {currency}, горизонт {horizon}...")
    print(f"Сохранение XGBoost ({horizon})...")
    save_model_with_metadata(
        model_xgb,
        name=f"xgb_{horizon}",
        currency=currency,
        data={"unified": df_unified},
    )
    print(f"Сохранение LightGBM ({horizon})...")
    save_model_with_metadata(
        model_lgb,
        name=f"lgb_{horizon}",
        currency=currency,
        data={"unified": df_unified},
    )
    print(f"Сохранение CatBoost ({horizon})...")
    save_model_with_metadata(
        model_cat,
        name=f"catboost_{horizon}",
        currency=currency,
        data={"unified": df_unified},
    )
    print(f"Сохранение GRU ({horizon})...")
    save_model_with_metadata(
        model_gru,
        name=f"gru_{horizon}",
        currency=currency,
        data={"processed": df_processed},
        model_type="pytorch",
    )
    print(f"Сохранение N-BEATS ({horizon})...")
    save_model_with_metadata(
        model_nbeats,
        name=f"nbeats_{horizon}",
        currency=currency,
        data={"processed": df_processed},
        model_type="pytorch",
    )
    print(f"Сохранение Prophet ({horizon})...")
    save_model_with_metadata(
        model_prophet,
        name=f"prophet_{horizon}",
        currency=currency,
        data={"unified": df_unified},
        model_type="prophet",
    )
    print(f"Сохранение стекинг-модели ({horizon})...")
    save_model_with_metadata(
        meta_model,
        name=f"stacking_{horizon}",
        currency=currency,
        data={"unified": df_unified},
    )

    print(f"✅ Обучение и сохранение моделей для {horizon} и {currency} завершено!")


def train_and_save_models():
    print("⚙️ Загрузка конфигурации из .env...")
    load_dotenv()
    cryptopairs_env = os.getenv("CRYPTOPAIRS", "")
    allowed_pairs = [
        pair.replace("/", "_").strip()
        for pair in cryptopairs_env.split(",")
        if pair.strip()
    ]
    print("📋 Загруженные пары из CRYPTOPAIRS:", allowed_pairs)

    print("📊 Загрузка и предобработка данных по валютам...")
    data_by_currency = load_and_preprocess_data_by_currency()
    horizons = ["1h", "24h"]

    for currency, data in data_by_currency.items():
        normalized_currency = currency.replace("/", "_").strip()
        if allowed_pairs and normalized_currency not in allowed_pairs:
            print(
                f"⏩ Пропускаем {normalized_currency}, так как не входит в CRYPTOPAIRS"
            )
            continue

        print(f"\n🚀 Обучение для криптовалютной пары: {currency}")
        df_unified = data.get("unified")
        df_processed = data.get("processed", df_unified)

        for horizon in horizons:
            print(f"⏳ Начало работы с горизонтом {horizon} для {currency}...")
            train_all_models(df_unified, df_processed, currency, horizon)
