import os
import pandas as pd
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split
from sklearn.model_selection import TimeSeriesSplit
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
import random
import numpy as np
import torch


SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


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
        reg_alpha=0.5,
        reg_lambda=1.0,
    )
    print(f"🚀 Запуск обучения XGBoost для {currency}, горизонт {horizon}...")
    model.fit(X, y)
    importances = model.feature_importances_
    top_idx = np.argsort(importances)[-20:]
    top_features = X.columns[top_idx]
    model.fit(X[top_features], y)
    model.top_features = list(top_features)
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
    importances = model.feature_importances_
    top_idx = np.argsort(importances)[-20:]
    top_features = X.columns[top_idx]
    model.fit(X[top_features], y)
    model.top_features = list(top_features)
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
    importances = model.feature_importances_
    top_idx = np.argsort(importances)[-20:]
    top_features = X.columns[top_idx]
    model.fit(X[top_features], y)
    model.top_features = list(top_features)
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

    holdout_size = int(0.1 * len(X))
    if holdout_size < 1:
        holdout_size = 1
    X_holdout, y_holdout = X.iloc[-holdout_size:], y.iloc[-holdout_size:]
    X, y = X.iloc[:-holdout_size], y.iloc[:-holdout_size]
    print(f"Выделено {holdout_size} записей для финального holdout-набора.")

    tscv = TimeSeriesSplit(n_splits=5)
    metrics = {"xgb": [], "lgb": [], "cat": [], "gru": [], "nbeats": [], "prophet": []}
    for fold, (train_index, val_index) in enumerate(tscv.split(X)):
        print(f"\n⏳ TimeSeriesSplit Fold {fold+1}")
        X_train, X_val = X.iloc[train_index], X.iloc[val_index]
        y_train, y_val = y.iloc[train_index], y.iloc[val_index]

        df_train = df_prepared.iloc[train_index].reset_index(drop=True)
        df_val = df_prepared.iloc[val_index].reset_index(drop=True)
        df_processed_train = df_processed.iloc[train_index].reset_index(drop=True)
        df_processed_val = df_processed.iloc[val_index].reset_index(drop=True)

        model_xgb = train_xgb(X_train, y_train, currency, horizon)
        preds_xgb = model_xgb.predict(X_val)
        rmse_xgb = ((preds_xgb - y_val) ** 2).mean() ** 0.5
        print(f"Fold {fold+1} XGBoost RMSE: {rmse_xgb:.4f}")
        metrics["xgb"].append(rmse_xgb)

        model_lgb = train_lgb(X_train, y_train, currency, horizon)
        preds_lgb = model_lgb.predict(X_val)
        rmse_lgb = ((preds_lgb - y_val) ** 2).mean() ** 0.5
        print(f"Fold {fold+1} LightGBM RMSE: {rmse_lgb:.4f}")
        metrics["lgb"].append(rmse_lgb)

        model_cat = train_catboost(X_train, y_train, currency, horizon)
        preds_cat = model_cat.predict(X_val)
        rmse_cat = ((preds_cat - y_val) ** 2).mean() ** 0.5
        print(f"Fold {fold+1} CatBoost RMSE: {rmse_cat:.4f}")
        metrics["cat"].append(rmse_cat)

        model_gru = train_gru(df_processed_train, horizon, currency)
        X_seq_val, _ = prepare_gru_data(
            df_processed_val, lookback=24, target_horizon=horizon
        )
        import torch

        model_device = next(model_gru.parameters()).device
        X_tensor_val = torch.tensor(X_seq_val, dtype=torch.float32).to(model_device)
        preds_gru = model_gru(X_tensor_val).detach().cpu().numpy().flatten()
        y_val_gru = y_val[-len(preds_gru) :] if len(preds_gru) < len(y_val) else y_val
        rmse_gru = ((preds_gru - y_val_gru) ** 2).mean() ** 0.5
        print(f"Fold {fold+1} GRU RMSE: {rmse_gru:.4f}")
        metrics["gru"].append(rmse_gru)

        model_nbeats = train_nbeats(df_processed_train, horizon, currency)
        X_seq_val_nbeats, _ = prepare_nbeats_data(
            df_processed_val, lookback=24, target_horizon=horizon
        )
        model_device_nbeats = next(model_nbeats.parameters()).device
        X_tensor_val_nbeats = torch.tensor(X_seq_val_nbeats, dtype=torch.float32).to(
            model_device_nbeats
        )
        preds_nbeats = (
            model_nbeats(X_tensor_val_nbeats).detach().cpu().numpy().flatten()
        )
        y_val_nbeats = (
            y_val[-len(preds_nbeats) :] if len(preds_nbeats) < len(y_val) else y_val
        )
        rmse_nbeats = ((preds_nbeats - y_val_nbeats) ** 2).mean() ** 0.5
        print(f"Fold {fold+1} N-BEATS RMSE: {rmse_nbeats:.4f}")
        metrics["nbeats"].append(rmse_nbeats)

        model_prophet = train_prophet(df_train, horizon, currency)
        if "date_numeric" in df_val.columns:
            import pandas as pd

            df_prophet_val = pd.DataFrame(
                {"ds": pd.to_datetime(df_val["date_numeric"], unit="s")}
            )
            additional_regressors = [
                "vader_compound",
                "bert_positive",
                "combined_score",
                "news_available",
            ]
            for reg in additional_regressors:
                if reg in df_val.columns:
                    df_prophet_val[reg] = df_val[reg]
            forecast = model_prophet.predict(df_prophet_val)
            preds_prophet = forecast["yhat"].values
            y_val_prophet = (
                y_val[-len(preds_prophet) :]
                if len(preds_prophet) < len(y_val)
                else y_val
            )
            rmse_prophet = ((preds_prophet - y_val_prophet) ** 2).mean() ** 0.5
            print(f"Fold {fold+1} Prophet RMSE: {rmse_prophet:.4f}")
            metrics["prophet"].append(rmse_prophet)
        else:
            print(f"Fold {fold+1} Prophet: нет date_numeric в df_val")

    for model_name, rmses in metrics.items():
        if rmses:
            print(f"Средний RMSE по фолдам ({model_name}): {sum(rmses)/len(rmses):.4f}")

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )
    X_train = pd.DataFrame(X_train, columns=X.columns)
    X_val = pd.DataFrame(X_val, columns=X.columns)
    y_train = pd.Series(y_train)
    y_val = pd.Series(y_val)

    df_train = df_prepared.iloc[: len(X_train)].reset_index(drop=True)
    df_val = df_prepared.iloc[len(X_train) : len(X_train) + len(X_val)].reset_index(
        drop=True
    )

    df_processed_train = df_processed.iloc[: len(X_train)].reset_index(drop=True)
    df_processed_val = df_processed.iloc[
        len(X_train) : len(X_train) + len(X_val)
    ].reset_index(drop=True)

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

    print(f"\n📈 Финальная оценка моделей на holdout-наборе ({holdout_size} записей):")
    preds_xgb = model_xgb.predict(X_holdout)
    rmse_xgb = ((preds_xgb - y_holdout) ** 2).mean() ** 0.5
    print(f"Holdout XGBoost RMSE: {rmse_xgb:.4f}")
    preds_lgb = model_lgb.predict(X_holdout)
    rmse_lgb = ((preds_lgb - y_holdout) ** 2).mean() ** 0.5
    print(f"Holdout LightGBM RMSE: {rmse_lgb:.4f}")
    preds_cat = model_cat.predict(X_holdout)
    rmse_cat = ((preds_cat - y_holdout) ** 2).mean() ** 0.5
    print(f"Holdout CatBoost RMSE: {rmse_cat:.4f}")

    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    X_std = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)
    model_xgb_std = train_xgb(X_std, y, currency, horizon)
    preds_xgb_std = model_xgb_std.predict(scaler.transform(X_holdout))
    rmse_xgb_std = ((preds_xgb_std - y_holdout) ** 2).mean() ** 0.5
    print(f"Holdout XGBoost (std) RMSE: {rmse_xgb_std:.4f}")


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
