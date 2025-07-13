import os
import pandas as pd
import warnings
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
from crypto_analysis.ml_models.xgb_lgbm_catboost import DataTransformer
from crypto_analysis.ml_models.hyperparams_tuner import (
    load_and_preprocess_data_by_currency,
    get_best_params,
    get_param_grid,
    save_model_with_metadata,
    select_features_per_target,
    get_best_params_gru,
    get_best_params_nbeats,
)
from crypto_analysis.ml_models.gru import train_gru_model
from crypto_analysis.ml_models.n_beats import train_nbeats_model
from crypto_analysis.ml_models.stacking import train_stacking_model
from crypto_analysis.ml_models.tft import TFTWrapper
import random
import numpy as np
import torch

warnings.filterwarnings('ignore', category=RuntimeWarning, module='sklearn')
warnings.filterwarnings('ignore', category=RuntimeWarning, module='numpy')


SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_xgb(X, y, currency, horizon, use_top_features=False):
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
    if use_top_features:
        model.fit(X[top_features], y)
    print(f"✅ XGBoost для {currency} ({horizon}) успешно обучен!")
    return model


def train_lgb(X, y, currency, horizon, use_top_features=False):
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
    if use_top_features:
        model.fit(X[top_features], y)
    print(f"✅ LightGBM для {currency} ({horizon}) успешно обучен!")
    return model


def train_catboost(X, y, currency, horizon, use_top_features=False):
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
    if use_top_features:
        model.fit(X[top_features], y)
    print(f"✅ CatBoost для {currency} ({horizon}) успешно обучен!")
    return model


def train_gru(df, horizon, currency):
    lookback = 24
    print(f"📊 Подготовка данных для GRU ({horizon}) для {currency}...")
    transformer = DataTransformer(lookback=lookback, target_horizon=horizon)
    transformer.fit(df)
    X, y, feature_cols = transformer.make_gru_data(df)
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
    transformer = DataTransformer(lookback=lookback, target_horizon=horizon)
    transformer.fit(df)
    X, y, feature_cols = transformer.make_nbeats_data(df)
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


def train_all_models(
    df_unified, df_processed, currency, horizon, ab_test_features=False
):
    print(f"🔥 Старт обучения всех моделей для {currency}, горизонт {horizon}...")

    df_prepared = df_unified.copy()
    if "date" in df_prepared.columns:
        df_prepared["time_idx"] = (df_prepared["date"].astype(int) // 10**9).rank(
            method="dense"
        ).astype(int) - 1
    else:
        df_prepared["time_idx"] = np.arange(len(df_prepared))
    df_prepared["series"] = currency.replace("/", "_")
    target = "close_price_1h" if horizon == "1h" else "close_price_24h"
    df_prepared[target] = df_prepared["close_price"].shift(
        -1 if horizon == "1h" else -24
    )
    df_prepared = df_prepared.dropna()

    print(f"📊 Подготовка признаков для {currency}, горизонт {horizon}...")
    transformer = DataTransformer(standardize=False)
    df_prepared = transformer.fit_transform(df_prepared.copy())
    X_all = df_prepared.drop(
        columns=["close_price", "close_price_1h", "close_price_24h"], errors="ignore"
    )
    print("Колонки в X_all:", X_all.columns.tolist())
    print(f"🔧 Выбор признаков для цели {target}...")
    y = df_prepared[target]

    if isinstance(X_all, pd.Series):
        X_all = X_all.to_frame()

    holdout_size = int(0.1 * len(X_all))
    if holdout_size < 1:
        holdout_size = 1
    X_holdout, y_holdout = X_all.iloc[-holdout_size:], y.iloc[-holdout_size:]
    X, y = X_all.iloc[:-holdout_size], y.iloc[:-holdout_size]
    print(f"Выделено {holdout_size} записей для финального holdout-набора.")

    tscv = TimeSeriesSplit(n_splits=5)
    metrics = {"xgb": [], "lgb": [], "cat": [], "gru": [], "nbeats": [], "tft": []}

    # OOF-контейнеры для стекинга
    oof_preds = {name: np.full(len(X), np.nan) for name in ["xgb", "lgb", "catboost", "gru", "nbeats", "tft"]}
    oof_y = np.full(len(X), np.nan)

    for fold, (train_index, val_index) in enumerate(tscv.split(X)):
        print(f"\n⏳ TimeSeriesSplit Fold {fold+1}")
        X_train, X_val = X.iloc[train_index], X.iloc[val_index]
        y_train, y_val = y.iloc[train_index], y.iloc[val_index]

        # Отбор признаков только на обучающей части фолда
        selected_features = select_features_per_target(X_train, y_train, target)
        print(f"Fold {fold+1} - выбранные признаки: {selected_features}")
        X_train_sel = X_train[selected_features]
        X_val_sel = X_val[selected_features]

        df_train = df_prepared.iloc[train_index].reset_index(drop=True)
        df_val = df_prepared.iloc[val_index].reset_index(drop=True)
        df_processed_train = df_processed.iloc[train_index].reset_index(drop=True)
        df_processed_val = df_processed.iloc[val_index].reset_index(drop=True)

        # XGB
        model_xgb = train_xgb(
            X_train_sel, y_train, currency, horizon, use_top_features=ab_test_features
        )
        preds_xgb = model_xgb.predict(X_val_sel)
        oof_preds["xgb"][val_index] = preds_xgb
        rmse_xgb = ((preds_xgb - y_val) ** 2).mean() ** 0.5
        print(f"Fold {fold+1} XGBoost RMSE: {rmse_xgb:.4f}")
        metrics["xgb"].append(rmse_xgb)

        # LGB
        model_lgb = train_lgb(
            X_train_sel, y_train, currency, horizon, use_top_features=ab_test_features
        )
        preds_lgb = model_lgb.predict(X_val_sel)
        oof_preds["lgb"][val_index] = preds_lgb
        rmse_lgb = ((preds_lgb - y_val) ** 2).mean() ** 0.5
        print(f"Fold {fold+1} LightGBM RMSE: {rmse_lgb:.4f}")
        metrics["lgb"].append(rmse_lgb)

        # CatBoost
        model_cat = train_catboost(
            X_train_sel, y_train, currency, horizon, use_top_features=ab_test_features
        )
        preds_cat = model_cat.predict(X_val_sel)
        oof_preds["catboost"][val_index] = preds_cat
        rmse_cat = ((preds_cat - y_val) ** 2).mean() ** 0.5
        print(f"Fold {fold+1} CatBoost RMSE: {rmse_cat:.4f}")
        metrics["cat"].append(rmse_cat)

        # GRU
        model_gru = train_gru(df_processed_train, horizon, currency)
        transformer_gru = DataTransformer(lookback=24, target_horizon=horizon)
        transformer_gru.fit(df_processed_train)
        X_seq_val, _, feature_cols = transformer_gru.make_gru_data(df_processed_val)
        import torch
        model_device = next(model_gru.parameters()).device
        X_tensor_val = torch.tensor(X_seq_val, dtype=torch.float32).to(model_device)
        preds_gru = model_gru(X_tensor_val).detach().cpu().numpy().flatten()
        # Для GRU длина preds_gru может быть меньше, чем y_val, если prepare_gru_data режет хвост
        if len(preds_gru) == len(val_index):
            oof_preds["gru"][val_index] = preds_gru
        else:
            oof_preds["gru"][val_index[-len(preds_gru):]] = preds_gru
        y_val_gru = y_val[-len(preds_gru) :] if len(preds_gru) < len(y_val) else y_val
        rmse_gru = ((preds_gru - y_val_gru) ** 2).mean() ** 0.5
        print(f"Fold {fold+1} GRU RMSE: {rmse_gru:.4f}")
        metrics["gru"].append(rmse_gru)

        # NBEATS
        model_nbeats = train_nbeats(df_processed_train, horizon, currency)
        transformer_nbeats = DataTransformer(lookback=24, target_horizon=horizon)
        transformer_nbeats.fit(df_processed_train)
        X_seq_val_nbeats, _, feature_cols_nbeats = transformer_nbeats.make_nbeats_data(df_processed_val)
        model_device_nbeats = next(model_nbeats.parameters()).device
        X_tensor_val_nbeats = torch.tensor(X_seq_val_nbeats, dtype=torch.float32).to(
            model_device_nbeats
        )
        preds_nbeats = (
            model_nbeats(X_tensor_val_nbeats).detach().cpu().numpy().flatten()
        )
        if len(preds_nbeats) == len(val_index):
            oof_preds["nbeats"][val_index] = preds_nbeats
        else:
            oof_preds["nbeats"][val_index[-len(preds_nbeats):]] = preds_nbeats
        y_val_nbeats = (
            y_val[-len(preds_nbeats) :] if len(preds_nbeats) < len(y_val) else y_val
        )
        rmse_nbeats = ((preds_nbeats - y_val_nbeats) ** 2).mean() ** 0.5
        print(f"Fold {fold+1} N-BEATS RMSE: {rmse_nbeats:.4f}")
        metrics["nbeats"].append(rmse_nbeats)

        # TFT
        print("Обучение TFT...")
        model_tft = TFTWrapper(epochs=15)
        model_tft.fit(
            df_train, target_col=target, time_idx_col="time_idx", group_col="series"
        )
        encoder_data = df_train.iloc[-model_tft.max_encoder_length :]
        prediction_data = pd.concat([encoder_data, df_val], ignore_index=True)
        preds_tft = model_tft.predict(prediction_data)
        if len(preds_tft) == len(val_index):
            oof_preds["tft"][val_index] = preds_tft
        else:
            oof_preds["tft"][val_index[-len(preds_tft):]] = preds_tft
        y_val_tft = y_val[-len(preds_tft) :] if len(preds_tft) < len(y_val) else y_val
        rmse_tft = ((preds_tft - y_val_tft.values.flatten()) ** 2).mean() ** 0.5
        print(f"Fold {fold+1} TFT RMSE: {rmse_tft:.4f}")
        metrics["tft"].append(rmse_tft)

        # Сохраняем таргет для OOF
        oof_y[val_index] = y_val

    for model_name, rmses in metrics.items():
        if rmses:
            print(f"Средний RMSE по фолдам ({model_name}): {sum(rmses)/len(rmses):.4f}")

    # OOF stacking: обучаем мета-модель на OOF-признаках
    oof_mask = ~np.isnan(oof_y)
    oof_features = np.column_stack([oof_preds[name][oof_mask] for name in oof_preds])
    oof_targets = oof_y[oof_mask]

    print(f"\nОбучение финальных моделей на всех данных до holdout...")
    selected_features_final = select_features_per_target(X, y, target)
    print(f"Финальный отбор признаков: {selected_features_final}")
    X_train, y_train = X[selected_features_final], y
    df_train = df_prepared.iloc[: len(X_train)].reset_index(drop=True)
    df_processed_train = df_processed.iloc[: len(X_train)].reset_index(drop=True)

    model_xgb_all = train_xgb(
        X_train, y_train, currency, horizon, use_top_features=ab_test_features
    )
    model_lgb_all = train_lgb(
        X_train, y_train, currency, horizon, use_top_features=ab_test_features
    )
    model_cat_all = train_catboost(
        X_train, y_train, currency, horizon, use_top_features=ab_test_features
    )
    model_gru_all = train_gru(df_processed_train, horizon, currency)
    model_nbeats_all = train_nbeats(df_processed_train, horizon, currency)
    print("Обучение финальной TFT модели...")
    model_tft_all = TFTWrapper(epochs=30)
    model_tft_all.fit(
        df_train, target_col=target, time_idx_col="time_idx", group_col="series"
    )
    base_models = {
        "xgb": model_xgb_all,
        "lgb": model_lgb_all,
        "catboost": model_cat_all,
        "gru": model_gru_all,
        "nbeats": model_nbeats_all,
        "tft": model_tft_all,
    }

    print(f"6️⃣ Обучение стекинг-модели для {currency}, горизонт {horizon}...")
    meta_model = train_stacking_model(
        base_models,
        oof_features,
        None,  # X_val не нужен
        oof_targets,
        None,  # y_val не нужен
        None, None, None, None,  # df_train, df_val, df_processed_train, df_processed_val не нужны
        horizon,
    )

    print(f"💾 Начинаем сохранение моделей для {currency}, горизонт {horizon}...")
    print(f"Сохранение XGBoost ({horizon})...")
    save_model_with_metadata(
        model_xgb_all,
        name=f"xgb_{horizon}",
        currency=currency,
        data={"unified": df_unified},
    )
    print(f"Сохранение LightGBM ({horizon})...")
    save_model_with_metadata(
        model_lgb_all,
        name=f"lgb_{horizon}",
        currency=currency,
        data={"unified": df_unified},
    )
    print(f"Сохранение CatBoost ({horizon})...")
    save_model_with_metadata(
        model_cat_all,
        name=f"catboost_{horizon}",
        currency=currency,
        data={"unified": df_unified},
    )
    print(f"Сохранение GRU ({horizon})...")
    save_model_with_metadata(
        model_gru_all,
        name=f"gru_{horizon}",
        currency=currency,
        data={"processed": df_processed},
        model_type="pytorch",
    )
    print(f"Сохранение N-BEATS ({horizon})...")
    save_model_with_metadata(
        model_nbeats_all,
        name=f"nbeats_{horizon}",
        currency=currency,
        data={"processed": df_processed},
        model_type="pytorch",
    )
    print(f"Сохранение TFT ({horizon})...")
    save_model_with_metadata(
        model_tft_all,
        name=f"tft_{horizon}",
        currency=currency,
        data={"unified": df_unified},
        model_type="pytorch_forecasting",
    )
    print(f"Сохранение стекинг-модели ({horizon})...")
    save_model_with_metadata(
        meta_model,
        name=f"stacking_{horizon}",
        currency=currency,
        data={"unified": df_unified},
    )

    print(f"✅ Обучение и сохранение моделей для {horizon} и {currency} завершено!")

    # --- Holdout evaluation ---
    print(f"\n📈 Финальная оценка моделей на holdout-наборе ({holdout_size} записей):")
    X_holdout_sel = X_holdout[selected_features_final]

    preds_xgb = model_xgb_all.predict(X_holdout_sel)
    rmse_xgb = ((preds_xgb - y_holdout) ** 2).mean() ** 0.5
    print(f"Holdout XGBoost RMSE: {rmse_xgb:.4f}")

    preds_lgb = model_lgb_all.predict(X_holdout_sel)
    rmse_lgb = ((preds_lgb - y_holdout) ** 2).mean() ** 0.5
    print(f"Holdout LightGBM RMSE: {rmse_lgb:.4f}")

    preds_cat = model_cat_all.predict(X_holdout_sel)
    rmse_cat = ((preds_cat - y_holdout) ** 2).mean() ** 0.5
    print(f"Holdout CatBoost RMSE: {rmse_cat:.4f}")

    # GRU holdout
    transformer_gru = DataTransformer(lookback=24, target_horizon=horizon)
    transformer_gru.fit(df_processed_train)
    X_gru_holdout, _, _ = transformer_gru.make_gru_data(df_processed.iloc[-holdout_size:])
    import torch
    model_device = next(model_gru_all.parameters()).device
    X_tensor_gru_holdout = torch.tensor(X_gru_holdout, dtype=torch.float32).to(model_device)
    preds_gru = model_gru_all(X_tensor_gru_holdout).detach().cpu().numpy().flatten()
    y_gru_holdout = y_holdout[-len(preds_gru):] if len(preds_gru) < len(y_holdout) else y_holdout
    rmse_gru = ((preds_gru - y_gru_holdout) ** 2).mean() ** 0.5
    print(f"Holdout GRU RMSE: {rmse_gru:.4f}")

    # NBEATS holdout
    transformer_nbeats = DataTransformer(lookback=24, target_horizon=horizon)
    transformer_nbeats.fit(df_processed_train)
    X_nbeats_holdout, _, _ = transformer_nbeats.make_nbeats_data(df_processed.iloc[-holdout_size:])
    model_device_nbeats = next(model_nbeats_all.parameters()).device
    X_tensor_nbeats_holdout = torch.tensor(X_nbeats_holdout, dtype=torch.float32).to(model_device_nbeats)
    preds_nbeats = model_nbeats_all(X_tensor_nbeats_holdout).detach().cpu().numpy().flatten()
    y_nbeats_holdout = y_holdout[-len(preds_nbeats):] if len(preds_nbeats) < len(y_holdout) else y_holdout
    rmse_nbeats = ((preds_nbeats - y_nbeats_holdout) ** 2).mean() ** 0.5
    print(f"Holdout N-BEATS RMSE: {rmse_nbeats:.4f}")

    # TFT holdout
    df_holdout = df_prepared.iloc[-holdout_size:].reset_index(drop=True)
    encoder_data = df_train.iloc[-model_tft_all.max_encoder_length :]
    prediction_data = pd.concat([encoder_data, df_holdout], ignore_index=True)
    preds_tft = model_tft_all.predict(prediction_data)
    y_tft_holdout = y_holdout[-len(preds_tft):] if len(preds_tft) < len(y_holdout) else y_holdout
    rmse_tft = ((preds_tft - y_tft_holdout.values.flatten()) ** 2).mean() ** 0.5
    print(f"Holdout TFT RMSE: {rmse_tft:.4f}")

    # Stacking holdout
    base_holdout_preds = np.column_stack([
        preds_xgb,
        preds_lgb,
        preds_cat,
        preds_gru[-len(y_holdout):],
        preds_nbeats[-len(y_holdout):],
        preds_tft[-len(y_holdout):] if hasattr(preds_tft, '__len__') else preds_tft
    ])
    preds_stacking = meta_model.predict(base_holdout_preds)
    rmse_stacking = ((preds_stacking - y_holdout) ** 2).mean() ** 0.5
    print(f"Holdout Stacking RMSE: {rmse_stacking:.4f}")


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
