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
from crypto_analysis.ml_models.tft import TFTWrapper
import random
import numpy as np
import torch
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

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
        **best_params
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
    model = LGBMRegressor(
        **best_params
    )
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
        **best_params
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


def train_gru(df, horizon, currency, best_params=None):
    lookback = 24
    print(f"📊 Подготовка данных для GRU ({horizon}) для {currency}...")
    transformer = DataTransformer(lookback=lookback, target_horizon=horizon)
    transformer.fit(df)
    X, y, feature_cols = transformer.make_gru_data(df)

    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )
    print(
        f"🔍 Начинаем получение лучших параметров для GRU ({horizon}) для {currency}..."
    )
    if best_params:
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
    else:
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
            epochs=2000,
        )
    print(f"✅ GRU для {currency} ({horizon}) успешно обучен!")
    return model


def train_nbeats(df, horizon, currency, best_params=None):
    lookback = 24
    print(f"📊 Подготовка данных для N-BEATS ({horizon}) для {currency}...")
    transformer = DataTransformer(lookback=lookback, target_horizon=horizon)
    transformer.fit(df)
    X, y, feature_cols = transformer.make_nbeats_data(df)

    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )
    print(
        f"🔍 Начинаем получение лучших параметров для N-BEATS ({horizon}) для {currency}..."
    )
    if best_params:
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
    else:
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
            epochs=2000,
        )
    print(f"✅ N-BEATS для {currency} ({horizon}) успешно обучен!")
    return model


def train_all_models(
    df_unified, df_processed, currency, horizon, ab_test_features=False
):
    print(f"🔥 Старт обучения всех моделей для {currency}, горизонт {horizon}...")

    target = "close_price_1h" if horizon == "1h" else "close_price_24h"
    df_raw = df_unified.copy()
    df_raw[target] = df_raw["close_price"].shift(-1 if horizon == "1h" else -24)
    df_raw = df_raw.dropna()

    df_processed_raw = df_processed.copy()
    df_processed_raw[target] = df_processed_raw["close_price"].shift(-1 if horizon == "1h" else -24)
    df_processed_raw = df_processed_raw.dropna()

    holdout_size = int(0.1 * len(df_raw))
    if holdout_size < 1:
        holdout_size = 1
    df_train_raw = df_raw.iloc[:-holdout_size]
    df_holdout_raw = df_raw.iloc[-holdout_size:]
    df_processed_train_raw = df_processed_raw.iloc[:-holdout_size]
    df_processed_holdout_raw = df_processed_raw.iloc[-holdout_size:]

    transformer = DataTransformer(standardize=False)
    df_train = transformer.fit_transform(df_train_raw.copy())
    df_holdout = transformer.transform(df_holdout_raw.copy())

    transformer_seq = DataTransformer(lookback=24, target_horizon=horizon, standardize=True)
    df_processed_train_seq = transformer_seq.fit_transform(df_processed_train_raw.copy())
    df_processed_holdout_seq = transformer_seq.transform(df_processed_holdout_raw.copy())
    transformer_seq.save(f"models/transformer_seq_{currency}_{horizon}.joblib")

    X_all = df_train.drop(
        columns=["close_price", "close_price_1h", "close_price_24h"], errors="ignore"
    )
    y_all = df_train[[target]]
    X_holdout = df_holdout.drop(
        columns=["close_price", "close_price_1h", "close_price_24h"], errors="ignore"
    )
    y_holdout = df_holdout[[target]]

    if isinstance(X_all, pd.Series):
        X_all = X_all.to_frame()

    print(f"Строк в X_all: {len(X_all)}")
    print(f"Колонки в X_all: {X_all.columns.tolist()}")
    print(f"🔧 Выбор признаков для цели {target}...")

    print(f"🔍 Подбор гиперпараметров для XGBoost...")
    best_params_xgb = get_best_params(
        XGBRegressor, get_param_grid("xgb"), X_all, y_all[target], currency, f"xgb_{horizon}"
    )
    print(f"🔍 Подбор гиперпараметров для LightGBM...")
    best_params_lgb = get_best_params(
        LGBMRegressor, get_param_grid("lgb"), X_all, y_all[target], currency, f"lgb_{horizon}"
    )
    print(f"🔍 Подбор гиперпараметров для CatBoost...")
    best_params_cat = get_best_params(
        CatBoostRegressor, get_param_grid("catboost"), X_all, y_all[target], currency, f"catboost_{horizon}"
    )
    print(f"🔍 Подбор гиперпараметров для GRU...")
    best_params_gru = get_best_params_gru(
        df_processed_train_seq, 24, horizon, currency, f"gru_{horizon}"
    )
    print(f"🔍 Подбор гиперпараметров для N-BEATS...")
    best_params_nbeats = get_best_params_nbeats(
        df_processed_train_seq, 24, horizon, currency, f"nbeats_{horizon}"
    )

    tscv = TimeSeriesSplit(n_splits=5)
    metrics = {"xgb": [], "lgb": [], "cat": [], "gru": [], "nbeats": [], "tft": []}

    oof_preds = {name: np.full(len(X_all), np.nan) for name in ["xgb", "lgb", "catboost", "gru", "nbeats", "tft"]}
    oof_y = np.full(len(X_all), np.nan)

    for fold, (train_index, val_index) in enumerate(tscv.split(X_all)):
        print(f"\n⏳ TimeSeriesSplit Fold {fold+1}")
        df_fold_train_raw = df_train_raw.iloc[train_index]
        df_fold_val_raw = df_train_raw.iloc[val_index]
        transformer_fold = DataTransformer(standardize=False)
        df_fold_train = transformer_fold.fit_transform(df_fold_train_raw.copy())
        df_fold_val = transformer_fold.transform(df_fold_val_raw.copy())
        X_train = df_fold_train.drop(columns=["close_price", "close_price_1h", "close_price_24h"], errors="ignore")
        y_train = df_fold_train[[target]]
        X_val = df_fold_val.drop(columns=["close_price", "close_price_1h", "close_price_24h"], errors="ignore")
        y_val = df_fold_val[[target]]

        selected_features = select_features_per_target(X_train, y_train, target)
        print(f"Fold {fold+1} - выбранные признаки: {selected_features}")
        X_train_sel = X_train[selected_features]
        X_val_sel = X_val[selected_features]

        df_processed_fold_train_raw = df_processed_train_raw.iloc[train_index]
        df_processed_fold_val_raw = df_processed_train_raw.iloc[val_index]
        transformer_proc_fold = DataTransformer(lookback=24, target_horizon=horizon, standardize=True)
        df_processed_fold_train = transformer_proc_fold.fit_transform(df_processed_fold_train_raw.copy())
        df_processed_fold_val = transformer_proc_fold.transform(df_processed_fold_val_raw.copy())
        X_seq_val, y_seq_val, _ = transformer_proc_fold.make_gru_data(df_processed_fold_val)
        val_indices = df_processed_fold_val.index[transformer_proc_fold.lookback:]
        import torch
        model_gru = train_gru(df_processed_fold_train, horizon, currency, best_params=best_params_gru)
        model_device = next(model_gru.parameters()).device
        X_tensor_val = torch.tensor(X_seq_val, dtype=torch.float32).to(model_device)
        preds_gru = model_gru(X_tensor_val).detach().cpu().numpy().flatten()
        preds_gru_df = pd.DataFrame({'pred': preds_gru}, index=val_indices)
        y_gru_df = pd.DataFrame({'target': y_seq_val.flatten()}, index=val_indices)
        preds_gru_aligned, y_gru_aligned = preds_gru_df.align(y_gru_df, join='inner', axis=0)
        if len(preds_gru_aligned) == len(val_index):
            oof_preds["gru"][val_index] = preds_gru_aligned['pred'].values
        else:
            oof_preds["gru"][val_index[-len(preds_gru_aligned):]] = preds_gru_aligned['pred'].values
        rmse_gru = np.sqrt(((preds_gru_aligned['pred'] - y_gru_aligned['target']) ** 2).mean())
        print(f"Fold {fold+1} GRU RMSE: {rmse_gru:.4f}")
        metrics["gru"].append(rmse_gru)
        X_seq_val_nbeats, y_seq_val_nbeats, _ = transformer_proc_fold.make_nbeats_data(df_processed_fold_val)
        val_indices_nbeats = df_processed_fold_val.index[transformer_proc_fold.lookback:]
        model_nbeats = train_nbeats(df_processed_fold_train, horizon, currency, best_params=best_params_nbeats)
        model_device_nbeats = next(model_nbeats.parameters()).device
        X_tensor_val_nbeats = torch.tensor(X_seq_val_nbeats, dtype=torch.float32).to(model_device_nbeats)
        preds_nbeats = model_nbeats(X_tensor_val_nbeats).detach().cpu().numpy().flatten()
        preds_nbeats_df = pd.DataFrame({'pred': preds_nbeats}, index=val_indices_nbeats)
        y_nbeats_df = pd.DataFrame({'target': y_seq_val_nbeats.flatten()}, index=val_indices_nbeats)
        preds_nbeats_aligned, y_nbeats_aligned = preds_nbeats_df.align(y_nbeats_df, join='inner', axis=0)
        if len(preds_nbeats_aligned) == len(val_index):
            oof_preds["nbeats"][val_index] = preds_nbeats_aligned['pred'].values
        else:
            oof_preds["nbeats"][val_index[-len(preds_nbeats_aligned):]] = preds_nbeats_aligned['pred'].values
        rmse_nbeats = np.sqrt(((preds_nbeats_aligned['pred'] - y_nbeats_aligned['target']) ** 2).mean())
        print(f"Fold {fold+1} N-BEATS RMSE: {rmse_nbeats:.4f}")
        metrics["nbeats"].append(rmse_nbeats)
        model_xgb = XGBRegressor(**best_params_xgb)
        model_xgb.fit(X_train_sel, y_train[target])
        preds_xgb = model_xgb.predict(X_val_sel)
        oof_preds["xgb"][val_index] = preds_xgb
        rmse_xgb = ((preds_xgb - y_val[target].values.ravel()) ** 2).mean() ** 0.5
        print(f"Fold {fold+1} XGBoost RMSE: {rmse_xgb:.4f}")
        metrics["xgb"].append(rmse_xgb)
        model_lgb = LGBMRegressor(**best_params_lgb)
        model_lgb.fit(X_train_sel, y_train[target])
        preds_lgb = model_lgb.predict(X_val_sel)
        oof_preds["lgb"][val_index] = preds_lgb
        rmse_lgb = ((preds_lgb - y_val[target].values.ravel()) ** 2).mean() ** 0.5
        print(f"Fold {fold+1} LightGBM RMSE: {rmse_lgb:.4f}")
        metrics["lgb"].append(rmse_lgb)
        model_cat = CatBoostRegressor(**best_params_cat)
        model_cat.fit(X_train_sel, y_train[target])
        preds_cat = model_cat.predict(X_val_sel)
        oof_preds["catboost"][val_index] = preds_cat
        rmse_cat = ((preds_cat - y_val[target].values.ravel()) ** 2).mean() ** 0.5
        print(f"Fold {fold+1} CatBoost RMSE: {rmse_cat:.4f}")
        metrics["cat"].append(rmse_cat)

        oof_y[val_index] = y_val[target].values.ravel()

    for model_name, rmses in metrics.items():
        if rmses:
            print(f"Средний RMSE по фолдам ({model_name}): {sum(rmses)/len(rmses):.4f}")

    oof_mask = ~np.isnan(oof_y)
    oof_features_list = [oof_preds[name][oof_mask] for name in oof_preds if isinstance(oof_preds[name], np.ndarray)]
    oof_features = np.column_stack(oof_features_list)
    oof_targets = oof_y[oof_mask].ravel()

    print(f"\nОбучение финальных моделей на всех данных до holdout...")
    selected_features_final = select_features_per_target(X_all, y_all, target)
    print(f"Финальный отбор признаков: {selected_features_final}")
    X_train_final, y_train_final = X_all[selected_features_final], y_all[target]
    df_train_final = df_train.reset_index(drop=True)
    df_processed_train_final = df_processed_train_seq.reset_index(drop=True)

    model_xgb_all = XGBRegressor(**best_params_xgb)
    model_xgb_all.fit(X_train_final, y_train_final)
    model_lgb_all = LGBMRegressor(**best_params_lgb)
    model_lgb_all.fit(X_train_final, y_train_final)
    model_cat_all = CatBoostRegressor(**best_params_cat)
    model_cat_all.fit(X_train_final, y_train_final)
    transformer.save(f"models/transformer_xgb_{currency}_{horizon}.joblib")
    transformer.save(f"models/transformer_lgb_{currency}_{horizon}.joblib")
    transformer.save(f"models/transformer_catboost_{currency}_{horizon}.joblib")
    model_gru_all = train_gru(df_processed_train_final, horizon, currency, best_params=best_params_gru)
    model_nbeats_all = train_nbeats(df_processed_train_final, horizon, currency, best_params=best_params_nbeats)
    print("Обучение финальной TFT модели...")
    df_train_final_tft = df_train_final.copy()
    df_train_final_tft["series"] = currency.replace("/", "_")
    model_tft_all = TFTWrapper(epochs=30)
    model_tft_all.fit(
        df_train_final_tft, target_col=target, time_idx_col="time_idx", group_col="series"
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
    meta_model = LinearRegression()
    meta_model.fit(oof_features, oof_targets)
    print("✅ Мета-модель стекинга успешно обучена!")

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

    print(f"\n📈 Финальная оценка моделей на holdout-наборе ({holdout_size} записей):")
    X_holdout_sel = X_holdout[selected_features_final]

    preds_xgb = model_xgb_all.predict(X_holdout_sel)
    rmse_xgb = ((preds_xgb - y_holdout[target].values.ravel()) ** 2).mean() ** 0.5
    print(f"Holdout XGBoost RMSE: {rmse_xgb:.4f}")

    preds_lgb = model_lgb_all.predict(X_holdout_sel)
    rmse_lgb = ((preds_lgb - y_holdout[target].values.ravel()) ** 2).mean() ** 0.5
    print(f"Holdout LightGBM RMSE: {rmse_lgb:.4f}")

    preds_cat = model_cat_all.predict(X_holdout_sel)
    rmse_cat = ((preds_cat - y_holdout[target].values.ravel()) ** 2).mean() ** 0.5
    print(f"Holdout CatBoost RMSE: {rmse_cat:.4f}")

    X_gru_holdout, y_gru_holdout, _ = transformer_seq.make_gru_data(df_processed_holdout_seq)
    holdout_indices = df_processed_holdout_seq.index[transformer_seq.lookback:]
    import torch
    model_device = next(model_gru_all.parameters()).device
    X_tensor_gru_holdout = torch.tensor(X_gru_holdout, dtype=torch.float32).to(model_device)
    preds_gru = model_gru_all(X_tensor_gru_holdout).detach().cpu().numpy().flatten()
    preds_gru_df = pd.DataFrame({'pred': preds_gru}, index=holdout_indices)
    y_gru_df = pd.DataFrame({'target': y_gru_holdout.flatten()}, index=holdout_indices)
    preds_gru_aligned, y_gru_aligned = preds_gru_df.align(y_gru_df, join='inner', axis=0)
    rmse_gru = np.sqrt(((preds_gru_aligned['pred'] - y_gru_aligned['target']) ** 2).mean())
    print(f"Holdout GRU RMSE: {rmse_gru:.4f}")

    X_nbeats_holdout, y_nbeats_holdout, _ = transformer_seq.make_nbeats_data(df_processed_holdout_seq)
    holdout_indices_nbeats = df_processed_holdout_seq.index[transformer_seq.lookback:]
    model_device_nbeats = next(model_nbeats_all.parameters()).device
    X_tensor_nbeats_holdout = torch.tensor(X_nbeats_holdout, dtype=torch.float32).to(model_device_nbeats)
    preds_nbeats = model_nbeats_all(X_tensor_nbeats_holdout).detach().cpu().numpy().flatten()
    preds_nbeats_df = pd.DataFrame({'pred': preds_nbeats}, index=holdout_indices_nbeats)
    y_nbeats_df = pd.DataFrame({'target': y_nbeats_holdout.flatten()}, index=holdout_indices_nbeats)
    preds_nbeats_aligned, y_nbeats_aligned = preds_nbeats_df.align(y_nbeats_df, join='inner', axis=0)
    rmse_nbeats = np.sqrt(((preds_nbeats_aligned['pred'] - y_nbeats_aligned['target']) ** 2).mean())
    print(f"Holdout N-BEATS RMSE: {rmse_nbeats:.4f}")

    df_holdout_tft = df_holdout.copy()
    df_holdout_tft["series"] = currency.replace("/", "_")
    encoder_data = df_train_final_tft.iloc[-model_tft_all.max_encoder_length :]
    prediction_data = pd.concat([encoder_data, df_holdout_tft], ignore_index=True)
    preds_tft = model_tft_all.predict(prediction_data)
    preds_tft_series = pd.Series(preds_tft, index=df_holdout_tft.index[:len(preds_tft)]) if hasattr(preds_tft, '__len__') else pd.Series([preds_tft], index=[df_holdout_tft.index[-1]])
    y_tft_series = pd.Series(y_holdout[target].values.ravel()[-len(preds_tft):], index=df_holdout_tft.index[:len(preds_tft)]) if hasattr(preds_tft, '__len__') else pd.Series([y_holdout[target].values.ravel()[-1]], index=[df_holdout_tft.index[-1]])
    preds_tft_aligned, y_tft_aligned = preds_tft_series.align(y_tft_series, join='inner')
    rmse_tft = ((preds_tft_aligned - y_tft_aligned) ** 2).mean() ** 0.5
    print(f"Holdout TFT RMSE: {rmse_tft:.4f}")

    y_holdout_series = pd.Series(y_holdout[target].values.ravel(), index=X_holdout.index, name='target')
    preds_xgb_series = pd.Series(preds_xgb, index=X_holdout_sel.index, name='xgb')
    preds_lgb_series = pd.Series(preds_lgb, index=X_holdout_sel.index, name='lgb')
    preds_cat_series = pd.Series(preds_cat, index=X_holdout_sel.index, name='cat')
    preds_gru_series = pd.Series(preds_gru_aligned['pred'].values, index=preds_gru_aligned.index, name='gru')
    preds_nbeats_series = pd.Series(preds_nbeats_aligned['pred'].values, index=preds_nbeats_aligned.index, name='nbeats')
    if hasattr(preds_tft, '__len__'):
        preds_tft_series = pd.Series(preds_tft, index=preds_gru_aligned.index, name='tft')
    else:
        preds_tft_series = pd.Series([preds_tft], index=[preds_gru_aligned.index[-1]], name='tft')
    all_preds_df = pd.concat([
        preds_xgb_series,
        preds_lgb_series,
        preds_cat_series,
        preds_gru_series,
        preds_nbeats_series,
        preds_tft_series
    ], axis=1)
    final_preds_df, y_final_aligned = all_preds_df.align(y_holdout_series, join='inner', axis=0)
    final_preds_df.dropna(inplace=True)
    y_final_aligned = y_final_aligned[final_preds_df.index]
    base_holdout_preds = final_preds_df.to_numpy()
    y_stacking = y_final_aligned.to_numpy()
    preds_stacking = meta_model.predict(base_holdout_preds)
    rmse_stacking = np.sqrt(mean_squared_error(y_stacking, preds_stacking))
    print(f"Holdout Stacking RMSE (aligned): {rmse_stacking:.4f}")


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

    for currency in allowed_pairs:
        if currency not in data_by_currency:
            print(f"⏩ Пропускаем {currency}, так как нет данных для этой пары")
            continue
        data = data_by_currency[currency]
        print(f"\n🚀 Обучение для криптовалютной пары: {currency}")
        df_unified = data.get("unified")
        df_processed = data.get("processed", df_unified)

        for horizon in horizons:
            print(f"⏳ Начало работы с горизонтом {horizon} для {currency}...")
            train_all_models(df_unified, df_processed, currency, horizon)
