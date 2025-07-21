import pandas as pd
import warnings
from sklearn.model_selection import train_test_split
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from crypto_analysis.ml_models.xgb_lgbm_catboost import DataTransformer
from crypto_analysis.ml_models.hyperparams_tuner import (
    get_best_params,
    get_param_grid,
    save_model_with_metadata,
    select_features_per_target,
    get_best_params_gru,
    get_best_params_nbeats,
)
from crypto_analysis.ml_models.gru_nbeats_tft import train_gru_model, train_nbeats_model, TFTWrapper
import random
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, confusion_matrix, recall_score, roc_auc_score
from scipy.special import softmax

warnings.filterwarnings("ignore", category=RuntimeWarning, module="sklearn")
warnings.filterwarnings("ignore", category=RuntimeWarning, module="numpy")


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
        XGBClassifier, get_param_grid("xgb"), X, y, currency, f"xgb_{horizon}"
    )
    print(f"⚙️ Лучшие параметры для XGBoost ({horizon}): {best_params}")
    model = XGBClassifier(**best_params)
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
        LGBMClassifier, get_param_grid("lgb"), X, y, currency, f"lgb_{horizon}"
    )
    print(f"⚙️ Лучшие параметры для LightGBM ({horizon}): {best_params}")
    model = LGBMClassifier(**best_params)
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
        CatBoostClassifier,
        get_param_grid("catboost"),
        X,
        y,
        currency,
        f"catboost_{horizon}",
    )
    print(f"⚙️ Лучшие параметры для CatBoost ({horizon}): {best_params}")
    model = CatBoostClassifier(**best_params)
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

    horizon_shift = -1 if horizon == "1h" else -24
    df_raw = df_unified.copy()
    future_price = df_raw["close_price"].shift(horizon_shift)
    price_change_pct = (future_price - df_raw["close_price"]) / df_raw["close_price"]
    threshold = 0.005
    conditions = [price_change_pct > threshold, price_change_pct < -threshold]
    choices = [1, -1]
    df_raw["target"] = np.select(conditions, choices, default=0)
    df_raw = df_raw.dropna(subset=["target"])
    target = "target"

    df_processed_raw = df_processed.copy()
    future_price_proc = df_processed_raw["close_price"].shift(horizon_shift)
    price_change_pct_proc = (
        future_price_proc - df_processed_raw["close_price"]
    ) / df_processed_raw["close_price"]
    df_processed_raw["target"] = np.select(conditions, choices, default=0)
    df_processed_raw = df_processed_raw.dropna(subset=["target"])

    holdout_size = max(int(0.15 * len(df_raw)), 200)
    if holdout_size >= len(df_raw):
        holdout_size = int(0.1 * len(df_raw))
        print(f"Warning: Not enough data for holdout size. Falling back to 10% ({holdout_size} samples).")

    df_train_raw = df_raw.iloc[:-holdout_size]
    df_holdout_raw = df_raw.iloc[-holdout_size:]
    df_processed_train_raw = df_processed_raw.iloc[:-holdout_size]
    df_processed_holdout_raw = df_processed_raw.iloc[-holdout_size:]

    MIN_DATA_POINTS_FOR_NN = 5000
    train_nn_models = True
    if len(df_train_raw) < MIN_DATA_POINTS_FOR_NN:
        print(f"Предупреждение: для {currency} недостаточно данных ({len(df_train_raw)} записей). Нейросетевые модели будут пропущены.")
        train_nn_models = False

    transformer = DataTransformer(standardize=False)
    df_train = transformer.fit_transform(df_train_raw.copy())
    df_holdout = transformer.transform(df_holdout_raw.copy())

    transformer_seq = DataTransformer(
        lookback=24, target_horizon=horizon, standardize=True
    )
    df_processed_train_seq = transformer_seq.fit_transform(
        df_processed_train_raw.copy()
    )
    df_processed_holdout_seq = transformer_seq.transform(
        df_processed_holdout_raw.copy()
    )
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
        XGBClassifier,
        get_param_grid("xgb"),
        X_all,
        y_all[target],
        currency,
        f"xgb_{horizon}",
    )
    print(f"🔍 Подбор гиперпараметров для LightGBM...")
    best_params_lgb = get_best_params(
        LGBMClassifier,
        get_param_grid("lgb"),
        X_all,
        y_all[target],
        currency,
        f"lgb_{horizon}",
    )
    print(f"🔍 Подбор гиперпараметров для CatBoost...")
    best_params_cat = get_best_params(
        CatBoostClassifier,
        get_param_grid("catboost"),
        X_all,
        y_all[target],
        currency,
        f"catboost_{horizon}",
    )
    if train_nn_models:
        print(f"🔍 Подбор гиперпараметров для GRU...")
        best_params_gru = get_best_params_gru(
            df_processed_train_seq, 24, horizon, currency, f"gru_{horizon}"
        )
        print(f"🔍 Подбор гиперпараметров для N-BEATS...")
        best_params_nbeats = get_best_params_nbeats(
            df_processed_train_seq, 24, horizon, currency, f"nbeats_{horizon}"
        )
    else:
        best_params_gru = None
        best_params_nbeats = None


    tscv = TimeSeriesSplit(n_splits=5)
    metrics = {"xgb": [], "lgb": [], "cat": []}
    if train_nn_models:
        metrics.update({"gru": [], "nbeats": [], "tft": []})


    oof_preds_models = ["xgb", "lgb", "catboost"]
    if train_nn_models:
        oof_preds_models.extend(["gru", "nbeats", "tft"])
    oof_preds = {
        name: np.full((len(X_all), 3), np.nan)
        for name in oof_preds_models
    }
    oof_y = np.full(len(X_all), np.nan)

    for fold, (train_index, val_index) in enumerate(tscv.split(X_all)):
        print(f"\n⏳ TimeSeriesSplit Fold {fold+1}")
        df_fold_train_raw = df_train_raw.iloc[train_index]
        df_fold_val_raw = df_train_raw.iloc[val_index]
        transformer_fold = DataTransformer(standardize=False)
        df_fold_train = transformer_fold.fit_transform(df_fold_train_raw.copy())
        df_fold_val = transformer_fold.transform(df_fold_val_raw.copy())
        X_train = df_fold_train.drop(
            columns=["close_price", "close_price_1h", "close_price_24h"],
            errors="ignore",
        )
        y_train = df_fold_train[[target]]
        X_val = df_fold_val.drop(
            columns=["close_price", "close_price_1h", "close_price_24h"],
            errors="ignore",
        )
        y_val = df_fold_val[[target]]

        selected_features = select_features_per_target(X_train, y_train, target)
        print(f"Fold {fold+1} - выбранные признаки: {selected_features}")
        X_train_sel = X_train[selected_features]
        X_val_sel = X_val[selected_features]

        df_processed_fold_train_raw = df_processed_train_raw.iloc[train_index]
        df_processed_fold_val_raw = df_processed_train_raw.iloc[val_index]
        transformer_proc_fold = DataTransformer(
            lookback=24, target_horizon=horizon, standardize=True
        )
        df_processed_fold_train = transformer_proc_fold.fit_transform(
            df_processed_fold_train_raw.copy()
        )
        df_processed_fold_val = transformer_proc_fold.transform(
            df_processed_fold_val_raw.copy()
        )
        X_seq_val, y_seq_val, _ = transformer_proc_fold.make_gru_data(
            df_processed_fold_val
        )
        val_indices = df_processed_fold_val.index[transformer_proc_fold.lookback :]

        def train_and_evaluate_tree_fold(model_name, model_class, params, X_train, y_train, X_val, y_val):
            model = model_class(**params)
            model.fit(X_train, y_train)
            proba = model.predict_proba(X_val)
            preds = np.argmax(proba, axis=1)
            f1 = f1_score(y_val, preds, average="weighted")
            precision = precision_score(y_val, preds, average="weighted")
            recall = recall_score(y_val, preds, average="weighted")
            print(f"Fold results for {model_name}: F1={f1:.4f}, Precision={precision:.4f}, Recall={recall:.4f}")
            print("Confusion Matrix for", model_name)
            print(confusion_matrix(y_val, preds))
            return proba, f1

        def train_and_evaluate_gru_fold(model, X_val, y_val):
            import torch
            logits = model(torch.tensor(X_val, dtype=torch.float32).to(next(model.parameters()).device)).detach().cpu().numpy()
            proba = torch.softmax(torch.tensor(logits), dim=1).numpy()
            preds = np.argmax(proba, axis=1)
            f1 = f1_score(y_val, preds, average="weighted")
            precision = precision_score(y_val, preds, average="weighted")
            recall = recall_score(y_val, preds, average="weighted")
            print(f"Fold results for GRU: F1={f1:.4f}, Precision={precision:.4f}, Recall={recall:.4f}")
            print("Confusion Matrix for GRU")
            print(confusion_matrix(y_val[:len(preds)].astype(int), preds.astype(int)))
            return proba, f1

        def train_and_evaluate_nbeats_fold(model, X_val, y_val):
            import torch
            logits = model(torch.tensor(X_val, dtype=torch.float32).to(next(model.parameters()).device)).detach().cpu().numpy()
            proba = torch.softmax(torch.tensor(logits), dim=1).numpy()
            preds = np.argmax(proba, axis=1)
            f1 = f1_score(y_val, preds, average="weighted")
            precision = precision_score(y_val, preds, average="weighted")
            recall = recall_score(y_val, preds, average="weighted")
            print(f"Fold results for N-BEATS: F1={f1:.4f}, Precision={precision:.4f}, Recall={recall:.4f}")
            print("Confusion Matrix for N-BEATS")
            print(confusion_matrix(y_val[:len(preds)].astype(int), preds.astype(int)))
            return proba, f1

        def train_and_evaluate_tft_fold(tft_model, df_val, y_val):
            import torch
            preds_tft = tft_model.predict(df_val)
            if preds_tft.ndim == 1 or (hasattr(preds_tft, 'shape') and preds_tft.shape[1] == 1):
                proba = torch.softmax(torch.tensor(preds_tft), dim=-1).numpy()
            else:
                proba = preds_tft
            preds = np.argmax(proba, axis=1)
            f1 = f1_score(y_val, preds, average="weighted")
            precision = precision_score(y_val, preds, average="weighted")
            recall = recall_score(y_val, preds, average="weighted")
            print(f"Fold results for TFT: F1={f1:.4f}, Precision={precision:.4f}, Recall={recall:.4f}")
            print("Confusion Matrix for TFT")
            print(confusion_matrix(y_val[:len(preds)].astype(int), preds.astype(int)))
            return proba, f1

        # XGB
        proba_xgb, f1_xgb = train_and_evaluate_tree_fold(
            "XGB", XGBClassifier, best_params_xgb, X_train_sel, y_train[target], X_val_sel, y_val[target])
        oof_preds["xgb"][val_index, :] = proba_xgb
        metrics["xgb"].append(f1_xgb)
        # LGB
        proba_lgb, f1_lgb = train_and_evaluate_tree_fold(
            "LGB", LGBMClassifier, best_params_lgb, X_train_sel, y_train[target], X_val_sel, y_val[target])
        oof_preds["lgb"][val_index, :] = proba_lgb
        metrics["lgb"].append(f1_lgb)
        # CatBoost
        proba_cat, f1_cat = train_and_evaluate_tree_fold(
            "CatBoost", CatBoostClassifier, best_params_cat, X_train_sel, y_train[target], X_val_sel, y_val[target])
        oof_preds["catboost"][val_index, :] = proba_cat
        metrics["cat"].append(f1_cat)

        if train_nn_models:
            # GRU
            model_gru = train_gru(
                df_processed_fold_train, horizon, currency, best_params=best_params_gru
            )
            proba_gru, f1_gru = train_and_evaluate_gru_fold(
                model_gru, X_seq_val, y_seq_val.flatten())
            if proba_gru.shape[0] == len(val_index):
                oof_preds["gru"][val_index, :] = proba_gru
            else:
                min_len = min(proba_gru.shape[0], len(val_index))
                oof_preds["gru"][val_index[-min_len:], :] = proba_gru[-min_len:]
            metrics["gru"].append(f1_gru)
            # N-BEATS
            X_seq_nbeats, y_seq_nbeats, _ = transformer_proc_fold.make_nbeats_data(df_processed_fold_val)
            model_nbeats = train_nbeats(
                df_processed_fold_train, horizon, currency, best_params=best_params_nbeats
            )
            proba_nbeats, f1_nbeats = train_and_evaluate_nbeats_fold(
                model_nbeats, X_seq_nbeats, y_seq_nbeats.flatten())
            if proba_nbeats.shape[0] == len(val_index):
                oof_preds["nbeats"][val_index, :] = proba_nbeats
            else:
                min_len = min(proba_nbeats.shape[0], len(val_index))
                oof_preds["nbeats"][val_index[-min_len:], :] = proba_nbeats[-min_len:]
            metrics["nbeats"].append(f1_nbeats)
            # TFT
            df_fold_train_tft = df_fold_train.copy()
            df_fold_val_tft = df_fold_val.copy()
            df_fold_train_tft["series"] = currency.replace("/", "_")
            df_fold_val_tft["series"] = currency.replace("/", "_")
            if "time_idx" not in df_fold_train_tft.columns:
                df_fold_train_tft["time_idx"] = np.arange(len(df_fold_train_tft))
            if "time_idx" not in df_fold_val_tft.columns:
                df_fold_val_tft["time_idx"] = np.arange(len(df_fold_val_tft))
            tft_model = TFTWrapper(epochs=10)
            tft_model.fit(
                df_fold_train_tft,
                target_col=target,
                time_idx_col="time_idx",
                group_col="series",
            )
            proba_tft, f1_tft = train_and_evaluate_tft_fold(
                tft_model, df_fold_val_tft, y_val[target].values)
            if proba_tft.shape[0] == len(val_index):
                oof_preds["tft"][val_index, :] = proba_tft
            else:
                min_len = min(proba_tft.shape[0], len(val_index))
                oof_preds["tft"][val_index[-min_len:], :] = proba_tft[-min_len:]
            metrics["tft"].append(f1_tft)
        oof_y[val_index] = y_val[target].values.ravel()

    for model_name, f1s in metrics.items():
        if f1s:
            print(f"Средний F1-score по фолдам ({model_name}): {sum(f1s)/len(f1s):.4f}")

    oof_mask = ~np.isnan(oof_y)
    oof_features_list = []
    for name in oof_preds:
        if isinstance(oof_preds[name], np.ndarray):
            oof_features_list.append(oof_preds[name][oof_mask, :])
    oof_features = np.hstack(oof_features_list)
    oof_targets = oof_y[oof_mask].ravel()

    print(f"\nОбучение финальных моделей на всех данных до holdout...")
    selected_features_final = select_features_per_target(X_all, y_all, target)
    print(f"Финальный отбор признаков: {selected_features_final}")
    X_train_final, y_train_final = X_all[selected_features_final], y_all[target]
    df_train_final = df_train.reset_index(drop=True)
    df_processed_train_final = df_processed_train_seq.reset_index(drop=True)

    model_xgb_all = XGBClassifier(**best_params_xgb)
    model_xgb_all.fit(X_train_final, y_train_final)
    model_lgb_all = LGBMClassifier(**best_params_lgb)
    model_lgb_all.fit(X_train_final, y_train_final)
    model_cat_all = CatBoostClassifier(**best_params_cat)
    model_cat_all.fit(X_train_final, y_train_final)
    transformer.save(f"models/transformer_xgb_{currency}_{horizon}.joblib")
    transformer.save(f"models/transformer_lgb_{currency}_{horizon}.joblib")
    transformer.save(f"models/transformer_catboost_{currency}_{horizon}.joblib")
    
    base_models = {
        "xgb": model_xgb_all,
        "lgb": model_lgb_all,
        "catboost": model_cat_all,
    }
    
    if train_nn_models:
        model_gru_all = train_gru(
            df_processed_train_final, horizon, currency, best_params=best_params_gru
        )
        model_nbeats_all = train_nbeats(
            df_processed_train_final, horizon, currency, best_params=best_params_nbeats
        )
        print("Обучение финальной TFT модели...")
        df_train_final_tft = df_train_final.copy()
        df_train_final_tft["series"] = currency.replace("/", "_")
        model_tft_all = TFTWrapper(epochs=30)
        model_tft_all.fit(
            df_train_final_tft,
            target_col=target,
            time_idx_col="time_idx",
            group_col="series",
        )
        base_models.update({
            "gru": model_gru_all,
            "nbeats": model_nbeats_all,
            "tft": model_tft_all,
        })

    print(f"6️⃣ Обучение стекинг-модели для {currency}, горизонт {horizon}...")
    meta_model = LogisticRegression(max_iter=1000)
    meta_model.fit(oof_features, oof_targets)
    print("✅ Мета-модель стекинга (классификатор) успешно обучена!")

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
    if train_nn_models:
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

    proba_xgb = model_xgb_all.predict_proba(X_holdout_sel)
    preds_xgb = np.argmax(proba_xgb, axis=1)
    f1_xgb = f1_score(y_holdout[target], preds_xgb, average="weighted")
    precision_xgb = precision_score(y_holdout[target], preds_xgb, average="weighted")
    recall_xgb = recall_score(y_holdout[target], preds_xgb, average="weighted")
    roc_auc_xgb = roc_auc_score(y_holdout[target], proba_xgb, multi_class='ovr', average='weighted')
    print(f"Holdout XGBoost -> F1: {f1_xgb:.4f}, Precision: {precision_xgb:.4f}, Recall: {recall_xgb:.4f}, ROC-AUC: {roc_auc_xgb:.4f}")
    print("Confusion Matrix for XGBoost on holdout:")
    print(confusion_matrix(y_holdout[target], preds_xgb))

    proba_lgb = model_lgb_all.predict_proba(X_holdout_sel)
    preds_lgb = np.argmax(proba_lgb, axis=1)
    f1_lgb = f1_score(y_holdout[target], preds_lgb, average="weighted")
    precision_lgb = precision_score(y_holdout[target], preds_lgb, average="weighted")
    recall_lgb = recall_score(y_holdout[target], preds_lgb, average="weighted")
    roc_auc_lgb = roc_auc_score(y_holdout[target], proba_lgb, multi_class='ovr', average='weighted')
    print(f"Holdout LightGBM -> F1: {f1_lgb:.4f}, Precision: {precision_lgb:.4f}, Recall: {recall_lgb:.4f}, ROC-AUC: {roc_auc_lgb:.4f}")
    print("Confusion Matrix for LightGBM on holdout:")
    print(confusion_matrix(y_holdout[target], preds_lgb))

    proba_cat = model_cat_all.predict_proba(X_holdout_sel)
    preds_cat = np.argmax(proba_cat, axis=1)
    f1_cat = f1_score(y_holdout[target], preds_cat, average="weighted")
    precision_cat = precision_score(y_holdout[target], preds_cat, average="weighted")
    recall_cat = recall_score(y_holdout[target], preds_cat, average="weighted")
    roc_auc_cat = roc_auc_score(y_holdout[target], proba_cat, multi_class='ovr', average='weighted')
    print(f"Holdout CatBoost -> F1: {f1_cat:.4f}, Precision: {precision_cat:.4f}, Recall: {recall_cat:.4f}, ROC-AUC: {roc_auc_cat:.4f}")
    print("Confusion Matrix for CatBoost on holdout:")
    print(confusion_matrix(y_holdout[target], preds_cat))

    if train_nn_models:
        X_gru_holdout, y_gru_holdout, _ = transformer_seq.make_gru_data(
            df_processed_holdout_seq
        )
        holdout_indices = df_processed_holdout_seq.index[transformer_seq.lookback :]
        import torch

        model_device = next(model_gru_all.parameters()).device
        X_tensor_gru_holdout = torch.tensor(X_gru_holdout, dtype=torch.float32).to(
            model_device
        )

        logits_gru = model_gru_all(X_tensor_gru_holdout).detach().cpu().numpy()
        proba_gru = softmax(logits_gru, axis=1)
        preds_gru_classes = np.argmax(logits_gru, axis=1)

        preds_gru_df = pd.DataFrame({"pred": preds_gru_classes}, index=holdout_indices)
        proba_gru_df = pd.DataFrame(proba_gru, index=holdout_indices)
        y_gru_df = pd.DataFrame({"target": y_gru_holdout.flatten()}, index=holdout_indices)

        aligned_df = pd.concat([preds_gru_df, proba_gru_df, y_gru_df], axis=1).dropna()
        preds_gru_arr = aligned_df["pred"].values
        y_gru_arr = aligned_df["target"].values
        proba_gru_arr = aligned_df.drop(columns=["pred", "target"]).values

        f1_gru = f1_score(
            y_gru_arr.astype(int), preds_gru_arr.astype(int), average="weighted"
        )
        precision_gru = precision_score(
            y_gru_arr.astype(int), preds_gru_arr.astype(int), average="weighted"
        )
        recall_gru = recall_score(y_gru_arr.astype(int), preds_gru_arr.astype(int), average="weighted")
        roc_auc_gru = roc_auc_score(y_gru_arr.astype(int), proba_gru_arr, multi_class='ovr', average='weighted')
        print(f"Holdout GRU -> F1: {f1_gru:.4f}, Precision: {precision_gru:.4f}, Recall: {recall_gru:.4f}, ROC-AUC: {roc_auc_gru:.4f}")
        print("Confusion Matrix for GRU on holdout:")
        print(confusion_matrix(y_gru_arr.astype(int), preds_gru_arr.astype(int)))

        X_nbeats_holdout, y_nbeats_holdout, _ = transformer_seq.make_nbeats_data(
            df_processed_holdout_seq
        )
        holdout_indices_nbeats = df_processed_holdout_seq.index[transformer_seq.lookback :]
        model_device_nbeats = next(model_nbeats_all.parameters()).device
        X_tensor_nbeats_holdout = torch.tensor(X_nbeats_holdout, dtype=torch.float32).to(
            model_device_nbeats
        )

        logits_nbeats = model_nbeats_all(X_tensor_nbeats_holdout).detach().cpu().numpy()
        proba_nbeats = softmax(logits_nbeats, axis=1)
        preds_nbeats_classes = np.argmax(logits_nbeats, axis=1)

        preds_nbeats_df = pd.DataFrame(
            {"pred": preds_nbeats_classes}, index=holdout_indices_nbeats
        )
        proba_nbeats_df = pd.DataFrame(proba_nbeats, index=holdout_indices_nbeats)
        y_nbeats_df = pd.DataFrame(
            {"target": y_nbeats_holdout.flatten()}, index=holdout_indices_nbeats
        )

        aligned_nbeats_df = pd.concat([preds_nbeats_df, proba_nbeats_df, y_nbeats_df], axis=1).dropna()
        preds_nbeats_arr = aligned_nbeats_df["pred"].values
        y_nbeats_arr = aligned_nbeats_df["target"].values
        proba_nbeats_arr = aligned_nbeats_df.drop(columns=["pred", "target"]).values

        f1_nbeats = f1_score(
            y_nbeats_arr.astype(int), preds_nbeats_arr.astype(int), average="weighted"
        )
        precision_nbeats = precision_score(
            y_nbeats_arr.astype(int), preds_nbeats_arr.astype(int), average="weighted"
        )
        recall_nbeats = recall_score(y_nbeats_arr.astype(int), preds_nbeats_arr.astype(int), average="weighted")
        roc_auc_nbeats = roc_auc_score(y_nbeats_arr.astype(int), proba_nbeats_arr, multi_class='ovr', average='weighted')
        print(
            f"Holdout N-BEATS -> F1: {f1_nbeats:.4f}, Precision: {precision_nbeats:.4f}, Recall: {recall_nbeats:.4f}, ROC-AUC: {roc_auc_nbeats:.4f}"
        )
        print("Confusion Matrix for N-BEATS on holdout:")
        print(confusion_matrix(y_nbeats_arr.astype(int), preds_nbeats_arr.astype(int)))

        df_holdout_tft = df_holdout.copy()
        df_holdout_tft["series"] = currency.replace("/", "_")
        encoder_data = df_train_final_tft.iloc[-model_tft_all.max_encoder_length :]
        prediction_data = pd.concat([encoder_data, df_holdout_tft], ignore_index=True)
        preds_tft_proba = model_tft_all.predict(prediction_data)
        if hasattr(preds_tft_proba, "shape") and preds_tft_proba.ndim > 1:
            preds_tft_classes = np.argmax(preds_tft_proba, axis=1)
        else:
            preds_tft_classes = preds_tft_proba.astype(int)
        y_tft_classes = df_holdout_tft[target].astype(int)
        f1_tft = f1_score(y_tft_classes, preds_tft_classes, average="weighted")
        precision_tft = precision_score(
            y_tft_classes, preds_tft_classes, average="weighted"
        )
        recall_tft = recall_score(y_tft_classes, preds_tft_classes, average="weighted")
        roc_auc_tft = roc_auc_score(y_tft_classes, preds_tft_proba, multi_class='ovr', average='weighted')
        print(f"Holdout TFT -> F1: {f1_tft:.4f}, Precision: {precision_tft:.4f}, Recall: {recall_tft:.4f}, ROC-AUC: {roc_auc_tft:.4f}")
        print("Confusion Matrix for TFT on holdout:")
        print(confusion_matrix(y_tft_classes, preds_tft_classes))


    y_holdout_series = pd.Series(
        y_holdout[target].values.ravel(), index=X_holdout.index, name="target"
    )
    preds_xgb_series = pd.Series(preds_xgb, index=X_holdout_sel.index, name="xgb")
    preds_lgb_series = pd.Series(preds_lgb, index=X_holdout_sel.index, name="lgb")
    preds_cat_series = pd.Series(preds_cat, index=X_holdout_sel.index, name="cat")
    
    all_preds_list = [preds_xgb_series, preds_lgb_series, preds_cat_series]

    if train_nn_models:
        preds_gru_series = pd.Series(
            preds_gru_aligned["pred"].values, index=preds_gru_aligned.index, name="gru"
        )
        preds_nbeats_series = pd.Series(
            preds_nbeats_aligned["pred"].values,
            index=preds_nbeats_aligned.index,
            name="nbeats",
        )
        if hasattr(preds_tft, "__len__"):
            preds_tft_series = pd.Series(
                preds_tft, index=preds_gru_aligned.index, name="tft"
            )
        else:
            preds_tft_series = pd.Series(
                [preds_tft], index=[preds_gru_aligned.index[-1]], name="tft"
            )
        all_preds_list.extend([preds_gru_series, preds_nbeats_series, preds_tft_series])

    all_preds_df = pd.concat(all_preds_list, axis=1)
    final_preds_df, y_final_aligned = all_preds_df.align(
        y_holdout_series, join="inner", axis=0
    )
    final_preds_df.dropna(inplace=True)
    y_final_aligned = y_final_aligned[final_preds_df.index]
    base_holdout_preds = final_preds_df.to_numpy()

    proba_stacking = meta_model.predict_proba(base_holdout_preds)
    preds_stacking = np.argmax(proba_stacking, axis=1)
    y_stacking = y_final_aligned.to_numpy()
    preds_stacking_classes = preds_stacking.astype(int)
    y_stacking_classes = y_stacking.astype(int)
    f1_stacking = f1_score(
        y_stacking_classes, preds_stacking_classes, average="weighted"
    )
    precision_stacking = precision_score(
        y_stacking_classes, preds_stacking_classes, average="weighted"
    )
    recall_stacking = recall_score(y_stacking_classes, preds_stacking_classes, average="weighted")
    roc_auc_stacking = roc_auc_score(y_stacking_classes, proba_stacking, multi_class='ovr', average='weighted')
    print(
        f"Holdout Stacking -> F1: {f1_stacking:.4f}, Precision: {precision_stacking:.4f}, Recall: {recall_stacking:.4f}, ROC-AUC: {roc_auc_stacking:.4f}"
    )
    print("Confusion Matrix for Stacking on holdout:")
    print(confusion_matrix(y_stacking_classes, preds_stacking_classes))
