import logging
import pandas as pd
import warnings
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from crypto_analysis.ml_models.xgb_lgbm_catboost import DataTransformer
from crypto_analysis.ml_models.hyperparams_tuner import (
    get_best_params,
    get_param_grid,
    save_model_with_metadata,
    get_best_params_gru,
    get_best_params_nbeats,
)
from crypto_analysis.ml_models.gru_nbeats_tft import train_gru_model, train_nbeats_model
import random
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, confusion_matrix, recall_score, roc_auc_score
import os
import torch.nn.functional as F
from crypto_analysis.ml_models.gru_nbeats_tft import TFTWrapper
from sklearn.utils.class_weight import compute_class_weight

warnings.filterwarnings("ignore", category=RuntimeWarning, module="sklearn")
warnings.filterwarnings("ignore", category=RuntimeWarning, module="numpy")

logger = logging.getLogger(__name__)


SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.set_float32_matmul_precision('high')
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_xgb(X, y, currency, horizon, use_top_features=False, sample_weight=None):
    logger.info(
        f"🔍 Начинаем получение лучших параметров для XGBoost ({horizon}) для {currency}..."
    )
    best_params = get_best_params(
        XGBClassifier, get_param_grid("xgb"), X, y, currency, f"xgb_{horizon}"
    )
    logger.info(f"⚙️ Лучшие параметры для XGBoost ({horizon}): {best_params}")
    model = XGBClassifier(**best_params)
    logger.info(f"🚀 Запуск обучения XGBoost для {currency}, горизонт {horizon}...")
    model.fit(X, y, sample_weight=sample_weight)
    importances = model.feature_importances_
    top_idx = np.argsort(importances)[-20:]
    top_features = X.columns[top_idx]
    if use_top_features:
        model.fit(X[top_features], y, sample_weight=sample_weight)
    logger.info(f"✅ XGBoost для {currency} ({horizon}) успешно обучен!")
    return model


def train_lgb(X, y, currency, horizon, use_top_features=False, class_weight=None):
    logger.info(
        f"🔍 Начинаем получение лучших параметров для LightGBM ({horizon}) для {currency}..."
    )
    best_params = get_best_params(
        LGBMClassifier, get_param_grid("lgb"), X, y, currency, f"lgb_{horizon}"
    )
    logger.info(f"⚙️ Лучшие параметры для LightGBM ({horizon}): {best_params}")
    model = LGBMClassifier(**best_params, class_weight=class_weight)
    logger.info(f"🚀 Запуск обучения LightGBM для {currency}, горизонт {horizon}...")
    model.fit(X, y)
    importances = model.feature_importances_
    top_idx = np.argsort(importances)[-20:]
    top_features = X.columns[top_idx]
    if use_top_features:
        model.fit(X[top_features], y)
    logger.info(f"✅ LightGBM для {currency} ({horizon}) успешно обучен!")
    return model


def train_catboost(X, y, currency, horizon, use_top_features=False, class_weight=None):
    logger.info(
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
    logger.info(f"⚙️ Лучшие параметры для CatBoost ({horizon}): {best_params}")
    model = CatBoostClassifier(**best_params, class_weights=class_weight)
    logger.info(f"🚀 Запуск обучения CatBoost для {currency}, горизонт {horizon}...")
    model.fit(X, y)
    importances = model.feature_importances_
    top_idx = np.argsort(importances)[-20:]
    top_features = X.columns[top_idx]
    if use_top_features:
        model.fit(X[top_features], y)
    logger.info(f"✅ CatBoost для {currency} ({horizon}) успешно обучен!")
    return model


def train_gru(df, horizon, currency, best_params=None, class_weights=None):
    lookback = 24
    logger.info(f"📊 Подготовка данных для GRU ({horizon}) для {currency}...")
    transformer = DataTransformer(lookback=lookback, target_horizon=horizon)
    transformer.fit(df)
    X, y, feature_cols = transformer.make_gru_data(df)

    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )
    logger.info(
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
            class_weights=class_weights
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
            class_weights=class_weights
        )
    logger.info(f"✅ GRU для {currency} ({horizon}) успешно обучен!")
    return model


def train_nbeats(df, horizon, currency, best_params=None, class_weights=None):
    lookback = 24
    logger.info(f"📊 Подготовка данных для N-BEATS ({horizon}) для {currency}...")
    transformer = DataTransformer(lookback=lookback, target_horizon=horizon)
    transformer.fit(df)
    X, y, feature_cols = transformer.make_nbeats_data(df)

    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )
    logger.info(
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
            class_weights=class_weights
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
            class_weights=class_weights
        )
    logger.info(f"✅ N-BEATS для {currency} ({horizon}) успешно обучен!")
    return model


def train_all_models(
    df_unified, df_processed, currency, horizon, ab_test_features=False
):
    logger.info(f"🔥 Старт обучения всех моделей для {currency}, горизонт {horizon}...")

    safe_currency = currency.replace("/", "_").replace("\\", "_")
    model_dir = "models"
    os.makedirs(model_dir, exist_ok=True)

    horizon_shift = -1 if horizon == "1h" else -24

    df_unified_with_target = df_unified.copy()
    future_price = df_unified_with_target["close_price"].shift(horizon_shift)
    price_change = (future_price - df_unified_with_target["close_price"]) / df_unified_with_target["close_price"]
    
    threshold = 0.005
    conditions = [price_change > threshold, price_change < -threshold]
    choices = [2, 0]
    df_unified_with_target["target"] = np.select(conditions, choices, default=1)

    df_processed_with_target = pd.merge(
        df_processed,
        df_unified_with_target[["date", "target"]],
        on="date",
        how="left"
    )
    df_processed_with_target.dropna(subset=["target"], inplace=True)
    df_processed_with_target["target"] = df_processed_with_target["target"].astype(int)

    y = df_processed_with_target["target"]
    X = df_processed_with_target.drop(columns=["target", "date", "news_hour", "series", "close_price_1h", "close_price_24h"], errors='ignore')

    logger.info(f"Размеры X: {X.shape}, y: {y.shape}")

    holdout_size = max(int(0.15 * len(X)), 200)
    X_train, X_holdout = X.iloc[:-holdout_size], X.iloc[-holdout_size:]
    y_train, y_holdout = y.iloc[:-holdout_size], y.iloc[-holdout_size:]

    logger.info("⚖️ Расчет весов классов для борьбы с дисбалансом...")
    classes = np.unique(y_train)
    weights = compute_class_weight(class_weight='balanced', classes=classes, y=y_train)
    class_weights_dict = {c: w for c, w in zip(classes, weights)}
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    class_weights_tensor = torch.tensor(weights, dtype=torch.float32).to(device)

    sample_weights_xgb = y_train.map(class_weights_dict).values
    logger.info(f"Веса для классов {classes}: {weights}")

    transformer_tree = DataTransformer(standardize=False)
    transformer_tree.fit(X_train)
    transformer_tree.save(os.path.join(model_dir, f"transformer_tree_{safe_currency}_{horizon}.joblib"))

    transformer_seq = DataTransformer(lookback=24, target_horizon=horizon, standardize=True)
    transformer_seq.fit(df_processed)
    transformer_seq.save(os.path.join(model_dir, f"transformer_seq_{safe_currency}_{horizon}.joblib"))

    logger.info("\n--- Обучение базовых моделей ---")
    xgb_model = train_xgb(X_train, y_train, safe_currency, horizon, sample_weight=sample_weights_xgb)
    lgb_model = train_lgb(X_train, y_train, safe_currency, horizon, class_weight=class_weights_dict)
    cat_model = train_catboost(X_train, y_train, safe_currency, horizon, class_weight=list(class_weights_dict.values()))

    train_nn_models = len(df_processed) > 5000
    gru_model, nbeats_model, tft_model = None, None, None
    if train_nn_models:
        gru_model = train_gru(df_processed_with_target.copy(), horizon, safe_currency, class_weights=class_weights_tensor)
        nbeats_model = train_nbeats(df_processed_with_target.copy(), horizon, safe_currency, class_weights=class_weights_tensor)
        tft_model = TFTWrapper(horizon=horizon, class_weights=class_weights_tensor)
        logger.info(f"🚀 Запуск обучения TFT для {safe_currency}, горизонт {horizon}...")
        tft_model.train(df_processed_with_target.copy())
        logger.info(f"✅ TFT для {safe_currency} ({horizon}) успешно обучен!")
    else:
        logger.warning(f"Предупреждение: для {currency} недостаточно данных ({len(df_processed)} записей). Нейросетевые модели будут пропущены.")

    logger.info("\n--- Подготовка данных для стекинга ---")
    base_preds_holdout = []

    base_preds_holdout.append(xgb_model.predict_proba(X_holdout))
    base_preds_holdout.append(lgb_model.predict_proba(X_holdout))
    base_preds_holdout.append(cat_model.predict_proba(X_holdout))

    if train_nn_models:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        holdout_data_for_nn = df_processed_with_target.iloc[-(holdout_size + 24):]
        
        X_gru_holdout, _, _ = transformer_seq.make_gru_data(holdout_data_for_nn)
        X_gru_holdout = np.nan_to_num(X_gru_holdout)
        if X_gru_holdout.size > 0:
            gru_model.eval()
            with torch.no_grad():
                out_gru = gru_model(torch.tensor(X_gru_holdout, dtype=torch.float32).to(device))
                base_preds_holdout.append(F.softmax(out_gru, dim=-1).cpu().numpy())
        else:
             base_preds_holdout.append(np.full((len(X_holdout), 3), 1/3))

        X_nbeats_holdout, _, _ = transformer_seq.make_nbeats_data(holdout_data_for_nn)
        X_nbeats_holdout = np.nan_to_num(X_nbeats_holdout)
        if X_nbeats_holdout.size > 0:
            nbeats_model.eval()
            with torch.no_grad():
                out_nbeats = nbeats_model(torch.tensor(X_nbeats_holdout, dtype=torch.float32).to(device))
                base_preds_holdout.append(F.softmax(out_nbeats, dim=-1).cpu().numpy())
        else:
            base_preds_holdout.append(np.full((len(X_holdout), 3), 1/3))
            
        tft_preds = tft_model.predict(holdout_data_for_nn)
        if tft_preds.ndim == 3:
            tft_preds = tft_preds.reshape(-1, tft_preds.shape[-1])
        base_preds_holdout.append(tft_preds)

    min_len = min(len(p) for p in base_preds_holdout)
    base_preds_holdout_aligned = [p[:min_len] for p in base_preds_holdout]
    y_holdout_aligned = y_holdout.iloc[:min_len].values
    
    X_stacking = np.concatenate(base_preds_holdout_aligned, axis=1)
    X_stacking = np.nan_to_num(X_stacking)

    logger.info("\n--- Обучение стекинг-модели ---")
    stacking_model = LogisticRegression(solver='liblinear', random_state=42, class_weight='balanced')
    stacking_model.fit(X_stacking, y_holdout_aligned)
    logger.info(f"✅ Стекинг-модель для {currency} ({horizon}) успешно обучена!")

    logger.info("\n--- Сохранение моделей ---")
    save_model_with_metadata(xgb_model, f"xgb_{horizon}", safe_currency, {"unified": df_unified})
    save_model_with_metadata(lgb_model, f"lgb_{horizon}", safe_currency, {"unified": df_unified})
    save_model_with_metadata(cat_model, f"catboost_{horizon}", safe_currency, {"unified": df_unified})
    if train_nn_models:
        save_model_with_metadata(gru_model, f"gru_{horizon}", safe_currency, {"unified": df_unified}, model_type="pytorch")
        save_model_with_metadata(nbeats_model, f"nbeats_{horizon}", safe_currency, {"unified": df_unified}, model_type="pytorch")
        save_model_with_metadata(tft_model, f"tft_{horizon}", safe_currency, {"unified": df_unified}, model_type="pytorch_forecasting")
    save_model_with_metadata(stacking_model, f"stacking_{horizon}", safe_currency, {"unified": df_unified})

    logger.info(f"\n🎉 Обучение для {currency} на горизонте {horizon} завершено!")

    logger.info(f"\n📈 Финальная оценка моделей на holdout-наборе ({len(y_holdout_aligned)} записей):")
    
    models_to_evaluate = {
        "XGBoost": xgb_model, "LightGBM": lgb_model, "CatBoost": cat_model
    }
    if train_nn_models:
        models_to_evaluate.update({
            "GRU": gru_model,
            "N-BEATS": nbeats_model,
        })

    X_holdout_aligned_sklearn = X_holdout.iloc[:min_len]

    for name, model in models_to_evaluate.items():
        if name in ["GRU", "N-BEATS"]:
            model.eval()
            with torch.no_grad():
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                if name == "GRU":
                    input_data = torch.tensor(X_gru_holdout[:min_len], dtype=torch.float32).to(device)
                else:
                    input_data = torch.tensor(X_nbeats_holdout[:min_len], dtype=torch.float32).to(device)
                
                logits = model(input_data)
                proba = F.softmax(logits, dim=-1).cpu().numpy()
                preds = np.argmax(proba, axis=1)
        else:
            preds = model.predict(X_holdout_aligned_sklearn)
            proba = model.predict_proba(X_holdout_aligned_sklearn)

        f1 = f1_score(y_holdout_aligned, preds, average="weighted", zero_division=0)
        precision = precision_score(y_holdout_aligned, preds, average="weighted", zero_division=0)
        recall = recall_score(y_holdout_aligned, preds, average="weighted", zero_division=0)
        roc_auc = roc_auc_score(y_holdout_aligned, proba, multi_class='ovr', average='weighted')
        logger.info(f"Holdout {name} -> F1: {f1:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}, ROC-AUC: {roc_auc:.4f}")
        logger.info(f"Confusion Matrix for {name} on holdout:")
        logger.info(confusion_matrix(y_holdout_aligned, preds))

    stacking_preds = stacking_model.predict(X_stacking)
    stacking_proba = stacking_model.predict_proba(X_stacking)
    f1_stacking = f1_score(y_holdout_aligned, stacking_preds, average="weighted")
    precision_stacking = precision_score(y_holdout_aligned, stacking_preds, average="weighted")
    recall_stacking = recall_score(y_holdout_aligned, stacking_preds, average="weighted")
    roc_auc_stacking = roc_auc_score(y_holdout_aligned, stacking_proba, multi_class='ovr', average='weighted')
    logger.info(f"Holdout Stacking -> F1: {f1_stacking:.4f}, Precision: {precision_stacking:.4f}, Recall: {recall_stacking:.4f}, ROC-AUC: {roc_auc_stacking:.4f}")
    logger.info("Confusion Matrix for Stacking on holdout:")
    logger.info(confusion_matrix(y_holdout_aligned, stacking_preds))
