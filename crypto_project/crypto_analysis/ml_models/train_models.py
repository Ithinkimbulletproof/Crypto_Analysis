import os
import torch
import random
import logging
import warnings
import numpy as np
import pandas as pd
import torch.nn.functional as F
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from pytorch_forecasting.metrics import CrossEntropy
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from crypto_analysis.ml_models.tree_models import DataTransformer
from crypto_analysis.ml_models.prophet_model import train_prophet
from crypto_analysis.ml_models.sequential_models import TFTWrapper, train_gru_model
from crypto_analysis.ml_models.feature_engineering import FeatureEngineer
from crypto_analysis.ml_models.advanced_stacking import AdvancedStacking, MultiLevelStacking
from sklearn.metrics import f1_score, precision_score, confusion_matrix, recall_score, roc_auc_score
from crypto_analysis.ml_models.hyperparams_tuner import (
    get_best_params,
    get_param_grid,
    save_model_with_metadata,
    get_best_params_gru,
    get_best_params_tft
)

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
        X_train=X,
        y_train=y,
        model_type='xgb',
        currency=currency,
        horizon=horizon,
        param_grids={'xgb': get_param_grid("xgb")}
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
        X_train=X,
        y_train=y,
        model_type='lgb',
        currency=currency,
        horizon=horizon,
        param_grids={'lgb': get_param_grid("lgb")}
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
        X_train=X,
        y_train=y,
        model_type='catboost',
        currency=currency,
        horizon=horizon,
        param_grids={'catboost': get_param_grid("catboost")}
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
            epochs=500,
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
            epochs=500,
            class_weights=class_weights
        )
    logger.info(f"✅ GRU для {currency} ({horizon}) успешно обучен!")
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

    logger.info("🔧 Применяем Feature Engineering...")
    feature_engineer = FeatureEngineer()
    df_enhanced = feature_engineer.engineer_features(df_processed_with_target)
    
    y = df_enhanced["target"]
    X = df_enhanced.drop(columns=["target", "date", "news_hour", "series", "close_price_1h", "close_price_24h"], errors='ignore')

    X.columns = X.columns.str.replace(' ', '_', regex=False).str.replace('.', '_', regex=False)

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
    
    prophet_model, prophet_forecast = train_prophet(df_processed_with_target.iloc[:-holdout_size], df_processed_with_target.iloc[-holdout_size:])



    train_nn_models = len(df_processed) > 5000
    gru_model, tft_model = None, None
    if train_nn_models:
        gru_model = train_gru(df_processed_with_target.copy(), horizon, safe_currency, class_weights=class_weights_tensor)
        
        df_for_tft = df_processed_with_target.copy()
        df_for_tft['sample_weight'] = df_for_tft['target'].map(class_weights_dict).fillna(1.0)
        
        best_tft_params = get_best_params_tft(
            df_for_tft,
            currency=safe_currency,
            model_desc=f"tft_{horizon}"
        )
        
        tft_model = TFTWrapper(horizon=horizon, output_size=3, loss=CrossEntropy(), **best_tft_params)
        logger.info(f"🚀 Запуск обучения TFT для {safe_currency}, горизонт {horizon}...")
        tft_model.train(df_for_tft)
        logger.info(f"✅ TFT для {safe_currency} ({horizon}) успешно обучен!")
    else:
        logger.warning(f"Предупреждение: для {currency} недостаточно данных ({len(df_processed)} записей). Нейросетевые модели будут пропущены.")

    logger.info("\n--- Подготовка данных для стекинга ---")
    base_preds_holdout = []

    base_preds_holdout.append(xgb_model.predict_proba(X_holdout))
    base_preds_holdout.append(lgb_model.predict_proba(X_holdout))
    base_preds_holdout.append(cat_model.predict_proba(X_holdout))

    yhat = prophet_forecast['yhat'].values
    prophet_logits = np.vstack([-yhat, np.ones_like(yhat), yhat]).T
    proba_prophet = F.softmax(torch.tensor(prophet_logits, dtype=torch.float32), dim=-1).cpu().numpy()
    base_preds_holdout.append(proba_prophet)

    if train_nn_models:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        holdout_data_for_nn = df_processed_with_target.iloc[-(holdout_size + 24):].copy()
        holdout_data_for_nn['sample_weight'] = holdout_data_for_nn['target'].map(class_weights_dict).fillna(1.0)
        
        X_gru_holdout, _, _ = transformer_seq.make_gru_data(holdout_data_for_nn)
        X_gru_holdout = np.nan_to_num(X_gru_holdout)
        gru_proba = None
        if X_gru_holdout.size > 0:
            gru_model.eval()
            with torch.no_grad():
                out_gru = gru_model(torch.tensor(X_gru_holdout, dtype=torch.float32).to(device))
                gru_proba = F.softmax(out_gru, dim=-1).cpu().numpy()
                base_preds_holdout.append(gru_proba)
        else:
             base_preds_holdout.append(np.full((len(X_holdout), 3), 1/3))

        tft_raw_preds = tft_model.predict(holdout_data_for_nn)
        if tft_raw_preds.ndim == 3:
            tft_raw_preds = tft_raw_preds.reshape(-1, tft_raw_preds.shape[-1])
        tft_proba = F.softmax(torch.tensor(tft_raw_preds, dtype=torch.float32), dim=-1).cpu().numpy()
        base_preds_holdout.append(tft_proba)

    min_len = min(len(p) for p in base_preds_holdout)
    base_preds_holdout_aligned = [p[:min_len] for p in base_preds_holdout]
    y_holdout_aligned = y_holdout.iloc[:min_len].values
    
    X_stacking = np.concatenate(base_preds_holdout_aligned, axis=1)
    X_stacking = np.nan_to_num(X_stacking)

    logger.info("\n--- Обучение продвинутого стекинга ---")
    stacking_model = None
    multi_level_stacking = None
    
    if len(np.unique(y_holdout_aligned)) > 1:
        stacking_model = AdvancedStacking()
        stacking_model.fit(X_stacking, y_holdout_aligned)

        multi_level_stacking = MultiLevelStacking()
        multi_level_stacking.fit(base_preds_holdout_aligned, y_holdout_aligned)
        
        logger.info(f"✅ Продвинутый стекинг для {currency} ({horizon}) успешно обучен!")
    else:
        logger.warning(f"Невозможно обучить стекинг-модель для {currency} ({horizon}): в holdout-наборе меньше 2 классов. Пропускаем.")

    logger.info("\n--- Сохранение моделей ---")
    save_model_with_metadata(xgb_model, f"xgb_{horizon}", safe_currency, {"unified": df_unified})
    save_model_with_metadata(lgb_model, f"lgb_{horizon}", safe_currency, {"unified": df_unified})
    save_model_with_metadata(cat_model, f"catboost_{horizon}", safe_currency, {"unified": df_unified})
    save_model_with_metadata(prophet_model, f"prophet_{horizon}", safe_currency, {"unified": df_unified})

    if train_nn_models:
        save_model_with_metadata(gru_model, f"gru_{horizon}", safe_currency, {"unified": df_unified}, model_type="pytorch")
        save_model_with_metadata(tft_model, f"tft_{horizon}", safe_currency, {"unified": df_unified}, model_type="pytorch_forecasting")
    if stacking_model:
        save_model_with_metadata(stacking_model, f"stacking_{horizon}", safe_currency, {"unified": df_unified})
    if multi_level_stacking:
        save_model_with_metadata(multi_level_stacking, f"multi_stacking_{horizon}", safe_currency, {"unified": df_unified})

    logger.info(f"\n🎉 Обучение для {currency} на горизонте {horizon} завершено!")

    if len(y_holdout_aligned) < 2 or len(np.unique(y_holdout_aligned)) < 2:
        logger.warning(f"Holdout-набор слишком мал или содержит только один класс ({len(y_holdout_aligned)} записей). Финальная оценка невозможна.")
        return

    logger.info(f"\n📈 Финальная оценка моделей на holdout-наборе ({len(y_holdout_aligned)} записей):")
    
    models_to_evaluate = {
        "XGBoost": xgb_model, "LightGBM": lgb_model, "CatBoost": cat_model, "Prophet": prophet_model
    }
    if train_nn_models:
        models_to_evaluate.update({
            "GRU": gru_model,
            "TFT": tft_model,
        })

    X_holdout_aligned_sklearn = X_holdout.iloc[:min_len]

    for name, model in models_to_evaluate.items():
        if name == "GRU":
            if gru_proba is not None:
                proba = gru_proba[:min_len]
                preds = np.argmax(proba, axis=1)
            else:
                proba = np.full((min_len, 3), 1/3)
                preds = np.full(min_len, 1, dtype=int)
        elif name == "TFT":
            proba = tft_proba[:min_len]
            preds = np.argmax(proba, axis=1)
        elif name == "Prophet":
            proba = proba_prophet[:min_len]
            preds = np.argmax(proba, axis=1)

        else:
            preds = model.predict(X_holdout_aligned_sklearn)
            proba = model.predict_proba(X_holdout_aligned_sklearn)

        f1 = f1_score(y_holdout_aligned, preds, average="weighted", zero_division=0)
        precision = precision_score(y_holdout_aligned, preds, average="weighted", zero_division=0)
        recall = recall_score(y_holdout_aligned, preds, average="weighted", zero_division=0)
        roc_auc = roc_auc_score(y_holdout_aligned, proba, multi_class='ovr', average='weighted', labels=classes)
        logger.info(f"Holdout {name} -> F1: {f1:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}, ROC-AUC: {roc_auc:.4f}")
        logger.info(f"Confusion Matrix for {name} on holdout:")
        logger.info(confusion_matrix(y_holdout_aligned, preds))

    if stacking_model:
        stacking_preds = stacking_model.predict(X_stacking)
        stacking_proba = stacking_model.predict_proba(X_stacking)
        f1_stacking = f1_score(y_holdout_aligned, stacking_preds, average="weighted")
        precision_stacking = precision_score(y_holdout_aligned, stacking_preds, average="weighted")
        recall_stacking = recall_score(y_holdout_aligned, stacking_preds, average="weighted")
        roc_auc_stacking = roc_auc_score(y_holdout_aligned, stacking_proba, multi_class='ovr', average='weighted', labels=classes)
        logger.info(f"Holdout Advanced Stacking ({stacking_model.best_meta_name}) -> F1: {f1_stacking:.4f}, Precision: {precision_stacking:.4f}, Recall: {recall_stacking:.4f}, ROC-AUC: {roc_auc_stacking:.4f}")
        logger.info("Confusion Matrix for Advanced Stacking on holdout:")
        logger.info(confusion_matrix(y_holdout_aligned, stacking_preds))

    if multi_level_stacking:
        ml_stacking_preds = multi_level_stacking.predict(base_preds_holdout_aligned)
        ml_stacking_proba = multi_level_stacking.predict_proba(base_preds_holdout_aligned)
        f1_ml_stacking = f1_score(y_holdout_aligned, ml_stacking_preds, average="weighted")
        precision_ml_stacking = precision_score(y_holdout_aligned, ml_stacking_preds, average="weighted")
        recall_ml_stacking = recall_score(y_holdout_aligned, ml_stacking_preds, average="weighted")
        roc_auc_ml_stacking = roc_auc_score(y_holdout_aligned, ml_stacking_proba, multi_class='ovr', average='weighted', labels=classes)
        logger.info(f"Holdout Multi-Level Stacking (L1:{multi_level_stacking.level1_name}, L2:{multi_level_stacking.level2_name}) -> F1: {f1_ml_stacking:.4f}, Precision: {precision_ml_stacking:.4f}, Recall: {recall_ml_stacking:.4f}, ROC-AUC: {roc_auc_ml_stacking:.4f}")
        logger.info("Confusion Matrix for Multi-Level Stacking on holdout:")
        logger.info(confusion_matrix(y_holdout_aligned, ml_stacking_preds))
