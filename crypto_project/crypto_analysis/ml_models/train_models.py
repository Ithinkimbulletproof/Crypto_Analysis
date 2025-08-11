import os
import torch
import random
import logging
import warnings
import numpy as np
import pandas as pd
import torch.nn.functional as F
import xgboost as xgb
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from crypto_analysis.ml_models.tree_models import DataTransformer
# Prophet удалён
from crypto_analysis.ml_models.feature_engineering import FeatureEngineer
from crypto_analysis.ml_models.advanced_stacking import AdvancedStacking, MultiLevelStacking
from sklearn.metrics import f1_score, precision_score, confusion_matrix, recall_score, roc_auc_score
from crypto_analysis.ml_models.hyperparams_tuner import (
    get_best_params,
    get_param_grid,
    save_model_with_metadata,
)

warnings.filterwarnings("ignore", category=RuntimeWarning, module="sklearn")
warnings.filterwarnings("ignore", category=RuntimeWarning, module="numpy")
# Иногда sklearn-wrapper LightGBM выводит предупреждение при предсказаниях единичных сэмплов
# через numpy-массивы. В нашем пайплайне мы передаем DataFrame, но заглушим сообщение для чистоты логов.
warnings.filterwarnings("ignore", message=".*does not have valid feature names.*")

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
    # Валидационный сплит без перемешивания
    val_size = max(int(0.10 * len(X)), 1)
    X_tr, X_val = X.iloc[:-val_size], X.iloc[-val_size:]
    y_tr, y_val = y.iloc[:-val_size], y.iloc[-val_size:]
    sw_tr = None
    if sample_weight is not None and len(sample_weight) == len(y):
        sw_tr = sample_weight[:-val_size]

    xgb_extra = {
        "objective": "multi:softprob",
        "eval_metric": "mlogloss",
        "num_class": 3,
        "tree_method": "hist",
    }
    if torch.cuda.is_available():
        xgb_extra["device"] = "cuda"

    # Инициализация с совместимостью по версиям XGBoost (device vs gpu_hist)
    try:
        model = XGBClassifier(**{**best_params, **xgb_extra})
    except TypeError:
        fallback_params = {**best_params, **xgb_extra}
        fallback_params.pop("device", None)
        if torch.cuda.is_available():
            fallback_params["tree_method"] = "gpu_hist"
        model = XGBClassifier(**fallback_params)
    logger.info(f"🚀 Запуск обучения XGBoost для {currency}, горизонт {horizon}...")
    # Совместимость с разными версиями XGBoost: callbacks / early_stopping_rounds / без ES
    try:
        model.fit(
            X_tr,
            y_tr,
            sample_weight=sw_tr,
            eval_set=[(X_val, y_val)],
            callbacks=[xgb.callback.EarlyStopping(rounds=100, save_best=True)],
        )
    except TypeError:
        try:
            model.fit(
                X_tr,
                y_tr,
                sample_weight=sw_tr,
                eval_set=[(X_val, y_val)],
                early_stopping_rounds=100,
            )
        except TypeError:
            model.fit(
                X_tr,
                y_tr,
                sample_weight=sw_tr,
                eval_set=[(X_val, y_val)],
            )
    importances = model.feature_importances_
    top_idx = np.argsort(importances)[-20:]
    top_features = X.columns[top_idx]
    if use_top_features:
        try:
            model.fit(
                X_tr[top_features],
                y_tr,
                sample_weight=sw_tr,
                eval_set=[(X_val[top_features], y_val)],
                callbacks=[xgb.callback.EarlyStopping(rounds=100, save_best=True)],
            )
        except TypeError:
            try:
                model.fit(
                    X_tr[top_features],
                    y_tr,
                    sample_weight=sw_tr,
                    eval_set=[(X_val[top_features], y_val)],
                    early_stopping_rounds=100,
                )
            except TypeError:
                model.fit(
                    X_tr[top_features],
                    y_tr,
                    sample_weight=sw_tr,
                    eval_set=[(X_val[top_features], y_val)],
                )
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
    # Внутренний валидационный сплит без перемешивания (временной порядок сохраняем)
    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size=0.1, shuffle=False
    )

    model = LGBMClassifier(
        **best_params,
        class_weight=class_weight,
        force_col_wise=True,
        verbosity=-1,
    )
    logger.info(f"🚀 Запуск обучения LightGBM для {currency}, горизонт {horizon}...")
    model.fit(
        X_tr,
        y_tr,
        eval_set=[(X_val, y_val)],
        eval_metric="multi_logloss",
        callbacks=[early_stopping(stopping_rounds=100), log_evaluation(period=0)],
    )

    importances = model.feature_importances_
    top_idx = np.argsort(importances)[-20:]
    top_features = X.columns[top_idx]
    if use_top_features:
        model.fit(
            X_tr[top_features],
            y_tr,
            eval_set=[(X_val[top_features], y_val)],
            eval_metric="multi_logloss",
            callbacks=[early_stopping(stopping_rounds=100), log_evaluation(period=0)],
        )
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
    # Валидационный сплит без перемешивания
    val_size = max(int(0.10 * len(X)), 1)
    X_tr, X_val = X.iloc[:-val_size], X.iloc[-val_size:]
    y_tr, y_val = y.iloc[:-val_size], y.iloc[-val_size:]

    model = CatBoostClassifier(**best_params, class_weights=class_weight)
    logger.info(f"🚀 Запуск обучения CatBoost для {currency}, горизонт {horizon}...")
    model.fit(
        X_tr,
        y_tr,
        eval_set=(X_val, y_val),
        use_best_model=True,
        verbose=False,
        early_stopping_rounds=100,
    )
    importances = model.feature_importances_
    top_idx = np.argsort(importances)[-20:]
    top_features = X.columns[top_idx]
    if use_top_features:
        model.fit(
            X_tr[top_features],
            y_tr,
            eval_set=(X_val[top_features], y_val),
            use_best_model=True,
            verbose=False,
            early_stopping_rounds=100,
        )
    logger.info(f"✅ CatBoost для {currency} ({horizon}) успешно обучен!")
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
    
    # Используем только деревья



    train_nn_models = False
    tft_model = None

    logger.info("\n--- Подготовка данных для стекинга ---")
    base_preds_holdout = []

    base_preds_holdout.append(xgb_model.predict_proba(X_holdout))
    base_preds_holdout.append(lgb_model.predict_proba(X_holdout))
    base_preds_holdout.append(cat_model.predict_proba(X_holdout))

    # без нейросетей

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
    # Только деревья и стекинг

    # TFT не сохраняем
    if stacking_model:
        save_model_with_metadata(stacking_model, f"stacking_{horizon}", safe_currency, {"unified": df_unified})
    if multi_level_stacking:
        save_model_with_metadata(multi_level_stacking, f"multi_stacking_{horizon}", safe_currency, {"unified": df_unified})

    logger.info(f"\n🎉 Обучение для {currency} на горизонте {horizon} завершено!")

    if len(y_holdout_aligned) < 2 or len(np.unique(y_holdout_aligned)) < 2:
        logger.warning(f"Holdout-набор слишком мал или содержит только один класс ({len(y_holdout_aligned)} записей). Финальная оценка невозможна.")
        return

    logger.info(f"\n📈 Финальная оценка моделей на holdout-наборе ({len(y_holdout_aligned)} записей):")
    
    models_to_evaluate = {"XGBoost": xgb_model, "LightGBM": lgb_model, "CatBoost": cat_model}

    X_holdout_aligned_sklearn = X_holdout.iloc[:min_len]

    for name, model in models_to_evaluate.items():
        if name == "TFT":
            proba = tft_proba[:min_len]
            preds = np.argmax(proba, axis=1)
        # Prophet удален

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
