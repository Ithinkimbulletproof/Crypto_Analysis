import os
import gc
import json
import torch
import joblib
import optuna
import logging
import warnings
import numpy as np
import pandas as pd
import xgboost as xgb
from datetime import datetime
from sklearn.model_selection import TimeSeriesSplit
from sklearn.model_selection import train_test_split
from sklearn.metrics import log_loss, mean_squared_error
from crypto_analysis.ml_models.tree_models import DataTransformer, train_model_on_fold


warnings.filterwarnings("ignore", category=RuntimeWarning, module="sklearn")
warnings.filterwarnings("ignore", category=RuntimeWarning, module="numpy")
warnings.filterwarnings("ignore", message=".*Falling back to prediction using DMatrix.*", module="xgboost")
warnings.filterwarnings("ignore", message=".*does not have valid feature names.*")
# TPESampler(multivariate=True, group=True) — фичи полезные (учёт корреляций
# гиперпараметров), но помечены experimental → шумит на каждой студии. Глушим.
warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)

logging.getLogger("lightgbm").setLevel(logging.ERROR)
logger = logging.getLogger(__name__)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "models"
)
os.makedirs(MODEL_DIR, exist_ok=True)
DATA_DIR = "data_exports"

feature_cache = {}

OPTUNA_STORAGE_URL = "sqlite:///hyperparams/optuna_studies.db?timeout=60"
EARLY_STOP_PATIENCE = 30


def build_study_name(currency, horizon, model_type):
    """Единый формат имени Optuna-студии. Версия freeze в имени → смена состава
    фич/таргета создаёт новую студию (см. get_best_params)."""
    from crypto_analysis.ml_models.feature_freeze import FEATURE_FREEZE_VERSION
    return f"{currency}__{horizon}__{model_type}__v{FEATURE_FREEZE_VERSION}"


def _warmstart_seed_params(current_name: str, prefix: str, storage_url: str):
    """Best-params лучшей ЗАВЕРШЁННОЙ студии-предшественницы того же
    (currency, horizon, model), но ДРУГОЙ FEATURE_FREEZE_VERSION — для засева
    новой (пустой) студии при bump версии: старт от прошлого оптимума вместо
    поиска с нуля. Возвращает dict params или None (нет предшественницы / ошибка).
    Безопасно: любая ошибка storage → None (тюн продолжится без засева)."""
    try:
        summaries = optuna.get_all_study_summaries(storage=storage_url)
    except Exception:
        return None
    best = None
    for s in summaries:
        if s.study_name == current_name or not s.study_name.startswith(prefix):
            continue
        if s.best_trial is None:
            continue
        if best is None or s.best_trial.value < best.best_trial.value:
            best = s
    if best is None:
        return None
    return dict(best.best_trial.params)


def _plateaued(n_trials, best_number, patience):
    """True, если лучший результат не улучшался >= patience триалов подряд.
    best_number — trial.number лучшего завершённого триала (None если таких нет).
    Счёт по номерам триалов (pruned/fail в зачёт, как и бюджет) → резюм-безопасно:
    вставшая студия остаётся «на плато» и после перезапуска."""
    if not patience or best_number is None:
        return False
    return (n_trials - 1 - best_number) >= patience


def _make_early_stop(patience):
    """Callback для study.optimize: останавливает студию, когда лучший результат
    не улучшался patience триалов подряд (выход на плато → следующая модель)."""
    def _callback(study, _trial):
        try:
            best_number = study.best_trial.number
        except ValueError:
            return
        if _plateaued(len(study.trials), best_number, patience):
            study.stop()
    return _callback


def studies_complete(currency, horizon, model_types, n_trials,
                     patience=EARLY_STOP_PATIENCE):
    """True, если для ВСЕХ моделей пары×горизонта тюнить больше нечего: студия
    добита до n_trials ЛИБО вышла на плато (patience триалов без улучшения).
    Дешёвая проверка по SQLite без загрузки данных → пропуск дорогого FE."""
    try:
        summaries = {
            s.study_name: s
            for s in optuna.get_all_study_summaries(storage=OPTUNA_STORAGE_URL)
        }
    except Exception:
        return False
    for m in model_types:
        s = summaries.get(build_study_name(currency, horizon, m))
        if s is None:
            return False
        if s.n_trials >= n_trials:
            continue
        best = getattr(s, "best_trial", None)
        best_number = best.number if best is not None else None
        if not _plateaued(s.n_trials, best_number, patience):
            return False
    return True


def _json_safe(obj):
    try:
        import numpy as _np
        import pandas as _pd
    except Exception:
        _np = np
        _pd = pd

    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    if isinstance(obj, _np.integer):
        return int(obj)
    if isinstance(obj, _np.floating):
        return float(obj)
    if isinstance(obj, _np.ndarray):
        return obj.tolist()
    if isinstance(obj, _pd.Timestamp):
        return obj.isoformat()
    if isinstance(obj, dict):
        return {str(_json_safe(k)): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_json_safe(x) for x in obj]
    try:
        return obj.__repr__()
    except Exception:
        return str(obj)


def save_best_params(params, filename):
    with open(filename, "w") as f:
        json.dump(params, f, indent=4)


def load_best_params(filename):
    with open(filename, "r") as f:
        return json.load(f)


def load_and_preprocess_data_by_currency(pairs=None):
    """
    Загрузить данные для обучения по валютам сигнальной стратегии.

    Источник списка валют — приоритет SIGNAL_PAIRS с fallback на CRYPTOPAIRS,
    если SIGNAL_PAIRS пуст. Это даёт чистое разделение:
      * CRYPTOPAIRS — что собирают коллекторы (все 21 пара, history не теряется)
      * SIGNAL_PAIRS — на чём учим модели / торгуем сигналкой (на dev 3 — BTC/ETH/SOL)

    Расширение обучения на все CRYPTOPAIRS = достаточно скопировать CRYPTOPAIRS
    в SIGNAL_PAIRS в `.env` (предусмотрено после Фазы 6.0 paper trading).
    """
    data_by_currency = {}

    from django.conf import settings as django_settings

    if pairs:
        # Явный список (например, батч bulk_tune --pairs BTC/USDT,ETH/USDT): грузим
        # ровно его. Снимает гейт на SIGNAL_PAIRS, чтобы можно было тюнить любую
        # пару из общего универсума (CRYPTOPAIRS) пачками, не теряя список.
        allowed_series = set(str(p) for p in pairs)
        allowed_underscore = set(str(p).replace("/", "_") for p in pairs)
    else:
        signal_series = set(django_settings.SIGNAL_PAIRS)
        signal_underscore = set(django_settings.SIGNAL_PAIRS_UNDERSCORE)
        if signal_series:
            allowed_series = signal_series
            allowed_underscore = signal_underscore
        else:
            allowed_series = set(django_settings.CRYPTOPAIRS)
            allowed_underscore = set(django_settings.CRYPTOPAIRS_UNDERSCORE)

    for filename in os.listdir(DATA_DIR):
        if filename.startswith("processed_data_") and filename.endswith(".csv"):
            currency = filename[len("processed_data_") : -len(".csv")]
            processed_file = os.path.join(DATA_DIR, f"processed_data_{currency}.csv")
            if not os.path.exists(processed_file):
                continue

            df_processed = pd.read_csv(processed_file, low_memory=False)

            if np.issubdtype(df_processed["date"].dtype, np.number):
                df_processed["date"] = pd.to_datetime(df_processed["date"], unit="s")
            else:
                df_processed["date"] = pd.to_datetime(df_processed["date"])

            df_processed.sort_values("date", inplace=True)
            current_currency = (
                df_processed["series"].iloc[0]
                if "series" in df_processed.columns
                else currency
            )

            if allowed_series:
                cur_series = str(current_currency)
                cur_underscore = cur_series.replace("/", "_")
                if (cur_series not in allowed_series) and (
                    cur_underscore not in allowed_underscore
                ):
                    continue

            data_by_currency[current_currency] = {
                "unified": df_processed,
                "processed": df_processed,
            }

        elif filename.startswith("unified_data_") and filename.endswith(".csv"):
            currency = filename[len("unified_data_") : -len(".csv")]
            unified_file = os.path.join(DATA_DIR, f"unified_data_{currency}.csv")
            if not os.path.exists(unified_file):
                continue

            df_unified = pd.read_csv(unified_file, low_memory=False)
            if np.issubdtype(df_unified["date"].dtype, np.number):
                df_unified["date"] = pd.to_datetime(df_unified["date"], unit="s")
            else:
                df_unified["date"] = pd.to_datetime(df_unified["date"])
            df_unified.sort_values("date", inplace=True)

            current_currency = (
                df_unified["series"].iloc[0]
                if "series" in df_unified.columns
                else currency
            )

            if allowed_series:
                cur_series = str(current_currency)
                cur_underscore = cur_series.replace("/", "_")
                if (cur_series not in allowed_series) and (
                    cur_underscore not in allowed_underscore
                ):
                    continue

            if current_currency in data_by_currency:
                data_by_currency[current_currency]["unified"] = df_unified
            else:
                data_by_currency[current_currency] = {"unified": df_unified}

    return data_by_currency


def remove_low_variance_features(X, variance_threshold=1e-6):
    """
    Удаляет признаки с очень низкой дисперсией (почти константные) и полностью пустые.
    """
    X_num = X.select_dtypes(include=[np.number])
    if X_num.empty:
        return X

    nan_cols = X_num.columns[X_num.isna().all()].tolist()
    if nan_cols:
        logger.info(f"⚠️ Обнаружено {len(nan_cols)} полностью пустых признаков. Удаляем.")
        X = X.drop(columns=nan_cols)
        X_num = X_num.drop(columns=nan_cols)
        
    variances = X_num.var()
    low_variance_cols = variances[variances < variance_threshold].index.tolist()
    
    if low_variance_cols:
        logger.info(f"⚠️ Обнаружено {len(low_variance_cols)} низковариативных признаков. Удаляем: {low_variance_cols[:10]}...")
        X = X.drop(columns=low_variance_cols)
    
    return X


def remove_collinear_features(X, threshold=0.98, method='correlation'):
    """
    Улучшенное удаление мультиколлинеарных признаков.
    
    Parameters:
    -----------
    X : pd.DataFrame
        DataFrame с признаками
    threshold : float
        Порог корреляции для удаления
    method : str
        'correlation' - использует корреляцию
        'vif' - использует VIF (Variance Inflation Factor) - более точный метод
    """
    X_num = X.select_dtypes(include=[np.number])
    if X_num.empty:
        return X

    if method == 'vif':
        try:
            from statsmodels.stats.outliers_influence import variance_inflation_factor

            vif_data = pd.DataFrame()
            vif_data["Feature"] = X_num.columns
            vif_data["VIF"] = [variance_inflation_factor(X_num.values, i) 
                              for i in range(len(X_num.columns))]

            high_vif = vif_data[vif_data["VIF"] > 10]["Feature"].tolist()
            
            if high_vif:
                logger.info(f"⚠️ Обнаружено {len(high_vif)} признаков с высоким VIF. Удаляем: {high_vif[:10]}...")
                return X.drop(columns=high_vif)
        except ImportError:
            logger.warning("statsmodels не установлен, используем метод корреляции")
            method = 'correlation'

    if method == 'correlation':
        corr_matrix = X_num.corr().abs()
        upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))

        to_drop = set()
        for col in upper.columns:
            if col in to_drop:
                continue
            high_corr = upper[col][upper[col] > threshold]
            for other_col in high_corr.index:
                if other_col in to_drop:
                    continue
                if X_num[col].var() < X_num[other_col].var():
                    to_drop.add(col)
                    break
                else:
                    to_drop.add(other_col)
        
        to_drop = list(to_drop)

        if to_drop:
            logger.info(f"⚠️ Обнаружено {len(to_drop)} мультиколлинеарных признаков. Удаляем: {to_drop[:10]}...")
            return X.drop(columns=to_drop)
    
    return X


def remove_unstable_features(X, y, stability_threshold=0.1, window_size=100):
    """
    Удаляет признаки с нестабильной корреляцией с целевой переменной.
    
    Parameters:
    -----------
    X : pd.DataFrame
        DataFrame с признаками
    y : pd.Series
        Целевая переменная
    stability_threshold : float
        Максимальное стандартное отклонение корреляции для сохранения признака
    window_size : int
        Размер окна для вычисления скользящей корреляции
    """
    X_num = X.select_dtypes(include=[np.number])
    if X_num.empty or len(X_num) < window_size * 2:
        return X
    
    unstable_features = []
    
    for col in X_num.columns:
        rolling_corr = X_num[col].rolling(window=window_size).corr(y)
        rolling_corr = rolling_corr.dropna()
        
        if len(rolling_corr) > 0:
            corr_std = rolling_corr.std()

            if corr_std > stability_threshold:
                unstable_features.append(col)
    
    if unstable_features:
        logger.info(f"⚠️ Обнаружено {len(unstable_features)} нестабильных признаков. Удаляем: {unstable_features[:10]}...")
        return X.drop(columns=unstable_features)
    
    return X


def save_model_with_metadata(
    model, name, currency, data, metrics=None, model_type=None
):
    safe_currency = currency.replace("/", "_").replace("\\", "_")
    model_name_full = f"{name}_{safe_currency}"

    if model_type == "pytorch":
        model_path = os.path.join(MODEL_DIR, f"{model_name_full}.pkl")
        torch.save(model.state_dict(), model_path)
    else:
        model_path = os.path.join(MODEL_DIR, f"{model_name_full}.pkl")
        joblib.dump(model, model_path)

    if "unified" in data:
        df_for_date = data["unified"]
    elif "processed" in data:
        df_for_date = data["processed"]
    else:
        raise ValueError("Data must contain either 'unified' or 'processed'")

    last_date = df_for_date["date"].max()
    if pd.notnull(last_date):
        if isinstance(last_date, pd.Timestamp):
            last_date = last_date.strftime("%Y-%m-%d %H:%M:%S")
    else:
        last_date = "unknown"

    metadata = {
        "model_name": model_name_full,
        "currency": currency,
        "last_processed_date": last_date,
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    if model_type is not None:
        metadata["model_type"] = model_type
    if metrics is not None:
        metadata["relative_metrics"] = metrics
    if hasattr(model, "feature_columns"):
        metadata["feature_columns"] = model.feature_columns
    if hasattr(model, "top_features"):
        metadata["top_features"] = model.top_features
    if model_type == "pytorch":
        arch_params = {}

        metadata["arch_params"] = arch_params
    meta_path = os.path.join(MODEL_DIR, f"{model_name_full}_meta.json")
    with open(meta_path, "w") as f:
        json.dump(_json_safe(metadata), f, indent=4)

    logger.info(
        f"✅ Модель {model_name_full} сохранена по пути: {model_path} с метаданными: {meta_path}"
    )


param_grids = {
    "xgb": {
        "n_estimators": (300, 1500),
        "max_depth": (3, 10),
        "learning_rate": (0.005, 0.15),
        "subsample": (0.6, 1.0),
        "colsample_bytree": (0.4, 0.9),
        "reg_alpha": (0, 5),
        "reg_lambda": (0, 5),
        "min_child_weight": (1, 10),
        "gamma": (0, 3),
    },
    "lgb": {
        "n_estimators": (300, 1500),
        "learning_rate": (0.005, 0.15),
        "num_leaves": (20, 200),
        "max_depth": (3, 10),
        "subsample": (0.6, 1.0),
        "colsample_bytree": (0.4, 0.9),
        "reg_alpha": (0, 5),
        "reg_lambda": (0, 5),
        "min_child_samples": (20, 100),
        "min_child_weight": (0.001, 10),
    },
    "catboost": {
        "iterations": (300, 1500),
        "depth": (4, 10),
        "learning_rate": (0.005, 0.15),
        "l2_leaf_reg": (1, 15),
        "border_count": (32, 255),
        "bagging_temperature": (0, 5),
        "random_strength": (0, 5),
    },
    # Фаза 3.4 — LogReg как diversity-модель. Грид l1/l2 НЕ менять (Optuna не
    # разрешает менять categorical-choices в существующей студии → падение
    # "dynamic value space"). Скорость держим СОЛВЕРОМ в train_model_on_fold:
    # l2→lbfgs (быстр), l1→liblinear+max_iter=300 (детерминирован, не молотит как
    # saga на дублях raw+scaled). После дедупа фич (3.7) l1 станет ещё быстрее.
    "logreg": {
        "C": (1e-3, 1e2),
        "penalty": ["l1", "l2"],
    },
    # Фаза 3.4 — LSTM (BiLSTM+attention) sequence-модель. Тюнится на скользящих
    # окнах (make_sequences); GPU-дорого → запускать с малым --trials (20-30).
    "lstm": {
        "hidden_size": [64, 128, 256],
        "num_layers": (1, 3),
        "dropout": (0.1, 0.5),
        "lr": (1e-4, 1e-2),
        "attention_heads": [1, 2, 4],
        "seq_len": [24, 48, 72],
    },
}

# Tuning-эпохи LSTM держим малыми (полное обучение — в train pipeline);
# здесь нужна лишь относительная сортировка гиперпараметров.
LSTM_TUNE_EPOCHS = 25
LSTM_TUNE_PATIENCE = 5


def _expand_proba_to_3(proba: np.ndarray, classes) -> np.ndarray:
    """Разворачивает predict_proba (по classes_ модели) в полные 3 колонки
    [0,1,2] — на случай, если в фолде не все классы. Renormalise."""
    classes = [int(c) for c in classes]
    if proba.shape[1] == 3 and classes == [0, 1, 2]:
        return proba
    full = np.full((proba.shape[0], 3), 1e-9, dtype=float)
    for j, c in enumerate(classes):
        if 0 <= c <= 2:
            full[:, c] = proba[:, j]
    return full / full.sum(axis=1, keepdims=True)


def _lstm_fold_loss(X_train_fold, y_train_fold, X_val_fold, y_val_fold, params):
    """Один LSTM-фолд: scale → make_sequences → fit → log_loss. Возвращает inf
    если фолд короче seq_len (не хватает окон)."""
    from sklearn.preprocessing import StandardScaler
    from crypto_analysis.ml_models.lstm_model import LSTMClassifier

    seq_len = int(params["seq_len"])
    sc = StandardScaler().fit(X_train_fold.to_numpy(dtype=float))
    xtr2d = sc.transform(X_train_fold.to_numpy(dtype=float)).astype(np.float32)
    xva2d = sc.transform(X_val_fold.to_numpy(dtype=float)).astype(np.float32)

    xtr = LSTMClassifier.make_sequences(xtr2d, seq_len)
    xva = LSTMClassifier.make_sequences(xva2d, seq_len)
    if len(xtr) < 10 or len(xva) < 5:
        return float("inf")
    ytr = y_train_fold.to_numpy()[seq_len - 1:]
    yva = y_val_fold.to_numpy()[seq_len - 1:]

    clf = LSTMClassifier(
        n_classes=3,
        hidden_size=int(params["hidden_size"]),
        num_layers=int(params["num_layers"]),
        dropout=float(params["dropout"]),
        attention_heads=int(params["attention_heads"]),
        lr=float(params["lr"]),
        max_epochs=LSTM_TUNE_EPOCHS,
        patience=LSTM_TUNE_PATIENCE,
        seed=42,
    )
    clf.fit(xtr, ytr)
    proba = _expand_proba_to_3(clf.predict_proba(xva), clf.classes_)
    return log_loss(yva, proba, labels=[0, 1, 2])


def get_param_grid(model_type):
    return param_grids[model_type]


def get_best_params(
    X_train,
    y_train,
    model_type,
    currency,
    horizon,
    n_splits=5,
    n_iter=100,
    nn_params=None,
    param_grids=None,
    class_weights_tensor=None,
    force_retune=False,
    patience=EARLY_STOP_PATIENCE,
):
    safe_currency = currency.replace("/", "_")
    params_dir = os.path.join("hyperparams", safe_currency)
    os.makedirs(params_dir, exist_ok=True)
    model_name_full = f"{model_type}_{horizon}"
    params_file = os.path.join(params_dir, f"{model_name_full}_best_params.json")

    if os.path.exists(params_file) and not force_retune:
        logging.info(f"✅ Загрузка лучших параметров из {params_file}")
        with open(params_file, "r") as f:
            return json.load(f)

    logging.info(f"⏳ Оптимизация с Optuna для {model_name_full}...")

    X_objective, y_objective = X_train, y_train

    # Нормализация грида: bulk_tune_all передаёт грид ОДНОЙ модели
    # (get_param_grid(model_type) → {param: spec}); другие вызовы могут дать
    # полный словарь {model_type: grid} или None. Сводим к grid_for_model.
    if param_grids is None:
        grid_for_model = get_param_grid(model_type)
    elif (
        isinstance(param_grids, dict)
        and model_type in param_grids
        and isinstance(param_grids[model_type], dict)
    ):
        grid_for_model = param_grids[model_type]
    else:
        grid_for_model = param_grids

    def objective(trial):
        logging.info(f"--- 🚀 Начало испытания Optuna #{trial.number} ---")
        params = {}
        if model_type in ["xgb", "lgb", "catboost"]:
            params = {
                key: trial.suggest_categorical(key, value)
                if isinstance(value[0], str)
                else trial.suggest_int(key, value[0], value[1])
                if isinstance(value[0], int)
                else trial.suggest_float(key, value[0], value[1])
                for key, value in grid_for_model.items()
            }
        elif model_type == "logreg":
            params["C"] = trial.suggest_float(
                "C", grid_for_model["C"][0], grid_for_model["C"][1], log=True)
            params["penalty"] = trial.suggest_categorical(
                "penalty", grid_for_model["penalty"])
        elif model_type == "lstm":
            g = grid_for_model
            params["hidden_size"] = trial.suggest_categorical("hidden_size", g["hidden_size"])
            params["num_layers"] = trial.suggest_int("num_layers", g["num_layers"][0], g["num_layers"][1])
            params["dropout"] = trial.suggest_float("dropout", g["dropout"][0], g["dropout"][1])
            params["lr"] = trial.suggest_float("lr", g["lr"][0], g["lr"][1], log=True)
            params["attention_heads"] = trial.suggest_categorical("attention_heads", g["attention_heads"])
            params["seq_len"] = trial.suggest_categorical("seq_len", g["seq_len"])

        params['random_state'] = 42

        if model_type == "xgb":
            params.update(
                {
                    "tree_method": "hist",
                    "device": "cuda",
                    "objective": "multi:softprob",
                    "eval_metric": "mlogloss",
                    "num_class": 3,
                }
            )
        elif model_type == "lgb":
            params.update(
                {
                    "device": "gpu",
                    "objective": "multiclass",
                    "num_class": 3,
                    "metric": "multi_logloss",
                    "verbosity": -1,
                    "is_unbalance": True,
                }
            )
        elif model_type == "catboost":
            params.update(
                {
                    "task_type": "GPU",
                    "devices": "0",
                    "loss_function": "MultiClass",
                    "eval_metric": "MultiClass",
                }
            )

        tscv = TimeSeriesSplit(n_splits=n_splits)
        loss_scores = []

        for i, (train_idx, val_idx) in enumerate(tscv.split(X_objective)):
            logging.info(f"  - Фолд {i+1}/{n_splits}: Подготовка данных...")
            X_train_fold, X_val_fold = X_objective.iloc[train_idx].copy(), X_objective.iloc[val_idx].copy()
            y_train_fold, y_val_fold = y_objective.iloc[train_idx], y_objective.iloc[val_idx]

            if model_type == "xgb":
                categorical_cols = X_train_fold.select_dtypes(include=['object', 'category']).columns
                if len(categorical_cols) > 0:
                    X_train_fold = pd.get_dummies(X_train_fold, drop_first=True)
                    X_val_fold = pd.get_dummies(X_val_fold, drop_first=True)
                else:
                    X_train_fold = X_train_fold.copy()
                    X_val_fold = X_val_fold.copy()

                train_cols = X_train_fold.columns
                val_cols = X_val_fold.columns

                if len(train_cols) == 0:
                    raise ValueError(f"После обработки данных не осталось признаков для обучения. Исходное количество: {X_objective.shape[1]}")

                missing_in_val = set(train_cols) - set(val_cols)
                if missing_in_val:
                    add_df = pd.DataFrame({col: 0 for col in missing_in_val}, index=X_val_fold.index)
                    X_val_fold = pd.concat([X_val_fold, add_df], axis=1)

                missing_in_train = set(val_cols) - set(train_cols)
                if missing_in_train:
                    add_df = pd.DataFrame({col: 0 for col in missing_in_train}, index=X_train_fold.index)
                    X_train_fold = pd.concat([X_train_fold, add_df], axis=1)
                
                X_val_fold = X_val_fold[X_train_fold.columns]

            logging.info(f"  - Фолд {i+1}/{n_splits}: Обучение модели...")
            if model_type == "lstm":
                loss = _lstm_fold_loss(
                    X_train_fold, y_train_fold, X_val_fold, y_val_fold, params
                )
            else:
                model = train_model_on_fold(
                    X_train_fold, y_train_fold, model_type=model_type.split("_")[0], params=params
                )
                y_pred_proba = model.predict_proba(X_val_fold)
                loss = log_loss(y_val_fold, y_pred_proba, labels=[0, 1, 2])
            logging.info(f"  - Фолд {i+1}/{n_splits}: Loss = {loss:.4f}")
            loss_scores.append(loss)
            trial.report(loss, i)
            if trial.should_prune():
                logging.info(f"  - Испытание #{trial.number} прервано (pruned).")
                raise optuna.TrialPruned()

            if model_type != "lstm":
                del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        mean_loss = np.mean(loss_scores) if loss_scores else float("inf")
        logging.info(f"--- ✅ Испытание #{trial.number} завершено. Средний Loss: {mean_loss:.4f} ---")
        return mean_loss

    # SQLite storage для инкрементального накопления (Фаза 3.0.5). Имя студии и
    # URL — через build_study_name/OPTUNA_STORAGE_URL (единый формат в одном месте;
    # версия freeze в имени → смена состава фич/таргета создаёт новую студию).
    storage_url = OPTUNA_STORAGE_URL
    study_name = build_study_name(currency, horizon, model_type)

    study = optuna.create_study(
        study_name=study_name,
        storage=storage_url,
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=42, multivariate=True, group=True),
        pruner=optuna.pruners.MedianPruner(),
        load_if_exists=True,
    )
    
    # Резюм по ТОТАЛУ триалов (все состояния — complete/pruned/fail, «с прунами»):
    # студия SQLite = источник истины. n_iter = целевое ЧИСЛО ТРИАЛОВ ВСЕГО
    # (warmup=50, полный=110). Прунинг идёт в бюджет → прогрев глушится ровно на
    # n_iter попытках, а не гоняется за n_iter ЗАВЕРШЁННЫХ (иначе прунинг съедал
    # бюджет и студия «залипала»). force_retune тут НЕ участвует — он только
    # обходит устаревший JSON-кэш выше (строка ~504).
    existing = len(study.trials)
    if existing == 0:
        seed = _warmstart_seed_params(
            study_name, study_name.rsplit("__v", 1)[0] + "__v", storage_url,
        )
        if seed:
            try:
                study.enqueue_trial(seed, skip_if_exists=True)
                logging.info(f"🌱 {study_name}: warm-start от прошлого оптимума "
                             f"({len(seed)} параметров).")
            except Exception as exc:
                logging.debug(f"warm-start enqueue пропущен: {exc}")
    n_trials_to_run = max(0, n_iter - existing)
    try:
        best_number = study.best_trial.number
    except ValueError:
        best_number = None
    if n_trials_to_run > 0 and _plateaued(existing, best_number, patience):
        logging.info(f"⏹️ {study_name}: плато — лучший #{best_number}, "
                     f"{existing - 1 - best_number} триалов без улучшения "
                     f"(≥ patience={patience}). Стоп на {existing} триалах.")
    elif n_trials_to_run > 0:
        logging.info(f"⏳ {study_name}: есть {existing} триалов, докручиваем "
                     f"до {n_iter} (early-stop patience={patience})...")
        study.optimize(objective, n_trials=n_trials_to_run,
                       callbacks=[_make_early_stop(patience)] if patience else None)
    else:
        logging.info(f"✅ {study_name}: уже {existing} ≥ {n_iter} триалов — пропуск.")

    try:
        best_params = study.best_params
    except ValueError:
        logging.warning(f"⚠️ {study_name}: нет завершённых триалов (все pruned/fail) — "
                        f"дефолтные параметры.")
        return {}
    save_best_params(best_params, params_file)
    logging.info(f"✅ Лучшие параметры для {model_name_full}: {best_params}")
    return best_params

def optuna_xgb_tune(X, y, n_trials=30, test_size=0.2, random_state=42):
    def objective(trial):
        params = {
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "n_estimators": trial.suggest_int("n_estimators", 50, 300),
            "gamma": trial.suggest_float("gamma", 0, 5),
            "reg_alpha": trial.suggest_float("reg_alpha", 0, 2),
            "reg_lambda": trial.suggest_float("reg_lambda", 0, 2),
            "tree_method": "gpu_hist",
            "objective": "reg:squarederror",
            "eval_metric": "rmse",
        }
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        model = xgb.XGBRegressor(**params, verbosity=0, n_jobs=1)
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            early_stopping_rounds=10,
            verbose=False,
        )
        preds = model.predict(X_val)
        score = mean_squared_error(y_val, preds, squared=False)
        trial.report(score, 0)
        if trial.should_prune():
            raise optuna.TrialPruned()
        return score

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials)
    logger.info("Лучшие параметры:", study.best_params)
    logger.info("Лучший RMSE:", study.best_value)
    return study.best_params, study.best_value
