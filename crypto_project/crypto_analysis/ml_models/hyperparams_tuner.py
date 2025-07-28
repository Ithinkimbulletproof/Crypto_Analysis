import pandas as pd
import numpy as np
import optuna
import os
import json
import gc
import warnings
import logging
import torch
import joblib
from datetime import datetime
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import log_loss, mean_squared_error
from sklearn.model_selection import train_test_split
from crypto_analysis.ml_models.tree_models import DataTransformer
from crypto_analysis.ml_models.sequential_models import train_gru_model, TFTWrapper
import xgboost as xgb
from pytorch_forecasting.data.timeseries import TimeSeriesDataSet
from pytorch_forecasting.metrics import CrossEntropy

warnings.filterwarnings("ignore", category=RuntimeWarning, module="sklearn")
warnings.filterwarnings("ignore", category=RuntimeWarning, module="numpy")
warnings.filterwarnings("ignore", message=".*Falling back to prediction using DMatrix.*", module="xgboost")

logging.getLogger("lightgbm").setLevel(logging.ERROR)
logger = logging.getLogger(__name__)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "models"
)
os.makedirs(MODEL_DIR, exist_ok=True)
DATA_DIR = "data_exports"

feature_cache = {}


def save_best_params(params, filename):
    with open(filename, "w") as f:
        json.dump(params, f, indent=4)


def load_best_params(filename):
    with open(filename, "r") as f:
        return json.load(f)


def load_and_preprocess_data_by_currency():
    data_by_currency = {}
    for filename in os.listdir(DATA_DIR):
        if filename.startswith("processed_data_") and filename.endswith(".csv"):
            currency = filename[len("processed_data_") : -len(".csv")]
            processed_file = os.path.join(DATA_DIR, f"processed_data_{currency}.csv")
            if os.path.exists(processed_file):
                df_processed = pd.read_csv(processed_file, low_memory=False)

                if np.issubdtype(df_processed["date"].dtype, np.number):
                    df_processed["date"] = pd.to_datetime(df_processed["date"], unit="s")
                else:
                    df_processed["date"] = pd.to_datetime(df_processed["date"])

                df_processed.sort_values("date", inplace=True)
                current_currency = df_processed['series'].iloc[0] if 'series' in df_processed.columns else currency
                data_by_currency[current_currency] = {
                    "unified": df_processed,
                    "processed": df_processed,
                }
        elif filename.startswith("unified_data_") and filename.endswith(".csv"):
            currency = filename[len("unified_data_") : -len(".csv")]
            unified_file = os.path.join(DATA_DIR, f"unified_data_{currency}.csv")
            if os.path.exists(unified_file):
                df_unified = pd.read_csv(unified_file, low_memory=False)
                if np.issubdtype(df_unified["date"].dtype, np.number):
                    df_unified["date"] = pd.to_datetime(df_unified["date"], unit="s")
                else:
                    df_unified["date"] = pd.to_datetime(df_unified["date"])
                df_unified.sort_values("date", inplace=True)
                
                current_currency = df_unified['series'].iloc[0] if 'series' in df_unified.columns else currency

                if current_currency in data_by_currency:
                    data_by_currency[current_currency]["unified"] = df_unified
                else:
                    data_by_currency[current_currency] = {"unified": df_unified}
    return data_by_currency


def select_features_per_target(
    X_all,
    y,
    target_column,
    var_threshold=1e-4,
    corr_threshold=0.05,
):
    cache_key = hash((id(X_all), id(y), target_column, var_threshold, corr_threshold))
    if cache_key in feature_cache:
        return feature_cache[cache_key]

    X = X_all.select_dtypes(include=[np.number])

    variances = X.var()
    valid_variances = variances.dropna()
    features_high_var = valid_variances.index[valid_variances > var_threshold].tolist()

    X_filtered = X[features_high_var]

    corr = X_filtered.corrwith(y[target_column]).abs()
    valid_corr = corr.dropna()
    selected_features = valid_corr.index[valid_corr > corr_threshold].tolist()

    feature_cache[cache_key] = selected_features
    logger.info(f"✅ Отобраны признаки для {target_column}: {selected_features}")
    return selected_features


def save_model_with_metadata(
    model, name, currency, data, metrics=None, model_type=None
):
    safe_currency = currency.replace("/", "_").replace("\\", "_")
    model_name_full = f"{name}_{safe_currency}"

    if model_type == "pytorch_forecasting":
        model_path = os.path.join(MODEL_DIR, f"{model_name_full}.pt")
        if hasattr(model, 'model') and model.model is not None:
            torch.save(model.model.state_dict(), model_path)
        else:
            logger.error("Не удалось найти модель TFT внутри обертки для сохранения.")
            return
    elif model_type == "pytorch":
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
        if isinstance(model, torch.nn.Module) and "TFTWrapper" in str(type(model)):
            arch_params['learning_rate'] = model.lr
            arch_params['hidden_size'] = model.model.hparams.hidden_size
            arch_params['attention_head_size'] = model.model.hparams.attention_head_size
            arch_params['dropout'] = model.model.hparams.dropout
            arch_params['hidden_continuous_size'] = model.model.hparams.hidden_continuous_size
            arch_params['output_size'] = model.model.hparams.output_size

        metadata["arch_params"] = arch_params
    meta_path = os.path.join(MODEL_DIR, f"{model_name_full}_meta.json")
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=4)

    logger.info(
        f"✅ Модель {model_name_full} сохранена по пути: {model_path} с метаданными: {meta_path}"
    )


param_grids = {
    "xgb": {
        "n_estimators": (100, 200),
        "max_depth": (3, 5),
        "learning_rate": (0.01, 0.05),
        "subsample": (0.7, 0.9),
        "colsample_bytree": (0.7, 0.9),
    },
    "lgb": {
        "n_estimators": (100, 200),
        "learning_rate": (0.01, 0.05),
        "num_leaves": (20, 50),
        "bagging_fraction": (0.7, 0.9),
        "feature_fraction": (0.7, 0.9),
    },
    "catboost": {
        "iterations": (100, 200),
        "depth": (4, 6),
        "learning_rate": (0.01, 0.05),
        "l2_leaf_reg": (1, 5),
    },
}


def get_param_grid(model_type):
    return param_grids[model_type]


def get_best_params(
    X_train,
    y_train,
    model_type,
    currency,
    horizon,
    n_splits=3,
    n_iter=25,
    nn_params=None,
    param_grids=None,
    class_weights_tensor=None,
    force_retune=False,
):
    params_dir = os.path.join("hyperparams", currency)
    os.makedirs(params_dir, exist_ok=True)
    safe_currency = currency.replace("/", "_")
    model_name_full = f"{model_type}_{horizon}"
    params_file = os.path.join(params_dir, f"{model_name_full}_best_params.json")

    if os.path.exists(params_file) and not force_retune:
        logging.info(f"✅ Загрузка лучших параметров из {params_file}")
        with open(params_file, "r") as f:
            return json.load(f)

    logging.info(f"⏳ Оптимизация с Optuna для {model_name_full}...")

    X_objective, y_objective = X_train, y_train

    from crypto_analysis.ml_models.tree_models import train_model_on_fold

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
                for key, value in param_grids[model_type].items()
            }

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
                X_train_fold = pd.get_dummies(X_train_fold, drop_first=True)
                X_val_fold = pd.get_dummies(X_val_fold, drop_first=True)

                train_cols = X_train_fold.columns
                val_cols = X_val_fold.columns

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

            del model
            gc.collect()

        mean_loss = np.mean(loss_scores) if loss_scores else float("inf")
        logging.info(f"--- ✅ Испытание #{trial.number} завершено. Средний Loss: {mean_loss:.4f} ---")
        return mean_loss

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=42),
        pruner=optuna.pruners.MedianPruner(),
    )
    study.optimize(objective, n_trials=n_iter)

    best_params = study.best_params
    save_best_params(best_params, params_file)
    logging.info(f"✅ Лучшие параметры для {model_name_full}: {best_params}")
    return best_params


def get_best_params_gru(
    df,
    lookback,
    target_horizon,
    currency,
    model_desc,
    n_iter=25,
    random_state=42,
    cv=2,
):
    params_dir = os.path.join("hyperparams", currency)
    os.makedirs(params_dir, exist_ok=True)
    params_file = os.path.join(params_dir, f"{model_desc}_best_params.json")

    if os.path.exists(params_file):
        return load_best_params(params_file)

    logger.info(f"⏳ Оптимизация с Optuna для {model_desc}...")

    def objective(trial):
        torch.cuda.empty_cache()
        hidden_size = trial.suggest_int("hidden_size", 16, 128)
        num_layers = trial.suggest_int("num_layers", 1, 2)
        dropout = trial.suggest_float("dropout", 0.0, 0.5)
        learning_rate = trial.suggest_float("learning_rate", 1e-4, 1e-2, log=True)
        batch_size = trial.suggest_categorical("batch_size", [16, 32, 64])

        transformer = DataTransformer(
            lookback=lookback, target_horizon=target_horizon, standardize=True
        )
        transformer.fit(df)
        X, y, _ = transformer.make_gru_data(df)
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        tscv = TimeSeriesSplit(n_splits=cv)
        ce_scores = []
        for i, (train_idx, val_idx) in enumerate(tscv.split(X)):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]
            model, _ = train_gru_model(
                X_train,
                X_val,
                y_train,
                y_val,
                batch_size=batch_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                dropout=dropout,
                learning_rate=learning_rate,
                epochs=100,
            )
            model.eval()
            with torch.no_grad():
                X_val_tensor = torch.tensor(X_val, dtype=torch.float32).to(device)
                y_val_tensor = (
                    torch.tensor(y_val, dtype=torch.long).to(device).squeeze()
                )
                y_pred_logits = model(X_val_tensor)
                criterion = torch.nn.CrossEntropyLoss()
                loss = criterion(y_pred_logits, y_val_tensor)
                ce_scores.append(loss.item())
            trial.report(loss.item(), i)
            if trial.should_prune():
                raise optuna.TrialPruned()
            del model
            torch.cuda.empty_cache()
        return np.mean(ce_scores) if ce_scores else float("inf")

    pruner = optuna.pruners.MedianPruner()
    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=random_state),
        pruner=pruner,
    )
    study.optimize(objective, n_trials=n_iter)

    best_params = study.best_params
    save_best_params(best_params, params_file)
    logger.info(f"✅ Лучшие параметры для {model_desc}: {best_params}")
    return best_params


def get_best_params_tft(
    df,
    currency,
    model_desc,
    n_iter=5, # Меньше итераций, т.к. TFT тяжелее
    random_state=42,
    cv=2,
):
    params_dir = os.path.join("hyperparams", currency)
    os.makedirs(params_dir, exist_ok=True)
    params_file = os.path.join(params_dir, f"{model_desc}_best_params.json")

    if os.path.exists(params_file):
        return load_best_params(params_file)
    
    logger.info(f"⏳ Оптимизация с Optuna для {model_desc}...")

    def objective(trial):
        torch.cuda.empty_cache()

        hidden_size = trial.suggest_categorical("hidden_size", [16, 32, 64])
        attention_head_size = trial.suggest_categorical("attention_head_size", [1, 2, 4])
        dropout = trial.suggest_float("dropout", 0.1, 0.3)
        learning_rate = trial.suggest_float("learning_rate", 1e-4, 1e-2, log=True)

        # TimeSeriesSplit не подходит для TFT напрямую, будем делить датафрейм
        train_size = int(len(df) * 0.8)
        train_df = df.iloc[:train_size]
        val_df = df.iloc[train_size:]

        model_params = {
            'hidden_size': hidden_size,
            'attention_head_size': attention_head_size,
            'dropout': dropout,
            'learning_rate': learning_rate,
            'output_size': 3,
            'loss': CrossEntropy()
        }
        
        try:
            tft_model = TFTWrapper(horizon='1h', **model_params)
            tft_model.train(train_df)
            
            # Валидация
            predict_dataloader = tft_model.model.predict(
                TimeSeriesDataSet.from_dataset(tft_model.dataset_params, val_df),
                mode="raw"
            )["prediction"]

            predictions = torch.softmax(predict_dataloader, dim=-1).cpu().numpy()
            
            # Для валидации нужно выровнять y_true
            # Это упрощенная валидация, т.к. to_dataloader создает сложный набор
            y_true = val_df['target'].values[-len(predictions):] 
            
            loss = log_loss(y_true, predictions, labels=[0, 1, 2])

        except Exception as e:
            logger.error(f"Ошибка в испытании Optuna для TFT: {e}")
            loss = float("inf") # Плохая метрика при ошибке

        del tft_model
        torch.cuda.empty_cache()

        return loss

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=random_state))
    study.optimize(objective, n_trials=n_iter)
    
    best_params = study.best_params
    save_best_params(best_params, params_file)
    logger.info(f"✅ Лучшие параметры для {model_desc}: {best_params}")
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
