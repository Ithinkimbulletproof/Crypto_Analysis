import logging
import os
import json
import numpy as np
import pandas as pd
import warnings
import torch
import torch.nn.functional as F
import joblib

from crypto_analysis.ml_models.sequential_models import GRUModel, TFTWrapper
from pytorch_forecasting import TemporalFusionTransformer
from crypto_analysis.ml_models.tree_models import DataTransformer

warnings.filterwarnings("ignore", category=RuntimeWarning, module="sklearn")
warnings.filterwarnings("ignore", category=RuntimeWarning, module="numpy")

MODEL_DIR = "models"
DATA_DIR = "data_exports"
HORIZONS = ["1h", "24h"]
CONFIDENCE_THRESHOLD = 0.70


def load_model_and_transformer(currency, horizon):
    """Загружает все необходимые модели и трансформеры для одного пайплайна."""
    models = {}
    base_model_names = ["xgb", "lgb", "catboost", "gru", "tft"]
    
    for name in base_model_names:
        model_name_with_horizon = f"{name}_{horizon}"
        meta_path = os.path.join(MODEL_DIR, f"{model_name_with_horizon}_{currency}_meta.json")
        if not os.path.exists(meta_path):
            continue

        with open(meta_path, "r") as f:
            metadata = json.load(f)
        
        model_type = metadata.get("model_type")
        model_path_pkl = os.path.join(MODEL_DIR, f"{model_name_with_horizon}_{currency}.pkl")
        model_path_pt = os.path.join(MODEL_DIR, f"{model_name_with_horizon}_{currency}.pt")

        if model_type == "pytorch" and os.path.exists(model_path_pkl):
            arch_params = metadata.get("arch_params", {})
            if "gru" in name:
                model = GRUModel(**arch_params)
            else:
                logging.warning(f"Неизвестный тип pytorch модели для {name}")
                continue
            model.load_state_dict(torch.load(model_path_pkl))
            model.to("cuda" if torch.cuda.is_available() else "cpu")
            model.eval()
            models[name] = model
        elif model_type == "pytorch_forecasting" and os.path.exists(model_path_pt):
            arch_params = metadata.get("arch_params", {})
            if not arch_params:
                logging.error(f"Не найдены параметры архитектуры для TFT модели: {meta_path}")
                continue

            model_wrapper = TFTWrapper(horizon=horizon, **arch_params)

            df_path = os.path.join(DATA_DIR, f"processed_data_{currency}.csv")
            if not os.path.exists(df_path):
                 logging.error(f"Не найден файл с данными {df_path} для инициализации TFT")
                 continue
            df = pd.read_csv(df_path, parse_dates=['date'])
            training_dataset = model_wrapper._prepare_data(df)

            tft_model = TemporalFusionTransformer.from_dataset(
                training_dataset,
                **arch_params 
            )

            tft_model.load_state_dict(torch.load(model_path_pt))

            model_wrapper.model = tft_model
            model_wrapper.model.to("cuda" if torch.cuda.is_available() else "cpu")
            model_wrapper.model.eval()
            models[name] = model_wrapper
        elif os.path.exists(model_path_pkl):
            models[name] = joblib.load(model_path_pkl)

    stacking_name = f"stacking_{horizon}"
    stacking_path = os.path.join(MODEL_DIR, f"{stacking_name}_{currency}.pkl")
    if os.path.exists(stacking_path):
        models['stacking'] = joblib.load(stacking_path)

    transformers = {}
    tree_path = os.path.join(MODEL_DIR, f"transformer_tree_{currency}_{horizon}.joblib")
    if os.path.exists(tree_path):
        transformers["tree"] = DataTransformer.load(tree_path)
    
    seq_path = os.path.join(MODEL_DIR, f"transformer_seq_{currency}_{horizon}.joblib")
    if os.path.exists(seq_path):
        transformers["seq"] = DataTransformer.load(seq_path)

    return models, transformers


def make_predictions(window, lookback=24, currency=None, loaded_models=None, loaded_transformers=None, horizons_to_predict=None):
    if currency is None:
        currency = window["series"].iloc[0].replace("/", "_")

    if len(window) < lookback:
        raise ValueError(f"Недостаточно данных для предсказания: нужно {lookback}, есть {len(window)}")

    results = {}
    
    horizons = horizons_to_predict if horizons_to_predict is not None else HORIZONS

    for horizon in horizons:
        if loaded_models is None or loaded_transformers is None:
            models, transformers = load_model_and_transformer(currency, horizon)
        else:
            models, transformers = loaded_models, loaded_transformers

        if not models or 'stacking' not in models or not transformers or 'seq' not in transformers or 'tree' not in transformers:
            logging.warning(f"Пропускаем горизонт {horizon} для {currency}: не найдены все необходимые модели или трансформеры.")
            continue
            
        transformer_seq = transformers["seq"]
        data_std = transformer_seq.transform(window.copy())
        
        X_gru, _ = transformer_seq.make_gru_pred_data(data_std)

        base_preds = []

        transformer_tree = transformers["tree"]
        for name in ["xgb", "lgb", "catboost"]:
            if name in models:
                X_tree = transformer_tree.transform(window.copy())
                
                X_tree = pd.DataFrame(X_tree, columns=transformer_tree.feature_cols_).fillna(0)
                
                model_to_predict = models[name]['model'] if isinstance(models[name], dict) else models[name]
                pred_proba = model_to_predict.predict_proba(X_tree.iloc[[-1]])[0]
                base_preds.append(pred_proba)

        device = "cuda" if torch.cuda.is_available() else "cpu"
        if 'gru' in models:
            X_gru_tensor = torch.tensor(X_gru[-1:], dtype=torch.float32).to(device)
            with torch.no_grad():
                out_gru = models['gru'](X_gru_tensor)
                base_preds.append(F.softmax(out_gru, dim=-1).cpu().numpy()[0])

        if 'tft' in models:
            tft_preds = models['tft'].predict(window)
            if tft_preds.ndim == 3:
                 tft_preds = tft_preds.reshape(-1, tft_preds.shape[-1])
            base_preds.append(tft_preds[0])

        if 'stacking' not in models or len(base_preds) != len(models) - 1:
            logging.error(f"Ошибка стэкинга для {currency} {horizon}: к-во предсказаний ({len(base_preds)}) не совпадает с к-вом базовых моделей ({len(models) - 1}).")
            continue

        stacking_input = np.array(base_preds).reshape(1, -1)
        final_proba = models['stacking'].predict_proba(stacking_input)[0]

        highest_proba = np.max(final_proba)
        predicted_class = np.argmax(final_proba)
        signal = "HOLD"
        if highest_proba > CONFIDENCE_THRESHOLD:
            if predicted_class == 2: signal = "LONG"
            elif predicted_class == 0: signal = "SHORT"

        results[horizon] = {
            "signal": signal,
            "confidence": float(highest_proba),
            "probabilities": final_proba.tolist(),
        }
        
    return results


def run_predictions(lookback=24):
    unified_files = [
        f for f in os.listdir(DATA_DIR)
        if f.startswith("unified_data_") and f.endswith(".csv")
    ]

    if not unified_files:
        logging.error(f"В папке {DATA_DIR} не найдено файлов unified_data_*.csv")
        return

    for file_path in unified_files:
        currency_name = file_path.replace("unified_data_", "").replace(".csv", "")
        try:
            logging.info(f"Запуск предсказаний для {currency_name}...")
            full_data = pd.read_csv(os.path.join(DATA_DIR, file_path))
            window = full_data.tail(lookback)
            
            predictions = make_predictions(window, lookback, currency=currency_name)

            pred_dir = "latest_predictions"
            os.makedirs(pred_dir, exist_ok=True)
            pred_file = os.path.join(pred_dir, f"prediction_{currency_name}.json")
            with open(pred_file, "w") as f:
                json.dump(predictions, f, indent=4)
            logging.info(f"Предсказания для {currency_name} сохранены в {pred_file}")

        except Exception as e:
            logging.error(f"Ошибка при обработке {currency_name}: {e}")

    logging.info("Все предсказания завершены!")
