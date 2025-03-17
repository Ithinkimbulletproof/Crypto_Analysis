import os
import pandas as pd
import joblib
import numpy as np
from crypto_analysis.ml_models.xgb_lgbm_catboost import prepare_features


def load_base_model(model_dir, model_name, horizon, currency):
    filename = f"{model_name}_{horizon}_{currency}.pkl"
    path = os.path.join(model_dir, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Базовая модель {model_name} не найдена: {path}")
    return joblib.load(path)


def create_predictions_csv(
    model_dir,
    data_dir,
    output_dir,
    horizon,
    currency,
    raw_csv_filename,
    output_csv_filename,
):
    raw_csv_path = os.path.join(data_dir, raw_csv_filename)
    df_raw = pd.read_csv(raw_csv_path)

    df_processed = prepare_features(df_raw)
    X = df_processed.drop(
        columns=["close_price", "price_1h", "price_24h"], errors="ignore"
    )

    base_models = {}
    for model_name in ["xgb", "lgb", "catboost"]:
        base_models[model_name] = load_base_model(
            model_dir, model_name, horizon, currency
        )

    df_processed["pred_xgb"] = base_models["xgb"].predict(X.values)
    df_processed["pred_lgb"] = base_models["lgb"].predict(X.values)
    df_processed["pred_cat"] = base_models["catboost"].predict(X.values)

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    output_csv_path = os.path.join(output_dir, output_csv_filename)
    df_processed.to_csv(output_csv_path, index=False)
    print(
        f"✅ CSV с предсказаниями базовых моделей для {horizon} создан и сохранён: {output_csv_path}"
    )
    return output_csv_path


def load_meta_model(model_dir, horizon, currency):
    filename = f"meta_model_{horizon}_stacking_{currency}.pkl"
    path = os.path.join(model_dir, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Meta-модель не найдена: {path}")
    meta_model = joblib.load(path)
    return meta_model


def final_prediction(meta_model, predictions_csv_path, output_final_csv):
    df = pd.read_csv(predictions_csv_path)
    required_columns = ["pred_xgb", "pred_lgb", "pred_cat"]
    for col in required_columns:
        if col not in df.columns:
            raise KeyError(f"В CSV отсутствует колонка {col}. Проверьте входной файл.")

    X_stacking = df[required_columns].values
    df["final_prediction"] = meta_model.predict(X_stacking)

    if not os.path.exists(os.path.dirname(output_final_csv)):
        os.makedirs(os.path.dirname(output_final_csv))

    df.to_csv(output_final_csv, index=False)
    print(f"🚀 Финальные предсказания сохранены в: {output_final_csv}")
    return df["final_prediction"]


def run_predictions():
    model_directory = "models"
    data_directory = "data_exports"
    base_predictions_directory = "predictions_exports"
    final_predictions_directory = "final_predictions_exports"

    horizons = ["1h", "24h"]
    currency = "BTC_USDT"
    raw_csv_filename = "unified_data_BTC_USDT.csv"

    results = {}

    for horizon in horizons:
        base_output_csv = f"predictions_data_{horizon}.csv"
        final_output_csv = os.path.join(
            final_predictions_directory, f"final_predictions_{horizon}.csv"
        )

        predictions_csv_path = create_predictions_csv(
            model_directory,
            data_directory,
            base_predictions_directory,
            horizon,
            currency,
            raw_csv_filename,
            base_output_csv,
        )

        meta_model = load_meta_model(model_directory, horizon, currency)
        final_preds = final_prediction(
            meta_model, predictions_csv_path, final_output_csv
        )

        results[horizon] = final_preds
        print(f"\n📈 Финальные предсказания для горизонта {horizon}:")
        print(final_preds)

    return results
