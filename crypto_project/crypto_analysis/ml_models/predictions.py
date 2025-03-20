import os
import pandas as pd
import joblib
import numpy as np
import statsmodels.api as sm
from crypto_analysis.ml_models.xgb_lgbm_catboost import prepare_features


def prepare_features(df):
    df = df.copy()
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        five_years_ago = pd.Timestamp.now() - pd.DateOffset(years=5)
        df = df[df["date"] >= five_years_ago]
        df["hour"] = df["date"].dt.hour
        df["day_of_week"] = df["date"].dt.dayofweek
    cols_to_drop = ["cryptocurrency", "news_hour", "date_y", "entities"]
    df.drop(columns=cols_to_drop, inplace=True, errors="ignore")
    df.rename(columns=lambda x: x.replace(" ", "_"), inplace=True)
    if "close_price" not in df.columns:
        raise KeyError(
            f"Колонка 'close_price' отсутствует в DataFrame. Доступные колонки: {df.columns.tolist()}"
        )
    df["current_price"] = df["close_price"]
    df["lag_1h"] = df["close_price"].shift(1)
    df["lag_24h"] = df["close_price"].shift(24)
    df = df.dropna()
    return df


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
        columns=["close_price", "lag_1h", "lag_24h", "date"], errors="ignore"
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
    filename = f"meta_model_{horizon}_{currency}.pkl"
    path = os.path.join(model_dir, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Meta-модель не найдена: {path}")
    meta_model = joblib.load(path)
    return meta_model


def final_prediction_with_confidence(
    meta_model, predictions_csv_path, output_final_csv, currency, alpha=0.05
):
    df = pd.read_csv(predictions_csv_path)
    required_columns = ["pred_xgb", "pred_lgb", "pred_cat"]
    for col in required_columns:
        if col not in df.columns:
            raise KeyError(f"В CSV отсутствует колонка {col}. Проверьте входной файл.")

    X_stacking = df[required_columns].values

    if hasattr(meta_model, "get_prediction"):
        X_with_const = sm.add_constant(X_stacking, has_constant="add")
        predictions = meta_model.get_prediction(X_with_const)
        pred_summary = predictions.summary_frame(alpha=alpha)
        final_value = pred_summary["mean"].iloc[-1]
        lower = pred_summary["obs_ci_lower"].iloc[-1]
        upper = pred_summary["obs_ci_upper"].iloc[-1]
        confidence = max(0, 100 - ((upper - lower) / final_value * 100))
    else:
        final_value = meta_model.predict(X_stacking)[-1]
        confidence = None

    final_df = pd.DataFrame(
        {
            "currency": [currency],
            "final_prediction": [final_value],
            "confidence": [confidence],
        }
    )

    if not os.path.exists(os.path.dirname(output_final_csv)):
        os.makedirs(os.path.dirname(output_final_csv))
    final_df.to_csv(output_final_csv, index=False)
    print(f"🚀 Финальное предсказание сохранено в: {output_final_csv}")
    return final_value, confidence


def run_predictions():
    model_directory = "models"
    data_directory = "data_exports"
    base_predictions_directory = "predictions_exports"
    final_predictions_directory = "final_predictions_exports"
    report_directory = "reports"
    os.makedirs(report_directory, exist_ok=True)

    horizons = ["1h", "24h"]
    currency = "BTC_USDT"
    raw_csv_filename = "unified_data_BTC_USDT.csv"

    raw_csv_path = os.path.join(data_directory, raw_csv_filename)
    df_raw = pd.read_csv(raw_csv_path)
    df_raw["date"] = pd.to_datetime(df_raw["date"], errors="coerce")
    df_raw = df_raw.sort_values(by="date")
    current_price = df_raw["close_price"].iloc[-1]

    predictions = {}
    confidences = {}

    for horizon in horizons:
        print(f"\n🔎 Обработка горизонта: {horizon} для валюты: {currency}")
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
        final_pred, confidence = final_prediction_with_confidence(
            meta_model, predictions_csv_path, final_output_csv, currency
        )

        predictions[horizon] = final_pred
        confidences[horizon] = confidence

        print("-" * 60)
        print(f"Цена сейчас: {current_price:.2f}")
        print(f"Цена через {horizon}: {final_pred:.2f}")
        if confidence is not None:
            print(f"Уверенность: {confidence:.2f}%")
        else:
            print("Уровень уверенности не рассчитан")
        print("-" * 60)

    report_df = pd.DataFrame(
        {
            "current_price": [current_price],
            "price_1h": [predictions.get("1h")],
            "confidence_1h": [confidences.get("1h")],
            "price_24h": [predictions.get("24h")],
            "confidence_24h": [confidences.get("24h")],
        }
    )

    report_path = os.path.join(report_directory, "prediction_report.csv")
    report_df.to_csv(report_path, index=False)
    print(f"\n📄 Итоговый отчет сохранён: {report_path}")
    return report_df
