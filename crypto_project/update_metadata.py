import json
import os

MODEL_DIR = "models"

feature_columns = [
    "open_price",
    "high_price",
    "low_price",
    "close_price",
    "volume",
    "ADX_14",
    "ATR_14",
    "BBANDS_Lower",
    "BBANDS_Middle",
    "BBANDS_Upper",
    "EMA_50",
    "MACD",
    "MACD_Hist",
    "MACD_Signal",
    "OBV",
    "RSI_14",
    "SMA_20",
    "STOCH_SlowD",
    "STOCH_SlowK",
    "VWAP",
    "hour",
    "day_of_week",
    "date_numeric",
]

models = ["xgb", "lgb", "catboost"]
horizons = ["1h", "24h"]
currencies = ["BTC_USDT"]

for currency in currencies:
    for model in models:
        for horizon in horizons:
            meta_file = os.path.join(
                MODEL_DIR, f"{model}_{horizon}_{currency}_meta.json"
            )
            if os.path.exists(meta_file):
                try:
                    with open(meta_file, "r") as f:
                        metadata = json.load(f)

                    metadata["feature_columns"] = feature_columns

                    with open(meta_file, "w") as f:
                        json.dump(metadata, f, indent=4)

                    print(f"Обновлен файл: {meta_file}")
                except Exception as e:
                    print(f"Ошибка при обновлении {meta_file}: {str(e)}")
            else:
                print(f"Файл не найден: {meta_file}")
