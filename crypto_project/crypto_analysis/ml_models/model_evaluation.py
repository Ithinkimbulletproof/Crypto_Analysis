import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error


def evaluate_model(model, X_test, y_test, model_name):
    predictions = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    mae = mean_absolute_error(y_test, predictions)
    mape = np.mean(np.abs((y_test - predictions) / y_test)) * 100

    print(f"Модель: {model_name}")
    print(f"RMSE: {rmse:.4f}")
    print(f"MAE: {mae:.4f}")
    print(f"MAPE: {mape:.2f}%")
    print("-" * 30)

    return {"RMSE": rmse, "MAE": mae, "MAPE": mape}
