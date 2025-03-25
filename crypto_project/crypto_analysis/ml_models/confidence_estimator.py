import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm


def predict_with_confidence(meta_model, X, alpha=0.05, threshold=10, mean_price=None):
    X_with_const = sm.add_constant(X, has_constant="add")
    predictions = meta_model.get_prediction(X_with_const)
    pred_summary = predictions.summary_frame(alpha=alpha)

    pred_mean = pred_summary["mean"].values
    lower = pred_summary["obs_ci_lower"].values
    upper = pred_summary["obs_ci_upper"].values

    z = norm.ppf(1 - alpha / 2)
    meta_rmse = (upper[-1] - lower[-1]) / (2 * z)

    if mean_price is not None and mean_price > 0:
        meta_error_percent = (meta_rmse / mean_price) * 100
        confidence = max(0, 100 * (1 - (meta_error_percent / threshold)))
    else:
        confidence = (1 - alpha) * 100

    return pred_mean, lower, upper, confidence
