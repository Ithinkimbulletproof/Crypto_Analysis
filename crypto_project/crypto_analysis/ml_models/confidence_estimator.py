import numpy as np
import pandas as pd
import statsmodels.api as sm


def predict_with_confidence(meta_model, X, alpha=0.05):
    X_with_const = sm.add_constant(X, has_constant="add")

    predictions = meta_model.get_prediction(X_with_const)
    pred_summary = predictions.summary_frame(alpha=alpha)

    pred_mean = pred_summary["mean"].values
    lower = pred_summary["obs_ci_lower"].values
    upper = pred_summary["obs_ci_upper"].values
    confidence_level = (1 - alpha) * 100

    return pred_mean, lower, upper, confidence_level
