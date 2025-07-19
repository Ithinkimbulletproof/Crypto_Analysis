import numpy as np
import pandas as pd
import torch
from crypto_analysis.ml_models.xgb_lgbm_catboost import DataTransformer


def stacking_predictions(
    base_models, X, df, horizon, lookback=24, transformer_dict=None
):
    predictions = []
    lengths = []

    for model_name, model in base_models.items():
        if model_name in ["xgb", "lgb", "catboost"]:
            feature_cols = getattr(model, "top_features", None) or getattr(
                model, "feature_columns", None
            )
            if feature_cols is not None:
                pred = model.predict(X[feature_cols])
            else:
                pred = model.predict(X)
            lengths.append(len(pred))
        elif model_name in ["gru", "gru_attention"]:
            transformer = (
                transformer_dict[model_name]
                if transformer_dict and model_name in transformer_dict
                else DataTransformer(lookback=lookback, target_horizon=horizon)
            )
            transformer.fit(df)
            X_seq, *_ = transformer.make_gru_data(df)
            pred = (
                model(
                    torch.tensor(X_seq, dtype=torch.float32).to(
                        next(model.parameters()).device
                    )
                )
                .detach()
                .cpu()
                .numpy()
            )
            lengths.append(len(pred))
        elif model_name == "nbeats":
            transformer = (
                transformer_dict[model_name]
                if transformer_dict and model_name in transformer_dict
                else DataTransformer(lookback=lookback, target_horizon=horizon)
            )
            transformer.fit(df)
            X_seq, *_ = transformer.make_nbeats_data(df)
            if len(X_seq) < len(X):
                pred = (
                    model(
                        torch.tensor(X_seq, dtype=torch.float32).to(
                            next(model.parameters()).device
                        )
                    )
                    .detach()
                    .cpu()
                    .numpy()
                )
                lengths.append(len(pred))
            else:
                pred = (
                    model(
                        torch.tensor(X_seq[-len(X) :], dtype=torch.float32).to(
                            next(model.parameters()).device
                        )
                    )
                    .detach()
                    .cpu()
                    .numpy()
                )
                lengths.append(len(pred))
        elif model_name == "tft":
            pred = model.predict(df)
            lengths.append(len(pred))
        predictions.append(pred)

    min_length = min(lengths)
    predictions = [pred[-min_length:] for pred in predictions]
    return np.column_stack(predictions)
