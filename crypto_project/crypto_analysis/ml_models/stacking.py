import numpy as np
import pandas as pd
import torch
from crypto_analysis.ml_models.xgb_lgbm_catboost import DataTransformer


def stacking_predictions(base_models, X, df, horizon, lookback=24, transformer_dict=None):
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
            transformer = transformer_dict[model_name] if transformer_dict and model_name in transformer_dict else DataTransformer(lookback=lookback, target_horizon=horizon)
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
            transformer = transformer_dict[model_name] if transformer_dict and model_name in transformer_dict else DataTransformer(lookback=lookback, target_horizon=horizon)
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


def train_stacking_model(
    base_models,
    X_train,
    X_val,
    y_train,
    y_val,
    df_train,
    df_val,
    df_processed_train,
    df_processed_val,
    horizon,
    lookback=24,
    transformer_dict=None,
):
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import mean_squared_error

    predictions_list = []
    for model_name, model in base_models.items():
        if model_name in ["xgb", "lgb", "catboost"]:
            feature_cols = getattr(model, "top_features", None) or getattr(
                model, "feature_columns", None
            )
            if feature_cols is not None:
                pred = model.predict(X_train[feature_cols])
            else:
                pred = model.predict(X_train)
        elif model_name in ["gru", "gru_attention"]:
            transformer = transformer_dict[model_name] if transformer_dict and model_name in transformer_dict else DataTransformer(lookback=lookback, target_horizon=horizon)
            transformer.fit(df_processed_train)
            X_seq, *_ = transformer.make_gru_data(df_processed_train)
            model_device = next(model.parameters()).device
            X_tensor = torch.tensor(X_seq, dtype=torch.float32).to(model_device)
            pred = model(X_tensor).detach().cpu().numpy()
        elif model_name == "nbeats":
            transformer = transformer_dict[model_name] if transformer_dict and model_name in transformer_dict else DataTransformer(lookback=lookback, target_horizon=horizon)
            transformer.fit(df_processed_train)
            X_seq, *_ = transformer.make_nbeats_data(df_processed_train)
            model_device = next(model.parameters()).device
            X_tensor = torch.tensor(X_seq, dtype=torch.float32).to(model_device)
            pred = model(X_tensor).detach().cpu().numpy()
        elif model_name == "tft":
            pred = model.predict(df_processed_train)
        predictions_list.append(pred)

    min_len = min([len(p) for p in predictions_list])
    predictions_truncated = [
        p[-min_len:] if len(p) > min_len else p for p in predictions_list
    ]
    train_preds = np.column_stack(predictions_truncated)
    y_train_truncated = y_train[-min_len:]

    val_predictions_list = []
    for model_name, model in base_models.items():
        if model_name in ["xgb", "lgb", "catboost"]:
            feature_cols = getattr(model, "top_features", None) or getattr(
                model, "feature_columns", None
            )
            if feature_cols is not None:
                pred = model.predict(X_val[feature_cols])
            else:
                pred = model.predict(X_val)
        elif model_name in ["gru", "gru_attention"]:
            transformer = transformer_dict[model_name] if transformer_dict and model_name in transformer_dict else DataTransformer(lookback=lookback, target_horizon=horizon)
            transformer.fit(df_processed_val)
            X_seq, *_ = transformer.make_gru_data(df_processed_val)
            model_device = next(model.parameters()).device
            X_tensor = torch.tensor(X_seq, dtype=torch.float32).to(model_device)
            pred = model(X_tensor).detach().cpu().numpy()
        elif model_name == "nbeats":
            transformer = transformer_dict[model_name] if transformer_dict and model_name in transformer_dict else DataTransformer(lookback=lookback, target_horizon=horizon)
            transformer.fit(df_processed_val)
            X_seq, *_ = transformer.make_nbeats_data(df_processed_val)
            model_device = next(model.parameters()).device
            X_tensor = torch.tensor(X_seq, dtype=torch.float32).to(model_device)
            pred = model(X_tensor).detach().cpu().numpy()
        elif model_name == "tft":
            pred = model.predict(df_processed_val)
        val_predictions_list.append(pred)

    min_len_val = min([len(p) for p in val_predictions_list])
    val_predictions_truncated = [
        p[-min_len_val:] if len(p) > min_len_val else p for p in val_predictions_list
    ]
    val_preds = np.column_stack(val_predictions_truncated)
    y_val_truncated = y_val[-min_len_val:]

    meta_model = LinearRegression()
    meta_model.fit(val_preds, y_val_truncated)

    val_predictions = meta_model.predict(val_preds)
    mse = mean_squared_error(y_val_truncated, val_predictions)
    print(f"Stacking model MSE: {mse}")

    return meta_model


def evaluate_holdout(base_models, meta_model, X_holdout, y_holdout, df_holdout, df_processed_holdout, selected_features, horizon):
    print(f"\n📈 Holdout-оценка стекинг-модели на {len(y_holdout)} объектах:")
    X_holdout_sel = X_holdout[selected_features]
    preds_xgb = base_models['xgb'].predict(X_holdout_sel)
    preds_lgb = base_models['lgb'].predict(X_holdout_sel)
    preds_cat = base_models['catboost'].predict(X_holdout_sel)
    # GRU
    transformer_gru = DataTransformer(lookback=24, target_horizon=horizon)
    transformer_gru.fit(df_processed_holdout)
    X_gru_holdout, _, _ = transformer_gru.make_gru_data(df_processed_holdout)
    import torch
    model_device = next(base_models['gru'].parameters()).device
    X_tensor_gru_holdout = torch.tensor(X_gru_holdout, dtype=torch.float32).to(model_device)
    preds_gru = base_models['gru'](X_tensor_gru_holdout).detach().cpu().numpy().flatten()
    # NBEATS
    transformer_nbeats = DataTransformer(lookback=24, target_horizon=horizon)
    transformer_nbeats.fit(df_processed_holdout)
    X_nbeats_holdout, _, _ = transformer_nbeats.make_nbeats_data(df_processed_holdout)
    model_device_nbeats = next(base_models['nbeats'].parameters()).device
    X_tensor_nbeats_holdout = torch.tensor(X_nbeats_holdout, dtype=torch.float32).to(model_device_nbeats)
    preds_nbeats = base_models['nbeats'](X_tensor_nbeats_holdout).detach().cpu().numpy().flatten()
    # TFT
    encoder_data = df_holdout.iloc[-base_models['tft'].max_encoder_length :]
    prediction_data = pd.concat([encoder_data, df_holdout], ignore_index=True)
    preds_tft = base_models['tft'].predict(prediction_data)
    # stacking
    base_holdout_preds = np.column_stack([
        preds_xgb,
        preds_lgb,
        preds_cat,
        preds_gru[-len(y_holdout):],
        preds_nbeats[-len(y_holdout):],
        preds_tft[-len(y_holdout):] if hasattr(preds_tft, '__len__') else preds_tft
    ])
    preds_stacking = meta_model.predict(base_holdout_preds)
    from sklearn.metrics import mean_squared_error
    print(f"Holdout XGBoost RMSE: {np.sqrt(mean_squared_error(y_holdout, preds_xgb)):.4f}")
    print(f"Holdout LightGBM RMSE: {np.sqrt(mean_squared_error(y_holdout, preds_lgb)):.4f}")
    print(f"Holdout CatBoost RMSE: {np.sqrt(mean_squared_error(y_holdout, preds_cat)):.4f}")
    print(f"Holdout GRU RMSE: {np.sqrt(mean_squared_error(y_holdout[-len(preds_gru):], preds_gru)):.4f}")
    print(f"Holdout NBEATS RMSE: {np.sqrt(mean_squared_error(y_holdout[-len(preds_nbeats):], preds_nbeats)):.4f}")
    print(f"Holdout TFT RMSE: {np.sqrt(mean_squared_error(y_holdout[-len(preds_tft):], preds_tft)):.4f}")
    print(f"Holdout Stacking RMSE: {np.sqrt(mean_squared_error(y_holdout, preds_stacking)):.4f}")
