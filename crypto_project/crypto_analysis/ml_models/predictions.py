import os
import json
import joblib
import logging
import warnings
import numpy as np
import pandas as pd

from crypto_analysis.ml_models.tree_models import DataTransformer

warnings.filterwarnings("ignore", category=RuntimeWarning, module="sklearn")
warnings.filterwarnings("ignore", category=RuntimeWarning, module="numpy")

MODEL_DIR = "models"
DATA_DIR = "data_exports"
HORIZONS = ["1h", "24h"]
CONFIDENCE_THRESHOLD = 0.45  # Для 3-классовой задачи (LONG/HOLD/SHORT) порог ниже


def load_model_and_transformer(currency, horizon):
    models = {}
    base_model_names = ["xgb", "lgb", "catboost"]
    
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
        if os.path.exists(model_path_pkl):
            models[name] = joblib.load(model_path_pkl)

    stacking_name = f"stacking_{horizon}"
    stacking_path = os.path.join(MODEL_DIR, f"{stacking_name}_{currency}.pkl")
    if os.path.exists(stacking_path):
        models['stacking'] = joblib.load(stacking_path)

    transformers = {}
    tree_path = os.path.join(MODEL_DIR, f"transformer_tree_{currency}_{horizon}.joblib")
    if os.path.exists(tree_path):
        transformers["tree"] = DataTransformer.load(tree_path)

    return models, transformers


def make_predictions(window, lookback=24, currency=None, loaded_models=None, loaded_transformers=None, horizons_to_predict=None, precomputed_adx=None):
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

        if not models or 'stacking' not in models or not transformers or 'tree' not in transformers:
            logging.warning(f"Пропускаем горизонт {horizon} для {currency}: не найдены все необходимые модели или трансформеры.")
            continue

        base_preds = []

        transformer_tree = transformers["tree"]
        
        # Трансформируем данные ОДИН раз (вместо 3 раз в цикле)
        X_tree_base = transformer_tree.transform(window.copy())
        if not isinstance(X_tree_base, pd.DataFrame):
            X_tree_base = pd.DataFrame(X_tree_base)
        X_tree_base = X_tree_base.fillna(0)
        
        # Кэшируем порядок признаков для каждой модели
        feature_orders_cache = {}
        
        for name in ["xgb", "lgb", "catboost"]:
            if name in models:
                model_to_predict = models[name]['model'] if isinstance(models[name], dict) else models[name]

                # Получаем порядок признаков (с кэшированием)
                cache_key = f"{name}_{horizon}"
                if cache_key not in feature_orders_cache:
                    required_features = None
                    if name == "catboost":
                        if hasattr(model_to_predict, 'feature_names_'):
                            required_features = list(model_to_predict.feature_names_)
                        elif hasattr(model_to_predict, 'get_feature_names'):
                            required_features = model_to_predict.get_feature_names()
                    elif name == "xgb":
                        try:
                            if hasattr(model_to_predict, 'get_booster'):
                                booster = model_to_predict.get_booster()
                                required_features = list(booster.feature_names) if booster is not None else None
                        except Exception:
                            required_features = None
                    elif name == "lgb":
                        if hasattr(model_to_predict, 'feature_name_'):
                            required_features = list(getattr(model_to_predict, 'feature_name_'))
                        elif hasattr(model_to_predict, 'feature_names_in_'):
                            required_features = list(getattr(model_to_predict, 'feature_names_in_'))
                    
                    if required_features is None:
                        required_features = list(getattr(transformer_tree, 'feature_cols_', X_tree_base.columns))
                    
                    feature_orders_cache[cache_key] = required_features
                
                feature_order = feature_orders_cache[cache_key]
                
                # Подготовка DataFrame для конкретной модели
                X_tree_df = X_tree_base.copy()
                
                # Добавляем отсутствующие признаки
                missing_cols = [col for col in feature_order if col not in X_tree_df.columns]
                if missing_cols:
                    for col in missing_cols:
                        X_tree_df[col] = 0
                
                # Отфильтровать только нужные фичи в корректном порядке
                X_tree_df = X_tree_df[feature_order]
                
                # Гарантировать числовой тип (только для последней строки — быстрее)
                last_row = X_tree_df.iloc[[-1]].apply(pd.to_numeric, errors='coerce').fillna(0)

                pred_proba = model_to_predict.predict_proba(last_row)[0]
                base_preds.append(pred_proba)

        # Prophet и TFT исключены

        if 'stacking' not in models or len(base_preds) != len(models) - 1:
            logging.error(f"Ошибка стэкинга для {currency} {horizon}: к-во предсказаний ({len(base_preds)}) не совпадает с к-вом базовых моделей ({len(models) - 1}).")
            continue

        stacking_input = np.array(base_preds).reshape(1, -1)
        final_proba = models['stacking'].predict_proba(stacking_input)[0]

        highest_proba = np.max(final_proba)
        predicted_class = np.argmax(final_proba)
        
        # --- Адаптивный порог уверенности на основе волатильности рынка ---
        # Вычисляем волатильность из последних данных
        if 'close_price' in window.columns and len(window) >= 24:
            returns = window['close_price'].pct_change().dropna()
            if len(returns) > 0:
                market_volatility = returns.rolling(min(24, len(returns))).std().iloc[-1]
                # Нормализуем волатильность (0 = низкая, 1 = высокая)
                # Используем историческую волатильность для нормализации
                hist_vol = returns.std()
                if hist_vol > 0:
                    vol_normalized = min(market_volatility / hist_vol, 2.0)  # Ограничиваем до 2x
                else:
                    vol_normalized = 1.0
                
                # Адаптивный порог: выше волатильность -> выше порог (нужна большая уверенность)
                # Базовый порог 0.45, корректируем от 0.40 (низкая волатильность) до 0.55 (высокая)
                adaptive_threshold = CONFIDENCE_THRESHOLD + (vol_normalized - 1.0) * 0.05
                adaptive_threshold = max(0.40, min(0.55, adaptive_threshold))
            else:
                adaptive_threshold = CONFIDENCE_THRESHOLD
        else:
            adaptive_threshold = CONFIDENCE_THRESHOLD
        
        # --- Фильтрация по согласованности базовых моделей ---
        base_preds_array = np.array(base_preds)
        base_predicted_classes = np.argmax(base_preds_array, axis=1)
        
        # Вычисляем согласованность: сколько моделей предсказывают тот же класс
        agreement_ratio = np.sum(base_predicted_classes == predicted_class) / len(base_predicted_classes)
        
        # Вычисляем среднюю уверенность базовых моделей для предсказанного класса
        base_confidences = base_preds_array[:, predicted_class]
        avg_base_confidence = np.mean(base_confidences)
        
        # Комбинированный confidence: учитываем и финальную вероятность, и согласованность
        # При низкой согласованности снижаем confidence, но не блокируем сигнал
        agreement_factor = 0.7 + 0.3 * agreement_ratio  # От 0.7 до 1.0
        combined_confidence = highest_proba * agreement_factor
        
        # Определяем сигнал с учетом адаптивного порога и относительной уверенности
        # proba[0] = SHORT, proba[1] = HOLD, proba[2] = LONG
        signal = "HOLD"
        effective_confidence = combined_confidence
        
        proba_short = final_proba[0]
        proba_hold = final_proba[1]
        proba_long = final_proba[2]
        
        # === СТРОГИЕ УСЛОВИЯ ДЛЯ СИГНАЛА ===
        # Для ручной торговли нужны КАЧЕСТВЕННЫЕ сигналы, не количество
        
        # Фильтр тренда (ADX) - используем предвычисленное значение если есть
        adx_value = None
        has_trend = True  # По умолчанию True, если не можем посчитать
        
        # ADX >= 25 — стандартный порог (20 даёт много ложных сигналов); верхний предел убран
        ADX_MIN = 25
        if precomputed_adx is not None and not pd.isna(precomputed_adx):
            adx_value = precomputed_adx
            has_trend = adx_value >= ADX_MIN
        elif 'high_price' in window.columns and 'low_price' in window.columns and len(window) >= 20:
            try:
                import ta
                adx_indicator = ta.trend.ADXIndicator(
                    window['high_price'], window['low_price'], window['close_price'], window=14
                )
                adx_value = adx_indicator.adx().iloc[-1]
                has_trend = adx_value >= ADX_MIN
            except Exception:
                has_trend = True
        
        # Количество согласных моделей
        num_agreeing_models = int(np.sum(base_predicted_classes == predicted_class))
        
        # Условия для сигнала (умеренный перевес в сторону LONG/SHORT)
        min_signal_prob = 0.23       # Минимальная вероятность LONG/SHORT
        min_advantage = 0.04         # Минимальное преимущество над противоположным
        max_hold_dominance = 0.52    # HOLD может доминировать до 52% — всё равно даём LONG/SHORT
        
        long_advantage = proba_long - proba_short
        short_advantage = proba_short - proba_long
        long_vs_hold = proba_long - proba_hold
        short_vs_hold = proba_short - proba_hold
        
        # Условия для LONG:
        # - 1 модель + ADX >= 15 (слабый сигнал, TP 0.5%, SL 2%)
        # - 2 модели + ADX >= 15 (сильный сигнал, TP 1.5%, SL 5%)
        # - 3 модели + ADX >= 15 (очень сильный сигнал, TP 2.5%, SL 7.5%)
        long_conditions_weak = (
            has_trend and                                # Есть тренд (ADX >= 15)
            proba_long >= min_signal_prob and            # Достаточная вероятность
            long_vs_hold >= -max_hold_dominance and      # LONG не намного меньше HOLD
            long_advantage >= min_advantage and         # Явное преимущество над SHORT
            num_agreeing_models >= 1                      # Минимум 1 модель согласна
        )
        
        long_conditions_strong = (
            has_trend and                                # Есть тренд (ADX >= 15)
            proba_long >= min_signal_prob and            # Достаточная вероятность
            long_vs_hold >= -max_hold_dominance and      # LONG не намного меньше HOLD
            long_advantage >= min_advantage and          # Явное преимущество над SHORT
            num_agreeing_models >= 2                     # Минимум 2 модели согласны
        )
        
        long_conditions_very_strong = (
            has_trend and                                # Есть тренд (ADX >= 15)
            proba_long >= min_signal_prob and            # Достаточная вероятность
            long_vs_hold >= -max_hold_dominance and      # LONG не намного меньше HOLD
            long_advantage >= min_advantage and          # Явное преимущество над SHORT
            num_agreeing_models >= 3                     # Все 3 модели согласны
        )
        
        # Условия для SHORT
        short_conditions_weak = (
            has_trend and                                # Есть тренд (ADX >= 15)
            proba_short >= min_signal_prob and           # Достаточная вероятность
            short_vs_hold >= -max_hold_dominance and     # SHORT не намного меньше HOLD
            short_advantage >= min_advantage and         # Явное преимущество над LONG
            num_agreeing_models >= 1                     # Минимум 1 модель согласна
        )
        
        short_conditions_strong = (
            has_trend and                                # Есть тренд (ADX >= 15)
            proba_short >= min_signal_prob and           # Достаточная вероятность
            short_vs_hold >= -max_hold_dominance and     # SHORT не намного меньше HOLD
            short_advantage >= min_advantage and         # Явное преимущество над LONG
            num_agreeing_models >= 2                     # Минимум 2 модели согласны
        )
        
        short_conditions_very_strong = (
            has_trend and                                # Есть тренд (ADX >= 15)
            proba_short >= min_signal_prob and           # Достаточная вероятность
            short_vs_hold >= -max_hold_dominance and     # SHORT не намного меньше HOLD
            short_advantage >= min_advantage and         # Явное преимущество над LONG
            num_agreeing_models >= 3                     # Все 3 модели согласны
        )
        
        signal_strength = "weak"  # По умолчанию слабый
        
        if long_conditions_very_strong:
            signal = "LONG"
            signal_strength = "very_strong"
            effective_confidence = proba_long * agreement_factor
        elif long_conditions_strong:
            signal = "LONG"
            signal_strength = "strong"
            effective_confidence = proba_long * agreement_factor
        elif long_conditions_weak:
            signal = "LONG"
            signal_strength = "weak"
            effective_confidence = proba_long * agreement_factor
        elif short_conditions_very_strong:
            signal = "SHORT"
            signal_strength = "very_strong"
            effective_confidence = proba_short * agreement_factor
        elif short_conditions_strong:
            signal = "SHORT"
            signal_strength = "strong"
            effective_confidence = proba_short * agreement_factor
        elif short_conditions_weak:
            signal = "SHORT"
            signal_strength = "weak"
            effective_confidence = proba_short * agreement_factor
        
        # Детализация причины HOLD для логов бэктеста
        hold_detail_parts = []
        if signal == "HOLD":
            adx_str = f"ADX={float(adx_value):.1f}" if adx_value is not None else "ADX=?"
            if not has_trend and adx_value is not None:
                hold_detail_parts.append(f"{adx_str}<25")
            else:
                hold_detail_parts.append(adx_str)
            hold_detail_parts.append(f"S={proba_short:.2f} H={proba_hold:.2f} L={proba_long:.2f}")
            hold_detail_parts.append(f"{num_agreeing_models}мод")
            # Почему не LONG
            if not long_conditions_weak:
                why_not_long = []
                if not has_trend:
                    why_not_long.append("тренд")
                if proba_long < min_signal_prob:
                    why_not_long.append(f"L<{min_signal_prob}")
                if long_vs_hold < -max_hold_dominance:
                    why_not_long.append("L<<HOLD")
                if long_advantage < min_advantage:
                    why_not_long.append("L-S<0.05")
                if num_agreeing_models < 1:
                    why_not_long.append("0мод")
                if why_not_long:
                    hold_detail_parts.append("неL:" + ",".join(why_not_long))
            # Почему не SHORT
            if not short_conditions_weak:
                why_not_short = []
                if not has_trend:
                    why_not_short.append("тренд")
                if proba_short < min_signal_prob:
                    why_not_short.append(f"S<{min_signal_prob}")
                if short_vs_hold < -max_hold_dominance:
                    why_not_short.append("S<<HOLD")
                if short_advantage < min_advantage:
                    why_not_short.append("S-L<0.05")
                if num_agreeing_models < 1:
                    why_not_short.append("0мод")
                if why_not_short:
                    hold_detail_parts.append("неS:" + ",".join(why_not_short))
        
        # --- Вычисление ATR и волатильности для адаптивных SL/TP ---
        atr_value = None
        volatility_value = None
        if 'high_price' in window.columns and 'low_price' in window.columns and len(window) >= 14:
            try:
                high_low = window['high_price'] - window['low_price']
                high_close = (window['high_price'] - window['close_price'].shift()).abs()
                low_close = (window['low_price'] - window['close_price'].shift()).abs()
                tr = pd.DataFrame({'hl': high_low, 'hc': high_close, 'lc': low_close}).max(axis=1)
                atr_value = float(tr.rolling(14, min_periods=1).mean().iloc[-1])
            except Exception:
                pass

        if 'close_price' in window.columns and len(window) >= 24:
            try:
                ret = window['close_price'].pct_change().dropna()
                if len(ret) > 0:
                    volatility_value = float(ret.rolling(min(24, len(ret))).std().iloc[-1])
            except Exception:
                pass

        results[horizon] = {
            "signal": signal,
            "confidence": float(effective_confidence),
            "probabilities": final_proba.tolist(),
            "agreement_ratio": float(agreement_ratio),
            "num_agreeing_models": int(num_agreeing_models),
            "adx_value": float(adx_value) if adx_value is not None else None,
            "signal_strength": signal_strength,  # "weak", "strong" или "very_strong"
            "adaptive_threshold": float(adaptive_threshold),
            "base_models_confidence": float(avg_base_confidence),
            "atr_value": atr_value,
            "volatility": volatility_value,
        }
        if hold_detail_parts:
            results[horizon]["hold_detail"] = " ".join(hold_detail_parts)
        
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
