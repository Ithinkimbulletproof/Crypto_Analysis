import os
import json
import joblib
import logging
import warnings
import numpy as np
import pandas as pd

from crypto_analysis.ml_models.tree_models import DataTransformer
from crypto_analysis.ml_models.feature_engineering import FeatureEngineer
from crypto_analysis.ml_models.hmm_regime import load_hmm, predict_regime, predict_regime_features, predict_regime_features_bulk, _prepare_features as hmm_prepare_features

warnings.filterwarnings("ignore", category=RuntimeWarning, module="sklearn")
warnings.filterwarnings("ignore", category=RuntimeWarning, module="numpy")
warnings.filterwarnings(
    "ignore",
    message="X does not have valid feature names",
    module="sklearn",
)

MODEL_DIR = "models"
DATA_DIR = "data_exports"
HORIZONS = ["24h"]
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

    hmm_model = load_hmm(currency, horizon, MODEL_DIR)
    if hmm_model is not None:
        models['hmm'] = hmm_model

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

    base_model_names = ["xgb", "lgb", "catboost"]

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
        
        fe = FeatureEngineer()
        window_enhanced = fe.engineer_features(window.copy())

        X_tree_base = transformer_tree.transform(window_enhanced)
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
        n_base = sum(1 for n in base_model_names if n in models)
        if 'stacking' not in models or len(base_preds) != n_base:
            logging.error(f"Ошибка стэкинга для {currency} {horizon}: к-во предсказаний ({len(base_preds)}) не совпадает с к-вом базовых моделей ({n_base}).")
            continue

        stacking_input = np.array(base_preds).reshape(1, -1)
        # HMM НЕ добавляется в стекинг — используется как независимый фильтр ниже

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
        
        # --- Голоса базовых моделей ---
        base_preds_array = np.array(base_preds)
        base_predicted_classes = np.argmax(base_preds_array, axis=1)
        
        # Argmax-голоса (для логов)
        num_long_votes = int(np.sum(base_predicted_classes == 2))
        num_short_votes = int(np.sum(base_predicted_classes == 0))
        
        # Soft-votes: базовая модель даёт >= 25% вероятности классу
        SOFT_VOTE_THRESH = 0.25
        num_soft_long = int(np.sum(base_preds_array[:, 2] >= SOFT_VOTE_THRESH))
        num_soft_short = int(np.sum(base_preds_array[:, 0] >= SOFT_VOTE_THRESH))
        
        # Средняя уверенность базовых моделей
        avg_base_confidence = np.mean(np.max(base_preds_array, axis=1))
        
        # proba[0] = SHORT, proba[1] = HOLD, proba[2] = LONG
        signal = "HOLD"
        
        proba_short = final_proba[0]
        proba_hold = final_proba[1]
        proba_long = final_proba[2]
        
        # === СТРОГИЕ УСЛОВИЯ ДЛЯ СИГНАЛА ===
        # Для ручной торговли нужны КАЧЕСТВЕННЫЕ сигналы, не количество
        
        # Фильтр тренда (ADX) - используем предвычисленное значение если есть
        adx_value = None
        has_trend = True  # По умолчанию True, если не можем посчитать
        
        # Смягчённый ADX-порог для повышения частоты сигналов.
        ADX_MIN = 22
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
        
        # Условия для сигнала (24h)
        min_signal_prob = 0.23
        min_advantage = 0.04
        max_hold_dominance = 0.52
        
        # --- HMM Regime Filter ---
        # state 0 (low-vol) блокируется полностью
        hmm_state = -1
        hmm_min_votes = 1
        hmm_prob_boost = 0.0
        hmm_block_trade = False
        if 'hmm' in models:
            try:
                regime_result = predict_regime(models['hmm'], window)
                hmm_state = regime_result['state']
                # low-vol (0) и high-vol (2) убыточны — торгуем только medium-vol (1)
                HMM_BLOCK_TRADE_STATES = (0, 2)
                HMM_MIN_VOTES_MAP = {0: 2, 1: 1, 2: 2}
                HMM_PROB_BOOST_MAP = {0: 0.03, 1: 0.0, 2: 0.02}
                hmm_block_trade = hmm_state in HMM_BLOCK_TRADE_STATES
                hmm_min_votes = HMM_MIN_VOTES_MAP.get(hmm_state, 1)
                hmm_prob_boost = HMM_PROB_BOOST_MAP.get(hmm_state, 0.0)
            except Exception as e:
                logging.warning("HMM predict_regime failed (single): %s → hmm_state=-1, no block", e)
        
        adj_min_signal_prob = min_signal_prob + hmm_prob_boost
        
        long_advantage = proba_long - proba_short
        short_advantage = proba_short - proba_long
        long_vs_hold = proba_long - proba_hold
        short_vs_hold = proba_short - proba_hold
        
        # Базовые условия по вероятностям стекинга
        long_prob_ok = (has_trend and proba_long >= adj_min_signal_prob and
                        long_vs_hold >= -max_hold_dominance and long_advantage >= min_advantage)
        short_prob_ok = (has_trend and proba_short >= adj_min_signal_prob and
                         short_vs_hold >= -max_hold_dominance and short_advantage >= min_advantage)
        
        # Сила сигнала: стекинг-вероятность определяет strength,
        # soft-votes обеспечивают минимальное согласие базовых моделей
        VERY_STRONG_PROBA = 0.35
        STRONG_PROBA = 0.30
        
        long_conditions_weak = long_prob_ok and num_soft_long >= hmm_min_votes
        long_conditions_strong = (long_prob_ok and proba_long >= STRONG_PROBA
                                  and num_soft_long >= hmm_min_votes)
        long_conditions_very_strong = (long_prob_ok and proba_long >= VERY_STRONG_PROBA
                                       and num_soft_long >= hmm_min_votes)
        
        short_conditions_weak = short_prob_ok and num_soft_short >= hmm_min_votes
        short_conditions_strong = (short_prob_ok and proba_short >= STRONG_PROBA
                                   and num_soft_short >= hmm_min_votes)
        short_conditions_very_strong = (short_prob_ok and proba_short >= VERY_STRONG_PROBA
                                        and num_soft_short >= hmm_min_votes)
        
        signal_strength = "weak"
        num_agreeing_models = 0
        
        if long_conditions_very_strong:
            signal, signal_strength, num_agreeing_models = "LONG", "very_strong", num_soft_long
        elif long_conditions_strong:
            signal, signal_strength, num_agreeing_models = "LONG", "strong", num_soft_long
        elif long_conditions_weak:
            signal, signal_strength, num_agreeing_models = "LONG", "weak", num_soft_long
        elif short_conditions_very_strong:
            signal, signal_strength, num_agreeing_models = "SHORT", "very_strong", num_soft_short
        elif short_conditions_strong:
            signal, signal_strength, num_agreeing_models = "SHORT", "strong", num_soft_short
        elif short_conditions_weak:
            signal, signal_strength, num_agreeing_models = "SHORT", "weak", num_soft_short

        # В режиме low-vol (боковик) не торгуем
        if hmm_block_trade and signal != "HOLD":
            signal, signal_strength, num_agreeing_models = "HOLD", "weak", 0

        # Confidence на основе голосов базовых моделей в сторону сигнала
        n_base_total = len(base_preds)
        agreement_ratio = num_agreeing_models / n_base_total if n_base_total > 0 else 0
        agreement_factor = 0.7 + 0.3 * agreement_ratio
        if signal == "LONG":
            effective_confidence = proba_long * agreement_factor
        elif signal == "SHORT":
            effective_confidence = proba_short * agreement_factor
        else:
            effective_confidence = highest_proba * 0.7
        
        # Детализация причины HOLD для логов бэктеста
        hold_detail_parts = []
        if signal == "HOLD":
            adx_str = f"ADX={float(adx_value):.1f}" if adx_value is not None else "ADX=?"
            if not has_trend and adx_value is not None:
                hold_detail_parts.append(f"{adx_str}<{ADX_MIN}")
            else:
                hold_detail_parts.append(adx_str)
            hold_detail_parts.append(f"S={proba_short:.2f} H={proba_hold:.2f} L={proba_long:.2f}")
            hold_detail_parts.append(f"Lsoft={num_soft_long} Ssoft={num_soft_short} Largmax={num_long_votes} Sargmax={num_short_votes}")
            if not long_conditions_weak:
                why_not_long = []
                if not has_trend:
                    why_not_long.append("тренд")
                if proba_long < min_signal_prob:
                    why_not_long.append(f"L<{min_signal_prob}")
                if long_vs_hold < -max_hold_dominance:
                    why_not_long.append("L<<HOLD")
                if long_advantage < min_advantage:
                    why_not_long.append("L-S<0.04")
                if num_soft_long < hmm_min_votes:
                    why_not_long.append(f"soft<{hmm_min_votes}")
                if why_not_long:
                    hold_detail_parts.append("неL:" + ",".join(why_not_long))
            if not short_conditions_weak:
                why_not_short = []
                if not has_trend:
                    why_not_short.append("тренд")
                if proba_short < min_signal_prob:
                    why_not_short.append(f"S<{min_signal_prob}")
                if short_vs_hold < -max_hold_dominance:
                    why_not_short.append("S<<HOLD")
                if short_advantage < min_advantage:
                    why_not_short.append("S-L<0.04")
                if num_soft_short < hmm_min_votes:
                    why_not_short.append(f"soft<{hmm_min_votes}")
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
            "hmm_state": int(hmm_state),
            "signal_strength": signal_strength,  # "weak", "strong" или "very_strong"
            "adaptive_threshold": float(adaptive_threshold),
            "base_models_confidence": float(avg_base_confidence),
            "atr_value": atr_value,
            "volatility": volatility_value,
        }
        if hold_detail_parts:
            results[horizon]["hold_detail"] = " ".join(hold_detail_parts)
        
    return results


def precompute_signals_bulk(history: pd.DataFrame, models: dict, transformers: dict,
                            horizon: str, currency: str, lookback: int = 48,
                            adx_series=None):
    """
    Предвычислить сигналы для ВСЕХ баров history разом (для бэктеста).

    Возвращает DataFrame длиной len(history) с колонками:
        signal, confidence, signal_strength, num_agreeing_models, adx_value
    Для строк с индексом < lookback — signal="HOLD".
    """
    import ta

    n = len(history)
    base_model_names = ["xgb", "lgb", "catboost"]

    # --- Результат ---
    out = pd.DataFrame({
        "signal": ["HOLD"] * n,
        "confidence": [0.0] * n,
        "signal_strength": ["weak"] * n,
        "num_agreeing_models": [0] * n,
        "adx_value": [0.0] * n,
        "proba_long": [0.0] * n,
        "proba_hold": [0.0] * n,
        "proba_short": [0.0] * n,
        "xgb_pred": ["HOLD"] * n,
        "lgb_pred": ["HOLD"] * n,
        "catboost_pred": ["HOLD"] * n,
    }, index=history.index)

    # --- 1. Трансформируем весь датасет один раз ---
    transformer_tree = transformers["tree"]

    # ---------------------------------------------------------------
    # Фаза 1.4: Backtest/Live Feature Parity Fix.
    # Раньше здесь вызывался transformer_tree.transform(history.copy())
    # напрямую — без Feature Engineering. В результате сотни колонок,
    # на которых обучался DataTransformer.fit (после engineer_features),
    # отсутствовали в истории и молча добивались нулями в transformer
    # (см. tree_models.DataTransformer.transform, ветка `missing`).
    # Модель прогнозировала на почти нулевом feature vector, и backtest
    # переставал отражать live-инференс.
    #
    # В live-path (make_predictions) engineer_features вызывается
    # перед transform. Теперь здесь — тоже. FeatureEngineer использует
    # только прошлые значения (shift/rolling), поэтому один vectorized
    # проход по всему history эквивалентен независимому вызову
    # engineer_features(history[:i+1]) для каждого бара i.
    # ---------------------------------------------------------------
    fe = FeatureEngineer()
    history_enhanced = fe.engineer_features(history.copy())

    X_all = transformer_tree.transform(history_enhanced)
    if not isinstance(X_all, pd.DataFrame):
        X_all = pd.DataFrame(X_all)
    X_all = X_all.fillna(0)

    # --- 2. Получаем feature order и predict_proba для каждой базовой модели ---
    all_base_proba = []  # list of (n, 3)
    for name in base_model_names:
        if name not in models:
            continue
        model_obj = models[name]['model'] if isinstance(models[name], dict) else models[name]

        # Feature order
        required_features = None
        if name == "catboost":
            if hasattr(model_obj, 'feature_names_'):
                required_features = list(model_obj.feature_names_)
            elif hasattr(model_obj, 'get_feature_names'):
                required_features = model_obj.get_feature_names()
        elif name == "xgb":
            try:
                if hasattr(model_obj, 'get_booster'):
                    booster = model_obj.get_booster()
                    required_features = list(booster.feature_names) if booster is not None else None
            except Exception:
                required_features = None
        elif name == "lgb":
            if hasattr(model_obj, 'feature_name_'):
                required_features = list(getattr(model_obj, 'feature_name_'))
            elif hasattr(model_obj, 'feature_names_in_'):
                required_features = list(getattr(model_obj, 'feature_names_in_'))

        if required_features is None:
            required_features = list(getattr(transformer_tree, 'feature_cols_', X_all.columns))
        required_features = list(required_features)

        X_model = X_all.copy()
        missing_cols = [c for c in required_features if c not in X_model.columns]
        if missing_cols:
            for c in missing_cols:
                X_model[c] = 0
        X_model = X_model[required_features].apply(pd.to_numeric, errors='coerce').fillna(0)
        # DataFrame с явными именами колонок в порядке модели — убирает предупреждение sklearn
        # "X does not have valid feature names, but LGBMClassifier was fitted with feature names"
        if hasattr(model_obj, 'feature_names_in_') or (name == 'lgb' and hasattr(model_obj, 'feature_name_')):
            X_model = pd.DataFrame(
                np.asarray(X_model),
                columns=required_features,
                index=X_model.index,
            )

        proba = model_obj.predict_proba(X_model)  # (n, 3)
        all_base_proba.append(proba)

    if len(all_base_proba) == 0 or 'stacking' not in models:
        logging.warning(f"precompute_signals_bulk: нет моделей или стекинга для {currency}/{horizon}")
        return out

    # Имена загруженных базовых моделей (для записи в колонки)
    loaded_base_names = [name for name in base_model_names if name in models]

    # all_base_proba: list of K arrays (n, 3)
    base_stack = np.stack(all_base_proba, axis=1)  # (n, K, 3)
    K = base_stack.shape[1]
    stacking_input = base_stack.reshape(n, K * 3)  # (n, K*3)

    # HMM НЕ добавляется в стекинг — используется как независимый фильтр в signal logic

    # --- 3. Stacking predict_proba (только base probs, без HMM) ---
    final_proba_all = models['stacking'].predict_proba(stacking_input)  # (n, 3)

    # --- 4. HMM regime (независимый фильтр) ---
    hmm_states = np.ones(n, dtype=int)  # default = state 1 (medium-vol)
    if 'hmm' in models:
        try:
            X_hmm = hmm_prepare_features(history)
            hmm_state_proba = models['hmm'].predict_proba(X_hmm)
            hmm_decoded = np.argmax(hmm_state_proba, axis=1)
            # Выравниваем: X_hmm может быть короче history из-за dropna
            pad = n - len(hmm_decoded)
            if pad > 0:
                hmm_states[pad:] = hmm_decoded
            else:
                hmm_states = hmm_decoded[:n]
        except Exception as e:
            logging.warning("HMM bulk regime FAILED: %s → all bars default to state 1 (medium-vol)", e)

    _hmm_unique, _hmm_counts = np.unique(hmm_states, return_counts=True)
    _hmm_dist = {int(s): int(c) for s, c in zip(_hmm_unique, _hmm_counts)}
    _hmm_pcts = {s: f"{c / n * 100:.1f}%" for s, c in _hmm_dist.items()}
    logging.info("HMM regime distribution (all bars): %s", _hmm_pcts)
    if len(_hmm_unique) == 1:
        logging.warning(
            "HMM SILENT FAILURE: все %d баров = state %d. "
            "Модель не различает режимы — проверьте обучение HMM.",
            n, int(_hmm_unique[0]),
        )

    # --- 5. ADX ---
    if adx_series is None:
        try:
            adx_indicator = ta.trend.ADXIndicator(
                history['high_price'], history['low_price'], history['close_price'], window=14
            )
            adx_series = adx_indicator.adx()
        except Exception:
            adx_series = pd.Series(30.0, index=history.index)

    # --- 6. Rolling volatility (для адаптивного порога) ---
    returns = history['close_price'].pct_change()
    rolling_vol = returns.rolling(24, min_periods=1).std()
    hist_vol = returns.expanding(min_periods=24).std()

    # --- 7. Вычисляем сигналы для каждой строки (только 24h) ---
    ADX_MIN = 22
    min_signal_prob = 0.23
    min_advantage = 0.04
    max_hold_dominance = 0.52

    # HMM regime filter: low-vol (0) и high-vol (2) убыточны — только medium-vol (1)
    HMM_BLOCK_TRADE_STATES = (0, 2)
    HMM_MIN_VOTES = {0: 2, 1: 1, 2: 2}
    HMM_PROB_BOOST = {0: 0.03, 1: 0.0, 2: 0.02}

    out["hmm_state"] = -1  # добавляем колонку для отладки

    for idx in range(lookback, n):
        row_idx = history.index[idx]
        fp = final_proba_all[idx]  # (3,)
        proba_short, proba_hold, proba_long = fp[0], fp[1], fp[2]

        highest_proba = np.max(fp)
        predicted_class = np.argmax(fp)

        # Голоса базовых моделей
        base_pred_classes = np.argmax(base_stack[idx], axis=1)  # (K,)
        num_long_votes = int(np.sum(base_pred_classes == 2))
        num_short_votes = int(np.sum(base_pred_classes == 0))
        
        # Soft-votes: вероятность >= 25%
        SOFT_VOTE_THRESH = 0.25
        num_soft_long = int(np.sum(base_stack[idx, :, 2] >= SOFT_VOTE_THRESH))
        num_soft_short = int(np.sum(base_stack[idx, :, 0] >= SOFT_VOTE_THRESH))

        # ADX
        adx_val = adx_series.iloc[idx] if idx < len(adx_series) else 30.0
        if pd.isna(adx_val):
            adx_val = 0.0
        has_trend = adx_val >= ADX_MIN

        # HMM regime filter
        regime = int(hmm_states[idx]) if idx < len(hmm_states) else 1
        min_votes_regime = HMM_MIN_VOTES.get(regime, 1)
        prob_boost = HMM_PROB_BOOST.get(regime, 0.0)
        adj_min_signal_prob = min_signal_prob + prob_boost

        long_advantage = proba_long - proba_short
        short_advantage = proba_short - proba_long
        long_vs_hold = proba_long - proba_hold
        short_vs_hold = proba_short - proba_hold

        # Определяем сигнал
        signal = "HOLD"
        signal_strength = "weak"
        num_agreeing = 0

        long_base = (has_trend and proba_long >= adj_min_signal_prob and
                     long_vs_hold >= -max_hold_dominance and long_advantage >= min_advantage)
        short_base = (has_trend and proba_short >= adj_min_signal_prob and
                      short_vs_hold >= -max_hold_dominance and short_advantage >= min_advantage)

        VERY_STRONG_PROBA = 0.35
        STRONG_PROBA = 0.30

        if long_base and proba_long >= VERY_STRONG_PROBA and num_soft_long >= min_votes_regime:
            signal, signal_strength, num_agreeing = "LONG", "very_strong", num_soft_long
        elif long_base and proba_long >= STRONG_PROBA and num_soft_long >= min_votes_regime:
            signal, signal_strength, num_agreeing = "LONG", "strong", num_soft_long
        elif long_base and num_soft_long >= min_votes_regime:
            signal, signal_strength, num_agreeing = "LONG", "weak", num_soft_long
        elif short_base and proba_short >= VERY_STRONG_PROBA and num_soft_short >= min_votes_regime:
            signal, signal_strength, num_agreeing = "SHORT", "very_strong", num_soft_short
        elif short_base and proba_short >= STRONG_PROBA and num_soft_short >= min_votes_regime:
            signal, signal_strength, num_agreeing = "SHORT", "strong", num_soft_short
        elif short_base and num_soft_short >= min_votes_regime:
            signal, signal_strength, num_agreeing = "SHORT", "weak", num_soft_short

        # В режиме low-vol (боковик) не торгуем — принудительно HOLD
        if regime in HMM_BLOCK_TRADE_STATES and signal != "HOLD":
            signal, signal_strength, num_agreeing = "HOLD", "weak", 0

        # confidence на основе голосов в сторону сигнала
        agreement_ratio = num_agreeing / K if num_agreeing > 0 else 0
        agreement_factor = 0.7 + 0.3 * agreement_ratio
        if signal == "LONG":
            effective_confidence = proba_long * agreement_factor
        elif signal == "SHORT":
            effective_confidence = proba_short * agreement_factor
        else:
            effective_confidence = highest_proba * 0.7

        out.at[row_idx, "signal"] = signal
        out.at[row_idx, "confidence"] = effective_confidence
        out.at[row_idx, "signal_strength"] = signal_strength
        out.at[row_idx, "num_agreeing_models"] = num_agreeing
        out.at[row_idx, "adx_value"] = adx_val
        out.at[row_idx, "proba_long"] = proba_long
        out.at[row_idx, "proba_hold"] = proba_hold
        out.at[row_idx, "proba_short"] = proba_short
        out.at[row_idx, "hmm_state"] = regime

        # Индивидуальные предсказания базовых моделей
        class_map = {0: "SHORT", 1: "HOLD", 2: "LONG"}
        for k_idx, bname in enumerate(loaded_base_names):
            col = f"{bname}_pred"
            if col in out.columns:
                out.at[row_idx, col] = class_map.get(int(base_pred_classes[k_idx]), "HOLD")

    return out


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
