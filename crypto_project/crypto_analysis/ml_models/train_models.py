import os
import torch
import random
import logging
import warnings
import numpy as np
import pandas as pd
import xgboost as xgb
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from catboost import CatBoostClassifier
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from crypto_analysis.ml_models.tree_models import DataTransformer
from crypto_analysis.ml_models.feature_engineering import FeatureEngineer
from crypto_analysis.ml_models.advanced_stacking import AdvancedStacking, MultiLevelStacking
from crypto_analysis.trading.strategy_config import MAX_HOLDING_PERIODS
from crypto_analysis.ml_models.hmm_regime import (
    fit_hmm, predict_regime_features_bulk, save_hmm,
)
from sklearn.metrics import f1_score, precision_score, confusion_matrix, recall_score, roc_auc_score
from crypto_analysis.ml_models.hyperparams_tuner import (
    get_best_params,
    get_param_grid,
    save_model_with_metadata,
    remove_collinear_features,
    remove_low_variance_features,
    remove_unstable_features,
)

warnings.filterwarnings("ignore", category=RuntimeWarning, module="sklearn")
warnings.filterwarnings("ignore", category=RuntimeWarning, module="numpy")
warnings.filterwarnings("ignore", message=".*does not have valid feature names.*")

logger = logging.getLogger(__name__)


def _class_balance_triplet(y_arr):
    """
    Доли классов 0/1/2 (SHORT/HOLD/LONG) в % и индекс дисбаланса: max(%) - min(%).
    Чем меньше дисбаланс, тем ближе к равномерному распределению по трём классам.
    """
    y = np.asarray(y_arr).ravel()
    n = len(y)
    if n == 0:
        return "—/—/—", 0.0
    c0 = float(np.sum(y == 0)) / n * 100.0
    c1 = float(np.sum(y == 1)) / n * 100.0
    c2 = float(np.sum(y == 2)) / n * 100.0
    s = f"{c0:.0f}/{c1:.0f}/{c2:.0f}"
    imb = max(c0, c1, c2) - min(c0, c1, c2)
    return s, round(imb, 1)


SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.set_float32_matmul_precision('high')
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_xgb(X, y, currency, horizon, use_top_features=False, sample_weight=None):
    logger.info(
        f"🔍 Начинаем получение лучших параметров для XGBoost ({horizon}) для {currency}..."
    )
    best_params = get_best_params(
        X_train=X,
        y_train=y,
        model_type='xgb',
        currency=currency,
        horizon=horizon,
        param_grids={'xgb': get_param_grid("xgb")}
    )
    logger.info(f"⚙️ Лучшие параметры для XGBoost ({horizon}): {best_params}")
    val_size = max(int(0.10 * len(X)), 1)
    X_tr, X_val = X.iloc[:-val_size], X.iloc[-val_size:]
    y_tr, y_val = y.iloc[:-val_size], y.iloc[-val_size:]
    sw_tr = None
    if sample_weight is not None and len(sample_weight) == len(y):
        sw_tr = sample_weight[:-val_size]

    xgb_extra = {
        "objective": "multi:softprob",
        "eval_metric": "mlogloss",
        "num_class": 3,
        "tree_method": "hist",
    }
    if torch.cuda.is_available():
        xgb_extra["device"] = "cuda"

    try:
        model = XGBClassifier(**{**best_params, **xgb_extra})
    except TypeError:
        fallback_params = {**best_params, **xgb_extra}
        fallback_params.pop("device", None)
        if torch.cuda.is_available():
            fallback_params["tree_method"] = "gpu_hist"
        model = XGBClassifier(**fallback_params)
    logger.info(f"🚀 Запуск обучения XGBoost для {currency}, горизонт {horizon}...")
    try:
        model.fit(
            X_tr,
            y_tr,
            sample_weight=sw_tr,
            eval_set=[(X_val, y_val)],
            callbacks=[xgb.callback.EarlyStopping(rounds=100, save_best=True)],
        )
    except TypeError:
        try:
            model.fit(
                X_tr,
                y_tr,
                sample_weight=sw_tr,
                eval_set=[(X_val, y_val)],
                early_stopping_rounds=100,
            )
        except TypeError:
            model.fit(
                X_tr,
                y_tr,
                sample_weight=sw_tr,
                eval_set=[(X_val, y_val)],
            )
    importances = model.feature_importances_
    top_idx = np.argsort(importances)[-20:]
    top_features = X.columns[top_idx]
    if use_top_features:
        try:
            model.fit(
                X_tr[top_features],
                y_tr,
                sample_weight=sw_tr,
                eval_set=[(X_val[top_features], y_val)],
                callbacks=[xgb.callback.EarlyStopping(rounds=100, save_best=True)],
            )
        except TypeError:
            try:
                model.fit(
                    X_tr[top_features],
                    y_tr,
                    sample_weight=sw_tr,
                    eval_set=[(X_val[top_features], y_val)],
                    early_stopping_rounds=100,
                )
            except TypeError:
                model.fit(
                    X_tr[top_features],
                    y_tr,
                    sample_weight=sw_tr,
                    eval_set=[(X_val[top_features], y_val)],
                )
    logger.info(f"✅ XGBoost для {currency} ({horizon}) успешно обучен!")
    return model


def train_lgb(X, y, currency, horizon, use_top_features=False, sample_weight=None):
    logger.info(
        f"🔍 Начинаем получение лучших параметров для LightGBM ({horizon}) для {currency}..."
    )
    best_params = get_best_params(
        X_train=X,
        y_train=y,
        model_type='lgb',
        currency=currency,
        horizon=horizon,
        param_grids={'lgb': get_param_grid("lgb")}
    )
    logger.info(f"⚙️ Лучшие параметры для LightGBM ({horizon}): {best_params}")
    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size=0.1, shuffle=False
    )
    
    sw_tr = None
    sw_val = None
    if sample_weight is not None:
        sw_tr, sw_val = train_test_split(sample_weight, test_size=0.1, shuffle=False)

    model = LGBMClassifier(
        **best_params,
        force_col_wise=True,
        verbosity=-1,
    )
    logger.info(f"🚀 Запуск обучения LightGBM для {currency}, горизонт {horizon}...")
    model.fit(
        X_tr,
        y_tr,
        sample_weight=sw_tr,
        eval_set=[(X_val, y_val)],
        eval_sample_weight=[sw_val],
        eval_metric="multi_logloss",
        callbacks=[early_stopping(stopping_rounds=100), log_evaluation(period=0)],
    )

    importances = model.feature_importances_
    top_idx = np.argsort(importances)[-20:]
    top_features = X.columns[top_idx]
    if use_top_features:
        model.fit(
            X_tr[top_features],
            y_tr,
            sample_weight=sw_tr,
            eval_set=[(X_val[top_features], y_val)],
            eval_sample_weight=[sw_val],
            eval_metric="multi_logloss",
            callbacks=[early_stopping(stopping_rounds=100), log_evaluation(period=0)],
        )
    logger.info(f"✅ LightGBM для {currency} ({horizon}) успешно обучен!")
    return model


def train_catboost(X, y, currency, horizon, use_top_features=False, sample_weight=None):
    logger.info(
        f"🔍 Начинаем получение лучших параметров для CatBoost ({horizon}) для {currency}..."
    )
    best_params = get_best_params(
        X_train=X,
        y_train=y,
        model_type='catboost',
        currency=currency,
        horizon=horizon,
        param_grids={'catboost': get_param_grid("catboost")}
    )
    logger.info(f"⚙️ Лучшие параметры для CatBoost ({horizon}): {best_params}")
    val_size = max(int(0.10 * len(X)), 1)
    X_tr, X_val = X.iloc[:-val_size], X.iloc[-val_size:]
    y_tr, y_val = y.iloc[:-val_size], y.iloc[-val_size:]
    
    sw_tr = None
    if sample_weight is not None:
        sw_tr = sample_weight[:-val_size]

    cat_params = best_params.copy()
    model = CatBoostClassifier(**cat_params)
    logger.info(f"🚀 Запуск обучения CatBoost для {currency}, горизонт {horizon}...")
    try:
        model.fit(
            X_tr,
            y_tr,
            sample_weight=sw_tr,
            eval_set=(X_val, y_val),
            use_best_model=True,
            verbose=False,
            early_stopping_rounds=100,
        )
    except Exception as e:
        err = str(e).lower()
        cuda_related = ("cuda" in err) or ("gpu" in err)
        if not cuda_related:
            raise
        logger.warning(
            "CatBoost GPU failed for %s (%s), retry on CPU: %s",
            currency,
            horizon,
            e,
        )
        cat_params["task_type"] = "CPU"
        cat_params.pop("devices", None)
        model = CatBoostClassifier(**cat_params)
        model.fit(
            X_tr,
            y_tr,
            sample_weight=sw_tr,
            eval_set=(X_val, y_val),
            use_best_model=True,
            verbose=False,
            early_stopping_rounds=100,
        )
    importances = model.feature_importances_
    top_idx = np.argsort(importances)[-20:]
    top_features = X.columns[top_idx]
    if use_top_features:
        try:
            model.fit(
                X_tr[top_features],
                y_tr,
                sample_weight=sw_tr,
                eval_set=(X_val[top_features], y_val),
                use_best_model=True,
                verbose=False,
                early_stopping_rounds=100,
            )
        except Exception as e:
            err = str(e).lower()
            cuda_related = ("cuda" in err) or ("gpu" in err)
            if not cuda_related:
                raise
            logger.warning(
                "CatBoost GPU top-features failed for %s (%s), retry on CPU: %s",
                currency,
                horizon,
                e,
            )
            cat_params["task_type"] = "CPU"
            cat_params.pop("devices", None)
            model = CatBoostClassifier(**cat_params)
            model.fit(
                X_tr[top_features],
                y_tr,
                sample_weight=sw_tr,
                eval_set=(X_val[top_features], y_val),
                use_best_model=True,
                verbose=False,
                early_stopping_rounds=100,
            )
    logger.info(f"✅ CatBoost для {currency} ({horizon}) успешно обучен!")
    return model

def train_all_models(
    df_unified, df_processed, currency, horizon, ab_test_features=False,
    detailed_eval_logs=False, prepare_only=False,
):
    """Обучение полного стека моделей.

    prepare_only=True — построить только обучающую матрицу (target + feature
    engineering) и вернуть ``(df_enhanced, X_all, y_all)`` без обучения/тюнинга.
    Используется bulk_tune_all (Фаза 3.6), чтобы тюнить гиперпараметры на той же
    X/y, что и обучение, не дублируя target-логику.
    """
    logger.info(f"🔥 Старт обучения всех моделей для {currency}, горизонт {horizon}...")

    safe_currency = currency.replace("/", "_").replace("\\", "_")
    model_dir = "models"
    os.makedirs(model_dir, exist_ok=True)

    df_unified_with_target = df_unified.copy()

    # ================================================================
    # PATH-AWARE TARGET: симуляция SL/TP/trailing по будущим барам
    #
    # Вместо «где будет цена через 24h» определяем:
    #   - LONG (2):  TP вверх сработал раньше SL вниз
    #   - SHORT (0): TP вниз сработал раньше SL вверх
    #   - NO_TRADE (1): ни TP, ни SL не достигнуты за окно
    #
    # Параметры SL/TP идентичны бэктесту (strategy_config).
    # ================================================================
    from crypto_analysis.trading.strategy_config import (
        ADAPTIVE_SL_MULTIPLIERS, ADAPTIVE_TP_MULTIPLIERS,
        ADAPTIVE_SL_MIN, ADAPTIVE_SL_MAX,
        ADAPTIVE_TP_MIN, ADAPTIVE_TP_MAX,
        MAX_HOLDING_PERIODS,
        TRAILING_LOCK_RATIO,
        TRAILING_LOCK_150, TRAILING_LOCK_200,
        DEFAULT_SLIPPAGE, TAKER_FEE, MAKER_FEE,
        sl_multipliers_for, tp_multipliers_for,
        trailing_activation_for, horizon_hours_for,
    )

    # Per-horizon параметры (Фаза 3.2). Для 24h резолверы возвращают legacy-значения.
    horizon_hours = horizon_hours_for(horizon)
    max_holding = MAX_HOLDING_PERIODS.get(horizon, 36)
    target_strength = "very_strong"
    sl_mult = sl_multipliers_for(horizon).get(target_strength, 3.0)
    tp_mult = tp_multipliers_for(horizon).get(target_strength, 2.0)
    trailing_activation = trailing_activation_for(horizon)

    close = df_unified_with_target["close_price"].values
    high = df_unified_with_target["high_price"].values
    low = df_unified_with_target["low_price"].values
    n = len(close)

    # ATR-14 (идентична бэктесту: strategy_utils.compute_atr_series)
    high_low = np.abs(high - low)
    high_close = np.empty(n)
    low_close = np.empty(n)
    high_close[0] = high_low[0]
    low_close[0] = high_low[0]
    high_close[1:] = np.abs(high[1:] - close[:-1])
    low_close[1:] = np.abs(low[1:] - close[:-1])
    tr = np.maximum(high_low, np.maximum(high_close, low_close))
    atr = pd.Series(tr).rolling(14, min_periods=1).mean().values

    fee_round_trip = TAKER_FEE * 2 + DEFAULT_SLIPPAGE * 2

    logger.info(f"  Path-aware target: sl_mult={sl_mult}, tp_mult={tp_mult}, "
                f"max_holding={max_holding}, fee≈{fee_round_trip*100:.2f}%")

    targets = np.full(n, 1, dtype=np.int32)  # default = NO_TRADE

    def _simulate_direction(entry_idx: int, direction: str) -> float:
        """
        Симулирует сделку direction (LONG/SHORT) начиная с бара entry_idx.
        Возвращает PnL в долях (после комиссий), или NaN если таймаут с нулём.
        """
        entry_price = close[entry_idx]
        cur_atr = atr[entry_idx]
        if cur_atr <= 0 or np.isnan(cur_atr):
            return 0.0

        sl_pct = np.clip(cur_atr * sl_mult / entry_price, ADAPTIVE_SL_MIN, ADAPTIVE_SL_MAX)
        tp_pct = np.clip(cur_atr * tp_mult / entry_price, ADAPTIVE_TP_MIN, ADAPTIVE_TP_MAX)

        if direction == "LONG":
            sl_price = entry_price * (1 - sl_pct)
            tp_price = entry_price * (1 + tp_pct)
        else:
            sl_price = entry_price * (1 + sl_pct)
            tp_price = entry_price * (1 - tp_pct)

        trailing_active = False
        end_idx = min(entry_idx + max_holding, n - 1)

        for k in range(entry_idx + 1, end_idx + 1):
            c_high = high[k]
            c_low = low[k]

            # Trailing: обновить SL если активен
            if trailing_active:
                extreme = c_high if direction == "LONG" else c_low
                if tp_pct > 0:
                    if direction == "LONG":
                        progress = (extreme - entry_price) / entry_price / tp_pct
                    else:
                        progress = (entry_price - extreme) / entry_price / tp_pct
                    if progress >= trailing_activation:
                        if progress >= 2.0:
                            lock = TRAILING_LOCK_200
                        elif progress >= 1.5:
                            lock = TRAILING_LOCK_150
                        else:
                            lock = TRAILING_LOCK_RATIO
                        if direction == "LONG":
                            new_sl = entry_price + lock * (extreme - entry_price)
                            sl_price = max(sl_price, new_sl)
                        else:
                            new_sl = entry_price - lock * (entry_price - extreme)
                            sl_price = min(sl_price, new_sl)

            if direction == "LONG":
                if c_low <= sl_price:
                    pnl = (sl_price - entry_price) / entry_price
                    return pnl - fee_round_trip
                if not trailing_active and c_high >= tp_price:
                    trailing_active = True
                    progress = (c_high - entry_price) / entry_price / tp_pct if tp_pct > 0 else 0
                    if progress >= trailing_activation:
                        lock = TRAILING_LOCK_RATIO
                        if progress >= 2.0:
                            lock = TRAILING_LOCK_200
                        elif progress >= 1.5:
                            lock = TRAILING_LOCK_150
                        new_sl = entry_price + lock * (c_high - entry_price)
                        sl_price = max(sl_price, new_sl)
            else:
                if c_high >= sl_price:
                    pnl = (entry_price - sl_price) / entry_price
                    return pnl - fee_round_trip
                if not trailing_active and c_low <= tp_price:
                    trailing_active = True
                    progress = (entry_price - c_low) / entry_price / tp_pct if tp_pct > 0 else 0
                    if progress >= trailing_activation:
                        lock = TRAILING_LOCK_RATIO
                        if progress >= 2.0:
                            lock = TRAILING_LOCK_200
                        elif progress >= 1.5:
                            lock = TRAILING_LOCK_150
                        new_sl = entry_price - lock * (entry_price - c_low)
                        sl_price = min(sl_price, new_sl)

        # Timeout: закрытие по close последнего бара
        if end_idx < n:
            exit_price = close[min(end_idx, n - 1)]
            if direction == "LONG":
                pnl = (exit_price - entry_price) / entry_price
            else:
                pnl = (entry_price - exit_price) / entry_price
            return pnl - fee_round_trip
        return 0.0

    # ================================================================
    # DUAL-REGIME: предвычисляем ADX-14, RSI-14, BB, SMA-20
    # ================================================================
    close_s = pd.Series(close)

    # --- ADX-14 (Wilder) ---
    plus_dm = np.zeros(n)
    minus_dm = np.zeros(n)
    for idx in range(1, n):
        up_move = high[idx] - high[idx - 1]
        down_move = low[idx - 1] - low[idx]
        if up_move > down_move and up_move > 0:
            plus_dm[idx] = up_move
        if down_move > up_move and down_move > 0:
            minus_dm[idx] = down_move

    adx_period = 14
    smooth_plus = pd.Series(plus_dm).rolling(adx_period, min_periods=1).mean().values
    smooth_minus = pd.Series(minus_dm).rolling(adx_period, min_periods=1).mean().values
    plus_di = smooth_plus / (atr + 1e-10) * 100
    minus_di = smooth_minus / (atr + 1e-10) * 100
    dx = np.abs(plus_di - minus_di) / (plus_di + minus_di + 1e-10) * 100
    adx_14 = pd.Series(dx).rolling(adx_period, min_periods=1).mean().values

    # --- RSI-14 ---
    delta_c = close_s.diff()
    gain_c = delta_c.where(delta_c > 0, 0.0).rolling(14, min_periods=1).mean()
    loss_c = (-delta_c.where(delta_c < 0, 0.0)).rolling(14, min_periods=1).mean()
    rsi_14 = (100 - 100 / (1 + gain_c / (loss_c + 1e-10))).values

    # --- Bollinger Bands & SMA-20 ---
    sma_20 = close_s.rolling(20, min_periods=1).mean().values
    std_20 = close_s.rolling(20, min_periods=1).std(ddof=0).values
    bb_upper = sma_20 + 2 * std_20
    bb_lower = sma_20 - 2 * std_20

    ADX_THRESHOLD = 25
    mr_holding = max(max_holding // 2, 12)

    total_bars = n - max_holding
    log_step = max(total_bars // 10, 1)
    mr_count = 0
    trend_count = 0

    logger.info(f"  Dual-Regime target: ADX threshold={ADX_THRESHOLD}, "
                f"MR holding={mr_holding}, Trend holding={max_holding}")

    for i in range(total_bars):
        if np.isnan(close[i]) or close[i] <= 0:
            continue

        cur_adx = adx_14[i]
        is_ranging = (not np.isnan(cur_adx)) and cur_adx <= ADX_THRESHOLD

        if is_ranging:
            # -------- RANGING: mean-reversion target --------
            mr_count += 1
            cur_rsi = rsi_14[i]
            cur_close = close[i]

            if cur_rsi < 30 and cur_close < bb_lower[i] and sma_20[i] > cur_close:
                target_exit = sma_20[i]
                mr_sl = cur_close * (1 - np.clip(
                    atr[i] * sl_mult / cur_close, ADAPTIVE_SL_MIN, ADAPTIVE_SL_MAX))
                for k in range(i + 1, min(i + mr_holding, n)):
                    if low[k] <= mr_sl:
                        break
                    if high[k] >= target_exit:
                        pnl_mr = (target_exit - cur_close) / cur_close - fee_round_trip
                        if pnl_mr > 0:
                            targets[i] = 2  # LONG
                        break

            elif cur_rsi > 70 and cur_close > bb_upper[i] and sma_20[i] < cur_close:
                target_exit = sma_20[i]
                mr_sl = cur_close * (1 + np.clip(
                    atr[i] * sl_mult / cur_close, ADAPTIVE_SL_MIN, ADAPTIVE_SL_MAX))
                for k in range(i + 1, min(i + mr_holding, n)):
                    if high[k] >= mr_sl:
                        break
                    if low[k] <= target_exit:
                        pnl_mr = (cur_close - target_exit) / cur_close - fee_round_trip
                        if pnl_mr > 0:
                            targets[i] = 0  # SHORT
                        break
        else:
            # -------- TRENDING: path-aware target --------
            trend_count += 1
            pnl_long = _simulate_direction(i, "LONG")
            pnl_short = _simulate_direction(i, "SHORT")

            if pnl_long > 0 and pnl_long >= pnl_short:
                targets[i] = 2   # LONG
            elif pnl_short > 0 and pnl_short > pnl_long:
                targets[i] = 0   # SHORT

        if (i + 1) % log_step == 0:
            pct = (i + 1) / total_bars * 100
            longs_so_far = np.sum(targets[:i+1] == 2)
            shorts_so_far = np.sum(targets[:i+1] == 0)
            logger.info(f"    {pct:.0f}% ({i+1}/{total_bars}) L={longs_so_far} S={shorts_so_far}")

    df_unified_with_target["target"] = targets

    target_counts = df_unified_with_target["target"].value_counts().sort_index()
    total = len(df_unified_with_target["target"].dropna())
    logger.info(f"  Dual-Regime target distribution "
                f"(MR bars={mr_count}, Trend bars={trend_count}):")
    for cls_val, cnt in target_counts.items():
        cls_name = {0: "SHORT", 1: "NO_TRADE", 2: "LONG"}.get(cls_val, f"class_{cls_val}")
        logger.info(f"    {cls_name}: {cnt} ({cnt/total*100:.1f}%)")

    # Режим рынка и сила тренда (для sample weights)
    ema_fast = df_unified_with_target["close_price"].ewm(span=12, adjust=False).mean()
    ema_slow = df_unified_with_target["close_price"].ewm(span=26, adjust=False).mean()
    trend_strength = abs(ema_fast - ema_slow) / df_unified_with_target["close_price"]
    trend_strength_normalized = (trend_strength - trend_strength.rolling(100).min()) / (
        trend_strength.rolling(100).max() - trend_strength.rolling(100).min() + 1e-8
    )
    trend_strength_normalized = trend_strength_normalized.fillna(0.5)

    df_unified_with_target["trend_strength"] = trend_strength_normalized
    df_unified_with_target["market_regime"] = np.where(
        trend_strength_normalized > 0.6, "trend",
        np.where(trend_strength_normalized < 0.4, "flat", "mixed")
    )

    df_processed_with_target = pd.merge(
        df_processed,
        df_unified_with_target[["date", "target", "trend_strength", "market_regime"]],
        on="date",
        how="left"
    )
    df_processed_with_target.dropna(subset=["target"], inplace=True)
    df_processed_with_target["target"] = df_processed_with_target["target"].astype(int)

    logger.info("🔧 Применяем Feature Engineering...")
    feature_engineer = FeatureEngineer()
    df_enhanced = feature_engineer.engineer_features(df_processed_with_target)
    
    y_all = df_enhanced["target"]
    X_all = df_enhanced.drop(columns=["target", "date", "news_hour", "series", "close_price_1h", "close_price_24h", "trend_strength", "market_regime"], errors='ignore')
    X_all.columns = X_all.columns.str.replace(' ', '_', regex=False).str.replace('.', '_', regex=False)

    if prepare_only:
        logger.info("prepare_only=True → возвращаем (df_enhanced, X_all, y_all) без обучения.")
        return df_enhanced, X_all, y_all

    # ---------- 3-level temporal split BEFORE feature selection (Phase 1.2) ----------
    # Схема: [ TRAIN ] [ PURGE ] [ STACKING ] [ PURGE ] [ VALIDATION ]
    #
    #   * TRAIN       — базовые модели (XGB/LGB/CAT) обучаются здесь.
    #   * STACKING    — base-модели делают predictions, meta-модель AdvancedStacking
    #                    (и MultiLevelStacking) обучаются на этих preds + истинных y.
    #   * VALIDATION  — итоговая оценка: base+stacking никогда не видели эти bars.
    #
    # Между зонами выдерживается PURGE = MAX_HOLDING_PERIODS[horizon] баров —
    # столько шагов в будущее «смотрит» path-aware target (дуальный SL/TP/trailing).
    # Без purge последние TRAIN-bars через окно таргета «заглядывают» в STACKING,
    # а последние STACKING-bars — в VALIDATION, что и есть data-leakage, который
    # мы здесь устраняем.
    #
    # Fallback: если данных мало для 3-level split, откатываемся к старой
    # 85/15 схеме с WARNING — но такие метрики помечаются legacy_inflated.
    purge_bars = int(MAX_HOLDING_PERIODS.get(horizon, 36))
    n_total = len(X_all)

    VALIDATION_FRACTION = 0.15
    STACKING_FRACTION = 0.15
    MIN_VALIDATION_SIZE = 100
    MIN_STACKING_SIZE = 100
    MIN_TRAIN_FOR_3LEVEL = 500

    validation_size = max(int(VALIDATION_FRACTION * n_total), MIN_VALIDATION_SIZE)
    stacking_size = max(int(STACKING_FRACTION * n_total), MIN_STACKING_SIZE)

    val_end = n_total
    val_start = n_total - validation_size
    stack_end = val_start - purge_bars
    stack_start = stack_end - stacking_size
    train_end = stack_start - purge_bars

    use_3level_split = (
        train_end >= MIN_TRAIN_FOR_3LEVEL
        and stack_start > 0
        and stack_end > stack_start
        and val_start > stack_end
    )

    if use_3level_split:
        logger.info(
            f"📐 3-level temporal split (Phase 1.2): "
            f"TRAIN [0..{train_end}] n={train_end} | "
            f"PURGE {purge_bars} | "
            f"STACKING [{stack_start}..{stack_end}] n={stacking_size} | "
            f"PURGE {purge_bars} | "
            f"VALIDATION [{val_start}..{val_end}] n={validation_size}"
        )
        X_train_raw = X_all.iloc[:train_end]
        X_stacking_raw = X_all.iloc[stack_start:stack_end]
        X_holdout_raw = X_all.iloc[val_start:val_end]
        y_train = y_all.iloc[:train_end]
        y_stacking = y_all.iloc[stack_start:stack_end]
        y_holdout = y_all.iloc[val_start:val_end]
        holdout_size = validation_size  # legacy-переменная для совместимости ниже
    else:
        logger.warning(
            f"⚠️ Недостаточно данных для 3-level split "
            f"(need train >= {MIN_TRAIN_FOR_3LEVEL} + 2*purge({purge_bars}) "
            f"+ stacking({stacking_size}) + validation({validation_size}), "
            f"have n={n_total}). "
            f"Fallback: legacy 85/15 split — stacking обучается на holdout, "
            f"метрики stacking in-sample и будут inflated."
        )
        holdout_size = max(int(0.15 * n_total), 200)
        X_train_raw = X_all.iloc[:-holdout_size]
        X_stacking_raw = X_all.iloc[-holdout_size:]  # legacy: stacking fit == holdout
        X_holdout_raw = X_all.iloc[-holdout_size:]
        y_train = y_all.iloc[:-holdout_size]
        y_stacking = y_all.iloc[-holdout_size:]
        y_holdout = y_all.iloc[-holdout_size:]

    logger.info(
        f"  Train: {len(X_train_raw)}, Stacking: {len(X_stacking_raw)}, "
        f"Validation: {len(X_holdout_raw)} (purge={purge_bars}, 3level={use_3level_split})"
    )

    # ---------- Feature selection on TRAIN only ----------
    X_sel = X_train_raw.copy()
    initial_feature_count = len(X_sel.columns)
    logger.info(f"🔍 Начальное количество признаков: {initial_feature_count}")

    logger.info("🔍 Удаление низковариативных признаков...")
    X_sel = remove_low_variance_features(X_sel, variance_threshold=1e-4)
    logger.info(f"  После low-variance: {len(X_sel.columns)} признаков")

    logger.info("🔍 Удаление мультиколлинеарных признаков (threshold=0.90)...")
    X_sel = remove_collinear_features(X_sel, threshold=0.90, method='correlation')
    logger.info(f"  После collinearity: {len(X_sel.columns)} признаков")

    logger.info("🔍 Удаление нестабильных признаков...")
    if len(X_sel.columns) > 50:
        X_sel = remove_unstable_features(X_sel, y_train, stability_threshold=0.30, window_size=min(200, len(X_sel) // 4))
        logger.info(f"  После unstable: {len(X_sel.columns)} признаков")

    if len(X_sel.columns) > 80:
        logger.info("🔍 Удаление признаков с низкой корреляцией с целевой переменной...")
        correlations = X_sel.apply(lambda col: abs(col.corr(y_train)) if col.dtype in [np.float64, np.float32] else 0).fillna(0)
        low_corr_cols = correlations[correlations < 0.01].index.tolist()
        if low_corr_cols and len(X_sel.columns) - len(low_corr_cols) > 30:
            logger.info(f"  Удалено {len(low_corr_cols)} признаков с корреляцией < 0.01")
            X_sel = X_sel.drop(columns=low_corr_cols)

    max_features = 150
    if len(X_sel.columns) > max_features:
        logger.warning(f"⚠️ Слишком много признаков ({len(X_sel.columns)}). Ограничиваем до {max_features} наиболее важных.")
        correlations = X_sel.apply(lambda col: abs(col.corr(y_train)) if col.dtype in [np.float64, np.float32] else 0).fillna(0)
        top_features = correlations.nlargest(max_features).index.tolist()
        X_sel = X_sel[top_features]

    if len(X_sel.columns) < 10:
        logger.warning(f"⚠️ После фильтрации осталось слишком мало признаков ({len(X_sel.columns)}). Откат к базовой фильтрации.")
        X_sel = X_train_raw.copy()
        X_sel = remove_low_variance_features(X_sel, variance_threshold=1e-6)
        X_sel = remove_collinear_features(X_sel, threshold=0.95, method='correlation')
        if len(X_sel.columns) > max_features:
            correlations = X_sel.apply(lambda col: abs(col.corr(y_train)) if col.dtype in [np.float64, np.float32] else 0).fillna(0)
            top_features = correlations.nlargest(max_features).index.tolist()
            X_sel = X_sel[top_features]

    logger.info(f"🔍 Итог отбора: {initial_feature_count} → {len(X_sel.columns)} признаков ({initial_feature_count - len(X_sel.columns)} удалено)")

    selected_cols = X_sel.columns.tolist()
    logger.info(f"Размеры после отбора признаков: train={X_sel.shape}, holdout будет {len(X_holdout_raw)}×{len(selected_cols)}")
    if len(selected_cols) == 0:
        raise ValueError("После фильтрации признаков не осталось ни одного признака! Проверьте данные и параметры фильтрации.")

    # Apply same columns to stacking & validation zones
    X_train = X_sel
    X_stacking_features = X_stacking_raw[selected_cols]
    X_holdout = X_holdout_raw[selected_cols]
    
    # --- Undersampling HOLD класса для сокращения дисбаланса ---
    # Если HOLD > 50%, случайно уменьшаем его до среднего LONG+SHORT
    hold_mask = (y_train == 1)
    long_count = (y_train == 2).sum()
    short_count = (y_train == 0).sum()
    hold_count = hold_mask.sum()
    target_hold_count = int((long_count + short_count) / 2 * 1.2)  # 1.2x от среднего (небольшой перевес HOLD)
    
    if hold_count > target_hold_count:
        logger.info(f"📉 Undersampling HOLD: {hold_count} → {target_hold_count} "
                    f"(SHORT={short_count}, LONG={long_count})")
        hold_indices = y_train.index[hold_mask]
        np.random.seed(42)
        keep_hold = np.random.choice(hold_indices, size=target_hold_count, replace=False)
        non_hold_indices = y_train.index[~hold_mask]
        keep_indices = np.sort(np.concatenate([non_hold_indices, keep_hold]))
        X_train = X_train.loc[keep_indices]
        y_train = y_train.loc[keep_indices]
        logger.info(f"  Train set после undersampling: {len(y_train)} samples")
    else:
        logger.info(f"  HOLD не доминирует ({hold_count}/{len(y_train)}), undersampling не нужен")

    # Получаем режимные данные для train set (после undersampling)
    # Границу train-zone определяем из 3-level split, а не из -holdout_size,
    # иначе regime/trend попадут из stacking/validation зон.
    train_slice_end = train_end if use_3level_split else (n_total - holdout_size)
    if "market_regime" in df_enhanced.columns:
        train_regime = df_enhanced["market_regime"].iloc[:train_slice_end]
        train_regime = train_regime.loc[train_regime.index.isin(y_train.index)].values
    else:
        train_regime = None
    if "trend_strength" in df_enhanced.columns:
        train_trend_strength = df_enhanced["trend_strength"].iloc[:train_slice_end]
        train_trend_strength = train_trend_strength.loc[train_trend_strength.index.isin(y_train.index)].values
    else:
        train_trend_strength = None

    logger.info("⚖️ Расчет весов классов для борьбы с дисбалансом...")
    classes = np.unique(y_train)
    weights = compute_class_weight(class_weight='balanced', classes=classes, y=y_train)
    class_weights_dict = {c: w for c, w in zip(classes, weights)}
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    class_weights_tensor = torch.tensor(weights, dtype=torch.float32).to(device)

    sample_weights_base = y_train.map(class_weights_dict).values
    
    # --- Улучшенное временное затухание с режимно-зависимыми весами ---
    n_samples = len(y_train)
    # Используем экспоненциальную функцию для более плавного затухания
    # Более свежие данные получают больший вес
    time_decay = np.exp(np.linspace(-1, 0, n_samples))  # От ~0.37 до 1.0
    time_decay = (time_decay - time_decay.min()) / (time_decay.max() - time_decay.min())  # Нормализуем к [0, 1]
    time_decay = 0.6 + 0.4 * time_decay  # Масштабируем к [0.6, 1.0]
    
    # Режимно-зависимые веса: больше вес для трендовых периодов
    regime_weights = np.ones(n_samples)
    if train_regime is not None:
        regime_weights = np.where(train_regime == "trend", 1.2, 
                         np.where(train_regime == "flat", 0.9, 1.0))
    
    # Веса на основе силы тренда: более сильные тренды = более важные примеры
    trend_weights = np.ones(n_samples)
    if train_trend_strength is not None:
        trend_weights = 0.8 + 0.4 * train_trend_strength  # От 0.8 до 1.2
    
    # Веса на основе качества сигнала: больше вес для четких сигналов (не HOLD)
    signal_quality = np.where(y_train.values == 1, 0.9, 1.1)  # HOLD получает меньший вес
    
    # Комбинируем все веса
    sample_weights_final = (sample_weights_base * 
                           time_decay * 
                           regime_weights * 
                           trend_weights * 
                           signal_quality)
    
    # Нормализуем веса, чтобы они не были слишком большими
    sample_weights_final = sample_weights_final / sample_weights_final.mean()
    
    logger.info(f"Веса для классов {classes}: {weights}")
    logger.info(f"Диапазон финальных весов: [{sample_weights_final.min():.3f}, {sample_weights_final.max():.3f}]")

    # Для transformer_tree нужны исходные данные с close_price, а не только признаки
    # Используем df_enhanced (до удаления колонок), но только train часть
    # (ограниченную train_end из 3-level split, чтобы stacking/validation не утекли).
    df_enhanced_train = df_enhanced.iloc[:train_slice_end].copy()

    transformer_tree = DataTransformer(standardize=False)
    transformer_tree.fit(df_enhanced_train)
    transformer_tree.save(os.path.join(model_dir, f"transformer_tree_{safe_currency}_{horizon}.joblib"))

    transformer_seq = DataTransformer(lookback=24, target_horizon=horizon, standardize=True)
    transformer_seq.fit(df_processed)
    transformer_seq.save(os.path.join(model_dir, f"transformer_seq_{safe_currency}_{horizon}.joblib"))

    logger.info("\n--- Обучение базовых моделей ---")
    xgb_model = train_xgb(X_train, y_train, safe_currency, horizon, sample_weight=sample_weights_final)
    lgb_model = train_lgb(X_train, y_train, safe_currency, horizon, sample_weight=sample_weights_final)
    cat_model = train_catboost(X_train, y_train, safe_currency, horizon, sample_weight=sample_weights_final)

    train_nn_models = False
    tft_model = None

    logger.info("\n--- Подготовка данных для стекинга (Phase 1.2) ---")

    # 1) Base predictions на STACKING zone — идут в fit стэкинга.
    base_preds_stack = [
        xgb_model.predict_proba(X_stacking_features),
        lgb_model.predict_proba(X_stacking_features),
        cat_model.predict_proba(X_stacking_features),
    ]
    min_len_stack = min(len(p) for p in base_preds_stack)
    base_preds_stack_aligned = [p[:min_len_stack] for p in base_preds_stack]
    y_stacking_aligned = y_stacking.iloc[:min_len_stack].values
    X_stacking_fit = np.nan_to_num(
        np.concatenate(base_preds_stack_aligned, axis=1)
    )

    # 2) Base predictions на VALIDATION zone — идут только в финальную оценку,
    #    НИ В КОЕМ СЛУЧАЕ не используются для обучения stacking/multi-stacking.
    base_preds_holdout = [
        xgb_model.predict_proba(X_holdout),
        lgb_model.predict_proba(X_holdout),
        cat_model.predict_proba(X_holdout),
    ]
    min_len = min(len(p) for p in base_preds_holdout)
    base_preds_holdout_aligned = [p[:min_len] for p in base_preds_holdout]
    y_holdout_aligned = y_holdout.iloc[:min_len].values
    X_stacking_eval = np.nan_to_num(
        np.concatenate(base_preds_holdout_aligned, axis=1)
    )

    labels_all_str, labels_all_imb = _class_balance_triplet(y_all)
    holdout_str, holdout_imb = _class_balance_triplet(y_holdout_aligned)

    # --- HMM Regime Detector ---
    # HMM обучается и сохраняется, но НЕ добавляется в стекинг.
    # Используется как независимый фильтр режима в signal logic.
    logger.info("\n--- Обучение HMM Regime Detector ---")
    hmm_model = None
    try:
        hmm_model = fit_hmm(df_unified, n_states=3)
        save_hmm(hmm_model, safe_currency, horizon, model_dir)
        logger.info(f"✅ HMM обучен и сохранён (используется как фильтр, не в стекинге)")
    except Exception as e:
        logger.warning(f"⚠️ HMM не обучен (не критично): {e}")
    logger.info(f"  Стекинг-вход: {X_stacking_fit.shape[1]} фичей (только base probs)")

    logger.info("\n--- Обучение продвинутого стекинга ---")
    stacking_model = None
    multi_level_stacking = None

    if use_3level_split and len(np.unique(y_stacking_aligned)) > 1:
        # Inner temporal split внутри STACKING zone: первые 80% — fit, последние
        # 20% — calibration (isotonic) на непересекающемся hold-out'е. Это
        # отделённый от VALIDATION zone контур, поэтому итоговые метрики
        # остаются out-of-sample.
        n_stack = len(y_stacking_aligned)
        calib_size = max(int(n_stack * 0.20), 30)
        fit_end = n_stack - calib_size

        if fit_end >= 60 and calib_size >= 30 and len(np.unique(y_stacking_aligned[:fit_end])) > 1:
            stacking_model = AdvancedStacking(purge_bars=purge_bars)
            stacking_model.fit(X_stacking_fit[:fit_end], y_stacking_aligned[:fit_end])
            stacking_model.calibrate(
                X_stacking_fit[fit_end:], y_stacking_aligned[fit_end:], method='isotonic'
            )
        else:
            logger.warning(
                f"⚠️ STACKING zone мала (n={n_stack}) — обучаем stacking без отдельной "
                f"калибровки (fit на всей zone, isotonic пропущен)."
            )
            stacking_model = AdvancedStacking(purge_bars=purge_bars)
            stacking_model.fit(X_stacking_fit, y_stacking_aligned)

        multi_level_stacking = MultiLevelStacking(purge_bars=purge_bars)
        multi_level_stacking.fit(base_preds_stack_aligned, y_stacking_aligned)

        logger.info(
            f"✅ Продвинутый стекинг для {currency} ({horizon}) обучен на STACKING zone "
            f"(n={len(y_stacking_aligned)}), метрики будут считаться на VALIDATION zone "
            f"(n={len(y_holdout_aligned)})."
        )
    elif not use_3level_split and len(np.unique(y_holdout_aligned)) > 1:
        # Legacy-путь: stacking fit == eval (inflated metrics). Оставлен для
        # малых датасетов, где 3-level split невозможен.
        logger.warning(
            "Legacy stacking fit: STACKING zone == VALIDATION zone, метрики завышены."
        )
        stacking_model = AdvancedStacking(purge_bars=purge_bars)
        stacking_model.fit(X_stacking_eval, y_holdout_aligned)
        multi_level_stacking = MultiLevelStacking(purge_bars=purge_bars)
        multi_level_stacking.fit(base_preds_holdout_aligned, y_holdout_aligned)
    else:
        logger.warning(
            f"Невозможно обучить стекинг-модель для {currency} ({horizon}): "
            f"в stacking/validation-наборе меньше 2 классов. Пропускаем."
        )

    logger.info("\n--- Сохранение моделей ---")
    save_model_with_metadata(xgb_model, f"xgb_{horizon}", safe_currency, {"unified": df_unified})
    save_model_with_metadata(lgb_model, f"lgb_{horizon}", safe_currency, {"unified": df_unified})
    save_model_with_metadata(cat_model, f"catboost_{horizon}", safe_currency, {"unified": df_unified})

    if stacking_model:
        save_model_with_metadata(stacking_model, f"stacking_{horizon}", safe_currency, {"unified": df_unified})
    if multi_level_stacking:
        save_model_with_metadata(multi_level_stacking, f"multi_stacking_{horizon}", safe_currency, {"unified": df_unified})

    logger.info(f"\n🎉 Обучение для {currency} на горизонте {horizon} завершено!")

    if len(y_holdout_aligned) < 2 or len(np.unique(y_holdout_aligned)) < 2:
        logger.warning(
            f"Holdout-набор слишком мал или содержит только один класс "
            f"({len(y_holdout_aligned)} записей). Финальная оценка невозможна."
        )
        return {
            "currency": currency,
            "horizon": horizon,
            "holdout_size": int(len(y_holdout_aligned)),
            "evaluated_models": 0,
            "best_model": "",
            "best_f1": 0.0,
            "best_roc_auc": 0.0,
            "status": "holdout_insufficient",
            "labels_all": labels_all_str,
            "labels_holdout": holdout_str,
            "imbalance_all": labels_all_imb,
            "imbalance_holdout": holdout_imb,
            "holdout_classes": int(len(np.unique(y_holdout_aligned))),
        }

    if detailed_eval_logs:
        logger.info(
            f"\n📈 Финальная оценка моделей на holdout-наборе "
            f"({len(y_holdout_aligned)} записей):"
        )

    models_to_evaluate = {"XGBoost": xgb_model, "LightGBM": lgb_model, "CatBoost": cat_model}

    X_holdout_aligned_sklearn = X_holdout.iloc[:min_len]
    eval_rows = []

    for name, model in models_to_evaluate.items():
        if name == "TFT":
            proba = tft_proba[:min_len]
            preds = np.argmax(proba, axis=1)

        else:
            preds = model.predict(X_holdout_aligned_sklearn)
            proba = model.predict_proba(X_holdout_aligned_sklearn)

        f1 = f1_score(y_holdout_aligned, preds, average="weighted", zero_division=0)
        precision = precision_score(y_holdout_aligned, preds, average="weighted", zero_division=0)
        recall = recall_score(y_holdout_aligned, preds, average="weighted", zero_division=0)
        roc_auc = roc_auc_score(y_holdout_aligned, proba, multi_class='ovr', average='weighted', labels=classes)
        eval_rows.append(
            {
                "model": name,
                "f1": float(f1),
                "precision": float(precision),
                "recall": float(recall),
                "roc_auc": float(roc_auc),
            }
        )
        if detailed_eval_logs:
            logger.info(
                f"Holdout {name} -> F1: {f1:.4f}, Precision: {precision:.4f}, "
                f"Recall: {recall:.4f}, ROC-AUC: {roc_auc:.4f}"
            )
            logger.info(f"Confusion Matrix for {name} on holdout:")
            logger.info(confusion_matrix(y_holdout_aligned, preds))

    if stacking_model:
        stacking_preds = stacking_model.predict(X_stacking_eval)
        stacking_proba = stacking_model.predict_proba(X_stacking_eval)
        f1_stacking = f1_score(
            y_holdout_aligned, stacking_preds, average="weighted", zero_division=0
        )
        precision_stacking = precision_score(
            y_holdout_aligned, stacking_preds, average="weighted", zero_division=0
        )
        recall_stacking = recall_score(
            y_holdout_aligned, stacking_preds, average="weighted", zero_division=0
        )
        roc_auc_stacking = roc_auc_score(y_holdout_aligned, stacking_proba, multi_class='ovr', average='weighted', labels=classes)
        model_name = f"AdvancedStacking:{stacking_model.best_meta_name}"
        eval_rows.append(
            {
                "model": model_name,
                "f1": float(f1_stacking),
                "precision": float(precision_stacking),
                "recall": float(recall_stacking),
                "roc_auc": float(roc_auc_stacking),
            }
        )
        if detailed_eval_logs:
            logger.info(
                f"Holdout Advanced Stacking ({stacking_model.best_meta_name}) -> "
                f"F1: {f1_stacking:.4f}, Precision: {precision_stacking:.4f}, "
                f"Recall: {recall_stacking:.4f}, ROC-AUC: {roc_auc_stacking:.4f}"
            )
            logger.info("Confusion Matrix for Advanced Stacking on holdout:")
            logger.info(confusion_matrix(y_holdout_aligned, stacking_preds))

    if multi_level_stacking:
        ml_stacking_preds = multi_level_stacking.predict(base_preds_holdout_aligned)
        ml_stacking_proba = multi_level_stacking.predict_proba(base_preds_holdout_aligned)
        f1_ml_stacking = f1_score(
            y_holdout_aligned, ml_stacking_preds, average="weighted", zero_division=0
        )
        precision_ml_stacking = precision_score(
            y_holdout_aligned, ml_stacking_preds, average="weighted", zero_division=0
        )
        recall_ml_stacking = recall_score(
            y_holdout_aligned, ml_stacking_preds, average="weighted", zero_division=0
        )
        roc_auc_ml_stacking = roc_auc_score(y_holdout_aligned, ml_stacking_proba, multi_class='ovr', average='weighted', labels=classes)
        model_name = f"MultiLevelStacking:{multi_level_stacking.level2_name}"
        eval_rows.append(
            {
                "model": model_name,
                "f1": float(f1_ml_stacking),
                "precision": float(precision_ml_stacking),
                "recall": float(recall_ml_stacking),
                "roc_auc": float(roc_auc_ml_stacking),
            }
        )
        if detailed_eval_logs:
            logger.info(
                f"Holdout Multi-Level Stacking (L1:{multi_level_stacking.level1_name}, "
                f"L2:{multi_level_stacking.level2_name}) -> F1: {f1_ml_stacking:.4f}, "
                f"Precision: {precision_ml_stacking:.4f}, Recall: {recall_ml_stacking:.4f}, "
                f"ROC-AUC: {roc_auc_ml_stacking:.4f}"
            )
            logger.info("Confusion Matrix for Multi-Level Stacking on holdout:")
            logger.info(confusion_matrix(y_holdout_aligned, ml_stacking_preds))

    if not eval_rows:
        return {
            "currency": currency,
            "horizon": horizon,
            "holdout_size": int(len(y_holdout_aligned)),
            "evaluated_models": 0,
            "best_model": "",
            "best_f1": 0.0,
            "best_roc_auc": 0.0,
            "status": "no_models_evaluated",
            "labels_all": labels_all_str,
            "labels_holdout": holdout_str,
            "imbalance_all": labels_all_imb,
            "imbalance_holdout": holdout_imb,
            "holdout_classes": int(len(np.unique(y_holdout_aligned))),
        }

    best = max(eval_rows, key=lambda r: (r["f1"], r["roc_auc"]))
    return {
        "currency": currency,
        "horizon": horizon,
        "holdout_size": int(len(y_holdout_aligned)),
        "evaluated_models": int(len(eval_rows)),
        "best_model": str(best["model"]),
        "best_f1": float(best["f1"]),
        "best_roc_auc": float(best["roc_auc"]),
        "status": "ok",
        "labels_all": labels_all_str,
        "labels_holdout": holdout_str,
        "imbalance_all": labels_all_imb,
        "imbalance_holdout": holdout_imb,
        "holdout_classes": int(len(np.unique(y_holdout_aligned))),
    }
