import logging
import os
import warnings

import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.utils.class_weight import compute_class_weight
from xgboost import XGBClassifier

from crypto_analysis.ml_models.advanced_stacking import AdvancedStacking
from crypto_analysis.ml_models.barrier_sim import (
    build_sim_params,
    compute_atr,
    max_holding_for,
    simulate_trade,
)
from crypto_analysis.ml_models.feature_engineering import FeatureEngineer
from crypto_analysis.ml_models.feature_freeze import NON_FEATURE_COLUMNS
from crypto_analysis.ml_models.hmm_regime import (
    fit_hmm,
    save_hmm,
)
from crypto_analysis.ml_models.hyperparams_tuner import (
    get_best_params,
    get_param_grid,
    gpu_params,
    remove_collinear_features,
    remove_low_variance_features,
    remove_unstable_features,
    save_model_with_metadata,
)
from crypto_analysis.ml_models.indicators import TARGET_ADX_THRESHOLD, compute_adx
from crypto_analysis.ml_models.nonstationary_features import (
    nonstationary_feature_columns,
)
from crypto_analysis.ml_models.paths import ensure_model_dir
from crypto_analysis.ml_models.seeding import SEED, set_global_seed
from crypto_analysis.ml_models.tree_models import DataTransformer
from crypto_analysis.symbols import to_slash, to_underscore
from crypto_analysis.trading.strategy_config import ENABLE_DROP_NONSTATIONARY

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


# ── Константы обучения (раньше были магическими числами по всему файлу) ──
VALIDATION_SPLIT_FRACTION = 0.10  # хвост TRAIN-зоны под early stopping
EARLY_STOPPING_ROUNDS = 100

# Отбор фич
MIN_VARIANCE = 1e-4
COLLINEARITY_THRESHOLD = 0.90
STABILITY_THRESHOLD = 0.30
MIN_FEATURES_FOR_UNSTABLE_FILTER = 50
MIN_FEATURES_FOR_CORR_FILTER = 80
MIN_TARGET_ASSOCIATION = 0.01
MIN_FEATURES_AFTER_CORR_FILTER = 30
MAX_FEATURES = 150
MIN_FEATURES_BEFORE_FALLBACK = 10
FALLBACK_MIN_VARIANCE = 1e-6
FALLBACK_COLLINEARITY_THRESHOLD = 0.95

# 3-level split
VALIDATION_FRACTION = 0.15
STACKING_FRACTION = 0.15
MIN_VALIDATION_SIZE = 100
MIN_STACKING_SIZE = 100
MIN_TRAIN_FOR_3LEVEL = 500
LEGACY_HOLDOUT_FRACTION = 0.15
LEGACY_MIN_HOLDOUT = 200

# Sample weights
HOLD_UNDERSAMPLE_RATIO = 1.2  # целевое число HOLD = 1.2 × среднее(LONG, SHORT)
TIME_DECAY_FLOOR = 0.6  # самые старые бары получают этот вес
REGIME_WEIGHT_TREND = 1.2
REGIME_WEIGHT_FLAT = 0.9
TREND_WEIGHT_BASE = 0.8  # итоговый диапазон [0.8, 1.2] по нормированной силе тренда
TREND_WEIGHT_SPAN = 0.4
HOLD_SIGNAL_WEIGHT = 0.9
TRADE_SIGNAL_WEIGHT = 1.1

# Dual-regime таргет: mean-reversion ветка
RSI_PERIOD = 14
RSI_OVERSOLD = 30
RSI_OVERBOUGHT = 70
BB_PERIOD = 20
BB_STD = 2
MIN_MEAN_REVERSION_HOLDING = 12

# Метапризнаки режима (веса сэмплов, НЕ фичи модели)
TARGET_TREND_COL = "target_trend_strength_norm"
EMA_FAST_SPAN = 12
EMA_SLOW_SPAN = 26
TREND_NORM_WINDOW = 100  # окно min-max нормировки силы тренда
REGIME_TREND_CUTOFF = 0.6
REGIME_FLAT_CUTOFF = 0.4

# Защита от деления на ноль
_DIV_EPS = 1e-10
_NORM_EPS = 1e-8

# Калибровка стекинга
STACKING_CALIB_FRACTION = 0.20
STACKING_MIN_CALIB = 30
STACKING_MIN_FIT = 60


def _last_fraction_split(X, y, sample_weight=None, frac: float = VALIDATION_SPLIT_FRACTION):
    """Хронологический сплит «последние frac — на валидацию», без перемешивания.

    Раньше это же разбиение было написано тремя разными способами в трёх соседних
    функциях (iloc / train_test_split / iloc), причём проверка длины sample_weight
    была только в одной из них — то есть рассинхрон весов в CatBoost проходил молча.
    """
    val_size = max(int(frac * len(X)), 1)
    X_tr, X_val = X.iloc[:-val_size], X.iloc[-val_size:]
    y_tr, y_val = y.iloc[:-val_size], y.iloc[-val_size:]

    sw_tr = sw_val = None
    if sample_weight is not None:
        if len(sample_weight) != len(y):
            logger.warning(
                "sample_weight длины %d не совпадает с y (%d) — веса игнорируются",
                len(sample_weight),
                len(y),
            )
        else:
            sw_tr = sample_weight[:-val_size]
            sw_val = sample_weight[-val_size:]

    return X_tr, X_val, y_tr, y_val, sw_tr, sw_val


def train_xgb(X, y, currency, horizon, sample_weight=None):
    logger.info(
        f"🔍 Начинаем получение лучших параметров для XGBoost ({horizon}) для {currency}..."
    )
    best_params = get_best_params(
        X_train=X,
        y_train=y,
        model_type="xgb",
        currency=currency,
        horizon=horizon,
        param_grids={"xgb": get_param_grid("xgb")},
    )
    logger.info(f"⚙️ Лучшие параметры для XGBoost ({horizon}): {best_params}")
    X_tr, X_val, y_tr, y_val, sw_tr, _ = _last_fraction_split(X, y, sample_weight)

    xgb_extra = {
        "objective": "multi:softprob",
        "eval_metric": "mlogloss",
        "num_class": 3,
        "tree_method": "hist",
        # GPU включается ТЕМ ЖЕ хелпером, что и в тюнере (раньше проверка
        # доступности CUDA была здесь, но отсутствовала в hyperparams_tuner).
        **gpu_params("xgb"),
    }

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
            callbacks=[xgb.callback.EarlyStopping(rounds=EARLY_STOPPING_ROUNDS, save_best=True)],
        )
    except TypeError:
        try:
            model.fit(
                X_tr,
                y_tr,
                sample_weight=sw_tr,
                eval_set=[(X_val, y_val)],
                early_stopping_rounds=EARLY_STOPPING_ROUNDS,
            )
        except TypeError:
            model.fit(
                X_tr,
                y_tr,
                sample_weight=sw_tr,
                eval_set=[(X_val, y_val)],
            )
    logger.info(f"✅ XGBoost для {currency} ({horizon}) успешно обучен!")
    return model


def train_lgb(X, y, currency, horizon, sample_weight=None):
    logger.info(
        f"🔍 Начинаем получение лучших параметров для LightGBM ({horizon}) для {currency}..."
    )
    best_params = get_best_params(
        X_train=X,
        y_train=y,
        model_type="lgb",
        currency=currency,
        horizon=horizon,
        param_grids={"lgb": get_param_grid("lgb")},
    )
    logger.info(f"⚙️ Лучшие параметры для LightGBM ({horizon}): {best_params}")
    X_tr, X_val, y_tr, y_val, sw_tr, sw_val = _last_fraction_split(X, y, sample_weight)

    model = LGBMClassifier(
        **best_params,
        force_col_wise=True,
        verbosity=-1,
    )
    logger.info(f"🚀 Запуск обучения LightGBM для {currency}, горизонт {horizon}...")
    # eval_sample_weight передаём только когда веса есть: [None] LightGBM
    # принимает молча, но трактует его как отсутствие весов — лишний шум в API.
    fit_kwargs = {"eval_sample_weight": [sw_val]} if sw_val is not None else {}
    model.fit(
        X_tr,
        y_tr,
        sample_weight=sw_tr,
        eval_set=[(X_val, y_val)],
        eval_metric="multi_logloss",
        callbacks=[
            early_stopping(stopping_rounds=EARLY_STOPPING_ROUNDS),
            log_evaluation(period=0),
        ],
        **fit_kwargs,
    )
    logger.info(f"✅ LightGBM для {currency} ({horizon}) успешно обучен!")
    return model


def train_catboost(X, y, currency, horizon, sample_weight=None):
    logger.info(
        f"🔍 Начинаем получение лучших параметров для CatBoost ({horizon}) для {currency}..."
    )
    best_params = get_best_params(
        X_train=X,
        y_train=y,
        model_type="catboost",
        currency=currency,
        horizon=horizon,
        param_grids={"catboost": get_param_grid("catboost")},
    )
    logger.info(f"⚙️ Лучшие параметры для CatBoost ({horizon}): {best_params}")
    X_tr, X_val, y_tr, y_val, sw_tr, _ = _last_fraction_split(X, y, sample_weight)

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
            early_stopping_rounds=EARLY_STOPPING_ROUNDS,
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
            early_stopping_rounds=EARLY_STOPPING_ROUNDS,
        )
    logger.info(f"✅ CatBoost для {currency} ({horizon}) успешно обучен!")
    return model


def build_path_aware_target(df_unified: pd.DataFrame, horizon: str) -> pd.DataFrame:
    """Dual-regime path-aware разметка таргета.

    Вместо «где будет цена через N часов» спрашиваем «что бы случилось со
    сделкой»:

    * **TRENDING** (ADX выше порога) — полная барьерная симуляция SL/TP/trailing
      (:func:`barrier_sim.simulate_trade`, та же функция, по которой считается
      PnL экономического гейта): LONG(2), если длинная сделка прибыльнее, SHORT(0)
      если короткая, иначе NO_TRADE(1);
    * **RANGING** (ADX ниже порога) — mean-reversion: вход от перепроданности/
      перекупленности (RSI + выход за полосу Боллинджера), цель — возврат к SMA.

    Возвращает КОПИЮ df_unified с добавленными колонками ``target``,
    ``target_trend_strength_norm`` и ``market_regime``.

    Имя ``target_trend_strength_norm`` — не косметика: раньше нормированная
    сила тренда клалась в колонку ``trend_strength``, которую ниже по пайплайну
    безусловно перезаписывал ``FeatureEngineer.create_regime_features`` сырым
    отношением |ema12−ema26|/close (масштаб ~0.001–0.05). Режимные веса
    ``0.8 + 0.4 × trend_strength`` из-за этого схлопывались в константу ≈0.802
    для всех сэмплов, то есть не работали вовсе.
    """
    out = df_unified.copy()

    p = build_sim_params(horizon)
    max_holding = p.max_holding
    mr_holding = max(max_holding // 2, MIN_MEAN_REVERSION_HOLDING)

    close = out["close_price"].values
    high = out["high_price"].values
    low = out["low_price"].values
    # Открытия нужны симуляции: стоп при гэпе исполняется по открытию бара,
    # а не по своей цене (см. barrier_sim.stop_exit_price).
    open_prices = out["open_price"].values
    n = len(close)

    atr = compute_atr(high, low, close)

    logger.info(
        "  Path-aware target: sl_mult=%s, tp_mult=%s, max_holding=%d, fee≈%.2f%%",
        p.sl_mult,
        p.tp_mult,
        max_holding,
        p.fee_round_trip * 100,
    )

    # --- Индикаторы режима: ADX (тот же, что гейтит сигнал), RSI, BB, SMA ---
    close_s = pd.Series(close)
    adx = compute_adx(high, low, close).to_numpy()

    delta_c = close_s.diff()
    gain_c = delta_c.where(delta_c > 0, 0.0).rolling(RSI_PERIOD, min_periods=1).mean()
    loss_c = (-delta_c.where(delta_c < 0, 0.0)).rolling(RSI_PERIOD, min_periods=1).mean()
    rsi = (100 - 100 / (1 + gain_c / (loss_c + _DIV_EPS))).values

    sma = close_s.rolling(BB_PERIOD, min_periods=1).mean().values
    std = close_s.rolling(BB_PERIOD, min_periods=1).std(ddof=0).values
    bb_upper = sma + BB_STD * std
    bb_lower = sma - BB_STD * std

    targets = np.full(n, 1, dtype=np.int32)  # default = NO_TRADE
    total_bars = max(n - max_holding, 0)
    log_step = max(total_bars // 10, 1)
    mr_count = 0
    trend_count = 0

    logger.info(
        "  Dual-Regime target: ADX threshold=%s, MR holding=%d, Trend holding=%d",
        TARGET_ADX_THRESHOLD,
        mr_holding,
        max_holding,
    )

    for i in range(total_bars):
        if np.isnan(close[i]) or close[i] <= 0:
            continue

        cur_adx = adx[i]
        is_ranging = (not np.isnan(cur_adx)) and cur_adx <= TARGET_ADX_THRESHOLD

        if is_ranging:
            mr_count += 1
            targets[i] = _mean_reversion_label(
                i, close, high, low, atr, rsi, sma, bb_upper, bb_lower, p, mr_holding
            )
        else:
            trend_count += 1
            pnl_long = simulate_trade(i, "LONG", close, high, low, atr, p, open_prices=open_prices)
            pnl_short = simulate_trade(
                i, "SHORT", close, high, low, atr, p, open_prices=open_prices
            )
            if pnl_long > 0 and pnl_long >= pnl_short:
                targets[i] = 2  # LONG
            elif pnl_short > 0 and pnl_short > pnl_long:
                targets[i] = 0  # SHORT

        if (i + 1) % log_step == 0:
            pct = (i + 1) / total_bars * 100
            longs_so_far = np.sum(targets[: i + 1] == 2)
            shorts_so_far = np.sum(targets[: i + 1] == 0)
            logger.info(f"    {pct:.0f}% ({i + 1}/{total_bars}) L={longs_so_far} S={shorts_so_far}")

    out["target"] = targets

    target_counts = out["target"].value_counts().sort_index()
    total = len(out["target"].dropna())
    logger.info(
        f"  Dual-Regime target distribution (MR bars={mr_count}, Trend bars={trend_count}):"
    )
    for cls_val, cnt in target_counts.items():
        cls_name = {0: "SHORT", 1: "NO_TRADE", 2: "LONG"}.get(cls_val, f"class_{cls_val}")
        logger.info(f"    {cls_name}: {cnt} ({cnt / total * 100:.1f}%)")

    # Режим рынка и нормированная сила тренда — метапризнаки для sample weights,
    # НЕ фичи модели (дропаются из X вместе с остальными служебными колонками).
    ema_fast = out["close_price"].ewm(span=EMA_FAST_SPAN, adjust=False).mean()
    ema_slow = out["close_price"].ewm(span=EMA_SLOW_SPAN, adjust=False).mean()
    trend_raw = abs(ema_fast - ema_slow) / out["close_price"]
    roll_min = trend_raw.rolling(TREND_NORM_WINDOW).min()
    roll_max = trend_raw.rolling(TREND_NORM_WINDOW).max()
    trend_norm = ((trend_raw - roll_min) / (roll_max - roll_min + _NORM_EPS)).fillna(0.5)

    out[TARGET_TREND_COL] = trend_norm
    out["market_regime"] = np.where(
        trend_norm > REGIME_TREND_CUTOFF,
        "trend",
        np.where(trend_norm < REGIME_FLAT_CUTOFF, "flat", "mixed"),
    )
    return out


def _mean_reversion_label(
    i, close, high, low, atr, rsi, sma, bb_upper, bb_lower, p, mr_holding
) -> int:
    """Метка mean-reversion ветки для бара i: 2 (LONG), 0 (SHORT) или 1 (NO_TRADE)."""
    n = len(close)
    cur_rsi = rsi[i]
    cur_close = close[i]
    target_exit = sma[i]

    if cur_rsi < RSI_OVERSOLD and cur_close < bb_lower[i] and target_exit > cur_close:
        stop = cur_close * (1 - np.clip(atr[i] * p.sl_mult / cur_close, p.sl_min, p.sl_max))
        for k in range(i + 1, min(i + mr_holding, n)):
            if low[k] <= stop:
                break
            if high[k] >= target_exit:
                if (target_exit - cur_close) / cur_close - p.fee_round_trip > 0:
                    return 2
                break
    elif cur_rsi > RSI_OVERBOUGHT and cur_close > bb_upper[i] and target_exit < cur_close:
        stop = cur_close * (1 + np.clip(atr[i] * p.sl_mult / cur_close, p.sl_min, p.sl_max))
        for k in range(i + 1, min(i + mr_holding, n)):
            if high[k] >= stop:
                break
            if low[k] <= target_exit:
                if (cur_close - target_exit) / cur_close - p.fee_round_trip > 0:
                    return 0
                break
    return 1


def target_association(X: pd.DataFrame, y: pd.Series) -> pd.Series:
    """Сила связи каждого признака с трёхклассовой целью, в [0, 1].

    Раньше здесь была ``abs(col.corr(y))`` — корреляция Пирсона с меткой,
    закодированной 0/1/2. Это меряет линейную связь с ПРОИЗВОЛЬНОЙ нумерацией
    классов: признак, который отлично отделяет HOLD(1) от обоих направлений,
    получал корреляцию около нуля и выбрасывался из отбора.

    Считаем среднее |point-biserial| по one-vs-rest бинаризации классов: то же
    по стоимости (три векторные корреляции), но без предположения, что классы
    упорядочены.
    """
    numeric = X.select_dtypes(include=[np.number])
    scores = pd.Series(0.0, index=X.columns, dtype="float64")
    if numeric.empty:
        return scores

    classes = np.unique(y)
    per_class = []
    for cls in classes:
        indicator = pd.Series((y == cls).astype(float).to_numpy(), index=numeric.index)
        per_class.append(numeric.corrwith(indicator).abs())
    scores.update(pd.concat(per_class, axis=1).mean(axis=1))
    return scores.fillna(0.0)


def select_features(X_train: pd.DataFrame, y_train: pd.Series) -> list[str]:
    """Отбор признаков ТОЛЬКО по train-зоне. Возвращает список колонок.

    Порядок фильтров: низкая вариативность → мультиколлинеарность →
    нестабильность во времени → слабая связь с целью → ограничение сверху.
    Вынесено из ``train_all_models``, потому что ровно тот же отбор нужен
    walk-forward (``walk_forward.WalkForwardTrainer``): раньше это были две
    копии, успевшие разойтись в fallback-ветке.
    """
    X_sel = X_train.copy()
    initial_feature_count = len(X_sel.columns)
    logger.info(f"🔍 Начальное количество признаков: {initial_feature_count}")

    X_sel = remove_low_variance_features(X_sel, variance_threshold=MIN_VARIANCE)
    logger.info(f"  После low-variance: {len(X_sel.columns)} признаков")

    X_sel = remove_collinear_features(X_sel, threshold=COLLINEARITY_THRESHOLD, method="correlation")
    logger.info(f"  После collinearity: {len(X_sel.columns)} признаков")

    if len(X_sel.columns) > MIN_FEATURES_FOR_UNSTABLE_FILTER:
        X_sel = remove_unstable_features(
            X_sel,
            y_train,
            stability_threshold=STABILITY_THRESHOLD,
            window_size=min(200, len(X_sel) // 4),
        )
        logger.info(f"  После unstable: {len(X_sel.columns)} признаков")

    if len(X_sel.columns) > MIN_FEATURES_FOR_CORR_FILTER:
        assoc = target_association(X_sel, y_train)
        weak = assoc[assoc < MIN_TARGET_ASSOCIATION].index.tolist()
        if weak and len(X_sel.columns) - len(weak) > MIN_FEATURES_AFTER_CORR_FILTER:
            logger.info(
                f"  Удалено {len(weak)} признаков со связью с целью < {MIN_TARGET_ASSOCIATION}"
            )
            X_sel = X_sel.drop(columns=weak)

    if len(X_sel.columns) > MAX_FEATURES:
        logger.warning(
            f"⚠️ Слишком много признаков ({len(X_sel.columns)}). Ограничиваем до {MAX_FEATURES}."
        )
        assoc = target_association(X_sel, y_train)
        X_sel = X_sel[assoc.nlargest(MAX_FEATURES).index.tolist()]

    if len(X_sel.columns) < MIN_FEATURES_BEFORE_FALLBACK:
        logger.warning(
            f"⚠️ После фильтрации осталось слишком мало признаков ({len(X_sel.columns)}). "
            f"Откат к базовой фильтрации."
        )
        X_sel = remove_low_variance_features(
            X_train.copy(), variance_threshold=FALLBACK_MIN_VARIANCE
        )
        X_sel = remove_collinear_features(
            X_sel, threshold=FALLBACK_COLLINEARITY_THRESHOLD, method="correlation"
        )
        if len(X_sel.columns) > MAX_FEATURES:
            assoc = target_association(X_sel, y_train)
            X_sel = X_sel[assoc.nlargest(MAX_FEATURES).index.tolist()]

    logger.info(
        f"🔍 Итог отбора: {initial_feature_count} → {len(X_sel.columns)} признаков "
        f"({initial_feature_count - len(X_sel.columns)} удалено)"
    )
    return X_sel.columns.tolist()


def _train_zone_values(df_enhanced, column: str, train_end: int, keep_index) -> np.ndarray | None:
    """Значения метапризнака по train-зоне, выровненные под оставшиеся сэмплы."""
    if column not in df_enhanced.columns:
        logger.warning("Колонка %s отсутствует в df_enhanced — вес по ней не применяется", column)
        return None
    zone = df_enhanced[column].iloc[:train_end]
    return zone.loc[zone.index.isin(keep_index)].values


def build_sample_weights(y_train, train_regime=None, train_trend_strength=None) -> np.ndarray:
    """Веса сэмплов: баланс классов × затухание по времени × режим × сила тренда × тип сигнала.

    Возвращает массив, нормированный на среднее 1.0.
    """
    classes = np.unique(y_train)
    class_weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    class_weights_dict = dict(zip(classes, class_weights, strict=True))
    logger.info(f"Веса для классов {classes}: {class_weights}")

    base = y_train.map(class_weights_dict).values
    n_samples = len(y_train)

    # Экспоненциальное затухание: свежие бары важнее старых, но не в разы.
    time_decay = np.exp(np.linspace(-1, 0, n_samples))
    span = time_decay.max() - time_decay.min()
    time_decay = (time_decay - time_decay.min()) / span if span > 0 else np.ones(n_samples)
    time_decay = TIME_DECAY_FLOOR + (1.0 - TIME_DECAY_FLOOR) * time_decay

    regime_weights = np.ones(n_samples)
    if train_regime is not None:
        regime_weights = np.where(
            train_regime == "trend",
            REGIME_WEIGHT_TREND,
            np.where(train_regime == "flat", REGIME_WEIGHT_FLAT, 1.0),
        )

    trend_weights = np.ones(n_samples)
    if train_trend_strength is not None:
        trend_weights = TREND_WEIGHT_BASE + TREND_WEIGHT_SPAN * train_trend_strength

    # Явные направленные сигналы важнее HOLD.
    signal_quality = np.where(y_train.values == 1, HOLD_SIGNAL_WEIGHT, TRADE_SIGNAL_WEIGHT)

    weights = base * time_decay * regime_weights * trend_weights * signal_quality
    weights = weights / weights.mean()
    logger.info(f"Диапазон финальных весов: [{weights.min():.3f}, {weights.max():.3f}]")
    return weights


def make_three_level_split(n_total: int, purge_bars: int) -> dict:
    """Границы 3-уровневого временного сплита с purge-зонами.

    Схема: ``[ TRAIN ] [ PURGE ] [ STACKING ] [ PURGE ] [ VALIDATION ]``.

    PURGE = столько баров, на сколько «смотрит» в будущее path-aware таргет.
    Без него последние TRAIN-бары через окно таргета заглядывают в STACKING,
    а последние STACKING-бары — в VALIDATION: это и есть утечка, которую
    сплит устраняет.

    Fallback при нехватке данных — legacy 85/15, где stacking обучается на
    holdout (метрики стекинга становятся in-sample и завышены).
    """
    validation_size = max(int(VALIDATION_FRACTION * n_total), MIN_VALIDATION_SIZE)
    stacking_size = max(int(STACKING_FRACTION * n_total), MIN_STACKING_SIZE)

    val_start = n_total - validation_size
    stack_end = val_start - purge_bars
    stack_start = stack_end - stacking_size
    train_end = stack_start - purge_bars

    use_3level = (
        train_end >= MIN_TRAIN_FOR_3LEVEL
        and stack_start > 0
        and stack_end > stack_start
        and val_start > stack_end
    )

    if use_3level:
        logger.info(
            f"📐 3-level temporal split (Phase 1.2): "
            f"TRAIN [0..{train_end}] n={train_end} | PURGE {purge_bars} | "
            f"STACKING [{stack_start}..{stack_end}] n={stacking_size} | PURGE {purge_bars} | "
            f"VALIDATION [{val_start}..{n_total}] n={validation_size}"
        )
        return {
            "use_3level": True,
            "train": slice(0, train_end),
            "stacking": slice(stack_start, stack_end),
            "validation": slice(val_start, n_total),
            "train_end": train_end,
            "holdout_size": validation_size,
        }

    holdout_size = max(int(LEGACY_HOLDOUT_FRACTION * n_total), LEGACY_MIN_HOLDOUT)
    logger.warning(
        f"⚠️ Недостаточно данных для 3-level split "
        f"(need train >= {MIN_TRAIN_FOR_3LEVEL} + 2*purge({purge_bars}) "
        f"+ stacking({stacking_size}) + validation({validation_size}), have n={n_total}). "
        f"Fallback: legacy 85/15 split — stacking обучается на holdout, "
        f"метрики stacking in-sample и будут inflated."
    )
    return {
        "use_3level": False,
        "train": slice(0, n_total - holdout_size),
        "stacking": slice(n_total - holdout_size, n_total),
        "validation": slice(n_total - holdout_size, n_total),
        "train_end": n_total - holdout_size,
        "holdout_size": holdout_size,
    }


def build_training_matrix(df_unified, df_processed, horizon: str):
    """Полная подготовка обучающей матрицы: таргет → merge → feature engineering.

    Возвращает ``(df_enhanced, X_all, y_all)``.
    """
    df_unified_with_target = build_path_aware_target(df_unified, horizon)

    df_processed_with_target = pd.merge(
        df_processed,
        df_unified_with_target[["date", "target", TARGET_TREND_COL, "market_regime"]],
        on="date",
        how="left",
    )
    df_processed_with_target.dropna(subset=["target"], inplace=True)
    df_processed_with_target["target"] = df_processed_with_target["target"].astype(int)

    logger.info("🔧 Применяем Feature Engineering...")
    df_enhanced = FeatureEngineer().engineer_features(df_processed_with_target)

    y_all = df_enhanced["target"]
    X_all = df_enhanced.drop(columns=sorted(NON_FEATURE_COLUMNS), errors="ignore")
    X_all.columns = X_all.columns.str.replace(" ", "_", regex=False).str.replace(
        ".", "_", regex=False
    )

    if ENABLE_DROP_NONSTATIONARY:
        ns_cols = nonstationary_feature_columns(X_all.columns)
        if ns_cols:
            X_all = X_all.drop(columns=ns_cols, errors="ignore")
            logger.info(
                "Отсев нестационарных фич: убрано %d монотонных уровней из X "
                "(ENABLE_DROP_NONSTATIONARY=1).",
                len(ns_cols),
            )

    return df_enhanced, X_all, y_all


def prepare_wf_matrix(currency: str, horizon: str):
    """Матрица для walk-forward: ``(X_all, y_all, sample_weights)``.

    Живёт здесь, а не в management-команде: auto-retrain раньше импортировал
    Django-команду ``walk_forward_backtest`` и дёргал её приватный
    ``_prepare_data`` — инверсия слоёв, при которой правка сигнатуры CLI ломала
    авторетрейн в проде.
    """
    from crypto_analysis.ml_models.hyperparams_tuner import load_and_preprocess_data_by_currency

    all_data = load_and_preprocess_data_by_currency()
    slash_currency = to_slash(currency)
    data = all_data.get(slash_currency) or all_data.get(currency)
    if not data or "unified" not in data or "processed" not in data:
        raise ValueError(f"No data for {currency}")

    _, X_all, y_all = build_training_matrix(data["unified"], data["processed"], horizon)
    sample_weights = build_sample_weights(y_all)
    return X_all, y_all, sample_weights


def train_all_models(
    df_unified,
    df_processed,
    currency,
    horizon,
    detailed_eval_logs=False,
    prepare_only=False,
):
    """Обучение полного стека моделей.

    prepare_only=True — построить только обучающую матрицу (target + feature
    engineering) и вернуть ``(df_enhanced, X_all, y_all)`` без обучения/тюнинга.
    Используется bulk_tune_all (Фаза 3.6), чтобы тюнить гиперпараметры на той же
    X/y, что и обучение, не дублируя target-логику.
    """
    logger.info(f"🔥 Старт обучения всех моделей для {currency}, горизонт {horizon}...")
    set_global_seed()

    safe_currency = to_underscore(currency)
    model_dir = ensure_model_dir()

    df_enhanced, X_all, y_all = build_training_matrix(df_unified, df_processed, horizon)

    if prepare_only:
        logger.info("prepare_only=True → возвращаем (df_enhanced, X_all, y_all) без обучения.")
        return df_enhanced, X_all, y_all

    purge_bars = max_holding_for(horizon)
    n_total = len(X_all)
    split = make_three_level_split(n_total, purge_bars)
    use_3level_split = split["use_3level"]
    train_end = split["train_end"]

    X_train_raw = X_all.iloc[split["train"]]
    X_stacking_raw = X_all.iloc[split["stacking"]]
    X_holdout_raw = X_all.iloc[split["validation"]]
    y_train = y_all.iloc[split["train"]]
    y_stacking = y_all.iloc[split["stacking"]]
    y_holdout = y_all.iloc[split["validation"]]

    logger.info(
        f"  Train: {len(X_train_raw)}, Stacking: {len(X_stacking_raw)}, "
        f"Validation: {len(X_holdout_raw)} (purge={purge_bars}, 3level={use_3level_split})"
    )

    # ---------- Feature selection on TRAIN only ----------
    selected_cols = select_features(X_train_raw, y_train)
    if not selected_cols:
        raise ValueError(
            "После фильтрации признаков не осталось ни одного признака! "
            "Проверьте данные и параметры фильтрации."
        )
    logger.info(
        f"Размеры после отбора признаков: train={len(X_train_raw)}×{len(selected_cols)}, "
        f"holdout будет {len(X_holdout_raw)}×{len(selected_cols)}"
    )

    X_train = X_train_raw[selected_cols]
    X_stacking_features = X_stacking_raw[selected_cols]
    X_holdout = X_holdout_raw[selected_cols]

    # --- Undersampling HOLD класса для сокращения дисбаланса ---
    # Если HOLD доминирует, случайно уменьшаем его до 1.2× среднего LONG+SHORT.
    hold_mask = y_train == 1
    long_count = (y_train == 2).sum()
    short_count = (y_train == 0).sum()
    hold_count = hold_mask.sum()
    target_hold_count = int((long_count + short_count) / 2 * HOLD_UNDERSAMPLE_RATIO)

    if hold_count > target_hold_count:
        logger.info(
            f"📉 Undersampling HOLD: {hold_count} → {target_hold_count} "
            f"(SHORT={short_count}, LONG={long_count})"
        )
        hold_indices = y_train.index[hold_mask]
        # Отдельный Generator: undersampling воспроизводим независимо от того,
        # кто ещё дёргал глобальный numpy-RNG в этом процессе.
        keep_hold = np.random.default_rng(SEED).choice(
            hold_indices, size=target_hold_count, replace=False
        )
        non_hold_indices = y_train.index[~hold_mask]
        keep_indices = np.sort(np.concatenate([non_hold_indices, keep_hold]))
        X_train = X_train.loc[keep_indices]
        y_train = y_train.loc[keep_indices]
        logger.info(f"  Train set после undersampling: {len(y_train)} samples")
    else:
        logger.info(f"  HOLD не доминирует ({hold_count}/{len(y_train)}), undersampling не нужен")

    # Метапризнаки режима для весов — строго из train-зоны (иначе regime/trend
    # протекут из stacking/validation) и только по оставшимся после undersampling.
    train_regime = _train_zone_values(df_enhanced, "market_regime", train_end, y_train.index)
    train_trend_strength = _train_zone_values(
        df_enhanced, TARGET_TREND_COL, train_end, y_train.index
    )

    logger.info("⚖️ Расчет весов классов для борьбы с дисбалансом...")
    classes = np.unique(y_train)
    sample_weights_final = build_sample_weights(y_train, train_regime, train_trend_strength)

    # Для transformer_tree нужны исходные данные с close_price, а не только признаки
    # Используем df_enhanced (до удаления колонок), но только train часть
    # (ограниченную train_end из 3-level split, чтобы stacking/validation не утекли).
    df_enhanced_train = df_enhanced.iloc[:train_end].copy()

    transformer_tree = DataTransformer(standardize=False)
    transformer_tree.fit(df_enhanced_train)
    transformer_tree.save(
        os.path.join(model_dir, f"transformer_tree_{safe_currency}_{horizon}.joblib")
    )

    logger.info("\n--- Обучение базовых моделей ---")
    xgb_model = train_xgb(
        X_train, y_train, safe_currency, horizon, sample_weight=sample_weights_final
    )
    lgb_model = train_lgb(
        X_train, y_train, safe_currency, horizon, sample_weight=sample_weights_final
    )
    cat_model = train_catboost(
        X_train, y_train, safe_currency, horizon, sample_weight=sample_weights_final
    )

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
    X_stacking_fit = np.nan_to_num(np.concatenate(base_preds_stack_aligned, axis=1))

    # 2) Base predictions на VALIDATION zone — идут только в финальную оценку,
    #    НИ В КОЕМ СЛУЧАЕ не используются для обучения stacking.
    base_preds_holdout = [
        xgb_model.predict_proba(X_holdout),
        lgb_model.predict_proba(X_holdout),
        cat_model.predict_proba(X_holdout),
    ]
    min_len = min(len(p) for p in base_preds_holdout)
    base_preds_holdout_aligned = [p[:min_len] for p in base_preds_holdout]
    y_holdout_aligned = y_holdout.iloc[:min_len].values
    X_stacking_eval = np.nan_to_num(np.concatenate(base_preds_holdout_aligned, axis=1))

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
        logger.info("✅ HMM обучен и сохранён (используется как фильтр, не в стекинге)")
    except Exception as e:
        logger.warning(f"⚠️ HMM не обучен (не критично): {e}")
    logger.info(f"  Стекинг-вход: {X_stacking_fit.shape[1]} фичей (только base probs)")

    logger.info("\n--- Обучение продвинутого стекинга ---")
    stacking_model = None

    if use_3level_split and len(np.unique(y_stacking_aligned)) > 1:
        # Inner temporal split внутри STACKING zone: первые 80% — fit, последние
        # 20% — calibration (isotonic) на непересекающемся hold-out'е. Это
        # отделённый от VALIDATION zone контур, поэтому итоговые метрики
        # остаются out-of-sample.
        n_stack = len(y_stacking_aligned)
        calib_size = max(int(n_stack * STACKING_CALIB_FRACTION), STACKING_MIN_CALIB)
        fit_end = n_stack - calib_size

        if (
            fit_end >= STACKING_MIN_FIT
            and calib_size >= STACKING_MIN_CALIB
            and len(np.unique(y_stacking_aligned[:fit_end])) > 1
        ):
            stacking_model = AdvancedStacking(purge_bars=purge_bars)
            stacking_model.fit(X_stacking_fit[:fit_end], y_stacking_aligned[:fit_end])
            stacking_model.calibrate(
                X_stacking_fit[fit_end:], y_stacking_aligned[fit_end:], method="isotonic"
            )
        else:
            logger.warning(
                f"⚠️ STACKING zone мала (n={n_stack}) — обучаем stacking без отдельной "
                f"калибровки (fit на всей zone, isotonic пропущен)."
            )
            stacking_model = AdvancedStacking(purge_bars=purge_bars)
            stacking_model.fit(X_stacking_fit, y_stacking_aligned)

        logger.info(
            f"✅ Продвинутый стекинг для {currency} ({horizon}) обучен на STACKING zone "
            f"(n={len(y_stacking_aligned)}), метрики будут считаться на VALIDATION zone "
            f"(n={len(y_holdout_aligned)})."
        )
    elif not use_3level_split and len(np.unique(y_holdout_aligned)) > 1:
        # Legacy-путь: stacking fit == eval (inflated metrics). Оставлен для
        # малых датасетов, где 3-level split невозможен.
        logger.warning("Legacy stacking fit: STACKING zone == VALIDATION zone, метрики завышены.")
        stacking_model = AdvancedStacking(purge_bars=purge_bars)
        stacking_model.fit(X_stacking_eval, y_holdout_aligned)
    else:
        logger.warning(
            f"Невозможно обучить стекинг-модель для {currency} ({horizon}): "
            f"в stacking/validation-наборе меньше 2 классов. Пропускаем."
        )

    logger.info("\n--- Сохранение моделей ---")
    save_model_with_metadata(xgb_model, f"xgb_{horizon}", safe_currency, {"unified": df_unified})
    save_model_with_metadata(lgb_model, f"lgb_{horizon}", safe_currency, {"unified": df_unified})
    save_model_with_metadata(
        cat_model, f"catboost_{horizon}", safe_currency, {"unified": df_unified}
    )

    if stacking_model:
        save_model_with_metadata(
            stacking_model, f"stacking_{horizon}", safe_currency, {"unified": df_unified}
        )

    logger.info(f"\n🎉 Обучение для {currency} на горизонте {horizon} завершено!")

    return evaluate_on_holdout(
        currency=currency,
        horizon=horizon,
        base_models={"XGBoost": xgb_model, "LightGBM": lgb_model, "CatBoost": cat_model},
        stacking_model=stacking_model,
        X_holdout=X_holdout.iloc[:min_len],
        X_stacking_eval=X_stacking_eval,
        y_holdout=y_holdout_aligned,
        classes=classes,
        labels_all=(labels_all_str, labels_all_imb),
        labels_holdout=(holdout_str, holdout_imb),
        detailed_logs=detailed_eval_logs,
    )


def _eval_summary(currency, horizon, y_holdout, labels_all, labels_holdout, status, best=None, n=0):
    """Единый формат результата train_all_models (успех и обе ветки отказа)."""
    return {
        "currency": currency,
        "horizon": horizon,
        "holdout_size": len(y_holdout),
        "evaluated_models": n,
        "best_model": str(best["model"]) if best else "",
        "best_f1": float(best["f1"]) if best else 0.0,
        "best_roc_auc": float(best["roc_auc"]) if best else 0.0,
        "status": status,
        "labels_all": labels_all[0],
        "labels_holdout": labels_holdout[0],
        "imbalance_all": labels_all[1],
        "imbalance_holdout": labels_holdout[1],
        "holdout_classes": len(np.unique(y_holdout)),
    }


def _score_model(name, y_true, preds, proba, classes, detailed_logs):
    """F1/precision/recall/ROC-AUC одной модели на holdout-зоне."""
    row = {
        "model": name,
        "f1": float(f1_score(y_true, preds, average="weighted", zero_division=0)),
        "precision": float(precision_score(y_true, preds, average="weighted", zero_division=0)),
        "recall": float(recall_score(y_true, preds, average="weighted", zero_division=0)),
        "roc_auc": float(
            roc_auc_score(y_true, proba, multi_class="ovr", average="weighted", labels=classes)
        ),
    }
    if detailed_logs:
        logger.info(
            f"Holdout {name} -> F1: {row['f1']:.4f}, Precision: {row['precision']:.4f}, "
            f"Recall: {row['recall']:.4f}, ROC-AUC: {row['roc_auc']:.4f}"
        )
        logger.info(f"Confusion Matrix for {name} on holdout:")
        logger.info(confusion_matrix(y_true, preds))
    return row


def evaluate_on_holdout(
    *,
    currency,
    horizon,
    base_models,
    stacking_model,
    X_holdout,
    X_stacking_eval,
    y_holdout,
    classes,
    labels_all,
    labels_holdout,
    detailed_logs=False,
):
    """Финальная оценка на VALIDATION-зоне, которую модели ни разу не видели."""
    if len(y_holdout) < 2 or len(np.unique(y_holdout)) < 2:
        logger.warning(
            f"Holdout-набор слишком мал или содержит только один класс "
            f"({len(y_holdout)} записей). Финальная оценка невозможна."
        )
        return _eval_summary(
            currency, horizon, y_holdout, labels_all, labels_holdout, "holdout_insufficient"
        )

    if detailed_logs:
        logger.info(f"\n📈 Финальная оценка моделей на holdout-наборе ({len(y_holdout)} записей):")

    eval_rows = [
        _score_model(
            name,
            y_holdout,
            model.predict(X_holdout),
            model.predict_proba(X_holdout),
            classes,
            detailed_logs,
        )
        for name, model in base_models.items()
    ]

    if stacking_model:
        eval_rows.append(
            _score_model(
                f"AdvancedStacking:{stacking_model.best_meta_name}",
                y_holdout,
                stacking_model.predict(X_stacking_eval),
                stacking_model.predict_proba(X_stacking_eval),
                classes,
                detailed_logs,
            )
        )

    if not eval_rows:
        return _eval_summary(
            currency, horizon, y_holdout, labels_all, labels_holdout, "no_models_evaluated"
        )

    best = max(eval_rows, key=lambda r: (r["f1"], r["roc_auc"]))
    return _eval_summary(
        currency,
        horizon,
        y_holdout,
        labels_all,
        labels_holdout,
        "ok",
        best=best,
        n=len(eval_rows),
    )
