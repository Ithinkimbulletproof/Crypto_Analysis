"""Инференс: загрузка моделей, фичи, ансамблевое решение о сигнале.

Решение о сигнале принимает ОДНА функция :func:`decide_signal`, которую
вызывают оба пути — live (:func:`make_predictions`) и бэктест
(:func:`precompute_signals_bulk`). Раньше это были две независимые копии по
~200 строк с продублированными порогами (ADX, min_signal_prob, soft-vote,
strength, HMM-карты, формула confidence): правка порога в одном месте молча
разводила бэктест с live, а единственной страховкой была отдельная
management-команда verify_backtest_live_parity, которую нужно было не забыть
запустить. Теперь пороги живут в константах модуля, а логика — в одной чистой
функции, которую легко покрыть табличным тестом.
"""

import json
import logging
import os
import warnings
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd

from crypto_analysis.ml_models.feature_engineering import FeatureEngineer
from crypto_analysis.ml_models.hmm_regime import _prepare_features as hmm_prepare_features
from crypto_analysis.ml_models.hmm_regime import (
    load_hmm,
    predict_regime,
)
from crypto_analysis.ml_models.indicators import ADX_PERIOD, SIGNAL_ADX_MIN, compute_adx
from crypto_analysis.ml_models.paths import DATA_DIRNAME, MODEL_DIR, PREDICTIONS_DIRNAME
from crypto_analysis.ml_models.tree_models import DataTransformer
from crypto_analysis.symbols import to_underscore
from crypto_analysis.trading.strategy_config import ATR_WINDOW

warnings.filterwarnings("ignore", category=RuntimeWarning, module="sklearn")
warnings.filterwarnings("ignore", category=RuntimeWarning, module="numpy")
warnings.filterwarnings(
    "ignore",
    message="X does not have valid feature names",
    module="sklearn",
)

logger = logging.getLogger(__name__)

DATA_DIR = DATA_DIRNAME
HORIZONS = ["24h"]
BASE_MODEL_NAMES = ("xgb", "lgb", "catboost")
CLASS_NAMES = {0: "SHORT", 1: "HOLD", 2: "LONG"}

# Самое длинное окно, которое реально использует engineer_features: MVRV/onchain
# считаются по 90 дням (2160 часовых баров). На более коротком окне десятки
# признаков вырождаются в NaN → ffill → нули, тогда как при обучении те же
# признаки были осмысленны. Это train-serving skew по построению, поэтому окно
# короче порога логируется предупреждением.
MIN_FEATURE_HISTORY_BARS = 2160
DEFAULT_LOOKBACK = MIN_FEATURE_HISTORY_BARS + 24

# ════════════════════════════════════════════════════════════════
# Единая конфигурация решающей логики (live == backtest)
# ════════════════════════════════════════════════════════════════

# Вероятностные пороги стекинга
MIN_SIGNAL_PROB = 0.23  # минимальная вероятность класса, чтобы вообще смотреть
MIN_ADVANTAGE = 0.04  # насколько направление должно опережать противоположное
MAX_HOLD_DOMINANCE = 0.52  # насколько HOLD может доминировать и всё же не блокировать
STRONG_PROBA = 0.30
VERY_STRONG_PROBA = 0.35

# Голосование базовых моделей
SOFT_VOTE_THRESH = 0.25  # базовая модель «за» направление, если даёт ему >= 25%

# HMM-фильтр режима: low-vol (0) и high-vol (2) исторически убыточны —
# торгуем только medium-vol (1), в остальных режимах требуем больше согласия.
HMM_BLOCK_TRADE_STATES = (0, 2)
HMM_MIN_VOTES = {0: 2, 1: 1, 2: 2}
HMM_PROB_BOOST = {0: 0.03, 1: 0.0, 2: 0.02}
HMM_DEFAULT_MIN_VOTES = 1
HMM_DEFAULT_PROB_BOOST = 0.0

# Confidence = вероятность × коэффициент согласия базовых моделей.
AGREEMENT_BASE = 0.7
AGREEMENT_SPAN = 0.3
HOLD_CONFIDENCE_FACTOR = 0.7

# Порог для отчётного adaptive_threshold (в решении НЕ участвует).
CONFIDENCE_THRESHOLD = 0.45  # Для 3-классовой задачи (LONG/HOLD/SHORT) порог ниже
ADAPTIVE_THRESHOLD_SPAN = 0.05
ADAPTIVE_THRESHOLD_MIN = 0.40
ADAPTIVE_THRESHOLD_MAX = 0.55
VOL_WINDOW = 24
MAX_VOL_RATIO = 2.0


@dataclass(frozen=True)
class SignalDecision:
    """Результат решающей логики по одному бару."""

    signal: str  # LONG / SHORT / HOLD
    strength: str  # weak / strong / very_strong
    num_agreeing: int  # сколько базовых моделей soft-голосуют за сигнал
    agreement_ratio: float
    confidence: float
    num_soft_long: int
    num_soft_short: int
    num_long_votes: int  # argmax-голоса, только для диагностики
    num_short_votes: int
    has_trend: bool
    min_votes: int  # требование по голосам с учётом HMM-режима
    adj_min_signal_prob: float
    blocked_by_hmm: bool


def decide_signal(
    final_proba,
    base_proba,
    adx_value: float | None,
    hmm_state: int,
) -> SignalDecision:
    """Решение о сигнале по вероятностям стекинга и голосам базовых моделей.

    Parameters
    ----------
    final_proba : array-like (3,)
        Вероятности стекинга [SHORT, HOLD, LONG].
    base_proba : array-like (K, 3)
        Вероятности каждой базовой модели.
    adx_value : float | None
        ADX бара. ``None``/NaN означает «тренд посчитать не удалось» → сделка
        НЕ разрешается (раньше live-ветка в этом случае ставила has_trend=True,
        то есть торговый гейт был fail-open, а бэктест — fail-closed).
    hmm_state : int
        Состояние HMM-режима; -1 — неизвестно (фильтр не применяется).
    """
    final_proba = np.asarray(final_proba, dtype=float)
    base_proba = np.atleast_2d(np.asarray(base_proba, dtype=float))

    proba_short, proba_hold, proba_long = final_proba[0], final_proba[1], final_proba[2]

    base_classes = np.argmax(base_proba, axis=1)
    num_long_votes = int(np.sum(base_classes == 2))
    num_short_votes = int(np.sum(base_classes == 0))
    num_soft_long = int(np.sum(base_proba[:, 2] >= SOFT_VOTE_THRESH))
    num_soft_short = int(np.sum(base_proba[:, 0] >= SOFT_VOTE_THRESH))

    has_trend = adx_value is not None and not pd.isna(adx_value) and adx_value >= SIGNAL_ADX_MIN

    min_votes = HMM_MIN_VOTES.get(hmm_state, HMM_DEFAULT_MIN_VOTES)
    prob_boost = HMM_PROB_BOOST.get(hmm_state, HMM_DEFAULT_PROB_BOOST)
    adj_min_signal_prob = MIN_SIGNAL_PROB + prob_boost

    long_ok = (
        has_trend
        and proba_long >= adj_min_signal_prob
        and (proba_long - proba_hold) >= -MAX_HOLD_DOMINANCE
        and (proba_long - proba_short) >= MIN_ADVANTAGE
    )
    short_ok = (
        has_trend
        and proba_short >= adj_min_signal_prob
        and (proba_short - proba_hold) >= -MAX_HOLD_DOMINANCE
        and (proba_short - proba_long) >= MIN_ADVANTAGE
    )

    signal, strength, num_agreeing = "HOLD", "weak", 0
    if long_ok and num_soft_long >= min_votes:
        signal, num_agreeing = "LONG", num_soft_long
        strength = _strength_for(proba_long)
    elif short_ok and num_soft_short >= min_votes:
        signal, num_agreeing = "SHORT", num_soft_short
        strength = _strength_for(proba_short)

    blocked_by_hmm = hmm_state in HMM_BLOCK_TRADE_STATES and signal != "HOLD"
    if blocked_by_hmm:
        signal, strength, num_agreeing = "HOLD", "weak", 0

    n_base = base_proba.shape[0]
    agreement_ratio = num_agreeing / n_base if n_base > 0 else 0.0
    agreement_factor = AGREEMENT_BASE + AGREEMENT_SPAN * agreement_ratio
    if signal == "LONG":
        confidence = proba_long * agreement_factor
    elif signal == "SHORT":
        confidence = proba_short * agreement_factor
    else:
        confidence = float(np.max(final_proba)) * HOLD_CONFIDENCE_FACTOR

    return SignalDecision(
        signal=signal,
        strength=strength,
        num_agreeing=int(num_agreeing),
        agreement_ratio=float(agreement_ratio),
        confidence=float(confidence),
        num_soft_long=num_soft_long,
        num_soft_short=num_soft_short,
        num_long_votes=num_long_votes,
        num_short_votes=num_short_votes,
        has_trend=has_trend,
        min_votes=int(min_votes),
        adj_min_signal_prob=float(adj_min_signal_prob),
        blocked_by_hmm=blocked_by_hmm,
    )


def _strength_for(proba: float) -> str:
    """Сила сигнала по вероятности стекинга."""
    if proba >= VERY_STRONG_PROBA:
        return "very_strong"
    if proba >= STRONG_PROBA:
        return "strong"
    return "weak"


def _hold_detail(
    d: SignalDecision,
    final_proba,
    adx_value: float | None,
) -> str:
    """Человекочитаемое объяснение, почему бар остался HOLD (для логов бэктеста)."""
    proba_short, proba_hold, proba_long = final_proba[0], final_proba[1], final_proba[2]
    adx_str = f"ADX={float(adx_value):.1f}" if adx_value is not None else "ADX=?"
    parts = [
        f"{adx_str}<{SIGNAL_ADX_MIN:g}" if not d.has_trend and adx_value is not None else adx_str
    ]
    parts.append(f"S={proba_short:.2f} H={proba_hold:.2f} L={proba_long:.2f}")
    parts.append(
        f"Lsoft={d.num_soft_long} Ssoft={d.num_soft_short} "
        f"Largmax={d.num_long_votes} Sargmax={d.num_short_votes}"
    )
    if d.blocked_by_hmm:
        parts.append("HMM-блок режима")

    for side, proba, opposite, soft in (
        ("L", proba_long, proba_short, d.num_soft_long),
        ("S", proba_short, proba_long, d.num_soft_short),
    ):
        why = []
        if not d.has_trend:
            why.append("тренд")
        if proba < d.adj_min_signal_prob:
            why.append(f"{side}<{d.adj_min_signal_prob:.2f}")
        if (proba - proba_hold) < -MAX_HOLD_DOMINANCE:
            why.append(f"{side}<<HOLD")
        if (proba - opposite) < MIN_ADVANTAGE:
            why.append(f"преимущество<{MIN_ADVANTAGE}")
        if soft < d.min_votes:
            why.append(f"soft<{d.min_votes}")
        if why:
            parts.append(f"не{side}:" + ",".join(why))
    return " ".join(parts)


def _adaptive_threshold(window: pd.DataFrame) -> float:
    """Отчётный порог уверенности, скорректированный на волатильность.

    NB: в решении о сигнале НЕ участвует — пишется в результат и в CSV как
    диагностика. Оставлен осознанно, чтобы не ломать формат отчётов.
    """
    if "close_price" not in window.columns or len(window) < VOL_WINDOW:
        return CONFIDENCE_THRESHOLD
    returns = window["close_price"].pct_change().dropna()
    if returns.empty:
        return CONFIDENCE_THRESHOLD
    hist_vol = returns.std()
    if not hist_vol > 0:
        return CONFIDENCE_THRESHOLD
    market_volatility = returns.rolling(min(VOL_WINDOW, len(returns))).std().iloc[-1]
    vol_normalized = min(market_volatility / hist_vol, MAX_VOL_RATIO)
    threshold = CONFIDENCE_THRESHOLD + (vol_normalized - 1.0) * ADAPTIVE_THRESHOLD_SPAN
    return float(max(ADAPTIVE_THRESHOLD_MIN, min(ADAPTIVE_THRESHOLD_MAX, threshold)))


def _model_feature_order(name: str, model_obj, transformer_tree, fallback_columns) -> list[str]:
    """Порядок фич, которого ждёт обученная модель (у каждой библиотеки свой атрибут)."""
    required = None
    if name == "catboost":
        if hasattr(model_obj, "feature_names_"):
            required = list(model_obj.feature_names_)
        elif hasattr(model_obj, "get_feature_names"):
            required = model_obj.get_feature_names()
    elif name == "xgb":
        try:
            booster = model_obj.get_booster() if hasattr(model_obj, "get_booster") else None
            required = list(booster.feature_names) if booster is not None else None
        except Exception as e:
            logger.warning("xgb: не удалось получить feature_names из booster: %s", e)
            required = None
    elif name == "lgb":
        if hasattr(model_obj, "feature_name_"):
            required = list(model_obj.feature_name_)
        elif hasattr(model_obj, "feature_names_in_"):
            required = list(model_obj.feature_names_in_)

    if required is None:
        required = list(getattr(transformer_tree, "feature_cols_", fallback_columns))
    return list(required)


def _align_to_feature_order(X: pd.DataFrame, feature_order: list[str]) -> pd.DataFrame:
    """Добрать недостающие колонки нулями и вернуть их в порядке модели."""
    missing = [c for c in feature_order if c not in X.columns]
    if missing:
        X = pd.concat(
            [X, pd.DataFrame(0, index=X.index, columns=missing)],
            axis=1,
        )
    return X[feature_order]


def load_model_and_transformer(currency, horizon):
    models = {}

    for name in BASE_MODEL_NAMES:
        model_name_with_horizon = f"{name}_{horizon}"
        meta_path = os.path.join(MODEL_DIR, f"{model_name_with_horizon}_{currency}_meta.json")
        if not os.path.exists(meta_path):
            continue

        model_path_pkl = os.path.join(MODEL_DIR, f"{model_name_with_horizon}_{currency}.pkl")
        if os.path.exists(model_path_pkl):
            models[name] = joblib.load(model_path_pkl)

    stacking_name = f"stacking_{horizon}"
    stacking_path = os.path.join(MODEL_DIR, f"{stacking_name}_{currency}.pkl")
    if os.path.exists(stacking_path):
        models["stacking"] = joblib.load(stacking_path)

    hmm_model = load_hmm(currency, horizon, MODEL_DIR)
    if hmm_model is not None:
        models["hmm"] = hmm_model

    transformers = {}
    tree_path = os.path.join(MODEL_DIR, f"transformer_tree_{currency}_{horizon}.joblib")
    if os.path.exists(tree_path):
        transformers["tree"] = DataTransformer.load(tree_path)

    return models, transformers


def make_predictions(
    window,
    lookback=DEFAULT_LOOKBACK,
    currency=None,
    loaded_models=None,
    loaded_transformers=None,
    horizons_to_predict=None,
    precomputed_adx=None,
):
    """Сигнал по последнему бару окна `window` для каждого горизонта."""
    if currency is None:
        currency = to_underscore(window["series"].iloc[0])

    if len(window) < lookback:
        raise ValueError(
            f"Недостаточно данных для предсказания: нужно {lookback}, есть {len(window)}"
        )
    if len(window) < MIN_FEATURE_HISTORY_BARS:
        logger.warning(
            "%s: окно %d баров короче %d — длинные признаки (onchain/MVRV, 7d/30d "
            "z-score) вырождаются в константы, инференс расходится с обучением.",
            currency,
            len(window),
            MIN_FEATURE_HISTORY_BARS,
        )

    results = {}
    horizons = horizons_to_predict if horizons_to_predict is not None else HORIZONS

    for horizon in horizons:
        if loaded_models is None or loaded_transformers is None:
            models, transformers = load_model_and_transformer(currency, horizon)
        else:
            models, transformers = loaded_models, loaded_transformers

        if not models or "stacking" not in models or not transformers or "tree" not in transformers:
            logger.warning(
                "Пропускаем горизонт %s для %s: не найдены все необходимые модели "
                "или трансформеры.",
                horizon,
                currency,
            )
            continue

        transformer_tree = transformers["tree"]
        window_enhanced = FeatureEngineer().engineer_features(window.copy())

        X_tree_base = transformer_tree.transform(window_enhanced)
        if not isinstance(X_tree_base, pd.DataFrame):
            X_tree_base = pd.DataFrame(X_tree_base)
        X_tree_base = X_tree_base.fillna(0)

        base_preds = []
        for name in BASE_MODEL_NAMES:
            if name not in models:
                continue
            model_obj = models[name]["model"] if isinstance(models[name], dict) else models[name]
            feature_order = _model_feature_order(
                name, model_obj, transformer_tree, X_tree_base.columns
            )
            X_model = _align_to_feature_order(X_tree_base.copy(), feature_order)
            last_row = X_model.iloc[[-1]].apply(pd.to_numeric, errors="coerce").fillna(0)
            base_preds.append(model_obj.predict_proba(last_row)[0])

        n_base = sum(1 for n in BASE_MODEL_NAMES if n in models)
        if len(base_preds) != n_base:
            logger.error(
                "Ошибка стэкинга для %s %s: к-во предсказаний (%d) не совпадает "
                "с к-вом базовых моделей (%d).",
                currency,
                horizon,
                len(base_preds),
                n_base,
            )
            continue

        base_preds_array = np.array(base_preds)
        # HMM НЕ добавляется в стекинг — используется как независимый фильтр ниже
        final_proba = models["stacking"].predict_proba(base_preds_array.reshape(1, -1))[0]

        # --- ADX ---
        adx_value = None
        if precomputed_adx is not None and not pd.isna(precomputed_adx):
            adx_value = float(precomputed_adx)
        elif all(c in window.columns for c in ("high_price", "low_price", "close_price")):
            try:
                adx_value = float(
                    compute_adx(
                        window["high_price"],
                        window["low_price"],
                        window["close_price"],
                        window=ADX_PERIOD,
                    ).iloc[-1]
                )
            except Exception as e:
                logger.warning(
                    "%s %s: ADX не посчитан (%s) — сделка не разрешается", currency, horizon, e
                )

        # --- HMM regime ---
        hmm_state = -1
        if "hmm" in models:
            try:
                hmm_state = int(predict_regime(models["hmm"], window)["state"])
            except Exception as e:
                logger.warning("HMM predict_regime failed (single): %s → hmm_state=-1, no block", e)

        decision = decide_signal(final_proba, base_preds_array, adx_value, hmm_state)

        results[horizon] = {
            "signal": decision.signal,
            "confidence": decision.confidence,
            "probabilities": final_proba.tolist(),
            "agreement_ratio": decision.agreement_ratio,
            "num_agreeing_models": decision.num_agreeing,
            "adx_value": adx_value,
            "hmm_state": hmm_state,
            "signal_strength": decision.strength,
            "adaptive_threshold": _adaptive_threshold(window),
            "base_models_confidence": float(np.mean(np.max(base_preds_array, axis=1))),
            "atr_value": _last_atr(window),
            "volatility": _last_volatility(window),
        }
        if decision.signal == "HOLD":
            results[horizon]["hold_detail"] = _hold_detail(decision, final_proba, adx_value)

    return results


def _last_atr(window: pd.DataFrame) -> float | None:
    """ATR-14 последнего бара окна (для адаптивных SL/TP). None — если не посчитать."""
    needed = ("high_price", "low_price", "close_price")
    if not all(c in window.columns for c in needed) or len(window) < ATR_WINDOW:
        return None
    try:
        from crypto_analysis.trading.strategy_utils import compute_atr_series

        return float(
            compute_atr_series(
                window["high_price"], window["low_price"], window["close_price"], window=ATR_WINDOW
            ).iloc[-1]
        )
    except Exception as e:
        logger.warning("ATR для адаптивных SL/TP не посчитан: %s", e)
        return None


def _last_volatility(window: pd.DataFrame) -> float | None:
    """Скользящая волатильность доходностей последнего бара. None — если не посчитать."""
    if "close_price" not in window.columns or len(window) < VOL_WINDOW:
        return None
    try:
        ret = window["close_price"].pct_change().dropna()
        if ret.empty:
            return None
        return float(ret.rolling(min(VOL_WINDOW, len(ret))).std().iloc[-1])
    except Exception as e:
        logger.warning("Волатильность для адаптивных SL/TP не посчитана: %s", e)
        return None


def precompute_signals_bulk(
    history: pd.DataFrame,
    models: dict,
    transformers: dict,
    horizon: str,
    currency: str,
    lookback: int = 48,
    adx_series=None,
):
    """
    Предвычислить сигналы для ВСЕХ баров history разом (для бэктеста).

    Возвращает DataFrame длиной len(history) с колонками:
        signal, confidence, signal_strength, num_agreeing_models, adx_value
    Для строк с индексом < lookback — signal="HOLD".

    Решение принимает та же :func:`decide_signal`, что и live-путь.
    """
    n = len(history)

    out = pd.DataFrame(
        {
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
        },
        index=history.index,
    )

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
    history_enhanced = FeatureEngineer().engineer_features(history.copy())

    X_all = transformer_tree.transform(history_enhanced)
    if not isinstance(X_all, pd.DataFrame):
        X_all = pd.DataFrame(X_all)
    X_all = X_all.fillna(0)

    all_base_proba = []
    for name in BASE_MODEL_NAMES:
        if name not in models:
            continue
        model_obj = models[name]["model"] if isinstance(models[name], dict) else models[name]
        feature_order = _model_feature_order(name, model_obj, transformer_tree, X_all.columns)
        X_model = _align_to_feature_order(X_all.copy(), feature_order)
        X_model = X_model.apply(pd.to_numeric, errors="coerce").fillna(0)
        # DataFrame с явными именами колонок в порядке модели — убирает предупреждение sklearn
        # "X does not have valid feature names, but LGBMClassifier was fitted with feature names"
        if hasattr(model_obj, "feature_names_in_") or (
            name == "lgb" and hasattr(model_obj, "feature_name_")
        ):
            X_model = pd.DataFrame(np.asarray(X_model), columns=feature_order, index=X_model.index)
        all_base_proba.append(model_obj.predict_proba(X_model))

    if len(all_base_proba) == 0 or "stacking" not in models:
        logger.warning(
            "precompute_signals_bulk: нет моделей или стекинга для %s/%s", currency, horizon
        )
        return out

    loaded_base_names = [name for name in BASE_MODEL_NAMES if name in models]

    base_stack = np.stack(all_base_proba, axis=1)  # (n, K, 3)
    n_models = base_stack.shape[1]

    # HMM НЕ добавляется в стекинг — используется как независимый фильтр в signal logic
    final_proba_all = models["stacking"].predict_proba(base_stack.reshape(n, n_models * 3))

    hmm_states = _bulk_hmm_states(history, models, n)
    if adx_series is None:
        adx_series = _bulk_adx(history)

    out["hmm_state"] = -1  # колонка для отладки режима; -1 = бар не оценивался

    for idx in range(lookback, n):
        row_idx = history.index[idx]
        fp = final_proba_all[idx]
        adx_val = adx_series.iloc[idx] if idx < len(adx_series) else np.nan
        decision = decide_signal(
            fp,
            base_stack[idx],
            None if pd.isna(adx_val) else float(adx_val),
            int(hmm_states[idx]) if idx < len(hmm_states) else 1,
        )

        out.at[row_idx, "signal"] = decision.signal
        out.at[row_idx, "confidence"] = decision.confidence
        out.at[row_idx, "signal_strength"] = decision.strength
        out.at[row_idx, "num_agreeing_models"] = decision.num_agreeing
        out.at[row_idx, "adx_value"] = 0.0 if pd.isna(adx_val) else float(adx_val)
        out.at[row_idx, "proba_short"] = fp[0]
        out.at[row_idx, "proba_hold"] = fp[1]
        out.at[row_idx, "proba_long"] = fp[2]
        out.at[row_idx, "hmm_state"] = int(hmm_states[idx]) if idx < len(hmm_states) else 1

        base_pred_classes = np.argmax(base_stack[idx], axis=1)
        for k_idx, bname in enumerate(loaded_base_names):
            col = f"{bname}_pred"
            if col in out.columns:
                out.at[row_idx, col] = CLASS_NAMES.get(int(base_pred_classes[k_idx]), "HOLD")

    return out


def _bulk_hmm_states(history: pd.DataFrame, models: dict, n: int) -> np.ndarray:
    """Состояния HMM-режима по всем барам. По умолчанию 1 (medium-vol)."""
    hmm_states = np.ones(n, dtype=int)
    if "hmm" not in models:
        return hmm_states
    try:
        X_hmm = hmm_prepare_features(history)
        hmm_decoded = np.argmax(models["hmm"].predict_proba(X_hmm), axis=1)
        # Выравниваем: X_hmm может быть короче history из-за dropna
        pad = n - len(hmm_decoded)
        if pad > 0:
            hmm_states[pad:] = hmm_decoded
        else:
            hmm_states = hmm_decoded[:n]
    except Exception as e:
        logger.warning("HMM bulk regime FAILED: %s → all bars default to state 1 (medium-vol)", e)
        return hmm_states

    unique, counts = np.unique(hmm_states, return_counts=True)
    logger.info(
        "HMM regime distribution (all bars): %s",
        {int(s): f"{c / n * 100:.1f}%" for s, c in zip(unique, counts, strict=True)},
    )
    if len(unique) == 1:
        logger.warning(
            "HMM SILENT FAILURE: все %d баров = state %d. "
            "Модель не различает режимы — проверьте обучение HMM.",
            n,
            int(unique[0]),
        )
    return hmm_states


def _bulk_adx(history: pd.DataFrame) -> pd.Series:
    """ADX по всей истории; при ошибке — NaN (сделки не разрешаются)."""
    try:
        adx = compute_adx(
            history["high_price"],
            history["low_price"],
            history["close_price"],
            window=ADX_PERIOD,
        )
        adx.index = history.index
        return adx
    except Exception as e:
        logger.warning("ADX по истории не посчитан (%s) — сигналы блокируются", e)
        return pd.Series(np.nan, index=history.index)


def run_predictions(lookback: int = DEFAULT_LOOKBACK):
    """Прогнать инференс по всем unified_data_*.csv и сохранить JSON-результаты."""
    unified_files = [
        f for f in os.listdir(DATA_DIR) if f.startswith("unified_data_") and f.endswith(".csv")
    ]

    if not unified_files:
        logger.error("В папке %s не найдено файлов unified_data_*.csv", DATA_DIR)
        return

    for file_path in unified_files:
        currency_name = file_path.replace("unified_data_", "").replace(".csv", "")
        try:
            logger.info("Запуск предсказаний для %s...", currency_name)
            full_data = pd.read_csv(os.path.join(DATA_DIR, file_path))
            window = full_data.tail(lookback)

            predictions = make_predictions(window, lookback, currency=currency_name)

            os.makedirs(PREDICTIONS_DIRNAME, exist_ok=True)
            pred_file = os.path.join(PREDICTIONS_DIRNAME, f"prediction_{currency_name}.json")
            with open(pred_file, "w") as f:
                json.dump(predictions, f, indent=4)
            logger.info("Предсказания для %s сохранены в %s", currency_name, pred_file)

        except Exception as e:
            logger.error("Ошибка при обработке %s: %s", currency_name, e)

    logger.info("Все предсказания завершены!")
