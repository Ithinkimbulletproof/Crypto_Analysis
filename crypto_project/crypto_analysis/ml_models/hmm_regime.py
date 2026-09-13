"""
HMM Regime Detector — определение режима рынка через Hidden Markov Model.

Обучается на log-returns + реализованной волатильности.
Выдаёт: state (0/1/2) + вероятности каждого состояния.

Состояния (3):
  - low-vol (спокойный рынок / боковик)
  - medium-vol (умеренный тренд)
  - high-vol (сильный тренд / высокая волатильность)

Обучается в train_models, используется в predictions.
Файл сохраняется как models/hmm_{horizon}_{currency}.pkl
"""

import logging
import os

import joblib
import numpy as np
import pandas as pd

from crypto_analysis.ml_models.paths import MODEL_DIR
from crypto_analysis.ml_models.seeding import SEED
from crypto_analysis.symbols import to_underscore

logger = logging.getLogger(__name__)

# Количество скрытых состояний (3 = low/medium/high vol)
N_STATES = 3

# Окно для rolling volatility
VOL_WINDOW = 14


def _prepare_features(df: pd.DataFrame) -> np.ndarray:
    """
    Подготовить фичи для HMM из DataFrame с close_price.

    Фичи (2):
      1. log-returns
      2. rolling realized volatility (std of returns за VOL_WINDOW баров)

    Returns:
        np.ndarray shape (n_samples, 2), без NaN.
    """
    close = df["close_price"]

    log_returns = np.log(close / close.shift(1))
    rolling_vol = log_returns.rolling(VOL_WINDOW, min_periods=1).std()

    features = pd.DataFrame(
        {
            "log_return": log_returns,
            "rolling_vol": rolling_vol,
        }
    ).dropna()

    return features.values


def _normalize_covars_diag(covars: np.ndarray, n_components: int, n_dim: int) -> np.ndarray:
    """
    Привести covars к форме (n_components, n_dim) для covariance_type='diag'.
    Если covars 3D (n_components, n_dim, n_dim), взять диагональ.
    """
    covars = np.asarray(covars, dtype=np.float64)
    if covars.ndim == 3:
        # (n_components, n_dim, n_dim) -> диагональ -> (n_components, n_dim)
        covars = np.array([np.diag(c) for c in covars])
    if covars.shape != (n_components, n_dim):
        raise ValueError(
            f"'diag' covars must have shape (n_components, n_dim)=({n_components}, {n_dim}), got {covars.shape}"
        )
    return np.ascontiguousarray(covars)


def fit_hmm(df: pd.DataFrame, n_states: int = N_STATES):
    """
    Обучить GaussianHMM на данных.

    Args:
        df: DataFrame с колонкой close_price.
        n_states: количество скрытых состояний.

    Returns:
        Обученная модель GaussianHMM.
    """
    import warnings

    from hmmlearn.hmm import GaussianHMM

    X = _prepare_features(df)
    n_dim = X.shape[1]

    model = GaussianHMM(
        n_components=n_states,
        covariance_type="diag",
        n_iter=500,
        tol=1e-4,
        random_state=SEED,
        verbose=False,
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*[Cc]onvergence.*")
        model.fit(X)

    # Нормализуем covars к (n_components, n_dim); храним в переменной, т.к. setter
    # hmmlearn может возвращать (n_components, n_dim, n_dim) при чтении model.covars_
    try:
        covars_2d = _normalize_covars_diag(model.covars_, n_states, n_dim)
    except ValueError as e:
        logger.warning(f"HMM: неверная форма covars после fit: {e}")
        raise

    # Сортируем состояния по возрастанию волатильности
    # (чтобы state 0 = low-vol, state 2 = high-vol — стабильная интерпретация)
    vol_means = model.means_[:, 1]  # столбец rolling_vol
    sorted_indices = np.argsort(vol_means)

    # Переприсваиваем; covars берём из нашей 2D-копии, не из model.covars_
    model.means_ = model.means_[sorted_indices].copy()
    model.covars_ = covars_2d[sorted_indices].copy()
    model.startprob_ = model.startprob_[sorted_indices].copy()
    model.transmat_ = model.transmat_[sorted_indices][:, sorted_indices].copy()

    state_names = ["low-vol", "medium-vol", "high-vol"]
    for i in range(n_states):
        logger.info(
            f"  HMM state {i} ({state_names[i]}): "
            f"mean_return={model.means_[i, 0]:.6f}, "
            f"mean_vol={model.means_[i, 1]:.6f}"
        )

    return model


def predict_regime(model, df: pd.DataFrame) -> dict:
    """
    Предсказать текущий режим по последним данным.

    Args:
        model: обученная GaussianHMM.
        df: DataFrame с close_price (хотя бы VOL_WINDOW+1 строк).

    Returns:
        dict с ключами:
          - state: int (0=low-vol, 1=medium-vol, 2=high-vol)
          - state_proba: np.ndarray (3,) — вероятности каждого состояния
    """
    X = _prepare_features(df)
    if len(X) == 0:
        logging.warning("HMM predict_regime: пустые фичи (мало данных?) → fallback state=1")
        return {"state": 1, "state_proba": np.array([0.33, 0.34, 0.33])}

    # predict_proba через score_samples + posteriors
    state_proba = model.predict_proba(X)
    current_state = int(np.argmax(state_proba[-1]))
    current_proba = state_proba[-1]

    return {
        "state": current_state,
        "state_proba": current_proba,
    }


def predict_regime_features(model, df: pd.DataFrame) -> np.ndarray:
    """
    Получить regime-фичи для стекинга: onehot(state) + proba.

    Returns:
        np.ndarray shape (1, 6):
          [onehot_0, onehot_1, onehot_2, proba_0, proba_1, proba_2]
    """
    result = predict_regime(model, df)
    state = result["state"]
    proba = result["state_proba"]

    onehot = np.zeros(N_STATES)
    onehot[state] = 1.0

    return np.concatenate([onehot, proba]).reshape(1, -1)


def predict_regime_features_bulk(model, df: pd.DataFrame) -> np.ndarray:
    """
    Получить regime-фичи для всего DataFrame (для обучения стекинга).

    Returns:
        np.ndarray shape (n_samples, 6)
    """
    X = _prepare_features(df)
    if len(X) == 0:
        return np.zeros((len(df), N_STATES * 2))

    state_proba = model.predict_proba(X)
    states = np.argmax(state_proba, axis=1)

    # onehot encoding
    onehot = np.zeros((len(states), N_STATES))
    onehot[np.arange(len(states)), states] = 1.0

    features = np.concatenate([onehot, state_proba], axis=1)

    # X может быть короче df из-за dropna в _prepare_features;
    # дополняем начало нулями для выравнивания длины
    pad_len = len(df) - len(features)
    if pad_len > 0:
        padding = np.zeros((pad_len, features.shape[1]))
        features = np.concatenate([padding, features], axis=0)

    return features


def save_hmm(model, currency: str, horizon: str, model_dir: str = MODEL_DIR):
    """Сохранить HMM модель."""
    os.makedirs(model_dir, exist_ok=True)
    safe_currency = to_underscore(currency)
    path = os.path.join(model_dir, f"hmm_{horizon}_{safe_currency}.pkl")
    joblib.dump(model, path)
    logger.info(f"[HMM] Модель сохранена: {path}")
    return path


def load_hmm(currency: str, horizon: str, model_dir: str = MODEL_DIR):
    """Загрузить HMM модель. Возвращает None если файл не найден."""
    safe_currency = to_underscore(currency)
    path = os.path.join(model_dir, f"hmm_{horizon}_{safe_currency}.pkl")
    if not os.path.exists(path):
        logger.debug(f"[HMM] Модель не найдена: {path}")
        return None
    model = joblib.load(path)
    logger.debug(f"[HMM] Модель загружена: {path}")
    return model
