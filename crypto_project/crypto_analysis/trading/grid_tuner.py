"""Grid parameter tuning harness (Фаза G0.3) — model-independent.

Перебирает `GridParams` через Optuna на исторических барах, оценивая OOS-Sharpe
по purged walk-forward фолдам, и считает анти-оверфит-метрики:
  * **Deflated Sharpe** (`deflated_sharpe.py`) — поправка лучшего Sharpe на число
    Optuna-trials + их разброс (селекционное смещение).
  * **PBO / CSCV** (Bailey & López de Prado) — вероятность, что лучший по
    in-sample конфиг проигрывает медиане out-of-sample.

ВАЖНО: ML-фильтр выключен (`signal_pairs=None`) ⇒ тюнер НЕ зависит от обученного
сигнального ансамбля. HMM-state можно подать (faithful по режиму) или оставить
нейтральным (hmm_state=0 — грид всегда «в боковике», тюним чистую механику).

Рекомендация владельца (D3): это ОТДЕЛЬНЫЙ от общего перебора Optuna-стади.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, replace
from itertools import combinations

import numpy as np
import pandas as pd

from crypto_analysis.ml_models.deflated_sharpe import (
    deflated_sharpe_ratio,
    sharpe_from_returns,
)
from crypto_analysis.ml_models.walk_forward import PurgedWalkForwardSplit
from crypto_analysis.trading.grid_backtest import simulate_grid_on_history
from crypto_analysis.trading.grid_trading import DEFAULT_GRID_PARAMS, GridParams
from crypto_analysis.trading.strategy_config import ADX_WINDOW
from crypto_analysis.trading.strategy_utils import compute_adx_series

logger = logging.getLogger(__name__)


# ════════════════════════════════════════════════════════════════
# Метрики
# ════════════════════════════════════════════════════════════════
def fold_oos_sharpe(bar_returns: np.ndarray, folds: list) -> float:
    """Средний per-bar Sharpe по OOS-сегментам walk-forward фолдов.

    -inf если ни один фолд не дал валидного Sharpe (нет сделок).
    """
    sharpes = []
    for _, test_idx in folds:
        seg = bar_returns[test_idx]
        sr, _n, _s, _k = sharpe_from_returns(seg)
        if np.isfinite(sr):
            sharpes.append(sr)
    if not sharpes:
        return float("-inf")
    return float(np.mean(sharpes))


def sharpe_per_block(bar_returns: np.ndarray, n_blocks: int) -> np.ndarray:
    """Вектор per-bar Sharpe по n_blocks хронологическим блокам (для PBO)."""
    n = len(bar_returns)
    if n_blocks < 1 or n == 0:
        return np.zeros(max(n_blocks, 0))
    block = n // n_blocks
    out = []
    for i in range(n_blocks):
        start = i * block
        end = start + block if i < n_blocks - 1 else n
        sr, _n, _s, _k = sharpe_from_returns(bar_returns[start:end])
        out.append(sr if np.isfinite(sr) else 0.0)
    return np.asarray(out, dtype=float)


def compute_pbo(perf_matrix: np.ndarray, max_combos: int = 200) -> float:
    """Probability of Backtest Overfitting (CSCV, Bailey & López de Prado).

    perf_matrix: (n_configs, n_blocks) — Sharpe каждого конфига по блокам.
    Для каждого комбинаторного разбиения блоков на IS/OOS берём лучший по IS
    конфиг и смотрим его ранг по OOS. PBO = доля разбиений, где лучший-IS конфиг
    оказался не выше медианы OOS (logit ранга ≤ 0). Высокий PBO (>0.5) = оверфит.
    """
    perf = np.asarray(perf_matrix, dtype=float)
    if perf.ndim != 2:
        return float("nan")
    n_cfg, n_blocks = perf.shape
    if n_cfg < 2 or n_blocks < 2:
        return float("nan")
    if n_blocks % 2 != 0:
        perf = perf[:, : n_blocks - 1]
        n_blocks -= 1
    half = n_blocks // 2
    block_ids = list(range(n_blocks))
    combos = list(combinations(block_ids, half))
    if len(combos) > max_combos:
        rng = np.random.RandomState(42)
        sel = rng.choice(len(combos), size=max_combos, replace=False)
        combos = [combos[i] for i in sel]

    below = 0
    total = 0
    for is_blocks in combos:
        oos_blocks = [b for b in block_ids if b not in is_blocks]
        is_perf = perf[:, is_blocks].mean(axis=1)
        oos_perf = perf[:, oos_blocks].mean(axis=1)
        best = int(np.argmax(is_perf))
        # перцентильный ранг лучшего-IS конфига среди OOS ∈ (0, 1]
        rank = float(np.sum(oos_perf <= oos_perf[best])) / n_cfg
        w = min(max(rank, 1e-6), 1.0 - 1e-6)
        logit = np.log(w / (1.0 - w))
        if logit <= 0:
            below += 1
        total += 1
    return below / total if total else float("nan")


# ════════════════════════════════════════════════════════════════
# Search space
# ════════════════════════════════════════════════════════════════
def sample_grid_params(trial) -> GridParams:
    """Сэмплировать GridParams из Optuna-trial. Остальные поля = дефолты."""
    return replace(
        DEFAULT_GRID_PARAMS,
        min_range_pct=trial.suggest_float("min_range_pct", 0.02, 0.06),
        max_adx=trial.suggest_float("max_adx", 20.0, 40.0),
        min_step_atr_mult=trial.suggest_float("min_step_atr_mult", 0.5, 2.0),
        num_levels=trial.suggest_int("num_levels", 5, 15),
        stale_hours=trial.suggest_int("stale_hours", 12, 72),
        recenter_bb_mult=trial.suggest_float("recenter_bb_mult", 1.5, 3.0),
        min_net_edge=trial.suggest_float("min_net_edge", 0.0003, 0.002),
    )


# ════════════════════════════════════════════════════════════════
# Входные ряды (HMM-state, ADX) — helpers
# ════════════════════════════════════════════════════════════════
def build_hmm_state_series(
    history: pd.DataFrame, currency: str, horizon: str = "24h", model_dir: str = "models"
) -> pd.DataFrame:
    """signals_df с колонкой hmm_state. Если HMM-артефакта нет → state=0
    (грид «в боковике», тюним чистую механику; faithful только с обученным HMM)."""
    try:
        from crypto_analysis.ml_models.hmm_regime import (
            N_STATES,
            load_hmm,
            predict_regime_features_bulk,
        )
    except Exception as e:  # pragma: no cover
        logger.warning("[GRID-TUNE] импорт HMM не удался: %s → state=0", e)
        return pd.DataFrame({"hmm_state": np.zeros(len(history), dtype=int)})

    model = load_hmm(currency, horizon, model_dir=model_dir)
    if model is None:
        logger.warning(
            "[GRID-TUNE] HMM не найден для %s (%s) — hmm_state=0; "
            "результат faithful по режиму только с обученным HMM",
            currency,
            horizon,
        )
        return pd.DataFrame({"hmm_state": np.zeros(len(history), dtype=int)})
    feats = predict_regime_features_bulk(model, history)
    states = np.argmax(feats[:, :N_STATES], axis=1).astype(int)
    return pd.DataFrame({"hmm_state": states})


def build_adx_series(history: pd.DataFrame, window: int = ADX_WINDOW) -> pd.Series:
    """ADX по всей истории (для фильтра грида). NaN-ряд при сбое ta.

    Тонкая обёртка над strategy_utils.compute_adx_series — единственной
    реализацией ADX в пакете: тюнер обязан видеть тот же ряд, что live-грид.
    Окно по умолчанию — ADX_WINDOW из strategy_config (то же, что передаёт
    grid_trading): литерал 14 в двух местах разъехался бы при первой правке.
    """
    return compute_adx_series(history, window=window)


# ════════════════════════════════════════════════════════════════
# Главная функция тюнинга
# ════════════════════════════════════════════════════════════════
def tune_grid(
    history: pd.DataFrame,
    signals_df: pd.DataFrame,
    adx_series: pd.Series,
    currency: str,
    *,
    n_trials: int = 40,
    n_folds: int = 4,
    purge_bars: int = 24,
    min_train_size: int = 2000,
    embargo_pct: float = 0.02,
    n_blocks: int = 8,
    min_trades: int = 5,
    slippage_frac: float = 0.0,
    seed: int = 42,
    study_name: str | None = None,
    storage: str | None = None,
) -> dict:
    """Подобрать GridParams по OOS-Sharpe (purged WF) с DSR + PBO гейтом.

    ML-фильтр ВЫКЛЮЧЕН (signal_pairs=None) — независимость от обученного ансамбля.
    `storage` (sqlite URL) включает резюмируемость Optuna (важно для non-24/7 ПК).

    Returns dict: best_params, best_oos_sharpe, deflated_sharpe, pbo, n_trials, ...
    """
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    n = len(history)
    splitter = PurgedWalkForwardSplit(
        n_folds=n_folds,
        purge_bars=purge_bars,
        embargo_pct=embargo_pct,
        min_train_size=min_train_size,
    )
    folds = splitter.split(n)  # ValueError при недостатке данных — наверх

    trial_sharpes: list[float] = []  # OOS-цель каждого trial (для DSR)
    block_matrix: list[np.ndarray] = []  # вектор блок-Sharpe каждого trial (для PBO)

    def objective(trial) -> float:
        params = sample_grid_params(trial)
        res = simulate_grid_on_history(
            history,
            signals_df,
            adx_series,
            currency,
            signal_pairs=None,
            collect_trades=False,
            params=params,
            slippage_frac=slippage_frac,
        )
        bar_returns = np.asarray(res.bar_returns, dtype=float)
        if res.trade_count < min_trades:
            trial_sharpes.append(float("nan"))
            block_matrix.append(np.zeros(n_blocks))
            return -10.0
        oos = fold_oos_sharpe(bar_returns, folds)
        trial_sharpes.append(oos if np.isfinite(oos) else float("nan"))
        block_matrix.append(sharpe_per_block(bar_returns, n_blocks))
        return oos if np.isfinite(oos) else -10.0

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(
        direction="maximize",
        sampler=sampler,
        study_name=study_name,
        storage=storage,
        load_if_exists=bool(storage),
    )
    study.optimize(objective, n_trials=n_trials)

    best_params = replace(DEFAULT_GRID_PARAMS, **study.best_params)

    # OOS-доходности лучшего конфига для DSR (concat по тест-фолдам).
    best_res = simulate_grid_on_history(
        history,
        signals_df,
        adx_series,
        currency,
        signal_pairs=None,
        collect_trades=False,
        params=best_params,
        slippage_frac=slippage_frac,
    )
    best_bar = np.asarray(best_res.bar_returns, dtype=float)
    if folds and len(best_bar):
        best_oos = np.concatenate([best_bar[t] for _, t in folds])
    else:
        best_oos = best_bar
    sr, n_obs, skew, kurt = sharpe_from_returns(best_oos)

    valid_trials = [s for s in trial_sharpes if s is not None and np.isfinite(s)]
    dsr = (
        deflated_sharpe_ratio(sr, valid_trials, n_obs, skew=skew, kurtosis=kurt)
        if np.isfinite(sr) and len(valid_trials) >= 2
        else float("nan")
    )
    pbo = compute_pbo(np.asarray(block_matrix)) if len(block_matrix) >= 2 else float("nan")

    logger.info(
        "[GRID-TUNE] %s: best OOS Sharpe=%.4f, DSR=%s, PBO=%s, trials=%d, trades(best)=%d",
        currency,
        study.best_value,
        f"{dsr:.3f}" if np.isfinite(dsr) else "n/a",
        f"{pbo:.3f}" if np.isfinite(pbo) else "n/a",
        len(study.trials),
        best_res.trade_count,
    )

    return {
        "currency": currency,
        "n_trials": len(study.trials),
        "best_params": asdict(best_params),
        "best_oos_sharpe": float(study.best_value),
        "best_oos_sharpe_recheck": float(sr) if np.isfinite(sr) else None,
        "deflated_sharpe": float(dsr) if np.isfinite(dsr) else None,
        "pbo": float(pbo) if np.isfinite(pbo) else None,
        "n_obs_oos": int(n_obs),
        "best_trade_count": int(best_res.trade_count),
        "trial_sharpes": [float(s) for s in valid_trials],
    }
