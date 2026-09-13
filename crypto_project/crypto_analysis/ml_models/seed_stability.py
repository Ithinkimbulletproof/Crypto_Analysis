"""Seed-стабильность победителя перебора (методология, 2026-07).

`get_best_params.objective` оценивает каждый Optuna-trial с ЖЁСТКО зашитым
`random_state=42` (hyperparams_tuner ~553). Значит «лучший» config выбран на
одном сиде. Если разброс метрики топ-конфигов ПО СИДАМ больше, чем разрыв
МЕЖДУ конфигами — «лучший trial» это удача перебора (шум), а не реальный edge;
Deflated Sharpe этого не ловит (он про число испытаний, не про seed-дисперсию).

Инструмент: взять top-N param-сетов из студии, каждый переоценить на нескольких
сидах тем же CV (`TimeSeriesSplit` + `train_model_on_fold` + log_loss), сравнить
внутриконфиговый seed-разброс с межконфиговым разрывом.

`summarize_seed_stability` — чистый агрегатор (тестируется без обучения).
`cv_loss_for_config` — реальная оценка (гоняет модель; запускать post-tune).
"""

from __future__ import annotations

import logging

import numpy as np
from sklearn.metrics import log_loss
from sklearn.model_selection import TimeSeriesSplit

logger = logging.getLogger(__name__)

DEFAULT_SEEDS = (42, 1, 7, 13, 123)


def augment_params(model_type: str, params: dict, seed: int) -> dict:
    """params + фиксированные настройки objective + random_state=seed.

    Зеркалит get_best_params.objective (hyperparams_tuner ~553-584), чтобы
    переоценка шла в тех же условиях, что перебор (кроме варьируемого сида).
    """
    p = dict(params)
    p["random_state"] = seed
    base = model_type.split("_")[0]
    if base == "xgb":
        p.update(
            {
                "tree_method": "hist",
                "device": "cuda",
                "objective": "multi:softprob",
                "eval_metric": "mlogloss",
                "num_class": 3,
            }
        )
    elif base == "lgb":
        p.update(
            {
                "device": "gpu",
                "objective": "multiclass",
                "num_class": 3,
                "metric": "multi_logloss",
                "verbosity": -1,
                "is_unbalance": True,
            }
        )
    elif base == "catboost":
        p.update(
            {
                "task_type": "GPU",
                "devices": "0",
                "loss_function": "MultiClass",
                "eval_metric": "MultiClass",
            }
        )
    return p


def cv_loss_for_config(
    model_type: str, params: dict, X, y, *, n_splits: int = 5, seed: int = 42
) -> float:
    """Средний CV log_loss конфига при заданном сиде (как objective)."""
    from crypto_analysis.ml_models.tree_models import train_model_on_fold

    aug = augment_params(model_type, params, seed)
    base = model_type.split("_")[0]
    tscv = TimeSeriesSplit(n_splits=n_splits)
    losses = []
    for train_idx, val_idx in tscv.split(X):
        X_tr, X_va = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_va = y.iloc[train_idx], y.iloc[val_idx]
        model = train_model_on_fold(X_tr, y_tr, model_type=base, params=aug)
        proba = model.predict_proba(X_va)
        losses.append(log_loss(y_va, proba, labels=[0, 1, 2]))
    return float(np.mean(losses)) if losses else float("inf")


def summarize_seed_stability(loss_by_config, labels=None) -> dict:
    """Агрегирует матрицу [config][seed] → loss в вердикт устойчивости.

    robust ⟺ разрыв (best vs runner-up по среднему) ≥ seed-std лучшего конфига,
    т.е. преимущество победителя переживает смену сида.
    """
    n = len(loss_by_config)
    if n == 0:
        return {"verdict": "empty", "configs": [], "note": "нет конфигов"}

    if labels is None:
        labels = [f"cfg{i}" for i in range(n)]

    stats = []
    for i, losses in enumerate(loss_by_config):
        arr = np.asarray([x for x in losses if x is not None and np.isfinite(x)], dtype=float)
        if arr.size == 0:
            mean, std = float("inf"), float("nan")
        else:
            mean = float(arr.mean())
            std = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
        stats.append({"id": labels[i], "mean": mean, "std": std, "losses": [float(x) for x in arr]})

    stats.sort(key=lambda s: s["mean"])
    for rank, s in enumerate(stats):
        s["rank"] = rank

    best = stats[0]
    if n < 2:
        return {
            "verdict": "single",
            "configs": stats,
            "best_id": best["id"],
            "gap": None,
            "best_std": best["std"],
            "note": "один конфиг — сравнивать не с чем; смотри seed-std",
        }

    gap = stats[1]["mean"] - best["mean"]
    best_std = best["std"]
    robust = np.isfinite(best_std) and gap >= best_std
    return {
        "verdict": "robust" if robust else "seed_sensitive",
        "configs": stats,
        "best_id": best["id"],
        "gap": float(gap),
        "best_std": float(best_std),
        "note": (
            "Разрыв до 2-го конфига больше seed-разброса лучшего → выбор устойчив."
            if robust
            else "Seed-разброс лучшего ≥ разрыва до 2-го → ранжирование топа = шум "
            "перебора; не доверять единственному 'лучшему' trial."
        ),
    }


def run_seed_stability(
    model_type: str, param_sets, X, y, *, seeds=DEFAULT_SEEDS, n_splits: int = 5, labels=None
) -> dict:
    """Оркестрация: гоняет каждый config по всем сидам, затем summarize."""
    loss_by_config = []
    for params in param_sets:
        row = []
        for seed in seeds:
            try:
                row.append(
                    cv_loss_for_config(model_type, params, X, y, n_splits=n_splits, seed=seed)
                )
            except Exception as exc:
                logger.warning("seed=%s упал: %s", seed, exc)
                row.append(float("nan"))
        loss_by_config.append(row)
    result = summarize_seed_stability(loss_by_config, labels=labels)
    result["seeds"] = list(seeds)
    return result
