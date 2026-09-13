"""OOS-доходности сигнала для экономического ValidationGate (3c).

Считает реализованный PnL сделок, которые ПРЕДСКАЗАЛА модель на OOF-барах, той
же path-aware симуляцией SL/TP/trailing, что и таргет обучения. Даёт денежные
метрики (Sharpe / Profit Factor / PSR) поверх F1 — F1 ≠ PnL.

Сама барьерная симуляция живёт в :mod:`crypto_analysis.ml_models.barrier_sim` и
используется здесь и в ``train_models`` ОДНОЙ И ТОЙ ЖЕ функцией: раньше это были
две копии с ручной синхронизацией, из-за чего экономический гейт мог считать PnL
по чуть другим правилам, чем те, по которым размечался таргет. Имена
``SimParams``/``simulate_trade``/``compute_atr`` здесь переэкспортированы для
обратной совместимости с существующими импортами.
"""

from __future__ import annotations

from crypto_analysis.ml_models.barrier_sim import (
    SimParams,
    build_sim_params,
    compute_atr,
    simulate_signal_returns,
    simulate_trade,
)

__all__ = [
    "SimParams",
    "build_sim_params",
    "compute_atr",
    "oof_economic_metrics",
    "simulate_signal_returns",
    "simulate_trade",
]


def oof_economic_metrics(
    pred_classes, close, high, low, horizon: str, entry_positions=None, *, open_prices
) -> dict:
    """OOF-предсказания → {sharpe, profit_factor, deflated_sharpe(=PSR), n_trades}.

    deflated_sharpe здесь = PSR (P(SR>0)) — в авто-ретрейне нет Optuna-sweep, так
    что multiple-testing дефляции нет (полный DSR с trial-Sharpes — в bulk-tune).

    ``open_prices`` обязателен: без цен открытия стоп в симуляции исполнялся бы
    ровно по своей цене, то есть экономический гейт мерил бы завышенный PnL.
    """
    from crypto_analysis.ml_models.deflated_sharpe import (
        economic_summary,
        probabilistic_sharpe_ratio,
    )

    atr = compute_atr(high, low, close)
    p = build_sim_params(horizon)
    returns = simulate_signal_returns(
        pred_classes,
        close,
        high,
        low,
        atr,
        p,
        entry_positions=entry_positions,
        open_prices=open_prices,
    )
    summary = economic_summary(returns)
    psr = (
        probabilistic_sharpe_ratio(
            summary["sharpe"],
            summary["n_obs"],
            sr_benchmark=0.0,
            skew=summary["skew"],
            kurtosis=summary["kurtosis"],
        )
        if summary["n_obs"] >= 2
        else float("nan")
    )
    return {
        "sharpe": summary["sharpe"],
        "profit_factor": summary["profit_factor"],
        "deflated_sharpe": psr,
        "n_trades": summary["n_obs"],
    }
