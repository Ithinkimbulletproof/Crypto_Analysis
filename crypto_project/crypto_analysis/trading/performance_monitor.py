"""
Мониторинг производительности моделей и детекция деградации.

Вычисляет degradation_score (0-1) на основе 6 метрик:
  - Скользящий WR (20 сделок):           вес 0.25
  - Серия убытков:                        вес 0.20
  - Drawdown за 7д:                       вес 0.20
  - Смена режима + падение WR:            вес 0.15
  - Profit Factor (20 сделок):            вес 0.10
  - Точность прогнозов vs реальность:     вес 0.10

Пороги алертов (имена констант совпадают с фактическим маппингом):
  < WARNING_AT  (0.3)          — alert_level="ok", система работает
  >= WARNING_AT (0.3)          — alert_level="warning"
  >= CRITICAL_AT (0.5)         — alert_level="critical": переобучение + меньше позиция
  >= STOP_AT (0.7)             — alert_level="stopped": торговля останавливается
"""

import logging

import numpy as np
from django.utils import timezone

from crypto_analysis.models import (
    ModelHealth,
    PerformanceSnapshot,
)
from crypto_analysis.trading.strategy_config import HORIZONS
from crypto_analysis.trading.trade_journal import (
    compute_model_version,
    get_period_stats,
    get_recent_trades,
    get_rolling_stats,
)

logger = logging.getLogger(__name__)

# Веса метрик деградации
WEIGHTS = {
    "win_rate": 0.25,
    "consecutive_losses": 0.20,
    "drawdown": 0.20,
    "regime_change": 0.15,
    "profit_factor": 0.10,
    "confidence_accuracy": 0.10,
}

# Пороги алертов: имя = уровень, который начинается с этого значения.
# (Раньше константы назывались THRESHOLD_OK/WARNING/CRITICAL и использовались
#  со сдвигом на ступень: THRESHOLD_CRITICAL на деле означал полную остановку.)
WARNING_AT = 0.3  # >= — alert_level "warning"
CRITICAL_AT = 0.5  # >= — alert_level "critical" (переобучение, меньше позиция)
STOP_AT = 0.7  # >= — alert_level "stopped" (торговля остановлена)

# Размер скользящего окна для метрик
ROLLING_WINDOW = 20


def _score_win_rate(win_rate: float | None) -> float:
    """WR < 40% = 1.0, > 55% = 0.0, линейно между."""
    if win_rate is None:
        return 0.5  # Неизвестно — средняя оценка
    if win_rate >= 0.55:
        return 0.0
    if win_rate <= 0.40:
        return 1.0
    # Линейная интерполяция между 40% и 55%
    return (0.55 - win_rate) / (0.55 - 0.40)


def _score_consecutive_losses(count: int) -> float:
    """0 подряд = 0.0, 3 = 0.5, >= 5 = 1.0."""
    if count >= 5:
        return 1.0
    if count <= 0:
        return 0.0
    if count <= 3:
        return count / 6.0  # 1=0.17, 2=0.33, 3=0.5
    return 0.5 + (count - 3) / 4.0  # 4=0.75, 5=1.0


def _score_drawdown(drawdown: float | None) -> float:
    """Drawdown < 1% = 0.0, > 3% = 0.5, > 5% = 1.0."""
    if drawdown is None:
        return 0.0
    dd = abs(drawdown)
    if dd <= 1.0:
        return 0.0
    if dd <= 3.0:
        return (dd - 1.0) / 4.0  # 1-3% -> 0-0.5
    if dd <= 5.0:
        return 0.5 + (dd - 3.0) / 4.0  # 3-5% -> 0.5-1.0
    return 1.0


def _score_regime_change(regime_changed: bool, wr_dropped: bool) -> float:
    """Если режим сменился И WR упал — 1.0, только режим — 0.5, ничего — 0.0."""
    if regime_changed and wr_dropped:
        return 1.0
    if regime_changed:
        return 0.5
    return 0.0


def _score_profit_factor(pf: float | None) -> float:
    """PF < 0.8 = 1.0, > 1.5 = 0.0, линейно между."""
    if pf is None:
        return 0.5
    if pf >= 1.5:
        return 0.0
    if pf <= 0.8:
        return 1.0
    return (1.5 - pf) / (1.5 - 0.8)


def _score_confidence_accuracy(trades: list) -> float:
    """
    Средняя ошибка между confidence модели и реальным WR.
    Если модель говорит 70% уверенности, но реальный WR = 40%, ошибка = 30%.
    """
    if not trades or len(trades) < 5:
        return 0.0

    # Группируем сделки по бакетам confidence
    buckets = {}
    for t in trades:
        # Округляем confidence до ближайших 10%
        bucket = round(t.confidence * 10) / 10
        if bucket not in buckets:
            buckets[bucket] = {"total": 0, "wins": 0}
        buckets[bucket]["total"] += 1
        if t.pnl_percent is not None and t.pnl_percent > 0:
            buckets[bucket]["wins"] += 1

    # Средняя ошибка по бакетам
    errors = []
    for confidence, stats in buckets.items():
        if stats["total"] >= 3:  # Минимум 3 сделки в бакете
            actual_wr = stats["wins"] / stats["total"]
            error = abs(confidence - actual_wr)
            errors.append(error)

    if not errors:
        return 0.0

    avg_error = np.mean(errors)
    # Нормализуем: ошибка 0% = 0.0, ошибка >= 30% = 1.0
    return min(1.0, avg_error / 0.30)


def compute_degradation_score(
    currency: str,
    horizon: str,
    regime_changed: bool = False,
) -> dict:
    """
    Вычислить degradation_score только по сделкам текущей версии модели.
    После переобучения старые сделки не учитываются — деградация считается по новым.
    """
    current_version = compute_model_version(currency, horizon)

    stats = get_rolling_stats(currency, last_n=ROLLING_WINDOW, model_version=current_version)
    stats_7d = get_period_stats(currency, days=7, model_version=current_version)
    recent_trades = get_recent_trades(
        currency=currency, last_n=ROLLING_WINDOW, model_version=current_version
    )

    # Нет сделок по текущей модели (только что переобучили или ещё не торговали) — считаем ок
    if not recent_trades or (stats.get("count") or 0) == 0:
        return {
            "degradation_score": 0.0,
            "alert_level": "ok",
            "components": {
                "win_rate": {"score": 0.0, "value": None},
                "consecutive_losses": {"score": 0.0, "value": 0},
                "drawdown": {"score": 0.0, "value": None},
                "regime_change": {"score": 0.0, "value": regime_changed},
                "profit_factor": {"score": 0.0, "value": None},
                "confidence_accuracy": {"score": 0.0, "value": None},
            },
            "retrain_recommended": False,
            "retrain_reason": None,
            "reduce_position": False,
            "stop_trading": False,
        }

    # --- Вычисляем каждую компоненту ---
    wr_score = _score_win_rate(stats["win_rate"])
    loss_score = _score_consecutive_losses(stats["consecutive_losses"])
    dd_score = _score_drawdown(stats_7d.get("max_drawdown"))

    # Проверка падения WR при смене режима
    wr_dropped = False
    if stats["win_rate"] is not None:
        stats_30d = get_period_stats(currency, days=30, model_version=current_version)
        if (
            stats_30d.get("win_rate") is not None
            and stats["win_rate"] < stats_30d["win_rate"] - 0.10
        ):
            wr_dropped = True
    regime_score = _score_regime_change(regime_changed, wr_dropped)

    pf_score = _score_profit_factor(stats["profit_factor"])
    conf_score = _score_confidence_accuracy(recent_trades)

    # --- Взвешенная сумма ---
    degradation_score = (
        wr_score * WEIGHTS["win_rate"]
        + loss_score * WEIGHTS["consecutive_losses"]
        + dd_score * WEIGHTS["drawdown"]
        + regime_score * WEIGHTS["regime_change"]
        + pf_score * WEIGHTS["profit_factor"]
        + conf_score * WEIGHTS["confidence_accuracy"]
    )

    # Клиппируем на всякий случай
    degradation_score = max(0.0, min(1.0, degradation_score))

    # --- Определяем alert level ---
    if degradation_score >= STOP_AT:
        alert_level = "stopped"
    elif degradation_score >= CRITICAL_AT:
        alert_level = "critical"
    elif degradation_score >= WARNING_AT:
        alert_level = "warning"
    else:
        alert_level = "ok"

    # --- Рекомендации ---
    retrain_recommended = degradation_score >= CRITICAL_AT
    reduce_position = degradation_score >= CRITICAL_AT
    stop_trading = degradation_score >= STOP_AT

    retrain_reasons = []
    if wr_score > 0.7:
        retrain_reasons.append(f"Win Rate слишком низкий ({stats['win_rate']:.0%})")
    if loss_score > 0.7:
        retrain_reasons.append(f"Серия убытков: {stats['consecutive_losses']} подряд")
    if dd_score > 0.7:
        retrain_reasons.append(f"Высокий drawdown за 7д: {stats_7d.get('max_drawdown', 0):.1f}%")
    if regime_score > 0.5:
        retrain_reasons.append("Смена рыночного режима")
    if pf_score > 0.7:
        retrain_reasons.append(f"Низкий Profit Factor: {stats['profit_factor']:.2f}")

    retrain_reason = "; ".join(retrain_reasons) if retrain_reasons else None

    return {
        "degradation_score": degradation_score,
        "alert_level": alert_level,
        "components": {
            "win_rate": {"score": wr_score, "value": stats["win_rate"]},
            "consecutive_losses": {"score": loss_score, "value": stats["consecutive_losses"]},
            "drawdown": {"score": dd_score, "value": stats_7d.get("max_drawdown")},
            "regime_change": {"score": regime_score, "value": regime_changed},
            "profit_factor": {"score": pf_score, "value": stats["profit_factor"]},
            "confidence_accuracy": {"score": conf_score, "value": None},
        },
        "retrain_recommended": retrain_recommended,
        "retrain_reason": retrain_reason,
        "reduce_position": reduce_position,
        "stop_trading": stop_trading,
    }


def save_health_snapshot(
    currency: str,
    horizon: str,
    degradation_result: dict,
) -> ModelHealth:
    """Сохранить результат проверки здоровья модели в БД."""
    health = ModelHealth.objects.create(
        currency=currency,
        horizon=horizon,
        degradation_score=degradation_result["degradation_score"],
        alert_level=degradation_result["alert_level"],
        rolling_win_rate=degradation_result["components"]["win_rate"]["value"],
        consecutive_losses=degradation_result["components"]["consecutive_losses"]["value"],
        drawdown_7d=degradation_result["components"]["drawdown"]["value"],
        regime_changed=degradation_result["components"]["regime_change"]["value"],
        profit_factor=degradation_result["components"]["profit_factor"]["value"],
        retrain_recommended=degradation_result["retrain_recommended"],
        retrain_reason=degradation_result["retrain_reason"],
        reduce_position=degradation_result["reduce_position"],
        stop_trading=degradation_result["stop_trading"],
    )

    if degradation_result["alert_level"] != "ok":
        logger.warning(
            f"[HEALTH] {currency}/{horizon}: degradation={degradation_result['degradation_score']:.2f} "
            f"level={degradation_result['alert_level']} | {degradation_result.get('retrain_reason', '')}"
        )
    else:
        logger.info(
            f"[HEALTH] {currency}/{horizon}: degradation={degradation_result['degradation_score']:.2f} OK"
        )

    return health


def save_performance_snapshot(currency: str, regime: str | None = None) -> PerformanceSnapshot:
    """Сохранить полный снимок метрик производительности."""

    stats_24h = get_period_stats(currency, days=1)
    stats_7d = get_period_stats(currency, days=7)
    stats_30d = get_period_stats(currency, days=30)
    rolling = get_rolling_stats(currency, last_n=ROLLING_WINDOW)

    # Degradation score по всем активным горизонтам (HORIZONS зависит от
    # MULTI_HORIZON_ENABLED: по умолчанию это один 24h).
    deg_scores = []
    for horizon in HORIZONS:
        result = compute_degradation_score(currency, horizon)
        deg_scores.append(result["degradation_score"])
    avg_deg = np.mean(deg_scores) if deg_scores else 0

    snapshot = PerformanceSnapshot.objects.create(
        currency=currency,
        timestamp=timezone.now(),
        win_rate_24h=stats_24h.get("win_rate"),
        win_rate_7d=stats_7d.get("win_rate"),
        win_rate_30d=stats_30d.get("win_rate"),
        total_pnl_24h=stats_24h.get("total_pnl"),
        total_pnl_7d=stats_7d.get("total_pnl"),
        total_pnl_30d=stats_30d.get("total_pnl"),
        max_drawdown_7d=stats_7d.get("max_drawdown"),
        sharpe_7d=stats_7d.get("sharpe"),
        profit_factor_7d=rolling.get("profit_factor"),
        sl_hit_rate=rolling.get("sl_hit_rate"),
        tp_hit_rate=rolling.get("tp_hit_rate"),
        timeout_rate=rolling.get("timeout_rate"),
        trades_count_24h=stats_24h.get("count", 0),
        trades_count_7d=stats_7d.get("count", 0),
        current_regime=regime,
        degradation_score=avg_deg,
    )

    wr = stats_7d.get("win_rate")
    wr = 0.0 if wr is None else wr
    pnl = stats_7d.get("total_pnl")
    pnl = 0.0 if pnl is None else pnl
    dd = stats_7d.get("max_drawdown")
    dd = 0.0 if dd is None else dd
    logger.info(
        f"[PERF] Снимок {currency}: WR_7d={wr:.0%} PnL_7d={pnl:+.2f}% DD_7d={dd:.1f}% deg={avg_deg:.2f}"
    )

    return snapshot


def check_all_models(
    currencies: list[str],
    regime_changes: dict | None = None,
) -> list[dict]:
    """
    Проверить здоровье всех моделей. Вызывается периодически.

    Args:
        currencies: Список валют для проверки
        regime_changes: dict {currency: bool} — сменился ли режим

    Returns:
        Список результатов с алертами
    """
    if regime_changes is None:
        regime_changes = {}

    alerts = []

    for currency in currencies:
        for horizon in HORIZONS:
            regime_changed = regime_changes.get(currency, False)
            result = compute_degradation_score(currency, horizon, regime_changed)
            save_health_snapshot(currency, horizon, result)

            if result["alert_level"] != "ok":
                alerts.append(
                    {
                        "currency": currency,
                        "horizon": horizon,
                        **result,
                    }
                )

        # Сохраняем общий snapshot
        save_performance_snapshot(currency)

    return alerts
