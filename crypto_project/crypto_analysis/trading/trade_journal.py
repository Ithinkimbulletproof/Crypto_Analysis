"""
Журнал сделок — запись, чтение и анализ торговой истории.

Работает с моделью TradeRecord из Django ORM.
Обеспечивает единый интерфейс для записи сделок (как paper, так и реальных),
получения скользящих метрик и расчёта статистики для других модулей.
"""

import logging
import hashlib
import os
import json
from datetime import timedelta

import numpy as np
from django.utils import timezone
from django.db.models import Avg, Sum, Count, Q, F

from crypto_analysis.models import TradeRecord

logger = logging.getLogger(__name__)

MODEL_DIR = "models"


def _compute_model_version(currency: str, horizon: str) -> str:
    """Вычислить хэш текущей модели (по meta.json) для отслеживания версий."""
    meta_files = [
        os.path.join(MODEL_DIR, f"xgb_{horizon}_{currency}_meta.json"),
        os.path.join(MODEL_DIR, f"lgb_{horizon}_{currency}_meta.json"),
        os.path.join(MODEL_DIR, f"catboost_{horizon}_{currency}_meta.json"),
        os.path.join(MODEL_DIR, f"stacking_{horizon}_{currency}_meta.json"),
    ]
    hasher = hashlib.md5()
    for path in sorted(meta_files):
        if os.path.exists(path):
            with open(path, "r") as f:
                hasher.update(f.read().encode())
    return hasher.hexdigest()[:16]


def open_trade(
    currency: str,
    horizon: str,
    direction: str,
    signal_strength: str,
    confidence: float,
    agreement_ratio: float,
    adx_value: float | None,
    num_agreeing_models: int,
    entry_price: float,
    entry_time,
    sl_price: float,
    tp_price: float,
    sl_percent: float,
    tp_percent: float,
    market_regime: str | None = None,
    atr_at_entry: float | None = None,
    volatility_at_entry: float | None = None,
    is_paper: bool = True,
) -> TradeRecord:
    """Открыть новую сделку и записать в журнал."""

    model_version = _compute_model_version(currency, horizon)

    trade = TradeRecord.objects.create(
        currency=currency,
        horizon=horizon,
        direction=direction,
        is_paper=is_paper,
        signal_strength=signal_strength,
        confidence=confidence,
        agreement_ratio=agreement_ratio,
        adx_value=adx_value,
        num_agreeing_models=num_agreeing_models,
        entry_price=entry_price,
        entry_time=entry_time,
        sl_price=sl_price,
        tp_price=tp_price,
        sl_percent=sl_percent,
        tp_percent=tp_percent,
        market_regime=market_regime,
        atr_at_entry=atr_at_entry,
        volatility_at_entry=volatility_at_entry,
        model_version=model_version,
    )

    logger.info(
        f"[JOURNAL] Открыта сделка #{trade.id}: {currency} {direction} {horizon} "
        f"@ {entry_price:.2f} | SL={sl_percent*100:.1f}% TP={tp_percent*100:.1f}% "
        f"| сила={signal_strength} conf={confidence:.2f}"
    )
    return trade


def close_trade(
    trade: TradeRecord,
    exit_price: float,
    exit_time,
    exit_reason: str,
    bars_held: int,
    fees_paid: float = 0.0,
    funding_paid: float = 0.0,
) -> TradeRecord:
    """Закрыть открытую сделку и рассчитать PnL."""

    if trade.direction == "LONG":
        pnl_pct = (exit_price - trade.entry_price) / trade.entry_price * 100
    else:
        pnl_pct = (trade.entry_price - exit_price) / trade.entry_price * 100

    # Вычитаем расходы (комиссии + funding)
    pnl_pct -= (fees_paid + funding_paid) * 100

    trade.exit_price = exit_price
    trade.exit_time = exit_time
    trade.exit_reason = exit_reason
    trade.bars_held = bars_held
    trade.pnl_percent = pnl_pct
    trade.pnl_absolute = pnl_pct / 100 * trade.entry_price
    trade.fees_paid = fees_paid
    trade.funding_paid = funding_paid
    trade.save()

    emoji = "+" if pnl_pct > 0 else ""
    logger.info(
        f"[JOURNAL] Закрыта сделка #{trade.id}: {trade.currency} {trade.direction} "
        f"| {emoji}{pnl_pct:.2f}% | причина={exit_reason} | бар={bars_held}"
    )
    return trade


def get_open_trades(currency: str | None = None) -> list:
    """Получить все открытые сделки (без exit_price)."""
    qs = TradeRecord.objects.filter(exit_price__isnull=True)
    if currency:
        qs = qs.filter(currency=currency)
    return list(qs)


def get_recent_trades(
    currency: str | None = None,
    horizon: str | None = None,
    last_n: int | None = None,
    days: int | None = None,
    model_version: str | None = None,
) -> list:
    """Получить недавние закрытые сделки. model_version — только сделки этой версии модели."""
    qs = TradeRecord.objects.filter(exit_price__isnull=False)
    if currency:
        qs = qs.filter(currency=currency)
    if horizon:
        qs = qs.filter(horizon=horizon)
    if model_version:
        qs = qs.filter(model_version=model_version)
    if days:
        since = timezone.now() - timedelta(days=days)
        qs = qs.filter(exit_time__gte=since)
    qs = qs.order_by("-exit_time")
    if last_n:
        qs = qs[:last_n]
    return list(qs)


def get_rolling_stats(currency: str, last_n: int = 20, model_version: str | None = None) -> dict:
    """
    Скользящая статистика по последним N закрытым сделкам.
    model_version: если задан — только сделки этой версии модели (для деградации после переобучения).
    """
    trades = get_recent_trades(currency=currency, last_n=last_n, model_version=model_version)
    if not trades:
        return {
            "count": 0,
            "win_rate": None,
            "avg_pnl": None,
            "total_pnl": None,
            "avg_win": None,
            "avg_loss": None,
            "profit_factor": None,
            "consecutive_losses": 0,
            "max_drawdown": None,
            "sl_hit_rate": None,
            "tp_hit_rate": None,
            "timeout_rate": None,
        }

    pnls = [t.pnl_percent for t in trades]
    winners = [p for p in pnls if p > 0]
    losers = [p for p in pnls if p <= 0]

    win_rate = len(winners) / len(pnls) if pnls else 0
    avg_pnl = np.mean(pnls) if pnls else 0
    total_pnl = np.sum(pnls)
    avg_win = np.mean(winners) if winners else 0
    avg_loss = np.mean(losers) if losers else 0

    # Profit Factor = сумма прибылей / сумма убытков (по модулю)
    gross_profit = sum(winners) if winners else 0
    gross_loss = abs(sum(losers)) if losers else 0
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf") if gross_profit > 0 else 0

    # Серия убытков подряд (считаем от последней сделки)
    consecutive_losses = 0
    for p in pnls:  # trades уже отсортированы от новых к старым
        if p <= 0:
            consecutive_losses += 1
        else:
            break

    # Max Drawdown по equity curve этих сделок (от старых к новым)
    equity = [0.0]
    for p in reversed(pnls):
        equity.append(equity[-1] + p)
    equity = np.array(equity)
    peak = np.maximum.accumulate(equity)
    drawdown = peak - equity
    max_drawdown = float(np.max(drawdown)) if len(drawdown) > 0 else 0

    # Статистика по причинам закрытия
    reasons = [t.exit_reason for t in trades if t.exit_reason]
    total_with_reason = len(reasons)
    sl_hits = reasons.count("SL")
    tp_hits = reasons.count("TP")
    timeouts = reasons.count("TIMEOUT")

    return {
        "count": len(pnls),
        "win_rate": win_rate,
        "avg_pnl": float(avg_pnl),
        "total_pnl": float(total_pnl),
        "avg_win": float(avg_win),
        "avg_loss": float(avg_loss),
        "profit_factor": float(profit_factor),
        "consecutive_losses": consecutive_losses,
        "max_drawdown": float(max_drawdown),
        "sl_hit_rate": sl_hits / total_with_reason if total_with_reason > 0 else None,
        "tp_hit_rate": tp_hits / total_with_reason if total_with_reason > 0 else None,
        "timeout_rate": timeouts / total_with_reason if total_with_reason > 0 else None,
    }


def get_period_stats(currency: str, days: int, model_version: str | None = None) -> dict:
    """Статистика за период. model_version: только сделки этой версии модели."""
    trades = get_recent_trades(currency=currency, days=days, model_version=model_version)
    if not trades:
        return {"count": 0, "win_rate": None, "total_pnl": None, "max_drawdown": None}

    pnls = [t.pnl_percent for t in trades]
    winners = [p for p in pnls if p > 0]
    win_rate = len(winners) / len(pnls) if pnls else 0

    equity = [0.0]
    for p in reversed(pnls):
        equity.append(equity[-1] + p)
    equity = np.array(equity)
    peak = np.maximum.accumulate(equity)
    drawdown = peak - equity
    max_drawdown = float(np.max(drawdown)) if len(drawdown) > 0 else 0

    # Sharpe (упрощённый, без risk-free rate)
    pnl_array = np.array(pnls)
    sharpe = float(pnl_array.mean() / pnl_array.std()) if len(pnl_array) > 1 and pnl_array.std() > 0 else 0

    return {
        "count": len(pnls),
        "win_rate": win_rate,
        "total_pnl": float(np.sum(pnls)),
        "avg_pnl": float(np.mean(pnls)),
        "max_drawdown": max_drawdown,
        "sharpe": sharpe,
    }


def get_trades_for_sltp_optimization(
    currency: str,
    horizon: str | None = None,
    signal_strength: str | None = None,
    last_n: int = 50,
) -> list:
    """
    Получить сделки с полным контекстом для оптимизации SL/TP.
    Возвращает сделки с atr_at_entry для расчёта ATR-множителей.
    """
    qs = TradeRecord.objects.filter(
        currency=currency,
        exit_price__isnull=False,
        atr_at_entry__isnull=False,
    )
    if horizon:
        qs = qs.filter(horizon=horizon)
    if signal_strength:
        qs = qs.filter(signal_strength=signal_strength)
    return list(qs.order_by("-exit_time")[:last_n])
