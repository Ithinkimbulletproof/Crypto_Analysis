"""Сбор входов для circuit breaker (Фаза 4.1) из БД/цен.

Тонкий адаптер: из TradeRecord / MarketData / переданной cascade-фичи собирает
`CircuitBreakerInputs`. Каждый вход degrade-ит в None при нехватке данных → слой
CB пропускается. Порогов/действий тут НЕТ (это circuit_breaker.py).

Единицы: daily_pnl_pct / drawdown_pct — сумма per-trade `pnl_percent` (СТРАТЕГИЙНЫЙ
возврат, НЕ account-equity; для account-equity нужен баланс биржи — live-путь).
cascade_risk — passthrough: `liq_cascade_risk_score` считается внутри
`engineer_features` (не standalone), поэтому его передаёт live-путь; иначе None.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from django.utils import timezone

from crypto_analysis.models import MarketData, TradeRecord
from crypto_analysis.trading.circuit_breaker import CircuitBreakerInputs
from crypto_analysis.trading.strategy_config import ATR_WINDOW
from crypto_analysis.trading.strategy_utils import compute_atr_series
from crypto_analysis.trading.trade_journal import get_rolling_stats

logger = logging.getLogger(__name__)

VOL_RECENT_BARS = 24
VOL_PREVIOUS_BARS = 72


def daily_pnl_pct(currency: str | None = None) -> float | None:
    """Сумма pnl_percent по сделкам, ЗАКРЫТЫМ сегодня (UTC-день). None если нет."""
    start = timezone.now().replace(hour=0, minute=0, second=0, microsecond=0)
    qs = TradeRecord.objects.filter(exit_price__isnull=False, exit_time__gte=start)
    if currency:
        qs = qs.filter(currency=currency)
    pnls = [t.pnl_percent for t in qs if t.pnl_percent is not None]
    if not pnls:
        return None
    return float(np.sum(pnls))


def rolling_drawdown_and_streak(currency: str, last_n: int = 20):
    """(max_drawdown, consecutive_losses) из get_rolling_stats.
    drawdown None при отсутствии сделок; streak — int (0 если нет)."""
    stats = get_rolling_stats(currency=currency, last_n=last_n)
    dd = stats.get("max_drawdown")
    consec = stats.get("consecutive_losses")
    return (
        float(dd) if dd is not None else None,
        int(consec) if consec is not None else None,
    )


def vol_ratio(currency: str) -> float | None:
    """ATR(recent 24h) / ATR(prev 72h) из последних MarketData-баров. None при нехватке."""
    total = VOL_RECENT_BARS + VOL_PREVIOUS_BARS
    rows = list(
        MarketData.objects.filter(cryptocurrency=currency)
        .order_by("-date")
        .values("high_price", "low_price", "close_price")[:total]
    )
    if len(rows) < VOL_RECENT_BARS + ATR_WINDOW:
        return None
    rows.reverse()
    df = pd.DataFrame(rows)
    # ATR — общая SMA-реализация торгового контура (здесь лежала её копия:
    # тот же True Range и то же rolling(min_periods=1).mean()).
    atr = compute_atr_series(
        df["high_price"],
        df["low_price"],
        df["close_price"],
        window=ATR_WINDOW,
    ).to_numpy()
    recent = atr[-VOL_RECENT_BARS:]
    previous = atr[-total:-VOL_RECENT_BARS]
    if len(previous) == 0:
        return None
    mean_recent = float(np.nanmean(recent))
    mean_previous = float(np.nanmean(previous))
    if mean_previous <= 0:
        return None
    return mean_recent / mean_previous


def data_stale_minutes(currency: str) -> float | None:
    """Минуты с последнего MarketData-бара. None если данных нет."""
    latest = (
        MarketData.objects.filter(cryptocurrency=currency)
        .order_by("-date")
        .values_list("date", flat=True)
        .first()
    )
    if latest is None:
        return None
    return float((timezone.now() - latest).total_seconds() / 60.0)


def gather_inputs(currency: str, cascade_risk: float | None = None) -> CircuitBreakerInputs:
    """Собрать все 6 входов для одной пары. cascade_risk — passthrough из
    engineer_features live-пути (иначе None → слой cascade пропущен)."""
    drawdown, consec = rolling_drawdown_and_streak(currency)
    return CircuitBreakerInputs(
        daily_pnl_pct=daily_pnl_pct(currency),
        drawdown_pct=drawdown,
        consecutive_losses=consec,
        vol_ratio=vol_ratio(currency),
        cascade_risk=cascade_risk,
        data_stale_minutes=data_stale_minutes(currency),
    )
