"""
Execution cost toolkit (Фаза 1.5).

Три ортогональные обязанности:

1. **Funding cost** — интегрирование funding-ставок по 8-часовым окнам,
   которые позиция была открыта. Для USDT-perps это реальная cost для
   long-side при положительном funding и rebate для short-side
   (симметрично).

2. **Partial-fill simulator** — оценка эффективной цены исполнения,
   когда ордер больше глубины top-level. Используем square-root model
   (Barra-style) без требования к реальному orderbook history: лишь
   "ядерная" глубина top-N и assumed impact-coefficient.

3. **`compute_realistic_pnl`** — единая формула, которая собирает всё
   вместе: gross P&L − slippage − fees − funding − borrow. Она
   детерминирована и тестируема (никакого IO).

Дизайн принципиально делит математику и IO:
* чистые pure-функции остаются здесь;
* источники данных (OrderbookSnapshot, FundingRateData, TradeJournal)
  остаются в collectors/models.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Iterable, Optional, Sequence


# ──────────────────────────────────────────────────────────────────
# Funding cost
# ──────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class FundingEvent:
    """Одна выплата funding. `rate` — доля (0.0001 = 0.01%)."""
    timestamp: datetime
    rate: float


@dataclass(frozen=True)
class FundingCostResult:
    total_usd: float                 # итоговая funding cost (для P&L: со знаком)
    total_rate: float                # суммарная ставка (для логов)
    events_applied: int              # сколько 8h-выплат прошло через позицию
    side: str                        # LONG / SHORT
    size_usd: float


def compute_funding_cost(
    *,
    side: str,
    size_usd: float,
    open_time: datetime,
    close_time: datetime,
    funding_events: Sequence[FundingEvent],
) -> FundingCostResult:
    """
    Считаем funding cost для перпа за период [open_time, close_time).

    Каждое событие `FundingEvent.timestamp`, попавшее в открытое
    окно позиции, добавляет `rate * size_usd` к funding cost:
    * LONG платит +rate если rate > 0, получает −|rate| если rate < 0.
    * SHORT — симметрично.

    Возвращаем cost **со знаком** относительно стороны:
    положительный total_usd = deduct from P&L, отрицательный = bonus.

    Allow tz-naive timestamps: считаем UTC (нужно для тестов).
    """
    if size_usd <= 0:
        return FundingCostResult(0.0, 0.0, 0, side, size_usd)
    if not funding_events:
        return FundingCostResult(0.0, 0.0, 0, side, size_usd)
    if close_time <= open_time:
        return FundingCostResult(0.0, 0.0, 0, side, size_usd)

    def _to_utc(t: datetime) -> datetime:
        return t if t.tzinfo is not None else t.replace(tzinfo=timezone.utc)

    open_utc = _to_utc(open_time)
    close_utc = _to_utc(close_time)

    total_rate = 0.0
    applied = 0
    for ev in funding_events:
        ts = _to_utc(ev.timestamp)
        if open_utc <= ts < close_utc:
            total_rate += ev.rate
            applied += 1

    side_upper = side.upper()
    if side_upper == "LONG":
        signed_rate = total_rate
    elif side_upper == "SHORT":
        signed_rate = -total_rate
    else:
        raise ValueError(f"side must be LONG or SHORT, got {side!r}")

    total_usd = signed_rate * size_usd
    return FundingCostResult(
        total_usd=float(total_usd),
        total_rate=float(signed_rate),
        events_applied=applied,
        side=side_upper,
        size_usd=float(size_usd),
    )


def synthesize_funding_events(
    *,
    start: datetime,
    end: datetime,
    rate_series: Iterable[float],
    interval_hours: int = 8,
) -> list[FundingEvent]:
    """
    Вспомогательный хелпер для бэктеста: собрать `FundingEvent`s из
    исторической серии `rate_series` (одна ставка на 8h-интервал
    начиная с `start`, UTC). Нужен, когда есть `funding_rate` колонка
    в unified_data, но нет отдельной таблицы `FundingRateData` в срез.
    """
    if interval_hours <= 0:
        raise ValueError("interval_hours must be positive")
    step = timedelta(hours=interval_hours)
    if start.tzinfo is None:
        start = start.replace(tzinfo=timezone.utc)

    out: list[FundingEvent] = []
    t = start
    for r in rate_series:
        if t >= end:
            break
        out.append(FundingEvent(timestamp=t, rate=float(r)))
        t = t + step
    return out


# ──────────────────────────────────────────────────────────────────
# Partial-fill simulator
# ──────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class PartialFillResult:
    avg_fill_price: float       # эффективная VWAP после walk'а по книге
    slippage_bps_extra: float   # **дополнительный** slippage сверх top-of-book
    fully_filled: bool          # хватило ли глубины первых N уровней
    levels_consumed: float      # "уровней" книги съедено (может быть дробным)


def simulate_partial_fills(
    *,
    order_usd: float,
    ref_price: float,
    top_level_depth_usd: float,
    levels_depth_usd: Optional[Sequence[float]] = None,
    level_spacing_bps: float = 1.0,
    side: str = "LONG",
) -> PartialFillResult:
    """
    Упрощённая симуляция walk'а маркет-ордера по книге.

    Дизайн (заведомо консервативный в отсутствие historical orderbook):

    * Если `levels_depth_usd` задан — честный walk: заполняем ордер
      слой за слоем, цена каждого слоя = ref_price * (1 ± i*spacing_bps/10000).
      Возвращаем VWAP.
    * Если задан только `top_level_depth_usd` — предполагаем, что глубина
      убывает геометрически: level_i = top * 0.7**i.

    ``side``: LONG → buy, цена растёт со слоем; SHORT → sell, цена падает.
    """
    if order_usd <= 0 or ref_price <= 0 or top_level_depth_usd <= 0:
        return PartialFillResult(
            avg_fill_price=ref_price if ref_price > 0 else 0.0,
            slippage_bps_extra=0.0,
            fully_filled=False,
            levels_consumed=0.0,
        )

    side_sign = 1 if side.upper() == "LONG" else -1

    if levels_depth_usd is None:
        levels_depth_usd = [top_level_depth_usd * (0.7 ** i) for i in range(10)]

    remaining = float(order_usd)
    cost_usd = 0.0
    total_notional = 0.0
    levels_consumed = 0.0

    for i, depth in enumerate(levels_depth_usd):
        if remaining <= 0:
            break
        depth = max(float(depth), 0.0)
        if depth == 0.0:
            continue

        level_price = ref_price * (1 + side_sign * i * level_spacing_bps / 10_000.0)
        take = min(depth, remaining)
        cost_usd += take * level_price / ref_price  # размерность: в "единицах ref_price"
        total_notional += take
        levels_consumed += take / depth
        remaining -= take

    fully_filled = remaining <= 1e-9 * order_usd
    if total_notional <= 0:
        return PartialFillResult(
            avg_fill_price=ref_price,
            slippage_bps_extra=0.0,
            fully_filled=False,
            levels_consumed=0.0,
        )

    avg_fill_price = (cost_usd / total_notional) * ref_price
    slippage_fraction = side_sign * (avg_fill_price - ref_price) / ref_price
    slippage_bps_extra = max(0.0, slippage_fraction * 10_000.0)

    return PartialFillResult(
        avg_fill_price=float(avg_fill_price),
        slippage_bps_extra=float(slippage_bps_extra),
        fully_filled=bool(fully_filled),
        levels_consumed=float(levels_consumed),
    )


# ──────────────────────────────────────────────────────────────────
# Realistic P&L
# ──────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class RealisticPnL:
    gross_usd: float              # без учёта ничего
    net_usd: float                # финальный net P&L
    fee_usd: float                # entry + exit commissions (maker/taker)
    slippage_usd: float           # entry + exit slippage в долларах
    funding_usd: float            # интегрированная funding cost
    borrow_usd: float             # borrow cost (для inverse perp / margin)
    return_pct: float             # net_usd / size_usd


def compute_realistic_pnl(
    *,
    side: str,
    size_usd: float,
    entry_price: float,
    exit_price: float,
    entry_fee_rate: float,
    exit_fee_rate: float,
    entry_slippage_bps: float,
    exit_slippage_bps: float,
    funding_cost_usd: float = 0.0,
    borrow_cost_usd: float = 0.0,
) -> RealisticPnL:
    """
    Единственный источник истины для backtest P&L.

    gross = (exit - entry) / entry * size_usd         для LONG
    gross = (entry - exit) / entry * size_usd         для SHORT

    net = gross - (entry_fee + exit_fee) * size_usd
              - (entry_slippage_bps + exit_slippage_bps)/10_000 * size_usd
              - funding_cost_usd
              - borrow_cost_usd

    Цена уже предполагается post-slippage (то есть entry_price — реально
    полученная цена входа, включая любые spread/impact effects). Этот
    доп. параметр `*_slippage_bps` накидывается сверху, если вы
    предпочитаете считать slippage отдельной строкой (например, когда
    walk-forward trainer моделирует entry=close_price без slippage,
    а cost вытягивается отдельно).

    Если вы уже применили slippage к entry_price / exit_price внутри
    backtest, подавайте `entry_slippage_bps=0`, чтобы не дубль-штрафовать.
    """
    if size_usd <= 0 or entry_price <= 0 or exit_price <= 0:
        return RealisticPnL(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    side_upper = side.upper()
    if side_upper == "LONG":
        gross_pct = (exit_price - entry_price) / entry_price
    elif side_upper == "SHORT":
        gross_pct = (entry_price - exit_price) / entry_price
    else:
        raise ValueError(f"side must be LONG or SHORT, got {side!r}")

    gross_usd = gross_pct * size_usd

    fee_usd = (float(entry_fee_rate) + float(exit_fee_rate)) * size_usd
    slippage_usd = ((float(entry_slippage_bps) + float(exit_slippage_bps))
                    / 10_000.0 * size_usd)

    net_usd = (gross_usd
               - fee_usd
               - slippage_usd
               - float(funding_cost_usd)
               - float(borrow_cost_usd))

    return RealisticPnL(
        gross_usd=float(gross_usd),
        net_usd=float(net_usd),
        fee_usd=float(fee_usd),
        slippage_usd=float(slippage_usd),
        funding_usd=float(funding_cost_usd),
        borrow_usd=float(borrow_cost_usd),
        return_pct=float(net_usd / size_usd),
    )
