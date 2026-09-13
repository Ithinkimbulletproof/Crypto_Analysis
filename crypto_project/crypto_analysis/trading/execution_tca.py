"""Post-trade TCA + markout (E4) + решение maker-vs-taker (Фаза 5.1).

На VIP0 разница maker/taker велика (0.02% vs 0.055% ~ 64% экономии), но maker-лимит
рискует adverse selection: нас исполняют информированные, и цена уходит против нас.
Markout = знаковое смещение mid через t сек после fill; отрицательный markout =
adverse selection. Правило E4: maker-first, если экономия комиссии покрывает
ожидаемый adverse-selection, иначе taker (быстрое исполнение).

Модуль — ЧИСТЫЙ evaluator над `ExecutionRecord`. Поля подогнаны под Bybit
`/v5/execution/list` (execPrice/execFee/isMaker/execTime). Fetcher реальных fill'ов,
live post-only роутинг / TWAP, weekly-калибровка RealisticSlippageModel и врезка в
live_monitor — слой 6.0. Активация — ENABLE_SMART_EXECUTION.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from crypto_analysis.trading.strategy_config import MAKER_FEE, TAKER_FEE, env_float

logger = logging.getLogger(__name__)


# Комиссии в bps — производные от долей в strategy_config (единый источник истины).
# ENV-override оставлен для what-if прогонов TCA-отчёта, дефолт всегда равен проду.
MAKER_FEE_BPS = env_float("EXEC_MAKER_FEE_BPS", MAKER_FEE * 1e4)
TAKER_FEE_BPS = env_float("EXEC_TAKER_FEE_BPS", TAKER_FEE * 1e4)
MARKOUT_HORIZONS_SEC = (5, 30, 60)


@dataclass(frozen=True)
class ExecutionRecord:
    side: str
    arrival_price: float
    exec_price: float
    qty_usd: float
    fee_usd: float = 0.0
    is_maker: bool = False
    fill_time_ms: float | None = None
    mid_after: dict | None = None


def _side_sign(side: str) -> float:
    s = str(side).strip().lower()
    if s in ("buy", "long", "b"):
        return 1.0
    if s in ("sell", "short", "s"):
        return -1.0
    return 0.0


def slippage_bps(rec: ExecutionRecord) -> float:
    """Implementation shortfall vs arrival mid, bps. Положительный = хуже (переплата
    на входе / продажа ниже arrival). nan при некорректных данных."""
    sign = _side_sign(rec.side)
    if sign == 0 or not np.isfinite(rec.exec_price) or rec.arrival_price <= 0:
        return float("nan")
    return float(sign * (rec.exec_price - rec.arrival_price) / rec.arrival_price * 1e4)


def fee_bps(rec: ExecutionRecord) -> float:
    """Комиссия в bps от нотионала."""
    if rec.qty_usd <= 0 or not np.isfinite(rec.fee_usd):
        return float("nan")
    return float(rec.fee_usd / rec.qty_usd * 1e4)


def markout_bps(rec: ExecutionRecord, horizon_sec: int) -> float:
    """Markout через horizon_sec, bps. Положительный = favorable, отрицательный =
    adverse selection. nan, если mid на этом горизонте нет."""
    sign = _side_sign(rec.side)
    if sign == 0 or not np.isfinite(rec.exec_price) or rec.exec_price <= 0:
        return float("nan")
    if not rec.mid_after:
        return float("nan")
    mid = rec.mid_after.get(horizon_sec)
    if mid is None or not np.isfinite(mid):
        return float("nan")
    return float(sign * (mid - rec.exec_price) / rec.exec_price * 1e4)


def realized_cost_bps(rec: ExecutionRecord, horizon_sec: int | None = None) -> float:
    """All-in стоимость исполнения = slippage + fee − markout (favorable markout
    снижает стоимость, adverse — повышает). Без horizon_sec — только slippage+fee."""
    sl = slippage_bps(rec)
    fe = fee_bps(rec)
    if not (np.isfinite(sl) and np.isfinite(fe)):
        return float("nan")
    cost = sl + fe
    if horizon_sec is not None:
        mo = markout_bps(rec, horizon_sec)
        if np.isfinite(mo):
            cost -= mo
    return float(cost)


def maker_vs_taker_decision(
    urgency: str,
    vpin_level: str = "normal",
    expected_markout_bps: float = 0.0,
    maker_fee_bps: float = MAKER_FEE_BPS,
    taker_fee_bps: float = TAKER_FEE_BPS,
) -> str:
    """'maker' | 'taker'. High-urgency или toxic-поток → taker (скорость / защита
    от pick-off). Иначе maker-first, если экономия комиссии (taker−maker) покрывает
    ожидаемый adverse-selection (−expected_markout при отрицательном markout)."""
    if str(urgency).strip().lower() in ("high", "urgent", "very_strong"):
        return "taker"
    if str(vpin_level).strip().lower() == "toxic":
        return "taker"
    fee_saving = taker_fee_bps - maker_fee_bps
    adverse = 0.0
    if np.isfinite(expected_markout_bps):
        adverse = max(0.0, -float(expected_markout_bps))
    return "maker" if fee_saving > adverse else "taker"


def aggregate_tca(records, horizon_sec: int | None = None) -> dict:
    """Сводка по списку ExecutionRecord (ядро weekly-report): доля maker, средние
    slippage / fee / markout / all-in cost (bps). Пустой список → {'n': 0}."""
    recs = list(records)
    n = len(recs)
    if n == 0:
        return {"n": 0}

    def _mean(vals) -> float:
        v = [x for x in vals if np.isfinite(x)]
        return float(np.mean(v)) if v else float("nan")

    out = {
        "n": n,
        "maker_ratio": sum(1 for r in recs if r.is_maker) / n,
        "avg_slippage_bps": _mean([slippage_bps(r) for r in recs]),
        "avg_fee_bps": _mean([fee_bps(r) for r in recs]),
        "avg_realized_cost_bps": _mean([realized_cost_bps(r, horizon_sec) for r in recs]),
    }
    if horizon_sec is not None:
        out["avg_markout_bps"] = _mean([markout_bps(r, horizon_sec) for r in recs])
    return out
