"""VPIN — Volume-Synchronized Probability of Informed Trading (Фаза 5.1).

Pre-trade toxicity-гейт: когда поток сделок сильно однонаправлен, маркет-мейкеры
видят informed flow → расширяют спред → исполнение ухудшается для всех. Высокий
VPIN = отложить вход (в live) или уйти в taker вместо maker-лимита.

Классический VPIN считается на тиках (равнообъёмные бакеты). Здесь вход — per-minute
агрегаты `TradeAggregate` (taker_buy_volume_usd / taker_sell_volume_usd), которые мы
реально копим; минуты жадно сшиваются в $-бакеты. Это огрублённая, но look-ahead-safe
аппроксимация (неполный хвостовой бакет отбрасывается).

Модуль — ЧИСТЫЙ evaluator. Сбор `TradeAggregate` из БД, врезка гейта в live_monitor
(отложить вход на 5-10 мин при toxic) — слой live/6.0. Активация — ENABLE_SMART_EXECUTION.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


VPIN_LOOKBACK_BUCKETS = int(_env_float("VPIN_LOOKBACK_BUCKETS", 50))
VPIN_MIN_BUCKETS = int(_env_float("VPIN_MIN_BUCKETS", 20))
VPIN_WARN_PCT = _env_float("VPIN_WARN_PCT", 85.0)
VPIN_CRIT_PCT = _env_float("VPIN_CRIT_PCT", 95.0)

VPIN_BUCKET_USD_BTC = _env_float("VPIN_BUCKET_USD_BTC", 10_000_000.0)
VPIN_BUCKET_USD_ETH = _env_float("VPIN_BUCKET_USD_ETH", 5_000_000.0)
VPIN_BUCKET_USD_DEFAULT = _env_float("VPIN_BUCKET_USD_DEFAULT", 500_000.0)


@dataclass(frozen=True)
class VpinState:
    vpin: float
    level: str
    n_buckets: int


def bucket_size_usd(symbol: str | None = None) -> float:
    """$-порог бакета по паре (BTC самый крупный, альты — дефолт)."""
    if not symbol:
        return VPIN_BUCKET_USD_DEFAULT
    s = symbol.upper()
    if s.startswith("BTC"):
        return VPIN_BUCKET_USD_BTC
    if s.startswith("ETH"):
        return VPIN_BUCKET_USD_ETH
    return VPIN_BUCKET_USD_DEFAULT


def bucketize(buy, sell, bucket_usd: float) -> np.ndarray:
    """Сшить per-minute (buy_usd, sell_usd) в равнообъёмные $-бакеты: минуты
    накапливаются, пока сумма buy+sell не достигнет bucket_usd. Возвращает массив
    shape (n, 2) [bucket_buy, bucket_sell]; неполный хвост отбрасывается."""
    b = np.asarray(buy, dtype="float64")
    s = np.asarray(sell, dtype="float64")
    if b.shape != s.shape or b.ndim != 1 or len(b) == 0 or bucket_usd <= 0:
        return np.empty((0, 2), dtype="float64")
    buckets: list[tuple[float, float]] = []
    cur_b = cur_s = 0.0
    for bi, si in zip(b, s):
        if not (np.isfinite(bi) and np.isfinite(si)):
            continue
        cur_b += bi
        cur_s += si
        if cur_b + cur_s >= bucket_usd:
            buckets.append((cur_b, cur_s))
            cur_b = cur_s = 0.0
    if not buckets:
        return np.empty((0, 2), dtype="float64")
    return np.asarray(buckets, dtype="float64")


def bucket_imbalance(buckets) -> np.ndarray:
    """|buy − sell| / (buy + sell) по каждому бакету, 0..1 (пустой бакет → 0)."""
    a = np.asarray(buckets, dtype="float64").reshape(-1, 2)
    total = a[:, 0] + a[:, 1]
    out = np.zeros(len(a), dtype="float64")
    mask = total > 0
    out[mask] = np.abs(a[mask, 0] - a[mask, 1]) / total[mask]
    return out


def vpin(buckets, lookback: int = VPIN_LOOKBACK_BUCKETS) -> float:
    """VPIN = средний imbalance по последним lookback бакетам. nan при нехватке."""
    imb = bucket_imbalance(buckets)
    if len(imb) < VPIN_MIN_BUCKETS:
        return float("nan")
    window = imb[-lookback:] if lookback > 0 else imb
    return float(window.mean())


def vpin_series(buckets, lookback: int = VPIN_LOOKBACK_BUCKETS) -> np.ndarray:
    """Скользящий VPIN по бакетам (leading-nan до VPIN_MIN_BUCKETS) — для перцентиля."""
    imb = bucket_imbalance(buckets)
    n = len(imb)
    out = np.full(n, np.nan, dtype="float64")
    if lookback <= 0:
        lookback = n
    for i in range(n):
        if i + 1 < VPIN_MIN_BUCKETS:
            continue
        out[i] = imb[max(0, i - lookback + 1): i + 1].mean()
    return out


def vpin_level(
    current: float, history,
    warn_pct: float = VPIN_WARN_PCT, crit_pct: float = VPIN_CRIT_PCT,
) -> str:
    """'normal' | 'elevated' | 'toxic' по перцентилю current в history."""
    if not np.isfinite(current):
        return "normal"
    h = np.asarray(history, dtype="float64")
    h = h[np.isfinite(h)]
    if len(h) < VPIN_MIN_BUCKETS:
        return "normal"
    if float(h.max() - h.min()) < 1e-9:
        return "normal"
    if current >= np.percentile(h, crit_pct):
        return "toxic"
    if current >= np.percentile(h, warn_pct):
        return "elevated"
    return "normal"


def assess_toxicity(
    buy, sell, symbol: str | None = None,
    bucket_usd: float | None = None, lookback: int = VPIN_LOOKBACK_BUCKETS,
) -> VpinState:
    """Полный проход: per-minute buy/sell → бакеты → скользящий VPIN → уровень
    последнего значения относительно всей истории. neutral при нехватке данных."""
    size = bucket_usd if bucket_usd is not None else bucket_size_usd(symbol)
    buckets = bucketize(buy, sell, size)
    series = vpin_series(buckets, lookback)
    finite = series[np.isfinite(series)]
    if len(finite) == 0:
        return VpinState(vpin=float("nan"), level="normal", n_buckets=len(buckets))
    current = float(finite[-1])
    return VpinState(
        vpin=current,
        level=vpin_level(current, finite),
        n_buckets=len(buckets),
    )
