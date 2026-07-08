"""Spoof-детектор (Фаза 5.2) — распознавание манипулятивных стен в стакане.

Спуфинг: крупная стена появляется, чтобы имитировать спрос/предложение, и
отменяется до того, как цена её достигнет. `WallEvent` уже трекает жизненный цикл
(spawned/disappeared/duration_sec/was_filled), поэтому детектор — тонкое правило
поверх готовых событий: отменена быстро и без исполнения → спуф.

Интент спуфа противоположен стороне стены: bid-side спуф (фейковый спрос) =
продавец перед сбросом → bearish; ask-side спуф = bullish.

Модуль — ЧИСТЫЙ evaluator над `WallEvent`-подобными объектами (duck-typing по
полям). Сбор WallEvent из БД и врезка в live_monitor (skip-сигнал против
spoof-давления) — слой 6.0. Активация — ENABLE_ADVERSARIAL_DETECTION.
"""
from __future__ import annotations

import logging
import os
from datetime import timedelta

logger = logging.getLogger(__name__)


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


SPOOF_TTL_SEC = _env_float("SPOOF_TTL_SEC", 10.0)
SPOOF_MIN_SIZE_USD = _env_float("SPOOF_MIN_SIZE_USD", 0.0)
SPOOF_WINDOW_MIN = _env_float("SPOOF_WINDOW_MIN", 15.0)


def is_spoof(wall, ttl_sec: float = SPOOF_TTL_SEC,
             min_size_usd: float = SPOOF_MIN_SIZE_USD) -> bool:
    """Стена = спуф, если она исчезла, не была исполнена и прожила < ttl_sec.
    Активная (disappeared_at is None) или исполненная стена — не спуф."""
    if getattr(wall, "disappeared_at", None) is None:
        return False
    if getattr(wall, "was_filled", None):
        return False
    duration = getattr(wall, "duration_sec", None)
    if duration is None or duration >= ttl_sec:
        return False
    if min_size_usd > 0 and getattr(wall, "initial_size_usd", 0.0) < min_size_usd:
        return False
    return True


def spoof_bias(wall) -> str:
    """Направленный интент спуфа: bid-side → 'bearish', ask-side → 'bullish'.
    Не спуф → 'neutral'."""
    if not is_spoof(wall):
        return "neutral"
    side = str(getattr(wall, "side", "")).strip().lower()
    if side == "bid":
        return "bearish"
    if side == "ask":
        return "bullish"
    return "neutral"


def recent_spoofs(walls, now, minutes: float = SPOOF_WINDOW_MIN,
                  ttl_sec: float = SPOOF_TTL_SEC,
                  min_size_usd: float = SPOOF_MIN_SIZE_USD) -> list:
    """Спуф-события, завершившиеся в окне [now − minutes, now]."""
    cutoff = now - timedelta(minutes=minutes)
    out = []
    for w in walls:
        if not is_spoof(w, ttl_sec=ttl_sec, min_size_usd=min_size_usd):
            continue
        disappeared = getattr(w, "disappeared_at", None)
        if disappeared is None or disappeared < cutoff or disappeared > now:
            continue
        out.append(w)
    return out


def spoof_pressure(walls, now, minutes: float = SPOOF_WINDOW_MIN,
                   ttl_sec: float = SPOOF_TTL_SEC,
                   min_size_usd: float = SPOOF_MIN_SIZE_USD) -> dict:
    """Нетто spoof-давление в окне: счётчики bid/ask спуфов и итоговый bias
    (больше bid-спуфов → 'bearish', больше ask → 'bullish', поровну → 'neutral')."""
    spoofs = recent_spoofs(walls, now, minutes=minutes, ttl_sec=ttl_sec,
                           min_size_usd=min_size_usd)
    bid = sum(1 for w in spoofs if str(getattr(w, "side", "")).strip().lower() == "bid")
    ask = sum(1 for w in spoofs if str(getattr(w, "side", "")).strip().lower() == "ask")
    if bid > ask:
        bias = "bearish"
    elif ask > bid:
        bias = "bullish"
    else:
        bias = "neutral"
    return {"bid_spoofs": bid, "ask_spoofs": ask, "total": len(spoofs), "bias": bias}
