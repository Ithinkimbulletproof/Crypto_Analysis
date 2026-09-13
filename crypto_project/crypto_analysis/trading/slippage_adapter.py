"""
Тонкий адаптер поверх `RealisticSlippageModel` (Фаза 1.5). НЕ ПОДКЛЮЧЁН.

Статус: модуль готов к врезке, но сейчас его не импортирует ни backtest, ни
live-контур — backtest.py по-прежнему берёт фиксированный `DEFAULT_SLIPPAGE`
напрямую (~15 мест: entry, SL-hit, TP-hit, timeout, close). Подключение —
Фаза 6.0. Замысел: `get_slippage_fraction(...)` станет единой точкой вызова,
и все эти места получат одинаковое realistic slippage вместо константы.

Два режима:

* ``REALISTIC_SLIPPAGE_ENABLED=0`` (default) — функция просто возвращает
  `DEFAULT_SLIPPAGE`. Полный backward-compat с прежним поведением.
* ``REALISTIC_SLIPPAGE_ENABLED=1`` — используется
  ``RealisticSlippageModel``; отсутствие ATR/spread/depth приводит к
  fallback'у уже внутри модели.

Адаптер намеренно sync, без IO (кроме однократной загрузки calibration
JSON при первом вызове), чтобы не ломать скорость бэктеста: модель
инициализируется лениво и кэшируется как модуль-уровневый синглтон.
"""

from __future__ import annotations

from datetime import UTC, datetime

from crypto_analysis.trading.slippage_model import (
    FALLBACK_SLIPPAGE_BPS,
    RealisticSlippageModel,
    SlippageEstimate,
)

_CACHED_MODEL: RealisticSlippageModel | None = None


def get_realistic_model() -> RealisticSlippageModel:
    """Ленивый синглтон. Калибровка грузится при первом запросе."""
    global _CACHED_MODEL
    if _CACHED_MODEL is None:
        from crypto_analysis.trading.strategy_config import SLIPPAGE_CALIBRATION_PATH

        _CACHED_MODEL = RealisticSlippageModel(
            calibration_path=SLIPPAGE_CALIBRATION_PATH or None,
        )
    return _CACHED_MODEL


def reset_cached_model() -> None:
    """Используется в тестах для сброса кэша между кейсами."""
    global _CACHED_MODEL
    _CACHED_MODEL = None


def get_slippage_estimate(
    *,
    symbol: str,
    side: str,
    order_usd: float,
    atr_pct: float | None,
    ob_depth_top5_usd: float | None = None,
    spread_bps: float | None = None,
    timestamp: datetime | None = None,
    execution_time_s: float = 1.0,
) -> SlippageEstimate:
    """Обёртка `RealisticSlippageModel.estimate(...)` со встроенным timestamp=UTC."""
    model = get_realistic_model()
    ts = timestamp or datetime.now(UTC)
    return model.estimate(
        symbol=symbol,
        side=side,
        order_usd=order_usd,
        atr_pct=atr_pct,
        ob_depth_top5_usd=ob_depth_top5_usd,
        spread_bps=spread_bps,
        timestamp=ts,
        execution_time_s=execution_time_s,
    )


def get_slippage_fraction(
    *,
    symbol: str,
    side: str,
    order_usd: float,
    atr_pct: float | None = None,
    ob_depth_top5_usd: float | None = None,
    spread_bps: float | None = None,
    timestamp: datetime | None = None,
    execution_time_s: float = 1.0,
) -> float:
    """
    Высокоуровневая функция: возвращает проскальзывание как долю цены
    (готовую для ``price * (1 ± fraction)``).

    Если ``REALISTIC_SLIPPAGE_ENABLED=0`` — возвращает
    `DEFAULT_SLIPPAGE` из strategy_config (полный backward-compat).
    Иначе — зовёт модель и берёт `expected_bps / 10000`.
    """
    from crypto_analysis.trading.strategy_config import (
        DEFAULT_SLIPPAGE,
        REALISTIC_SLIPPAGE_ENABLED,
    )

    if not REALISTIC_SLIPPAGE_ENABLED:
        return float(DEFAULT_SLIPPAGE)

    est = get_slippage_estimate(
        symbol=symbol,
        side=side,
        order_usd=order_usd,
        atr_pct=atr_pct,
        ob_depth_top5_usd=ob_depth_top5_usd,
        spread_bps=spread_bps,
        timestamp=timestamp,
        execution_time_s=execution_time_s,
    )
    return est.expected_fraction


def apply_entry_slippage(
    *,
    price: float,
    side: str,
    symbol: str,
    order_usd: float,
    atr_pct: float | None = None,
    ob_depth_top5_usd: float | None = None,
    spread_bps: float | None = None,
    timestamp: datetime | None = None,
) -> tuple[float, float]:
    """
    Применить slippage ко входу. Возвращает (entry_price_after, slippage_bps).

    LONG buys higher than ref, SHORT sells lower. Slippage всегда
    работает против трейдера на market-ордере.
    """
    frac = get_slippage_fraction(
        symbol=symbol,
        side=side,
        order_usd=order_usd,
        atr_pct=atr_pct,
        ob_depth_top5_usd=ob_depth_top5_usd,
        spread_bps=spread_bps,
        timestamp=timestamp,
    )
    sign = 1 if side.upper() == "LONG" else -1
    return price * (1 + sign * frac), frac * 10_000.0


def apply_exit_slippage(
    *,
    price: float,
    side: str,
    symbol: str,
    order_usd: float,
    atr_pct: float | None = None,
    ob_depth_top5_usd: float | None = None,
    spread_bps: float | None = None,
    timestamp: datetime | None = None,
) -> tuple[float, float]:
    """
    Применить slippage на выход. Возвращает (exit_price_after, slippage_bps).

    LONG продаёт дешевле (slippage против нас), SHORT откупает дороже.
    """
    frac = get_slippage_fraction(
        symbol=symbol,
        side=side,
        order_usd=order_usd,
        atr_pct=atr_pct,
        ob_depth_top5_usd=ob_depth_top5_usd,
        spread_bps=spread_bps,
        timestamp=timestamp,
    )
    # Знак противоположен entry: при закрытии LONG продаём (цена падает от нас).
    sign = -1 if side.upper() == "LONG" else 1
    return price * (1 + sign * frac), frac * 10_000.0


__all__ = [
    "FALLBACK_SLIPPAGE_BPS",
    "apply_entry_slippage",
    "apply_exit_slippage",
    "get_realistic_model",
    "get_slippage_estimate",
    "get_slippage_fraction",
    "reset_cached_model",
]
