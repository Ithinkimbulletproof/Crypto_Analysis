"""
Тонкий адаптер поверх `RealisticSlippageModel` (Фаза 1.5). ПОДКЛЮЧЁН к бэктесту.

Кто зовёт. `crypto_analysis/management/commands/backtest.py` держит одну
внутреннюю обёртку ``_slippage_fraction(...)``, и через неё идут ВСЕ места,
где бэктест двигает цену на проскальзывание (раньше там стояла константа
``DEFAULT_SLIPPAGE``, выписанная ~14 раз):

* одиночный бэктест (`run_single_backtest`) — фильтр окупаемости по ATR,
  цена входа, выходы по SL/TRAILING/TIMEOUT и добивание открытой позиции
  в хвосте истории;
* портфельный бэктест (`run_portfolio_backtest`) — фильтр окупаемости,
  цена входа и выходы по SL/TRAILING/TIMEOUT.

Отдельного TP-выхода в бэктесте нет: касание тейка включает trailing, а не
закрывает позицию, поэтому проскальзывание на TP не применяется нигде.

Контекст, который бэктест реально передаёт: ``symbol`` (пара), ``side``,
``order_usd`` (нотионал с плечом, пересчитанный из нормированного баланса)
и ``atr_pct`` (ATR бара, делённый на цену). Истории стакана у бэктеста нет,
поэтому ``ob_depth_top5_usd`` и ``spread_bps`` всегда None — при включённой
модели impact- и spread-компоненты зануляются, и оценка сводится к
time-risk × session-multiplier. Live-контур, где стакан доступен, в этот
адаптер пока не переведён.

Два режима:

* ``REALISTIC_SLIPPAGE_ENABLED=0`` (default) — функция просто возвращает
  `DEFAULT_SLIPPAGE`. Полный backward-compat: числа бэктеста бит-в-бит те же,
  что до врезки адаптера.
* ``REALISTIC_SLIPPAGE_ENABLED=1`` — используется ``RealisticSlippageModel``:
  проскальзывание перестаёт быть плоской константой и начинает зависеть от
  волатильности бара, размера ордера и времени суток. Отсутствие
  ATR/spread/depth приводит к fallback'у уже внутри модели.

Адаптер намеренно sync, без IO (кроме однократной загрузки calibration
JSON при первом вызове), чтобы не ломать скорость бэктеста: модель
инициализируется лениво и кэшируется как модуль-уровневый синглтон.
Бэктест импортирует модуль один раз сверху — функция работает в горячих
циклах по барам.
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

    ПОЛ ПРИ НЕПОЛНЫХ ВХОДАХ. Модель складывает три компоненты: спред,
    физический импакт и риск времени. Первые две требуют стакана
    (``ob_depth_top5_usd``) и котировок (``spread_bps``); без них они
    обнуляются, и остаётся один риск времени — величина МЕНЬШЕ плоской
    константы. То есть на данных без стакана (а это ровно случай бэктеста,
    у которого истории стакана нет) включение «реалистичного» режима делало
    бы оценку оптимистичнее, чем грубая константа. Это ловушка: флаг с
    названием realistic обязан ужесточать оценку, а не смягчать её.
    Поэтому при отсутствии обоих входов результат снизу ограничен
    ``DEFAULT_SLIPPAGE``: отсутствие данных о спреде и глубине означает
    «мы не знаем эту часть издержки», а не «её нет».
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
    if ob_depth_top5_usd is None and spread_bps is None:
        return max(float(est.expected_fraction), float(DEFAULT_SLIPPAGE))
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
