"""
Дополнительный сбор деривативных данных из бесплатных источников:

1. Binance Taker Buy/Sell Volume (REST, 1000 req/5min, бесплатно)
2. Estimated Liquidation Levels (расчёт на основе цены + типичных leverage)

Работает поверх уже собираемых Bybit OI / Funding / L/S ratio.
"""

import logging
import time
from datetime import UTC, datetime

from django.db import close_old_connections
from django.db.models import Max

from crypto_analysis.fetching import _http
from crypto_analysis.fetching._db import bulk_save_with_fallback
from crypto_analysis.symbols import to_exchange_symbol, to_slash, to_underscore

logger = logging.getLogger("derivatives_extra_collector")

BINANCE_FAPI_BASE = "https://fapi.binance.com"
REQUEST_TIMEOUT = 15
REQUEST_PAUSE_SEC = 0.15
MAX_RETRIES = 3
DEFAULT_RETRY_AFTER_SEC = 10  # если Binance не прислал Retry-After

# Типичные уровни leverage на крипто-рынке для расчёта estimated liquidation levels.
LEVERAGE_LEVELS = [5, 10, 25, 50, 100]
# Bybit Tier 1 maintenance margin rate (position value < 2M USDT) — одинаков для
# всех уровней плеча в пределах тира, поэтому это одно число, а не таблица по
# плечу (раньше словарь изображал тирную модель, где все значения совпадали,
# а дефолт при промахе был в 10 раз больше любого из них).
# Source: https://www.bybit.com/en/help-center/article/Maintenance-Margin-USDT-Contract
MAINTENANCE_MARGIN_RATE = 0.005


def _symbol_bybit_to_binance(symbol: str) -> str:
    """BTC/USDT → BTCUSDT, BTC_USDT → BTCUSDT.

    Алиас общего :func:`crypto_analysis.symbols.to_exchange_symbol` — имя
    оставлено, потому что читается по месту вызова.
    """
    return to_exchange_symbol(symbol)


def _on_rate_limit(resp):
    """429: Binance сам говорит, сколько ждать — уважаем Retry-After."""
    wait = int(resp.headers.get("Retry-After", DEFAULT_RETRY_AFTER_SEC))
    logger.warning("Binance rate limit, waiting %ds", wait)
    time.sleep(wait)
    return _http.RETRY


def _binance_request(path: str, params: dict) -> dict | None:
    return _http.get_json(
        f"{BINANCE_FAPI_BASE}{path}",
        params=params,
        timeout=REQUEST_TIMEOUT,
        max_retries=MAX_RETRIES,
        label="Binance fapi",
        log=logger,
        status_handlers={429: _on_rate_limit},
    )


# ─────────────────────────────────────────────────────
# 1. Binance Taker Buy/Sell Volume
# ─────────────────────────────────────────────────────


def fetch_taker_buy_sell(pairs: list[str], period: str = "1h", limit: int = 500):
    """
    Загрузить Taker Buy/Sell Volume с Binance для списка пар.
    Бесплатный endpoint: GET /futures/data/takerlongshortRatio
    Данные за последние 30 дней.
    """
    from crypto_analysis.models import TakerBuySellData

    total_saved = 0
    for pair in pairs:
        bn_symbol = _symbol_bybit_to_binance(pair)
        close_old_connections()

        last_ts = TakerBuySellData.objects.filter(symbol=bn_symbol).aggregate(Max("timestamp"))[
            "timestamp__max"
        ]

        params = {"symbol": bn_symbol, "period": period, "limit": limit}
        if last_ts:
            params["startTime"] = int(last_ts.timestamp() * 1000) + 1

        data = _binance_request("/futures/data/takerlongshortRatio", params)
        if not data:
            time.sleep(REQUEST_PAUSE_SEC)
            continue

        objs = []
        for item in data:
            ts = datetime.fromtimestamp(int(item["timestamp"]) / 1000, tz=UTC)
            objs.append(
                TakerBuySellData(
                    symbol=bn_symbol,
                    timestamp=ts,
                    buy_sell_ratio=float(item.get("buySellRatio", 0)),
                    buy_volume=float(item.get("buyVol", 0)),
                    sell_volume=float(item.get("sellVol", 0)),
                )
            )

        if objs:
            saved = bulk_save_with_fallback(
                TakerBuySellData, objs, log=logger, label=f"TakerBuySell {bn_symbol}"
            )
            total_saved += saved
            logger.info("TakerBuySell %s: +%d records", bn_symbol, saved)

        time.sleep(REQUEST_PAUSE_SEC)

    logger.info("TakerBuySell total: +%d records for %d pairs", total_saved, len(pairs))
    return total_saved


# ─────────────────────────────────────────────────────
# 2. Estimated Liquidation Levels
# ─────────────────────────────────────────────────────


def _calc_liq_price_long(entry_price: float, leverage: int, mmr: float) -> float:
    """Estimated liquidation price для LONG: price * (1 - 1/leverage + mmr)."""
    return entry_price * (1 - 1 / leverage + mmr)


def _calc_liq_price_short(entry_price: float, leverage: int, mmr: float) -> float:
    """Estimated liquidation price для SHORT: price * (1 + 1/leverage - mmr)."""
    return entry_price * (1 + 1 / leverage - mmr)


def compute_estimated_liq_levels(pairs: list[str], prices: dict[str, float] | None = None):
    """
    Вычислить estimated liquidation levels для каждой пары.

    Если prices не переданы, берём последнюю цену из MarketData.
    Уровни сохраняются в EstimatedLiquidationLevel.
    """
    from crypto_analysis.models import EstimatedLiquidationLevel, MarketData

    now = datetime.now(UTC)
    objs = []

    for pair in pairs:
        safe_pair = to_underscore(pair).upper()
        bn_symbol = _symbol_bybit_to_binance(pair)

        if prices and bn_symbol in prices:
            price = prices[bn_symbol]
        elif prices and safe_pair in prices:
            price = prices[safe_pair]
        else:
            md = MarketData.objects.filter(cryptocurrency=safe_pair).order_by("-date").first()
            if not md:
                md = (
                    MarketData.objects.filter(cryptocurrency=to_slash(pair))
                    .order_by("-date")
                    .first()
                )
            if not md:
                logger.debug("No price data for %s, skipping liq levels", pair)
                continue
            price = md.close_price

        long_levels = {}
        short_levels = {}
        for lev in LEVERAGE_LEVELS:
            long_levels[lev] = round(_calc_liq_price_long(price, lev, MAINTENANCE_MARGIN_RATE), 8)
            short_levels[lev] = round(_calc_liq_price_short(price, lev, MAINTENANCE_MARGIN_RATE), 8)

        nearest_long_pct = min(abs(price - lp) / price * 100 for lp in long_levels.values())
        nearest_short_pct = min(abs(sp - price) / price * 100 for sp in short_levels.values())

        objs.append(
            EstimatedLiquidationLevel(
                symbol=bn_symbol,
                timestamp=now,
                current_price=price,
                long_liq_5x=long_levels[5],
                long_liq_10x=long_levels[10],
                long_liq_25x=long_levels[25],
                long_liq_50x=long_levels[50],
                long_liq_100x=long_levels[100],
                short_liq_5x=short_levels[5],
                short_liq_10x=short_levels[10],
                short_liq_25x=short_levels[25],
                short_liq_50x=short_levels[50],
                short_liq_100x=short_levels[100],
                nearest_long_cluster_pct=round(nearest_long_pct, 4),
                nearest_short_cluster_pct=round(nearest_short_pct, 4),
            )
        )

    if not objs:
        return 0

    saved = bulk_save_with_fallback(
        EstimatedLiquidationLevel, objs, log=logger, label="EstimatedLiqLevels"
    )
    logger.info("EstimatedLiqLevels: saved %d snapshots", saved)
    return saved


# ─────────────────────────────────────────────────────
# 3. Unified collect
# ─────────────────────────────────────────────────────


def collect_all_extra_derivatives(pairs: list[str]):
    """Собрать все дополнительные деривативные данные за один вызов."""
    logger.info("Starting extra derivatives collection for %d pairs...", len(pairs))

    saved_taker = fetch_taker_buy_sell(pairs)
    saved_liq = compute_estimated_liq_levels(pairs)

    logger.info(
        "Extra derivatives done: taker=%d, liq_levels=%d",
        saved_taker,
        saved_liq,
    )
    return {"taker_buy_sell": saved_taker, "liq_levels": saved_liq}
