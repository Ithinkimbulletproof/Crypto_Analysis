"""
Дополнительный сбор деривативных данных из бесплатных источников:

1. Binance Taker Buy/Sell Volume (REST, 1000 req/5min, бесплатно)
2. Estimated Liquidation Levels (расчёт на основе цены + типичных leverage)

Работает поверх уже собираемых Bybit OI / Funding / L/S ratio.
"""
import logging
import time
from datetime import datetime, timezone, timedelta

import requests
from django.db import close_old_connections
from django.db.models import Max

logger = logging.getLogger("derivatives_extra_collector")

BINANCE_FAPI_BASE = "https://fapi.binance.com"
REQUEST_PAUSE_SEC = 0.15
MAX_RETRIES = 3
RETRY_BACKOFF = 2.0

# Типичные уровни leverage на крипто-рынке для расчёта estimated liquidation levels.
# Maintenance margin rate зависит от биржи и тира; используем Bybit-like approximation.
LEVERAGE_LEVELS = [5, 10, 25, 50, 100]
# Bybit Tier 1 maintenance margin rates (position value < 2M USDT).
# Source: https://www.bybit.com/en/help-center/article/Maintenance-Margin-USDT-Contract
MAINTENANCE_MARGIN_RATE = {
    5: 0.005,
    10: 0.005,
    25: 0.005,
    50: 0.005,
    100: 0.005,
}


def _symbol_bybit_to_binance(symbol: str) -> str:
    """BTC/USDT → BTCUSDT, BTC_USDT → BTCUSDT."""
    return symbol.replace("/", "").replace("_", "").upper()


def _binance_request(path: str, params: dict) -> dict | None:
    url = f"{BINANCE_FAPI_BASE}{path}"
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = requests.get(url, params=params, timeout=15)
            if resp.status_code == 429:
                wait = int(resp.headers.get("Retry-After", 10))
                logger.warning("Binance rate limit, waiting %ds", wait)
                time.sleep(wait)
                continue
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            if attempt >= MAX_RETRIES:
                logger.warning("Binance API %s failed after %d attempts: %s", path, MAX_RETRIES, e)
                return None
            time.sleep(RETRY_BACKOFF * attempt)
    return None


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

        last_ts = TakerBuySellData.objects.filter(
            symbol=bn_symbol
        ).aggregate(Max("timestamp"))["timestamp__max"]

        params = {"symbol": bn_symbol, "period": period, "limit": limit}
        if last_ts:
            params["startTime"] = int(last_ts.timestamp() * 1000) + 1

        data = _binance_request("/futures/data/takerlongshortRatio", params)
        if not data:
            time.sleep(REQUEST_PAUSE_SEC)
            continue

        objs = []
        for item in data:
            ts = datetime.fromtimestamp(
                int(item["timestamp"]) / 1000, tz=timezone.utc
            )
            objs.append(TakerBuySellData(
                symbol=bn_symbol,
                timestamp=ts,
                buy_sell_ratio=float(item.get("buySellRatio", 0)),
                buy_volume=float(item.get("buyVol", 0)),
                sell_volume=float(item.get("sellVol", 0)),
            ))

        if objs:
            TakerBuySellData.objects.bulk_create(objs, ignore_conflicts=True)
            total_saved += len(objs)
            logger.info("TakerBuySell %s: +%d records", bn_symbol, len(objs))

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

    now = datetime.now(timezone.utc)
    objs = []

    for pair in pairs:
        safe_pair = pair.replace("/", "_").upper()
        bn_symbol = _symbol_bybit_to_binance(pair)

        if prices and bn_symbol in prices:
            price = prices[bn_symbol]
        elif prices and safe_pair in prices:
            price = prices[safe_pair]
        else:
            md = MarketData.objects.filter(
                cryptocurrency=safe_pair
            ).order_by("-date").first()
            if not md:
                md = MarketData.objects.filter(
                    cryptocurrency=pair.replace("_", "/")
                ).order_by("-date").first()
            if not md:
                logger.debug("No price data for %s, skipping liq levels", pair)
                continue
            price = md.close_price

        long_levels = {}
        short_levels = {}
        for lev in LEVERAGE_LEVELS:
            mmr = MAINTENANCE_MARGIN_RATE.get(lev, 0.05)
            long_levels[lev] = round(_calc_liq_price_long(price, lev, mmr), 8)
            short_levels[lev] = round(_calc_liq_price_short(price, lev, mmr), 8)

        nearest_long_pct = min(
            abs(price - lp) / price * 100 for lp in long_levels.values()
        )
        nearest_short_pct = min(
            abs(sp - price) / price * 100 for sp in short_levels.values()
        )

        objs.append(EstimatedLiquidationLevel(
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
        ))

    if objs:
        close_old_connections()
        EstimatedLiquidationLevel.objects.bulk_create(objs, ignore_conflicts=True)
        logger.info("EstimatedLiqLevels: saved %d snapshots", len(objs))

    return len(objs)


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
        saved_taker, saved_liq,
    )
    return {"taker_buy_sell": saved_taker, "liq_levels": saved_liq}
