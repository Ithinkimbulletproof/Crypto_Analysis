"""
Периодический сбор cross-asset / macro данных из бесплатных источников:

1. BTC dominance + total crypto market cap — CoinGecko /api/v3/global (бесплатно)
2. ETH/BTC ratio — CCXT Bybit (бесплатно)
3. DXY, VIX, S&P500, Gold, US10Y — yfinance (бесплатно)

Все данные сохраняются в CrossAssetData (1 строка на timestamp).
При старте — backfill пропущенных данных (yfinance hourly + ETH/BTC через ccxt).
"""

import logging
import time
from datetime import UTC, datetime, timedelta

from crypto_analysis.fetching import _http
from crypto_analysis.fetching._db import bulk_save_with_fallback
from crypto_analysis.fetching.collector_runtime import run_collector_loop

logger = logging.getLogger("cross_asset_collector")

COINGECKO_GLOBAL_URL = "https://api.coingecko.com/api/v3/global"
REQUEST_TIMEOUT = 15

YFINANCE_TICKERS = {
    "spx_price": "^GSPC",
    "dxy_price": "DX-Y.NYB",
    "vix_price": "^VIX",
    "gold_price": "GC=F",
    "us10y_yield": "^TNX",
}

MAX_BACKFILL_DAYS = 30


def _fetch_coingecko_global() -> dict:
    """BTC dominance + total market cap from CoinGecko."""
    # Ретраи, 429 и мягкая деградация — в общем HTTP-слое (_http).
    payload = _http.get_json(
        COINGECKO_GLOBAL_URL,
        timeout=REQUEST_TIMEOUT,
        label="CrossAsset CoinGecko",
        log=logger,
    )
    if not payload:
        return {}
    try:
        data = payload.get("data", {})
        mcap_pct = data.get("market_cap_percentage", {})
        return {
            "btc_dominance": round(mcap_pct.get("btc", 0), 4),
            "total_crypto_mcap": data.get("total_market_cap", {}).get("usd"),
        }
    except Exception as e:
        logger.warning("CoinGecko global parse failed: %s", e)
        return {}


def _fetch_eth_btc_ratio() -> float | None:
    """ETH/BTC ratio via CCXT (Bybit, public, no auth)."""
    try:
        import ccxt

        exchange = ccxt.bybit({"timeout": 15000, "enableRateLimit": True})
        ticker = exchange.fetch_ticker("ETH/BTC")
        return round(ticker["last"], 8) if ticker.get("last") else None
    except Exception as e:
        logger.warning("ETH/BTC ratio fetch failed: %s", e)
        return None


def _fetch_yfinance_macro() -> dict:
    """DXY, VIX, S&P500, Gold, US10Y via yfinance."""
    result = {}
    try:
        import yfinance as yf

        tickers_str = " ".join(YFINANCE_TICKERS.values())
        data = yf.download(
            tickers_str,
            period="1d",
            interval="1h",
            progress=False,
            auto_adjust=True,
            threads=True,
        )

        close = data.get("Close") if "Close" in data else data
        if close is None or close.empty:
            return result

        for field_name, ticker in YFINANCE_TICKERS.items():
            if ticker in close.columns:
                val = close[ticker].dropna()
                if not val.empty:
                    result[field_name] = round(float(val.iloc[-1]), 4)
    except Exception as e:
        logger.warning("yfinance macro fetch failed: %s", e)

    return result


def _backfill_eth_btc(since: datetime, until: datetime) -> dict[str, float]:
    """Backfill ETH/BTC hourly via CCXT Bybit OHLCV. Returns {iso_ts: price}."""
    result = {}
    try:
        import ccxt

        exchange = ccxt.bybit({"timeout": 15000, "enableRateLimit": True})
        since_ms = int(since.timestamp() * 1000)
        candles = exchange.fetch_ohlcv("ETH/BTC", timeframe="1h", since=since_ms, limit=720)
        for c in candles:
            ts = datetime.fromtimestamp(c[0] / 1000, tz=UTC)
            if ts > until:
                break
            key = ts.replace(minute=0, second=0, microsecond=0).isoformat()
            result[key] = round(c[4], 8)  # close price
    except Exception as e:
        logger.warning("ETH/BTC backfill failed: %s", e)
    return result


def backfill_cross_asset():
    """
    Backfill пропущенных cross-asset данных при старте.
    yfinance отдает hourly историю (до 730 дней), ccxt — ETH/BTC hourly.
    CoinGecko /global — только текущий момент, не бэкфиллится.
    """
    from django.db import close_old_connections

    from crypto_analysis.models import CrossAssetData

    close_old_connections()
    last_obj = CrossAssetData.objects.order_by("-timestamp").first()

    if not last_obj:
        gap_start = datetime.now(UTC) - timedelta(days=MAX_BACKFILL_DAYS)
        logger.info("CrossAsset backfill: no records, fetching last %d days", MAX_BACKFILL_DAYS)
    else:
        gap_start = last_obj.timestamp
        gap_hours = (datetime.now(UTC) - gap_start).total_seconds() / 3600
        if gap_hours < 1.5:
            logger.info("CrossAsset backfill: no gap (last record %.1fh ago)", gap_hours)
            return 0
        logger.info(
            "CrossAsset backfill: gap = %.1f hours (since %s)", gap_hours, gap_start.isoformat()
        )

    now = datetime.now(UTC)

    try:
        import yfinance as yf

        days_needed = min(int((now - gap_start).days) + 2, MAX_BACKFILL_DAYS)
        tickers_str = " ".join(YFINANCE_TICKERS.values())
        data = yf.download(
            tickers_str,
            period=f"{days_needed}d",
            interval="1h",
            progress=False,
            auto_adjust=True,
            threads=True,
        )
        close_df = data.get("Close") if "Close" in data else data
    except Exception as e:
        logger.warning("yfinance backfill download failed: %s", e)
        close_df = None

    eth_btc_map = _backfill_eth_btc(gap_start, now)

    if close_df is None or close_df.empty:
        logger.warning("CrossAsset backfill: no yfinance data, skipping")
        return 0

    objs_to_create = []
    existing_ts = set(
        CrossAssetData.objects.filter(timestamp__gte=gap_start).values_list("timestamp", flat=True)
    )

    for idx_ts in close_df.index:
        ts = idx_ts.to_pydatetime()
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=UTC)
        ts = ts.replace(minute=0, second=0, microsecond=0)

        if ts <= gap_start or ts in existing_ts:
            continue

        fields = {}
        for field_name, ticker in YFINANCE_TICKERS.items():
            if ticker in close_df.columns:
                val = close_df.loc[idx_ts, ticker]
                if val is not None and str(val) != "nan":
                    fields[field_name] = round(float(val), 4)

        if not fields:
            continue

        eth_btc_val = eth_btc_map.get(ts.isoformat())
        if eth_btc_val:
            fields["eth_btc_ratio"] = eth_btc_val

        objs_to_create.append(CrossAssetData(timestamp=ts, **fields))
        existing_ts.add(ts)

    if objs_to_create:
        saved = bulk_save_with_fallback(
            CrossAssetData, objs_to_create, log=logger, label="CrossAsset backfill"
        )
        logger.info("CrossAsset backfill: +%d hourly records created", saved)
        return saved

    logger.info("CrossAsset backfill: no new records to create")
    return 0


def collect_cross_asset_snapshot():
    """Собрать все macro-данные и сохранить один CrossAssetData snapshot."""
    from django.db import close_old_connections

    from crypto_analysis.models import CrossAssetData

    now = datetime.now(UTC).replace(second=0, microsecond=0)

    cg = _fetch_coingecko_global()
    time.sleep(0.5)
    eth_btc = _fetch_eth_btc_ratio()
    time.sleep(0.5)
    macro = _fetch_yfinance_macro()

    fields = {
        "btc_dominance": cg.get("btc_dominance"),
        "total_crypto_mcap": cg.get("total_crypto_mcap"),
        "eth_btc_ratio": eth_btc,
        **macro,
    }

    has_data = any(v is not None for v in fields.values())
    if not has_data:
        logger.warning("No cross-asset data fetched, skipping snapshot.")
        return None

    close_old_connections()
    obj, created = CrossAssetData.objects.update_or_create(
        timestamp=now,
        defaults=fields,
    )

    action = "created" if created else "updated"
    filled = sum(1 for v in fields.values() if v is not None)
    logger.info(
        "CrossAsset snapshot %s: %d/%d fields filled | BTC.D=%s VIX=%s",
        action,
        filled,
        len(fields),
        fields.get("btc_dominance", "?"),
        fields.get("vix_price", "?"),
    )
    return obj


def collect_cross_asset_loop(interval_min: int = 30):
    """Бесконечный цикл сбора cross-asset данных. При старте — backfill пропущенных."""
    run_collector_loop(
        collect_cross_asset_snapshot,
        interval_min * 60,
        name="cross_asset",
        log=logger,
        warmup=backfill_cross_asset,
    )
