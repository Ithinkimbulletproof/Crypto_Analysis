"""
Сбор sentiment данных из бесплатных источников:

1. Fear & Greed Index — alternative.me (уже копится в MarketData,
   здесь дублируем в SentimentData для единообразия + нормализация)
2. LunarCrush free tier — social volume, galaxy score (если ключ есть)
3. CoinGecko trending — proxy для "attention" к монете

Все данные нормализуются к [-1, +1] и сохраняются в SentimentData.
При старте — backfill пропущенных дней Fear & Greed (API отдаёт до 2000 дней).
"""
import logging
import time
from datetime import datetime, timezone, timedelta

import requests

logger = logging.getLogger("sentiment_collector")

FNG_URL = "https://api.alternative.me/fng/"
COINGECKO_TRENDING_URL = "https://api.coingecko.com/api/v3/search/trending"
REQUEST_TIMEOUT = 15
MAX_FNG_BACKFILL_DAYS = 365


def _fetch_fear_greed_sentiment(limit: int = 1) -> list[dict]:
    """
    Fear & Greed → normalized to [-1, +1].
    limit=1 returns latest, limit=N returns N days of history.
    """
    try:
        resp = requests.get(
            FNG_URL, params={"limit": limit}, timeout=REQUEST_TIMEOUT
        )
        resp.raise_for_status()
        data = resp.json().get("data", [])
        results = []
        for item in data:
            raw = int(item["value"])
            ts_unix = int(item["timestamp"])
            ts = datetime.fromtimestamp(ts_unix, tz=timezone.utc).replace(
                hour=12, minute=0, second=0, microsecond=0
            )
            normalized = (raw - 50) / 50.0
            results.append({
                "symbol": "GLOBAL",
                "source": "fear_greed",
                "sentiment_score": round(normalized, 4),
                "raw_value": float(raw),
                "volume_score": None,
                "_timestamp": ts,
            })
        return results
    except Exception as e:
        logger.warning("Fear&Greed fetch failed: %s", e)
        return []


def _fetch_coingecko_trending() -> list[dict]:
    """
    CoinGecko trending coins → proxy для social attention.
    Монета в trending = повышенное внимание.
    """
    try:
        resp = requests.get(COINGECKO_TRENDING_URL, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        coins = resp.json().get("coins", [])
        results = []
        for item in coins[:15]:
            coin = item.get("item", {})
            symbol = coin.get("symbol", "").upper()
            score = coin.get("score", 0)
            market_cap_rank = coin.get("market_cap_rank") or 999
            # Trending = attention, not direction. Score 0=top trending.
            # Normalize: score 0 → volume 1.0, score 14 → volume 0.07
            vol = round(1.0 / (1 + score), 4)
            results.append({
                "symbol": f"{symbol}USDT",
                "source": "cg_trending",
                "sentiment_score": 0.0,  # trending is directionless
                "raw_value": float(score),
                "volume_score": vol,
            })
        return results
    except Exception as e:
        logger.warning("CoinGecko trending fetch failed: %s", e)
        return []


def collect_sentiment_snapshot():
    """Собрать sentiment из всех бесплатных источников и сохранить в DB."""
    from crypto_analysis.models import SentimentData
    from django.db import close_old_connections

    now = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    objs = []

    # Fear & Greed (latest)
    fng_list = _fetch_fear_greed_sentiment(limit=1)
    fng_ok = False
    if fng_list:
        item = fng_list[0]
        ts = item.pop("_timestamp")
        objs.append(SentimentData(timestamp=now, **item))
        fng_ok = True
    time.sleep(1)

    # CoinGecko trending
    trending = _fetch_coingecko_trending()
    for item in trending:
        objs.append(SentimentData(timestamp=now, **item))

    if not objs:
        logger.warning("No sentiment data collected.")
        return 0

    close_old_connections()
    SentimentData.objects.bulk_create(objs, ignore_conflicts=True)
    logger.info("Sentiment snapshot: %d records (FnG=%s)", len(objs), "yes" if fng_ok else "no")
    return len(objs)


def backfill_fear_greed():
    """
    Backfill пропущенных дней Fear & Greed Index.
    API alternative.me отдаёт до 2000 дней истории бесплатно.
    Каждый день — одно значение (публикуется ~12:00 UTC).
    """
    from crypto_analysis.models import SentimentData
    from django.db import close_old_connections

    close_old_connections()
    fng_qs = SentimentData.objects.filter(source="fear_greed", symbol="GLOBAL")
    unique_dates = fng_qs.values("timestamp__date").distinct().count()

    if unique_dates >= MAX_FNG_BACKFILL_DAYS - 5:
        logger.info("FnG backfill: already have %d days of data, skipping", unique_dates)
        return 0

    if unique_dates > 0:
        oldest = fng_qs.order_by("timestamp").first()
        days_since_oldest = (datetime.now(timezone.utc) - oldest.timestamp).days
        if days_since_oldest >= MAX_FNG_BACKFILL_DAYS - 5 and unique_dates >= days_since_oldest - 5:
            logger.info("FnG backfill: good coverage (%d dates over %d days)", unique_dates, days_since_oldest)
            return 0

    days_to_fetch = MAX_FNG_BACKFILL_DAYS
    logger.info("FnG backfill: have %d unique dates, fetching %d days of history", unique_dates, days_to_fetch)

    fng_list = _fetch_fear_greed_sentiment(limit=days_to_fetch)
    if not fng_list:
        logger.warning("FnG backfill: API returned no data")
        return 0

    existing_dates = set(
        SentimentData.objects.filter(
            source="fear_greed", symbol="GLOBAL"
        ).values_list("timestamp__date", flat=True)
    )

    objs = []
    for item in fng_list:
        ts = item.pop("_timestamp")
        if ts.date() in existing_dates:
            continue
        objs.append(SentimentData(timestamp=ts, **item))
        existing_dates.add(ts.date())

    if objs:
        close_old_connections()
        SentimentData.objects.bulk_create(objs, ignore_conflicts=True)
        logger.info("FnG backfill: +%d daily records created", len(objs))
    else:
        logger.info("FnG backfill: no new records to create")

    return len(objs)


def collect_sentiment_loop(interval_min: int = 30):
    """Бесконечный цикл сбора sentiment данных. При старте — backfill Fear & Greed."""
    logger.info("Starting sentiment collector loop (interval=%d min).", interval_min)
    try:
        backfill_fear_greed()
    except Exception:
        logger.exception("FnG backfill error on startup")
    while True:
        try:
            collect_sentiment_snapshot()
        except Exception:
            logger.exception("Sentiment collection error")
        time.sleep(interval_min * 60)
