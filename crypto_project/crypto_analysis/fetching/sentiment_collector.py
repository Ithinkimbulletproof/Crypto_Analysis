"""
Сбор sentiment данных из бесплатных источников:

1. Fear & Greed Index — alternative.me (уже копится в MarketData,
   здесь дублируем в SentimentData для единообразия + нормализация)
2. CoinGecko trending — proxy для "attention" к монете

Все данные нормализуются к [-1, +1] и сохраняются в SentimentData.
При старте — backfill пропущенных дней Fear & Greed (API отдаёт до 2000 дней).

Третий источник sentiment — FinBERT по новостным заголовкам — живёт отдельно
в news_analyzer и пишет в ту же модель с source='finbert'.
"""

import logging
import time
from datetime import UTC, datetime

from crypto_analysis.fetching import _http
from crypto_analysis.fetching._db import bulk_save_with_fallback
from crypto_analysis.fetching.collector_runtime import run_collector_loop

logger = logging.getLogger("sentiment_collector")

FNG_URL = "https://api.alternative.me/fng/"
COINGECKO_TRENDING_URL = "https://api.coingecko.com/api/v3/search/trending"
REQUEST_TIMEOUT = 15
MAX_FNG_BACKFILL_DAYS = 365
TRENDING_COINS_LIMIT = 15  # CoinGecko отдаёт топ-15 трендовых монет
FNG_COVERAGE_TOLERANCE_DAYS = 5  # допуск «покрытие полное» при проверке backfill


def _fetch_fear_greed_sentiment(limit: int = 1) -> list[dict]:
    """
    Fear & Greed → normalized to [-1, +1].
    limit=1 returns latest, limit=N returns N days of history.
    """
    # Ретраи, 429 и мягкая деградация — в общем HTTP-слое (_http).
    payload = _http.get_json(
        FNG_URL,
        params={"limit": limit},
        timeout=REQUEST_TIMEOUT,
        label="Fear&Greed",
        log=logger,
    )
    if not payload:
        return []
    try:
        data = payload.get("data", [])
        results = []
        for item in data:
            raw = int(item["value"])
            ts_unix = int(item["timestamp"])
            ts = datetime.fromtimestamp(ts_unix, tz=UTC).replace(
                hour=12, minute=0, second=0, microsecond=0
            )
            normalized = (raw - 50) / 50.0
            results.append(
                {
                    "symbol": "GLOBAL",
                    "source": "fear_greed",
                    "sentiment_score": round(normalized, 4),
                    "raw_value": float(raw),
                    "volume_score": None,
                    "_timestamp": ts,
                }
            )
        return results
    except Exception as e:
        logger.warning("Fear&Greed parse failed: %s", e)
        return []


def _fetch_coingecko_trending() -> list[dict]:
    """
    CoinGecko trending coins → proxy для social attention.
    Монета в trending = повышенное внимание.
    """
    payload = _http.get_json(
        COINGECKO_TRENDING_URL,
        timeout=REQUEST_TIMEOUT,
        label="CoinGecko trending",
        log=logger,
    )
    if not payload:
        return []
    try:
        coins = payload.get("coins", [])
        results = []
        for item in coins[:TRENDING_COINS_LIMIT]:
            coin = item.get("item", {})
            symbol = coin.get("symbol", "").upper()
            score = coin.get("score", 0)
            # Trending = attention, not direction. Score 0=top trending.
            # Normalize: score 0 → volume 1.0, score 14 → volume 0.07
            vol = round(1.0 / (1 + score), 4)
            results.append(
                {
                    # BASE-тикер, как и у остальных источников: на чтении
                    # get_sentiment_df приводит 'BTC' → 'BTC/USDT'. Раньше
                    # писали 'BTCUSDT', и после приведения получалось
                    # 'BTCUSDT/USDT' — такой серии в unified нет, весь источник
                    # молча превращался в NaN-колонки.
                    "symbol": symbol,
                    "source": "cg_trending",
                    "sentiment_score": 0.0,  # trending is directionless
                    "raw_value": float(score),
                    "volume_score": vol,
                }
            )
        return results
    except Exception as e:
        logger.warning("CoinGecko trending parse failed: %s", e)
        return []


def collect_sentiment_snapshot():
    """Собрать sentiment из всех бесплатных источников и сохранить в DB."""
    from crypto_analysis.models import SentimentData

    now = datetime.now(UTC).replace(second=0, microsecond=0)
    objs = []

    # Fear & Greed (latest). Пишем с РОДНЫМ timestamp публикации (~12:00 UTC
    # соответствующих суток), а не с текущим временем: иначе одно и то же
    # дневное значение ложилось в БД каждые полчаса новой строкой.
    fng_list = _fetch_fear_greed_sentiment(limit=1)
    fng_ok = False
    if fng_list:
        item = fng_list[0]
        ts = item.pop("_timestamp")
        objs.append(SentimentData(timestamp=ts, **item))
        fng_ok = True
    time.sleep(1)

    # CoinGecko trending
    trending = _fetch_coingecko_trending()
    objs.extend(SentimentData(timestamp=now, **item) for item in trending)

    if not objs:
        logger.warning("No sentiment data collected.")
        return 0

    saved = bulk_save_with_fallback(SentimentData, objs, log=logger, label="Sentiment snapshot")
    logger.info("Sentiment snapshot: %d records (FnG=%s)", saved, "yes" if fng_ok else "no")
    return saved


def backfill_fear_greed():
    """
    Backfill пропущенных дней Fear & Greed Index.
    API alternative.me отдаёт до 2000 дней истории бесплатно.
    Каждый день — одно значение (публикуется ~12:00 UTC).
    """
    from django.db import close_old_connections

    from crypto_analysis.models import SentimentData

    close_old_connections()
    fng_qs = SentimentData.objects.filter(source="fear_greed", symbol="GLOBAL")
    unique_dates = fng_qs.values("timestamp__date").distinct().count()

    if unique_dates >= MAX_FNG_BACKFILL_DAYS - FNG_COVERAGE_TOLERANCE_DAYS:
        logger.info("FnG backfill: already have %d days of data, skipping", unique_dates)
        return 0

    if unique_dates > 0:
        oldest = fng_qs.order_by("timestamp").first()
        days_since_oldest = (datetime.now(UTC) - oldest.timestamp).days
        if (
            days_since_oldest >= MAX_FNG_BACKFILL_DAYS - FNG_COVERAGE_TOLERANCE_DAYS
            and unique_dates >= days_since_oldest - FNG_COVERAGE_TOLERANCE_DAYS
        ):
            logger.info(
                "FnG backfill: good coverage (%d dates over %d days)",
                unique_dates,
                days_since_oldest,
            )
            return 0

    days_to_fetch = MAX_FNG_BACKFILL_DAYS
    logger.info(
        "FnG backfill: have %d unique dates, fetching %d days of history",
        unique_dates,
        days_to_fetch,
    )

    fng_list = _fetch_fear_greed_sentiment(limit=days_to_fetch)
    if not fng_list:
        logger.warning("FnG backfill: API returned no data")
        return 0

    existing_dates = set(
        SentimentData.objects.filter(source="fear_greed", symbol="GLOBAL").values_list(
            "timestamp__date", flat=True
        )
    )

    objs = []
    for item in fng_list:
        ts = item.pop("_timestamp")
        if ts.date() in existing_dates:
            continue
        objs.append(SentimentData(timestamp=ts, **item))
        existing_dates.add(ts.date())

    if objs:
        saved = bulk_save_with_fallback(SentimentData, objs, log=logger, label="FnG backfill")
        logger.info("FnG backfill: +%d daily records created", saved)
        return saved

    logger.info("FnG backfill: no new records to create")
    return 0


def collect_sentiment_loop(interval_min: int = 30):
    """Бесконечный цикл сбора sentiment данных. При старте — backfill Fear & Greed."""
    run_collector_loop(
        collect_sentiment_snapshot,
        interval_min * 60,
        name="sentiment_collector",
        log=logger,
        warmup=backfill_fear_greed,
    )
