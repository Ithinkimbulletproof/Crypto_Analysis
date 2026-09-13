"""
Сбор сырых крипто-заголовков из бесплатных RSS-источников.

Источники (см. RSS_SOURCES ниже):
- CoinTelegraph (cointelegraph.com/rss)
- Decrypt (decrypt.co/feed)
- Bitcoin.com News (news.bitcoin.com/feed)

Заголовки хранятся сырыми в NewsHeadline для последующего FinBERT NLP анализа
(см. news_analyzer). Детекция упомянутых символов — keyword match по тикерам и
названиям, общий для коллектора и анализатора (см. symbol_keywords).
"""

import logging
import re
import time
from calendar import timegm
from datetime import UTC, datetime, timedelta
from email.utils import parsedate_to_datetime

import feedparser

from crypto_analysis.fetching import _http
from crypto_analysis.fetching._db import bulk_save_with_fallback
from crypto_analysis.fetching.collector_runtime import run_collector_loop
from crypto_analysis.fetching.symbol_keywords import detect_symbols

logger = logging.getLogger("news_collector")

RSS_SOURCES = {
    "cointelegraph": "https://cointelegraph.com/rss",
    "decrypt": "https://decrypt.co/feed",
    "news_bitcoin": "https://news.bitcoin.com/feed/",
}

REQUEST_TIMEOUT = 20
MAX_AGE_DAYS = 7
RSS_USER_AGENT = "Mozilla/5.0 (CryptoAnalysis RSS Bot)"

# Ошибки разбора даты — это ошибки ДАННЫХ источника; всё остальное (опечатка в
# имени поля, отсутствующая зависимость) должно всплывать, а не глушиться.
_DATE_PARSE_ERRORS = (ValueError, TypeError, OverflowError, AttributeError)


def _parse_published(entry) -> datetime | None:
    """Extract published datetime from RSS entry."""
    for field in ("published_parsed", "updated_parsed"):
        parsed = entry.get(field)
        if parsed:
            try:
                return datetime.fromtimestamp(timegm(parsed), tz=UTC)
            except _DATE_PARSE_ERRORS:
                pass

    for field in ("published", "updated"):
        raw = entry.get(field)
        if raw:
            try:
                return parsedate_to_datetime(raw).astimezone(UTC)
            except _DATE_PARSE_ERRORS:
                pass
            try:
                from dateutil.parser import parse as dateutil_parse

                return dateutil_parse(raw).astimezone(UTC)
            except _DATE_PARSE_ERRORS:
                pass

    logger.debug("Не удалось разобрать дату публикации у entry %s", entry.get("link"))
    return None


def _get_summary(entry) -> str:
    """Extract short summary, strip HTML tags."""
    raw = entry.get("summary", "") or entry.get("description", "") or ""
    clean = re.sub(r"<[^>]+>", "", raw).strip()
    return clean[:500] if clean else ""


def fetch_rss_headlines(source_name: str, feed_url: str) -> list[dict]:
    """Fetch and parse one RSS feed. Returns list of headline dicts."""
    # RSS — это текст, не JSON: общий слой отдаёт тело и сам логирует отказ.
    raw = _http.get_text(
        feed_url,
        timeout=REQUEST_TIMEOUT,
        headers={"User-Agent": RSS_USER_AGENT},
        label=f"RSS {source_name}",
        log=logger,
    )
    if raw is None:
        return []

    try:
        feed = feedparser.parse(raw)
        if feed.bozo and not feed.entries:
            logger.warning("RSS %s: parse error: %s", source_name, feed.bozo_exception)
            return []
    except Exception as e:
        logger.warning("RSS %s: parse failed: %s", source_name, e)
        return []

    cutoff = datetime.now(UTC) - timedelta(days=MAX_AGE_DAYS)
    results = []

    for entry in feed.entries:
        title = entry.get("title", "").strip()
        link = entry.get("link", "").strip()
        if not title or not link:
            continue

        pub_dt = _parse_published(entry)
        if not pub_dt:
            pub_dt = datetime.now(UTC)

        if pub_dt < cutoff:
            continue

        results.append(
            {
                "source": source_name,
                "published_at": pub_dt,
                "title": title,
                "url": link[:500],
                "summary": _get_summary(entry),
                "symbols_mentioned": detect_symbols(title),
            }
        )

    return results


def collect_news_snapshot():
    """Collect headlines from all RSS sources and save new ones to DB."""
    from django.db import close_old_connections

    from crypto_analysis.models import NewsHeadline

    all_headlines = []
    for source_name, feed_url in RSS_SOURCES.items():
        t0 = time.time()
        headlines = fetch_rss_headlines(source_name, feed_url)
        elapsed = time.time() - t0
        all_headlines.extend(headlines)
        logger.info("RSS %s: %d entries (%.1fs)", source_name, len(headlines), elapsed)
        time.sleep(1)

    if not all_headlines:
        logger.warning("No headlines collected from any source.")
        return 0

    close_old_connections()
    existing_urls = set(
        NewsHeadline.objects.filter(
            published_at__gte=datetime.now(UTC) - timedelta(days=MAX_AGE_DAYS)
        ).values_list("url", flat=True)
    )

    new_objs = []
    for h in all_headlines:
        if h["url"] not in existing_urls:
            new_objs.append(NewsHeadline(**h))
            existing_urls.add(h["url"])

    saved = bulk_save_with_fallback(NewsHeadline, new_objs, log=logger, label="NewsHeadline")

    logger.info(
        "News collected: %d new / %d total from %d sources",
        saved,
        len(all_headlines),
        len(RSS_SOURCES),
    )
    return saved


def collect_news_loop(interval_min: int = 15):
    """Infinite loop: collect news headlines every N minutes."""
    logger.info("News sources: %s", ", ".join(RSS_SOURCES.keys()))
    run_collector_loop(
        collect_news_snapshot,
        interval_min * 60,
        name="news_collector",
        log=logger,
    )
