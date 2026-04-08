"""
Сбор сырых крипто-заголовков из бесплатных RSS-источников.

Источники:
- CoinTelegraph (cointelegraph.com/rss)
- CoinDesk (coindesk.com)
- CryptoSlate (cryptoslate.com/feed)
- Decrypt (decrypt.co/feed)
- Bitcoin Magazine (bitcoinmagazine.com/feed)
- The Block (theblock.co/rss.xml)

Заголовки хранятся сырыми в NewsHeadline для будущего FinBERT NLP анализа.
Детекция упомянутых символов — простой keyword match по тикерам и названиям.
"""
import logging
import re
import time
from datetime import datetime, timezone, timedelta
from email.utils import parsedate_to_datetime

import feedparser

logger = logging.getLogger("news_collector")

RSS_SOURCES = {
    "cointelegraph": "https://cointelegraph.com/rss",
    "cryptoslate": "https://cryptoslate.com/feed/",
    "decrypt": "https://decrypt.co/feed",
    "bitcoinmag": "https://bitcoinmagazine.com/feed",
    "theblock": "https://www.theblock.co/rss.xml",
}

SYMBOL_KEYWORDS = {
    "BTC": ["bitcoin", "btc", "saylor", "microstrategy"],
    "ETH": ["ethereum", "eth", "vitalik"],
    "SOL": ["solana", "sol"],
    "BNB": ["binance", "bnb"],
    "XRP": ["xrp", "ripple"],
    "ADA": ["cardano", "ada"],
    "DOGE": ["dogecoin", "doge"],
    "DOT": ["polkadot", "dot"],
    "AVAX": ["avalanche", "avax"],
    "LINK": ["chainlink", "link"],
    "NEAR": ["near protocol", "near"],
    "SUI": ["sui"],
    "APT": ["aptos", "apt"],
    "TON": ["toncoin", "ton"],
    "INJ": ["injective", "inj"],
    "SEI": ["sei"],
    "TIA": ["celestia", "tia"],
    "JUP": ["jupiter", "jup"],
    "ATOM": ["cosmos", "atom"],
    "UNI": ["uniswap", "uni"],
    "RUNE": ["thorchain", "rune"],
}

REQUEST_TIMEOUT = 20
MAX_AGE_DAYS = 7


def _detect_symbols(text: str) -> str:
    """Simple keyword detection of crypto symbols in text."""
    text_lower = text.lower()
    found = []
    for symbol, keywords in SYMBOL_KEYWORDS.items():
        for kw in keywords:
            if re.search(r'\b' + re.escape(kw) + r'\b', text_lower):
                found.append(symbol)
                break
    return ",".join(sorted(set(found)))


def _parse_published(entry) -> datetime | None:
    """Extract published datetime from RSS entry."""
    for field in ("published_parsed", "updated_parsed"):
        parsed = entry.get(field)
        if parsed:
            try:
                from calendar import timegm
                return datetime.fromtimestamp(timegm(parsed), tz=timezone.utc)
            except Exception:
                pass

    for field in ("published", "updated"):
        raw = entry.get(field)
        if raw:
            try:
                return parsedate_to_datetime(raw).astimezone(timezone.utc)
            except Exception:
                pass
            try:
                from dateutil.parser import parse as dateutil_parse
                return dateutil_parse(raw).astimezone(timezone.utc)
            except Exception:
                pass

    return None


def _get_summary(entry) -> str:
    """Extract short summary, strip HTML tags."""
    raw = entry.get("summary", "") or entry.get("description", "") or ""
    clean = re.sub(r'<[^>]+>', '', raw).strip()
    return clean[:500] if clean else ""


def fetch_rss_headlines(source_name: str, feed_url: str) -> list[dict]:
    """Fetch and parse one RSS feed. Returns list of headline dicts."""
    try:
        feed = feedparser.parse(feed_url)
        if feed.bozo and not feed.entries:
            logger.warning("RSS %s: parse error: %s", source_name, feed.bozo_exception)
            return []
    except Exception as e:
        logger.warning("RSS %s: fetch failed: %s", source_name, e)
        return []

    cutoff = datetime.now(timezone.utc) - timedelta(days=MAX_AGE_DAYS)
    results = []

    for entry in feed.entries:
        title = entry.get("title", "").strip()
        link = entry.get("link", "").strip()
        if not title or not link:
            continue

        pub_dt = _parse_published(entry)
        if not pub_dt:
            pub_dt = datetime.now(timezone.utc)

        if pub_dt < cutoff:
            continue

        results.append({
            "source": source_name,
            "published_at": pub_dt,
            "title": title,
            "url": link[:500],
            "summary": _get_summary(entry),
            "symbols_mentioned": _detect_symbols(title),
        })

    return results


def collect_news_snapshot():
    """Collect headlines from all RSS sources and save new ones to DB."""
    from crypto_analysis.models import NewsHeadline
    from django.db import close_old_connections

    all_headlines = []
    for source_name, feed_url in RSS_SOURCES.items():
        headlines = fetch_rss_headlines(source_name, feed_url)
        all_headlines.extend(headlines)
        logger.debug("RSS %s: %d entries parsed", source_name, len(headlines))
        time.sleep(1)

    if not all_headlines:
        logger.warning("No headlines collected from any source.")
        return 0

    close_old_connections()
    existing_urls = set(
        NewsHeadline.objects.filter(
            published_at__gte=datetime.now(timezone.utc) - timedelta(days=MAX_AGE_DAYS)
        ).values_list("url", flat=True)
    )

    new_objs = []
    for h in all_headlines:
        if h["url"] not in existing_urls:
            new_objs.append(NewsHeadline(**h))
            existing_urls.add(h["url"])

    if new_objs:
        NewsHeadline.objects.bulk_create(new_objs, ignore_conflicts=True)

    logger.info(
        "News collected: %d new / %d total from %d sources",
        len(new_objs), len(all_headlines), len(RSS_SOURCES),
    )
    return len(new_objs)


def collect_news_loop(interval_min: int = 15):
    """Infinite loop: collect news headlines every N minutes."""
    logger.info("Starting news collector loop (interval=%d min).", interval_min)
    while True:
        try:
            collect_news_snapshot()
        except Exception:
            logger.exception("News collection error")
        time.sleep(interval_min * 60)
