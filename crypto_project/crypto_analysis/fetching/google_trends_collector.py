"""
Google Trends collector через pytrends (бесплатно, без API-ключа).

Собирает retail-attention по ключевым словам:
  per-coin: "bitcoin", "ethereum", "solana", и т.д.
  макро:    "buy crypto", "crypto crash", "altcoin season"

Google Trends отдаёт 0..100 (скалированный относительно пика в выбранном окне).
Поэтому мы собираем:
  • daily 90d (детальные дневные значения)
  • weekly 5y (долгосрочный контекст)

pytrends не любит частые запросы: используем rate-limit 1 req / 10-15 sec.
Достаточно запускать 2–4 раза в день.
"""
import logging
import time
from datetime import datetime, timezone

logger = logging.getLogger("google_trends_collector")


def _patch_urllib3_retry_compat():
    """
    pytrends 4.9.2 передаёт в urllib3.util.Retry аргумент `method_whitelist`,
    который был удалён в urllib3 2.0+ (там только `allowed_methods`).
    Без этого патча collect_google_trends падает с TypeError на каждой итерации.
    Патч идемпотентен — повторные вызовы безопасны.
    """
    try:
        from urllib3.util.retry import Retry
    except ImportError:
        return

    if getattr(Retry.__init__, "_patched_pytrends_compat", False):
        return

    _orig_init = Retry.__init__

    def _patched_init(self, *args, **kwargs):
        if "method_whitelist" in kwargs and "allowed_methods" not in kwargs:
            kwargs["allowed_methods"] = kwargs.pop("method_whitelist")
        elif "method_whitelist" in kwargs:
            kwargs.pop("method_whitelist", None)
        return _orig_init(self, *args, **kwargs)

    _patched_init._patched_pytrends_compat = True
    Retry.__init__ = _patched_init


_patch_urllib3_retry_compat()

DEFAULT_KEYWORDS = [
    # per-coin
    "bitcoin", "ethereum", "solana", "cardano", "dogecoin",
    "ripple xrp", "binance coin", "polkadot",
    # retail sentiment proxies
    "buy crypto", "crypto crash", "altcoin season", "bitcoin halving",
    "crypto bull run", "crypto bear market",
]
BATCH_SIZE = 5  # pytrends лимит — 5 keywords за запрос
REQUEST_PAUSE_SEC = 12.0  # осторожно: Google банит за флуд


def _init_pytrends():
    """Лениво импортируем pytrends (необязательная зависимость)."""
    try:
        from pytrends.request import TrendReq
        return TrendReq(hl="en-US", tz=0, timeout=(10, 30), retries=2, backoff_factor=2)
    except ImportError:
        logger.error("pytrends not installed. Run: pip install pytrends")
        return None
    except Exception:
        logger.exception("Failed to init pytrends")
        return None


def _batch(lst, n):
    for i in range(0, len(lst), n):
        yield lst[i:i + n]


def _days_to_timeframe(days: int) -> str:
    """
    Google Trends в 2024+ вернул 400 на формат 'today 90-d'.
    Поддерживаемые форматы для исторического daily:
      - 'today 1-m' / 'today 3-m' / 'today 12-m' / 'today 5-y'
      - 'now 1-H' / 'now 4-H' / 'now 1-d' / 'now 7-d'
    Выбираем ближайший по размеру месячный bucket.
    """
    if days <= 7:
        return "now 7-d"
    if days <= 31:
        return "today 1-m"
    if days <= 93:
        return "today 3-m"
    if days <= 370:
        return "today 12-m"
    return "today 5-y"


def fetch_trends_daily(keywords: list[str], days: int = 90) -> int:
    """daily data за последние N дней."""
    pytrends = _init_pytrends()
    if not pytrends:
        return 0

    from crypto_analysis.models import GoogleTrendsData
    from django.db import close_old_connections

    timeframe = _days_to_timeframe(days)
    total = 0
    for batch in _batch(keywords, BATCH_SIZE):
        try:
            pytrends.build_payload(batch, cat=0, timeframe=timeframe, geo="")
            df = pytrends.interest_over_time()
        except Exception:
            logger.exception("pytrends daily fetch failed for %s (tf=%s)", batch, timeframe)
            time.sleep(REQUEST_PAUSE_SEC)
            continue

        if df is None or df.empty:
            time.sleep(REQUEST_PAUSE_SEC)
            continue

        objs = []
        for ts_idx, row in df.iterrows():
            ts = ts_idx.to_pydatetime()
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
            for kw in batch:
                if kw in df.columns:
                    val = row.get(kw)
                    if val is None:
                        continue
                    try:
                        objs.append(GoogleTrendsData(
                            keyword=kw,
                            region="",
                            timestamp=ts,
                            interval="daily",
                            interest_value=float(val),
                        ))
                    except Exception:
                        continue

        if objs:
            close_old_connections()
            GoogleTrendsData.objects.bulk_create(objs, ignore_conflicts=True)
            total += len(objs)
            logger.info("GoogleTrends daily: +%d rows for %s", len(objs), batch)

        time.sleep(REQUEST_PAUSE_SEC)

    return total


def fetch_trends_weekly(keywords: list[str], years: int = 5) -> int:
    """weekly data за N лет (long-term context)."""
    pytrends = _init_pytrends()
    if not pytrends:
        return 0

    from crypto_analysis.models import GoogleTrendsData
    from django.db import close_old_connections

    total = 0
    for batch in _batch(keywords, BATCH_SIZE):
        try:
            pytrends.build_payload(batch, cat=0, timeframe=f"today {years}-y", geo="")
            df = pytrends.interest_over_time()
        except Exception:
            logger.exception("pytrends weekly fetch failed for %s", batch)
            time.sleep(REQUEST_PAUSE_SEC)
            continue

        if df is None or df.empty:
            time.sleep(REQUEST_PAUSE_SEC)
            continue

        objs = []
        for ts_idx, row in df.iterrows():
            ts = ts_idx.to_pydatetime()
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
            for kw in batch:
                if kw in df.columns:
                    val = row.get(kw)
                    if val is None:
                        continue
                    try:
                        objs.append(GoogleTrendsData(
                            keyword=kw,
                            region="",
                            timestamp=ts,
                            interval="weekly",
                            interest_value=float(val),
                        ))
                    except Exception:
                        continue

        if objs:
            close_old_connections()
            GoogleTrendsData.objects.bulk_create(objs, ignore_conflicts=True)
            total += len(objs)
            logger.info("GoogleTrends weekly: +%d rows for %s", len(objs), batch)

        time.sleep(REQUEST_PAUSE_SEC)

    return total


def collect_trends_once(
    keywords: list[str] | None = None,
    include_weekly: bool = False,
) -> int:
    kws = keywords or DEFAULT_KEYWORDS
    logger.info("GoogleTrends collection start: %d keywords", len(kws))
    total = fetch_trends_daily(kws, days=90)
    if include_weekly:
        total += fetch_trends_weekly(kws, years=5)
    logger.info("GoogleTrends collection done: %d total rows", total)
    return total


def collect_trends_loop(
    keywords: list[str] | None = None,
    interval_hours: int = 6,
):
    """
    Цикл. Google Trends агрессивно банит при частых запросах —
    по умолчанию раз в 6 часов. Weekly делаем раз в неделю.
    """
    logger.info("GoogleTrends loop started (interval=%dh)", interval_hours)
    counter = 0
    while True:
        try:
            include_weekly = (counter % 28 == 0)  # раз в неделю при 6h interval
            collect_trends_once(keywords, include_weekly=include_weekly)
            counter += 1
        except Exception:
            logger.exception("GoogleTrends cycle error")
        time.sleep(interval_hours * 3600)
