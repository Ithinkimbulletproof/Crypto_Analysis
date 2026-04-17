"""
CoinMetrics Community API collector — on-chain фундамент (Фаза 2.1e).

Free, без API-ключа, без регистрации. Community tier покрывает основные
on-chain метрики для BTC и ETH с историей от Genesis.

Эндпоинт:
    https://community-api.coinmetrics.io/v4/timeseries/asset-metrics
        ?assets=btc,eth
        &metrics=CapMVRVCur,CapMrktCurUSD,CapRealUSD,AdrActCnt,AdrBalUSD10MCnt,TxCnt,...
        &frequency=1d
        &start_time=YYYY-MM-DD
        &end_time=YYYY-MM-DD
        &page_size=10000

Что тянем (только то, что подтверждено community-уровнем):
    CapMVRVCur          — MVRV (Market Value / Realized Value)
    CapMrktCurUSD       — Market Cap current (для NUPL / sanity)
    CapRealUSD          — Realized Cap (для NUPL)
    AdrActCnt           — Active addresses per day
    AdrBalUSD1MCnt      — Addresses with balance >= $1M
    AdrBalUSD10MCnt     — Addresses with balance >= $10M (whale proxy)
    TxCnt               — Transactions per day
    TxTfrValAdjUSD      — Adjusted transfer value USD
    FlowInExNtv         — Exchange inflow (native) — если доступно
    FlowOutExNtv        — Exchange outflow (native) — если доступно
    PriceUSD            — Reference price (на всякий случай, для cross-check)

Derived (пишется тоже, чтобы не считать каждый раз в feature engineering):
    NUPL = 1 - 1/MVRV

Всё пишется в OnchainData(symbol, source='coinmetrics_community',
                          metric_name=<name>, timestamp=<daily UTC>, value=<float>).

Rate limits community: ~10 req/sec, 1000 req/day. Мы делаем 1-2 req/day на
backfill + 1 req/day на refresh, не рискуем.

Модель OnchainData уже универсальна (symbol, source, metric_name, value),
миграции не нужны.
"""
from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta, timezone
from typing import Iterable

import requests
from requests.adapters import HTTPAdapter

try:
    from urllib3.util.retry import Retry
except ImportError:
    Retry = None  # type: ignore

logger = logging.getLogger("coinmetrics_collector")

CM_BASE = "https://community-api.coinmetrics.io/v4"
REQUEST_TIMEOUT = 45
REQUEST_PAUSE = 3.0
SOURCE = "coinmetrics_community"


def _build_session() -> requests.Session:
    """
    Сессия с HTTP-retry на 5xx и force-close connection'ов —
    CoinMetrics community обрывает keep-alive соединения.
    """
    s = requests.Session()
    if Retry is not None:
        retry = Retry(
            total=4, backoff_factor=2.0,
            status_forcelist=[500, 502, 503, 504],
            allowed_methods=frozenset(["GET"]),
            raise_on_status=False,
        )
        adapter = HTTPAdapter(max_retries=retry, pool_connections=4, pool_maxsize=4)
        s.mount("https://", adapter)
        s.mount("http://", adapter)
    s.headers.update({
        "User-Agent":  "Mozilla/5.0 (compatible; CryptoAnalysis/1.0)",
        "Accept":      "application/json",
        "Connection":  "close",  # избегаем aborted keep-alive
    })
    return s


_SESSION = _build_session()

# Asset → upper-case symbol, как мы сохраняем в OnchainData.
ASSETS: dict[str, str] = {
    "btc": "BTC",
    "eth": "ETH",
}

# Метрики для community tier (проверено экспериментально 17.04.2026).
# Остальные (CapRealUSD, AdrBalUSD10MCnt, TxTfrValAdjUSD и т.д.) требуют Pro — исключены.
#
# Запрашиваем МЕТРИКИ ПО ОДНОЙ: CoinMetrics при одной forbidden метрике в
# batch-запросе возвращает 403 на весь запрос и теряет данные для остальных.
# Per-metric запросы надёжнее: не доступна → skip, остальные собираются.
METRICS: list[str] = [
    "CapMVRVCur",       # MVRV = Market Cap / Realized Cap (ключевой bottom/top indicator)
    "CapMrktCurUSD",    # Market Cap (для валидации и NUPL если realized когда-то откроют)
    "AdrActCnt",        # Active addresses per day (network health proxy)
    "TxCnt",            # Transactions per day (network usage)
    "FlowInExNtv",      # Exchange inflow (native units) — sell pressure
    "FlowOutExNtv",     # Exchange outflow (native units) — accumulation signal
    "PriceUSD",         # Reference price (для cross-check против наших MarketData)
]

BACKFILL_DAYS_DEFAULT = 365 * 3  # 3 года истории по умолчанию
BACKFILL_THRESHOLD_ROWS = 30     # если меньше — считаем что backfill не сделан


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------

def _get_json(url: str, params: dict | None = None, max_retries: int = 4) -> dict | None:
    """Robust GET с ретраями при 429 / сетевых ошибках + force-close connection."""
    for attempt in range(1, max_retries + 1):
        try:
            resp = _SESSION.get(url, params=params, timeout=REQUEST_TIMEOUT)
            if resp.status_code == 429:
                backoff = 30 * attempt
                logger.warning(
                    "CoinMetrics 429 on %s (attempt %d/%d), sleep %ds",
                    url, attempt, max_retries, backoff,
                )
                time.sleep(backoff)
                continue
            if resp.status_code == 403:
                # Метрика недоступна в community — не retry, пусть caller пропустит.
                return {"_forbidden": True}
            if resp.status_code == 400:
                logger.warning(
                    "CoinMetrics 400 on %s params=%s: %s",
                    url, params, resp.text[:300],
                )
                return None
            resp.raise_for_status()
            return resp.json()
        except requests.exceptions.RequestException as e:
            logger.warning(
                "GET %s failed (attempt %d/%d): %s",
                url, attempt, max_retries, e,
            )
            time.sleep(3 * attempt)
        except Exception:
            logger.exception("GET %s unexpected error", url)
            return None
    logger.error("GET %s: all %d retries exhausted", url, max_retries)
    return None


# ---------------------------------------------------------------------------
# Core
# ---------------------------------------------------------------------------

def _parse_datetime(s: str) -> datetime | None:
    """CoinMetrics timestamps — ISO 8601 UTC, '2024-01-01T00:00:00.000000000Z'."""
    if not s:
        return None
    # trim sub-seconds + 'Z' → aware datetime
    try:
        # "2024-01-01T00:00:00.000000000Z" -> "2024-01-01T00:00:00+00:00"
        s = s.replace("Z", "+00:00")
        # python's fromisoformat не любит 9 sub-seconds → обрежем до 6
        if "." in s:
            head, rest = s.split(".", 1)
            frac, tz = rest.split("+", 1) if "+" in rest else (rest, "")
            frac = frac[:6]  # microseconds
            s = f"{head}.{frac}+{tz}" if tz else f"{head}.{frac}"
        return datetime.fromisoformat(s)
    except Exception:
        try:
            return datetime.strptime(s[:10], "%Y-%m-%d").replace(tzinfo=timezone.utc)
        except Exception:
            return None


def _to_float(v) -> float | None:
    if v is None or v == "":
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _fetch_single_metric(
    asset: str,
    metric: str,
    start: datetime,
    end: datetime,
) -> list[dict]:
    """
    Запрос к CoinMetrics timeseries для ОДНОЙ метрики по ОДНОМУ asset.
    Возвращает [{'asset', 'time', '<metric>': <value>}, ...].

    Per-metric запросы надёжнее batch'а: если метрика недоступна в community,
    получим None для неё, но остальные метрики соберутся нормально.
    """
    params = {
        "assets": asset,
        "metrics": metric,
        "frequency": "1d",
        "start_time": start.strftime("%Y-%m-%d"),
        "end_time":   end.strftime("%Y-%m-%d"),
        "page_size":  10000,
    }
    url = f"{CM_BASE}/timeseries/asset-metrics"

    all_rows: list[dict] = []
    next_url: str | None = url
    next_params: dict | None = params
    pages = 0

    while next_url and pages < 10:
        data = _get_json(next_url, params=next_params)
        if not data:
            break
        if data.get("_forbidden"):
            # Метрика недоступна для этого asset — тихо выходим.
            return []
        if "data" not in data:
            break
        all_rows.extend(data["data"])
        next_url = data.get("next_page_url")
        next_params = None
        pages += 1
        time.sleep(REQUEST_PAUSE)

    return all_rows


def _fetch_asset_metrics(
    asset: str,
    metrics: list[str],
    start: datetime,
    end: datetime,
) -> list[dict]:
    """
    Тянет все метрики для asset — каждую отдельно, merge'ит по timestamp.
    Возвращает список точек вида {'asset', 'time', 'CapMVRVCur': ..., ...}.
    """
    merged: dict[str, dict] = {}
    fetched_metrics: set[str] = set()

    for metric in metrics:
        rows = _fetch_single_metric(asset, metric, start, end)
        if not rows:
            logger.debug(
                "CoinMetrics %s/%s: empty (not in tier or no data)", asset, metric,
            )
            continue
        fetched_metrics.add(metric)
        for r in rows:
            t = r.get("time")
            if not t:
                continue
            entry = merged.setdefault(t, {"asset": r.get("asset", asset), "time": t})
            v = r.get(metric)
            if v is not None:
                entry[metric] = v

    logger.info(
        "CoinMetrics %s: fetched %d/%d metrics (%s), %d daily points",
        asset, len(fetched_metrics), len(metrics),
        sorted(fetched_metrics), len(merged),
    )
    return list(merged.values())


def _rows_to_onchain_objs(asset: str, rows: list[dict]):
    """Превращает CoinMetrics rows в список OnchainData-объектов."""
    from crypto_analysis.models import OnchainData

    symbol = ASSETS.get(asset.lower(), asset.upper())
    objs: list[OnchainData] = []

    for r in rows:
        ts = _parse_datetime(r.get("time") or "")
        if ts is None:
            continue
        ts = ts.replace(hour=0, minute=0, second=0, microsecond=0)

        mvrv_val = _to_float(r.get("CapMVRVCur"))

        # derived NUPL = 1 - 1/MVRV (точное математическое тождество:
        # NUPL = (MarketCap - RealizedCap) / MarketCap = 1 - RealizedCap/MarketCap = 1 - 1/MVRV).
        # CapRealUSD недоступен в community, но MVRV достаточно.
        nupl = None
        if mvrv_val and mvrv_val > 0:
            nupl = 1.0 - 1.0 / mvrv_val

        for metric_key in METRICS:
            val = _to_float(r.get(metric_key))
            if val is None:
                continue
            objs.append(OnchainData(
                symbol=symbol,
                timestamp=ts,
                source=SOURCE,
                metric_name=metric_key,
                value=val,
            ))

        if nupl is not None:
            objs.append(OnchainData(
                symbol=symbol,
                timestamp=ts,
                source=SOURCE,
                metric_name="NUPL",
                value=nupl,
            ))

    return objs


def _save_objs(objs) -> int:
    """bulk_create с ignore_conflicts (уникальность по symbol+timestamp+source+metric_name)."""
    if not objs:
        return 0
    from crypto_analysis.models import OnchainData
    from django.db import close_old_connections

    close_old_connections()
    try:
        OnchainData.objects.bulk_create(objs, ignore_conflicts=True, batch_size=1000)
        return len(objs)
    except Exception:
        logger.exception("OnchainData bulk_create failed (coinmetrics)")
        return 0


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def backfill_history(days: int = BACKFILL_DAYS_DEFAULT) -> int:
    """
    Backfill всех метрик за N дней по BTC/ETH. Идемпотентен: уникальный
    ключ OnchainData блокирует дубли, делаем ignore_conflicts.

    Если в БД уже >= BACKFILL_THRESHOLD_ROWS записей для asset+metric —
    пропускаем (чтобы не гонять при каждом перезапуске весь исторический
    объём). Принудительный перезапрос — force=True.
    """
    from crypto_analysis.models import OnchainData

    end = datetime.now(timezone.utc)
    start = end - timedelta(days=days)

    total = 0
    for asset in ASSETS:
        existing = OnchainData.objects.filter(
            symbol=ASSETS[asset], source=SOURCE,
        ).count()
        if existing >= BACKFILL_THRESHOLD_ROWS * len(METRICS):
            logger.info(
                "CoinMetrics backfill %s: %d rows already present, skipping",
                asset, existing,
            )
            continue

        logger.info(
            "CoinMetrics backfill %s: %d days (%s → %s)",
            asset, days, start.date(), end.date(),
        )
        rows = _fetch_asset_metrics(asset, METRICS, start, end)
        if not rows:
            logger.warning("CoinMetrics backfill %s: no data returned", asset)
            continue
        objs = _rows_to_onchain_objs(asset, rows)
        n = _save_objs(objs)
        total += n
        logger.info("CoinMetrics backfill %s: wrote %d on-chain rows", asset, n)

    return total


def refresh_latest(days: int = 7) -> int:
    """
    Короткий дневной refresh: забираем последние N дней (перекрытие, чтобы
    поймать задержки публикации метрик). Идемпотентен.
    """
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=max(days, 2))

    total = 0
    for asset in ASSETS:
        rows = _fetch_asset_metrics(asset, METRICS, start, end)
        if not rows:
            continue
        objs = _rows_to_onchain_objs(asset, rows)
        total += _save_objs(objs)

    logger.info("CoinMetrics refresh: wrote %d rows (last %dd)", total, days)
    return total


def collect_coinmetrics_loop(interval_hours: int = 6, backfill_on_start: bool = True):
    """Основной фоновой цикл для watchdog."""
    logger.info(
        "CoinMetrics Community loop start (assets=%s, metrics=%d, interval=%dh)",
        list(ASSETS.keys()), len(METRICS), interval_hours,
    )
    if backfill_on_start:
        try:
            backfill_history()
        except Exception:
            logger.exception("CoinMetrics backfill on startup failed (continuing loop)")

    sleep_sec = max(interval_hours, 1) * 3600
    while True:
        try:
            refresh_latest(days=7)
        except Exception:
            logger.exception("CoinMetrics refresh cycle error")
        time.sleep(sleep_sec)
