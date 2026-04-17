"""
CoinGecko historical market_chart collector (Фаза 2.1e).

`coingecko_volume_collector` уже тянет `/coins/{id}/market_chart` для raw
volume, но записывает его в `CoinGeckoAdjustedVolume` (wash-volume filter).

Этот модуль делает параллельный job — пишет daily историю **market_cap**
и **price** и **total_volume** в универсальную схему `OnchainData`, чтобы
feature engineer мог использовать эти ряды как on-chain / macro фичи
(например, per-coin mcap dominance, volume trend, volume volatility).

Endpoint:
    GET /coins/{id}/market_chart?vs_currency=usd&days=N&interval=daily

Ответ (all three arrays aligned by timestamp):
    {
      "prices":        [[ts_ms, price], ...],
      "market_caps":   [[ts_ms, mcap], ...],
      "total_volumes": [[ts_ms, vol], ...]
    }

Что пишем в OnchainData:
    symbol='<BASE>' (BTC, ETH, …), source='coingecko_history',
      metric_name='price_usd'           → daily close price
      metric_name='market_cap_usd'      → daily market cap
      metric_name='total_volume_usd'    → daily total volume

Для экономии API: если в БД уже есть последние 300+ дней по монете — skip
backfill, только refresh последние 7 дней.

Rate limit public CoinGecko: ~30 req/min. Для 21 монеты backfill = 21 req,
refresh = 21 req. Паузы 6.5s как в volume-collector'е (мы знаем что на
free tier 429 — больная тема).
"""
from __future__ import annotations

import logging
import time
from datetime import datetime, timezone

import requests
from requests.adapters import HTTPAdapter

try:
    from urllib3.util.retry import Retry
except ImportError:
    Retry = None  # type: ignore

logger = logging.getLogger("coingecko_history_collector")

CG_BASE = "https://api.coingecko.com/api/v3"
REQUEST_TIMEOUT = 30
REQUEST_PAUSE = 6.5
SOURCE = "coingecko_history"


def _build_session() -> requests.Session:
    s = requests.Session()
    if Retry is not None:
        retry = Retry(
            total=3, backoff_factor=2.0,
            status_forcelist=[500, 502, 503, 504],
            allowed_methods=frozenset(["GET"]),
            raise_on_status=False,
        )
        s.mount("https://", HTTPAdapter(max_retries=retry, pool_connections=4, pool_maxsize=4))
    s.headers.update({
        "User-Agent":  "Mozilla/5.0 (compatible; CryptoAnalysis/1.0)",
        "Accept":      "application/json",
        "Connection":  "close",
    })
    return s


_SESSION = _build_session()

# Короткий симвовол-сайд (BASE → CoinGecko id). Дублируем список из
# coingecko_volume_collector, но с симметричной записью по BASE-символу,
# чтобы в OnchainData.symbol попадал 'BTC', не 'BTC/USDT'.
BASE_TO_CG_ID: dict[str, str] = {
    "BTC":  "bitcoin",
    "ETH":  "ethereum",
    "TON":  "the-open-network",
    "JUP":  "jupiter-exchange-solana",
    "BNB":  "binancecoin",
    "SOL":  "solana",
    "NEAR": "near",
    "DOGE": "dogecoin",
    "SUI":  "sui",
    "APT":  "aptos",
    "AVAX": "avalanche-2",
    "TIA":  "celestia",
    "SEI":  "sei-network",
    "XRP":  "ripple",
    "ADA":  "cardano",
    "DOT":  "polkadot",
    "LINK": "chainlink",
    "INJ":  "injective-protocol",
    "RUNE": "thorchain",
    "ATOM": "cosmos",
    "UNI":  "uniswap",
}

BACKFILL_DAYS = 365
BACKFILL_THRESHOLD_DAYS_PRESENT = 300  # если в БД уже >= N daily точек — не бэкфиллим


# ---------------------------------------------------------------------------
# HTTP (повторяет паттерн из volume-коллектора: robust retry на 429)
# ---------------------------------------------------------------------------

def _get_json(url: str, params: dict | None = None, max_retries: int = 3):
    for attempt in range(1, max_retries + 1):
        try:
            resp = _SESSION.get(url, params=params, timeout=REQUEST_TIMEOUT)
            if resp.status_code == 429:
                backoff = 60 * attempt
                logger.warning(
                    "CoinGecko 429 on %s (attempt %d/%d), sleep %ds",
                    url, attempt, max_retries, backoff,
                )
                time.sleep(backoff)
                continue
            resp.raise_for_status()
            return resp.json()
        except requests.exceptions.RequestException as e:
            logger.warning(
                "GET %s failed (attempt %d/%d): %s",
                url, attempt, max_retries, e,
            )
            time.sleep(5 * attempt)
        except Exception:
            logger.exception("GET %s unexpected error", url)
            return None
    return None


# ---------------------------------------------------------------------------
# Core
# ---------------------------------------------------------------------------

def _save_objs(objs: list) -> int:
    if not objs:
        return 0
    from crypto_analysis.models import OnchainData
    from django.db import close_old_connections

    close_old_connections()
    try:
        OnchainData.objects.bulk_create(objs, ignore_conflicts=True, batch_size=2000)
        return len(objs)
    except Exception:
        logger.exception("OnchainData bulk_create failed (coingecko_history)")
        return 0


def _fetch_market_chart(cg_id: str, days: int) -> list:
    """Возвращает список OnchainData-объектов для одной монеты."""
    from crypto_analysis.models import OnchainData

    data = _get_json(
        f"{CG_BASE}/coins/{cg_id}/market_chart",
        params={"vs_currency": "usd", "days": days, "interval": "daily"},
    )
    time.sleep(REQUEST_PAUSE)
    if not data:
        return []

    base = None
    for k, v in BASE_TO_CG_ID.items():
        if v == cg_id:
            base = k
            break
    if base is None:
        logger.warning("Unknown CoinGecko id: %s", cg_id)
        return []

    prices  = data.get("prices")        or []
    caps    = data.get("market_caps")   or []
    volumes = data.get("total_volumes") or []

    # Выстраиваем по timestamp_ms
    by_ts: dict[int, dict[str, float]] = {}
    for ts_ms, v in prices:
        by_ts.setdefault(int(ts_ms), {})["price_usd"] = float(v)
    for ts_ms, v in caps:
        by_ts.setdefault(int(ts_ms), {})["market_cap_usd"] = float(v)
    for ts_ms, v in volumes:
        by_ts.setdefault(int(ts_ms), {})["total_volume_usd"] = float(v)

    objs: list = []
    for ts_ms, metrics in by_ts.items():
        ts = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).replace(
            hour=0, minute=0, second=0, microsecond=0,
        )
        for metric_name, val in metrics.items():
            if val is None:
                continue
            objs.append(OnchainData(
                symbol=base, timestamp=ts,
                source=SOURCE, metric_name=metric_name, value=val,
            ))
    return objs


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def backfill_history(days: int = BACKFILL_DAYS, coins: dict[str, str] | None = None) -> int:
    """Раз-в-старт backfill для всех монет из BASE_TO_CG_ID."""
    from crypto_analysis.models import OnchainData

    coins = coins or BASE_TO_CG_ID
    total = 0

    for base, cg_id in coins.items():
        existing = OnchainData.objects.filter(
            symbol=base, source=SOURCE, metric_name="price_usd",
        ).count()
        if existing >= BACKFILL_THRESHOLD_DAYS_PRESENT:
            logger.info(
                "CoinGecko history %s: %d daily price points already, skipping",
                base, existing,
            )
            continue

        logger.info("CoinGecko history backfill %s (%s) for %d days", base, cg_id, days)
        objs = _fetch_market_chart(cg_id, days)
        n = _save_objs(objs)
        total += n
        logger.info("CoinGecko history %s: wrote %d rows", base, n)

    return total


def refresh_latest(days: int = 7) -> int:
    """Короткий daily refresh: последние 7 дней × 21 монета × 3 метрики."""
    total = 0
    for base, cg_id in BASE_TO_CG_ID.items():
        objs = _fetch_market_chart(cg_id, days)
        total += _save_objs(objs)
    logger.info("CoinGecko history refresh: wrote %d rows (last %dd)", total, days)
    return total


def collect_coingecko_history_loop(interval_hours: int = 12, backfill_on_start: bool = True):
    logger.info(
        "CoinGecko history loop start (coins=%d, interval=%dh)",
        len(BASE_TO_CG_ID), interval_hours,
    )
    if backfill_on_start:
        try:
            backfill_history()
        except Exception:
            logger.exception("CoinGecko history backfill on startup failed")

    sleep_sec = max(interval_hours, 1) * 3600
    while True:
        try:
            refresh_latest(days=7)
        except Exception:
            logger.exception("CoinGecko history refresh cycle error")
        time.sleep(sleep_sec)
