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
from datetime import UTC, datetime

from crypto_analysis.fetching._db import save_onchain_objs
from crypto_analysis.fetching._http import build_session, get_json
from crypto_analysis.fetching.coin_registry import CG_ID_BY_TRADED_BASE, base_by_cg_id

logger = logging.getLogger("coingecko_history_collector")

CG_BASE = "https://api.coingecko.com/api/v3"
REQUEST_TIMEOUT = 30
REQUEST_PAUSE = 6.5
SOURCE = "coingecko_history"
# CoinGecko free tier на 429 требует долгой паузы: 60 с × номер попытки.
RATE_LIMIT_BACKOFF_SEC = 60

_SESSION = build_session()

# BASE → CoinGecko id: единый справочник монет (coin_registry). В OnchainData.symbol
# кладётся 'BTC', а не 'BTC/USDT'.
BASE_TO_CG_ID: dict[str, str] = CG_ID_BY_TRADED_BASE

BACKFILL_DAYS = 365
BACKFILL_THRESHOLD_DAYS_PRESENT = 300  # если в БД уже >= N daily точек — не бэкфиллим
REFRESH_DAYS = 7  # окно короткого обновления в рабочем цикле


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------


def _get_json(url: str, params: dict | None = None, max_retries: int = 3):
    return get_json(
        url,
        session=_SESSION,
        params=params,
        timeout=REQUEST_TIMEOUT,
        max_retries=max_retries,
        rate_limit_backoff=RATE_LIMIT_BACKOFF_SEC,
        label="CoinGecko history",
        log=logger,
    )


# ---------------------------------------------------------------------------
# Core
# ---------------------------------------------------------------------------


def _save_objs(objs: list) -> int:
    return save_onchain_objs(objs, log=logger, label="coingecko_history")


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

    base = base_by_cg_id(cg_id)
    if base is None:
        logger.warning("Unknown CoinGecko id: %s", cg_id)
        return []

    prices = data.get("prices") or []
    caps = data.get("market_caps") or []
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
        ts = datetime.fromtimestamp(ts_ms / 1000.0, tz=UTC).replace(
            hour=0,
            minute=0,
            second=0,
            microsecond=0,
        )
        for metric_name, val in metrics.items():
            if val is None:
                continue
            objs.append(
                OnchainData(
                    symbol=base,
                    timestamp=ts,
                    source=SOURCE,
                    metric_name=metric_name,
                    value=val,
                )
            )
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
            symbol=base,
            source=SOURCE,
            metric_name="price_usd",
        ).count()
        if existing >= BACKFILL_THRESHOLD_DAYS_PRESENT:
            logger.info(
                "CoinGecko history %s: %d daily price points already, skipping",
                base,
                existing,
            )
            continue

        logger.info("CoinGecko history backfill %s (%s) for %d days", base, cg_id, days)
        objs = _fetch_market_chart(cg_id, days)
        n = _save_objs(objs)
        total += n
        logger.info("CoinGecko history %s: wrote %d rows", base, n)

    return total


def refresh_latest(days: int = REFRESH_DAYS) -> int:
    """Короткий daily refresh: последние N дней × 21 монета × 3 метрики."""
    total = 0
    for cg_id in BASE_TO_CG_ID.values():
        objs = _fetch_market_chart(cg_id, days)
        total += _save_objs(objs)
    logger.info("CoinGecko history refresh: wrote %d rows (last %dd)", total, days)
    return total
