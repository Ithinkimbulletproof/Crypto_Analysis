"""
Bitcoin miner / network collector (Группа C1, 16.06.2026) — mempool.space, free.

hashrate/difficulty → Hash Ribbons (miner capitulation), mempool/fees → стресс
майнеров (риск форс-продаж). GLOBAL BTC-метрика (раздаётся всем парам как фон).
hashrate/difficulty БЭКФИЛЛЯТСЯ (история на годы); mempool/fees — live-only.
"""

import logging
import time
from datetime import UTC, datetime

from crypto_analysis.fetching import _http
from crypto_analysis.fetching._db import bulk_save_with_fallback
from crypto_analysis.fetching.collector_runtime import run_collector_loop

logger = logging.getLogger("miner_collector")

BASE = "https://mempool.space/api"
REQUEST_TIMEOUT = 15


def _get(url: str):
    return _http.get_json(url, timeout=REQUEST_TIMEOUT, label="Miner", log=logger)


def collect_miner_snapshot():
    """Текущий снимок hashrate/difficulty/mempool/fees."""
    from django.db import close_old_connections

    from crypto_analysis.models import MinerData

    now = datetime.now(UTC).replace(second=0, microsecond=0)
    fields = {}

    hr = _get(f"{BASE}/v1/mining/hashrate/3d")
    if hr:
        fields["hashrate"] = hr.get("currentHashrate")
        fields["difficulty"] = hr.get("currentDifficulty")
    time.sleep(0.3)

    mp = _get(f"{BASE}/mempool")
    if mp:
        fields["mempool_vbytes"] = mp.get("vsize")
        tf = mp.get("total_fee")
        # total_fee в sat → в BTC
        fields["mempool_total_fee"] = (tf / 1e8) if tf else None
    time.sleep(0.3)

    fees = _get(f"{BASE}/v1/fees/recommended")
    if fees:
        fields["fee_fastest"] = fees.get("fastestFee")

    if not any(v is not None for v in fields.values()):
        logger.warning("No miner data fetched, skipping.")
        return None

    close_old_connections()
    MinerData.objects.update_or_create(timestamp=now, defaults=fields)
    logger.info(
        "miner snapshot: hashrate=%s difficulty=%s mempool_vb=%s fee=%s",
        fields.get("hashrate"),
        fields.get("difficulty"),
        fields.get("mempool_vbytes"),
        fields.get("fee_fastest"),
    )
    return fields


def backfill_miner():
    """Бэкфилл hashrate/difficulty (daily, история на годы)."""
    from django.db import close_old_connections

    from crypto_analysis.models import MinerData

    data = _get(f"{BASE}/v1/mining/hashrate/3y")
    if not data:
        return 0

    # difficulty по дате (epoch sec)
    diff_by_date = {}
    for d in data.get("difficulty", []):
        ts = d.get("time")
        if ts:
            day = datetime.fromtimestamp(ts, tz=UTC).replace(
                hour=0, minute=0, second=0, microsecond=0
            )
            diff_by_date[day] = d.get("difficulty")

    close_old_connections()
    existing = set(MinerData.objects.values_list("timestamp", flat=True))
    objs = []
    for h in data.get("hashrates", []):
        ts = h.get("timestamp")
        if not ts:
            continue
        day = datetime.fromtimestamp(ts, tz=UTC).replace(hour=0, minute=0, second=0, microsecond=0)
        if day in existing:
            continue
        objs.append(
            MinerData(
                timestamp=day,
                hashrate=h.get("avgHashrate"),
                difficulty=diff_by_date.get(day),
            )
        )
        existing.add(day)

    if not objs:
        return 0
    saved = bulk_save_with_fallback(MinerData, objs, log=logger, label="miner backfill")
    logger.info("miner backfill: +%d daily records", saved)
    return saved


def collect_miner_loop(interval_hours: int = 6):
    run_collector_loop(
        collect_miner_snapshot,
        interval_hours * 3600,
        name="miner_collector",
        log=logger,
        warmup=backfill_miner,
    )
