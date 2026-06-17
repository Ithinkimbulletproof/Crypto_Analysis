"""
Bitcoin miner / network collector (Группа C1, 16.06.2026) — mempool.space, free.

hashrate/difficulty → Hash Ribbons (miner capitulation), mempool/fees → стресс
майнеров (риск форс-продаж). GLOBAL BTC-метрика (раздаётся всем парам как фон).
hashrate/difficulty БЭКФИЛЛЯТСЯ (история на годы); mempool/fees — live-only.
"""
import logging
import time
from datetime import datetime, timezone

import requests

logger = logging.getLogger("miner_collector")

BASE = "https://mempool.space/api"
REQUEST_TIMEOUT = 15


def _get(url: str):
    try:
        r = requests.get(url, timeout=REQUEST_TIMEOUT)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        logger.debug("miner GET %s failed: %s", url, e)
        return None


def collect_miner_snapshot():
    """Текущий снимок hashrate/difficulty/mempool/fees."""
    from crypto_analysis.models import MinerData
    from django.db import close_old_connections

    now = datetime.now(timezone.utc).replace(second=0, microsecond=0)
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
    logger.info("miner snapshot: hashrate=%s difficulty=%s mempool_vb=%s fee=%s",
                fields.get("hashrate"), fields.get("difficulty"),
                fields.get("mempool_vbytes"), fields.get("fee_fastest"))
    return fields


def backfill_miner():
    """Бэкфилл hashrate/difficulty (daily, история на годы)."""
    from crypto_analysis.models import MinerData
    from django.db import close_old_connections

    data = _get(f"{BASE}/v1/mining/hashrate/3y")
    if not data:
        return 0

    # difficulty по дате (epoch sec)
    diff_by_date = {}
    for d in data.get("difficulty", []):
        ts = d.get("time")
        if ts:
            day = datetime.fromtimestamp(ts, tz=timezone.utc).replace(
                hour=0, minute=0, second=0, microsecond=0)
            diff_by_date[day] = d.get("difficulty")

    close_old_connections()
    existing = set(MinerData.objects.values_list("timestamp", flat=True))
    objs = []
    for h in data.get("hashrates", []):
        ts = h.get("timestamp")
        if not ts:
            continue
        day = datetime.fromtimestamp(ts, tz=timezone.utc).replace(
            hour=0, minute=0, second=0, microsecond=0)
        if day in existing:
            continue
        objs.append(MinerData(
            timestamp=day,
            hashrate=h.get("avgHashrate"),
            difficulty=diff_by_date.get(day),
        ))
        existing.add(day)

    if objs:
        close_old_connections()
        MinerData.objects.bulk_create(objs, ignore_conflicts=True)
        logger.info("miner backfill: +%d daily records", len(objs))
    return len(objs)


def collect_miner_loop(interval_hours: int = 6):
    logger.info("Starting miner collector (interval=%dh).", interval_hours)
    try:
        backfill_miner()
    except Exception:
        logger.exception("Miner backfill error on startup")
    while True:
        try:
            collect_miner_snapshot()
        except Exception:
            logger.exception("Miner collection error")
        time.sleep(interval_hours * 3600)
