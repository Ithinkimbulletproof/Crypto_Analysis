"""
DefiLlama stablecoin HISTORICAL collector (Фаза 2.1e).

Существующий `onchain_collector.fetch_defillama_stablecoins` делает только
snapshot (ежечасно). Этот модуль тянет ПОЛНУЮ ежедневную историю с 2021
через `/stablecoincharts/all`, которая доступна бесплатно и без ключа.

Endpoints:
    https://stablecoins.llama.fi/stablecoins?includePrices=false
        — list всех стейблов с id, name, symbol, pegType

    https://stablecoins.llama.fi/stablecoincharts/all
        — глобальная daily-история ВСЕХ стейблов вместе (peggedUSD/EUR/…)

    https://stablecoins.llama.fi/stablecoincharts/all?stablecoin=<id>
        — daily-история по конкретному стейблкоину

    https://stablecoins.llama.fi/stablecoin/<id>
        — детали по конкретному стейблу (по цепочкам), с историей

Что пишем в OnchainData:
    symbol='GLOBAL', source='defillama_history',
      metric_name='stablecoin_mcap_total_usd'       — сумма всех peggedUSD
      metric_name='stable_<SYM>_supply_usd'         — для каждого из TOP_STABLES

Каждая daily точка — один OnchainData row с timestamp = UTC midnight.
Миграций не нужно (универсальная схема).
"""
from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from typing import Iterable

import requests
from requests.adapters import HTTPAdapter

try:
    from urllib3.util.retry import Retry
except ImportError:
    Retry = None  # type: ignore

logger = logging.getLogger("defillama_history_collector")

DL_BASE = "https://stablecoins.llama.fi"
REQUEST_TIMEOUT = 45
REQUEST_PAUSE = 2.0
SOURCE = "defillama_history"


def _build_session() -> requests.Session:
    s = requests.Session()
    if Retry is not None:
        retry = Retry(
            total=4, backoff_factor=2.0,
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

# Топ стейблов, по которым ведём per-coin историю.
# symbol → defillama id (известные стабильные ID)
TOP_STABLES: dict[str, int] = {
    "USDT":  1,
    "USDC":  2,
    "DAI":   5,
    "FDUSD": 127,
    "USDE":  146,
    "PYUSD": 128,
    "TUSD":  9,
    "USDD":  40,
    "FRAX":  6,
}


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------

def _get_json(url: str, params: dict | None = None, max_retries: int = 3) -> dict | list | None:
    for attempt in range(1, max_retries + 1):
        try:
            resp = _SESSION.get(url, params=params, timeout=REQUEST_TIMEOUT)
            if resp.status_code == 429:
                backoff = 30 * attempt
                logger.warning(
                    "DefiLlama 429 on %s (attempt %d/%d), sleep %ds",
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
    logger.error("GET %s: all %d retries exhausted", url, max_retries)
    return None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _peg_usd_value(point: dict) -> float | None:
    """
    DefiLlama отдаёт totalCirculating как dict {'peggedUSD': N, 'peggedEUR': ...}
    или как flat число (для per-coin точек). Универсально извлекаем peggedUSD.
    """
    total = point.get("totalCirculating")
    if total is None:
        # Альтернативный ключ для некоторых эндпоинтов
        total = point.get("totalCirculatingUSD")
    if isinstance(total, dict):
        v = total.get("peggedUSD") or total.get("peggedVAR") or 0.0
        try:
            return float(v)
        except (TypeError, ValueError):
            return None
    if isinstance(total, (int, float)):
        return float(total)
    return None


def _ts_to_utc_midnight(ts_str) -> datetime | None:
    """DefiLlama `date` — unix seconds (string или int)."""
    try:
        ts_sec = int(ts_str)
        return datetime.fromtimestamp(ts_sec, tz=timezone.utc).replace(
            hour=0, minute=0, second=0, microsecond=0,
        )
    except (TypeError, ValueError):
        return None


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
        logger.exception("OnchainData bulk_create failed (defillama_history)")
        return 0


# ---------------------------------------------------------------------------
# Fetchers
# ---------------------------------------------------------------------------

def backfill_global_history() -> int:
    """
    Глобальная daily-история суммарного stablecoin mcap.
    Endpoint: /stablecoincharts/all
    """
    from crypto_analysis.models import OnchainData

    data = _get_json(f"{DL_BASE}/stablecoincharts/all")
    time.sleep(REQUEST_PAUSE)
    if not isinstance(data, list) or not data:
        logger.warning("DefiLlama /stablecoincharts/all: empty/invalid response")
        return 0

    objs = []
    for point in data:
        ts = _ts_to_utc_midnight(point.get("date"))
        if ts is None:
            continue
        v = _peg_usd_value(point)
        if v is None:
            continue
        objs.append(OnchainData(
            symbol="GLOBAL",
            timestamp=ts,
            source=SOURCE,
            metric_name="stablecoin_mcap_total_usd",
            value=v,
        ))

    n = _save_objs(objs)
    logger.info("DefiLlama global stables history: %d daily points", n)
    return n


def backfill_per_stable_history(stables: dict[str, int] | None = None) -> int:
    """
    Per-coin daily история для TOP_STABLES.
    Endpoint: /stablecoincharts/all?stablecoin=<id>
    """
    from crypto_analysis.models import OnchainData

    stables = stables or TOP_STABLES
    total = 0

    for sym, sid in stables.items():
        existing = OnchainData.objects.filter(
            symbol="GLOBAL",
            source=SOURCE,
            metric_name=f"stable_{sym}_supply_usd",
        ).count()
        if existing > 365:
            logger.info(
                "DefiLlama per-coin %s: already %d points, skipping backfill",
                sym, existing,
            )
            continue

        data = _get_json(
            f"{DL_BASE}/stablecoincharts/all",
            params={"stablecoin": sid},
        )
        time.sleep(REQUEST_PAUSE)
        if not isinstance(data, list) or not data:
            logger.warning("DefiLlama per-coin %s (id=%d): no data", sym, sid)
            continue

        objs = []
        for point in data:
            ts = _ts_to_utc_midnight(point.get("date"))
            if ts is None:
                continue
            v = _peg_usd_value(point)
            if v is None:
                continue
            objs.append(OnchainData(
                symbol="GLOBAL",
                timestamp=ts,
                source=SOURCE,
                metric_name=f"stable_{sym}_supply_usd",
                value=v,
            ))

        n = _save_objs(objs)
        total += n
        logger.info("DefiLlama per-coin %s: %d daily points", sym, n)

    return total


def refresh_latest(lookback_days: int = 14) -> int:
    """
    Ежедневный refresh: тянем всю историю, но ignore_conflicts отбросит
    дубли, реально добавим только последние дни. Дёшево (2-3 req), идемпотентно.
    """
    # DefiLlama не поддерживает start_time для /stablecoincharts, поэтому
    # просто перекачиваем и опираемся на unique-key для дедупликации.
    _ = lookback_days  # зарезервировано, не используется
    n = 0
    n += backfill_global_history()
    # per-coin не перекачиваем каждый цикл — только если в БД < 365 точек.
    # Это экономит трафик: per-coin история меняется медленно.
    return n


def collect_defillama_history_loop(interval_hours: int = 24, backfill_on_start: bool = True):
    logger.info(
        "DefiLlama history loop start (per-coin stables=%d, interval=%dh)",
        len(TOP_STABLES), interval_hours,
    )
    if backfill_on_start:
        try:
            backfill_global_history()
            backfill_per_stable_history()
        except Exception:
            logger.exception("DefiLlama backfill on startup failed (continuing loop)")

    sleep_sec = max(interval_hours, 1) * 3600
    while True:
        try:
            refresh_latest()
        except Exception:
            logger.exception("DefiLlama refresh cycle error")
        time.sleep(sleep_sec)
