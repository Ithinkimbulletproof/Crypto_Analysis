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
from datetime import UTC, datetime

from crypto_analysis.fetching._db import save_onchain_objs
from crypto_analysis.fetching._http import build_session, get_json

logger = logging.getLogger("defillama_history_collector")

DL_BASE = "https://stablecoins.llama.fi"
REQUEST_TIMEOUT = 45
REQUEST_PAUSE = 2.0
SOURCE = "defillama_history"
PER_COIN_BACKFILL_THRESHOLD_ROWS = 365  # столько daily-точек считаем полной историей

_SESSION = build_session()

# Топ стейблов, по которым ведём per-coin историю.
# symbol → defillama id (известные стабильные ID)
TOP_STABLES: dict[str, int] = {
    "USDT": 1,
    "USDC": 2,
    "DAI": 5,
    "FDUSD": 127,
    "USDE": 146,
    "PYUSD": 128,
    "TUSD": 9,
    "USDD": 40,
    "FRAX": 6,
}


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------


def _get_json(url: str, params: dict | None = None, max_retries: int = 3) -> dict | list | None:
    return get_json(
        url,
        session=_SESSION,
        params=params,
        timeout=REQUEST_TIMEOUT,
        max_retries=max_retries,
        label="DefiLlama",
        log=logger,
    )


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
        return datetime.fromtimestamp(ts_sec, tz=UTC).replace(
            hour=0,
            minute=0,
            second=0,
            microsecond=0,
        )
    except (TypeError, ValueError):
        return None


def _save_objs(objs: list) -> int:
    return save_onchain_objs(objs, log=logger, label="defillama_history")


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
        objs.append(
            OnchainData(
                symbol="GLOBAL",
                timestamp=ts,
                source=SOURCE,
                metric_name="stablecoin_mcap_total_usd",
                value=v,
            )
        )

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
        if existing > PER_COIN_BACKFILL_THRESHOLD_ROWS:
            logger.info(
                "DefiLlama per-coin %s: already %d points, skipping backfill",
                sym,
                existing,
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
            objs.append(
                OnchainData(
                    symbol="GLOBAL",
                    timestamp=ts,
                    source=SOURCE,
                    metric_name=f"stable_{sym}_supply_usd",
                    value=v,
                )
            )

        n = _save_objs(objs)
        total += n
        logger.info("DefiLlama per-coin %s: %d daily points", sym, n)

    return total


def refresh_latest() -> int:
    """
    Ежедневный refresh: тянем всю глобальную историю, дубли отбрасывает
    unique-key на модели. Дёшево (2-3 req), идемпотентно.

    DefiLlama не поддерживает start_time для /stablecoincharts, поэтому окно
    задать нельзя. Per-coin историю каждый цикл не перекачиваем — она меняется
    медленно, её добирает backfill при нехватке точек.
    """
    return backfill_global_history()
