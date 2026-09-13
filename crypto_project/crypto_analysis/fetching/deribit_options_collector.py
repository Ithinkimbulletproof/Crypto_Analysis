"""
Deribit options-implied collector (Группа A4/C2, 16.06.2026) — публичный API, без ключа.
Только BTC/ETH (SOL опционов на Deribit нет).

* DVOL — public/get_volatility_index_data (30d implied vol индекс). БЭКФИЛЛИТСЯ до 2021.
* skew_25d + put_call_oi_ratio — public/get_book_summary_by_currency (LIVE-only снимок).

DVOL = forward-looking risk pricing (ортогонально backward ATR/wavelet vol).
"""

import logging
import time
from datetime import UTC, datetime, timedelta

from crypto_analysis.fetching import _http
from crypto_analysis.fetching._db import bulk_save_with_fallback
from crypto_analysis.fetching.collector_runtime import run_collector_loop

logger = logging.getLogger("deribit_options_collector")

BASE = "https://www.deribit.com/api/v2/public"
REQUEST_TIMEOUT = 15
CURRENCIES = ("BTC", "ETH")
# Полоса moneyness для proxy 25-дельта крыльев (|ln(K/S)|).
SKEW_BAND = (0.05, 0.20)
MAX_BACKFILL_DAYS = 1100  # DVOL c 2021 → большой бэкфилл при пустой таблице


def _get(method: str, params: dict) -> dict | None:
    """GET публичного метода Deribit через общий HTTP-слой (ретраи и 429 — там)."""
    payload = _http.get_json(
        f"{BASE}/{method}",
        params=params,
        timeout=REQUEST_TIMEOUT,
        label="Deribit",
        log=logger,
    )
    if not isinstance(payload, dict):
        return None
    return payload.get("result")


def fetch_dvol_latest(currency: str) -> float | None:
    """Последнее значение DVOL (close последнего 1h-бара)."""
    now_ms = int(time.time() * 1000)
    res = _get(
        "get_volatility_index_data",
        {
            "currency": currency,
            "start_timestamp": now_ms - 6 * 3600 * 1000,
            "end_timestamp": now_ms,
            "resolution": "3600",
        },
    )
    if not res or not res.get("data"):
        return None
    return float(res["data"][-1][4])  # [ts, open, high, low, close]


def _parse_instrument(name: str):
    """'BTC-27JUN25-60000-C' → (strike, is_call, expiry_date) или None."""
    try:
        parts = name.split("-")
        strike = float(parts[2])
        is_call = parts[3].upper() == "C"
        expiry = datetime.strptime(parts[1], "%d%b%y").replace(tzinfo=UTC)
        return strike, is_call, expiry
    except Exception:
        return None


def fetch_options_summary(currency: str) -> dict:
    """skew_25d proxy + put_call_oi_ratio по ближней экспирации."""
    import math

    res = _get("get_book_summary_by_currency", {"currency": currency, "kind": "option"})
    if not res:
        return {}

    rows = []
    for it in res:
        parsed = _parse_instrument(it.get("instrument_name", ""))
        if not parsed:
            continue
        strike, is_call, expiry = parsed
        rows.append(
            {
                "strike": strike,
                "is_call": is_call,
                "expiry": expiry,
                "iv": it.get("mark_iv"),
                "oi": it.get("open_interest") or 0.0,
                "underlying": it.get("underlying_price"),
            }
        )
    if not rows:
        return {}

    now = datetime.now(UTC)
    future = [r for r in rows if r["expiry"] > now]
    if not future:
        return {}
    nearest = min(r["expiry"] for r in future)
    near = [r for r in future if r["expiry"] == nearest]

    call_oi = sum(r["oi"] for r in near if r["is_call"])
    put_oi = sum(r["oi"] for r in near if not r["is_call"])
    pc_ratio = (put_oi / call_oi) if call_oi > 0 else None

    skew = None
    spots = [r["underlying"] for r in near if r["underlying"]]
    if spots:
        spot = spots[0]

        def _band(r):
            if not r["iv"] or not r["underlying"] or r["strike"] <= 0:
                return False
            m = abs(math.log(r["strike"] / spot))
            return SKEW_BAND[0] <= m <= SKEW_BAND[1]

        put_ivs = [r["iv"] for r in near if (not r["is_call"]) and r["strike"] < spot and _band(r)]
        call_ivs = [r["iv"] for r in near if r["is_call"] and r["strike"] > spot and _band(r)]
        if put_ivs and call_ivs:
            skew = sum(put_ivs) / len(put_ivs) - sum(call_ivs) / len(call_ivs)

    return {"skew_25d": skew, "put_call_oi_ratio": pc_ratio}


def collect_deribit_snapshot():
    """Один снимок DVOL + skew + pc_ratio по BTC/ETH."""
    from django.db import close_old_connections

    from crypto_analysis.models import DeribitOptionsData

    now = datetime.now(UTC).replace(second=0, microsecond=0)
    saved = 0
    for cur in CURRENCIES:
        dvol = fetch_dvol_latest(cur)
        time.sleep(0.3)
        summ = fetch_options_summary(cur)
        time.sleep(0.3)
        if dvol is None and not summ:
            continue
        close_old_connections()
        DeribitOptionsData.objects.update_or_create(
            currency=cur,
            timestamp=now,
            defaults={
                "dvol": round(dvol, 4) if dvol is not None else None,
                "skew_25d": (
                    round(summ.get("skew_25d"), 4) if summ.get("skew_25d") is not None else None
                ),
                "put_call_oi_ratio": (
                    round(summ.get("put_call_oi_ratio"), 4)
                    if summ.get("put_call_oi_ratio") is not None
                    else None
                ),
            },
        )
        saved += 1
        logger.info(
            "deribit %s DVOL=%s skew=%s pc=%s",
            cur,
            dvol,
            summ.get("skew_25d"),
            summ.get("put_call_oi_ratio"),
        )
    return saved


def backfill_dvol():
    """Бэкфилл DVOL при пустой/старой таблице (DAILY-разрешение + пагинация назад
    через ``continuation``). skew/pc не бэкфиллятся (live-only).

    Deribit отдаёт максимум 1000 точек за вызов; при resolution=1D это ~1000
    дней/вызов, при 3600 — лишь ~42 дня. Поэтому берём 1D (DVOL — это 30d vol-
    индекс, дневной гранулярности более чем достаточно) и идём назад по
    continuation, пока не покроем MAX_BACKFILL_DAYS.
    """
    from django.db import close_old_connections

    from crypto_analysis.models import DeribitOptionsData

    close_old_connections()
    now = datetime.now(UTC)
    floor_ms = int((now - timedelta(days=MAX_BACKFILL_DAYS)).timestamp() * 1000)
    total = 0
    for cur in CURRENCIES:
        existing = set(
            DeribitOptionsData.objects.filter(currency=cur).values_list("timestamp", flat=True)
        )
        end_ms = int(now.timestamp() * 1000)
        objs = []
        for _page in range(8):  # 1D × 1000 ≈ 2.7г/страница → 8 с запасом
            res = _get(
                "get_volatility_index_data",
                {
                    "currency": cur,
                    "start_timestamp": floor_ms,
                    "end_timestamp": end_ms,
                    "resolution": "1D",
                },
            )
            if not res or not res.get("data"):
                break
            for row in res["data"]:
                ts = datetime.fromtimestamp(row[0] / 1000, tz=UTC).replace(
                    hour=0, minute=0, second=0, microsecond=0
                )
                if ts in existing:
                    continue
                objs.append(
                    DeribitOptionsData(currency=cur, timestamp=ts, dvol=round(float(row[4]), 4))
                )
                existing.add(ts)
            cont = res.get("continuation")
            if not cont or int(cont) <= floor_ms:
                break
            end_ms = int(cont)  # пагинация назад во времени
        if objs:
            saved = bulk_save_with_fallback(
                DeribitOptionsData, objs, log=logger, label=f"deribit DVOL backfill {cur}"
            )
            total += saved
            logger.info("deribit DVOL backfill %s: +%d daily rows", cur, saved)
    return total


def collect_deribit_loop(interval_min: int = 30):
    run_collector_loop(
        collect_deribit_snapshot,
        interval_min * 60,
        name="deribit_options",
        log=logger,
        warmup=backfill_dvol,
    )
