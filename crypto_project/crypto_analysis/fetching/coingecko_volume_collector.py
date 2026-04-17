"""
CoinGecko adjusted-volume collector — для wash-volume фильтра (Фаза 1.0-D).

CoinGecko сам отсеивает биржи с подозрительной активностью через флаги
is_anomaly / is_stale в `/coins/{id}/tickers`. Мы аггрегируем:

    volume_raw_usd      = SUM(converted_volume.usd) по всем tickers
    volume_adjusted_usd = SUM(converted_volume.usd) только где
                          is_anomaly=False И is_stale=False
    wash_ratio          = raw / adjusted

Данные сохраняются в CoinGeckoAdjustedVolume (по одной записи на symbol+date).

ДВА РЕЖИМА:
    1. Backfill 90 дней raw volume истории через /coins/{id}/market_chart
       (adjusted=NULL для истории — CoinGecko не отдаёт его задним числом).
       Запускается один раз при старте, если в БД мало данных.
    2. Live snapshot каждые N часов через /coins/{id}/tickers —
       записываем current-day raw + adjusted + anomaly_count.

Rate limit CoinGecko public ≈ 30 req/min. Для 21 пары:
    - backfill = 21 req (разовая операция)
    - cycle     = 1 (markets batch) + 21 (tickers) = 22 req ≈ 1 мин

API-ключ НЕ требуется (public endpoints).
"""
from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta, timezone

import requests

logger = logging.getLogger("coingecko_volume_collector")

REQUEST_TIMEOUT = 20
REQUEST_PAUSE = 6.5
COINGECKO_BASE = "https://api.coingecko.com/api/v3"

BACKFILL_DAYS = 90
BACKFILL_THRESHOLD_ROWS_PER_SYMBOL = 60


SYMBOL_TO_CG_ID: dict[str, str] = {
    "BTC/USDT":  "bitcoin",
    "ETH/USDT":  "ethereum",
    "TON/USDT":  "the-open-network",
    "JUP/USDT":  "jupiter-exchange-solana",
    "BNB/USDT":  "binancecoin",
    "SOL/USDT":  "solana",
    "NEAR/USDT": "near",
    "DOGE/USDT": "dogecoin",
    "SUI/USDT":  "sui",
    "APT/USDT":  "aptos",
    "AVAX/USDT": "avalanche-2",
    "TIA/USDT":  "celestia",
    "SEI/USDT":  "sei-network",
    "XRP/USDT":  "ripple",
    "ADA/USDT":  "cardano",
    "DOT/USDT":  "polkadot",
    "LINK/USDT": "chainlink",
    "INJ/USDT":  "injective-protocol",
    "RUNE/USDT": "thorchain",
    "ATOM/USDT": "cosmos",
    "UNI/USDT":  "uniswap",
}


def _get_json(url: str, params: dict | None = None, max_retries: int = 3) -> dict | list | None:
    """
    Robust GET с ретраями при 429 (rate-limit) и сетевых ошибках.
    На 429 ждём exponential backoff (60 / 120 / 240s) и ПОВТОРЯЕМ запрос,
    а не возвращаем None — иначе теряем пару полностью при всплеске RL.
    """
    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.get(url, params=params, timeout=REQUEST_TIMEOUT)
            if resp.status_code == 429:
                backoff = 60 * attempt
                logger.warning(
                    "CoinGecko 429 on %s (attempt %d/%d), sleeping %ds",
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
        except Exception as e:
            logger.warning("GET %s unexpected error: %s", url, e)
            return None
    logger.error("GET %s: all %d retries exhausted", url, max_retries)
    return None


def _resolve_pairs(pairs: list[str] | None = None) -> list[tuple[str, str]]:
    """[(symbol, cg_id), ...] only those mapped."""
    if pairs is None:
        from django.conf import settings
        pairs = list(getattr(settings, "CRYPTOPAIRS", []))
    out: list[tuple[str, str]] = []
    missing: list[str] = []
    for p in pairs:
        cg = SYMBOL_TO_CG_ID.get(p)
        if cg:
            out.append((p, cg))
        else:
            missing.append(p)
    if missing:
        logger.warning(
            "SYMBOL_TO_CG_ID missing mappings for: %s — пары будут пропущены",
            ", ".join(missing),
        )
    return out


def fetch_coin_tickers(cg_id: str, max_pages: int = 3) -> dict:
    """
    Один вызов /coins/{id}/tickers → агрегация raw и adjusted.
    Возвращает {
        volume_raw_usd, volume_adjusted_usd, wash_ratio,
        anomaly_exchange_count, stale_exchange_count,
        n_tickers,
    }
    """
    raw = 0.0
    adj = 0.0
    anom = 0
    stale = 0
    n_tickers = 0

    for page in range(1, max_pages + 1):
        data = _get_json(
            f"{COINGECKO_BASE}/coins/{cg_id}/tickers",
            params={"page": page, "depth": "false"},
        )
        time.sleep(REQUEST_PAUSE)
        if not data:
            break
        tickers = data.get("tickers") or []
        if not tickers:
            break
        for t in tickers:
            try:
                conv = (t.get("converted_volume") or {}).get("usd")
                if conv is None:
                    continue
                v = float(conv)
                raw += v
                n_tickers += 1
                is_anom = bool(t.get("is_anomaly"))
                is_stale = bool(t.get("is_stale"))
                if is_anom:
                    anom += 1
                if is_stale:
                    stale += 1
                if not is_anom and not is_stale:
                    adj += v
            except (TypeError, ValueError):
                continue
        if len(tickers) < 100:
            break

    wash_ratio = None
    if adj > 0 and raw > 0:
        wash_ratio = raw / adj

    return {
        "volume_raw_usd":      raw if raw > 0 else None,
        "volume_adjusted_usd": adj if adj > 0 else None,
        "wash_ratio":          wash_ratio,
        "anomaly_exchange_count": anom,
        "stale_exchange_count":   stale,
        "n_tickers":              n_tickers,
    }


def fetch_markets_snapshot(cg_ids: list[str]) -> dict[str, dict]:
    """/coins/markets batch — price + market_cap + total_volume (raw)."""
    if not cg_ids:
        return {}
    result: dict[str, dict] = {}
    BATCH = 50
    for i in range(0, len(cg_ids), BATCH):
        batch = cg_ids[i : i + BATCH]
        data = _get_json(
            f"{COINGECKO_BASE}/coins/markets",
            params={
                "vs_currency": "usd",
                "ids": ",".join(batch),
                "order": "market_cap_desc",
                "per_page": BATCH,
                "page": 1,
                "sparkline": "false",
                "price_change_percentage": "24h",
            },
        )
        time.sleep(REQUEST_PAUSE)
        if not isinstance(data, list):
            continue
        for row in data:
            cg = row.get("id")
            if not cg:
                continue
            result[cg] = {
                "price":      row.get("current_price"),
                "market_cap": row.get("market_cap"),
                "total_volume": row.get("total_volume"),
            }
    return result


def collect_live_snapshot(pairs: list[str] | None = None) -> int:
    """Один live-цикл: для каждой пары пишем сегодняшний срез."""
    from crypto_analysis.models import CoinGeckoAdjustedVolume
    from django.db import close_old_connections

    resolved = _resolve_pairs(pairs)
    if not resolved:
        return 0

    today_utc = datetime.now(timezone.utc).date()

    markets = fetch_markets_snapshot([cg for _, cg in resolved])

    close_old_connections()

    written = 0
    for symbol, cg_id in resolved:
        try:
            agg = fetch_coin_tickers(cg_id)
        except Exception:
            logger.exception("tickers fetch failed for %s (%s)", symbol, cg_id)
            continue

        mk = markets.get(cg_id, {})
        defaults = {
            "cg_id":                  cg_id,
            "volume_raw_usd":         agg["volume_raw_usd"],
            "volume_adjusted_usd":    agg["volume_adjusted_usd"],
            "wash_ratio":             agg["wash_ratio"],
            "price_usd":              mk.get("price"),
            "market_cap_usd":         mk.get("market_cap"),
            "anomaly_exchange_count": agg["anomaly_exchange_count"],
            "stale_exchange_count":   agg["stale_exchange_count"],
        }
        CoinGeckoAdjustedVolume.objects.update_or_create(
            symbol=symbol, date=today_utc, defaults=defaults,
        )
        written += 1
        if agg["wash_ratio"] is not None and agg["wash_ratio"] > 2.0:
            logger.info(
                "%s wash_ratio=%.2f (raw=$%.0fM adj=$%.0fM anomaly=%d)",
                symbol, agg["wash_ratio"],
                (agg["volume_raw_usd"]      or 0) / 1e6,
                (agg["volume_adjusted_usd"] or 0) / 1e6,
                agg["anomaly_exchange_count"],
            )

    logger.info("CoinGecko snapshot: wrote %d rows for %s", written, today_utc)
    return written


def backfill_history(pairs: list[str] | None = None, days: int = BACKFILL_DAYS) -> int:
    """
    Раз-в-старт backfill daily raw volume за N дней через
    /coins/{id}/market_chart. Adjusted=NULL для истории (CoinGecko не
    публикует его задним числом). Идемпотентен: update_or_create.
    """
    from crypto_analysis.models import CoinGeckoAdjustedVolume
    from django.db import close_old_connections

    resolved = _resolve_pairs(pairs)
    if not resolved:
        return 0

    total_written = 0
    for symbol, cg_id in resolved:
        existing = CoinGeckoAdjustedVolume.objects.filter(symbol=symbol).count()
        if existing >= BACKFILL_THRESHOLD_ROWS_PER_SYMBOL:
            continue

        logger.info("Backfill %s (%s) for %d days...", symbol, cg_id, days)
        data = _get_json(
            f"{COINGECKO_BASE}/coins/{cg_id}/market_chart",
            params={"vs_currency": "usd", "days": days, "interval": "daily"},
        )
        time.sleep(REQUEST_PAUSE)
        if not data:
            continue

        prices  = {int(ts / 1000): v for ts, v in (data.get("prices")        or [])}
        caps    = {int(ts / 1000): v for ts, v in (data.get("market_caps")   or [])}
        volumes = {int(ts / 1000): v for ts, v in (data.get("total_volumes") or [])}

        close_old_connections()

        for ts_sec, vol in volumes.items():
            day = datetime.fromtimestamp(ts_sec, tz=timezone.utc).date()
            defaults = {
                "cg_id":                  cg_id,
                "volume_raw_usd":         vol,
                "volume_adjusted_usd":    None,
                "wash_ratio":             None,
                "price_usd":              prices.get(ts_sec),
                "market_cap_usd":         caps.get(ts_sec),
                "anomaly_exchange_count": None,
                "stale_exchange_count":   None,
            }
            obj, created = CoinGeckoAdjustedVolume.objects.update_or_create(
                symbol=symbol, date=day, defaults=defaults,
            )
            if created:
                total_written += 1

    logger.info("Backfill total created: %d rows", total_written)
    return total_written


def collect_volume_loop(interval_hours: int = 6, backfill_on_start: bool = True):
    logger.info(
        "CoinGecko volume loop started (interval=%dh, pairs=%d)",
        interval_hours, len(SYMBOL_TO_CG_ID),
    )
    if backfill_on_start:
        try:
            backfill_history()
        except Exception:
            logger.exception("Backfill on startup failed (continuing loop)")

    sleep_sec = max(interval_hours, 1) * 3600
    while True:
        try:
            collect_live_snapshot()
        except Exception:
            logger.exception("Live snapshot cycle error")
        time.sleep(sleep_sec)
