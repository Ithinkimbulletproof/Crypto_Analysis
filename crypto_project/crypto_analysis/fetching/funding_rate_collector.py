"""
Precise funding rates collector (Bybit / Binance / OKX).

В отличие от периодического snapshot в DerivativesData (где фиксируется
funding_rate в текущий момент), здесь сохраняются ТОЧНЫЕ applied rates
с их timestamps (funding_time) — это нужно для Funding Cycle Alignment
(Фаза 2.3): бот должен знать когда именно rate применяется, чтобы:
  - избегать удержания позиции через crowded funding spike
  - строить features типа "время до next funding", "carry estimate",
    "funding cycle skew" и т.д.

Все 3 API бесплатные, без ключей:
  - Bybit V5:   /v5/market/funding/history
  - Binance:    /fapi/v1/fundingRate + /fapi/v1/premiumIndex (predicted)
  - OKX:        /api/v5/public/funding-rate + /api/v5/public/funding-rate-history
"""
import logging
import time
from datetime import datetime, timezone

import requests

logger = logging.getLogger("funding_rate_collector")

REQUEST_TIMEOUT = 20
REQUEST_PAUSE = 0.25


def _symbol_to_bybit(pair: str) -> str:
    """BTC/USDT → BTCUSDT."""
    return pair.replace("/", "").replace("_", "").upper()


def _symbol_to_binance(pair: str) -> str:
    return _symbol_to_bybit(pair)


def _symbol_to_okx(pair: str) -> str:
    """BTC/USDT → BTC-USDT-SWAP."""
    base = pair.replace("_", "/").upper()
    if "/" not in base:
        return f"{base[:-4]}-USDT-SWAP" if base.endswith("USDT") else base
    left, right = base.split("/", 1)
    return f"{left}-{right}-SWAP"


def _get_json(url: str, params: dict | None = None) -> dict | list | None:
    try:
        resp = requests.get(url, params=params, timeout=REQUEST_TIMEOUT)
        if resp.status_code == 429:
            logger.warning("Rate limited %s", url)
            time.sleep(10)
            return None
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        logger.warning("GET %s failed: %s", url, e)
        return None


# ============================================================
# Bybit V5
# ============================================================

def fetch_bybit_funding(pairs: list[str], limit_per_symbol: int = 200) -> list[dict]:
    """Historical funding + current predicted (через tickers)."""
    from crypto_analysis.models import FundingRatePrecise
    from django.db.models import Max

    rows = []
    for pair in pairs:
        sym = _symbol_to_bybit(pair)

        last_ts = FundingRatePrecise.objects.filter(
            exchange="bybit", symbol=sym
        ).aggregate(Max("funding_time"))["funding_time__max"]

        params = {"category": "linear", "symbol": sym, "limit": limit_per_symbol}
        if last_ts:
            params["startTime"] = int(last_ts.timestamp() * 1000) + 1

        data = _get_json("https://api.bybit.com/v5/market/funding/history", params=params)
        time.sleep(REQUEST_PAUSE)
        if not data or data.get("retCode") != 0:
            continue
        for item in (data.get("result") or {}).get("list", []):
            try:
                ft_ms = int(item["fundingRateTimestamp"])
                rows.append({
                    "exchange": "bybit",
                    "symbol": sym,
                    "funding_time": datetime.fromtimestamp(ft_ms / 1000, tz=timezone.utc),
                    "funding_rate": float(item["fundingRate"]),
                    "predicted_rate": None,
                    "next_funding_time": None,
                    "mark_price_at_funding": None,
                })
            except (KeyError, ValueError, TypeError):
                continue

    # предсказанный rate (текущий цикл ещё не закрыт): /v5/market/tickers
    tickers = _get_json(
        "https://api.bybit.com/v5/market/tickers",
        params={"category": "linear"},
    )
    time.sleep(REQUEST_PAUSE)
    if tickers and tickers.get("retCode") == 0:
        pair_syms = {_symbol_to_bybit(p) for p in pairs}
        for t in (tickers.get("result") or {}).get("list", []):
            sym = t.get("symbol")
            if sym not in pair_syms:
                continue
            nft_ms = t.get("nextFundingTime")
            if not nft_ms:
                continue
            try:
                rows.append({
                    "exchange": "bybit",
                    "symbol": sym,
                    "funding_time": datetime.fromtimestamp(int(nft_ms) / 1000, tz=timezone.utc),
                    "funding_rate": float(t.get("fundingRate") or 0),
                    "predicted_rate": float(t.get("fundingRate") or 0),
                    "next_funding_time": datetime.fromtimestamp(int(nft_ms) / 1000, tz=timezone.utc),
                    "mark_price_at_funding": float(t.get("markPrice") or 0) or None,
                })
            except (ValueError, TypeError):
                continue

    return rows


# ============================================================
# Binance Futures (USDT-M)
# ============================================================

def fetch_binance_funding(pairs: list[str], limit_per_symbol: int = 200) -> list[dict]:
    from crypto_analysis.models import FundingRatePrecise
    from django.db.models import Max

    rows = []
    for pair in pairs:
        sym = _symbol_to_binance(pair)

        last_ts = FundingRatePrecise.objects.filter(
            exchange="binance", symbol=sym
        ).aggregate(Max("funding_time"))["funding_time__max"]

        params = {"symbol": sym, "limit": limit_per_symbol}
        if last_ts:
            params["startTime"] = int(last_ts.timestamp() * 1000) + 1

        data = _get_json("https://fapi.binance.com/fapi/v1/fundingRate", params=params)
        time.sleep(REQUEST_PAUSE)
        if not isinstance(data, list):
            continue
        for item in data:
            try:
                ft_ms = int(item["fundingTime"])
                rows.append({
                    "exchange": "binance",
                    "symbol": sym,
                    "funding_time": datetime.fromtimestamp(ft_ms / 1000, tz=timezone.utc),
                    "funding_rate": float(item["fundingRate"]),
                    "predicted_rate": None,
                    "next_funding_time": None,
                    "mark_price_at_funding": None,
                })
            except (KeyError, ValueError, TypeError):
                continue

    # predicted/mark: /fapi/v1/premiumIndex (batch, без symbol)
    premium = _get_json("https://fapi.binance.com/fapi/v1/premiumIndex")
    time.sleep(REQUEST_PAUSE)
    if isinstance(premium, list):
        pair_syms = {_symbol_to_binance(p) for p in pairs}
        for t in premium:
            sym = t.get("symbol")
            if sym not in pair_syms:
                continue
            nft_ms = t.get("nextFundingTime")
            if not nft_ms:
                continue
            try:
                rows.append({
                    "exchange": "binance",
                    "symbol": sym,
                    "funding_time": datetime.fromtimestamp(int(nft_ms) / 1000, tz=timezone.utc),
                    "funding_rate": float(t.get("lastFundingRate") or 0),
                    "predicted_rate": float(t.get("lastFundingRate") or 0),
                    "next_funding_time": datetime.fromtimestamp(int(nft_ms) / 1000, tz=timezone.utc),
                    "mark_price_at_funding": float(t.get("markPrice") or 0) or None,
                })
            except (ValueError, TypeError):
                continue

    return rows


# ============================================================
# OKX
# ============================================================

def fetch_okx_funding(pairs: list[str], limit_per_symbol: int = 100) -> list[dict]:
    from crypto_analysis.models import FundingRatePrecise
    from django.db.models import Max

    rows = []
    for pair in pairs:
        sym = _symbol_to_okx(pair)

        last_ts = FundingRatePrecise.objects.filter(
            exchange="okx", symbol=sym
        ).aggregate(Max("funding_time"))["funding_time__max"]

        params = {"instId": sym, "limit": str(limit_per_symbol)}
        if last_ts:
            params["after"] = str(int(last_ts.timestamp() * 1000))

        hist = _get_json("https://www.okx.com/api/v5/public/funding-rate-history", params=params)
        time.sleep(REQUEST_PAUSE)
        if not hist or hist.get("code") not in ("0", 0):
            continue
        for item in hist.get("data", []):
            try:
                ft_ms = int(item["fundingTime"])
                rows.append({
                    "exchange": "okx",
                    "symbol": sym,
                    "funding_time": datetime.fromtimestamp(ft_ms / 1000, tz=timezone.utc),
                    "funding_rate": float(item["fundingRate"]),
                    "predicted_rate": None,
                    "next_funding_time": None,
                    "mark_price_at_funding": None,
                })
            except (KeyError, ValueError, TypeError):
                continue

        current = _get_json(
            "https://www.okx.com/api/v5/public/funding-rate",
            params={"instId": sym},
        )
        time.sleep(REQUEST_PAUSE)
        if current and current.get("code") in ("0", 0):
            for item in current.get("data", []):
                nft = item.get("nextFundingTime")
                if not nft:
                    continue
                try:
                    rows.append({
                        "exchange": "okx",
                        "symbol": sym,
                        "funding_time": datetime.fromtimestamp(int(nft) / 1000, tz=timezone.utc),
                        "funding_rate": float(item.get("fundingRate") or 0),
                        "predicted_rate": float(item.get("nextFundingRate") or 0) or None,
                        "next_funding_time": datetime.fromtimestamp(int(nft) / 1000, tz=timezone.utc),
                        "mark_price_at_funding": None,
                    })
                except (ValueError, TypeError):
                    continue

    return rows


# ============================================================
# Orchestration
# ============================================================

def _save_funding_rows(rows: list[dict]) -> int:
    if not rows:
        return 0
    from crypto_analysis.models import FundingRatePrecise
    from django.db import close_old_connections

    close_old_connections()
    objs = [FundingRatePrecise(**r) for r in rows]
    try:
        FundingRatePrecise.objects.bulk_create(objs, ignore_conflicts=True)
        return len(objs)
    except Exception:
        logger.exception("FundingRatePrecise bulk_create failed")
        saved = 0
        for o in objs:
            try:
                o.save()
                saved += 1
            except Exception:
                pass
        return saved


def collect_funding_rates(pairs: list[str]) -> dict:
    """Один цикл: все три биржи."""
    results = {"bybit": 0, "binance": 0, "okx": 0}

    try:
        rows = fetch_bybit_funding(pairs)
        results["bybit"] = _save_funding_rows(rows)
    except Exception:
        logger.exception("Bybit funding fetch error")

    try:
        rows = fetch_binance_funding(pairs)
        results["binance"] = _save_funding_rows(rows)
    except Exception:
        logger.exception("Binance funding fetch error")

    try:
        rows = fetch_okx_funding(pairs)
        results["okx"] = _save_funding_rows(rows)
    except Exception:
        logger.exception("OKX funding fetch error")

    logger.info(
        "Funding rates cycle: bybit=%d binance=%d okx=%d",
        results["bybit"], results["binance"], results["okx"],
    )
    return results


def collect_funding_rates_loop(pairs: list[str], interval_min: int = 30):
    logger.info(
        "Funding rates loop started (interval=%d min, pairs=%d)",
        interval_min, len(pairs),
    )
    while True:
        try:
            collect_funding_rates(pairs)
        except Exception:
            logger.exception("Funding rates cycle error")
        time.sleep(interval_min * 60)
