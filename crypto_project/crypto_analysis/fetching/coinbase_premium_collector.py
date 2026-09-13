"""
Coinbase Premium Index collector (Группа A3, 16.06.2026) — бесплатно, без ключа.

premium_bps = (Coinbase USD price − offshore USDT price) / offshore × 10000.
Прокси спроса институционалов США (+ компонента де-пега USDT/USD).

Coinbase USD-цена — публичный ccxt `fetch_ticker` (без ключа); offshore — Bybit
USDT-цена (та же, что система и так тянет). НЕ бэкфиллится (point-in-time спред),
поэтому копим с момента запуска.
"""

import logging
import time
from datetime import UTC, datetime

from crypto_analysis.fetching.collector_runtime import run_collector_loop
from crypto_analysis.symbols import to_base

logger = logging.getLogger("coinbase_premium_collector")

_coinbase = None
_bybit = None
_pair_map_cache = None  # {offshore_sym 'BTC/USDT': coinbase_sym 'BTC/USD'}


def _exchanges():
    global _coinbase, _bybit
    import ccxt

    # Явный timeout + rate-limit: без него подвисший сокет (TLS/DNS stall) на
    # fetch_ticker может заморозить весь while-True цикл на ЧАСЫ (cb_premium НЕ
    # бэкфиллится → безвозвратно потерянные данные, а это датчик зрелости 3.6).
    # 15s → fetch гарантированно отвалится, snapshot поймает исключение, цикл
    # продолжится со следующего интервала. (17.06.2026: цикл завис именно так.)
    _opts = {"timeout": 15000, "enableRateLimit": True}
    if _coinbase is None:
        _coinbase = ccxt.coinbase(_opts)
    if _bybit is None:
        _bybit = ccxt.bybit(_opts)
    return _coinbase, _bybit


def _build_pair_map():
    """offshore (USDT) → Coinbase (USD) для всех CRYPTOPAIRS, по которым у
    Coinbase реально есть USD-рынок. Coinbase листит USD только для части
    альтов (BNB и др. отсутствуют) → их молча пропускаем. Кэшируется."""
    global _pair_map_cache
    if _pair_map_cache is not None:
        return _pair_map_cache

    from django.conf import settings

    cb, _ = _exchanges()
    try:
        markets = cb.load_markets()
    except Exception as e:
        logger.warning("Coinbase load_markets failed: %s — fallback BTC/ETH/SOL", e)
        markets = {}

    pairs = list(getattr(settings, "CRYPTOPAIRS", []) or ["BTC/USDT", "ETH/USDT", "SOL/USDT"])
    pair_map = {}
    skipped = []
    for offshore_sym in pairs:
        base = to_base(offshore_sym)
        cb_sym = f"{base}/USD"
        # При успешном load_markets проверяем наличие; иначе доверяем символу.
        if not markets or cb_sym in markets:
            pair_map[offshore_sym] = cb_sym
        else:
            skipped.append(base)

    _pair_map_cache = pair_map
    logger.info(
        "Coinbase premium: %d пар покрыто, пропущено (нет USD на Coinbase): %s",
        len(pair_map),
        ", ".join(skipped) or "—",
    )
    return pair_map


def _last_price(exchange, symbol):
    try:
        t = exchange.fetch_ticker(symbol)
        v = t.get("last") or t.get("close")
        return float(v) if v else None
    except Exception as e:
        logger.debug("ticker %s @ %s failed: %s", symbol, exchange.id, e)
        return None


def collect_coinbase_premium_snapshot():
    """Один срез premium по всем поддерживаемым Coinbase парам из CRYPTOPAIRS."""
    from django.db import close_old_connections

    from crypto_analysis.models import CoinbasePremium

    cb, bybit = _exchanges()
    now = datetime.now(UTC).replace(second=0, microsecond=0)

    saved = 0
    for offshore_sym, cb_sym in _build_pair_map().items():
        cb_price = _last_price(cb, cb_sym)
        time.sleep(0.2)
        off_price = _last_price(bybit, offshore_sym)
        if not cb_price or not off_price:
            logger.warning(
                "premium %s: missing price (cb=%s off=%s)", offshore_sym, cb_price, off_price
            )
            continue
        premium_bps = (cb_price - off_price) / off_price * 1e4

        close_old_connections()
        CoinbasePremium.objects.update_or_create(
            symbol=offshore_sym,
            timestamp=now,
            defaults={
                "coinbase_price": round(cb_price, 6),
                "offshore_price": round(off_price, 6),
                "premium_bps": round(premium_bps, 4),
            },
        )
        saved += 1
        logger.info(
            "premium %s = %.2f bps (cb=%.2f off=%.2f)",
            offshore_sym,
            premium_bps,
            cb_price,
            off_price,
        )
        time.sleep(0.2)

    return saved


def collect_coinbase_premium_loop(interval_min: int = 15):
    """Бесконечный цикл. Backfill невозможен (point-in-time спред)."""
    run_collector_loop(
        collect_coinbase_premium_snapshot,
        interval_min * 60,
        name="coinbase_premium",
        log=logger,
    )
