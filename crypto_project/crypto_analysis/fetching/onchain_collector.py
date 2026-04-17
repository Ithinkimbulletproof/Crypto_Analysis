"""
On-chain / macro-crypto коллектор из БЕСПЛАТНЫХ источников (без API-ключей).

Источники:
  1. CoinGecko /global            — BTC/ETH dominance, total mcap, 24h volume
  2. CoinGecko /global/decentralized_finance_defi — DeFi TVL, DeFi dominance
  3. CoinGecko /coins/{id}         — circulating_supply per coin
  4. DefiLlama /stablecoins        — stablecoin mcap, USDT/USDC/DAI по отдельности
  5. FarSide bitcoin-etf-flows     — BTC ETF дневные net flows (CSV)
  6. Blockchair /{chain}/stats     — hashrate, difficulty, tx_count, mempool (BTC/ETH)
  7. Mempool.space /api/v1/*       — BTC mempool vsize, fee rates, block hashrate

Все записи сохраняются в универсальную схему OnchainData (symbol, source, metric_name, value).

Частота сбора:
  - "fast" метрики (mempool, global mcap): каждые 5–10 минут
  - "slow" метрики (stablecoin supply, ETF flows): каждые 1–6 часов

ETF-flows обновляются 1 раз в день после закрытия рынка США (~23:00 UTC).
Скачиваем один раз в сутки + backfill.
"""
import csv
import io
import logging
import re
import time
from datetime import datetime, timedelta, timezone

import requests

try:
    import cloudscraper  # optional; used only for Cloudflare-protected pages (Farside)
except ImportError:
    cloudscraper = None

logger = logging.getLogger("onchain_collector")

REQUEST_TIMEOUT = 20
USER_AGENT = "Mozilla/5.0 (CryptoAnalysis OnchainBot/1.0)"
# Для сайтов, блокирующих явные bot-UA (farside.co.uk возвращает 403 для "Bot"
# в названии), используем максимально обычный browser-UA + полный набор заголовков.
BROWSER_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)
BROWSER_HEADERS = {
    "User-Agent": BROWSER_UA,
    "Accept": (
        "text/html,application/xhtml+xml,application/xml;q=0.9,"
        "image/avif,image/webp,*/*;q=0.8"
    ),
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "gzip, deflate",
    "Connection": "keep-alive",
    "Upgrade-Insecure-Requests": "1",
}


# CoinGecko IDs для crypto_symbol → coin_id
COINGECKO_COIN_IDS = {
    "BTC": "bitcoin", "ETH": "ethereum", "SOL": "solana",
    "BNB": "binancecoin", "XRP": "ripple", "ADA": "cardano",
    "DOGE": "dogecoin", "DOT": "polkadot", "AVAX": "avalanche-2",
    "LINK": "chainlink", "NEAR": "near", "SUI": "sui",
    "APT": "aptos", "TON": "the-open-network", "INJ": "injective-protocol",
    "SEI": "sei-network", "TIA": "celestia", "JUP": "jupiter-exchange-solana",
    "ATOM": "cosmos", "UNI": "uniswap", "RUNE": "thorchain",
    "ARB": "arbitrum", "OP": "optimism", "MATIC": "matic-network",
    "LTC": "litecoin", "BCH": "bitcoin-cash", "TRX": "tron",
    "FIL": "filecoin", "ICP": "internet-computer", "ETC": "ethereum-classic",
}

FARSIDE_BTC_ETF_URL = "https://farside.co.uk/btc/"  # HTML, парсится через regex

# ============================================================
# Helpers
# ============================================================

def _get_json(url: str, params: dict | None = None) -> dict | list | None:
    try:
        resp = requests.get(
            url, params=params, timeout=REQUEST_TIMEOUT,
            headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
        )
        if resp.status_code == 429:
            logger.warning("Rate limited at %s, backing off 30s", url)
            time.sleep(30)
            return None
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        logger.warning("GET %s failed: %s", url, e)
        return None


def _get_text(url: str, browser: bool = False) -> str | None:
    headers = BROWSER_HEADERS if browser else {"User-Agent": USER_AGENT}
    try:
        resp = requests.get(url, timeout=REQUEST_TIMEOUT, headers=headers)
        resp.raise_for_status()
        return resp.text
    except Exception as e:
        logger.warning("GET %s failed: %s", url, e)
        return None


def _get_text_cloudflare(url: str) -> str | None:
    """Для сайтов за Cloudflare (farside.co.uk). Требует cloudscraper."""
    if cloudscraper is None:
        logger.warning(
            "cloudscraper not installed, cannot fetch %s. Run: pip install cloudscraper",
            url,
        )
        return None
    try:
        scraper = cloudscraper.create_scraper(
            browser={"browser": "chrome", "platform": "windows", "mobile": False},
        )
        resp = scraper.get(url, timeout=REQUEST_TIMEOUT + 10)
        if resp.status_code != 200:
            logger.warning("cloudscraper GET %s -> %s", url, resp.status_code)
            return None
        return resp.text
    except Exception as e:
        logger.warning("cloudscraper GET %s failed: %s", url, e)
        return None


def _save_metrics(rows: list[dict]) -> int:
    """rows = [{'symbol', 'timestamp', 'source', 'metric_name', 'value', 'raw_value'}, …]"""
    if not rows:
        return 0
    from crypto_analysis.models import OnchainData
    from django.db import close_old_connections

    close_old_connections()
    objs = [OnchainData(**r) for r in rows]
    try:
        OnchainData.objects.bulk_create(objs, ignore_conflicts=True)
        return len(objs)
    except Exception:
        logger.exception("OnchainData bulk_create failed")
        saved = 0
        for o in objs:
            try:
                o.save()
                saved += 1
            except Exception:
                pass
        return saved


# ============================================================
# 1. CoinGecko /global (BTC/ETH dominance, total mcap, 24h vol)
# ============================================================

def fetch_coingecko_global() -> list[dict]:
    data = _get_json("https://api.coingecko.com/api/v3/global")
    if not data or "data" not in data:
        return []
    d = data["data"]
    now = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    mcap_pct = d.get("market_cap_percentage", {})
    rows = []

    def _row(metric, value, raw=None, symbol="GLOBAL"):
        if value is None:
            return
        rows.append({
            "symbol": symbol, "timestamp": now,
            "source": "coingecko_global", "metric_name": metric,
            "value": float(value), "raw_value": float(raw) if raw is not None else None,
        })

    _row("btc_dominance_pct", mcap_pct.get("btc"))
    _row("eth_dominance_pct", mcap_pct.get("eth"))
    total_mcap = (d.get("total_market_cap") or {}).get("usd")
    total_vol = (d.get("total_volume") or {}).get("usd")
    _row("total_mcap_usd", total_mcap)
    _row("total_volume_24h_usd", total_vol)
    _row("active_cryptos", d.get("active_cryptocurrencies"))
    _row("markets_count", d.get("markets"))
    mcap_change = d.get("market_cap_change_percentage_24h_usd")
    _row("total_mcap_change_24h_pct", mcap_change)
    return rows


# ============================================================
# 2. CoinGecko /global/decentralized_finance_defi (DeFi TVL)
# ============================================================

def fetch_coingecko_defi() -> list[dict]:
    data = _get_json("https://api.coingecko.com/api/v3/global/decentralized_finance_defi")
    if not data or "data" not in data:
        return []
    d = data["data"]
    now = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    rows = []

    def _num(x):
        try:
            return float(x) if x is not None else None
        except (TypeError, ValueError):
            return None

    defi_mcap = _num(d.get("defi_market_cap"))
    eth_mcap = _num(d.get("eth_market_cap"))
    defi_to_eth = _num(d.get("defi_to_eth_ratio"))
    defi_dom = _num(d.get("defi_dominance"))
    trading_vol = _num(d.get("trading_volume_24h"))
    top_coin_def = _num(d.get("top_coin_defi_dominance"))

    for metric, val in [
        ("defi_mcap_usd", defi_mcap),
        ("eth_mcap_usd_per_defi_calc", eth_mcap),
        ("defi_to_eth_ratio", defi_to_eth),
        ("defi_dominance_pct", defi_dom),
        ("defi_trading_volume_24h_usd", trading_vol),
        ("top_defi_coin_dominance_pct", top_coin_def),
    ]:
        if val is None:
            continue
        rows.append({
            "symbol": "GLOBAL", "timestamp": now,
            "source": "coingecko_defi", "metric_name": metric,
            "value": val, "raw_value": None,
        })
    return rows


# ============================================================
# 3. CoinGecko per-coin circulating/total supply
# ============================================================

def fetch_coingecko_coin_supply(symbols: list[str]) -> list[dict]:
    """symbols like ['BTC', 'ETH', ...]; для неизвестных пар просто пропустит."""
    rows = []
    now = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    ids = [COINGECKO_COIN_IDS[s] for s in symbols if s in COINGECKO_COIN_IDS]
    if not ids:
        return []

    # Batch endpoint: /coins/markets?ids=bitcoin,ethereum&vs_currency=usd
    data = _get_json(
        "https://api.coingecko.com/api/v3/coins/markets",
        params={"vs_currency": "usd", "ids": ",".join(ids), "sparkline": "false"},
    )
    if not isinstance(data, list):
        return []

    id_to_symbol = {v: k for k, v in COINGECKO_COIN_IDS.items()}
    for coin in data:
        cid = coin.get("id")
        sym = id_to_symbol.get(cid)
        if not sym:
            continue
        for metric, val in [
            ("circulating_supply", coin.get("circulating_supply")),
            ("total_supply", coin.get("total_supply")),
            ("max_supply", coin.get("max_supply")),
            ("market_cap_usd", coin.get("market_cap")),
            ("fully_diluted_valuation_usd", coin.get("fully_diluted_valuation")),
            ("ath_change_pct", coin.get("ath_change_percentage")),
            ("atl_change_pct", coin.get("atl_change_percentage")),
            ("market_cap_rank", coin.get("market_cap_rank")),
        ]:
            if val is None:
                continue
            try:
                rows.append({
                    "symbol": sym, "timestamp": now,
                    "source": "coingecko_coin", "metric_name": metric,
                    "value": float(val), "raw_value": None,
                })
            except (TypeError, ValueError):
                continue
    return rows


# ============================================================
# 4. DefiLlama stablecoins (free, без ключа)
# ============================================================

def fetch_defillama_stablecoins() -> list[dict]:
    data = _get_json("https://stablecoins.llama.fi/stablecoins?includePrices=false")
    if not data or "peggedAssets" not in data:
        return []
    now = datetime.now(timezone.utc).replace(second=0, microsecond=0)

    total_supply = 0.0
    per_coin = {}  # symbol → supply_usd
    for asset in data["peggedAssets"]:
        sym = (asset.get("symbol") or "").upper()
        circ = (asset.get("circulating") or {}).get("peggedUSD")
        if circ is None:
            continue
        try:
            circ_f = float(circ)
        except (TypeError, ValueError):
            continue
        total_supply += circ_f
        if sym in ("USDT", "USDC", "DAI", "TUSD", "FDUSD", "USDE", "PYUSD"):
            per_coin[sym] = circ_f

    rows = [{
        "symbol": "GLOBAL", "timestamp": now,
        "source": "defillama_stables", "metric_name": "stablecoin_mcap_total_usd",
        "value": total_supply, "raw_value": None,
    }]
    for sym, val in per_coin.items():
        rows.append({
            "symbol": "GLOBAL", "timestamp": now,
            "source": "defillama_stables",
            "metric_name": f"stable_{sym}_supply_usd",
            "value": val, "raw_value": None,
        })
    return rows


# ============================================================
# 5. FarSide BTC ETF net flows (HTML page, публично)
# ============================================================

# Новый формат FarSide (2025+): <tr>...<td><span class="tabletext">DD Mon YYYY</span></td>
#                                  <td>...</td>...<td>TOTAL</td></tr>
# Последний td — сумма всех провайдеров (Total) в млн. USD.
# Отрицательные значения = <span class="redFont">(xx.y)</span>, положительные — просто число.
_FARSIDE_ROW_RE = re.compile(
    r"<tr[^>]*>\s*<td[^>]*>\s*<span[^>]*>\s*"
    r"(\d{2}\s+[A-Za-z]{3}\s+\d{4})"
    r"\s*</span>\s*</td>(.*?)</tr>",
    re.DOTALL,
)
_FARSIDE_CELL_RE = re.compile(
    r"<td[^>]*>\s*<div[^>]*>\s*<span[^>]*>\s*"
    r"(?:<span[^>]*>)?([-\d.,()]+)(?:</span>)?"
    r"\s*</span>\s*</div>\s*</td>",
    re.DOTALL,
)


def _parse_farside_flow(cell: str) -> float | None:
    """'1,234.5' → 1234.5 ; '(567.8)' → -567.8 ; '-' → None."""
    cell = cell.strip()
    if not cell or cell in ("-", "—"):
        return None
    neg = cell.startswith("(") and cell.endswith(")")
    digits = re.sub(r"[^\d.\-]", "", cell.replace("(", "-"))
    try:
        val = float(digits)
        return -abs(val) if neg else val
    except ValueError:
        return None


def fetch_farside_btc_etf_flows() -> list[dict]:
    """
    BTC spot ETF daily net flows (USD millions → USD).
    FarSide за Cloudflare → используем cloudscraper. Если не установлен — skip.
    """
    html = _get_text_cloudflare(FARSIDE_BTC_ETF_URL)
    if not html:
        return []

    rows = []
    for m in _FARSIDE_ROW_RE.finditer(html):
        date_str, inner = m.group(1), m.group(2)
        try:
            dt = datetime.strptime(date_str, "%d %b %Y").replace(tzinfo=timezone.utc)
        except ValueError:
            continue
        cells = _FARSIDE_CELL_RE.findall(inner)
        if not cells:
            continue
        # Total — последний столбец с числом.
        net_flow_m = None
        for c in reversed(cells):
            parsed = _parse_farside_flow(c)
            if parsed is not None:
                net_flow_m = parsed
                break
        if net_flow_m is None:
            continue
        rows.append({
            "symbol": "BTC", "timestamp": dt,
            "source": "farside_etf", "metric_name": "btc_spot_etf_net_flow_usd_daily",
            "value": net_flow_m * 1_000_000.0, "raw_value": net_flow_m,
        })
    logger.info("FarSide BTC ETF: parsed %d daily rows", len(rows))
    return rows


# ============================================================
# 6. Blockchair BTC/ETH chain stats
# ============================================================

def _fetch_blockchair_stats(chain: str, sym: str) -> list[dict]:
    """chain='bitcoin' | 'ethereum'; sym='BTC' | 'ETH'."""
    data = _get_json(f"https://api.blockchair.com/{chain}/stats")
    if not data or "data" not in data:
        return []
    d = data["data"]
    now = datetime.now(timezone.utc).replace(second=0, microsecond=0)

    rows = []
    def _row(metric, val):
        if val is None:
            return
        try:
            rows.append({
                "symbol": sym, "timestamp": now,
                "source": f"blockchair_{sym.lower()}",
                "metric_name": metric, "value": float(val), "raw_value": None,
            })
        except (TypeError, ValueError):
            pass

    _row("mempool_tx_count", d.get("mempool_transactions"))
    _row("mempool_size_bytes", d.get("mempool_size"))
    _row("tx_24h", d.get("transactions_24h"))
    _row("blocks_24h", d.get("blocks_24h"))
    _row("avg_tx_fee_usd_24h", d.get("average_transaction_fee_24h"))
    _row("median_tx_fee_usd_24h", d.get("median_transaction_fee_24h"))

    if chain == "bitcoin":
        _row("hashrate_24h_ehs", d.get("hashrate_24h"))
        _row("difficulty", d.get("difficulty"))
        _row("circulation_sats", d.get("circulation"))
        _row("inflation_24h_usd", d.get("inflation_usd_24h"))
    elif chain == "ethereum":
        _row("gas_price_gwei", d.get("average_simple_transaction_fee_24h"))
        _row("eth_circulation_wei", d.get("circulation"))

    return rows


def fetch_blockchair_btc() -> list[dict]:
    return _fetch_blockchair_stats("bitcoin", "BTC")


def fetch_blockchair_eth() -> list[dict]:
    return _fetch_blockchair_stats("ethereum", "ETH")


# ============================================================
# 7. Mempool.space — BTC real-time mempool / fees
# ============================================================

def fetch_mempool_space() -> list[dict]:
    now = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    rows = []

    fees = _get_json("https://mempool.space/api/v1/fees/recommended")
    if isinstance(fees, dict):
        for metric, key in [
            ("fee_fast_sat_vb", "fastestFee"),
            ("fee_30m_sat_vb", "halfHourFee"),
            ("fee_1h_sat_vb", "hourFee"),
            ("fee_economy_sat_vb", "economyFee"),
            ("fee_minimum_sat_vb", "minimumFee"),
        ]:
            val = fees.get(key)
            if val is None:
                continue
            rows.append({
                "symbol": "BTC", "timestamp": now,
                "source": "mempool_space", "metric_name": metric,
                "value": float(val), "raw_value": None,
            })

    mempool = _get_json("https://mempool.space/api/mempool")
    if isinstance(mempool, dict):
        for metric, key in [
            ("mempool_count", "count"),
            ("mempool_vsize", "vsize"),
            ("mempool_total_fee_sat", "total_fee"),
        ]:
            val = mempool.get(key)
            if val is None:
                continue
            rows.append({
                "symbol": "BTC", "timestamp": now,
                "source": "mempool_space", "metric_name": metric,
                "value": float(val), "raw_value": None,
            })

    hashrate = _get_json("https://mempool.space/api/v1/mining/hashrate/3d")
    if isinstance(hashrate, dict):
        curr = hashrate.get("currentHashrate")
        curr_diff = hashrate.get("currentDifficulty")
        if curr is not None:
            rows.append({
                "symbol": "BTC", "timestamp": now,
                "source": "mempool_space", "metric_name": "hashrate_eh_s",
                "value": float(curr) / 1e18, "raw_value": float(curr),
            })
        if curr_diff is not None:
            rows.append({
                "symbol": "BTC", "timestamp": now,
                "source": "mempool_space", "metric_name": "difficulty",
                "value": float(curr_diff), "raw_value": None,
            })

    return rows


# ============================================================
# Orchestration
# ============================================================

def collect_onchain_fast(symbols: list[str] | None = None) -> int:
    """
    Быстрый цикл: метрики, которые часто меняются (global mcap, mempool, fees).
    Цель: каждые 5-10 минут.
    """
    rows = []
    rows.extend(fetch_coingecko_global())
    time.sleep(1.5)
    rows.extend(fetch_mempool_space())
    time.sleep(1.0)
    n = _save_metrics(rows)
    logger.info("Onchain FAST cycle: +%d rows (mcap, mempool, fees)", n)
    return n


def collect_onchain_slow(symbols: list[str] | None = None) -> int:
    """
    Медленный цикл: стабильные метрики (stablecoin supply, ETF flows,
    blockchain stats, per-coin supply).
    Цель: каждые 1-6 часов.
    """
    rows = []

    rows.extend(fetch_coingecko_defi())
    time.sleep(1.5)

    if symbols:
        base_syms = [s.replace("USDT", "").replace("/USDT", "").replace("_USDT", "")
                     for s in symbols]
        base_syms = list(dict.fromkeys(base_syms))
        rows.extend(fetch_coingecko_coin_supply(base_syms))
        time.sleep(2.0)

    rows.extend(fetch_defillama_stablecoins())
    time.sleep(1.5)

    rows.extend(fetch_blockchair_btc())
    time.sleep(1.0)
    rows.extend(fetch_blockchair_eth())
    time.sleep(1.0)

    rows.extend(fetch_farside_btc_etf_flows())

    n = _save_metrics(rows)
    logger.info("Onchain SLOW cycle: +%d rows (DeFi, stables, chain stats, ETF flows)", n)
    return n


def collect_onchain_loop(
    fast_interval_min: int = 10,
    slow_interval_min: int = 60,
    symbols: list[str] | None = None,
):
    """
    Бесконечный цикл с двумя таймингами.
    """
    logger.info(
        "Onchain collector loop started (fast=%d min, slow=%d min, symbols=%d)",
        fast_interval_min, slow_interval_min, len(symbols or []),
    )
    last_slow = 0.0
    slow_sec = slow_interval_min * 60

    while True:
        try:
            collect_onchain_fast(symbols)
        except Exception:
            logger.exception("Onchain fast cycle error")

        if time.time() - last_slow >= slow_sec:
            try:
                collect_onchain_slow(symbols)
                last_slow = time.time()
            except Exception:
                logger.exception("Onchain slow cycle error")

        time.sleep(fast_interval_min * 60)
