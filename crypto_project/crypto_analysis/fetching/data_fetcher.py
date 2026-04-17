import os
import time
import asyncio
import platform
import logging
from datetime import datetime, timezone, timedelta

import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning, module="yfinance")

if platform.system() == "Windows":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

import ccxt
import ccxt.async_support as ccxt_async
import yfinance as yf
import pandas as pd
import requests
from dotenv import load_dotenv
from django.db.models import Max
from django.db import close_old_connections
from asgiref.sync import sync_to_async
from concurrent.futures import ThreadPoolExecutor, as_completed

from crypto_analysis.models import MarketData

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

HISTORY_DAYS = 365 * 6
DERIV_REQUEST_PAUSE_SEC = 0.2
DERIV_MAX_RETRIES = 5
DERIV_RETRY_BACKOFF_BASE = 3.0
DERIV_SESSION_TIMEOUT = 30


def get_default_start_date():
    start_date = datetime.now() - timedelta(days=HISTORY_DAYS)
    return int(start_date.timestamp() * 1000)


def get_traditional_assets():
    traditional_assets_str = os.getenv("TRADITIONAL_ASSETS", "")
    if not traditional_assets_str:
        return {}

    assets = {}
    for asset in traditional_assets_str.split(","):
        if ":" in asset:
            ticker, name = asset.split(":", 1)
            assets[ticker.strip()] = name.strip()

    return assets


def get_since(last_date, default_start_date):
    return int(last_date.timestamp() * 1000) if last_date else default_start_date


@sync_to_async
def get_last_date(symbol):
    try:
        last_date = MarketData.objects.filter(cryptocurrency=symbol).aggregate(
            Max("date")
        )["date__max"]
        logger.info(f"Последняя дата для {symbol}: {last_date}")
        return last_date
    except Exception as e:
        logger.error(f"Ошибка при получении последней даты: {str(e)}")
        return None


@sync_to_async
def store_data_bulk(all_data):
    close_old_connections()
    if not all_data:
        return

    grouped_data = {}
    for item in all_data:
        symbol, exchange, timestamp = item[0], item[1], item[2]
        key = (symbol, timestamp)
        if key not in grouped_data:
            grouped_data[key] = []
        grouped_data[key].append(item)

    averaged_records = []
    for key in grouped_data:
        symbol, timestamp = key
        group = grouped_data[key]

        opens = [x[3] for x in group]
        highs = [x[4] for x in group]
        lows = [x[5] for x in group]
        closes = [x[6] for x in group]
        volumes = [x[7] for x in group]

        avg_open = sum(opens) / len(opens)
        max_high = max(highs)
        min_low = min(lows)
        avg_close = sum(closes) / len(closes)
        total_volume = sum(volumes)

        averaged_records.append(
            (symbol, timestamp, avg_open, max_high, min_low, avg_close, total_volume)
        )

    existing = set(
        MarketData.objects.filter(
            cryptocurrency__in=[d[0] for d in averaged_records],
            date__in=[
                datetime.fromtimestamp(d[1] / 1000, tz=timezone.utc)
                for d in averaged_records
            ],
        ).values_list("cryptocurrency", "date")
    )

    new_data = [
        MarketData(
            cryptocurrency=symbol,
            date=datetime.fromtimestamp(timestamp / 1000, tz=timezone.utc),
            open_price=open,
            high_price=high,
            low_price=low,
            close_price=close,
            volume=volume,
        )
        for (symbol, timestamp, open, high, low, close, volume) in averaged_records
        if (symbol, datetime.fromtimestamp(timestamp / 1000, tz=timezone.utc))
        not in existing
    ]

    if new_data:
        MarketData.objects.bulk_create(new_data, batch_size=1000)
        logger.info(f"Сохранено {len(new_data)} агрегированных записей")
    else:
        logger.info("Нет новых данных для сохранения")


async def fetch_and_store_data(exchange, symbol, since, timeframe):
    retries, all_data = 3, []

    while retries > 0:
        try:
            data = await exchange.fetch_ohlcv(symbol, timeframe, since=since)
            if not data:
                logger.info(f"Нет новых данных для {symbol}")
                break

            logger.info(f"Получено {len(data)} записей для {symbol}")
            all_data.extend([(symbol, exchange.id, *record) for record in data])
            since = data[-1][0] + 1
            retries = 3

        except ccxt.NetworkError as e:
            retries -= 1
            logger.warning(f"Ошибка сети: {e}. Попыток: {retries}")
            await asyncio.sleep(60 * (4 - retries))
        except Exception as e:
            logger.error(f"Ошибка: {e}")
            break

    await store_data_bulk(all_data)


async def process_exchange(exchange, symbols, default_start_date, timeframe, last_dates):
    logger.info(f"Обработка биржи: {exchange.id}")

    try:
        await exchange.load_markets()

        tasks = [
            fetch_and_store_data(
                exchange,
                symbol,
                get_since(last_dates.get(symbol), default_start_date),
                timeframe,
            )
            for symbol in symbols
            if symbol in exchange.markets
        ]

        await asyncio.gather(*tasks)

    except Exception as e:
        logger.error(f"Ошибка на бирже {exchange.id}: {str(e)}")
    finally:
        await exchange.close()


async def fetch_crypto_data():
    exchanges = [ccxt_async.bybit()]
    from django.conf import settings as django_settings
    # Объединяем CRYPTOPAIRS и SIGNAL_PAIRS без дублей, т.к. обучение/данные
    # должны покрывать как фоновые, так и сигнальные пары.
    symbols_set = set(django_settings.CRYPTOPAIRS) | set(django_settings.SIGNAL_PAIRS)
    symbols = sorted(symbols_set)
    timeframe = "1h"
    default_start_date = get_default_start_date()

    logger.info(f"Загрузка криптовалютных данных для пар: {symbols}")

    # Последняя дата по каждой паре — один раз (иначе лог x2 из-за двух бирж)
    last_dates = {}
    for symbol in symbols:
        last_dates[symbol] = await get_last_date(symbol)

    await asyncio.gather(
        *[
            process_exchange(exchange, symbols, default_start_date, timeframe, last_dates)
            for exchange in exchanges
        ]
    )

    logger.info("Загрузка криптовалютных данных завершена")


def get_scalar(val, colname, ticker, i, logger):
    if isinstance(val, (list, tuple)):
        if len(val) == 0:
            return None
        val = val[0]
    if (
        hasattr(val, "shape")
        and hasattr(val, "__getitem__")
        and getattr(val, "shape", None)
        and val.shape != ()
    ):
        # Дубликаты столбцов (напр. два Open) → берём первый элемент
        try:
            val = val.iloc[0] if hasattr(val, "iloc") else val.flat[0]
        except Exception:
            logger.error(f"{ticker} строка {i}: {colname} — массив: {val}")
            return None
    if hasattr(val, "item"):
        try:
            val = val.item()
        except Exception as e:
            logger.error(
                f"{ticker} строка {i}: {colname} — ошибка .item(): {e}, значение: {val}"
            )
            return None
    try:
        return float(val)
    except Exception as e:
        logger.error(
            f"{ticker} строка {i}: {colname} — не удалось привести к float: {e}, значение: {val}"
        )
        return None


def _yf_download_safe(ticker, interval, period="max", retries=3):
    """Download with retry and MultiIndex flattening."""
    for attempt in range(retries):
        try:
            df = yf.download(
                ticker, interval=interval, period=period,
                auto_adjust=True, repair=True, threads=False, progress=False,
            )
            if df is None or not hasattr(df, "empty"):
                continue
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.droplevel(1)
            if df.empty or len(df) == 0:
                continue
            return df
        except Exception as e:
            logger.warning(f"yfinance {ticker} ({interval}) attempt {attempt+1}/{retries}: {e}")
            time.sleep(1)
    return None


def fetch_and_save_ticker_data(args):
    ticker, name = args
    try:
        logger.info(f"Загрузка данных для {ticker} ({name})...")
        df = _yf_download_safe(ticker, interval="1h")
        if df is None:
            logger.warning(f"Нет часовых данных для {ticker}, пробую дневные...")
            df = _yf_download_safe(ticker, interval="1d")
            if df is None:
                logger.warning(f"Нет данных для {ticker} даже на дневном интервале.")
                return f"{ticker}: нет данных"
        logger.info(f"Загружено {len(df)} записей для {ticker}")
        df = df.reset_index()
        date_col = None
        for candidate in ["Datetime", "Date", "index"]:
            if candidate in df.columns:
                date_col = candidate
                break
        if date_col is None:
            logger.warning(f"Не найден столбец даты для {ticker}")
            return f"{ticker}: нет столбца даты"
        logger.info(f"Получение существующих дат для {ticker}...")
        existing_dates = set(
            MarketData.objects.filter(cryptocurrency=name).values_list(
                "date", flat=True
            )
        )
        logger.info(f"Найдено {len(existing_dates)} существующих записей для {ticker}.")
        new_records = []
        skipped = 0
        for i, (_, row) in enumerate(df.iterrows()):
            try:
                dt = row[date_col]
                if hasattr(dt, "item"):
                    dt = dt.item()
            except Exception as e:
                logger.error(f"Ошибка извлечения даты для {ticker} на строке {i}: {e}")
                continue
            if pd.isna(dt) or dt is None:
                continue
            if not isinstance(dt, pd.Timestamp):
                try:
                    dt = pd.to_datetime(dt)
                except Exception as e:
                    logger.error(
                        f"Ошибка преобразования даты для {ticker} на строке {i}: {e}"
                    )
                    continue
            if pd.isna(dt):
                continue
            try:
                if dt.tz is None:
                    dt = dt.tz_localize("UTC")
                elif str(dt.tz) != "UTC":
                    dt = dt.tz_convert("UTC")
            except Exception as e:
                logger.error(f"Ошибка локализации даты для {ticker} на строке {i}: {e}")
                continue
            if dt in existing_dates:
                skipped += 1
                continue
            open_price = get_scalar(row["Open"], "Open", ticker, i, logger)
            high_price = get_scalar(row["High"], "High", ticker, i, logger)
            low_price = get_scalar(row["Low"], "Low", ticker, i, logger)
            close_price = get_scalar(row["Close"], "Close", ticker, i, logger)
            volume_value = get_scalar(row["Volume"], "Volume", ticker, i, logger)
            if None in (open_price, high_price, low_price, close_price, volume_value):
                continue
            if pd.isna(volume_value):
                volume_value = 0.0
            new_records.append(
                MarketData(
                    cryptocurrency=name,
                    date=dt,
                    open_price=open_price,
                    high_price=high_price,
                    low_price=low_price,
                    close_price=close_price,
                    volume=volume_value,
                )
            )
        if new_records:
            MarketData.objects.bulk_create(new_records)
            logger.info(f"Сохранено {len(new_records)} новых записей для {ticker}.")
        return f"{ticker}: сохранено {len(new_records)}, пропущено {skipped}"
    except Exception as e:
        logger.error(f"Непредвиденная ошибка при загрузке {ticker}: {str(e)}")
        return f"{ticker}: ошибка - {str(e)}"


def fetch_traditional_assets():
    traditional_assets = get_traditional_assets()
    if not traditional_assets:
        logger.info(
            "Традиционные активы не настроены в переменной окружения TRADITIONAL_ASSETS"
        )
        return
    logger.info(f"Загрузка традиционных активов: {list(traditional_assets.keys())}")
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(fetch_and_save_ticker_data, traditional_assets.items()))
    for result in results:
        logger.info(result)
    logger.info("Загрузка традиционных активов завершена")


def fetch_fear_greed_index():
    """
    Загрузка исторического Fear & Greed Index и запись в SentimentData
    (source='fear_greed', symbol='GLOBAL').

    ВАЖНО (миграция): ранее данные писались в MarketData.FEAR_GREED как
    fake-OHLCV ряд (close_price = raw value 0..100). Это семантически
    неверно — индекс не является рыночными ценами. С апреля 2026 F&G
    хранится ТОЛЬКО в SentimentData. Единая точка чтения для ML —
    SentimentData.filter(source='fear_greed'). См. также
    sentiment_collector.backfill_fear_greed (та же логика, но для
    real-time цикла). Обе функции идемпотентны и совместимы.
    """
    logger.info("Загрузка индекса страха и жадности...")

    try:
        from crypto_analysis.models import SentimentData

        url = "https://api.alternative.me/fng/?limit=0&format=json"
        resp = requests.get(url, timeout=30)

        if resp.status_code != 200:
            logger.error(f"Ошибка загрузки F&G Index: {resp.status_code}")
            return

        data = resp.json().get("data", [])
        if not data:
            logger.warning("F&G API вернул пустой список данных")
            return

        existing_dates = set(
            SentimentData.objects
            .filter(source="fear_greed", symbol="GLOBAL")
            .values_list("timestamp__date", flat=True)
        )

        objs = []
        for entry in data:
            ts_unix = int(entry["timestamp"])
            value = float(entry["value"])
            dt = datetime.fromtimestamp(ts_unix, tz=timezone.utc).replace(
                hour=12, minute=0, second=0, microsecond=0
            )
            if dt.date() in existing_dates:
                continue
            normalized = (value - 50) / 50.0
            objs.append(SentimentData(
                symbol="GLOBAL",
                timestamp=dt,
                source="fear_greed",
                sentiment_score=round(normalized, 4),
                raw_value=value,
                volume_score=None,
            ))
            existing_dates.add(dt.date())

        if objs:
            SentimentData.objects.bulk_create(objs, ignore_conflicts=True)
        logger.info(
            f"Fear & Greed Index: загружено {len(objs)} записей в SentimentData"
        )

    except Exception as e:
        logger.error(f"Ошибка при загрузке индекса страха и жадности: {str(e)}")


# =====================================================================
# Деривативные данные Bybit: funding, OI, long/short ratio
# =====================================================================

def _get_bybit_http_session():
    """Публичная сессия pybit (без ключей) для market-эндпоинтов."""
    from pybit.unified_trading import HTTP
    return HTTP(testnet=False, timeout=DERIV_SESSION_TIMEOUT)


def _bybit_symbol(pair: str) -> str:
    """BTC/USDT → BTCUSDT, BTC_USDT → BTCUSDT."""
    return pair.replace("/", "").replace("_", "")


def _get_signal_pairs():
    from django.conf import settings as django_settings
    pairs = set(django_settings.CRYPTOPAIRS) | set(django_settings.SIGNAL_PAIRS)
    return sorted(pairs)


DERIV_MAX_WORKERS = 5


def fetch_derivatives_data():
    """Загрузить funding rate, OI, long/short ratio для всех пар (параллельно)."""
    pairs = _get_signal_pairs()
    logger.info(f"Загрузка деривативных данных для {len(pairs)} пар...")

    tasks = []
    for pair in pairs:
        symbol = _bybit_symbol(pair)
        safe_pair = pair.replace("/", "_")
        tasks.append(("funding", _fetch_funding_history, symbol, safe_pair))
        tasks.append(("oi", _fetch_oi_history, symbol, safe_pair))
        tasks.append(("ls", _fetch_ls_ratio_history, symbol, safe_pair))

    def _run_deriv_task(task):
        label, fn, sym, sp = task
        try:
            close_old_connections()
            fn(sym, sp)
        except Exception as e:
            logger.warning(f"{label.upper()} {sp}: {e}")

    with ThreadPoolExecutor(max_workers=DERIV_MAX_WORKERS) as pool:
        list(pool.map(_run_deriv_task, tasks))

    logger.info("Загрузка деривативных данных завершена")


def _backfill_pages(fetch_fn, symbol, safe_pair, end_ms, stop_ms,
                    parse_fn, save_fn, page_limit, ts_field, label):
    """
    Универсальная обратная пагинация для Bybit V5 market-эндпоинтов.

    Bybit возвращает данные от новых к старым. Мы двигаемся назад:
    endTime → min(timestamps) - 1 → ... → stop_ms.

    Грузит всё до конца (без лимита страниц), с ретраями и паузами.
    """
    saved = 0
    end_cursor = end_ms
    pages = 0
    consecutive_errors = 0

    while end_cursor > stop_ms:
        resp = None
        for attempt in range(1, DERIV_MAX_RETRIES + 1):
            try:
                resp = fetch_fn(endTime=end_cursor, limit=page_limit)
                consecutive_errors = 0
                break
            except Exception as e:
                if attempt >= DERIV_MAX_RETRIES:
                    logger.warning(
                        f"{label} API {symbol}: {e} "
                        f"(все {DERIV_MAX_RETRIES} попыток исчерпаны)"
                    )
                    consecutive_errors += 1
                    resp = None
                else:
                    backoff = DERIV_RETRY_BACKOFF_BASE * attempt
                    logger.info(
                        f"  {label} {symbol}: таймаут, повтор "
                        f"{attempt}/{DERIV_MAX_RETRIES} через {backoff:.0f}с..."
                    )
                    time.sleep(backoff)

        if resp is None:
            if consecutive_errors >= 2:
                logger.warning(
                    f"  {label} {safe_pair}: 2 подряд неудачных страницы, "
                    f"прерываем (продолжим на след. запуске)"
                )
                break
            time.sleep(DERIV_RETRY_BACKOFF_BASE * 2)
            continue

        items = resp.get("result", {}).get("list", [])
        if not items:
            break

        new_count = save_fn(items)
        saved += new_count
        pages += 1

        timestamps = [int(item[ts_field]) for item in items]
        end_cursor = min(timestamps) - 1

        if pages % 50 == 0:
            logger.info(
                f"  {label} {safe_pair}: страниц={pages}, записей=+{saved}..."
            )

        if len(items) < page_limit:
            break

        time.sleep(DERIV_REQUEST_PAUSE_SEC)

    return saved, pages


def _fetch_funding_history(symbol: str, safe_pair: str):
    from crypto_analysis.models import DerivativesData

    session = _get_bybit_http_session()
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    floor_ms = int((datetime.now(timezone.utc) - timedelta(days=HISTORY_DAYS)).timestamp() * 1000)

    earliest = (
        DerivativesData.objects
        .filter(cryptocurrency=safe_pair, funding_rate__isnull=False)
        .order_by("date").first()
    )
    latest = (
        DerivativesData.objects
        .filter(cryptocurrency=safe_pair, funding_rate__isnull=False)
        .order_by("-date").first()
    )

    def _fetch_page(**kwargs):
        return session.get_funding_rate_history(
            category="linear", symbol=symbol, **kwargs)

    def _save_batch(items):
        records = []
        for item in items:
            ts_ms = int(item["fundingRateTimestamp"])
            dt = datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc)
            records.append((dt, float(item["fundingRate"])))

        existing = set(
            DerivativesData.objects
            .filter(cryptocurrency=safe_pair, date__in=[r[0] for r in records])
            .values_list("date", flat=True)
        )
        new = [
            DerivativesData(cryptocurrency=safe_pair, date=dt, funding_rate=rate)
            for dt, rate in records if dt not in existing
        ]
        if new:
            DerivativesData.objects.bulk_create(new, ignore_conflicts=True)
        return len(new)

    total = 0

    if latest:
        n, _ = _backfill_pages(
            _fetch_page, symbol, safe_pair,
            end_ms=now_ms,
            stop_ms=int(latest.date.timestamp() * 1000),
            parse_fn=None, save_fn=_save_batch,
            page_limit=200, ts_field="fundingRateTimestamp", label="Funding",
        )
        total += n

    if earliest:
        earliest_ms = int(earliest.date.timestamp() * 1000)
        if earliest_ms > floor_ms:
            n, p = _backfill_pages(
                _fetch_page, symbol, safe_pair,
                end_ms=earliest_ms - 1,
                stop_ms=floor_ms,
                parse_fn=None, save_fn=_save_batch,
                page_limit=200, ts_field="fundingRateTimestamp", label="Funding",
            )
            total += n
    elif not latest:
        n, p = _backfill_pages(
            _fetch_page, symbol, safe_pair,
            end_ms=now_ms,
            stop_ms=floor_ms,
            parse_fn=None, save_fn=_save_batch,
            page_limit=200, ts_field="fundingRateTimestamp", label="Funding",
        )
        total += n

    if total:
        logger.info(f"  Funding {safe_pair}: +{total} записей")


def _fetch_oi_history(symbol: str, safe_pair: str):
    from crypto_analysis.models import DerivativesData

    session = _get_bybit_http_session()
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    floor_ms = int((datetime.now(timezone.utc) - timedelta(days=HISTORY_DAYS)).timestamp() * 1000)

    earliest = (
        DerivativesData.objects
        .filter(cryptocurrency=safe_pair, open_interest__isnull=False)
        .order_by("date").first()
    )
    latest = (
        DerivativesData.objects
        .filter(cryptocurrency=safe_pair, open_interest__isnull=False)
        .order_by("-date").first()
    )

    def _fetch_page(**kwargs):
        return session.get_open_interest(
            category="linear", symbol=symbol, intervalTime="1h", **kwargs)

    def _save_batch(items):
        records = []
        for item in items:
            ts_ms = int(item["timestamp"])
            dt = datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc)
            records.append((dt, float(item["openInterest"])))

        existing = set(
            DerivativesData.objects
            .filter(cryptocurrency=safe_pair, date__in=[r[0] for r in records])
            .values_list("date", flat=True)
        )

        to_create = [
            DerivativesData(cryptocurrency=safe_pair, date=dt, open_interest=oi)
            for dt, oi in records if dt not in existing
        ]
        to_update = [(dt, oi) for dt, oi in records if dt in existing]

        if to_create:
            DerivativesData.objects.bulk_create(to_create, ignore_conflicts=True)
        for dt, oi in to_update:
            DerivativesData.objects.filter(
                cryptocurrency=safe_pair, date=dt
            ).update(open_interest=oi)

        return len(to_create)

    total = 0

    if latest:
        n, _ = _backfill_pages(
            _fetch_page, symbol, safe_pair,
            end_ms=now_ms,
            stop_ms=int(latest.date.timestamp() * 1000),
            parse_fn=None, save_fn=_save_batch,
            page_limit=200, ts_field="timestamp", label="OI",
        )
        total += n

    if earliest:
        earliest_ms = int(earliest.date.timestamp() * 1000)
        if earliest_ms > floor_ms:
            n, p = _backfill_pages(
                _fetch_page, symbol, safe_pair,
                end_ms=earliest_ms - 1,
                stop_ms=floor_ms,
                parse_fn=None, save_fn=_save_batch,
                page_limit=200, ts_field="timestamp", label="OI",
            )
            total += n
    elif not latest:
        n, p = _backfill_pages(
            _fetch_page, symbol, safe_pair,
            end_ms=now_ms,
            stop_ms=floor_ms,
            parse_fn=None, save_fn=_save_batch,
            page_limit=200, ts_field="timestamp", label="OI",
        )
        total += n

    if total:
        logger.info(f"  OI {safe_pair}: +{total} записей")


def _fetch_ls_ratio_history(symbol: str, safe_pair: str):
    from crypto_analysis.models import DerivativesData

    session = _get_bybit_http_session()
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    ls_floor = int(datetime(2020, 7, 20, tzinfo=timezone.utc).timestamp() * 1000)
    history_floor = int((datetime.now(timezone.utc) - timedelta(days=HISTORY_DAYS)).timestamp() * 1000)
    floor_ms = max(ls_floor, history_floor)

    earliest = (
        DerivativesData.objects
        .filter(cryptocurrency=safe_pair, long_ratio__isnull=False)
        .order_by("date").first()
    )
    latest = (
        DerivativesData.objects
        .filter(cryptocurrency=safe_pair, long_ratio__isnull=False)
        .order_by("-date").first()
    )

    def _fetch_page(**kwargs):
        return session.get_long_short_ratio(
            category="linear", symbol=symbol, period="1h", **kwargs)

    def _save_batch(items):
        records = []
        for item in items:
            ts_ms = int(item["timestamp"])
            dt = datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc)
            records.append((dt, float(item["buyRatio"]), float(item["sellRatio"])))

        existing = set(
            DerivativesData.objects
            .filter(cryptocurrency=safe_pair, date__in=[r[0] for r in records])
            .values_list("date", flat=True)
        )

        to_create = [
            DerivativesData(
                cryptocurrency=safe_pair, date=dt,
                long_ratio=buy_r, short_ratio=sell_r,
            )
            for dt, buy_r, sell_r in records if dt not in existing
        ]
        to_update = [(dt, buy_r, sell_r) for dt, buy_r, sell_r in records if dt in existing]

        if to_create:
            DerivativesData.objects.bulk_create(to_create, ignore_conflicts=True)
        for dt, buy_r, sell_r in to_update:
            DerivativesData.objects.filter(
                cryptocurrency=safe_pair, date=dt
            ).update(long_ratio=buy_r, short_ratio=sell_r)

        return len(to_create)

    total = 0

    if latest:
        n, _ = _backfill_pages(
            _fetch_page, symbol, safe_pair,
            end_ms=now_ms,
            stop_ms=int(latest.date.timestamp() * 1000),
            parse_fn=None, save_fn=_save_batch,
            page_limit=500, ts_field="timestamp", label="L/S",
        )
        total += n

    if earliest:
        earliest_ms = int(earliest.date.timestamp() * 1000)
        if earliest_ms > floor_ms:
            n, p = _backfill_pages(
                _fetch_page, symbol, safe_pair,
                end_ms=earliest_ms - 1,
                stop_ms=floor_ms,
                parse_fn=None, save_fn=_save_batch,
                page_limit=500, ts_field="timestamp", label="L/S",
            )
            total += n
    elif not latest:
        n, p = _backfill_pages(
            _fetch_page, symbol, safe_pair,
            end_ms=now_ms,
            stop_ms=floor_ms,
            parse_fn=None, save_fn=_save_batch,
            page_limit=500, ts_field="timestamp", label="L/S",
        )
        total += n

    if total:
        logger.info(f"  L/S {safe_pair}: +{total} записей")


async def run_complete_data_fetch():
    logger.info("Начинаем полную загрузку данных...")

    try:
        await fetch_crypto_data()

        await asyncio.to_thread(fetch_traditional_assets)

        await asyncio.to_thread(fetch_fear_greed_index)

        await asyncio.to_thread(fetch_derivatives_data)

        logger.info("Полная загрузка данных завершена успешно!")

    except Exception as e:
        logger.error(f"Ошибка при загрузке данных: {str(e)}")
        raise


def run_data_fetch_sync():
    asyncio.run(run_complete_data_fetch())
