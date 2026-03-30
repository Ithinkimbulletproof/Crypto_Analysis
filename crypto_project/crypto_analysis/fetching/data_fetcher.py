import os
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


def get_default_start_date():
    start_date = datetime.now() - timedelta(days=2655)  # 7 years + 100 days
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
    exchanges = [ccxt_async.binance(), ccxt_async.bybit()]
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


def fetch_and_save_ticker_data(args):
    ticker, name = args
    try:
        logger.info(f"Загрузка данных для {ticker} ({name})...")
        df = yf.download(
            ticker, interval="1h", period="max", auto_adjust=True, repair=True
        )
        if df is None or getattr(df, "empty", True):
            logger.warning(f"Нет часовых данных для {ticker}, пробую дневные...")
            df = yf.download(
                ticker, interval="1d", period="max", auto_adjust=True, repair=True
            )
            if df is None or getattr(df, "empty", True):
                logger.warning(f"Нет данных для {ticker} даже на дневном интервале.")
                return f"{ticker}: нет данных"
        if isinstance(df.columns, pd.MultiIndex):
            try:
                df.columns = df.columns.droplevel(1)
            except Exception as e:
                logger.error(f"{ticker}: не удалось сплющить MultiIndex: {e}")
                return f"{ticker}: ошибка MultiIndex - {e}"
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
    with ThreadPoolExecutor(max_workers=5) as executor:
        futures = [
            executor.submit(fetch_and_save_ticker_data, (ticker, name))
            for ticker, name in traditional_assets.items()
        ]
        for future in as_completed(futures):
            logger.info(future.result())
    logger.info("Загрузка традиционных активов завершена")


def fetch_fear_greed_index():
    logger.info("Загрузка индекса страха и жадности...")

    try:
        url = "https://api.alternative.me/fng/?limit=0&format=json"
        resp = requests.get(url)

        if resp.status_code != 200:
            logger.error(f"Ошибка загрузки F&G Index: {resp.status_code}")
            return

        data = resp.json().get("data", [])
        saved_count = 0

        for entry in data:
            timestamp = int(entry["timestamp"])
            dt = pd.to_datetime(timestamp, unit="s", utc=True)
            value = float(entry["value"])

            exists = MarketData.objects.filter(
                cryptocurrency="FEAR_GREED", date=dt
            ).exists()

            if exists:
                continue

            MarketData.objects.create(
                cryptocurrency="FEAR_GREED",
                date=dt,
                open_price=0.0,
                high_price=0.0,
                low_price=0.0,
                close_price=value,
                volume=0.0,
            )
            saved_count += 1

        logger.info(f"Fear & Greed Index: загружено {saved_count} записей")

    except Exception as e:
        logger.error(f"Ошибка при загрузке индекса страха и жадности: {str(e)}")


# =====================================================================
# Деривативные данные Bybit: funding, OI, long/short ratio
# =====================================================================

def _get_bybit_http_session():
    """Публичная сессия pybit (без ключей) для market-эндпоинтов."""
    from pybit.unified_trading import HTTP
    return HTTP(testnet=False)


def _bybit_symbol(pair: str) -> str:
    """BTC/USDT → BTCUSDT, BTC_USDT → BTCUSDT."""
    return pair.replace("/", "").replace("_", "")


def _get_signal_pairs():
    from django.conf import settings as django_settings
    pairs = set(django_settings.CRYPTOPAIRS) | set(django_settings.SIGNAL_PAIRS)
    return sorted(pairs)


def fetch_derivatives_data():
    """Загрузить funding rate, OI, long/short ratio для всех пар."""
    pairs = _get_signal_pairs()
    logger.info(f"Загрузка деривативных данных для {len(pairs)} пар...")

    for pair in pairs:
        symbol = _bybit_symbol(pair)
        safe_pair = pair.replace("/", "_")
        try:
            _fetch_funding_history(symbol, safe_pair)
        except Exception as e:
            logger.warning(f"Funding {safe_pair}: {e}")
        try:
            _fetch_oi_history(symbol, safe_pair)
        except Exception as e:
            logger.warning(f"OI {safe_pair}: {e}")
        try:
            _fetch_ls_ratio_history(symbol, safe_pair)
        except Exception as e:
            logger.warning(f"L/S {safe_pair}: {e}")

    logger.info("Загрузка деривативных данных завершена")


def _fetch_funding_history(symbol: str, safe_pair: str):
    from crypto_analysis.models import DerivativesData

    session = _get_bybit_http_session()

    last_record = (
        DerivativesData.objects
        .filter(cryptocurrency=safe_pair, funding_rate__isnull=False)
        .order_by("-date")
        .first()
    )
    if last_record:
        start_ms = int(last_record.date.timestamp() * 1000) + 1
    else:
        start_ms = int((datetime.now(timezone.utc) - timedelta(days=730)).timestamp() * 1000)

    saved = 0
    cursor_time = start_ms
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)

    while cursor_time < now_ms:
        try:
            resp = session.get_funding_rate_history(
                category="linear", symbol=symbol,
                startTime=cursor_time, endTime=now_ms, limit=200,
            )
        except Exception as e:
            logger.warning(f"Funding API {symbol}: {e}")
            break

        items = resp.get("result", {}).get("list", [])
        if not items:
            break

        records_to_create = []
        for item in items:
            ts_ms = int(item["fundingRateTimestamp"])
            rate = float(item["fundingRate"])
            dt = datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc)
            records_to_create.append((dt, rate))

        existing_dates = set(
            DerivativesData.objects
            .filter(cryptocurrency=safe_pair, date__in=[r[0] for r in records_to_create])
            .values_list("date", flat=True)
        )

        new_records = []
        for dt, rate in records_to_create:
            if dt not in existing_dates:
                new_records.append(
                    DerivativesData(cryptocurrency=safe_pair, date=dt, funding_rate=rate)
                )

        if new_records:
            DerivativesData.objects.bulk_create(new_records, ignore_conflicts=True)
            saved += len(new_records)

        timestamps = [int(item["fundingRateTimestamp"]) for item in items]
        cursor_time = max(timestamps) + 1

        if len(items) < 200:
            break

    if saved:
        logger.info(f"  Funding {safe_pair}: +{saved} записей")


def _fetch_oi_history(symbol: str, safe_pair: str):
    from crypto_analysis.models import DerivativesData

    session = _get_bybit_http_session()

    last_record = (
        DerivativesData.objects
        .filter(cryptocurrency=safe_pair, open_interest__isnull=False)
        .order_by("-date")
        .first()
    )
    if last_record:
        start_ms = int(last_record.date.timestamp() * 1000) + 1
    else:
        start_ms = int((datetime.now(timezone.utc) - timedelta(days=730)).timestamp() * 1000)

    saved = 0
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    cursor_time = start_ms

    while cursor_time < now_ms:
        try:
            resp = session.get_open_interest(
                category="linear", symbol=symbol, intervalTime="1h",
                startTime=cursor_time, endTime=now_ms, limit=200,
            )
        except Exception as e:
            logger.warning(f"OI API {symbol}: {e}")
            break

        items = resp.get("result", {}).get("list", [])
        if not items:
            break

        batch = []
        for item in items:
            ts_ms = int(item["timestamp"])
            oi_val = float(item["openInterest"])
            dt = datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc)
            batch.append((dt, oi_val))

        existing_dates = set(
            DerivativesData.objects
            .filter(cryptocurrency=safe_pair, date__in=[r[0] for r in batch])
            .values_list("date", flat=True)
        )

        to_create = []
        to_update_dates = []
        for dt, oi_val in batch:
            if dt in existing_dates:
                to_update_dates.append((dt, oi_val))
            else:
                to_create.append(
                    DerivativesData(cryptocurrency=safe_pair, date=dt, open_interest=oi_val)
                )

        if to_create:
            DerivativesData.objects.bulk_create(to_create, ignore_conflicts=True)
            saved += len(to_create)

        for dt, oi_val in to_update_dates:
            DerivativesData.objects.filter(
                cryptocurrency=safe_pair, date=dt
            ).update(open_interest=oi_val)

        timestamps = [int(item["timestamp"]) for item in items]
        cursor_time = max(timestamps) + 1

        if len(items) < 200:
            break

    if saved:
        logger.info(f"  OI {safe_pair}: +{saved} записей")


def _fetch_ls_ratio_history(symbol: str, safe_pair: str):
    from crypto_analysis.models import DerivativesData

    session = _get_bybit_http_session()

    last_record = (
        DerivativesData.objects
        .filter(cryptocurrency=safe_pair, long_ratio__isnull=False)
        .order_by("-date")
        .first()
    )
    if last_record:
        start_ms = int(last_record.date.timestamp() * 1000) + 1
    else:
        start_ms = int((datetime.now(timezone.utc) - timedelta(days=730)).timestamp() * 1000)

    saved = 0
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    cursor_time = start_ms

    while cursor_time < now_ms:
        try:
            resp = session.get_long_short_ratio(
                category="linear", symbol=symbol, period="1h",
                startTime=cursor_time, endTime=now_ms, limit=500,
            )
        except Exception as e:
            logger.warning(f"L/S API {symbol}: {e}")
            break

        items = resp.get("result", {}).get("list", [])
        if not items:
            break

        batch = []
        for item in items:
            ts_ms = int(item["timestamp"])
            buy_r = float(item["buyRatio"])
            sell_r = float(item["sellRatio"])
            dt = datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc)
            batch.append((dt, buy_r, sell_r))

        existing_dates = set(
            DerivativesData.objects
            .filter(cryptocurrency=safe_pair, date__in=[r[0] for r in batch])
            .values_list("date", flat=True)
        )

        to_create = []
        to_update = []
        for dt, buy_r, sell_r in batch:
            if dt in existing_dates:
                to_update.append((dt, buy_r, sell_r))
            else:
                to_create.append(
                    DerivativesData(
                        cryptocurrency=safe_pair, date=dt,
                        long_ratio=buy_r, short_ratio=sell_r,
                    )
                )

        if to_create:
            DerivativesData.objects.bulk_create(to_create, ignore_conflicts=True)
            saved += len(to_create)

        for dt, buy_r, sell_r in to_update:
            DerivativesData.objects.filter(
                cryptocurrency=safe_pair, date=dt
            ).update(long_ratio=buy_r, short_ratio=sell_r)

        timestamps = [int(item["timestamp"]) for item in items]
        cursor_time = max(timestamps) + 1

        if len(items) < 500:
            break

    if saved:
        logger.info(f"  L/S {safe_pair}: +{saved} записей")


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
