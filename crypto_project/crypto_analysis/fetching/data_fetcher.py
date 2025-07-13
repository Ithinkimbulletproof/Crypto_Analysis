import os
import asyncio
import platform

if platform.system() == "Windows":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
import ccxt
import ccxt.async_support as ccxt_async
import logging
from dotenv import load_dotenv
from django.db.models import Max
from crypto_analysis.models import MarketData
from datetime import datetime, timezone, timedelta
from asgiref.sync import sync_to_async
from django.db import close_old_connections
import yfinance as yf
import pandas as pd
import requests

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def get_default_start_date():
    start_date = datetime.now() - timedelta(days=2000)
    return int(start_date.timestamp() * 1000)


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


def get_since(last_date, default_start_date):
    return int(last_date.timestamp() * 1000) if last_date else default_start_date


async def fetch_data():
    exchanges = [ccxt_async.binance(), ccxt_async.bybit()]
    symbols = os.getenv("CRYPTOPAIRS").split(",")
    timeframe = "1h"
    default_start_date = get_default_start_date()

    logger.info(f"Загрузка данных для пар: {symbols}")
    await asyncio.gather(
        *[
            process_exchange(exchange, symbols, default_start_date, timeframe)
            for exchange in exchanges
        ]
    )
    logger.info("Загрузка данных завершена")


async def process_exchange(exchange, symbols, default_start_date, timeframe):
    logger.info(f"Обработка биржи: {exchange.id}")
    try:
        await exchange.load_markets()
        exchange_id = exchange.id
        tasks = [
            fetch_and_store_data(
                exchange,
                symbol,
                get_since(await get_last_date(symbol), default_start_date),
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


def fetch_and_store_external_assets(
    tickers, name_map=None, interval="1h", period="max"
):
    if name_map is None:
        name_map = {t: t for t in tickers}

    for ticker in tickers:
        print(f"Загрузка данных для {ticker}...")
        df = yf.download(ticker, interval=interval, period=period)
        if df.empty:
            print(f"Нет данных для {ticker}")
            continue
        df = df.reset_index()
        date_col = None
        for candidate in ["Datetime", "Date", "index"]:
            if candidate in df.columns:
                date_col = candidate
                break
        if date_col is None:
            print(f"Не найден столбец даты для {ticker}")
            continue
        for _, row in df.iterrows():
            dt = row[date_col]
            if pd.isnull(dt):
                continue
            if not isinstance(dt, pd.Timestamp):
                dt = pd.to_datetime(dt)
            dt = dt.tz_localize(None)
            exists = MarketData.objects.filter(
                cryptocurrency=name_map[ticker], date=dt
            ).exists()
            if exists:
                continue
            MarketData.objects.create(
                cryptocurrency=name_map[ticker],
                date=dt,
                open_price=row["Open"],
                high_price=row["High"],
                low_price=row["Low"],
                close_price=row["Close"],
                volume=row["Volume"] if not pd.isnull(row["Volume"]) else 0.0,
            )
        print(f"Данные для {ticker} сохранены.")


def fetch_and_store_fear_greed_index():
    from crypto_analysis.models import MarketData

    url = "https://api.alternative.me/fng/?limit=0&format=json"
    resp = requests.get(url)
    if resp.status_code != 200:
        print(f"Ошибка загрузки F&G Index: {resp.status_code}")
        return
    data = resp.json().get("data", [])
    for entry in data:
        timestamp = int(entry["timestamp"])
        dt = pd.to_datetime(timestamp, unit="s", utc=True).tz_localize(None)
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
    print(f"Fear & Greed Index: загружено {len(data)} записей.")
