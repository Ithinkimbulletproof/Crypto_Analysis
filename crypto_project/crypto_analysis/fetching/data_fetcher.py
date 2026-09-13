"""
Первичная загрузка рыночных данных: OHLCV с биржи (ccxt/Bybit), традиционные
активы (yfinance), Fear & Greed и деривативы Bybit (funding / OI / long-short).

Логирование настраивается централизованно в settings.LOGGING, .env читает
settings.py — здесь ни того, ни другого не делаем.
"""

import asyncio
import logging
import os
import platform
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta

import ccxt
import ccxt.async_support as ccxt_async
import pandas as pd
import yfinance as yf
from asgiref.sync import sync_to_async
from django.db import close_old_connections
from django.db.models import Max

from crypto_analysis.fetching import _http
from crypto_analysis.fetching._db import bulk_save_with_fallback
from crypto_analysis.models import MarketData
from crypto_analysis.symbols import to_exchange_symbol, to_underscore

logger = logging.getLogger(__name__)

HISTORY_DAYS = 365 * 6
DERIV_REQUEST_PAUSE_SEC = 0.2
DERIV_MAX_RETRIES = 5
DERIV_RETRY_BACKOFF_BASE = 3.0
DERIV_SESSION_TIMEOUT = 30
DERIV_PAGE_LOG_EVERY = 50  # каждые N страниц бэкфилла пишем прогресс
YF_DOWNLOAD_RETRIES = 3
YF_RETRY_PAUSE_SEC = 1
YF_PRICE_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]

warnings.filterwarnings("ignore", category=RuntimeWarning, module="yfinance")

# Политику event loop нужно выставить ДО создания цикла (asyncio.run вызывает
# management-команда, импортируя этот модуль), поэтому вызов на импорте:
# на Windows ccxt/aiohttp требуют Selector-политику вместо Proactor.
if platform.system() == "Windows":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


def get_default_start_date():
    """Нижняя граница загрузки OHLCV в миллисекундах (UTC, как и весь модуль)."""
    start_date = datetime.now(UTC) - timedelta(days=HISTORY_DAYS)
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
        last_date = MarketData.objects.filter(cryptocurrency=symbol).aggregate(Max("date"))[
            "date__max"
        ]
        logger.info(f"Последняя дата для {symbol}: {last_date}")
        return last_date
    except Exception as e:
        logger.error(f"Ошибка при получении последней даты: {e!s}")
        return None


@sync_to_async
def store_data_bulk(all_data):
    """
    Сохранить свечи в MarketData.

    all_data: [(symbol, exchange_id, ts_ms, open, high, low, close, volume), …].
    Источник ровно один (Bybit), поэтому усреднения OHLCV между биржами нет:
    повтор одной и той же свечи внутри пачки (перекрытие страниц) схлопывается
    по последнему значению, а уже сохранённые строки отсекаются проверкой
    существующих.
    """
    close_old_connections()
    if not all_data:
        return

    candles: dict[tuple[str, datetime], tuple] = {}
    for symbol, _exchange_id, ts_ms, open_p, high_p, low_p, close_p, volume in all_data:
        dt = datetime.fromtimestamp(ts_ms / 1000, tz=UTC)
        candles[(symbol, dt)] = (open_p, high_p, low_p, close_p, volume)

    dates = [dt for _, dt in candles]
    # Диапазон вместо декартова date__in: список IN на десятки тысяч дат
    # превращал первую полную загрузку в многоминутную паузу без единого лога.
    existing = set(
        MarketData.objects.filter(
            cryptocurrency__in={symbol for symbol, _ in candles},
            date__range=(min(dates), max(dates)),
        ).values_list("cryptocurrency", "date")
    )

    new_data = [
        MarketData(
            cryptocurrency=symbol,
            date=dt,
            open_price=open_p,
            high_price=high_p,
            low_price=low_p,
            close_price=close_p,
            volume=volume,
        )
        for (symbol, dt), (open_p, high_p, low_p, close_p, volume) in candles.items()
        if (symbol, dt) not in existing
    ]

    if new_data:
        MarketData.objects.bulk_create(new_data, batch_size=1000)
        logger.info(f"Сохранено {len(new_data)} записей")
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
        logger.error(f"Ошибка на бирже {exchange.id}: {e!s}")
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

    # Последняя дата по каждой паре — один раз, до раздачи задач по биржам.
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


def _yf_download_safe(ticker, interval, period="max", retries=YF_DOWNLOAD_RETRIES):
    """Download with retry and MultiIndex flattening."""
    for attempt in range(retries):
        try:
            df = yf.download(
                ticker,
                interval=interval,
                period=period,
                auto_adjust=True,
                repair=True,
                threads=False,
                progress=False,
            )
            if df is None or not hasattr(df, "empty"):
                continue
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.droplevel(1)
            if df.empty or len(df) == 0:
                continue
            return df
        except Exception as e:
            logger.warning(f"yfinance {ticker} ({interval}) attempt {attempt + 1}/{retries}: {e}")
            time.sleep(YF_RETRY_PAUSE_SEC)
    return None


def _normalize_yf_frame(df: pd.DataFrame, ticker: str) -> pd.DataFrame | None:
    """
    Привести выгрузку yfinance к колонкам ``dt, Open, High, Low, Close, Volume``.

    Весь разбор делается над фреймом целиком: yfinance иногда отдаёт MultiIndex
    (разворачивается в _yf_download_safe) и дубликаты колонок, а даты приходят
    и наивными, и с чужой таймзоной. Строки с непарсящейся датой или ценой
    отбрасываются — как и раньше, но без защитного разбора каждой ячейки.
    """
    df = df.reset_index()
    # Дубликаты колонок (два 'Open') — берём первый.
    df = df.loc[:, ~df.columns.duplicated()]

    date_col = next((c for c in ("Datetime", "Date", "index") if c in df.columns), None)
    if date_col is None:
        logger.warning(f"Не найден столбец даты для {ticker}")
        return None

    missing = [c for c in YF_PRICE_COLUMNS if c not in df.columns]
    if missing:
        logger.warning(f"{ticker}: нет колонок {missing} в выгрузке yfinance")
        return None

    frame = df[[date_col, *YF_PRICE_COLUMNS]].rename(columns={date_col: "dt"})
    frame["dt"] = pd.to_datetime(frame["dt"], utc=True, errors="coerce")
    frame[YF_PRICE_COLUMNS] = frame[YF_PRICE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    frame["Volume"] = frame["Volume"].fillna(0.0)

    before = len(frame)
    frame = frame.dropna(subset=["dt", "Open", "High", "Low", "Close"])
    dropped = before - len(frame)
    if dropped:
        logger.warning(f"{ticker}: отброшено {dropped} строк с некорректной датой или ценой")
    return frame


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
        frame = _normalize_yf_frame(df, ticker)
        if frame is None:
            return f"{ticker}: нет пригодных данных"

        logger.info(f"Получение существующих дат для {ticker}...")
        existing_dates = set(
            MarketData.objects.filter(cryptocurrency=name).values_list("date", flat=True)
        )
        logger.info(f"Найдено {len(existing_dates)} существующих записей для {ticker}.")

        new_records = []
        skipped = 0
        for row in frame.itertuples(index=False):
            if row.dt in existing_dates:
                skipped += 1
                continue
            new_records.append(
                MarketData(
                    cryptocurrency=name,
                    date=row.dt,
                    open_price=row.Open,
                    high_price=row.High,
                    low_price=row.Low,
                    close_price=row.Close,
                    volume=row.Volume,
                )
            )
        if new_records:
            MarketData.objects.bulk_create(new_records)
            logger.info(f"Сохранено {len(new_records)} новых записей для {ticker}.")
        return f"{ticker}: сохранено {len(new_records)}, пропущено {skipped}"
    except Exception as e:
        logger.error(f"Непредвиденная ошибка при загрузке {ticker}: {e!s}")
        return f"{ticker}: ошибка - {e!s}"


def fetch_traditional_assets():
    traditional_assets = get_traditional_assets()
    if not traditional_assets:
        logger.info("Традиционные активы не настроены в переменной окружения TRADITIONAL_ASSETS")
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
        # Ретраи, обработка 429 и мягкая деградация — в общем HTTP-слое.
        payload = _http.get_json(url, label="F&G", log=logger) or {}

        data = payload.get("data", [])
        if not data:
            logger.warning("F&G API вернул пустой список данных")
            return

        existing_dates = set(
            SentimentData.objects.filter(source="fear_greed", symbol="GLOBAL").values_list(
                "timestamp__date", flat=True
            )
        )

        objs = []
        for entry in data:
            ts_unix = int(entry["timestamp"])
            value = float(entry["value"])
            dt = datetime.fromtimestamp(ts_unix, tz=UTC).replace(
                hour=12, minute=0, second=0, microsecond=0
            )
            if dt.date() in existing_dates:
                continue
            normalized = (value - 50) / 50.0
            objs.append(
                SentimentData(
                    symbol="GLOBAL",
                    timestamp=dt,
                    source="fear_greed",
                    sentiment_score=round(normalized, 4),
                    raw_value=value,
                    volume_score=None,
                )
            )
            existing_dates.add(dt.date())

        saved = bulk_save_with_fallback(SentimentData, objs, log=logger, label="Fear&Greed")
        logger.info(f"Fear & Greed Index: загружено {saved} записей в SentimentData")

    except Exception as e:
        logger.error(f"Ошибка при загрузке индекса страха и жадности: {e!s}")


# =====================================================================
# Деривативные данные Bybit: funding, OI, long/short ratio
# =====================================================================


def _get_bybit_http_session():
    """Публичная сессия pybit (без ключей) для market-эндпоинтов."""
    from pybit.unified_trading import HTTP

    return HTTP(testnet=False, timeout=DERIV_SESSION_TIMEOUT)


def _bybit_symbol(pair: str) -> str:
    """BTC/USDT → BTCUSDT, BTC_USDT → BTCUSDT.

    Алиас общего :func:`crypto_analysis.symbols.to_exchange_symbol`; имя
    оставлено, потому что на него ссылаются вызовы ниже по файлу.
    """
    return to_exchange_symbol(pair)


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
        safe_pair = to_underscore(pair)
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


def _backfill_pages(
    fetch_fn, symbol, safe_pair, end_ms, stop_ms, save_fn, page_limit, ts_field, label
):
    """
    Универсальная обратная пагинация для Bybit V5 market-эндпоинтов.

    Bybit возвращает данные от новых к старым. Мы двигаемся назад:
    endTime → min(timestamps) - 1 → ... → stop_ms.

    Грузит всё до конца (без лимита страниц), с ретраями и паузами.
    Возвращает число сохранённых записей.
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
                        f"{label} API {symbol}: {e} (все {DERIV_MAX_RETRIES} попыток исчерпаны)"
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

        if pages % DERIV_PAGE_LOG_EVERY == 0:
            logger.info(f"  {label} {safe_pair}: страниц={pages}, записей=+{saved}...")

        if len(items) < page_limit:
            break

        time.sleep(DERIV_REQUEST_PAUSE_SEC)

    return saved


def _backfill_both_directions(
    fetch_page,
    save_batch,
    symbol,
    safe_pair,
    *,
    now_ms,
    floor_ms,
    earliest_ms,
    latest_ms,
    page_limit,
    ts_field,
    label,
):
    """
    Докачать историю метрики в обе стороны от того, что уже лежит в БД.

    Вперёд — от последней сохранённой записи до now; назад — от самой ранней
    до floor_ms; если в БД пусто, грузим весь диапазон целиком. Алгоритм один
    на funding / OI / long-short: раньше он был трижды переписан вручную, и
    расхождение в одной копии дало бы дыру в истории ровно по одной метрике.
    """

    def _pages(end_ms, stop_ms):
        return _backfill_pages(
            fetch_page,
            symbol,
            safe_pair,
            end_ms=end_ms,
            stop_ms=stop_ms,
            save_fn=save_batch,
            page_limit=page_limit,
            ts_field=ts_field,
            label=label,
        )

    total = 0
    if latest_ms is not None:
        total += _pages(now_ms, latest_ms)

    if earliest_ms is not None:
        if earliest_ms > floor_ms:
            total += _pages(earliest_ms - 1, floor_ms)
    elif latest_ms is None:
        total += _pages(now_ms, floor_ms)

    if total:
        logger.info(f"  {label} {safe_pair}: +{total} записей")
    return total


def _save_deriv_records(safe_pair: str, records: list[tuple], *, update_existing: bool) -> int:
    """
    Записать пачку деривативных значений одной метрики; вернуть число НОВЫХ строк.

    ``records`` — ``[(date, {поле: значение}), …]``. Для funding строки только
    добавляются (``update_existing=False``), для OI и long-short уже лежащая
    в БД строка на тот же момент дополняется значением метрики.

    Раньше это тело было переписано в трёх ``_save_batch`` подряд, отличаясь
    только именами полей и наличием ветки обновления — ровно та копипаста,
    из-за которой правка одной метрики не доезжала до двух остальных.
    """
    from crypto_analysis.models import DerivativesData

    existing = set(
        DerivativesData.objects.filter(
            cryptocurrency=safe_pair, date__in=[dt for dt, _ in records]
        ).values_list("date", flat=True)
    )

    to_create = [
        DerivativesData(cryptocurrency=safe_pair, date=dt, **values)
        for dt, values in records
        if dt not in existing
    ]
    if to_create:
        DerivativesData.objects.bulk_create(to_create, ignore_conflicts=True)

    if update_existing:
        for dt, values in records:
            if dt in existing:
                DerivativesData.objects.filter(cryptocurrency=safe_pair, date=dt).update(**values)

    return len(to_create)


def _fetch_funding_history(symbol: str, safe_pair: str):
    from crypto_analysis.models import DerivativesData

    session = _get_bybit_http_session()
    now_ms = int(datetime.now(UTC).timestamp() * 1000)
    floor_ms = int((datetime.now(UTC) - timedelta(days=HISTORY_DAYS)).timestamp() * 1000)

    earliest = (
        DerivativesData.objects.filter(cryptocurrency=safe_pair, funding_rate__isnull=False)
        .order_by("date")
        .first()
    )
    latest = (
        DerivativesData.objects.filter(cryptocurrency=safe_pair, funding_rate__isnull=False)
        .order_by("-date")
        .first()
    )

    def _fetch_page(**kwargs):
        return session.get_funding_rate_history(category="linear", symbol=symbol, **kwargs)

    def _save_batch(items):
        records = [
            (
                datetime.fromtimestamp(int(item["fundingRateTimestamp"]) / 1000, tz=UTC),
                {"funding_rate": float(item["fundingRate"])},
            )
            for item in items
        ]
        # Уже сохранённый funding не переписываем: значение цикла неизменно.
        return _save_deriv_records(safe_pair, records, update_existing=False)

    _backfill_both_directions(
        _fetch_page,
        _save_batch,
        symbol,
        safe_pair,
        now_ms=now_ms,
        floor_ms=floor_ms,
        earliest_ms=int(earliest.date.timestamp() * 1000) if earliest else None,
        latest_ms=int(latest.date.timestamp() * 1000) if latest else None,
        page_limit=200,
        ts_field="fundingRateTimestamp",
        label="Funding",
    )


def _fetch_oi_history(symbol: str, safe_pair: str):
    from crypto_analysis.models import DerivativesData

    session = _get_bybit_http_session()
    now_ms = int(datetime.now(UTC).timestamp() * 1000)
    floor_ms = int((datetime.now(UTC) - timedelta(days=HISTORY_DAYS)).timestamp() * 1000)

    earliest = (
        DerivativesData.objects.filter(cryptocurrency=safe_pair, open_interest__isnull=False)
        .order_by("date")
        .first()
    )
    latest = (
        DerivativesData.objects.filter(cryptocurrency=safe_pair, open_interest__isnull=False)
        .order_by("-date")
        .first()
    )

    def _fetch_page(**kwargs):
        return session.get_open_interest(
            category="linear", symbol=symbol, intervalTime="1h", **kwargs
        )

    def _save_batch(items):
        records = [
            (
                datetime.fromtimestamp(int(item["timestamp"]) / 1000, tz=UTC),
                {"open_interest": float(item["openInterest"])},
            )
            for item in items
        ]
        return _save_deriv_records(safe_pair, records, update_existing=True)

    _backfill_both_directions(
        _fetch_page,
        _save_batch,
        symbol,
        safe_pair,
        now_ms=now_ms,
        floor_ms=floor_ms,
        earliest_ms=int(earliest.date.timestamp() * 1000) if earliest else None,
        latest_ms=int(latest.date.timestamp() * 1000) if latest else None,
        page_limit=200,
        ts_field="timestamp",
        label="OI",
    )


def _fetch_ls_ratio_history(symbol: str, safe_pair: str):
    from crypto_analysis.models import DerivativesData

    session = _get_bybit_http_session()
    now_ms = int(datetime.now(UTC).timestamp() * 1000)
    ls_floor = int(datetime(2020, 7, 20, tzinfo=UTC).timestamp() * 1000)
    history_floor = int((datetime.now(UTC) - timedelta(days=HISTORY_DAYS)).timestamp() * 1000)
    floor_ms = max(ls_floor, history_floor)

    earliest = (
        DerivativesData.objects.filter(cryptocurrency=safe_pair, long_ratio__isnull=False)
        .order_by("date")
        .first()
    )
    latest = (
        DerivativesData.objects.filter(cryptocurrency=safe_pair, long_ratio__isnull=False)
        .order_by("-date")
        .first()
    )

    def _fetch_page(**kwargs):
        return session.get_long_short_ratio(category="linear", symbol=symbol, period="1h", **kwargs)

    def _save_batch(items):
        records = [
            (
                datetime.fromtimestamp(int(item["timestamp"]) / 1000, tz=UTC),
                {
                    "long_ratio": float(item["buyRatio"]),
                    "short_ratio": float(item["sellRatio"]),
                },
            )
            for item in items
        ]
        return _save_deriv_records(safe_pair, records, update_existing=True)

    _backfill_both_directions(
        _fetch_page,
        _save_batch,
        symbol,
        safe_pair,
        now_ms=now_ms,
        floor_ms=floor_ms,
        earliest_ms=int(earliest.date.timestamp() * 1000) if earliest else None,
        latest_ms=int(latest.date.timestamp() * 1000) if latest else None,
        page_limit=500,
        ts_field="timestamp",
        label="L/S",
    )


async def run_complete_data_fetch():
    logger.info("Начинаем полную загрузку данных...")

    try:
        await fetch_crypto_data()

        await asyncio.to_thread(fetch_traditional_assets)

        await asyncio.to_thread(fetch_fear_greed_index)

        await asyncio.to_thread(fetch_derivatives_data)

        logger.info("Полная загрузка данных завершена успешно!")

    except Exception as e:
        logger.error(f"Ошибка при загрузке данных: {e!s}")
        raise


def run_data_fetch_sync():
    asyncio.run(run_complete_data_fetch())
