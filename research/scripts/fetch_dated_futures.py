"""Датированные фьючерсы для попытки 36: дневные бары и mark-цены.

Спецификация — README, раздел «Попытка 36: календарный карри на квартальном
базисе — предрегистрация». Здесь только сборка данных: ни базиса, ни
доходностей этот шаг не считает.

Что собирается:
  * все датированные контракты COIN-M (инверсные, BTCUSD_YYMMDD, ETHUSD_...,
    альткоины) и USD-M (BTCUSDT_YYMMDD, ETHUSDT_...) — дневные klines;
  * mark-цена (markPriceKlines 1d) для контрактов BTC и ETH — запасная цена
    для дней без живого бара и диагностика «mark вместо close».

Месячные файлы бывают обрезаны (у COIN-M 2023-08 нет дней 2023-08-28..31,
как у перпов в 2022 году — README, «Что ломалось по дороге», пункт 7), поэтому
к месячным файлам добавляются дневные, дубли дней снимаются. После экспирации
архив публикует плоские бары с trades = 0; «живость» бара решает вызывающий
по trades > 0 и volume > 0.

Единицы: у COIN-M volume — число контрактов, quote_volume — объём в монете;
у USD-M volume — в монете, quote_volume — в USDT. Экспирация берётся из
суффикса символа (YYMMDD), 08:00 UTC.

Вход:  архив data.binance.vision (futures/cm, futures/um).
Выход: data/panel/daily_dated_futures.parquet.
Код возврата 1, если доля отказов архива превысила допуск.
"""

from __future__ import annotations

import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests
from requests.adapters import HTTPAdapter

from . import binance_archive as ba
from .common import DATA_DIR, failures_within_tolerance

OUT = DATA_DIR / "panel" / "daily_dated_futures.parquet"
MARKETS = ("cm", "um")
MARK_COINS = ("BTC", "ETH")
WORKERS = 24
DATED = re.compile(r"^([A-Z0-9]+?)(USDT|USD)_(\d{6})$")
COLUMNS = [
    "market",
    "symbol",
    "coin",
    "expiry",
    "date",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "quote_volume",
    "trades",
    "mark_close",
]

_local = threading.local()


def get_session() -> requests.Session:
    session = getattr(_local, "session", None)
    if session is None:
        session = requests.Session()
        session.mount("https://", HTTPAdapter(pool_connections=4, pool_maxsize=4, max_retries=3))
        _local.session = session
    return session


def parse_dated(symbol: str) -> tuple[str, pd.Timestamp] | None:
    """(монета, экспирация 08:00 UTC) для датированного символа, иначе None."""
    m = DATED.match(symbol)
    if not m:
        return None
    expiry = pd.Timestamp(pd.to_datetime(m.group(3), format="%y%m%d"), tz="UTC")
    return m.group(1), expiry + pd.Timedelta(hours=8)


def list_dated(market: str) -> list[str]:
    symbols = ba.list_symbols(market, get_session(), "klines", "monthly")
    return [s for s in symbols if parse_dated(s)]


def _periods(market: str, symbol: str, dataset: str) -> tuple[list[str], bool]:
    try:
        months = ba.list_months(symbol, "1d", market, get_session(), dataset=dataset)
        days = ba.list_days(symbol, "1d", market, get_session(), dataset=dataset)
    except Exception:
        return [], False
    return months + days, True


def _read(task: tuple[str, str, str, str]) -> tuple[pd.DataFrame, bool]:
    """Один файл klines или markPriceKlines; пустая таблица на 404 — не отказ."""
    market, symbol, period, dataset = task
    try:
        raw = ba.fetch_archive_file(symbol, period, market, dataset, "1d", get_session())
    except Exception:
        return pd.DataFrame(), False
    if raw is None:
        return pd.DataFrame(), True
    df = ba.read_archive_csv(raw, ba.KLINE_COLUMNS)
    df["open_time"] = ba._normalize_epoch(df["open_time"])
    out = pd.DataFrame(
        {
            "market": market,
            "symbol": symbol,
            "date": df["open_time"].dt.floor("D"),
            "open": df["open"].astype(float),
            "high": df["high"].astype(float),
            "low": df["low"].astype(float),
            "close": df["close"].astype(float),
            "volume": df["volume"].astype(float),
            "quote_volume": df["quote_volume"].astype(float),
            "trades": pd.to_numeric(df["trades"], errors="coerce"),
            "dataset": dataset,
        }
    )
    return out, True


def assemble(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Склейка klines и mark-цен, дубли дней (месячный и дневной файл) снимаются."""
    raw = pd.concat(frames, ignore_index=True)
    klines = raw[raw["dataset"] == "klines"].drop(columns="dataset")
    klines = klines.sort_values(["symbol", "date", "trades"]).drop_duplicates(
        ["market", "symbol", "date"], keep="last"
    )
    # дневной файл бывает обрезан (mark 2022-11-15: 3 849 записей против 86 399
    # в месячном) — как у klines, остаётся бар с большим числом записей
    mark = raw[raw["dataset"] == "markPriceKlines"][["market", "symbol", "date", "close", "trades"]]
    mark = mark.sort_values(["symbol", "date", "trades"]).drop_duplicates(
        ["market", "symbol", "date"], keep="last"
    )
    mark = mark.drop(columns="trades").rename(columns={"close": "mark_close"})
    out = klines.merge(mark, on=["market", "symbol", "date"], how="left")
    parsed = out["symbol"].map(parse_dated)
    out["coin"] = parsed.map(lambda x: x[0])
    out["expiry"] = parsed.map(lambda x: x[1])
    return out[COLUMNS].sort_values(["market", "symbol", "date"]).reset_index(drop=True)


def main() -> int:
    contracts = [(m, s) for m in MARKETS for s in list_dated(m)]
    print(f"датированных контрактов: {len(contracts)}")
    listing = []
    failed_listing = 0
    for market, symbol in contracts:
        datasets = ["klines"]
        if parse_dated(symbol)[0] in MARK_COINS:
            datasets.append("markPriceKlines")
        for dataset in datasets:
            periods, ok = _periods(market, symbol, dataset)
            failed_listing += not ok
            listing.extend((market, symbol, p, dataset) for p in periods)
    if not failures_within_tolerance("листинг архива", failed_listing, len(contracts) * 2):
        return 1
    print(f"файлов: {len(listing):,}")
    frames, failed = [], 0
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for df, ok in pool.map(_read, listing):
            if not ok:
                failed += 1
            elif not df.empty:
                frames.append(df)
    if not failures_within_tolerance("архив датированных фьючерсов", failed, len(listing)):
        print("СТОП: панель получилась бы урезанной, файл не записан")
        return 1
    panel = assemble(frames)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(OUT, index=False, compression="zstd")
    summary = panel.groupby(["market", "coin"])["symbol"].nunique()
    print(f"панель: {len(panel):,} строк, {panel.symbol.nunique()} контрактов")
    print(summary.to_string())
    print(f"файл: {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
