"""Чтение публичного архива data.binance.vision.

Вселенная строится ПЕРЕЧИСЛЕНИЕМ БАКЕТА, а не текущим списком торгуемых
символов: в архиве остаются делистнутые пары, и именно они несут смещение
выживания. shell/fetch-all-trading-pairs.sh из binance-public-data отдаёт
только живые символы и здесь не используется.

Побочное следствие перечисления: набор месячных файлов символа задаёт его
период листинга. Последний доступный месяц = месяц остановки торгов, то
есть делистинг определяется point-in-time, без внешнего источника.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pandas as pd
import requests

BUCKET_URL = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
DOWNLOAD_URL = "https://data.binance.vision"
S3_NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"

CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "cache"

MARKET_PREFIX = {
    "spot": "data/spot/monthly/klines",
    "um": "data/futures/um/monthly/klines",
}

KLINE_COLUMNS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_volume",
    "trades",
    "taker_buy_base_volume",
    "taker_buy_quote_volume",
    "ignore",
]


def _list_prefix(
    prefix: str, session: requests.Session | None = None
) -> tuple[list[str], list[str]]:
    """Все CommonPrefixes и Keys под prefix, с marker-пагинацией."""
    get = (session or requests).get
    prefixes: list[str] = []
    keys: list[str] = []
    marker = ""

    while True:
        params = {"delimiter": "/", "prefix": prefix}
        if marker:
            params["marker"] = marker
        resp = get(BUCKET_URL, params=params, timeout=90)
        resp.raise_for_status()
        root = ElementTree.fromstring(resp.content)

        prefixes.extend(node.text for node in root.findall(f"{S3_NS}CommonPrefixes/{S3_NS}Prefix"))
        keys.extend(node.text for node in root.findall(f"{S3_NS}Contents/{S3_NS}Key"))

        truncated = root.findtext(f"{S3_NS}IsTruncated") == "true"
        if not truncated:
            return prefixes, keys
        marker = root.findtext(f"{S3_NS}NextMarker") or keys[-1]


def list_symbols(market: str = "spot", session: requests.Session | None = None) -> list[str]:
    """Все символы рынка за всю историю архива, включая делистнутые."""
    prefix = MARKET_PREFIX[market] + "/"
    prefixes, _ = _list_prefix(prefix, session)
    return sorted(p[len(prefix) :].rstrip("/") for p in prefixes)


def list_months(
    symbol: str, interval: str = "1d", market: str = "spot", session: requests.Session | None = None
) -> list[str]:
    """Месяцы вида 'YYYY-MM', для которых у символа есть данные.

    Пустой список = символа с таким интервалом в архиве нет.
    """
    prefix = f"{MARKET_PREFIX[market]}/{symbol}/{interval}/"
    _, keys = _list_prefix(prefix, session)
    months = []
    for key in keys:
        name = key.rsplit("/", 1)[-1]
        if name.endswith(".zip"):
            months.append(name[: -len(".zip")][-7:])
    return sorted(set(months))


def _normalize_epoch(series: pd.Series) -> pd.Series:
    """Единица времени определяется ПОСТРОЧНО, а не по максимуму столбца.

    Архив отдаёт open_time в миллисекундах, но в части файлов 2025+ Binance
    перешёл на микросекунды, причём переход случается ВНУТРИ месячного файла.
    Определение единицы по максимуму столбца тогда трактует весь файл как
    микросекунды, и ms-строки схлопываются в январь 1970 (поймано на
    KLAYUSDT: три подряд идущих дня сели на одну дату).
    """
    values = pd.to_numeric(series, errors="coerce")
    nanos = np.where(
        values > 1e17,
        values,
        np.where(
            values > 1e14,
            values * 1_000,
            np.where(values > 1e11, values * 1_000_000, values * 1_000_000_000),
        ),
    )
    return pd.to_datetime(nanos, unit="ns", utc=True)


def fetch_klines(
    symbol: str,
    month: str,
    interval: str = "1d",
    market: str = "spot",
    session: requests.Session | None = None,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Один месячный файл klines. Пустой DataFrame, если файла нет (404)."""
    fname = f"{symbol}-{interval}-{month}.zip"
    url = f"{DOWNLOAD_URL}/{MARKET_PREFIX[market]}/{symbol}/{interval}/{fname}"
    cache_path = CACHE_DIR / market / symbol / interval / fname

    payload: bytes | None = None
    if use_cache and cache_path.exists():
        payload = cache_path.read_bytes()
    else:
        resp = (session or requests).get(url, timeout=120)
        if resp.status_code == 404:
            return pd.DataFrame(columns=KLINE_COLUMNS)
        resp.raise_for_status()
        payload = resp.content
        if use_cache:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_bytes(payload)

    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        inner = zf.namelist()[0]
        raw = zf.read(inner)

    first_line = raw.split(b"\n", 1)[0]
    header = 0 if first_line.lower().startswith(b"open_time") else None

    df = pd.read_csv(
        io.BytesIO(raw),
        header=header,
        names=KLINE_COLUMNS if header is None else None,
    )
    df = df[KLINE_COLUMNS[:11]]
    df["open_time"] = _normalize_epoch(df["open_time"])
    df["close_time"] = _normalize_epoch(df["close_time"])
    df.insert(0, "symbol", symbol)
    return df
