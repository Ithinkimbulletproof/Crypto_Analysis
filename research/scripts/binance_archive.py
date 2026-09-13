"""Чтение публичного архива data.binance.vision.

Вселенная строится ПЕРЕЧИСЛЕНИЕМ БАКЕТА, а не текущим списком торгуемых
символов: в архиве остаются делистнутые пары, и именно они несут смещение
выживания. shell/fetch-all-trading-pairs.sh из binance-public-data отдаёт
только живые символы и здесь не используется.

Побочное следствие перечисления: набор месячных файлов символа задаёт его
период листинга. Последний доступный месяц = месяц остановки торгов, то
есть делистинг определяется point-in-time, без внешнего источника.

СХЕМА ПУТИ У АРХИВА НЕ ОДНА, ИХ ДВЕ. Предположение «всегда есть уровень
интервала» не давало скачать ни фондирование, ни метрики — путь собирался
с лишним сегментом и всё отдавало 404:

    с интервалом:  data/<рынок>/<частота>/<набор>/SYMBOL/INTERVAL/FILE.zip
                   klines, indexPriceKlines, markPriceKlines, premiumIndexKlines
    без интервала: data/<рынок>/<частота>/<набор>/SYMBOL/FILE.zip
                   metrics, fundingRate, bookDepth, bookTicker, aggTrades,
                   trades, liquidationSnapshot

Частоты тоже не универсальны, и это проверено перечислением бакета, а не
документацией: у metrics и bookDepth МЕСЯЧНЫХ файлов не существует вовсе
(префикс monthly/metrics/ пуст), у fundingRate не существует ДНЕВНЫХ.
Запрос несуществующей частоты поднимает ArchiveUnavailable, а не возвращает
пустой список: пустой список неотличим от «у символа нет данных» и молча
урезал бы выборку.

ЛИКВИДАЦИИ ВОССТАНОВИТЬ НЕЛЬЗЯ. futures/um/liquidationSnapshot удалён из
бакета целиком: и daily-, и monthly-префикс пусты, отдельные ключи отдают
404. Сбор остановлен после 2024-03-31. Обращение к этому набору поднимает
ArchiveUnavailable — иначе пайплайн получил бы пустые ликвидации и прочитал
бы их как «ликвидаций не было».

ДВЕ ЛОВУШКИ ФОРМАТА при чтении:

  * SPOT klines идут БЕЗ строки заголовка и в МИКРОсекундах, FUTURES klines —
    С заголовком и в МИЛЛИсекундах, причём имена колонок у фьючерсов свои
    (count вместо trades, taker_buy_volume вместо taker_buy_base_volume).
    Поэтому заголовок определяется по первой строке, а имена колонок всегда
    навязываются позиционно: порядок колонок одинаков, названия — нет.
  * старые файлы metrics содержат каждую строку ДВАЖДЫ (2020-09-01 BTCUSDT:
    576 строк данных при 288 уникальных create_time). Без дедупликации
    поедут все средние, а заметить это по самим средним невозможно.
"""

from __future__ import annotations

import io
import re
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

# Корень рынка в бакете. Спот и фьючерсы лежат на разной глубине.
ARCHIVE_ROOT = {
    "spot": "data/spot",
    "um": "data/futures/um",
    "cm": "data/futures/cm",
}

# Наборы, у которых в пути ЕСТЬ уровень интервала.
INTERVAL_DATASETS = frozenset(
    {"klines", "indexPriceKlines", "markPriceKlines", "premiumIndexKlines"}
)

# Наборы, у которых уровня интервала НЕТ.
FLAT_DATASETS = frozenset(
    {
        "metrics",
        "fundingRate",
        "bookDepth",
        "bookTicker",
        "aggTrades",
        "trades",
        "liquidationSnapshot",
    }
)

DATASETS = INTERVAL_DATASETS | FLAT_DATASETS

BOTH_FREQUENCIES = frozenset({"daily", "monthly"})

# Только исключения; у всех остальных наборов есть обе частоты.
# Каждая строка подтверждена перечислением бакета.
DATASET_FREQUENCIES = {
    "metrics": frozenset({"daily"}),
    "bookDepth": frozenset({"daily"}),
    "fundingRate": frozenset({"monthly"}),
}

# Наборы, изъятые из архива целиком: (рынок, набор) -> объяснение.
REMOVED_DATASETS = {
    ("um", "liquidationSnapshot"): (
        "futures/um/liquidationSnapshot удалён из архива: сбор остановлен после "
        "2024-03-31, оба префикса (daily и monthly) пусты, отдельные ключи отдают 404. "
        "Ликвидации по USDT-перпам из бесплатного архива восстановить нельзя — "
        "нужен платный источник или собственный сбор в реальном времени."
    )
}

# Жёсткая граница бэкфилла metrics: раньше этого дня файлов нет ни у одного
# символа, кроме BTCUSDT. Проверено живыми запросами: SOLUSDT 2021-11-30 -> 404,
# 2021-12-01 -> 200; BTCUSDT 2020-08-31 -> 404, 2020-09-01 -> 200.
METRICS_BACKFILL_START = "2021-12-01"
METRICS_BACKFILL_START_OVERRIDES = {"BTCUSDT": "2020-09-01"}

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

METRICS_COLUMNS = [
    "create_time",
    "symbol",
    "sum_open_interest",
    "sum_open_interest_value",
    "count_toptrader_long_short_ratio",
    "sum_toptrader_long_short_ratio",
    "count_long_short_ratio",
    "sum_taker_long_short_vol_ratio",
]

FUNDING_COLUMNS = ["calc_time", "funding_interval_hours", "last_funding_rate"]

_MONTH_PERIOD = re.compile(r"^\d{4}-\d{2}$")
_DAY_PERIOD = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class ArchiveUnavailable(RuntimeError):
    """Запрошенного среза в архиве не существует В ПРИНЦИПЕ.

    Отдельный класс нужен, чтобы отличить «такого набора нет и не будет» от
    «файла за этот период нет» (404, законный ответ) и от сетевого отказа.
    Все три раньше сходились в пустой DataFrame, и дальше по пайплайну
    читались одинаково — как «данных не было».
    """


# ════════════════════════════════════════════════════════════════
# Сборка путей
# ════════════════════════════════════════════════════════════════


def resolve_frequency(dataset: str, frequency: str | None = None) -> str:
    """Частота набора: проверенная, либо выбранная по умолчанию.

    По умолчанию берётся monthly (файлов на порядок меньше), а если месячных
    у набора не бывает — daily.
    """
    if dataset not in DATASETS:
        raise ArchiveUnavailable(f"неизвестный набор архива: {dataset!r}")

    available = DATASET_FREQUENCIES.get(dataset, BOTH_FREQUENCIES)
    if frequency is None:
        return "monthly" if "monthly" in available else "daily"
    if frequency not in BOTH_FREQUENCIES:
        raise ArchiveUnavailable(f"частота бывает только daily или monthly, получено {frequency!r}")
    if frequency not in available:
        only = ", ".join(sorted(available))
        raise ArchiveUnavailable(
            f"у набора {dataset} нет файлов частоты {frequency}: в архиве есть только {only}"
        )
    return frequency


def _check_market(market: str, dataset: str) -> None:
    if market not in ARCHIVE_ROOT:
        raise ArchiveUnavailable(f"неизвестный рынок: {market!r}")
    removed = REMOVED_DATASETS.get((market, dataset))
    if removed:
        raise ArchiveUnavailable(removed)


def dataset_prefix(
    market: str = "spot", dataset: str = "klines", frequency: str | None = None
) -> str:
    """Префикс набора: data/<рынок>/<частота>/<набор>/."""
    _check_market(market, dataset)
    freq = resolve_frequency(dataset, frequency)
    return f"{ARCHIVE_ROOT[market]}/{freq}/{dataset}/"


def symbol_prefix(
    symbol: str,
    market: str = "spot",
    dataset: str = "klines",
    frequency: str | None = None,
    interval: str = "1d",
) -> str:
    """Префикс символа. Уровень интервала появляется только там, где он есть."""
    prefix = f"{dataset_prefix(market, dataset, frequency)}{symbol}/"
    if dataset in INTERVAL_DATASETS:
        prefix += f"{interval}/"
    return prefix


def archive_key(
    symbol: str,
    period: str,
    market: str = "spot",
    dataset: str = "klines",
    interval: str = "1d",
) -> str:
    """Полный ключ файла. Частота выводится из периода: YYYY-MM или YYYY-MM-DD.

    В имени файла между символом и периодом стоит интервал у klines-подобных
    наборов и имя набора у всех остальных: BTCUSDT-1d-2025-06.zip против
    BTCUSDT-fundingRate-2025-06.zip.
    """
    frequency = period_frequency(period)
    tag = interval if dataset in INTERVAL_DATASETS else dataset
    prefix = symbol_prefix(symbol, market, dataset, frequency, interval)
    return f"{prefix}{symbol}-{tag}-{period}.zip"


def period_frequency(period: str) -> str:
    """'2025-06' -> monthly, '2025-06-01' -> daily."""
    if _MONTH_PERIOD.match(period):
        return "monthly"
    if _DAY_PERIOD.match(period):
        return "daily"
    raise ArchiveUnavailable(f"период должен быть YYYY-MM или YYYY-MM-DD, получено {period!r}")


def metrics_backfill_start(symbol: str) -> str:
    """Первый день, за который у символа вообще может быть файл metrics."""
    return METRICS_BACKFILL_START_OVERRIDES.get(symbol, METRICS_BACKFILL_START)


# ════════════════════════════════════════════════════════════════
# Перечисление бакета
# ════════════════════════════════════════════════════════════════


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


def list_symbols(
    market: str = "spot",
    session: requests.Session | None = None,
    dataset: str = "klines",
    frequency: str | None = None,
) -> list[str]:
    """Все символы рынка за всю историю архива, включая делистнутые."""
    prefix = dataset_prefix(market, dataset, frequency)
    prefixes, _ = _list_prefix(prefix, session)
    return sorted(p[len(prefix) :].rstrip("/") for p in prefixes)


def parse_periods(keys: list[str], symbol: str, frequency: str) -> list[str]:
    """Периоды из имён ключей. Всё, что не легло на строгий шаблон, отброшено.

    Раньше период брался срезом name[:-4][-7:], и в data/futures/um/monthly/
    aggTrades/BTCUSDT/ лежащий рядом мусорный ключ
    part-00000-0fae7358-a956-4804-a6d4-1682c07a5127-c000.zip давал фиктивный
    месяц '27-c000'. Такой месяц уходил в загрузку, возвращал 404 и попадал в
    статистику отказов — то есть мусор в бакете выглядел как сбой сети.
    """
    digits = r"(\d{4})-(\d{2})" if frequency == "monthly" else r"(\d{4})-(\d{2})-(\d{2})"
    pattern = re.compile(rf"^{re.escape(symbol)}-.*-{digits}\.zip$")

    periods = set()
    for key in keys:
        match = pattern.match(key.rsplit("/", 1)[-1])
        if match:
            periods.add("-".join(match.groups()))
    return sorted(periods)


def list_months(
    symbol: str,
    interval: str = "1d",
    market: str = "spot",
    session: requests.Session | None = None,
    dataset: str = "klines",
) -> list[str]:
    """Месяцы вида 'YYYY-MM', за которые у символа есть файлы набора.

    Пустой список = символа с такими параметрами в архиве нет. Набор, у
    которого месячных файлов не бывает (metrics, bookDepth), поднимает
    ArchiveUnavailable, а не отдаёт пустоту.
    """
    prefix = symbol_prefix(symbol, market, dataset, "monthly", interval)
    _, keys = _list_prefix(prefix, session)
    return parse_periods(keys, symbol, "monthly")


def list_days(
    symbol: str,
    interval: str = "1d",
    market: str = "spot",
    session: requests.Session | None = None,
    dataset: str = "klines",
) -> list[str]:
    """Дни вида 'YYYY-MM-DD', за которые у символа есть файлы набора.

    Набор без дневных файлов (fundingRate) поднимает ArchiveUnavailable.
    """
    prefix = symbol_prefix(symbol, market, dataset, "daily", interval)
    _, keys = _list_prefix(prefix, session)
    return parse_periods(keys, symbol, "daily")


# ════════════════════════════════════════════════════════════════
# Загрузка и разбор файлов
# ════════════════════════════════════════════════════════════════


def fetch_archive_file(
    symbol: str,
    period: str,
    market: str = "spot",
    dataset: str = "klines",
    interval: str = "1d",
    session: requests.Session | None = None,
    use_cache: bool = True,
) -> bytes | None:
    """Содержимое единственного файла внутри zip-а. None, если файла нет (404).

    Любой другой код ответа поднимает исключение: 5xx, прочитанный как
    «данных нет», — это дыра в выборке, неотличимая от делистинга.
    """
    key = archive_key(symbol, period, market, dataset, interval)
    # Кэш повторяет структуру бакета, только без общего корня 'data/': иначе
    # два набора с одинаковым именем файла легли бы друг на друга.
    cache_path = CACHE_DIR / key.removeprefix("data/")

    if use_cache and cache_path.exists():
        payload = cache_path.read_bytes()
    else:
        resp = (session or requests).get(f"{DOWNLOAD_URL}/{key}", timeout=120)
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        payload = resp.content
        if use_cache:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_bytes(payload)

    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        return zf.read(zf.namelist()[0])


def read_archive_csv(raw: bytes, columns: list[str]) -> pd.DataFrame:
    """CSV архива в таблицу с ФИКСИРОВАННЫМИ именами колонок.

    Наличие заголовка определяется по первой строке, а не по набору данных:
    у spot klines заголовка нет, у futures klines он есть. Имена из файла при
    этом не используются — порядок колонок одинаков, а названия у фьючерсов
    свои (count, taker_buy_volume), и подстроиться под них означало бы иметь
    две разные схемы таблицы на выходе одной функции.
    """
    first_line = raw.split(b"\n", 1)[0].strip().lower()
    has_header = first_line.startswith(columns[0].encode())
    frame = pd.read_csv(io.BytesIO(raw), header=0 if has_header else None, names=columns)
    return frame.reset_index(drop=True)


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
    period: str,
    interval: str = "1d",
    market: str = "spot",
    session: requests.Session | None = None,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Один файл klines (месячный или дневной — по виду period).

    Пустой DataFrame, если файла нет (404).
    """
    raw = fetch_archive_file(symbol, period, market, "klines", interval, session, use_cache)
    if raw is None:
        return pd.DataFrame(columns=KLINE_COLUMNS)

    df = read_archive_csv(raw, KLINE_COLUMNS)
    df = df[KLINE_COLUMNS[:11]]
    df["open_time"] = _normalize_epoch(df["open_time"])
    df["close_time"] = _normalize_epoch(df["close_time"])
    df.insert(0, "symbol", symbol)
    return df


def fetch_metrics(
    symbol: str,
    day: str,
    market: str = "um",
    session: requests.Session | None = None,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Один ДНЕВНОЙ файл metrics (открытый интерес и лонг/шорт-соотношения).

    Месячных файлов у metrics не существует, поэтому period здесь всегда день.
    Дни раньше границы бэкфилла не запрашиваются вовсе: их в архиве нет ни у
    одного символа, а лишние 404 неотличимы в статистике от отказов сети.

    Строки дедуплицируются: в старых файлах каждая запись продублирована
    (2020-09-01 BTCUSDT — 576 строк при 288 уникальных create_time), и без
    дедупликации любое среднее по такому файлу считается по удвоенной выборке.
    """
    if period_frequency(day) != "daily":
        raise ArchiveUnavailable(f"у metrics бывают только дневные файлы, получено {day!r}")
    if day < metrics_backfill_start(symbol):
        return pd.DataFrame(columns=METRICS_COLUMNS)

    raw = fetch_archive_file(symbol, day, market, "metrics", session=session, use_cache=use_cache)
    if raw is None:
        return pd.DataFrame(columns=METRICS_COLUMNS)
    return read_metrics(raw)


def read_metrics(raw: bytes) -> pd.DataFrame:
    """Разбор CSV metrics с обязательной дедупликацией по create_time."""
    frame = read_archive_csv(raw, METRICS_COLUMNS)
    frame = frame.drop_duplicates(subset=["create_time"], keep="first")
    frame["create_time"] = pd.to_datetime(frame["create_time"], utc=True, errors="coerce")
    return frame.sort_values("create_time").reset_index(drop=True)


def fetch_funding_rate(
    symbol: str,
    month: str,
    market: str = "um",
    session: requests.Session | None = None,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Один МЕСЯЧНЫЙ файл fundingRate. Дневных у этого набора не существует."""
    if period_frequency(month) != "monthly":
        raise ArchiveUnavailable(f"у fundingRate бывают только месячные файлы, получено {month!r}")

    raw = fetch_archive_file(
        symbol, month, market, "fundingRate", session=session, use_cache=use_cache
    )
    if raw is None:
        return pd.DataFrame(columns=["symbol", *FUNDING_COLUMNS])

    frame = read_archive_csv(raw, FUNDING_COLUMNS)
    frame.insert(0, "symbol", symbol)
    return frame
