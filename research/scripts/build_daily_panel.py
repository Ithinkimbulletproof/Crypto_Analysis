"""Сборка сырой дневной панели из архива Binance.

Читает календарь листинга, качает месячные 1d-файлы начиная с START_MONTH,
складывает в одну длинную таблицу (symbol, date, OHLCV). Идемпотентно:
зипы кэшируются на диск, повторный запуск ничего не перекачивает.

История начинается с 2021-01 сознательно: до 2020 года USDT-пар слишком
мало для кросс-секции (87 штук на конец 2019, 22 на конец 2018), и тянуть
ради них BTC-котированные пары с пересчётом через BTCUSDT значит добавить
слой преобразований ради лет, в которых кросс-секции всё равно нет.

Пропуски НЕ заполняются. Отсутствие бара — это факт (пара не торговалась),
а не дырка, которую надо чинить: ffill протащил бы мёртвую цену вперёд, а
bfill — будущее в прошлое. Данные остаются сырыми, решения о пропусках
принимаются на уровне построения вселенной.

Попытке 35 (тайминг тренда) нужна история с 2017-08: правилу MA200 нужно 200
закрытий до первой даты выборки, а условию C3 — недели до окна T2. Она
собирается тем же кодом в ОТДЕЛЬНЫЙ файл опциями --start-month и --out; без
опций поведение прежнее, и файл закрытого исследования не меняется.

Вход:  data/universe/listing_calendar_usdt.parquet (build_listing_calendar).
Выход: data/panel/daily_ohlcv_usdt.parquet — основа всего дальнейшего
       (или путь из --out, относительно data/).
Код возврата 1, если проверки качества не прошли или доля неудачных загрузок
превысила допуск. Пропущенные бары проверками качества НЕ ловятся: они не
дубли, не NaN и не битый OHLC, а просто отсутствующие строки, неотличимые от
делистинга, — поэтому отказы считаются отдельно.
"""

import argparse
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from tqdm import tqdm

from .binance_archive import fetch_klines
from .common import DATA_DIR, failures_within_tolerance

CALENDAR = DATA_DIR / "universe" / "listing_calendar_usdt.parquet"
OUT_PATH = DATA_DIR / "panel" / "daily_ohlcv_usdt.parquet"

START_MONTH = "2021-01"
INTERVAL = "1d"
MARKET = "spot"
WORKERS = 32

# Taker-колонки нужны эксперименту B (дисбаланс taker-потока, README). Закрытое
# исследование их не читает: факторы считаются только из OHLCV и оборота.
KEEP = [
    "symbol",
    "date",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "quote_volume",
    "trades",
    "taker_buy_base_volume",
    "taker_buy_quote_volume",
]

_local = threading.local()


def get_session() -> requests.Session:
    """Одна сессия на поток: без неё каждый файл в 2 КБ платил за новое
    TCP- и TLS-рукопожатие, и загрузка упиралась в latency, а не в канал."""
    session = getattr(_local, "session", None)
    if session is None:
        session = requests.Session()
        adapter = HTTPAdapter(pool_connections=4, pool_maxsize=4, max_retries=3)
        session.mount("https://", adapter)
        _local.session = session
    return session


def fetch_one(task: tuple[str, str]) -> tuple[pd.DataFrame, bool]:
    """Один месячный файл плюс признак, удалось ли его получить.

    fetch_klines отдаёт пустую таблицу только на 404 — это законный ответ
    («такого месяца у символа нет»). Любой другой код и любая сетевая ошибка
    поднимают исключение, и вот его молча съедать нельзя: серия 5xx дала бы
    урезанную панель с дырами, неотличимыми от делистинга.
    """
    symbol, month = task
    session = get_session()
    try:
        df = fetch_klines(symbol, month, INTERVAL, MARKET, session)
    except Exception:
        return pd.DataFrame(), False
    if df.empty:
        return df, True
    df = df.rename(columns={"open_time": "date"})
    df["date"] = df["date"].dt.floor("D")
    return df[KEEP], True


def quality_report(panel: pd.DataFrame) -> list[str]:
    problems = []

    dupes = panel.duplicated(subset=["symbol", "date"]).sum()
    if dupes:
        problems.append(f"противоречивых баров на один (symbol, date): {dupes:,}")

    epoch_junk = int((panel["date"] < "2015-01-01").sum())
    if epoch_junk:
        problems.append(f"строк с датой до 2015 (сбитая единица времени): {epoch_junk:,}")

    prices = panel[["open", "high", "low", "close"]]
    nonpositive = int((prices <= 0).any(axis=1).sum())
    if nonpositive:
        problems.append(f"строк с ценой <= 0: {nonpositive:,}")

    broken = int(
        (
            (panel["high"] < panel["low"])
            | (panel["high"] < panel[["open", "close"]].max(axis=1))
            | (panel["low"] > panel[["open", "close"]].min(axis=1))
        ).sum()
    )
    if broken:
        problems.append(f"строк с несогласованным OHLC: {broken:,}")

    nans = int(panel[KEEP].isna().any(axis=1).sum())
    if nans:
        problems.append(f"строк с пропусками: {nans:,}")

    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--start-month", default=START_MONTH, help="первый месяц, ГГГГ-ММ")
    parser.add_argument("--out", default=None, help="файл панели относительно data/")
    args = parser.parse_args()
    start_month = args.start_month
    out_path = DATA_DIR / args.out if args.out else OUT_PATH

    calendar = pd.read_parquet(CALENDAR)
    tasks = [(row.symbol, row.month) for row in calendar.itertuples() if row.month >= start_month]
    symbols = calendar.loc[calendar.month >= start_month, "symbol"].nunique()
    print(f"файлов к загрузке: {len(tasks):,} по {symbols} символам, с {start_month}")

    frames = []
    failed = 0
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for df, ok in tqdm(pool.map(fetch_one, tasks), total=len(tasks), desc="klines"):
            if not ok:
                failed += 1
            elif not df.empty:
                frames.append(df)

    if not frames:
        print("Ничего не загрузилось.")
        return 1

    # До записи: панель с дырами от сетевых отказов внешне выглядит здоровой,
    # и ниже по пайплайну эти дыры читаются как делистинги.
    if not failures_within_tolerance("архив klines", failed, len(tasks)):
        print("СТОП: панель получилась бы урезанной, файл не записан")
        return 1

    panel = pd.concat(frames, ignore_index=True)

    before = len(panel)
    panel = panel.drop_duplicates(subset=KEEP)
    exact_dupes = before - len(panel)
    if exact_dupes:
        print(f"убрано побайтово одинаковых строк: {exact_dupes}")

    panel = panel.sort_values(["symbol", "date"]).reset_index(drop=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(out_path, index=False, compression="zstd")

    print(
        f"\nпанель: {len(panel):,} строк, {panel.symbol.nunique()} символов, "
        f"{panel.date.min():%Y-%m-%d} .. {panel.date.max():%Y-%m-%d}"
    )
    print(f"файл: {out_path} ({out_path.stat().st_size / 1024 / 1024:.1f} МБ)")

    per_day = panel.groupby("date")["symbol"].nunique()
    print(
        f"символов в день: медиана {per_day.median():.0f}, "
        f"минимум {per_day.min()}, максимум {per_day.max()}"
    )

    problems = quality_report(panel)
    if problems:
        print("\nПРОБЛЕМЫ КАЧЕСТВА:")
        for p in problems:
            print(f"  {p}")
        return 1

    print(
        "\nПроверки качества пройдены: дублей нет, OHLC согласован, "
        "пропусков нет, цены положительные."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
