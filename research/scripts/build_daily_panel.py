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
"""
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from binance_archive import fetch_klines

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CALENDAR = DATA_DIR / "universe" / "listing_calendar_usdt.parquet"
OUT_PATH = DATA_DIR / "panel" / "daily_ohlcv_usdt.parquet"

START_MONTH = "2021-01"
INTERVAL = "1d"
MARKET = "spot"
WORKERS = 32

KEEP = ["symbol", "date", "open", "high", "low", "close",
        "volume", "quote_volume", "trades"]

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


def fetch_one(task: tuple[str, str]) -> pd.DataFrame:
    symbol, month = task
    session = get_session()
    try:
        df = fetch_klines(symbol, month, INTERVAL, MARKET, session)
    except Exception:
        return pd.DataFrame()
    if df.empty:
        return df
    df = df.rename(columns={"open_time": "date"})
    df["date"] = df["date"].dt.floor("D")
    return df[KEEP]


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

    broken = int((
        (panel["high"] < panel["low"])
        | (panel["high"] < panel[["open", "close"]].max(axis=1))
        | (panel["low"] > panel[["open", "close"]].min(axis=1))
    ).sum())
    if broken:
        problems.append(f"строк с несогласованным OHLC: {broken:,}")

    nans = int(panel[KEEP].isna().any(axis=1).sum())
    if nans:
        problems.append(f"строк с пропусками: {nans:,}")

    return problems


def main() -> int:
    calendar = pd.read_parquet(CALENDAR)
    tasks = [
        (row.symbol, row.month)
        for row in calendar.itertuples()
        if row.month >= START_MONTH
    ]
    symbols = calendar.loc[calendar.month >= START_MONTH, "symbol"].nunique()
    print(f"файлов к загрузке: {len(tasks):,} по {symbols} символам, "
          f"с {START_MONTH}")

    frames = []
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for df in tqdm(pool.map(fetch_one, tasks), total=len(tasks), desc="klines"):
            if not df.empty:
                frames.append(df)

    if not frames:
        print("Ничего не загрузилось.")
        return 1

    panel = pd.concat(frames, ignore_index=True)

    before = len(panel)
    panel = panel.drop_duplicates(subset=KEEP)
    exact_dupes = before - len(panel)
    if exact_dupes:
        print(f"убрано побайтово одинаковых строк: {exact_dupes}")

    panel = panel.sort_values(["symbol", "date"]).reset_index(drop=True)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(OUT_PATH, index=False, compression="zstd")

    print(f"\nпанель: {len(panel):,} строк, {panel.symbol.nunique()} символов, "
          f"{panel.date.min():%Y-%m-%d} .. {panel.date.max():%Y-%m-%d}")
    print(f"файл: {OUT_PATH.stat().st_size / 1024 / 1024:.1f} МБ")

    per_day = panel.groupby("date")["symbol"].nunique()
    print(f"символов в день: медиана {per_day.median():.0f}, "
          f"минимум {per_day.min()}, максимум {per_day.max()}")

    problems = quality_report(panel)
    if problems:
        print("\nПРОБЛЕМЫ КАЧЕСТВА:")
        for p in problems:
            print(f"  {p}")
        return 1

    print("\nПроверки качества пройдены: дублей нет, OHLC согласован, "
          "пропусков нет, цены положительные.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
