"""Ставки фондирования по перпам USD-M.

Позиция на перпе платит или получает фондирование каждые 8 часов, то есть
21 раз за неделю удержания. При типичных 0.01% за начисление это порядка
0.2% в неделю на ногу — величина того же порядка, что все остальные издержки
вместе. Без неё оценка net-альфы неполна.

Знак: положительная ставка означает, что лонги платят шортам. Значит для
длинной ноги это издержка, для короткой — доход, и в стратегии, где шортятся
высоковолатильные монеты, ноги частично компенсируют друг друга.
"""
import io
import sys
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from binance_archive import _list_prefix

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
PERP = DATA_DIR / "universe" / "perp_calendar.parquet"
OUT = DATA_DIR / "costs" / "funding.parquet"
DOWNLOAD = "https://data.binance.vision/data/futures/um/monthly/fundingRate"

WORKERS = 32
COLUMNS = ["calc_time", "funding_interval_hours", "last_funding_rate"]

_local = threading.local()


def session() -> requests.Session:
    existing = getattr(_local, "s", None)
    if existing is None:
        existing = requests.Session()
        existing.mount("https://", HTTPAdapter(pool_connections=4, pool_maxsize=4,
                                               max_retries=3))
        _local.s = existing
    return existing


def fetch(task: tuple[str, str]) -> pd.DataFrame:
    symbol, month = task
    url = f"{DOWNLOAD}/{symbol}/{symbol}-fundingRate-{month}.zip"
    try:
        resp = session().get(url, timeout=120)
    except Exception:
        return pd.DataFrame()
    if resp.status_code != 200:
        return pd.DataFrame()

    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        raw = zf.read(zf.namelist()[0])

    head = raw.split(b"\n", 1)[0].lower()
    header = 0 if head.startswith(b"calc_time") else None
    frame = pd.read_csv(io.BytesIO(raw), header=header,
                        names=COLUMNS if header is None else None)
    if frame.empty:
        return frame
    frame["symbol"] = symbol
    return frame[["symbol", "calc_time", "last_funding_rate"]]


def main() -> int:
    perp = pd.read_parquet(PERP)
    tasks = list(perp[["symbol", "month"]].itertuples(index=False, name=None))
    print(f"файлов к загрузке: {len(tasks):,} по {perp.symbol.nunique()} перпам",
          flush=True)

    frames = []
    done = 0
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for frame in pool.map(fetch, tasks):
            done += 1
            if done % 2000 == 0:
                print(f"  {done:,}/{len(tasks):,}", flush=True)
            if not frame.empty:
                frames.append(frame)

    if not frames:
        print("ничего не загрузилось")
        return 1

    funding = pd.concat(frames, ignore_index=True)
    funding["date"] = pd.to_datetime(funding["calc_time"], unit="ms", utc=True).dt.floor("D")
    funding = funding.rename(columns={"last_funding_rate": "rate"})

    daily = (funding.groupby(["symbol", "date"], as_index=False)["rate"]
             .sum().rename(columns={"rate": "funding_daily"}))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    daily.to_parquet(OUT, index=False)

    print(f"\nначислений: {len(funding):,}, символов: {funding.symbol.nunique()}, "
          f"{funding.date.min():%Y-%m-%d} .. {funding.date.max():%Y-%m-%d}")
    print(f"дневная ставка: медиана {daily.funding_daily.median():.5%}, "
          f"среднее {daily.funding_daily.mean():.5%}")
    print(f"в неделю (x7): медиана {daily.funding_daily.median() * 7:.4%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
