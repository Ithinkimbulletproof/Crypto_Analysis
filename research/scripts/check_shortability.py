"""Осуществимость шортов: был ли у монеты перп-контракт на дату t.

Раздел 6 требует проверять наличие перпа по каждой монете на каждую дату, а
раздел 7 делает нереализуемость шортов для больше чем половины вселенной
основанием для остановки. Сорты показали, что вся альфа сидит именно в
шортах высоковолатильных альткоинов, поэтому проверка идёт первой.

Определяется point-in-time из самого архива: наличие месячного файла klines
у USD-M перпа означает, что контракт в этом месяце торговался.
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from binance_archive import list_months, list_symbols

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
UNIVERSE = DATA_DIR / "universe" / "universe_survivorship_free.parquet"
OUT = DATA_DIR / "universe" / "perp_calendar.parquet"
WORKERS = 24


def months_for(symbol: str) -> tuple[str, list[str]]:
    session = requests.Session()
    try:
        return symbol, list_months(symbol, "1d", "um", session)
    except Exception:
        return symbol, []


def main() -> int:
    universe = pd.read_parquet(UNIVERSE)
    universe["date"] = pd.to_datetime(universe["date"], utc=True)
    needed = sorted(universe["symbol"].unique())
    print(f"монет во вселенной: {len(needed)}")

    perp_symbols = set(list_symbols("um"))
    overlap = [s for s in needed if s in perp_symbols]
    print(f"из них когда-либо имели перп: {len(overlap)} "
          f"({len(overlap) / len(needed):.0%})")

    rows = []
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for symbol, months in tqdm(pool.map(months_for, overlap),
                                   total=len(overlap), desc="перпы"):
            for month in months:
                rows.append((symbol, month))

    calendar = pd.DataFrame(rows, columns=["symbol", "month"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    calendar.to_parquet(OUT, index=False)

    live = set(zip(calendar["symbol"], calendar["month"]))
    universe["month"] = universe["date"].dt.strftime("%Y-%m")
    universe["shortable"] = [
        (s, m) in live for s, m in zip(universe["symbol"], universe["month"])
    ]

    share = universe["shortable"].mean()
    print(f"\nнаблюдений вселенной с доступным перпом: {share:.1%}")

    per_year = universe.groupby(universe["date"].dt.year)["shortable"].mean()
    print("\nпо годам:")
    for year, value in per_year.items():
        print(f"  {year}: {value:.1%}")

    print("\nключевой вопрос — шортабельность там, ГДЕ СИДИТ АЛЬФА")
    print("(альфа в шорте верхнего квинтиля по волатильности)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
