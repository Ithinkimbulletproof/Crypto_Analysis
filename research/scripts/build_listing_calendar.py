"""Календарь листинга по всем USDT-символам архива.

Баров не качает: берёт только набор месячных файлов у каждого символа.
Первый файл = месяц листинга, последний = месяц остановки торгов. Это даёт
кривую «сколько монет было живо в каждый месяц» до того, как принято решение
о глубине истории и пороге объёма.

Символ считается живым в месяце M, если файл за M существует. Дыра внутри
периода означает месяц без сделок и живым не считается.
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from binance_archive import list_months, list_symbols

OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "universe"
QUOTE = "USDT"
INTERVAL = "1d"
MARKET = "spot"
WORKERS = 12


def months_for(symbol: str) -> tuple[str, list[str]]:
    session = requests.Session()
    try:
        return symbol, list_months(symbol, INTERVAL, MARKET, session)
    except Exception:
        return symbol, []


def main() -> int:
    symbols = [s for s in list_symbols(MARKET) if s.endswith(QUOTE)]
    print(f"{QUOTE}-символов в архиве за всю историю: {len(symbols)}")

    rows = []
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for symbol, months in tqdm(pool.map(months_for, symbols),
                                   total=len(symbols), desc="листинг"):
            for month in months:
                rows.append((symbol, month))

    if not rows:
        print("Ничего не собралось.")
        return 1

    df = pd.DataFrame(rows, columns=["symbol", "month"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT_DIR / f"listing_calendar_{QUOTE.lower()}.parquet", index=False)

    span = df.groupby("symbol")["month"].agg(["min", "max", "count"])
    print(f"\nсимволов с данными {INTERVAL}: {len(span)}, "
          f"месячных файлов всего: {len(df):,}")

    alive = df.groupby("month")["symbol"].nunique()
    last_month = df["month"].max()
    dead = span[span["max"] < last_month]
    print(f"перестали торговаться до {last_month}: {len(dead)} символов "
          f"({len(dead) / len(span):.0%})")

    print("\nживых USDT-пар на конец года:")
    for year in range(2017, int(last_month[:4]) + 1):
        dec = [m for m in alive.index if m.startswith(str(year))]
        if dec:
            m = max(dec)
            print(f"  {m}: {alive[m]:>4}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
