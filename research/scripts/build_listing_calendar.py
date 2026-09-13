"""Календарь листинга по всем USDT-символам архива.

Баров не качает: берёт только набор месячных файлов у каждого символа.
Первый файл = месяц листинга, последний = месяц остановки торгов. Это даёт
кривую «сколько монет было живо в каждый месяц» до того, как принято решение
о глубине истории и пороге объёма.

Символ считается живым в месяце M, если файл за M существует. Дыра внутри
периода означает месяц без сделок и живым не считается.

Вход:  перечисление бакета архива, локальных файлов не требует.
Выход: data/universe/listing_calendar_usdt.parquet (его читает
       build_daily_panel).
Код возврата 1, если ничего не собралось или доля отказов архива превысила
допуск: потерянный символ выглядит дальше как «пара не торговалась».
"""

import sys
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import pandas as pd
from tqdm import tqdm

from .binance_archive import list_symbols
from .common import DATA_DIR, failures_within_tolerance, months_for

OUT_DIR = DATA_DIR / "universe"
QUOTE = "USDT"
INTERVAL = "1d"
MARKET = "spot"
WORKERS = 12


def main() -> int:
    symbols = [s for s in list_symbols(MARKET) if s.endswith(QUOTE)]
    print(f"{QUOTE}-символов в архиве за всю историю: {len(symbols)}")

    ask = partial(months_for, interval=INTERVAL, market=MARKET)
    rows = []
    failed = 0
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for symbol, months, ok in tqdm(pool.map(ask, symbols), total=len(symbols), desc="листинг"):
            if not ok:
                failed += 1
                continue
            rows.extend((symbol, month) for month in months)

    if not rows:
        print("Ничего не собралось.")
        return 1

    if not failures_within_tolerance("архив листинга", failed, len(symbols)):
        print("СТОП: календарь листинга получился бы урезанным, файл не записан")
        return 1

    df = pd.DataFrame(rows, columns=["symbol", "month"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT_DIR / f"listing_calendar_{QUOTE.lower()}.parquet", index=False)

    span = df.groupby("symbol")["month"].agg(["min", "max", "count"])
    print(f"\nсимволов с данными {INTERVAL}: {len(span)}, месячных файлов всего: {len(df):,}")

    alive = df.groupby("month")["symbol"].nunique()
    last_month = df["month"].max()
    dead = span[span["max"] < last_month]
    print(
        f"перестали торговаться до {last_month}: {len(dead)} символов ({len(dead) / len(span):.0%})"
    )

    print("\nживых USDT-пар на конец года:")
    for year in range(2017, int(last_month[:4]) + 1):
        dec = [m for m in alive.index if m.startswith(str(year))]
        if dec:
            m = max(dec)
            print(f"  {m}: {alive[m]:>4}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
