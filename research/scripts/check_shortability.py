"""Осуществимость шортов: был ли у монеты перп-контракт на дату t.

Раздел 6 протокола (README) требует проверять наличие перпа по каждой монете
на каждую дату, а раздел 7 делает нереализуемость шортов для больше чем
половины вселенной основанием для остановки. Сорты показали, что вся альфа
сидит именно в шортах высоковолатильных альткоинов, поэтому проверка идёт
первой.

Определяется point-in-time из самого архива: наличие месячного файла klines
у USD-M перпа означает, что контракт в этом месяце торговался.

Отказ архива и отсутствие контракта дают одинаково пустой список месяцев,
поэтому они РАЗЛИЧАЮТСЯ явно. Иначе сетевой сбой выглядел бы дальше по
пайплайну как «перпа не было», то есть двигал бы главное число ровно в
сторону отрицательного вывода — того самого, который работа и сделала.

Вход:  data/universe/universe_survivorship_free.parquet (build_universe).
Выход: data/universe/perp_calendar.parquet — его читают calibrate_spread,
       fetch_funding, evaluate_net_alpha и shortability_by_quintile.
Код возврата 1, если доля отказов архива превысила допуск или если средняя
шортабельность вселенной не выше SHORTABLE_MIN_SHARE.
"""

import sys
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import pandas as pd
from tqdm import tqdm

from .binance_archive import list_symbols
from .common import DATA_DIR, attach_shortable, failures_within_tolerance, months_for

UNIVERSE = DATA_DIR / "universe" / "universe_survivorship_free.parquet"
OUT = DATA_DIR / "universe" / "perp_calendar.parquet"
WORKERS = 24

INTERVAL = "1d"
MARKET = "um"

# Порог раздела 7: шорты считаются нереализуемыми, если перп доступен не
# больше чем на половине наблюдений вселенной.
SHORTABLE_MIN_SHARE = 0.5


def main() -> int:
    universe = pd.read_parquet(UNIVERSE)
    universe["date"] = pd.to_datetime(universe["date"], utc=True)
    needed = sorted(universe["symbol"].unique())
    print(f"монет во вселенной: {len(needed)}")

    perp_symbols = set(list_symbols(MARKET))
    overlap = [s for s in needed if s in perp_symbols]
    print(f"из них когда-либо имели перп: {len(overlap)} ({len(overlap) / len(needed):.0%})")

    ask = partial(months_for, interval=INTERVAL, market=MARKET)
    rows = []
    failed = 0
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for symbol, months, ok in tqdm(pool.map(ask, overlap), total=len(overlap), desc="перпы"):
            if not ok:
                failed += 1
                continue
            rows.extend((symbol, month) for month in months)

    # Проверка идёт ДО записи: урезанный календарь отравляет весь пайплайн
    # ниже по течению, и заметить это там уже не по чему.
    if not failures_within_tolerance("архив перпов", failed, len(overlap)):
        print("СТОП: календарь перпов получился бы урезанным, файл не записан")
        return 1

    calendar = pd.DataFrame(rows, columns=["symbol", "month"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    calendar.to_parquet(OUT, index=False)

    universe["shortable"] = attach_shortable(universe, OUT)

    share = universe["shortable"].mean()
    print(f"\nнаблюдений вселенной с доступным перпом: {share:.1%}")

    per_year = universe.groupby(universe["date"].dt.year)["shortable"].mean()
    print("\nпо годам:")
    for year, value in per_year.items():
        print(f"  {year}: {value:.1%}")

    if share <= SHORTABLE_MIN_SHARE:
        print(
            f"\nСТОП-КРАН РАЗДЕЛА 7 СРАБОТАЛ: перп доступен на {share:.1%} наблюдений "
            f"<= {SHORTABLE_MIN_SHARE:.0%}, шорт-нога нереализуема"
        )
        return 1

    print(
        f"\nстоп-кран раздела 7 по вселенной не сработал ({share:.1%} > "
        f"{SHORTABLE_MIN_SHARE:.0%}). Ключевой вопрос, однако, — шортабельность "
        f"там, ГДЕ СИДИТ АЛЬФА, то есть в верхнем квинтиле по волатильности; "
        f"её проверяет shortability_by_quintile."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
