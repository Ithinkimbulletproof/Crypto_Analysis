"""Смоук-тест парсера архива против независимого источника.

Дневные бары BTCUSDT из архива Binance сверяются с часовыми барами BTC/USDT
из выгрузки старой БД (собирались через ccxt с Bybit), сагрегированными в
дневные. Биржи разные, поэтому точного равенства не ждём: проверяется, что
цены сходятся в пределах доли процента, а не что они идентичны. Цель —
поймать перепутанные колонки, сбитую единицу времени и сдвиг суток.

Объёмы намеренно не сверяются: они по определению разные на разных биржах.

Вход:  data/legacy_db/marketdata.parquet (convert_legacy_csv) и архив.
Выход: печатная таблица; файлов не пишет.
Код возврата 1, если парсер разошёлся с независимым источником.
"""

import sys

import pandas as pd

from .binance_archive import fetch_klines, list_months
from .common import DATA_DIR

LEGACY = DATA_DIR / "legacy_db" / "marketdata.parquet"

SYMBOL = "BTCUSDT"
LEGACY_SYMBOL = "BTC/USDT"
MONTHS = ["2021-03", "2023-07", "2025-11", "2026-05"]

CLOSE_TOLERANCE_PCT = 0.5


def daily_from_legacy(df: pd.DataFrame) -> pd.DataFrame:
    hourly = df[df.cryptocurrency == LEGACY_SYMBOL].copy()
    hourly["day"] = hourly["date"].dt.floor("D")
    return hourly.groupby("day").agg(
        open=("open_price", "first"),
        high=("high_price", "max"),
        low=("low_price", "min"),
        close=("close_price", "last"),
        bars=("close_price", "size"),
    )


def main() -> int:
    months_available = list_months(SYMBOL, "1d", "spot")
    print(
        f"{SYMBOL}: месяцев в архиве {len(months_available)}, "
        f"{months_available[0]} .. {months_available[-1]}"
    )

    legacy_daily = daily_from_legacy(pd.read_parquet(LEGACY))
    failures = []

    for month in MONTHS:
        arch = fetch_klines(SYMBOL, month, "1d", "spot")
        if arch.empty:
            failures.append(f"{month}: архив вернул пусто")
            continue

        arch = arch.set_index(arch["open_time"].dt.floor("D"))
        joined = arch.join(legacy_daily, how="inner", rsuffix="_legacy")

        if joined.empty:
            print(f"  {month}: {len(arch)} дней в архиве, пересечения с legacy нет")
            continue

        diff_pct = (joined["close"] - joined["close_legacy"]).abs() / joined["close_legacy"] * 100
        ohlc_broken = int(
            (
                (joined["high"] < joined["low"])
                | (joined["high"] < joined["close"])
                | (joined["low"] > joined["close"])
            ).sum()
        )

        worst = diff_pct.max()
        ok = worst <= CLOSE_TOLERANCE_PCT and ohlc_broken == 0
        if not ok:
            failures.append(
                f"{month}: макс. расхождение close {worst:.3f}%, битых OHLC {ohlc_broken}"
            )

        print(
            f"  {'OK  ' if ok else 'FAIL'} {month}: дней {len(joined)}, "
            f"close medianΔ={diff_pct.median():.3f}% maxΔ={worst:.3f}%, "
            f"битых OHLC {ohlc_broken}, "
            f"диапазон {joined.index.min():%Y-%m-%d}..{joined.index.max():%Y-%m-%d}"
        )

    if failures:
        print("\nПРОВАЛЫ:")
        for f in failures:
            print(f"  {f}")
        return 1

    print("\nПарсер архива согласуется с независимым источником.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
