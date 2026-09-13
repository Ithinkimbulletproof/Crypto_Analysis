"""CSV-выгрузка старой crypto_db -> parquet.

Одноразовый шаг: psql \\copy положил три таблицы в data/legacy_db/*.csv,
здесь они переводятся в parquet и проверяются. После проверки исходная
БД больше не нужна — дальше исследование работает только от файлов.

Вход:  data/legacy_db/{marketdata,onchaindata,coingeckoadjustedvolume}.csv.
Выход: те же три таблицы в parquet — их читают смоук-тесты архива.
Код возврата 1, если число строк разошлось с ожидаемым.
"""

import sys

import pandas as pd

from .common import DATA_DIR as ROOT_DATA_DIR

DATA_DIR = ROOT_DATA_DIR / "legacy_db"

DATE_COLUMNS = {"date", "timestamp", "created_at", "updated_at"}

EXPECTED_ROWS = {
    "marketdata": 1_429_648,
    "onchaindata": 198_295,
    "coingeckoadjustedvolume": 3_627,
}


def convert(name: str) -> pd.DataFrame:
    csv_path = DATA_DIR / f"{name}.csv"
    df = pd.read_csv(csv_path, low_memory=False)

    for col in df.columns:
        if col in DATE_COLUMNS:
            df[col] = pd.to_datetime(df[col], utc=True, errors="coerce")

    df.to_parquet(DATA_DIR / f"{name}.parquet", index=False, compression="zstd")
    return df


def main() -> int:
    failures = []

    for name, expected in EXPECTED_ROWS.items():
        df = convert(name)
        ok = len(df) == expected
        if not ok:
            failures.append(f"{name}: {len(df)} строк, ожидалось {expected}")

        parquet_mb = (DATA_DIR / f"{name}.parquet").stat().st_size / 1024 / 1024
        print(
            f"{'OK ' if ok else 'FAIL'} {name}: {len(df):,} строк, "
            f"{len(df.columns)} колонок, {parquet_mb:.1f} МБ parquet"
        )

        for col in df.columns:
            if col in DATE_COLUMNS and df[col].notna().any():
                print(
                    f"       {col}: {df[col].min():%Y-%m-%d} .. {df[col].max():%Y-%m-%d}, "
                    f"пропусков {df[col].isna().sum():,}"
                )

    if failures:
        print("\nРАСХОЖДЕНИЯ:")
        for f in failures:
            print(f"  {f}")
        return 1

    print("\nВсе три таблицы сошлись по числу строк.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
