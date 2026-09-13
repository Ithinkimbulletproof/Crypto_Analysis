"""Кросс-проверка архива против действительно независимого источника.

marketdata из старой БД для этого не годится: git показывает, что историю
до 2025-02 наливали тем же Binance через ccxt, так что сверка с ней — это
регрессия парсера, а не проверка источника.

CoinGecko считает цену как средневзвешенную по многим биржам, поэтому
price_usd независим от Binance. Точного совпадения не ждём: во-первых
агрегация, во-вторых архив котирован в USDT, а CoinGecko в USD.

Заодно определяется выравнивание суток: снимок CoinGecko на дату D должен
соответствовать открытию дневного бара D (обе точки — 00:00 UTC), а не его
закрытию. Проверяются обе гипотезы, чтобы не угадывать.

Вход:  data/legacy_db/onchaindata.parquet (convert_legacy_csv) и архив.
Выход: печатная таблица; файлов не пишет.
Код возврата 1, если сверять не на чем или расхождение вышло за допуск.
"""

import sys

import pandas as pd

from .binance_archive import fetch_klines
from .common import DATA_DIR

LEGACY = DATA_DIR / "legacy_db" / "onchaindata.parquet"

PAIRS = {"BTC": "BTCUSDT", "ETH": "ETHUSDT", "SOL": "SOLUSDT", "ADA": "ADAUSDT"}
MONTHS = ["2025-06", "2025-12", "2026-03"]
TOLERANCE_PCT = 1.0


def coingecko_prices() -> pd.DataFrame:
    oc = pd.read_parquet(LEGACY)
    px = oc[(oc.source == "coingecko_history") & (oc.metric_name == "price_usd")].copy()
    px["day"] = px["timestamp"].dt.floor("D")
    return px.pivot_table(index="day", columns="symbol", values="value", aggfunc="last")


def main() -> int:
    cg = coingecko_prices()
    print(
        f"CoinGecko: {cg.shape[1]} монет, {len(cg)} дней, "
        f"{cg.index.min():%Y-%m-%d}..{cg.index.max():%Y-%m-%d}\n"
    )

    rows = []
    for base, symbol in PAIRS.items():
        if base not in cg.columns:
            continue
        frames = [fetch_klines(symbol, m, "1d", "spot") for m in MONTHS]
        arch = pd.concat([f for f in frames if not f.empty])
        if arch.empty:
            continue
        arch = arch.set_index(arch["open_time"].dt.floor("D"))

        joined = arch[["open", "close"]].join(cg[[base]].rename(columns={base: "cg"}), how="inner")
        joined = joined.dropna()
        if joined.empty:
            continue

        d_open = ((joined["open"] - joined["cg"]).abs() / joined["cg"] * 100).median()
        d_close = ((joined["close"] - joined["cg"]).abs() / joined["cg"] * 100).median()
        rows.append((base, len(joined), d_open, d_close))

    print(f"{'монета':<8}{'дней':>6}{'Δ к open, %':>14}{'Δ к close, %':>14}")
    for base, n, d_open, d_close in rows:
        print(f"{base:<8}{n:>6}{d_open:>14.3f}{d_close:>14.3f}")

    if not rows:
        print("\nПересечения нет — проверить не на чем.")
        return 1

    best_open = sum(r[2] for r in rows) / len(rows)
    best_close = sum(r[3] for r in rows) / len(rows)
    aligned = "open (00:00 UTC того же дня)" if best_open < best_close else "close"
    print(f"\nCoinGecko выравнивается с: {aligned}")

    worst = min(best_open, best_close)
    if worst > TOLERANCE_PCT:
        print(f"ПРОВАЛ: медианное расхождение {worst:.3f}% > {TOLERANCE_PCT}%")
        return 1

    print(
        f"OK: медианное расхождение {worst:.3f}% в пределах {TOLERANCE_PCT}% "
        f"(агрегация по биржам + USDT против USD)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
