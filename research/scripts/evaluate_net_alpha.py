"""Итог: есть ли альфа после издержек.

Издержки считаются пессимистично и ПО КАЖДОЙ МОНЕТЕ на каждую дату, а не
средним по портфелю:

  комиссия     — Bybit VIP 0, taker на обе стороны, на вход и на выход;
  спред        — половина спреда за сделку, по модели, откалиброванной на
                 настоящих котировках bookTicker (оценки из high/low
                 забракованы: Corwin-Schultz завышает спред BTC в сто раз);
  проскальзыв. — корень из доли дневного оборота, съедаемой позицией;
  делистинг    — удвоенный спред в неделю исчезновения пары.

Оборачиваемость берётся фактическая: сравнивается состав портфеля соседних
недель, а не предполагается равной единице.

Отдельно считается long-only, как требует раздел 6, и прогоняются стоп-краны
раздела 7: разделение выборки на бычью и медвежью фазы.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import factors as fx
from build_universe import add_rolling_features, load_panel

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
UNIVERSE = DATA_DIR / "universe" / "universe_survivorship_free.parquet"
PERP = DATA_DIR / "universe" / "perp_calendar.parquet"
SPREAD_MODEL = DATA_DIR / "costs" / "spread_model.json"
FUNDING = DATA_DIR / "costs" / "funding.parquet"

TAKER_FEE = 0.00055
N_BUCKETS = 5
WEEKS_PER_YEAR = 52
DELISTING_SPREAD_MULTIPLIER = 3.0
SLIPPAGE_K = 1.0


def spread_estimate(data: pd.DataFrame) -> pd.Series:
    """Спред по модели log(spread) ~ log(оборот) + log(размах)."""
    params = json.loads(SPREAD_MODEL.read_text())
    log_adv = np.log(data["adv_30"].clip(lower=1.0))
    log_range = np.log(data["range"].clip(lower=1e-5))
    predicted = (params["const"]
                 + params["log_adv"] * log_adv
                 + params["log_range"] * log_range)
    return np.exp(predicted).clip(lower=1e-5, upper=0.05)


def forward_funding(data: pd.DataFrame) -> pd.Series:
    """Суммарное фондирование за неделю удержания, с даты входа включительно.

    Перп начисляет фондирование каждые 8 часов, то есть 21 раз за неделю.
    Положительная ставка означает, что лонги платят шортам: для длинной ноги
    это издержка, для короткой доход. Знак применяется в run(), здесь только
    величина.
    """
    if not FUNDING.exists():
        return pd.Series(0.0, index=data.index)

    funding = pd.read_parquet(FUNDING)
    funding["date"] = pd.to_datetime(funding["date"], utc=True)
    funding = funding.sort_values(["symbol", "date"])
    funding["week"] = (
        funding.groupby("symbol")["funding_daily"]
        .transform(lambda s: s[::-1].rolling(7, min_periods=1).sum()[::-1])
    )
    merged = data[["symbol", "date"]].merge(
        funding[["symbol", "date", "week"]], on=["symbol", "date"], how="left")
    return merged["week"].fillna(0.0).values


def load(signal: str) -> pd.DataFrame:
    panel = add_rolling_features(load_panel())
    panel["range"] = (panel["high"] - panel["low"]) / panel["close"]
    computed = fx.compute(panel)

    universe = pd.read_parquet(UNIVERSE)
    universe["date"] = pd.to_datetime(universe["date"], utc=True)
    data = universe.merge(computed, on=["symbol", "date"], how="left")
    data = data.merge(panel[["symbol", "date", "range"]], on=["symbol", "date"], how="left")

    perp = pd.read_parquet(PERP)
    live = set(zip(perp["symbol"], perp["month"]))
    month = data["date"].dt.strftime("%Y-%m")
    data["shortable"] = [(s, m) in live for s, m in zip(data["symbol"], month)]

    grouped = data.groupby("date", sort=False)["fwd_ret_7d"]
    data["ret"] = grouped.transform(lambda s: s.clip(s.quantile(0.01), s.quantile(0.99)))
    data["spread"] = spread_estimate(data)

    # Модель издержек считает участие в обороте и проскальзывание от СЫРЫХ
    # величин. Ранжирование затирает их значениями из диапазона -0.5..0.5, и
    # отрицательный ранг превращает проскальзывание в отрицательную издержку.
    # Держим отдельные копии, чтобы это было невозможно независимо от того,
    # какие колонки ранжируются выше по потоку.
    data["adv_raw"] = data["adv_30"]
    data["rvol_raw"] = data["rvol_30"]
    data["funding_week"] = forward_funding(data)

    ranked = fx.cross_sectional_rank(data, [signal])
    return ranked.dropna(subset=[signal, "ret"])


def assign_buckets(data: pd.DataFrame, signal: str) -> pd.DataFrame:
    def bucket(group):
        if group[signal].nunique() < N_BUCKETS:
            return pd.Series(np.nan, index=group.index)
        return pd.qcut(group[signal], N_BUCKETS, labels=False, duplicates="drop")

    return data.assign(
        bucket=data.groupby("date", sort=False, group_keys=False).apply(
            bucket, include_groups=False)
    ).dropna(subset=["bucket"])


def turnover(legs: dict[pd.Timestamp, set]) -> pd.Series:
    dates = sorted(legs)
    values = {}
    previous = set()
    for date in dates:
        current = legs[date]
        if not current:
            continue
        values[date] = 1.0 if not previous else len(current - previous) / len(current)
        previous = current
    return pd.Series(values)


def leg_costs(rows: pd.DataFrame, capital_per_coin: float,
              turnover_rate: float) -> pd.Series:
    """Издержки ноги за неделю, в долях капитала ноги."""
    fee = 2.0 * TAKER_FEE * turnover_rate
    half_spread = rows["spread"] / 2.0 * 2.0 * turnover_rate
    participation = (capital_per_coin / rows["adv_raw"].clip(lower=1.0)).clip(upper=0.5)
    slippage = SLIPPAGE_K * rows["rvol_raw"].fillna(0.05) * np.sqrt(participation) * 2.0 * turnover_rate
    delisting = np.where(rows.get("delisted", False),
                         rows["spread"] * DELISTING_SPREAD_MULTIPLIER, 0.0)
    return pd.Series(fee + half_spread + slippage + delisting, index=rows.index)


def run(data: pd.DataFrame, signal: str, capital: float,
        long_only: bool = False) -> pd.DataFrame:
    table = assign_buckets(data, signal)
    top, bottom = N_BUCKETS - 1, 0

    long_rows = table[table.bucket == bottom]
    short_rows = table[(table.bucket == top) & table["shortable"]]

    long_sets = {d: set(g["symbol"]) for d, g in long_rows.groupby("date")}
    short_sets = {d: set(g["symbol"]) for d, g in short_rows.groupby("date")}
    long_to = turnover(long_sets)
    short_to = turnover(short_sets)

    legs_to_run = [("long", long_rows, long_to, 1.0)]
    if not long_only:
        legs_to_run.append(("short", short_rows, short_to, -1.0))

    records = []
    for name, rows, rates, direction in legs_to_run:
        for date, group in rows.groupby("date"):
            n = len(group)
            rate = rates.get(date, 1.0)
            per_coin = capital / max(n, 1)
            gross = direction * group["ret"].mean()
            # Фондирование: положительная ставка = лонги платят шортам,
            # поэтому длинной ноге это издержка, короткой — доход.
            funding = direction * group["funding_week"].mean()
            trading = leg_costs(group, per_coin, rate).mean()
            records.append({
                "date": date, "leg": name, "gross": gross,
                "fee": 2.0 * TAKER_FEE * rate,
                "spread": (group["spread"] * rate).mean(),
                "funding": funding,
                "total_cost": trading + funding,
                "n": n, "turnover": rate,
            })

    legs = pd.DataFrame(records)
    weekly = legs.groupby("date").agg(
        gross=("gross", "sum"), fee=("fee", "sum"),
        spread=("spread", "sum"), funding=("funding", "sum"),
        cost=("total_cost", "sum"),
        turnover=("turnover", "mean"), n=("n", "sum"),
    )
    weekly["net"] = weekly["gross"] - weekly["cost"]
    return weekly


def describe(name: str, weekly: pd.DataFrame) -> dict:
    net = weekly["net"]
    gross = weekly["gross"]
    return {
        "вариант": name,
        "недель": len(weekly),
        "оборачив.": f"{weekly['turnover'].mean():.0%}",
        "gross/нед": f"{gross.mean():.3%}",
        "комиссии": f"{-weekly['fee'].mean():.3%}",
        "спред": f"{-weekly['spread'].mean():.3%}",
        "фондирование": f"{-weekly['funding'].mean():.3%}",
        "проскальз.+": f"{-(weekly['cost'] - weekly['fee'] - weekly['spread'] - weekly['funding']).mean():.3%}",
        "net/нед": f"{net.mean():.3%}",
        "net Sharpe": f"{net.mean() / net.std(ddof=1) * np.sqrt(WEEKS_PER_YEAR):.2f}",
        "net t": f"{net.mean() / (net.std(ddof=1) / np.sqrt(len(net))):.2f}",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--signal", default="upside_vol")
    parser.add_argument("--capital", type=float, default=100_000.0)
    args = parser.parse_args()

    data = load(args.signal)
    print(f"сигнал: {args.signal}, капитал: ${args.capital:,.0f}")
    print(f"модельный спред: медиана {data['spread'].median():.4%}, "
          f"90-й перцентиль {data['spread'].quantile(0.9):.4%}\n")

    ls = run(data, args.signal, args.capital, long_only=False)
    lo = run(data, args.signal, args.capital, long_only=True)

    report = pd.DataFrame([describe("long-short", ls), describe("long-only", lo)])
    print(report.to_string(index=False))

    print("\n=== стоп-кран: бычья против медвежьей фазы ===")
    btc = load_panel()
    btc = btc[btc.symbol == "BTCUSDT"].set_index("date")["close"]
    trend = (btc / btc.shift(90) - 1.0).reindex(ls.index, method="ffill")
    for label, mask in [("бычья", trend > 0), ("медвежья", trend <= 0)]:
        part = ls.loc[mask.fillna(False)]
        if len(part) < 20:
            continue
        net = part["net"]
        print(f"  {label:<9} недель {len(part):>3}  net/нед {net.mean():>8.3%}  "
              f"Sharpe {net.mean() / net.std(ddof=1) * np.sqrt(WEEKS_PER_YEAR):>6.2f}")

    ls.to_csv(DATA_DIR / "costs" / f"weekly_{args.signal}.csv", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
