"""Шортабельность там, где сидит альфа.

Сорты показали, что сигнал не в покупке хороших монет, а в шорте верхнего
квинтиля по волатильности. Среднее по вселенной (70% наблюдений с перпом)
для вывода не годится: высоковолатильные монеты моложе и мельче, и перпа у
них может не быть именно тогда, когда он нужен.

Считается два числа: доля шортабельных в шорт-ноге и спред, пересчитанный
так, что в шорт попадают ТОЛЬКО реально шортабельные монеты. Если спред при
этом рушится, срабатывает стоп-кран раздела 7.
"""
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

N_BUCKETS = 5
WEEKS_PER_YEAR = 52
SIGNALS = ["upside_vol", "rvol_30", "spread_cs", "size_proxy", "rev_7", "mom_90"]


def load() -> pd.DataFrame:
    panel = add_rolling_features(load_panel())
    computed = fx.compute(panel)

    universe = pd.read_parquet(UNIVERSE)
    universe["date"] = pd.to_datetime(universe["date"], utc=True)
    data = universe.merge(computed, on=["symbol", "date"], how="left")

    perp = pd.read_parquet(PERP)
    live = set(zip(perp["symbol"], perp["month"]))
    month = data["date"].dt.strftime("%Y-%m")
    data["shortable"] = [(s, m) in live for s, m in zip(data["symbol"], month)]

    grouped = data.groupby("date", sort=False)["fwd_ret_7d"]
    data["ret"] = grouped.transform(lambda s: s.clip(s.quantile(0.01), s.quantile(0.99)))
    return fx.cross_sectional_rank(data)


def legs(data: pd.DataFrame, signal: str) -> pd.DataFrame:
    usable = data[["date", "symbol", signal, "ret", "shortable"]].dropna(subset=[signal, "ret"])

    def bucket(group):
        if group[signal].nunique() < N_BUCKETS:
            return pd.Series(np.nan, index=group.index)
        return pd.qcut(group[signal], N_BUCKETS, labels=False, duplicates="drop")

    usable = usable.assign(
        bucket=usable.groupby("date", sort=False, group_keys=False).apply(
            bucket, include_groups=False)
    ).dropna(subset=["bucket"])
    return usable


def stats(spread: pd.Series) -> tuple[float, float, float]:
    spread = spread.dropna()
    mean = spread.mean()
    std = spread.std(ddof=1)
    tstat = mean / (std / np.sqrt(len(spread))) if std > 0 else np.nan
    sharpe = mean / std * np.sqrt(WEEKS_PER_YEAR) if std > 0 else np.nan
    return mean, tstat, sharpe


def main() -> int:
    data = load()
    print(f"наблюдений: {len(data):,}\n")

    rows = []
    for signal in SIGNALS:
        table = legs(data, signal)
        top, bottom = N_BUCKETS - 1, 0

        # Сорты дали отрицательный спред у большинства факторов: обгоняет
        # НИЖНИЙ квинтиль. Значит шортится верхний, и шортабельность надо
        # мерить именно у него.
        per_week_long = table[table.bucket == bottom].groupby("date")["ret"].mean()
        short_side = table[table.bucket == top]
        per_week_short = short_side.groupby("date")["ret"].mean()

        naive = (per_week_long - per_week_short)

        shortable_only = short_side[short_side["shortable"]]
        covered = short_side["shortable"].mean()
        weeks_ok = shortable_only.groupby("date")["symbol"].size()
        per_week_short_real = shortable_only.groupby("date")["ret"].mean()
        realistic = (per_week_long - per_week_short_real).dropna()

        n_mean, n_t, n_sharpe = stats(naive)
        r_mean, r_t, r_sharpe = stats(realistic)

        rows.append({
            "сигнал": signal,
            "шортабельно": f"{covered:.0%}",
            "монет в шорте": f"{weeks_ok.median():.0f}",
            "спред наивный": f"{n_mean:.3%}",
            "Sharpe наивн": f"{n_sharpe:.2f}",
            "спред реальный": f"{r_mean:.3%}",
            "t реальный": f"{r_t:.2f}",
            "Sharpe реальн": f"{r_sharpe:.2f}",
        })

    report = pd.DataFrame(rows)
    print("лонг = нижний квинтиль, шорт = верхний квинтиль, ВАЛОВЫЕ доходности")
    print(report.to_string(index=False))

    print("\nшортабельность по квинтилям волатильности (upside_vol):")
    table = legs(data, "upside_vol")
    by_bucket = table.groupby("bucket")["shortable"].mean()
    for bucket, share in by_bucket.items():
        label = "нижний" if bucket == 0 else ("ВЕРХНИЙ" if bucket == 4 else f"Q{int(bucket)+1}")
        print(f"  {label:>8}: {share:.1%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
