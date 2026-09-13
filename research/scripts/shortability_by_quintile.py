"""Шортабельность там, где сидит альфа.

Сорты показали, что сигнал не в покупке хороших монет, а в шорте верхнего
квинтиля по волатильности. Среднее по вселенной (70% наблюдений с перпом)
для вывода не годится: высоковолатильные монеты моложе и мельче, и перпа у
них может не быть именно тогда, когда он нужен.

Считается два числа: доля шортабельных в шорт-ноге и спред, пересчитанный
так, что в шорт попадают ТОЛЬКО реально шортабельные монеты.

Стоп-кран раздела 7 (README) проверяется по PRIMARY_SIGNAL — сигналу, в
котором сидит альфа, — и срабатывает, если шортабельна не больше половины
шорт-ноги или если ограничение реально доступными монетами роняет Sharpe
ниже MIN_REALISTIC_SHARPE.

Вход:  data/universe/universe_survivorship_free.parquet (build_universe),
       data/universe/perp_calendar.parquet (check_shortability).
Выход: печатная таблица; файлов не пишет.
Код возврата 1, если стоп-кран сработал.
"""

import sys

import pandas as pd

from . import factors as fx
from .build_universe import add_rolling_features, load_panel
from .common import (
    DATA_DIR,
    N_BUCKETS,
    annualized_sharpe,
    assign_buckets,
    attach_shortable,
    tstat,
    winsorize_within_date,
)

UNIVERSE = DATA_DIR / "universe" / "universe_survivorship_free.parquet"
PERP = DATA_DIR / "universe" / "perp_calendar.parquet"

SIGNALS = ["upside_vol", "rvol_30", "spread_cs", "size_proxy", "rev_7", "mom_90"]

# Сигнал, по которому выносится решение: именно в нём альфа по итогам сортов.
PRIMARY_SIGNAL = "upside_vol"

# Порог раздела 7: шорты нереализуемы, если доступна не больше половины
# шорт-ноги.
SHORTABLE_MIN_SHARE = 0.5

# Порог раздела 7 по Sharpe. Раздел применяет 0.3 к NET Sharpe; здесь
# доходности ВАЛОВЫЕ, поэтому та же планка — заведомо более мягкая проверка:
# она ловит только случай, когда ограничение шорт-ноги обрушивает результат
# ещё до всяких издержек.
MIN_REALISTIC_SHARPE = 0.3


def load() -> pd.DataFrame:
    panel = add_rolling_features(load_panel())
    computed = fx.compute(panel)

    universe = pd.read_parquet(UNIVERSE)
    universe["date"] = pd.to_datetime(universe["date"], utc=True)
    data = universe.merge(computed, on=["symbol", "date"], how="left")

    data["shortable"] = attach_shortable(data, PERP)
    data["ret"] = winsorize_within_date(data, "fwd_ret_7d")
    return fx.cross_sectional_rank(data)


def legs(data: pd.DataFrame, signal: str) -> pd.DataFrame:
    usable = data[["date", "symbol", signal, "ret", "shortable"]].dropna(subset=[signal, "ret"])
    return assign_buckets(usable, signal)


def main() -> int:
    data = load()
    print(f"наблюдений: {len(data):,}\n")

    rows = []
    gate: dict[str, float] = {}
    for signal in SIGNALS:
        table = legs(data, signal)
        top, bottom = N_BUCKETS - 1, 0

        # Сорты дали отрицательный спред у большинства факторов: обгоняет
        # НИЖНИЙ квинтиль. Значит шортится верхний, и шортабельность надо
        # мерить именно у него.
        per_week_long = table[table.bucket == bottom].groupby("date")["ret"].mean()
        short_side = table[table.bucket == top]
        per_week_short = short_side.groupby("date")["ret"].mean()

        naive = per_week_long - per_week_short

        shortable_only = short_side[short_side["shortable"]]
        covered = short_side["shortable"].mean()
        weeks_ok = shortable_only.groupby("date")["symbol"].size()
        per_week_short_real = shortable_only.groupby("date")["ret"].mean()
        realistic = (per_week_long - per_week_short_real).dropna()

        realistic_sharpe = annualized_sharpe(realistic)
        if signal == PRIMARY_SIGNAL:
            gate = {"covered": covered, "sharpe": realistic_sharpe}

        rows.append(
            {
                "сигнал": signal,
                "шортабельно": f"{covered:.0%}",
                "монет в шорте": f"{weeks_ok.median():.0f}",
                "спред наивный": f"{naive.mean():.3%}",
                "Sharpe наивн": f"{annualized_sharpe(naive):.2f}",
                "спред реальный": f"{realistic.mean():.3%}",
                "t реальный": f"{tstat(realistic):.2f}",
                "Sharpe реальн": f"{realistic_sharpe:.2f}",
            }
        )

    report = pd.DataFrame(rows)
    print("лонг = нижний квинтиль, шорт = верхний квинтиль, ВАЛОВЫЕ доходности")
    print(report.to_string(index=False))

    print(f"\nшортабельность по квинтилям волатильности ({PRIMARY_SIGNAL}):")
    table = legs(data, PRIMARY_SIGNAL)
    by_bucket = table.groupby("bucket")["shortable"].mean()
    for bucket, share in by_bucket.items():
        label = (
            "нижний"
            if bucket == 0
            else ("ВЕРХНИЙ" if bucket == N_BUCKETS - 1 else f"Q{int(bucket) + 1}")
        )
        print(f"  {label:>8}: {share:.1%}")

    if not gate:
        print(
            f"\nСТОП: сигнала {PRIMARY_SIGNAL} нет среди посчитанных, решение выносить не по чему"
        )
        return 1

    breaches = []
    if gate["covered"] <= SHORTABLE_MIN_SHARE:
        breaches.append(
            f"в шорт-ноге {PRIMARY_SIGNAL} шортабельны {gate['covered']:.1%} "
            f"<= {SHORTABLE_MIN_SHARE:.0%}"
        )
    if not gate["sharpe"] > MIN_REALISTIC_SHARPE:
        breaches.append(
            f"Sharpe при ограничении реально доступными монетами {gate['sharpe']:.2f} "
            f"<= {MIN_REALISTIC_SHARPE}"
        )

    if breaches:
        print("\nСТОП-КРАН РАЗДЕЛА 7 СРАБОТАЛ:")
        for breach in breaches:
            print(f"  {breach}")
        return 1

    print(
        f"\nстоп-кран раздела 7 не сработал: шортабельны {gate['covered']:.1%} шорт-ноги "
        f"{PRIMARY_SIGNAL}, реальный Sharpe {gate['sharpe']:.2f}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
