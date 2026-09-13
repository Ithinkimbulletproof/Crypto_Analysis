"""Этап 1: портфельные сортировки. Ни одной обученной модели.

На каждую дату ребаланса монеты вселенной делятся по фактору на квинтили,
верхний покупается, нижний продаётся, держится неделю. Ищется наличие
спреда, а не сложная модель: статьи, на которые опирается протокол (список в
README), получают свои результаты именно так.

Доходности здесь ВАЛОВЫЕ, до издержек. Издержки — следующий этап, и решение
о переходе к нему принимается по этой таблице.

Ребаланс недельный, удержание семь дней, поэтому наблюдения не перекрываются
и обычная t-статистика применима без поправки на автокорреляцию.

Экстремальные доходности winsorised по 1/99 перцентилю ВНУТРИ даты: три
настоящих пампа (WIN, WRX, CFX) дают до +622% за неделю, и в квинтиле из
полусотни монет один такой сдвигает недельную доходность на 11 процентных
пунктов. Сырой вариант считается рядом — если выводы расходятся, значит
результат держится на единицах наблюдений.

Вход:  data/universe/universe_survivorship_free.parquet (build_universe).
Выход: data/sorts/quintile_sorts.csv.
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
    tstat,
    winsorize_within_date,
)

UNIVERSE = DATA_DIR / "universe" / "universe_survivorship_free.parquet"
OUT_DIR = DATA_DIR / "sorts"

# Меньше этого числа недель — не сорт, а совпадение.
MIN_SPREAD_WEEKS = 20


def sort_one_factor(data: pd.DataFrame, factor: str, return_column: str) -> dict | None:
    usable = data[["date", "symbol", factor, return_column]].dropna()
    if usable.empty:
        return None

    bucketed = assign_buckets(usable, factor)
    if bucketed.empty:
        return None

    per_week = bucketed.groupby(["date", "bucket"])[return_column].mean().unstack()
    top, bottom = N_BUCKETS - 1, 0
    if top not in per_week.columns or bottom not in per_week.columns:
        return None

    spread = (per_week[top] - per_week[bottom]).dropna()
    if len(spread) < MIN_SPREAD_WEEKS:
        return None

    sharpe = annualized_sharpe(spread)
    return {
        "фактор": factor,
        "нижний Q": f"{per_week[bottom].mean():.3%}",
        "верхний Q": f"{per_week[top].mean():.3%}",
        "спред/нед": f"{spread.mean():.3%}",
        "t-стат": f"{tstat(spread):.2f}",
        "Sharpe": f"{sharpe:.2f}",
        "недель +": f"{(spread > 0).mean():.0%}",
        "недель": len(spread),
        "_sharpe": sharpe,
    }


def main() -> int:
    panel = add_rolling_features(load_panel())

    print("считаю факторы...")
    computed = fx.compute(panel)

    universe = pd.read_parquet(UNIVERSE)
    universe["date"] = pd.to_datetime(universe["date"], utc=True)
    data = universe.merge(computed, on=["symbol", "date"], how="left")
    print(f"наблюдений во вселенной: {len(data):,}, дат ребаланса: {data.date.nunique()}")

    print("\n=== сверка двух оценок спреда ===")
    both = data[["spread_cs", "spread_ar"]].dropna()
    print(f"наблюдений с обеими оценками: {len(both):,}")
    print(
        f"Corwin-Schultz: медиана {both.spread_cs.median():.4%}, "
        f"среднее {both.spread_cs.mean():.4%}"
    )
    print(
        f"Abdi-Ranaldo:   медиана {both.spread_ar.median():.4%}, "
        f"среднее {both.spread_ar.mean():.4%}"
    )
    print(f"корреляция Спирмена: {both.corr(method='spearman').iloc[0, 1]:.3f}")

    data["ret_w"] = winsorize_within_date(data, "fwd_ret_7d")
    ranked = fx.cross_sectional_rank(data)

    for label, column in [("winsorised 1/99", "ret_w"), ("сырые", "fwd_ret_7d")]:
        rows = [
            result
            for factor in fx.FACTOR_COLUMNS
            if (result := sort_one_factor(ranked, factor, column)) is not None
        ]
        if not rows:
            continue
        report = (
            pd.DataFrame(rows).sort_values("_sharpe", ascending=False).drop(columns=["_sharpe"])
        )
        print(f"\n=== квинтильные сорты, доходности {label}, ВАЛОВЫЕ ===")
        print(report.to_string(index=False))

        if column == "ret_w":
            OUT_DIR.mkdir(parents=True, exist_ok=True)
            report.to_csv(OUT_DIR / "quintile_sorts.csv", index=False, encoding="utf-8")

    return 0


if __name__ == "__main__":
    sys.exit(main())
