"""Этап 1: портфельные сортировки. Ни одной обученной модели.

На каждую дату ребаланса монеты вселенной делятся по фактору на квинтили,
верхний покупается, нижний продаётся, держится неделю. Ищется наличие
спреда, а не сложная модель: статьи, на которые опирается бриф, получают
свои результаты именно так.

Доходности здесь ВАЛОВЫЕ, до издержек. Издержки — следующий этап, и решение
о переходе к нему принимается по этой таблице.

Ребаланс недельный, удержание семь дней, поэтому наблюдения не перекрываются
и обычная t-статистика применима без поправки на автокорреляцию.

Экстремальные доходности winsorised по 1/99 перцентилю ВНУТРИ даты: три
настоящих пампа (WIN, WRX, CFX) дают до +622% за неделю, и в квинтиле из
полусотни монет один такой сдвигает недельную доходность на 11 процентных
пунктов. Сырой вариант считается рядом — если выводы расходятся, значит
результат держится на единицах наблюдений.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import factors as fx
from build_universe import (
    add_rolling_features, drop_pre_break_history, load_panel,
    non_coin_symbols, redenomination_breaks,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
UNIVERSE = DATA_DIR / "universe" / "universe_survivorship_free.parquet"
OUT_DIR = DATA_DIR / "sorts"

N_BUCKETS = 5
WEEKS_PER_YEAR = 52


def winsorize_within_date(frame: pd.DataFrame, column: str,
                          lower: float = 0.01, upper: float = 0.99) -> pd.Series:
    grouped = frame.groupby("date", sort=False)[column]
    return grouped.transform(
        lambda s: s.clip(s.quantile(lower), s.quantile(upper))
    )


def sort_one_factor(data: pd.DataFrame, factor: str,
                    return_column: str) -> dict | None:
    usable = data[["date", "symbol", factor, return_column]].dropna()
    if usable.empty:
        return None

    def bucket(group: pd.DataFrame) -> pd.DataFrame:
        if group[factor].nunique() < N_BUCKETS:
            return group.assign(bucket=np.nan)
        return group.assign(
            bucket=pd.qcut(group[factor], N_BUCKETS, labels=False, duplicates="drop")
        )

    bucketed = usable.groupby("date", group_keys=False).apply(
        bucket, include_groups=False
    )
    bucketed = pd.concat([usable[["date"]].reset_index(drop=True),
                          bucketed.reset_index(drop=True)], axis=1)
    bucketed = bucketed.loc[:, ~bucketed.columns.duplicated()].dropna(subset=["bucket"])
    if bucketed.empty:
        return None

    per_week = (bucketed.groupby(["date", "bucket"])[return_column]
                .mean().unstack())
    top, bottom = N_BUCKETS - 1, 0
    if top not in per_week.columns or bottom not in per_week.columns:
        return None

    spread = (per_week[top] - per_week[bottom]).dropna()
    if len(spread) < 20:
        return None

    mean = spread.mean()
    std = spread.std(ddof=1)
    tstat = mean / (std / np.sqrt(len(spread))) if std > 0 else np.nan
    sharpe = (mean / std) * np.sqrt(WEEKS_PER_YEAR) if std > 0 else np.nan

    return {
        "фактор": factor,
        "нижний Q": f"{per_week[bottom].mean():.3%}",
        "верхний Q": f"{per_week[top].mean():.3%}",
        "спред/нед": f"{mean:.3%}",
        "t-стат": f"{tstat:.2f}",
        "Sharpe": f"{sharpe:.2f}",
        "недель +": f"{(spread > 0).mean():.0%}",
        "недель": len(spread),
        "_sharpe": sharpe,
        "_tstat": tstat,
    }


def main() -> int:
    panel = load_panel()
    panel = add_rolling_features(panel)

    print("считаю факторы...")
    computed = fx.compute(panel)

    universe = pd.read_parquet(UNIVERSE)
    universe["date"] = pd.to_datetime(universe["date"], utc=True)
    data = universe.merge(computed, on=["symbol", "date"], how="left")
    print(f"наблюдений во вселенной: {len(data):,}, "
          f"дат ребаланса: {data.date.nunique()}")

    print("\n=== сверка двух оценок спреда ===")
    both = data[["spread_cs", "spread_ar"]].dropna()
    print(f"наблюдений с обеими оценками: {len(both):,}")
    print(f"Corwin-Schultz: медиана {both.spread_cs.median():.4%}, "
          f"среднее {both.spread_cs.mean():.4%}")
    print(f"Abdi-Ranaldo:   медиана {both.spread_ar.median():.4%}, "
          f"среднее {both.spread_ar.mean():.4%}")
    print(f"корреляция Спирмена: {both.corr(method='spearman').iloc[0, 1]:.3f}")

    data["ret_w"] = winsorize_within_date(data, "fwd_ret_7d")
    ranked = fx.cross_sectional_rank(data)

    for label, column in [("winsorised 1/99", "ret_w"), ("сырые", "fwd_ret_7d")]:
        rows = []
        for factor in fx.FACTOR_COLUMNS:
            result = sort_one_factor(ranked, factor, column)
            if result:
                rows.append(result)
        if not rows:
            continue
        report = pd.DataFrame(rows).sort_values("_sharpe", ascending=False)
        print(f"\n=== квинтильные сорты, доходности {label}, ВАЛОВЫЕ ===")
        print(report.drop(columns=["_sharpe", "_tstat"]).to_string(index=False))

        if column == "ret_w":
            OUT_DIR.mkdir(parents=True, exist_ok=True)
            report.drop(columns=["_sharpe", "_tstat"]).to_csv(
                OUT_DIR / "quintile_sorts.csv", index=False, encoding="utf-8")

    return 0


if __name__ == "__main__":
    sys.exit(main())
