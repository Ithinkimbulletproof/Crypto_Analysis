"""Почему разрыв survivorship-free против смещённой вселенной так мал.

Раздел 3 протокола (README) предупреждает: маленькая разница обычно означает
сломанное построение вселенной, а не отсутствие смещения. Проверяется
механизм, а не итоговое число.

Механизм смещения такой: обречённые монеты исчезают из выборки целиком,
вместе со всей своей плохой доходностью в месяцы ПЕРЕД смертью, а не только
с убытком в неделю делистинга. Если обречённые монеты не отставали заранее,
маленький разрыв — настоящий. Если отставали, а разрыв всё равно мал —
где-то ошибка.

Обрезка хвостов тоже проверяется отдельно: она может маскировать убытки
делистинга, потому что они как раз лежат в левом хвосте.

Вход:  обе вселенные из build_universe.
Выход: печатный разбор; файлов не пишет.
"""

import sys

import pandas as pd

from .common import DATA_DIR, WEEKS_PER_YEAR, WINSOR_LOWER, WINSOR_UPPER

UNIVERSE_DIR = DATA_DIR / "universe"
FREE = UNIVERSE_DIR / "universe_survivorship_free.parquet"
BIASED = UNIVERSE_DIR / "universe_biased_today.parquet"

HORIZONS_WEEKS = [4, 13, 26, 52]


def main() -> int:
    free = pd.read_parquet(FREE)
    biased = pd.read_parquet(BIASED)

    print("=== 1. Обрезка хвостов: маскирует ли она делистинги ===")
    for name, uni in [("survivorship-free", free), ("сегодняшний список", biased)]:
        ret = uni["fwd_ret_7d"].dropna()
        trimmed = ret.clip(ret.quantile(WINSOR_LOWER), ret.quantile(WINSOR_UPPER))
        print(
            f"{name:<20} среднее сырое {ret.mean():>9.3%}   "
            f"обрезанное {trimmed.mean():>9.3%}   наблюдений {len(ret):,}"
        )

    raw_gap = free["fwd_ret_7d"].mean() - biased["fwd_ret_7d"].mean()
    print(
        f"\nразрыв на сыром среднем: {raw_gap:.4%} в неделю, "
        f"{((1 + raw_gap) ** WEEKS_PER_YEAR - 1):.2%} в год"
    )

    print("\n=== 2. Доля наблюдений, приходящихся на делистинг ===")
    n_del = int(free["delisted"].sum())
    print(f"делистингов {n_del} из {len(free):,} наблюдений = {n_del / len(free):.3%}")
    del_ret = free.loc[free["delisted"], "fwd_ret_7d"].mean()
    surv_ret = free.loc[~free["delisted"], "fwd_ret_7d"].mean()
    print(f"средняя доходность: на делистинге {del_ret:.2%}, в остальных случаях {surv_ret:.3%}")
    print(f"вклад делистингов в среднее: {n_del / len(free) * (del_ret - surv_ret):.4%} в неделю")

    print("\n=== 3. Отставали ли обречённые монеты ЗАРАНЕЕ ===")
    doomed = set(free.loc[free["delisted"], "symbol"].unique())
    print(f"монет, доживших до делистинга внутри вселенной: {len(doomed)}")

    death_date = free[free["delisted"]].groupby("symbol")["date"].min()

    for weeks in HORIZONS_WEEKS:
        parts = []
        for symbol, died in death_date.items():
            window_start = died - pd.Timedelta(weeks=weeks)
            rows = free[
                (free["symbol"] == symbol) & (free["date"] >= window_start) & (free["date"] < died)
            ]
            parts.append(rows)
        pre = pd.concat(parts) if parts else pd.DataFrame(columns=free.columns)

        others = free[~free["symbol"].isin(doomed)]
        overlap = others[others["date"].isin(pre["date"].unique())]

        if pre.empty:
            continue
        print(
            f"  за {weeks:>2} нед. до делистинга: обречённые "
            f"{pre['fwd_ret_7d'].mean():>8.3%}  "
            f"выжившие в те же недели {overlap['fwd_ret_7d'].mean():>8.3%}  "
            f"разница {pre['fwd_ret_7d'].mean() - overlap['fwd_ret_7d'].mean():>8.3%}  "
            f"(n={len(pre):,})"
        )

    print("\n=== 4. Сколько монет вычёркивает смещённая вселенная ===")
    free_syms = set(free["symbol"].unique())
    biased_syms = set(biased["symbol"].unique())
    dropped = free_syms - biased_syms
    print(f"во free {len(free_syms)} монет, в biased {len(biased_syms)}, вычеркнуто {len(dropped)}")
    dropped_rows = free[free["symbol"].isin(dropped)]
    print(
        f"вычеркнутые наблюдения: {len(dropped_rows):,} "
        f"({len(dropped_rows) / len(free):.1%} выборки), "
        f"их средняя доходность {dropped_rows['fwd_ret_7d'].mean():.3%} "
        f"против {free[~free['symbol'].isin(dropped)]['fwd_ret_7d'].mean():.3%} "
        f"у остальных"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
