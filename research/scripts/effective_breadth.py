"""Эффективная ширина кросс-секции — главное число всего плана.

Фундаментальный закон активного управления даёт IR = IC * sqrt(BR), где BR —
число НЕЗАВИСИМЫХ ставок за период. В крипте монеты ходят почти строем, и
число тикеров на экране к числу независимых ставок отношения не имеет: из 250
монет после снятия рыночного фактора может остаться эквивалент восьми ставок,
а может и четырёх. Порог требуемого IC от этого меняется в разы, поэтому
ширина считается ДО того, как построен хоть один фактор.

Как считается:

  1. дневные логарифмические доходности log(close / close.shift(1)) по всем
     монетам вселенной;
  2. из каждой даты вычитается равновзвешенное среднее по вселенной — это
     самый грубый рыночный фактор, и остаток после него есть то, на чём
     кросс-секционная стратегия вообще зарабатывает;
  3. скользящим окном 180 дней считается матрица парных корреляций остатков
     среди монет, у которых в окне есть ВСЕ дни, и берётся средняя
     внедиагональная корреляция rho;
  4. B_eff = N / (1 + (N - 1) * rho), где N — медианное число монет в день.

Монеты с неполным окном выбрасываются намеренно: попарные корреляции по
разным подвыборкам дат дают матрицу, которая даже не обязана быть
положительно определённой, и среднее по ней перестаёт что-либо значить.
Пропуск бара оставляет в ряду два NaN (день пропуска и следующий за ним),
поэтому дырявая монета из окна выпадает сама.

Пороги объявлены ЗАРАНЕЕ, до счёта, и печатаются вместе с результатом:

    B_eff >= 8   кросс-секционная программа имеет смысл, нужен IC около 0.060;
    B_eff 4..8   на грани, запускается ровно одна гипотеза;
    B_eff < 4    нужен IC выше 0.09, а такого на дневной кросс-секции крипты
                 не бывает — кросс-секцию закрыть, не начиная.

Контрольная сверка встроена в сам скрипт: при rho = 0.12 и N = 250 формула
обязана дать B_eff около 8. Если измеренное значение вылетает из правдоподобного
диапазона (скажем, 50 или 1.2) — это ошибка в коде, а не открытие, и скрипт
говорит об этом прямо.

Вход:  data/panel/daily_ohlcv_usdt.parquet (build_daily_panel).
Выход: печатная таблица; файлов не пишет.
Код возврата 1, если контрольная сверка не сошлась, окон не набралось,
результат неправдоподобен или вердикт — «кросс-секцию закрыть».
"""

import argparse
import sys

import numpy as np
import pandas as pd

from .build_universe import MIN_HISTORY_DAYS, add_rolling_features, load_panel

WINDOW_DAYS = 180
WINDOW_STEP_DAYS = 30

# Меньше этого числа полных монет в окне — не кросс-секция, а пара тикеров.
MIN_COINS_IN_WINDOW = 5

# Пороги решения. Объявлены до счёта; менять их по результату нельзя.
B_EFF_PROGRAM = 8.0
B_EFF_BORDERLINE = 4.0
IC_AT_PROGRAM = 0.060
IC_BELOW_BORDERLINE = 0.09

# Контрольная точка: rho = 0.12, N = 250 -> 250 / (1 + 249 * 0.12) = 8.10.
CONTROL_RHO = 0.12
CONTROL_N = 250.0
CONTROL_B_EFF = 8.1
CONTROL_TOLERANCE = 0.3

# Правдоподобный диапазон измеренной ширины. Выход за него означает ошибку
# счёта: B_eff = 50 сказал бы, что монеты почти независимы (rho ~ 0.016), а
# B_eff = 1.2 — что вся вселенная это одна монета даже после снятия рынка.
PLAUSIBLE_B_EFF = (2.0, 20.0)

# Знаменатель формулы обращается в ноль при rho = -1/(N-1). В плавающей
# арифметике точное сокращение оставляет 2e-16, и B_eff = 4.5e17 выглядит как
# «поле независимых ставок». Ниже этого порога оценка объявляется вырожденной.
DENOMINATOR_FLOOR = 1e-9

REPORT_COLUMNS = ["окно с", "окно по", "монет/день", "полных", "rho", "B_eff"]


def daily_log_returns(panel: pd.DataFrame) -> pd.DataFrame:
    """Логарифмические доходности, дата x символ.

    Логарифмические, а не простые: корреляция считается по доходностям, а у
    простых распределение перекошено настолько, что пара пампов тянет
    коэффициент на себя.
    """
    close = panel.pivot_table(index="date", columns="symbol", values="close")
    return np.log(close / close.shift(1))


def universe_mask(panel: pd.DataFrame, min_volume: float, returns: pd.DataFrame) -> pd.DataFrame:
    """Булева таблица «монета входит во вселенную в этот день».

    Правила те же, что в build_universe: история не короче MIN_HISTORY_DAYS и
    средний дневной оборот не ниже порога. Окно оборота заканчивается днём t
    включительно, заглядывания вперёд нет.
    """
    eligible = panel[(panel["history_days"] >= MIN_HISTORY_DAYS) & (panel["adv"] >= min_volume)]
    if eligible.empty:
        return pd.DataFrame(False, index=returns.index, columns=returns.columns)

    counts = eligible.pivot_table(index="date", columns="symbol", values="close", aggfunc="size")
    return counts.reindex(index=returns.index, columns=returns.columns).fillna(0) > 0


def residual_returns(returns: pd.DataFrame) -> pd.DataFrame:
    """Остаток после рыночного фактора: доходность минус среднее по дате.

    Равновзвешенное среднее, а не взвешенное по капитализации: веса по
    капитализации потребовали бы внешнего источника, а на кросс-секции из
    сотен альткоинов равные веса ближе к тому, что стратегия реально держит.
    """
    return returns.sub(returns.mean(axis=1), axis=0)


def mean_offdiagonal_correlation(window: pd.DataFrame) -> tuple[float, int]:
    """Средняя внедиагональная корреляция и число монет, по которым она взята."""
    complete = window.dropna(axis=1, how="any")
    n_complete = int(complete.shape[1])
    if n_complete < MIN_COINS_IN_WINDOW:
        return float("nan"), n_complete

    corr = complete.corr().to_numpy(dtype=float)
    offdiagonal = corr[~np.eye(len(corr), dtype=bool)]
    offdiagonal = offdiagonal[np.isfinite(offdiagonal)]
    if offdiagonal.size == 0:
        return float("nan"), n_complete
    return float(offdiagonal.mean()), n_complete


def effective_breadth(n_coins: float, rho: float) -> float:
    """B_eff = N / (1 + (N - 1) * rho).

    При rho = 0 ширина равна числу монет, при rho = 1 схлопывается в одну
    ставку. Отрицательная rho около -1/(N-1) и ниже делает знаменатель
    неположительным — это не «бесконечная ширина», а вырожденная оценка
    корреляции, и честный ответ здесь nan.
    """
    if not np.isfinite(n_coins) or not np.isfinite(rho) or n_coins < 1:
        return float("nan")
    denominator = 1.0 + (n_coins - 1.0) * rho
    if denominator <= DENOMINATOR_FLOOR:
        return float("nan")
    return float(n_coins / denominator)


def rolling_breadth(
    residuals: pd.DataFrame,
    coins_per_day: pd.Series,
    window: int = WINDOW_DAYS,
    step: int = WINDOW_STEP_DAYS,
) -> pd.DataFrame:
    """Ширина по скользящим окнам. Шаг больше единицы — окна и так перекрыты."""
    dates = residuals.index
    rows = []
    for start in range(0, len(dates) - window + 1, step):
        chunk = residuals.iloc[start : start + window]
        rho, n_complete = mean_offdiagonal_correlation(chunk)
        n_coins = float(coins_per_day.iloc[start : start + window].median())
        rows.append(
            {
                "окно с": dates[start],
                "окно по": dates[start + window - 1],
                "монет/день": n_coins,
                "полных": n_complete,
                "rho": rho,
                "B_eff": effective_breadth(n_coins, rho),
            }
        )
    return pd.DataFrame(rows, columns=REPORT_COLUMNS)


def verdict(b_eff: float) -> str:
    """Вердикт по объявленным заранее порогам."""
    if not np.isfinite(b_eff):
        return "не определён"
    if b_eff >= B_EFF_PROGRAM:
        return f"кросс-секционная программа имеет смысл, нужен IC около {IC_AT_PROGRAM:.3f}"
    if b_eff >= B_EFF_BORDERLINE:
        return "на грани: запускается ровно одна гипотеза"
    return (
        f"нужен IC выше {IC_BELOW_BORDERLINE:.2f} — на дневной кросс-секции крипты "
        f"такого не бывает; кросс-секцию закрыть, не начиная"
    )


def control_check_passed() -> bool:
    """Сверка формулы на объявленной контрольной точке."""
    got = effective_breadth(CONTROL_N, CONTROL_RHO)
    ok = abs(got - CONTROL_B_EFF) <= CONTROL_TOLERANCE
    print(
        f"контроль формулы: rho={CONTROL_RHO}, N={CONTROL_N:.0f} -> B_eff={got:.2f} "
        f"(ожидалось {CONTROL_B_EFF:.1f} +- {CONTROL_TOLERANCE}) "
        f"{'OK' if ok else 'ПРОВАЛ'}"
    )
    return ok


def implausible(b_eff: float) -> bool:
    """True, если измеренная ширина вышла за диапазон правдоподобия."""
    low, high = PLAUSIBLE_B_EFF
    return not np.isfinite(b_eff) or not (low <= b_eff <= high)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--min-volume", type=float, default=1e6, help="порог среднего дневного оборота в USDT"
    )
    parser.add_argument("--window", type=int, default=WINDOW_DAYS, help="длина окна в днях")
    parser.add_argument(
        "--step", type=int, default=WINDOW_STEP_DAYS, help="шаг между окнами в днях"
    )
    args = parser.parse_args()

    print("=== пороги, объявленные ДО счёта ===")
    print(
        f"  B_eff >= {B_EFF_PROGRAM:.0f}      программа имеет смысл, нужен IC ~{IC_AT_PROGRAM:.3f}"
    )
    print(f"  B_eff {B_EFF_BORDERLINE:.0f}..{B_EFF_PROGRAM:.0f}     на грани, ровно одна гипотеза")
    print(
        f"  B_eff < {B_EFF_BORDERLINE:.0f}       нужен IC > {IC_BELOW_BORDERLINE:.2f} — "
        f"кросс-секцию закрыть, не начиная\n"
    )

    if not control_check_passed():
        print("СТОП: формула ширины разошлась с контрольной точкой")
        return 1

    panel = add_rolling_features(load_panel())
    print(
        f"панель: {len(panel):,} строк, {panel.symbol.nunique()} символов, "
        f"{panel.date.min():%Y-%m-%d} .. {panel.date.max():%Y-%m-%d}"
    )

    returns = daily_log_returns(panel)
    mask = universe_mask(panel, args.min_volume, returns)
    returns = returns.where(mask)

    coins_per_day = returns.notna().sum(axis=1)
    print(
        f"вселенная при пороге {args.min_volume:,.0f} USDT: монет в день медиана "
        f"{coins_per_day.median():.0f}, минимум {coins_per_day.min()}, "
        f"максимум {coins_per_day.max()}\n"
    )

    residuals = residual_returns(returns)
    report = rolling_breadth(residuals, coins_per_day, args.window, args.step)
    if report.empty:
        print(f"СТОП: окон длиной {args.window} дней в выборке не набралось")
        return 1

    printable = report.assign(
        **{
            "окно с": report["окно с"].dt.strftime("%Y-%m-%d"),
            "окно по": report["окно по"].dt.strftime("%Y-%m-%d"),
            "монет/день": report["монет/день"].map("{:.0f}".format),
            "rho": report["rho"].map("{:.4f}".format),
            "B_eff": report["B_eff"].map("{:.2f}".format),
        }
    )
    print(f"=== ширина по окнам {args.window} дней, шаг {args.step} ===")
    print(printable.to_string(index=False))

    usable = int(report["rho"].notna().sum())
    print(f"\nокон всего {len(report)}, с определённой rho {usable}")
    if not usable:
        print(
            f"СТОП: ни в одном окне не набралось {MIN_COINS_IN_WINDOW} монет с полной "
            f"историей — корреляцию считать не на чем"
        )
        return 1

    median_rho = float(report["rho"].median())
    median_n = float(report["монет/день"].median())
    median_b_eff = float(report["B_eff"].median())

    print(
        f"\nмедиана по окнам: rho = {median_rho:.4f}, N = {median_n:.0f}, "
        f"B_eff = {median_b_eff:.2f}"
    )
    print(f"вердикт: {verdict(median_b_eff)}")

    if implausible(median_b_eff):
        low, high = PLAUSIBLE_B_EFF
        print(
            f"\nПРЕДУПРЕЖДЕНИЕ: B_eff = {median_b_eff:.2f} вне правдоподобного "
            f"диапазона {low:.0f}..{high:.0f}. Это ошибка в коде, а не открытие: "
            f"проверить снятие рыночного фактора и отбор полных монет в окне."
        )
        return 1

    if median_b_eff < B_EFF_BORDERLINE:
        print("\nСТОП: ширины не хватает, кросс-секционную программу не начинаем")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
