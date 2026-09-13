"""Поправка на перебор и walk-forward с отбором фактора вне выборки.

Две вещи, без которых Sharpe 0.79 ничего не значит.

Первая — deflated Sharpe (Bailey & Lopez de Prado, 2014). Перебирается каждый
фактор из factors.INDEPENDENT_FACTORS в обоих знаках; фактическое число
попыток печатается при запуске, зашивать его в описание смысла нет. Максимум
Sharpe из N попыток по чистой случайности заметно больше нуля, и DSR отвечает
на вопрос, превышает ли найденное этот случайный максимум.

Перебор идёт по INDEPENDENT_FACTORS, а не по всему списку: rev_7 и size_proxy
после ранжирования тождественны mom_7 и adv_30, и точные дубликаты искажают и
счётчик попыток, и разброс пробных Sharpe, по которому считается планка.

Вторая — walk-forward, где фактор выбирается ТОЛЬКО по прошлому. В отчёте
выше фактор выбран, глядя на всю выборку: это и есть перебор, о котором
предупреждают McLean & Pontiff (2016). Здесь на каждой границе фолда лучший
(фактор, знак) определяется по данным до неё, а измеряется на данных после.
Между отбором и оценкой ставится purge в одну неделю, потому что недельная
форвардная доходность на последней дате обучения залезает в тестовый период.

Разбиение по времени, общее для всех монет сразу, как требует раздел 5
протокола (README).

DSR здесь посчитан своей реализацией, а не импортирован из
crypto_project/crypto_analysis/ml_models/deflated_sharpe.py: research/
намеренно не зависит от Django-части репозитория, чтобы пайплайн запускался
от одних только файлов. Формула та же, защиты от вырожденных случаев
перенесены сюда же; при правке формулы править оба места.

Вход:  то же, что у evaluate_net_alpha (вселенная, перп-календарь, модель
       спреда, фондирование).
Выход: data/costs/walkforward_oos.csv.
Код возврата 1, если сработал стоп-кран раздела 7 — net Sharpe на склеенном
OOS не превысил MIN_OOS_SHARPE. Это не сбой запуска, а вердикт исследования.
"""

import sys

import numpy as np
import pandas as pd
from scipy import stats

from . import evaluate_net_alpha as ev
from . import factors as fx
from .common import (
    DATA_DIR,
    N_BUCKETS,
    WEEKS_PER_YEAR,
    annualized_sharpe,
    assign_buckets,
    tstat,
)

OUT = DATA_DIR / "costs"

PURGE_WEEKS = 1
N_FOLDS = 6
MIN_TRAIN_WEEKS = 78

# Попытка учитывается, только если ряд достаточно длинный, чтобы Sharpe по
# нему что-то означал.
MIN_TRIAL_WEEKS = 50

# Планки DSR: 0.95 — общепринятое требование к вероятности, что найденное не
# артефакт перебора; между 0.90 и 0.95 результат считается пограничным.
DSR_REQUIRED = 0.95
DSR_BORDERLINE = 0.90

# Стоп-кран раздела 7: net Sharpe на склеенном out-of-sample.
MIN_OOS_SHARPE = 0.3

# Сколько строк показывать в таблице перебора.
TOP_TRIALS_SHOWN = 6


def net_series(data: pd.DataFrame, signal: str, sign: int, capital: float = 100_000.0) -> pd.Series:
    """Недельная net-доходность long-short по одному фактору и знаку.

    sign=+1: лонг нижний квинтиль, шорт верхний. sign=-1: наоборот.
    """
    table = assign_buckets(data, signal)
    top, bottom = N_BUCKETS - 1, 0
    long_bucket, short_bucket = (bottom, top) if sign > 0 else (top, bottom)

    long_rows = table[table.bucket == long_bucket]
    short_rows = table[(table.bucket == short_bucket) & table["shortable"]]
    if long_rows.empty or short_rows.empty:
        return pd.Series(dtype=float)

    long_sets = {d: set(g["symbol"]) for d, g in long_rows.groupby("date")}
    short_sets = {d: set(g["symbol"]) for d, g in short_rows.groupby("date")}
    long_to = ev.turnover(long_sets)
    short_to = ev.turnover(short_sets)

    parts = []
    for rows, rates, direction in [(long_rows, long_to, 1.0), (short_rows, short_to, -1.0)]:
        for date, group in rows.groupby("date"):
            rate = rates.get(date, 1.0)
            per_coin = capital / max(len(group), 1)
            gross = direction * group["ret"].mean()
            funding = direction * group["funding_week"].mean()
            cost = ev.leg_costs(group, per_coin, rate).mean() + funding
            parts.append({"date": date, "value": gross - cost})

    frame = pd.DataFrame(parts)
    return frame.groupby("date")["value"].sum().sort_index()


def deflated_sharpe(series: pd.Series, all_sharpes: list[float]) -> dict:
    """DSR по Bailey & Lopez de Prado (2014).

    SR* — ожидаемый максимум Sharpe при нулевой альфе по N попыткам; чем
    больше перебор и чем сильнее разброс Sharpe между попытками, тем выше
    планка, которую надо перебить.
    """
    clean = series.dropna()
    n_obs = len(clean)
    sr = clean.mean() / clean.std(ddof=1)

    trials = np.array([s for s in all_sharpes if np.isfinite(s)]) / np.sqrt(WEEKS_PER_YEAR)
    n_trials = len(trials)
    var_sr = float(trials.var(ddof=1)) if n_trials > 1 else 0.0

    # При одной попытке norm.ppf(1 - 1/1) = -inf, при нулевом разбросе планка
    # вырождается в ноль. И то и другое — законный вход, но формулу ломает.
    if n_trials < 2 or var_sr <= 0:
        expected_max = 0.0
    else:
        # Постоянная Эйлера-Маскерони берётся из numpy, а не переписывается
        # руками: обрезанная константа даёт расхождение в младших знаках.
        gamma = np.euler_gamma
        expected_max = np.sqrt(var_sr) * (
            (1 - gamma) * stats.norm.ppf(1 - 1 / n_trials)
            + gamma * stats.norm.ppf(1 - 1 / (n_trials * np.e))
        )

    skew = stats.skew(clean)
    kurt = stats.kurtosis(clean, fisher=False)
    # Подкоренное выражение уходит в минус при сильной асимметрии: np.sqrt
    # тогда молча вернёт nan, и DSR исчезнет без всякого объяснения.
    denom_sq = 1 - skew * sr + (kurt - 1) / 4 * sr**2
    if n_obs > 1 and denom_sq > 0:
        dsr = float(stats.norm.cdf((sr - expected_max) * np.sqrt(n_obs - 1) / np.sqrt(denom_sq)))
    else:
        dsr = float("nan")

    return {
        "SR годовой": sr * np.sqrt(WEEKS_PER_YEAR),
        "попыток": n_trials,
        "SR* порог случайности": expected_max * np.sqrt(WEEKS_PER_YEAR),
        "асимметрия": skew,
        "эксцесс": kurt,
        "DSR": dsr,
    }


def verdict(dsr: float) -> str:
    if not np.isfinite(dsr):
        return "не определён (вырожденная выборка)"
    if dsr > DSR_REQUIRED:
        return "выше случайного максимума"
    return "на грани" if dsr > DSR_BORDERLINE else "НЕ отличим от перебора"


def main() -> int:
    print("считаю net-доходности по всем факторам и обоим знакам...", flush=True)
    base, _ = ev.prepare()
    ranked = fx.cross_sectional_rank(base, list(fx.INDEPENDENT_FACTORS))

    candidates: dict[tuple[str, int], pd.Series] = {}
    for factor in fx.INDEPENDENT_FACTORS:
        usable = ranked.dropna(subset=[factor, "ret"])
        if usable.empty:
            continue
        for sign in (1, -1):
            series = net_series(usable, factor, sign)
            if len(series) >= MIN_TRIAL_WEEKS:
                candidates[(factor, sign)] = series

    if not candidates:
        print("ни одна попытка не дала достаточно длинного ряда")
        return 1

    sharpes = {k: annualized_sharpe(v) for k, v in candidates.items()}
    ordered = sorted(sharpes.items(), key=lambda kv: -kv[1])
    print(f"\nвсего попыток: {len(candidates)}")
    print(f"\nтоп-{TOP_TRIALS_SHOWN} по net Sharpe на ВСЕЙ выборке (это и есть перебор):")
    for (factor, sign), value in ordered[:TOP_TRIALS_SHOWN]:
        print(f"  {factor:<14} знак {sign:+d}   Sharpe {value:>6.2f}")

    best_key = ordered[0][0]
    best = candidates[best_key]

    print(f"\n=== deflated Sharpe для {best_key[0]} (знак {best_key[1]:+d}) ===")
    result = deflated_sharpe(best, list(sharpes.values()))
    for name, value in result.items():
        formatted = f"{value:.4f}" if isinstance(value, float) else value
        print(f"  {name:<24} {formatted}")
    print(f"  вывод: {verdict(result['DSR'])}")

    print("\n=== walk-forward с отбором фактора по прошлому ===")
    dates = sorted(set().union(*[set(s.index) for s in candidates.values()]))
    total = len(dates)
    block = (total - MIN_TRAIN_WEEKS) // N_FOLDS

    oos_parts, rows = [], []
    for fold in range(N_FOLDS):
        train_end = MIN_TRAIN_WEEKS + fold * block
        test_start = train_end + PURGE_WEEKS
        test_end = test_start + block if fold < N_FOLDS - 1 else total
        if test_start >= total:
            break

        train_dates = dates[:train_end]
        test_dates = dates[test_start:test_end]

        in_sample = {
            k: annualized_sharpe(v.reindex(train_dates).dropna()) for k, v in candidates.items()
        }
        finite = [k for k in in_sample if np.isfinite(in_sample[k])]
        if not finite:
            continue
        picked = max(finite, key=lambda k: in_sample[k])

        oos = candidates[picked].reindex(test_dates).dropna()
        if oos.empty:
            continue
        oos_parts.append(oos)
        rows.append(
            {
                "фолд": fold + 1,
                "обучение до": f"{train_dates[-1]:%Y-%m}",
                "тест": f"{test_dates[0]:%Y-%m}..{test_dates[-1]:%Y-%m}",
                "выбран": f"{picked[0]} {picked[1]:+d}",
                "IS Sharpe": f"{in_sample[picked]:.2f}",
                "OOS нед": f"{oos.mean():.3%}",
                "OOS Sharpe": f"{annualized_sharpe(oos):.2f}",
            }
        )

    if not oos_parts:
        print("ни один фолд не дал out-of-sample выборки")
        return 1

    print(pd.DataFrame(rows).to_string(index=False))

    combined = pd.concat(oos_parts).sort_index()
    oos_sharpe = annualized_sharpe(combined)
    print(
        f"\nсклеенный OOS: недель {len(combined)}, "
        f"{combined.mean():.3%}/нед, Sharpe {oos_sharpe:.2f}, t {tstat(combined):.2f}"
    )

    fixed = candidates[best_key].reindex(combined.index).dropna()
    print(
        f"для сравнения, тот же период с ЗАРАНЕЕ известным лучшим фактором: "
        f"Sharpe {annualized_sharpe(fixed):.2f}"
    )

    OUT.mkdir(parents=True, exist_ok=True)
    combined.to_frame("net").to_csv(OUT / "walkforward_oos.csv", encoding="utf-8")

    # Стоп-кран раздела 7. Именно он закрыл исследование, поэтому он обязан
    # отражаться в коде возврата, а не только в тексте вывода.
    if not np.isfinite(oos_sharpe) or oos_sharpe <= MIN_OOS_SHARPE:
        print(
            f"\nСТОП-КРАН РАЗДЕЛА 7 СРАБОТАЛ: net Sharpe на walk-forward OOS "
            f"{oos_sharpe:.2f} <= {MIN_OOS_SHARPE}. Реализуемой альфы нет, "
            f"переход к обучаемым моделям не оправдан."
        )
        return 1

    print(f"\nстоп-кран раздела 7 не сработал: OOS Sharpe {oos_sharpe:.2f} > {MIN_OOS_SHARPE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
