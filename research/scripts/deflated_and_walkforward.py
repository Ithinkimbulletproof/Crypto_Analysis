"""Поправка на перебор и walk-forward с отбором фактора вне выборки.

Две вещи, без которых Sharpe 0.79 ничего не значит.

Первая — deflated Sharpe (Bailey & Lopez de Prado, 2014). Проверено 14
факторов, у каждого можно взять любой из двух знаков, то есть 28 попыток.
Максимальный Sharpe из 28 попыток по чистой случайности заметно больше нуля,
и DSR отвечает на вопрос, превышает ли найденное этот случайный максимум.

Вторая — walk-forward, где фактор выбирается ТОЛЬКО по прошлому. В отчёте
выше фактор выбран, глядя на всю выборку: это и есть перебор, о котором
предупреждает McLean & Pontiff. Здесь на каждой границе фолда лучший
(фактор, знак) определяется по данным до неё, а измеряется на данных после.
Между отбором и оценкой ставится purge в одну неделю, потому что недельная
форвардная доходность на последней дате обучения залезает в тестовый период.

Разбиение по времени, общее для всех монет сразу, как требует раздел 5.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import factors as fx
import evaluate_net_alpha as ev

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
OUT = DATA_DIR / "costs"

WEEKS_PER_YEAR = 52
PURGE_WEEKS = 1
N_FOLDS = 6
MIN_TRAIN_WEEKS = 78
EULER = 0.5772156649


def net_series(data: pd.DataFrame, signal: str, sign: int,
               capital: float = 100_000.0) -> pd.Series:
    """Недельная net-доходность long-short по одному фактору и знаку.

    sign=+1: лонг нижний квинтиль, шорт верхний. sign=-1: наоборот.
    """
    table = ev.assign_buckets(data, signal)
    top, bottom = ev.N_BUCKETS - 1, 0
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
    for rows, rates, direction in [(long_rows, long_to, 1.0),
                                   (short_rows, short_to, -1.0)]:
        for date, group in rows.groupby("date"):
            rate = rates.get(date, 1.0)
            per_coin = capital / max(len(group), 1)
            gross = direction * group["ret"].mean()
            funding = direction * group["funding_week"].mean()
            cost = ev.leg_costs(group, per_coin, rate).mean() + funding
            parts.append({"date": date, "value": gross - cost})

    frame = pd.DataFrame(parts)
    return frame.groupby("date")["value"].sum().sort_index()


def sharpe(series: pd.Series) -> float:
    clean = series.dropna()
    if len(clean) < 10 or clean.std(ddof=1) == 0:
        return float("nan")
    return clean.mean() / clean.std(ddof=1) * np.sqrt(WEEKS_PER_YEAR)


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
    var_sr = trials.var(ddof=1)

    expected_max = np.sqrt(var_sr) * (
        (1 - EULER) * stats.norm.ppf(1 - 1 / n_trials)
        + EULER * stats.norm.ppf(1 - 1 / (n_trials * np.e))
    )

    skew = stats.skew(clean)
    kurt = stats.kurtosis(clean, fisher=False)
    denom = np.sqrt(1 - skew * sr + (kurt - 1) / 4 * sr ** 2)
    dsr = stats.norm.cdf((sr - expected_max) * np.sqrt(n_obs - 1) / denom)

    return {
        "SR годовой": sr * np.sqrt(WEEKS_PER_YEAR),
        "попыток": n_trials,
        "SR* порог случайности": expected_max * np.sqrt(WEEKS_PER_YEAR),
        "асимметрия": skew,
        "эксцесс": kurt,
        "DSR": dsr,
    }


def main() -> int:
    print("считаю net-доходности по всем факторам и обоим знакам...", flush=True)
    base = ev.load(fx.FACTOR_COLUMNS[0])
    ranked = fx.cross_sectional_rank(base, fx.FACTOR_COLUMNS)

    candidates: dict[tuple[str, int], pd.Series] = {}
    for factor in fx.FACTOR_COLUMNS:
        usable = ranked.dropna(subset=[factor, "ret"])
        if usable.empty:
            continue
        for sign in (1, -1):
            series = net_series(usable, factor, sign)
            if len(series) >= 50:
                candidates[(factor, sign)] = series

    sharpes = {k: sharpe(v) for k, v in candidates.items()}
    ordered = sorted(sharpes.items(), key=lambda kv: -kv[1])
    print(f"\nвсего попыток: {len(candidates)}")
    print("\nтоп-6 по net Sharpe на ВСЕЙ выборке (это и есть перебор):")
    for (factor, sign), value in ordered[:6]:
        print(f"  {factor:<14} знак {sign:+d}   Sharpe {value:>6.2f}")

    best_key, best_sharpe = ordered[0]
    best = candidates[best_key]

    print(f"\n=== deflated Sharpe для {best_key[0]} (знак {best_key[1]:+d}) ===")
    result = deflated_sharpe(best, list(sharpes.values()))
    for name, value in result.items():
        formatted = f"{value:.4f}" if isinstance(value, float) else value
        print(f"  {name:<24} {formatted}")
    verdict = "выше случайного максимума" if result["DSR"] > 0.95 else \
              ("на грани" if result["DSR"] > 0.90 else "НЕ отличим от перебора")
    print(f"  вывод: {verdict}")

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

        in_sample = {k: sharpe(v.reindex(train_dates).dropna())
                     for k, v in candidates.items()}
        picked = max((k for k in in_sample if np.isfinite(in_sample[k])),
                     key=lambda k: in_sample[k])

        oos = candidates[picked].reindex(test_dates).dropna()
        if oos.empty:
            continue
        oos_parts.append(oos)
        rows.append({
            "фолд": fold + 1,
            "обучение до": f"{train_dates[-1]:%Y-%m}",
            "тест": f"{test_dates[0]:%Y-%m}..{test_dates[-1]:%Y-%m}",
            "выбран": f"{picked[0]} {picked[1]:+d}",
            "IS Sharpe": f"{in_sample[picked]:.2f}",
            "OOS нед": f"{oos.mean():.3%}",
            "OOS Sharpe": f"{sharpe(oos):.2f}",
        })

    print(pd.DataFrame(rows).to_string(index=False))

    combined = pd.concat(oos_parts).sort_index()
    oos_sharpe = sharpe(combined)
    tstat = combined.mean() / (combined.std(ddof=1) / np.sqrt(len(combined)))
    print(f"\nсклеенный OOS: недель {len(combined)}, "
          f"{combined.mean():.3%}/нед, Sharpe {oos_sharpe:.2f}, t {tstat:.2f}")

    fixed = candidates[best_key].reindex(combined.index).dropna()
    print(f"для сравнения, тот же период с ЗАРАНЕЕ известным лучшим фактором: "
          f"Sharpe {sharpe(fixed):.2f}")

    OUT.mkdir(parents=True, exist_ok=True)
    combined.to_frame("net").to_csv(OUT / "walkforward_oos.csv", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
