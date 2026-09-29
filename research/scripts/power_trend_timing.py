"""Мощность попытки 35 (тайминг тренда на ликвидном споте) — до регистрации.

Ни одной реальной доходности: только числа салфетки, зафиксированные до
регистрации (σ по горизонтам, средняя попарная корреляция 0.64), и синтетика
с фиксированными сидами. Скрипт не шаг пайплайна; он лежит в репозитории,
чтобы таблицы раздела «Попытка 35: предрегистрация» (research/README.md)
воспроизводились одной командой:

    python -m research.scripts.power_trend_timing            # все таблицы
    python -m research.scripts.power_trend_timing --quick    # меньше прогонов

Что считается.

1. Структурная синтетика: 20 монет, дневные цены, однофакторная модель
   (ρ = 0.64), хвосты t(4), общая и собственная стохастическая волатильность;
   ровно 8 правил T2 на close понедельника, недельное удержание, веса рукава
   v = min(2.5% / σ̂, 1) / n, эталон 0.5, издержки на объём сделок. Сценарии:
   H0 — предсказуемости нет (мартингал, постоянный снос ±); H1 — персистентные
   режимы сноса с амплитудой a (доля дневной σ); H2 — только медведь в окне
   2021-11 .. 2022-11; H2c — цикл «бык + медведь»; H12 — H1 плюс медведь.
   Выборка R (до окна T2) — 8 монет, ρ = 0.75, 96 недель.
2. Приведённая форма, как таблица мощности A/B: недельный D ~ N(μ, 1).
3. Перечитка T2 при нулевом умении: что «10 из 15 по Sharpe» и «maxDD 15 из
   15» дают правила T2 на случайном блуждании.

Условие C2 против «одного цикла» выбрано этим скриптом из двух кандидатов:
t > 1 на неделях после дна цикла 2022-11-21 и leave-one-calendar-year-out
(без дат, выбранных задним числом). Выбран первый: медведь 2021-11 .. 2022-11
пересекает границу лет, и исключение одного года оставляет часть цикла в
выборке — ложный исход 1 при эффекте только в цикле у него выше (таблица 2).
Обе колонки печатаются.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from .funding_neutral_sorts import trial_threshold_sigma

TRIALS = 35
HAC_LAGS = 8
T_WEAK = 1.0

# Календарь P: 286 понедельников 2021-03-08 .. 2026-08-24.
P_DATES = pd.date_range("2021-03-08", periods=286, freq="7D")
P_YEARS = P_DATES.year.to_numpy()
POST_TROUGH = int(np.searchsorted(P_DATES, pd.Timestamp("2022-11-21")))  # 89
BEAR = (35, 88)  # 2021-11-08 .. 2022-11-14: максимум и минимум BTC цикла
BULL = (0, 34)
R_WEEKS = 96

TS_L = (20, 40, 60, 90, 120)
MA_L = (50, 100, 200)
SIGMA_REF_DAILY = 0.025
# Издержки на единицу объёма в одну сторону: 0.10% спот + полспреда (модель × 2)
# + проскальзывание, округлённо по салфетке.
COST = 0.0013


# ════════════════════════════════════════════════════════════════
# Статистика: векторные версии common.tstat и experiment_common.hac_tstat
# ════════════════════════════════════════════════════════════════


def t_plain(x: np.ndarray) -> np.ndarray:
    n = x.shape[-1]
    return x.mean(-1) / (x.std(-1, ddof=1) / np.sqrt(n))


def t_hac(x: np.ndarray, lags: int = HAC_LAGS) -> np.ndarray:
    n = x.shape[-1]
    e = x - x.mean(-1, keepdims=True)
    s = (e * e).sum(-1) / n
    for k in range(1, min(lags, n - 1) + 1):
        s = s + 2.0 * (1.0 - k / (lags + 1.0)) * (e[..., k:] * e[..., :-k]).sum(-1) / n
    return x.mean(-1) / np.sqrt(s / n)


def t_rule(x: np.ndarray) -> np.ndarray:
    return np.minimum(t_plain(x), t_hac(x))


def loyo_ok(d: np.ndarray, years: np.ndarray = P_YEARS) -> np.ndarray:
    """Кандидат C2, не выбранный: t_rule без каждого календарного года выше T_WEAK."""
    ok = np.ones(d.shape[:-1], dtype=bool)
    for year in np.unique(years):
        ok &= t_rule(d[..., years != year]) > T_WEAK
    return ok


def post_trough_ok(d: np.ndarray) -> np.ndarray:
    """C2: t_rule на неделях после дна цикла (2022-11-21 .. 2026-08-24) выше T_WEAK."""
    return t_rule(d[..., POST_TROUGH:]) > T_WEAK


def outcomes(t_net, t_gross, c2, c3, thr) -> dict[str, np.ndarray]:
    """Таблица исходов сверху вниз, как в предрегистрации."""
    c1 = t_net > thr
    o1 = c1 & c2 & c3
    o2a = c1 & ~c2
    o2b = c1 & c2 & ~c3
    rest = ~c1
    o3 = rest & (t_gross > thr)
    o4 = rest & ~o3 & (t_net > T_WEAK)
    o5 = rest & ~o3 & ~o4
    return {"1": o1, "2а": o2a, "2б": o2b, "3": o3, "4": o4, "5": o5}


# ════════════════════════════════════════════════════════════════
# Структурная синтетика
# ════════════════════════════════════════════════════════════════


def _student(rng, shape, df=4):
    return rng.standard_t(df, shape) / np.sqrt(df / (df - 2))


def _ar1(rng, shape, phi, sd):
    out = np.empty(shape)
    eps = rng.normal(0.0, sd * np.sqrt(1 - phi**2), shape)
    out[..., 0] = rng.normal(0.0, sd, shape[:-1])
    for d in range(1, shape[-1]):
        out[..., d] = phi * out[..., d - 1] + eps[..., d]
    return out


def simulate(
    rng,
    sims,
    n_coins,
    n_weeks,
    scen,
    a=0.0,
    rho=0.64,
    bear=None,
    bull=None,
    levels=None,
    bear_vol=1.5,
    burn=210,
):
    """Недельные массивы (sims, монеты, недели): экспозиция w, доходность r, σ̂ дневная."""
    days = burn + 7 * n_weeks + 7
    if levels is None:
        levels = np.r_[0.0287, 0.037, np.geomspace(0.042, 0.062, n_coins - 2)][:n_coins]
    lv = levels[None, :, None]
    h_c = _ar1(rng, (sims, 1, days), 0.985, 0.30)
    h_i = _ar1(rng, (sims, n_coins, days), 0.97, 0.15)
    sig = lv * np.exp(h_c + h_i - 0.5 * (0.30**2 + 0.15**2))
    if bear is not None and scen in ("H2", "H2c", "H12"):
        sig[:, :, burn + 7 * bear[0] : burn + 7 * (bear[1] + 1)] *= bear_vol
    eps = np.sqrt(rho) * _student(rng, (sims, 1, days)) + np.sqrt(1 - rho) * _student(
        rng, (sims, n_coins, days)
    )
    mu = np.zeros((sims, n_coins, days))
    if scen == "H0+":
        mu += 0.005 / 7
    elif scen == "H0-":
        mu -= 0.003 / 7
    if scen in ("H1", "H12"):
        half = 0.5 ** (1 / 60)
        x = np.sqrt(0.6) * _ar1(rng, (sims, 1, days), half, 1.0) + np.sqrt(0.4) * _ar1(
            rng, (sims, n_coins, days), half, 1.0
        )
        mu += a * lv * x
    lr = mu - 0.5 * sig**2 + sig * eps
    if scen in ("H2", "H2c", "H12") and bear is not None:
        override = np.zeros((sims, n_coins, days))
        w0, w1, depth_btc, depth_alt = bear
        d0, d1 = burn + 7 * w0, burn + 7 * (w1 + 1)
        depth = np.full(n_coins, depth_alt)
        depth[0] = depth_btc
        override[:, :, d0:d1] = (np.log(1 - depth) / (d1 - d0))[None, :, None]
        if scen == "H2c" and bull is not None:
            w0, w1, gain_btc, gain_alt = bull
            d0, d1 = burn + 7 * w0, burn + 7 * (w1 + 1)
            gain = np.full(n_coins, gain_alt)
            gain[0] = gain_btc
            override[:, :, d0:d1] = (np.log(1 + gain) / (d1 - d0))[None, :, None]
        inside = override != 0
        lr = np.where(inside, override - 0.5 * sig**2 + sig * eps, lr)
    logp = np.cumsum(lr, axis=-1)
    price = np.exp(logp)
    csum = np.concatenate([np.zeros((sims, n_coins, 1)), np.cumsum(price, -1)], -1)
    mondays = burn + 7 * np.arange(n_weeks)
    rules = [price[..., mondays] > price[..., mondays - L] for L in TS_L]
    rules += [
        price[..., mondays] > (csum[..., mondays + 1] - csum[..., mondays + 1 - L]) / L
        for L in MA_L
    ]
    w = np.mean(rules, axis=0)
    r = price[..., mondays + 7] / price[..., mondays] - 1.0
    sh = np.stack([lr[..., m - 29 : m + 1].std(-1, ddof=1) for m in mondays], -1)
    return {"w": w, "r": r, "sh": sh}


def d_series(sim, equal_weight=False):
    """(net D, gross D) по неделям: Σ v (w − 0.5) r − издержки стратегии."""
    w, r, sh = sim["w"], sim["r"], sim["sh"]
    n = w.shape[1]
    v = np.full_like(w, 1.0 / n) if equal_weight else np.minimum(SIGMA_REF_DAILY / sh, 1.0) / n
    pos = v * w
    trade = np.abs(np.diff(pos, axis=-1, prepend=0.0)).sum(1)
    gross = (v * (w - 0.5) * r).sum(1)
    return gross - COST * trade, gross


def ic_ts(sim):
    w, r = sim["w"], sim["r"]
    wc = w - w.mean(-1, keepdims=True)
    rc = r - r.mean(-1, keepdims=True)
    return ((wc * rc).mean(-1) / (wc.std(-1) * rc.std(-1) + 1e-12)).mean(1)


SCENARIOS = [
    ("H0m", 0.0),
    ("H0+", 0.0),
    ("H0-", 0.0),
    ("H1", 0.04),
    ("H1", 0.06),
    ("H1", 0.08),
    ("H1", 0.10),
    ("H1", 0.12),
    ("H2", 0.0),
    ("H2c", 0.0),
    ("H12", 0.06),
    ("H12", 0.10),
]


def structural_table(sims: int, batches: int) -> pd.DataFrame:
    thr = trial_threshold_sigma(TRIALS)
    rows = []
    for i, (scen, a) in enumerate(SCENARIOS):
        rng = np.random.default_rng(3500 + i)
        acc: dict[str, list] = {k: [] for k in ("t", "tg", "loyo", "post", "c3", "sr", "ic", "tew")}
        for _ in range(batches):
            P = simulate(
                rng, sims, 20, 286, scen, a=a, bear=(*BEAR, 0.77, 0.85), bull=(*BULL, 0.35, 1.5)
            )
            R = simulate(
                rng,
                sims,
                8,
                R_WEEKS,
                scen,
                a=a,
                rho=0.75,
                bear=(0, 25, 0.60, 0.60),
                levels=np.r_[0.035, 0.045, np.geomspace(0.05, 0.065, 6)],
            )
            dP, gP = d_series(P)
            dR, _ = d_series(R)
            acc["t"].append(t_rule(dP))
            acc["tg"].append(t_rule(gP))
            acc["loyo"].append(loyo_ok(dP))
            acc["post"].append(post_trough_ok(dP))
            acc["c3"].append(dR.mean(-1) > 0)
            acc["sr"].append(dP.mean(-1) / dP.std(-1, ddof=1) * np.sqrt(52))
            acc["ic"].append(ic_ts(P))
            acc["tew"].append(t_rule(d_series(P, equal_weight=True)[0]))
        z = {k: np.concatenate(v) for k, v in acc.items()}
        out = outcomes(z["t"], z["tg"], z["post"], z["c3"], thr)
        alt = outcomes(z["t"], z["tg"], z["loyo"], z["c3"], thr)
        rows.append(
            {
                "сценарий": f"{scen} a={a:.2f}" if scen in ("H1", "H12") else scen,
                "медиана t": f"{np.median(z['t']):.2f}",
                "SR_D год.": f"{np.median(z['sr']):.2f}",
                "IC_ts": f"{np.median(z['ic']):.3f}",
                "P(C1)": f"{(z['t'] > thr).mean():.1%}",
                **{f"исход {k}": f"{v.mean():.1%}" for k, v in out.items()},
                "исход 1, C2 = LOYO": f"{alt['1'].mean():.1%}",
                "2а, C2 = LOYO": f"{alt['2а'].mean():.1%}",
                "P(C1), веса EW": f"{(z['tew'] > thr).mean():.1%}",
            }
        )
    return pd.DataFrame(rows)


# ════════════════════════════════════════════════════════════════
# Приведённая форма
# ════════════════════════════════════════════════════════════════


def reduced_table(sims: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    thr = trial_threshold_sigma(TRIALS)
    rng = np.random.default_rng(35)
    rows = []
    for sr in (0.0, 0.5, 0.9, 1.1, 1.3, 1.5, 1.8):
        mu = sr / np.sqrt(52)
        P = rng.normal(mu, 1.0, (sims, 286))
        R = rng.normal(mu, 1.0, (sims, R_WEEKS))
        t = t_rule(P)
        c1, c2, c3 = t > thr, post_trough_ok(P), R.mean(-1) > 0
        rows.append(
            {
                "годовой SR D": sr,
                "P(C1)": f"{c1.mean():.1%}",
                "исход 1": f"{(c1 & c2 & c3).mean():.1%}",
                "P(C2)": f"{c2.mean():.1%}",
                "P(C3)": f"{c3.mean():.1%}",
                "P(1 < t ≤ thr)": f"{((t > T_WEAK) & ~c1).mean():.1%}",
                "P(t ≤ 1)": f"{(t <= T_WEAK).mean():.1%}",
            }
        )
    cyc = []
    for sr_cycle in (1.5, 2.0, 3.0, 4.0):
        mu = sr_cycle / np.sqrt(52)
        P = rng.normal(0.0, 1.0, (sims, 286))
        P[:, BEAR[0] : BEAR[1] + 1] += mu
        R = rng.normal(mu, 1.0, (sims, R_WEEKS))
        t = t_rule(P)
        c1, c3 = t > thr, R.mean(-1) > 0
        for name, c2 in (("после дна", post_trough_ok(P)), ("leave-one-year-out", loyo_ok(P))):
            cyc.append(
                {
                    "SR в окне медведя": sr_cycle,
                    "C2": name,
                    "P(C1)": f"{c1.mean():.1%}",
                    "2а": f"{(c1 & ~c2).mean():.1%}",
                    "ложный исход 1": f"{(c1 & c2 & c3).mean():.1%}",
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(cyc)


# ════════════════════════════════════════════════════════════════
# Перечитка T2 при нулевом умении
# ════════════════════════════════════════════════════════════════


def t2_null(paths: int) -> pd.DataFrame:
    """Правила T2 (trend_oos._raw_pos) на случайном блуждании: 15 монет, ρ = 0.64,
    лог-снос BTC +70%, альтов −53% за 2000 дней; 20 б.п. за переключение."""
    rng = np.random.default_rng(20260929)
    n_coins, days, warm, cost = 15, 2200, 200, 0.0020
    counts = []
    for _ in range(paths):
        vols = np.r_[0.0287, rng.uniform(0.035, 0.065, n_coins - 1)]
        mu = np.r_[np.log(1.70) / 2000, np.full(n_coins - 1, np.log(0.47) / 2000)]
        z = np.sqrt(0.64) * _student(rng, (days, 1)) + np.sqrt(0.36) * _student(
            rng, (days, n_coins)
        )
        close = pd.DataFrame(np.exp(np.cumsum(mu + vols * z, axis=0)))
        ret = close.pct_change()
        sigs = [(close.pct_change(L) > 0).astype(float).shift(1) for L in TS_L]
        sigs += [(close > close.rolling(L).mean()).astype(float).shift(1) for L in MA_L]
        pos = sum(sigs) / len(sigs)
        net = (pos * ret - pos.diff().abs() * cost).iloc[warm:]
        bh = ret.iloc[warm:]
        sh_s = net.mean() / net.std() * np.sqrt(365)
        sh_b = bh.mean() / bh.std() * np.sqrt(365)
        eq_s, eq_b = (1 + net).cumprod(), (1 + bh).cumprod()
        dd_s = (eq_s / eq_s.cummax() - 1).min()
        dd_b = (eq_b / eq_b.cummax() - 1).min()
        counts.append(((sh_s > sh_b).sum(), (dd_s > dd_b).sum()))
    c = np.array(counts)
    return pd.DataFrame(
        [
            {
                "критерий T2": "Sharpe выше hold",
                "среднее из 15": f"{c[:, 0].mean():.1f}",
                "P(≥ 10 из 15)": f"{(c[:, 0] >= 10).mean():.0%}",
                "P(15 из 15)": f"{(c[:, 0] == 15).mean():.0%}",
            },
            {
                "критерий T2": "maxDD мельче hold",
                "среднее из 15": f"{c[:, 1].mean():.1f}",
                "P(≥ 10 из 15)": f"{(c[:, 1] >= 10).mean():.0%}",
                "P(15 из 15)": f"{(c[:, 1] == 15).mean():.0%}",
            },
        ]
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="меньше прогонов, для проверки")
    args = parser.parse_args()
    sims, batches = (50, 2) if args.quick else (125, 16)
    reduced_sims = 2_000 if args.quick else 20_000
    t2_paths = 40 if args.quick else 400

    thr = trial_threshold_sigma(TRIALS)
    print(
        f"порог перебора: trial_threshold_sigma({TRIALS}) = {thr:.4f}; "
        f"годы P: {dict(zip(*np.unique(P_YEARS, return_counts=True), strict=True))}"
    )
    pd.set_option("display.width", 250)
    print(f"\n=== 1. структурная синтетика: {sims * batches} прогонов на строку ===")
    print(structural_table(sims, batches).to_string(index=False))
    red, cyc = reduced_table(reduced_sims)
    print(f"\n=== 2. приведённая форма: {reduced_sims} прогонов на строку ===")
    print(red.to_string(index=False))
    print("\nэффект только в окне медведя 2021-11 .. 2022-11 (в R — тот же SR):")
    print(cyc.to_string(index=False))
    print(f"\n=== 3. T2 при нулевом умении: {t2_paths} путей по 15 монет ===")
    print(t2_null(t2_paths).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
