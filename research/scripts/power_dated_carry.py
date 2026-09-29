"""Мощность и размер попытки 36 (календарный карри на квартальном базисе) — до регистрации.

Ни одной реальной цены, базиса или доходности: всё ниже — допущения, сиды
фиксированы. Скрипт не шаг пайплайна; он воспроизводит таблицы раздела
«Попытка 36: предрегистрация» (research/README.md):

    python -m research.scripts.power_dated_carry          # 4 000 прогонов на строку
    python -m research.scripts.power_dated_carry 10000    # как в README

Модель (рукав i ∈ {BTC, ETH}, недельные отметки по понедельникам,
P = 286 понедельников 2021-03-08 .. 2026-08-24):
  годовой базис удерживаемого контракта   c_it = h_t + p_it + eta_it
  премия над ставкой                       p_it = mu_i(t) + x_t + y_it (общий режим и режим монеты)
  x, y — AR(1) с полупериодом H недель; eta — переходный шум t(4)
  базис в долях спота                      b_it = tau_t * c_it (tau — лет до экспирации)
  инверсный рукав 1×: V = N * S / F  →  недельная доходность r = (1 + b_t) / (1 + b_{t+1}) − 1
  ставка: r моделируется при h = 0 (базис её содержит); для «t против нуля» h_t добавляется обратно.
Удерживаемый контракт — ближайшая экспирация E > t + 7 дней, перекладка — в понедельник недели
экспирации. Издержки — доля номинала на каждой перекладке, спот покупается в начале P и
продаётся в конце. Книга 50/50 BTC/ETH COIN-M без перебалансировки. Выборка вердикта
P_pk = 2021-11-08 .. 2026-08-24 (251 неделя), пять блоков [51, 50, 50, 50, 50].
"""

import itertools
import sys

import numpy as np
import pandas as pd
from scipy import stats

from .funding_neutral_sorts import trial_threshold_sigma

THR = trial_threshold_sigma(36)  # 2.1475
T_WEAK = 1.0
HAC_LAGS = 8
N_BLOCKS = 5
T_CRIT = stats.t.ppf(stats.norm.cdf(THR), N_BLOCKS - 1)  # 3.237

# ---------------- calendar ----------------
P = pd.date_range("2021-03-08", periods=286, freq="7D")
assert P[-1] == pd.Timestamp("2026-08-24")
PK0 = int(np.searchsorted(P, pd.Timestamp("2021-11-08")))  # 35
assert len(P) - PK0 == 251


def last_friday(y, m):
    d = pd.Timestamp(year=y, month=m, day=1) + pd.offsets.MonthEnd(0)
    while d.weekday() != 4:
        d -= pd.Timedelta(days=1)
    return d + pd.Timedelta(hours=8)


EXP = [last_friday(y, m) for y in range(2021, 2028) for m in (3, 6, 9, 12)]
HELD = [next(e for e in EXP if e > t + pd.Timedelta(days=7)) for t in P]
YEAR = 365.25 * 86400
TAU = np.array([(e - t).total_seconds() / YEAR for e, t in zip(HELD, P, strict=False)])
TAU_NEXT = np.array(
    [(e - t - pd.Timedelta(days=7)).total_seconds() / YEAR for e, t in zip(HELD, P, strict=False)]
)
ROLL = np.array([i == 0 or HELD[i] != HELD[i - 1] for i in range(len(P))])
BLOCKS = np.array_split(np.arange(len(P) - PK0), N_BLOCKS)

# Approximate 3M T-bill quarterly averages, % per year (public knowledge, to be verified).
TBILL = {
    "2021Q1": 0.05,
    "2021Q2": 0.03,
    "2021Q3": 0.05,
    "2021Q4": 0.05,
    "2022Q1": 0.30,
    "2022Q2": 1.10,
    "2022Q3": 2.70,
    "2022Q4": 4.05,
    "2023Q1": 4.65,
    "2023Q2": 5.10,
    "2023Q3": 5.30,
    "2023Q4": 5.30,
    "2024Q1": 5.25,
    "2024Q2": 5.25,
    "2024Q3": 5.00,
    "2024Q4": 4.45,
    "2025Q1": 4.25,
    "2025Q2": 4.30,
    "2025Q3": 4.10,
    "2025Q4": 3.80,
    "2026Q1": 3.65,
    "2026Q2": 3.65,
    "2026Q3": 3.65,
}
H_WEEK = np.array([TBILL[f"{t.year}Q{t.quarter}"] / 100 * 7 / 365.25 for t in P])


# ---------------- statistics ----------------
def t_plain(x):
    n = x.shape[-1]
    return x.mean(-1) / (x.std(-1, ddof=1) / np.sqrt(n))


def t_hac(x, lags=HAC_LAGS):
    n = x.shape[-1]
    e = x - x.mean(-1, keepdims=True)
    s = (e * e).sum(-1) / n
    for k in range(1, min(lags, n - 1) + 1):
        s = s + 2 * (1 - k / (lags + 1)) * (e[..., k:] * e[..., :-k]).sum(-1) / n
    return x.mean(-1) / np.sqrt(s / n)


def t_rule(x):
    return np.minimum(t_plain(x), t_hac(x))


def im_z(x, blocks=BLOCKS):
    """Ibragimov-Mueller: t across block means -> sigma-equivalent via Student t(q-1)."""
    m = np.stack([x[..., b].mean(-1) for b in blocks], -1)
    q = m.shape[-1]
    t = m.mean(-1) / (m.std(-1, ddof=1) / np.sqrt(q))
    return stats.norm.ppf(stats.t.cdf(t, q - 1))


def cycle_sums(x_pk):
    r = ROLL[PK0:]
    edges = np.unique(np.concatenate([[0], np.flatnonzero(r), [x_pk.shape[-1]]]))
    return np.stack([x_pk[..., a:b].sum(-1) for a, b in itertools.pairwise(edges)], -1)


def roll_sampled_dd(x_pk):
    """Max drawdown of cumulative excess sampled at roll Mondays and at both ends of P_pk."""
    cum = np.concatenate([np.zeros((*x_pk.shape[:-1], 1)), np.cumsum(x_pk, -1)], -1)
    idx = np.unique(np.concatenate([[0], np.flatnonzero(ROLL[PK0:]), [x_pk.shape[-1]]]))
    c = cum[..., idx]
    return (np.maximum.accumulate(c, -1) - c).max(-1)


def weekly_dd(x_pk):
    cum = np.concatenate([np.zeros((*x_pk.shape[:-1], 1)), np.cumsum(x_pk, -1)], -1)
    return (np.maximum.accumulate(cum, -1) - cum).max(-1)


# ---------------- simulation ----------------
def ar1(rng, sims, n, half_life, sd):
    if sd == 0:
        return np.zeros((sims, n))
    phi = 0.5 ** (1.0 / half_life)
    e = rng.standard_normal((sims, n)) * sd * np.sqrt(1 - phi**2)
    x = np.empty((sims, n))
    x[:, 0] = rng.standard_normal(sims) * sd
    for t in range(1, n):
        x[:, t] = phi * x[:, t - 1] + e[:, t]
    return x


def student(rng, shape, df=4):
    return rng.standard_t(df, shape) / np.sqrt(df / (df - 2))


COST_ROLL = (0.0025, 0.0045)  # per roll per sleeve: BTC, ETH (fees 0.11% + spread + sqrt slippage)
COST_BOOK = 52 / 13 * sum(COST_ROLL) / 2  # ~1.4%/yr


def simulate(
    sims,
    mu_net,
    sd_reg=0.03,
    half_life=13,
    sd_coin=0.015,
    sd_eta=0.03,
    cost_roll=COST_ROLL,
    mu_mania=None,
    mu_split=None,
    event=0.0,
    seed=0,
):
    """mu_net: post-peak annual premium over hurdle AFTER costs (costs added back to gross)."""
    rng = np.random.default_rng(seed)
    n = len(P)
    x = ar1(rng, sims, n, half_life, sd_reg)
    add_back = 52 / 13 * np.array(cost_roll)
    gross_s, net_s = [], []
    for i in range(2):
        mu_i = (mu_net if mu_split is None else mu_split[i]) + add_back[i]
        mu_path = np.full(n, mu_i)
        if mu_mania is not None:
            mu_path[:PK0] = mu_mania + add_back[i]
        c = mu_path + x + ar1(rng, sims, n, half_life, sd_coin) + student(rng, (sims, n)) * sd_eta
        c_next = np.concatenate([c[:, 1:], c[:, -1:]], 1)
        r = (1 + TAU * c) / (1 + np.clip(TAU_NEXT, 0, None) * c_next) - 1
        costs = np.where(ROLL, cost_roll[i], 0.0)
        costs[0] += 0.0015  # spot purchase at P start
        costs[-1] += cost_roll[i] / 2 + 0.0015  # final futures close and spot sale
        gross_s.append(r)
        net_s.append(r - costs)
    out = {
        "gross": 0.5 * (gross_s[0] + gross_s[1]),
        "net": 0.5 * (net_s[0] + net_s[1]),
        "btc": net_s[0],
        "eth": net_s[1],
    }
    if event:
        # one realized, non-reverting loss of `event` of the book in a random P_pk week
        wk = rng.integers(PK0, n, sims)
        out["net"][np.arange(sims), wk] -= event
        out["gross"][np.arange(sims), wk] -= event
    return out


def evaluate(sim):
    net, gross = sim["net"][:, PK0:], sim["gross"][:, PK0:]
    z_net, z_gross = im_z(net), im_z(gross)
    mean_w = net.mean(-1)
    c1 = z_net > THR
    c2 = im_z(sim["btc"][:, PK0:]) > T_WEAK
    c3 = (roll_sampled_dd(net) <= 52 * mean_w) & (mean_w > 0)
    rest = ~c1
    o = {"1": c1 & c2 & c3, "2а": c1 & ~c3, "2б": c1 & c3 & ~c2}
    o["3"] = rest & (z_gross > THR)
    o["4"] = rest & ~o["3"] & (z_net > T_WEAK)
    o["5"] = rest & ~o["3"] & ~o["4"] & (mean_w > 0)
    o["6"] = rest & ~o["3"] & ~o["4"] & ~o["5"]
    res = {k: float(v.mean()) for k, v in o.items()}
    vs0_P = sim["net"] + H_WEEK  # weekly return vs 0 (cash 0%, project convention)
    res.update(
        ann_net=52 * float(np.median(mean_w)),
        med_z=float(np.median(z_net)),
        t0_P=float((t_rule(vs0_P) > THR).mean()),
        tw_P=float((t_rule(sim["net"]) > THR).mean()),
        tw_pk=float((t_rule(net) > THR).mean()),
        tcyc=float((t_rule(cycle_sums(net)) > THR).mean()),
        IM5=float(c1.mean()),
        c2_given_c1=float((c1 & c2).mean() / max(c1.mean(), 1e-12)),
        c3_given_c1=float((c1 & c3).mean() / max(c1.mean(), 1e-12)),
        wdd_ok=float(((weekly_dd(net) <= 52 * mean_w) & (mean_w > 0)).mean()),
        wk_sd=float(np.median(net.std(-1))),
    )
    return res


COLS = [
    "scenario",
    "ann_net",
    "med_z",
    "t0_P",
    "tw_P",
    "tw_pk",
    "tcyc",
    "IM5",
    "c2_given_c1",
    "c3_given_c1",
    "1",
    "2а",
    "2б",
    "3",
    "4",
    "5",
    "6",
    "wdd_ok",
    "wk_sd",
]


def run(label, sims, seed, **kw):
    return {"scenario": label, **evaluate(simulate(sims, seed=seed, **kw))}


def main():
    sims = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
    pd.set_option("display.width", 260)
    print(
        f"thr(36) = {THR:.4f}, one-sided p = {1 - stats.norm.cdf(THR):.5f}; "
        f"IM5 critical t_4 = {T_CRIT:.3f}; t_4 for z = 1: {stats.t.ppf(stats.norm.cdf(1), 4):.3f}"
    )
    print(
        f"rolls in P: {ROLL.sum() - 1} + initial entry; rolls in P_pk: {ROLL[PK0:].sum()}; blocks "
        f"{[len(b) for b in BLOCKS]} from {[str(P[PK0 + b[0]].date()) for b in BLOCKS]}"
    )
    print(
        f"mean tau on P_pk {TAU[PK0:].mean():.3f} yr; assumed book cost {COST_BOOK:.2%}/yr; "
        f"mean hurdle on P_pk {H_WEEK[PK0:].mean() * 365.25 / 7:.2%}/yr, on P {H_WEEK.mean() * 365.25 / 7:.2%}"
    )
    seed = 100
    rows = []
    for sd_eta in (0.03, 0.015):
        for sd_reg in (0.02, 0.04):
            for H in (4, 13, 26, 52):
                seed += 1
                rows.append(
                    run(
                        f"H0 eta{sd_eta:.1%} reg{sd_reg:.0%} H{H}",
                        sims,
                        seed,
                        mu_net=0.0,
                        sd_reg=sd_reg,
                        half_life=H,
                        sd_eta=sd_eta,
                    )
                )
    t1 = pd.DataFrame(rows)
    print("\nTABLE 1: size (net premium over T-bill = 0 on P_pk)")
    print(t1[COLS].round(3).to_string(index=False))

    rows = []
    for H in (13, 26):
        for mu in (0.01, 0.02, 0.03, 0.04, 0.06):
            seed += 1
            rows.append(
                run(f"H1 net{mu:.0%} reg3% H{H}", sims, seed, mu_net=mu, sd_reg=0.03, half_life=H)
            )
    for mu in (0.01, 0.02, 0.03, 0.04):
        seed += 1
        rows.append(
            run(
                f"H1 net{mu:.0%} reg2% H13 eta1.5%",
                sims,
                seed,
                mu_net=mu,
                sd_reg=0.02,
                half_life=13,
                sd_eta=0.015,
            )
        )
    t2 = pd.DataFrame(rows)
    print("\nTABLE 2: power")
    print(t2[COLS].round(3).to_string(index=False))

    rows = []
    specials = [
        ("mania +20% then 0, H26", {"mu_net": 0.0, "mu_mania": 0.20, "half_life": 26}),
        (
            "mania +20% then 0, H26 eta1.5%",
            {"mu_net": 0.0, "mu_mania": 0.20, "half_life": 26, "sd_eta": 0.015},
        ),
        ("only ETH: BTC 0, ETH 4%", {"mu_net": 0.0, "mu_split": (0.0, 0.04)}),
        ("only ETH: BTC 0, ETH 6%", {"mu_net": 0.0, "mu_split": (0.0, 0.06)}),
        (
            "costs eat: gross 2.4%, costs x2 (2.8%)",
            {"mu_net": -0.004, "cost_roll": (0.005, 0.009), "sd_reg": 0.02, "sd_eta": 0.015},
        ),
        (
            "costs eat: gross 3.4%, costs x2",
            {"mu_net": 0.006, "cost_roll": (0.005, 0.009), "sd_reg": 0.02, "sd_eta": 0.015},
        ),
        ("event: net 4% + one -6% loss", {"mu_net": 0.04, "event": 0.06}),
        ("event: net 4% + one -4% loss", {"mu_net": 0.04, "event": 0.04}),
    ]
    for label, kw in specials:
        seed += 1
        rows.append(run(label, sims, seed, **kw))
    t3 = pd.DataFrame(rows)
    print("\nTABLE 3: special scenarios")
    print(t3[COLS].round(3).to_string(index=False))

    # Prior mixture (weights are the author's prior, see preregistration)
    # Априорные веса предрегистрации (раздел «Прогноз до прогона»): режим sd 4%, H 13.
    prior = [
        (0.15, {"mu_net": -0.01, "sd_reg": 0.04, "half_life": 13}),
        (0.20, {"mu_net": 0.00, "sd_reg": 0.04, "half_life": 13}),
        (0.25, {"mu_net": 0.01, "sd_reg": 0.04, "half_life": 13}),
        (0.20, {"mu_net": 0.02, "sd_reg": 0.04, "half_life": 13}),
        (0.12, {"mu_net": 0.03, "sd_reg": 0.04, "half_life": 13}),
        (0.08, {"mu_net": 0.04, "sd_reg": 0.04, "half_life": 13}),
    ]
    mix = {}
    for w, kw in prior:
        seed += 1
        r = evaluate(simulate(sims, seed=seed, **kw))
        for k in ("1", "2а", "2б", "3", "4", "5", "6"):
            mix[k] = mix.get(k, 0.0) + w * r[k]
    print("\nPRIOR MIXTURE outcome probabilities:", {k: round(v, 3) for k, v in mix.items()})
    t1.to_csv("t1.csv", index=False)
    t2.to_csv("t2.csv", index=False)
    t3.to_csv("t3.csv", index=False)


if __name__ == "__main__":
    main()
