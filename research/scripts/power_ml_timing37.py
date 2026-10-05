"""Мощность попытки 37 (ML-тайминг ликвидных перпов) — синтетика до кода модели.

Ни одной реальной доходности: только числа салфетки, записанные до регистрации
(дневные σ корзины, попарная ρ 0.64), и синтетика с фиксированными сидами.
Скрипт не читает и не пишет файлов. Он воспроизводит таблицы 1–5 подраздела
«Мощность» раздела «Попытка 37: ML-ансамбль для тайминга ликвидных перпов —
предрегистрация» (research/README.md):

    python -m research.scripts.power_ml_timing37              # все таблицы, 4 000 прогонов
    python -m research.scripts.power_ml_timing37 --table 4    # одна таблица
    python -m research.scripts.power_ml_timing37 --reps 500   # быстрее, для проверки

Приведённая недельная форма: 243 недели P, 10 рукавов корзины.
  R_it = μ_it + σ_i·√7·s_t·(a·z_it + √(1 − a²)·ε_it), снизу −90%;
  s_t = exp(x_t − 0.09), x — AR(1) с φ 0.9 и sd 0.3; ε = √0.64·f_t + √0.36·e_it, f и e — t(4);
  z_it = √ρ_s·g_t + √(1 − ρ_s)·h_it, g и h — AR(1) единичной дисперсии с φ_s;
  w_it = clip((z_it + b_i)/2, −1, 1), то есть κ = 2·sd; v_i = min(2.5%/σ_i, 1)/10;
  рукава 2..9 с вероятностью 3% в неделю получают новую монету со свежим h.
Ряды D, D^gross, D_fast, условия C1–C3 и исходы 1–5 — по правилам регистрации.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
from scipy import stats

from .experiment_common import NW_LAGS, T_WEAK
from .funding_neutral_sorts import trial_threshold_sigma

TRIALS = 37
THR = trial_threshold_sigma(TRIALS)  # 2.1585
T_C2 = 1.5  # C2: t_rule(D на P_post)
T_C3 = 1.5  # C3: t_rule(D_fast на P)

# P — 243 понедельника 2022-01-03 .. 2026-08-24; B — первые 46 (по 2022-11-14),
# P_post — остальные 197 (2022-11-21 .. 2026-08-24).
WEEKS = 243
B_WEEKS = 46

# Корзина: дневные σ рукавов по салфетке (BTC, ETH, альты), недельная — σ·√7.
SIGMA_D = np.array([2.87, 3.8, 4.5, 4.7, 4.9, 5.0, 5.2, 5.4, 5.6, 5.8]) / 100
SIGMA_W = SIGMA_D * np.sqrt(7)
N_ARMS = SIGMA_D.size
V = np.minimum(0.025 / SIGMA_D, 1.0) / N_ARMS
# Издержки на единицу объёма: комиссия, полспреда и проскальзывание вместе.
COST = np.array([0.0007, 0.00075] + [0.0009] * (N_ARMS - 2))
RHO = 0.64  # доля общего фактора в шуме доходности
VOL_PHI, VOL_SD = 0.9, 0.3
SWAP_P = 0.03  # замена монеты в рукавах 2..9, вероятность в неделю
MIN_SEG = 26  # монета в корзине меньше 26 недель — общий ŵ таких монет
FAST_WIN, FAST_MIN = 13, 8  # эталон D_fast: до 13 прошлых недель, не меньше 8
INERT = {"phi_s": 0.5 ** (7 / 90), "rho_s": 0.9}  # «инертный»: полупериод 90 дней
AUC_REPS = 200
BATCH = 500
OUTCOMES = ("1", "2а", "2б", "3", "4", "5")


# ════════════════════════════════════════════════════════════════
# Статистика: векторная версия ec.verdict_t
# ════════════════════════════════════════════════════════════════


def t_rule(x: np.ndarray) -> np.ndarray:
    """Меньшая из обычной t и HAC (Ньюи-Уэст, Бартлетт, NW_LAGS) по последней оси.

    Как ec.verdict_t: NaN, если не определена хоть одна из двух.
    """
    n = x.shape[-1]
    m = x.mean(-1)
    e = x - m[..., None]
    sd = x.std(-1, ddof=1)
    s = (e * e).sum(-1) / n
    for k in range(1, min(NW_LAGS, n - 1) + 1):
        s = s + 2.0 * (1.0 - k / (NW_LAGS + 1.0)) * (e[..., k:] * e[..., :-k]).sum(-1) / n
    with np.errstate(divide="ignore", invalid="ignore"):
        plain = np.where(sd > 0, m / (sd / np.sqrt(n)), np.nan)
        hac = np.where(s > 0, m / np.sqrt(s / n), np.nan)
    return np.minimum(plain, hac)


def outcomes(t_net, t_gross, c2, c3) -> dict[str, np.ndarray]:
    """Таблица исходов сверху вниз, исход — первая подошедшая строка."""
    c1 = t_net > THR
    rest = ~c1
    o3 = rest & (t_gross > THR)
    o4 = rest & ~o3 & (t_net > T_WEAK)
    return {
        "1": c1 & c2 & c3,
        "2а": c1 & ~c2,
        "2б": c1 & c2 & ~c3,
        "3": o3,
        "4": o4,
        "5": rest & ~o3 & ~o4,
    }


def _corr(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    xc = x - x.mean(1, keepdims=True)
    yc = y - y.mean(1, keepdims=True)
    return (xc * yc).sum(1) / np.sqrt((xc * xc).sum(1) * (yc * yc).sum(1))


def _auc(score: np.ndarray, y: np.ndarray) -> np.ndarray:
    """AUC по строкам через сумму рангов (Манн-Уитни)."""
    rank = stats.rankdata(score, axis=1)
    n1 = y.sum(1)
    n0 = y.shape[1] - n1
    return ((rank * y).sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)


# ════════════════════════════════════════════════════════════════
# Приведённая недельная форма
# ════════════════════════════════════════════════════════════════


def _student(rng, shape, df=4):
    return rng.standard_t(df, shape) / np.sqrt(df / (df - 2))


def _ar1(rng, shape, phi, swap=None):
    """AR(1) единичной дисперсии по оси 1 (недели), старт из стационарного.

    Где swap — новая монета: значение заменяется свежим N(0, 1), дальше AR от него.
    """
    x = rng.standard_normal(shape)
    c = np.sqrt(1.0 - phi**2)
    for t in range(1, shape[1]):
        nxt = phi * x[:, t - 1] + c * x[:, t]
        x[:, t] = nxt if swap is None else np.where(swap[:, t], x[:, t], nxt)
    return x


def _batch(
    rng,
    n,
    *,
    a=0.0,
    rho_s=0.5,
    phi_s=0.6,
    drift=0.0,
    regime=0.0,
    alts=0.0,
    bias=0.0,
    tilt=0.0,
    b_only=False,
    cost_mult=1.0,
    bench="coin",
    n_auc=0,
) -> dict[str, np.ndarray]:
    """n прогонов: статистики по прогонам. Массивы (прогон, неделя, рукав).

    drift — «снос d»; regime — «режимы ±D»; alts — «альты δ»; tilt — «перекос b»;
    bias — «смещение b»; b_only — умение a только в B; bench — эталон D:
    coin (ŵ_i по сегменту монеты), pool (общий ŵ), zero (эталон 0).
    """
    T, N = WEEKS, N_ARMS
    swap = rng.random((n, T, N)) < SWAP_P
    swap[:, 0] = False
    swap[:, :, :2] = False
    s = np.exp(VOL_SD * _ar1(rng, (n, T), VOL_PHI) - VOL_SD**2)
    z = np.sqrt(rho_s) * _ar1(rng, (n, T), phi_s)[..., None]
    z = z + np.sqrt(1 - rho_s) * _ar1(rng, (n, T, N), phi_s, swap)
    eps = np.sqrt(RHO) * _student(rng, (n, T))[..., None]
    eps = eps + np.sqrt(1 - RHO) * _student(rng, (n, T, N))
    a_t = np.full((T, 1), a)
    if b_only:
        a_t[B_WEEKS:] = 0.0
    mu = np.full(N, drift)
    mu[2:] += alts
    if regime:
        flip = rng.random((n, T)) < 1 / 52
        sign = rng.choice([-1.0, 1.0], n)[:, None] * (1 - 2 * (np.cumsum(flip, 1) % 2))
        mu = mu + regime * sign[..., None] * SIGMA_D / SIGMA_D[0]
    R = mu + SIGMA_W * s[..., None] * (a_t * z + np.sqrt(1 - a_t**2) * eps)
    R = np.maximum(R, -0.9)
    w = np.clip((z + bias + tilt * np.where(np.arange(N) < 2, 1.0, -1.0)) / 2, -1.0, 1.0)

    # Объём — |цель − дрейф|; при смене монеты выход |дрейф| и вход |цель|;
    # первая неделя — от нуля; позиции последней недели закрываются с издержками.
    target = V * w
    drifted = np.zeros_like(target)
    drifted[:, 1:] = target[:, :-1] * (1 + R[:, :-1])
    vol = np.where(swap, np.abs(drifted) + np.abs(target), np.abs(target - drifted))
    cost = (vol * COST).sum(-1)
    cost[:, -1] += (np.abs(target[:, -1] * (1 + R[:, -1])) * COST).sum(-1)
    cost *= cost_mult

    # ŵ_i — средняя по сегменту монеты (v рукава постоянен); сегменты короче
    # MIN_SEG недель — одна общая средняя с весами v по всем таким сегментам.
    seg = np.cumsum(swap, 1)
    key = ((np.arange(n)[:, None, None] * N + np.arange(N)) * T + seg).ravel()
    sum_w = np.bincount(key, w.ravel(), n * N * T).reshape(n, N, T)
    cnt = np.bincount(key, minlength=n * N * T).reshape(n, N, T)
    short = (cnt > 0) & (cnt < MIN_SEG)
    vs = V[:, None] * short
    with np.errstate(divide="ignore", invalid="ignore"):
        pooled = (vs * sum_w).sum((1, 2)) / (vs * cnt).sum((1, 2))
        seg_mean = np.where(short, pooled[:, None, None], sum_w / cnt)
    w_hat = np.take_along_axis(seg_mean, seg.transpose(0, 2, 1), 2).transpose(0, 2, 1)
    if bench == "coin":
        ref = w_hat
    elif bench == "pool":
        ref = ((V * w).sum((1, 2)) / (V.sum() * T))[:, None, None]
    else:
        ref = 0.0
    gross = (V * (w - ref) * R).sum(-1)
    net = gross - cost

    # D_fast: эталон — средняя w монеты за до FAST_WIN прошлых недель её сегмента;
    # если их меньше FAST_MIN — ŵ_i; издержки те же.
    tt = np.arange(T)[:, None]
    lo = np.maximum(tt - FAST_WIN, np.maximum.accumulate(np.where(swap, tt, 0), 1))
    past = tt - lo
    cs = np.concatenate([np.zeros((n, 1, N)), np.cumsum(w, 1)], 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean_past = (cs[:, :T] - np.take_along_axis(cs, lo, 1)) / past
    fast = (V * (w - np.where(past >= FAST_MIN, mean_past, w_hat)) * R).sum(-1) - cost

    sd = net.std(1, ddof=1)
    out = {
        "t": t_rule(net),
        "t_post": t_rule(net[:, B_WEEKS:]),
        "t_fast": t_rule(fast),
        "t_gross": t_rule(gross),
        "sr": net.mean(1) / sd * np.sqrt(52),
        "sd": sd * np.sqrt(52),
        "ic": _corr(z.reshape(n, -1), R.reshape(n, -1)),
        "turnover": vol.sum((1, 2)) / T * 52,
        "cost": cost.mean(1) * 52,
    }
    if n_auc:
        out["auc"] = _auc(z[:n_auc].reshape(n_auc, -1), R[:n_auc].reshape(n_auc, -1) > 0)
    return out


def run(reps: int, seed: int, **scen) -> dict[str, float]:
    """Сценарий на reps прогонах (пачками по BATCH): сводка по прогонам."""
    rng = np.random.default_rng(seed)
    parts = []
    for done in range(0, reps, BATCH):
        n = min(BATCH, reps - done)
        parts.append(_batch(rng, n, n_auc=max(0, min(n, AUC_REPS - done)), **scen))
    res = {k: np.concatenate([p[k] for p in parts if k in p]) for k in parts[0]}
    c1 = res["t"] > THR
    c2 = res["t_post"] > T_C2
    o = outcomes(res["t"], res["t_gross"], c2, res["t_fast"] > T_C3)
    return {
        "t": float(np.median(res["t"])),
        "C1": c1.mean(),
        "C1C2": (c1 & c2).mean(),
        "C2|C1": (c1 & c2).mean() / max(c1.mean(), 1e-12),
        **{k: v.mean() for k, v in o.items()},
        "sr": float(np.median(res["sr"])),
        "sd": res["sd"].mean(),
        "ic": res["ic"].mean(),
        "auc": res["auc"].mean(),
        "turnover": res["turnover"].mean(),
        "cost": res["cost"].mean(),
    }


def _pct(x: float) -> str:
    return f"{x:.1%}"


# ════════════════════════════════════════════════════════════════
# Таблицы 1–4
# ════════════════════════════════════════════════════════════════

# (сценарий, параметры, печатать исходы); без исходов — строки «общий ŵ»:
# в черновике A исход 1 был C1 ∧ C2.
TABLE1 = [
    ("H0", {}, True),
    ("снос −0.5%/нед, смещение +0.3", {"drift": -0.005, "bias": 0.3}, True),
    ("то же, эталон 0", {"drift": -0.005, "bias": 0.3, "bench": "zero"}, True),
    ("снос +0.5%/нед, смещение +0.3", {"drift": 0.005, "bias": 0.3}, True),
    ("то же, эталон 0", {"drift": 0.005, "bias": 0.3, "bench": "zero"}, True),
    ("режимы ±1.0%/нед, инертный", {"regime": 0.010, **INERT}, True),
    ("режимы ±1.5%/нед, инертный", {"regime": 0.015, **INERT}, True),
    ("то же, общий ŵ", {"regime": 0.015, "bench": "pool", **INERT}, False),
    ("режимы ±2.0%/нед, инертный", {"regime": 0.020, **INERT}, True),
    ("то же, общий ŵ", {"regime": 0.020, "bench": "pool", **INERT}, False),
    ("перекос 0.4, альты −1.0%/нед", {"tilt": 0.4, "alts": -0.010}, True),
    ("то же, общий ŵ", {"tilt": 0.4, "alts": -0.010, "bench": "pool"}, False),
]

# (сигнал, a, ρ_s); IC ≈ 0.95·a: s_t снижает корреляцию на E[s] = e^{−0.045}.
TABLE2 = [
    ("смешанный (ρ_s 0.5)", 0.023, 0.5),
    ("смешанный", 0.045, 0.5),
    ("смешанный", 0.070, 0.5),
    ("смешанный", 0.097, 0.5),
    ("смешанный", 0.135, 0.5),
    ("рыночный (ρ_s 0.9)", 0.023, 0.9),
    ("рыночный", 0.124, 0.9),
    ("рыночный", 0.166, 0.9),
    ("монетный (ρ_s 0.1)", 0.023, 0.1),
    ("монетный", 0.064, 0.1),
    ("монетный", 0.087, 0.1),
]

TABLE3 = [
    ("эффект только в B, a 0.25", {"a": 0.25, "b_only": True}),
    ("только в B, a 0.35", {"a": 0.35, "b_only": True}),
    ("смешанный без инерции (φ_s 0)", {"a": 0.097, "phi_s": 0.0}),
    ("то же, издержки × 2", {"a": 0.097, "phi_s": 0.0, "cost_mult": 2.0}),
    ("смешанный, издержки × 2", {"a": 0.097, "cost_mult": 2.0}),
    ("медленный рыночный (полупериод 90 дней)", {"a": 0.12, **INERT}),
    ("то же, сильнее", {"a": 0.16, **INERT}),
]

TABLE4 = [("рыночный, ρ_s 0.9", 0.9), ("смешанный, ρ_s 0.5", 0.5), ("монетный, ρ_s 0.1", 0.1)]


def _outcome_cols(r: dict) -> dict[str, str]:
    return {k: _pct(r[k]) for k in OUTCOMES}


def table1(reps: int) -> pd.DataFrame:
    rows = []
    for i, (name, scen, full) in enumerate(TABLE1):
        r = run(reps, 37_100 + i, **scen)
        cols = _outcome_cols(r) if full else dict.fromkeys(OUTCOMES, "—")
        rows.append(
            {
                "сценарий": name,
                "медиана t": f"{r['t']:+.2f}",
                "P(C1)": _pct(r["C1"]),
                "P(C1∧C2)": _pct(r["C1C2"]),
                **cols,
            }
        )
    return pd.DataFrame(rows)


def table2(reps: int) -> pd.DataFrame:
    rows = []
    for i, (name, a, rho_s) in enumerate(TABLE2):
        r = run(reps, 37_200 + i, a=a, rho_s=rho_s)
        rows.append(
            {
                "сигнал": name,
                "a": a,
                "IC нед.": f"{r['ic']:.3f}",
                "AUC": f"{r['auc']:.3f}",
                "медиана t": f"{r['t']:.2f}",
                "SR_D": f"{r['sr']:.2f}",
                "P(C1)": _pct(r["C1"]),
                **_outcome_cols(r),
                "C2|C1": f"{r['C2|C1']:.2f}",
                "оборот": f"{r['turnover']:.1f}",
                "издержки": f"{r['cost']:.2%}",
                "sd D год.": f"{r['sd']:.1%}",
            }
        )
    return pd.DataFrame(rows)


def table3(reps: int) -> pd.DataFrame:
    rows = []
    for i, (name, scen) in enumerate(TABLE3):
        r = run(reps, 37_300 + i, **scen)
        mode = max(OUTCOMES, key=lambda k: r[k])
        rows.append(
            {
                "сценарий": name,
                "a": scen["a"],
                "IC на P": f"{r['ic']:.3f}",
                "оборот": f"{r['turnover']:.1f}",
                "издержки": f"{r['cost']:.2%}",
                "P(C1)": _pct(r["C1"]),
                "P(C1∧C2)": _pct(r["C1C2"]),
                **{k: _pct(r[k]) for k in OUTCOMES[:4]},
                "модальный": mode if mode == "1" else f"{mode} ({r[mode]:.1%})",
            }
        )
    return pd.DataFrame(rows)


def solve_a(reps: int, seed: int, rho_s: float, target: float) -> tuple[float, dict]:
    """Бисекция по a до |P(C1) − target| ≤ 1 п.п.; шум общий для всех a (тот же сид)."""
    lo, hi = 0.0, 0.3
    for _ in range(20):
        a = (lo + hi) / 2
        r = run(reps, seed, a=a, rho_s=rho_s)
        if abs(r["C1"] - target) <= 0.01:
            break
        lo, hi = (a, hi) if r["C1"] < target else (lo, a)
    return a, r


def table4(reps: int) -> pd.DataFrame:
    rows = []
    for i, (name, rho_s) in enumerate(TABLE4):
        row = {"структура сигнала": name}
        for target in (0.5, 0.8):
            a, r = solve_a(reps, 37_400 + i, rho_s, target)
            row[f"{target:.0%}: a"] = f"{a:.4f}"
            row[f"{target:.0%}: IC нед. / AUC / IC дн.-экв."] = (
                f"{r['ic']:.3f} / {r['auc']:.3f} / {r['ic'] / np.sqrt(7):.3f}"
            )
            row[f"{target:.0%}: P(C1), исход 1, SR_D"] = (
                f"{r['C1']:.1%}, {r['1']:.1%}, {r['sr']:.2f}"
            )
        rows.append(row)
    return pd.DataFrame(rows)


# ════════════════════════════════════════════════════════════════
# Таблица 5: проверка вперёд
# ════════════════════════════════════════════════════════════════


def table5(paths: int = 20_000, weeks: int = 156) -> pd.DataFrame:
    """e-процесс — односторонняя полунормальная смесь, τ = 1/√52; x ~ SR/√52 + шум(1)."""
    tau2 = 1.0 / 52
    v = 1.0 + np.arange(1, weeks + 1) * tau2
    srs = (0.0, 0.5, 1.0, 1.5, 2.0)
    rows = []
    for tails in ("норм.", "t(4)"):
        rng = np.random.default_rng(37_500)
        hit20, hit65, fixed = [], [], []
        for sr in srs:
            shape = (paths, weeks)
            noise = rng.standard_normal(shape) if tails == "норм." else _student(rng, shape)
            x = sr / np.sqrt(52) + noise
            S = np.cumsum(x, 1)
            log_e = (
                np.log(2.0)
                - 0.5 * np.log(v)
                + tau2 * S**2 / (2 * v)
                + stats.norm.logcdf(np.sqrt(tau2) * S / np.sqrt(v))
            )
            hit20.append((log_e >= np.log(20)).any(1).mean())
            hit65.append((log_e >= np.log(65)).any(1).mean())
            fixed.append((x.mean(1) / (x.std(1, ddof=1) / np.sqrt(weeks)) > 1.645).mean())
        for label, vals in (
            ("E ≥ 20 (регистрируется)", hit20),
            ("E ≥ 65 (α 1.54%)", hit65),
            (f"фиксированный срок, t > 1.645 на {weeks}-й неделе", fixed),
        ):
            rows.append(
                {
                    "годовой Sharpe D_fast": f"{label}, {tails}",
                    **{f"{sr:.1f}": _pct(p) for sr, p in zip(srs, vals, strict=True)},
                }
            )
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reps", type=int, default=4000, help="прогонов на строку (README: 4000)")
    parser.add_argument("--table", type=int, choices=range(1, 6), help="только одна таблица")
    args = parser.parse_args()
    reps = args.reps
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(
        f"порог перебора: trial_threshold_sigma({TRIALS}) = {THR:.4f}; C2, C3: t > {T_C2}, "
        f"{T_C3}; P = {WEEKS} недель, B = {B_WEEKS}, P_post = {WEEKS - B_WEEKS}; "
        f"HAC {NW_LAGS} лагов"
    )
    print(
        f"веса v: {np.round(V, 4).tolist()} (Σ = {V.sum():.3f}); "
        f"недельная σ: {np.round(SIGMA_W, 3).tolist()}"
    )
    tables = {
        1: (f"Таблица 1 — размер (a = 0), {reps} прогонов на строку", lambda: table1(reps)),
        2: (f"Таблица 2 — мощность, {reps} прогонов на строку", lambda: table2(reps)),
        3: (f"Таблица 3 — особые сценарии, {reps} прогонов на строку", lambda: table3(reps)),
        4: (
            f"Таблица 4 — что нужно для мощности P(C1) 50% и 80% "
            f"(бисекция по a, {reps} прогонов, допуск 1 п.п.)",
            lambda: table4(reps),
        ),
        5: ("Таблица 5 — проверка вперёд: 156 недель, 20 000 путей", table5),
    }
    start = time.perf_counter()
    for k, (title, build) in tables.items():
        if args.table not in (None, k):
            continue
        t0 = time.perf_counter()
        frame = build()
        print(f"\n=== {title} ({time.perf_counter() - t0:.0f} с) ===")
        print(frame.to_string(index=False))
    print(f"\nвсего {time.perf_counter() - start:.0f} с")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
