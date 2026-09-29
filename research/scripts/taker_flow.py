"""Эксперимент B (попытка 34): дисбаланс taker-потока.

Спецификация — README, раздел «Эксперименты A и B: предрегистрация».

Сигнал TI7 — доля агрессивных покупок в долларовом обороте за последние 7
баров до t включительно:

    TI7 = Σ taker_buy_quote_volume / Σ quote_volume.

Гипотеза одна, со знаком: лонг верхний квинтиль TI7, шорт нижний (только
шортабельные). evaluate_net_alpha.run держит лонг в НИЖНЕЙ корзине, поэтому
в него подаётся −TI7; тест на синтетике закрепляет направление.

Издержки — evaluate_net_alpha.run без изменений (сравнимость с попытками
1–31), вселенная и фондирование — с исправлениями И1–И5 из experiment_common.

Прогон в два шага (README, «Один прогон»):
    python -m research.scripts.taker_flow --sanity   # без доходностей, печатает ρ
    python -m research.scripts.taker_flow            # доходности и вердикт

Выход: data/costs/taker_flow_weekly.csv.
Код возврата 1 при любом исходе, кроме «1. фактор есть» — это стоп-кран.
"""

import argparse
import sys

import numpy as np
import pandas as pd

from . import evaluate_net_alpha as ev
from . import experiment_common as ec
from . import factors as fx
from .common import N_BUCKETS, TAKER_FEE, annualized_sharpe, assign_buckets, tstat

OUT = ec.DATA_DIR / "costs" / "taker_flow_weekly.csv"

CAPITAL = 100_000.0
TAKER_WINDOW = 7
SIGNAL = "neg_ti7"  # −TI7: ev.run держит лонг в нижней корзине

# Перелицованный моментум: при |ρ(TI7, mom_7)| > 0.7 вердикт не выносится.
MAX_MOMENTUM_RHO = 0.7

SPOT_TAKER_FEE = 0.0010  # только для диагностики «длинная нога на споте»


def taker_imbalance(panel: pd.DataFrame, window: int = TAKER_WINDOW) -> pd.DataFrame:
    """TI7 по инструменту: окна считаются по символу, поэтому через разрыв
    номинала (И1) не проходят; последний бар окна — день t, известный на close t."""
    ordered = panel.sort_values(["symbol", "date"])
    grouped = ordered.groupby("symbol", sort=False)
    buy = grouped["taker_buy_quote_volume"].transform(
        lambda s: s.rolling(window, min_periods=window).sum()
    )
    total = grouped["quote_volume"].transform(lambda s: s.rolling(window, min_periods=window).sum())
    ti = buy / total.where(total > 0)
    return pd.DataFrame({"symbol": ordered["symbol"], "date": ordered["date"], "ti7": ti})


def attach_signal(data: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    """Строки, идущие в сортировку: есть TI7 и mom_7; −TI7 ранжирован внутри даты."""
    out = data.merge(taker_imbalance(panel), on=["symbol", "date"], how="left")
    out = out.dropna(subset=["ti7"]).copy()
    out[SIGNAL] = -out["ti7"]
    return fx.cross_sectional_rank(out, [SIGNAL])


def momentum_rho(rows: pd.DataFrame) -> float:
    """Среднее по датам коэффициента Спирмена TI7 и mom_7 на строках сортировки."""
    per_date = rows.groupby("date").apply(
        lambda g: g["ti7"].corr(g["mom_7"], method="spearman") if len(g) > 4 else np.nan,
        include_groups=False,
    )
    return float(per_date.mean())


def residual_signal(rows: pd.DataFrame) -> pd.Series:
    """TI7 без mom_7: остаток кросс-секционной регрессии рангов (диагностика)."""

    def resid(g: pd.DataFrame) -> pd.Series:
        y = g["ti7"].rank(pct=True)
        x = g["mom_7"].rank(pct=True)
        ok = y.notna() & x.notna()
        out = pd.Series(np.nan, index=g.index)
        if ok.sum() < 5:
            return out
        beta = np.polyfit(x[ok], y[ok], 1)
        out[ok] = y[ok] - np.polyval(beta, x[ok])
        return out

    parts = [resid(g) for _, g in rows.groupby("date", sort=False)]
    return pd.concat(parts).reindex(rows.index)


def spot_long_variant(rows: pd.DataFrame, weekly: pd.DataFrame, signal: str) -> pd.Series:
    """net, если длинная нога держится на споте: без фондирования, комиссия 0.10%."""
    table = assign_buckets(rows, signal)
    long_rows = table[table["bucket"] == 0]
    funding = long_rows.groupby("date")["funding_week"].mean().reindex(weekly.index).fillna(0.0)
    sets = {d: set(g["symbol"]) for d, g in long_rows.groupby("date")}
    rate = ev.turnover(sets).reindex(weekly.index).fillna(0.0)
    extra_fee = ev.TRADES_PER_REBALANCE * (SPOT_TAKER_FEE - TAKER_FEE) * rate
    return weekly["net"] + funding - extra_fee


def describe(name: str, weekly: pd.DataFrame) -> dict:
    return {**ev.describe(name, weekly), "t (правило)": f"{ec.verdict_t(weekly['net']):.2f}"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sanity", action="store_true", help="шаг 1: отчёт без доходностей")
    args = parser.parse_args()

    data, panel, perp, funding = ec.prepare_corrected(with_returns=not args.sanity)
    calendar = pd.DatetimeIndex(sorted(data["date"].unique()))
    ec.check_calendar(calendar)
    rows = attach_signal(data, panel)
    rho = momentum_rho(rows)
    missing = ec.missing_funding_weeks(rows, perp, funding)
    short_share = float(missing[rows["shortable"]].mean()) if rows["shortable"].any() else 0.0

    print("\n=== шаг 1: санитарный отчёт (без доходностей) ===")
    print(f"календарь: {calendar[0]:%Y-%m-%d} .. {calendar[-1]:%Y-%m-%d}, {len(calendar)} недель")
    per_date = rows.groupby("date").size().reindex(calendar).fillna(0)
    print(
        f"строк в сортировке: {len(rows):,}; на дату медиана {per_date.median():.0f}, "
        f"мин {per_date.min():.0f}; дат без сортировки: {int((per_date < N_BUCKETS).sum())}"
    )
    print(f"шортабельных (перп жив в день t): {rows['shortable'].mean():.1%}")
    print(
        f"шортабельных монето-недель без начисления в живой день: {short_share:.2%} "
        f"(порог поломки {ec.MAX_BROKEN_SHARE:.0%})"
    )
    print(
        f"TI7: медиана {rows['ti7'].median():.4f}, p1–p99 "
        f"{rows['ti7'].quantile(0.01):.4f}–{rows['ti7'].quantile(0.99):.4f}"
    )
    print(f"ρ(TI7, mom_7), среднее по датам Спирмена: {rho:.3f} (порог |ρ| > {MAX_MOMENTUM_RHO})")

    if not np.isfinite(rho):
        raise RuntimeError("ρ не посчитан — поломка, а не вердикт")
    if short_share > ec.MAX_BROKEN_SHARE:
        raise RuntimeError(
            f"поломка данных: {short_share:.2%} шортабельных монето-недель без начисления "
            f"— это не вердикт"
        )
    if abs(rho) > MAX_MOMENTUM_RHO:
        print("\nИСХОД 0: не новый фактор — перелицованный моментум; доходности не считаются")
        return 1
    if args.sanity:
        return 0

    if rows["ret"].isna().any():
        raise RuntimeError("строки сортировки без доходности после И2 — поломка")
    raw = ev.run(rows, SIGNAL, CAPITAL)
    empty = ec.missing_weeks(raw, calendar)
    weekly = ec.on_calendar(raw, calendar)
    net, gross = weekly["net"], weekly["gross"]
    thr = ec.verdict_threshold()
    t_net, t_gross = ec.verdict_t(net), ec.verdict_t(gross)
    sub = ec.subperiod_sharpe(net)
    outcome, label = ec.classify(t_net, t_gross, ec.subperiod_passes(sub))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    weekly.to_csv(OUT, encoding="utf-8")

    print(f"\n=== эксперимент B (попытка 34): {len(weekly)} недель, без позиции {empty} ===")
    print(pd.DataFrame([describe("TI7 long-short", weekly)]).to_string(index=False))
    print(
        f"t(net) = {t_net:.3f} (обычная {tstat(net):.3f}, HAC {ec.hac_tstat(net):.3f}), "
        f"t(gross) = {t_gross:.3f}, порог {thr:.4f} при N = {ec.TRIALS_AB}"
    )
    print(
        f"подпериод {ec.SUBPERIOD_START:%Y-%m-%d} .. {ec.SAMPLE_END:%Y-%m-%d}: Sharpe {sub:.3f} "
        f"(порог {ec.dw.MIN_OOS_SHARPE})"
    )
    print(f"\nИСХОД {outcome}: {label}")
    print(f"недельный ряд: {OUT}")

    try:
        diagnostics(rows, weekly, net, calendar, funding, panel)
    except Exception as exc:  # диагностика не может изменить вердикт и код возврата
        print(f"\nдиагностика не посчитана: {exc!r}")

    if outcome != "1":
        print("\nСТОП-КРАН: исход не «1», код возврата 1 (README, эксперимент B)")
        return 1
    return 0


def diagnostics(rows, weekly, net, calendar, funding, panel) -> None:
    print("\n=== диагностика (вердикт не меняет) ===")
    variants = [describe("TI7 long-short", weekly)]
    long_only = ec.on_calendar(ev.run(rows, SIGNAL, CAPITAL, long_only=True), calendar)
    variants.append(describe("long-only (верхний TI7)", long_only))
    resid = rows.assign(resid_ti7=-residual_signal(rows))
    resid = fx.cross_sectional_rank(resid.dropna(subset=["resid_ti7"]), ["resid_ti7"])
    variants.append(
        describe("TI7 без mom_7", ec.on_calendar(ev.run(resid, "resid_ti7", CAPITAL), calendar))
    )
    closed = rows.assign(funding_week=ec.forward_funding_closed_window(rows, funding))
    variants.append(
        describe(
            "окно фондирования t..t+6",
            ec.on_calendar(ev.run(closed, SIGNAL, CAPITAL), calendar),
        )
    )
    print(pd.DataFrame(variants).to_string(index=False))
    spot_net = spot_long_variant(rows, weekly, SIGNAL)
    print(
        f"длинная нога на споте: net {spot_net.mean():.3%}/нед, "
        f"Sharpe {annualized_sharpe(spot_net):.2f}, t {ec.verdict_t(spot_net):.2f}"
    )
    print("фазы рынка:")
    for line in ec.phase_report(net, panel):
        print(line)


if __name__ == "__main__":
    sys.exit(main())
