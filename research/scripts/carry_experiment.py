"""Эксперимент A (попытка 33): cash-and-carry с отбором по прогнозу фондирования.

Спецификация — README, раздел «Эксперименты A и B: предрегистрация». Здесь она
исполняется, а не придумывается: каждое правило ниже ссылается на строку
таблицы «Конструкция».

Пара — лонг спот + шорт USD-M перп той же монеты с плечом 1×: спот = номинал
шорта = обеспечение. Доход пары за неделю на единицу номинала:

    r_спот − r_перп + Σ_{d=t+1..t+7} ставка(d) × close_перп(d−1) / close_перп(t),

а на капитал пары (спот + обеспечение) — половина этого. Положительная ставка
означает, что лонги платят шортам, то есть для пары это доход. Фондирование
здесь — полезная нагрузка и входит в gross, в отличие от evaluate_net_alpha,
где оно издержка.

Отбор: на дату t допускаются монеты вселенной с И1–И2, у которых перп жив в
день t и жив с начислением в каждый из 30 дней t-29..t. Прогноз F — среднее
дневной суммы начислений за эти 30 дней. Держится верхний квинтиль F, равные
веса, знак F не фильтруется.

Прогон в два шага (README, «Один прогон»):
    python -m research.scripts.carry_experiment --sanity   # без доходностей
    python -m research.scripts.carry_experiment            # доходности и вердикт

Вход:  вселенная и панель через experiment_common (И1–И2), перпы и
       фондирование из fetch_perp_data (И3–И5), модель спреда.
Выход: data/costs/carry_weekly.csv.
Код возврата 1 при любом исходе, кроме «1. эффект есть» — это стоп-кран.
"""

import argparse
import sys
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import experiment_common as ec
from .build_universe import REDENOM_JUMP
from .common import DATA_DIR, annualized_sharpe, assign_buckets, tstat
from .evaluate_net_alpha import DEFAULT_RVOL, MAX_PARTICIPATION, SLIPPAGE_K

OUT = DATA_DIR / "costs" / "carry_weekly.csv"

CAPITAL = 100_000.0  # на ногу: спот, номинал шорта и обеспечение — по 100 000
FUNDING_WINDOW_DAYS = 30
HOLD_DAYS = 7

# Комиссии taker, Bybit VIP 0; не ниже Binance VIP 0 (0.10% и 0.05%).
FEE_SPOT = 0.0010
FEE_PERP = 0.00055

# Модель спреда откалибрована на котировках перпов; для спота — × 2.
SPOT_SPREAD_MULTIPLIER = 2.0
DELISTING_SPREAD_MULTIPLIER = 3.0

# Ликвидация шорта 1×: high ≥ close_перп(t) × (2 + Φ) / (1 + MMR).
MAINTENANCE_MARGIN = 0.10

BOTTOM_BUCKET = 0


# ════════════════════════════════════════════════════════════════
# Одна пара на одну неделю
# ════════════════════════════════════════════════════════════════


@dataclass
class PairWeek:
    """Итог пары за неделю, всё на единицу номинала."""

    r_spot: float = 0.0
    perp_leg: float = 0.0  # −r_перп или −1 при ликвидации
    funding: float = 0.0
    r_perp: float = 0.0
    liquidated: bool = False
    unit_break: bool = False
    d_star: int = HOLD_DAYS
    spot_exit: int = HOLD_DAYS
    spot_closed_early: bool = False
    perp_closed_early: bool = False
    spot_died: bool = False
    perp_died: bool = False
    held_days: int = 0
    missing_price_days: int = 0
    missing_funding_days: int = 0

    @property
    def basis(self) -> float:
        return self.r_spot + self.perp_leg

    @property
    def total(self) -> float:
        return self.r_spot + self.perp_leg + self.funding


def _last_finite(values: np.ndarray, upto: int) -> float:
    window = values[: upto + 1]
    finite = np.flatnonzero(np.isfinite(window))
    return float(window[finite[-1]]) if finite.size else float("nan")


def simulate_pair(
    spot: np.ndarray,
    perp: np.ndarray,
    perp_high: np.ndarray,
    alive: np.ndarray,
    rate: np.ndarray,
    spot_end: int,
    perp_end: int,
) -> PairWeek:
    """Пара от close дня t (индекс 0) до close t+7 (индекс 7).

    spot, perp, perp_high — цены по дням (NaN, где бара нет или перп не жив);
    rate — начисление дня (NaN, где его нет); alive — перп жив в этот день;
    spot_end и perp_end — индекс последнего бара ноги, если она умирает внутри
    окна, иначе 7. Строки README: «выход раньше t+7», «ликвидация», «gross»,
    «разрыв единиц перпа».
    """
    out = PairWeek()
    d_star = min(spot_end, perp_end, HOLD_DAYS)
    out.d_star = d_star
    s0, p0 = spot[0], perp[0]

    both = np.isfinite(spot[: d_star + 1]) & np.isfinite(perp[: d_star + 1])
    ratio = perp[: d_star + 1][both] / spot[: d_star + 1][both]
    if ratio.size and ((ratio > REDENOM_JUMP).any() or (ratio < 1.0 / REDENOM_JUMP).any()):
        out.unit_break = True
        return out

    phi = 0.0
    liquidated_on = None
    for d in range(1, d_star + 1):
        out.held_days += 1
        if not alive[d]:
            out.missing_price_days += 1
            continue
        scale = _last_finite(perp, d - 1) / p0
        threshold = p0 * (2.0 + phi) / (1.0 + MAINTENANCE_MARGIN)
        accrual = rate[d] * scale if np.isfinite(rate[d]) else 0.0
        if not np.isfinite(rate[d]):
            out.missing_funding_days += 1
        if perp_high[d] >= threshold:
            liquidated_on = d
            out.funding += min(0.0, accrual)
            break
        out.funding += accrual
        phi += accrual

    if liquidated_on is not None:
        out.liquidated = True
        out.perp_leg = -1.0
        out.spot_exit = min(spot_end, HOLD_DAYS)
        out.r_spot = _last_finite(spot, out.spot_exit) / s0 - 1.0
        out.spot_closed_early = out.spot_exit < HOLD_DAYS
        out.spot_died = spot_end < HOLD_DAYS
        return out

    out.spot_exit = d_star
    out.r_spot = _last_finite(spot, d_star) / s0 - 1.0
    out.r_perp = _last_finite(perp, d_star) / p0 - 1.0
    out.perp_leg = -out.r_perp
    early = d_star < HOLD_DAYS
    out.spot_closed_early = early
    out.perp_closed_early = early
    out.spot_died = spot_end == d_star and early
    out.perp_died = perp_end == d_star and early
    return out


# ════════════════════════════════════════════════════════════════
# Данные: дневные матрицы и допуск к отбору
# ════════════════════════════════════════════════════════════════


@dataclass
class Market:
    """Дневные матрицы (дни × инструменты) и индексы для быстрого доступа."""

    days: pd.DatetimeIndex
    spot: pd.DataFrame
    perp: pd.DataFrame
    perp_high: pd.DataFrame
    alive: pd.DataFrame
    rate: pd.DataFrame
    spot_last: pd.Series
    perp_last: pd.DataFrame  # последний живой день контракта на каждую дату
    day_pos: dict = field(default_factory=dict)


def build_market(panel: pd.DataFrame, perp: pd.DataFrame, funding: pd.DataFrame) -> Market:
    days = pd.date_range(
        min(panel["date"].min(), perp["date"].min()),
        max(panel["date"].max(), perp["date"].max()),
        freq="D",
    )
    spot = panel.pivot_table(index="date", columns="symbol", values="close").reindex(days)
    living = perp[perp["alive"]]
    perp_close = living.pivot_table(index="date", columns="symbol", values="close").reindex(days)
    perp_high = living.pivot_table(index="date", columns="symbol", values="high").reindex(days)
    alive = perp_close.notna()
    rate = funding.pivot_table(index="date", columns="symbol", values="funding_daily").reindex(days)
    rate = rate.reindex(columns=perp_close.columns)
    contract_last = living.groupby("perp")["date"].max()
    last = perp.assign(last=perp["perp"].map(contract_last))
    perp_last = last.pivot_table(index="date", columns="symbol", values="last", aggfunc="max")
    perp_last = perp_last.reindex(days)
    market = Market(
        days=days,
        spot=spot,
        perp=perp_close,
        perp_high=perp_high,
        alive=alive,
        rate=rate,
        spot_last=panel.groupby("symbol")["date"].max(),
        perp_last=perp_last,
    )
    market.day_pos = {d: i for i, d in enumerate(days)}
    return market


def eligible_rows(data: pd.DataFrame, market: Market) -> pd.DataFrame:
    """Строки вселенной, допущенные к отбору A, с прогнозом F.

    Перп жив в день t и жив с начислением в каждый из 30 дней t-29..t;
    F — среднее дневной суммы начислений за эти дни. Пропусков в окне нет по
    построению, поэтому нулём ничего не заполняется.
    """
    good = market.alive & market.rate.notna()
    full = good.astype(float).rolling(FUNDING_WINDOW_DAYS, min_periods=FUNDING_WINDOW_DAYS).sum()
    mean = market.rate.rolling(FUNDING_WINDOW_DAYS, min_periods=FUNDING_WINDOW_DAYS).mean()
    ok_long = full.stack().rename("n_good").reset_index()
    ok_long.columns = ["date", "base", "n_good"]
    f_long = mean.stack().rename("F").reset_index()
    f_long.columns = ["date", "base", "F"]
    rows = data[data["shortable"]].merge(ok_long, on=["date", "base"], how="left")
    rows = rows[rows["n_good"] == FUNDING_WINDOW_DAYS]
    rows = rows.merge(f_long, on=["date", "base"], how="left")
    return rows.dropna(subset=["F"]).reset_index(drop=True)


def realized_funding(rows: pd.DataFrame, market: Market) -> pd.Series:
    """Сумма начислений за t+1..t+7 в дни жизни перпа — только для IC прогноза."""
    total = market.rate.fillna(0.0).rolling(HOLD_DAYS, min_periods=1).sum().shift(-HOLD_DAYS)
    long = total.stack().rename("realized").reset_index()
    long.columns = ["date", "base", "realized"]
    return rows.merge(long, on=["date", "base"], how="left")["realized"]


def pair_inputs(market: Market, symbol: str, base: str, t: pd.Timestamp) -> tuple:
    i = market.day_pos[t]
    sl = slice(i, i + HOLD_DAYS + 1)
    spot = market.spot[symbol].to_numpy()[sl]
    perp = market.perp[base].to_numpy()[sl]
    high = market.perp_high[base].to_numpy()[sl]
    alive = market.alive[base].to_numpy()[sl]
    rate = market.rate[base].to_numpy()[sl]
    spot_last = market.spot_last[symbol]
    spot_end = min(HOLD_DAYS, (spot_last - t).days)
    perp_last = market.perp_last[base].iloc[i]
    perp_end = HOLD_DAYS if pd.isna(perp_last) else min(HOLD_DAYS, (perp_last - t).days)
    return spot, perp, high, alive, rate, spot_end, perp_end


# ════════════════════════════════════════════════════════════════
# Портфель: объёмы сделок по весам, издержки, недельный ряд
# ════════════════════════════════════════════════════════════════


def unit_costs(row: dict, position: float) -> tuple[dict, dict]:
    """Стоимость единицы объёма сделки на ноге спота и перпа, по статьям."""
    adv = max(float(row["adv_raw"]), 1.0) if np.isfinite(row["adv_raw"]) else 1.0
    rvol = float(row["rvol_raw"]) if np.isfinite(row["rvol_raw"]) else DEFAULT_RVOL
    slip = SLIPPAGE_K * rvol * np.sqrt(min(position / adv, MAX_PARTICIPATION))
    spread = float(row["spread"])
    spot = {"fee": FEE_SPOT, "spread": SPOT_SPREAD_MULTIPLIER * spread / 2.0, "slippage": slip}
    perp = {"fee": FEE_PERP, "spread": spread / 2.0, "slippage": slip}
    return spot, perp


def _charge(book: dict, rates: dict, volume: float) -> None:
    for item, rate in rates.items():
        book[item] += rate * volume


def run_portfolio(
    rows: pd.DataFrame,
    selected: pd.DataFrame,
    market: Market,
    calendar: pd.DatetimeIndex,
) -> tuple[pd.DataFrame, dict]:
    """Недельный ряд портфеля пар и счётчики.

    rows — все допущенные строки (нужны параметры издержек выбывающих монет);
    selected — выбранные пары по датам. Объём сделки на ребалансе — разница
    между целевой позицией и позицией прошлой недели после движения цены
    (README, строка «объём сделок»).
    """
    params = {(r["date"], r["symbol"]): r for r in rows.to_dict("records")}
    by_date = {d: g.to_dict("records") for d, g in selected.groupby("date")}
    state: dict[str, dict] = {}
    counters = {
        "пар-недель": 0,
        "ликвидаций": 0,
        "досрочных выходов": 0,
        "разрывов единиц": 0,
        "удерживаемых пар-дней": 0,
        "дней без цены перпа": 0,
        "дней без начисления": 0,
    }
    unit_breaks = []
    records = []
    for t in calendar:
        chosen = by_date.get(t, [])
        n = len(chosen)
        target = CAPITAL / n if n else 0.0
        book = {
            "gross": 0.0,
            "basis": 0.0,
            "funding": 0.0,
            "fee": 0.0,
            "spread": 0.0,
            "slippage": 0.0,
            "delisting": 0.0,
        }

        # Ребаланс: вход, выход, выравнивание весов и возврат к 1:1:1.
        wanted = {pair["symbol"] for pair in chosen}
        for symbol in sorted(set(state) | wanted):
            held = state.get(symbol, {"spot": 0.0, "perp": 0.0, "row": None})
            # Выбывающая монета может выпасть и из вселенной: тогда издержки
            # считаются по её параметрам на прошлом ребалансе.
            row = params.get((t, symbol), held["row"])
            goal = target if symbol in wanted else 0.0
            spot_rates, perp_rates = unit_costs(row, max(goal, held["spot"], held["perp"]))
            _charge(book, spot_rates, abs(goal - held["spot"]))
            _charge(book, perp_rates, abs(goal - held["perp"]))
        state = {}

        for row in chosen:
            symbol = row["symbol"]
            counters["пар-недель"] += 1
            spot, perp, high, alive, rate, spot_end, perp_end = pair_inputs(
                market, symbol, row["base"], t
            )
            week = simulate_pair(spot, perp, high, alive, rate, spot_end, perp_end)
            spot_rates, perp_rates = unit_costs(row, target)
            if week.unit_break:
                counters["разрывов единиц"] += 1
                unit_breaks.append(f"{symbol} {t:%Y-%m-%d}")
                counters["удерживаемых пар-дней"] += HOLD_DAYS
                counters["дней без цены перпа"] += HOLD_DAYS
                # Пара выходит из расчёта этой недели: закрытие по цене входа.
                _charge(book, spot_rates, target)
                _charge(book, perp_rates, target)
                continue
            counters["удерживаемых пар-дней"] += week.held_days
            counters["дней без цены перпа"] += week.missing_price_days
            counters["дней без начисления"] += week.missing_funding_days
            counters["ликвидаций"] += week.liquidated
            counters["досрочных выходов"] += week.d_star < HOLD_DAYS

            book["gross"] += target * week.total
            book["basis"] += target * week.basis
            book["funding"] += target * week.funding

            spot_value = target * (1.0 + week.r_spot)
            perp_value = 0.0 if week.liquidated else target * (1.0 + week.r_perp)
            if week.spot_closed_early:
                _charge(book, spot_rates, spot_value)
                spot_value = 0.0
            if week.perp_closed_early:
                _charge(book, perp_rates, perp_value)
                perp_value = 0.0
            spread = float(row["spread"])
            if week.spot_died:
                book["delisting"] += (
                    DELISTING_SPREAD_MULTIPLIER * SPOT_SPREAD_MULTIPLIER * spread * target
                )
            if week.perp_died:
                book["delisting"] += DELISTING_SPREAD_MULTIPLIER * spread * target
            if spot_value or perp_value:
                state[symbol] = {"spot": spot_value, "perp": perp_value, "row": row}

        costs = book["fee"] + book["spread"] + book["slippage"] + book["delisting"]
        capital = 2.0 * CAPITAL
        records.append(
            {
                "date": t,
                "n": n,
                "gross": book["gross"] / capital,
                "basis": book["basis"] / capital,
                "funding": book["funding"] / capital,
                "fee": book["fee"] / capital,
                "spread": book["spread"] / capital,
                "slippage": book["slippage"] / capital,
                "delisting": book["delisting"] / capital,
                "net": (book["gross"] - costs) / capital,
            }
        )
    counters["разрывы единиц поимённо"] = unit_breaks
    return pd.DataFrame(records).set_index("date"), counters


# ════════════════════════════════════════════════════════════════
# Отбор
# ════════════════════════════════════════════════════════════════


def select(rows: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Отбор пар: 'top' — вердикт; остальное — диагностика.

    Верхняя корзина — НАИБОЛЬШАЯ корзина даты, а не номер 4: у многих монет
    F ровно 0.0003 (ставка по умолчанию), qcut с duplicates='drop' тогда
    схлопывает границы, и корзин на дате становится меньше пяти (2024-02-05:
    58 из 221 монеты на одной ставке, номера 0..3). Найдено на шаге 1 прогона.
    """
    if rule == "all":
        return rows
    ranked = assign_buckets(rows, "F")
    top = ranked["bucket"] == ranked.groupby("date")["bucket"].transform("max")
    if rule == "top":
        return ranked[top]
    if rule == "bottom":
        return ranked[ranked["bucket"] == BOTTOM_BUCKET]
    if rule == "top_positive":
        return ranked[top & (ranked["F"] > 0)]
    raise ValueError(rule)


def broken_share(counters: dict) -> float:
    held = counters["удерживаемых пар-дней"]
    bad = counters["дней без цены перпа"] + counters["дней без начисления"]
    return bad / held if held else 0.0


def information_coefficient(rows: pd.DataFrame, market: Market) -> tuple[float, float]:
    rows = rows.assign(realized=realized_funding(rows, market))
    per_date = rows.groupby("date").apply(
        lambda g: g["F"].corr(g["realized"], method="spearman") if len(g) > 4 else np.nan,
        include_groups=False,
    )
    return float(per_date.mean()), tstat(per_date)


def describe(name: str, weekly: pd.DataFrame) -> dict:
    net = weekly["net"]
    return {
        "вариант": name,
        "недель": len(weekly),
        "пар/нед": f"{weekly['n'].mean():.1f}",
        "gross/нед": f"{weekly['gross'].mean():.3%}",
        "базис": f"{weekly['basis'].mean():.3%}",
        "фондир.": f"{weekly['funding'].mean():.3%}",
        "издержки": f"{-(weekly['gross'] - net).mean():.3%}",
        "net/нед": f"{net.mean():.3%}",
        "Sharpe": f"{annualized_sharpe(net):.2f}",
        "t": f"{ec.verdict_t(net):.2f}",
    }


# ════════════════════════════════════════════════════════════════
# main
# ════════════════════════════════════════════════════════════════


def sanity(rows: pd.DataFrame, top: pd.DataFrame, counters: dict, calendar) -> None:
    per_date = rows.groupby("date").size().reindex(calendar).fillna(0)
    chosen = top.groupby("date").size().reindex(calendar).fillna(0)
    print("\n=== шаг 1: санитарный отчёт (без доходностей) ===")
    print(
        f"допущено пар на дату: медиана {per_date.median():.0f}, мин {per_date.min():.0f}, "
        f"макс {per_date.max():.0f}; дат без допущенных: {int((per_date == 0).sum())}"
    )
    first = per_date[per_date > 0].index.min()
    print(f"первая дата с допущенными парами: {first:%Y-%m-%d}")
    print(
        f"в верхнем квинтиле на дату: медиана {chosen.median():.0f}, мин {chosen.min():.0f}; "
        f"дат без позиции: {int((chosen == 0).sum())}"
    )
    for key, value in counters.items():
        if key != "разрывы единиц поимённо":
            print(f"  {key}: {value:,}")
    if counters["разрывы единиц поимённо"]:
        print(f"  разрывы единиц: {', '.join(counters['разрывы единиц поимённо'])}")
    print(
        f"доля пар-дней без цены перпа или начисления: {broken_share(counters):.3%} "
        f"(порог поломки {ec.MAX_BROKEN_SHARE:.0%})"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sanity", action="store_true", help="шаг 1: отчёт без доходностей")
    args = parser.parse_args()

    data, panel, perp, funding = ec.prepare_corrected(with_returns=False)
    market = build_market(panel, perp, funding)
    calendar = pd.DatetimeIndex(sorted(data["date"].unique()))
    rows = eligible_rows(data, market)
    top = select(rows, "top")

    weekly, counters = run_portfolio(rows, top, market, calendar)
    if args.sanity:
        sanity(rows, top, counters, calendar)
        return 0

    share = broken_share(counters)
    if share > ec.MAX_BROKEN_SHARE:
        raise RuntimeError(
            f"поломка данных: {share:.2%} удерживаемых пар-дней без цены перпа или "
            f"начисления при допуске {ec.MAX_BROKEN_SHARE:.0%} — это не вердикт"
        )

    weekly = ec.on_calendar(weekly, calendar)
    net, gross = weekly["net"], weekly["gross"]
    thr = ec.verdict_threshold()
    t_net, t_gross = ec.verdict_t(net), ec.verdict_t(gross)
    sub = ec.subperiod_sharpe(net)
    sub_ok = ec.subperiod_passes(sub)
    tail = ec.tail_ok(net)
    outcome, label = ec.classify(t_net, t_gross, sub_ok, tail)

    print(f"\n=== эксперимент A (попытка 33): {len(weekly)} недель ===")
    print(pd.DataFrame([describe("верхний квинтиль F", weekly)]).to_string(index=False))
    print(
        f"\nстатьи издержек, % в неделю: комиссии {weekly['fee'].mean():.3%}, "
        f"спред {weekly['spread'].mean():.3%}, проскальзывание {weekly['slippage'].mean():.3%}, "
        f"делистинг {weekly['delisting'].mean():.3%}"
    )
    print(
        f"t(net) = {t_net:.2f} (обычная {tstat(net):.2f}, HAC {ec.hac_tstat(net):.2f}), "
        f"t(gross) = {t_gross:.2f}, порог {thr:.3f} при N = {ec.TRIALS_AB}"
    )
    print(
        f"подпериод с {ec.SUBPERIOD_START:%Y-%m-%d}: Sharpe {sub:.2f} (порог {ec.dw.MIN_OOS_SHARPE})"
    )
    print(
        f"хвост: просадка суммы {ec.max_drawdown_of_sum(net):.2%} против "
        f"52 × среднего {52 * net.mean():.2%} — {'пройдено' if tail else 'провалено'}"
    )
    print(
        f"ликвидаций {counters['ликвидаций']}, досрочных выходов {counters['досрочных выходов']}, "
        f"разрывов единиц {counters['разрывов единиц']}"
    )
    print(f"\nИСХОД {outcome}: {label}")

    print("\n=== диагностика (вердикт не меняет) ===")
    ic, ic_t = information_coefficient(rows, market)
    print(f"информационный коэффициент F: {ic:.3f} (t {ic_t:.2f})")
    variants = [describe("верхний квинтиль F", weekly)]
    for rule, name in (
        ("all", "все допущенные"),
        ("bottom", "нижний квинтиль"),
        ("top_positive", "верхний ∩ F > 0"),
    ):
        alt, _ = run_portfolio(rows, select(rows, rule), market, calendar)
        variants.append(describe(name, ec.on_calendar(alt, calendar)))
    print(pd.DataFrame(variants).to_string(index=False))
    print("фазы рынка:")
    for line in ec.phase_report(net, panel):
        print(line)
    acf = [net.autocorr(lag) for lag in range(1, 5)]
    print("автокорреляция net, лаги 1–4: " + ", ".join(f"{a:.2f}" for a in acf))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    weekly.to_csv(OUT, encoding="utf-8")
    print(f"\nнедельный ряд: {OUT}")

    if outcome != "1":
        print("\nСТОП-КРАН: исход не «1», код возврата 1 (README, эксперимент A)")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
