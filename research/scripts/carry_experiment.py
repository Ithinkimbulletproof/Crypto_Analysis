"""Эксперимент A (попытка 33): cash-and-carry с отбором по прогнозу фондирования.

Спецификация — README, раздел «Эксперименты A и B: предрегистрация», с
уточнениями шага 1. Здесь она исполняется, а не придумывается: каждое правило
ниже ссылается на строку таблицы «Конструкция».

Пара — лонг спот + шорт USD-M перп той же монеты с плечом 1×: спот = номинал
шорта = обеспечение. Доход пары за неделю на единицу номинала:

    r_спот − r_перп + Σ_{d=t+1..t+7} ставка(d) × close_перп(d−1) / close_перп(t),

а на капитал пары (спот + обеспечение) — половина этого. Положительная ставка
означает, что лонги платят шортам, то есть для пары это доход. Фондирование
здесь — полезная нагрузка и входит в gross, в отличие от evaluate_net_alpha,
где оно издержка.

Отбор: на дату t допускаются монеты вселенной с И1–И2, у которых перп жив в
день t, жив с начислением в каждый из 30 дней t-29..t и не умирает в сам день
t. Прогноз F — среднее дневной суммы начислений за эти 30 дней. Держится
верхняя корзина F, равные веса, знак F не фильтруется.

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
    perp_leg: float = 0.0  # −r_перп; при ликвидации — весь счёт перпа
    funding: float = 0.0
    r_perp: float = 0.0
    liquidated: bool = False
    broken: str = ""  # причина исключения пары-недели как поломки данных
    d_star: int = HOLD_DAYS
    spot_exit: int = HOLD_DAYS
    spot_closed: bool = False  # спот продан внутри недели t
    perp_closed: bool = False  # перп откуплен внутри недели t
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


def _unit_break(spot: np.ndarray, perp: np.ndarray, alive: np.ndarray, d_star: int) -> bool:
    """Разрыв единиц: перп/спот вне [1/5, 5] И в окне есть пропуск торгов.

    Смена единиц всегда идёт через остановку торгов (как у redenomination_breaks);
    без пропуска такое отношение — настоящий разлёт базиса (крах Terra
    2022-05-12: перп 0.0080 при споте 0.00032), и исключать его нельзя.
    """
    span = slice(0, d_star + 1)
    both = np.isfinite(spot[span]) & np.isfinite(perp[span])
    ratio = perp[span][both] / spot[span][both]
    outside = ratio.size and ((ratio > REDENOM_JUMP).any() or (ratio < 1.0 / REDENOM_JUMP).any())
    paused = (~np.isfinite(spot[1 : d_star + 1])).any() or (~alive[1 : d_star + 1]).any()
    return bool(outside and paused)


def simulate_pair(
    spot: np.ndarray,
    perp: np.ndarray,
    perp_high: np.ndarray,
    alive: np.ndarray,
    rate: np.ndarray,
    spot_end: int,
    perp_end: int,
    spot_dies: bool = False,
    perp_dies: bool = False,
) -> PairWeek:
    """Пара от close дня t (индекс 0) до close t+7 (индекс 7).

    spot, perp, perp_high — цены по дням (NaN, где бара нет или перп не жив);
    rate — начисление дня (NaN, где его нет); alive — перп жив в этот день;
    spot_end и perp_end — индекс последнего бара ноги в окне (7, если нога
    переживает окно); spot_dies и perp_dies — нога умирает в окне (t, t+7],
    ВКЛЮЧАЯ t+7 (И2). Строки README: «выход раньше t+7», «ликвидация»,
    «gross», «разрыв единиц перпа».
    """
    out = PairWeek()
    d_star = min(spot_end, perp_end, HOLD_DAYS)
    out.d_star = d_star
    s0, p0 = spot[0], perp[0]

    if _unit_break(spot, perp, alive, d_star):
        out.broken = "разрыв единиц"
        return out

    phi = 0.0
    liquidated = False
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
            liquidated = True
            out.funding += min(0.0, accrual)
            break
        out.funding += accrual
        phi += accrual

    if liquidated:
        # Ликвидация обнуляет счёт перпа целиком: обеспечение вместе с
        # накопленным на нём фондированием. Доход пары = r_спот − 1;
        # фондирование показывается отдельной статьёй, поэтому оно же и
        # вычитается из перповой ноги.
        out.liquidated = True
        out.perp_leg = -1.0 - out.funding
        out.spot_exit = min(spot_end, HOLD_DAYS)
        if not np.isfinite(spot[out.spot_exit]):
            out.broken = "нет цены спота на выходе"
            return out
        out.r_spot = spot[out.spot_exit] / s0 - 1.0
        out.spot_died = spot_dies
        out.spot_closed = out.spot_exit < HOLD_DAYS or spot_dies
        return out

    # Выход обеих ног по close дня d*: цена обязана быть именно этого дня,
    # «последняя известная» перпа при свежем споте — это непокрытый спот.
    if not (np.isfinite(spot[d_star]) and np.isfinite(perp[d_star])):
        out.broken = "нет цены на выходе"
        return out
    out.spot_exit = d_star
    out.r_spot = spot[d_star] / s0 - 1.0
    out.r_perp = perp[d_star] / p0 - 1.0
    out.perp_leg = -out.r_perp
    out.spot_died = spot_dies and spot_end == d_star
    out.perp_died = perp_dies and perp_end == d_star
    closed = d_star < HOLD_DAYS or out.spot_died or out.perp_died
    out.spot_closed = closed
    out.perp_closed = closed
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
    perp_last: pd.DataFrame  # конец текущего периода жизни перпа на каждую живую дату
    panel_end: pd.Timestamp
    day_pos: dict = field(default_factory=dict)


def alive_run_end(perp: pd.DataFrame) -> pd.Series:
    """Для каждого живого бара — последний день его периода жизни.

    Период жизни контракта кончается там, где за живым баром следует пауза
    дольше недели удержания: так распознаётся делистинг перпа, который потом
    вернули под тем же символом (SLPUSDT 2024-05-15, LITUSDT 2025-01-31).
    Короткая дыра внутри жизни остаётся пропуском цены, а не смертью.
    """
    living = perp[perp["alive"]].sort_values(["perp", "date"])
    gap = living.groupby("perp")["date"].diff().dt.days
    run = (gap.isna() | (gap > HOLD_DAYS)).astype(int).groupby(living["perp"]).cumsum()
    return living.groupby([living["perp"], run])["date"].transform("max")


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
    ends = living.assign(last=alive_run_end(perp))
    perp_last = ends.pivot_table(index="date", columns="symbol", values="last", aggfunc="max")
    market = Market(
        days=days,
        spot=spot,
        perp=perp_close,
        perp_high=perp_high,
        alive=alive,
        rate=rate,
        spot_last=panel.groupby("symbol")["date"].max(),
        perp_last=perp_last.reindex(days),
        panel_end=max(panel["date"].max(), perp["date"].max()),
    )
    market.day_pos = {d: i for i, d in enumerate(days)}
    return market


def eligible_rows(data: pd.DataFrame, market: Market) -> tuple[pd.DataFrame, dict]:
    """Строки вселенной, допущенные к отбору A, с прогнозом F, и счётчики отсева.

    Перп жив в день t и жив с начислением в каждый из 30 дней t-29..t; F —
    среднее дневной суммы начислений за эти дни, пропусков в окне нет по
    построению. Перп, чей период жизни кончается в сам день t, не допускается:
    торги остановлены внутри дня, вход по close t невозможен — то же
    основание, что у И2 для спота (уточнение шага 1).
    """
    good = market.alive & market.rate.notna()
    full = good.astype(float).rolling(FUNDING_WINDOW_DAYS, min_periods=FUNDING_WINDOW_DAYS).sum()
    mean = market.rate.rolling(FUNDING_WINDOW_DAYS, min_periods=FUNDING_WINDOW_DAYS).mean()
    last = market.perp_last

    def long(frame: pd.DataFrame, name: str) -> pd.DataFrame:
        out = frame.stack().rename(name).reset_index()
        out.columns = ["date", "base", name]
        return out

    shortable = data[data["shortable"]]
    rows = shortable.merge(long(full, "n_good"), on=["date", "base"], how="left")
    rows = rows[rows["n_good"] == FUNDING_WINDOW_DAYS]
    rows = rows.merge(long(mean, "F"), on=["date", "base"], how="left")
    rows = rows.merge(long(last, "perp_last"), on=["date", "base"], how="left")
    dies_at_entry = rows["perp_last"] == rows["date"]
    counts = {
        "шортабельных строк": len(shortable),
        "без полного окна 30 дней": len(shortable) - int(dies_at_entry.size),
        "перп умирает в день t": int(dies_at_entry.sum()),
    }
    rows = rows[~dies_at_entry].dropna(subset=["F"]).reset_index(drop=True)
    return rows, counts


def realized_funding(rows: pd.DataFrame, market: Market) -> pd.Series:
    """Сумма начислений за t+1..t+7 в дни жизни перпа — только для IC прогноза."""
    total = market.rate.fillna(0.0).rolling(HOLD_DAYS, min_periods=1).sum().shift(-HOLD_DAYS)
    long = total.stack().rename("realized").reset_index()
    long.columns = ["date", "base", "realized"]
    return rows.merge(long, on=["date", "base"], how="left")["realized"]


def pair_inputs(market: Market, symbol: str, base: str, t: pd.Timestamp) -> tuple:
    """Дневные ряды пары на [t, t+7] и то, умирает ли каждая нога в окне."""
    i = market.day_pos[t]
    sl = slice(i, i + HOLD_DAYS + 1)
    spot = market.spot[symbol].to_numpy()[sl]
    perp = market.perp[base].to_numpy()[sl]
    high = market.perp_high[base].to_numpy()[sl]
    alive = market.alive[base].to_numpy()[sl]
    rate = market.rate[base].to_numpy()[sl]
    horizon = t + pd.Timedelta(days=HOLD_DAYS)

    spot_last = market.spot_last[symbol]
    spot_end = min(HOLD_DAYS, (spot_last - t).days)
    spot_dies = bool(spot_last <= horizon and spot_last < market.panel_end)

    perp_last = market.perp_last[base].iloc[i]
    perp_end = min(HOLD_DAYS, (perp_last - t).days)
    perp_dies = bool(perp_last <= horizon and perp_last < market.panel_end)
    return spot, perp, high, alive, rate, spot_end, perp_end, spot_dies, perp_dies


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


def _empty_book() -> dict:
    return {
        "gross": 0.0,
        "basis": 0.0,
        "funding": 0.0,
        "fee": 0.0,
        "spread": 0.0,
        "slippage": 0.0,
        "delisting": 0.0,
    }


def _record(t: pd.Timestamp, n: int, book: dict) -> dict:
    capital = 2.0 * CAPITAL
    costs = book["fee"] + book["spread"] + book["slippage"] + book["delisting"]
    out = {"date": t, "n": n}
    out.update({key: value / capital for key, value in book.items()})
    out["net"] = (book["gross"] - costs) / capital
    return out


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
    (README, строка «объём сделок»). Пара-неделя с поломкой данных (разрыв
    единиц, нет цены на выходе) исключается ДО расчёта весов и печатается.
    Позиции, открытые на последнем ребалансе, закрываются в его же неделе.
    """
    params = {(r["date"], r["symbol"]): r for r in rows.to_dict("records")}
    by_date = {d: g.to_dict("records") for d, g in selected.groupby("date")}
    state: dict[str, dict] = {}
    counters = {
        "пар-недель": 0,
        "ликвидаций": 0,
        "досрочных выходов": 0,
        "делистингов спота": 0,
        "делистингов перпа": 0,
        "исключено как поломка": 0,
        "удерживаемых пар-дней": 0,
        "дней без цены перпа": 0,
        "дней без начисления": 0,
    }
    named: dict[str, list[str]] = {"поломки": [], "досрочные выходы": []}
    records = []
    for t in calendar:
        valid = []
        for row in by_date.get(t, []):
            week = simulate_pair(*pair_inputs(market, row["symbol"], row["base"], t))
            if week.broken:
                counters["исключено как поломка"] += 1
                named["поломки"].append(f"{row['symbol']} {t:%Y-%m-%d} ({week.broken})")
                continue
            valid.append((row, week))
        n = len(valid)
        target = CAPITAL / n if n else 0.0
        book = _empty_book()

        # Ребаланс: вход, выход, выравнивание весов и возврат к 1:1:1.
        wanted = {row["symbol"] for row, _ in valid}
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

        for row, week in valid:
            symbol = row["symbol"]
            counters["пар-недель"] += 1
            counters["удерживаемых пар-дней"] += week.held_days
            counters["дней без цены перпа"] += week.missing_price_days
            counters["дней без начисления"] += week.missing_funding_days
            counters["ликвидаций"] += week.liquidated
            counters["делистингов спота"] += week.spot_died
            counters["делистингов перпа"] += week.perp_died
            if week.d_star < HOLD_DAYS:
                counters["досрочных выходов"] += 1
                named["досрочные выходы"].append(f"{symbol} {t:%Y-%m-%d} d*={week.d_star}")

            book["gross"] += target * week.total
            book["basis"] += target * week.basis
            book["funding"] += target * week.funding

            spot_rates, perp_rates = unit_costs(row, target)
            spot_value = target * (1.0 + week.r_spot)
            perp_value = 0.0 if week.liquidated else target * (1.0 + week.r_perp)
            if week.spot_closed:
                _charge(book, spot_rates, spot_value)
                spot_value = 0.0
            if week.perp_closed:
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

        if t == calendar[-1]:
            # Конец выборки: открытые позиции закрываются, иначе последний
            # выход остался бы неоплаченным.
            for held in state.values():
                spot_rates, perp_rates = unit_costs(held["row"], max(held["spot"], held["perp"]))
                _charge(book, spot_rates, held["spot"])
                _charge(book, perp_rates, held["perp"])
            state = {}
        records.append(_record(t, n, book))
    counters["поимённо"] = named
    return pd.DataFrame(records).set_index("date"), counters


# ════════════════════════════════════════════════════════════════
# Отбор и диагностика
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
    """Доля пар-дней без цены перпа или начисления; исключённая пара-неделя — 7 дней."""
    broken_days = HOLD_DAYS * counters["исключено как поломка"]
    held = counters["удерживаемых пар-дней"] + broken_days
    bad = counters["дней без цены перпа"] + counters["дней без начисления"] + broken_days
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


def sanity(
    rows: pd.DataFrame,
    top: pd.DataFrame,
    data: pd.DataFrame,
    counters: dict,
    eligible: dict,
    calendar,
) -> None:
    per_date = rows.groupby("date").size().reindex(calendar).fillna(0)
    shortable = data[data["shortable"]].groupby("date").size().reindex(calendar).fillna(0)
    chosen = top.groupby("date").size().reindex(calendar).fillna(0)
    ratio = (per_date / shortable.where(shortable > 0)).fillna(0)
    print("\n=== шаг 1: санитарный отчёт (без доходностей) ===")
    print(f"календарь: {calendar[0]:%Y-%m-%d} .. {calendar[-1]:%Y-%m-%d}, {len(calendar)} недель")
    print(
        f"допущено пар на дату: медиана {per_date.median():.0f}, мин {per_date.min():.0f}, "
        f"макс {per_date.max():.0f}; дат без допущенных: {int((per_date == 0).sum())}"
    )
    print(
        f"допущено / шортабельно: мин {ratio.min():.2f}, дат ниже 0.8: {int((ratio < 0.8).sum())}"
    )
    for key, value in eligible.items():
        print(f"  {key}: {value:,}")
    print(
        f"в верхней корзине на дату: медиана {chosen.median():.0f}, мин {chosen.min():.0f}; "
        f"дат без позиции: {int((chosen == 0).sum())}"
    )
    for key, value in counters.items():
        if key != "поимённо":
            print(f"  {key}: {value:,}")
    for key, names in counters["поимённо"].items():
        if names:
            shown = ", ".join(names[:25]) + (" …" if len(names) > 25 else "")
            print(f"  {key}: {shown}")
    print(
        f"доля пар-дней без цены перпа или начисления: {broken_share(counters):.3%} "
        f"(порог поломки {ec.MAX_BROKEN_SHARE:.0%})"
    )


def diagnostics(rows, market, calendar, weekly, net, panel) -> None:
    print("\n=== диагностика (вердикт не меняет) ===")
    ic, ic_t = information_coefficient(rows, market)
    print(f"информационный коэффициент F: {ic:.3f} (t {ic_t:.2f})")
    variants = [describe("верхняя корзина F", weekly)]
    for rule, name in (
        ("all", "все допущенные"),
        ("bottom", "нижний квинтиль"),
        ("top_positive", "верхняя ∩ F > 0"),
    ):
        alt, _ = run_portfolio(rows, select(rows, rule), market, calendar)
        variants.append(describe(name, ec.on_calendar(alt, calendar)))
    print(pd.DataFrame(variants).to_string(index=False))
    print("фазы рынка:")
    for line in ec.phase_report(net, panel):
        print(line)
    acf = [net.autocorr(lag) for lag in range(1, 5)]
    print("автокорреляция net, лаги 1–4: " + ", ".join(f"{a:.2f}" for a in acf))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sanity", action="store_true", help="шаг 1: отчёт без доходностей")
    args = parser.parse_args()

    data, panel, perp, funding = ec.prepare_corrected(with_returns=False)
    calendar = pd.DatetimeIndex(sorted(data["date"].unique()))
    ec.check_calendar(calendar)
    market = build_market(panel, perp, funding)
    rows, eligible = eligible_rows(data, market)
    top = select(rows, "top")

    weekly, counters = run_portfolio(rows, top, market, calendar)
    if args.sanity:
        sanity(rows, top, data, counters, eligible, calendar)
        return 0

    share = broken_share(counters)
    if share > ec.MAX_BROKEN_SHARE:
        raise RuntimeError(
            f"поломка данных: {share:.2%} удерживаемых пар-дней без цены перпа или "
            f"начисления при допуске {ec.MAX_BROKEN_SHARE:.0%} — это не вердикт"
        )

    empty = ec.missing_weeks(weekly, calendar) + int((weekly["n"] == 0).sum())
    weekly = ec.on_calendar(weekly, calendar)
    net, gross = weekly["net"], weekly["gross"]
    thr = ec.verdict_threshold()
    t_net, t_gross = ec.verdict_t(net), ec.verdict_t(gross)
    sub = ec.subperiod_sharpe(net)
    tail = ec.tail_ok(net)
    outcome, label = ec.classify(t_net, t_gross, ec.subperiod_passes(sub), tail)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    weekly.to_csv(OUT, encoding="utf-8")

    print(f"\n=== эксперимент A (попытка 33): {len(weekly)} недель, без позиции {empty} ===")
    print(pd.DataFrame([describe("верхняя корзина F", weekly)]).to_string(index=False))
    print(
        f"\nстатьи издержек, % в неделю: комиссии {weekly['fee'].mean():.3%}, "
        f"спред {weekly['spread'].mean():.3%}, проскальзывание {weekly['slippage'].mean():.3%}, "
        f"делистинг {weekly['delisting'].mean():.3%}"
    )
    print(
        f"t(net) = {t_net:.3f} (обычная {tstat(net):.3f}, HAC {ec.hac_tstat(net):.3f}), "
        f"t(gross) = {t_gross:.3f}, порог {thr:.4f} при N = {ec.TRIALS_AB}"
    )
    print(
        f"подпериод {ec.SUBPERIOD_START:%Y-%m-%d} .. {ec.SAMPLE_END:%Y-%m-%d}: Sharpe {sub:.3f} "
        f"(порог {ec.dw.MIN_OOS_SHARPE})"
    )
    print(
        f"хвост: просадка суммы {ec.max_drawdown_of_sum(net):.2%} против "
        f"52 × среднего {52 * net.mean():.2%} — {'пройдено' if tail else 'провалено'}"
    )
    print(
        f"ликвидаций {counters['ликвидаций']}, досрочных выходов {counters['досрочных выходов']}, "
        f"исключено как поломка {counters['исключено как поломка']}"
    )
    print(f"\nИСХОД {outcome}: {label}")
    print(f"недельный ряд: {OUT}")

    try:
        diagnostics(rows, market, calendar, weekly, net, panel)
    except Exception as exc:  # диагностика не может изменить вердикт и код возврата
        print(f"\nдиагностика не посчитана: {exc!r}")

    if outcome != "1":
        print("\nСТОП-КРАН: исход не «1», код возврата 1 (README, эксперимент A)")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
