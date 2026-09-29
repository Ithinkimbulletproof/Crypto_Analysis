"""Попытка 35: тайминг тренда на ликвидном споте.

Спецификация — research/README.md, раздел «Попытка 35: предрегистрация».
Здесь она исполняется, а не придумывается: каждое правило ниже ссылается на
строку таблицы «Конструкция».

Вопрос — не «заработает ли long/cash» и не «бьёт ли он buy-and-hold», а есть
ли у фиксированного ансамбля восьми правил T2 ценность ТАЙМИНГА: доход сверх
статичной половинной экспозиции в тех же монетах, после издержек спота.

    D_t = Σ_i v_it (w_it − 0.5) r_it − издержки_t / капитал,

w — доля восьми правил «за» (TSMOM 20/40/60/90/120, MA 50/100/200) на close
понедельника t, v — вес рукава min(2.5% / σ̂, 1) / n, r — доходность недели
close t → close t+7 без винзоризации, издержки — только стратегии (эталон
0.5·v валовый, что пессимистично для D).

Ряд D один, от начала выборки R (2018) до 2026-08-24; выборки P, P_post, B,
G и R — его срезы, без переоценки.

Прогон в два шага (README, «Один прогон»):
    python -m research.scripts.trend_timing --sanity   # без доходностей
    python -m research.scripts.trend_timing            # доходности и вердикт

Вход:  data/panel/daily_ohlcv_usdt_2017.parquet (build_daily_panel_2017),
       модель спреда (calibrate_spread).
Выход: data/costs/trend_timing_weekly.csv.
Код возврата 1 при любом исходе, кроме «1» — это стоп-кран.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from . import build_universe as bu
from . import evaluate_net_alpha as ev
from . import experiment_common as ec
from . import factors as fx
from .build_daily_panel import quality_report
from .common import DATA_DIR, annualized_sharpe, tstat
from .funding_neutral_sorts import trial_threshold_sigma

PANEL_2017 = DATA_DIR / "panel" / "daily_ohlcv_usdt_2017.parquet"
OUT = DATA_DIR / "costs" / "trend_timing_weekly.csv"

# Счётчик: попыток по проекту 34, эта — 35-я и единственная в регистрации.
# Счётчики 31 (funding_neutral_sorts) и 34 (experiment_common) не трогаются.
TRIALS_35 = 35
# Диагностика: порог, если бы в счётчик вошла Django-эпоха (T1 и T2, ~25 проб).
TRIALS_WITH_DJANGO = 60

CAPITAL = 100_000.0
MIN_VOLUME = 1e6
MIN_BARS = 200
TOP_N = 20
MIN_MEMBERS = 5

# Ровно набор T2 (trend_oos.CONFIGS): TSMOM и MA, окна в барах инструмента.
TS_WINDOWS = (20, 40, 60, 90, 120)
MA_WINDOWS = (50, 100, 200)
RULES = tuple(f"ts_{w}" for w in TS_WINDOWS) + tuple(f"ma_{w}" for w in MA_WINDOWS)

SIGMA_REF = 0.025  # дневная; около σ BTC вниз: рукав не рискует больше BTC
BENCHMARK = 0.5  # константа, не оценивается по данным

FEE_SPOT = 0.0010
SPOT_SPREAD_MULTIPLIER = 2.0
DELISTING_SPREAD_MULTIPLIER = 3.0

# Привязанные активы: стейблкоины, фиат, золото, обёрнутые и стейкнутые копии
# других монет. bu.STABLE_BASES плюс то, что прошло в закрытое исследование
# (поправка 10). USTC не входит: после краха Terra она торгуется свободно.
PEGGED_BASES = frozenset(
    bu.STABLE_BASES
    | {
        "USDSB",
        "BKRW",
        "GBP",
        "AUD",
        "UST",
        "EURI",
        "BFUSD",
        "USDE",
        "KGST",
        "U",
        "RLUSD",
        "PYUSD",
        "USDD",
        "PAXG",
        "XAUT",
        "BETH",
        "WBETH",
        "WBTC",
        "BNSOL",
    }
)
# Плечевые токены FTX: у BULLUSDT и BEARUSDT нет базовой пары, и
# bu.non_coin_symbols их пропускает.
FTX_LEVERAGED_BASES = frozenset({"BULL", "BEAR"})

# Калибровочная метка для σ̂ без истории.
DEFAULT_RVOL = ev.DEFAULT_RVOL

# ════════════════════════════════════════════════════════════════
# Выборки (README, таблица «Выборки»)
# ════════════════════════════════════════════════════════════════

UTC = "UTC"
P_START = pd.Timestamp("2021-03-08", tz=UTC)
SAMPLE_END = ec.SAMPLE_END  # 2026-08-24
POST_TROUGH_START = pd.Timestamp("2022-11-21", tz=UTC)
BEAR_START = pd.Timestamp("2021-11-08", tz=UTC)
BEAR_END = pd.Timestamp("2022-11-14", tz=UTC)
GAP_START = pd.Timestamp("2020-04-06", tz=UTC)
GAP_END = pd.Timestamp("2021-03-01", tz=UTC)
R_EARLIEST = pd.Timestamp("2018-01-01", tz=UTC)
R_END = pd.Timestamp("2020-03-30", tz=UTC)

EXPECTED_WEEKS = {"P": 286, "P_post": 197, "B": 54, "G": 48}
R_MIN_WEEKS = 60


def trial_threshold() -> float:
    """trial_threshold_sigma(35) = 2.1362."""
    return trial_threshold_sigma(TRIALS_35)


# ════════════════════════════════════════════════════════════════
# Правила и экспозиция
# ════════════════════════════════════════════════════════════════


def is_pegged(base_symbol: str) -> bool:
    """Биржевой символ (колонка base) — привязанный актив или плечевой токен FTX."""
    base = base_symbol[:-4] if base_symbol.endswith("USDT") else base_symbol
    return base in PEGGED_BASES or base in FTX_LEVERAGED_BASES


def trend_rules(panel: pd.DataFrame) -> pd.DataFrame:
    """Восемь правил и экспозиция w на каждый бар инструмента.

    TSMOM_L = 1[close_t > close_{t−L}], MA_L = 1[close_t > среднее close_{t−L+1..t}];
    окна — в барах инструмента (symbol после И1), поэтому через разрыв номинала
    не проходят. Правило без полной истории — NaN, а не «выключено»: T2 читал
    такой NaN как 0, здесь инструмент без 200 баров в состав не допускается.
    """
    ordered = panel.sort_values(["symbol", "date"])
    close = ordered["close"]
    grouped = close.groupby(ordered["symbol"], sort=False)
    out = pd.DataFrame({"symbol": ordered["symbol"], "date": ordered["date"]})
    for window in TS_WINDOWS:
        past = grouped.shift(window)
        out[f"ts_{window}"] = (close > past).astype(float).where(past.notna())
    for window in MA_WINDOWS:
        mean = grouped.transform(lambda s, w=window: s.rolling(w, min_periods=w).mean())
        out[f"ma_{window}"] = (close > mean).astype(float).where(mean.notna())
    out["w"] = out[list(RULES)].mean(axis=1, skipna=False)
    # Вариант с задержкой решения на бар (диагностика): правила по барам <= t−1.
    out["w_lag1"] = out.groupby("symbol", sort=False)["w"].shift(1)
    return out.reset_index(drop=True)


# ════════════════════════════════════════════════════════════════
# Данные
# ════════════════════════════════════════════════════════════════


def load_panel(path=PANEL_2017) -> pd.DataFrame:
    panel = ec.load_panel_split(path)
    return panel[panel["date"] <= ec.PANEL_END].copy()


def prepare(with_returns: bool, path=PANEL_2017) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(наблюдения вселенной с правилами и издержками, панель).

    Без with_returns доходности выхода удаляются: шаг 1 не должен иметь к ним
    доступа даже случайно.
    """
    panel = bu.add_rolling_features(load_panel(path))
    panel["range"] = (panel["high"] - panel["low"]) / panel["close"]
    computed = fx.compute(panel)[["symbol", "date", "adv_30", "rvol_30"]]
    universe = ec.build_corrected_universe(panel, MIN_VOLUME)
    data = universe.merge(computed, on=["symbol", "date"], how="left")
    data = data.merge(
        panel[["symbol", "date", "range", "history_days"]], on=["symbol", "date"], how="left"
    )
    data = data.merge(trend_rules(panel), on=["symbol", "date"], how="left")
    data["spread"] = ev.spread_estimate(data)
    data["adv_raw"] = data["adv_30"]
    data["rvol_raw"] = data["rvol_30"]
    data["pegged"] = data["base"].map(is_pegged)
    if not with_returns:
        data = data.drop(columns=["fwd_ret_7d", "exit_close"])
    return data, panel


def select_members(data: pd.DataFrame, top_n: int = TOP_N) -> tuple[pd.DataFrame, pd.Series]:
    """Состав на каждую дату и число допущенных.

    Допуск: строка вселенной (И1–И2, оборот, бар в день t) ∩ не меньше MIN_BARS
    баров инструмента до t включительно ∩ не привязанный актив ∩ w посчитана.
    Состав — top_n допущенных с наибольшим adv_30 (при равенстве — по
    символу). Дата, где допущенных меньше MIN_MEMBERS, состава не получает.
    """
    admitted = data[
        (data["history_days"] + 1 >= MIN_BARS) & ~data["pegged"] & data["w"].notna()
    ].copy()
    count = admitted.groupby("date").size()
    ranked = admitted.sort_values(["date", "adv_30", "symbol"], ascending=[True, False, True])
    members = ranked.groupby("date", sort=False).head(top_n)
    thin = count[count < MIN_MEMBERS].index
    members = members[~members["date"].isin(thin)].copy()
    return members.reset_index(drop=True), count


def sleeve_weights(members: pd.DataFrame, equal_weight: bool = False) -> pd.Series:
    """v = min(σ_ref / σ̂, 1) / n; σ̂ — rvol_30, без неё DEFAULT_RVOL."""
    n = members.groupby("date")["symbol"].transform("size").astype(float)
    if equal_weight:
        return 1.0 / n
    sigma = members["rvol_30"].fillna(DEFAULT_RVOL)
    return np.minimum(SIGMA_REF / sigma, 1.0) / n


# ════════════════════════════════════════════════════════════════
# Портфель: объём сделок по весам и издержки
# ════════════════════════════════════════════════════════════════


def unit_costs(row: dict, position: float) -> dict:
    """Стоимость единицы объёма сделки на споте, по статьям."""
    adv = float(row["adv_raw"]) if np.isfinite(row["adv_raw"]) else 1.0
    rvol = float(row["rvol_raw"]) if np.isfinite(row["rvol_raw"]) else DEFAULT_RVOL
    slip = ev.SLIPPAGE_K * rvol * np.sqrt(min(position / max(adv, 1.0), ev.MAX_PARTICIPATION))
    spread = float(row["spread"])
    return {"fee": FEE_SPOT, "spread": SPOT_SPREAD_MULTIPLIER * spread / 2.0, "slippage": slip}


def _charge(book: dict, rates: dict, volume: float) -> None:
    for item, rate in rates.items():
        book[item] += rate * volume


def run_series(
    members: pd.DataFrame,
    params: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    exposure: str = "w",
    equal_weight: bool = False,
    capital: float = CAPITAL,
) -> pd.DataFrame:
    """Недельный ряд D и его разложение.

    members — состав с колонками w (или exposure), r, delisted, параметрами
    издержек; params — все строки вселенной (параметры издержек выбывающих
    монет на дату t). Объём сделки на ребалансе — |цель − дрейф|, дрейф —
    позиция прошлой недели после движения цены. Позиция делистнутой монеты
    закрывается в её же неделе по последнему close с утроенным спредом.
    Позиции последнего ребаланса закрываются в его же неделе.
    """
    members = members.assign(v=sleeve_weights(members, equal_weight))
    rows_by_key = {(r["date"], r["symbol"]): r for r in params.to_dict("records")}
    by_date = {d: g.to_dict("records") for d, g in members.groupby("date")}
    state: dict[str, dict] = {}
    records = []
    for t in calendar:
        rows = by_date.get(t, [])
        book = {"fee": 0.0, "spread": 0.0, "slippage": 0.0, "delisting": 0.0}
        goals = {r["symbol"]: capital * r["v"] * r[exposure] for r in rows}
        traded = 0.0
        for symbol in sorted(set(state) | set(goals)):
            held = state.get(symbol, {"value": 0.0, "row": None})
            row = rows_by_key.get((t, symbol), held["row"])
            goal = goals.get(symbol, 0.0)
            volume = abs(goal - held["value"])
            if volume > 0:
                _charge(book, unit_costs(row, max(goal, held["value"])), volume)
                traded += volume
        state = {}
        gross = strategy = bench = hold = 0.0
        for r in rows:
            symbol, ret, v, w = r["symbol"], float(r["r"]), float(r["v"]), float(r[exposure])
            gross += v * (w - BENCHMARK) * ret
            strategy += v * w * ret
            bench += v * BENCHMARK * ret
            hold += ret / len(rows)
            goal = goals[symbol]
            value = goal * (1.0 + ret)
            if r["delisted"] and goal > 0:
                _charge(book, unit_costs(r, goal), value)
                book["delisting"] += (
                    DELISTING_SPREAD_MULTIPLIER * SPOT_SPREAD_MULTIPLIER * float(r["spread"]) * goal
                )
                traded += value
                value = 0.0
            if value > 0:
                state[symbol] = {"value": value, "row": r}
        if t == calendar[-1]:
            for held in state.values():
                _charge(book, unit_costs(held["row"], held["value"]), held["value"])
                traded += held["value"]
            state = {}
        costs = sum(book.values()) / capital
        exposure_sum = sum(float(r["v"]) * float(r[exposure]) for r in rows)
        records.append(
            {
                "date": t,
                "n": len(rows),
                "gross": gross,
                "net": gross - costs,
                "fee": book["fee"] / capital,
                "spread": book["spread"] / capital,
                "slippage": book["slippage"] / capital,
                "delisting": book["delisting"] / capital,
                "turnover": traded / capital,
                "exposure": exposure_sum,
                "strategy_gross": strategy,
                "strategy_net": strategy - costs,
                "benchmark": bench,
                "ew_hold": hold,
            }
        )
    return pd.DataFrame(records).set_index("date")


# ════════════════════════════════════════════════════════════════
# Выборки и вердикт
# ════════════════════════════════════════════════════════════════


def r_start(count: pd.Series) -> pd.Timestamp:
    """Первый понедельник не раньше 2018-01-01, на который допущено ≥ MIN_MEMBERS."""
    ok = count[(count.index >= R_EARLIEST) & (count >= MIN_MEMBERS)]
    if ok.empty:
        raise RuntimeError("поломка: нет даты с допуском ≥ 5 для начала выборки R")
    return ok.index.min()


def samples(calendar: pd.DatetimeIndex, start_r: pd.Timestamp) -> dict[str, pd.DatetimeIndex]:
    """Срезы календаря; поломка, если длины не совпали с предрегистрацией."""
    cuts = {
        "R": (start_r, R_END),
        "G": (GAP_START, GAP_END),
        "P": (P_START, SAMPLE_END),
        "P_post": (POST_TROUGH_START, SAMPLE_END),
        "B": (BEAR_START, BEAR_END),
    }
    out = {k: calendar[(calendar >= a) & (calendar <= b)] for k, (a, b) in cuts.items()}
    problems = [
        f"{k}: {len(out[k])} недель вместо {n}"
        for k, n in EXPECTED_WEEKS.items()
        if len(out[k]) != n
    ]
    if len(out["P"]) and out["P"][-1] != SAMPLE_END:
        problems.append(f"P кончается {out['P'][-1]:%Y-%m-%d}, а не {SAMPLE_END:%Y-%m-%d}")
    if len(out["R"]) < R_MIN_WEEKS:
        problems.append(f"R: {len(out['R'])} недель, меньше {R_MIN_WEEKS}")
    if problems:
        raise RuntimeError(
            "поломка: выборки не совпадают с предрегистрацией — " + "; ".join(problems)
        )
    return out


def classify35(
    t_net: float, t_gross: float, c2: bool, c3: bool, threshold: float | None = None
) -> tuple[str, str]:
    """Исход по таблице README: строки сверху вниз, первая подошедшая.

    NaN проваливает любое сравнение и ведёт в последнюю строку.
    """
    thr = trial_threshold() if threshold is None else threshold
    c1 = bool(t_net > thr)
    if c1 and c2 and c3:
        return "1", "тайминг есть и не держится на одном цикле"
    if c1 and not c2:
        return "2а", "эффект одного цикла 2021–22: страховка от краха, а не тайминг"
    if c1:
        return "2б", "не воспроизводится до окна T2: эффект привязан к окну, где выбран"
    if t_gross > thr:
        return "3", "gross значим, net съедают издержки"
    if t_net > ec.T_WEAK:
        return "4", "не доказано: мощности не хватает"
    return "5", "эффекта не видно"


def exit_code(outcome: str) -> int:
    return 0 if outcome == "1" else 1


def sharpe_band(net: pd.Series) -> tuple[float, float, float]:
    """Годовой Sharpe и его 95% интервал ± 1.96·sqrt(52 / T)."""
    sr = annualized_sharpe(net)
    half = 1.96 * np.sqrt(52.0 / max(len(net.dropna()), 1))
    return sr, sr - half, sr + half


def verdict(weekly: pd.DataFrame, cuts: dict) -> dict:
    net, gross = weekly["net"], weekly["gross"]
    p_net, p_gross = net.reindex(cuts["P"]), gross.reindex(cuts["P"])
    t_net, t_gross = ec.verdict_t(p_net), ec.verdict_t(p_gross)
    t_post = ec.verdict_t(net.reindex(cuts["P_post"]))
    mean_r = float(net.reindex(cuts["R"]).mean())
    c2 = bool(t_post > ec.T_WEAK)
    c3 = bool(mean_r > 0)
    outcome, label = classify35(t_net, t_gross, c2, c3)
    return {
        "t_net": t_net,
        "t_gross": t_gross,
        "t_post": t_post,
        "mean_r": mean_r,
        "c2": c2,
        "c3": c3,
        "outcome": outcome,
        "label": label,
    }


# ════════════════════════════════════════════════════════════════
# Шаг 1: санитарный отчёт без доходностей
# ════════════════════════════════════════════════════════════════


def sanity(
    data: pd.DataFrame,
    panel: pd.DataFrame,
    members: pd.DataFrame,
    count: pd.Series,
    calendar: pd.DatetimeIndex,
    cuts: dict,
) -> None:
    if "fwd_ret_7d" in data.columns or "fwd_ret_7d" in members.columns:
        raise RuntimeError("шаг 1 получил доходности выхода — так быть не должно")
    print("\n=== шаг 1: санитарный отчёт (без доходностей) ===")
    print(
        f"календарь ряда D: {calendar[0]:%Y-%m-%d} .. {calendar[-1]:%Y-%m-%d}, {len(calendar)} недель"
    )
    for name in ("R", "G", "P", "P_post", "B"):
        c = cuts[name]
        print(f"  {name:<7} {c[0]:%Y-%m-%d} .. {c[-1]:%Y-%m-%d}  недель {len(c)}")
    per_date = members.groupby("date").size().reindex(calendar).fillna(0)
    adm = count.reindex(calendar).fillna(0)
    for name in ("R", "P"):
        c = cuts[name]
        print(
            f"  {name}: допущено на дату медиана {adm.reindex(c).median():.0f}, мин "
            f"{adm.reindex(c).min():.0f}; в составе медиана {per_date.reindex(c).median():.0f}, "
            f"мин {per_date.reindex(c).min():.0f}; дат без состава {int((per_date.reindex(c) == 0).sum())}"
        )
    ever = (
        members.groupby("symbol")
        .agg(
            first=("date", "min"),
            last=("date", "max"),
            weeks=("date", "size"),
            rvol_med=("rvol_30", "median"),
            adv_med=("adv_30", "median"),
        )
        .sort_values("first")
    )
    print(f"\nинструментов хоть раз в составе: {len(ever)}")
    print(
        ever.to_string(
            formatters={
                "first": "{:%Y-%m-%d}".format,
                "last": "{:%Y-%m-%d}".format,
                "rvol_med": "{:.4f}".format,
                "adv_med": "{:,.0f}".format,
            }
        )
    )
    flagged = ever[ever["rvol_med"] < 0.005]
    print(
        f"\nперекрёстная проверка привязанных (медианная σ < 0.5%/день): "
        f"{', '.join(flagged.index) if len(flagged) else 'нет'}"
    )
    pegged_in = members[members["pegged"]]
    if len(pegged_in):
        raise RuntimeError(
            f"поломка: привязанный актив в составе: {sorted(pegged_in.symbol.unique())}"
        )
    short = members[members["history_days"] + 1 < MIN_BARS]
    if len(short):
        raise RuntimeError(f"поломка: в составе инструмент короче {MIN_BARS} баров")
    changes = members.groupby("date")["symbol"].apply(set).reindex(calendar)
    moves = [
        len(b - a) if isinstance(a, set) and isinstance(b, set) else np.nan
        for a, b in zip(changes.shift(1), changes, strict=True)
    ]
    print(
        f"смен состава в неделю: медиана {np.nanmedian(moves):.1f}, среднее {np.nanmean(moves):.2f}"
    )
    print(
        f"делистингов в составе: {int(members['delisted'].sum())}; "
        f"инструментов до разрыва номинала (И1) в составе: "
        f"{sorted(s for s in members.symbol.unique() if ec.PRE_BREAK_SEP in s)}"
    )
    v = sleeve_weights(members)
    gross_exposure = members.assign(v=v, vw=v * members["w"]).groupby("date")[["v", "vw"]].sum()
    for name in ("R", "P"):
        c = cuts[name]
        m = members[members["date"].isin(c)]
        print(
            f"  {name}: экспозиция правил W — среднее {m['w'].mean():.3f}, квартили "
            f"{m['w'].quantile(0.25):.3f}/{m['w'].median():.3f}/{m['w'].quantile(0.75):.3f}; "
            f"Σv среднее {gross_exposure['v'].reindex(c).mean():.3f}, Σv·w среднее "
            f"{gross_exposure['vw'].reindex(c).mean():.3f}"
        )
    print("  ориентир синтетики при мартингале: среднее W ≈ 0.43")
    btc = panel[panel["symbol"] == "BTCUSDT"].set_index("date")["close"]
    peak = btc[pd.Timestamp("2021-01-01", tz=UTC) : pd.Timestamp("2021-12-31", tz=UTC)].idxmax()
    trough = btc[peak : pd.Timestamp("2023-12-31", tz=UTC)].idxmin()
    print(
        f"BTC: максимум закрытия 2021 — {peak:%Y-%m-%d} ({btc[peak]:,.0f}), "
        f"минимум после него — {trough:%Y-%m-%d} ({btc[trough]:,.0f}); "
        f"зарегистрированы 2021-11-08 и 2022-11-21 (понедельники)"
    )
    used = panel[panel["symbol"].isin(members["symbol"].unique())]
    problems = quality_report(
        used.drop(
            columns=[
                c
                for c in used.columns
                if c
                not in (
                    "symbol",
                    "date",
                    "open",
                    "high",
                    "low",
                    "close",
                    "volume",
                    "quote_volume",
                    "trades",
                    "taker_buy_base_volume",
                    "taker_buy_quote_volume",
                )
            ]
        )
    )
    if problems:
        raise RuntimeError("поломка: качество панели инструментов состава — " + "; ".join(problems))
    print("качество панели инструментов состава: проверки пройдены")


# ════════════════════════════════════════════════════════════════
# Диагностика — вердикт не меняет
# ════════════════════════════════════════════════════════════════


def perf(r: pd.Series) -> dict:
    r = r.dropna()
    eq = (1.0 + r).cumprod()
    dd = float((eq / eq.cummax() - 1.0).min())
    years = len(r) / 52.0
    cagr = (
        float(eq.iloc[-1] ** (1.0 / years) - 1.0) if years > 0 and eq.iloc[-1] > 0 else float("nan")
    )
    return {
        "среднее/нед": f"{r.mean():.3%}",
        "Sharpe": f"{annualized_sharpe(r):.2f}",
        "CAGR": f"{cagr:.1%}",
        "maxDD": f"{dd:.1%}",
    }


# События для диагностики вклада: крах Terra (старая LUNA — инструмент до
# разрыва номинала, ищется по биржевому символу base) и крах FTX.
EVENTS = (("LUNAUSDT", "2022-05-09"), ("FTTUSDT", "2022-11-07"))


def event_contributions(members: pd.DataFrame, events=EVENTS) -> list[tuple[str, float | None]]:
    """Вклад монеты в D на дату: v · (w − 0.5) · r; None, если монеты нет в составе.

    Ищется по base, а не по symbol: после И1 история до разрыва — отдельный
    инструмент с суффиксом (LUNAUSDT~0), и символ его заранее не известен.
    """
    v = sleeve_weights(members)
    out = []
    for base, date in events:
        mask = (members["base"] == base) & (members["date"] == pd.Timestamp(date, tz=UTC))
        if not mask.any():
            out.append((f"{base} {date}", None))
            continue
        idx = members.index[mask][0]
        r = members.loc[idx]
        out.append((f"{base} {date}", float(v.loc[idx] * (r["w"] - BENCHMARK) * r["r"])))
    return out


def top_weeks(series: pd.Series, ks=(1, 5, 10)) -> dict[int, float]:
    """Сумма D за k лучших недель — печатается и при отрицательной сумме D."""
    ordered = series.dropna().sort_values(ascending=False)
    return {k: float(ordered.head(k).sum()) for k in ks}


def diagnostics(weekly, members, data, panel, calendar, cuts, res) -> None:
    print("\n=== диагностика (вердикт не меняет) ===")
    net = weekly["net"]
    p = cuts["P"]
    print("разложение D на P, в среднем за неделю:")
    for col in ("gross", "fee", "spread", "slippage", "delisting", "net", "turnover", "exposure"):
        print(f"  {col:<10} {weekly[col].reindex(p).mean():.4%}")
    thr60 = trial_threshold_sigma(TRIALS_WITH_DJANGO)
    print(
        f"порог при N = {TRIALS_WITH_DJANGO} (с Django-эпохой): {thr60:.4f} — "
        f"{'прошёл бы' if res['t_net'] > thr60 else 'не прошёл бы'}"
    )
    btc = panel[panel["symbol"] == "BTCUSDT"].set_index("date")["close"]
    btc_week = (
        btc.reindex(calendar + pd.Timedelta(days=7)).to_numpy() / btc.reindex(calendar).to_numpy()
        - 1.0
    )
    btc_week = pd.Series(btc_week, index=calendar)
    series_list = (
        ("стратегия long/cash, net", weekly["strategy_net"]),
        ("эталон 0.5·v (валовый)", weekly["benchmark"]),
        ("EW-hold состава (валовый)", weekly["ew_hold"]),
        ("BTC-hold", btc_week),
    )
    table = [
        {"ряд": name, "выборка": sample, **perf(series.reindex(cuts[sample]))}
        for name, series in series_list
        for sample in ("P", "R")
    ]
    print(pd.DataFrame(table).to_string(index=False))

    variants = []

    def add(name, series):
        s = series.reindex(p)
        variants.append(
            {
                "вариант D": name,
                "среднее/нед": f"{s.mean():.4%}",
                "Sharpe": f"{annualized_sharpe(s):.2f}",
                "t (правило)": f"{ec.verdict_t(s):.2f}",
            }
        )

    add("основной", net)
    params = data
    ew = run_series(members, params, calendar, equal_weight=True)
    add("равные веса (форма T2)", ew["net"])
    lag = run_series(members.dropna(subset=["w_lag1"]), params, calendar, exposure="w_lag1")
    add("решение по барам ≤ t−1", lag["net"])
    for rule in RULES:
        add(f"одно правило {rule}", run_series(members, params, calendar, exposure=rule)["net"])
    print(pd.DataFrame(variants).to_string(index=False))

    years = pd.Series(p.year, index=p)
    loyo = {y: ec.verdict_t(net.reindex(p[years != y])) for y in sorted(set(years))}
    print("leave-one-year-out, t без года: " + ", ".join(f"{y}: {t:.2f}" for y, t in loyo.items()))
    for name in ("B", "G", "R", "P_post"):
        s = net.reindex(cuts[name])
        print(
            f"  D в {name:<6}: {len(s)} нед, среднее {s.mean():.4%}, t {ec.verdict_t(s):.2f}, "
            f"Sharpe {annualized_sharpe(s):.2f}"
        )
    print(
        f"  подпериод A/B 2022-09-12 .. 2026-08-24: Sharpe D "
        f"{ec.subperiod_sharpe(net.reindex(p)):.2f} (порог A/B 0.3 — не условие)"
    )
    print("фазы рынка по 90-дневному BTC (D на P):")
    for line in ec.phase_report(net.reindex(p), panel):
        print(line)
    s = net.reindex(p)
    top = top_weeks(s)
    print(
        f"сумма D на P {s.sum():.4%}; лучшие недели дают: "
        + ", ".join(f"top-{k} {v:.4%}" for k, v in top.items())
        + f"; без 10 лучших сумма {s.sum() - top[10]:.4%}"
    )
    ac = [s.autocorr(k) for k in range(1, 5)]
    print("автокорреляция D на лагах 1–4: " + ", ".join(f"{a:.2f}" for a in ac))
    m = members[members["date"].isin(p)]
    ic = m.groupby("symbol").apply(
        lambda g: g["w"].corr(g["r"]) if len(g) >= 26 and g["w"].std() > 0 else np.nan,
        include_groups=False,
    )
    print(
        f"IC_ts (корреляция w и r по монете, ≥ 26 недель): среднее {ic.mean():.3f}, "
        f"медиана {ic.median():.3f}, монет {ic.notna().sum()}"
    )
    for label, value in event_contributions(members, EVENTS):
        text = "не в составе" if value is None else f"в D {value:.4%}"
        print(f"  вклад {label}: {text}")


# ════════════════════════════════════════════════════════════════


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sanity", action="store_true", help="шаг 1: отчёт без доходностей")
    args = parser.parse_args()

    data, panel = prepare(with_returns=not args.sanity)
    members, count = select_members(data)
    start_r = r_start(count)
    calendar = pd.DatetimeIndex(sorted(data.loc[data["date"] >= start_r, "date"].unique()))
    cuts = samples(calendar, start_r)
    thr = trial_threshold()
    print(f"порог перебора trial_threshold_sigma({TRIALS_35}) = {thr:.4f}")

    if args.sanity:
        sanity(data, panel, members, count, calendar, cuts)
        return 0

    members = members.rename(columns={"fwd_ret_7d": "r"})
    if members["r"].isna().any():
        raise RuntimeError("поломка: строка состава без доходности после И2")
    weekly = run_series(members, data, calendar)
    if weekly["net"].isna().any():
        raise RuntimeError("поломка: NaN в посчитанной неделе D")
    res = verdict(weekly, cuts)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    weekly.to_csv(OUT, encoding="utf-8")

    p_net = weekly["net"].reindex(cuts["P"])
    sr, lo, hi = sharpe_band(p_net)
    print(f"\n=== попытка 35: {len(calendar)} недель ряда D, P = {len(cuts['P'])} ===")
    print(
        f"D на P: среднее {p_net.mean():.4%}/нед, gross {weekly['gross'].reindex(cuts['P']).mean():.4%}, "
        f"Sharpe {sr:.2f} (95%: {lo:.2f} .. {hi:.2f})"
    )
    print(
        f"C1: t(net) = {res['t_net']:.3f} (обычная {tstat(p_net):.3f}, HAC {ec.hac_tstat(p_net):.3f}), "
        f"порог {thr:.4f}; t(gross) = {res['t_gross']:.3f}"
    )
    print(
        f"C2: t на P_post = {res['t_post']:.3f} (порог {ec.T_WEAK}) — {'да' if res['c2'] else 'нет'}"
    )
    print(f"C3: среднее D на R = {res['mean_r']:.4%} (> 0) — {'да' if res['c3'] else 'нет'}")
    print(f"\nИСХОД {res['outcome']}: {res['label']}")
    if res["outcome"] == "4":
        print(f"годовой Sharpe D: {sr:.2f}, 95% интервал {lo:.2f} .. {hi:.2f}")
    if res["outcome"] == "5":
        print(f"исключены эффекты с годовым Sharpe D выше {hi:.2f} (верхняя граница 95%)")
    print(f"недельный ряд: {OUT}")

    try:
        diagnostics(
            weekly, members, data.rename(columns={"fwd_ret_7d": "r"}), panel, calendar, cuts, res
        )
    except Exception as exc:  # диагностика не может изменить вердикт и код возврата
        print(f"\nдиагностика не посчитана: {exc!r}")

    code = exit_code(res["outcome"])
    if code:
        print("\nСТОП-КРАН: исход не «1», код возврата 1 (README, попытка 35)")
    return code


if __name__ == "__main__":
    sys.exit(main())
