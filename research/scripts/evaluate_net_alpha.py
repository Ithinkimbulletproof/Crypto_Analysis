"""Итог: есть ли альфа после издержек.

Издержки считаются пессимистично и ПО КАЖДОЙ МОНЕТЕ на каждую дату, а не
средним по портфелю:

  комиссия     — Bybit VIP 0, taker на обе стороны, на вход и на выход;
  спред        — половина спреда за сделку, по модели, откалиброванной на
                 настоящих котировках bookTicker (оценки из high/low
                 забракованы: Corwin-Schultz завышает спред BTC в сто раз);
  фондирование — сумма начислений за неделю удержания, по календарю;
  проскальзыв. — корень из доли дневного оборота, съедаемой позицией;
  делистинг    — утроенный спред в неделю исчезновения пары.

Оборачиваемость берётся фактическая: сравнивается состав портфеля соседних
недель, а не предполагается равной единице.

Отдельно считается long-only, как требует раздел 6 протокола (README), и
прогоняется стоп-кран раздела 7: разделение выборки на бычью и медвежью фазы.

Вход:  data/universe/universe_survivorship_free.parquet (build_universe),
       data/universe/perp_calendar.parquet (check_shortability),
       data/costs/spread_model.json (calibrate_spread),
       data/costs/funding.parquet (fetch_funding, необязательно).
Выход: data/costs/weekly_<сигнал>.csv.
"""

import argparse
import json
import sys

import numpy as np
import pandas as pd

from . import factors as fx
from .build_universe import add_rolling_features, load_panel
from .common import (
    DATA_DIR,
    N_BUCKETS,
    TAKER_FEE,
    annualized_sharpe,
    assign_buckets,
    attach_shortable,
    tstat,
    winsorize_within_date,
)

UNIVERSE = DATA_DIR / "universe" / "universe_survivorship_free.parquet"
PERP = DATA_DIR / "universe" / "perp_calendar.parquet"
SPREAD_MODEL = DATA_DIR / "costs" / "spread_model.json"
FUNDING = DATA_DIR / "costs" / "funding.parquet"

# Спред платится половиной за сделку, а сделок на неделе две: вход и выход.
TRADES_PER_REBALANCE = 2

# Неделя удержания в календарных днях, с даты входа включительно.
FUNDING_WEEK_DAYS = 7

# Делистинг — не пропуск, а вынужденный выход по расширившемуся рынку.
# Множитель к модельному спреду выбран пессимистично.
DELISTING_SPREAD_MULTIPLIER = 3.0

# Проскальзывание: k * дневная волатильность * sqrt(доля дневного оборота).
# Форма square-root-impact стандартна, но коэффициент на собственных
# исполнениях НЕ калиброван: k = 1 — это нормировка «съесть весь дневной
# оборот стоит одну дневную сигму». Единственная величина модели издержек без
# внешнего источника, поэтому выбрана заведомо пессимистично.
SLIPPAGE_K = 1.0

# Порог бычьей фазы: 90-дневное изменение BTC. Фаза с числом недель меньше
# MIN_PHASE_WEEKS не показывается — Sharpe на ней нечитаем.
TREND_WINDOW_DAYS = 90
MIN_PHASE_WEEKS = 20

# Доля капитала ноги в дневном обороте монеты, выше которой участие считается
# нереалистичным: дальше модель проскальзывания всё равно не работает.
MAX_PARTICIPATION = 0.5

# Границы, в которых модельный спред остаётся осмысленным: 0.001% снизу
# (уже лучшего наблюдавшегося) и 5% сверху.
SPREAD_FLOOR = 1e-5
SPREAD_CAP = 0.05

# Нижняя отсечка дневного размаха перед логарифмом: нулевой размах бывает у
# монет, простоявших день без сделок.
RANGE_FLOOR = 1e-5

# Волатильность по умолчанию там, где rvol_30 ещё не набралась.
DEFAULT_RVOL = 0.05


def spread_estimate(data: pd.DataFrame) -> pd.Series:
    """Спред по модели log(spread) ~ log(оборот) + log(размах)."""
    params = json.loads(SPREAD_MODEL.read_text())
    log_adv = np.log(data["adv_30"].clip(lower=1.0))
    log_range = np.log(data["range"].clip(lower=RANGE_FLOOR))
    predicted = params["const"] + params["log_adv"] * log_adv + params["log_range"] * log_range
    return np.exp(predicted).clip(lower=SPREAD_FLOOR, upper=SPREAD_CAP)


def weekly_funding(funding: pd.DataFrame) -> pd.DataFrame:
    """Сумма фондирования за неделю удержания вперёд, с даты входа включительно.

    Окно КАЛЕНДАРНОЕ, а не по строкам: ряд начислений сначала переиндексируется
    на сплошные дни с нулями в пропусках. Окно по строкам растягивалось бы на
    дыры (остановка торгов, пробел в архиве) и захватывало больше недели.

    У последних дней истории символа окно неполное, и сумма считается по тому,
    что есть. Это не обрезка: если перп перестал торговаться, дальше начислений
    и не было.
    """
    daily = (
        funding.set_index("date")
        .groupby("symbol")["funding_daily"]
        .resample("1D")
        .sum()
        .reset_index()
    )
    # rolling смотрит назад, поэтому ряд разворачивается; присваивание идёт по
    # индексу, так что порядок строк восстанавливать не нужно.
    daily["week"] = (
        daily.iloc[::-1]
        .groupby("symbol", sort=False)["funding_daily"]
        .rolling(FUNDING_WEEK_DAYS, min_periods=1)
        .sum()
        .reset_index(level=0, drop=True)
    )
    return daily[["symbol", "date", "week"]]


def forward_funding(data: pd.DataFrame) -> pd.Series:
    """Фондирование за неделю удержания для каждой строки вселенной.

    Положительная ставка означает, что лонги платят шортам: для длинной ноги
    это издержка, для короткой доход. Знак применяется в run(), здесь только
    величина.
    """
    if not FUNDING.exists():
        # Раньше здесь стоял возврат нулевого ряда. Это тихо превращало
        # отсутствие данных в утверждение «фондирование равно нулю» — то есть
        # в САМУЮ КРУПНУЮ статью издержек, обнулённую без единого предупреждения.
        # Прогон на пустом каталоге давал правдоподобную таблицу, в которой
        # строка funding равнялась нулю с точностью до машинной погрешности,
        # и отличить её от честно нейтрализованной было невозможно.
        raise FileNotFoundError(
            f"нет календаря фондирования: {FUNDING}. "
            "Сначала соберите его: python -m research.scripts.fetch_funding "
            "(ему нужен perp_calendar.parquet из check_shortability). "
            "Молча считать фондирование нулевым нельзя: в закрывающем прогоне "
            "оно составило 58% всех издержек"
        )

    funding = pd.read_parquet(FUNDING)
    funding["date"] = pd.to_datetime(funding["date"], utc=True)

    # fetch_funding пишет файл уже сгруппированным по (symbol, date), поэтому
    # дубль здесь означает порчу файла. Проверять обязательно: weekly_funding
    # начинает с resample().sum(), который сложил бы дубли молча и удвоил
    # дневную ставку. Фондирование — самая крупная статья издержек в оценке,
    # так что такая ошибка исказила бы итоговый вывод, ничем себя не выдав.
    dupes = int(funding.duplicated(subset=["symbol", "date"]).sum())
    if dupes:
        raise ValueError(
            f"календарь фондирования размножил строки: {dupes} дублей пары "
            f"(symbol, date) в {FUNDING.name} — дневные ставки сложились бы дважды"
        )

    weekly = weekly_funding(funding)

    merged = data[["symbol", "date"]].merge(weekly, on=["symbol", "date"], how="left")
    if len(merged) != len(data):
        raise ValueError(
            f"календарь фондирования размножил строки: {len(merged)} против {len(data)} — "
            f"пара (symbol, date) в нём не уникальна"
        )
    return pd.Series(merged["week"].fillna(0.0).to_numpy(), index=data.index)


def prepare() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Вселенная с факторами, издержками и фондированием — БЕЗ ранжирования.

    Ранжирование и отбор строк под конкретный сигнал делает вызывающий: иначе
    вся выборка молча обрезалась бы по наличию одного произвольного фактора.

    Возвращает (наблюдения вселенной, дневная панель). Панель отдаётся, чтобы
    её не пришлось собирать второй раз ради одного ряда цен — load_panel
    печатает диагностику, и повторный вызов дублировал бы её в выводе.
    """
    panel = add_rolling_features(load_panel())
    panel["range"] = (panel["high"] - panel["low"]) / panel["close"]
    computed = fx.compute(panel)

    universe = pd.read_parquet(UNIVERSE)
    universe["date"] = pd.to_datetime(universe["date"], utc=True)
    data = universe.merge(computed, on=["symbol", "date"], how="left")
    data = data.merge(panel[["symbol", "date", "range"]], on=["symbol", "date"], how="left")

    data["shortable"] = attach_shortable(data, PERP)
    data["ret"] = winsorize_within_date(data, "fwd_ret_7d")
    data["spread"] = spread_estimate(data)

    # Модель издержек считает участие в обороте и проскальзывание от СЫРЫХ
    # величин. Ранжирование затирает их значениями из диапазона -0.5..0.5, и
    # отрицательный ранг превращает проскальзывание в отрицательную издержку.
    # Держим отдельные копии, чтобы это было невозможно независимо от того,
    # какие колонки ранжируются выше по потоку.
    data["adv_raw"] = data["adv_30"]
    data["rvol_raw"] = data["rvol_30"]
    data["funding_week"] = forward_funding(data)

    return data, panel


def turnover(legs: dict[pd.Timestamp, set]) -> pd.Series:
    """Доля состава ноги, обновившаяся с прошлого ребаланса.

    Первая неделя — полный вход, поэтому оборачиваемость на ней единица.
    """
    values = {}
    previous: set = set()
    for date in sorted(legs):
        current = legs[date]
        values[date] = 1.0 if not previous else len(current - previous) / len(current)
        previous = current
    return pd.Series(values)


def leg_costs(rows: pd.DataFrame, capital_per_coin: float, turnover_rate: float) -> pd.Series:
    """Издержки ноги за неделю, в долях капитала ноги."""
    fee = TRADES_PER_REBALANCE * TAKER_FEE * turnover_rate
    half_spread = rows["spread"] / 2.0
    spread_cost = half_spread * TRADES_PER_REBALANCE * turnover_rate
    participation = (capital_per_coin / rows["adv_raw"].clip(lower=1.0)).clip(
        upper=MAX_PARTICIPATION
    )
    slippage = (
        SLIPPAGE_K
        * rows["rvol_raw"].fillna(DEFAULT_RVOL)
        * np.sqrt(participation)
        * TRADES_PER_REBALANCE
        * turnover_rate
    )
    delisting = np.where(rows["delisted"], rows["spread"] * DELISTING_SPREAD_MULTIPLIER, 0.0)
    return pd.Series(fee + spread_cost + slippage + delisting, index=rows.index)


def run(data: pd.DataFrame, signal: str, capital: float, long_only: bool = False) -> pd.DataFrame:
    table = assign_buckets(data, signal)
    top, bottom = N_BUCKETS - 1, 0

    long_rows = table[table.bucket == bottom]
    short_rows = table[(table.bucket == top) & table["shortable"]]

    long_sets = {d: set(g["symbol"]) for d, g in long_rows.groupby("date")}
    short_sets = {d: set(g["symbol"]) for d, g in short_rows.groupby("date")}
    long_to = turnover(long_sets)
    short_to = turnover(short_sets)

    legs_to_run = [("long", long_rows, long_to, 1.0)]
    if not long_only:
        legs_to_run.append(("short", short_rows, short_to, -1.0))

    records = []
    for name, rows, rates, direction in legs_to_run:
        for date, group in rows.groupby("date"):
            n = len(group)
            rate = rates.get(date, 1.0)
            per_coin = capital / max(n, 1)
            gross = direction * group["ret"].mean()
            # Фондирование: положительная ставка = лонги платят шортам,
            # поэтому длинной ноге это издержка, короткой — доход.
            funding = direction * group["funding_week"].mean()
            trading = leg_costs(group, per_coin, rate).mean()
            records.append(
                {
                    "date": date,
                    "leg": name,
                    "gross": gross,
                    "fee": TRADES_PER_REBALANCE * TAKER_FEE * rate,
                    "spread": (group["spread"] * rate).mean(),
                    "funding": funding,
                    "total_cost": trading + funding,
                    "n": n,
                    "turnover": rate,
                }
            )

    legs = pd.DataFrame(records)
    weekly = legs.groupby("date").agg(
        gross=("gross", "sum"),
        fee=("fee", "sum"),
        spread=("spread", "sum"),
        funding=("funding", "sum"),
        cost=("total_cost", "sum"),
        turnover=("turnover", "mean"),
        n=("n", "sum"),
    )
    weekly["net"] = weekly["gross"] - weekly["cost"]
    return weekly


def describe(name: str, weekly: pd.DataFrame) -> dict:
    net = weekly["net"]
    other = weekly["cost"] - weekly["fee"] - weekly["spread"] - weekly["funding"]
    return {
        "вариант": name,
        "недель": len(weekly),
        "оборачив.": f"{weekly['turnover'].mean():.0%}",
        "gross/нед": f"{weekly['gross'].mean():.3%}",
        "комиссии": f"{-weekly['fee'].mean():.3%}",
        "спред": f"{-weekly['spread'].mean():.3%}",
        "фондирование": f"{-weekly['funding'].mean():.3%}",
        "проскальз.+": f"{-other.mean():.3%}",
        "net/нед": f"{net.mean():.3%}",
        "net Sharpe": f"{annualized_sharpe(net):.2f}",
        "net t": f"{tstat(net):.2f}",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--signal", default="upside_vol")
    parser.add_argument("--capital", type=float, default=100_000.0)
    args = parser.parse_args()

    data, panel = prepare()
    data = fx.cross_sectional_rank(data, [args.signal]).dropna(subset=[args.signal, "ret"])

    print(f"сигнал: {args.signal}, капитал: ${args.capital:,.0f}")
    print(
        f"модельный спред: медиана {data['spread'].median():.4%}, "
        f"90-й перцентиль {data['spread'].quantile(0.9):.4%}\n"
    )

    ls = run(data, args.signal, args.capital, long_only=False)
    lo = run(data, args.signal, args.capital, long_only=True)

    report = pd.DataFrame([describe("long-short", ls), describe("long-only", lo)])
    print(report.to_string(index=False))

    print("\n=== стоп-кран: бычья против медвежьей фазы ===")
    btc = panel.loc[panel["symbol"] == "BTCUSDT"].set_index("date")["close"]
    trend = (btc / btc.shift(TREND_WINDOW_DAYS) - 1.0).reindex(ls.index, method="ffill")
    for label, mask in [("бычья", trend > 0), ("медвежья", trend <= 0)]:
        part = ls.loc[mask.fillna(False)]
        if len(part) < MIN_PHASE_WEEKS:
            continue
        net = part["net"]
        print(
            f"  {label:<9} недель {len(part):>3}  net/нед {net.mean():>8.3%}  "
            f"Sharpe {annualized_sharpe(net):>6.2f}"
        )

    out_path = DATA_DIR / "costs" / f"weekly_{args.signal}.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ls.to_csv(out_path, encoding="utf-8")
    print(f"\nнедельный ряд: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
