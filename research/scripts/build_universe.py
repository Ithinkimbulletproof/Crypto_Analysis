"""Вселенная на дату t и недельные форвардные доходности.

Три принципа раздела 3 соблюдаются буквально:
  1. состав определяется таким, каким он был на момент t;
  2. пары, ставшие неактивными, из истории НЕ удаляются;
  3. для отбора используется только информация, доступная до t.

Отбор на дату t: пара торговалась в этот день, имеет MIN_HISTORY_DAYS баров
до t, и её средний дневной оборот за трейлинг-окно не ниже порога. Окно
заканчивается на t включительно — закрытие дня t в этот момент уже известно,
заглядывания вперёд нет.

Делистинг — не пропуск, а реализованный убыток. Если пара исчезла внутри
недели удержания, выход считается по последнему доступному закрытию, а
позиция помечается delisted, чтобы модель издержек добавила расширение
спреда именно на этой неделе.

Смещённый вариант вселенной строится тем же кодом с флагом alive_at_end:
это и есть «сегодняшний список», обязательный для сравнения.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
PANEL = DATA_DIR / "panel" / "daily_ohlcv_usdt.parquet"
OUT_DIR = DATA_DIR / "universe"

MIN_HISTORY_DAYS = 60
VOLUME_WINDOW = 30
HOLD_DAYS = 7
REBALANCE_WEEKDAY = 0
DEAD_BUFFER_DAYS = 7

THRESHOLD_GRID = [0, 1e5, 3e5, 1e6, 3e6, 1e7]

LEVERAGE_SUFFIXES = ("UP", "DOWN", "BULL", "BEAR")

STABLE_BASES = {
    "BUSD", "USDC", "TUSD", "USDP", "DAI", "FDUSD", "EUR", "AEUR",
    "USD1", "PAX", "SUSD", "USDS", "XUSD",
}

SANITY_RETURN = 5.0

REDENOM_JUMP = 5.0
REDENOM_MIN_GAP_DAYS = 2


def redenomination_breaks(panel: pd.DataFrame) -> pd.DataFrame:
    """Точки смены номинала токена: цена скачет, потому что сменились единицы.

    Отличить деноминацию от настоящего пампа по величине скачка нельзя —
    альткоины честно делают ×5 за неделю. Надёжный признак другой: перед
    свопом биржа ОСТАНАВЛИВАЕТ торги, поэтому в барах появляется пропуск.

    DREPUSDT: 29 марта 2021 торги встают, 2 апреля пара открывается в 107.6
    раза выше (своп 1:100). WINUSDT, WRXUSDT и CFXUSDT в те же недели растут
    так же сильно, но без единого пропуска и с растущим оборотом — это
    настоящие движения, и их трогать нельзя.
    """
    ordered = panel.sort_values(["symbol", "date"])
    grouped = ordered.groupby("symbol", sort=False)
    ratio = ordered["close"] / grouped["close"].shift()
    gap = (ordered["date"] - grouped["date"].shift()).dt.days

    suspect = (
        ((ratio >= REDENOM_JUMP) | (ratio <= 1 / REDENOM_JUMP))
        & (gap >= REDENOM_MIN_GAP_DAYS)
    )
    breaks = ordered.loc[suspect, ["symbol", "date", "close"]].copy()
    breaks["ratio"] = ratio[suspect].values
    breaks["gap_days"] = gap[suspect].values
    return breaks


def drop_pre_break_history(panel: pd.DataFrame, breaks: pd.DataFrame) -> pd.DataFrame:
    """История до смены номинала выражена в других единицах — она отбрасывается.

    Склеивать её коэффициентом нельзя: за время остановки торгов цена
    двигалась и сама, так что наблюдаемое отношение не равно коэффициенту
    свопа. Честнее считать до и после разными инструментами.
    """
    if breaks.empty:
        return panel
    last_break = breaks.groupby("symbol")["date"].max()
    cutoff = panel["symbol"].map(last_break)
    return panel[cutoff.isna() | (panel["date"] >= cutoff)]


def non_coin_symbols(symbols: set[str]) -> set[str]:
    """Левериджированные токены Binance и стейблкоины — не монеты.

    UP/DOWN/BULL/BEAR — производные продукты с ежедневной ребалансировкой,
    по которым Binance периодически проводит ребейс. Ребейс выглядит в ценах
    как доходность в миллионы процентов (поймано на BNBDOWNUSDT: 0.000159 ->
    19.36 за неделю) и ломает любую кросс-секцию.

    Суффикс сам по себе ненадёжен: JUPUSDT и SYRUPUSDT кончаются на UPUSDT,
    но это обычные монеты. Поэтому требуется, чтобы остаток после снятия
    суффикса сам торговался парой к USDT — у BTCUPUSDT есть BTCUSDT, у
    JUPUSDT никакого JUSDT нет.

    Стейблкоины исключаются как бессмысленные для ранжирования по доходности.
    """
    excluded = {s for s in symbols if s[:-4] in STABLE_BASES}

    for symbol in symbols:
        if not symbol.endswith("USDT"):
            continue
        base = symbol[:-4]
        for suffix in LEVERAGE_SUFFIXES:
            if base.endswith(suffix) and f"{base[:-len(suffix)]}USDT" in symbols:
                excluded.add(symbol)
                break

    return excluded


def load_panel() -> pd.DataFrame:
    panel = pd.read_parquet(PANEL)
    panel["date"] = pd.to_datetime(panel["date"], utc=True)

    symbols = set(panel["symbol"].unique())
    excluded = non_coin_symbols(symbols)
    panel = panel[~panel["symbol"].isin(excluded)]
    print(f"исключено не-монет: {len(excluded)} "
          f"(левериджированные токены и стейблкоины), "
          f"осталось {panel.symbol.nunique()}")

    breaks = redenomination_breaks(panel)
    if not breaks.empty:
        before = len(panel)
        panel = drop_pre_break_history(panel, breaks)
        print(f"смен номинала: {len(breaks)} у {breaks.symbol.nunique()} монет, "
              f"отброшено баров до свопа: {before - len(panel):,}")
        top = breaks.nlargest(5, "ratio")[["symbol", "date", "ratio", "gap_days"]]
        for row in top.itertuples(index=False):
            print(f"    {row.symbol:<12} {row.date:%Y-%m-%d}  "
                  f"x{row.ratio:>8.1f}  пропуск {row.gap_days} дн.")

    return panel.sort_values(["symbol", "date"]).reset_index(drop=True)


def add_rolling_features(panel: pd.DataFrame) -> pd.DataFrame:
    grouped = panel.groupby("symbol", sort=False)
    panel["adv"] = grouped["quote_volume"].transform(
        lambda s: s.rolling(VOLUME_WINDOW, min_periods=VOLUME_WINDOW).mean()
    )
    panel["history_days"] = grouped.cumcount()
    return panel


def delisting_dates(panel: pd.DataFrame) -> tuple[pd.Series, pd.Timestamp]:
    """Последний бар каждой пары и дата, после которой пара считается мёртвой."""
    last_bar = panel.groupby("symbol")["date"].max()
    sample_end = panel["date"].max()
    return last_bar, sample_end - pd.Timedelta(days=DEAD_BUFFER_DAYS)


def build(panel: pd.DataFrame, min_volume: float, survivorship_free: bool) -> pd.DataFrame:
    last_bar, dead_cutoff = delisting_dates(panel)
    alive_at_end = last_bar[last_bar > dead_cutoff].index

    close = panel.pivot_table(index="date", columns="symbol", values="close")
    eligible = panel.copy()
    eligible = eligible[
        (eligible["history_days"] >= MIN_HISTORY_DAYS)
        & (eligible["adv"] >= min_volume)
    ]
    if not survivorship_free:
        eligible = eligible[eligible["symbol"].isin(alive_at_end)]

    panel_end = panel["date"].max()
    dates = sorted(close.index)
    rebal = [
        d for d in dates
        if d.weekday() == REBALANCE_WEEKDAY
        and d + pd.Timedelta(days=HOLD_DAYS) <= panel_end
    ]

    rows = []
    for t in rebal:
        members = eligible.loc[eligible["date"] == t, ["symbol", "close", "adv"]]
        if members.empty:
            continue

        exit_date = t + pd.Timedelta(days=HOLD_DAYS)
        for symbol, entry, adv in members.itertuples(index=False):
            series = close[symbol]
            future = series.loc[(series.index > t) & (series.index <= exit_date)].dropna()

            # Делистинг — это когда у пары ВООБЩЕ нет баров после даты выхода.
            # Отсутствие бара ровно на дату выхода при живой паре — это дырка
            # в торговле, а не смерть, и делистингом считаться не должно:
            # иначе флаг ловит ещё и хвост выборки, где t+7 выходит за её край,
            # и «сегодняшний список» получает 202 делистинга при нуле по смыслу.
            delisted = last_bar[symbol] < exit_date
            exit_price = future.iloc[-1] if len(future) else np.nan

            rows.append((t, symbol, entry, exit_price, adv, delisted))

    out = pd.DataFrame(rows, columns=["date", "symbol", "close", "exit_close", "adv", "delisted"])
    out["fwd_ret_7d"] = out["exit_close"] / out["close"] - 1.0
    return out


def trimmed_mean(returns: pd.Series, trim: float = 0.01) -> float:
    """Среднее с обрезкой хвостов, как в Ammann et al.

    Простое среднее недельных доходностей на этой вселенной непригодно:
    один ребейс токена сдвигает его на порядки. Обрезка не маскирует
    проблему — экстремумы отдельно выводятся в отчёт.
    """
    clean = returns.dropna()
    if clean.empty:
        return float("nan")
    return clean.clip(clean.quantile(trim), clean.quantile(1 - trim)).mean()


def summarize(name: str, uni: pd.DataFrame) -> dict:
    per_date = uni.groupby("date")["symbol"].nunique()
    delisted = uni[uni["delisted"]]
    returns = uni["fwd_ret_7d"]
    return {
        "вариант": name,
        "ребалансов": len(per_date),
        "монет медиана": int(per_date.median()),
        "монет мин": int(per_date.min()),
        "делистингов": len(delisted),
        "дох. на делистинге": (f"{trimmed_mean(delisted['fwd_ret_7d']):.2%}"
                               if len(delisted) else "-"),
        "нед. дох. медиана": f"{returns.median():.3%}",
        "нед. дох. среднее": f"{trimmed_mean(returns):.3%}",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-volume", type=float, default=1e6,
                        help="порог среднего дневного оборота в USDT")
    parser.add_argument("--grid", action="store_true",
                        help="только показать размер вселенной по сетке порогов")
    parser.add_argument("--bias-grid", action="store_true",
                        help="смещение выживания по сетке порогов оборота")
    args = parser.parse_args()

    panel = add_rolling_features(load_panel())
    print(f"панель: {len(panel):,} строк, {panel.symbol.nunique()} символов, "
          f"{panel.date.min():%Y-%m-%d} .. {panel.date.max():%Y-%m-%d}\n")

    if args.grid:
        print("размер вселенной по порогу оборота (survivorship-free):")
        print(f"{'порог USDT':>12}{'медиана':>10}{'мин':>7}{'макс':>7}")
        for threshold in THRESHOLD_GRID:
            uni = build(panel, threshold, survivorship_free=True)
            per_date = uni.groupby("date")["symbol"].nunique()
            print(f"{threshold:>12,.0f}{per_date.median():>10.0f}"
                  f"{per_date.min():>7.0f}{per_date.max():>7.0f}")
        return 0

    if args.bias_grid:
        # Проверка конструкции, а не измерение: смещение обязано РАСТИ при
        # снижении порога, потому что низкий порог пускает во вселенную те
        # самые умирающие монеты. Если оно не растёт — сломано построение.
        print("смещение выживания по порогу оборота:")
        print(f"{'порог USDT':>12}{'монет':>8}{'делистингов':>13}"
              f"{'разрыв/нед':>12}{'разрыв/год':>12}")
        for threshold in THRESHOLD_GRID:
            free_u = build(panel, threshold, survivorship_free=True)
            biased_u = build(panel, threshold, survivorship_free=False)
            gap = free_u["fwd_ret_7d"].mean() - biased_u["fwd_ret_7d"].mean()
            n_coins = int(free_u.groupby("date")["symbol"].nunique().median())
            print(f"{threshold:>12,.0f}{n_coins:>8}"
                  f"{int(free_u['delisted'].sum()):>13}"
                  f"{gap:>11.4%}{((1 + gap) ** 52 - 1):>12.2%}")
        return 0

    free = build(panel, args.min_volume, survivorship_free=True)
    biased = build(panel, args.min_volume, survivorship_free=False)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    free.to_parquet(OUT_DIR / "universe_survivorship_free.parquet", index=False)
    biased.to_parquet(OUT_DIR / "universe_biased_today.parquet", index=False)

    report = pd.DataFrame([
        summarize("survivorship-free", free),
        summarize("сегодняшний список", biased),
    ])
    print(f"порог оборота: {args.min_volume:,.0f} USDT\n")
    print(report.to_string(index=False))

    extreme = free[free["fwd_ret_7d"].abs() > SANITY_RETURN]
    if len(extreme):
        print(f"\nВНИМАНИЕ: {len(extreme)} наблюдений с |доходностью| > "
              f"{SANITY_RETURN:.0%} за неделю. Это похоже на деноминацию или "
              f"миграцию токена, а не на доходность — проверить перед сортами:")
        print(extreme.nlargest(8, "fwd_ret_7d")[
            ["date", "symbol", "close", "exit_close", "fwd_ret_7d"]
        ].to_string(index=False))

    gap = trimmed_mean(free["fwd_ret_7d"]) - trimmed_mean(biased["fwd_ret_7d"])
    print(f"\nсмещение выживания на недельной доходности "
          f"(free минус biased): {gap:.4%}")
    print(f"в годовом выражении: {((1 + gap) ** 52 - 1):.2%}")
    print(f"для сравнения, Ammann et al. на equal-weighted: -0.934% в неделю, "
          f"-62.19% в год")
    return 0


if __name__ == "__main__":
    sys.exit(main())
