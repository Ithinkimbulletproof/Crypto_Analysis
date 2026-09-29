"""Общие части экспериментов A и B: исправления И1–И5 и правила вердикта.

Всё, что здесь зафиксировано, объявлено в README (раздел «Эксперименты A и B:
предрегистрация») ДО кода и до первого взгляда на доходности. Код закрытого
исследования не меняется: функции ниже — новые, а старые модули только
переиспользуются.

  И1 — разрыв номинала: история до разрыва — отдельный инструмент, а не
       удаляется задним числом (поправка 4: без этого из выборки пропадал
       крах Terra);
  И2 — наблюдение, у которого бар дня t — последний бар пары, исключается;
       флаг делистинга — на неделю, в окно (t, t+7] которой попал последний
       бар, включая t+7 (поправка 5);
  И3 — перп сопоставляется со спотом по явной таблице (fetch_perp_data);
  И4 — перп жив в день d, если у него есть бар с trades > 0 и volume > 0;
       начисления в дни, когда перп не жив, отбрасываются (поправка 8);
  И5 — окно фондирования — начисления дней t+1..t+7 (поправка 3).
"""

import numpy as np
import pandas as pd

from . import build_universe as bu
from . import deflated_and_walkforward as dw
from . import evaluate_net_alpha as ev
from . import factors as fx
from .common import DATA_DIR, annualized_sharpe, tstat, winsorize_within_date
from .funding_neutral_sorts import trial_threshold_sigma

PERP_PANEL = DATA_DIR / "panel" / "daily_perp_usdt.parquet"
FUNDING_BY_SPOT = DATA_DIR / "costs" / "funding_by_spot.parquet"

# Счётчик попыток экспериментов A и B (README: спотовый лонг upside_vol — 32,
# A — 33, B — 34; обе судятся при N = 34 независимо от порядка прогона).
# Счётчик закрытого исследования, funding_neutral_sorts.TRIALS_TOTAL = 31, не
# трогается: при нём вынесен вердикт попытки 31.
TRIALS_AB = 34

# Правило t: меньшая из обычной и HAC (Ньюи-Уэст, Бартлетт, 8 лагов — около
# двух месяцев, типичная длительность режима фондирования; не подбирается).
NW_LAGS = 8

# Подпериод устойчивости — тестовый период walk-forward закрытого
# исследования: индекс MIN_TRAIN_WEEKS + PURGE_WEEKS = 79 в календаре из 286
# понедельников. Задан ДАТОЙ, чтобы пропуски в ряде эксперимента его не сдвигали.
SUBPERIOD_START = pd.Timestamp("2022-09-12", tz="UTC")

# Выборка зафиксирована предрегистрацией: 286 понедельников 2021-03-08 ..
# 2026-08-24, из них 207 в подпериоде. Данные обрезаются по концу недели
# удержания последней даты, чтобы дозагрузка архива не сдвинула ни календарь,
# ни правило делистинга «последний бар раньше конца панели».
SAMPLE_END = pd.Timestamp("2026-08-24", tz="UTC")
PANEL_END = SAMPLE_END + pd.Timedelta(days=7)
EXPECTED_WEEKS = 286
EXPECTED_SUBPERIOD_WEEKS = 207

# Границы «t не доказан» / «нет эффекта» в таблицах исходов.
T_WEAK = 1.0

# Порог поломки данных: доля удерживаемых пар-дней (A) или шортабельных
# монето-недель (B) без цены или без начисления.
MAX_BROKEN_SHARE = 0.02

# Неделя удержания в днях: окно фондирования и доходности.
HOLD_WINDOW = 7

# Суффикс инструмента до разрыва номинала: LUNAUSDT~0 — старая LUNA.
PRE_BREAK_SEP = "~"


def verdict_threshold() -> float:
    """trial_threshold_sigma(34) = 2.1245; в README округлённо 2.125."""
    return trial_threshold_sigma(TRIALS_AB)


def check_calendar(calendar: pd.DatetimeIndex) -> None:
    """Поломка, если календарь не тот, что зарегистрирован."""
    problems = []
    if len(calendar) != EXPECTED_WEEKS:
        problems.append(f"недель {len(calendar)} вместо {EXPECTED_WEEKS}")
    if len(calendar) and calendar[-1] != SAMPLE_END:
        problems.append(f"последняя дата {calendar[-1]:%Y-%m-%d} вместо {SAMPLE_END:%Y-%m-%d}")
    start = dw.MIN_TRAIN_WEEKS + dw.PURGE_WEEKS
    if len(calendar) > start and calendar[start] != SUBPERIOD_START:
        problems.append(f"дата {start} — {calendar[start]:%Y-%m-%d}, а не начало подпериода")
    inside = int(((calendar >= SUBPERIOD_START) & (calendar <= SAMPLE_END)).sum())
    if inside != EXPECTED_SUBPERIOD_WEEKS:
        problems.append(f"в подпериоде {inside} недель вместо {EXPECTED_SUBPERIOD_WEEKS}")
    if problems:
        raise RuntimeError(
            "поломка: календарь не совпадает с предрегистрацией — " + "; ".join(problems)
        )


# ════════════════════════════════════════════════════════════════
# И1. Разрыв номинала: отдельный инструмент вместо удаления истории
# ════════════════════════════════════════════════════════════════


def split_pre_break_history(panel: pd.DataFrame, breaks: pd.DataFrame) -> pd.DataFrame:
    """Бары до каждого разрыва становятся отдельным инструментом.

    drop_pre_break_history удаляла их: исключение прошлого по событию, которое
    случится в будущем. Здесь история до k-го разрыва получает символ
    ``<символ>~k``, последний (текущий) инструмент сохраняет исходный символ.
    Колонка ``base`` хранит биржевой символ — по нему ищется перп.

    Скользящие окна (60 баров, оборот, факторы, F, TI7) считаются по символу,
    поэтому через разрыв они не проходят.
    """
    out = panel.copy()
    out["base"] = out["symbol"]
    if breaks.empty:
        return out
    for symbol, dates in breaks.groupby("symbol")["date"]:
        ordered = pd.DatetimeIndex(sorted(dates))
        mask = out["symbol"] == symbol
        # Номер инструмента = число разрывов не позже даты бара.
        segment = ordered.searchsorted(out.loc[mask, "date"], side="right")
        last = len(ordered)
        out.loc[mask, "symbol"] = [
            symbol if k == last else f"{symbol}{PRE_BREAK_SEP}{k}" for k in segment
        ]
    return out


def load_panel_split(path=None) -> pd.DataFrame:
    """Панель как в build_universe.load_panel, но с И1 вместо удаления истории.

    path — другой файл панели (попытка 35 читает панель с 2017-08); по
    умолчанию — панель закрытого исследования.
    """
    panel = pd.read_parquet(bu.PANEL if path is None else path)
    panel["date"] = pd.to_datetime(panel["date"], utc=True)
    excluded = bu.non_coin_symbols(set(panel["symbol"].unique()))
    panel = panel[~panel["symbol"].isin(excluded)]
    breaks = bu.redenomination_breaks(panel)
    panel = split_pre_break_history(panel, breaks)
    print(
        f"панель: {len(panel):,} строк; не-монет исключено {len(excluded)}; "
        f"разрывов номинала {len(breaks)} — история до них отдельными инструментами"
    )
    return panel.sort_values(["symbol", "date"]).reset_index(drop=True)


# ════════════════════════════════════════════════════════════════
# И2. Делистинг
# ════════════════════════════════════════════════════════════════


def apply_delisting_rule(universe: pd.DataFrame, panel: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Исключает (монета, t) с последним баром в день t и переставляет флаг.

    Бар дня t, который оказался последним, — неполный: торги остановлены
    внутри дня, вход по close t невозможен, а делистинг биржа объявляет
    заранее. Убыток держателя уже реализован на неделе t-7 с выходом по
    последнему close. Флаг ставится на неделю, в окно (t, t+7] которой попал
    последний бар, ВКЛЮЧАЯ t+7 — строгое сравнение build_universe теряло
    именно эти недели. Бар, совпавший с концом панели, делистингом не считается
    (дефект 2 из «Что ломалось по дороге»).
    """
    last_bar = panel.groupby("symbol")["date"].max()
    panel_end = panel["date"].max()
    last = universe["symbol"].map(last_bar)
    dead_at_entry = last == universe["date"]
    kept = universe[~dead_at_entry].copy()
    last = last[~dead_at_entry]
    exit_date = kept["date"] + pd.Timedelta(days=bu.HOLD_DAYS)
    kept["delisted"] = (last <= exit_date) & (last < panel_end)
    if kept["fwd_ret_7d"].isna().any():
        broken = kept[kept["fwd_ret_7d"].isna()][["date", "symbol"]]
        raise ValueError(
            f"после И2 остались строки без цены выхода ({len(broken)}): это поломка, "
            f"а не вердикт:\n{broken.head(10).to_string(index=False)}"
        )
    return kept.reset_index(drop=True), int(dead_at_entry.sum())


def build_corrected_universe(panel: pd.DataFrame, min_volume: float = 1e6) -> pd.DataFrame:
    """Вселенная без смещения выживания с И1 и И2. panel — из load_panel_split
    с add_rolling_features."""
    universe = bu.build(panel, min_volume, survivorship_free=True)
    universe, dropped = apply_delisting_rule(universe, panel)
    base = panel.drop_duplicates("symbol").set_index("symbol")["base"]
    universe["base"] = universe["symbol"].map(base)
    print(
        f"вселенная: {len(universe):,} наблюдений, {universe.symbol.nunique()} инструментов, "
        f"{universe.date.nunique()} дат; исключено по И2: {dropped}; "
        f"делистингов: {int(universe.delisted.sum())}"
    )
    return universe


# ════════════════════════════════════════════════════════════════
# И3–И5. Перп: живость, фондирование, окно
# ════════════════════════════════════════════════════════════════


def load_perp() -> pd.DataFrame:
    """Дневные бары перпов в единицах спота (symbol — биржевой символ спота)."""
    perp = pd.read_parquet(PERP_PANEL)
    perp["date"] = pd.to_datetime(perp["date"], utc=True)
    perp["alive"] = (perp["trades"] > 0) & (perp["volume"] > 0)
    return perp


def alive_funding(perp: pd.DataFrame) -> pd.DataFrame:
    """Начисления только в дни, когда перп жив (И4): остальное — фантом архива."""
    funding = pd.read_parquet(FUNDING_BY_SPOT)
    funding["date"] = pd.to_datetime(funding["date"], utc=True)
    alive = perp.loc[perp["alive"], ["symbol", "date"]]
    return funding.merge(alive, on=["symbol", "date"], how="inner")


def attach_alive(data: pd.DataFrame, perp: pd.DataFrame, key: str = "base") -> pd.Series:
    """Жив ли перп монеты в день строки (И3–И4)."""
    alive = set(
        zip(perp.loc[perp["alive"], "symbol"], perp.loc[perp["alive"], "date"], strict=True)
    )
    return pd.Series(
        [(s, d) in alive for s, d in zip(data[key], data["date"], strict=True)],
        index=data.index,
    )


def _window_sum(data: pd.DataFrame, funding: pd.DataFrame, first: int, key: str) -> pd.Series:
    """Сумма дневных начислений за дни t+first .. t+first+6 для каждой строки data.

    Календарь — ПОЛНЫЙ ряд дней с запасом в неделю по краям, а не только дни,
    в которые у символа были начисления. ev.weekly_funding строит календарь по
    датам самого символа, и для перпа, чьи начисления начинаются позже t, сумма
    вперёд у него терялась бы целиком.
    """
    daily = funding.pivot_table(
        index="date", columns="symbol", values="funding_daily", aggfunc="sum"
    )
    days = pd.date_range(
        daily.index.min() - pd.Timedelta(days=HOLD_WINDOW + 1),
        daily.index.max() + pd.Timedelta(days=HOLD_WINDOW + 1),
        freq="D",
    )
    daily = daily.reindex(days).fillna(0.0)
    # rolling на дате t+first+6 покрывает t+first..t+first+6; сдвиг возвращает его на t.
    window = daily.rolling(HOLD_WINDOW, min_periods=1).sum().shift(-(first + HOLD_WINDOW - 1))
    long = window.stack().rename("week").reset_index()
    long.columns = ["date", "symbol", "week"]
    keyed = data[[key, "date"]].rename(columns={key: "symbol"})
    merged = keyed.merge(long, on=["symbol", "date"], how="left")
    if len(merged) != len(data):
        raise ValueError("фондирование размножило строки: (symbol, date) не уникальна")
    return pd.Series(merged["week"].fillna(0.0).to_numpy(), index=data.index)


def forward_funding_shifted(
    data: pd.DataFrame, funding: pd.DataFrame, key: str = "base"
) -> pd.Series:
    """Сумма начислений за дни t+1..t+7 (И5): позиция открыта по close t."""
    return _window_sum(data, funding, first=1, key=key)


def forward_funding_closed_window(
    data: pd.DataFrame, funding: pd.DataFrame, key: str = "base"
) -> pd.Series:
    """Окно закрытого исследования, дни t..t+6 — только для диагностики B."""
    return _window_sum(data, funding, first=0, key=key)


def missing_funding_weeks(
    data: pd.DataFrame, perp: pd.DataFrame, funding: pd.DataFrame, key: str = "base"
) -> pd.Series:
    """Есть ли в днях t+1..t+7 день, когда перп жив, а начисления нет."""
    alive = perp.loc[perp["alive"], ["symbol", "date"]].copy()
    have = set(zip(funding["symbol"], funding["date"], strict=True))
    alive["gap"] = [(s, d) not in have for s, d in zip(alive["symbol"], alive["date"], strict=True)]
    gaps = alive.loc[alive["gap"], ["symbol", "date"]].assign(gap=1.0)
    if gaps.empty:
        return pd.Series(False, index=data.index)
    gaps = gaps.rename(columns={"gap": "funding_daily"})
    counted = forward_funding_shifted(data, gaps, key=key)
    return counted > 0


# ════════════════════════════════════════════════════════════════
# Подготовка данных: аналог evaluate_net_alpha.prepare с И1–И5
# ════════════════════════════════════════════════════════════════


def prepare_corrected(
    with_returns: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(наблюдения, спотовая панель, перпы, живое фондирование).

    Без with_returns доходности выхода удаляются из таблицы: шаг 1 прогона
    (санитарный отчёт) не должен иметь к ним доступа даже случайно.
    """
    panel = load_panel_split()
    panel = bu.add_rolling_features(panel[panel["date"] <= PANEL_END].copy())
    panel["range"] = (panel["high"] - panel["low"]) / panel["close"]
    computed = fx.compute(panel)
    universe = build_corrected_universe(panel)

    data = universe.merge(computed, on=["symbol", "date"], how="left")
    data = data.merge(panel[["symbol", "date", "range"]], on=["symbol", "date"], how="left")

    perp = load_perp()
    perp = perp[perp["date"] <= PANEL_END].copy()
    funding = alive_funding(perp)
    data["shortable"] = attach_alive(data, perp)
    data["spread"] = ev.spread_estimate(data)
    data["adv_raw"] = data["adv_30"]
    data["rvol_raw"] = data["rvol_30"]
    data["funding_week"] = forward_funding_shifted(data, funding)
    if with_returns:
        data["ret"] = winsorize_within_date(data, "fwd_ret_7d")
    else:
        data = data.drop(columns=["fwd_ret_7d", "exit_close"])
    return data, panel, perp, funding


# ════════════════════════════════════════════════════════════════
# Вердикт
# ════════════════════════════════════════════════════════════════


def hac_tstat(series: pd.Series, lags: int = NW_LAGS) -> float:
    """t среднего с ошибкой Ньюи-Уэста (Бартлетт, без поправки на малую выборку)."""
    x = pd.Series(series).dropna().to_numpy(dtype=float)
    n = x.size
    if n < 3:
        return float("nan")
    e = x - x.mean()
    s = e @ e / n
    for k in range(1, min(lags, n - 1) + 1):
        s += 2.0 * (1.0 - k / (lags + 1.0)) * (e[k:] @ e[:-k]) / n
    if not np.isfinite(s) or s <= 0:
        return float("nan")
    return float(x.mean() / np.sqrt(s / n))


def verdict_t(series: pd.Series) -> float:
    """t по правилу README: меньшая из обычной и HAC. NaN, если хоть одна NaN."""
    plain = tstat(series)
    hac = hac_tstat(series)
    if not (np.isfinite(plain) and np.isfinite(hac)):
        return float("nan")
    return min(plain, hac)


def on_calendar(weekly: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """Недельный ряд на полном календаре: дата без позиции — нули, а не пропуск.

    Нулями заполняются только ОТСУТСТВУЮЩИЕ даты; NaN внутри посчитанной недели
    — поломка, а не ноль.
    """
    if weekly.isna().any().any():
        bad = weekly[weekly.isna().any(axis=1)].index
        raise RuntimeError(f"поломка: NaN в посчитанных неделях {list(bad[:5])}")
    out = weekly.reindex(calendar)
    return out.fillna(0.0)


def missing_weeks(weekly: pd.DataFrame, calendar: pd.DatetimeIndex) -> int:
    """Сколько дат календаря ряд не покрыл (они идут в ряд нулями)."""
    return len(calendar.difference(weekly.index))


def subperiod_sharpe(net: pd.Series) -> float:
    inside = (net.index >= SUBPERIOD_START) & (net.index <= SAMPLE_END)
    return annualized_sharpe(net[inside])


def subperiod_passes(sharpe: float) -> bool:
    """Порог — dw.MIN_OOS_SHARPE, импортируется, чтобы ветки судились одной меркой."""
    return bool(np.isfinite(sharpe) and sharpe > dw.MIN_OOS_SHARPE)


def max_drawdown_of_sum(net: pd.Series) -> float:
    """Просадка СУММЫ недельных net: накопление от нуля, пик к последующему минимуму."""
    cum = np.concatenate([[0.0], np.cumsum(pd.Series(net).fillna(0.0).to_numpy(dtype=float))])
    peak = np.maximum.accumulate(cum)
    return float(np.max(peak - cum))


def tail_ok(net: pd.Series) -> bool:
    """Худший эпизод отыгрывается не дольше года средней доходности."""
    mean = float(pd.Series(net).mean())
    if not np.isfinite(mean) or mean <= 0:
        return False
    return max_drawdown_of_sum(net) <= 52.0 * mean


def classify(
    t_net: float,
    t_gross: float,
    subperiod_ok: bool,
    tail_passed: bool = True,
    threshold: float | None = None,
) -> tuple[str, str]:
    """Исход по таблице README: строки сверху вниз, первая подошедшая.

    Для B tail_passed = True (условия хвоста у B нет). NaN в t проваливает
    любое сравнение и ведёт в последнюю строку.
    """
    thr = verdict_threshold() if threshold is None else threshold
    net_sig = bool(t_net > thr)
    gross_sig = bool(t_gross > thr)
    if net_sig and subperiod_ok and tail_passed:
        return "1", "эффект есть: все условия выполнены"
    if net_sig:
        failed = [
            name for name, ok in (("подпериод", subperiod_ok), ("хвост", tail_passed)) if not ok
        ]
        return "2а", f"net значим, но не держится: провалено — {', '.join(failed)}"
    if gross_sig and T_WEAK < t_net <= thr:
        return "2б", "gross значим, net не доказан (не «съедают издержки»)"
    if gross_sig and t_net <= T_WEAK:
        return "2в", "gross значим, net съедают издержки"
    if T_WEAK < t_gross <= thr:
        return "3", "gross не доказан: мощности не хватает"
    return "4", "эффекта нет"


def phase_report(net: pd.Series, panel: pd.DataFrame) -> list[str]:
    """Бычья и медвежья фазы по 90-дневному изменению BTC, как в evaluate_net_alpha."""
    btc = panel.loc[panel["symbol"] == "BTCUSDT"].set_index("date")["close"]
    trend = (btc / btc.shift(ev.TREND_WINDOW_DAYS) - 1.0).reindex(net.index, method="ffill")
    lines = []
    for label, mask in (("бычья", trend > 0), ("медвежья", trend <= 0)):
        part = net[mask.fillna(False)]
        if len(part) < ev.MIN_PHASE_WEEKS:
            continue
        lines.append(
            f"  {label:<9} недель {len(part):>3}  net/нед {part.mean():>8.3%}  "
            f"Sharpe {annualized_sharpe(part):>6.2f}"
        )
    return lines
