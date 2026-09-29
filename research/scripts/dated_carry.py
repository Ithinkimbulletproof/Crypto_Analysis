"""Попытка 36: календарный карри на квартальном базисе.

Спецификация — README, раздел «Попытка 36: календарный карри на квартальном
базисе — предрегистрация». Здесь она исполняется, а не придумывается.

Рукав монеты X ∈ {BTC, ETH}: монеты лежат залогом в кошельке COIN-M, шорт 1×
квартального инверсного контракта той же монеты с номиналом H = монеты · F.
Баланс в монете при цене F: c + H·(1/F − 1/F₀); стоимость рукава — баланс × S.
Недельная доходность без сделок — (S₁/S₀)·(F₀/F₁) − 1: только изменение F/S.
Перекладка — в понедельник недели экспирации по close: откупить истекающий
контракт, открыть следующий на весь баланс. Спот покупается один раз
(2021-03-08) и продаётся в конце (2026-08-31).

Ряд вердикта — премия над 3M T-bill: E_t = r_t − y_k · 7/365.25, где y_k —
ставка квартала, в который попала дата входа в цикл k, в облигационном
эквиваленте. Вердикт — t по пяти годичным блокам P_pk (Ibragimov–Müller) в
сигмах; правило t проекта — только диагностика.

Прогон в два шага (README, «Один прогон»):
    python -m research.scripts.dated_carry --sanity   # без доходностей и без базиса
    python -m research.scripts.dated_carry            # доходности и вердикт

Вход:  data/panel/daily_dated_futures.parquet (fetch_dated_futures),
       data/panel/daily_ohlcv_usdt_2017.parquet (build_daily_panel_2017),
       data/costs/spread_model.json (calibrate_spread), data/costs/funding.parquet.
Выход: data/costs/dated_carry_weekly.csv, data/costs/dated_carry_cycles.csv,
       data/costs/dated_spreads.json.
Код возврата 1 при любом исходе, кроме «1» — это стоп-кран.
"""

from __future__ import annotations

import argparse
import io
import itertools
import json
import sys
import zipfile
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from scipy import stats

from . import binance_archive as ba
from . import evaluate_net_alpha as ev
from . import experiment_common as ec
from .common import DATA_DIR, annualized_sharpe
from .funding_neutral_sorts import trial_threshold_sigma

FUT_PANEL = DATA_DIR / "panel" / "daily_dated_futures.parquet"
SPOT_PANEL = DATA_DIR / "panel" / "daily_ohlcv_usdt_2017.parquet"
FUNDING = DATA_DIR / "costs" / "funding.parquet"
SPREADS = DATA_DIR / "costs" / "dated_spreads.json"
OUT = DATA_DIR / "costs" / "dated_carry_weekly.csv"
OUT_CYCLES = DATA_DIR / "costs" / "dated_carry_cycles.csv"

# Счётчик: попыток 35, эта — 36-я. Счётчики 31, 34 и 35 не трогаются.
TRIALS = 36

COINS = ("BTC", "ETH")
ALT_COINS = ("BNB", "XRP", "ADA", "LINK", "BCH", "DOT", "LTC", "SOL")
MULTIPLIER = {"BTC": 100.0}
DEFAULT_MULTIPLIER = 10.0
CAPITAL = 100_000.0

FEE_FUT = 0.00055  # taker, соглашение проекта (Bybit VIP 0; COIN-M VIP 0 — 0.05%)
FEE_FUT_MAKER = 0.0002  # только диагностика
FEE_SPOT = 0.0010
SPOT_SPREAD_MULTIPLIER = 2.0  # модель спреда откалибрована на перпах; спот — × 2, как A и 35
FUT_SPREAD_MULTIPLIER = 2.0  # удвоенный максимум дневных медиан котировочного спреда
DELISTING_SPREAD_MULTIPLIER = 3.0
SPREAD_DAYS = ("2023-06-14", "2023-09-13", "2023-12-13", "2024-03-13")

MARK_MAX_SHARE = 0.02
SPOT_MISSING_MAX_SHARE = 0.01
SPOT_STALE_DAYS = 2
UNIT_BAND = (0.5, 2.0)
MULTIPLIER_BAND = (0.97, 1.03)
ALT_MIN_NOTIONAL = 1e6
N_BLOCKS = 5

UTC = "UTC"
P_START = pd.Timestamp("2021-03-08", tz=UTC)
SAMPLE_END = ec.SAMPLE_END  # 2026-08-24
BOOK_END = ec.PANEL_END  # 2026-08-31: закрытие книги
PK_START = pd.Timestamp("2021-11-08", tz=UTC)
WINDOWS = {
    "M": (P_START, pd.Timestamp("2021-11-01", tz=UTC)),
    "B": (PK_START, pd.Timestamp("2022-11-14", tz=UTC)),
    "P_post": (pd.Timestamp("2022-11-21", tz=UTC), SAMPLE_END),
    "A/B": (pd.Timestamp("2022-09-12", tz=UTC), SAMPLE_END),
}
EXPECTED = {"P": 286, "P_pk": 251, "blocks": [51, 50, 50, 50, 50], "rolls": 22}

# 3-месячный T-bill, вторичный рынок, дисконтная ставка, % годовых,
# приблизительные квартальные средние (зарегистрированная таблица).
TBILL = {
    2021: (0.05, 0.03, 0.05, 0.05),
    2022: (0.30, 1.10, 2.70, 4.05),
    2023: (4.65, 5.10, 5.30, 5.30),
    2024: (5.25, 5.25, 5.00, 4.45),
    2025: (4.25, 4.30, 4.10, 3.80),
    2026: (3.65, 3.65, 3.65, 3.65),
}

PRICE_COLUMNS = frozenset({"open", "high", "low", "close", "mark_close", "price", "S", "F"})


def threshold() -> float:
    """trial_threshold_sigma(36) = 2.1475."""
    return trial_threshold_sigma(TRIALS)


def bey(discount_pct: float) -> float:
    """Дисконтная ставка T-bill (%, 91 день) в облигационный эквивалент, доля."""
    d = discount_pct / 100.0
    return 365.0 * d / (360.0 - 91.0 * d)


def tbill_rate(date: pd.Timestamp) -> float:
    """Ставка квартала даты, облигационный эквивалент, доля годовых."""
    return bey(TBILL[date.year][(date.month - 1) // 3])


def multiplier(coin: str) -> float:
    return MULTIPLIER.get(coin, DEFAULT_MULTIPLIER)


# ════════════════════════════════════════════════════════════════
# Статистика вердикта
# ════════════════════════════════════════════════════════════════


def im_z(series, n_blocks: int = N_BLOCKS) -> tuple[float, float, list[float]]:
    """(z в сигмах, t по средним блоков, средние блоков) — Ibragimov–Müller.

    Блоки — np.array_split подряд идущих недель; t приводится к сигмам через
    распределение Стьюдента с n_blocks − 1 степенями свободы.
    """
    x = np.asarray(series, dtype=float)
    if x.size < n_blocks or not np.isfinite(x).all():
        return float("nan"), float("nan"), []
    means = [float(b.mean()) for b in np.array_split(x, n_blocks)]
    sd = float(np.std(means, ddof=1))
    if not np.isfinite(sd) or sd <= 0:
        return float("nan"), float("nan"), means
    t = float(np.mean(means) / (sd / np.sqrt(n_blocks)))
    z = float(stats.norm.ppf(stats.t.cdf(t, n_blocks - 1)))
    return z, t, means


def roll_sampled_drawdown(excess: np.ndarray, roll_flags: np.ndarray) -> float:
    """Просадка накопленной суммы премии в точках перекладки, в начале и в конце.

    Точка i — сумма недель до недели i; недели перекладки — roll_flags.
    """
    x = np.asarray(excess, dtype=float)
    cum = np.concatenate([[0.0], np.cumsum(x)])
    idx = np.unique(np.concatenate([[0], np.flatnonzero(roll_flags), [x.size]]))
    c = cum[idx]
    return float(np.max(np.maximum.accumulate(c) - c))


def im_interval(means, q: float) -> tuple[float, float]:
    """Интервал Ibragimov–Müller: среднее средних блоков ± q · sd(блоков) / √n.

    Центр — тот же, что у t_IM, поэтому ноль вне интервала с q = t₀.₉₇₅ тогда и
    только тогда, когда |t_IM| > t₀.₉₇₅. Недельное среднее при неравных блоках
    (51/50/50/50/50) сдвигает центр — так было до ревью после шага 2.
    """
    m = np.asarray(means, dtype=float)
    centre = float(m.mean())
    half = q * float(np.std(m, ddof=1)) / np.sqrt(m.size)
    return centre - half, centre + half


def rate_shifted_excess(excess, dy: float):
    """Недельная премия при ставке, сдвинутой на dy годовых: ставка выше — премия ниже."""
    return excess - dy * 7.0 / 365.25


def rounding_error(notional, mult: float):
    """Ошибка округления номинала до целого числа контрактов, USD."""
    x = np.asarray(notional, dtype=float) / mult
    out = np.abs(np.round(x) - x) * mult
    return pd.Series(out, index=notional.index) if isinstance(notional, pd.Series) else out


def c3_passes(excess: np.ndarray, roll_flags: np.ndarray) -> bool:
    mean = float(np.mean(excess))
    if not np.isfinite(mean) or mean <= 0:
        return False
    return roll_sampled_drawdown(excess, roll_flags) <= 52.0 * mean


def classify36(
    z_net: float, z_gross: float, c2: bool, c3: bool, mean_net: float, thr: float | None = None
) -> tuple[str, str]:
    """Исход по таблице README: строки сверху вниз, первая подошедшая."""
    thr = threshold() if thr is None else thr
    c1 = bool(z_net > thr)
    if c1 and c2 and c3:
        return "1", "премия над ставкой есть, в BTC и без хвоста"
    if c1 and not c3:
        return "2а", "премия есть, но реализованная просадка длиннее года премии"
    if c1:
        return "2б", "премия только в ETH: в BTC её не видно"
    if z_gross > thr:
        return "3", "валовая премия есть, издержки VIP 0 её съедают"
    if z_net > ec.T_WEAK:
        return "4", "не доказано"
    if np.isfinite(mean_net) and mean_net > 0:
        return "5", "премии не видно"
    return "6", "после мании карри ниже ставки"


def exit_code(outcome: str) -> int:
    return 0 if outcome == "1" else 1


# ════════════════════════════════════════════════════════════════
# Календарь
# ════════════════════════════════════════════════════════════════


def calendar() -> pd.DatetimeIndex:
    return pd.date_range(P_START, SAMPLE_END, freq="7D")


def held_contract(t: pd.Timestamp, expiries: list[pd.Timestamp]) -> pd.Timestamp | None:
    """Ближайшая экспирация E > t + 7 дней (E — 08:00 UTC пятницы)."""
    limit = t + pd.Timedelta(days=7)
    later = [e for e in expiries if e > limit]
    return min(later) if later else None


def roll_flags(cal: pd.DatetimeIndex, expiries: list[pd.Timestamp]) -> np.ndarray:
    held = [held_contract(t, expiries) for t in cal]
    return np.array([i > 0 and held[i] != held[i - 1] for i in range(len(cal))])


def samples(cal: pd.DatetimeIndex, rolls: np.ndarray) -> dict:
    """Срезы календаря; поломка, если они не совпали с предрегистрацией."""
    pk = cal[cal >= PK_START]
    blocks = [len(b) for b in np.array_split(np.arange(len(pk)), N_BLOCKS)]
    problems = []
    if len(cal) != EXPECTED["P"] or cal[-1] != SAMPLE_END:
        problems.append(f"P: {len(cal)} недель, последняя {cal[-1]:%Y-%m-%d}")
    if len(pk) != EXPECTED["P_pk"]:
        problems.append(f"P_pk: {len(pk)}")
    if blocks != EXPECTED["blocks"]:
        problems.append(f"блоки {blocks}")
    if int(rolls.sum()) != EXPECTED["rolls"]:
        problems.append(f"перекладок в P {int(rolls.sum())}")
    if problems:
        raise RuntimeError(
            "поломка: выборки не совпадают с предрегистрацией — " + "; ".join(problems)
        )
    return {"P": cal, "P_pk": pk, "blocks": blocks}


def cycle_entry_dates(cal: pd.DatetimeIndex, rolls: np.ndarray) -> pd.Series:
    """Дата входа в текущий цикл для каждой недели: 2021-03-08 или последняя перекладка."""
    entry = []
    current = cal[0]
    for t, is_roll in zip(cal, rolls, strict=True):
        if is_roll:
            current = t
        entry.append(current)
    return pd.Series(entry, index=cal)


def weekly_hurdle(cal: pd.DatetimeIndex, rolls: np.ndarray) -> pd.Series:
    """Ставка, зафиксированная на цикл, в недельном выражении."""
    entry = cycle_entry_dates(cal, rolls)
    return entry.map(tbill_rate) * 7.0 / 365.25


# ════════════════════════════════════════════════════════════════
# Механика инверсного рукава
# ════════════════════════════════════════════════════════════════


def sleeve_value(coins: float, notional: float, f: float, f0: float, s: float) -> float:
    """Стоимость рукава в USD: баланс в монете с нереализованным итогом шорта × S."""
    return s * (coins + notional * (1.0 / f - 1.0 / f0))


def margin_ratio(coins: float, notional: float, f: float, f0: float, mmr: float) -> float:
    """Баланс / требование поддержания, оба в монете. При 1× равно 1/mmr."""
    balance = coins + notional * (1.0 / f - 1.0 / f0)
    return balance / (mmr * notional / f)


def unit_break_count(fut_close: pd.Series, spot_close: pd.Series) -> int:
    """Сколько понедельников F/S вне UNIT_BAND. Возвращает только число:
    шаг 1 не должен видеть ни одного уровня базиса."""
    ratio = (fut_close / spot_close).dropna()
    return int(((ratio < UNIT_BAND[0]) | (ratio > UNIT_BAND[1])).sum())


def multiplier_check(fut: pd.DataFrame) -> pd.Series:
    """Медианный множитель контракта по единицам объёма (COIN-M): объём в монете
    × close / число контрактов. Только фьючерс — спот не участвует."""
    alive = fut[(fut["trades"] > 0) & (fut["volume"] > 0)]
    implied = alive["quote_volume"] * alive["close"] / alive["volume"]
    return implied.groupby(alive["symbol"]).median()


# ════════════════════════════════════════════════════════════════
# Данные
# ════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class Costs:
    fee_fut: float = FEE_FUT
    fee_spot: float = FEE_SPOT
    slip_k: float = ev.SLIPPAGE_K
    enabled: bool = True
    price: str = "close"  # «mark» — диагностика


@dataclass
class Market:
    """Данные одной монеты: фьючерсы по (символ, дата), спот по дате."""

    coin: str
    contracts: dict  # expiry -> symbol
    fut: dict  # (symbol, date) -> dict(close, mark, alive, notional_adv, high)
    last_alive: dict  # symbol -> последняя дата живого бара
    spot: pd.DataFrame  # index date: close, adv_30, rvol_30, spread
    fut_spread: float


def load_futures(market: str = "cm") -> pd.DataFrame:
    fut = pd.read_parquet(FUT_PANEL)
    fut = fut[fut["market"] == market].copy()
    fut["date"] = pd.to_datetime(fut["date"], utc=True)
    fut["expiry"] = pd.to_datetime(fut["expiry"], utc=True)
    fut = fut[fut["date"] <= BOOK_END]
    fut["alive"] = (fut["trades"] > 0) & (fut["volume"] > 0)
    return fut


def load_spot(coins) -> pd.DataFrame:
    spot = pd.read_parquet(SPOT_PANEL)
    spot = spot[spot["symbol"].isin([f"{c}USDT" for c in coins])].copy()
    spot["date"] = pd.to_datetime(spot["date"], utc=True)
    spot = spot[spot["date"] <= BOOK_END].sort_values(["symbol", "date"])
    g = spot.groupby("symbol", sort=False)
    spot["adv_30"] = g["quote_volume"].transform(lambda s: s.rolling(30, min_periods=30).mean())
    lr = np.log(spot["close"] / g["close"].shift())
    spot["rvol_30"] = lr.groupby(spot["symbol"]).transform(
        lambda s: s.rolling(30, min_periods=15).std()
    )
    spot["range"] = (spot["high"] - spot["low"]) / spot["close"]
    spot["spread"] = ev.spread_estimate(spot) * SPOT_SPREAD_MULTIPLIER
    spot["coin"] = spot["symbol"].str.removesuffix("USDT")
    return spot


def contract_adv(fut: pd.DataFrame, coin: str, market: str = "cm") -> pd.Series:
    """Медиана дневного номинала контракта за 30 дней до даты включительно, USD."""
    alive = fut[fut["alive"]].copy()
    if market == "cm":
        alive["notional"] = alive["volume"] * multiplier(coin)
    else:
        alive["notional"] = alive["quote_volume"]
    out = []
    for sym, g in alive.groupby("symbol"):
        s = g.set_index("date")["notional"].asfreq("D")
        med = s.rolling(30, min_periods=1).median()
        out.append(pd.DataFrame({"symbol": sym, "date": med.index, "adv": med.to_numpy()}))
    return pd.concat(out, ignore_index=True).set_index(["symbol", "date"])["adv"]


def build_market(
    coin: str, fut: pd.DataFrame, spot: pd.DataFrame, fut_spread: float, market: str = "cm"
) -> Market:
    f = fut[fut["coin"] == coin]
    contracts = dict(f.drop_duplicates("symbol").set_index("expiry")["symbol"])
    adv = contract_adv(f, coin, market)
    rows = {}
    for r in f.itertuples(index=False):
        rows[(r.symbol, r.date)] = {
            "close": float(r.close),
            "mark": float(r.mark_close) if pd.notna(r.mark_close) else float("nan"),
            "alive": bool(r.alive),
            "high": float(r.high),
            "adv": float(adv.get((r.symbol, r.date), np.nan)),
        }
    last_alive = f[f["alive"]].groupby("symbol")["date"].max().to_dict()
    s = spot[spot["coin"] == coin].set_index("date")[["close", "adv_30", "rvol_30", "spread"]]
    return Market(coin, contracts, rows, last_alive, s, fut_spread)


# ════════════════════════════════════════════════════════════════
# Спреды датированных контрактов по bookTicker (только спред, не базис)
# ════════════════════════════════════════════════════════════════


def quote_spread(raw: bytes) -> float | None:
    """Медиана (ask − bid)/mid за день по котировкам ОДНОГО инструмента."""
    head = raw.split(b"\n", 1)[0].lower()
    header = 0 if head.startswith(b"update_id") else None
    names = [
        "update_id",
        "best_bid_price",
        "best_bid_qty",
        "best_ask_price",
        "best_ask_qty",
        "transaction_time",
        "event_time",
    ]
    q = pd.read_csv(
        io.BytesIO(raw),
        header=header,
        names=names if header is None else None,
        usecols=lambda c: c in ("best_bid_price", "best_ask_price"),
    )
    bid, ask = q["best_bid_price"].astype(float), q["best_ask_price"].astype(float)
    ok = (bid > 0) & (ask > bid)
    if ok.sum() < 100:
        return None
    mid = (ask[ok] + bid[ok]) / 2.0
    return float(((ask[ok] - bid[ok]) / mid).median())


def calibrate_spreads(fut: pd.DataFrame, coins) -> dict:
    """Удвоенный максимум дневных медиан спреда удерживаемого и следующего
    контрактов по SPREAD_DAYS; не ниже ev.SPREAD_FLOOR."""
    if SPREADS.exists():
        cached = json.loads(SPREADS.read_text())
        if all(c in cached for c in coins):
            return cached
    out = {}
    for coin in coins:
        expiries = sorted(fut.loc[fut["coin"] == coin, "expiry"].unique())
        symbols = dict(
            fut[fut["coin"] == coin].drop_duplicates("expiry")[["expiry", "symbol"]].values
        )
        seen = []
        for day in SPREAD_DAYS:
            t = pd.Timestamp(day, tz=UTC)
            held = held_contract(t, expiries)
            if held is None:
                continue
            nxt = [e for e in expiries if e > held]
            for e in [held, *(nxt[:1])]:
                raw = None
                try:
                    raw = ba.fetch_archive_file(symbols[e], day, "cm", "bookTicker")
                except Exception:
                    raw = None
                if raw is None:
                    continue
                try:
                    value = quote_spread(raw)
                except (zipfile.BadZipFile, ValueError):
                    value = None
                if value is not None:
                    seen.append(value)
        if seen:
            out[coin] = max(FUT_SPREAD_MULTIPLIER * max(seen), ev.SPREAD_FLOOR)
    SPREADS.parent.mkdir(parents=True, exist_ok=True)
    SPREADS.write_text(json.dumps(out, indent=1))
    return out


# ════════════════════════════════════════════════════════════════
# Рукав: недельный учёт кошелька
# ════════════════════════════════════════════════════════════════


def _price(mkt: Market, symbol: str, date: pd.Timestamp, cfg: Costs, counters: dict) -> float:
    row = mkt.fut.get((symbol, date))
    if row is None:
        return float("nan")
    if cfg.price == "mark":
        return row["mark"]
    if row["alive"]:
        return row["close"]
    counters["mark"] += 1
    return row["mark"]


def _spot(mkt: Market, date: pd.Timestamp, counters: dict) -> dict:
    s = mkt.spot
    if date in s.index:
        return s.loc[date].to_dict()
    earlier = s.loc[(s.index < date) & (s.index >= date - pd.Timedelta(days=SPOT_STALE_DAYS))]
    counters["spot_missing"] += 1
    if earlier.empty:
        return {
            "close": float("nan"),
            "adv_30": float("nan"),
            "rvol_30": float("nan"),
            "spread": float("nan"),
        }
    return earlier.iloc[-1].to_dict()


def _fut_rate(
    mkt: Market, symbol: str, date: pd.Timestamp, position: float, spot: dict, cfg: Costs
) -> dict:
    if not cfg.enabled:
        return {"fee": 0.0, "spread": 0.0, "slippage": 0.0}
    row = mkt.fut.get((symbol, date), {})
    adv = row.get("adv", np.nan)
    adv = adv if np.isfinite(adv) and adv > 0 else 1.0
    rvol = spot["rvol_30"] if np.isfinite(spot["rvol_30"]) else ev.DEFAULT_RVOL
    slip = cfg.slip_k * rvol * np.sqrt(min(position / adv, ev.MAX_PARTICIPATION))
    return {"fee": cfg.fee_fut, "spread": mkt.fut_spread / 2.0, "slippage": slip}


def _spot_rate(spot: dict, position: float, cfg: Costs) -> dict:
    if not cfg.enabled:
        return {"fee": 0.0, "spread": 0.0, "slippage": 0.0}
    adv = spot["adv_30"] if np.isfinite(spot["adv_30"]) and spot["adv_30"] > 0 else 1.0
    rvol = spot["rvol_30"] if np.isfinite(spot["rvol_30"]) else ev.DEFAULT_RVOL
    slip = cfg.slip_k * rvol * np.sqrt(min(position / adv, ev.MAX_PARTICIPATION))
    return {"fee": cfg.fee_spot, "spread": spot["spread"] / 2.0, "slippage": slip}


def _pay(book: dict, rates: dict, volume: float) -> float:
    total = 0.0
    for item, rate in rates.items():
        book[item] += rate * volume
        total += rate * volume
    return total


def run_sleeve(
    mkt: Market, cal: pd.DatetimeIndex, capital: float, cfg: Costs = Costs()
) -> pd.DataFrame:
    """Недельный ряд рукава: стоимость до сделок понедельника, издержки, перекладки.

    Строка недели t: value — стоимость по close понедельника t до сделок;
    доходность недели t — value(t+7) / value(t) − 1, издержки сделок t в неё
    входят. Последняя строка — закрытие книги 2026-08-31.
    """
    expiries = sorted(mkt.contracts)
    counters = {"mark": 0, "spot_missing": 0, "early": 0, "fut_weeks": 0}
    coins = notional = f0 = 0.0
    cash = capital
    symbol = None
    terminated = None  # контракт, досрочно закрытый до перекладки
    records = []
    dates = [*cal, BOOK_END]
    for i, t in enumerate(dates):
        final = i == len(dates) - 1
        spot = _spot(mkt, t, counters)
        s = spot["close"]
        book = {"fee": 0.0, "spread": 0.0, "slippage": 0.0, "delisting": 0.0}
        if symbol is not None:
            counters["fut_weeks"] += 1
            f = _price(mkt, symbol, t, cfg, counters)
            value = sleeve_value(coins, notional, f, f0, s)
        else:
            f = float("nan")
            value = cash
        target = None if final else mkt.contracts.get(held_contract(t, expiries))
        roll = False
        traded = False
        locked = float("nan")
        # Досрочное завершение: у контракта больше нет живых баров.
        if (
            symbol is not None
            and not final
            and mkt.last_alive.get(symbol, t) < t
            and target == symbol
        ):
            last = mkt.last_alive[symbol]
            f_last = mkt.fut[(symbol, last)]["close"]
            coins += notional * (1.0 / f_last - 1.0 / f0)
            rates = _fut_rate(mkt, symbol, last, notional, spot, cfg)
            cost = _pay(book, rates, notional)
            if cfg.enabled:
                extra = DELISTING_SPREAD_MULTIPLIER * mkt.fut_spread * notional
                book["delisting"] += extra
                cost += extra
            coins -= cost / s
            proceeds = coins * s
            cost = _pay(book, _spot_rate(spot, proceeds, cfg), proceeds)
            cash = proceeds - cost
            coins = notional = 0.0
            terminated, symbol = symbol, None
            counters["early"] += 1
            traded = True
        if final:
            if symbol is not None:
                coins += notional * (1.0 / f - 1.0 / f0)
                cost = _pay(book, _fut_rate(mkt, symbol, t, notional, spot, cfg), notional)
                coins -= cost / s
                proceeds = coins * s
                cost = _pay(book, _spot_rate(spot, proceeds, cfg), proceeds)
                cash = proceeds - cost
                coins = notional = 0.0
                symbol = None
            records.append(
                {
                    "date": t,
                    "value": value,
                    "value_after": cash,
                    **book,
                    "contract": None,
                    "roll": False,
                    "locked": np.nan,
                    "notional": 0.0,
                    "f": f,
                    "s": s,
                }
            )
            break
        if target is None:
            raise RuntimeError(f"поломка: у {mkt.coin} нет контракта на {t:%Y-%m-%d}")
        if target != symbol and target != terminated:
            terminated = None
            nxt = mkt.fut.get((target, t))
            if nxt is None or not nxt["alive"]:
                raise RuntimeError(f"поломка: нет живого бара {target} на перекладке {t:%Y-%m-%d}")
            f_new = nxt["close"] if cfg.price == "close" else nxt["mark"]
            if symbol is None:
                # вход: купить монеты на весь капитал рукава (спот)
                if coins == 0.0:
                    cost = _pay(book, _spot_rate(spot, cash, cfg), cash)
                    coins = (cash - cost) / s
                    cash = 0.0
            else:
                coins += notional * (1.0 / f - 1.0 / f0)
                cost = _pay(book, _fut_rate(mkt, symbol, t, notional, spot, cfg), notional)
                coins -= cost / s
            new_notional = coins * f_new
            cost = _pay(book, _fut_rate(mkt, target, t, new_notional, spot, cfg), new_notional)
            coins -= cost / s
            notional = coins * f_new
            f0 = f_new
            symbol = target
            roll = i > 0
            traded = True
            expiry = next(e for e, sym in mkt.contracts.items() if sym == target)
            days = (expiry - (t + pd.Timedelta(days=1))).total_seconds() / 86400.0
            locked = (f_new / s - 1.0) * 365.25 / days
        if symbol is None:
            after = cash
        else:
            # после сделок шорт открыт по f0; без сделок — переоценка по f
            after = sleeve_value(coins, notional, f0 if traded else f, f0, s)
        records.append(
            {
                "date": t,
                "value": value,
                "value_after": after,
                **book,
                "contract": symbol,
                "roll": roll,
                "locked": locked,
                "notional": notional,
                "f": f,
                "s": s,
            }
        )
    out = pd.DataFrame(records).set_index("date")
    out.attrs["counters"] = counters
    return out


def weekly_returns(sleeves: dict[str, pd.DataFrame], cal: pd.DatetimeIndex) -> pd.DataFrame:
    """Доходность недели t книги и рукавов: value(t+7) / value(t) − 1."""
    out = {}
    total = None
    for coin, sl in sleeves.items():
        v = sl["value"].to_numpy(copy=True)
        v[-1] = sl["value_after"].iloc[-1]
        out[coin] = v[1:] / v[:-1] - 1.0
        total = v if total is None else total + v
    out["book"] = total[1:] / total[:-1] - 1.0
    frame = pd.DataFrame(out, index=cal)
    costs = sum(
        sl[["fee", "spread", "slippage", "delisting"]].to_numpy()[:-1] for sl in sleeves.values()
    )
    costs[-1] += sum(
        sl[["fee", "spread", "slippage", "delisting"]].to_numpy()[-1] for sl in sleeves.values()
    )
    value = total[:-1]
    for j, item in enumerate(("fee", "spread", "slippage", "delisting")):
        frame[item] = costs[:, j] / value
    return frame


# ════════════════════════════════════════════════════════════════
# Шаг 1: санитарный отчёт без доходностей и без базиса
# ════════════════════════════════════════════════════════════════


def strip_prices(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop(columns=[c for c in df.columns if c in PRICE_COLUMNS])


def sanity(fut_meta: pd.DataFrame, spot_meta: pd.DataFrame, report: dict) -> None:
    """Отчёт шага 1. Отказывается работать, если получил цены спота и фьючерса
    вместе: уровня базиса шаг 1 видеть не должен."""
    if PRICE_COLUMNS & set(fut_meta.columns) and PRICE_COLUMNS & set(spot_meta.columns):
        raise RuntimeError("шаг 1 получил цены спота и фьючерса вместе — так быть не должно")
    print("\n=== шаг 1: санитарный отчёт (без доходностей и без базиса) ===")
    for line in report["lines"]:
        print(line)


# ════════════════════════════════════════════════════════════════


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sanity", action="store_true", help="шаг 1: без доходностей и без базиса")
    args = parser.parse_args()

    fut_all = load_futures("cm")
    fut = fut_all[fut_all["coin"].isin(COINS)]
    spot = load_spot(COINS + ALT_COINS)
    spreads = calibrate_spreads(fut_all, COINS + ALT_COINS)
    cal = calendar()
    expiries = {c: sorted(fut.loc[fut["coin"] == c, "expiry"].unique()) for c in COINS}
    rolls = roll_flags(cal, expiries["BTC"])
    if not np.array_equal(rolls, roll_flags(cal, expiries["ETH"])):
        raise RuntimeError("поломка: календари перекладок BTC и ETH разошлись")
    cuts = samples(cal, rolls)
    mult = multiplier_check(fut)
    bad_mult = [
        s
        for s, m in mult.items()
        if not (MULTIPLIER_BAND[0] <= m / multiplier(s.split("USD")[0]) <= MULTIPLIER_BAND[1])
    ]
    if bad_mult:
        raise RuntimeError(f"поломка: множитель вне допуска у {bad_mult}")
    markets = {c: build_market(c, fut, spot, spreads[c]) for c in COINS}

    # Счётчик разрывов единиц: F/S вне [1/2, 2] — только число.
    breaks = 0
    for c in COINS:
        m = markets[c]
        f_close, s_close = [], []
        for t in cal:
            sym = m.contracts[held_contract(t, sorted(m.contracts))]
            row = m.fut.get((sym, t))
            f_close.append(row["close"] if row else np.nan)
            s_close.append(m.spot["close"].get(t, np.nan))
        breaks += unit_break_count(pd.Series(f_close), pd.Series(s_close))
    if breaks:
        raise RuntimeError(f"поломка: {breaks} понедельников с F/S вне [1/2, 2]")

    thr = threshold()
    print(
        f"порог перебора trial_threshold_sigma({TRIALS}) = {thr:.4f}; "
        f"t_4 для порога {stats.t.ppf(stats.norm.cdf(thr), N_BLOCKS - 1):.3f}"
    )

    if args.sanity:
        report = sanity_lines(fut, fut_all, spot, markets, cal, rolls, cuts, mult, spreads)
        sanity(strip_prices(fut), strip_prices(spot), {"lines": report})
        return 0

    base = Costs()
    sleeves = {c: run_sleeve(markets[c], cal, CAPITAL / len(COINS), base) for c in COINS}
    gross = {
        c: run_sleeve(markets[c], cal, CAPITAL / len(COINS), replace(base, enabled=False))
        for c in COINS
    }
    counters = {c: sl.attrs["counters"] for c, sl in sleeves.items()}
    fut_weeks = sum(v["fut_weeks"] for v in counters.values())
    marks = sum(v["mark"] for v in counters.values())
    if fut_weeks and marks / fut_weeks > MARK_MAX_SHARE:
        raise RuntimeError(f"поломка: mark-цена в {marks / fut_weeks:.1%} рукаво-недель")
    spot_missing = sum(v["spot_missing"] for v in counters.values())
    if spot_missing / (len(COINS) * (len(cal) + 1)) > SPOT_MISSING_MAX_SHARE:
        raise RuntimeError("поломка: у спота нет close понедельника больше чем в 1% рукаво-недель")
    net = weekly_returns(sleeves, cal)
    grs = weekly_returns(gross, cal)
    if net.isna().any().any():
        raise RuntimeError("поломка: NaN в посчитанной неделе")
    # панель содержит бары после 2026-08-31 (окно вперёд); читать их ряд не должен
    if net.index[-1] + pd.Timedelta(days=7) > BOOK_END or any(
        sl.index.max() > BOOK_END for sl in sleeves.values()
    ):
        raise RuntimeError("поломка: в ряду есть данные позже 2026-08-31")
    hurdle = weekly_hurdle(cal, rolls)
    e = net["book"] - hurdle
    e_gross = grs["book"] - hurdle
    e_btc = net["BTC"] - hurdle
    pk = cal >= PK_START
    z, t_im, means = im_z(e[pk])
    z_g, _, _ = im_z(e_gross[pk])
    z_btc, _, _ = im_z(e_btc[pk])
    c2 = bool(z_btc > ec.T_WEAK)
    c3 = c3_passes(e[pk].to_numpy(), rolls[pk])
    mean_net = float(e[pk].mean())
    outcome, label = classify36(z, z_g, c2, c3, mean_net)

    weekly = net.assign(
        hurdle=hurdle,
        excess=e,
        excess_gross=e_gross,
        excess_btc=e_btc,
        excess_eth=net["ETH"] - hurdle,
        roll=rolls,
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    weekly.to_csv(OUT, encoding="utf-8")

    t_crit = float(stats.t.ppf(stats.norm.cdf(thr), N_BLOCKS - 1))
    t95 = float(stats.t.ppf(0.975, N_BLOCKS - 1))
    ann = 52.0
    print(
        f"\n=== попытка 36: P = {len(cal)} недель, P_pk = {int(pk.sum())}, перекладок {int(rolls.sum())} ==="
    )
    print(
        f"премия над T-bill на P_pk: {mean_net * ann:.2%} годовых (gross {float(e_gross[pk].mean()) * ann:.2%}); "
        f"средняя ставка на P_pk {float(hurdle[pk].mean()) * ann:.2%}"
    )
    print("средние блоков, % годовых: " + ", ".join(f"{m * ann:.2%}" for m in means))
    print(
        f"C1: z_IM = {z:.3f} (t_IM {t_im:.3f}), порог {thr:.4f} (t_4 {t_crit:.3f}); z_IM(gross) = {z_g:.3f}"
    )
    print(f"C2: z_IM(BTC) = {z_btc:.3f} (порог {ec.T_WEAK}) — {'да' if c2 else 'нет'}")
    print(
        f"C3: просадка по перекладкам {roll_sampled_drawdown(e[pk].to_numpy(), rolls[pk]):.4f} "
        f"против 52 × среднего {52 * mean_net:.4f} — {'да' if c3 else 'нет'}"
    )
    print(
        f"счётчики: mark-цен {marks} из {fut_weeks} рукаво-недель, пропусков спота {spot_missing}, "
        f"досрочных завершений {sum(v['early'] for v in counters.values())}"
    )
    print(f"\nИСХОД {outcome}: {label}")
    lo95, hi95 = im_interval(means, t95)
    if outcome in ("1", "2а"):
        print(
            f"нижняя граница премии на уровне порога: {im_interval(means, t_crit)[0] * ann:.2%} годовых"
        )
    if outcome == "3":
        print(
            f"валовая премия {float(e_gross[pk].mean()) * ann:.2%}, издержки {float((grs['book'] - net['book'])[pk].mean()) * ann:.2%} годовых"
        )
    if outcome == "4":
        print(f"95% интервал премии: {lo95 * ann:.2%} .. {hi95 * ann:.2%} годовых")
    if outcome in ("5", "6"):
        print(f"верхняя граница 95%: премии выше {hi95 * ann:.2%} годовых исключены")
    print(f"недельный ряд: {OUT}")

    try:
        diagnostics(weekly, sleeves, markets, fut_all, spot, spreads, cal, rolls, hurdle, base)
    except Exception as exc:  # диагностика не может изменить вердикт и код возврата
        import traceback

        traceback.print_exc()
        print(f"\nдиагностика не посчитана: {exc!r}")

    code = exit_code(outcome)
    if code:
        print("\nСТОП-КРАН: исход не «1», код возврата 1 (README, попытка 36)")
    return code


def roll_turnover(m: Market, cal: pd.DatetimeIndex, rolls: np.ndarray) -> tuple[list, list]:
    """Медианный дневной номинал закрываемого (на перекладках) и открываемого
    (на входе и перекладках) контрактов, USD. Цен не требует."""
    expiries = sorted(m.contracts)
    held = [m.contracts[held_contract(t, expiries)] for t in cal]
    closing, opening = [], []
    for i, t in enumerate(cal):
        if i == 0 or rolls[i]:
            opening.append(m.fut.get((held[i], t), {}).get("adv", np.nan))
        if i > 0 and rolls[i]:
            closing.append(m.fut.get((held[i - 1], t), {}).get("adv", np.nan))
    return closing, opening


def sanity_lines(fut, fut_all, spot, markets, cal, rolls, cuts, mult, spreads) -> list[str]:
    """Строки отчёта шага 1: календарь, контракты, перекладки, обороты, издержки."""
    lines = []
    pk = cuts["P_pk"]
    lines.append(
        f"P: {cal[0]:%Y-%m-%d} .. {cal[-1]:%Y-%m-%d}, {len(cal)} недель; "
        f"P_pk: {pk[0]:%Y-%m-%d} .. {pk[-1]:%Y-%m-%d}, {len(pk)}"
    )
    starts = [pk[b[0]] for b in np.array_split(np.arange(len(pk)), N_BLOCKS)]
    lines.append(f"блоки {cuts['blocks']} с {', '.join(f'{s:%Y-%m-%d}' for s in starts)}")
    roll_dates = cal[rolls]
    lines.append(
        f"перекладок в P {int(rolls.sum())}, в P_pk {int(rolls[cal >= PK_START].sum())}: "
        + ", ".join(f"{d:%Y-%m-%d}" for d in roll_dates)
    )
    lines.append(
        "множитель по единицам объёма (медиана по контракту): "
        + ", ".join(
            f"{c}: {mult[[s for s in mult.index if s.startswith(c + 'USD_')]].min():.2f}..{mult[[s for s in mult.index if s.startswith(c + 'USD_')]].max():.2f}"
            for c in COINS
        )
    )
    lines.append(
        "спред фьючерса (удвоенный максимум дневных медиан), б.п.: "
        + ", ".join(f"{c} {v * 1e4:.2f}" for c, v in spreads.items())
    )
    for c in COINS:
        m = markets[c]
        f = fut[fut["coin"] == c]
        life = f[f["alive"]].groupby("symbol")["date"].agg(["min", "max"])
        early = [
            s
            for s, row in life.iterrows()
            if row["max"]
            < next(e for e, sym in m.contracts.items() if sym == s) - pd.Timedelta(days=2)
            and row["max"] < BOOK_END
        ]
        lines.append(
            f"{c}: контрактов {len(life)}, первый живой бар {life['min'].min():%Y-%m-%d}, "
            f"досрочно кончившихся (живой бар раньше экспирации более чем на 2 дня): {early or 'нет'}"
        )
        held = [m.contracts[held_contract(t, sorted(m.contracts))] for t in cal]
        missing_next = [
            f"{t:%Y-%m-%d}"
            for t, is_r, h in zip(cal, rolls, held, strict=True)
            if (is_r or t == cal[0]) and not m.fut.get((h, t), {}).get("alive", False)
        ]
        lines.append(
            f"  нет живого бара открываемого контракта на перекладке: {missing_next or 'нет'}"
        )
        closing, advs = roll_turnover(m, cal, rolls)
        lines.append(
            f"  медианный дневной номинал открываемого контракта на перекладках, млн USD: "
            f"мин {np.nanmin(advs) / 1e6:.2f}, медиана {np.nanmedian(advs) / 1e6:.2f}, макс {np.nanmax(advs) / 1e6:.2f}"
        )
        lines.append(
            f"  то же закрываемого контракта: мин {np.nanmin(closing) / 1e6:.2f}, "
            f"медиана {np.nanmedian(closing) / 1e6:.2f}, макс {np.nanmax(closing) / 1e6:.2f}; "
            f"закрываемый оборотистее открываемого в {int(np.sum(np.asarray(closing) > np.asarray(advs[1:])))} "
            f"из {len(closing)} перекладок"
        )
        half = multiplier(c) / 2.0
        lines.append(
            f"  ошибка округления до целого контракта: не больше {half:.0f} USD, "
            f"{half / (CAPITAL / len(COINS)):.3%} номинала рукава 50 000 USD (без цен)"
        )
        dead = sum(
            1
            for t, h in zip(cal, held, strict=True)
            if not m.fut.get((h, t), {}).get("alive", False)
        )
        lines.append(
            f"  понедельников без живого бара удерживаемого контракта: {dead} из {len(cal)}"
        )
        # ожидаемые издержки перекладки на рукав 50 000 USD — без цен
        sp = m.spot
        rv = float(sp["rvol_30"].reindex(cal[rolls]).median())
        slip = sum(
            ev.SLIPPAGE_K
            * rv
            * np.sqrt(min(CAPITAL / 2 / float(np.nanmedian(a)), ev.MAX_PARTICIPATION))
            for a in (advs, closing)
        )
        per_roll = 2 * (FEE_FUT + m.fut_spread / 2) + slip
        lines.append(
            f"  ожидаемые издержки перекладки: {per_roll:.3%} номинала (комиссии {2 * FEE_FUT:.3%}, "
            f"спред {m.fut_spread:.4%}, проскальзывание {slip:.3%} — открываемый и закрываемый "
            f"по своим оборотам); ≈ {4 * per_roll:.2%} годовых"
        )
    lines.append(
        "ставка по циклам (дисконтная → облигационный эквивалент): "
        + ", ".join(
            f"{d:%Y-%m-%d} {TBILL[d.year][(d.month - 1) // 3]:.2f}→{tbill_rate(d):.2%}"
            for d in [cal[0], *cal[rolls]]
        )
    )
    um = load_futures("um")
    lines.append(f"USD-M датированные: {um.groupby('coin')['symbol'].nunique().to_dict()}")
    alts = fut_all[fut_all["coin"].isin(ALT_COINS)]
    lines.append(f"COIN-M альткоинов: {alts.groupby('coin')['symbol'].nunique().to_dict()}")
    return lines


# ════════════════════════════════════════════════════════════════
# Диагностика — вердикт не меняет
# ════════════════════════════════════════════════════════════════


def _window(series: pd.Series, name: str) -> pd.Series:
    a, b = WINDOWS[name]
    return series[(series.index >= a) & (series.index <= b)]


def cycle_table(
    markets: dict, cal: pd.DatetimeIndex, rolls: np.ndarray, extra_coins=()
) -> pd.DataFrame:
    """Зафиксированный годовой базис на каждой перекладке минус ставка минус
    годовые издержки перекладки рукава 50 000 USD."""
    rows = []
    for coin, m in markets.items():
        expiries = sorted(m.contracts)
        for t, is_r in zip(cal, rolls, strict=True):
            if not (is_r or t == cal[0]):
                continue
            e = held_contract(t, expiries)
            if e is None:
                continue
            sym = m.contracts[e]
            row = m.fut.get((sym, t))
            if row is None or not row["alive"] or t not in m.spot.index:
                continue
            s = m.spot.loc[t]
            if coin in extra_coins and not (
                np.isfinite(row["adv"]) and row["adv"] >= ALT_MIN_NOTIONAL
            ):
                continue
            days = (e - (t + pd.Timedelta(days=1))).total_seconds() / 86400.0
            locked = (row["close"] / s["close"] - 1.0) * 365.25 / days
            adv = row["adv"] if np.isfinite(row["adv"]) and row["adv"] > 0 else 1.0
            rv = s["rvol_30"] if np.isfinite(s["rvol_30"]) else ev.DEFAULT_RVOL
            slip = ev.SLIPPAGE_K * rv * np.sqrt(min(CAPITAL / 2 / adv, ev.MAX_PARTICIPATION))
            cost = 2 * (FEE_FUT + m.fut_spread / 2 + slip) * 365.25 / days
            y = tbill_rate(t)
            rows.append(
                {
                    "coin": coin,
                    "date": t,
                    "contract": sym,
                    "days": days,
                    "locked": locked,
                    "hurdle": y,
                    "cost": cost,
                    "excess": locked - y - cost,
                }
            )
    return pd.DataFrame(rows)


def diagnostics(weekly, sleeves, markets, fut_all, spot, spreads, cal, rolls, hurdle, base) -> None:
    print("\n=== диагностика (вердикт не меняет) ===")
    ann = 52.0
    pk = cal >= PK_START
    e, r = weekly["excess"], weekly["book"]
    print("механическое: t против нуля (кэш под 0%) и правило t проекта против ставки")
    for name, mask in (("P", np.ones(len(cal), bool)), ("P_pk", pk)):
        print(
            f"  {name}: доходность {r[mask].mean() * ann:.2%} годовых, t(0) {ec.verdict_t(r[mask]):.2f}; "
            f"премия {e[mask].mean() * ann:.2%}, t_rule {ec.verdict_t(e[mask]):.2f}, "
            f"Sharpe премии {annualized_sharpe(e[mask]):.2f}"
        )
    z6, _t6, m6 = im_z(e, 6)
    print(
        f"z_IM на P (6 блоков): {z6:.2f}; средние блоков: "
        + ", ".join(f"{m * ann:.2%}" for m in m6)
    )
    for name in ("M", "B", "P_post", "A/B"):
        s = _window(e, name)
        print(
            f"  {name:<6} недель {len(s):>3}: премия {s.mean() * ann:.2%} годовых, t_rule {ec.verdict_t(s):.2f}"
        )
    blocks = np.array_split(np.flatnonzero(pk), N_BLOCKS)
    print(
        "блоки P_pk: премия / ставка, % годовых: "
        + "; ".join(
            f"{cal[b[0]]:%Y-%m} {e.iloc[b].mean() * ann:.2%} / {hurdle.iloc[b].mean() * ann:.2%}"
            for b in blocks
        )
    )
    for coin in ("btc", "eth"):
        s = weekly[f"excess_{coin}"][pk]
        z, _, _ = im_z(s)
        print(f"  рукав {coin.upper()}: премия на P_pk {s.mean() * ann:.2%} годовых, z_IM {z:.2f}")
    costs = weekly[["fee", "spread", "slippage", "delisting"]]
    print(
        "издержки книги, % годовых на P_pk: "
        + ", ".join(f"{c} {costs[c][pk].mean() * ann:.3%}" for c in costs.columns)
        + f"; всего {costs[pk].sum(axis=1).mean() * ann:.3%}"
    )
    for c, sl in sleeves.items():
        body = sl.iloc[:-1]
        traded = body[body["roll"] | (body.index == cal[0])]
        err = rounding_error(traded["notional"], multiplier(c))
        worst = err.idxmax()
        print(
            f"  рукав {c}: наибольшая ошибка округления до целого контракта {err.max():.1f} USD "
            f"({err.max() / traded['notional'][worst]:.3%} номинала, {worst:%Y-%m-%d})"
        )
    cum = np.cumsum(e[pk].to_numpy())
    print(
        f"недельная просадка переоценки (сумма премии): {np.max(np.maximum.accumulate(np.r_[0, cum]) - np.r_[0, cum]):.2%}; "
        f"худшая неделя {e[pk].min():.2%}"
    )
    ac = [e[pk].autocorr(k) for k in range(1, 5)]
    print("автокорреляция премии на лагах 1–4: " + ", ".join(f"{a:.2f}" for a in ac))
    for dy in (-0.005, 0.005):
        shifted = rate_shifted_excess(e, dy)[pk]
        z, _, _ = im_z(shifted)
        print(
            f"  ставка {dy * 100:+.1f} п.п.: премия {shifted.mean() * ann:.2%} годовых, z_IM {z:.2f}"
        )
    z0, _, _ = im_z(r[pk])
    print(f"  кэш под 0% (без ставки): z_IM {z0:.2f}")
    for label, cfg in (
        ("maker 0.02%", replace(base, fee_fut=FEE_FUT_MAKER)),
        ("проскальзывание k = 0", replace(base, slip_k=0.0)),
        ("mark-цена вместо close", replace(base, price="mark")),
    ):
        alt = {c: run_sleeve(markets[c], cal, CAPITAL / len(COINS), cfg) for c in COINS}
        ae = weekly_returns(alt, cal)["book"] - hurdle
        z, _, _ = im_z(ae[pk])
        print(f"  {label}: премия {ae[pk].mean() * ann:.2%} годовых, z_IM {z:.2f}")
    cyc = cycle_table(markets, cal, rolls)
    OUT_CYCLES.parent.mkdir(parents=True, exist_ok=True)
    print(
        "\nтаблица циклов BTC и ETH (зафиксированный годовой базис − ставка − издержки перекладки):"
    )
    show = cyc.assign(date=cyc["date"].dt.strftime("%Y-%m-%d"))
    print(
        show.pivot(index="date", columns="coin", values="excess")
        .map(lambda v: f"{v:.2%}")
        .to_string()
    )
    for coin, g in cyc.groupby("coin"):
        g_pk = g[g["date"] >= PK_START]
        print(
            f"  {coin}: циклов {len(g)}, средний зафиксированный базис {g['locked'].mean():.2%}, "
            f"средний избыток {g['excess'].mean():.2%}; после пика {g_pk['excess'].mean():.2%}, "
            f"положительных {(g_pk['excess'] > 0).mean():.0%}"
        )
        cond = g_pk["excess"].where(g_pk["excess"] > 0, 0.0)
        print(
            f"    условная версия (держать, если избыток > 0): в позиции {(g_pk['excess'] > 0).mean():.0%} циклов, "
            f"средний избыток {cond.mean():.2%}"
        )
    # фондирование перпа за цикл против зафиксированного базиса
    try:
        fund = pd.read_parquet(FUNDING)
        fund["date"] = pd.to_datetime(fund["date"], utc=True)
        lines = []
        for coin, g in cyc.groupby("coin"):
            f = fund[fund["symbol"] == f"{coin}USDT"].set_index("date")["funding_daily"]
            dates = [*list(g["date"]), BOOK_END]
            carry = []
            for a, b in itertools.pairwise(dates):
                days = (b - a).days
                carry.append(f[(f.index > a) & (f.index <= b)].sum() * 365.25 / max(days, 1))
            g = g.assign(funding=carry)
            g_pk = g[g["date"] >= PK_START]
            lines.append(
                f"{coin}: фондирование перпа за цикл {g['funding'].mean():.2%} годовых против "
                f"зафиксированного базиса {g['locked'].mean():.2%} (после пика "
                f"{g_pk['funding'].mean():.2%} против {g_pk['locked'].mean():.2%})"
            )
        print("  " + "; ".join(lines))
    except Exception as exc:
        print(f"  фондирование против базиса не посчитано: {exc!r}")
    # альткоины COIN-M: таблица циклов при обороте ≥ 1 млн USD в день
    alt_markets = {}
    alt_spreads = [spreads[c] for c in ALT_COINS if c in spreads]
    for coin in ALT_COINS:
        if not (spot["coin"] == coin).any():
            print(f"  {coin}: нет спота в панели — не в таблице")
            continue
        sp = spreads.get(coin)
        if sp is None:
            # на днях калибровки (2023–24) у монеты не было датированных контрактов
            sp = max(alt_spreads)
            print(
                f"  {coin}: спред по bookTicker не откалиброван (контракты позже дней калибровки) — "
                f"берётся наибольший спред альткоинов {sp * 1e4:.2f} б.п."
            )
        alt_markets[coin] = build_market(coin, fut_all[fut_all["coin"] == coin], spot, sp)
    if alt_markets:
        alt_rolls = rolls
        alt_cyc = cycle_table(alt_markets, cal, alt_rolls, extra_coins=tuple(alt_markets))
        if len(alt_cyc):
            summary = alt_cyc.groupby("coin").agg(
                cycles=("excess", "size"), locked=("locked", "mean"), excess=("excess", "mean")
            )
            print("альткоины COIN-M, циклы при обороте ≥ 1 млн USD/день:")
            print(
                summary.to_string(formatters={"locked": "{:.2%}".format, "excess": "{:.2%}".format})
            )
    cyc.to_csv(OUT_CYCLES, index=False, encoding="utf-8")
    # USD-M линейная версия: издержки той же модели, что у книги
    try:
        usdm_lines = usdm_linear(cal, rolls, hurdle, spreads)
        for line in usdm_lines:
            print(line)
    except Exception as exc:
        print(f"  USD-M линейная версия не посчитана: {exc!r}")
    mean_ann = float(weekly["excess"][pk].mean()) * ann
    print(
        f"безубыточная годовая вероятность дефолта биржи (потеря 100%): "
        f"{max(mean_ann, 0.0):.2%} — столько премия в среднем платит за этот риск"
    )


def usdm_sleeve(
    m: Market, cal: pd.DatetimeIndex, capital: float, cfg: Costs = Costs(), liquidate: bool = True
) -> tuple[pd.Series, list, float]:
    """Линейная версия USD-M (диагностика): спот q, USDT-обеспечение и шорт q.

    Капитал 2 единицы: половина в споте, половина — обеспечение шорта 1×.
    Ликвидация (правило A): high контракта за неделю ≥ F₀ · 2 / 1.10 —
    обеспечение теряется, спот держится без хеджа до перекладки. Нет живого
    контракта на перекладке — рукав в USDT до следующей. Издержки — те же
    функции, что у инверсной книги (комиссия, полспреда, проскальзывание), на
    объём сделок: на перекладке закрытие старого и открытие нового шорта плюс
    ребаланс спота; платятся из обеспечения. Доходность недели — от стоимости
    ДО сделок, поэтому издержки в неё входят (прежняя версия мерила от стоимости
    после издержек — ревью после шага 2). Возвращает (доходности, даты недель
    с ликвидацией, издержки в USD).
    """
    expiries = sorted(m.contracts)
    counters = {"spot_missing": 0, "mark": 0}
    q = coll = f0 = 0.0
    cash = capital
    sym = None
    rets, liq, paid = [], [], 0.0
    dates = [*cal, BOOK_END]

    def close_of(symbol, t):
        row = m.fut.get((symbol, t))
        return row["close"] if row is not None else float("nan")

    def marked(symbol, t, st):
        if symbol is None:
            return cash
        pnl = q * (f0 - close_of(symbol, t)) if coll > 0 else 0.0
        return q * st + coll + pnl

    for i, t in enumerate(dates[:-1]):
        spot = _spot(m, t, counters)
        st = spot["close"]
        value = marked(sym, t, st)
        target = m.contracts.get(held_contract(t, expiries))
        cost = 0.0
        if target != sym:
            book = {"fee": 0.0, "spread": 0.0, "slippage": 0.0, "delisting": 0.0}
            if sym is not None and coll > 0:
                ft = close_of(sym, t)
                cost += _pay(book, _fut_rate(m, sym, t, q * ft, spot, cfg), q * ft)
            nxt = m.fut.get((target, t)) if target is not None else None
            if nxt is None or not nxt["alive"]:
                if q > 0:
                    cost += _pay(book, _spot_rate(spot, q * st, cfg), q * st)
                cash = value - cost
                sym, q, coll = None, 0.0, 0.0
            else:
                q_new = value / 2.0 / st
                trade = abs(q_new - q) * st
                cost += _pay(book, _spot_rate(spot, trade, cfg), trade)
                f_new = nxt["close"]
                cost += _pay(book, _fut_rate(m, target, t, q_new * f_new, spot, cfg), q_new * f_new)
                q, coll, f0, sym = q_new, value / 2.0 - cost, f_new, target
            paid += cost
        t2 = dates[i + 1]
        if liquidate and sym is not None and coll > 0:
            highs = [
                m.fut[(sym, d)]["high"]
                for d in pd.date_range(t + pd.Timedelta(days=1), t2, freq="D")
                if (sym, d) in m.fut
            ]
            if highs and max(highs) >= f0 * 2 / 1.10:
                liq.append(t)
                coll = 0.0
        s2 = _spot(m, t2, counters)
        v2 = marked(sym, t2, s2["close"])
        if t2 == BOOK_END and sym is not None:
            book = {"fee": 0.0, "spread": 0.0, "slippage": 0.0, "delisting": 0.0}
            exit_cost = 0.0
            if coll > 0:
                f2 = close_of(sym, t2)
                exit_cost += _pay(book, _fut_rate(m, sym, t2, q * f2, s2, cfg), q * f2)
            exit_cost += _pay(book, _spot_rate(s2, q * s2["close"], cfg), q * s2["close"])
            v2 -= exit_cost
            paid += exit_cost
        rets.append(v2 / value - 1.0 if value > 0 else 0.0)
    return pd.Series(rets, index=cal), liq, paid


def usdm_linear(
    cal: pd.DatetimeIndex, rolls: np.ndarray, hurdle: pd.Series, spreads: dict
) -> list[str]:
    """Строки диагностики USD-M: рукав на монету, капитал 2 × 50 000 USD. Спред
    USD-M по bookTicker не калибровался — берётся спред COIN-M той же монеты."""
    um = load_futures("um")
    spot = load_spot(COINS)
    pk = cal >= PK_START
    lines = [
        "USD-M линейная версия (диагностика; издержки книги: комиссии, полспреда "
        "по спреду COIN-M, проскальзывание; капитал 2 единицы):"
    ]
    for coin in COINS:
        m = build_market(coin, um, spot, spreads[coin], market="um")
        r, liq, paid = usdm_sleeve(m, cal, CAPITAL, Costs())
        ex = r - hurdle
        z, _, _ = im_z(ex[pk])
        liq_pk = [d for d in liq if d >= PK_START]
        lines.append(
            f"  {coin}: премия на P_pk {ex[pk].mean() * 52:.2%} годовых, z_IM {z:.2f}; "
            f"ликвидаций шорта {len(liq)} ({', '.join(f'{d:%Y-%m-%d}' for d in liq) or 'нет'}), "
            f"из них в P_pk {len(liq_pk)}; издержки за P {paid / CAPITAL:.2%} капитала"
        )
        if liq:
            r0, _, _ = usdm_sleeve(m, cal, CAPITAL, Costs(), liquidate=False)
            ex0 = (r0 - hurdle)[pk]
            z0, _, _ = im_z(ex0)
            lines.append(
                f"    если бы ликвидаций не было: премия на P_pk {ex0.mean() * 52:.2%} годовых, z_IM {z0:.2f}"
            )
    return lines


if __name__ == "__main__":
    sys.exit(main())
