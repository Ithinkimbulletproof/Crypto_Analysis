"""Перпы для экспериментов A и B: соответствие споту, дневные цены, фондирование.

Закрытое исследование знало о перпах только одно: есть ли у монеты месячный
файл klines USD-M в этом месяце. Для экспериментов A и B этого мало (раздел
«Эксперименты A и B» в README, исправления И3 и И4):

  И3 — перпы с множителем (1000PEPEUSDT, 1000SHIBUSDT, ...) сопоставлялись со
       спотом по точному символу и не находились. Семь монет считались
       нешортабельными с нулевым фондированием;
  И4 — доступность по месяцу делала перп, залистенный 20-го, «доступным» с
       1-го. Здесь она определяется по дневному бару перпа на дату t;
  A    — доход cash-and-carry включает изменение базиса, а цен перпа в
       пайплайне не было вовсе: без них хеджированная пара выглядит как
       фондирование плюс ноль.

Соответствие: у спота XUSDT берётся перп с ТЕМ ЖЕ символом, если он есть;
иначе — перп из явной таблицы ALIASES (README, И3). Таблица явная, а не
правило «приставь 1000»: в архиве есть и 1000XUSDT (отдельный токен X), и
1000CAT/1000SATS/1MBABYDOGE, у которых приставка — часть имени самого спота.
Цена перпа делится на множитель — так она выражена в тех же единицах, что спот.
Ставка фондирования от номинала, и множитель её не меняет. У новой LUNA перп
называется LUNA2USDT и относится к споту LUNAUSDT только после разрыва
номинала 2022-05-31; до него тот же спот обслуживал старый перп LUNAUSDT.

Бары перпа хранятся вместе с volume и trades: архив продолжает публиковать
для делистнутых перпов плоские бары с нулевым объёмом, и «живость» перпа (И4)
определяется по trades > 0, а не по наличию бара.

Месячные файлы klines USD-M бывают ОБРЕЗАНЫ: у 48 перпов файл 2022-02 кончается
25-м числом, у 49 файл 2022-04 начинается 3-м, хотя перпы торговались, и за эти
дни есть и начисления, и дневные файлы архива. Без докачки такие дни читались
как смерть перпа (найдено ревью кода на шаге 1 экспериментов). Поэтому каждый
день между первым и последним баром контракта, которого нет в месячных файлах,
докачивается из дневного архива, а день, оставшийся без бара при наличии
начисления, — поломка.

Фондирование перпов с точным символом уже скачано fetch_funding; здесь
докачивается только фондирование перпов с множителем, и итог сводится в один
файл по СПОТОВОМУ символу. Закрытое исследование этот шаг не читает.

Вход:  data/panel/daily_ohlcv_usdt.parquet (build_daily_panel),
       data/costs/funding.parquet (fetch_funding), архив USD-M.
Выход: data/universe/perp_map.parquet (spot, perp, multiplier),
       data/panel/daily_perp_usdt.parquet (symbol — спотовый символ, perp,
         date, close, high, quote_volume; цены в единицах спота),
       data/costs/funding_by_spot.parquet (symbol — спотовый символ, date,
         funding_daily).
Код возврата 1, если доля отказов архива превысила допуск.
"""

import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests
from requests.adapters import HTTPAdapter

from . import fetch_funding
from .binance_archive import fetch_klines, list_months, list_symbols
from .common import DATA_DIR, failures_within_tolerance

PANEL = DATA_DIR / "panel" / "daily_ohlcv_usdt.parquet"
FUNDING = DATA_DIR / "costs" / "funding.parquet"
OUT_MAP = DATA_DIR / "universe" / "perp_map.parquet"
OUT_PERP = DATA_DIR / "panel" / "daily_perp_usdt.parquet"
OUT_FUNDING = DATA_DIR / "costs" / "funding_by_spot.parquet"

MARKET = "um"
INTERVAL = "1d"
WORKERS = 32

# Явная таблица перпов, чьё имя не совпадает со спотом (README, И3):
# спот -> [(перп, множитель, с даты включительно, по дату исключительно)].
ALIASES: dict[str, list[tuple[str, float, str | None, str | None]]] = {
    "BONKUSDT": [("1000BONKUSDT", 1_000.0, None, None)],
    "BTTCUSDT": [("1000BTTCUSDT", 1_000.0, None, None)],
    "FLOKIUSDT": [("1000FLOKIUSDT", 1_000.0, None, None)],
    "LUNCUSDT": [("1000LUNCUSDT", 1_000.0, None, None)],
    "PEPEUSDT": [("1000PEPEUSDT", 1_000.0, None, None)],
    "SHIBUSDT": [("1000SHIBUSDT", 1_000.0, None, None)],
    "XECUSDT": [("1000XECUSDT", 1_000.0, None, None)],
    "LUNAUSDT": [
        ("LUNAUSDT", 1.0, None, "2022-05-31"),
        ("LUNA2USDT", 1.0, "2022-05-31", None),
    ],
}

MAP_COLUMNS = ["spot", "perp", "multiplier", "start", "end"]
PERP_COLUMNS = ["symbol", "perp", "date", "close", "high", "volume", "quote_volume", "trades"]

_local = threading.local()


def get_session() -> requests.Session:
    session = getattr(_local, "session", None)
    if session is None:
        session = requests.Session()
        session.mount("https://", HTTPAdapter(pool_connections=4, pool_maxsize=4, max_retries=3))
        _local.session = session
    return session


def perp_map(spot_symbols: list[str], perp_symbols: set[str]) -> pd.DataFrame:
    """Какой перп соответствует спотовому символу, с каким множителем и когда.

    Явная таблица ALIASES важнее точного совпадения: у LUNAUSDT точный перп
    есть, но обслуживает он только старую LUNA. Перпы из таблицы, которых нет
    в архиве, пропускаются.
    """
    rows = []
    for spot in spot_symbols:
        if spot in ALIASES:
            rows.extend(
                (spot, perp, mult, start, end)
                for perp, mult, start, end in ALIASES[spot]
                if perp in perp_symbols
            )
        elif spot in perp_symbols:
            rows.append((spot, spot, 1.0, None, None))
    return pd.DataFrame(rows, columns=MAP_COLUMNS)


def _within(dates: pd.Series, start: pd.Series, end: pd.Series) -> pd.Series:
    """Даты внутри [start, end); пустая граница — без ограничения."""
    after = start.isna() | (dates >= pd.to_datetime(start, utc=True))
    before = end.isna() | (dates < pd.to_datetime(end, utc=True))
    return after & before


def perp_months(perp: str) -> tuple[str, list[str], bool]:
    try:
        return perp, list_months(perp, INTERVAL, MARKET, get_session()), True
    except Exception:
        return perp, [], False


def fetch_perp_month(task: tuple[str, str]) -> tuple[pd.DataFrame, bool]:
    """Месячный файл дневных klines перпа; пустая таблица на 404 — не отказ."""
    perp, month = task
    try:
        frame = fetch_klines(perp, month, INTERVAL, MARKET, get_session())
    except Exception:
        return pd.DataFrame(), False
    if frame.empty:
        return frame, True
    frame = frame.rename(columns={"open_time": "date"})
    frame["date"] = frame["date"].dt.floor("D")
    return frame[["symbol", "date", "close", "high", "volume", "quote_volume", "trades"]], True


def interior_gaps(bars: pd.DataFrame) -> list[tuple[str, str]]:
    """Дни между первым и последним баром контракта, которых нет в барах.

    Возвращает задачи (перп, 'YYYY-MM-DD') для дневного архива.
    """
    tasks = []
    for perp, dates in bars.groupby("symbol")["date"]:
        present = pd.DatetimeIndex(dates.unique())
        span = pd.date_range(present.min(), present.max(), freq="D")
        tasks.extend((perp, f"{day:%Y-%m-%d}") for day in span.difference(present))
    return tasks


def unfilled_funded_days(
    bars: pd.DataFrame, gaps: list[tuple[str, str]], funding: pd.DataFrame
) -> list[tuple[str, str]]:
    """Дни из gaps без бара, хотя перп в них торговался.

    Торговался — значит ближайшие бары контракта ДО и ПОСЛЕ дня живые
    (trades > 0) и за день есть начисление. Пропуск внутри мёртвого периода
    (ICPUSDT 2022-09-22..26: плоские бары до, повторный листинг 27-го, ставка
    по умолчанию 0.0003) поломкой не считается: И4 его всё равно отбросит.
    """
    funded = set(zip(funding["symbol"], funding["date"].dt.strftime("%Y-%m-%d"), strict=True))
    trades = pd.to_numeric(bars["trades"])
    ordered = bars.assign(alive=trades > 0).sort_values(["symbol", "date"])
    lives = {p: g.set_index("date")["alive"] for p, g in ordered.groupby("symbol")}
    out = []
    for perp, day in gaps:
        if (perp, day) not in funded:
            continue
        life = lives[perp]
        when = pd.Timestamp(day, tz="UTC")
        before, after = life[life.index < when], life[life.index > when]
        if (
            len(before)
            and len(after)
            and before.iloc[-1]
            and after.iloc[0]
            and when not in life.index
        ):
            out.append((perp, day))
    return out


def to_spot_units(bars: pd.DataFrame, mapping: pd.DataFrame) -> pd.DataFrame:
    """Бары перпа, пересчитанные в единицы спота и привязанные к спотовому символу."""
    joined = bars.rename(columns={"symbol": "perp"}).merge(mapping, on="perp", how="inner")
    joined = joined[_within(joined["date"], joined["start"], joined["end"])].copy()
    for column in ("close", "high"):
        joined[column] = pd.to_numeric(joined[column]) / joined["multiplier"]
    for column in ("volume", "quote_volume", "trades"):
        joined[column] = pd.to_numeric(joined[column])
    out = joined.rename(columns={"spot": "symbol"})[PERP_COLUMNS]
    # Один перп мог бы попасть в архив дважды за день только при порче файла.
    out = out.drop_duplicates(subset=["symbol", "date"], keep="last")
    return out.sort_values(["symbol", "date"]).reset_index(drop=True)


def funding_by_spot(
    exact: pd.DataFrame, extra: pd.DataFrame, mapping: pd.DataFrame
) -> pd.DataFrame:
    """Фондирование, привязанное к спотовому символу.

    exact — funding.parquet (символ перпа совпадает со спотом), extra —
    докачанное фондирование перпов из таблицы ALIASES (символ перпа). Перпы
    без соответствия споту и начисления вне периода соответствия отбрасываются.
    """
    frames = [exact.rename(columns={"symbol": "perp"}), extra.rename(columns={"symbol": "perp"})]
    funding = pd.concat(frames, ignore_index=True)
    funding = funding.drop_duplicates(subset=["perp", "date"], keep="first")
    funding = funding.merge(mapping, on="perp", how="inner")
    funding = funding[_within(funding["date"], funding["start"], funding["end"])]
    funding = funding.rename(columns={"spot": "symbol"})
    daily = funding.groupby(["symbol", "date"], as_index=False)["funding_daily"].sum()
    return daily.sort_values(["symbol", "date"]).reset_index(drop=True)


def fetch_extra_funding(tasks: list[tuple[str, str]]) -> tuple[pd.DataFrame, int]:
    frames = []
    failed = 0
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for frame, ok in pool.map(fetch_funding.fetch, tasks):
            if not ok:
                failed += 1
            elif not frame.empty:
                frames.append(frame)
    if not frames:
        return pd.DataFrame(columns=["symbol", "date", "funding_daily"]), failed
    raw = pd.concat(frames, ignore_index=True)
    raw["date"] = pd.to_datetime(raw["calc_time"], unit="ms", utc=True).dt.floor("D")
    daily = (
        raw.groupby(["symbol", "date"], as_index=False)["last_funding_rate"]
        .sum()
        .rename(columns={"last_funding_rate": "funding_daily"})
    )
    return daily, failed


def main() -> int:
    panel = pd.read_parquet(PANEL, columns=["symbol"])
    spot_symbols = sorted(panel["symbol"].unique())
    perp_symbols = set(list_symbols(MARKET))
    mapping = perp_map(spot_symbols, perp_symbols)
    aliased = mapping[mapping["spot"] != mapping["perp"]]
    print(
        f"спотовых символов: {len(spot_symbols)}, перпов в архиве: {len(perp_symbols)}, "
        f"сопоставлено монет: {mapping.spot.nunique()}, по таблице ALIASES: {len(aliased)}"
    )
    for row in aliased.itertuples(index=False):
        period = f"с {row.start}" if row.start else "всё время"
        print(f"    {row.spot:<14} -> {row.perp:<18} x{row.multiplier:,.0f}  {period}")

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        listed = list(pool.map(perp_months, sorted(set(mapping["perp"]))))
    list_failed = sum(not ok for _, _, ok in listed)
    if not failures_within_tolerance("список месяцев перпов", list_failed, len(listed)):
        print("СТОП: цены перпов получились бы урезанными, файлы не записаны")
        return 1
    tasks = [(perp, month) for perp, months, ok in listed if ok for month in months]

    frames = []
    failed = 0
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for frame, ok in pool.map(fetch_perp_month, tasks):
            if not ok:
                failed += 1
            elif not frame.empty:
                frames.append(frame)
    if not frames or not failures_within_tolerance("архив klines перпов", failed, len(tasks)):
        print("СТОП: цены перпов получились бы урезанными, файлы не записаны")
        return 1
    raw = pd.concat(frames, ignore_index=True)

    months_of = {perp: months for perp, months, ok in listed if ok}
    # fetch_funding качал ставки только по перпам из perp_calendar, то есть с
    # точным символом; перпы из ALIASES докачиваются здесь.
    exact = pd.read_parquet(FUNDING)
    exact["date"] = pd.to_datetime(exact["date"], utc=True)
    missing = sorted(set(aliased["perp"]) - set(exact["symbol"]))
    extra_tasks = [(p, m) for p in missing for m in months_of.get(p, [])]
    extra, extra_failed = fetch_extra_funding(extra_tasks)
    if not failures_within_tolerance(
        "фондирование перпов из ALIASES", extra_failed, len(extra_tasks)
    ):
        print("СТОП: фондирование получилось бы урезанным, файлы не записаны")
        return 1

    # Обрезанные месячные файлы: недостающие дни — из дневного архива.
    gaps = interior_gaps(raw)
    daily_frames = []
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for frame, _ok in pool.map(fetch_perp_month, gaps):
            if not frame.empty:
                daily_frames.append(frame)
    if daily_frames:
        raw = pd.concat([raw, *daily_frames], ignore_index=True)
        raw = raw.drop_duplicates(subset=["symbol", "date"], keep="first")
    perp_funding = pd.concat([exact, extra], ignore_index=True)
    unfilled = unfilled_funded_days(raw, gaps, perp_funding)
    print(
        f"дней внутри жизни контрактов без бара в месячных файлах: {len(gaps):,}; "
        f"докачано из дневного архива: {sum(len(f) for f in daily_frames):,}; "
        f"осталось без бара при наличии начисления: {len(unfilled)}"
    )
    if unfilled:
        print("СТОП: дни с начислением, но без цены перпа — файлы не записаны:")
        print("    " + ", ".join(f"{p} {d}" for p, d in unfilled[:20]))
        return 1

    bars = to_spot_units(raw, mapping)
    funding = funding_by_spot(exact, extra, mapping)

    for path in (OUT_MAP, OUT_PERP, OUT_FUNDING):
        path.parent.mkdir(parents=True, exist_ok=True)
    mapping.to_parquet(OUT_MAP, index=False)
    bars.to_parquet(OUT_PERP, index=False, compression="zstd")
    funding.to_parquet(OUT_FUNDING, index=False)

    print(
        f"\nдневных баров перпов: {len(bars):,} по {bars.symbol.nunique()} монетам, "
        f"{bars.date.min():%Y-%m-%d} .. {bars.date.max():%Y-%m-%d}"
    )
    print(
        f"фондирование по споту: {len(funding):,} символо-дней по "
        f"{funding.symbol.nunique()} монетам (докачано у перпов из ALIASES: "
        f"{extra.symbol.nunique() if len(extra) else 0})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
