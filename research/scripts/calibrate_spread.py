"""Калибровка спреда по настоящим котировкам bookTicker.

Оценки из high/low не годятся: Corwin-Schultz завышает спред BTCUSDT в сто
раз и по сути измеряет волатильность (отношение к дневному размаху держится
около 0.29 у всех монет), Abdi-Ranaldo вырождается в нули. Подставлять их в
издержки нельзя — вывод об отсутствии альфы оказался бы артефактом.

Здесь берутся реальные лучшие бид и аск с USD-M перпов, считается медианный
относительный спред за день, и по выборке символо-дней подбирается модель
log(spread) ~ log(оборот) + log(размах). Обе объясняющие величины есть на
всю панель, поэтому модель переносится на 604 монеты за 5.5 лет.

Дневные bookTicker публикуются фиксированным отрезком, а не скользящим
окном, и отрезок лежит ВНУТРИ периода бэктеста, поэтому калибровка
внутривыборочная по годам и назад во времени ничего не экстраполирует.

Настоящее ограничение в другом: выборка — N_SYMBOLS монет на SAMPLE_DAYS
дней, и снятая на ней зависимость переносится на всю панель. Модель
систематически завышает спред у самых узких монет, то есть ошибается в
пессимистичную сторону, — это проверяется таблицей худших промахов в конце
прогона.

Вход:  data/panel/daily_ohlcv_usdt.parquet (build_daily_panel) и
       data/universe/perp_calendar.parquet — последний готовит
       check_shortability: bookTicker существует только для перпов, и без
       календаря выборка соберёт спотовые монеты и сплошные 404.
Выход: data/costs/spread_model.json (его читает evaluate_net_alpha) и
       data/costs/spread_sample.parquet.
"""

import io
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests
import statsmodels.api as sm

from .build_universe import add_rolling_features, load_panel
from .common import DATA_DIR

OUT = DATA_DIR / "costs"
DOWNLOAD = "https://data.binance.vision/data/futures/um/daily/bookTicker"

# Дневные bookTicker публикуются не скользящим окном, а фиксированным
# отрезком: у BTCUSDT это 2023-05-16 .. 2024-03-30. Окно лежит ВНУТРИ периода
# бэктеста, поэтому калибровка идёт по тем же годам, а не экстраполируется
# из свежих данных в прошлое.
SAMPLE_DAYS = ["2023-06-14", "2023-09-13", "2023-12-13", "2024-03-13"]
N_SYMBOLS = 12
WORKERS = 8

CACHE = DATA_DIR / "cache" / "bookticker"

# Меньше этого числа котировок за день — не оценка медианного спреда, а шум.
MIN_QUOTES_PER_DAY = 100

# Меньше этого числа символо-дней калибровать модель не на чем.
MIN_SAMPLE_ROWS = 20

# Сколько худших промахов модели показать в конце.
WORST_MISSES_SHOWN = 5

# Нижняя отсечка дневного размаха перед логарифмом.
RANGE_FLOOR = 1e-5

# Долгая загрузка: файлы bookTicker весят десятки мегабайт.
DOWNLOAD_TIMEOUT_S = 600

COLUMNS = [
    "update_id",
    "best_bid_price",
    "best_bid_qty",
    "best_ask_price",
    "best_ask_qty",
    "transaction_time",
    "event_time",
]


def fetch_day(symbol: str, day: str) -> tuple[pd.DataFrame | None, bool]:
    """Скачивает с кэшированием на диск; второй элемент — удалось ли спросить.

    Загрузка идёт около 0.3 МБ/с на поток, а файлы весят десятки мегабайт,
    поэтому терять скачанное при перезапуске нельзя — первый прогон именно
    так и пропал.

    404 означает, что за этот день файла нет, и это законный ответ. Сетевая
    ошибка и любой другой код — отказ: если его записать как «нет данных»,
    выборка для калибровки молча съёжится, а по её размеру принимается
    решение, можно ли вообще строить модель.
    """
    name = f"{symbol}-bookTicker-{day}.zip"
    cached = CACHE / symbol / name

    if cached.exists():
        payload = cached.read_bytes()
    else:
        url = f"{DOWNLOAD}/{symbol}/{name}"
        try:
            resp = requests.get(url, timeout=DOWNLOAD_TIMEOUT_S)
        except Exception:
            return None, False
        if resp.status_code == 404:
            return None, True
        if resp.status_code != 200:
            return None, False
        payload = resp.content
        cached.parent.mkdir(parents=True, exist_ok=True)
        cached.write_bytes(payload)

    try:
        with zipfile.ZipFile(io.BytesIO(payload)) as zf:
            raw = zf.read(zf.namelist()[0])
        head = raw.split(b"\n", 1)[0].lower()
        header = 0 if head.startswith(b"update_id") else None
        quotes = pd.read_csv(
            io.BytesIO(raw),
            header=header,
            names=COLUMNS if header is None else None,
            usecols=lambda c: c in ("best_bid_price", "best_ask_price"),
        )
    except Exception:
        return None, False
    return quotes, True


def daily_spread(symbol: str, day: str) -> tuple[float | None, bool]:
    """Медианный относительный спред за день; второй элемент — удалось ли спросить."""
    quotes, ok = fetch_day(symbol, day)
    if quotes is None or quotes.empty:
        return None, ok
    bid = quotes["best_bid_price"].astype(float)
    ask = quotes["best_ask_price"].astype(float)
    valid = (bid > 0) & (ask > bid)
    if valid.sum() < MIN_QUOTES_PER_DAY:
        return None, ok
    mid = (ask[valid] + bid[valid]) / 2.0
    return float(((ask[valid] - bid[valid]) / mid).median()), ok


def pick_symbols(panel: pd.DataFrame) -> list[str]:
    """Монеты, равномерно разложенные по обороту, но только с перпом.

    bookTicker существует лишь для USD-M фьючерсов, поэтому спотовые монеты
    без перпа дают сплошные 404 — на этом первый прогон и собрал ноль строк.
    """
    perp = pd.read_parquet(DATA_DIR / "universe" / "perp_calendar.parquet")
    months = {d[:7] for d in SAMPLE_DAYS}
    with_perp = set(perp.loc[perp["month"].isin(months), "symbol"])

    window = panel[(panel["date"] >= min(SAMPLE_DAYS)) & (panel["date"] <= max(SAMPLE_DAYS))]
    adv = window[window["symbol"].isin(with_perp)].groupby("symbol")["adv"].median()
    adv = adv.dropna()
    adv = adv[adv > 0].sort_values()
    if adv.empty:
        return []
    step = max(1, len(adv) // N_SYMBOLS)
    return list(adv.index[::step][:N_SYMBOLS])


def main() -> int:
    panel = add_rolling_features(load_panel())
    panel["range"] = (panel["high"] - panel["low"]) / panel["close"]

    symbols = pick_symbols(panel)
    print(f"выборка: {len(symbols)} монет x {len(SAMPLE_DAYS)} дней")

    tasks = [(s, d) for s in symbols for d in SAMPLE_DAYS]

    def one(task):
        symbol, day = task
        spread, ok = daily_spread(symbol, day)
        return symbol, day, spread, ok

    rows = []
    done = 0
    failed = 0
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for symbol, day, spread, ok in pool.map(one, tasks):
            done += 1
            if not ok:
                failed += 1
            status = f"{spread:.5%}" if spread is not None else ("нет данных" if ok else "ОТКАЗ")
            print(f"  [{done}/{len(tasks)}] {symbol} {day}: {status}", flush=True)
            if spread is None:
                continue
            stamp = pd.Timestamp(day, tz="UTC")
            bar = panel[(panel["symbol"] == symbol) & (panel["date"] == stamp)]
            if bar.empty or pd.isna(bar["adv"].iloc[0]):
                continue
            rows.append(
                {
                    "symbol": symbol,
                    "date": stamp,
                    "spread": spread,
                    "adv": float(bar["adv"].iloc[0]),
                    "range": float(bar["range"].iloc[0]),
                }
            )

    if failed:
        print(f"\nотказов загрузки: {failed} из {len(tasks)} — это не «нет данных», а сбой")
    if len(rows) < MIN_SAMPLE_ROWS:
        print(f"собрано всего {len(rows)} наблюдений — мало для калибровки")
        return 1

    sample = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    sample.to_parquet(OUT / "spread_sample.parquet", index=False)

    print(f"\nсобрано {len(sample)} символо-дней")
    print(
        f"спред: медиана {sample.spread.median():.4%}, "
        f"min {sample.spread.min():.4%}, max {sample.spread.max():.4%}"
    )

    design = pd.DataFrame(
        {
            "log_adv": np.log(sample["adv"]),
            "log_range": np.log(sample["range"].clip(lower=RANGE_FLOOR)),
        }
    )
    model = sm.OLS(np.log(sample["spread"]), sm.add_constant(design)).fit()
    print("\nмодель log(спред) ~ log(оборот) + log(размах):")
    print(f"  const     {model.params['const']:>8.4f}")
    print(f"  log_adv   {model.params['log_adv']:>8.4f}  (t={model.tvalues['log_adv']:.2f})")
    print(f"  log_range {model.params['log_range']:>8.4f}  (t={model.tvalues['log_range']:.2f})")
    print(f"  R2        {model.rsquared:>8.3f}")

    pd.Series(model.params).to_json(OUT / "spread_model.json")

    check = pd.DataFrame(
        {
            "монета": sample["symbol"],
            "факт": sample["spread"],
            "модель": np.exp(model.predict(sm.add_constant(design))),
        }
    )
    worst = (
        check.assign(ratio=check["модель"] / check["факт"])
        .nlargest(WORST_MISSES_SHOWN, "ratio")
        .rename(columns={"ratio": "отн"})
    )
    print("\nхудшие промахи модели (во сколько раз завышает):")
    print(worst.to_string(index=False, float_format=lambda v: f"{v:.5f}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
