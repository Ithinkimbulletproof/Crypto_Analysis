"""
Phase 3.0 — Alternative Bar Sampling (AFML Ch. 2).

Time bars (1m / 1h / 1d) — единственный текущий способ сэмплирования. AFML
показал, что в крипте дневные распределения returns далеко от IID:

* Weekend / dead-zone часы — почти статика.
* US open / EU open / big news — массивные движения.
* Tree-модели систематически штрафуются за это (один уровень шума на
  очень разнородных bar'ах).

Этот модуль реализует три альтернативные схемы сэмплирования:

* **DollarBarBuilder** — новый bar когда cumulative $USD traded >= порог.
  Каждый bar содержит примерно одинаковое количество "информации"
  (institutional flow). Стандарт de facto для high-volume пар.
* **VolumeBarBuilder** — то же, но по coin volume (для пар где $-объём
  редкий или важна "штучная" активность).
* **CUSUMBarBuilder** — event-driven: bar формируется только когда
  cumulative log-return превышает threshold (asymmetric S+ / S-). AFML
  Ch. 2.5, особенно полезен как информационный filter / event detector.

Дизайн:

* Все билдеры stateless относительно DataFrame: на входе trades-like df
  с колонками ``timestamp`` / ``price`` / ``volume_usd`` (или ``size``).
* Возвращают OHLCV-DataFrame совместимый с FeatureEngineer:
  ``date / open_price / high_price / low_price / close_price / volume``
  + расширенные ``volume_usd`` / ``buy_volume_usd`` / ``sell_volume_usd``
  / ``num_trades`` / ``duration_sec`` (если доступны).
* Bar timestamp = end of accumulation (close time), как в стандартных
  time bars.
* Никакого look-ahead: bar i закрывается ровно когда threshold перешёл,
  следующий bar стартует с trade i+1.
* chunk_id аннотация делается отдельной функцией `annotate_alt_bars`
  через ту же ``dataset_stitching.annotate_time_structure`` —
  единый источник истины с time bars.

Дополнительно:

* ``load_dollar_bars_df`` — reader из Django модели DollarBar в
  OHLCV-DataFrame для текущего pipeline.
* ``load_trade_aggregates_df`` — reader из TradeAggregate
  (per-minute, не raw tick) для построения dollar/volume/CUSUM баров
  поверх уже агрегированных данных (это наша основная производственная
  ветка — raw ticks мы не храним).
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# Дефолтные пороги $-объёма per pair. Подобраны так, чтобы давать ~1 bar
# в час для BTC/ETH/SOL в нормальном volume regime — это держит overall
# горизонт ~24h примерно эквивалентным time-bar модели.
DEFAULT_DOLLAR_THRESHOLDS_USD: dict[str, float] = {
    "BTC/USDT": 10_000_000.0,
    "ETH/USDT": 5_000_000.0,
    "SOL/USDT": 500_000.0,
    "BNB/USDT": 500_000.0,
    "XRP/USDT": 250_000.0,
    "DOGE/USDT": 200_000.0,
    "ADA/USDT": 200_000.0,
    "DEFAULT": 200_000.0,
}

# Volume bars (в монетах). Берём грубо: BTC/USDT bar = ~50 BTC.
DEFAULT_VOLUME_THRESHOLDS: dict[str, float] = {
    "BTC/USDT": 50.0,
    "ETH/USDT": 1_500.0,
    "SOL/USDT": 30_000.0,
    "DEFAULT": 50_000.0,
}

# CUSUM cumulative log-return thresholds (per pair). 0.003 = 30 bps.
DEFAULT_CUSUM_THRESHOLDS: dict[str, float] = {
    "BTC/USDT": 0.005,
    "ETH/USDT": 0.006,
    "SOL/USDT": 0.010,
    "DEFAULT": 0.008,
}

# Какие колонки билдеры возвращают всегда.
OUTPUT_COLUMNS = [
    "date",
    "open_price",
    "high_price",
    "low_price",
    "close_price",
    "volume",
    "volume_usd",
    "buy_volume_usd",
    "sell_volume_usd",
    "num_trades",
    "duration_sec",
    "bar_kind",
]


# ──────────────────────────────────────────────────────────────────────
# Validation
# ──────────────────────────────────────────────────────────────────────

def _validate_trades_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    Привести trades-like DF к каноническому виду:

    Обязательные колонки:
        * ``timestamp`` — UTC datetime (sortable, monotonic после sort)
        * ``price`` — float > 0
        * ``volume_usd`` — float >= 0 (если есть, иначе вычисляется
          из ``size * price``)

    Опционально:
        * ``size`` — coin volume (для VolumeBarBuilder)
        * ``buy_volume_usd`` / ``sell_volume_usd`` — split taker direction

    Возвращает копию, отсортированную по timestamp, без NaN-цен.
    """
    if df is None or df.empty:
        return pd.DataFrame(columns=["timestamp", "price", "volume_usd"])

    if "timestamp" not in df.columns:
        raise KeyError("trades_df должен содержать колонку 'timestamp'")
    if "price" not in df.columns:
        raise KeyError("trades_df должен содержать колонку 'price'")

    out = df.copy()
    if "volume_usd" not in out.columns:
        if "size" not in out.columns:
            raise KeyError(
                "trades_df должен содержать 'volume_usd' или 'size' для "
                "вычисления $-объёма"
            )
        out["volume_usd"] = out["size"].astype(float) * out["price"].astype(float)

    if not pd.api.types.is_datetime64_any_dtype(out["timestamp"]):
        out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True)
    elif getattr(out["timestamp"].dt, "tz", None) is None:
        out["timestamp"] = out["timestamp"].dt.tz_localize("UTC")

    out = out.dropna(subset=["price", "timestamp"])
    out = out[out["price"] > 0]
    out = out.sort_values("timestamp", kind="mergesort").reset_index(drop=True)

    # Fill optional columns with zeros for downstream uniformity
    for col in ("buy_volume_usd", "sell_volume_usd"):
        if col not in out.columns:
            out[col] = 0.0
    if "size" not in out.columns:
        out["size"] = out["volume_usd"] / out["price"]

    return out


# ──────────────────────────────────────────────────────────────────────
# Generic threshold-accumulator
# ──────────────────────────────────────────────────────────────────────

def _accumulate_bars(
    trades: pd.DataFrame,
    threshold: float,
    accumulator_col: str,
    bar_kind: str,
) -> pd.DataFrame:
    """
    Внутренняя реализация Dollar / Volume bars. Накапливает
    ``accumulator_col`` пока сумма не пересечёт ``threshold``.

    Контракт:
        * Bar закрывается на trade i, где cum >= threshold.
        * Следующий bar стартует с trade i+1.
        * Если threshold огромный и trades < threshold → возвращается
          пустой DataFrame (никаких partial-баров).
        * Это исключает look-ahead.
    """
    if trades.empty:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)
    if threshold <= 0:
        raise ValueError(f"threshold must be > 0, got {threshold}")

    # Превращаем в numpy для скорости — для 100K+ trades python-цикл
    # неприемлемо медленный, но vectorize точный bar boundary detection
    # сложно (cumsum + searchsorted работает только когда нет reset).
    # Используем простой греди: cumsum'им весь массив, бьём индексы
    # по threshold через np.searchsorted с "reset".
    accum = trades[accumulator_col].to_numpy(dtype=np.float64)
    n = accum.shape[0]

    # Жадно: каждый раз ищем первый индекс i, где cumsum >= threshold,
    # потом обнуляем cumsum и стартуем заново.
    starts: list[int] = []
    ends: list[int] = []
    start = 0
    running = 0.0
    for i in range(n):
        running += accum[i]
        if running >= threshold:
            starts.append(start)
            ends.append(i)
            start = i + 1
            running = 0.0

    if not starts:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    timestamps = trades["timestamp"].to_numpy()
    prices = trades["price"].to_numpy(dtype=np.float64)
    sizes = trades["size"].to_numpy(dtype=np.float64)
    usd = trades["volume_usd"].to_numpy(dtype=np.float64)
    buys = trades["buy_volume_usd"].to_numpy(dtype=np.float64)
    sells = trades["sell_volume_usd"].to_numpy(dtype=np.float64)

    rows = []
    for s, e in zip(starts, ends):
        slc_p = prices[s : e + 1]
        rows.append({
            "date": timestamps[e],
            "open_price": float(slc_p[0]),
            "high_price": float(slc_p.max()),
            "low_price": float(slc_p.min()),
            "close_price": float(slc_p[-1]),
            "volume": float(sizes[s : e + 1].sum()),
            "volume_usd": float(usd[s : e + 1].sum()),
            "buy_volume_usd": float(buys[s : e + 1].sum()),
            "sell_volume_usd": float(sells[s : e + 1].sum()),
            "num_trades": int(e - s + 1),
            "duration_sec": _td_seconds(timestamps[e], timestamps[s]),
            "bar_kind": bar_kind,
        })

    bars = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
    bars["date"] = pd.to_datetime(bars["date"], utc=True)
    return bars


def _td_seconds(t_end, t_start) -> float:
    """
    Безопасно вычислить разницу в секундах между двумя timestamps,
    независимо от того, дали ли нам ``pd.Timestamp``, ``np.datetime64``
    или python ``datetime``.
    """
    delta = t_end - t_start
    if hasattr(delta, "total_seconds"):
        return float(delta.total_seconds())
    return float(np.asarray(delta, dtype="timedelta64[ns]").astype("int64") / 1e9)


# ──────────────────────────────────────────────────────────────────────
# DollarBarBuilder
# ──────────────────────────────────────────────────────────────────────

@dataclass
class DollarBarBuilder:
    """
    Bar закрывается когда cumulative $-volume пересёк ``threshold_usd``.

    Использование:
        builder = DollarBarBuilder(threshold_usd=10_000_000)
        bars = builder.build(trades_df)

    Параметры:
        threshold_usd : float, > 0
            Целевой $-объём bar'а.
        symbol : str | None
            Для логирования и автоматического подбора threshold через
            :data:`DEFAULT_DOLLAR_THRESHOLDS_USD`.
    """
    threshold_usd: float
    symbol: Optional[str] = None

    @classmethod
    def for_symbol(cls, symbol: str) -> "DollarBarBuilder":
        thr = DEFAULT_DOLLAR_THRESHOLDS_USD.get(
            symbol, DEFAULT_DOLLAR_THRESHOLDS_USD["DEFAULT"],
        )
        return cls(threshold_usd=thr, symbol=symbol)

    def build(self, trades_df: pd.DataFrame) -> pd.DataFrame:
        trades = _validate_trades_df(trades_df)
        bars = _accumulate_bars(
            trades,
            threshold=self.threshold_usd,
            accumulator_col="volume_usd",
            bar_kind="dollar",
        )
        if self.symbol is not None and not bars.empty:
            bars["series"] = self.symbol
        return bars


# ──────────────────────────────────────────────────────────────────────
# VolumeBarBuilder
# ──────────────────────────────────────────────────────────────────────

@dataclass
class VolumeBarBuilder:
    """
    Bar закрывается когда cumulative coin volume пересёк ``threshold``.

    Чаще полезен, когда $-volume сильно зависит от спайков цены
    (deflation-aware sampling).
    """
    threshold: float
    symbol: Optional[str] = None

    @classmethod
    def for_symbol(cls, symbol: str) -> "VolumeBarBuilder":
        thr = DEFAULT_VOLUME_THRESHOLDS.get(
            symbol, DEFAULT_VOLUME_THRESHOLDS["DEFAULT"],
        )
        return cls(threshold=thr, symbol=symbol)

    def build(self, trades_df: pd.DataFrame) -> pd.DataFrame:
        trades = _validate_trades_df(trades_df)
        bars = _accumulate_bars(
            trades,
            threshold=self.threshold,
            accumulator_col="size",
            bar_kind="volume",
        )
        if self.symbol is not None and not bars.empty:
            bars["series"] = self.symbol
        return bars


# ──────────────────────────────────────────────────────────────────────
# CUSUMBarBuilder (event-driven sampling)
# ──────────────────────────────────────────────────────────────────────

@dataclass
class CUSUMBarBuilder:
    """
    AFML Ch. 2.5: symmetric CUSUM filter.

    Поддерживает два running cumulative sums S+ (положительные log-returns)
    и S- (отрицательные). При |S+| >= threshold или |S-| >= threshold —
    сэмплируем event-bar и оба cumsum'а сбрасываются в 0.

    bar содержит OHLCV агрегированный по trades между двумя event'ами.
    """
    threshold: float
    symbol: Optional[str] = None

    @classmethod
    def for_symbol(cls, symbol: str) -> "CUSUMBarBuilder":
        thr = DEFAULT_CUSUM_THRESHOLDS.get(
            symbol, DEFAULT_CUSUM_THRESHOLDS["DEFAULT"],
        )
        return cls(threshold=thr, symbol=symbol)

    def build(self, trades_df: pd.DataFrame) -> pd.DataFrame:
        trades = _validate_trades_df(trades_df)
        if trades.empty:
            return pd.DataFrame(columns=OUTPUT_COLUMNS)
        if self.threshold <= 0:
            raise ValueError(f"threshold must be > 0, got {self.threshold}")

        prices = trades["price"].to_numpy(dtype=np.float64)
        n = prices.shape[0]
        if n < 2:
            return pd.DataFrame(columns=OUTPUT_COLUMNS)

        log_ret = np.zeros(n, dtype=np.float64)
        log_ret[1:] = np.log(prices[1:] / prices[:-1])

        starts: list[int] = []
        ends: list[int] = []
        s_pos = 0.0
        s_neg = 0.0
        start = 0
        for i in range(1, n):
            s_pos = max(0.0, s_pos + log_ret[i])
            s_neg = min(0.0, s_neg + log_ret[i])
            if s_pos >= self.threshold or abs(s_neg) >= self.threshold:
                starts.append(start)
                ends.append(i)
                start = i + 1
                s_pos = 0.0
                s_neg = 0.0

        if not starts:
            return pd.DataFrame(columns=OUTPUT_COLUMNS)

        timestamps = trades["timestamp"].to_numpy()
        sizes = trades["size"].to_numpy(dtype=np.float64)
        usd = trades["volume_usd"].to_numpy(dtype=np.float64)
        buys = trades["buy_volume_usd"].to_numpy(dtype=np.float64)
        sells = trades["sell_volume_usd"].to_numpy(dtype=np.float64)

        rows = []
        for s, e in zip(starts, ends):
            slc_p = prices[s : e + 1]
            rows.append({
                "date": timestamps[e],
                "open_price": float(slc_p[0]),
                "high_price": float(slc_p.max()),
                "low_price": float(slc_p.min()),
                "close_price": float(slc_p[-1]),
                "volume": float(sizes[s : e + 1].sum()),
                "volume_usd": float(usd[s : e + 1].sum()),
                "buy_volume_usd": float(buys[s : e + 1].sum()),
                "sell_volume_usd": float(sells[s : e + 1].sum()),
                "num_trades": int(e - s + 1),
                "duration_sec": _td_seconds(timestamps[e], timestamps[s]),
                "bar_kind": "cusum",
            })

        bars = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
        bars["date"] = pd.to_datetime(bars["date"], utc=True)
        if self.symbol is not None:
            bars["series"] = self.symbol
        return bars


# ──────────────────────────────────────────────────────────────────────
# Chunk annotation (общий источник для time/dollar/volume/cusum)
# ──────────────────────────────────────────────────────────────────────

def annotate_alt_bars(
    bars_df: pd.DataFrame,
    series_col: str = "series",
) -> pd.DataFrame:
    """
    Добавляет ``chunk_id`` / ``has_gap`` / ``time_since_last_bar_minutes``
    через тот же helper, что используется для time bars
    (preprocess.dataset_stitching.annotate_time_structure).

    Это позволяет downstream chunk-aware rolling / fracdiff одинаково
    работать на любых bars.
    """
    if bars_df.empty:
        return bars_df.copy()
    from crypto_analysis.preprocess.dataset_stitching import annotate_time_structure
    return annotate_time_structure(
        bars_df,
        time_col="date",
        group_col=series_col if series_col in bars_df.columns else None,
    )


# ──────────────────────────────────────────────────────────────────────
# Readers from DB
# ──────────────────────────────────────────────────────────────────────

def load_dollar_bars_df(
    symbols: Optional[list[str]] = None,
    start_ts: Optional[pd.Timestamp] = None,
    end_ts: Optional[pd.Timestamp] = None,
) -> pd.DataFrame:
    """
    Прочитать persisted DollarBar строки из БД и привести к
    OHLCV-DataFrame, совместимому с FeatureEngineer.

    Колонка ``series`` нормализуется в формат ``BTC/USDT`` (как везде
    в pipeline). ``date`` = ``end_ts`` бара (close-time).
    """
    from crypto_analysis.models import DollarBar

    qs = DollarBar.objects.all().values(
        "symbol",
        "start_ts", "end_ts",
        "open_price", "high_price", "low_price", "close_price",
        "volume_coins", "volume_usd",
        "buy_volume_usd", "sell_volume_usd",
        "num_trades", "duration_sec",
    )
    if symbols:
        qs = qs.filter(symbol__in=symbols)
    if start_ts is not None:
        qs = qs.filter(end_ts__gte=start_ts)
    if end_ts is not None:
        qs = qs.filter(end_ts__lte=end_ts)

    df = pd.DataFrame.from_records(qs)
    if df.empty:
        return pd.DataFrame(columns=OUTPUT_COLUMNS + ["series"])

    df["date"] = pd.to_datetime(df["end_ts"], utc=True)
    df = df.rename(columns={
        "volume_coins": "volume",
    })
    df["series"] = df["symbol"].apply(_normalize_symbol)
    df["bar_kind"] = "dollar"
    return df[OUTPUT_COLUMNS + ["series"]].sort_values(
        ["series", "date"]
    ).reset_index(drop=True)


def load_trade_aggregates_df(
    symbols: Optional[list[str]] = None,
    start_ts: Optional[pd.Timestamp] = None,
    end_ts: Optional[pd.Timestamp] = None,
) -> pd.DataFrame:
    """
    Прочитать per-minute TradeAggregate и привести к "synthetic trades"
    формату, который понимает любой из *BarBuilder ниже.

    Каждая запись TradeAggregate (1 минута) превращается в один
    "synthetic trade" с:
        * timestamp = TradeAggregate.timestamp
        * price = price_close (или mid of open/close если close=None)
        * volume_usd = total_volume_usd
        * size = total_volume_usd / price
        * buy_volume_usd / sell_volume_usd = taker_buy/sell_volume_usd

    Это даёт нам fall-back на minute-level granularity без хранения
    raw ticks. Точность dollar/volume bar становится round-trip ±1
    минуты — приемлемо для 24h-горизонта моделей.
    """
    from crypto_analysis.models import TradeAggregate

    qs = TradeAggregate.objects.all().values(
        "symbol", "timestamp",
        "total_volume_usd", "taker_buy_volume_usd", "taker_sell_volume_usd",
        "price_open", "price_close", "price_high", "price_low",
    )
    if symbols:
        qs = qs.filter(symbol__in=symbols)
    if start_ts is not None:
        qs = qs.filter(timestamp__gte=start_ts)
    if end_ts is not None:
        qs = qs.filter(timestamp__lte=end_ts)

    df = pd.DataFrame.from_records(qs)
    if df.empty:
        return pd.DataFrame(columns=[
            "timestamp", "series", "price", "volume_usd", "size",
            "buy_volume_usd", "sell_volume_usd",
        ])

    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df["series"] = df["symbol"].apply(_normalize_symbol)

    # Choose representative price for the minute (close if present,
    # otherwise mid of high/low, otherwise mid of open/close, otherwise open).
    # combine_first без копий не справляется с all-NaN columns в pandas 2.3+ —
    # используем явный fallback через np.where для предсказуемого dtype.
    close = pd.to_numeric(df["price_close"], errors="coerce")
    open_ = pd.to_numeric(df["price_open"], errors="coerce")
    high = pd.to_numeric(df["price_high"], errors="coerce")
    low = pd.to_numeric(df["price_low"], errors="coerce")

    mid_hl = (high + low) / 2.0
    mid_oc = (open_ + close) / 2.0
    df["price"] = (
        close.where(close.notna(),
                    mid_oc.where(mid_oc.notna(),
                                 mid_hl.where(mid_hl.notna(),
                                              open_)))
    )

    df = df.dropna(subset=["price"])
    df = df[df["price"] > 0]
    df["volume_usd"] = df["total_volume_usd"].astype(float)
    df["size"] = df["volume_usd"] / df["price"]
    df["buy_volume_usd"] = df["taker_buy_volume_usd"].astype(float).fillna(0.0)
    df["sell_volume_usd"] = df["taker_sell_volume_usd"].astype(float).fillna(0.0)

    return df[[
        "timestamp", "series", "price", "volume_usd", "size",
        "buy_volume_usd", "sell_volume_usd",
    ]].sort_values(["series", "timestamp"]).reset_index(drop=True)


# ──────────────────────────────────────────────────────────────────────
# Public batch helper
# ──────────────────────────────────────────────────────────────────────

def build_alt_bars_from_aggregates(
    aggregates_df: pd.DataFrame,
    bar_type: str = "dollar",
    thresholds: Optional[dict[str, float]] = None,
) -> pd.DataFrame:
    """
    Применить выбранный билдер ко всем series в `aggregates_df`
    (формат от ``load_trade_aggregates_df``). Возвращает единый DF
    с колонкой ``series`` + chunk-аннотацию.

    Параметры:
        bar_type : "dollar" | "volume" | "cusum"
        thresholds : переопределить дефолты per-symbol; если None —
            используются DEFAULT_*_THRESHOLDS.
    """
    if aggregates_df is None or aggregates_df.empty:
        return pd.DataFrame(columns=OUTPUT_COLUMNS + ["series"])

    if "series" not in aggregates_df.columns:
        raise KeyError(
            "aggregates_df должен содержать колонку 'series' "
            "(используй load_trade_aggregates_df)"
        )

    bar_type = bar_type.lower()
    if bar_type not in {"dollar", "volume", "cusum"}:
        raise ValueError(
            f"unknown bar_type={bar_type!r} (expected dollar/volume/cusum)"
        )

    out_parts: list[pd.DataFrame] = []
    for series_val, sub in aggregates_df.groupby("series", sort=False):
        if bar_type == "dollar":
            thr = (
                thresholds.get(series_val, DEFAULT_DOLLAR_THRESHOLDS_USD["DEFAULT"])
                if thresholds
                else DEFAULT_DOLLAR_THRESHOLDS_USD.get(
                    series_val, DEFAULT_DOLLAR_THRESHOLDS_USD["DEFAULT"]
                )
            )
            builder: DollarBarBuilder | VolumeBarBuilder | CUSUMBarBuilder
            builder = DollarBarBuilder(threshold_usd=thr, symbol=series_val)
        elif bar_type == "volume":
            thr = (
                thresholds.get(series_val, DEFAULT_VOLUME_THRESHOLDS["DEFAULT"])
                if thresholds
                else DEFAULT_VOLUME_THRESHOLDS.get(
                    series_val, DEFAULT_VOLUME_THRESHOLDS["DEFAULT"]
                )
            )
            builder = VolumeBarBuilder(threshold=thr, symbol=series_val)
        else:  # cusum
            thr = (
                thresholds.get(series_val, DEFAULT_CUSUM_THRESHOLDS["DEFAULT"])
                if thresholds
                else DEFAULT_CUSUM_THRESHOLDS.get(
                    series_val, DEFAULT_CUSUM_THRESHOLDS["DEFAULT"]
                )
            )
            builder = CUSUMBarBuilder(threshold=thr, symbol=series_val)

        bars = builder.build(sub)
        if not bars.empty:
            out_parts.append(bars)

    if not out_parts:
        return pd.DataFrame(columns=OUTPUT_COLUMNS + ["series"])

    merged = pd.concat(out_parts, ignore_index=True)
    return annotate_alt_bars(merged, series_col="series")


# ──────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────

def _normalize_symbol(raw: str) -> str:
    """
    Перевести БД-формат ``BTCUSDT`` или ``BTC/USDT`` в канонический
    ``BTC/USDT`` (как используется в SIGNAL_PAIRS/CRYPTOPAIRS).
    """
    if raw is None:
        return ""
    s = str(raw).upper().strip()
    if "/" in s:
        return s
    # Стандартные quote currencies, отсортированные по длине (длиннее
    # сначала), чтобы USDT не съел USDC ошибочно.
    for quote in ("USDT", "USDC", "BUSD", "USD"):
        if s.endswith(quote) and len(s) > len(quote):
            base = s[: -len(quote)]
            return f"{base}/{quote}"
    return s


__all__ = [
    "DEFAULT_DOLLAR_THRESHOLDS_USD",
    "DEFAULT_VOLUME_THRESHOLDS",
    "DEFAULT_CUSUM_THRESHOLDS",
    "OUTPUT_COLUMNS",
    "DollarBarBuilder",
    "VolumeBarBuilder",
    "CUSUMBarBuilder",
    "annotate_alt_bars",
    "load_dollar_bars_df",
    "load_trade_aggregates_df",
    "build_alt_bars_from_aggregates",
]
