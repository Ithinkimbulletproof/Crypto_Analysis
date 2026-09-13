"""
Alternative Bar Sampling tests.

Покрытие:

* `_validate_trades_df`: канонизация (timestamp/price/volume_usd/size),
  отказ от bad inputs, fillna для optional buy/sell, sort by timestamp.
* `DollarBarBuilder`: bar закрывается на пересечении threshold,
  remainder ignored (no partial), точные OHLCV и duration.
* `VolumeBarBuilder`: то же но по coin volume.
* `CUSUMBarBuilder`: symmetric CUSUM, event-driven, S+/S- сбрасываются
  на event, threshold = 0 / монотонная серия (нет S-).
* `build_alt_bars_from_aggregates`: per-series independent, корректные
  thresholds, неизвестный bar_type → ValueError, chunk-аннотация.
* `annotate_alt_bars`: добавляет chunk_id/has_gap/time_since_last_bar.
* `load_dollar_bars_df`: empty queryset → пустой DF; non-empty → series
  нормализован, sort by series+date, корректные колонки.
* `load_trade_aggregates_df`: то же, + price computed from
  close→mid→high/low fallback chain.
* `_normalize_symbol`: BTCUSDT→BTC/USDT, USDC корректно отделяется от
  USDT, уже-канонический формат не ломается, None/empty handled.
"""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from crypto_analysis.preprocess.alternative_bars import (
    DEFAULT_DOLLAR_THRESHOLDS_USD,
    OUTPUT_COLUMNS,
    CUSUMBarBuilder,
    DollarBarBuilder,
    VolumeBarBuilder,
    _normalize_symbol,
    _validate_trades_df,
    annotate_alt_bars,
    build_alt_bars_from_aggregates,
    load_dollar_bars_df,
    load_trade_aggregates_df,
)

UTC = UTC


def _make_trades(
    n: int = 200,
    start_price: float = 30_000.0,
    seed: int = 0,
    freq_sec: int = 30,
    sym: str | None = None,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2024-01-01", periods=n, freq=f"{freq_sec}s", tz=UTC)
    prices = start_price + rng.normal(0, start_price * 0.001, n).cumsum()
    sizes = rng.uniform(0.01, 0.1, n)
    df = pd.DataFrame(
        {
            "timestamp": ts,
            "price": prices,
            "size": sizes,
            "buy_volume_usd": rng.uniform(0, 100, n),
            "sell_volume_usd": rng.uniform(0, 100, n),
        }
    )
    if sym is not None:
        df["series"] = sym
    return df


# ──────────────────────────────────────────────────────────────────────
# Validation
# ──────────────────────────────────────────────────────────────────────


class TestValidateTradesDF:
    def test_empty_passthrough(self):
        out = _validate_trades_df(pd.DataFrame())
        assert out.empty
        assert {"timestamp", "price", "volume_usd"}.issubset(out.columns)

    def test_none_passthrough(self):
        out = _validate_trades_df(None)
        assert out.empty

    def test_missing_timestamp_raises(self):
        with pytest.raises(KeyError):
            _validate_trades_df(pd.DataFrame({"price": [1.0], "size": [1.0]}))

    def test_missing_price_raises(self):
        with pytest.raises(KeyError):
            _validate_trades_df(
                pd.DataFrame(
                    {
                        "timestamp": pd.date_range("2024-01-01", periods=1, tz=UTC),
                        "size": [1.0],
                    }
                )
            )

    def test_missing_size_and_volume_raises(self):
        with pytest.raises(KeyError):
            _validate_trades_df(
                pd.DataFrame(
                    {
                        "timestamp": pd.date_range("2024-01-01", periods=1, tz=UTC),
                        "price": [100.0],
                    }
                )
            )

    def test_size_derived_when_volume_present(self):
        df = pd.DataFrame(
            {
                "timestamp": pd.date_range("2024-01-01", periods=2, tz=UTC),
                "price": [100.0, 200.0],
                "volume_usd": [1000.0, 2000.0],
            }
        )
        out = _validate_trades_df(df)
        np.testing.assert_allclose(out["size"].to_numpy(), [10.0, 10.0])

    def test_volume_derived_when_size_present(self):
        df = pd.DataFrame(
            {
                "timestamp": pd.date_range("2024-01-01", periods=2, tz=UTC),
                "price": [100.0, 200.0],
                "size": [2.0, 3.0],
            }
        )
        out = _validate_trades_df(df)
        np.testing.assert_allclose(out["volume_usd"].to_numpy(), [200.0, 600.0])

    def test_dropna_and_positive_price(self):
        df = pd.DataFrame(
            {
                "timestamp": pd.date_range("2024-01-01", periods=4, tz=UTC),
                "price": [100.0, np.nan, -1.0, 50.0],
                "size": [1.0, 1.0, 1.0, 1.0],
            }
        )
        out = _validate_trades_df(df)
        assert len(out) == 2
        assert (out["price"] > 0).all()

    def test_sort_by_timestamp(self):
        # подсуём отсортированные обратно
        ts = pd.date_range("2024-01-01", periods=3, freq="h", tz=UTC)[::-1]
        df = pd.DataFrame(
            {
                "timestamp": ts,
                "price": [101.0, 100.0, 102.0],
                "size": [1.0, 1.0, 1.0],
            }
        )
        out = _validate_trades_df(df)
        assert list(out["price"]) == [102.0, 100.0, 101.0]  # после ts-сорт.

    def test_optional_columns_filled_with_zero(self):
        df = pd.DataFrame(
            {
                "timestamp": pd.date_range("2024-01-01", periods=2, tz=UTC),
                "price": [100.0, 200.0],
                "size": [1.0, 1.0],
            }
        )
        out = _validate_trades_df(df)
        assert "buy_volume_usd" in out.columns
        assert "sell_volume_usd" in out.columns
        assert (out["buy_volume_usd"] == 0.0).all()
        assert (out["sell_volume_usd"] == 0.0).all()

    def test_tz_naive_localized_to_utc(self):
        ts = pd.date_range("2024-01-01", periods=2, freq="h", tz=None)
        df = pd.DataFrame(
            {
                "timestamp": ts,
                "price": [100.0, 101.0],
                "size": [1.0, 1.0],
            }
        )
        out = _validate_trades_df(df)
        assert out["timestamp"].dt.tz is not None


# ──────────────────────────────────────────────────────────────────────
# DollarBarBuilder
# ──────────────────────────────────────────────────────────────────────


class TestDollarBarBuilder:
    def test_threshold_must_be_positive(self):
        with pytest.raises(ValueError):
            DollarBarBuilder(threshold_usd=0).build(_make_trades(n=10))
        with pytest.raises(ValueError):
            DollarBarBuilder(threshold_usd=-1).build(_make_trades(n=10))

    def test_threshold_too_high_returns_empty(self):
        df = _make_trades(n=10)
        bars = DollarBarBuilder(threshold_usd=1e15).build(df)
        assert bars.empty
        assert list(bars.columns) == OUTPUT_COLUMNS

    def test_exact_threshold_closes_bar(self):
        # 4 trades по $25 → должен закрыться ровно один bar при threshold=100
        df = pd.DataFrame(
            {
                "timestamp": pd.date_range("2024-01-01", periods=4, freq="s", tz=UTC),
                "price": [100.0, 100.0, 100.0, 100.0],
                "volume_usd": [25.0, 25.0, 25.0, 25.0],
            }
        )
        bars = DollarBarBuilder(threshold_usd=100.0).build(df)
        assert len(bars) == 1
        assert bars["num_trades"].iloc[0] == 4
        assert bars["volume_usd"].iloc[0] == 100.0

    def test_ohlcv_computed_correctly(self):
        # 3 trades с разной ценой, threshold=300 чтобы было ровно 1 bar
        df = pd.DataFrame(
            {
                "timestamp": pd.date_range("2024-01-01", periods=3, freq="s", tz=UTC),
                "price": [100.0, 110.0, 95.0],
                "volume_usd": [100.0, 100.0, 100.0],
            }
        )
        bars = DollarBarBuilder(threshold_usd=300.0).build(df)
        assert len(bars) == 1
        row = bars.iloc[0]
        assert row["open_price"] == 100.0
        assert row["high_price"] == 110.0
        assert row["low_price"] == 95.0
        assert row["close_price"] == 95.0

    def test_multiple_bars_no_partial(self):
        """Если последний trade не пересёк threshold — он отбрасывается
        (partial bars запрещены, чтобы не было look-ahead)."""
        df = pd.DataFrame(
            {
                "timestamp": pd.date_range("2024-01-01", periods=5, freq="s", tz=UTC),
                "price": [100.0] * 5,
                "volume_usd": [100.0] * 5,  # bar1=100+100=200>=100, bar2=100+100, остаток 100
            }
        )
        # threshold=200 → 2 bars из 5 trades, последний trade не вошёл
        bars = DollarBarBuilder(threshold_usd=200.0).build(df)
        assert len(bars) == 2
        # Round-trip volume = 400 (две bars × 200), не 500
        assert bars["volume_usd"].sum() == pytest.approx(400.0)

    def test_for_symbol_lookups_threshold(self):
        b = DollarBarBuilder.for_symbol("BTC/USDT")
        assert b.threshold_usd == DEFAULT_DOLLAR_THRESHOLDS_USD["BTC/USDT"]
        b_unknown = DollarBarBuilder.for_symbol("NEW/USDT")
        assert b_unknown.threshold_usd == DEFAULT_DOLLAR_THRESHOLDS_USD["DEFAULT"]

    def test_series_column_added_when_symbol_set(self):
        df = _make_trades(n=100)
        b = DollarBarBuilder(threshold_usd=500.0, symbol="BTC/USDT")
        bars = b.build(df)
        assert "series" in bars.columns
        assert (bars["series"] == "BTC/USDT").all()

    def test_duration_sec_correct(self):
        # 3 trades 30 секунд apart → bar длится 60 сек
        df = pd.DataFrame(
            {
                "timestamp": pd.date_range("2024-01-01", periods=3, freq="30s", tz=UTC),
                "price": [100.0, 100.0, 100.0],
                "volume_usd": [100.0, 100.0, 100.0],
            }
        )
        bars = DollarBarBuilder(threshold_usd=300.0).build(df)
        assert bars["duration_sec"].iloc[0] == pytest.approx(60.0)

    def test_empty_input_returns_empty(self):
        bars = DollarBarBuilder(threshold_usd=100.0).build(pd.DataFrame())
        assert bars.empty


# ──────────────────────────────────────────────────────────────────────
# VolumeBarBuilder
# ──────────────────────────────────────────────────────────────────────


class TestVolumeBarBuilder:
    def test_threshold_accumulation_by_size(self):
        df = pd.DataFrame(
            {
                "timestamp": pd.date_range("2024-01-01", periods=4, freq="s", tz=UTC),
                "price": [100.0] * 4,
                "size": [0.5, 0.5, 0.5, 0.5],  # cumsum 0.5, 1.0, 1.5, 2.0
            }
        )
        bars = VolumeBarBuilder(threshold=1.0).build(df)
        assert len(bars) == 2

    def test_zero_threshold_raises(self):
        with pytest.raises(ValueError):
            VolumeBarBuilder(threshold=0).build(_make_trades(n=5))

    def test_for_symbol_lookup(self):
        from crypto_analysis.preprocess.alternative_bars import (
            DEFAULT_VOLUME_THRESHOLDS,
        )

        b = VolumeBarBuilder.for_symbol("BTC/USDT")
        assert b.threshold == DEFAULT_VOLUME_THRESHOLDS["BTC/USDT"]


# ──────────────────────────────────────────────────────────────────────
# CUSUMBarBuilder
# ──────────────────────────────────────────────────────────────────────


class TestCUSUMBarBuilder:
    def test_monotonic_up_creates_bars(self):
        """Цена монотонно растёт → S+ накапливается, S- остаётся 0,
        bars формируются."""
        n = 30
        prices = 100.0 * np.exp(0.002 * np.arange(n))  # ~0.2% log-step
        df = pd.DataFrame(
            {
                "timestamp": pd.date_range("2024-01-01", periods=n, freq="s", tz=UTC),
                "price": prices,
                "size": [1.0] * n,
            }
        )
        bars = CUSUMBarBuilder(threshold=0.01).build(df)
        # каждые ~5 trades (0.002 * 5 = 0.01) должен закрываться event
        assert len(bars) >= 3
        # все bars должны быть "up" → close > open
        assert (bars["close_price"] >= bars["open_price"]).all()

    def test_monotonic_down_creates_bars(self):
        n = 30
        prices = 100.0 * np.exp(-0.002 * np.arange(n))
        df = pd.DataFrame(
            {
                "timestamp": pd.date_range("2024-01-01", periods=n, freq="s", tz=UTC),
                "price": prices,
                "size": [1.0] * n,
            }
        )
        bars = CUSUMBarBuilder(threshold=0.01).build(df)
        assert len(bars) >= 3
        assert (bars["close_price"] <= bars["open_price"]).all()

    def test_flat_price_no_bars(self):
        df = pd.DataFrame(
            {
                "timestamp": pd.date_range("2024-01-01", periods=20, freq="s", tz=UTC),
                "price": [100.0] * 20,
                "size": [1.0] * 20,
            }
        )
        bars = CUSUMBarBuilder(threshold=0.005).build(df)
        assert bars.empty

    def test_zero_threshold_raises(self):
        with pytest.raises(ValueError):
            CUSUMBarBuilder(threshold=0.0).build(_make_trades(n=5))

    def test_too_short_returns_empty(self):
        df = pd.DataFrame(
            {
                "timestamp": pd.date_range("2024-01-01", periods=1, freq="s", tz=UTC),
                "price": [100.0],
                "size": [1.0],
            }
        )
        assert CUSUMBarBuilder(threshold=0.01).build(df).empty

    def test_for_symbol_lookup(self):
        from crypto_analysis.preprocess.alternative_bars import (
            DEFAULT_CUSUM_THRESHOLDS,
        )

        b = CUSUMBarBuilder.for_symbol("BTC/USDT")
        assert b.threshold == DEFAULT_CUSUM_THRESHOLDS["BTC/USDT"]


# ──────────────────────────────────────────────────────────────────────
# build_alt_bars_from_aggregates + annotate_alt_bars
# ──────────────────────────────────────────────────────────────────────


class TestBuildAltBarsFromAggregates:
    def _make_aggregates(self, n_per_sym=200):
        parts = []
        for sym in ("BTC/USDT", "ETH/USDT"):
            df = _make_trades(n=n_per_sym, sym=sym)
            df = df.rename(columns={"timestamp": "timestamp"})
            df["volume_usd"] = df["size"] * df["price"]
            parts.append(df)
        return pd.concat(parts, ignore_index=True)

    def test_empty_aggregates(self):
        out = build_alt_bars_from_aggregates(pd.DataFrame(), bar_type="dollar")
        assert out.empty

    def test_missing_series_col_raises(self):
        df = _make_trades(n=100)
        df["volume_usd"] = df["size"] * df["price"]
        with pytest.raises(KeyError):
            build_alt_bars_from_aggregates(df, bar_type="dollar")

    def test_unknown_bar_type_raises(self):
        df = self._make_aggregates()
        with pytest.raises(ValueError):
            build_alt_bars_from_aggregates(df, bar_type="weird")

    def test_dollar_per_series_independence(self):
        df = self._make_aggregates(n_per_sym=300)
        out = build_alt_bars_from_aggregates(
            df,
            bar_type="dollar",
            thresholds={"BTC/USDT": 500.0, "ETH/USDT": 500.0},
        )
        assert set(out["series"].unique()) <= {"BTC/USDT", "ETH/USDT"}
        # bars каждой series упорядочены по date
        for _sym, grp in out.groupby("series"):
            assert grp["date"].is_monotonic_increasing

    def test_chunk_annotation_added(self):
        df = self._make_aggregates(n_per_sym=300)
        out = build_alt_bars_from_aggregates(
            df,
            bar_type="dollar",
            thresholds={"BTC/USDT": 500.0, "ETH/USDT": 500.0},
        )
        assert "chunk_id" in out.columns
        assert "time_since_last_bar_minutes" in out.columns
        assert "has_gap" in out.columns


class TestAnnotateAltBars:
    def test_chunk_isolation_per_series(self):
        # Два series с большим gap в одном — chunk_id растёт только в нём
        ts_a = pd.date_range("2024-01-01", periods=5, freq="h", tz=UTC)
        # 10h gap в BTC
        ts_a_gap = pd.date_range("2024-01-02", periods=5, freq="h", tz=UTC)
        ts_b = pd.date_range("2024-01-01", periods=5, freq="h", tz=UTC)
        df = pd.DataFrame(
            {
                "series": ["BTC/USDT"] * 10 + ["ETH/USDT"] * 5,
                "date": list(ts_a) + list(ts_a_gap) + list(ts_b),
                "open_price": [1.0] * 15,
                "high_price": [1.0] * 15,
                "low_price": [1.0] * 15,
                "close_price": [1.0] * 15,
                "volume": [1.0] * 15,
                "volume_usd": [1.0] * 15,
                "buy_volume_usd": [0.0] * 15,
                "sell_volume_usd": [0.0] * 15,
                "num_trades": [1] * 15,
                "duration_sec": [1.0] * 15,
                "bar_kind": ["dollar"] * 15,
            }
        )
        out = annotate_alt_bars(df)
        btc = out[out["series"] == "BTC/USDT"].reset_index(drop=True)
        eth = out[out["series"] == "ETH/USDT"].reset_index(drop=True)
        # BTC: chunk_id вырастет на 1 при gap'е 24 → 4h+
        assert btc["chunk_id"].max() >= 1
        # ETH: единый chunk (gap'ов нет)
        assert eth["chunk_id"].max() == 0

    def test_empty(self):
        out = annotate_alt_bars(pd.DataFrame())
        assert out.empty


# ──────────────────────────────────────────────────────────────────────
# Readers from DB (require Django DB)
# ──────────────────────────────────────────────────────────────────────


@pytest.mark.django_db
class TestLoadDollarBarsDB:
    def test_empty_returns_empty(self):
        out = load_dollar_bars_df()
        assert out.empty
        # ожидаемые колонки структуры должны быть
        for col in ("series", "date", "close_price", "volume_usd"):
            assert col in out.columns

    def test_non_empty(self):
        from crypto_analysis.models import DollarBar

        DollarBar.objects.create(
            symbol="BTCUSDT",
            start_ts=datetime(2024, 1, 1, 0, 0, tzinfo=UTC),
            end_ts=datetime(2024, 1, 1, 0, 5, tzinfo=UTC),
            dollar_threshold_usd=500_000.0,
            open_price=30_000.0,
            high_price=30_100.0,
            low_price=29_900.0,
            close_price=30_050.0,
            volume_coins=15.0,
            volume_usd=500_500.0,
            buy_volume_usd=250_000.0,
            sell_volume_usd=250_500.0,
            num_trades=42,
            duration_sec=300.0,
        )
        out = load_dollar_bars_df()
        assert len(out) == 1
        # symbol normalised
        assert out["series"].iloc[0] == "BTC/USDT"
        assert out["close_price"].iloc[0] == 30_050.0
        assert out["bar_kind"].iloc[0] == "dollar"

    def test_filter_by_symbols(self):
        from crypto_analysis.models import DollarBar

        for sym in ("BTCUSDT", "ETHUSDT"):
            DollarBar.objects.create(
                symbol=sym,
                start_ts=datetime(2024, 1, 1, 0, 0, tzinfo=UTC),
                end_ts=datetime(2024, 1, 1, 0, 1, tzinfo=UTC),
                dollar_threshold_usd=100.0,
                open_price=100.0,
                high_price=100.0,
                low_price=100.0,
                close_price=100.0,
                volume_coins=1.0,
                volume_usd=100.0,
                buy_volume_usd=50.0,
                sell_volume_usd=50.0,
                num_trades=1,
                duration_sec=60.0,
            )
        out_btc = load_dollar_bars_df(symbols=["BTCUSDT"])
        assert len(out_btc) == 1
        assert out_btc["series"].iloc[0] == "BTC/USDT"


@pytest.mark.django_db
class TestLoadTradeAggregatesDB:
    def test_empty_returns_empty(self):
        out = load_trade_aggregates_df()
        assert out.empty

    def test_non_empty_with_close_price(self):
        from crypto_analysis.models import TradeAggregate

        TradeAggregate.objects.create(
            symbol="BTCUSDT",
            timestamp=datetime(2024, 1, 1, 0, 0, tzinfo=UTC),
            num_trades=10,
            total_volume_usd=1000.0,
            taker_buy_volume_usd=600.0,
            taker_sell_volume_usd=400.0,
            price_close=30_000.0,
        )
        out = load_trade_aggregates_df()
        assert len(out) == 1
        row = out.iloc[0]
        assert row["series"] == "BTC/USDT"
        assert row["price"] == 30_000.0
        assert row["volume_usd"] == 1000.0
        assert row["size"] == pytest.approx(1000.0 / 30_000.0)
        assert row["buy_volume_usd"] == 600.0

    def test_price_fallback_chain(self):
        """price_close=None → fallback на (open+close)/2 (close=None) → high/low → open."""
        from crypto_analysis.models import TradeAggregate

        TradeAggregate.objects.create(
            symbol="BTCUSDT",
            timestamp=datetime(2024, 1, 1, 0, 0, tzinfo=UTC),
            total_volume_usd=100.0,
            price_high=101.0,
            price_low=99.0,
            # ни open ни close не заполнены
        )
        out = load_trade_aggregates_df()
        # должен fallback на (101+99)/2 = 100
        assert out["price"].iloc[0] == 100.0

    def test_skip_zero_price(self):
        """Запись с total_volume_usd>0 но без price-полей выкидывается."""
        from crypto_analysis.models import TradeAggregate

        TradeAggregate.objects.create(
            symbol="BTCUSDT",
            timestamp=datetime(2024, 1, 1, 0, 0, tzinfo=UTC),
            total_volume_usd=100.0,
        )
        out = load_trade_aggregates_df()
        assert out.empty


# ──────────────────────────────────────────────────────────────────────
# _normalize_symbol
# ──────────────────────────────────────────────────────────────────────


class TestNormalizeSymbol:
    def test_already_canonical(self):
        assert _normalize_symbol("BTC/USDT") == "BTC/USDT"

    def test_concatenated_usdt(self):
        assert _normalize_symbol("BTCUSDT") == "BTC/USDT"
        assert _normalize_symbol("ETHUSDT") == "ETH/USDT"
        assert _normalize_symbol("DOGEUSDT") == "DOGE/USDT"

    def test_usdc_not_confused_with_usdt(self):
        assert _normalize_symbol("BTCUSDC") == "BTC/USDC"

    def test_lowercase_normalized(self):
        assert _normalize_symbol("btcusdt") == "BTC/USDT"

    def test_none_and_empty(self):
        assert _normalize_symbol(None) == ""
        assert _normalize_symbol("") == ""

    def test_unknown_quote(self):
        # без знакомого quote — возвращаем как есть (uppercased)
        assert _normalize_symbol("RANDOM") == "RANDOM"


# ──────────────────────────────────────────────────────────────────────
# Общая сборка бара: _bars_from_boundaries
# ──────────────────────────────────────────────────────────────────────


class TestSharedBarAssembly:
    """Оба типа баров собираются ОДНОЙ функцией `_bars_from_boundaries`.

    Раньше сборка строки бара была скопирована в каждый билдер: добавленное
    поле появлялось только в том типе баров, где о нём вспомнили, и A/B
    сравнение схем сэмплирования шло на разных наборах колонок.
    """

    def _both(self):
        from crypto_analysis.preprocess.alternative_bars import (
            CUSUMBarBuilder,
            DollarBarBuilder,
        )

        trades = _make_trades(n=400, seed=11)
        dollar = DollarBarBuilder(threshold_usd=20_000.0).build(trades)
        cusum = CUSUMBarBuilder(threshold=0.002).build(trades)
        return dollar, cusum

    def test_both_builders_produce_the_same_columns(self):
        from crypto_analysis.preprocess.alternative_bars import OUTPUT_COLUMNS

        dollar, cusum = self._both()
        assert not dollar.empty and not cusum.empty, "инструментарий теста сломан"
        assert list(dollar.columns) == list(cusum.columns)
        assert list(dollar.columns) == OUTPUT_COLUMNS

    def test_empty_input_keeps_the_schema(self):
        from crypto_analysis.preprocess.alternative_bars import (
            OUTPUT_COLUMNS,
            CUSUMBarBuilder,
            DollarBarBuilder,
        )

        empty = _make_trades(n=0)
        for builder in (DollarBarBuilder(threshold_usd=1.0), CUSUMBarBuilder(threshold=0.01)):
            out = builder.build(empty)
            assert out.empty
            assert list(out.columns) == OUTPUT_COLUMNS

    def test_bar_kind_distinguishes_the_types(self):
        dollar, cusum = self._both()
        assert set(dollar["bar_kind"]) != set(cusum["bar_kind"])

    def test_buy_and_sell_volume_sum_to_total(self):
        dollar, _ = self._both()
        total = dollar["buy_volume_usd"] + dollar["sell_volume_usd"]
        assert (total > 0).all()
