"""
Feature Integration (forgotten data sources).

Проверяем:
    * каждая pull-функция корректно читает соответствующую модель
      (OrderbookSnapshot, LiquidationData, TakerBuySellData, SentimentData,
      NewsHeadline, CrossAssetData, OnchainData) и приводит symbol к единому
      виду "BTC/USDT";
    * ``add_integrated_features`` безопасно пропускает пустые источники
      (нет данных → DF не меняется, не падает);
    * ``add_integrated_features`` корректно мёржит все источники в unified
      DataFrame и добавляет ``chunk_id`` / ``time_since_last_bar_minutes``;
    * ``build_unified_dataframe`` по умолчанию вызывает интеграцию и её
      можно отключить через ENABLE_INTEGRATED_FEATURES=0.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from crypto_analysis.preprocess.data_aggregator_integration import (
    _perp_to_series,
    _series_to_base,
    add_integrated_features,
    get_cross_asset_df,
    get_liquidations_df,
    get_news_count_df,
    get_onchain_df,
    get_orderbook_df,
    get_sentiment_df,
    get_taker_buy_sell_df,
)

UTC = UTC


# ───────────────────────────────────────────────────────────────
# Symbol normalisation
# ───────────────────────────────────────────────────────────────


class TestSymbolNormalisation:
    def test_perp_btcusdt_to_btc_slash_usdt(self):
        assert _perp_to_series("BTCUSDT") == "BTC/USDT"

    def test_perp_ethusdc(self):
        assert _perp_to_series("ETHUSDC") == "ETH/USDC"

    def test_perp_unknown_quote_returns_none(self):
        assert _perp_to_series("BTCXYZ") is None

    def test_perp_non_string_returns_none(self):
        assert _perp_to_series(None) is None
        assert _perp_to_series(12345) is None

    def test_series_to_base(self):
        assert _series_to_base("BTC/USDT") == "BTC"
        assert _series_to_base("SOL/USDC") == "SOL"

    def test_series_to_base_invalid(self):
        assert _series_to_base("BTCUSDT") is None
        assert _series_to_base(None) is None


# ───────────────────────────────────────────────────────────────
# Pull functions: empty DB
# ───────────────────────────────────────────────────────────────


@pytest.mark.django_db
class TestPullFunctionsEmpty:
    """Если коллекторы молчат — pull-функция возвращает пустой DF, не падает."""

    def test_orderbook_empty(self):
        assert get_orderbook_df().empty

    def test_liquidations_empty(self):
        assert get_liquidations_df().empty

    def test_taker_empty(self):
        assert get_taker_buy_sell_df().empty

    def test_sentiment_empty(self):
        assert get_sentiment_df().empty

    def test_news_empty(self):
        assert get_news_count_df().empty

    def test_cross_asset_empty(self):
        assert get_cross_asset_df().empty

    def test_onchain_empty(self):
        assert get_onchain_df().empty


# ───────────────────────────────────────────────────────────────
# Pull functions: non-trivial data
# ───────────────────────────────────────────────────────────────


@pytest.mark.django_db
class TestOrderbookPull:
    def test_pulls_per_symbol_and_normalises(self):
        from crypto_analysis.models import OrderbookSnapshot

        base = datetime(2024, 1, 1, 0, 0, tzinfo=UTC)
        OrderbookSnapshot.objects.create(
            symbol="BTCUSDT",
            timestamp=base,
            mid_price=100.0,
            best_bid=99.9,
            best_ask=100.1,
            spread_bps=2.0,
            imbalance_top1=0.1,
            imbalance_top5=0.05,
            imbalance_top10=0.02,
            microprice_bias=0.01,
            total_bid_depth=1000,
            total_ask_depth=1000,
            depth_gradient=0.03,
            max_single_bid=100,
            max_single_ask=120,
        )
        OrderbookSnapshot.objects.create(
            symbol="ETHUSDT",
            timestamp=base + timedelta(seconds=30),
            mid_price=2000.0,
            best_bid=1999.0,
            best_ask=2001.0,
            spread_bps=5.0,
            imbalance_top1=-0.1,
            imbalance_top5=-0.05,
            imbalance_top10=-0.02,
            microprice_bias=-0.01,
            total_bid_depth=500,
            total_ask_depth=600,
            depth_gradient=-0.03,
            max_single_bid=50,
            max_single_ask=60,
        )

        df = get_orderbook_df()
        assert set(df["series"]) == {"BTC/USDT", "ETH/USDT"}
        assert "ob_spread_bps" in df.columns
        assert "ob_imbalance_top1" in df.columns
        # Обе строки свалены в один час (floor).
        assert df["date"].dt.minute.eq(0).all()

    def test_multiple_snapshots_take_last_of_hour(self):
        from crypto_analysis.models import OrderbookSnapshot

        base = datetime(2024, 1, 1, 0, 0, tzinfo=UTC)
        for i, sp in enumerate([1.0, 2.0, 3.0]):
            OrderbookSnapshot.objects.create(
                symbol="BTCUSDT",
                timestamp=base + timedelta(minutes=i * 10),
                mid_price=100.0,
                best_bid=99.9,
                best_ask=100.1,
                spread_bps=sp,
                imbalance_top1=0.0,
                imbalance_top5=0.0,
                imbalance_top10=0.0,
                microprice_bias=0.0,
                total_bid_depth=1000,
                total_ask_depth=1000,
                depth_gradient=0.0,
                max_single_bid=100,
                max_single_ask=100,
            )
        df = get_orderbook_df()
        assert len(df) == 1
        assert df.iloc[0]["ob_spread_bps"] == 3.0


@pytest.mark.django_db
class TestLiquidationsPull:
    def test_aggregates_both_exchanges_per_hour(self):
        from crypto_analysis.models import (
            BinanceLiquidationData,
            LiquidationData,
        )

        base = datetime(2024, 1, 1, 0, 0, tzinfo=UTC)

        # Bybit: 2 long-liqs (SELL side) + 1 short (Buy side)
        LiquidationData.objects.create(
            symbol="BTCUSDT",
            timestamp=base,
            side="Sell",
            size=1.0,
            price=100.0,
        )
        LiquidationData.objects.create(
            symbol="BTCUSDT",
            timestamp=base + timedelta(minutes=30),
            side="Sell",
            size=2.0,
            price=100.0,
        )
        LiquidationData.objects.create(
            symbol="BTCUSDT",
            timestamp=base + timedelta(minutes=45),
            side="Buy",
            size=0.5,
            price=100.0,
        )
        # Binance: 1 short-liq (BUY side)
        BinanceLiquidationData.objects.create(
            symbol="BTCUSDT",
            timestamp=base + timedelta(minutes=20),
            side="BUY",
            size=1.5,
            price=100.0,
        )

        df = get_liquidations_df()
        assert len(df) == 1
        row = df.iloc[0]
        assert row["series"] == "BTC/USDT"
        assert row["liq_count_1h"] == 4
        # long liq (Sell) = 1 + 2 = 3 coins * $100 = $300
        assert row["liq_long_volume_usd_1h"] == pytest.approx(300.0)
        # short liq (Buy) = 0.5 * 100 + 1.5 * 100 = $200
        assert row["liq_short_volume_usd_1h"] == pytest.approx(200.0)
        # total = 500, imbalance = (300-200)/500 = 0.2
        assert row["liq_volume_usd_1h"] == pytest.approx(500.0)
        assert row["liq_imbalance_1h"] == pytest.approx(0.2)


@pytest.mark.django_db
class TestTakerBuySellPull:
    def test_pulls_and_renames(self):
        from crypto_analysis.models import TakerBuySellData

        base = datetime(2024, 1, 1, 0, 0, tzinfo=UTC)
        TakerBuySellData.objects.create(
            symbol="BTCUSDT",
            timestamp=base,
            buy_sell_ratio=1.25,
            buy_volume=1000.0,
            sell_volume=800.0,
        )
        df = get_taker_buy_sell_df()
        assert len(df) == 1
        assert df.iloc[0]["series"] == "BTC/USDT"
        assert df.iloc[0]["taker_buy_sell_ratio"] == 1.25


@pytest.mark.django_db
class TestSentimentPull:
    def test_excludes_fear_greed_includes_others(self):
        from crypto_analysis.models import SentimentData

        base = datetime(2024, 1, 1, 0, 0, tzinfo=UTC)

        SentimentData.objects.create(
            symbol="GLOBAL",
            timestamp=base,
            source="fear_greed",
            sentiment_score=0.0,
            raw_value=50.0,
        )
        SentimentData.objects.create(
            symbol="BTC",
            timestamp=base,
            source="lunarcrush",
            sentiment_score=0.3,
            volume_score=100.0,
        )
        SentimentData.objects.create(
            symbol="ETH",
            timestamp=base,
            source="news",
            sentiment_score=-0.1,
            volume_score=50.0,
        )

        df = get_sentiment_df()
        assert set(df["series"]) == {"BTC/USDT", "ETH/USDT"}
        assert "sentiment_lunarcrush_score" in df.columns
        assert "sentiment_news_score" in df.columns
        # fear_greed не должен попасть в выхлоп (он идёт через другой путь)
        assert not any("fear_greed" in c for c in df.columns), (
            "fear_greed должен обрабатываться в build_unified_dataframe отдельно"
        )


@pytest.mark.django_db
class TestNewsCountPull:
    def test_counts_mentions_per_hour_per_symbol(self):
        from crypto_analysis.models import NewsHeadline

        base = datetime(2024, 1, 1, 0, 0, tzinfo=UTC)

        NewsHeadline.objects.create(
            source="cryptopanic",
            published_at=base,
            title="BTC rallies",
            url="http://example.com/1",
            symbols_mentioned="BTC,ETH",
        )
        NewsHeadline.objects.create(
            source="cryptopanic",
            published_at=base + timedelta(minutes=30),
            title="BTC ATH",
            url="http://example.com/2",
            symbols_mentioned="BTC",
        )
        NewsHeadline.objects.create(
            source="cryptopanic",
            published_at=base + timedelta(minutes=50),
            title="ETH fork",
            url="http://example.com/3",
            symbols_mentioned="ETH",
        )

        df = get_news_count_df(symbols=["BTC", "ETH", "SOL"])
        btc_row = df[df["series"] == "BTC/USDT"].iloc[0]
        eth_row = df[df["series"] == "ETH/USDT"].iloc[0]
        assert btc_row["news_count_1h"] == 2
        assert eth_row["news_count_1h"] == 2

    def test_filter_by_symbols_arg(self):
        from crypto_analysis.models import NewsHeadline

        base = datetime(2024, 1, 1, 0, 0, tzinfo=UTC)
        NewsHeadline.objects.create(
            source="rss",
            published_at=base,
            title="SOL news",
            url="http://example.com/sol",
            symbols_mentioned="SOL",
        )
        df = get_news_count_df(symbols=["BTC"])  # SOL отфильтрован
        assert df.empty


@pytest.mark.django_db
class TestCrossAssetPull:
    def test_pulls_global_macro_no_series(self):
        from crypto_analysis.models import CrossAssetData

        base = datetime(2024, 1, 1, 0, 0, tzinfo=UTC)
        CrossAssetData.objects.create(
            timestamp=base,
            btc_dominance=52.0,
            total_crypto_mcap=2.5e12,
            eth_btc_ratio=0.05,
            spx_price=4800,
            dxy_price=103.0,
            vix_price=15.0,
            gold_price=2000.0,
            us10y_yield=4.2,
        )
        df = get_cross_asset_df()
        assert len(df) == 1
        assert "series" not in df.columns
        assert "cross_btc_dominance" in df.columns
        assert df.iloc[0]["cross_vix_price"] == 15.0


@pytest.mark.django_db
class TestOnchainPull:
    def test_pivots_long_to_wide(self):
        from crypto_analysis.models import OnchainData

        base = datetime(2024, 1, 1, 0, 0, tzinfo=UTC)

        OnchainData.objects.create(
            symbol="GLOBAL",
            timestamp=base,
            source="defillama_stables",
            metric_name="stable_mcap_total",
            value=140e9,
        )
        OnchainData.objects.create(
            symbol="BTC",
            timestamp=base,
            source="blockchair_btc",
            metric_name="btc_hashrate_ths",
            value=500.0,
        )

        df = get_onchain_df()
        # wide table должен содержать и global и per-symbol строки.
        assert "onchain_stable_mcap_total" in df.columns
        assert "onchain_btc_hashrate_ths" in df.columns
        global_rows = df[df["series"].isna()]
        symbol_rows = df[df["series"].notna()]
        assert len(global_rows) == 1
        assert len(symbol_rows) == 1
        assert symbol_rows.iloc[0]["series"] == "BTC/USDT"


# ───────────────────────────────────────────────────────────────
# add_integrated_features — safety / integration
# ───────────────────────────────────────────────────────────────


def _unified_skeleton() -> pd.DataFrame:
    """Мини-копия того, что build_unified_dataframe производит до интеграции."""
    dates = pd.date_range("2024-01-01", periods=6, freq="h", tz=UTC)
    rows = []
    for sym in ("BTC/USDT", "ETH/USDT"):
        rows.extend(
            {
                "series": sym,
                "date": d,
                "close_price": 100.0,
                "volume": 1000.0,
            }
            for d in dates
        )
    return pd.DataFrame(rows)


@pytest.mark.django_db
class TestAddIntegratedFeaturesSafety:
    def test_empty_db_does_not_change_shape(self):
        base = _unified_skeleton()
        out = add_integrated_features(base)
        # Новые колонки: chunk_id / has_gap / time_since... / news_count_1h (fillna 0)
        assert len(out) == len(base)
        assert set(base["series"]) == set(out["series"])

    def test_adds_chunk_annotation(self):
        base = _unified_skeleton()
        out = add_integrated_features(base)
        for col in ("chunk_id", "has_gap", "time_since_last_bar_minutes"):
            assert col in out.columns

    def test_empty_input_returns_empty(self):
        out = add_integrated_features(pd.DataFrame())
        assert out.empty

    def test_missing_date_or_series_raises(self):
        with pytest.raises(KeyError):
            add_integrated_features(pd.DataFrame({"x": [1]}))
        with pytest.raises(KeyError):
            add_integrated_features(pd.DataFrame({"date": [pd.Timestamp("2024-01-01", tz=UTC)]}))

    def test_disable_all_flags_only_annotates(self):
        base = _unified_skeleton()
        out = add_integrated_features(
            base,
            include_orderbook=False,
            include_liquidations=False,
            include_taker=False,
            include_sentiment=False,
            include_news=False,
            include_cross_asset=False,
            include_onchain=False,
        )
        # Только chunk-аннотация, никаких новых merge-колонок.
        new_cols = set(out.columns) - set(base.columns)
        assert new_cols == {"chunk_id", "has_gap", "time_since_last_bar_minutes"}


@pytest.mark.django_db
class TestAddIntegratedFeaturesEndToEnd:
    def test_orderbook_is_joined_per_series(self):
        from crypto_analysis.models import OrderbookSnapshot

        base = _unified_skeleton()
        # Заполним OB только для BTC, за 2 часа до первого бара unified.
        ts = base["date"].iloc[0] - timedelta(minutes=30)
        OrderbookSnapshot.objects.create(
            symbol="BTCUSDT",
            timestamp=ts,
            mid_price=100.0,
            best_bid=99.9,
            best_ask=100.1,
            spread_bps=7.77,
            imbalance_top1=0.5,
            imbalance_top5=0.4,
            imbalance_top10=0.3,
            microprice_bias=0.05,
            total_bid_depth=1000,
            total_ask_depth=1000,
            depth_gradient=0.1,
            max_single_bid=200,
            max_single_ask=150,
        )
        out = add_integrated_features(base)
        btc = out[out["series"] == "BTC/USDT"]
        eth = out[out["series"] == "ETH/USDT"]

        # Первая запись BTC подтягивает OB (в пределах tolerance=2h).
        assert btc["ob_spread_bps"].iloc[0] == pytest.approx(7.77)
        # Для ETH orderbook'а нет → NaN по всей серии.
        assert eth["ob_spread_bps"].isna().all()

    def test_cross_asset_applied_to_all_series_globally(self):
        from crypto_analysis.models import CrossAssetData

        base = _unified_skeleton()
        ts = base["date"].iloc[0] - timedelta(minutes=30)
        CrossAssetData.objects.create(
            timestamp=ts,
            btc_dominance=55.0,
            vix_price=20.0,
        )
        out = add_integrated_features(base)
        # Обе валюты получают cross_btc_dominance.
        assert (out["cross_btc_dominance"] == 55.0).all()
        assert (out["cross_vix_price"] == 20.0).all()

    def test_liquidations_merged_backward(self):
        from crypto_analysis.models import LiquidationData

        base = _unified_skeleton()
        # Ликвидация BTC в середине 2-го часа: floor → 1-й час, попадает
        # в bucket T+1:00, затем merge_asof backward подтягивает её ко
        # всем барам >= T+1:00. Первый бар (T+0:00) остаётся NaN.
        target_ts = base["date"].iloc[1] + timedelta(minutes=30)
        LiquidationData.objects.create(
            symbol="BTCUSDT",
            timestamp=target_ts,
            side="Sell",
            size=10.0,
            price=100.0,
        )
        out = add_integrated_features(base)
        btc = out[out["series"] == "BTC/USDT"].sort_values("date").reset_index(drop=True)
        # Первый бар: ликвидация ещё впереди.
        assert pd.isna(btc.iloc[0].get("liq_volume_usd_1h", np.nan))
        # Со второго бара: USD volume = 10 * 100 = 1000.
        assert btc.iloc[1]["liq_volume_usd_1h"] == pytest.approx(1000.0)
        # merge_asof tolerance=2h: бар T+3h ещё "видит" ликвидацию,
        # а дальше — NaN (stale).
        assert btc.iloc[3]["liq_volume_usd_1h"] == pytest.approx(1000.0)
        assert pd.isna(btc.iloc[-1].get("liq_volume_usd_1h", np.nan))

    def test_news_count_fillna_zero(self):
        base = _unified_skeleton()
        # Нет ни одной новости — после merge должен быть 0, а не NaN.
        out = add_integrated_features(base)
        if "news_count_1h" in out.columns:
            assert (out["news_count_1h"] == 0.0).all()


# ───────────────────────────────────────────────────────────────
# build_unified_dataframe integration (feature flag)
# ───────────────────────────────────────────────────────────────


@pytest.mark.django_db
class TestBuildUnifiedIntegrationFlag:
    def _seed_market_and_ob(self):
        from crypto_analysis.models import (
            IndicatorData,
            MarketData,
            OrderbookSnapshot,
        )

        base = datetime(2024, 1, 1, 0, 0, tzinfo=UTC)
        for i in range(4):
            ts = base + timedelta(hours=i)
            MarketData.objects.create(
                cryptocurrency="BTC/USDT",
                date=ts,
                open_price=100.0,
                high_price=101.0,
                low_price=99.0,
                close_price=100.5,
                volume=1000.0,
            )
            # build_unified_dataframe не умеет работать с пустым df_indicators
            # (существующий баг вне scope Фазы 2.1) — даём минимальный seed.
            IndicatorData.objects.create(
                cryptocurrency="BTC/USDT",
                date=ts,
                indicator_name="rsi",
                value=50.0,
            )
        OrderbookSnapshot.objects.create(
            symbol="BTCUSDT",
            timestamp=base,
            mid_price=100.0,
            best_bid=99.9,
            best_ask=100.1,
            spread_bps=3.33,
            imbalance_top1=0.0,
            imbalance_top5=0.0,
            imbalance_top10=0.0,
            microprice_bias=0.0,
            total_bid_depth=1000,
            total_ask_depth=1000,
            depth_gradient=0.0,
            max_single_bid=100,
            max_single_ask=100,
        )

    def test_flag_on_produces_ob_columns(self, monkeypatch):
        from crypto_analysis.preprocess.data_aggregator import build_unified_dataframe

        monkeypatch.setenv("ENABLE_INTEGRATED_FEATURES", "1")
        self._seed_market_and_ob()
        df = build_unified_dataframe()
        assert "ob_spread_bps" in df.columns
        assert "chunk_id" in df.columns

    def test_flag_off_skips_integration(self, monkeypatch):
        from crypto_analysis.preprocess.data_aggregator import build_unified_dataframe

        monkeypatch.setenv("ENABLE_INTEGRATED_FEATURES", "0")
        self._seed_market_and_ob()
        df = build_unified_dataframe()
        assert "ob_spread_bps" not in df.columns
        assert "chunk_id" not in df.columns


# ───────────────────────────────────────────────────────────────
# Конфликт имён при merge глобального источника
# ───────────────────────────────────────────────────────────────


class TestGlobalMergeNameCollision:
    """Раньше глобальная ветка переименовывала колонки МОЛЧА.

    Конфликт имени источника с уже существующей фичей никак не всплывал:
    в матрице появлялась колонка `x_global`, а откуда она взялась и что
    произошло с исходной `x` — узнать было неоткуда.
    """

    def _frames(self):
        dates = pd.date_range("2024-01-01", periods=4, freq="h", tz=UTC)
        left = pd.DataFrame(
            {
                "series": ["BTC/USDT"] * 4,
                "date": dates,
                "close_price": [1.0, 2.0, 3.0, 4.0],
                "shared_metric": [10.0, 20.0, 30.0, 40.0],
            }
        )
        right = pd.DataFrame({"date": dates, "shared_metric": [0.1, 0.2, 0.3, 0.4]})
        return left, right

    def test_collision_is_logged_and_suffixed(self, caplog):
        from crypto_analysis.preprocess.data_aggregator_integration import _merge_global_asof

        left, right = self._frames()
        with caplog.at_level(logging.WARNING):
            out = _merge_global_asof(left, right, label="cross")

        assert "shared_metric" in out.columns
        assert "shared_metric_cross" in out.columns, "правая колонка не суффиксована"
        assert any("duplicate columns" in r.message for r in caplog.records), (
            "переименование прошло молча"
        )

    def test_original_values_survive(self):
        from crypto_analysis.preprocess.data_aggregator_integration import _merge_global_asof

        left, right = self._frames()
        out = _merge_global_asof(left, right, label="cross")
        assert list(out["shared_metric"]) == [10.0, 20.0, 30.0, 40.0]

    def test_no_collision_no_warning(self, caplog):
        from crypto_analysis.preprocess.data_aggregator_integration import _merge_global_asof

        left, right = self._frames()
        right = right.rename(columns={"shared_metric": "own_metric"})
        with caplog.at_level(logging.WARNING):
            out = _merge_global_asof(left, right, label="cross")

        assert "own_metric" in out.columns
        assert not any("duplicate columns" in r.message for r in caplog.records)

    def test_empty_source_is_noop(self):
        from crypto_analysis.preprocess.data_aggregator_integration import _merge_global_asof

        left, _ = self._frames()
        out = _merge_global_asof(left, pd.DataFrame(), label="cross")
        assert list(out.columns) == list(left.columns)

    def test_both_helpers_share_one_implementation(self):
        import inspect

        from crypto_analysis.preprocess import data_aggregator_integration as integ

        assert "_merge_asof_safe" in inspect.getsource(integ._merge_global_asof)
        assert "_merge_asof_safe" in inspect.getsource(integ._merge_per_series_asof)


@pytest.mark.django_db
class TestNewsCountExplode:
    def _headline(self, symbols: str, when=None):
        from crypto_analysis.models import NewsHeadline

        when = when or datetime(2024, 3, 1, 10, 30, tzinfo=UTC)
        return NewsHeadline.objects.create(
            source="test",
            published_at=when,
            title=f"news {symbols} {when.timestamp()}",
            url=f"http://x/{symbols}/{when.timestamp()}",
            summary="",
            symbols_mentioned=symbols,
        )

    def test_multi_symbol_headline_counts_for_each(self):
        from crypto_analysis.preprocess.data_aggregator_integration import get_news_count_df

        self._headline("BTC,ETH")
        df = get_news_count_df()
        bases = set(df["series"]) if "series" in df.columns else set()
        assert {"BTC/USDT", "ETH/USDT"} <= bases, (
            f"заголовок с двумя символами дал не по строке на символ: {df.to_dict('records')}"
        )

    def test_all_symbols_filtered_out_gives_empty_frame(self):
        from crypto_analysis.preprocess.data_aggregator_integration import get_news_count_df

        self._headline("BTC,ETH")
        df = get_news_count_df(symbols=["DOGE"])
        assert df.empty

    def test_no_headlines_gives_empty_frame(self):
        from crypto_analysis.preprocess.data_aggregator_integration import get_news_count_df

        assert get_news_count_df().empty
