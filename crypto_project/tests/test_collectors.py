"""
Конкретные коллекторы: что именно попадает в БД.

Каждый пункт — зафиксированный дефект сбора данных, которые НЕЛЬЗЯ
перезапросить задним числом:

* `TradesCollector.flush(final=True)` сохраняет и текущую (незакрытую)
  минуту — раньше при каждом штатном рестарте терялась последняя минута
  tick-level данных;
* Fear & Greed пишется с РОДНЫМ временем публикации (12:00 UTC суток),
  а не с now: одно и то же дневное значение ложилось новой строкой каждые
  полчаса и раздувало таблицу дублями;
* CoinGecko trending пишет БАЗОВЫЙ тикер: раньше писался 'BTCUSDT', а на
  чтении к нему добавлялся '/USDT' → 'BTCUSDT/USDT'; такой серии в unified
  нет, и весь источник молча превращался в NaN-колонки;
* детекция символов идёт по границам слов: 'Ethereum method whether' больше
  не даёт ETH, а 'come near the link' — NEAR и LINK;
* `_parse_published` глушит только ошибки РАЗБОРА даты, а не ошибки кода.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta

import pytest

from crypto_analysis.fetching import news_collector, sentiment_collector, symbol_keywords
from crypto_analysis.fetching.trades_collector import TradesCollector

SYMBOL = "BTCUSDT"


def _trade(ts: datetime, price: float = 50_000.0, size: float = 0.01, side: str = "Buy") -> dict:
    return {
        "topic": f"publicTrade.{SYMBOL}",
        "data": [
            {
                "s": SYMBOL,
                "T": int(ts.timestamp() * 1000),
                "p": str(price),
                "v": str(size),
                "S": side,
            }
        ],
    }


# ════════════════════════════════════════════════════════════════
# TradesCollector
# ════════════════════════════════════════════════════════════════


@pytest.mark.django_db
class TestTradesCollectorFlush:
    def _collector(self) -> TradesCollector:
        return TradesCollector([SYMBOL])

    def test_trade_lands_in_current_minute(self):
        c = self._collector()
        now = datetime.now(UTC)
        c.handle_message(_trade(now))

        keys = list(c._minute_aggs)
        assert len(keys) == 1
        assert keys[0][0] == SYMBOL
        assert keys[0][1] == now.replace(second=0, microsecond=0)

    def test_plain_flush_keeps_current_minute(self):
        from crypto_analysis.models import TradeAggregate

        c = self._collector()
        c.handle_message(_trade(datetime.now(UTC)))

        c.flush()
        assert TradeAggregate.objects.count() == 0, (
            "текущая минута ещё пополняется — сохранять её рано"
        )
        assert len(c._minute_aggs) == 1

    def test_final_flush_saves_current_minute(self):
        from crypto_analysis.models import TradeAggregate

        c = self._collector()
        c.handle_message(_trade(datetime.now(UTC)))

        c.flush(final=True)
        assert TradeAggregate.objects.count() == 1, (
            "final=True обязан дописать незакрытую минуту: при каждом рестарте "
            "иначе теряется минута real-time данных, которых не добрать"
        )
        assert c._minute_aggs == {}

    def test_closed_minute_is_saved_by_plain_flush(self):
        from crypto_analysis.models import TradeAggregate

        c = self._collector()
        old = datetime.now(UTC) - timedelta(minutes=5)
        c.handle_message(_trade(old))

        c.flush()
        assert TradeAggregate.objects.count() == 1

    def test_degenerate_trade_is_skipped(self):
        c = self._collector()
        bad = _trade(datetime.now(UTC))
        bad["data"][0]["p"] = "0"
        c.handle_message(bad)
        assert c._minute_aggs == {}

    def test_unknown_symbol_is_skipped(self):
        c = self._collector()
        msg = _trade(datetime.now(UTC))
        msg["data"][0]["s"] = "DOGEUSDT"
        c.handle_message(msg)
        assert c._minute_aggs == {}

    def test_live_thresholds_are_named_apart_from_offline(self):
        """Live и offline пороги dollar-баров осознанно разные."""
        from crypto_analysis.fetching import trades_collector as tc

        assert hasattr(tc, "LIVE_DOLLAR_BAR_THRESHOLDS_USD")
        assert not hasattr(tc, "DOLLAR_BAR_THRESHOLDS"), (
            "старое неквалифицированное имя путало live-пороги с offline"
        )


# ════════════════════════════════════════════════════════════════
# sentiment_collector
# ════════════════════════════════════════════════════════════════


@pytest.mark.django_db
class TestSentimentCollector:
    @pytest.fixture
    def fng_at_noon(self, monkeypatch):
        """Fear & Greed за конкретные сутки, публикация 12:00 UTC."""
        day = datetime(2026, 3, 5, 12, 0, tzinfo=UTC)

        def fake(limit=1):
            return [
                {
                    "symbol": "GLOBAL",
                    "source": "fear_greed",
                    "sentiment_score": 0.2,
                    "raw_value": 60.0,
                    "volume_score": None,
                    "_timestamp": day,
                }
            ]

        monkeypatch.setattr(sentiment_collector, "_fetch_fear_greed_sentiment", fake)
        monkeypatch.setattr(sentiment_collector, "_fetch_coingecko_trending", list)
        monkeypatch.setattr(sentiment_collector.time, "sleep", lambda s: None)
        return day

    def test_fng_uses_publication_timestamp(self, fng_at_noon):
        from crypto_analysis.models import SentimentData

        sentiment_collector.collect_sentiment_snapshot()

        row = SentimentData.objects.get(source="fear_greed")
        assert row.timestamp == fng_at_noon
        assert row.timestamp.hour == 12

    def test_two_snapshots_do_not_duplicate_fng(self, fng_at_noon):
        from crypto_analysis.models import SentimentData

        sentiment_collector.collect_sentiment_snapshot()
        sentiment_collector.collect_sentiment_snapshot()

        assert SentimentData.objects.filter(source="fear_greed").count() == 1, (
            "одно дневное значение записалось дважды — вернулся timestamp=now"
        )

    def test_trending_writes_base_ticker(self, monkeypatch):
        from crypto_analysis.models import SentimentData

        monkeypatch.setattr(sentiment_collector, "_fetch_fear_greed_sentiment", lambda limit=1: [])
        monkeypatch.setattr(sentiment_collector.time, "sleep", lambda s: None)
        monkeypatch.setattr(
            sentiment_collector,
            "_fetch_coingecko_trending",
            lambda: [
                {
                    "symbol": "BTC",
                    "source": "cg_trending",
                    "sentiment_score": 0.0,
                    "raw_value": 0.0,
                    "volume_score": 1.0,
                }
            ],
        )

        sentiment_collector.collect_sentiment_snapshot()
        row = SentimentData.objects.get(source="cg_trending")
        assert row.symbol == "BTC"
        assert not row.symbol.endswith("USDT"), (
            "'BTCUSDT' на чтении превращался в 'BTCUSDT/USDT' — такой серии "
            "в unified нет, весь источник становился NaN"
        )

    def test_trending_symbol_is_picked_up_by_reader(self, monkeypatch):
        """Записанный тикер обязан находиться читателем как 'BTC/USDT'."""
        from crypto_analysis.models import SentimentData
        from crypto_analysis.preprocess.data_aggregator_integration import get_sentiment_df

        SentimentData.objects.create(
            timestamp=datetime.now(UTC).replace(second=0, microsecond=0),
            symbol="BTC",
            source="cg_trending",
            sentiment_score=0.0,
            raw_value=0.0,
            volume_score=1.0,
        )
        df = get_sentiment_df()
        assert not df.empty
        assert "BTC/USDT" in set(df["series"])

    def test_no_data_returns_zero(self, monkeypatch):
        monkeypatch.setattr(sentiment_collector, "_fetch_fear_greed_sentiment", lambda limit=1: [])
        monkeypatch.setattr(sentiment_collector, "_fetch_coingecko_trending", list)
        monkeypatch.setattr(sentiment_collector.time, "sleep", lambda s: None)
        assert sentiment_collector.collect_sentiment_snapshot() == 0

    def test_no_lunarcrush_in_docstring(self):
        """Докстринг перечисляет только реально работающие источники."""
        assert "LunarCrush" not in (sentiment_collector.__doc__ or "")


# ════════════════════════════════════════════════════════════════
# symbol_keywords / news_collector
# ════════════════════════════════════════════════════════════════


class TestSymbolDetection:
    def test_word_boundaries_prevent_false_positives(self):
        found = symbol_keywords.detect_symbol_set("Ethereum method whether")
        assert "ETH" in found, "сама 'Ethereum' обязана давать ETH"
        assert symbol_keywords.detect_symbol_set("method whether") == set(), (
            "подстрочный матч вернулся: 'method'/'whether' содержат 'eth'"
        )

    def test_uppercase_only_ticker(self):
        assert symbol_keywords.detect_symbol_set("TON rally") == {"TON"}

    def test_lowercase_homonym_is_not_a_ticker(self):
        assert symbol_keywords.detect_symbol_set("come near the link") == set()

    def test_detect_symbols_is_sorted_csv(self):
        assert symbol_keywords.detect_symbols("Bitcoin and NEAR") == "BTC,NEAR"

    def test_empty_text(self):
        assert symbol_keywords.detect_symbols("") == ""
        assert symbol_keywords.detect_symbol_set(None) == set()

    def test_keyword_map_size(self):
        assert len(symbol_keywords.SYMBOL_KEYWORDS) == 21

    def test_news_collector_uses_shared_map(self):
        """Локальная копия словаря в news_collector не должна вернуться."""
        assert not hasattr(news_collector, "SYMBOL_KEYWORDS")


class TestParsePublished:
    def test_garbage_date_returns_none_and_logs_debug(self, caplog):
        entry = {"published": "вчера вечером", "link": "http://x/1"}
        with caplog.at_level(logging.DEBUG, logger=news_collector.logger.name):
            assert news_collector._parse_published(entry) is None
        assert any("дату публикации" in r.message for r in caplog.records)

    def test_valid_rfc822_is_parsed(self):
        entry = {"published": "Tue, 05 Mar 2026 10:00:00 +0000"}
        got = news_collector._parse_published(entry)
        assert got is not None
        assert got.tzinfo is not None
        assert got.year == 2026

    def test_struct_time_is_parsed(self):
        import time as _time

        entry = {"published_parsed": _time.struct_time((2026, 3, 5, 10, 0, 0, 0, 64, 0))}
        got = news_collector._parse_published(entry)
        assert got is not None
        assert got.year == 2026

    def test_code_errors_are_not_swallowed(self):
        """Сужение except: ошибки КОДА обязаны долетать наружу.

        Раньше здесь стоял голый ``except Exception``, и опечатка в разборе
        выглядела как «у всех новостей нет даты».
        """

        class _Exploding(dict):
            def get(self, key, default=None):
                raise KeyError("внутренняя ошибка кода")

        with pytest.raises(KeyError):
            news_collector._parse_published(_Exploding())
