"""
FinBERT News Sentiment Analyzer.

Скорер инъектируется (без transformers/torch): тестируем чистую логику и DB-флоу.

Покрываем:
* finbert_label_to_signed: positive→+, negative→-, neutral→0
* aggregate_scores: confidence-weighted, empty, clamp, volume
* extract_symbols: symbols_mentioned приоритет, keyword fallback, none
* CryptoNewsAnalyzer.score_texts / analyze_headlines / per_asset_sentiment с fake-скорером
* graceful: пустой вход
* run_finbert_analysis: читает NewsHeadline → пишет SentimentData(source="finbert"),
  бакетинг по (symbol, hour), dry-run, идемпотентность (update_or_create)
* интеграция: source="finbert" подхватывается get_sentiment_df как sentiment_finbert_*
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from crypto_analysis.fetching.news_analyzer import (
    CryptoNewsAnalyzer,
    aggregate_scores,
    extract_symbols,
    finbert_label_to_signed,
    run_finbert_analysis,
)

UTC = UTC


def _fake_scorer(label_map):
    """Возвращает scorer(texts)->[{label,score}], выбирая по ключевым словам в тексте."""

    def scorer(texts):
        out = []
        for t in texts:
            tl = t.lower()
            matched = None
            for kw, (label, score) in label_map.items():
                if kw in tl:
                    matched = {"label": label, "score": score}
                    break
            out.append(matched or {"label": "neutral", "score": 0.9})
        return out

    return scorer


class TestLabelToSigned:
    def test_positive(self):
        assert finbert_label_to_signed("positive", 0.9) == pytest.approx(0.9)

    def test_negative(self):
        assert finbert_label_to_signed("negative", 0.8) == pytest.approx(-0.8)

    def test_neutral(self):
        assert finbert_label_to_signed("neutral", 0.7) == 0.0

    def test_case_insensitive(self):
        assert finbert_label_to_signed("POSITIVE", 0.5) == pytest.approx(0.5)


class TestAggregate:
    def test_empty(self):
        r = aggregate_scores([])
        assert r == {"sentiment": 0.0, "confidence": 0.0, "volume": 0}

    def test_volume_count(self):
        r = aggregate_scores(
            [
                {"sentiment": 0.5, "confidence": 0.8},
                {"sentiment": -0.5, "confidence": 0.8},
            ]
        )
        assert r["volume"] == 2

    def test_confidence_weighted(self):
        # высокая уверенность в +0.9 перевешивает слабый -0.3
        r = aggregate_scores(
            [
                {"sentiment": 0.9, "confidence": 0.95},
                {"sentiment": -0.3, "confidence": 0.40},
            ]
        )
        assert r["sentiment"] > 0

    def test_neutral_pulls_toward_zero(self):
        r = aggregate_scores(
            [
                {"sentiment": 0.8, "confidence": 0.9},
                {"sentiment": 0.0, "confidence": 0.9},
            ]
        )
        assert 0 < r["sentiment"] < 0.8

    def test_clamp(self):
        r = aggregate_scores([{"sentiment": 5.0, "confidence": 1.0}])
        assert r["sentiment"] == 1.0

    def test_none_filtered(self):
        r = aggregate_scores([None, {"sentiment": 0.5, "confidence": 1.0}])
        assert r["volume"] == 1


class TestExtractSymbols:
    def test_symbols_mentioned_priority(self):
        assert extract_symbols("anything", "", "BTC,ETH") == {"BTC", "ETH"}

    def test_keyword_fallback(self):
        syms = extract_symbols("Bitcoin hits new high", "Solana rallies", "")
        assert "BTC" in syms
        assert "SOL" in syms

    def test_none_found(self):
        assert extract_symbols("generic market news", "", "") == set()

    def test_symbols_mentioned_normalized(self):
        assert extract_symbols("x", "", " btc , eth ") == {"BTC", "ETH"}


class TestAnalyzer:
    def test_score_texts(self):
        a = CryptoNewsAnalyzer(
            scorer=_fake_scorer(
                {
                    "moon": ("positive", 0.9),
                    "crash": ("negative", 0.85),
                }
            )
        )
        scored = a.score_texts(["BTC to the moon", "ETH crash incoming"])
        assert scored[0]["sentiment"] == pytest.approx(0.9)
        assert scored[1]["sentiment"] == pytest.approx(-0.85)

    def test_score_texts_empty(self):
        a = CryptoNewsAnalyzer(scorer=_fake_scorer({}))
        assert a.score_texts([]) == []

    def test_analyze_headlines_aggregate(self):
        a = CryptoNewsAnalyzer(
            scorer=_fake_scorer(
                {
                    "bull": ("positive", 0.9),
                }
            )
        )
        val = a.analyze_headlines(["bull run", "bull market"])
        assert val == pytest.approx(0.9)

    def test_per_asset_sentiment(self):
        a = CryptoNewsAnalyzer(
            scorer=_fake_scorer(
                {
                    "moon": ("positive", 0.9),
                    "dump": ("negative", 0.8),
                }
            )
        )
        items = [
            {"title": "Bitcoin to the moon", "summary": "", "symbols_mentioned": "BTC"},
            {"title": "Ethereum dump", "summary": "", "symbols_mentioned": "ETH"},
        ]
        res = a.per_asset_sentiment(items)
        assert res["BTC"]["sentiment"] > 0
        assert res["ETH"]["sentiment"] < 0

    def test_per_asset_multi_symbol_headline(self):
        a = CryptoNewsAnalyzer(scorer=_fake_scorer({"surge": ("positive", 0.9)}))
        items = [{"title": "BTC and ETH surge", "summary": "", "symbols_mentioned": "BTC,ETH"}]
        res = a.per_asset_sentiment(items)
        assert res["BTC"]["sentiment"] > 0
        assert res["ETH"]["sentiment"] > 0


@pytest.mark.django_db
class TestRunFinbertAnalysis:
    def _make_headline(self, title, syms, when, summary=""):
        from crypto_analysis.models import NewsHeadline

        return NewsHeadline.objects.create(
            source="test",
            published_at=when,
            title=title,
            url=f"http://x/{title}/{when.timestamp()}",
            summary=summary,
            symbols_mentioned=syms,
        )

    def test_writes_sentiment_data(self):
        from crypto_analysis.models import SentimentData

        when = datetime(2024, 3, 1, 10, 30, tzinfo=UTC)
        self._make_headline("Bitcoin moon rally", "BTC", when)
        a = CryptoNewsAnalyzer(scorer=_fake_scorer({"moon": ("positive", 0.92)}))

        result = run_finbert_analysis(analyzer=a)
        assert result["headlines"] == 1
        assert result["written"] == 1

        sd = SentimentData.objects.get(symbol="BTC", source="finbert")
        assert sd.sentiment_score == pytest.approx(0.92)
        assert sd.volume_score == 1.0
        # бакет округлён до часа
        assert sd.timestamp == datetime(2024, 3, 1, 10, 0, tzinfo=UTC)

    def test_dry_run_no_write(self):
        from crypto_analysis.models import SentimentData

        self._make_headline("ETH crash", "ETH", datetime(2024, 3, 1, 11, 0, tzinfo=UTC))
        a = CryptoNewsAnalyzer(scorer=_fake_scorer({"crash": ("negative", 0.8)}))

        result = run_finbert_analysis(analyzer=a, write=False)
        assert result["written"] == 1
        assert SentimentData.objects.filter(source="finbert").count() == 0

    def test_idempotent_update(self):
        from crypto_analysis.models import SentimentData

        when = datetime(2024, 3, 1, 12, 15, tzinfo=UTC)
        self._make_headline("Bitcoin pump", "BTC", when)
        a = CryptoNewsAnalyzer(scorer=_fake_scorer({"pump": ("positive", 0.7)}))

        run_finbert_analysis(analyzer=a)
        run_finbert_analysis(analyzer=a)
        assert SentimentData.objects.filter(symbol="BTC", source="finbert").count() == 1

    def test_hour_bucketing_separate(self):
        from crypto_analysis.models import SentimentData

        self._make_headline("BTC up", "BTC", datetime(2024, 3, 1, 10, 5, tzinfo=UTC))
        self._make_headline("BTC down", "BTC", datetime(2024, 3, 1, 11, 5, tzinfo=UTC))
        a = CryptoNewsAnalyzer(
            scorer=_fake_scorer(
                {
                    "up": ("positive", 0.8),
                    "down": ("negative", 0.8),
                }
            )
        )
        run_finbert_analysis(analyzer=a)
        assert SentimentData.objects.filter(symbol="BTC", source="finbert").count() == 2

    def test_empty_window(self):
        a = CryptoNewsAnalyzer(scorer=_fake_scorer({}))
        result = run_finbert_analysis(analyzer=a)
        assert result == {"headlines": 0, "written": 0, "symbols": 0}


@pytest.mark.django_db
class TestSentimentPipelineIntegration:
    def test_finbert_source_becomes_feature_column(self):
        from crypto_analysis.models import SentimentData
        from crypto_analysis.preprocess.data_aggregator_integration import get_sentiment_df

        SentimentData.objects.create(
            symbol="BTC",
            timestamp=datetime(2024, 3, 1, 10, 0, tzinfo=UTC),
            source="finbert",
            sentiment_score=0.5,
            volume_score=3.0,
            raw_value=0.9,
        )
        df = get_sentiment_df()
        assert "sentiment_finbert_score" in df.columns
        assert "sentiment_finbert_volume" in df.columns


@pytest.mark.django_db
class TestBulkUpsertUpdatesExistingRows:
    """`update_or_create` в цикле заменён одним `bulk_create(update_conflicts=True)`.

    На годовой истории это 21 символ × 8760 часов round-trip'ов к БД: прогон
    упирался не в модель, а в ORM. Здесь проверяется, что смена способа записи
    не потеряла главное свойство — повторный запуск ОБНОВЛЯЕТ строку.
    """

    def _make_headline(self, title, syms, when, summary=""):
        from crypto_analysis.models import NewsHeadline

        return NewsHeadline.objects.create(
            source="test",
            published_at=when,
            title=title,
            url=f"http://x/{title}/{when.timestamp()}",
            summary=summary,
            symbols_mentioned=syms,
        )

    def test_new_headline_in_same_hour_updates_score(self):
        from crypto_analysis.models import SentimentData

        hour = datetime(2024, 3, 1, 9, 0, tzinfo=UTC)
        self._make_headline("Bitcoin moon", "BTC", hour + timedelta(minutes=5))
        analyzer = CryptoNewsAnalyzer(
            scorer=_fake_scorer({"moon": ("positive", 0.9), "crash": ("negative", 0.9)})
        )
        run_finbert_analysis(analyzer=analyzer)

        first = SentimentData.objects.get(symbol="BTC", source="finbert", timestamp=hour)
        assert first.sentiment_score > 0

        # Второй заголовок в ТОТ ЖЕ час — бакет пересчитывается
        self._make_headline("Bitcoin crash", "BTC", hour + timedelta(minutes=45))
        run_finbert_analysis(analyzer=analyzer)

        rows = SentimentData.objects.filter(symbol="BTC", source="finbert", timestamp=hour)
        assert rows.count() == 1, "upsert создал дубликат вместо обновления"

        updated = rows.get()
        assert updated.volume_score == pytest.approx(2.0), (
            "объём бакета не обновился — запись не перезаписана"
        )
        assert updated.sentiment_score != pytest.approx(first.sentiment_score)


class TestSymbolKeywordsAreShared:
    def test_boundaries_prevent_false_positives(self):
        # «Ethereum» — полное имя монеты, оно обязано давать ETH…
        assert "ETH" in extract_symbols("Ethereum rally", "", "")
        # …а «method»/«whether» содержат подстроку 'eth' и НЕ должны.
        assert extract_symbols("method whether", "", "") == set()
        assert extract_symbols("TON rally", "", "") == {"TON"}

    def test_keyword_map_size(self):
        from crypto_analysis.fetching.symbol_keywords import SYMBOL_KEYWORDS

        assert len(SYMBOL_KEYWORDS) == 21

    def test_analyzer_uses_shared_map(self):
        from crypto_analysis.fetching import news_analyzer
        from crypto_analysis.fetching.symbol_keywords import SYMBOL_KEYWORDS

        assert news_analyzer.CryptoNewsAnalyzer()._keyword_map is SYMBOL_KEYWORDS
