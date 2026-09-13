"""FinBERT-based news sentiment analysis (Фаза 3.3).

Читает накопленные сырые заголовки из `NewsHeadline`, прогоняет их через FinBERT
(`ProsusAI/finbert`), агрегирует per-asset sentiment по часовым бакетам и пишет в
`SentimentData(source="finbert")`. Дальше эти значения автоматически становятся
колонками `sentiment_finbert_score` / `sentiment_finbert_volume` в
`build_unified_dataframe` (`get_sentiment_df` пивотит по source) и проходят через
`FeatureEngineer.create_sentiment_features` (Фаза 2.1d): z-score, velocity, extreme,
вклад в aggregate (вес 0.35, как у news).

`transformers` импортируется ЛЕНИВО (опциональная тяжёлая зависимость). Для юнит-тестов
скорер инъектируется через конструктор (`scorer=...`), модель грузить не нужно.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence

from crypto_analysis.fetching.symbol_keywords import SYMBOL_KEYWORDS, detect_symbol_set

logger = logging.getLogger("news_analyzer")

FINBERT_MODEL = "ProsusAI/finbert"

# Размер пачки для записи агрегатов в SentimentData.
SENTIMENT_WRITE_BATCH = 1000


def _item_text(item: dict) -> str:
    """Текст для скоринга: заголовок + краткое содержание."""
    return f"{item.get('title', '')} {item.get('summary', '')}".strip()


def finbert_label_to_signed(label: str, score: float) -> float:
    """FinBERT label (positive/negative/neutral) + prob → signed sentiment [-1, +1]."""
    lbl = (label or "").strip().lower()
    score = float(score)
    if lbl.startswith("pos"):
        return score
    if lbl.startswith("neg"):
        return -score
    return 0.0


def aggregate_scores(scored: Sequence[dict]) -> dict:
    """Confidence-weighted aggregate.

    scored: list of {"sentiment": signed[-1,1], "confidence": prob[0,1]}.
    Returns {"sentiment", "confidence", "volume"}.
    """
    items = [s for s in scored if s is not None]
    if not items:
        return {"sentiment": 0.0, "confidence": 0.0, "volume": 0}

    num = 0.0
    den = 0.0
    conf_sum = 0.0
    for s in items:
        conf = max(0.0, float(s.get("confidence", 0.0)))
        num += float(s.get("sentiment", 0.0)) * conf
        den += conf
        conf_sum += conf
    sentiment = (num / den) if den > 0 else 0.0
    confidence = conf_sum / len(items)
    return {
        "sentiment": float(max(-1.0, min(1.0, sentiment))),
        "confidence": float(confidence),
        "volume": len(items),
    }


def extract_symbols(
    title: str = "",
    summary: str = "",
    symbols_mentioned: str = "",
    keyword_map: dict | None = None,
) -> set[str]:
    """Базовые символы (BTC/ETH/...) для заголовка.

    Приоритет — готовое поле symbols_mentioned (заполняется news_collector).
    Fallback — тот же keyword-матч, что и в коллекторе (symbol_keywords):
    по границам слов, с отдельным правилом для тикеров-омонимов.
    """
    if symbols_mentioned:
        syms = {s.strip().upper() for s in symbols_mentioned.split(",") if s.strip()}
        if syms:
            return syms

    return detect_symbol_set(f"{title} {summary}", keyword_map)


class CryptoNewsAnalyzer:
    """FinBERT news sentiment. Скорер инъектируется для тестов."""

    def __init__(
        self,
        scorer: Callable[[Sequence[str]], list] | None = None,
        model_name: str = FINBERT_MODEL,
        device: int | None = None,
        keyword_map: dict | None = None,
        batch_size: int = 16,
    ):
        self._scorer = scorer
        self._model_name = model_name
        self._device = device
        self._pipeline = None
        self._keyword_map = keyword_map if keyword_map is not None else SYMBOL_KEYWORDS
        self._batch_size = batch_size

    def _ensure_model(self) -> None:
        if self._scorer is not None or self._pipeline is not None:
            return
        try:
            from transformers import pipeline  # ленивый импорт тяжёлой зависимости
        except ImportError as exc:  # pragma: no cover - окружение без transformers
            raise RuntimeError(
                "transformers не установлен — нужен для FinBERT. "
                "pip install transformers (см. requirements.txt, Фаза 3.3)."
            ) from exc

        device = self._device
        if device is None:
            try:
                import torch

                device = 0 if torch.cuda.is_available() else -1
            except Exception:  # pragma: no cover
                device = -1
        self._pipeline = pipeline(
            "sentiment-analysis",
            model=self._model_name,
            device=device,
            truncation=True,
            max_length=256,
        )

    def score_texts(self, texts: Sequence[str]) -> list[dict]:
        """→ list of {"sentiment": signed[-1,1], "confidence": prob[0,1]}."""
        texts = [t for t in (texts or []) if t]
        if not texts:
            return []
        if self._scorer is not None:
            raw = self._scorer(list(texts))
        else:
            self._ensure_model()
            raw = self._pipeline(list(texts), batch_size=self._batch_size)
        out = []
        for r in raw:
            label = r.get("label", "neutral")
            score = r.get("score", 0.0)
            out.append(
                {
                    "sentiment": finbert_label_to_signed(label, score),
                    "confidence": float(score),
                }
            )
        return out

    def analyze_headlines(self, headlines: Sequence[str]) -> float:
        """Aggregate signed sentiment [-1, +1] по списку заголовков."""
        return aggregate_scores(self.score_texts(headlines))["sentiment"]

    def per_asset_sentiment(self, items: Iterable[dict]) -> dict[str, dict]:
        """items: [{"title","summary","symbols_mentioned"}] → {symbol: aggregate}."""
        # score_texts выбрасывает пустые тексты, поэтому пустые записи убираем
        # заранее: иначе scored оказался бы короче items и оценки молча
        # сдвинулись бы на чужие заголовки.
        items = [it for it in items if _item_text(it)]
        scored = self.score_texts([_item_text(it) for it in items])
        per_symbol: dict[str, list] = defaultdict(list)
        for it, sc in zip(items, scored, strict=True):
            syms = extract_symbols(
                it.get("title", ""),
                it.get("summary", ""),
                it.get("symbols_mentioned", ""),
                self._keyword_map,
            )
            for sym in syms:
                per_symbol[sym].append(sc)
        return {sym: aggregate_scores(lst) for sym, lst in per_symbol.items()}


def run_finbert_analysis(
    analyzer: CryptoNewsAnalyzer | None = None,
    since=None,
    until=None,
    write: bool = True,
) -> dict:
    """Читает NewsHeadline в окне, скорит, агрегирует per (symbol, hour),
    пишет SentimentData(source="finbert"). Возвращает summary-словарь.

    В summary ``written`` — число бакетов (symbol, hour); при ``write=False``
    это оценка «сколько было бы записано», сама запись не выполняется.
    """
    import pandas as pd

    from crypto_analysis.models import NewsHeadline, SentimentData

    analyzer = analyzer or CryptoNewsAnalyzer()

    qs = NewsHeadline.objects.all()
    if since is not None:
        qs = qs.filter(published_at__gte=since)
    if until is not None:
        qs = qs.filter(published_at__lt=until)
    rows = [
        r
        for r in qs.values("title", "summary", "symbols_mentioned", "published_at")
        if _item_text(r)
    ]
    if not rows:
        logger.info("FinBERT: нет заголовков в окне")
        return {"headlines": 0, "written": 0, "symbols": 0}

    scored = analyzer.score_texts([_item_text(r) for r in rows])

    # (symbol, hour) → list of scored
    buckets: dict[tuple, list] = defaultdict(list)
    for r, sc in zip(rows, scored, strict=True):
        hour = pd.Timestamp(r["published_at"]).tz_convert("UTC").floor("h").to_pydatetime()
        syms = extract_symbols(
            r.get("title", ""),
            r.get("summary", ""),
            r.get("symbols_mentioned", ""),
            analyzer._keyword_map,
        )
        for sym in syms:
            buckets[(sym, hour)].append(sc)

    objs = []
    symbols = set()
    for (sym, hour), lst in buckets.items():
        agg = aggregate_scores(lst)
        symbols.add(sym)
        objs.append(
            SentimentData(
                symbol=sym,
                timestamp=hour,
                source="finbert",
                sentiment_score=agg["sentiment"],
                volume_score=float(agg["volume"]),
                raw_value=agg["confidence"],
            )
        )

    written = len(objs)
    if write and objs:
        # Одним upsert'ом вместо update_or_create на каждый бакет: на годовой
        # истории это 21 символ × 8760 часов round-trip'ов к БД, из-за которых
        # прогон упирался не в модель, а в ORM.
        SentimentData.objects.bulk_create(
            objs,
            batch_size=SENTIMENT_WRITE_BATCH,
            update_conflicts=True,
            update_fields=["sentiment_score", "volume_score", "raw_value"],
            unique_fields=["symbol", "timestamp", "source"],
        )

    logger.info(
        "FinBERT: %d заголовков → %d (symbol,hour) записей, %d символов",
        len(rows),
        written,
        len(symbols),
    )
    return {"headlines": len(rows), "written": written, "symbols": len(symbols)}
