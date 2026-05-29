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
from typing import Callable, Iterable, Optional, Sequence

logger = logging.getLogger("news_analyzer")

FINBERT_MODEL = "ProsusAI/finbert"

# Fallback-детекция символов, если NewsHeadline.symbols_mentioned пуст (старые строки).
# Согласован с news_collector.SYMBOL_KEYWORDS.
SYMBOL_KEYWORDS = {
    "BTC": ["bitcoin", "btc", "saylor", "microstrategy"],
    "ETH": ["ethereum", "eth", "vitalik"],
    "SOL": ["solana", "sol"],
    "BNB": ["binance", "bnb"],
    "XRP": ["xrp", "ripple"],
    "ADA": ["cardano"],
    "DOGE": ["dogecoin", "doge"],
    "AVAX": ["avalanche", "avax"],
    "LINK": ["chainlink"],
}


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
    keyword_map: Optional[dict] = None,
) -> set[str]:
    """Базовые символы (BTC/ETH/...) для заголовка.

    Приоритет — готовое поле symbols_mentioned (заполняется news_collector).
    Fallback — keyword-матч по title+summary.
    """
    if symbols_mentioned:
        syms = {s.strip().upper() for s in symbols_mentioned.split(",") if s.strip()}
        if syms:
            return syms

    kw = keyword_map if keyword_map is not None else SYMBOL_KEYWORDS
    text = f"{title} {summary}".lower()
    found = set()
    for sym, words in kw.items():
        if any(w in text for w in words):
            found.add(sym)
    return found


class CryptoNewsAnalyzer:
    """FinBERT news sentiment. Скорер инъектируется для тестов."""

    def __init__(
        self,
        scorer: Optional[Callable[[Sequence[str]], list]] = None,
        model_name: str = FINBERT_MODEL,
        device: Optional[int] = None,
        keyword_map: Optional[dict] = None,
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
            out.append({
                "sentiment": finbert_label_to_signed(label, score),
                "confidence": float(score),
            })
        return out

    def analyze_headlines(self, headlines: Sequence[str]) -> float:
        """Aggregate signed sentiment [-1, +1] по списку заголовков."""
        return aggregate_scores(self.score_texts(headlines))["sentiment"]

    def per_asset_sentiment(self, items: Iterable[dict]) -> dict[str, dict]:
        """items: [{"title","summary","symbols_mentioned"}] → {symbol: aggregate}."""
        items = list(items)
        texts = [f"{it.get('title', '')} {it.get('summary', '')}".strip() for it in items]
        scored = self.score_texts(texts)
        # score_texts фильтрует пустые — но texts здесь всегда непустые (title есть).
        per_symbol: dict[str, list] = defaultdict(list)
        for it, sc in zip(items, scored):
            syms = extract_symbols(
                it.get("title", ""), it.get("summary", ""),
                it.get("symbols_mentioned", ""), self._keyword_map,
            )
            for sym in syms:
                per_symbol[sym].append(sc)
        return {sym: aggregate_scores(lst) for sym, lst in per_symbol.items()}


def run_finbert_analysis(
    analyzer: Optional[CryptoNewsAnalyzer] = None,
    since=None,
    until=None,
    write: bool = True,
) -> dict:
    """Читает NewsHeadline в окне, скорит, агрегирует per (symbol, hour),
    пишет SentimentData(source="finbert"). Возвращает summary-словарь."""
    import pandas as pd
    from django.utils import timezone as dj_tz
    from crypto_analysis.models import NewsHeadline, SentimentData

    analyzer = analyzer or CryptoNewsAnalyzer()

    qs = NewsHeadline.objects.all()
    if since is not None:
        qs = qs.filter(published_at__gte=since)
    if until is not None:
        qs = qs.filter(published_at__lt=until)
    rows = list(qs.values("title", "summary", "symbols_mentioned", "published_at"))
    if not rows:
        logger.info("FinBERT: нет заголовков в окне")
        return {"headlines": 0, "written": 0, "symbols": 0}

    texts = [f"{r.get('title', '')} {r.get('summary', '')}".strip() for r in rows]
    scored = analyzer.score_texts(texts)

    # (symbol, hour) → list of scored
    buckets: dict[tuple, list] = defaultdict(list)
    for r, sc in zip(rows, scored):
        hour = pd.Timestamp(r["published_at"]).tz_convert("UTC").floor("h").to_pydatetime()
        syms = extract_symbols(
            r.get("title", ""), r.get("summary", ""),
            r.get("symbols_mentioned", ""), analyzer._keyword_map,
        )
        for sym in syms:
            buckets[(sym, hour)].append(sc)

    written = 0
    symbols = set()
    for (sym, hour), lst in buckets.items():
        agg = aggregate_scores(lst)
        symbols.add(sym)
        if write:
            SentimentData.objects.update_or_create(
                symbol=sym, timestamp=hour, source="finbert",
                defaults={
                    "sentiment_score": agg["sentiment"],
                    "volume_score": float(agg["volume"]),
                    "raw_value": agg["confidence"],
                },
            )
        written += 1

    logger.info(
        "FinBERT: %d заголовков → %d (symbol,hour) записей, %d символов",
        len(rows), written, len(symbols),
    )
    return {"headlines": len(rows), "written": written, "symbols": len(symbols)}
