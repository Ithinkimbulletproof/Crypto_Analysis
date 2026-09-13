"""
Детекция упомянутых монет в тексте новости — единственный источник истины.

Раньше таблица ключевых слов существовала в двух экземплярах: полная в
news_collector (21 монета, матч по границам слов + отдельный список тикеров,
которые считаются только в ВЕРХНЕМ регистре) и усечённая копия в news_analyzer
(9 монет, матч простой подстрокой). Комментарий у копии утверждал, что она
«согласована» с оригиналом. Из-за этого fallback-детекция в анализаторе:

* молча не находила 12 монет из 21 (TON, SUI, APT, INJ, TIA, JUP и др.);
* ложно срабатывала подстрокой: 'eth' в 'method'/'whether', 'sol' в 'solution'.

Обе проблемы тихие: ошибки нет, просто пустые или мусорные фичи.
"""

from __future__ import annotations

import re

# Ключевые слова матчатся без учёта регистра (полные названия + однозначные тикеры).
SYMBOL_KEYWORDS: dict[str, list[str]] = {
    "BTC": ["bitcoin", "btc", "saylor", "microstrategy"],
    "ETH": ["ethereum", "eth", "vitalik"],
    "SOL": ["solana", "sol"],
    "BNB": ["binance", "bnb"],
    "XRP": ["xrp", "ripple"],
    "ADA": ["cardano"],
    "DOGE": ["dogecoin", "doge"],
    "DOT": ["polkadot"],
    "AVAX": ["avalanche", "avax"],
    "LINK": ["chainlink"],
    "NEAR": ["near protocol"],
    "SUI": ["sui"],
    "APT": ["aptos"],
    "TON": ["toncoin"],
    "INJ": ["injective", "inj"],
    "SEI": ["sei"],
    "TIA": ["celestia", "tia"],
    "JUP": ["jupiter", "jup"],
    "ATOM": ["cosmos"],
    "UNI": ["uniswap"],
    "RUNE": ["thorchain", "rune"],
}

# Тикеры-омонимы обычных английских слов: засчитываем только ВЕРХНИЙ регистр
# в исходном тексте. 'near' (обычное слово) vs 'NEAR' (тикер), 'link' vs 'LINK'.
UPPERCASE_ONLY_TICKERS: set[str] = {
    "ADA",
    "DOT",
    "LINK",
    "NEAR",
    "APT",
    "TON",
    "ATOM",
    "UNI",
}


def detect_symbol_set(text: str, keyword_map: dict | None = None) -> set[str]:
    """
    Найденные базовые символы (BTC/ETH/…) в тексте.

    Полные названия монет ищутся по границам слов без учёта регистра.
    Короткие тикеры-омонимы (см. UPPERCASE_ONLY_TICKERS) засчитываются только
    при совпадении в ВЕРХНЕМ регистре в исходном тексте.
    """
    if not text:
        return set()

    keyword_map = keyword_map if keyword_map is not None else SYMBOL_KEYWORDS
    text_lower = text.lower()
    found: set[str] = set()

    for symbol, keywords in keyword_map.items():
        matched = any(re.search(r"\b" + re.escape(kw) + r"\b", text_lower) for kw in keywords)
        if not matched and symbol in UPPERCASE_ONLY_TICKERS:
            matched = bool(re.search(r"\b" + re.escape(symbol) + r"\b", text))
        if matched:
            found.add(symbol)

    return found


def detect_symbols(text: str, keyword_map: dict | None = None) -> str:
    """Те же символы, но строкой 'ADA,BTC,ETH' — формат NewsHeadline.symbols_mentioned."""
    return ",".join(sorted(detect_symbol_set(text, keyword_map)))
