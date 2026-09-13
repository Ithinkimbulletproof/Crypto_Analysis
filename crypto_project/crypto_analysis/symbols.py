"""Единая нормализация тикеров — один модуль на весь проект.

Одна и та же пара живёт в коде в пяти написаниях, и каждое из них где-то
обязательно: ``BTC/USDT`` в БД и в ``series`` объединённого кадра,
``BTC_USDT`` в именах файлов моделей и отчётов, ``BTCUSDT`` в запросах к
Bybit/Binance, ``1000PEPEUSDT`` в торговых эндпоинтах Bybit для дешёвых
мем-коинов, ``BTC-USDT-SWAP`` в ответах OKX. До этого модуля каждое
преобразование писалось по месту (девять инлайн-копий в ``fetching/``,
``preprocess/``, ``ml_models/``, ``trading/`` и ``management/commands/``),
и копии расходились в мелочах: одна приводила регистр, другая нет; одна
понимала ``USDC``, другая только ``USDT``; одна возвращала ``None`` на
неразборчивом символе, другая — сам символ.

Здесь собрано поведение-объединение. Все функции чистые, не читают
настройки Django и не ходят в сеть.

РАСХОЖДЕНИЯ, которые сведены осознанно (важно при переводе потребителей):

* Регистр. ``to_exchange_symbol`` / ``to_bybit_trade_symbol`` / ``to_series``
  приводят символ к верхнему регистру. Часть прежних копий этого не делала
  (``bybit_executor._to_bybit_symbol``, ``collect_*``-команды), но на вход им
  всегда приходили пары из настроек, уже записанные заглавными, — поэтому
  результат тот же, а на «грязном» входе новый вариант строго лучше.
* Набор котируемых валют. ``QUOTE_CURRENCIES`` — объединение всех списков,
  что встречались: ``USDT``/``USDC``/``BUSD``/``USD``. Разбор идёт по порядку
  кортежа, поэтому четырёхбуквенные квоты проверяются раньше ``USD`` и
  ``BTCBUSD`` разбирается как ``BTC/BUSD``, а не ``BTCB/USD``.
  Прежний ``_perp_to_series`` не знал ``BUSD`` и на таком символе отдавал
  ``None``; теперь он разбирается. BUSD-пары в проекте не торгуются.
* Неразборчивый символ. ``to_series(s)`` возвращает сам символ (верхним
  регистром) — поведение ``alternative_bars._normalize_symbol``.
  ``to_series(s, strict=True)`` возвращает ``None`` — поведение
  ``data_aggregator_integration._perp_to_series`` и
  ``_funding_symbol_to_series``.
"""

from __future__ import annotations

# Котируемые валюты в порядке разбора: сначала четырёхбуквенные, потом USD.
# Порядок обязателен — иначе "USD" съедает хвост у "…USDT"/"…BUSD".
QUOTE_CURRENCIES: tuple[str, ...] = ("USDT", "USDC", "BUSD", "USD")

# Котировка по умолчанию, когда известен только BASE.
DEFAULT_QUOTE = "USDT"

# На Bybit дешёвые мем-коины торгуются пачкой по 1000 монет, и linear
# perpetual называется 1000XXXUSDT. Это ЕДИНСТВЕННОЕ объявление набора:
# ``trading/bybit_executor.py`` реэкспортирует имя отсюда.
BYBIT_1000_PREFIX_BASE: frozenset[str] = frozenset({"PEPE", "SHIB", "FLOKI", "BONK"})


def _clean(symbol: object) -> str:
    """Привести вход к верхнему регистру без окружающих пробелов.

    ``None`` и любой не-строковый вход дают пустую строку: вызывающему коду
    не приходится проверять тип перед каждым преобразованием.
    """
    if symbol is None:
        return ""
    return str(symbol).strip().upper()


def split_symbol(symbol: object) -> tuple[str, str] | None:
    """Разобрать любой формат тикера в пару ``(BASE, QUOTE)``.

    Понимает ``BTC/USDT``, ``BTC_USDT``, ``BTCUSDT``, ``BTC-USDT`` и
    ``BTC-USDT-SWAP`` (OKX). Возвращает ``None``, если котируемую валюту
    выделить не удалось (пустой вход, ``RANDOM``, ``BTC/`` и т. п.).
    """
    s = _clean(symbol)
    if not s:
        return None

    for sep in ("/", "_"):
        if sep in s:
            base, _, quote = s.partition(sep)
            return (base, quote) if base and quote else None

    if "-" in s:  # OKX: BTC-USDT-SWAP / BTC-USDT
        parts = s.split("-")
        if len(parts) >= 2 and parts[0] and parts[1] in QUOTE_CURRENCIES:
            return parts[0], parts[1]
        return None

    for quote in QUOTE_CURRENCIES:
        if s.endswith(quote) and len(s) > len(quote):
            return s[: -len(quote)], quote
    return None


def to_series(symbol: object, *, strict: bool = False) -> str | None:
    """Канонический формат ``BASE/QUOTE`` — тот, что лежит в колонке ``series``.

    ``"BTCUSDT"`` / ``"BTC_USDT"`` / ``"BTC-USDT-SWAP"`` → ``"BTC/USDT"``.

    strict=False (по умолчанию): неразборчивый символ возвращается как есть
    (верхним регистром), пустой вход — пустая строка.
    strict=True: неразборчивый или пустой символ → ``None``.
    """
    parts = split_symbol(symbol)
    if parts is None:
        if strict:
            return None
        return _clean(symbol)
    return f"{parts[0]}/{parts[1]}"


def to_base(symbol: object) -> str:
    """BASE-символ пары: ``"BTC/USDT"`` → ``"BTC"``.

    Неразборчивый символ возвращается целиком (верхним регистром), пустой
    вход — пустая строка. Строгий вариант прежнего ``_series_to_base``
    (``None``, если в строке нет ``"/"``) не воспроизводится: если он нужен,
    проверяйте разделитель на стороне вызова.
    """
    parts = split_symbol(symbol)
    if parts is None:
        return _clean(symbol)
    return parts[0]


def from_base(base: object, quote: str = DEFAULT_QUOTE) -> str:
    """BASE → ``"BASE/QUOTE"`` (по умолчанию USDT). Прежний ``_base_to_series``."""
    return f"{_clean(base)}/{_clean(quote)}"


def to_underscore(symbol: object) -> str:
    """``"BTC/USDT"`` → ``"BTC_USDT"``. Формат имён файлов и отчётов.

    Регистр НЕ меняется (имена уже созданных файлов моделей зависят от него).
    Обратный слэш тоже становится подчёркиванием: тикер идёт в имя файла, а
    ``"/"`` и ``"\\"`` на Windows одинаково разделители пути.
    """
    if symbol is None:
        return ""
    return str(symbol).strip().replace("/", "_").replace("\\", "_")


def to_slash(symbol: object) -> str:
    """``"BTC_USDT"`` → ``"BTC/USDT"``. Формат хранения пары в БД.

    Регистр НЕ меняется (см. ``to_underscore``).
    """
    if symbol is None:
        return ""
    return str(symbol).strip().replace("_", "/")


def to_exchange_symbol(symbol: object) -> str:
    """Склеенный биржевой символ: ``"BTC/USDT"`` → ``"BTCUSDT"``.

    Годится для market-эндпоинтов Bybit и для Binance. Для ТОРГОВЫХ
    эндпоинтов Bybit нужен ``to_bybit_trade_symbol`` — там у мем-коинов
    другой тикер.

    OKX-формат тоже схлопывается: ``"BTC-USDT-SWAP"`` → ``"BTCUSDT"``
    (прежние копии убирали только ``"/"`` и ``"_"``, но им OKX-символы и
    не приходили).
    """
    parts = split_symbol(symbol)
    if parts is not None:
        return parts[0] + parts[1]
    return _clean(symbol).replace("/", "").replace("_", "")


def to_bybit_trade_symbol(symbol: object) -> str:
    """Символ инструмента Bybit: ``"PEPE_USDT"`` → ``"1000PEPEUSDT"``.

    Отличается от ``to_exchange_symbol`` только префиксом 1000 для монет из
    ``BYBIT_1000_PREFIX_BASE``: их linear perpetual котируется за 1000 монет.
    Префикс ставится только к паре с квотой USDT — как в биржевом
    справочнике инструментов.
    """
    raw = to_exchange_symbol(symbol)
    base = raw.removesuffix("USDT")
    if base != raw and base in BYBIT_1000_PREFIX_BASE:
        return "1000" + raw
    return raw


__all__ = [
    "BYBIT_1000_PREFIX_BASE",
    "DEFAULT_QUOTE",
    "QUOTE_CURRENCIES",
    "from_base",
    "split_symbol",
    "to_base",
    "to_bybit_trade_symbol",
    "to_exchange_symbol",
    "to_series",
    "to_slash",
    "to_underscore",
]
