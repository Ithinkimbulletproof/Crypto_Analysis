"""Отсев нестационарных (монотонно-дрейфующих) фич из модельной матрицы.

Adversarial validation (`adversarial_validation.py`) показал AUC=1.0 «прошлое vs
будущее» — модель безошибочно узнаёт эпоху по фичам-УРОВНЯМ, которые монотонно
растут годами (эмиссия стейблов, сложность/хешрейт майнинга, кумулятивные
OBV/CVD, уровень цены/OI, сырая дата/час). Такой признак = запоминание календаря:
порог «supply > X» идеально делит историю в бэктесте, но бессмыслен в будущем
(supply всегда будет выше виденного) → завышенные метрики и плохой перенос.

Здесь — КУРИРУЕМЫЙ список таких колонок для исключения из X ПЕРЕД обучением/
перебором. Исключаются только монотонные УРОВНИ; их стационарные производные
(`*_change` / `*_slope` / `*_ratio` / `*_zscore` / `*_sum` / `*_vs_price` /
корреляции) и циклические ratio (NUPL, MVRV, hash_ribbon_ratio) СОХРАНЯЮТСЯ.

Применяется на выходе X (после `engineer_features`) → freeze/audit не затрагивает
(они ключуются на состав `engineer_features`), только модельный вход. За флагом
`ENABLE_DROP_NONSTATIONARY` для A/B и отката.
"""

from __future__ import annotations

# Точные имена уровней (+ их lag-варианты `_1`), где подстрока опасна (задела бы
# стационарный аналог, напр. miner_difficulty_change / obv_slope / cvd_sum).
NONSTATIONARY_EXACT = frozenset(
    {
        "date_numeric",
        "date_numeric_1",  # сырая дата как число (утечка)
        "news_hour_numeric",
        "news_hour_numeric_1",  # сырой час (эпоха/абсент до старта)
        "obv",
        "obv_sma_20",  # кумулятивный OBV (уровень)
        "cvd",  # кумулятивный CVD (уровень)
        "mkt_total_oi",
        "mkt_total_oi_1",  # уровень OI (есть oi_change_1h)
        "miner_difficulty",
        "miner_difficulty_1",  # уровень сложности (есть _change)
        "onchain_difficulty",
        "onchain_difficulty_1",
        "onchain_difficulty_onchain_s",
        "onchain_difficulty_onchain_s_1",
    }
)

# Префиксы/подстроки семейств монотонных уровней (стационарных аналогов нет).
# ВНИМАНИЕ: CapMrktCurUSD/CapRealUSD — абсолютные USD-уровни капитализации
# (цена×supply → монотонны), а CapMVRVCur — ratio (циклический) → его НЕ трогаем.
NONSTATIONARY_PREFIX = ("onchain_PriceUSD",)  # уровень цены в USD
NONSTATIONARY_SUBSTR = (
    "_supply_usd",  # эмиссия стейблов (уровень)
    "hashrate",  # хешрейт майнинга (уровень)
    "CapMrktCurUSD",  # рыночная капитализация USD (уровень)
    "CapRealUSD",  # realized cap USD (уровень)
)

# Стационарные производные — не исключать, даже если совпали с prefix/substr.
_KEEP_SUFFIXES = (
    "_change",
    "_slope",
    "_ratio",
    "_zscore",
    "_norm",
    "_corr",
    "_divergence",
    "_vs_price",
    "_sum",
)


def nonstationary_feature_columns(columns) -> list:
    """Возвращает подмножество ``columns`` — монотонные нестационарные уровни."""
    drop = []
    for c in columns:
        s = str(c)
        if s in NONSTATIONARY_EXACT:
            drop.append(c)
            continue
        matched = s.startswith(NONSTATIONARY_PREFIX) or any(
            sub in s for sub in NONSTATIONARY_SUBSTR
        )
        if matched and not s.endswith(_KEEP_SUFFIXES):
            drop.append(c)
    return drop
