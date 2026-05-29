"""Kelly position sizing (Фаза 3.5).

Калиброванная вероятность P(take) из MetaLabeler даёт честную оценку win-rate,
поэтому её можно использовать в формуле Kelly для размера ставки (в отличие от
over-confident stacking-probs). Используется фракционный Kelly (quarter-Kelly по
умолчанию) с жёсткими клампами — full Kelly слишком агрессивен на финансах.

Чистые функции, без обращения к БД. Врезка в live sizing — Фаза 6.0.
"""
from __future__ import annotations


def kelly_fraction(p_win: float, rr: float) -> float:
    """Полный Kelly: f* = p - (1-p)/rr = (p·rr - (1-p)) / rr.

    p_win — вероятность выигрыша [0,1]; rr — соотношение выигрыш/проигрыш (>0).
    Возвращает долю банка (может быть отрицательной → ставку не делать).
    """
    p = float(p_win)
    if rr <= 0:
        return 0.0
    f = (p * rr - (1.0 - p)) / rr
    return float(f)


def position_size_pct(
    p_win: float,
    rr: float,
    kelly_mult: float = 0.25,
    max_pct: float = 0.08,
    min_pct: float = 0.0,
) -> float:
    """Доля банка на позицию: фракционный Kelly с клампом.

    kelly_mult — доля от полного Kelly (0.25 = quarter-Kelly, консервативно).
    Отрицательный edge → 0. Итог зажимается в [min_pct, max_pct].
    """
    f = kelly_fraction(p_win, rr)
    if f <= 0:
        return float(min_pct)
    sized = f * float(kelly_mult)
    return float(min(max(sized, min_pct), max_pct))
