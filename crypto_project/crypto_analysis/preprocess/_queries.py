"""
Общие правила выборки источников для сборки unified-датасета.

``data_aggregator`` и ``data_aggregator_integration`` не форки друг друга —
первый собирает рынок/индикаторы/деривативы, второй домешивает «забытые»
источники, — но обрезку истории моментом ``as_of_date`` они делали каждый
по-своему: двенадцать одинаковых по смыслу строк, в которых расходилась и
трактовка единиц (unix-СЕКУНДЫ), и наличие таймзоны. Одна ошибка в любой из
копий — это тихая утечка будущего в walk-forward обучение, поэтому правило
живёт в одном месте.
"""

from __future__ import annotations

import pandas as pd


def filter_as_of(qs, as_of_date, field: str = "timestamp", *, utc: bool = True):
    """
    Ограничить queryset моментом ``as_of_date`` (unix-СЕКУНДЫ).

    ``as_of_date=None`` — без ограничения. ``field`` — имя поля момента в
    модели (``timestamp`` у коллекторских таблиц, ``date`` у рыночных).

    ``utc=False`` оставляет Timestamp наивным: при ``TIME_ZONE="UTC"`` Django
    трактует такой момент ровно как UTC, разница лишь в RuntimeWarning.
    Параметр нужен только для точного воспроизведения прежних вызовов.
    """
    if as_of_date is None:
        return qs
    ts = pd.to_datetime(as_of_date, unit="s", utc=utc)
    return qs.filter(**{f"{field}__lte": ts})
