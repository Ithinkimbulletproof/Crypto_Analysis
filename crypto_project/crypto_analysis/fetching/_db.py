"""
Общая запись собранных данных в БД.

Коллекторы пишут пачками через ``bulk_create``; раньше эта обвязка была
скопирована в шести модулях с разными batch_size (1000/2000 без объяснения
причины) и с немым ``except Exception: pass`` в fallback'е — данные, которые
нельзя перезапросить (ликвидации, funding), исчезали без следа и без счётчика.
Здесь один batch_size и одна политика логирования потерь.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

#: Размер пачки bulk_create. 2000 строк × ~6 полей укладывается в лимит
#: параметров Postgres с большим запасом и не держит транзакцию долго.
DEFAULT_BATCH_SIZE = 2000


def bulk_save_with_fallback(
    model,
    objs: list,
    *,
    log: logging.Logger | None = None,
    label: str = "",
    ignore_conflicts: bool = True,
    batch_size: int = DEFAULT_BATCH_SIZE,
    per_object_fallback: bool = False,
) -> int:
    """
    Сохранить объекты пачкой; вернуть число записанных.

    ``per_object_fallback=True`` — при падении пачки пробуем сохранить
    построчно (нужно там, где потеря сырья невосполнима). Каждая неудачная
    строка уходит в DEBUG, итог потерь — в WARNING: раньше здесь стоял голый
    ``pass``, и систематическая ошибка выглядела как «сохранили 0 из 500».
    """
    log = log or logger
    if not objs:
        return 0

    from django.db import close_old_connections

    close_old_connections()
    try:
        model.objects.bulk_create(objs, ignore_conflicts=ignore_conflicts, batch_size=batch_size)
        return len(objs)
    except Exception:
        log.exception("%s: bulk_create %s упал", label or model.__name__, model.__name__)

    if not per_object_fallback:
        log.warning("%s: потеряно %d записей", label or model.__name__, len(objs))
        return 0

    saved = 0
    for obj in objs:
        try:
            obj.save()
            saved += 1
        except Exception:
            log.debug("%s: не удалось сохранить %s", label or model.__name__, obj, exc_info=True)
    if saved < len(objs):
        log.warning(
            "%s: потеряно %d из %d записей при построчном сохранении",
            label or model.__name__,
            len(objs) - saved,
            len(objs),
        )
    else:
        log.info("%s: сохранено построчно %d записей", label or model.__name__, saved)
    return saved


def save_onchain_objs(
    objs: list,
    *,
    log: logging.Logger | None = None,
    label: str = "",
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> int:
    """Записать готовые объекты OnchainData; вернуть число записанных."""
    if not objs:
        return 0
    from crypto_analysis.models import OnchainData

    return bulk_save_with_fallback(
        OnchainData,
        objs,
        log=log,
        label=label or "OnchainData",
        ignore_conflicts=True,
        batch_size=batch_size,
    )
