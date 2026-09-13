"""
Общий цикл периодических коллекторов.

Каждый REST-коллектор заканчивался почти дословно одинаковой функцией
``collect_*_loop``: лог старта → опциональный прогрев (backfill) в try/except →
``while True: шаг; сон``. Копий было четырнадцать, и одна из них случайно
спала ПЕРЕД работой. Здесь один цикл на всех.

Джиттер добавлен намеренно: при одновременном старте всех коллекторов
(один systemd-таргет / один bat-файл) фиксированные интервалы навсегда
синхронизируют их запросы к внешним API и создают периодические пики,
упирающиеся в rate limit.
"""

from __future__ import annotations

import logging
import random
import time
from collections.abc import Callable

logger = logging.getLogger(__name__)

DEFAULT_JITTER = 0.1


def sleep_with_jitter(interval_sec: float, jitter: float = DEFAULT_JITTER) -> None:
    """Пауза ``interval_sec`` с относительным разбросом ±jitter."""
    if jitter > 0:
        interval_sec *= 1.0 + random.uniform(-jitter, jitter)
    time.sleep(max(interval_sec, 0.0))


def run_collector_loop(
    step: Callable[[], object],
    interval_sec: float,
    *,
    name: str,
    log: logging.Logger | None = None,
    warmup: Callable[[], object] | None = None,
    jitter: float = DEFAULT_JITTER,
) -> None:
    """
    Бесконечный цикл коллектора: прогрев → шаг → сон → шаг → …

    ``warmup`` (обычно backfill истории) выполняется один раз; его падение
    логируется и не мешает циклу. Падение шага тоже не останавливает цикл:
    внешние API отваливаются регулярно, а коллектор должен пережить это.
    """
    log = log or logger
    log.info("%s: старт цикла (интервал %.0f с)", name, interval_sec)

    if warmup is not None:
        try:
            warmup()
        except Exception:
            log.exception("%s: прогрев упал, продолжаем цикл", name)

    while True:
        try:
            step()
        except Exception:
            log.exception("%s: ошибка цикла", name)
        sleep_with_jitter(interval_sec, jitter)
