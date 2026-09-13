"""Общие мелочи вывода для management-команд.

Windows-консоль по умолчанию живёт в cp1251, а логи проекта содержат и
кириллицу, и emoji, и типографское тире. Любая такая строка роняет запись
в поток с ``UnicodeEncodeError``, а ``logging`` на каждое такое падение
печатает полный stacktrace — многочасовой прогон (bulk-tune, проверка
сидов, сканер логов) тонет в спаме вместо полезного вывода. Поэтому
команды с длинным выводом первым делом переводят потоки в UTF-8.

Блок был скопирован в четырёх командах слово в слово (и в пятой — с
``errors="replace"``); здесь он один.
"""

from __future__ import annotations

import contextlib
import sys
from typing import Any


def reconfigure_stdio(*streams: Any, encoding: str = "utf-8", errors: str | None = None) -> None:
    """Перевести потоки вывода в ``encoding``; при неудаче — молча пропустить.

    Без аргументов обрабатывает ``sys.stdout`` и ``sys.stderr``.

    Падение подавляется намеренно: ``sys.stdout`` не обязан быть
    ``TextIOWrapper`` (перехват pytest, труба в другой процесс, обёртка
    Django) — у такого объекта просто нет ``reconfigure``. Кодировка
    вывода не влияет на результат работы команды, ронять её из-за этого
    нельзя.
    """
    targets = streams if streams else (sys.stdout, sys.stderr)
    for stream in targets:
        with contextlib.suppress(Exception):
            stream.reconfigure(encoding=encoding, errors=errors)
