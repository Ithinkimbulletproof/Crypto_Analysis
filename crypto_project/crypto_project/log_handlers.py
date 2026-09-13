"""Логирование, устойчивое к мульти-процессной схеме на Windows (не 24/7).

Контекст проблемы. Лаунчер поднимает ~18 процессов (коллекторы + live_monitor +
watchdog), плюс любая `manage.py`-команда добавляет ещё. Django `dictConfig`
инстанцирует КАЖДЫЙ файловый хендлер в КАЖДОМ процессе и (без ``delay``) сразу
открывает файл. На Windows файл, открытый другим процессом, нельзя переименовать,
поэтому стандартный rename-based rollover падает ``PermissionError`` (WinError 32)
на КАЖДОЙ строке лога, как только общий файл достигает ``maxBytes`` — нефатальный,
но ослепляющий шторм трейсбэков, который ещё и тормозит I/O.

Стратегия (две части, обе в этом проекте):
  * **Per-process файлы** — каждый процесс пишет в ``logs/<команда>.log``
    (см. ``process_log_name`` + ``settings.LOGGING``). Один писатель на файл ⇒
    rename-ротация работает штатно, а заодно сразу видно, какой инструмент чем
    занят и не сыплет ли ошибками.
  * **SafeRotatingFileHandler** — страховка от гонок (если файл всё же общий):
    при неудачном rename он НЕ роняет исключение, продолжает писать в текущий
    файл и повторяет ротацию позже (с cooldown, чтобы не долбить rename на каждой
    строке). ``delay=True`` по умолчанию ⇒ процесс открывает файл, только когда
    реально в него пишет (резко снижает межпроцессный контеншн).

Модуль намеренно зависит ТОЛЬКО от stdlib: его импортирует ``settings.py`` через
``dictConfig`` в каждом процессе — любая тяжёлая/падающая зависимость здесь
сломала бы логирование всему проекту.
"""

from __future__ import annotations

import logging.handlers
import os
import time
from datetime import UTC, datetime
from pathlib import Path


class SafeRotatingFileHandler(logging.handlers.RotatingFileHandler):
    """RotatingFileHandler, который не устраивает шторм при залоченном файле.

    Отличия от базового:
      * ``delay=True`` по умолчанию (ленивое открытие файла);
      * ``doRollover`` глотает ``PermissionError``/``OSError`` (файл держит другой
        процесс) — ротация пропускается, запись продолжается, повтор через
        ``_COOLDOWN_SEC`` (а не на каждой строке).
    """

    # После неудачной (залоченной) ротации не пытаемся переименовать файл на
    # каждой строке — ждём cooldown и просто дописываем в текущий файл.
    _COOLDOWN_SEC = 60.0

    def __init__(self, *args, delay=True, **kwargs):
        super().__init__(*args, delay=delay, **kwargs)
        self._rollover_blocked_until = 0.0

    def shouldRollover(self, record):
        if time.monotonic() < self._rollover_blocked_until:
            return 0
        return super().shouldRollover(record)

    def doRollover(self):
        try:
            super().doRollover()
            self._rollover_blocked_until = 0.0
        except (PermissionError, OSError):
            # Файл держит другой процесс (Windows rename-lock). Не ротируем сейчас;
            # держим поток открытым, чтобы запись продолжалась — без исключения,
            # значит без per-line трейсбэк-шторма. Файл будет расти, пока его не
            # ротирует процесс, у которого получится rename — приемлемо.
            self._rollover_blocked_until = time.monotonic() + self._COOLDOWN_SEC
            if self.stream is None:
                try:
                    self.stream = self._open()
                except OSError:
                    self.stream = None


def process_log_name(argv=None) -> str:
    """Имя per-process лог-файла (без расширения) из ``argv``.

    ``manage.py <command> ...`` → ``<command>``; ``python data_status.py`` →
    ``data_status``; иначе/без сабкоманды → ``app``. Слэши схлопываются в ``_``,
    чтобы имя было валидным путём.
    """
    import sys

    argv = list(sys.argv if argv is None else argv)
    try:
        entry = Path(argv[0]) if (argv and argv[0]) else None
        if entry is not None and len(argv) >= 2 and entry.name in ("manage.py", "manage"):
            name = (argv[1] or "").strip()
            if name and not name.startswith("-"):
                return name.replace("/", "_").replace("\\", "_")
        stem = entry.stem if entry is not None else "app"
    except (OSError, TypeError, ValueError):
        # argv[0] — не путь (embedded-запуск, экзотические аргументы).
        # Логирование важнее точного имени файла: откатываемся на "app".
        return "app"

    if stem in ("manage", ""):
        return "app"
    return stem.replace("/", "_").replace("\\", "_")


def scan_logs(log_dir, tail_bytes: int = 262_144) -> list[dict]:
    """Прочитать хвост каждого ``*.log`` в ``log_dir`` и собрать health-сводку.

    Возвращает список dict'ов (по одному на файл): ``name``, ``size_mb``,
    ``age_min`` (возраст последней записи в минутах), ``errors``/``warnings``
    (в прочитанном хвосте), ``last`` (последняя непустая строка). Read-only —
    ничего не пишет. Используется командой ``logs_status``.
    """
    rows: list[dict] = []
    now = datetime.now(UTC)
    log_dir = Path(log_dir)
    if not log_dir.exists():
        return rows

    for p in sorted(log_dir.glob("*.log")):
        try:
            st = p.stat()
        except OSError:
            continue

        data = b""
        try:
            with open(p, "rb") as f:
                f.seek(0, os.SEEK_END)
                size = f.tell()
                start = max(0, size - tail_bytes)
                f.seek(start)
                if start > 0:
                    f.readline()  # отбросить «обрезанную» первую строку хвоста
                data = f.read()
        except OSError:
            pass

        lines = [ln for ln in data.decode("utf-8", "replace").splitlines() if ln.strip()]
        errors = sum(
            1
            for ln in lines
            if (" ERROR " in ln or " CRITICAL " in ln or ln.startswith(("ERROR", "CRITICAL")))
        )
        warnings = sum(1 for ln in lines if (" WARNING " in ln or ln.startswith("WARNING")))
        last = lines[-1] if lines else ""

        mtime = datetime.fromtimestamp(st.st_mtime, tz=UTC)
        rows.append(
            {
                "name": p.name,
                "size_mb": st.st_size / (1024 * 1024),
                "age_min": max(0.0, (now - mtime).total_seconds() / 60.0),
                "errors": errors,
                "warnings": warnings,
                "last": last,
            }
        )
    return rows
