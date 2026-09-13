"""manage.py logs_status — health-сводка по лог-файлам (per-tool наблюдаемость).

Read-only отчёт в stdout: для каждого ``logs/*.log`` — размер, возраст последней
записи, число ERROR/CRITICAL и WARNING в хвосте, последняя непустая строка.
Подсвечивает молчащие (stale) и сыплющие ошибками инструменты.

Дополняет ``data_status.py`` (там — свежесть/прогресс БД); здесь — «что каждый
процесс делает прямо сейчас и не падает ли». Per-process файлы (logs/<команда>.log)
заводит settings.LOGGING — см. crypto_project/log_handlers.py.

    python manage.py logs_status
    python manage.py logs_status --stale-min 60 --errors-only
"""

from __future__ import annotations

import sys

from django.conf import settings
from django.core.management.base import BaseCommand

from crypto_analysis.management.commands._console import reconfigure_stdio
from crypto_project.log_handlers import scan_logs


class Command(BaseCommand):
    help = "Health-сводка по логам инструментов (read-only)."

    def add_arguments(self, parser):
        parser.add_argument(
            "--stale-min",
            type=float,
            default=30.0,
            help="Порог 'молчания' в минутах: старше — STALE (default 30).",
        )
        parser.add_argument(
            "--tail-bytes",
            type=int,
            default=262_144,
            help="Сколько байт хвоста читать на файл (default 256K).",
        )
        parser.add_argument(
            "--errors-only",
            action="store_true",
            help="Показать только файлы с ERROR/CRITICAL в хвосте.",
        )
        parser.add_argument("--full", action="store_true", help="Не обрезать последнюю строку.")

    def handle(self, *args, **opts):
        reconfigure_stdio(sys.stdout, errors="replace")

        log_dir = getattr(settings, "LOG_DIR", None)
        rows = scan_logs(log_dir, tail_bytes=opts["tail_bytes"]) if log_dir else []

        # watchdog-логи пишутся ТОЛЬКО при старте/рестарте → их «молчание» норма,
        # а свежая запись = недавний рестарт (возможен crash-loop). Выносим их из
        # основной таблицы и сигналим только о НЕДАВНИХ.
        wd_rows = [r for r in rows if r["name"].endswith(".watchdog.log")]
        tool_rows = [r for r in rows if not r["name"].endswith(".watchdog.log")]

        if opts["errors_only"]:
            tool_rows = [r for r in tool_rows if r["errors"]]

        if not tool_rows and not wd_rows:
            self.stdout.write(f"Нет лог-файлов в {log_dir}")
            return

        # Сортировка: сначала с ошибками, потом самые «молчащие».
        tool_rows.sort(key=lambda r: (-r["errors"], -r["age_min"]))
        stale_min = opts["stale_min"]

        self.stdout.write(
            f"{'Log':28s} {'Size':>8s} {'Age':>9s} {'ERR':>5s} {'WARN':>6s}  Last line"
        )
        self.stdout.write("-" * 110)
        stale, erroring = [], []
        for r in tool_rows:
            age = r["age_min"]
            age_s = f"{age:.0f}m" if age < 600 else f"{age / 60:.0f}h"
            flag = "STALE" if age > stale_min else ("ERR" if r["errors"] else "ok")
            if age > stale_min:
                stale.append(r["name"])
            if r["errors"]:
                erroring.append(r["name"])
            last = r["last"] if opts["full"] else r["last"][:60]
            self.stdout.write(
                f"{r['name']:28s} {r['size_mb']:7.1f}M {age_s:>9s} "
                f"{r['errors']:>5d} {r['warnings']:>6d}  [{flag}] {last}"
            )

        self.stdout.write("")
        if erroring:
            self.stdout.write(f"  ⚠ ERRORS в хвосте: {erroring}")
        if stale:
            self.stdout.write(f"  ⏸ STALE (>{stale_min:g}m без записи): {stale}")
        if not erroring and not stale:
            self.stdout.write("  Всё активно, ошибок в хвостах нет.")

        recent_restarts = sorted(r["name"] for r in wd_rows if r["age_min"] <= stale_min)
        if recent_restarts:
            self.stdout.write(
                f"  🔁 Недавние рестарты (watchdog ≤{stale_min:g}m — возможен "
                f"crash-loop): {recent_restarts}"
            )

        self.stdout.write(
            "\n  Детали по инструменту:  tail -f logs/<имя>.log   |  "
            "данные/БД:  python data_status.py"
        )
